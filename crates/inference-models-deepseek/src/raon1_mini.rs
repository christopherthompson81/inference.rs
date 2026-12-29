//! Raon-1 mini (`Raon1MiniForCausalLM`): hybrid Raon Delta Attention (KDA with separate write gate)
//! and gated NoPE MLA layers, 4-stream Helmert-chart manifold hyper-connections (`raon_mhc`),
//! and SiTU-GLU dense/MoE feed-forward.

use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Result, Tensor};
use serde::Serialize;

use crate::deepseek_family::{
    FamilyConfig, MlaConfig, MoeSpec, O_PROJ, SharedExpert, VALUE_GATE, mla_softmax_scale,
};
use crate::gdn::KdaConfig;
use crate::kda_mla::{KdaMlaNames, KdaMlaSpec};
use crate::layers::Activation;
use crate::moe::{CORRECTION_BIAS, GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring};
use crate::serde_default_fn;
use crate::utils::unvarbuilder::UnVarBuilder;

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f64, default_latent_norm_eps, 1e-6);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(usize, default_max_positions, 262_144);
serde_default_fn!(f64, default_situ_beta, 4.0);
serde_default_fn!(f64, default_situ_linear_beta, 25.0);
serde_default_fn!(f64, default_routed_scaling, 1.0);
serde_default_fn!(usize, default_decay_rank, 128);
serde_default_fn!(usize, default_mhc_streams, 4);
serde_default_fn!(f64, default_mhc_eps, 1e-5);
serde_default_fn!(f64, default_mhc_post_factor, 2.0);
serde_default_fn!(Option<f32>, default_gate_lower_bound, Some(-5.0));

#[derive(Debug, Clone, Copy)]
pub struct RaonMhcConfig {
    pub streams: usize,
    pub eps: f64,
    pub post_factor: f64,
}

/// One Raon mHC site (attention or MLP): Helmert-chart doubly-stochastic stream mixing.
pub struct RaonMhc {
    fn_weight: Tensor,
    base: Tensor,
    scale: Tensor,
    helmert: Tensor,
    identity: Tensor,
    chart_base: Tensor,
    cfg: RaonMhcConfig,
}

impl RaonMhc {
    pub fn load(cfg: RaonMhcConfig, hidden_size: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let hc = cfg.streams;
        let nm = hc - 1;
        let mix_dim = 2 * hc + nm * nm;
        let flat_dim = hc * hidden_size;

        let (fn_weight, base, scale) = if vb.contains_tensor("fn.weight") {
            let fn_w = vb.pp("fn").get((mix_dim, flat_dim), "weight")?;
            let base = vb.pp("base").get(mix_dim, "weight")?.to_dtype(DType::F32)?;
            let scale = vb.pp("scale").get(4, "weight")?.to_dtype(DType::F32)?;
            (fn_w, base, scale)
        } else {
            let phi_pre = vb.get((hc, flat_dim), "phi_pre")?;
            let phi_post = vb.get((hc, flat_dim), "phi_post")?;
            let res_vb = vb.pp("res");
            let phi_z = res_vb.get((nm * nm, flat_dim), "phi_z")?;
            let fn_w = Tensor::cat(&[&phi_pre, &phi_post, &phi_z], 0)?;

            let b_pre = vb.get(hc, "b_pre")?.to_dtype(DType::F32)?;
            let b_post = vb.get(hc, "b_post")?.to_dtype(DType::F32)?;
            let b_z = res_vb.get(nm * nm, "b_z")?.to_dtype(DType::F32)?;
            let base = Tensor::cat(&[&b_pre, &b_post, &b_z], 0)?;

            let scalar = |b: &ShardedVarBuilder, name: &str| -> Result<Tensor> {
                b.get_unchecked(name)?.to_dtype(DType::F32)?.reshape(1)
            };
            let scale = Tensor::cat(
                &[
                    &scalar(&vb, "alpha_pre")?,
                    &scalar(&vb, "alpha_post")?,
                    &scalar(&res_vb, "alpha_z")?,
                    &scalar(&res_vb, "eta")?,
                ],
                0,
            )?;
            (fn_w, base, scale)
        };

        let dev = fn_weight.device();
        let (helmert, identity, chart_base) = build_helmert_constants(hc, dev)?;
        Ok(Self {
            fn_weight,
            base,
            scale,
            helmert,
            identity,
            chart_base,
            cfg,
        })
    }

    /// Computes `(branch_input, post, comb)` from multi-stream hidden `x` of shape `(b, s, hc, h)`.
    pub fn pre(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, s, hc, h) = x.dims4()?;
        let rows = b * s;
        let nm = hc - 1;
        let flat = x.reshape((rows, hc * h))?;
        let flat_f32 = flat.to_dtype(DType::F32)?;

        let rms = (flat_f32.sqr()?.mean_keepdim(D::Minus1)? + self.cfg.eps)?.sqrt()?;
        let fn_w = self.fn_weight.to_dtype(flat.dtype())?;
        let mixes = flat
            .matmul(&fn_w.t()?)?
            .to_dtype(DType::F32)?
            .broadcast_div(&rms)?;

        let affine = |offset: usize, width: usize, si: usize| -> Result<Tensor> {
            let z = mixes.narrow(1, offset, width)?;
            let a = self.scale.narrow(0, si, 1)?;
            let bias = self.base.narrow(0, offset, width)?;
            z.broadcast_mul(&a)?.broadcast_add(&bias)
        };

        let pre = inference_tensor::nn::ops::sigmoid(&affine(0, hc, 0)?)?;
        let post =
            (inference_tensor::nn::ops::sigmoid(&affine(hc, hc, 1)?)? * self.cfg.post_factor)?;

        let z = affine(2 * hc, nm * nm, 2)?.reshape((rows, nm, nm))?;
        // e = H @ z @ H^T, shape (rows, hc, hc)
        let h_t = self.helmert.t()?;
        let e = self.helmert.broadcast_matmul(&z)?.broadcast_matmul(&h_t)?;

        let neg_ratio = e.neg()?.broadcast_div(&self.chart_base)?;
        let max_neg = neg_ratio.reshape((rows, hc * hc))?.max_keepdim(D::Minus1)?;
        let zero = max_neg.zeros_like()?;
        let rho = (max_neg.maximum(&zero)? + 1.0)?.reshape((rows, 1, 1))?;
        let phi = e.broadcast_div(&rho)?.broadcast_add(&self.chart_base)?;
        let gamma = inference_tensor::nn::ops::sigmoid(&self.scale.narrow(0, 3, 1)?)?;
        let comb = phi
            .broadcast_sub(&self.identity)?
            .broadcast_mul(&gamma)?
            .broadcast_add(&self.identity)?;

        // branch_in[t, :] = sum_i pre[t, i] * x[t, i, :]
        let x_3d = x.reshape((rows, hc, h))?.to_dtype(DType::F32)?;
        let branch_in = pre
            .unsqueeze(1)?
            .matmul(&x_3d)?
            .reshape((b, s, h))?
            .to_dtype(x.dtype())?;

        Ok((branch_in, post, comb))
    }

    /// Mixes streams with `comb` and injects `branch` `(b, s, h)` weighted by `post`.
    pub fn post(
        &self,
        x: &Tensor,
        branch: &Tensor,
        post: &Tensor,
        comb: &Tensor,
    ) -> Result<Tensor> {
        let (b, s, hc, h) = x.dims4()?;
        let rows = b * s;
        let x_3d = x.reshape((rows, hc, h))?.to_dtype(DType::F32)?;
        let branch_3d = branch.reshape((rows, 1, h))?.to_dtype(DType::F32)?;
        let mixed = comb.matmul(&x_3d)?;
        let injected = post.unsqueeze(2)?.broadcast_mul(&branch_3d)?;
        (mixed + injected)?
            .reshape((b, s, hc, h))?
            .to_dtype(x.dtype())
    }

    pub fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("fn").add_tensor("weight", self.fn_weight.clone());
        uvb.pp("base").add_tensor("weight", self.base.clone());
        uvb.pp("scale").add_tensor("weight", self.scale.clone());
    }
}

#[allow(clippy::cast_precision_loss)]
fn build_helmert_constants(hc: usize, device: &Device) -> Result<(Tensor, Tensor, Tensor)> {
    let nm = hc - 1;
    let mut h_data = vec![0.0f32; hc * nm];
    for j in 0..nm {
        let denom = (((j + 1) * (j + 2)) as f32).sqrt();
        for i in 0..=j {
            h_data[i * nm + j] = 1.0 / denom;
        }
        h_data[(j + 1) * nm + j] = -((j + 1) as f32) / denom;
    }
    let helmert = Tensor::from_vec(h_data, (hc, nm), device)?;

    let mut eye_data = vec![0.0f32; hc * hc];
    let mut base_data = vec![0.5f32 / hc as f32; hc * hc];
    for i in 0..hc {
        eye_data[i * hc + i] = 1.0;
        base_data[i * hc + i] += 0.5;
    }
    let identity = Tensor::from_vec(eye_data, (hc, hc), device)?;
    let chart_base = Tensor::from_vec(base_data, (hc, hc), device)?;
    Ok((helmert, identity, chart_base))
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct RdaConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    #[serde(alias = "short_conv_kernel_size")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_true", alias = "use_full_rank_gate")]
    pub full_rank_gate: bool,
    #[serde(default = "default_gate_lower_bound")]
    pub gate_lower_bound: Option<f32>,
    /// One-based layer indices using MLA.
    #[serde(alias = "full_attn_layers")]
    pub mla_layers: Vec<usize>,
    /// One-based layer indices using RDA.
    #[serde(alias = "kda_layers")]
    pub rda_layers: Vec<usize>,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_latent_norm_eps")]
    pub mla_latent_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_max_positions")]
    pub max_position_embeddings: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "default_true")]
    pub mla_use_nope: bool,
    #[serde(default = "default_true")]
    pub mla_use_output_gate: bool,
    pub num_experts: usize,
    #[serde(alias = "num_experts_per_tok")]
    pub num_experts_per_token: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_one")]
    pub moe_layer_freq: usize,
    #[serde(default = "default_true")]
    pub moe_renormalize: bool,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_situ_beta")]
    pub activation_situ_beta: f64,
    #[serde(default = "default_situ_linear_beta")]
    pub activation_situ_linear_beta: f64,
    #[serde(default = "default_decay_rank", alias = "kda_decay_rank")]
    pub rda_decay_rank: usize,
    #[serde(default = "default_mhc_streams", alias = "mhc_streams")]
    pub raon_mhc_streams: usize,
    #[serde(default = "default_mhc_eps", alias = "mhc_selector_eps")]
    pub raon_mhc_selector_eps: f64,
    #[serde(default = "default_mhc_post_factor", alias = "mhc_post_factor")]
    pub raon_mhc_post_factor: f64,
    #[serde(alias = "linear_attn_config")]
    pub rda_config: RdaConfig,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    pub fn from_json(config: &str) -> serde_json::Result<Self> {
        serde_json::from_str(config)
    }

    fn is_mla_layer(&self, layer: usize) -> bool {
        self.rda_config.mla_layers.contains(&(layer + 1))
    }

    pub fn spec(&self) -> Result<KdaMlaSpec> {
        if self.raon_mhc_streams < 2 || self.raon_mhc_streams > 8 {
            inference_tensor::bail!(
                "Raon-1 mini requires raon_mhc_streams in [2, 8], got {}",
                self.raon_mhc_streams
            );
        }
        if !self.mla_use_nope || !self.mla_use_output_gate || !self.rda_config.full_rank_gate {
            inference_tensor::bail!(
                "Raon-1 mini requires mla_use_nope, mla_use_output_gate, and full_rank_gate"
            );
        }
        let full_layers: Vec<bool> = (0..self.num_hidden_layers)
            .map(|layer| self.is_mla_layer(layer))
            .collect();
        let has_mla = full_layers.iter().any(|&f| f);
        let has_rda = full_layers.iter().any(|&f| !f);
        if !has_mla || !has_rda {
            inference_tensor::bail!("Raon-1 mini requires both RDA and MLA layers");
        }
        let q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim;
        let family = FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: 0,
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: None,
            mtp_names: None,
            hidden_act: Activation::SoftcapSilu(
                self.activation_situ_beta,
                self.activation_situ_linear_beta,
            ),
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                n_routed_experts: self.num_experts,
                num_experts_per_tok: Some(self.num_experts_per_token),
                moe_intermediate_size: self.moe_intermediate_size,
                first_k_dense_replace: self.first_k_dense_replace,
                moe_layer_freq: Some(self.moe_layer_freq),
                shared_expert: (self.num_shared_experts > 0).then_some(SharedExpert::Sharded(
                    self.moe_intermediate_size * self.num_shared_experts,
                )),
                router: GroupedRouterConfig {
                    scoring: RouterScoring::Sigmoid,
                    method: RouterMethod::NoAuxTc,
                    n_group: 1,
                    topk_group: 1,
                    routed_scaling_factor: self.routed_scaling_factor,
                    renorm: RouterRenorm::TopkProb {
                        norm_topk_prob: self.moe_renormalize,
                    },
                },
                expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
                latent_hidden_size: None,
                selection_bias: CORRECTION_BIAS,
                layer_acts: Vec::new(),
            }),
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: Some(self.q_lora_rank),
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                attention_bias: false,
                softmax_scale: mla_softmax_scale(q_head_dim, None),
                rope_theta: 10_000.0,
                rope_scaling: None,
                half_split_rope: false,
                qk_norm_eps: Some(self.mla_latent_norm_eps),
                dsa: None,
                dsa_full_layers: Vec::new(),
                output_gate: Some(VALUE_GATE),
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: O_PROJ,
                label: "Raon-1 mini",
            },
        };
        Ok(KdaMlaSpec {
            family,
            kda: KdaConfig {
                hidden_size: self.hidden_size,
                heads: self.rda_config.num_heads,
                head_dim: self.rda_config.head_dim,
                conv_kernel: self.rda_config.conv_kernel_size,
                norm_eps: self.rms_norm_eps,
                full_rank_forget: false,
                full_rank_gate: self.rda_config.full_rank_gate,
                decay_rank: Some(self.rda_decay_rank),
                gate_lower_bound: self.rda_config.gate_lower_bound,
                rda_write_gate: true,
                quantization_config: self.quantization_config.clone(),
            },
            full_layers,
            rotary: false,
            raon_mhc: Some(RaonMhcConfig {
                streams: self.raon_mhc_streams,
                eps: self.raon_mhc_selector_eps,
                post_factor: self.raon_mhc_post_factor,
            }),
            names: KdaMlaNames {
                embed_tokens: "embed_tokens",
                attention: "self_attn",
                moe: "moe",
            },
        })
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn raon_mhc_comb_is_doubly_stochastic_and_packed_matches_unpacked() -> Result<()> {
        let hc = 4;
        let hidden = 8;
        let nm2 = (hc - 1) * (hc - 1);
        let flat = hc * hidden;
        let dev = Device::Cpu;

        let phi_pre = Tensor::arange(0u32, (hc * flat) as u32, &dev)?
            .to_dtype(DType::F32)?
            .reshape((hc, flat))?
            * 0.01;
        let phi_pre = phi_pre?;
        let phi_post = (&phi_pre * -0.5)?;
        let phi_z = (Tensor::arange(0u32, (nm2 * flat) as u32, &dev)?
            .to_dtype(DType::F32)?
            .reshape((nm2, flat))?
            * 0.02)?;
        let b_pre = Tensor::full(0.1f32, hc, &dev)?;
        let b_post = Tensor::full(-0.1f32, hc, &dev)?;
        let b_z = Tensor::full(0.2f32, nm2, &dev)?;
        let alpha_pre = Tensor::new(0.5f32, &dev)?;
        let alpha_post = Tensor::new(0.4f32, &dev)?;
        let alpha_z = Tensor::new(0.3f32, &dev)?;
        let eta = Tensor::new(0.7f32, &dev)?;

        let mut hf_map = HashMap::new();
        hf_map.insert("phi_pre".into(), phi_pre.clone());
        hf_map.insert("phi_post".into(), phi_post.clone());
        hf_map.insert("res.phi_z".into(), phi_z.clone());
        hf_map.insert("b_pre".into(), b_pre.clone());
        hf_map.insert("b_post".into(), b_post.clone());
        hf_map.insert("res.b_z".into(), b_z.clone());
        hf_map.insert("alpha_pre".into(), alpha_pre.clone());
        hf_map.insert("alpha_post".into(), alpha_post.clone());
        hf_map.insert("res.alpha_z".into(), alpha_z.clone());
        hf_map.insert("res.eta".into(), eta.clone());

        let mut gguf_map = HashMap::new();
        gguf_map.insert(
            "fn.weight".into(),
            Tensor::cat(&[&phi_pre, &phi_post, &phi_z], 0)?,
        );
        gguf_map.insert(
            "base.weight".into(),
            Tensor::cat(&[&b_pre, &b_post, &b_z], 0)?,
        );
        gguf_map.insert(
            "scale.weight".into(),
            Tensor::cat(
                &[
                    &alpha_pre.reshape(1)?,
                    &alpha_post.reshape(1)?,
                    &alpha_z.reshape(1)?,
                    &eta.reshape(1)?,
                ],
                0,
            )?,
        );

        let cfg = RaonMhcConfig {
            streams: hc,
            eps: 1e-5,
            post_factor: 2.0,
        };
        let make_vb = |map: HashMap<String, Tensor>| -> ShardedVarBuilder {
            inference_quant::ShardedSafeTensors::wrap_with_dummy_regexes(
                map,
                DType::F32,
                dev.clone(),
                None,
            )
        };
        let hf_mhc = RaonMhc::load(cfg, hidden, make_vb(hf_map))?;
        let gguf_mhc = RaonMhc::load(cfg, hidden, make_vb(gguf_map))?;

        let x = (Tensor::arange(0u32, (2 * 3 * hc * hidden) as u32, &dev)?
            .to_dtype(DType::F32)?
            .reshape((2, 3, hc, hidden))?
            * 0.05)?;
        let (in_hf, post_hf, comb_hf) = hf_mhc.pre(&x)?;
        let (in_gguf, post_gguf, comb_gguf) = gguf_mhc.pre(&x)?;

        let diff_in = (&in_hf - &in_gguf)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_in < 1e-6, "pre mismatch: {diff_in}");
        let diff_comb = (&comb_hf - &comb_gguf)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff_comb < 1e-6, "comb mismatch: {diff_comb}");

        // Doubly stochastic: every entry >= 0, every row and col sums to 1.0
        let min_entry = comb_hf.min_all()?.to_scalar::<f32>()?;
        assert!(min_entry >= -1e-6, "negative comb entry: {min_entry}");
        let row_sums = comb_hf.sum(D::Minus1)?;
        let col_sums = comb_hf.sum(1)?;
        let row_err = (&row_sums - 1.0)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let col_err = (&col_sums - 1.0)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(row_err < 1e-5, "row sum error: {row_err}");
        assert!(col_err < 1e-5, "col sum error: {col_err}");

        let out_hf = hf_mhc.post(&x, &in_hf, &post_hf, &comb_hf)?;
        let out_gguf = gguf_mhc.post(&x, &in_gguf, &post_gguf, &comb_gguf)?;
        let diff_out = (&out_hf - &out_gguf)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff_out < 1e-6, "post mismatch: {diff_out}");
        Ok(())
    }
}
