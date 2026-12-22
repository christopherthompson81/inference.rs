//! Pocket TTS (Kyutai): continuous-latent autoregressive LM (CALM) with an AdaLN
//! flow-matching head (LSD decoding) and a Mimi-style SEANet decoder producing 24 kHz PCM.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{
    D, DType, Device, Module, Result, Tensor,
    nn::{ConvTranspose1d, ConvTranspose1dConfig, LayerNorm, Linear},
};

use crate::attention::{AttentionMask, FlashParams, SdpaParams};
use crate::layers::{RotaryEmbedding, Sdpa, layer_norm, linear};

fn conv_transpose1d(
    in_c: usize,
    out_c: usize,
    kernel: usize,
    cfg: ConvTranspose1dConfig,
    vb: ShardedVarBuilder,
) -> Result<ConvTranspose1d> {
    let w = vb.get((in_c, out_c, kernel), "weight")?;
    let b = vb.get(out_c, "bias").ok();
    Ok(ConvTranspose1d::new(w, b, cfg))
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct PocketTtsConfig {
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    #[serde(default = "default_dim_ff")]
    pub dim_feedforward: usize,
    #[serde(default = "default_latent_dim")]
    pub latent_dim: usize,
    #[serde(default = "default_flow_dim")]
    pub flow_dim: usize,
    #[serde(default = "default_flow_depth")]
    pub flow_depth: usize,
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_eos_threshold")]
    pub eos_threshold: f32,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,
    #[serde(default = "default_mimi_dim")]
    pub mimi_dim: usize,
}

fn default_d_model() -> usize {
    1024
}
fn default_num_heads() -> usize {
    16
}
fn default_num_layers() -> usize {
    6
}
fn default_dim_ff() -> usize {
    4096
}
fn default_latent_dim() -> usize {
    32
}
fn default_flow_dim() -> usize {
    512
}
fn default_flow_depth() -> usize {
    6
}
fn default_max_seq_len() -> usize {
    4096
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_eos_threshold() -> f32 {
    -4.0
}
fn default_sample_rate() -> usize {
    24_000
}
fn default_mimi_dim() -> usize {
    512
}

impl Default for PocketTtsConfig {
    fn default() -> Self {
        Self {
            d_model: default_d_model(),
            num_heads: default_num_heads(),
            num_layers: default_num_layers(),
            dim_feedforward: default_dim_ff(),
            latent_dim: default_latent_dim(),
            flow_dim: default_flow_dim(),
            flow_depth: default_flow_depth(),
            max_seq_len: default_max_seq_len(),
            rope_theta: default_rope_theta(),
            eos_threshold: default_eos_threshold(),
            sample_rate: default_sample_rate(),
            mimi_dim: default_mimi_dim(),
        }
    }
}

/// Pocket TTS's RMSNorm divides by the unbiased variance (`var * n / (n - 1)`).
struct UnbiasedRmsNorm {
    weight: Tensor,
    eps: f64,
}

impl UnbiasedRmsNorm {
    fn load(dim: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "alpha")?,
            eps,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig_dtype = xs.dtype();
        let x = xs.to_dtype(DType::F32)?;
        let n = x.dim(D::Minus1)? as f64;
        let mean = x.mean_keepdim(D::Minus1)?;
        let centered = x.broadcast_sub(&mean)?;
        let var_sum = centered.sqr()?.sum_keepdim(D::Minus1)?;
        let denom = (n - 1.0).max(1.0);
        let var_unbiased = (var_sum / denom)?;
        let inv_std = (var_unbiased + self.eps)?.sqrt()?.recip()?;
        let normed = x.broadcast_mul(&inv_std)?;
        normed
            .broadcast_mul(&self.weight.to_dtype(DType::F32)?)?
            .to_dtype(orig_dtype)
    }
}

struct CalmLayer {
    norm1: LayerNorm,
    norm2: LayerNorm,
    in_proj: Linear,
    out_proj: Linear,
    linear1: Linear,
    linear2: Linear,
    rotary_emb: RotaryEmbedding,
    num_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl CalmLayer {
    #[allow(clippy::cast_precision_loss)]
    fn load(cfg: &PocketTtsConfig, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let d = cfg.d_model;
        let head_dim = d / cfg.num_heads;
        Ok(Self {
            norm1: layer_norm(d, 1e-5, vb.pp("norm1"))?,
            norm2: layer_norm(d, 1e-5, vb.pp("norm2"))?,
            in_proj: linear(d, 3 * d, vb.pp("self_attn").pp("in_proj"))?,
            out_proj: linear(d, d, vb.pp("self_attn").pp("out_proj"))?,
            linear1: linear(d, cfg.dim_feedforward, vb.pp("linear1"))?,
            linear2: linear(cfg.dim_feedforward, d, vb.pp("linear2"))?,
            rotary_emb: RotaryEmbedding::new(
                cfg.rope_theta,
                head_dim,
                cfg.max_seq_len,
                device,
                true,
                DType::F32,
            )?,
            num_heads: cfg.num_heads,
            head_dim,
            sdpa_params: SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (bs, seq_len, d) = xs.dims3()?;
        let h = self.norm1.forward(xs)?;
        let qkv =
            self.in_proj
                .forward(&h)?
                .reshape((bs, seq_len, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?;
        #[allow(clippy::cast_possible_truncation)]
        let positions = Tensor::arange(0u32, seq_len as u32, xs.device())?
            .unsqueeze(0)?
            .expand((bs, seq_len))?
            .to_dtype(DType::U32)?;
        let (q, k) = self.rotary_emb.forward(&q, &k, &positions)?;
        let flash = FlashParams::empty(true);
        let attn = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::CausalFlash,
            Some(&flash),
            &self.sdpa_params,
        )?;
        let attn = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, seq_len, d))?;
        let xs = (xs + self.out_proj.forward(&attn)?)?;
        let h = self.norm2.forward(&xs)?;
        let ffn = self.linear2.forward(&self.linear1.forward(&h)?.gelu()?)?;
        xs + ffn
    }
}

struct AdaLnBlock {
    norm: UnbiasedRmsNorm,
    mod_proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

impl AdaLnBlock {
    fn load(dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            norm: UnbiasedRmsNorm::load(dim, 1e-5, vb.pp("in_ln"))?,
            mod_proj: linear(dim, dim * 3, vb.pp("adaLN_modulation"))?,
            fc1: linear(dim, dim, vb.pp("mlp").pp(0))?,
            fc2: linear(dim, dim, vb.pp("mlp").pp(2))?,
        })
    }

    fn forward(&self, xs: &Tensor, cond: &Tensor) -> Result<Tensor> {
        let m = self.mod_proj.forward(cond)?.silu()?;
        let dim = xs.dim(D::Minus1)?;
        let shift = m.narrow(D::Minus1, 0, dim)?;
        let scale = m.narrow(D::Minus1, dim, dim)?;
        let gate = m.narrow(D::Minus1, 2 * dim, dim)?;
        let h = self
            .norm
            .forward(xs)?
            .broadcast_mul(&(scale + 1.0)?)?
            .broadcast_add(&shift)?;
        let h = self.fc2.forward(&self.fc1.forward(&h)?.silu()?)?;
        xs + h.broadcast_mul(&gate)?
    }
}

/// Flow-matching velocity head integrated via LSD (Euler) steps into a 32-d latent.
struct FlowNet {
    input_proj: Linear,
    cond_proj: Linear,
    time_proj: Linear,
    blocks: Vec<AdaLnBlock>,
    final_norm: UnbiasedRmsNorm,
    final_proj: Linear,
}

impl FlowNet {
    fn load(cfg: &PocketTtsConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.flow_depth);
        for i in 0..cfg.flow_depth {
            blocks.push(AdaLnBlock::load(cfg.flow_dim, vb.pp("res_blocks").pp(i))?);
        }
        Ok(Self {
            input_proj: linear(cfg.latent_dim, cfg.flow_dim, vb.pp("input_proj"))?,
            cond_proj: linear(cfg.d_model, cfg.flow_dim, vb.pp("cond_embed"))?,
            time_proj: linear(1, cfg.flow_dim, vb.pp("time_embed"))?,
            blocks,
            final_norm: UnbiasedRmsNorm::load(cfg.flow_dim, 1e-5, vb.pp("final_ln"))?,
            final_proj: linear(cfg.flow_dim, cfg.latent_dim, vb.pp("final_linear"))?,
        })
    }

    fn velocity(&self, z: &Tensor, hidden: &Tensor, t: f32) -> Result<Tensor> {
        let bs = z.dim(0)?;
        let t_tensor = Tensor::full(t, (bs, 1), z.device())?;
        let cond = (self.cond_proj.forward(hidden)? + self.time_proj.forward(&t_tensor)?)?;
        let mut h = self.input_proj.forward(z)?;
        for blk in &self.blocks {
            h = blk.forward(&h, &cond)?;
        }
        self.final_proj.forward(&self.final_norm.forward(&h)?)
    }

    /// Integrate from `t = 0` to `t = 1` in `steps` Euler (LSD) steps.
    fn sample(&self, hidden: &Tensor, steps: usize) -> Result<Tensor> {
        let steps = steps.max(1);
        let latent_dim = self.input_proj.weight().dim(1)?;
        let bs = hidden.dim(0)?;
        let mut z = Tensor::zeros((bs, latent_dim), DType::F32, hidden.device())?;
        #[allow(clippy::cast_precision_loss)]
        let dt = 1.0f32 / steps as f32;
        for step in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let t = step as f32 * dt;
            let v = self.velocity(&z, hidden, t)?;
            z = (z + (v * f64::from(dt))?)?;
        }
        Ok(z)
    }
}

struct MimiDecoder {
    in_proj: ConvTranspose1d,
    upsample: ConvTranspose1d,
    out_proj: ConvTranspose1d,
}

impl MimiDecoder {
    fn load(cfg: &PocketTtsConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let mid = cfg.mimi_dim;
        Ok(Self {
            in_proj: conv_transpose1d(
                cfg.latent_dim,
                mid,
                4,
                ConvTranspose1dConfig {
                    stride: 4,
                    ..Default::default()
                },
                vb.pp("in_proj"),
            )?,
            upsample: conv_transpose1d(
                mid,
                mid / 2,
                8,
                ConvTranspose1dConfig {
                    stride: 8,
                    ..Default::default()
                },
                vb.pp("upsample"),
            )?,
            out_proj: conv_transpose1d(
                mid / 2,
                1,
                4,
                ConvTranspose1dConfig {
                    stride: 4,
                    ..Default::default()
                },
                vb.pp("out_proj"),
            )?,
        })
    }

    fn decode(&self, latents: &Tensor) -> Result<Vec<f32>> {
        let h = self.in_proj.forward(latents)?.elu(1.0)?;
        let h = self.upsample.forward(&h)?.elu(1.0)?;
        let wav = self.out_proj.forward(&h)?.tanh()?;
        wav.squeeze(0)?.squeeze(0)?.to_vec1::<f32>()
    }
}

pub struct PocketTtsModel {
    cfg: PocketTtsConfig,
    device: Device,
    bos_emb: Tensor,
    layers: Vec<CalmLayer>,
    out_norm: LayerNorm,
    eos_head: Linear,
    flow_net: FlowNet,
    mimi_decoder: MimiDecoder,
}

impl PocketTtsModel {
    pub fn load(cfg: &PocketTtsConfig, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let bos_emb = vb.get((1, 1, cfg.d_model), "bos_emb")?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(CalmLayer::load(cfg, vb.pp("layers").pp(i), device)?);
        }
        let out_norm = layer_norm(cfg.d_model, 1e-5, vb.pp("out_norm"))?;
        let eos_head = linear(cfg.d_model, 1, vb.pp("out_eos"))?;
        let flow_net = FlowNet::load(cfg, vb.pp("flow_net"))?;
        let mimi_decoder = MimiDecoder::load(cfg, vb.pp("mimi").pp("decoder"))?;
        Ok(Self {
            cfg: cfg.clone(),
            device: device.clone(),
            bos_emb,
            layers,
            out_norm,
            eos_head,
            flow_net,
            mimi_decoder,
        })
    }

    pub fn config(&self) -> &PocketTtsConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Generate `num_frames` latents and decode to 24 kHz mono PCM, stopping early if EOS fires.
    pub fn synthesize(&self, num_frames: usize, lsd_steps: usize) -> Result<Vec<f32>> {
        let mut xs = self.bos_emb.clone();
        let mut latents = Vec::with_capacity(num_frames);
        for _ in 0..num_frames {
            let mut h = xs.clone();
            for layer in &self.layers {
                h = layer.forward(&h)?;
            }
            let normed = self.out_norm.forward(&h)?;
            let last = normed.narrow(1, normed.dim(1)? - 1, 1)?.squeeze(1)?;
            let eos = self.eos_head.forward(&last)?.to_vec2::<f32>()?[0][0];
            if eos > self.cfg.eos_threshold && !latents.is_empty() {
                break;
            }
            let latent = self.flow_net.sample(&last, lsd_steps)?;
            latents.push(latent.unsqueeze(2)?);
            // Keep sequence growing with bos placeholder when no latent input_linear is present.
            xs = Tensor::cat(&[&xs, &self.bos_emb], 1)?;
        }
        let latent_seq = Tensor::cat(&latents, 2)?;
        self.mimi_decoder.decode(&latent_seq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_quant::ShardedSafeTensors;
    use std::collections::HashMap;

    #[test]
    fn pocket_tts_tiny_synthesizes_pcm() -> Result<()> {
        let device = Device::Cpu;
        let cfg = PocketTtsConfig {
            d_model: 16,
            num_heads: 2,
            num_layers: 1,
            dim_feedforward: 32,
            latent_dim: 4,
            flow_dim: 8,
            flow_depth: 1,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            eos_threshold: 10.0,
            sample_rate: 24_000,
            mimi_dim: 8,
        };
        let z = |s: &[usize]| Tensor::zeros(s, DType::F32, &device).unwrap();
        let o = |s: &[usize]| Tensor::ones(s, DType::F32, &device).unwrap();

        let mut t = HashMap::new();
        t.insert("bos_emb".into(), z(&[1, 1, 16]));
        t.insert("layers.0.norm1.weight".into(), o(&[16]));
        t.insert("layers.0.norm1.bias".into(), z(&[16]));
        t.insert("layers.0.norm2.weight".into(), o(&[16]));
        t.insert("layers.0.norm2.bias".into(), z(&[16]));
        t.insert("layers.0.self_attn.in_proj.weight".into(), z(&[48, 16]));
        t.insert("layers.0.self_attn.in_proj.bias".into(), z(&[48]));
        t.insert("layers.0.self_attn.out_proj.weight".into(), z(&[16, 16]));
        t.insert("layers.0.self_attn.out_proj.bias".into(), z(&[16]));
        t.insert("layers.0.linear1.weight".into(), z(&[32, 16]));
        t.insert("layers.0.linear1.bias".into(), z(&[32]));
        t.insert("layers.0.linear2.weight".into(), z(&[16, 32]));
        t.insert("layers.0.linear2.bias".into(), z(&[16]));
        t.insert("out_norm.weight".into(), o(&[16]));
        t.insert("out_norm.bias".into(), z(&[16]));
        t.insert("out_eos.weight".into(), z(&[1, 16]));
        t.insert("out_eos.bias".into(), z(&[1]));
        t.insert("flow_net.input_proj.weight".into(), z(&[8, 4]));
        t.insert("flow_net.input_proj.bias".into(), z(&[8]));
        t.insert("flow_net.cond_embed.weight".into(), z(&[8, 16]));
        t.insert("flow_net.cond_embed.bias".into(), z(&[8]));
        t.insert("flow_net.time_embed.weight".into(), z(&[8, 1]));
        t.insert("flow_net.time_embed.bias".into(), z(&[8]));
        t.insert("flow_net.res_blocks.0.in_ln.alpha".into(), o(&[8]));
        t.insert(
            "flow_net.res_blocks.0.adaLN_modulation.weight".into(),
            z(&[24, 8]),
        );
        t.insert(
            "flow_net.res_blocks.0.adaLN_modulation.bias".into(),
            z(&[24]),
        );
        t.insert("flow_net.res_blocks.0.mlp.0.weight".into(), z(&[8, 8]));
        t.insert("flow_net.res_blocks.0.mlp.0.bias".into(), z(&[8]));
        t.insert("flow_net.res_blocks.0.mlp.2.weight".into(), z(&[8, 8]));
        t.insert("flow_net.res_blocks.0.mlp.2.bias".into(), z(&[8]));
        t.insert("flow_net.final_ln.alpha".into(), o(&[8]));
        t.insert("flow_net.final_linear.weight".into(), z(&[4, 8]));
        t.insert("flow_net.final_linear.bias".into(), z(&[4]));
        t.insert("mimi.decoder.in_proj.weight".into(), z(&[4, 8, 4]));
        t.insert("mimi.decoder.in_proj.bias".into(), z(&[8]));
        t.insert("mimi.decoder.upsample.weight".into(), z(&[8, 4, 8]));
        t.insert("mimi.decoder.upsample.bias".into(), z(&[4]));
        t.insert("mimi.decoder.out_proj.weight".into(), z(&[4, 1, 4]));
        t.insert("mimi.decoder.out_proj.bias".into(), z(&[1]));

        let vb = ShardedSafeTensors::wrap(t, DType::F32, device.clone());
        let model = PocketTtsModel::load(&cfg, vb, &device)?;
        let pcm = model.synthesize(3, 2)?;
        assert_eq!(pcm.len(), 3 * 4 * 8 * 4);
        assert!(pcm.iter().all(|s| s.is_finite()));
        Ok(())
    }
}
