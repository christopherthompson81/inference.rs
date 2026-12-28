//! Tencent Hy4-flash (`HYV4FlashForCausalLM`): Hy4 iHC, gated MLA and attention sinks with
//! hybrid sparse/sliding-window MLA layers over one latent geometry, sandwich norms, latent routed
//! MoE with clamped SwiGLU, a k-pool compressed DSA indexer, and optional Engram n-gram layers.

use std::collections::HashMap;
use std::sync::Arc;

use inference_nn::{
    decoder::{LayerActs, MtpPlace, MtpSpec, NormNames, OutputGate, PreLayerHook},
    dsa::{DsaConfig, DsaNames},
    layers::{Activation, DeepSeekV2RopeScaling},
    mhc::{StreamHead, StreamMixing, StreamSpec},
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
};
use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    deepseek_family::{
        FamilyConfig, FamilyModel, MlaAttention, MlaConfig, MoeSpec, O_PROJ, PreHookFactory,
        SharedExpert, VALUE_GATE, WindowedLayers, mla_softmax_scale, new_family_model_with_extras,
    },
    hy4_flash_engram::{
        Hy4FlashEngramLayer, Hy4FlashEngramSpec, load_engram_hash, parse_layer_primes,
    },
    moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring},
    serde_default_fn,
};

const LABEL: &str = "Hy4-flash";
const DENSE_MLP: &str = "dense";
const SLIDING_ATTENTION: &str = "sliding_attention";
const ELEMENTWISE_GATE: &str = "elementwise";
const DEFAULT_ROPE: &str = "default";

const MTP: MtpSpec = MtpSpec {
    place: MtpPlace::Numbered("mtp_layers"),
    final_norm: Some("final_layernorm"),
    mask_first_position: true,
    ..MtpSpec::DEEPSEEK
};

pub const HY4_FLASH_NORM_NAMES: NormNames = NormNames {
    input: Some("input_layernorm"),
    pre_ffn: Some("post_attention_layernorm"),
    post_attn: Some("self_attn.post_proj_norm"),
    post_ffn: Some("mlp.post_fc2_norm|mlp.combine_output_norm"),
    last: "norm",
};

serde_default_fn!(usize, one, 1);
serde_default_fn!(usize, default_hc_mult, 4);
serde_default_fn!(f64, default_hc_eps, 1e-6);
serde_default_fn!(f64, default_hc_magnitude, 2.0);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(usize, default_kpool_ratio, 4);
serde_default_fn!(String, default_gating, ELEMENTWISE_GATE.to_string());
serde_default_fn!(Activation, default_act, Activation::Silu);
serde_default_fn!(bool, yes, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct LayerRopeParameters {
    pub rope_theta: f32,
    pub rope_type: Option<String>,
    pub mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    pub mrope_interleaved: bool,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub swa_num_attention_heads: usize,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_parameters: HashMap<String, LayerRopeParameters>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,

    pub layer_types: Vec<String>,
    pub sliding_window: usize,
    #[serde(default = "yes")]
    pub sandwich_norm: bool,

    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "yes")]
    pub gated_mla: bool,
    #[serde(default = "default_gating")]
    pub gating_type: String,
    #[serde(default = "yes")]
    pub learnable_sink: bool,

    #[serde(default = "yes")]
    pub use_dsa: bool,
    #[serde(default = "yes")]
    pub use_compressed_indexer: bool,
    #[serde(default = "default_kpool_ratio")]
    pub compressed_indexer_compress_ratio: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,

    #[serde(default = "yes")]
    pub enable_ihc: bool,
    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f64,
    #[serde(default = "default_hc_magnitude")]
    pub hc_magnitude: f64,

    #[serde(alias = "num_local_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "one")]
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub routed_expert_hidden_size: Option<usize>,
    pub routed_scaling_factor: f64,
    #[serde(default = "yes")]
    pub norm_topk_prob: bool,
    #[serde(default = "one")]
    pub n_group: usize,
    #[serde(default = "one")]
    pub topk_group: usize,
    pub mlp_layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub first_k_dense_replace: Option<usize>,
    /// The routed experts' bound on both halves of their GLU; 0 for none.
    #[serde(default)]
    pub swiglu_limit: f64,

    // Optional Engram fields
    #[serde(default = "yes")]
    pub engram_enable: bool,
    #[serde(default)]
    pub engram_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub engram_max_ngram_size: Option<usize>,
    #[serde(default)]
    pub engram_n_head_per_ngram: Option<usize>,
    #[serde(default)]
    pub engram_n_embed_per_ngram: Option<usize>,
    #[serde(default)]
    pub engram_pad_id: Option<usize>,
    #[serde(default)]
    pub engram_seed: u64,
    #[serde(default)]
    pub engram_layer_head_vocab_sizes: Option<HashMap<String, Vec<Vec<u64>>>>,
    // GGUF-populated Engram metadata (0-based layers, precomputed multipliers/offsets/token_map)
    #[serde(default, rename = "_engram_gguf_multipliers")]
    pub engram_gguf_multipliers: Option<Vec<u64>>,
    #[serde(default, rename = "_engram_gguf_offsets")]
    pub engram_gguf_offsets: Option<Vec<u64>>,
    #[serde(default, rename = "_engram_gguf_token_map")]
    pub engram_gguf_token_map: Option<Vec<i64>>,
    #[serde(default)]
    pub image_token_id: Option<u32>,

    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    /// Parses either a flat `HYV4FlashForCausalLM` config or a nested `HYV4FlashForConditionalGeneration` config.
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        let mut root: serde_json::Value = serde_json::from_str(json)?;
        let target = if let Some(text) = root.get("text_config").and_then(|v| v.as_object()) {
            let mut merged = text.clone();
            for key in [
                "quantization_config",
                "tie_word_embeddings",
                "_inference_mtp",
                "image_token_id",
            ] {
                if !merged.contains_key(key)
                    && let Some(val) = root.get(key)
                    && !val.is_null()
                {
                    merged.insert(key.to_string(), val.clone());
                }
            }
            serde_json::Value::Object(merged)
        } else {
            root.take()
        };
        inference_json::from_value(&target).map_err(serde::de::Error::custom)
    }

    pub fn mtp_layers(&self) -> usize {
        usize::from(self.mtp && self.num_nextn_predict_layers > 0)
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn dense_layers(&self) -> usize {
        if let Some(types) = &self.mlp_layer_types {
            types.iter().take_while(|kind| *kind == DENSE_MLP).count()
        } else {
            self.first_k_dense_replace.unwrap_or(1)
        }
    }

    /// `true` for sliding-window layers, `false` for sparse layers (including any MTP draft layer).
    pub fn is_swa_layers(&self) -> Vec<bool> {
        (0..self.num_hidden_layers)
            .map(|i| {
                self.layer_types
                    .get(i)
                    .is_some_and(|t| t == SLIDING_ATTENTION)
            })
            .chain(std::iter::repeat_n(false, self.mtp_layers()))
            .collect()
    }

    /// Sparse layers own a k-pool compressed indexer; sliding-window layers do not.
    pub fn full_indexers(&self) -> Vec<bool> {
        self.is_swa_layers().into_iter().map(|swa| !swa).collect()
    }

    pub fn sparse_rope(&self) -> Result<&LayerRopeParameters> {
        self.rope_parameters
            .get("deepseek_sparse_attention")
            .or_else(|| self.rope_parameters.get("sparse_attention"))
            .ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "{LABEL} needs rope_parameters for sparse_attention or deepseek_sparse_attention"
                ))
            })
    }

    pub fn sliding_rope(&self) -> Result<&LayerRopeParameters> {
        self.rope_parameters.get(SLIDING_ATTENTION).ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "{LABEL} needs rope_parameters for sliding_attention"
            ))
        })
    }

    pub fn mrope_sections(&self) -> Result<Option<[usize; 3]>> {
        let sparse = self.sparse_rope()?;
        let Some(sec) = &sparse.mrope_section else {
            return Ok(None);
        };
        if !sparse.mrope_interleaved {
            inference_tensor::bail!("{LABEL} expects mrope_interleaved = true");
        }
        if sec.len() != 3 || 2 * sec.iter().sum::<usize>() != self.qk_rope_head_dim {
            inference_tensor::bail!(
                "{LABEL} mrope_section {sec:?} must have 3 elements summing to qk_rope_head_dim/2"
            );
        }
        Ok(Some([sec[0], sec[1], sec[2]]))
    }

    pub fn dsa(&self) -> DsaConfig {
        DsaConfig {
            index_n_heads: self.index_n_heads,
            index_head_dim: self.index_head_dim,
            index_topk: self.index_topk,
            qk_rope_head_dim: self.qk_rope_head_dim,
            interleaved_rope: true,
            index_kpool: self.compressed_indexer_compress_ratio,
            index_kpool_always_select_tail: true,
            norm_eps: self.rms_norm_eps,
            rope_last: true,
            k_norm_rms: true,
            kpool_post_norm_rope: true,
            names: DsaNames::HY4_FLASH,
        }
    }

    pub fn engram_spec(&self) -> Result<Option<Hy4FlashEngramSpec>> {
        if !self.engram_enable {
            return Ok(None);
        }
        let Some(raw_ids) = &self.engram_layer_ids else {
            return Ok(None);
        };
        if raw_ids.is_empty() {
            return Ok(None);
        }
        let mut ids_1based = raw_ids.clone();
        ids_1based.sort_unstable();
        for &id in &ids_1based {
            if id == 0 || id > self.num_hidden_layers {
                inference_tensor::bail!(
                    "{LABEL} engram_layer_ids has {id}, outside 1..={}",
                    self.num_hidden_layers
                );
            }
        }
        let max_ngram_size = self.engram_max_ngram_size.unwrap_or(3);
        let heads_per_ngram = self.engram_n_head_per_ngram.unwrap_or(8);
        let embed_per_ngram = self.engram_n_embed_per_ngram.ok_or_else(|| {
            inference_tensor::Error::msg(format!("{LABEL} Engram needs engram_n_embed_per_ngram"))
        })?;
        if !embed_per_ngram.is_multiple_of(heads_per_ngram) {
            inference_tensor::bail!(
                "{LABEL} engram_n_embed_per_ngram ({embed_per_ngram}) must be a multiple of engram_n_head_per_ngram ({heads_per_ngram})"
            );
        }
        let head_dim = embed_per_ngram / heads_per_ngram;
        let pad_id = self.engram_pad_id.ok_or_else(|| {
            inference_tensor::Error::msg(format!("{LABEL} Engram needs engram_pad_id"))
        })?;
        let raw_primes = self.engram_layer_head_vocab_sizes.as_ref().ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "{LABEL} Engram needs engram_layer_head_vocab_sizes"
            ))
        })?;
        let layer_primes =
            parse_layer_primes(&ids_1based, raw_primes, max_ngram_size, heads_per_ngram)?;
        let layer_ids = ids_1based.into_iter().map(|i| i - 1).collect();
        Ok(Some(Hy4FlashEngramSpec {
            layer_ids,
            max_ngram_size,
            heads_per_ngram,
            head_dim,
            pad_id,
            image_token_id: self.image_token_id,
            seed: self.engram_seed,
            vocab_size: self.vocab_size,
            layer_primes,
            gguf_multipliers: self.engram_gguf_multipliers.clone(),
            gguf_offsets: self.engram_gguf_offsets.clone(),
            gguf_token_map: self.engram_gguf_token_map.clone(),
        }))
    }

    fn check(&self) -> Result<()> {
        if self.layer_types.len() < self.num_hidden_layers {
            inference_tensor::bail!("{LABEL} needs a layer_types entry per layer");
        }
        let swa = self.is_swa_layers();
        if !swa[..self.num_hidden_layers].iter().any(|&x| x)
            || swa[..self.num_hidden_layers].iter().all(|&x| x)
        {
            inference_tensor::bail!(
                "{LABEL} expects a mix of sparse and sliding-window attention layers"
            );
        }
        if !self.enable_ihc || !self.sandwich_norm || self.gating_type != ELEMENTWISE_GATE {
            inference_tensor::bail!(
                "{LABEL} requires enable_ihc, sandwich_norm, and elementwise output gating"
            );
        }
        for rope in [self.sparse_rope()?, self.sliding_rope()?] {
            match rope.rope_type.as_deref() {
                None | Some(DEFAULT_ROPE) => {}
                Some(kind) => inference_tensor::bail!("{LABEL} has no `{kind}` RoPE"),
            }
        }
        Ok(())
    }

    fn layer_acts(&self) -> Vec<LayerActs> {
        if self.swiglu_limit <= 0.0 {
            return Vec::new();
        }
        let acts = LayerActs {
            experts: Activation::silu_of_clamped(self.swiglu_limit),
            mlp: self.hidden_act,
        };
        vec![acts; self.num_hidden_layers + self.mtp_layers()]
    }

    pub fn family(&self) -> Result<FamilyConfig<MlaConfig>> {
        self.check()?;
        let sparse_rope = self.sparse_rope()?;
        let sliding_rope = self.sliding_rope()?;
        let rope_scaling = self
            .mrope_sections()?
            .map(|sections| DeepSeekV2RopeScaling::MropeInterleaved { sections });
        let streams = Some(StreamSpec {
            count: self.hc_mult,
            mixing: StreamMixing::Independent {
                magnitude: self.hc_magnitude,
            },
            eps: self.hc_eps,
            attn: ["hc_attn_layer", "hc_pre"],
            ffn: ["hc_mlp_layer", "hc_pre"],
            param: "hc",
            head: StreamHead::Learned {
                module: "hc_head",
                param: "hc_head",
            },
        });
        let moe = Some(MoeSpec {
            n_routed_experts: self.n_routed_experts,
            num_experts_per_tok: Some(self.num_experts_per_tok),
            moe_intermediate_size: self.moe_intermediate_size,
            first_k_dense_replace: self.dense_layers(),
            moe_layer_freq: None,
            shared_expert: (self.n_shared_experts > 0).then_some(SharedExpert::Sharded(
                self.moe_intermediate_size * self.n_shared_experts,
            )),
            router: GroupedRouterConfig {
                scoring: RouterScoring::Sigmoid,
                method: RouterMethod::NoAuxTc,
                n_group: self.n_group,
                topk_group: self.topk_group,
                routed_scaling_factor: self.routed_scaling_factor,
                renorm: RouterRenorm::TopkProb {
                    norm_topk_prob: self.norm_topk_prob,
                },
            },
            expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
            latent_hidden_size: self.routed_expert_hidden_size,
            selection_bias: crate::moe::CORRECTION_BIAS,
            layer_acts: self.layer_acts(),
        });
        let base_mla = MlaConfig {
            q_lora_rank: Some(self.q_lora_rank),
            kv_lora_rank: self.kv_lora_rank,
            qk_nope_head_dim: self.qk_nope_head_dim,
            qk_rope_head_dim: self.qk_rope_head_dim,
            v_head_dim: self.v_head_dim,
            attention_bias: self.attention_bias,
            softmax_scale: mla_softmax_scale(self.q_head_dim(), None),
            rope_theta: sparse_rope.rope_theta,
            rope_scaling: rope_scaling.clone(),
            half_split_rope: false,
            qk_norm_eps: None,
            dsa: (self.use_dsa && self.use_compressed_indexer).then(|| self.dsa()),
            dsa_full_layers: self.full_indexers(),
            output_gate: self.gated_mla.then_some(OutputGate {
                proj: "linear_gate",
                ..VALUE_GATE
            }),
            sinks: self.learnable_sink.then_some("learnable_sink_param"),
            rescaled_latents: false,
            rope_key_norm: false,
            attention_temperature: None,
            o_proj_name: O_PROJ,
            label: LABEL,
        };
        let swa_cfg = FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: self.mtp_layers(),
            num_attention_heads: self.swa_num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams,
            mtp_names: Some(MTP),
            hidden_act: self.hidden_act,
            quantization_config: self.quantization_config.clone(),
            moe: moe.clone(),
            window: Some(self.sliding_window),
            windowed: None,
            attn: MlaConfig {
                rope_theta: sliding_rope.rope_theta,
                dsa: None,
                dsa_full_layers: Vec::new(),
                ..base_mla.clone()
            },
        };
        Ok(FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: self.mtp_layers(),
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams,
            mtp_names: Some(MTP),
            hidden_act: self.hidden_act,
            quantization_config: self.quantization_config.clone(),
            moe,
            window: None,
            windowed: Some(WindowedLayers {
                layers: self.is_swa_layers(),
                cfg: Box::new(swa_cfg),
            }),
            attn: base_mla,
        })
    }
}

/// Loads a Hy4-flash text backbone (shared by `Hy4FlashLoader` and `Hy4FlashVl`).
pub fn load_text_model(
    cfg: &Config,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<FamilyModel<MlaAttention>> {
    let family = cfg.family()?;
    let pre_hook: Option<PreHookFactory> = if let Some(spec) = cfg.engram_spec()? {
        let hash = load_engram_hash(&spec, &vb.pp("model"))?;
        let hc = cfg.hc_mult;
        let hidden = cfg.hidden_size;
        let quant_cfg = cfg.quantization_config.clone();
        let vb_root = vb.clone();
        Some(Arc::new(move |load, vb_layer| {
            let vb_dev = load
                .mapper
                .set_device(load.layer_idx, vb_layer.clone(), false);
            let layer = Hy4FlashEngramLayer::load(
                &spec,
                hash.clone(),
                load.layer_idx,
                hc,
                hidden,
                &quant_cfg,
                &vb_dev,
                &vb_root,
                load.loading_isq,
            )?;
            Ok(layer.map(|l| Arc::new(l) as Arc<dyn PreLayerHook>))
        }))
    } else {
        None
    };
    new_family_model_with_extras::<MlaAttention>(
        &family,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
        HY4_FLASH_NORM_NAMES,
        pre_hook,
    )
}
