//! The pre-norm attention + gated-MLP decoder most text models share, built from a [`DecoderSpec`].
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{collections::HashMap, sync::Arc};

use inference_quant::{
    ColumnParallelLayer, QuantMethod, QuantMethodConfig, QuantizedConfig, ReplicatedLayer,
    RowParallelLayer, ShardedVarBuilder, StaticLoraConfig, UnquantLinear,
};
use inference_tensor::{
    D, DType, Device, DeviceLocation, Module, Result, Tensor,
    nn::{LayerNorm, LayerNormConfig, Linear},
};

use crate::{
    amoe::{AnyMoeBaseModelMixin, AnyMoeLoraTarget, MlpLayer},
    attention::{AttentionDispatch, AttentionMask, FlashParams, Sdpa, SdpaParams},
    device_map::{DeviceMappedMask, DeviceMapper},
    gdn::RecurrentBatchKind,
    joint_head::{JointHead, JointHeadConfig},
    kv_cache::{EitherCache, KvCache, NormalCache, NormalCacheType},
    layers::{
        Activation, CausalMasker, F32RmsNorm, FusedGateUpMlp, Gemma3RopeScalingConfig,
        Gemma3RopeSpec, Gemma3RotaryEmbedding, GemmaRmsNorm, GetFloatInfo, Llama3RopeConfig,
        Llama3RopeSpec, Llama3RotaryEmbedding, Mlp, PhiRopeConfig, PhiRotaryEmbedding, PlainMlp,
        Qwen2VLRotaryEmbedding, Qwen3VLRotaryEmbedding, RmsNorm, RopeSection, RotaryEmbedding,
        SectionedRotaryEmbedding, XIelu, YarnRopeConfig, embedding,
        embedding_with_legacy_tied_uqff, layer_norm, masker::CausalMaskConfig,
        masker::PastKvLenCache,
    },
    mhc::{HyperConnection, HyperHead, StreamHead, StreamSpec},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    moe::ExpertProjNames,
    option_head::{OptionHead, OptionHeadConfig},
    paged_attention::{
        AttentionImplementation, KvCacheLayout, ModelConfigMetadata, PagedAttention,
    },
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
    vision::token_experts::TokenExperts,
};

mod eagle3;
pub mod exaone4;
pub mod external;
mod gated_residual;
pub mod internlm;
mod latent_experts;
mod moe;
mod mtp;
mod mtp_planes;
mod output_gate;
pub mod qwen3_vl;
mod rope_parameters;
mod stream;
pub use stream::{BuildLayer, TextPlanes};
mod value_experts;

use crate::attention::AlibiBias;
pub use crate::attention::{Alibi, AlibiScaling};
pub use crate::ops::ExpertGroups;
pub use eagle3::{EAGLE3_TAPS, Eagle3Config, Eagle3Drafter, Eagle3Target};
pub use gated_residual::{BranchNames, GatedResidual, GatedResiduals};
pub use latent_experts::{LatentExpertsSpec, LatentNormsSpec};
pub(crate) use moe::EXPERTS;
pub use moe::{
    BLOCK_SPARSE_MOE, GroupExpertsSpec, MoeRouting, MoeSpec, RouterScore, RouterSpec,
    ScoredRouting, SelectionBias, SharedExpertSpec, SparseMoe,
};
pub use mtp::{MtpBlock, MtpHead, MtpHeadParts, MtpPlace, MtpSpec, StandardMtpBlock};
pub use mtp_planes::PlaneTables;
pub use output_gate::{GateAct, GateShape, LoadedGate, OutputGate};
pub use rope_parameters::{LayerRopeParameters, RopeParameters, RopeShape};
use value_experts::ValueExperts;
pub use value_experts::ValueExpertsSpec;

/// A layer's feed-forward, dense or routed, as most checkpoints name it.
pub const MLP: &str = "mlp";
/// The entries of a config's `layer_types`.
pub const FULL_ATTENTION: &str = "full_attention";
pub const SLIDING_ATTENTION: &str = "sliding_attention";
const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const MERGED_GATE_UP_CHUNKS: usize = 2;
const O_PROJ: &str = "o_proj";
pub(crate) const LM_HEAD: &str = "lm_head";
const EXL3_TRELLIS: &str = "trellis";
const WEIGHT: &str = "weight";
const COLUMN_LENGTH_EPS: f64 = 1e-7;
const ROW_LENGTH_MIN: f64 = 1e-12;
const HEAD_ROWS_AT_ONCE: usize = 8192;
// draft tokens per step when `--mtp-n-predict` names none; one MTP layer chained this deep stays well accepted
pub const DEFAULT_MTP_N_PREDICT: usize = 2;
/// The `vocab_size` of a stack fed embeddings alone: it loads no token table (DeepSeek-OCR-2's query encoder).
pub const EMBEDS_ONLY: usize = 0;
// With experts offloaded every verified token's missed experts run on the CPU; one draft ties or beats none on
// Qwen3.8-Flash-Next and two lose (qwen4exp investigation Runs 43 and 52)
pub const DEFAULT_MTP_N_PREDICT_OFFLOADED: usize = 1;
// Phi-3 GGUFs carry their LongRoPE factors as tensors
/// The LongRoPE factors a GGUF stores as tensors, short then long.
pub const PHI_ROPE_FACTORS: (&str, &str) =
    ("rope_factors_short.weight", "rope_factors_long.weight");
// Llama 3 checkpoints may carry per-frequency rope factors under this name
const ROPE_FREQS: &str = "rope_freqs.weight";
const HEAD_NORMS: &str = "norms";

const AMOE_LORA_TARGETS: &[AnyMoeLoraTarget] = &[
    AnyMoeLoraTarget::up("gate_proj"),
    AnyMoeLoraTarget::up("up_proj"),
    AnyMoeLoraTarget::down("down_proj"),
];
const AMOE_MERGED_LORA_TARGETS: &[AnyMoeLoraTarget] = &[
    AnyMoeLoraTarget {
        name: "gate_up_proj",
        shape: |hidden, intermediate| (hidden, 2 * intermediate),
    },
    AnyMoeLoraTarget::down("down_proj"),
];

/// How the stack's RoPE tables are built.
#[derive(Clone, Debug)]
pub enum RopeKind {
    Default {
        theta: f32,
    },
    /// RoPE over the first `rotary_dim` features of each head; `is_gpt_neox` overrides the loader's pairing.
    Partial {
        theta: f32,
        rotary_dim: usize,
        is_gpt_neox: Option<bool>,
    },
    /// The `rotary_dim / 2` fastest pairs of a rotation over the whole head, the others left alone (K2 Horizon).
    FastestPairs {
        theta: f32,
        rotary_dim: usize,
    },
    /// [`Self::Partial`] with Llama 3's scaling (Step-3.5's full-attention layers).
    PartialLlama3 {
        theta: f32,
        rotary_dim: usize,
        scaling: Option<Llama3RopeConfig>,
    },
    /// Llama 3 or linear scaling, with the checkpoint's `rope_freqs.weight` factors when it has them.
    Llama3 {
        theta: f32,
        scaling: Option<Llama3RopeConfig>,
    },
    Yarn(YarnRopeConfig),
    /// Gemma 3's RoPE: frequencies in f64, with optional linear scaling.
    Gemma3 {
        theta: f64,
        scaling: Option<Gemma3RopeScalingConfig>,
    },
    /// Phi's LongRoPE, switching to its long factors once a sequence outgrows the original context.
    Phi(PhiRopeConfig),
    /// M-RoPE, a `sections` entry for each position plane, chunked (Qwen2-VL, GLM-4V, HunyuanVL) or interleaved
    /// (Qwen3-VL); the model sets the tables.
    MRope {
        theta: f32,
        sections: Vec<usize>,
        interleaved: bool,
        /// Optional partial rotary width; defaults to `head_dim`.
        rotary_dim: Option<usize>,
        /// Optional pairing override for chunked M-RoPE; defaults to `is_gptx`.
        is_gpt_neox: Option<bool>,
    },
    /// A plane of positions and a base for each section of a head (SenseNova U1); the model sets the tables.
    Sectioned(Vec<RopeSection>),
}

impl Default for RopeKind {
    fn default() -> Self {
        Self::Default {
            theta: DEFAULT_ROPE_THETA,
        }
    }
}

/// How the checkpoint stores the `lm_head`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeadWeights {
    #[default]
    Stored,
    /// Unquantized even in a quantized checkpoint.
    Unquantized,
    /// To be divided by the length of each column (Ling 1).
    UnitColumns,
    /// To be divided by the length of each row (Baichuan 2).
    UnitRows,
}

/// The token embeddings' norm, named under the stack's prefix.
#[derive(Clone, Copy, Debug)]
pub struct EmbedNorm {
    pub kind: NormKind,
    pub name: &'static str,
}

fn unit_columns(weight: &Tensor) -> Result<Tensor> {
    let wide = weight.to_dtype(DType::F32)?;
    let lengths = (wide.sqr()?.sum_keepdim(0)?.sqrt()? + COLUMN_LENGTH_EPS)?;
    wide.broadcast_div(&lengths)?.to_dtype(weight.dtype())
}

fn unit_rows(weight: &Tensor) -> Result<Tensor> {
    let wide = weight.to_dtype(DType::F32)?;
    wide.broadcast_mul(&row_scales(&wide)?.unsqueeze(1)?)?
        .to_dtype(weight.dtype())
}

/// One over the length of each row, as PyTorch's `F.normalize` bounds it.
fn row_scales(rows: &Tensor) -> Result<Tensor> {
    let lengths = rows.to_dtype(DType::F32)?.sqr()?.sum(D::Minus1)?.sqrt()?;
    lengths.maximum(ROW_LENGTH_MIN)?.recip()
}

/// The same for a head whose weight stays as its file quantized it.
fn head_row_scales(head: &dyn QuantMethod, rows: usize) -> Result<Tensor> {
    let device = head.dtype_and_device().1;
    let scales = (0..rows)
        .step_by(HEAD_ROWS_AT_ONCE)
        .map(|start| {
            let end = rows.min(start + HEAD_ROWS_AT_ONCE);
            let ids = Tensor::arange(start as u32, end as u32, &device)?;
            row_scales(&head.embedding_forward(&ids, DType::F32)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&scales, 0)
}

/// The layer and final norms: RMS, Gemma's RMS over `1 + weight`, LayerNorm with or without a bias, or RMS in f32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormKind {
    #[default]
    Rms,
    Gemma,
    Layer,
    /// A LayerNorm whose stored weight has 1 added to it (`(1 + weight) * norm(x) + bias`, Nemotron).
    Layer1p,
    F32Rms,
    /// A LayerNorm with a weight and no bias (Cohere).
    LayerNoBias,
    /// A LayerNorm with no weight or bias (OLMo 1).
    LayerNoAffine,
    /// A LayerNorm of each head with that head's own weight and bias, for q and k alone (Chameleon).
    LayerPerHead,
    /// The same without the bias (Command R+).
    LayerPerHeadNoBias,
    /// An RMS norm of each run of `width` features, one weight over all of them (K2 Horizon).
    GroupedRms {
        width: usize,
    },
    /// An RMS norm with no weight (Muse Spark's q and k).
    RmsNoWeight,
    /// No norm, for a stack that ends without one (MiniMax-Music3's flow).
    Absent,
}

/// A layer's norm names; a sandwich adds post norms (Gemma 2, GLM4), no `pre_ffn` makes it parallel (Phi-2).
#[derive(Clone, Copy, Debug)]
pub struct NormNames {
    /// The norm before attention; `None` in a post-norm layer, which norms each sublayer's output instead (OLMo 2).
    pub input: Option<&'static str>,
    pub pre_ffn: Option<&'static str>,
    pub post_attn: Option<&'static str>,
    /// Optional `"dense|moe"` pair when dense and MoE layers name their post-FFN norm differently (Hy4-flash).
    pub post_ffn: Option<&'static str>,
    /// The stack's final norm, under the stack's prefix.
    pub last: &'static str,
}

impl NormNames {
    pub const PRE: Self = Self {
        input: Some("input_layernorm"),
        pre_ffn: Some("post_attention_layernorm"),
        post_attn: None,
        post_ffn: None,
        last: "norm",
    };
    /// Gemma 2's sandwich: a norm before and after each sublayer.
    pub const SANDWICH: Self = Self {
        input: Some("input_layernorm"),
        pre_ffn: Some("pre_feedforward_layernorm"),
        post_attn: Some("post_attention_layernorm"),
        post_ffn: Some("post_feedforward_layernorm"),
        last: "norm",
    };
    /// Post-norm layers: each sublayer's output normed before its residual add (OLMo 2, EXAONE 4).
    pub const POST: Self = Self {
        input: None,
        pre_ffn: None,
        post_attn: Some("post_attention_layernorm"),
        post_ffn: Some("post_feedforward_layernorm"),
        last: "norm",
    };

    fn resolve_post_ffn(self, is_moe: bool) -> Option<&'static str> {
        self.post_ffn.map(|name| match name.split_once('|') {
            Some((dense, moe)) => {
                if is_moe {
                    moe
                } else {
                    dense
                }
            }
            None => name,
        })
    }
}

impl Default for NormNames {
    fn default() -> Self {
        Self::PRE
    }
}

/// The modules' names in the checkpoint, where they are not Hugging Face's Llama layout (Qwen 1's `transformer.h`).
#[derive(Clone, Copy, Debug)]
pub struct ModuleNames {
    pub model: &'static str,
    pub embed_tokens: &'static str,
    pub layers: &'static str,
    pub self_attn: &'static str,
    /// The fused q/k/v projection, when [`DecoderSpec::fused_qkv`] is set.
    pub qkv_proj: &'static str,
    /// The dense MLP's directory, which with `self_attn` is empty where a layer holds its projections itself (LLaDA).
    pub ffn: &'static str,
    /// The dense gated MLP's projections.
    pub mlp: ExpertProjNames,
}

impl ModuleNames {
    pub const HF: Self = Self {
        model: "model",
        embed_tokens: "embed_tokens",
        layers: "layers",
        self_attn: "self_attn",
        qkv_proj: "qkv_proj",
        ffn: MLP,
        mlp: ExpertProjNames::DEFAULT,
    };
}

impl Default for ModuleNames {
    fn default() -> Self {
        Self::HF
    }
}

/// Per-head q/k norm under the given names, before RoPE (fused into it for RMS norms) or after it.
#[derive(Clone, Copy, Debug)]
pub enum QkNorm {
    BeforeRope {
        q: &'static str,
        k: &'static str,
    },
    AfterRope {
        q: &'static str,
        k: &'static str,
    },
    /// A norm of its own for each half of a head, before RoPE (SenseNova U1).
    HalvesBeforeRope {
        q: [&'static str; 2],
        k: [&'static str; 2],
    },
    /// One norm over the whole q and k projections, before the head split (OLMo 2, OLMoE).
    FullWidth {
        q: &'static str,
        k: &'static str,
    },
}

impl QkNorm {
    pub const BEFORE_ROPE: Self = Self::BeforeRope {
        q: "q_norm",
        k: "k_norm",
    };

    /// The names of q's norms and of k's.
    fn names(self) -> (Vec<&'static str>, Vec<&'static str>) {
        match self {
            Self::BeforeRope { q, k } | Self::AfterRope { q, k } | Self::FullWidth { q, k } => {
                (vec![q], vec![k])
            }
            Self::HalvesBeforeRope { q, k } => (q.to_vec(), k.to_vec()),
        }
    }
}

/// The feed-forward: a gated MLP, the same with `gate_up_proj` fused, or an ungated one.
#[derive(Clone, Copy, Debug, Default)]
pub enum MlpKind {
    #[default]
    Gated,
    /// A fused `gate_up_proj`, split into gate and up for tensor parallelism when the quantization allows.
    MergedGateUp,
    /// A fused `gate_up_proj` kept whole and replicated, one matmul for both halves.
    FusedGateUp,
    /// Up then down, named by the AnyMoE targets, which are those projections.
    Plain {
        projections: &'static [AnyMoeLoraTarget; 2],
        bias: bool,
    },
}

/// A layer's activations, where they are not the stack's `hidden_act`.
#[derive(Clone, Copy, Debug)]
pub struct LayerActs {
    pub experts: Activation,
    /// The dense MLP's, or the shared expert's.
    pub mlp: Activation,
}

/// Mistral's position-dependent query scaling, `1 + scale * ln(1 + floor(pos / floor_scale))`.
#[derive(Clone, Copy, Debug)]
pub struct AttentionTemperature {
    pub scale: f32,
    pub floor_scale: usize,
}

/// Beam's query scaling on the layers without RoPE, `(1 + (pos + 1) / length) ^ power`.
#[derive(Clone, Copy, Debug)]
pub struct NoRopeScale {
    pub power: f64,
    pub length: usize,
}

impl NoRopeScale {
    fn apply(self, q: &Tensor, positions: &Tensor) -> Result<Tensor> {
        let (b_sz, _, q_len, _) = q.dims4()?;
        let base = ((positions.to_dtype(DType::F32)? + 1.)? / self.length as f64)?;
        let scales = (((base + 1.)?.log()? * self.power)?.exp()?).reshape((b_sz, 1, q_len, 1))?;
        q.to_dtype(DType::F32)?
            .broadcast_mul(&scales)?
            .to_dtype(q.dtype())
    }
}

/// A decoder that scales what each sublayer adds, as MiniCPM does, written as one that does not: every layer norm divides
/// the hidden states' scale out again, so the embedding and the norms' eps can carry it.
#[derive(Clone, Copy, Debug)]
pub struct FoldedResiduals {
    pub embed_scale: f64,
    pub rms_norm_eps: f64,
}

impl FoldedResiduals {
    pub fn new(embed_scale: f64, residual_scale: f64, rms_norm_eps: f64) -> Self {
        Self {
            embed_scale: embed_scale / residual_scale,
            rms_norm_eps: rms_norm_eps / (residual_scale * residual_scale),
        }
    }
}

/// How often the stack's layers run, each pass with K/V of its own.
#[derive(Clone, Copy, Debug)]
pub struct LayerLoops {
    pub count: usize,
    /// The final norm ends every pass, not the last alone.
    pub norm_each: bool,
}

impl Default for LayerLoops {
    fn default() -> Self {
        Self {
            count: 1,
            norm_each: true,
        }
    }
}

/// A config's `layer_types` as [`DecoderSpec::layer_windows`].
pub fn windows_by_type(
    types: &[String],
    num_layers: usize,
    window: Option<usize>,
) -> Result<Vec<Option<usize>>> {
    if types.len() != num_layers {
        inference_tensor::bail!(
            "`layer_types` has {} entries for {num_layers} layers",
            types.len()
        );
    }
    let window = window.filter(|&window| window > 0);
    types
        .iter()
        .map(|kind| match (kind.as_str(), window) {
            (FULL_ATTENTION, _) => Ok(None),
            (SLIDING_ATTENTION, Some(window)) => Ok(Some(window)),
            (SLIDING_ATTENTION, None) => {
                inference_tensor::bail!("sliding layers need a `sliding_window`")
            }
            (other, _) => inference_tensor::bail!("unknown layer type `{other}`"),
        })
        .collect()
}

/// A learned score for each head on one more key, whose value is zero.
#[derive(Clone, Copy, Debug)]
pub struct SinkSpec {
    pub name: &'static str,
    /// The layers that have it: those attending in full, and the sliding ones.
    pub full: bool,
    pub sliding: bool,
}

/// A dense gated MLP run on `attn_out + residual` in parallel with a layer's MoE on `residual` (Snowflake Arctic).
#[derive(Clone, Copy, Debug)]
pub struct ResidualMlpSpec {
    pub name: &'static str,
    pub norm: &'static str,
    pub intermediate_size: usize,
    pub projections: ExpertProjNames,
}

/// Scalar gains on a layer's attention, MLP and embedding skip outputs (Talkie).
#[derive(Clone, Copy, Debug)]
pub struct LayerGainsSpec {
    pub attn: (&'static str, &'static str),
    pub mlp: (&'static str, &'static str),
    pub embed_skip: (&'static str, &'static str),
}

/// The shape and switches of one decoder stack; a model's config builds it.
#[derive(Clone, Debug, Default)]
pub struct DecoderSpec {
    pub vocab_size: usize,
    /// When smaller than `vocab_size`, `lm_head` projects to `output_vocab_size` and pads the tail.
    pub output_vocab_size: Option<usize>,
    pub hidden_size: usize,
    /// The token embedding's width, when not `hidden_size`: a stack fed projected embeddings (Qwen3-TTS's predictor).
    pub embed_dim: Option<usize>,
    /// The width q, k and v read, when not `hidden_size` (EAGLE-3's concatenated embedding and fused state).
    pub attention_input_size: Option<usize>,
    pub intermediate_size: usize,
    /// Per-layer dense MLP intermediate sizes (empty for uniform `intermediate_size`; `0` skips the FFN).
    pub layer_intermediate_sizes: Vec<usize>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    /// Per-layer query head counts (empty for uniform; `0` skips attention and its input norm).
    pub layer_heads: Vec<usize>,
    /// Per-layer K/V head counts (empty for uniform; `0` with `heads > 0` runs a single linear projection).
    pub layer_kv_heads: Vec<usize>,
    pub head_dim: usize,
    pub hidden_act: Activation,
    /// Each layer's activations (an MTP layer's after the stack's); a layer past the end takes `hidden_act`.
    pub layer_acts: Vec<LayerActs>,
    /// The eps of every norm, whatever its [`NormKind`].
    pub rms_norm_eps: f64,
    pub rope: RopeKind,
    /// The checkpoint's queries and keys rotate in adjacent pairs, not as two halves.
    pub adjacent_rope: bool,
    /// The checkpoint's RoPE uses `+sin` / `-sin` inverted relative to standard half-split RoPE (Talkie safetensors).
    pub inverse_rope: bool,
    pub max_position_embeddings: usize,
    pub qkv_bias: bool,
    /// q, k and v clamped to `[-clip, clip]` after their projections (OLMo 1).
    pub clip_qkv: Option<f64>,
    pub qk_norm: Option<QkNorm>,
    /// Per-head scalar gain `(module, tensor)` multiplying `q` after `qk_norm` (Talkie).
    pub q_head_gain: Option<(&'static str, &'static str)>,
    /// A weightless RMS norm of each head's output, before the gate and the output projection (Muse Spark).
    pub heads_norm: bool,
    /// Layers that skip RoPE (NoPE).
    pub no_rope_layers: Vec<usize>,
    pub no_rope_scale: Option<NoRopeScale>,
    /// ALiBi in place of RoPE.
    pub alibi: Option<Alibi>,
    /// The RoPE sliding layers take instead, as Gemma 3's local layers do.
    pub local_rope: Option<RopeKind>,
    /// A table of `max_position_embeddings` learned positions, by this name in the stack, added to the embeddings.
    pub learned_positions: Option<&'static str>,
    pub attention_temperature: Option<AttentionTemperature>,
    pub output_gate: Option<OutputGate>,
    /// The sliding layers' heads, where they have their own count (Laguna, Step-3.5).
    pub local_heads: Option<usize>,
    /// The sliding layers' K/V heads, where they have their own count (MiMo V2).
    pub local_kv_heads: Option<usize>,
    /// The sliding layers' `head_dim`, where it is their own (Domyn Edge).
    pub local_head_dim: Option<usize>,
    /// A value's width, where it is narrower than a query's and a key's `head_dim`.
    pub value_dim: Option<usize>,
    /// Multiplies the values.
    pub value_scale: Option<f64>,
    /// Per-layer scalar lambda under `self_attn` mixing token embeddings into V's input: `lerp(x0, attn_in, sigmoid(lambda))` (Ripple).
    pub value_res_lambda: Option<&'static str>,
    pub sinks: Option<SinkSpec>,
    /// Routed experts in place of `v_proj`, on the layers whose feed-forward routes over experts too.
    pub value_experts: Option<ValueExpertsSpec>,
    /// One entry per layer: the sliding window it attends over, or `None` for full attention.
    pub layer_windows: Vec<Option<usize>>,
    pub loops: LayerLoops,
    /// The windows spare each sequence's prompt: decode sees the whole prompt and the window's newest keys
    /// (Unlimited-OCR). Needs PagedAttention, whose decode rows carry the prompt lengths.
    pub window_keeps_prompt: bool,
    /// Every token of a prompt reads the whole prompt, which runs in one pass, keeps no K/V rows and is not decoded from.
    pub bidirectional_prompt: bool,
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
    /// An `auto` dtype is f32 on CUDA: the model loses accuracy in bf16.
    pub f32_by_default: bool,
    pub norm: NormKind,
    /// The final norm's kind, when not the layer norms'.
    pub last_norm_kind: Option<NormKind>,
    /// The q/k norms' kind, when not the layer norms'.
    pub qk_norm_kind: Option<NormKind>,
    /// The q norm's, when not the k norm's.
    pub q_norm_kind: Option<NormKind>,
    pub norm_names: NormNames,
    /// The feed-forward reads the layer's input through `pre_ffn`, not what the attention left (GPT-NeoX).
    pub parallel_residual: bool,
    pub module_names: ModuleNames,
    pub o_bias: bool,
    /// The attention output projection's name, when not `o_proj`.
    pub o_proj_name: Option<&'static str>,
    /// Linear-attention projection name when a layer has `heads > 0` and `kv_heads == 0` (DeciLM's `linear_attn`).
    pub linear_attn_name: Option<&'static str>,
    /// q, k and v come from one `qkv_proj`; it and the output projection are replicated, not split across ranks.
    pub fused_qkv: bool,
    /// The ranks an FP8 `qkv_proj` was saved over, each writing its rows of q, k and v together.
    pub qkv_ranks: Option<usize>,
    /// LoRAs merged into the replicated projections at load, as Phi-4MM's vision adapter is.
    pub static_loras: Option<HashMap<String, StaticLoraConfig>>,
    /// `tanh(scores / cap) * cap` on the attention scores.
    pub attn_softcap: Option<f32>,
    /// The attention score scale; `1 / sqrt(head_dim)` when unset.
    pub softmax_scale: Option<f32>,
    /// `tanh(logits / cap) * cap` on the output logits.
    pub final_logit_softcap: Option<f32>,
    /// Multiplies the token embeddings, as Gemma scales them by `sqrt(hidden_size)`.
    pub embed_scale: Option<f64>,
    pub embed_norm: Option<EmbedNorm>,
    pub gated_residuals: Option<GatedResiduals>,
    pub layer_gains: Option<LayerGainsSpec>,
    /// A dense gated MLP run on `attn_out + residual` alongside a parallel MoE (Snowflake Arctic).
    pub residual_mlp: Option<ResidualMlpSpec>,
    /// Multiplies the output logits.
    pub logit_scale: Option<f64>,
    /// Scalar `(module, tensor)` at the root multiplying the output logits when `logit_scale` is unset (Talkie).
    pub lm_head_gain: Option<(&'static str, &'static str)>,
    /// Tokens the model is trained on and never writes: their logits become the lowest there is (Chameleon's images).
    pub muted_tokens: Vec<u32>,
    pub mlp: MlpKind,
    /// Per-layer SwiGLU clamp threshold (`gate <= limit`, `up in [-limit, limit]`); empty or `<= 0.0` disables.
    pub swiglu_clamp: Vec<f64>,
    /// Each layer's learned activation, for the ungated MLP in place of `hidden_act`; empty for none.
    pub xielu: Vec<XIelu>,
    /// Biases on the gated MLP's projections.
    pub mlp_bias: bool,
    /// Experts in place of the dense MLP, except on the layers the spec lists as dense.
    pub moe: Option<MoeSpec>,
    pub router: RouterSpec,
    /// The routed experts' module in the feed-forward, when not `experts`.
    pub experts_name: Option<&'static str>,
    pub group_experts: Option<GroupExpertsSpec>,
    pub latent_experts: Option<LatentExpertsSpec>,
    /// The output head's name, when not `lm_head`.
    pub lm_head_name: Option<&'static str>,
    pub lm_head_bias: bool,
    pub head_weights: HeadWeights,
    /// A decision head after the stack; the model then outputs the normed hidden states.
    pub decision_head: Option<DecisionHeadConfig>,
    /// A multi-token prediction head to draft with, when the checkpoint has one and `--mtp` asked for it.
    pub mtp: Option<MtpSpec>,
    /// Eager attention runs in f32 whatever the model's dtype.
    pub eager_attention_f32: bool,
}

impl DecoderSpec {
    /// A projection kept whole on every rank, with the static LoRAs merged in when the spec has them.
    fn replicated_linear(
        &self,
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        match &self.static_loras {
            Some(_) if bias => inference_tensor::bail!("static LoRA projections take no bias"),
            Some(loras) => {
                inference_quant::linear_no_bias_static_lora(in_dim, out_dim, loras.clone(), vb)
            }
            None => inference_quant::linear_b(in_dim, out_dim, bias, &self.quantization_config, vb),
        }
    }

    // the q, k and v of an FP8 `qkv_proj` saved over several ranks, under the attention's `vb`
    fn split_ranks(
        &self,
        in_dim: usize,
        rows: [usize; 3],
        vb: &ShardedVarBuilder,
    ) -> Result<Option<QkvProj>> {
        let (Some(ranks), Some(config)) = (self.qkv_ranks, &self.quantization_config) else {
            return Ok(None);
        };
        let [q, k, v] = rows;
        let fusion = inference_quant::RankedFusion {
            parts: &[("q_proj", q), ("k_proj", k), ("v_proj", v)],
            ranks,
        };
        let name = self.module_names.qkv_proj;
        let split = inference_quant::ranked_fusion_linears(in_dim, &fusion, config, vb, name)?;
        Ok(split.map(|split| {
            let [q, k, v] = split.try_into().expect("a layer for each part");
            QkvProj::Split {
                q,
                k,
                v: ValueProj::Proj(v),
            }
        }))
    }

    pub fn num_layers(&self) -> usize {
        self.layer_windows.len()
    }

    fn layer_acts(&self, layer: usize) -> LayerActs {
        self.layer_acts.get(layer).copied().unwrap_or(LayerActs {
            experts: self.hidden_act,
            mlp: self.hidden_act,
        })
    }

    /// The window the stack's sliding layers share; the mask is built once for all of them.
    pub fn sliding_window(&self) -> Option<usize> {
        self.layer_windows.iter().flatten().next().copied()
    }

    /// The heads of layer `layer`.
    pub(crate) fn heads(&self, layer: usize) -> usize {
        if let Some(&heads) = self.layer_heads.get(layer) {
            return heads;
        }
        match self.local_heads {
            Some(heads) if self.layer_windows[layer].is_some() => heads,
            _ => self.num_heads,
        }
    }

    /// The K/V heads of layer `layer`.
    pub(crate) fn kv_heads(&self, layer: usize) -> usize {
        if let Some(&kv_heads) = self.layer_kv_heads.get(layer) {
            return kv_heads;
        }
        self.kv_heads_of(self.layer_windows[layer].is_some())
    }

    /// The dense MLP intermediate size of layer `layer`.
    pub(crate) fn intermediate_size(&self, layer: usize) -> usize {
        self.layer_intermediate_sizes
            .get(layer)
            .copied()
            .unwrap_or(self.intermediate_size)
    }

    /// Whether every layer has the same non-zero attention head shape (required by PagedAttention).
    pub fn has_uniform_attention(&self) -> bool {
        self.layer_heads.is_empty() && self.layer_kv_heads.is_empty()
    }

    pub(crate) fn kv_heads_of(&self, sliding: bool) -> usize {
        match self.local_kv_heads {
            Some(heads) if sliding => heads,
            _ => self.num_kv_heads,
        }
    }

    pub(crate) fn value_width(&self) -> usize {
        self.value_dim.unwrap_or(self.head_dim)
    }

    fn head_dim_of(&self, sliding: bool) -> usize {
        self.local_head_dim
            .filter(|_| sliding)
            .unwrap_or(self.head_dim)
    }

    /// Layer `layer`'s query and key width, and its values'.
    pub(crate) fn head_dims(&self, layer: usize) -> (usize, usize) {
        self.head_dims_of(self.layer_windows[layer].is_some())
    }

    pub(crate) fn head_dims_of(&self, sliding: bool) -> (usize, usize) {
        let head_dim = self.head_dim_of(sliding);
        (head_dim, self.value_dim.unwrap_or(head_dim))
    }

    /// The kinds of the q norm and of the k norm.
    pub(crate) fn qk_norm_kinds(&self) -> [NormKind; 2] {
        let k = self.qk_norm_kind.unwrap_or(self.norm);
        [self.q_norm_kind.unwrap_or(k), k]
    }

    /// The paged K/V metadata of the sliding layers, where it differs from `full`'s; both for `world_size` ranks.
    pub(crate) fn windowed_metadata(
        &self,
        full: &ModelConfigMetadata,
        world_size: usize,
    ) -> Option<ModelConfigMetadata> {
        let own = self.local_heads.is_some()
            || self.local_kv_heads.is_some()
            || self.local_head_dim.is_some();
        let (head_dim, value_dim) = self.head_dims_of(true);
        own.then(|| ModelConfigMetadata {
            num_attn_heads: self.local_heads.unwrap_or(self.num_heads) / world_size,
            num_kv_heads: (self.kv_heads_of(true) / world_size).max(1),
            k_head_dim: head_dim,
            v_head_dim: value_dim,
            ..full.clone()
        })
    }

    fn rope(
        &self,
        kind: &RopeKind,
        head_dim: usize,
        vb_m: &ShardedVarBuilder,
        device: &Device,
        is_gptx: bool,
        dtype: DType,
    ) -> Result<LayerRope> {
        if let RopeKind::MRope {
            theta,
            sections,
            interleaved,
            rotary_dim,
            is_gpt_neox,
        } = kind
        {
            let (theta, sections) = (*theta, sections.clone());
            let rotary_dim = rotary_dim.unwrap_or(head_dim);
            return Ok(if *interleaved {
                LayerRope::InterleavedMRope(Qwen3VLRotaryEmbedding::new(
                    theta, rotary_dim, device, sections,
                )?)
            } else {
                LayerRope::MRope(Qwen2VLRotaryEmbedding::new_with_layout(
                    theta,
                    rotary_dim,
                    device,
                    sections,
                    is_gpt_neox.unwrap_or(is_gptx),
                )?)
            });
        }
        if let RopeKind::Sectioned(sections) = kind {
            let rope = SectionedRotaryEmbedding::new(sections, device)?;
            return Ok(LayerRope::Sectioned(rope));
        }
        if let RopeKind::Phi(cfg) = kind {
            let factor = |name| {
                vb_m.contains_tensor(name)
                    .then(|| {
                        vb_m.clone()
                            .set_device(device.clone())
                            .get_unchecked_dtype(name, DType::F32)
                    })
                    .transpose()
            };
            let (short, long) = (factor(PHI_ROPE_FACTORS.0)?, factor(PHI_ROPE_FACTORS.1)?);
            let rope = PhiRotaryEmbedding::new_with_factors(
                dtype,
                cfg.clone(),
                device,
                short.as_ref(),
                long.as_ref(),
            )?;
            return Ok(LayerRope::Phi(rope.with_pairing(is_gptx)));
        }
        self.plain_rope(kind, head_dim, vb_m, device, is_gptx, dtype)
            .map(LayerRope::Plain)
    }

    fn plain_rope(
        &self,
        kind: &RopeKind,
        head_dim: usize,
        vb_m: &ShardedVarBuilder,
        device: &Device,
        is_gptx: bool,
        dtype: DType,
    ) -> Result<RotaryEmbedding> {
        match kind {
            RopeKind::Default { theta } => RotaryEmbedding::new(
                *theta,
                head_dim,
                self.max_position_embeddings,
                device,
                is_gptx,
                dtype,
            ),
            RopeKind::Llama3 { theta, scaling }
            | RopeKind::PartialLlama3 { theta, scaling, .. } => {
                let head_dim = match kind {
                    RopeKind::PartialLlama3 { rotary_dim, .. } => *rotary_dim,
                    _ => head_dim,
                };
                let freq_factors = vb_m
                    .contains_tensor(ROPE_FREQS)
                    .then(|| {
                        vb_m.clone()
                            .set_device(device.clone())
                            .get_unchecked_dtype(ROPE_FREQS, DType::F32)?
                            // llama.cpp pads a partial rotation's factors to the whole head
                            .narrow(0, 0, head_dim / 2)
                    })
                    .transpose()?;
                let spec = Llama3RopeSpec {
                    rope_theta: *theta,
                    head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                    scaling: scaling.as_ref(),
                };
                Ok(
                    Llama3RotaryEmbedding::new(
                        dtype,
                        spec,
                        device,
                        is_gptx,
                        freq_factors.as_ref(),
                    )?
                    .into_inner(),
                )
            }
            RopeKind::Partial {
                theta,
                rotary_dim,
                is_gpt_neox,
            } => RotaryEmbedding::new_partial(
                *theta,
                *rotary_dim,
                self.max_position_embeddings,
                device,
                is_gpt_neox.unwrap_or(is_gptx),
                dtype,
            ),
            RopeKind::FastestPairs { theta, rotary_dim } => {
                let pairs = head_dim / 2;
                let rotated = rotary_dim / 2;
                if rotated > pairs {
                    inference_tensor::bail!("{rotary_dim} rotated features of {}", head_dim);
                }
                let mut inv_freq = vec![0f32; pairs];
                for (i, freq) in inv_freq[..rotated].iter_mut().enumerate() {
                    *freq = 1. / theta.powf((2 * i) as f32 / *rotary_dim as f32);
                }
                RotaryEmbedding::from_inv_freq(
                    inv_freq,
                    self.max_position_embeddings,
                    device,
                    is_gptx,
                    dtype,
                )
            }
            RopeKind::Yarn(yarn) => RotaryEmbedding::new_yarn(yarn, device, is_gptx, dtype),
            RopeKind::Gemma3 { theta, scaling } => {
                let spec = Gemma3RopeSpec {
                    rope_theta: *theta,
                    head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                    scaling: scaling.as_ref(),
                };
                Ok(Gemma3RotaryEmbedding::new(is_gptx, dtype, spec, device)?.into_inner())
            }
            RopeKind::Phi(_) | RopeKind::MRope { .. } | RopeKind::Sectioned(_) => {
                unreachable!("built by `rope`")
            }
        }
    }

    pub fn shape(&self) -> StackShape<'_> {
        StackShape {
            vocab_size: self.vocab_size,
            output_vocab_size: self.output_vocab_size,
            hidden_size: self.hidden_size,
            embed_dim: self.embed_dim,
            rms_norm_eps: self.rms_norm_eps,
            layer_windows: &self.layer_windows,
            loops: self.loops,
            window_keeps_prompt: self.window_keeps_prompt,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: &self.quantization_config,
            norm: self.norm,
            last_norm_kind: self.last_norm_kind,
            norm_names: self.norm_names,
            parallel_residual: self.parallel_residual,
            module_names: self.module_names,
            learned_positions: self.learned_positions.map(|name| PositionTable {
                name,
                rows: self.max_position_embeddings,
            }),
            embed_scale: self.embed_scale,
            embed_norm: self.embed_norm,
            gated_residuals: self.gated_residuals.as_ref(),
            layer_gains: self.layer_gains,
            residual_mlp: self.residual_mlp,
            final_logit_softcap: self.final_logit_softcap,
            mlp: self.mlp,
            lm_head_bias: self.lm_head_bias,
            streams: None,
            head_weights: self.head_weights,
        }
    }
}

/// A layer's RoPE: plain tables, or Phi's LongRoPE, which picks its tables from the batch's positions on the host.
pub enum LayerRope {
    Plain(RotaryEmbedding),
    Phi(PhiRotaryEmbedding),
    MRope(Qwen2VLRotaryEmbedding),
    InterleavedMRope(Qwen3VLRotaryEmbedding),
    Sectioned(SectionedRotaryEmbedding),
}

impl LayerRope {
    /// The M-RoPE (cos, sin) for 3D `position_ids`; `None` for the RoPEs that build their own from positions.
    fn mrope_cos_sin(
        &self,
        position_ids: &Tensor,
        dtype: DType,
    ) -> Option<Result<(Tensor, Tensor)>> {
        match self {
            Self::MRope(rope) => Some(rope.compute_cos_sin(position_ids, dtype)),
            Self::InterleavedMRope(rope) => Some(rope.compute_cos_sin(position_ids, dtype)),
            Self::Sectioned(rope) => Some(rope.compute_cos_sin(position_ids, dtype)),
            Self::Plain(_) | Self::Phi(_) => None,
        }
    }

    /// Applies the forward's M-RoPE `tables`; `None` for the RoPEs that build their own from positions.
    fn apply_mrope(
        &self,
        tables: &(Tensor, Tensor),
        mut q: Tensor,
        mut k: Tensor,
    ) -> Option<Result<(Tensor, Tensor)>> {
        let applied = match self {
            Self::MRope(rope) => rope.forward(tables, &mut q, &mut k),
            Self::InterleavedMRope(rope) => rope.forward(tables, &mut q, &mut k),
            Self::Sectioned(rope) => {
                return Some(
                    rope.forward(tables, &q)
                        .and_then(|q| Ok((q, rope.forward(tables, &k)?))),
                );
            }
            Self::Plain(_) | Self::Phi(_) => return None,
        };
        Some(applied.map(|()| (q, k)))
    }

    fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
        position_ids: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Plain(rope) => rope.forward(q, k, positions),
            Self::Phi(rope) => rope.forward(q, k, positions, position_ids),
            Self::MRope(_) | Self::InterleavedMRope(_) | Self::Sectioned(_) => {
                unreachable!("M-RoPE reads the forward's tables")
            }
        }
    }
}

/// The q/k/v projections: separate and split across ranks, or one replicated `qkv_proj`.
enum QkvProj {
    Split {
        q: Arc<dyn QuantMethod>,
        k: Arc<dyn QuantMethod>,
        v: ValueProj,
    },
    Fused(Arc<dyn QuantMethod>),
}

/// What makes the values: a projection, or experts a router picks.
enum ValueProj {
    Proj(Arc<dyn QuantMethod>),
    Experts(Box<ValueExperts>),
}

/// Separate q/k/v/o projections, optional per-head q/k RMS norm, RoPE, and the engine's attention dispatch,
/// or a single linear projection / no-op for NAS architectures (DeciLM).
pub enum AttentionBlock {
    Full(Box<FullAttention>),
    Linear {
        proj: Arc<dyn QuantMethod>,
        name: &'static str,
    },
    NoOp,
}

pub struct FullAttention {
    qkv: QkvProj,
    o_proj: Arc<dyn QuantMethod>,
    o_proj_name: &'static str,
    qkv_proj_name: &'static str,
    qk_norm: Option<(QkNorm, Norm, Norm)>,
    q_head_gain: Option<((&'static str, &'static str), Tensor)>,
    heads_norm: Option<Norm>,
    inverse_rope: bool,
    clip_qkv: Option<f64>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    value_dim: usize,
    value_scale: Option<f64>,
    value_res_lambda: Option<(&'static str, Tensor)>,
    // the spec's name for the sinks in `sdpa_params`
    sinks_name: Option<&'static str>,
    rotary_emb: Option<Arc<LayerRope>>,
    alibi: Option<AlibiBias>,
    eager_attention_f32: bool,
    attention_temperature: Option<AttentionTemperature>,
    no_rope_scale: Option<NoRopeScale>,
    output_gate: Option<LoadedGate>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

/// Where a layer's weights go: its index, device, communicator and attention implementation.
pub struct LayerLoad<'a> {
    pub mapper: &'a dyn DeviceMapper,
    pub layer_idx: usize,
    pub loading_isq: bool,
    pub comm: &'a Arc<inference_quant::Comm>,
    pub device: &'a Device,
    pub attention: &'a AttentionImplementation,
}

/// A sliding cache for each sliding layer and a full one, of `max_seq_len`, for the rest.
fn cache_types(layer_windows: &[Option<usize>], max_seq_len: usize) -> Vec<NormalCacheType> {
    layer_windows
        .iter()
        .map(|window| match window {
            Some(window) => NormalCacheType::SlidingWindow { window: *window },
            None => NormalCacheType::Normal { max_seq_len },
        })
        .collect()
}

/// The attention half of a decoder layer.
pub trait LayerAttention: Send + Sync + 'static {
    const CUDA_DECODE_GRAPHS: bool = false;

    /// Without a `kv_cache` the layer attends over this call's tokens only; `flash` overrides the ctx's flash params.
    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        flash: Option<&FlashParams>,
    ) -> Result<Tensor>;

    #[allow(clippy::too_many_arguments)]
    fn forward_with_embed(
        &self,
        xs: &Tensor,
        _embed_skip: Option<&Tensor>,
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        flash: Option<&FlashParams>,
    ) -> Result<Tensor> {
        self.forward(xs, attention_mask, kv_cache, ctx, layer_idx, flash)
    }

    fn uses_value_residual(&self) -> bool {
        false
    }

    /// The window this layer slides over, which picks its mask.
    fn sliding_window(&self) -> Option<usize> {
        None
    }

    /// Whether the flash backend can run this layer's packed prefill.
    fn supports_packed_prefill(&self) -> bool {
        true
    }

    /// Whether a captured CUDA decode graph replays this layer correctly.
    fn cuda_decode_graphs(&self) -> bool {
        Self::CUDA_DECODE_GRAPHS
    }

    /// The (cos, sin) for a step's planes of positions, where the layer rotates by more than a count.
    fn rope_tables(&self, _planes: &Tensor, _dtype: DType) -> Option<Result<(Tensor, Tensor)>> {
        None
    }

    /// Whether the layer attends only over a K/V cache.
    fn needs_cache(&self) -> bool {
        false
    }

    /// Whether this layer skips attention (and its input norm) completely.
    fn is_noop(&self) -> bool {
        false
    }

    /// The tensors ISQ leaves alone, under `self_attn`.
    fn add_residual(&self, uvb: &UnVarBuilder);

    /// The projections, under `self_attn`, that a MoE-experts-only ISQ also leaves alone.
    fn add_projections(&self, _uvb: &UnVarBuilder) {}
}

/// The feed-forward half of a decoder layer.
pub trait LayerFfn: Send + Sync + 'static {
    /// Whether AnyMoE can wrap this feed-forward in experts.
    const AMOE: bool = false;

    fn forward(&self, xs: &Tensor) -> Result<Tensor>;

    /// [`LayerFfn::forward`] of a step some of whose tokens go through a layer's vision weights.
    fn forward_routed(&self, xs: &Tensor, _experts: Option<&TokenExperts>) -> Result<Tensor> {
        self.forward(xs)
    }

    /// [`LayerFfn::forward_routed`] beside the layer's own input, before any norm, for a router that reads that.
    fn forward_in_layer(
        &self,
        xs: &Tensor,
        _layer_input: &Tensor,
        experts: Option<&TokenExperts>,
    ) -> Result<Tensor> {
        self.forward_routed(xs, experts)
    }

    /// Overflow-safe F32 output for F16 inputs (for post-norm layers before their RMS norm).
    fn forward_f16_wide(&self, _xs: &Tensor) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// The feed-forward's name in the layer.
    fn name(&self) -> &'static str {
        MLP
    }

    /// Whether this layer routes over experts, which a MoE-experts-only ISQ quantizes alone.
    fn moe_experts(&self) -> bool {
        false
    }

    /// The tensors ISQ leaves alone, under [`LayerFfn::name`].
    fn add_residual(&self, _uvb: &UnVarBuilder) {}

    /// The tensors ISQ leaves alone that this feed-forward keeps in the layer, outside its own module.
    fn add_layer_residual(&self, _uvb_l: &UnVarBuilder) {}

    /// The tensors, under [`LayerFfn::name`], that a MoE-experts-only ISQ also leaves alone.
    fn add_projections(&self, _uvb: &UnVarBuilder) {}

    /// Whether a captured CUDA decode graph replays this layer correctly.
    fn cuda_decode_graphs(&self) -> bool {
        true
    }

    /// Whether this layer skips its feed-forward (and its pre-FFN norm) completely.
    fn is_noop(&self) -> bool {
        false
    }

    /// The dense MLP AnyMoE can wrap in experts, when this is one.
    fn as_mlp(&self) -> Option<&dyn MlpLayer> {
        None
    }

    fn as_mlp_mut(&mut self) -> Option<&mut Box<dyn MlpLayer>> {
        None
    }
}

/// A layer's dense MLP, its experts, or a no-op.
pub enum Ffn {
    Dense(Box<dyn MlpLayer>, &'static str),
    Moe(Box<SparseMoe>),
    NoOp,
}

impl LayerFfn for Ffn {
    const AMOE: bool = true;

    fn is_noop(&self) -> bool {
        matches!(self, Self::NoOp)
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp, _) => mlp.forward(xs),
            Self::Moe(moe) if moe.reads_layer_input() => {
                inference_tensor::bail!("this router reads its layer's input")
            }
            Self::Moe(moe) => moe.forward(xs, xs),
            Self::NoOp => Ok(xs.clone()),
        }
    }
    fn forward_in_layer(
        &self,
        xs: &Tensor,
        layer_input: &Tensor,
        experts: Option<&TokenExperts>,
    ) -> Result<Tensor> {
        match self {
            Self::Moe(moe) if moe.reads_layer_input() => moe.forward(xs, layer_input),
            _ => self.forward_routed(xs, experts),
        }
    }
    fn forward_f16_wide(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        match self {
            Self::Dense(mlp, _) => mlp.forward_f16_wide(xs),
            Self::Moe(_) | Self::NoOp => Ok(None),
        }
    }
    fn name(&self) -> &'static str {
        match self {
            Self::Dense(_, name) => name,
            Self::Moe(moe) => moe.name(),
            Self::NoOp => MLP,
        }
    }
    fn moe_experts(&self) -> bool {
        matches!(self, Self::Moe(_))
    }
    fn cuda_decode_graphs(&self) -> bool {
        match self {
            Self::Dense(..) | Self::NoOp => true,
            Self::Moe(moe) => moe.cuda_decode_graphs(),
        }
    }
    fn add_residual(&self, uvb: &UnVarBuilder) {
        match self {
            Self::Dense(mlp, _) => mlp.add_residual(uvb),
            Self::Moe(moe) => moe.add_residual(uvb),
            Self::NoOp => {}
        }
    }
    fn add_layer_residual(&self, uvb_l: &UnVarBuilder) {
        if let Self::Moe(moe) = self {
            moe.add_layer_residual(uvb_l);
        }
    }
    fn add_projections(&self, uvb: &UnVarBuilder) {
        if let Self::Moe(moe) = self {
            moe.add_projections(uvb);
        }
    }
    fn as_mlp(&self) -> Option<&dyn MlpLayer> {
        match self {
            Self::Dense(mlp, _) => Some(&**mlp),
            Self::Moe(_) | Self::NoOp => None,
        }
    }
    fn as_mlp_mut(&mut self) -> Option<&mut Box<dyn MlpLayer>> {
        match self {
            Self::Dense(mlp, _) => Some(mlp),
            Self::Moe(_) | Self::NoOp => None,
        }
    }
}

/// Builds each layer's attention and feed-forward halves from the layer's weights.
/// Optional per-layer hook running on the layer's input (or residual streams) before attention (e.g. Hy4-flash Engram).
pub trait PreLayerHook: Send + Sync {
    fn forward(
        &self,
        xs: &Tensor,
        ctx: &ModelForwardContext<'_>,
        layer_idx: usize,
    ) -> Result<Tensor>;

    fn add_residual(&self, _uvb: &UnVarBuilder, _layer_idx: usize) {}

    fn token_window_preceding(&self) -> usize {
        0
    }
}

pub trait LayerBuilder: Sync {
    type Attention: LayerAttention;
    type Ffn: LayerFfn;

    fn build(
        &self,
        load: &LayerLoad<'_>,
        vb: ShardedVarBuilder,
    ) -> Result<(Self::Attention, Self::Ffn)>;

    fn pre_hook(
        &self,
        _load: &LayerLoad<'_>,
        _vb: &ShardedVarBuilder,
    ) -> Result<Option<Arc<dyn PreLayerHook>>> {
        Ok(None)
    }
}

/// Learned absolute positions, by their name in the stack.
#[derive(Clone, Copy, Debug)]
pub struct PositionTable {
    pub name: &'static str,
    pub rows: usize,
}

impl PositionTable {
    fn load(self, hidden_size: usize, vb_m: &ShardedVarBuilder) -> Result<Tensor> {
        vb_m.pp(self.name).get((self.rows, hidden_size), WEIGHT)
    }
}

// each token's row of `table`, by its place in `positions` over the flattened batch
fn add_positions(xs: &Tensor, table: &Tensor, positions: &Tensor) -> Result<Tensor> {
    let rows = table.index_select(&positions.flatten_all()?, 0)?;
    xs + rows.reshape(xs.shape())?.to_dtype(xs.dtype())?
}

/// What the stack itself reads from a config, apart from its layers.
#[derive(Clone, Copy)]
pub struct StackShape<'a> {
    pub vocab_size: usize,
    /// When smaller than `vocab_size`, `lm_head` projects to `output_vocab_size` and pads the tail.
    pub output_vocab_size: Option<usize>,
    pub hidden_size: usize,
    pub embed_dim: Option<usize>,
    pub rms_norm_eps: f64,
    pub layer_windows: &'a [Option<usize>],
    pub loops: LayerLoops,
    pub window_keeps_prompt: bool,
    pub tie_word_embeddings: bool,
    pub quantization_config: &'a Option<QuantizedConfig>,
    pub norm: NormKind,
    pub last_norm_kind: Option<NormKind>,
    pub norm_names: NormNames,
    pub parallel_residual: bool,
    pub module_names: ModuleNames,
    pub learned_positions: Option<PositionTable>,
    pub embed_scale: Option<f64>,
    pub embed_norm: Option<EmbedNorm>,
    pub gated_residuals: Option<&'a GatedResiduals>,
    pub layer_gains: Option<LayerGainsSpec>,
    pub residual_mlp: Option<ResidualMlpSpec>,
    pub final_logit_softcap: Option<f32>,
    pub mlp: MlpKind,
    pub lm_head_bias: bool,
    /// Residual streams in place of the one a layer adds to; for a pre-norm stack.
    pub streams: Option<&'a StreamSpec>,
    pub head_weights: HeadWeights,
}

impl StackShape<'_> {
    // a prompt-keeping window is the paged layers' alone: the stack's masks and caches see full attention
    fn sliding_window(&self) -> Option<usize> {
        if self.window_keeps_prompt {
            return None;
        }
        self.layer_windows.iter().flatten().next().copied()
    }
}

/// [`AttentionBlock`] and the MLP or experts a [`DecoderSpec`] describes.
struct StandardLayers<'a> {
    spec: &'a DecoderSpec,
    ropes: HashMap<DeviceLocation, Arc<LayerRope>>,
    local_ropes: Option<HashMap<DeviceLocation, Arc<LayerRope>>>,
}

impl LayerBuilder for StandardLayers<'_> {
    type Attention = AttentionBlock;
    type Ffn = Ffn;

    fn build(&self, load: &LayerLoad<'_>, vb: ShardedVarBuilder) -> Result<(AttentionBlock, Ffn)> {
        let spec = self.spec;
        let ropes = match &self.local_ropes {
            Some(local) if spec.layer_windows[load.layer_idx].is_some() => local,
            _ => &self.ropes,
        };
        let rotary_emb = ropes
            .get(&load.device.location())
            .expect("No RoPE for device location!")
            .clone();
        let paged_attn = match load.attention {
            AttentionImplementation::Eager if spec.window_keeps_prompt => {
                inference_tensor::bail!(
                    "a window that spares the prompt needs PagedAttention, whose decode rows carry the prompt lengths"
                );
            }
            AttentionImplementation::Eager => None,
            AttentionImplementation::PagedAttention => {
                let mut paged = PagedAttention::new(load.device)?;
                if let Some(value_dim) = spec.value_dim {
                    paged = paged.with_value_dim(value_dim);
                }
                Some(
                    if spec.window_keeps_prompt && spec.layer_windows[load.layer_idx].is_some() {
                        paged.with_window_keep()
                    } else {
                        paged
                    },
                )
            }
        };
        let place = |name| {
            load.mapper
                .set_device(load.layer_idx, vb.pp(name), load.loading_isq)
        };
        let attention = AttentionBlock::new(
            spec,
            load,
            place(spec.module_names.self_attn),
            rotary_emb,
            paged_attn,
        )?;
        let qc = &spec.quantization_config;
        if let Some(moe) = spec
            .moe
            .as_ref()
            .filter(|moe| !moe.dense_layers.contains(&load.layer_idx))
        {
            let experts = SparseMoe::new(
                spec,
                moe,
                load,
                place(moe.name),
                load.mapper.set_device(load.layer_idx, vb.clone(), false),
            )?;
            return Ok((attention, Ffn::Moe(Box::new(experts))));
        }
        let intermediate_size = spec.intermediate_size(load.layer_idx);
        if intermediate_size == 0 {
            return Ok((attention, Ffn::NoOp));
        }
        let act = spec.layer_acts(load.layer_idx).mlp;
        let mlp_kind = match spec.mlp {
            // the halves share a key, so a UQFF can only store them whole
            MlpKind::MergedGateUp
                if qc.as_ref().is_some_and(|qc| !qc.loads_column_shards())
                    || inference_quant::captures_all_layers() =>
            {
                MlpKind::FusedGateUp
            }
            kind => kind,
        };
        let ffn = spec.module_names.ffn;
        let gate_up_name = if spec.module_names.mlp.gate == "gate_proj" {
            "gate_up_proj"
        } else {
            spec.module_names.mlp.gate
        };
        let down_name = spec.module_names.mlp.down;
        let mlp: Box<dyn MlpLayer> = match mlp_kind {
            MlpKind::FusedGateUp => Box::new(FusedGateUpMlp::new_named(
                place(ffn),
                spec.hidden_size,
                intermediate_size,
                act,
                gate_up_name,
                down_name,
                |in_dim, out_dim, vb| spec.replicated_linear(in_dim, out_dim, false, vb),
            )?),
            MlpKind::Gated => Box::new(
                Mlp::new_named(
                    place(ffn),
                    spec.hidden_size,
                    intermediate_size,
                    &spec.quantization_config,
                    act,
                    spec.mlp_bias,
                    spec.module_names.mlp,
                    load.comm,
                )?
                .with_swiglu_clamp(spec.swiglu_clamp.get(load.layer_idx).copied()),
            ),
            MlpKind::MergedGateUp => Box::new(Mlp::new_merged_named(
                place(ffn),
                spec.hidden_size,
                intermediate_size,
                MERGED_GATE_UP_CHUNKS,
                &spec.quantization_config,
                act,
                gate_up_name,
                down_name,
                load.comm,
            )?),
            MlpKind::Plain { projections, bias } => Box::new(
                PlainMlp::new(
                    place(ffn),
                    &[spec.hidden_size, intermediate_size],
                    projections,
                    bias,
                    &spec.quantization_config,
                    act,
                    load.comm,
                )?
                .with_xielu(spec.xielu.get(load.layer_idx).copied()),
            ),
        };
        Ok((attention, Ffn::Dense(mlp, ffn)))
    }
}

impl AttentionBlock {
    fn new(
        spec: &DecoderSpec,
        load: &LayerLoad<'_>,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<LayerRope>,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let num_heads = spec.heads(load.layer_idx);
        if num_heads == 0 {
            return Ok(Self::NoOp);
        }
        let num_kv_heads = spec.kv_heads(load.layer_idx);
        if num_kv_heads == 0 {
            let input = spec.attention_input_size.unwrap_or(spec.hidden_size);
            let o_proj_name = spec.o_proj_name.unwrap_or(O_PROJ);
            let linear_name = spec
                .linear_attn_name
                .filter(|name| {
                    crate::layers::contains_tensor_or_weight_source(&vb.pp(name), WEIGHT)
                })
                .unwrap_or(o_proj_name);
            let proj = spec.replicated_linear(
                input,
                spec.hidden_size,
                spec.o_bias,
                load.mapper
                    .set_device(load.layer_idx, vb.pp(linear_name), load.loading_isq),
            )?;
            return Ok(Self::Linear {
                proj,
                name: linear_name,
            });
        }
        Ok(Self::Full(Box::new(FullAttention::new(
            spec, load, vb, rotary_emb, paged_attn,
        )?)))
    }

    fn rotary_emb(&self) -> Option<&LayerRope> {
        match self {
            Self::Full(attn) => attn.rotary_emb.as_deref(),
            Self::Linear { .. } | Self::NoOp => None,
        }
    }
}

impl FullAttention {
    fn new(
        spec: &DecoderSpec,
        load: &LayerLoad<'_>,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<LayerRope>,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let LayerLoad {
            mapper,
            layer_idx,
            loading_isq,
            comm,
            ..
        } = *load;
        let hidden = spec.hidden_size;
        let (head_dim, value_dim) = spec.head_dims(layer_idx);
        let input = spec.attention_input_size.unwrap_or(hidden);
        let qc = &spec.quantization_config;
        let place = |name| mapper.set_device(layer_idx, vb.pp(name), loading_isq);
        let o_proj_name = spec.o_proj_name.unwrap_or(O_PROJ);
        let num_heads = spec.heads(layer_idx);
        let num_kv_heads = spec.kv_heads(layer_idx);
        let (q_size, k_size) = (num_heads * head_dim, num_kv_heads * head_dim);
        let v_size = num_kv_heads * value_dim;
        let attended = num_heads * value_dim;
        let value_experts = spec.value_experts.as_ref().filter(|_| {
            spec.moe
                .as_ref()
                .is_some_and(|moe| !moe.dense_layers.contains(&layer_idx))
        });
        let (qkv, o_proj, world_size, n_kv_groups) = if spec.fused_qkv {
            let part = |name, size| spec.replicated_linear(input, size, spec.qkv_bias, place(name));
            // llama.cpp's converter takes some fused projections apart, and so does a UQFF of one several ranks saved
            let has = |name| crate::layers::contains_tensor_or_weight_source(&vb.pp(name), WEIGHT);
            let taken_apart = spec.qkv_ranks.is_some() || !has(spec.module_names.qkv_proj);
            let qkv = if has("q_proj") && taken_apart {
                QkvProj::Split {
                    q: part("q_proj", q_size)?,
                    k: part("k_proj", k_size)?,
                    v: ValueProj::Proj(part("v_proj", v_size)?),
                }
            } else if let Some(split) = spec.split_ranks(
                input,
                [q_size, k_size, v_size],
                &mapper.set_device(layer_idx, vb.clone(), loading_isq),
            )? {
                split
            } else {
                QkvProj::Fused(part(spec.module_names.qkv_proj, q_size + k_size + v_size)?)
            };
            let o_proj =
                spec.replicated_linear(attended, hidden, spec.o_bias, place(o_proj_name))?;
            let n_kv_groups = num_heads / num_kv_heads;
            (qkv, o_proj, 1, n_kv_groups)
        } else {
            let q =
                ColumnParallelLayer::new(input, q_size, qc, spec.qkv_bias, comm, place("q_proj"))?;
            let kv = |name, width: usize| {
                let kv_shard = inference_quant::compute_kv_shard(num_kv_heads, width, comm)?;
                ColumnParallelLayer::new_with_shard(
                    input,
                    num_kv_heads * width,
                    qc,
                    spec.qkv_bias,
                    comm,
                    kv_shard,
                    place(name),
                )
            };
            let k = kv("k_proj", head_dim)?;
            let v = match value_experts {
                Some(experts) => ValueProj::Experts(Box::new(ValueExperts::new(
                    experts,
                    (input, v_size),
                    load,
                    &vb,
                )?)),
                None => ValueProj::Proj(kv("v_proj", value_dim)?),
            };
            let o_proj =
                RowParallelLayer::new(attended, hidden, qc, spec.o_bias, comm, place(o_proj_name))?;
            let n_kv_groups = inference_quant::compute_n_kv_groups(num_kv_heads, num_heads, comm)?;
            (
                QkvProj::Split { q, k, v },
                o_proj,
                comm.world_size(),
                n_kv_groups,
            )
        };
        let qk_norm = spec
            .qk_norm
            .map(|placement| -> Result<_> {
                let (q, k) = placement.names();
                let (q_width, k_width) = match placement {
                    QkNorm::FullWidth { .. } if world_size > 1 => inference_tensor::bail!(
                        "a q/k norm over the whole projection does not split across tensor-parallel ranks"
                    ),
                    QkNorm::FullWidth { .. } => (q_size, k_size),
                    _ => (head_dim, head_dim),
                };
                let [q_kind, kind] = spec.qk_norm_kinds();
                if let NormKind::LayerPerHead | NormKind::LayerPerHeadNoBias = kind {
                    if world_size > 1 {
                        inference_tensor::bail!(
                            "q/k norms with weights for each head do not split across tensor-parallel ranks"
                        );
                    }
                    let norm = |names: &[&str], heads: usize| {
                        let vb = mapper.set_device(layer_idx, vb.pp(names[0]), false);
                        Norm::per_head(kind, (heads, head_dim), spec.rms_norm_eps, vb)
                    };
                    return Ok((placement, norm(&q, num_heads)?, norm(&k, num_kv_heads)?));
                }
                let norm = |kind, names: Vec<&str>, width: usize| -> Result<Norm> {
                    let width = width / names.len();
                    let mut norms = names
                        .into_iter()
                        .map(|name| {
                            Norm::new(
                                kind,
                                width,
                                spec.rms_norm_eps,
                                mapper.set_device(layer_idx, vb.pp(name), false),
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(match norms.len() {
                        1 => norms.remove(0),
                        _ => Norm::Split(norms),
                    })
                };
                Ok((
                    placement,
                    norm(q_kind, q, q_width)?,
                    norm(kind, k, k_width)?,
                ))
            })
            .transpose()?;
        let output_gate = spec
            .output_gate
            .map(|gate| {
                let shape = GateShape {
                    input,
                    heads: num_heads,
                    head_dim: value_dim,
                    replicated: spec.fused_qkv,
                };
                LoadedGate::new(gate, shape, qc, comm, |isq| {
                    mapper.set_device(layer_idx, vb.clone(), isq && loading_isq)
                })
            })
            .transpose()?;
        let heads_norm = spec
            .heads_norm
            .then(|| {
                let vb = mapper.set_device(layer_idx, vb.clone(), false);
                Norm::new(NormKind::RmsNoWeight, value_dim, spec.rms_norm_eps, vb)
            })
            .transpose()?;
        let num_heads = num_heads / world_size;
        let num_kv_heads = (num_kv_heads / world_size).max(1);
        let sliding = spec.layer_windows[layer_idx].is_some();
        let sinks_name = (spec.sinks)
            .filter(|sinks| if sliding { sinks.sliding } else { sinks.full })
            .map(|sinks| sinks.name);
        let sinks = sinks_name
            .map(|name| {
                mapper
                    .set_device(layer_idx, vb.clone(), false)
                    .get((num_heads * world_size,), name)?
                    .narrow(0, comm.rank() % world_size * num_heads, num_heads)
            })
            .transpose()?;
        if spec.alibi.is_some() && world_size > 1 {
            inference_tensor::bail!("ALiBi runs without tensor parallelism");
        }
        let alibi = spec
            .alibi
            .map(|alibi| {
                AlibiBias::new(alibi, num_heads, spec.max_position_embeddings, load.device)
            })
            .transpose()?;
        let paged_attn = match &alibi {
            Some(_)
                if !crate::attention::paged_alibi_runs_on(load.device) && paged_attn.is_some() =>
            {
                inference_tensor::bail!("ALiBi runs without PagedAttention on {:?}", load.device)
            }
            Some(alibi) => paged_attn.map(|paged| paged.with_alibi(alibi.clone())),
            None => paged_attn,
        };
        let q_head_gain = spec
            .q_head_gain
            .map(|(module, tensor)| -> Result<_> {
                let g_vb = mapper.set_device(layer_idx, vb.pp(module), false);
                let shape = g_vb.tensor_shape(tensor).unwrap_or(&[]);
                let g = if shape.len() == 2 {
                    g_vb.get_with_hints_dtype(
                        (num_heads * world_size, 1),
                        tensor,
                        Default::default(),
                        DType::F32,
                    )?
                    .squeeze(1)?
                } else {
                    g_vb.get_with_hints_dtype(
                        num_heads * world_size,
                        tensor,
                        Default::default(),
                        DType::F32,
                    )?
                };
                let g = g
                    .narrow(0, (comm.rank() % world_size) * num_heads, num_heads)?
                    .reshape((1, num_heads, 1, 1))?;
                Ok(((module, tensor), g))
            })
            .transpose()?;
        let value_res_lambda = spec
            .value_res_lambda
            .map(|name| -> Result<_> {
                let v_vb = mapper.set_device(layer_idx, vb.clone(), false);
                let lambda = if v_vb.tensor_shape(name).is_some_and(|s| s.is_empty()) {
                    v_vb.get_with_hints_dtype((), name, Default::default(), DType::F32)?
                        .reshape(1)?
                } else {
                    v_vb.get_with_hints_dtype(1, name, Default::default(), DType::F32)?
                };
                Ok((name, lambda))
            })
            .transpose()?;
        Ok(Self {
            qkv,
            o_proj,
            o_proj_name,
            qkv_proj_name: spec.module_names.qkv_proj,
            qk_norm,
            q_head_gain,
            heads_norm,
            inverse_rope: spec.inverse_rope,
            clip_qkv: spec.clip_qkv,
            num_heads,
            num_kv_heads,
            head_dim,
            value_dim,
            value_scale: spec.value_scale,
            value_res_lambda,
            sinks_name,
            rotary_emb: (spec.alibi.is_none() && !spec.no_rope_layers.contains(&layer_idx))
                .then_some(rotary_emb),
            alibi,
            eager_attention_f32: spec.eager_attention_f32,
            attention_temperature: spec.attention_temperature,
            no_rope_scale: spec.no_rope_scale,
            output_gate,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups,
                softcap: spec.attn_softcap,
                softmax_scale: spec
                    .softmax_scale
                    .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt()),
                sliding_window: spec.layer_windows[layer_idx],
                sinks,
                chunk: None,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        xs: &Tensor,
        embed_skip: Option<&Tensor>,
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        flash: Option<&FlashParams>,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let v_input = if let (Some((_, lambda)), Some(x0)) = (&self.value_res_lambda, embed_skip) {
            let mix = inference_tensor::nn::ops::sigmoid(lambda)?;
            let xs_f = xs.to_dtype(DType::F32)?;
            let x0_f = x0.to_dtype(DType::F32)?;
            let diff = (&xs_f - &x0_f)?;
            Some((x0_f + diff.broadcast_mul(&mix)?)?.to_dtype(xs.dtype())?)
        } else {
            None
        };
        let (q, k, v) = match (&self.qkv, &v_input) {
            (
                QkvProj::Split {
                    q,
                    k,
                    v: ValueProj::Proj(v),
                },
                Some(v_in),
            ) => (q.forward(xs)?, k.forward(xs)?, v.forward(v_in)?),
            (
                QkvProj::Split {
                    q,
                    k,
                    v: ValueProj::Proj(v),
                },
                None,
            ) => crate::ops::qkv_projections(xs, &**q, &**k, &**v)?,
            (
                QkvProj::Split {
                    q,
                    k,
                    v: ValueProj::Experts(v),
                },
                v_in,
            ) => (
                q.forward(xs)?,
                k.forward(xs)?,
                v.forward(v_in.as_ref().unwrap_or(xs))?,
            ),
            (QkvProj::Fused(qkv), _) => {
                let qkv = qkv.forward(xs)?;
                let q_size = self.num_heads * self.head_dim;
                let k_size = self.num_kv_heads * self.head_dim;
                let v_size = self.num_kv_heads * self.value_dim;
                (
                    qkv.narrow(D::Minus1, 0, q_size)?,
                    qkv.narrow(D::Minus1, q_size, k_size)?,
                    qkv.narrow(D::Minus1, q_size + k_size, v_size)?,
                )
            }
        };
        let v = match self.value_scale {
            Some(scale) => (v * scale)?,
            None => v,
        };
        // OLMoE norms the whole projections, then clamps
        let (q, k) = match &self.qk_norm {
            Some((QkNorm::FullWidth { .. }, q_norm, k_norm)) => {
                (q_norm.forward(&q)?, k_norm.forward(&k)?)
            }
            _ => (q, k),
        };
        let (q, k, v) = match self.clip_qkv {
            Some(clip) => (
                q.clamp(-clip, clip)?,
                k.clamp(-clip, clip)?,
                v.clamp(-clip, clip)?,
            ),
            None => (q, k, v),
        };
        let heads = |t: Tensor, n: usize| -> Result<Tensor> {
            if q_len != 1 {
                t.reshape((b_sz, q_len, n, ()))?.transpose(1, 2)
            } else {
                t.reshape((b_sz, n, q_len, ()))
            }
        };
        let (q, k, v) = (
            heads(q, self.num_heads)?,
            heads(k, self.num_kv_heads)?,
            heads(v, self.num_kv_heads)?,
        );

        let (q, k) = self.rope_and_norm(q, k, ctx)?;

        // without a mask the paged cache gives tokens before heads
        let tokens_first = matches!(attention_mask, AttentionMask::None)
            && (q_len == 1 || (kv_cache.is_some() && self.paged_attn.is_some()));
        let attn_output = match kv_cache {
            Some(kv_cache)
                if (self.eager_attention_f32 || self.alibi.is_some())
                    && self.paged_attn.is_none() =>
            {
                let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
                let alibi = self
                    .alibi
                    .as_ref()
                    .map(|alibi| alibi.mask(q_len, k.dim(2)?, attention_mask))
                    .transpose()?;
                let f32_mask = match alibi.as_ref().unwrap_or(attention_mask) {
                    AttentionMask::Custom(mask) => {
                        AttentionMask::Custom(mask.to_dtype(DType::F32)?)
                    }
                    other => other.clone(),
                };
                Sdpa.run_attention(
                    &q.contiguous()?.to_dtype(DType::F32)?,
                    &k.contiguous()?.to_dtype(DType::F32)?,
                    &v.contiguous()?.to_dtype(DType::F32)?,
                    &f32_mask,
                    Some(flash.unwrap_or(ctx.flash_params())),
                    &self.sdpa_params,
                )?
                .to_dtype(q.dtype())?
            }
            Some(kv_cache) => AttentionDispatch {
                paged_attn: self.paged_attn.as_ref(),
                paged_layer: ctx.paged_layer(layer_idx),
                kv_cache,
                sdpa_params: &self.sdpa_params,
                flash_params: flash.unwrap_or(ctx.flash_params()),
            }
            .run(&q, &k, &v, attention_mask)?,
            None if self.alibi.is_some() => {
                inference_tensor::bail!("ALiBi attends only over a K/V cache")
            }
            None => Sdpa.run_attention(
                &q,
                &k,
                &v,
                attention_mask,
                Some(flash.unwrap_or(ctx.flash_params())),
                &self.sdpa_params,
            )?,
        };
        let attn_output = if tokens_first {
            attn_output.reshape((b_sz, q_len, ()))?
        } else {
            attn_output.transpose(1, 2)?.reshape((b_sz, q_len, ()))?
        };
        let attn_output = match &self.heads_norm {
            Some(norm) => norm
                .forward(&attn_output.reshape((b_sz, q_len, self.num_heads, ()))?)?
                .reshape((b_sz, q_len, ()))?,
            None => attn_output,
        };
        match &self.output_gate {
            Some(gate) => self.o_proj.forward(&gate.forward(xs, &attn_output)?),
            None => self.o_proj.forward(&attn_output),
        }
    }

    fn rope_and_norm(
        &self,
        q: Tensor,
        k: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<(Tensor, Tensor)> {
        let Some(rope) = &self.rotary_emb else {
            // a NoPE layer still norms each head (EXAONE 4's global layers)
            let (q, k) = match &self.qk_norm {
                Some((
                    QkNorm::BeforeRope { .. }
                    | QkNorm::HalvesBeforeRope { .. }
                    | QkNorm::AfterRope { .. },
                    q_norm,
                    k_norm,
                )) => (q_norm.forward(&q)?, k_norm.forward(&k)?),
                Some((QkNorm::FullWidth { .. }, ..)) | None => (q, k),
            };
            let Some(scale) = self.no_rope_scale else {
                return Ok((q, k));
            };
            let positions = ctx
                .text_positions(q.device(), q.dim(2)?)?
                .ok_or_else(|| inference_tensor::Error::msg("missing positions for the q scale"))?;
            return Ok((scale.apply(&q, positions)?, k));
        };
        match (&**rope, &self.qk_norm) {
            (
                LayerRope::Sectioned(_),
                Some((QkNorm::BeforeRope { .. } | QkNorm::HalvesBeforeRope { .. }, q_norm, k_norm)),
            ) => {
                let (q, k) = (q_norm.forward(&q)?, k_norm.forward(&k)?);
                let tables = ctx.rope_tables(q.device())?;
                return rope.apply_mrope(tables, q, k).expect("a sectioned layer");
            }
            (
                LayerRope::MRope(_) | LayerRope::InterleavedMRope(_) | LayerRope::Sectioned(_),
                None,
            ) => {
                let tables = ctx.rope_tables(q.device())?;
                return rope.apply_mrope(tables, q, k).expect("an M-RoPE layer");
            }
            (LayerRope::MRope(_), Some((QkNorm::AfterRope { .. }, q_norm, k_norm))) => {
                let tables = ctx.rope_tables(q.device())?;
                let (q, k) = rope.apply_mrope(tables, q, k).expect("an M-RoPE layer")?;
                return Ok((q_norm.forward(&q)?, k_norm.forward(&k)?));
            }
            (
                LayerRope::InterleavedMRope(rope),
                Some((QkNorm::BeforeRope { .. }, q_norm, k_norm)),
            ) => {
                let (Some((q_weight, q_eps)), Some((k_weight, k_eps))) =
                    (q_norm.rms_params(), k_norm.rms_params())
                else {
                    inference_tensor::bail!("interleaved M-RoPE fuses only RMS q/k norms");
                };
                let tables = ctx.rope_tables(q.device())?;
                return rope.forward_qk_norm(tables, &q, &k, q_weight, k_weight, q_eps, k_eps);
            }
            (
                LayerRope::MRope(_) | LayerRope::InterleavedMRope(_) | LayerRope::Sectioned(_),
                Some(_),
            ) => {
                inference_tensor::bail!(
                    "M-RoPE takes q/k norm only fused before interleaved M-RoPE or after chunked M-RoPE"
                )
            }
            _ => {}
        }
        let position_ids = match **rope {
            LayerRope::Phi(_) => ctx.position_ids_vec(),
            _ => Vec::new(),
        };
        let positions = ctx
            .text_positions(q.device(), q.dim(2)?)?
            .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?;
        let (q, k) = if self.inverse_rope {
            let half = self.head_dim / 2;
            let flip = |t: Tensor| -> Result<Tensor> {
                Tensor::cat(&[t.narrow(3, 0, half)?, t.narrow(3, half, half)?.neg()?], 3)
            };
            (flip(q)?, flip(k)?)
        } else {
            (q, k)
        };
        let (q, k) = match &self.qk_norm {
            Some((QkNorm::BeforeRope { .. } | QkNorm::HalvesBeforeRope { .. }, q_norm, k_norm)) => {
                match (&**rope, q_norm.rms_params(), k_norm.rms_params()) {
                    (LayerRope::Plain(rope), Some((q_weight, q_eps)), Some((k_weight, k_eps))) => {
                        rope.forward_qk_norm(&q, &k, q_weight, k_weight, q_eps, k_eps, positions)?
                    }
                    _ => rope.forward(
                        &q_norm.forward(&q)?,
                        &k_norm.forward(&k)?,
                        positions,
                        &position_ids,
                    )?,
                }
            }
            Some((QkNorm::AfterRope { .. }, q_norm, k_norm)) => {
                let (q, k) = rope.forward(&q, &k, positions, &position_ids)?;
                (q_norm.forward(&q)?, k_norm.forward(&k)?)
            }
            // already normed before the head split
            Some((QkNorm::FullWidth { .. }, ..)) | None => {
                rope.forward(&q, &k, positions, &position_ids)?
            }
        };
        let q = match &self.q_head_gain {
            Some((_, gain)) => q
                .to_dtype(DType::F32)?
                .broadcast_mul(gain)?
                .to_dtype(q.dtype())?,
            None => q,
        };
        let Some(AttentionTemperature { scale, floor_scale }) = self.attention_temperature else {
            return Ok((q, k));
        };
        let (b_sz, _, q_len, _) = q.dims4()?;
        let floor = (positions.to_dtype(DType::F32)? / floor_scale as f64)?.floor()?;
        let scales =
            ((((floor + 1.)?.log()? * f64::from(scale))? + 1.)?).reshape((b_sz, 1, q_len, 1))?;
        let q = q
            .to_dtype(DType::F32)?
            .broadcast_mul(&scales)?
            .to_dtype(q.dtype())?;
        Ok((q, k))
    }

    fn qk_norm_residual(&self, uvb: &UnVarBuilder) {
        if let Some((placement, q_norm, k_norm)) = &self.qk_norm {
            let (q, k) = placement.names();
            for (names, norm) in [(q, q_norm), (k, k_norm)] {
                match norm {
                    Norm::Split(norms) => {
                        for (name, norm) in names.into_iter().zip(norms) {
                            norm.add_residual(&uvb.pp(name));
                        }
                    }
                    norm => norm.add_residual(&uvb.pp(names[0])),
                }
            }
        }
        if let Some(((module, tensor), gain)) = &self.q_head_gain {
            uvb.pp(module)
                .add_tensor(tensor, gain.flatten_all().expect("head gain"));
        }
    }
}

impl LayerAttention for AttentionBlock {
    fn is_noop(&self) -> bool {
        matches!(self, Self::NoOp)
    }
    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        flash: Option<&FlashParams>,
    ) -> Result<Tensor> {
        self.forward_with_embed(xs, None, attention_mask, kv_cache, ctx, layer_idx, flash)
    }
    fn forward_with_embed(
        &self,
        xs: &Tensor,
        embed_skip: Option<&Tensor>,
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        flash: Option<&FlashParams>,
    ) -> Result<Tensor> {
        match self {
            Self::Full(attn) => attn.attend(
                xs,
                embed_skip,
                attention_mask,
                kv_cache,
                ctx,
                layer_idx,
                flash,
            ),
            Self::Linear { proj, .. } => proj.forward(xs),
            Self::NoOp => Ok(xs.clone()),
        }
    }
    fn uses_value_residual(&self) -> bool {
        matches!(self, Self::Full(attn) if attn.value_res_lambda.is_some())
    }
    fn sliding_window(&self) -> Option<usize> {
        match self {
            Self::Full(attn) => attn.sdpa_params.sliding_window,
            Self::Linear { .. } | Self::NoOp => None,
        }
    }
    fn supports_packed_prefill(&self) -> bool {
        let Self::Full(attn) = self else {
            return true;
        };
        if attn.value_dim != attn.head_dim {
            return false;
        }
        if attn.alibi.is_some() {
            return attn.paged_attn.is_some();
        }
        attn.sdpa_params.softcap.is_none()
            || crate::attention::flash_backend_supports(attn.head_dim, true)
    }
    // LongRoPE and M-RoPE pick their tables on the host, which a replayed graph would freeze
    fn cuda_decode_graphs(&self) -> bool {
        !matches!(
            self.rotary_emb(),
            Some(
                LayerRope::Phi(_)
                    | LayerRope::MRope(_)
                    | LayerRope::InterleavedMRope(_)
                    | LayerRope::Sectioned(_)
            )
        )
    }
    fn rope_tables(&self, planes: &Tensor, dtype: DType) -> Option<Result<(Tensor, Tensor)>> {
        self.rotary_emb()?.mrope_cos_sin(planes, dtype)
    }
    fn needs_cache(&self) -> bool {
        matches!(self, Self::Full(attn) if attn.alibi.is_some())
    }
    fn add_residual(&self, uvb: &UnVarBuilder) {
        let Self::Full(attn) = self else {
            return;
        };
        attn.qk_norm_residual(uvb);
        if let (Some(name), Some(sinks)) = (attn.sinks_name, &attn.sdpa_params.sinks) {
            uvb.add_tensor(name, sinks.clone());
        }
        if let Some((name, lambda)) = &attn.value_res_lambda {
            uvb.add_tensor(name, lambda.clone());
        }
        if let Some(gate) = &attn.output_gate {
            gate.add_residual(uvb);
        }
        if let QkvProj::Split {
            v: ValueProj::Experts(v),
            ..
        } = &attn.qkv
        {
            v.add_residual(uvb);
        }
    }
    fn add_projections(&self, uvb: &UnVarBuilder) {
        match self {
            Self::Full(attn) => {
                match &attn.qkv {
                    QkvProj::Split { q, k, v } => {
                        uvb.pp("q_proj").add(q);
                        uvb.pp("k_proj").add(k);
                        match v {
                            ValueProj::Proj(v) => uvb.pp("v_proj").add(v),
                            ValueProj::Experts(v) => v.add_projection(uvb),
                        }
                    }
                    QkvProj::Fused(qkv) => uvb.pp(attn.qkv_proj_name).add(qkv),
                }
                uvb.pp(attn.o_proj_name).add(&attn.o_proj);
                if let Some(gate) = &attn.output_gate {
                    gate.add_projection(uvb);
                }
            }
            Self::Linear { proj, name } => uvb.pp(name).add(proj),
            Self::NoOp => {}
        }
    }
}

/// One layer or final norm of the stack's [`NormKind`].
pub enum Norm {
    Rms(RmsNorm),
    Gemma(GemmaRmsNorm),
    Layer(LayerNorm),
    Layer1p {
        inner: LayerNorm,
        stored_weight: Tensor,
        bias: Tensor,
    },
    F32Rms(F32RmsNorm),
    /// No stored weights: unit scale, zero shift.
    Bare(LayerNorm),
    /// The same of an RMS norm.
    BareRms(RmsNorm),
    /// Equal parts of the features, each with its own norm.
    Split(Vec<Self>),
    PerHead {
        // ones and zeros, in f32 as the affine part is, so the result rounds once
        bare: LayerNorm,
        // `(heads, 1, head_dim)`
        weight: Tensor,
        bias: Option<Tensor>,
        stored_dtype: DType,
    },
    GroupedRms {
        // ones, `(width)`: the scale each run of features is normed with
        bare: Tensor,
        weight: Tensor,
        eps: f64,
    },
    Absent,
}

impl Norm {
    pub fn new(kind: NormKind, size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(match kind {
            NormKind::Rms => Self::Rms(RmsNorm::new(size, eps, vb)?),
            NormKind::Gemma => Self::Gemma(GemmaRmsNorm::new(size, eps, vb)?),
            NormKind::Layer => Self::Layer(layer_norm(size, eps, vb)?),
            NormKind::Layer1p => {
                let stored_weight = vb.get(size, "weight")?;
                let bias = vb.get(size, "bias")?;
                let inner = LayerNorm::new((&stored_weight + 1.)?, bias.clone(), eps);
                Self::Layer1p {
                    inner,
                    stored_weight,
                    bias,
                }
            }
            NormKind::LayerNoBias => {
                let config = LayerNormConfig {
                    affine: false,
                    ..eps.into()
                };
                Self::Layer(layer_norm(size, config, vb)?)
            }
            NormKind::F32Rms => Self::F32Rms(F32RmsNorm::new(size, eps, vb)?),
            NormKind::RmsNoWeight => Self::BareRms(RmsNorm::from_w(
                Tensor::ones(size, vb.dtype(), vb.device())?,
                eps,
            )?),
            NormKind::LayerNoAffine => Self::Bare(LayerNorm::new(
                Tensor::ones(size, vb.dtype(), vb.device())?,
                Tensor::zeros(size, vb.dtype(), vb.device())?,
                eps,
            )),
            NormKind::GroupedRms { width } => {
                if width == 0 || !size.is_multiple_of(width) {
                    inference_tensor::bail!("a norm of {size} features in runs of {width}");
                }
                Self::GroupedRms {
                    bare: Tensor::ones(width, DType::F32, vb.device())?,
                    weight: vb.get(size, "weight")?,
                    eps,
                }
            }
            NormKind::Absent => Self::Absent,
            NormKind::LayerPerHead | NormKind::LayerPerHeadNoBias => {
                inference_tensor::bail!("only q and k have heads to norm apart")
            }
        })
    }

    /// Over `(batch, heads, tokens, head_dim)`.
    fn per_head(
        kind: NormKind,
        (heads, head_dim): (usize, usize),
        eps: f64,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        // StableLM stores a norm for each head
        let first = format!("{HEAD_NORMS}.0.weight");
        let stored = |name: &str| {
            let table = if vb.contains_tensor(&first) {
                let norm = |head| vb.pp(HEAD_NORMS).pp(head).get(head_dim, name);
                Tensor::stack(&(0..heads).map(norm).collect::<Result<Vec<_>>>()?, 0)?
            } else {
                vb.get((heads, head_dim), name)?
            };
            table.unsqueeze(1)?.to_dtype(DType::F32)
        };
        Ok(Self::PerHead {
            weight: stored("weight")?,
            bias: match kind {
                NormKind::LayerPerHeadNoBias => None,
                _ => Some(stored("bias")?),
            },
            bare: LayerNorm::new(
                Tensor::ones(head_dim, DType::F32, vb.device())?,
                Tensor::zeros(head_dim, DType::F32, vb.device())?,
                eps,
            ),
            stored_dtype: vb.dtype(),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::PerHead {
                bare, weight, bias, ..
            } => {
                let wide = xs.contiguous()?.to_dtype(DType::F32)?;
                let scaled = bare.forward(&wide)?.broadcast_mul(weight)?;
                match bias {
                    Some(bias) => scaled.broadcast_add(bias)?,
                    None => scaled,
                }
                .to_dtype(xs.dtype())
            }
            Self::GroupedRms { bare, weight, eps } => {
                let width = bare.dim(0)?;
                let runs = xs.dim(D::Minus1)? / width;
                let mut grouped = xs.dims().to_vec();
                grouped.pop();
                grouped.extend([runs, width]);
                crate::ops::rms_norm(
                    &xs.to_dtype(DType::F32)?.reshape(grouped)?,
                    bare,
                    *eps as f32,
                )?
                .reshape(xs.shape())?
                .broadcast_mul(&weight.to_dtype(DType::F32)?)?
                .to_dtype(xs.dtype())
            }
            Self::Rms(norm) | Self::BareRms(norm) => norm.forward(xs),
            Self::Gemma(norm) => norm.forward(xs),
            Self::Layer(norm) | Self::Bare(norm) | Self::Layer1p { inner: norm, .. } => {
                norm.forward(xs)
            }
            Self::F32Rms(norm) => norm.forward(xs),
            Self::Absent => Ok(xs.clone()),
            Self::Split(norms) => {
                let width = xs.dim(D::Minus1)? / norms.len();
                let parts = norms
                    .iter()
                    .enumerate()
                    .map(|(i, norm)| {
                        norm.forward(&xs.narrow(D::Minus1, i * width, width)?.contiguous()?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Tensor::cat(&parts, D::Minus1)
            }
        }
    }

    /// `self(x) + residual`, fused for the RMS norms.
    fn forward_residual(&self, x: &Tensor, residual: &Tensor) -> Result<Tensor> {
        match self {
            Self::Rms(norm) | Self::BareRms(norm) => norm.forward_residual(x, residual),
            Self::Gemma(norm) => norm.forward_residual(x, residual),
            Self::F32Rms(norm) => norm.forward_residual(x, residual),
            Self::Layer(_)
            | Self::Layer1p { .. }
            | Self::Bare(_)
            | Self::Split(_)
            | Self::PerHead { .. }
            | Self::GroupedRms { .. }
            | Self::Absent => self.forward(x)? + residual,
        }
    }

    /// `self(x) + residual` where `x` is in F32 (e.g. a wide post-norm MLP output), normalizing
    /// in F32 before casting back to `residual.dtype()`.
    fn forward_residual_f32(&self, x: &Tensor, residual: &Tensor) -> Result<Tensor> {
        let dtype = residual.dtype();
        let normed = match self {
            Self::Rms(norm) | Self::BareRms(norm) => {
                crate::ops::rms_norm(x, &norm.weight().to_dtype(DType::F32)?, norm.eps() as f32)?
            }
            Self::Gemma(norm) => {
                crate::ops::rms_norm(x, &norm.weight().to_dtype(DType::F32)?, norm.eps() as f32)?
            }
            Self::F32Rms(norm) => norm.forward(x)?,
            _ => self.forward(&x.to_dtype(dtype)?)?,
        };
        normed.to_dtype(dtype)? + residual
    }

    /// `x + residual` and self of it, fused for the RMS norms.
    fn forward_add(&self, x: &Tensor, residual: &Tensor) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Rms(norm) | Self::BareRms(norm) => norm.forward_add_rms_norm(x, residual),
            Self::Gemma(norm) => norm.forward_add_rms_norm(x, residual),
            Self::F32Rms(_)
            | Self::Layer(_)
            | Self::Layer1p { .. }
            | Self::Bare(_)
            | Self::Split(_)
            | Self::PerHead { .. }
            | Self::GroupedRms { .. }
            | Self::Absent => {
                let xs = (x + residual)?;
                let normed = self.forward(&xs)?;
                Ok((xs, normed))
            }
        }
    }

    /// `self(x) + residual` and `next` of it, fused; both norms are of one kind.
    fn forward_residual_then_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        next: &Self,
    ) -> Result<(Tensor, Tensor)> {
        match (self, next) {
            (Self::Rms(norm), Self::Rms(next)) | (Self::BareRms(norm), Self::BareRms(next)) => {
                norm.forward_residual_then_rms_norm(x, residual, next)
            }
            (Self::Gemma(norm), Self::Gemma(next)) => {
                norm.forward_residual_then_rms_norm(x, residual, next)
            }
            (Self::F32Rms(norm), Self::F32Rms(next)) => {
                norm.forward_residual_then_rms_norm(x, residual, next)
            }
            (Self::Layer(_), Self::Layer(_))
            | (Self::Layer1p { .. }, Self::Layer1p { .. })
            | (Self::Bare(_), Self::Bare(_))
            | (Self::GroupedRms { .. }, Self::GroupedRms { .. })
            | (Self::Absent, Self::Absent) => {
                let xs = self.forward_residual(x, residual)?;
                let normed = next.forward(&xs)?;
                Ok((xs, normed))
            }
            _ => unreachable!("a stack's norms share one kind"),
        }
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        match self {
            Self::Rms(norm) => uvb.add(norm),
            Self::Gemma(norm) => uvb.add(norm),
            Self::Layer(norm) => uvb.add(norm),
            Self::Layer1p {
                stored_weight,
                bias,
                ..
            } => {
                uvb.add_tensor("weight", stored_weight.clone());
                uvb.add_tensor("bias", bias.clone());
            }
            Self::F32Rms(norm) => uvb.add(norm),
            Self::Bare(_) | Self::BareRms(_) | Self::Absent => {}
            Self::GroupedRms { weight, .. } => uvb.add_tensor("weight", weight.clone()),
            Self::Split(_) => unreachable!("each part goes under its own name"),
            Self::PerHead {
                weight,
                bias,
                stored_dtype,
                ..
            } => {
                for (name, tensor) in [("weight", Some(weight)), ("bias", bias.as_ref())] {
                    if let Some(tensor) = tensor {
                        let rows = tensor.squeeze(1).and_then(|t| t.to_dtype(*stored_dtype));
                        uvb.add_tensor(name, rows.expect("one row a head"));
                    }
                }
            }
        }
    }

    /// An RMS norm's multiplier (`1 + weight` for Gemma's) and eps, for the RoPE kernel that fuses it.
    fn rms_params(&self) -> Option<(&Tensor, f64)> {
        match self {
            Self::Rms(norm) | Self::BareRms(norm) => Some((norm.weight(), norm.eps())),
            Self::Gemma(norm) => Some((norm.weight(), norm.eps())),
            Self::Layer(_)
            | Self::Layer1p { .. }
            | Self::F32Rms(_)
            | Self::Bare(_)
            | Self::Split(_)
            | Self::PerHead { .. }
            | Self::GroupedRms { .. }
            | Self::Absent => None,
        }
    }
}

/// A layer's norms under [`NormNames`]: pre-norm, or the sandwich with norms after attention and feed-forward too.
pub struct LayerNorms {
    pub input: Option<Norm>,
    pub pre_ffn: Option<Norm>,
    pub post: Option<(Norm, Norm)>,
}

/// The hyper-connections around a pre-norm layer's two blocks, over `(batch, tokens, streams, hidden)` in F32.
pub struct LayerStreams {
    attn: HyperConnection,
    ffn: HyperConnection,
    // what the blocks between them run in
    dtype: DType,
}

impl LayerStreams {
    fn new(
        spec: &StreamSpec,
        shape: &StackShape<'_>,
        load: &LayerLoad<'_>,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let vb = load.mapper.set_device(load.layer_idx, vb.clone(), false);
        let connection = |path: [&str; 2]| {
            let vb = if path[1].is_empty() {
                vb.pp(path[0])
            } else {
                vb.pp(path[0]).pp(path[1])
            };
            HyperConnection::load_from_spec(shape.hidden_size, spec, shape.rms_norm_eps, &vb)
        };
        Ok(Self {
            attn: connection(spec.attn)?,
            ffn: connection(spec.ffn)?,
            dtype: vb.dtype(),
        })
    }
}

struct StackStreams {
    spec: StreamSpec,
    head: Option<HyperHead>,
}

thread_local! {
    // the layer a calibration pass on this thread may stop after (usize::MAX: none)
    static CALIBRATION_STOP: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    static STREAM_LAYERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The message a decoder stack's forward stops with after the layer [`stop_after_layer`] names.
pub const CALIBRATION_STOPPED: &str = "the calibration pass stopped after its layer";

/// Ends a [`stream_layers`] scope.
pub struct StreamLayers(bool);

impl Drop for StreamLayers {
    fn drop(&mut self) {
        STREAM_LAYERS.with(|stream| stream.set(self.0));
    }
}

/// Until the guard drops, a standard decoder stack loaded on this thread builds no layers, only what rebuilds them
/// one at a time ([`crate::model::LayerStream`]): for a converter that streams the model, never running it whole.
pub fn stream_layers() -> StreamLayers {
    StreamLayers(STREAM_LAYERS.with(|stream| stream.replace(true)))
}

/// Until the guard drops, stacks load all their layers again: a tower's stack that no layer stream rebuilds.
pub fn load_all_layers() -> StreamLayers {
    StreamLayers(STREAM_LAYERS.with(|stream| stream.replace(false)))
}

/// Whether a [`stream_layers`] scope is open on this thread: a stack loaded now builds none of its layers.
pub fn layers_streamed() -> bool {
    STREAM_LAYERS.get()
}

/// Ends a [`stop_after_layer`] scope.
pub struct CalibrationStop(usize);

impl Drop for CalibrationStop {
    fn drop(&mut self) {
        CALIBRATION_STOP.with(|stop| stop.set(self.0));
    }
}

/// Until the guard drops, a decoder stack's forward on this thread runs layers up to `layer` and then fails with
/// [`CALIBRATION_STOPPED`]: a calibration pass that collects one layer's inputs needs none after it.
pub fn stop_after_layer(layer: usize) -> CalibrationStop {
    CalibrationStop(CALIBRATION_STOP.with(|stop| stop.replace(layer)))
}

/// Pre-norm residual attention then feed-forward, the sandwich of Gemma 2 and GLM4, or a parallel layer (Phi-2's with one
/// norm, GPT-NeoX's with two).
pub struct DecoderLayer<A, F> {
    pub self_attn: A,
    pub mlp: F,
    pub norms: LayerNorms,
    pub streams: Option<LayerStreams>,
    pub pre_hook: Option<Arc<dyn PreLayerHook>>,
    /// How the attention's and the feed-forward's outputs join the stream, in place of plain adds.
    pub gated_residuals: Option<[GatedResidual; 2]>,
    pub layer_gains: Option<LoadedLayerGains>,
    pub residual_mlp: Option<LoadedResidualMlp>,
    /// The feed-forward reads the layer's input through `pre_ffn`.
    pub parallel: bool,
}

pub struct LoadedLayerGains {
    spec: LayerGainsSpec,
    attn: Tensor,
    mlp: Tensor,
    embed_skip: Tensor,
}

pub struct LoadedResidualMlp {
    spec: ResidualMlpSpec,
    norm: Norm,
    mlp: Box<dyn MlpLayer>,
}

mod layer_dyn {
    use super::{
        AttentionMask, FlashParams, KvCache, LayerAttention, LayerFfn, ModelForwardContext, Result,
        Tensor, TokenExperts,
    };

    pub(super) trait DynLayerAttention {
        fn is_noop(&self) -> bool;
        fn forward(
            &self,
            xs: &Tensor,
            attention_mask: &AttentionMask,
            kv_cache: Option<&mut KvCache>,
            ctx: &mut ModelForwardContext<'_>,
            layer_idx: usize,
            flash: Option<&FlashParams>,
        ) -> Result<Tensor>;
        #[allow(clippy::too_many_arguments)]
        fn forward_with_embed(
            &self,
            xs: &Tensor,
            embed_skip: Option<&Tensor>,
            attention_mask: &AttentionMask,
            kv_cache: Option<&mut KvCache>,
            ctx: &mut ModelForwardContext<'_>,
            layer_idx: usize,
            flash: Option<&FlashParams>,
        ) -> Result<Tensor>;
    }

    impl<A: LayerAttention> DynLayerAttention for A {
        fn is_noop(&self) -> bool {
            LayerAttention::is_noop(self)
        }
        fn forward(
            &self,
            xs: &Tensor,
            attention_mask: &AttentionMask,
            kv_cache: Option<&mut KvCache>,
            ctx: &mut ModelForwardContext<'_>,
            layer_idx: usize,
            flash: Option<&FlashParams>,
        ) -> Result<Tensor> {
            LayerAttention::forward(self, xs, attention_mask, kv_cache, ctx, layer_idx, flash)
        }
        fn forward_with_embed(
            &self,
            xs: &Tensor,
            embed_skip: Option<&Tensor>,
            attention_mask: &AttentionMask,
            kv_cache: Option<&mut KvCache>,
            ctx: &mut ModelForwardContext<'_>,
            layer_idx: usize,
            flash: Option<&FlashParams>,
        ) -> Result<Tensor> {
            LayerAttention::forward_with_embed(
                self,
                xs,
                embed_skip,
                attention_mask,
                kv_cache,
                ctx,
                layer_idx,
                flash,
            )
        }
    }

    pub(super) trait DynLayerFfn {
        fn is_noop(&self) -> bool;
        fn forward_routed(&self, xs: &Tensor, experts: Option<&TokenExperts>) -> Result<Tensor>;
        fn forward_in_layer(
            &self,
            xs: &Tensor,
            layer_input: &Tensor,
            experts: Option<&TokenExperts>,
        ) -> Result<Tensor>;
        fn forward_f16_wide(&self, xs: &Tensor) -> Result<Option<Tensor>>;
    }

    impl<F: LayerFfn> DynLayerFfn for F {
        fn is_noop(&self) -> bool {
            LayerFfn::is_noop(self)
        }
        fn forward_routed(&self, xs: &Tensor, experts: Option<&TokenExperts>) -> Result<Tensor> {
            LayerFfn::forward_routed(self, xs, experts)
        }
        fn forward_in_layer(
            &self,
            xs: &Tensor,
            layer_input: &Tensor,
            experts: Option<&TokenExperts>,
        ) -> Result<Tensor> {
            LayerFfn::forward_in_layer(self, xs, layer_input, experts)
        }
        fn forward_f16_wide(&self, xs: &Tensor) -> Result<Option<Tensor>> {
            LayerFfn::forward_f16_wide(self, xs)
        }
    }
}

struct LayerWrap<'a> {
    norms: &'a LayerNorms,
    streams: Option<&'a LayerStreams>,
    pre_hook: Option<&'a dyn PreLayerHook>,
    gated_residuals: Option<&'a [GatedResidual; 2]>,
    layer_gains: Option<&'a LoadedLayerGains>,
    residual_mlp: Option<&'a LoadedResidualMlp>,
    parallel: bool,
}

struct LayerForwardArgs<'a, 'b> {
    xs: &'a Tensor,
    embed_skip: Option<&'a Tensor>,
    attention_mask: &'a AttentionMask,
    kv_cache: Option<&'a mut KvCache>,
    ctx: &'a mut ModelForwardContext<'b>,
    layer_idx: usize,
    flash: Option<&'a FlashParams>,
}

fn forward_layer_dyn(
    self_attn: &dyn layer_dyn::DynLayerAttention,
    mlp: &dyn layer_dyn::DynLayerFfn,
    wrap: LayerWrap<'_>,
    args: LayerForwardArgs<'_, '_>,
) -> Result<Tensor> {
    let LayerForwardArgs {
        xs,
        embed_skip,
        attention_mask,
        kv_cache,
        ctx,
        layer_idx,
        flash,
    } = args;
    let hooked;
    let xs = match wrap.pre_hook {
        Some(hook) => {
            hooked = hook.forward(xs, ctx, layer_idx)?;
            &hooked
        }
        None => xs,
    };
    if let Some(streams) = wrap.streams {
        let norm = |norm: &Option<Norm>, xs: Tensor| match norm {
            Some(norm) => norm.forward(&xs),
            None => Ok(xs),
        };
        let (out, mix) = streams.attn.pre_collapse(xs)?;
        let out = norm(&wrap.norms.input, out.to_dtype(streams.dtype)?)?;
        let out = self_attn.forward(&out, attention_mask, kv_cache, ctx, layer_idx, flash)?;
        let out = match &wrap.norms.post {
            Some((post_attn, _)) => post_attn.forward(&out)?,
            None => out,
        };
        let xs = streams.attn.post_merge(&out, xs, &mix)?;
        let (out, mix) = streams.ffn.pre_collapse(&xs)?;
        let out = norm(&wrap.norms.pre_ffn, out.to_dtype(streams.dtype)?)?;
        let out = mlp.forward_routed(&out, ctx.token_experts())?;
        let out = match &wrap.norms.post {
            Some((_, post_ffn)) => post_ffn.forward(&out)?,
            None => out,
        };
        return streams.ffn.post_merge(&out, &xs, &mix);
    }
    if self_attn.is_noop() || mlp.is_noop() {
        let mut h = xs.clone();
        if !self_attn.is_noop() {
            let normed = match &wrap.norms.input {
                Some(input) => input.forward(&h)?,
                None => h.clone(),
            };
            let attn_out =
                self_attn.forward(&normed, attention_mask, kv_cache, ctx, layer_idx, flash)?;
            h = (h + attn_out)?;
        }
        if !mlp.is_noop() {
            let normed = match &wrap.norms.pre_ffn {
                Some(pre_ffn) => pre_ffn.forward(&h)?,
                None => h.clone(),
            };
            let mlp_out = mlp.forward_in_layer(&normed, xs, ctx.token_experts())?;
            h = (h + mlp_out)?;
        }
        return Ok(h);
    }
    let residual = xs;
    let normed = match &wrap.norms.input {
        Some(input) => input.forward(xs)?,
        None => xs.clone(),
    };
    let xs = self_attn.forward_with_embed(
        &normed,
        embed_skip,
        attention_mask,
        kv_cache,
        ctx,
        layer_idx,
        flash,
    )?;
    let xs = match wrap.layer_gains {
        Some(gains) => xs
            .to_dtype(DType::F32)?
            .broadcast_mul(&gains.attn)?
            .to_dtype(xs.dtype())?,
        None => xs,
    };
    if let Some([attn, ffn]) = wrap.gated_residuals {
        let xs = attn.forward(&xs, residual)?;
        let mlp_in = match &wrap.norms.pre_ffn {
            Some(norm) => norm.forward(&xs)?,
            None => xs.clone(),
        };
        let mlp_out = mlp.forward_in_layer(&mlp_in, residual, ctx.token_experts())?;
        return ffn.forward(&mlp_out, &xs);
    }
    let Some(pre_ffn) = &wrap.norms.pre_ffn else {
        if let Some((post_attn, post_ffn)) = &wrap.norms.post {
            // post-norm: each sublayer's output is normed before its residual add
            let xs = post_attn.forward_residual(&xs, residual)?;
            if xs.dtype() == DType::F16
                && let Some(mlp_out) = mlp.forward_f16_wide(&xs)?
            {
                return post_ffn.forward_residual_f32(&mlp_out, &xs);
            }
            let mlp_out = mlp.forward_in_layer(&xs, residual, ctx.token_experts())?;
            return post_ffn.forward_residual(&mlp_out, &xs);
        }
        let mlp_out = mlp.forward_in_layer(&normed, residual, ctx.token_experts())?;
        return (xs + mlp_out)? + residual;
    };
    if wrap.parallel {
        if let Some(res) = wrap.residual_mlp {
            let ffn_inp = (xs + residual)?;
            let res_out = res.mlp.forward(&res.norm.forward(&ffn_inp)?)?;
            let ffn_out = (res_out + ffn_inp)?;
            let moe_in = pre_ffn.forward(residual)?;
            let moe_out = mlp.forward_in_layer(&moe_in, residual, ctx.token_experts())?;
            return ffn_out + moe_out;
        }
        let mlp_in = pre_ffn.forward(residual)?;
        let mlp_out = mlp.forward_in_layer(&mlp_in, residual, ctx.token_experts())?;
        return (xs + mlp_out)? + residual;
    }
    let Some((post_attn, post_ffn)) = &wrap.norms.post else {
        let layer_input = residual;
        let (residual, normed) = pre_ffn.forward_add(&xs, residual)?;
        let mlp_out = mlp.forward_in_layer(&normed, layer_input, ctx.token_experts())?;
        let out = match wrap.layer_gains {
            Some(gains) => {
                let mlp_out = mlp_out
                    .to_dtype(DType::F32)?
                    .broadcast_mul(&gains.mlp)?
                    .to_dtype(mlp_out.dtype())?;
                let mut out = (residual + mlp_out)?;
                if let Some(skip) = embed_skip {
                    let scaled = skip
                        .to_dtype(DType::F32)?
                        .broadcast_mul(&gains.embed_skip)?
                        .to_dtype(out.dtype())?;
                    out = (out + scaled)?;
                }
                out
            }
            None => (residual + mlp_out)?,
        };
        return Ok(out);
    };
    let (xs, mlp_in) = post_attn.forward_residual_then_norm(&xs, residual, pre_ffn)?;
    let mlp_out = mlp.forward_in_layer(&mlp_in, residual, ctx.token_experts())?;
    post_ffn.forward_residual(&mlp_out, &xs)
}

impl<A: LayerAttention, F: LayerFfn> DecoderLayer<A, F> {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        xs: &Tensor,
        embed_skip: Option<&Tensor>,
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        flash: Option<&FlashParams>,
    ) -> Result<Tensor> {
        forward_layer_dyn(
            &self.self_attn,
            &self.mlp,
            LayerWrap {
                norms: &self.norms,
                streams: self.streams.as_ref(),
                pre_hook: self.pre_hook.as_deref(),
                gated_residuals: self.gated_residuals.as_ref(),
                layer_gains: self.layer_gains.as_ref(),
                residual_mlp: self.residual_mlp.as_ref(),
                parallel: self.parallel,
            },
            LayerForwardArgs {
                xs,
                embed_skip,
                attention_mask,
                kv_cache,
                ctx,
                layer_idx,
                flash,
            },
        )
    }
}

/// Each layer attends through `full`, or through `sliding` when it has a window; either is built only if used.
pub struct LayerMasks {
    full: Option<DeviceMappedMask>,
    sliding: Option<DeviceMappedMask>,
    flash: Option<FlashParams>,
}

impl LayerMasks {
    /// Masks a model built itself, with the flash parameters they need when not the call's own.
    pub fn new(
        full: Option<DeviceMappedMask>,
        sliding: Option<DeviceMappedMask>,
        flash: Option<FlashParams>,
    ) -> Self {
        Self {
            full,
            sliding,
            flash,
        }
    }
}

/// Embeddings, layers and final norm: the part a causal LM and an embedder share.
pub struct DecoderStack<A = AttentionBlock, F = Ffn> {
    pub embed_tokens: Arc<dyn QuantMethod>,
    embeds_only: bool,
    pub layers: Vec<DecoderLayer<A, F>>,
    norm: Norm,
    streams: Option<StackStreams>,
    loops: LayerLoops,
    norm_names: NormNames,
    module_names: ModuleNames,
    embed_scale: Option<f64>,
    embed_norm: Option<(&'static str, Norm)>,
    learned_positions: Option<(PositionTable, Tensor)>,
    dtype: DType,
    sliding_window: Option<usize>,
    has_full_layers: bool,
    pub device: Device,
    pub mapper: Box<dyn DeviceMapper + Send + Sync>,
    // rebuilds any of the layers on a device of a converter's choosing
    rebuild: Option<stream::LayerRebuild<A, F>>,
    control_vectors: crate::control_vectors::ControlVectorSlot,
    hidden_size: usize,
    layer_devices: Vec<Device>,
}

/// One layer from its weights under `vb`: the builder's halves and the norms around them.
pub fn build_layer<B: LayerBuilder>(
    builder: &B,
    shape: &StackShape<'_>,
    load: &LayerLoad<'_>,
    vb: ShardedVarBuilder,
) -> Result<DecoderLayer<B::Attention, B::Ffn>> {
    let (self_attn, mlp) = builder.build(load, vb.clone())?;
    let pre_hook = builder.pre_hook(load, &vb)?;
    let norm = |name: &str| {
        let norm_vb = name
            .split('.')
            .fold(vb.clone(), |builder, part| builder.pp(part));
        Norm::new(
            shape.norm,
            shape.hidden_size,
            shape.rms_norm_eps,
            load.mapper.set_device(load.layer_idx, norm_vb, false),
        )
    };
    let names = shape.norm_names;
    let post_ffn_name = names.resolve_post_ffn(mlp.moe_experts());
    let post = match (names.input, names.post_attn, post_ffn_name, names.pre_ffn) {
        (_, Some(post_attn), Some(post_ffn), Some(_))
        | (None, Some(post_attn), Some(post_ffn), None) => {
            Some((norm(post_attn)?, norm(post_ffn)?))
        }
        (Some(_), None, None, _) => None,
        _ => inference_tensor::bail!(
            "a layer is pre-norm, a sandwich naming both post norms and pre_ffn, or post-norm with both post norms only"
        ),
    };
    Ok(DecoderLayer {
        norms: LayerNorms {
            input: names
                .input
                .filter(|_| !self_attn.is_noop())
                .map(norm)
                .transpose()?,
            pre_ffn: names
                .pre_ffn
                .filter(|_| !mlp.is_noop())
                .map(norm)
                .transpose()?,
            post,
        },
        self_attn,
        mlp,
        streams: shape
            .streams
            .map(|spec| LayerStreams::new(spec, shape, load, &vb))
            .transpose()?,
        pre_hook,
        parallel: shape.parallel_residual,
        gated_residuals: shape
            .gated_residuals
            .map(|spec| -> Result<_> {
                let vb = load.mapper.set_device(load.layer_idx, vb.clone(), false);
                let branch = |names| GatedResidual::new(spec, names, shape.hidden_size, &vb);
                Ok([branch(spec.attn)?, branch(spec.ffn)?])
            })
            .transpose()?,
        layer_gains: shape
            .layer_gains
            .map(|spec| -> Result<_> {
                let vb = load.mapper.set_device(load.layer_idx, vb.clone(), false);
                let scalar = |(module, name): (&str, &str)| {
                    vb.pp(module)
                        .get_with_hints_dtype(1, name, Default::default(), DType::F32)
                };
                Ok(LoadedLayerGains {
                    spec,
                    attn: scalar(spec.attn)?,
                    mlp: scalar(spec.mlp)?,
                    embed_skip: scalar(spec.embed_skip)?,
                })
            })
            .transpose()?,
        residual_mlp: shape
            .residual_mlp
            .map(|spec| -> Result<_> {
                let res_norm = norm(spec.norm)?;
                let res_vb =
                    load.mapper
                        .set_device(load.layer_idx, vb.pp(spec.name), load.loading_isq);
                let res_mlp: Box<dyn MlpLayer> = Box::new(Mlp::new_named(
                    res_vb,
                    shape.hidden_size,
                    spec.intermediate_size,
                    shape.quantization_config,
                    Activation::Silu,
                    false,
                    spec.projections,
                    load.comm,
                )?);
                Ok(LoadedResidualMlp {
                    spec,
                    norm: res_norm,
                    mlp: res_mlp,
                })
            })
            .transpose()?,
    })
}

impl DecoderStack {
    /// `tied_lm_head` names the head an untied-in-name, tied-in-fact UQFF may carry; `None` for an embedder.
    pub fn new(
        spec: &DecoderSpec,
        vb_m: ShardedVarBuilder,
        tied_lm_head: Option<ShardedVarBuilder>,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: &AttentionImplementation,
    ) -> Result<Self> {
        // a NoPE layer skips the RoPE step that carries the temperature
        if !spec.no_rope_layers.is_empty() && spec.attention_temperature.is_some() {
            inference_tensor::bail!("NoPE layers with attention temperature are not supported");
        }
        if let RopeKind::MRope { interleaved, .. } = spec.rope {
            // interleaved M-RoPE fuses an RMS q/k norm before rotating; nothing else rides along
            let fused_qk_norm = interleaved
                && matches!(spec.qk_norm, Some(QkNorm::BeforeRope { .. }))
                && matches!(
                    spec.qk_norm_kind.unwrap_or(spec.norm),
                    NormKind::Rms | NormKind::Gemma
                );
            let norm_after = !interleaved && matches!(spec.qk_norm, Some(QkNorm::AfterRope { .. }));
            if spec.attention_temperature.is_some()
                || (spec.qk_norm.is_some() && !fused_qk_norm && !norm_after)
            {
                inference_tensor::bail!(
                    "M-RoPE takes no attention temperature, and q/k norm only fused before interleaved M-RoPE or after chunked M-RoPE"
                );
            }
        }
        if let Some(quant_cfg) = &spec.quantization_config {
            tracing::info!(
                "Using {} quantization: {}.",
                quant_cfg.name(),
                quant_cfg.get_bits_name(&vb_m)
            );
        }
        let dtype = vb_m.dtype();
        let vb_rope = vb_m.clone();
        let rebuild = {
            let (spec, vb_rope) = (spec.clone(), vb_m.clone());
            Box::new(move |load: &LayerLoad<'_>, vb: ShardedVarBuilder| {
                let rope = |kind, head_dim| -> Result<_> {
                    let rope = spec.rope(kind, head_dim, &vb_rope, load.device, is_gptx, dtype)?;
                    Ok(HashMap::from([(load.device.location(), Arc::new(rope))]))
                };
                let builder = StandardLayers {
                    spec: &spec,
                    ropes: rope(&spec.rope, spec.head_dim)?,
                    local_ropes: spec
                        .local_rope
                        .as_ref()
                        .map(|kind| rope(kind, spec.head_dim_of(true)))
                        .transpose()?,
                };
                build_layer(&builder, &spec.shape(), load, vb)
            })
        };
        Self::new_rebuilding(
            spec.shape(),
            vb_m,
            tied_lm_head,
            normal_loading_metadata,
            attention_mechanism,
            rebuild,
            |mapper, real_device| {
                let ropes_of = |kind: &RopeKind, head_dim| {
                    crate::device_map::per_layer_device(
                        mapper,
                        spec.num_layers(),
                        real_device,
                        |device| {
                            let dtype = mapper.activation_dtype_on(device).unwrap_or(dtype);
                            spec.rope(kind, head_dim, &vb_rope, device, is_gptx, dtype)
                        },
                    )
                };
                Ok(StandardLayers {
                    spec,
                    ropes: ropes_of(&spec.rope, spec.head_dim)?,
                    local_ropes: spec
                        .local_rope
                        .as_ref()
                        .map(|kind| ropes_of(kind, spec.head_dim_of(true)))
                        .transpose()?,
                })
            },
        )
    }
}

impl<A: LayerAttention, F: LayerFfn> DecoderStack<A, F> {
    /// The stack with layers from the builder `make` returns once the device mapper is known.
    pub fn new_with<B: LayerBuilder<Attention = A, Ffn = F>>(
        shape: StackShape<'_>,
        vb_m: ShardedVarBuilder,
        tied_lm_head: Option<ShardedVarBuilder>,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: &AttentionImplementation,
        make: impl FnOnce(&dyn DeviceMapper, &Device) -> Result<B>,
    ) -> Result<Self> {
        Self::new_with_layers(
            shape,
            vb_m,
            tied_lm_head,
            normal_loading_metadata,
            attention_mechanism,
            true,
            make,
        )
    }

    /// As [`Self::new_with`], for a stack whose layers `build` also builds one at a time: none are loaded while
    /// [`stream_layers`] is on.
    pub fn new_rebuilding<B: LayerBuilder<Attention = A, Ffn = F>>(
        shape: StackShape<'_>,
        vb_m: ShardedVarBuilder,
        tied_lm_head: Option<ShardedVarBuilder>,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: &AttentionImplementation,
        build: stream::BuildLayer<A, F>,
        make: impl FnOnce(&dyn DeviceMapper, &Device) -> Result<B>,
    ) -> Result<Self> {
        // the passes over a loop each read the layers the last one left
        let rebuilds = shape.loops.count == 1;
        let rebuild = stream::LayerRebuild {
            build,
            units: (0..shape.layer_windows.len())
                .map(|layer| layer..layer + 1)
                .collect(),
            vb_m: vb_m.clone(),
            attention: *attention_mechanism,
            names: shape.module_names,
            quantization_config: shape.quantization_config.clone(),
            vocab_size: shape.vocab_size,
            embed_dim: shape.embed_dim.unwrap_or(shape.hidden_size),
            learned_positions: shape.learned_positions,
            hidden_size: shape.hidden_size,
            head: None,
            planes: Default::default(),
            has_embed_skip: shape.layer_gains.is_some(),
        };
        let mut stack = Self::new_with_layers(
            shape,
            vb_m,
            tied_lm_head,
            normal_loading_metadata,
            attention_mechanism,
            !(rebuilds && STREAM_LAYERS.get()),
            make,
        )?;
        stack.rebuild = rebuilds.then_some(rebuild);
        Ok(stack)
    }

    /// Builds and runs the layers of each of `units` together when they are built one at a time.
    pub fn stream_together(&mut self, units: Vec<std::ops::Range<usize>>) {
        if let Some(rebuild) = &mut self.rebuild {
            rebuild.units = units;
        }
    }

    fn new_with_layers<B: LayerBuilder<Attention = A, Ffn = F>>(
        shape: StackShape<'_>,
        vb_m: ShardedVarBuilder,
        tied_lm_head: Option<ShardedVarBuilder>,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: &AttentionImplementation,
        with_layers: bool,
        make: impl FnOnce(&dyn DeviceMapper, &Device) -> Result<B>,
    ) -> Result<Self> {
        // one sliding mask serves every sliding layer
        let first_window = shape.layer_windows.iter().flatten().next();
        if shape
            .layer_windows
            .iter()
            .flatten()
            .any(|window| Some(window) != first_window)
        {
            inference_tensor::bail!(
                "decoder layers slide over different windows: {:?}",
                shape.layer_windows
            );
        }
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let real_device = &normal_loading_metadata.real_device;
        let dtype = vb_m.dtype();
        let names = shape.module_names;
        let embed_vb = mapper.set_nm_device(vb_m.pp(names.embed_tokens), loading_isq);
        let embed_dim = shape.embed_dim.unwrap_or(shape.hidden_size);
        let embed_tokens = match tied_lm_head {
            _ if shape.vocab_size == EMBEDS_ONLY => {
                let empty = Tensor::zeros((0, embed_dim), dtype, real_device)?;
                Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                    Linear::new(empty, None),
                ))?) as Arc<dyn QuantMethod>
            }
            Some(head) => embedding_with_legacy_tied_uqff(
                shape.vocab_size,
                embed_dim,
                embed_vb,
                shape
                    .tie_word_embeddings
                    .then(|| mapper.set_nm_device(head, loading_isq)),
                shape.quantization_config,
            )?,
            None => embedding(
                shape.vocab_size,
                embed_dim,
                embed_vb,
                shape.quantization_config,
            )?,
        };

        let builder = make(&*mapper, real_device)?;
        let vb_l = vb_m.pp(names.layers);
        let layers = NiceProgressBar::<_, 'b'>(
            0..if with_layers {
                shape.layer_windows.len()
            } else {
                0
            },
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| -> Result<DecoderLayer<A, F>> {
            let device = mapper.device_for(layer_idx, false).unwrap_or(real_device);
            let comm = mapper.get_comm_for(layer_idx)?;
            let load = LayerLoad {
                mapper: &*mapper,
                layer_idx,
                loading_isq,
                comm: &comm,
                device,
                attention: attention_mechanism,
            };
            build_layer(&builder, &shape, &load, vb_l.pp(layer_idx))
        })?;
        let norm = Norm::new(
            shape.last_norm_kind.unwrap_or(shape.norm),
            shape.hidden_size,
            shape.rms_norm_eps,
            mapper.set_nm_device(vb_m.pp(shape.norm_names.last), false),
        )?;
        let embed_norm = shape
            .embed_norm
            .map(|EmbedNorm { kind, name }| {
                let vb = mapper.set_nm_device(vb_m.pp(name), false);
                let norm = Norm::new(kind, embed_dim, shape.rms_norm_eps, vb)?;
                Ok::<_, inference_tensor::Error>((name, norm))
            })
            .transpose()?;
        let learned_positions = shape
            .learned_positions
            .map(|table| {
                let vb = mapper.set_nm_device(vb_m.clone(), false);
                Ok::<_, inference_tensor::Error>((table, table.load(shape.hidden_size, &vb)?))
            })
            .transpose()?;
        let streams = shape
            .streams
            .map(|spec| {
                let head = match spec.head {
                    StreamHead::Learned { module, param } => {
                        let vb = mapper.set_nm_device(vb_m.pp(module), false);
                        Some(HyperHead::load(
                            shape.hidden_size,
                            spec.count,
                            spec.eps,
                            shape.rms_norm_eps,
                            &vb,
                            Some(param),
                        )?)
                    }
                    StreamHead::Mean => None,
                };
                Ok::<_, inference_tensor::Error>(StackStreams { spec: *spec, head })
            })
            .transpose()?;
        let layer_devices: Vec<Device> = (0..layers.len())
            .map(|layer| {
                mapper
                    .device_for(layer, false)
                    .unwrap_or(real_device)
                    .clone()
            })
            .collect();
        // the K/V of the passes after the first is on the non-mapped device
        if shape.loops.count > 1
            && layer_devices
                .iter()
                .any(|device| !device.same_device(real_device))
        {
            inference_tensor::bail!("a stack that loops over its layers runs on one device");
        }
        Ok(Self {
            embeds_only: shape.vocab_size == EMBEDS_ONLY,
            loops: shape.loops,
            embed_tokens,
            layers,
            norm,
            streams,
            norm_names: shape.norm_names,
            module_names: shape.module_names,
            embed_scale: shape.embed_scale,
            embed_norm,
            learned_positions,
            dtype,
            sliding_window: shape.sliding_window(),
            has_full_layers: shape.window_keeps_prompt
                || shape.layer_windows.iter().any(Option::is_none),
            control_vectors: Default::default(),
            hidden_size: shape.hidden_size,
            layer_devices,
            device: real_device.clone(),
            mapper,
            rebuild: None,
        })
    }

    /// Steers the stack by `set` from its next forward, or stops with an empty one; whether its graphs need
    /// capturing again (a set attached where none was, or removed).
    pub fn set_control_vectors(
        &self,
        set: crate::control_vectors::ControlVectorSet,
    ) -> Result<bool> {
        self.control_vectors
            .replace(set, &self.layer_devices, self.hidden_size, self.dtype, None)
    }

    pub fn control_vectors(&self) -> crate::control_vectors::ControlVectorSet {
        self.control_vectors.current()
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_with(&*self.embed_tokens, input_ids)
    }

    fn embed_with(&self, table: &dyn QuantMethod, input_ids: &Tensor) -> Result<Tensor> {
        let xs = table.embedding_forward(input_ids, self.dtype)?;
        let xs = match self.embed_scale {
            Some(scale) => (xs * scale)?,
            None => xs,
        };
        match &self.embed_norm {
            Some((_, norm)) => norm.forward(&xs),
            None => Ok(xs),
        }
    }

    /// The full mask, and the sliding one when a layer slides, for this call's tokens after `past`.
    pub fn masks(
        &self,
        input_ids: &Tensor,
        dtype: DType,
        past: &dyn PastKvLenCache,
        is_first_prompt_chunk: bool,
    ) -> Result<LayerMasks> {
        let mask = |sliding_window| -> Result<DeviceMappedMask> {
            let mask = CausalMasker.make_causal_mask(
                input_ids,
                past,
                dtype,
                &CausalMaskConfig {
                    sliding_window,
                    ..Default::default()
                },
            )?;
            // PagedAttention prompt chunking
            let mask = if is_first_prompt_chunk {
                mask
            } else {
                AttentionMask::None
            };
            DeviceMappedMask::new(mask, &*self.mapper)
        };
        Ok(LayerMasks {
            full: self.has_full_layers.then(|| mask(None)).transpose()?,
            sliding: self
                .sliding_window
                .map(|window| mask(Some(window)))
                .transpose()?,
            flash: None,
        })
    }

    /// The normed hidden states for `xs` `(batch, tokens, hidden)`, sequences of one length after the `offset` positions
    /// their own `cache` holds, as a model that keeps its caches outside the engine (a speech decoder) steps them.
    pub fn forward_cached(
        &self,
        xs: Tensor,
        cache: &mut Vec<KvCache>,
        offset: usize,
    ) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let shape = Tensor::zeros((batch, tokens), DType::U32, xs.device())?;
        // causal over the cache and these tokens at any offset: a later call can carry many (a speech window)
        let masks = self.masks(&shape, xs.dtype(), &*cache, true)?;
        let offsets = vec![offset; batch];
        let context_lens = vec![(0, tokens); batch];
        let position_ids = vec![offset + tokens; batch];
        let flash = FlashParams::empty(true);
        let mut ctx =
            ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
        self.forward(xs, &masks, Some(cache), &mut ctx)
    }

    /// The normed hidden states of `xs` `(batch, tokens, hidden)` where every token reads every other, with no cache.
    pub fn forward_bidirectional(&self, xs: Tensor) -> Result<Tensor> {
        self.forward_unmasked(xs, None, 0)
    }

    /// As [`DecoderStack::forward_cached`], where each token reads the ones after it too.
    pub fn forward_block(
        &self,
        xs: Tensor,
        cache: &mut [KvCache],
        offset: usize,
    ) -> Result<Tensor> {
        self.forward_unmasked(xs, Some(cache), offset)
    }

    fn forward_unmasked(
        &self,
        xs: Tensor,
        cache: Option<&mut [KvCache]>,
        offset: usize,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = xs.dims3()?;
        let offsets = vec![offset; b_sz];
        let context_lens = vec![(0usize, seq_len); b_sz];
        let position_ids = vec![offset + seq_len; b_sz];
        let flash = FlashParams::empty(false);
        let masks = LayerMasks::new(
            Some(DeviceMappedMask::new(AttentionMask::None, &*self.mapper)?),
            None,
            Some(flash.clone()),
        );
        let mut ctx =
            ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
        self.forward(xs, &masks, cache, &mut ctx)
    }

    /// The normed hidden states; `cache` is `None` for an encoder pass over the call's tokens alone.
    pub fn forward(
        &self,
        xs: Tensor,
        masks: &LayerMasks,
        cache: Option<&mut [KvCache]>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        self.forward_hooked(xs, masks, cache, ctx, &|_, xs| Ok(xs))
    }

    /// As [`DecoderStack::forward`], passing each layer's output through `after_layer` with the layer's index.
    pub fn forward_hooked(
        &self,
        mut xs: Tensor,
        masks: &LayerMasks,
        mut cache: Option<&mut [KvCache]>,
        ctx: &mut ModelForwardContext<'_>,
        after_layer: &dyn Fn(usize, Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        if self.layers.is_empty() && self.rebuild.is_some() {
            inference_tensor::bail!(
                "this decoder stack was loaded to stream its layers, and holds none to run"
            );
        }
        if let Some((_, table)) = &self.learned_positions {
            let Some(positions) = ctx.text_positions(xs.device(), xs.dim(1)?)? else {
                inference_tensor::bail!("learned positions count a text's tokens");
            };
            xs = add_positions(&xs, table, positions)?;
        }
        let embed_skip = self
            .layers
            .first()
            .is_some_and(|layer| {
                layer.layer_gains.is_some() || layer.self_attn.uses_value_residual()
            })
            .then(|| xs.clone());
        xs = self.spread(xs)?;
        let passes = (0..self.loops.count).flat_map(|_| self.layers.iter().enumerate());
        for (kv_layer, (i, layer)) in passes.enumerate() {
            if i == 0 && kv_layer > 0 && self.loops.norm_each {
                xs = self
                    .norm
                    .forward(&self.mapper.cast_nm_device(&xs, false)?)?;
            }
            xs = self.mapper.map(xs, i)?;
            let skip = embed_skip
                .as_ref()
                .map(|skip| self.mapper.map(skip.clone(), i))
                .transpose()?;
            let layer_mask = match (&masks.sliding, &masks.full) {
                (Some(sliding), _) if layer.self_attn.sliding_window().is_some() => sliding,
                (_, Some(full)) => full,
                (Some(sliding), None) => sliding,
                (None, None) => unreachable!("a stack has a full or a sliding layer"),
            };
            let kv_cache = cache.as_deref_mut().map(|cache| &mut cache[kv_layer]);
            xs = layer.forward(
                &xs,
                skip.as_ref(),
                &layer_mask.get(xs.device()),
                kv_cache,
                ctx,
                kv_layer,
                masks.flash.as_ref(),
            )?;
            xs = self.control_vectors.apply(i, xs)?;
            xs = after_layer(i, xs)?;
            if CALIBRATION_STOP.with(|stop| i >= stop.get()) {
                inference_tensor::bail!("{CALIBRATION_STOPPED}");
            }
        }
        self.collapse_and_norm(&self.mapper.cast_nm_device(&xs, false)?)
    }

    // the embeddings as the first layer reads them: in each residual stream, where the stack has several
    fn spread(&self, xs: Tensor) -> Result<Tensor> {
        let Some(streams) = &self.streams else {
            return Ok(xs);
        };
        let (batch, tokens, hidden) = xs.dims3()?;
        xs.to_dtype(DType::F32)?
            .unsqueeze(2)?
            .broadcast_as((batch, tokens, streams.spec.count, hidden))?
            .contiguous()
    }

    // the last layer's states, on the final norm's device, as the head reads them
    fn collapse_and_norm(&self, xs: &Tensor) -> Result<Tensor> {
        match &self.streams {
            Some(streams) => {
                let xs = match &streams.head {
                    Some(head) => head.forward(xs)?,
                    None => xs.mean(2)?,
                }
                .to_dtype(self.dtype)?;
                self.norm.forward(&xs)
            }
            None => self.norm.forward(xs),
        }
    }

    /// The tensors ISQ leaves alone, under the stack's own prefix; `with_projections` for MoE-experts-only ISQ.
    pub fn residual_uvb(&self, uvb_m: &UnVarBuilder, with_projections: bool) {
        let modules = self.module_names;
        if !self.embeds_only {
            uvb_m.pp(modules.embed_tokens).add(&self.embed_tokens);
        }
        if let Some((name, norm)) = &self.embed_norm {
            norm.add_residual(&uvb_m.pp(name));
        }
        if let Some((table, weight)) = &self.learned_positions {
            uvb_m.pp(table.name).add_tensor(WEIGHT, weight.clone());
        }
        self.norm.add_residual(&uvb_m.pp(self.norm_names.last));
        if let Some(StackStreams {
            spec:
                StreamSpec {
                    head: StreamHead::Learned { module, param },
                    ..
                },
            head: Some(head),
        }) = &self.streams
        {
            head.add_residual(&uvb_m.pp(module), param);
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp(modules.layers).pp(layer_idx);
            let names = self.norm_names;
            if let (Some(StackStreams { spec, .. }), Some(streams)) =
                (&self.streams, &layer.streams)
            {
                for (path, connection) in [(spec.attn, &streams.attn), (spec.ffn, &streams.ffn)] {
                    let sub = if path[1].is_empty() {
                        uvb_l.pp(path[0])
                    } else {
                        uvb_l.pp(path[0]).pp(path[1])
                    };
                    connection.add_residual(&sub, Some(spec.param));
                }
            }
            if let (Some(input), Some(name)) = (&layer.norms.input, names.input) {
                input.add_residual(&uvb_l.pp(name));
            }
            if let (Some(pre_ffn), Some(name)) = (&layer.norms.pre_ffn, names.pre_ffn) {
                pre_ffn.add_residual(&uvb_l.pp(name));
            }
            let post_ffn_name = names.resolve_post_ffn(layer.mlp.moe_experts());
            if let (Some((post_attn, post_ffn)), Some(attn_name), Some(ffn_name)) =
                (&layer.norms.post, names.post_attn, post_ffn_name)
            {
                let sub = |name: &str| {
                    let mut parts = name.split('.');
                    let first = parts.next().expect("non-empty norm name");
                    parts.fold(uvb_l.pp(first), |u, part| u.pp(part))
                };
                post_attn.add_residual(&sub(attn_name));
                post_ffn.add_residual(&sub(ffn_name));
            }
            if let Some(hook) = &layer.pre_hook {
                hook.add_residual(&uvb_l, layer_idx);
            }
            for gated in layer.gated_residuals.iter().flatten() {
                gated.add_residual(&uvb_l);
            }
            if let Some(gains) = &layer.layer_gains {
                for ((module, tensor), value) in [
                    (gains.spec.attn, &gains.attn),
                    (gains.spec.mlp, &gains.mlp),
                    (gains.spec.embed_skip, &gains.embed_skip),
                ] {
                    uvb_l.pp(module).add_tensor(tensor, value.clone());
                }
            }
            if let Some(res) = &layer.residual_mlp {
                res.norm.add_residual(&uvb_l.pp(res.spec.norm));
                res.mlp.add_residual(&uvb_l.pp(res.spec.name));
            }
            layer.self_attn.add_residual(&uvb_l.pp(modules.self_attn));
            let uvb_ffn = uvb_l.pp(layer.mlp.name());
            layer.mlp.add_residual(&uvb_ffn);
            layer.mlp.add_layer_residual(&uvb_l);
            if with_projections {
                layer
                    .self_attn
                    .add_projections(&uvb_l.pp(modules.self_attn));
                layer.mlp.add_projections(&uvb_ffn);
            }
        }
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub enum DecisionHeadConfig {
    /// vllm-decision2's, over one question a prompt.
    Option(OptionHeadConfig),
    /// Clef's, over every question of a prompt.
    Joint(JointHeadConfig),
}

enum DecisionHead {
    Option(OptionHead),
    Joint(Box<JointHead>),
}

/// A [`DecoderStack`] under `model.` with an `lm_head`, as the engine runs a text model.
pub struct CausalLm<A = AttentionBlock, F = Ffn> {
    stack: DecoderStack<A, F>,
    lm_head: Arc<dyn QuantMethod>,
    decision_head: Option<DecisionHead>,
    final_logit_softcap: Option<f32>,
    logit_scale: Option<f64>,
    lm_head_gain: Option<((&'static str, &'static str), Tensor)>,
    // `(vocab)`, for a quantized head whose rows are not of unit length
    row_scales: Option<Tensor>,
    muted: Option<MutedTokens>,
    mlp: MlpKind,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
    auxiliary_paged_layers: Option<crate::paged_attention::AuxiliaryPagedLayers>,
    // each stack layer's paged window (none where a prompt-keeping window spares the prompt), for the sliding pool
    layer_windows: Vec<Option<usize>>,
    // per-layer KV head counts when non-uniform (empty for uniform)
    layer_kv_heads: Vec<usize>,
    // the windowed layers' paged metadata, where it differs from `cfg`
    windowed_cfg: Option<ModelConfigMetadata>,
    // the MTP heads attend as the windowed layers do
    windowed_heads: bool,
    // every token of a prompt reads the whole prompt (see `DecoderSpec::bidirectional_prompt`)
    bidirectional_prompt: bool,
    mtp: Option<MtpHead>,
    eagle3: Option<Box<eagle3::Eagle3Drafter>>,
    external: Option<external::DrafterSlot>,
    vocab_size: usize,
    output_vocab_size: usize,
}

impl CausalLm {
    pub fn new(
        spec: &DecoderSpec,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let head_name = spec.lm_head_name.unwrap_or(LM_HEAD);
        let bare_head = (!spec.tie_word_embeddings
            && vb.weight_source().is_none()
            && !vb.pp(head_name).contains_tensor(WEIGHT)
            && vb.contains_tensor(head_name))
        .then(|| vb.clone());
        let mut model = Self::new_inner_with_bare(
            spec,
            vb.pp(spec.module_names.model),
            vb.pp(head_name),
            bare_head,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        if model.logit_scale.is_none()
            && let Some((module, tensor)) = spec.lm_head_gain
        {
            let gain_tensor =
                vb.pp(module)
                    .get_with_hints_dtype(1, tensor, Default::default(), DType::F32)?;
            let gain = gain_tensor.to_vec1::<f32>()?[0];
            model.logit_scale = Some(f64::from(gain));
            model.lm_head_gain = Some(((module, tensor), gain_tensor));
        }
        model.load_decision_head(spec, &vb)?;
        Ok(model)
    }

    /// Loads the decision head `spec` names from the checkpoint's root, for a model [`CausalLm::new_inner`] built.
    pub fn load_decision_head(
        &mut self,
        spec: &DecoderSpec,
        root: &ShardedVarBuilder,
    ) -> Result<()> {
        let Some(head) = &spec.decision_head else {
            return Ok(());
        };
        let vb = self.stack.mapper.set_nm_device(root.clone(), false);
        self.decision_head = Some(match head {
            DecisionHeadConfig::Option(cfg) => {
                DecisionHead::Option(OptionHead::new(cfg, spec.hidden_size, vb.pp("decision"))?)
            }
            DecisionHeadConfig::Joint(cfg) => {
                DecisionHead::Joint(Box::new(JointHead::new(cfg, spec.hidden_size, vb)?))
            }
        });
        Ok(())
    }

    /// As [`CausalLm::new`] with the stack and head under the prefixes a multimodal checkpoint gives them.
    pub fn new_inner(
        spec: &DecoderSpec,
        vb_m: ShardedVarBuilder,
        vb_lm_head: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        Self::new_inner_with_bare(
            spec,
            vb_m,
            vb_lm_head,
            None,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner_with_bare(
        spec: &DecoderSpec,
        vb_m: ShardedVarBuilder,
        vb_lm_head: ShardedVarBuilder,
        bare_head_root: Option<ShardedVarBuilder>,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let loading_isq = normal_loading_metadata.loading_isq;
        let vb_mtp = vb_m.clone();
        let stack = DecoderStack::new(
            spec,
            vb_m,
            Some(vb_lm_head.clone()),
            is_gptx,
            normal_loading_metadata,
            &attention_mechanism,
        )?;
        let world_size = if spec.fused_qkv {
            1
        } else {
            stack.mapper.get_comm_for(0)?.world_size()
        };
        let mtp = spec
            .mtp
            .as_ref()
            .map(|mtp| {
                MtpHead::load(
                    spec,
                    mtp,
                    &vb_mtp,
                    &stack,
                    is_gptx,
                    loading_isq,
                    &attention_mechanism,
                )
            })
            .transpose()?;
        let cfg = ModelConfigMetadata {
            max_seq_len: spec.max_position_embeddings,
            // each head's attention is a paged layer after the stack's
            num_layers: spec.num_layers() * spec.loops.count
                + mtp.as_ref().map_or(0, MtpHead::num_heads),
            hidden_size: spec.hidden_size,
            num_kv_heads: (spec.num_kv_heads / world_size).max(1),
            num_attn_heads: spec.num_heads / world_size,
            sliding_window: spec.shape().sliding_window(),
            k_head_dim: spec.head_dim,
            v_head_dim: spec.value_width(),
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let mut model = Self::with_stack_and_bare(
            stack,
            spec.shape(),
            vb_lm_head,
            bare_head_root.map(|root| (root, spec.lm_head_name.unwrap_or(LM_HEAD))),
            loading_isq,
            spec.max_position_embeddings,
            cfg,
        )?;
        model.logit_scale = spec.logit_scale;
        model.layer_kv_heads = spec
            .layer_kv_heads
            .iter()
            .map(|&kv| if kv == 0 { 0 } else { (kv / world_size).max(1) })
            .collect();
        model.windowed_cfg = spec.windowed_metadata(&model.cfg, world_size);
        model.windowed_heads = spec.mtp.is_some_and(|mtp| mtp.sliding);
        if spec.bidirectional_prompt {
            model.bidirectional_prompt = true;
            model.cache = EitherCache::Normal(NormalCache::from_types(Vec::new()));
        }
        model.muted = MutedTokens::new(&spec.muted_tokens, spec.vocab_size, &model.stack.device)?;
        model.mtp = mtp;
        Ok(model)
    }
}

/// Tokens whose logits are always the lowest finite value, so that their scores stay numbers.
struct MutedTokens {
    // `(vocab)`, one at a muted token
    muted: Tensor,
    kept: Tensor,
}

impl MutedTokens {
    fn new(tokens: &[u32], vocab_size: usize, device: &Device) -> Result<Option<Self>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let mut muted = vec![0f32; vocab_size];
        for &token in tokens {
            match muted.get_mut(token as usize) {
                Some(muted) => *muted = 1.,
                None => {
                    inference_tensor::bail!("token {token} is past a vocabulary of {vocab_size}")
                }
            }
        }
        let muted = Tensor::from_vec(muted, vocab_size, device)?;
        let kept = (1. - &muted)?;
        Ok(Some(Self { muted, kept }))
    }

    fn apply(&self, logits: &Tensor) -> Result<Tensor> {
        let dtype = logits.dtype();
        let on = |mask: &Tensor| mask.to_device(logits.device())?.to_dtype(dtype);
        let lowest = (on(&self.muted)? * dtype.finfo()?.min)?;
        logits
            .broadcast_mul(&on(&self.kept)?)?
            .broadcast_add(&lowest)
    }
}

impl<F: LayerFfn> DecoderStack<AttentionBlock, F> {
    /// This forward's M-RoPE (cos, sin) for `position_ids`, which [`ModelForwardContext::set_rope_tables`] takes.
    pub fn mrope_tables(&self, position_ids: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        let tables = self.layers.iter().find_map(|layer| {
            layer
                .self_attn
                .rotary_emb()?
                .mrope_cos_sin(position_ids, dtype)
        });
        match tables {
            Some(tables) => tables,
            None => inference_tensor::bail!("the stack has no M-RoPE layer"),
        }
    }
}

impl<F: LayerFfn> CausalLm<AttentionBlock, F> {
    /// This forward's M-RoPE (cos, sin) for `position_ids`, which [`ModelForwardContext::set_rope_tables`] takes.
    pub fn mrope_tables(&self, position_ids: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        self.stack.mrope_tables(position_ids, dtype)
    }

    /// Decode graph support for a caller that builds its M-RoPE tables on the device from the step's positions.
    pub fn supports_decode_graphs_with_device_mrope(&self) -> bool {
        self.stack.layers.iter().all(|layer| {
            !matches!(layer.self_attn.rotary_emb(), Some(LayerRope::Phi(_)))
                && layer.mlp.cuda_decode_graphs()
        })
    }
}

impl<A: LayerAttention, F: LayerFfn> CausalLm<A, F> {
    /// The stack's model, with the `lm_head` (or the tied embedding) and the KV cache its layers' windows need.
    pub fn with_stack(
        stack: DecoderStack<A, F>,
        shape: StackShape<'_>,
        vb_lm_head: ShardedVarBuilder,
        loading_isq: bool,
        max_position_embeddings: usize,
        cfg: ModelConfigMetadata,
    ) -> Result<Self> {
        Self::with_stack_and_bare(
            stack,
            shape,
            vb_lm_head,
            None,
            loading_isq,
            max_position_embeddings,
            cfg,
        )
    }

    fn with_stack_and_bare(
        mut stack: DecoderStack<A, F>,
        shape: StackShape<'_>,
        vb_lm_head: ShardedVarBuilder,
        bare_head: Option<(ShardedVarBuilder, &'static str)>,
        loading_isq: bool,
        max_position_embeddings: usize,
        cfg: ModelConfigMetadata,
    ) -> Result<Self> {
        // an EXL3 conversion encodes a tied head as its own `lm_head`, which exllamav3 runs in place of the embedding
        let own_head = matches!(
            shape.quantization_config,
            Some(inference_quant::QuantizedConfig::Exl3 { .. })
        ) && vb_lm_head.contains_tensor(EXL3_TRELLIS);
        let out_vocab = shape.output_vocab_size.unwrap_or(shape.vocab_size);
        if out_vocab == 0 || out_vocab > shape.vocab_size {
            inference_tensor::bail!(
                "output_vocab_size {out_vocab} is invalid for vocab_size {}",
                shape.vocab_size
            );
        }
        let mut row_scales = None;
        let lm_head = if shape.tie_word_embeddings && !own_head {
            if out_vocab != shape.vocab_size {
                inference_tensor::bail!(
                    "tie_word_embeddings requires output_vocab_size ({out_vocab}) == vocab_size ({})",
                    shape.vocab_size
                );
            }
            if shape.lm_head_bias {
                inference_tensor::bail!("a tied lm_head with a bias is not supported");
            }
            stack.embed_tokens.clone()
        } else if let Some((root_vb, name)) = bare_head {
            let root_vb = stack.mapper.set_nm_device(root_vb, loading_isq);
            let weight = root_vb.get((out_vocab, shape.hidden_size), name)?;
            ReplicatedLayer::from_linear(
                Linear::new(weight, None),
                stack.mapper.set_nm_device(vb_lm_head, loading_isq),
            )?
        } else {
            if let Some(rebuild) = &mut stack.rebuild {
                rebuild.head = Some((vb_lm_head.prefix(), shape.lm_head_bias));
            }
            let vb = stack.mapper.set_nm_device(vb_lm_head, loading_isq);
            let size = (out_vocab, shape.hidden_size);
            // a GGUF or a UQFF holds unit columns already
            let own = vb.contains_tensor(WEIGHT) && vb.weight_source().is_none();
            match shape.head_weights {
                HeadWeights::UnitColumns if own => {
                    let weight = unit_columns(&vb.get(size, WEIGHT)?)?;
                    ReplicatedLayer::from_linear(Linear::new(weight, None), vb)?
                }
                HeadWeights::UnitRows if own => {
                    let weight = unit_rows(&vb.get(size, WEIGHT)?)?;
                    ReplicatedLayer::from_linear(Linear::new(weight, None), vb)?
                }
                weights => {
                    let head = ReplicatedLayer::new(
                        shape.hidden_size,
                        out_vocab,
                        match weights {
                            HeadWeights::Unquantized => &None,
                            _ => shape.quantization_config,
                        },
                        shape.lm_head_bias,
                        vb,
                    )?;
                    // llama.cpp's converter leaves the rows as they are; unit rows scale by one
                    if weights == HeadWeights::UnitRows {
                        row_scales = Some(head_row_scales(&*head, out_vocab)?);
                    }
                    head
                }
            }
        };
        let windows = if shape.window_keeps_prompt {
            vec![None; shape.layer_windows.len()]
        } else {
            shape.layer_windows.to_vec()
        }
        .repeat(shape.loops.count);
        let cache_types = cache_types(&windows, max_position_embeddings);
        Ok(Self {
            stack,
            lm_head,
            decision_head: None,
            final_logit_softcap: shape.final_logit_softcap,
            logit_scale: None,
            lm_head_gain: None,
            row_scales,
            muted: None,
            mlp: shape.mlp,
            cache: EitherCache::Normal(NormalCache::from_types(cache_types)),
            max_seq_len: max_position_embeddings,
            cfg,
            auxiliary_paged_layers: None,
            layer_windows: windows,
            layer_kv_heads: Vec::new(),
            windowed_cfg: None,
            windowed_heads: false,
            bidirectional_prompt: false,
            mtp: None,
            eagle3: None,
            external: None,
            vocab_size: shape.vocab_size,
            output_vocab_size: out_vocab,
        })
    }

    /// Multiplies the output logits by `scale`.
    pub fn with_logit_scale(mut self, scale: Option<f64>) -> Self {
        self.logit_scale = scale;
        self
    }

    pub fn get_input_embeddings(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.stack.embed(input_ids)
    }

    /// Appends auxiliary paged KV layers (for example DSA indexer key caches) after the model's own layers.
    pub fn with_auxiliary_paged_layers(
        mut self,
        auxiliary: crate::paged_attention::AuxiliaryPagedLayers,
    ) -> Self {
        self.auxiliary_paged_layers = Some(auxiliary);
        self
    }

    /// The paged metadata of the windowed layers, where their heads or K/V differ from the others'.
    pub fn with_windowed_metadata(mut self, cfg: ModelConfigMetadata) -> Self {
        self.windowed_cfg = Some(cfg);
        self
    }

    /// Attaches a built-in MTP head (placed in the paged KV layer immediately after the stack).
    /// Whether the MTP heads attend as the layers of [`Self::with_windowed_metadata`] do.
    pub fn with_windowed_heads(mut self, windowed: bool) -> Self {
        self.windowed_heads = windowed;
        self
    }

    pub fn with_mtp(mut self, mtp: MtpHead) -> Self {
        self.mtp = Some(mtp);
        self
    }

    /// Runs the external drafters `attach` loads (`--mtp-model`), on a paged cache planned for `serving_capacity`
    /// sequences.
    pub fn with_external_drafters(
        mut self,
        attach: external::AttachDrafter,
        serving_capacity: Option<usize>,
    ) -> Self {
        self.external = Some(external::DrafterSlot {
            attach,
            serving_capacity,
            drafting: None,
        });
        self
    }

    fn external(&self) -> Option<&external::Drafting> {
        self.external.as_ref()?.drafting.as_ref()
    }

    fn detach_external(&mut self) {
        if let Some(slot) = &mut self.external {
            slot.drafting = None;
        }
    }

    // `None` where the directory holds an EAGLE-3 drafter, or the model takes no other
    fn attach_external(
        &mut self,
        config: &crate::speculative::MtpConfig,
        runtime: crate::speculative::MtpRuntimeConfig,
    ) -> Result<Option<crate::speculative::SpeculativeAttachInfo>> {
        let Some(slot) = &self.external else {
            return Ok(None);
        };
        if eagle3::Eagle3Config::peek(&config.resolve_path()?)?.is_some() {
            return Ok(None);
        }
        let Some(serving_capacity) = slot.serving_capacity else {
            inference_tensor::bail!(
                "an external drafter needs a paged cache planned for its sequences"
            );
        };
        let num_layers = self.stack.layers.len();
        let (drafter, info) = (slot.attach)(
            config,
            external::DrafterSite {
                num_layers,
                hidden_size: self.cfg.hidden_size,
                device: &self.stack.device,
                dtype: self.stack.dtype,
                serving_capacity,
                cache_config: &*self.model_config(),
                runtime,
            },
        )?;
        let lm_head = config
            .draft_lm_head_isq
            .map(|ty| {
                self.lm_head.clone().apply_isq(
                    Some(ty),
                    self.stack.device.clone(),
                    &std::sync::atomic::AtomicUsize::new(0),
                    None,
                    inference_quant::QuantizeOntoGuard::new(),
                )
            })
            .transpose()?;
        let drafting = external::Drafting::new(drafter, lm_head, num_layers)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.set_n_predict(0);
        }
        self.eagle3 = None;
        if let Some(slot) = &mut self.external {
            slot.drafting = Some(drafting);
        }
        Ok(Some(info))
    }

    // the head drafting now: an attached EAGLE-3 drafter, else the built-in MTP head when it is on
    fn drafting(&self) -> Option<&MtpHead> {
        if let Some(eagle3) = self.eagle3.as_deref().filter(|e| e.head.n_predict() > 0) {
            return Some(eagle3.head.as_head());
        }
        self.mtp.as_ref().filter(|mtp| mtp.n_predict() > 0)
    }

    // an EAGLE-3 `--mtp-model`, in the paged layer after the target's
    fn attach_eagle3(
        &mut self,
        config: &crate::speculative::MtpConfig,
    ) -> Result<Option<crate::speculative::SpeculativeAttachInfo>> {
        let Some((drafter, info)) = eagle3::Eagle3Drafter::attach(
            config,
            eagle3::Eagle3Target {
                hidden_size: self.cfg.hidden_size,
                num_layers: self.stack.layers.len(),
                vocab_size: self.vocab_size,
                token_embedding: &*self.stack.embed_tokens,
                cache_config: &*self.model_config(),
                mapper: &*self.stack.mapper,
                device: &self.stack.device,
                dtype: self.stack.dtype,
                isq: config.drafter_isq,
            },
        )?
        else {
            inference_tensor::bail!(
                "`--mtp-model` {} is not a drafter this model runs (an EAGLE-3 one)",
                config.resolve_path()?.display()
            );
        };
        if let Some(mtp) = &mut self.mtp {
            mtp.set_n_predict(0);
        }
        self.eagle3 = Some(Box::new(drafter));
        Ok(Some(info))
    }

    /// This forward's M-RoPE (cos, sin) for `position_ids` from a custom attention type.
    pub fn mrope_tables_with(
        &self,
        f: impl Fn(&A) -> Option<Result<(Tensor, Tensor)>>,
    ) -> Result<(Tensor, Tensor)> {
        let tables = self
            .stack
            .layers
            .iter()
            .find_map(|layer| f(&layer.self_attn));
        match tables {
            Some(tables) => tables,
            None => inference_tensor::bail!("the stack has no M-RoPE layer"),
        }
    }

    /// The token embedding, for a multimodal model that embeds its text tokens beside its media.
    pub fn embed_tokens(&self) -> &Arc<dyn QuantMethod> {
        &self.stack.embed_tokens
    }

    /// Looks up `input_ids` in the token embedding table.
    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.stack.embed(input_ids)
    }

    /// The device mapper a model maps the masks it builds itself with.
    pub fn stack_mapper(&self) -> &(dyn DeviceMapper + Send + Sync) {
        &*self.stack.mapper
    }

    pub fn embed_dtype(&self) -> DType {
        self.stack.dtype
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward_embeds(input_ids, self.stack.embed(input_ids)?, ctx)
    }

    /// The normed hidden states `(1, tokens, hidden)` of `xs` (`input_ids`' embeddings, media spliced in) run alone and
    /// causally, outside the KV cache: a one-off pass beside the sequences the cache serves (a forced aligner's).
    pub fn hidden_states(
        &self,
        input_ids: &Tensor,
        xs: Tensor,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let (batch, seq_len) = input_ids.dims2()?;
        let offsets = vec![0; batch];
        let context_lens = vec![(0, seq_len); batch];
        let position_ids = vec![seq_len; batch];
        let mut ctx =
            ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, flash_params);
        let masks = self.stack.masks(
            input_ids,
            xs.dtype(),
            &crate::layers::masker::NotACache,
            true,
        )?;
        self.stack.forward(xs, &masks, None, &mut ctx)
    }

    /// Runs the stack over `xs`, embeddings a multimodal model may have spliced media into.
    pub fn forward_embeds(
        &self,
        input_ids: &Tensor,
        xs: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        if self.bidirectional_prompt {
            return self.whole_prompt_logits(xs, ctx);
        }
        let masks = {
            let cache = &self.cache.normal().0;
            self.stack.masks(
                input_ids,
                xs.dtype(),
                &ctx.mask_cache(cache),
                ctx.is_first_prompt_chunk(),
            )?
        };
        self.forward_with_masks(xs, &masks, ctx)
    }

    fn whole_prompt_logits(&self, xs: Tensor, ctx: &ModelForwardContext<'_>) -> Result<Tensor> {
        if !ctx.starts_sequences() {
            inference_tensor::bail!(
                "a bidirectional prompt runs in one pass, without a cached prefix or chunks"
            );
        }
        let xs = ctx.logits(&self.stack.forward_bidirectional(xs)?)?;
        self.finish_logits(ctx.lm_head(&*self.lm_head, &xs)?)
    }

    /// Runs the stack over `xs` with masks the model built itself.
    pub fn forward_with_masks(
        &self,
        xs: Tensor,
        masks: &LayerMasks,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        self.forward_hooked(xs, masks, ctx, &|_, xs| Ok(xs))
    }

    /// As [`CausalLm::forward_with_masks`], with each layer's output through `after_layer` (Qwen3-VL's deepstack).
    pub fn forward_hooked(
        &self,
        xs: Tensor,
        masks: &LayerMasks,
        ctx: &mut ModelForwardContext<'_>,
        after_layer: &dyn Fn(usize, Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let cache = &mut self.cache.normal().0;
        let eagle3 = self.eagle3.as_deref().filter(|e| e.head.n_predict() > 0);
        let taps = std::sync::Mutex::new(Vec::new());
        let external = self.external();
        let external_taps = std::sync::Mutex::new(Vec::new());
        let mtp = self.mtp.as_ref().filter(|mtp| mtp.n_predict() > 0);
        let last_layer = self.stack.layers.len().saturating_sub(1);
        let pre_norm = std::sync::Mutex::new(None);
        let hook = |i: usize, xs: Tensor| -> Result<Tensor> {
            if i == last_layer && mtp.is_some_and(|mtp| mtp.reads_pre_norm()) {
                *pre_norm.lock().expect("mtp tap poisoned") = Some(xs.clone());
            }
            if let Some(slot) = eagle3.and_then(|e| e.taps().iter().position(|&t| t == i)) {
                taps.lock()
                    .expect("eagle3 taps poisoned")
                    .push((slot, xs.clone()));
            }
            if external.is_some_and(|drafting| drafting.taps(i)) {
                external_taps
                    .lock()
                    .expect("drafter taps poisoned")
                    .push(xs.to_device(&self.stack.device)?);
            }
            after_layer(i, xs)
        };
        let xs = self
            .stack
            .forward_hooked(xs, masks, Some(cache), ctx, &hook)?;
        let full = xs;
        let xs = ctx.logits(&full)?;
        if let Some(mtp) = mtp {
            match pre_norm.into_inner().expect("mtp tap poisoned") {
                Some(full) => {
                    let full = full.to_device(&self.stack.device)?;
                    mtp.record(&full, &ctx.logits(&full)?);
                }
                None => mtp.record(&full, &xs),
            }
        }
        if let Some(eagle3) = eagle3 {
            let taps = taps.into_inner().expect("eagle3 taps poisoned");
            eagle3.record_taps(taps, &self.stack.device, &|fused| ctx.logits(fused))?;
        }
        if let Some(external) = external {
            let taps = external_taps.into_inner().expect("drafter taps poisoned");
            let prompt = ctx.recurrent_batch_kind() == Some(RecurrentBatchKind::Prefill);
            external.record(taps, prompt, &|tap| ctx.logits(tap))?;
        }
        if self.decision_head.is_some() {
            return Ok(xs);
        }
        let logits = ctx.lm_head(&*self.lm_head, &xs)?;
        self.finish_logits(logits)
    }

    fn finish_logits(&self, logits: Tensor) -> Result<Tensor> {
        let logits = match self.logit_scale {
            Some(scale) => (logits * scale)?,
            None => logits,
        };
        let logits = match &self.row_scales {
            Some(scales) => {
                let scales = scales
                    .to_device(logits.device())?
                    .to_dtype(logits.dtype())?;
                logits.broadcast_mul(&scales)?
            }
            None => logits,
        };
        let logits = match self.final_logit_softcap {
            Some(cap) => inference_quant::softcap(&logits, cap)?.to_dtype(logits.dtype())?,
            None => logits,
        };
        let logits = if self.output_vocab_size < self.vocab_size {
            let mut pad_dims = logits.dims().to_vec();
            let last = pad_dims.len() - 1;
            pad_dims[last] = self.vocab_size - self.output_vocab_size;
            let dtype = logits.dtype();
            let pad = (Tensor::ones(pad_dims, dtype, logits.device())? * dtype.finfo()?.min)?;
            Tensor::cat(&[&logits, &pad], D::Minus1)?
        } else {
            logits
        };
        match &self.muted {
            Some(muted) => muted.apply(&logits),
            None => Ok(logits),
        }
    }

    /// The logits `(1, places, vocab)` at `places` of the flattened `input_ids`, where every token of a row reads the
    /// whole row, with no cache.
    pub fn bidirectional_logits(&self, input_ids: &Tensor, places: &Tensor) -> Result<Tensor> {
        let hidden = self
            .stack
            .forward_bidirectional(self.stack.embed(input_ids)?)?
            .flatten(0, 1)?
            .index_select(places, 0)?
            .unsqueeze(0)?;
        self.finish_logits(self.lm_head.forward(&hidden)?)
    }

    /// The tensors ISQ leaves alone, under `uvb_m`, the stack's prefix.
    pub fn residual_tensors_m(&self, uvb_m: UnVarBuilder) -> Vec<(String, Tensor)> {
        self.stack.residual_uvb(&uvb_m, false);
        self.decision_residual(&uvb_m.root());
        uvb_m.to_safetensors()
    }

    fn residual_uvb(&self, with_projections: bool) -> UnVarBuilder {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp(self.stack.module_names.model);
        self.stack.residual_uvb(&uvb_m, with_projections);
        if let Some(((module, tensor), gain)) = &self.lm_head_gain {
            uvb.pp(module).add_tensor(tensor, gain.clone());
        }
        if let Some(mtp) = &self.mtp {
            mtp.add_residual(if mtp.at_root() { &uvb } else { &uvb_m });
        }
        self.decision_residual(&uvb);
        uvb
    }

    fn decision_residual(&self, root: &UnVarBuilder) {
        if let Some(DecisionHead::Joint(head)) = &self.decision_head {
            head.residual_tensors(root);
        }
    }
}

impl<A: LayerAttention, F: LayerFfn> IsqModel for CausalLm<A, F> {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.residual_uvb(false).to_safetensors()
    }
    fn residual_tensors_moe_experts_only(&self) -> Option<Vec<(String, Tensor)>> {
        self.stack
            .layers
            .iter()
            .any(|layer| layer.mlp.moe_experts())
            .then(|| self.residual_uvb(true).to_safetensors())
    }
}

impl<A: LayerAttention, F: LayerFfn> external::DrafterTarget for CausalLm<A, F> {
    fn spec_taps(&self) -> Option<Vec<Tensor>> {
        self.external()?.spec_taps()
    }

    fn prompt_taps(&self) -> Option<Vec<Tensor>> {
        self.external()?.prompt_taps()
    }

    fn embed_tokens(&self, ids: &Tensor) -> Result<Tensor> {
        self.stack.embed(ids)
    }

    fn token_embedding(&self) -> &Arc<dyn QuantMethod> {
        &self.stack.embed_tokens
    }

    fn draft_lm_head(&self) -> Arc<dyn QuantMethod> {
        self.external()
            .and_then(|external| external.lm_head.clone())
            .unwrap_or_else(|| self.lm_head.clone())
    }
}

impl<A: LayerAttention, F: LayerFfn> crate::speculative::SpeculativeTargetMixin for CausalLm<A, F> {
    fn attach_speculative(
        &mut self,
        config: crate::speculative::SpeculativeConfig,
    ) -> Result<Option<crate::speculative::SpeculativeAttachInfo>> {
        self.attach_speculative_with_runtime(config, Default::default())
    }

    fn attach_speculative_with_runtime(
        &mut self,
        config: crate::speculative::SpeculativeConfig,
        runtime: crate::speculative::MtpRuntimeConfig,
    ) -> Result<Option<crate::speculative::SpeculativeAttachInfo>> {
        self.detach_external();
        let crate::speculative::SpeculativeConfig::Mtp(config) = config else {
            if let Some(mtp) = &mut self.mtp {
                mtp.set_n_predict(0);
            }
            self.eagle3 = None;
            return Ok(None);
        };
        if !config.is_builtin() {
            return match self.attach_external(&config, runtime)? {
                Some(info) => Ok(Some(info)),
                None => self.attach_eagle3(&config),
            };
        }
        let Some(mtp) = &mut self.mtp else {
            inference_tensor::bail!(
                "`--mtp` asked for this model's MTP head, which its checkpoint does not carry"
            );
        };
        let n_predict = config.n_predict.unwrap_or(DEFAULT_MTP_N_PREDICT);
        if n_predict == 0 {
            inference_tensor::bail!("MTP needs at least one draft token");
        }
        let n_predict = match mtp.num_heads() {
            1 => n_predict,
            heads if n_predict > heads => {
                tracing::warn!(
                    "this model's {heads} MTP heads draft one token each; drafting {heads}, not {n_predict}"
                );
                heads
            }
            _ => n_predict,
        };
        mtp.set_draft_lm_head(&self.lm_head, config.drafter_isq)?;
        mtp.set_n_predict(n_predict);
        Ok(Some(crate::speculative::SpeculativeAttachInfo::mtp(
            "built-in".to_string(),
            n_predict,
        )))
    }

    fn has_speculative_proposer(&self) -> bool {
        self.external().is_some() || self.drafting().is_some()
    }

    fn supports_speculative_prompt_bootstrap(&self) -> bool {
        self.external().is_some()
    }

    fn supports_speculative_packed_prefill(&self) -> bool {
        self.external().is_some()
    }

    fn speculative_graph_plans(&self) -> Vec<crate::speculative::SpeculativeGraphPlan> {
        if let Some(external) = self.external() {
            return external.drafter.graph_plans();
        }
        self.speculative_plan(1)
            .map(|plan| crate::speculative::SpeculativeGraphPlan::new(plan.proposal_len, None))
            .into_iter()
            .collect()
    }

    fn precapture_speculative_cuda_graphs(&self) -> Result<()> {
        self.external()
            .map_or(Ok(()), |external| external.drafter.precapture(self))
    }

    fn evict_speculative_cuda_graphs(&self, max_entries: usize) -> usize {
        self.external()
            .map_or(0, |external| external.drafter.evict_graphs(max_entries))
    }

    fn speculative_follow(
        &mut self,
        ctx: crate::speculative::SpeculativeFollowCtx<'_>,
    ) -> Result<bool> {
        self.external()
            .map_or(Ok(false), |external| external.drafter.follow(self, ctx))
    }

    fn speculative_bypass(&mut self, seq_ids: &[usize]) -> Result<()> {
        if let Some(external) = self.external() {
            external.drafter.bypass(seq_ids);
        }
        Ok(())
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> Result<()> {
        if let Some(external) = self.external() {
            external.drafter.release(seq_ids);
        }
        Ok(())
    }

    fn speculative_prepare_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposePrepareCtx<'_>,
    ) -> Result<Option<Box<dyn crate::speculative::SpeculativeProposePreparation>>> {
        self.external()
            .map_or(Ok(None), |external| external.drafter.prepare(self, ctx))
    }

    fn speculative_commit(
        &mut self,
        rows: &[crate::speculative::SpeculativeCommitRow],
    ) -> Result<()> {
        self.external()
            .map_or(Ok(()), |external| external.drafter.commit(self, rows))
    }

    fn speculative_prefix_replay(&self) -> crate::speculative::SpeculativePrefixReplay {
        self.external().map_or_else(Default::default, |external| {
            external.drafter.prefix_replay()
        })
    }

    fn supports_paged_auxiliary_prefix_state(&self) -> bool {
        self.external()
            .is_some_and(|external| external.drafter.supports_prefix_state())
    }

    fn capture_paged_auxiliary_prefix_state(
        &mut self,
        sequence_id: usize,
        cached_tokens: usize,
    ) -> Result<Option<Arc<dyn crate::kv_cache::PagedAuxiliaryPrefixState>>> {
        self.external().map_or(Ok(None), |external| {
            external
                .drafter
                .capture_prefix_state(sequence_id, cached_tokens)
        })
    }

    fn restore_paged_auxiliary_prefix_state(
        &mut self,
        sequence_id: usize,
        cached_tokens: usize,
        state: &dyn crate::kv_cache::PagedAuxiliaryPrefixState,
    ) -> Result<()> {
        let Some(external) = self.external() else {
            inference_tensor::bail!("a drafter's prefix state restored without a drafter");
        };
        external
            .drafter
            .restore_prefix_state(sequence_id, cached_tokens, state)
    }

    fn export_paged_auxiliary_prefix_state(
        &mut self,
        state: &dyn crate::kv_cache::PagedAuxiliaryPrefixState,
    ) -> Result<Option<crate::kv_cache::PagedAuxiliaryPrefixData>> {
        self.external().map_or(Ok(None), |external| {
            external.drafter.export_prefix_state(state)
        })
    }

    fn import_paged_auxiliary_prefix_state(
        &mut self,
        data: &crate::kv_cache::PagedAuxiliaryPrefixData,
    ) -> Result<Option<Arc<dyn crate::kv_cache::PagedAuxiliaryPrefixState>>> {
        self.external().map_or(Ok(None), |external| {
            external.drafter.import_prefix_state(data)
        })
    }

    fn paged_auxiliary_prefix_signature(&self) -> Option<String> {
        self.external()?.drafter.prefix_signature()
    }

    fn speculative_plan(
        &self,
        batch_size: usize,
    ) -> Option<crate::speculative::SpeculativeBatchPlan> {
        if let Some(external) = self.external() {
            return Some(external.drafter.plan(batch_size));
        }
        self.drafting()
            .map(|head| crate::speculative::SpeculativeBatchPlan::new(head.n_predict()))
    }

    fn take_speculative_graph_state(
        &self,
    ) -> Option<Box<dyn crate::speculative::SpeculativeGraphState>> {
        if let Some(external) = self.external() {
            return external.graph_state();
        }
        self.drafting().and_then(|head| head.take_graph_state())
    }

    fn install_speculative_graph_state(
        &self,
        state: &dyn crate::speculative::SpeculativeGraphState,
    ) -> Result<()> {
        if let Some(external) = self.external() {
            return external.install(state);
        }
        self.drafting().map_or(Ok(()), |head| head.install(state))
    }

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        self.drafting()
            .map_or(Ok(None), |head| head.target_hiddens(rows))
    }

    fn speculative_prefill(
        &mut self,
        ctx: crate::speculative::SpeculativePrefillCtx<'_>,
    ) -> Result<()> {
        if let Some(external) = self.external() {
            return external.drafter.prefill(self, ctx);
        }
        self.drafting().map_or(Ok(()), |head| {
            head.prefill(&|tokens| self.stack.embed(tokens), ctx)
        })
    }

    fn speculative_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<crate::speculative::SpeculativeProposalBatch>> {
        if let Some(external) = self.external() {
            return external.drafter.propose(self, ctx, &self.stack.device);
        }
        self.drafting().map_or(Ok(None), |head| {
            head.propose(&|tokens| self.stack.embed(tokens), &*self.lm_head, ctx)
        })
    }
}

impl<A: LayerAttention, F: LayerFfn> NormalModel for CausalLm<A, F> {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward(input_ids, ctx)
    }
    fn set_control_vectors(&self, set: crate::control_vectors::ControlVectorSet) -> Result<bool> {
        self.stack.set_control_vectors(set)
    }
    fn control_vectors(&self) -> crate::control_vectors::ControlVectorSet {
        self.stack.control_vectors()
    }
    fn begin_layer_capture(&self) -> bool {
        self.stack
            .control_vectors
            .begin_capture(self.stack.layer_devices.len());
        true
    }
    fn take_layer_capture(&self) -> Result<Option<Vec<Tensor>>> {
        self.stack.control_vectors.take_capture()
    }
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.layer_stream()
    }
    fn token_window(&self) -> Option<usize> {
        let preceding = self
            .stack
            .layers
            .iter()
            .filter_map(|layer| layer.pre_hook.as_ref().map(|h| h.token_window_preceding()))
            .max()
            .unwrap_or(0);
        (preceding > 0).then_some(preceding)
    }
    fn joint_decision(
        &self,
        hidden: &Tensor,
        layout: &crate::decision::JointLayout,
    ) -> Result<Vec<f32>> {
        match &self.decision_head {
            Some(DecisionHead::Option(head)) => head.forward(hidden, layout),
            Some(DecisionHead::Joint(head)) => head.decide(hidden, &*self.lm_head, layout),
            None => inference_tensor::bail!("this model has no joint decision head"),
        }
    }
    fn cache(&self) -> &EitherCache {
        &self.cache
    }
    fn device(&self) -> &Device {
        &self.stack.device
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }
    fn model_config(&self) -> Arc<dyn crate::paged_attention::ModelConfigLike + Send + Sync> {
        let base: Arc<dyn crate::paged_attention::ModelConfigLike + Send + Sync> =
            if !self.layer_kv_heads.is_empty() {
                Arc::new(crate::paged_attention::PerLayerKvConfig {
                    base: self.cfg.clone(),
                    layer_kv_heads: self.layer_kv_heads.clone(),
                })
            } else if self.layer_windows.iter().all(Option::is_none) {
                Arc::new(self.cfg.clone())
            } else {
                Arc::new(crate::paged_attention::WindowedModelConfig {
                    base: self.cfg.clone(),
                    windowed: self.windowed_cfg.clone(),
                    windowed_tail: self.windowed_heads,
                    layer_windows: self.layer_windows.clone(),
                    prefix_features: None,
                })
            };
        match self.auxiliary_paged_layers {
            Some(auxiliary) => Arc::new(crate::paged_attention::AuxiliaryPagedKvCacheConfig::new(
                base, auxiliary,
            )),
            None => base,
        }
    }
    fn supports_packed_prefill(&self) -> bool {
        !self.bidirectional_prompt
            && self
                .stack
                .layers
                .iter()
                .all(|layer| layer.self_attn.supports_packed_prefill())
    }
    fn bidirectional_prompt(&self) -> bool {
        self.bidirectional_prompt
    }
    fn supports_decode_graphs(&self) -> bool {
        self.stack
            .layers
            .iter()
            .all(|layer| layer.self_attn.cuda_decode_graphs() && layer.mlp.cuda_decode_graphs())
    }
}

impl<A: LayerAttention, F: LayerFfn> AnyMoeBaseModelMixin for CausalLm<A, F> {
    fn get_mlps(&self) -> Vec<&dyn MlpLayer> {
        self.stack
            .layers
            .iter()
            .filter_map(|layer| layer.mlp.as_mlp())
            .collect()
    }
    fn get_mlps_mut(&mut self) -> Vec<&mut Box<dyn MlpLayer>> {
        self.stack
            .layers
            .iter_mut()
            .filter_map(|layer| layer.mlp.as_mlp_mut())
            .collect()
    }
    fn amoe_lora_targets(&self) -> &'static [AnyMoeLoraTarget] {
        match self.mlp {
            MlpKind::Plain { projections, .. } => projections,
            MlpKind::Gated => AMOE_LORA_TARGETS,
            MlpKind::MergedGateUp | MlpKind::FusedGateUp => AMOE_MERGED_LORA_TARGETS,
        }
    }
    fn amoe_fine_tuned_expert(
        &self,
        layer: usize,
        base: &dyn MlpLayer,
        vb: ShardedVarBuilder,
    ) -> Result<Box<dyn MlpLayer>> {
        let (dtype, device) = base.dtype_device();
        let vb = vb.set_dtype(dtype).set_device(device);
        let comm = self.stack.mapper.get_comm_for(layer)?;
        Ok(match self.mlp {
            MlpKind::Plain { projections, bias } => {
                let xielu = XIelu::stored(&vb)?;
                Box::new(
                    PlainMlp::new(
                        vb,
                        base.get_params(),
                        projections,
                        bias,
                        &None,
                        base.hidden_act(),
                        &comm,
                    )?
                    .with_xielu(xielu),
                )
            }
            MlpKind::Gated => Box::new(Mlp::replicate(
                base.get_params(),
                vb,
                base.hidden_act(),
                &comm,
            )?),
            MlpKind::MergedGateUp => Box::new(Mlp::new_merged(
                vb,
                base.get_params()[0],
                base.get_params()[1],
                MERGED_GATE_UP_CHUNKS,
                &None,
                base.hidden_act(),
                &comm,
            )?),
            MlpKind::FusedGateUp => Box::new(FusedGateUpMlp::new(
                vb,
                base.get_params()[0],
                base.get_params()[1],
                base.hidden_act(),
                |in_dim, out_dim, vb| inference_quant::linear_no_bias(in_dim, out_dim, &None, vb),
            )?),
        })
    }
    fn amoe_supported(&self) -> bool {
        F::AMOE
            && self
                .stack
                .layers
                .iter()
                .all(|layer| layer.mlp.as_mlp().is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_gate_up_lora_shapes_follow_peft_in_out_features() {
        let (hidden, intermediate) = (3, 5);
        let shapes: Vec<_> = AMOE_MERGED_LORA_TARGETS
            .iter()
            .map(|t| (t.name, (t.shape)(hidden, intermediate)))
            .collect();
        // (in_features, out_features): gate_up maps hidden -> 2 * intermediate, down maps intermediate -> hidden
        assert_eq!(
            shapes,
            vec![("gate_up_proj", (3, 10)), ("down_proj", (5, 3))]
        );
    }

    #[test]
    fn queries_without_rope_grow_with_their_position() -> Result<()> {
        let scale = NoRopeScale {
            power: 0.1,
            length: 2048,
        };
        let q = Tensor::ones((1, 2, 3, 1), DType::F32, &Device::Cpu)?;
        let positions = Tensor::new(&[[0u32, 2047, 6143]], &Device::Cpu)?;
        let scaled = scale.apply(&q, &positions)?.get(0)?.get(1)?.squeeze(1)?;
        // (1 + 1/2048)^0.1, 2^0.1 and 4^0.1
        let expected = [1.000_048_8, 1.071_773_5, 1.148_698_4];
        for (got, want) in scaled.to_vec1::<f32>()?.into_iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{got} != {want}");
        }
        Ok(())
    }

    #[test]
    fn muted_logits_stay_finite_in_every_dtype() -> Result<()> {
        let muted = MutedTokens::new(&[1], 2, &Device::Cpu)?.expect("one muted token");
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let logits = Tensor::new(&[[-20f32, -60.]], &Device::Cpu)?.to_dtype(dtype)?;
            let out = muted.apply(&logits)?.to_dtype(DType::F32)?;
            let out = out.flatten_all()?.to_vec1::<f32>()?;
            assert!(
                out[0] == -20. && out[1] < -6e4 && out[1].is_finite(),
                "{out:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn each_head_is_normed_with_its_own_weights() -> Result<()> {
        let device = Device::Cpu;
        let tensors = HashMap::from([
            (
                "weight".to_string(),
                Tensor::new(&[[1f32, 1.], [2., 3.]], &device)?,
            ),
            (
                "bias".to_string(),
                Tensor::new(&[[0f32, 0.], [10., 20.]], &device)?,
            ),
        ]);
        let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
        let norm = Norm::per_head(NormKind::LayerPerHead, (2, 2), 0., vb)?;
        // two heads of one token, normed to (-1, 1) and (1, -1)
        let xs = Tensor::new(&[[[[1f32, 3.]], [[8., 4.]]]], &device)?;
        let out = norm.forward(&xs)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(out, [-1., 1., 12., 17.]);
        Ok(())
    }

    // 16-bit q/k norms stay within one rounding of the same norm in f64
    fn check_per_head_norm_rounds_once(device: &Device) -> Result<()> {
        const HEADS: usize = 8;
        const TOKENS: usize = 40;
        const HEAD_DIM: usize = 128;
        const EPS: f64 = 1e-5;
        const SLACK: f64 = 1.05;
        // f32's own error, which counts where weight and bias cancel
        const FLOOR: f64 = 2e-6;
        let cpu = Device::Cpu;
        let xs = Tensor::randn(0f32, 1., (1, HEADS, TOKENS, HEAD_DIM), &cpu)?;
        let weight = Tensor::rand(0.5f32, 2., (HEADS, HEAD_DIM), &cpu)?;
        let bias = Tensor::randn(0f32, 0.1, (HEADS, HEAD_DIM), &cpu)?;
        for (dtype, half_ulp) in [
            (DType::F16, f64::powi(2., -11)),
            (DType::BF16, f64::powi(2., -8)),
        ] {
            let (xs, weight, bias) = (
                xs.to_dtype(dtype)?,
                weight.to_dtype(dtype)?,
                bias.to_dtype(dtype)?,
            );
            let x = xs.to_dtype(DType::F64)?;
            let x = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
            let std = (x.sqr()?.mean_keepdim(D::Minus1)? + EPS)?.sqrt()?;
            let scaled = x
                .broadcast_div(&std)?
                .broadcast_mul(&weight.to_dtype(DType::F64)?.unsqueeze(1)?)?;
            let biased = scaled.broadcast_add(&bias.to_dtype(DType::F64)?.unsqueeze(1)?)?;
            for (kind, want) in [
                (NormKind::LayerPerHead, biased),
                (NormKind::LayerPerHeadNoBias, scaled),
            ] {
                let tensors = HashMap::from([
                    ("weight".to_string(), weight.clone()),
                    ("bias".to_string(), bias.clone()),
                ]);
                let vb = inference_quant::ShardedSafeTensors::wrap(tensors, dtype, device.clone());
                let norm = Norm::per_head(kind, (HEADS, HEAD_DIM), EPS, vb)?;
                let got = norm.forward(&xs.to_device(device)?)?;
                assert_eq!(got.dtype(), dtype);
                let got = got.to_device(&cpu)?.to_dtype(DType::F64)?;
                let allowed = ((want.abs()? * (half_ulp * SLACK))? + FLOOR)?;
                let worst = (got - &want)?.abs()?.div(&allowed)?.max_all()?;
                let worst = worst.to_scalar::<f64>()?;
                assert!(worst <= 1., "{kind:?} {dtype:?}: {worst} of one rounding");
            }
        }
        Ok(())
    }

    #[test]
    fn per_head_norm_rounds_once() -> Result<()> {
        check_per_head_norm_rounds_once(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn per_head_norm_on_cuda_rounds_once() -> Result<()> {
        crate::skip_without_cuda!();
        check_per_head_norm_rounds_once(&Device::new_cuda(0)?)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn per_head_norm_on_metal_rounds_once() -> Result<()> {
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        check_per_head_norm_rounds_once(&metal)
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn per_head_norm_on_vulkan_rounds_once() -> Result<()> {
        let Ok(vulkan) = Device::new_vulkan(0) else {
            return Ok(());
        };
        check_per_head_norm_rounds_once(&vulkan)
    }

    // a checkpoint written from the loaded model carries the norms as they were stored
    #[test]
    fn a_per_head_norm_is_written_back_as_stored() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::new(&[[1.1f32, 0.3], [2.7, 3.9]], &device)?.to_dtype(DType::BF16)?;
        let bias = Tensor::new(&[[0.7f32, 0.2], [1.3, 2.1]], &device)?.to_dtype(DType::BF16)?;
        let tensors = HashMap::from([
            ("weight".to_string(), weight.clone()),
            ("bias".to_string(), bias.clone()),
        ]);
        let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::BF16, device);
        let norm = Norm::per_head(NormKind::LayerPerHead, (2, 2), 1e-5, vb)?;
        let uvb = UnVarBuilder::new();
        norm.add_residual(&uvb.pp("q_norm"));
        let written: HashMap<_, _> = uvb.to_safetensors().into_iter().collect();
        assert_eq!(written.len(), 2);
        for (name, stored) in [("q_norm.weight", weight), ("q_norm.bias", bias)] {
            let got = &written[name];
            assert_eq!(got.dtype(), DType::BF16);
            assert_eq!(
                got.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                stored.to_dtype(DType::F32)?.to_vec2::<f32>()?
            );
        }
        Ok(())
    }

    const MAX_SEQ: usize = 4096;
    const WINDOW: usize = 128;

    #[test]
    fn eager_cache_layout_follows_each_layers_window() {
        let spec = DecoderSpec {
            vocab_size: 8,
            hidden_size: 8,
            intermediate_size: 8,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 8,
            hidden_act: Activation::Silu,
            rms_norm_eps: 1e-6,
            rope: RopeKind::Default { theta: 1e4 },
            max_position_embeddings: MAX_SEQ,
            qkv_bias: false,
            qk_norm: None,
            no_rope_layers: Vec::new(),
            attention_temperature: None,
            layer_windows: vec![None, Some(WINDOW), None],
            tie_word_embeddings: false,
            quantization_config: None,
            ..Default::default()
        };
        let types = cache_types(&spec.layer_windows, spec.max_position_embeddings);
        assert!(matches!(
            types[0],
            NormalCacheType::Normal {
                max_seq_len: MAX_SEQ
            }
        ));
        assert!(matches!(
            types[1],
            NormalCacheType::SlidingWindow { window: WINDOW }
        ));
        assert!(matches!(
            types[2],
            NormalCacheType::Normal {
                max_seq_len: MAX_SEQ
            }
        ));
        assert_eq!(spec.sliding_window(), Some(WINDOW));
    }
}
