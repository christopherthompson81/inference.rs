//! Metis 1.6 (`Metis16ForCausalLM`): one stack of Mamba-2 and attention layers with latent experts run several times
//! over, its hidden states in parallel streams that each layer mixes, with a memory of what the layers before it left.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, StoredPart};
use inference_tensor::{
    D, DType, Device, Module, Result, Tensor,
    nn::ops::{sigmoid, softmax_last_dim},
};
use serde::Serialize;

use inference_nn::mhc::PassConnection;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionDispatch, AttentionMask, SdpaParams},
    gdn::RecurrentBatchKind,
    granite::{Config as MambaConfig, MambaLayer, MambaLayerCache},
    kv_cache::{
        EitherCache, HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, KvCache,
        RecurrentLayerConfig, RecurrentStateSpec,
    },
    layers::{
        Activation, CausalMasker, Mlp, RmsNorm, embedding,
        masker::{CausalMaskConfig, PastKvLenCache},
    },
    model::{ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    moe::{ExpertPlace, ExpertProjNames, MoEExperts, MoEExpertsConfig},
    ops::TopKLastDimOp,
    paged_attention::{
        AttentionImplementation, HybridPagedKvCacheConfig, KvCacheLayout, ModelConfigLike,
        ModelConfigMetadata, PagedAttention,
    },
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
    utils::unvarbuilder::UnVarBuilder,
};

const EXPERTS: &str = "local_experts";
// a layer's last summary weighs half in the history, all the earlier ones the other half
const HISTORY_DECAY: f64 = 0.5;
const SMALLEST_PROBABILITY: f64 = 1e-9;
const SMALLEST_SCALE: f64 = 1e-6;
const STORED_PARTS: [StoredPart; 2] = [shared_half("gate_proj", 0), shared_half("up_proj", 1)];
const ROUTE_FEATURES: [&str; 4] = ["route_state", "route_retr", "route_diff", "route_hist"];
const HIDDEN_FEATURES: [&str; 4] = ["hidden_state", "hidden_retr", "hidden_diff", "hidden_route"];

const fn shared_half(module: &'static str, index: usize) -> StoredPart {
    StoredPart {
        module,
        within: "gate_up",
        index,
        of: 2,
        runs: 1,
    }
}

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_mamba_norm_eps, 1e-5);
serde_default_fn!(usize, default_mamba_chunk_size, 256);
serde_default_fn!(usize, default_sinkhorn_iterations, 8);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MetisConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    /// The others are Mamba-2's.
    pub attention_layer_indices: Vec<usize>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attention_pass_lora_rank: usize,
    pub mamba_d_state: usize,
    pub mamba_d_conv: usize,
    pub mamba_expand: usize,
    pub mamba_head_dim: usize,
    pub mamba_n_groups: usize,
    #[serde(default = "default_mamba_chunk_size")]
    pub mamba_chunk_size: usize,
    #[serde(default = "default_mamba_norm_eps")]
    pub mamba_norm_eps: f64,
    pub n_streams: usize,
    #[serde(default = "default_sinkhorn_iterations")]
    pub mhc_sinkhorn_iterations: usize,
    pub latent_dim: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    /// What the published memory takes a layer's count of experts as a share of.
    #[serde(default = "default_one")]
    pub max_routed_k: usize,
    pub expert_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub route_feature_dim: usize,
    pub memory_dim: usize,
    pub num_passes: usize,
    pub continuation_logit_limit: f64,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl MetisConfig {
    pub fn attends(&self, layer: usize) -> bool {
        self.attention_layer_indices.contains(&layer)
    }

    /// A cache for each layer of each pass, whose weights the passes share.
    pub fn slots(&self) -> usize {
        self.num_passes * self.num_hidden_layers
    }

    /// What a pass writes to the memory: each attention layer's entry, and its own.
    fn entries_per_pass(&self) -> usize {
        self.attention_layer_indices.len() + 1
    }

    fn mamba(&self) -> Result<MambaConfig> {
        let inner = self.mamba_expand * self.hidden_size;
        let mamba2 = crate::mamba2::Config {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            num_heads: inner / self.mamba_head_dim,
            head_dim: self.mamba_head_dim,
            state_size: self.mamba_d_state,
            layer_norm_epsilon: self.mamba_norm_eps,
            expand: self.mamba_expand,
            conv_kernel: self.mamba_d_conv,
            n_groups: self.mamba_n_groups,
            use_bias: false,
            use_conv_bias: true,
            chunk_size: self.mamba_chunk_size,
            time_step_limit: None,
            tie_word_embeddings: true,
            quantization_config: self.quantization_config.clone(),
            mamba_ssm: true,
        };
        mamba2.granite()
    }

    fn recurrent_state_bytes(&self) -> usize {
        let inner = self.mamba_expand * self.hidden_size;
        let conv = (inner + 2 * self.mamba_n_groups * self.mamba_d_state) * self.mamba_d_conv;
        let state = inner * self.mamba_d_state;
        let mambas = self.num_hidden_layers - self.attention_layer_indices.len();
        self.num_passes * mambas * (conv + state) * DType::F32.size_in_bytes()
    }

    /// What each layer's weights take, the linears packed by `pack`: the first pass's, which the others read too.
    pub fn layer_sizes_in_bytes(
        &self,
        dtype: DType,
        pack: inference_quant::PackFactor,
    ) -> Vec<usize> {
        let (hidden, latent) = (self.hidden_size, self.latent_dim);
        let inner = self.mamba_expand * hidden;
        let groups = 2 * self.mamba_n_groups * self.mamba_d_state;
        let qkv = (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim;
        let experts = 3
            * latent
            * (self.n_routed_experts * self.expert_intermediate_size
                + self.shared_expert_intermediate_size);
        let router = self.n_routed_experts * (latent + 2 * self.route_feature_dim);
        let elems = |layer| {
            let (mixer, rest) = match self.attends(layer) {
                true => (
                    hidden * (qkv + self.num_attention_heads * self.head_dim),
                    self.attention_pass_lora_rank * (hidden + qkv),
                ),
                false => {
                    let conv = inner + groups;
                    let heads = inner / self.mamba_head_dim;
                    let mixer = hidden * (inner + conv + heads) + inner * hidden;
                    (mixer, conv * (self.mamba_d_conv + 1) + inner + 3 * heads)
                }
            };
            (mixer + 2 * hidden * latent + experts) / pack + rest + router + 2 * hidden
        };
        let mut sizes = vec![0; self.slots()];
        for (layer, size) in sizes.iter_mut().take(self.num_hidden_layers).enumerate() {
            *size = elems(layer) * dtype.size_in_bytes();
        }
        sizes
    }

    fn metadata(&self) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: self.max_position_embeddings,
            num_layers: self.slots(),
            hidden_size: self.hidden_size,
            num_kv_heads: self.num_key_value_heads,
            num_attn_heads: self.num_attention_heads,
            sliding_window: None,
            k_head_dim: self.head_dim,
            v_head_dim: self.head_dim,
            kv_cache_layout: KvCacheLayout::Standard,
        }
    }

    pub fn cache_config(&self) -> HybridPagedKvCacheConfig {
        let paged = (0..self.slots()).map(|slot| self.attends(slot % self.num_hidden_layers));
        HybridPagedKvCacheConfig::new(self.metadata(), paged.collect())
            .with_recurrent_state_bytes(self.recurrent_state_bytes())
    }
}

/// `[.., inputs]` by `[outputs, inputs]`, in f32.
fn project(xs: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let mut dims = xs.dims().to_vec();
    let inputs = dims.pop().unwrap_or(1);
    dims.push(weight.dim(0)?);
    let rows = xs.reshape(((), inputs))?;
    rows.contiguous()?.matmul(&weight.t()?)?.reshape(dims)
}

/// A small linear of the memory and the routing, in f32 whatever the model is in.
struct Dense {
    weight: Tensor,
    bias: Tensor,
}

impl Dense {
    fn new(vb: &ShardedVarBuilder) -> Result<Self> {
        let bias = vb.get_unchecked_dtype("bias", DType::F32)?;
        // llama-quantize writes a matrix of one row as a vector
        let weight = vb.get_unchecked_dtype("weight", DType::F32)?;
        let weight = weight.reshape((bias.elem_count(), ()))?;
        Ok(Self { weight, bias })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        project(xs, &self.weight)?.broadcast_add(&self.bias)
    }

    fn residuals(&self, uvb: &UnVarBuilder) {
        uvb.add_tensor("weight", self.weight.clone());
        uvb.add_tensor("bias", self.bias.clone());
    }
}

/// A linear over up to four features one after another, any of which may be missing: zeros, that is.
struct FeatureMix {
    parts: Vec<Tensor>,
    bias: Tensor,
}

impl FeatureMix {
    /// `whole` is the published linear, which a GGUF has as a tensor for each feature.
    fn new(vb: &ShardedVarBuilder, whole: &str, names: &[&str; 4], hidden: usize) -> Result<Self> {
        let bias = vb.pp(whole).get_unchecked_dtype("bias", DType::F32)?;
        let parts = if vb.pp(names[0]).contains_tensor("weight") {
            let part = |name: &&str| vb.pp(*name).get_unchecked_dtype("weight", DType::F32);
            names.iter().map(part).collect::<Result<Vec<_>>>()?
        } else {
            let weight = vb.pp(whole).get_unchecked_dtype("weight", DType::F32)?;
            let last = weight.dim(1)? - 3 * hidden;
            [hidden, hidden, hidden, last]
                .into_iter()
                .enumerate()
                .map(|(index, len)| weight.narrow(1, index * hidden, len)?.contiguous())
                .collect::<Result<Vec<_>>>()?
        };
        Ok(Self { parts, bias })
    }

    fn forward(&self, features: [Option<&Tensor>; 4]) -> Result<Tensor> {
        let mut sum: Option<Tensor> = None;
        for (weight, feature) in self.parts.iter().zip(features) {
            let Some(feature) = feature else {
                continue;
            };
            let part = project(feature, weight)?;
            sum = Some(match sum {
                Some(sum) => (sum + part)?,
                None => part,
            });
        }
        sum.ok_or_else(|| inference_tensor::Error::msg("a feature mix of nothing"))?
            .broadcast_add(&self.bias)
    }

    fn residuals(&self, uvb: &UnVarBuilder, whole: &str, names: &[&str; 4]) {
        uvb.pp(whole).add_tensor("bias", self.bias.clone());
        for (name, part) in names.iter().zip(&self.parts) {
            uvb.pp(*name).add_tensor("weight", part.clone());
        }
    }
}

/// The streams, `[streams, tokens of every sequence, hidden]`, so that mixing them is one matmul.
struct Streams(Tensor);

impl Streams {
    fn mean(&self) -> Result<Tensor> {
        self.0.mean(0)
    }
}

/// How one of a layer's two halves reads the streams and writes them, for each pass.
struct Connection {
    mix: Tensor,
    read: Tensor,
    write: Tensor,
    norm: RmsNorm,
}

impl Connection {
    fn new(cfg: &MetisConfig, vb: ShardedVarBuilder, passes: Option<&[f32]>) -> Result<Self> {
        let (streams, count) = (cfg.n_streams, cfg.num_passes);
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        let get = |name: &str| vb.get_unchecked_dtype(name, DType::F32);
        if vb.contains_tensor("mix") {
            return Ok(Self {
                mix: get("mix")?,
                read: get("read")?,
                write: get("write")?,
                norm,
            });
        }
        let values = |name: &str| get(name)?.flatten_all()?.to_vec1::<f32>();
        let passes =
            passes.ok_or_else(|| inference_tensor::Error::msg("Metis without its passes"))?;
        let weights = PassConnection {
            streams,
            iterations: cfg.mhc_sinkhorn_iterations,
            passes,
            controller: &values("controller.weight")?,
            controller_bias: &values("controller.bias")?,
            mix: &values("mix_logits")?,
            read: &values("read_logits")?,
            write: &values("write_logits")?,
        }
        .weights();
        Ok(Self {
            mix: Tensor::from_vec(weights.mix, (count, streams, streams), vb.device())?,
            read: Tensor::from_vec(weights.read, (count, streams), vb.device())?,
            write: Tensor::from_vec(weights.write, (count, streams), vb.device())?,
            norm,
        })
    }

    /// The streams mixed, and the layer's normed input.
    fn read(&self, xs: &Streams, pass: usize) -> Result<(Tensor, Tensor)> {
        let (streams, tokens, hidden) = xs.0.dims3()?;
        let flat = xs.0.reshape((streams, tokens * hidden))?;
        let mixed = self.mix.get(pass)?.contiguous()?.matmul(&flat)?;
        let read = self.read.narrow(0, pass, 1)?.contiguous()?.matmul(&flat)?;
        let read = read.reshape((tokens, hidden))?;
        let normed = self
            .norm
            .forward(&read.to_dtype(self.norm.weight().dtype())?)?;
        Ok((mixed, normed))
    }

    fn write(&self, mixed: &Tensor, update: &Tensor, pass: usize) -> Result<Streams> {
        let (tokens, hidden) = update.dims2()?;
        let update = update.to_dtype(DType::F32)?.reshape((1, tokens * hidden))?;
        let write = self.write.get(pass)?.reshape(((), 1))?;
        let xs = (mixed + write.matmul(&update)?)?;
        Ok(Streams(xs.reshape((write.dim(0)?, tokens, hidden))?))
    }

    fn residuals(&self, uvb: &UnVarBuilder) {
        uvb.pp("norm").add(&self.norm);
        uvb.add_tensor("mix", self.mix.clone());
        uvb.add_tensor("read", self.read.clone());
        uvb.add_tensor("write", self.write.clone());
    }
}

struct Attention {
    qkv: Arc<dyn QuantMethod>,
    out: Arc<dyn QuantMethod>,
    // what each pass adds to `qkv`, times its gate
    lora_down: Tensor,
    lora_up: Tensor,
    gates: Vec<f64>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn new(
        cfg: &MetisConfig,
        vb: &ShardedVarBuilder,
        plain: &ShardedVarBuilder,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let (heads, kv_heads) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let (hidden, head_dim) = (cfg.hidden_size, cfg.head_dim);
        let width = (heads + 2 * kv_heads) * head_dim;
        let rank = cfg.attention_pass_lora_rank;
        let quantization = &cfg.quantization_config;
        let gates = if plain.contains_tensor("pass_gates_tanh") {
            plain.get_unchecked_dtype("pass_gates_tanh", DType::F32)?
        } else {
            let gates = plain.get_unchecked_dtype("pass_gates", DType::F32)?;
            gates.tanh()?.to_dtype(DType::BF16)?.to_dtype(DType::F32)?
        };
        let gates = gates.to_vec1::<f32>()?.into_iter().map(f64::from);
        Ok(Self {
            qkv: inference_quant::linear_no_bias(hidden, width, quantization, vb.pp("qkv"))?,
            out: inference_quant::linear_no_bias(
                heads * head_dim,
                hidden,
                quantization,
                vb.pp("out"),
            )?,
            lora_down: plain.get((rank, hidden), "pass_lora_down.weight")?,
            lora_up: plain.get((width, rank), "pass_lora_up.weight")?,
            gates: gates.take(cfg.num_passes).collect(),
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: heads / kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        mask: &AttentionMask,
        kv_cache: &mut KvCache,
        ctx: &ModelForwardContext<'_>,
        (pass, slot): (usize, usize),
    ) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let lora = project(&project(xs, &self.lora_down)?, &self.lora_up)?;
        let qkv = (self.qkv.forward(xs)? + (lora * self.gates[pass])?)?;
        let heads = |first: usize, heads: usize| {
            qkv.narrow(D::Minus1, first * self.head_dim, heads * self.head_dim)?
                .reshape((batch, tokens, heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = heads(0, self.num_heads)?;
        let k = heads(self.num_heads, self.num_kv_heads)?;
        let v = heads(self.num_heads + self.num_kv_heads, self.num_kv_heads)?;
        let tokens_first =
            matches!(mask, AttentionMask::None) && (tokens == 1 || self.paged_attn.is_some());
        let ys = AttentionDispatch {
            paged_attn: self.paged_attn.as_ref(),
            paged_layer: ctx.paged_layer(slot),
            kv_cache,
            sdpa_params: &self.sdpa_params,
            flash_params: ctx.flash_params(),
        }
        .run(&q, &k, &v, mask)?;
        let ys = if tokens_first {
            ys
        } else {
            ys.transpose(1, 2)?
        };
        self.out.forward(&ys.reshape((batch, tokens, ()))?)
    }
}

enum Mixer {
    Attention(Attention),
    Mamba(MambaLayer),
}

/// What a layer's router says of a token beside where it goes.
struct Routed {
    out: Tensor,
    // the chosen experts' own features, by their weights
    summary: Tensor,
    // `[tokens, experts]`
    logits: Tensor,
}

impl Routed {
    /// How unsure the router was, and its largest probability, `[tokens, 1]` each.
    fn certainty(&self) -> Result<(Tensor, Tensor)> {
        let probabilities = softmax_last_dim(&self.logits)?;
        let logs = probabilities.clamp(SMALLEST_PROBABILITY, 1.0)?.log()?;
        let entropy = (&probabilities * logs)?.sum_keepdim(D::Minus1)?;
        let largest = probabilities.max_keepdim(D::Minus1)?;
        Ok((entropy.neg()?, largest))
    }
}

struct Moe {
    latent_down: Arc<dyn QuantMethod>,
    latent_up: Arc<dyn QuantMethod>,
    router: Dense,
    // moves which experts are chosen, not how they weigh
    selection_bias: Tensor,
    // `[experts, route features]`
    expert_features: Tensor,
    experts: MoEExperts,
    shared: Mlp,
    top_k: usize,
}

impl Moe {
    fn new(
        cfg: &MetisConfig,
        vb: &ShardedVarBuilder,
        plain: &ShardedVarBuilder,
        device: &Device,
        comm: &Arc<inference_quant::Comm>,
        loading_isq: bool,
    ) -> Result<Self> {
        let quantization = &cfg.quantization_config;
        let (hidden, latent) = (cfg.hidden_size, cfg.latent_dim);
        let linear = |input, output, name: &str| {
            inference_quant::linear_no_bias(input, output, quantization, vb.pp(name))
        };
        let experts = MoEExperts::new_in(
            &MoEExpertsConfig {
                num_experts: cfg.n_routed_experts,
                num_experts_per_tok: cfg.num_experts_per_tok,
                hidden_size: latent,
                moe_intermediate_size: cfg.expert_intermediate_size,
                expert_proj_names: ExpertProjNames::DEFAULT,
                gated: true,
            },
            ExpertPlace {
                vb: vb.clone(),
                dir: EXPERTS,
                layer_device: device.clone(),
                loading_isq,
            },
            comm,
            quantization,
            Activation::Silu,
        )?;
        Ok(Self {
            latent_down: linear(hidden, latent, "latent_down")?,
            latent_up: linear(latent, hidden, "latent_up")?,
            router: Dense::new(&plain.pp("expert_router"))?,
            selection_bias: plain.get_unchecked_dtype("selection_bias", DType::F32)?,
            expert_features: plain.get_unchecked_dtype("expert_embeddings", DType::F32)?,
            experts,
            shared: Mlp::new_named(
                vb.pp("shared_expert"),
                latent,
                cfg.shared_expert_intermediate_size,
                quantization,
                Activation::Silu,
                false,
                ExpertProjNames {
                    down: "down",
                    ..ExpertProjNames::DEFAULT
                },
                comm,
            )?,
            top_k: cfg.num_experts_per_tok,
        })
    }

    /// `xs` as `[batch, tokens, hidden]`, `features` as `[tokens of every sequence, route features]`.
    fn forward(&self, xs: &Tensor, features: &Tensor) -> Result<Routed> {
        let (batch, tokens, _) = xs.dims3()?;
        let latent = self.latent_down.forward(xs)?;
        let read = latent.to_dtype(DType::F32)?.reshape((batch * tokens, ()))?;
        let logits = self
            .router
            .forward(&Tensor::cat(&[&read, features], D::Minus1)?)?;
        let chosen = logits
            .broadcast_add(&self.selection_bias)?
            .topk(self.top_k)?
            .indices;
        let weights = softmax_last_dim(&logits.gather(&chosen, D::Minus1)?)?;
        let summary = self
            .expert_features
            .index_select(&chosen.flatten_all()?, 0)?
            .reshape((batch * tokens, self.top_k, ()))?
            .broadcast_mul(&weights.unsqueeze(D::Minus1)?)?
            .sum(1)?;
        let (routed, shared) =
            self.experts
                .forward_overlapping(&latent, weights, &chosen, &mut || {
                    self.shared.forward(&latent)
                })?;
        let routed = routed.reshape(latent.shape())?.to_dtype(latent.dtype())?;
        Ok(Routed {
            out: self.latent_up.forward(&(routed + shared)?)?,
            summary,
            logits,
        })
    }
}

/// Keys and values of what earlier layers left of a token, and how later ones read them.
struct DepthMemory {
    state_write: Tensor,
    // over a layer's summary, entropy, largest probability and the last pass's wish to go on
    metadata_write: Tensor,
    // by entry: the pass's and the layer's
    entry_bias: Tensor,
    query: Dense,
    key: Dense,
    value: Dense,
    output: Dense,
    // `[streams, 1, hidden]`, `[streams, 1, 1]`
    stream_gate: Tensor,
    stream_gate_bias: Tensor,
    route: FeatureMix,
    memory_dim: usize,
}

/// The entries so far, `[tokens, 1, memory]` each.
#[derive(Default)]
struct Bank {
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
}

impl DepthMemory {
    fn new(cfg: &MetisConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let get = |name: &str| vb.get_unchecked_dtype(name, DType::F32);
        let (streams, hidden) = (cfg.n_streams, cfg.hidden_size);
        let (metadata_write, entry_bias, gate, gate_bias) = if vb.contains_tensor("entry_bias") {
            (
                get("metadata_write.weight")?,
                get("entry_bias")?,
                get("stream_gate_scaled")?,
                get("stream_gate_bias")?,
            )
        } else {
            // the summary, the count of experts, the entropy, the largest probability and the wish to go on
            let stored = get("metadata_write.weight")?;
            let features = cfg.route_feature_dim;
            let column = |index: usize| stored.narrow(1, features + index, 1);
            let experts = (cfg.n_routed_experts as f64).ln();
            let metadata = Tensor::cat(
                &[
                    stored.narrow(1, 0, features)?,
                    (column(1)? / experts)?,
                    column(2)?,
                    column(3)?,
                ],
                1,
            )?;
            let count = cfg.num_experts_per_tok as f64 / cfg.max_routed_k as f64;
            let base = (get("state_write.bias")? + get("metadata_write.bias")?)?;
            let base = (base + (column(0)?.flatten_all()? * count)?)?;
            let (passes, anchors) = (get("pass_embeddings")?, get("anchor_embeddings")?);
            let mut entries = Vec::new();
            for pass in 0..cfg.num_passes {
                for anchor in 0..cfg.entries_per_pass() {
                    entries.push(((&base + passes.get(pass)?)? + anchors.get(anchor)?)?);
                }
            }
            let gate = (get("stream_gate")? / (hidden as f64).sqrt())?;
            (
                metadata,
                Tensor::stack(&entries, 0)?,
                gate,
                get("stream_gate_bias")?,
            )
        };
        let dense = |name: &str| Dense::new(&vb.pp(name));
        Ok(Self {
            state_write: get("state_write.weight")?,
            metadata_write,
            entry_bias,
            query: dense("query")?,
            key: dense("key")?,
            value: dense("value")?,
            output: dense("output")?,
            stream_gate: gate.reshape((streams, 1, hidden))?,
            stream_gate_bias: gate_bias.reshape((streams, 1, 1))?,
            route: FeatureMix::new(vb, "route_projection", &ROUTE_FEATURES, hidden)?,
            memory_dim: cfg.memory_dim,
        })
    }

    /// Adds what `bank` has for each stream to it, and gives the streams' mean of that.
    fn read(&self, xs: &mut Streams, bank: &Bank) -> Result<Tensor> {
        let keys = Tensor::cat(&bank.keys, 1)?;
        let values = Tensor::cat(&bank.values, 1)?;
        let query = self.query.forward(&xs.0)?.transpose(0, 1)?.contiguous()?;
        let scale = (self.memory_dim as f64).sqrt();
        let scores = (query.matmul(&keys.transpose(1, 2)?.contiguous()?)? / scale)?;
        let read = softmax_last_dim(&scores)?.matmul(&values)?;
        let read = self.output.forward(&read.transpose(0, 1)?.contiguous()?)?;
        let gate =
            xs.0.broadcast_mul(&self.stream_gate)?
                .sum_keepdim(D::Minus1)?
                .broadcast_add(&self.stream_gate_bias)?;
        xs.0 = (&xs.0 + read.broadcast_mul(&sigmoid(&gate)?)?)?;
        read.mean(0)
    }

    /// `metadata` holds what [`Self::metadata_write`] reads, side by side.
    fn write(&self, state: &Tensor, metadata: &Tensor, bank: &mut Bank) -> Result<()> {
        let entry =
            (project(state, &self.state_write)? + project(metadata, &self.metadata_write)?)?;
        let entry = entry.broadcast_add(&self.entry_bias.get(bank.keys.len())?)?;
        bank.keys.push(self.key.forward(&entry)?.unsqueeze(1)?);
        bank.values.push(self.value.forward(&entry)?.unsqueeze(1)?);
        Ok(())
    }

    fn route(&self, features: [Option<&Tensor>; 4]) -> Result<Tensor> {
        self.route.forward(features)?.tanh()
    }

    fn residuals(&self, uvb: &UnVarBuilder) {
        uvb.add_tensor("state_write.weight", self.state_write.clone());
        uvb.add_tensor("metadata_write.weight", self.metadata_write.clone());
        uvb.add_tensor("entry_bias", self.entry_bias.clone());
        uvb.add_tensor("stream_gate_scaled", self.stream_gate.clone());
        uvb.add_tensor("stream_gate_bias", self.stream_gate_bias.clone());
        for (name, dense) in [
            ("query", &self.query),
            ("key", &self.key),
            ("value", &self.value),
            ("output", &self.output),
        ] {
            dense.residuals(&uvb.pp(name));
        }
        self.route
            .residuals(uvb, "route_projection", &ROUTE_FEATURES);
    }
}

/// How much a pass would have another follow. The passes are fixed, but the memory keeps it.
struct Continuation {
    hidden: FeatureMix,
    output: Dense,
    limit: f64,
}

impl Continuation {
    fn forward(&self, features: [Option<&Tensor>; 4]) -> Result<Tensor> {
        let [Some(state), _, Some(moved), _] = features else {
            inference_tensor::bail!("a Metis pass ends with its state and how far it moved");
        };
        let length = |xs: &Tensor| xs.sqr()?.mean_keepdim(D::Minus1)?.sqrt();
        let hidden = self.hidden.forward(features)?.silu()?;
        let scale = length(state)?.clamp(SMALLEST_SCALE, f64::from(f32::MAX))?;
        let novelty = ((length(moved)? / scale)?.tanh()? - 0.5)?;
        let logit = (self.output.forward(&hidden)? + novelty)?;
        sigmoid(&logit.clamp(-self.limit, self.limit)?)
    }
}

struct Layer {
    mixer: Mixer,
    mixer_connection: Connection,
    moe: Moe,
    moe_connection: Connection,
}

pub struct MetisModel {
    embedding: Arc<dyn QuantMethod>,
    lm_head: Arc<dyn QuantMethod>,
    // `[streams, 1, hidden]`
    stream_embeddings: Tensor,
    layers: Vec<Layer>,
    memory: DepthMemory,
    continuation: Continuation,
    norm: RmsNorm,
    cache: EitherCache,
    device: Device,
    cfg: MetisConfig,
    metadata: ModelConfigMetadata,
    dtype: DType,
}

impl MetisModel {
    pub fn new(
        cfg: &MetisConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mapper = normal_loading_metadata.mapper;
        let device = normal_loading_metadata.real_device;
        let loading_isq = normal_loading_metadata.loading_isq;
        let dtype = vb.dtype();
        let slots = cfg.slots();
        let elsewhere = |slot| {
            let mapped = mapper.device_for(slot, false).unwrap_or(&device);
            !mapped.same_device(&device)
        };
        if (0..slots).any(elsewhere) {
            inference_tensor::bail!("a stack that loops over its layers runs on one device");
        }
        let vb = vb.with_stored_parts(&STORED_PARTS);
        let plain = mapper.set_nm_device(vb.clone(), false);
        // tied to the head, which is quantized
        let embedding = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb.pp("embedding"), loading_isq && cfg.tie_word_embeddings),
            &cfg.quantization_config,
        )?;
        let lm_head = match cfg.tie_word_embeddings {
            true => embedding.clone(),
            false => inference_quant::linear_no_bias(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                mapper.set_nm_device(vb.pp("lm_head"), loading_isq),
            )?,
        };
        let passes = plain
            .contains_tensor("pass_embeddings")
            .then(|| -> Result<Vec<f32>> {
                plain
                    .get_unchecked_dtype("pass_embeddings", DType::F32)?
                    .narrow(0, 0, cfg.num_passes)?
                    .flatten_all()?
                    .to_vec1()
            })
            .transpose()?;
        let comm = mapper.get_comm_for(0)?;
        let mamba = cfg.mamba()?;
        let layers = (0..cfg.num_hidden_layers)
            .map(|layer| {
                let plain = plain.pp("layers").pp(layer);
                let projections = mapper.set_device(layer, vb.pp("layers").pp(layer), loading_isq);
                let mixer = if cfg.attends(layer) {
                    let paged_attn = match attention_mechanism {
                        AttentionImplementation::Eager => None,
                        AttentionImplementation::PagedAttention => {
                            Some(PagedAttention::new(&device)?)
                        }
                    };
                    Mixer::Attention(Attention::new(
                        cfg,
                        &projections.pp("mixer"),
                        &plain.pp("mixer"),
                        paged_attn,
                    )?)
                } else {
                    let vb = projections.pp("mixer").pp("impl").pp("mixer");
                    let target = loading_isq.then_some(&device);
                    Mixer::Mamba(MambaLayer::load(vb, &mamba, target)?)
                };
                let connection =
                    |name: &str| Connection::new(cfg, plain.pp(name), passes.as_deref());
                Ok(Layer {
                    mixer,
                    mixer_connection: connection("mixer_connection")?,
                    moe: Moe::new(
                        cfg,
                        &projections.pp("moe"),
                        &plain.pp("moe"),
                        &device,
                        &comm,
                        loading_isq,
                    )?,
                    moe_connection: connection("moe_connection")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let layer_types = (0..slots)
            .map(|slot| match cfg.attends(slot % cfg.num_hidden_layers) {
                true => HybridLayerType::Attention,
                false => HybridLayerType::Recurrent,
            })
            .collect();
        let cache = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types,
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: mamba.mamba_conv_dim(),
                    conv_width: cfg.mamba_d_conv,
                    state: RecurrentStateSpec::Opaque {
                        dims: vec![mamba.mamba_n_heads(), cfg.mamba_head_dim, cfg.mamba_d_state],
                    },
                    recurrent_dtype: Some(DType::F32),
                },
                auxiliary: Vec::new(),
            },
            dtype,
            &vec![device.clone(); slots],
        )?;
        let continuation = plain.pp("continuation");
        let streams = plain.get_unchecked_dtype("stream_embeddings", DType::F32)?;
        Ok(Self {
            embedding,
            lm_head,
            stream_embeddings: streams.reshape((cfg.n_streams, 1, cfg.hidden_size))?,
            layers,
            memory: DepthMemory::new(cfg, &plain.pp("depth_memory"))?,
            continuation: Continuation {
                hidden: FeatureMix::new(
                    &continuation,
                    "hidden",
                    &HIDDEN_FEATURES,
                    cfg.hidden_size,
                )?,
                output: Dense::new(&continuation.pp("output"))?,
                limit: cfg.continuation_logit_limit,
            },
            norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, plain.pp("final_norm"))?,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            device,
            cfg: cfg.clone(),
            metadata: cfg.metadata(),
            dtype,
        })
    }

    fn mamba_forward(
        &self,
        mamba: &MambaLayer,
        xs: &Tensor,
        cache: &mut HybridCache,
        ctx: &ModelForwardContext<'_>,
        slot: usize,
    ) -> Result<Tensor> {
        let recurrent = ctx
            .recurrent_metadata()
            .ok_or_else(|| inference_tensor::Error::msg("Metis needs recurrent metadata"))?;
        let indices = cache
            .state_indices_for_layer(slot)?
            .ok_or_else(|| inference_tensor::Error::msg("Metis has no state indices"))?;
        let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(slot) else {
            inference_tensor::bail!("Metis's slot {slot} is not recurrent");
        };
        let mut state = MambaLayerCache {
            conv_state: pool.gather_conv_state(&indices)?,
            ssm_state: pool.gather_recurrent_state(&indices)?,
        };
        let kind: RecurrentBatchKind = recurrent.batch_kind();
        let out = match packed_query_lens(ctx)? {
            Some(lens) => mamba.forward_packed_prefill(xs, &mut state, &lens)?,
            None => mamba.forward(xs, &mut state, kind, None)?,
        };
        let host = recurrent.state_indices_host();
        pool.scatter_conv_state_with_host_indices(&indices, host, &state.conv_state)?;
        pool.scatter_recurrent_state_with_host_indices(&indices, host, &state.ssm_state)?;
        Ok(out)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let (batch, tokens) = input_ids.dims2()?;
        let hidden = self.cfg.hidden_size;
        let embeds = self.embedding.embedding_forward(input_ids, self.dtype)?;
        let embeds = embeds.to_dtype(DType::F32)?;
        let mut xs = Streams(
            embeds
                .reshape((1, batch * tokens, hidden))?
                .broadcast_add(&self.stream_embeddings)?,
        );
        let mut cache = self.cache.hybrid();
        let paged_offsets = ForwardMaskCache::Paged(ctx.seqlen_offsets());
        let past = match ctx.is_paged() {
            true => &paged_offsets as &dyn PastKvLenCache,
            false => &*cache,
        };
        // later chunks attend through the paged cache, so only the first needs a mask
        let mask = match !ctx.is_paged() || ctx.is_first_prompt_chunk() {
            true => CausalMasker.make_causal_mask(
                input_ids,
                past,
                self.dtype,
                &CausalMaskConfig::default(),
            )?,
            false => AttentionMask::None,
        };

        let by_sequence = |xs: Tensor| xs.reshape((batch, tokens, hidden));
        let flat = |xs: Tensor| xs.reshape((batch * tokens, hidden));
        let mut bank = Bank::default();
        let mut last_state = xs.mean()?;
        let mut history: Option<Tensor> = None;
        let mut wish = Tensor::zeros((batch * tokens, 1), DType::F32, embeds.device())?;
        for pass in 0..self.cfg.num_passes {
            let mut metadata = None;
            for (index, layer) in self.layers.iter().enumerate() {
                let slot = pass * self.layers.len() + index;
                let retrieved = match bank.keys.is_empty() {
                    true => None,
                    false => Some(self.memory.read(&mut xs, &bank)?),
                };
                let features = self.memory.route([
                    Some(&xs.mean()?),
                    retrieved.as_ref(),
                    None,
                    history.as_ref(),
                ])?;

                let (mixed, normed) = layer.mixer_connection.read(&xs, pass)?;
                let normed = by_sequence(normed)?;
                let out = match &layer.mixer {
                    Mixer::Attention(attention) => {
                        let Some(HybridLayerCache::Attention(kv_cache)) = cache.get_mut(slot)
                        else {
                            inference_tensor::bail!("Metis's slot {slot} has no K/V cache");
                        };
                        attention.forward(&normed, &mask, kv_cache, ctx, (pass, slot))?
                    }
                    Mixer::Mamba(mamba) => {
                        self.mamba_forward(mamba, &normed, &mut cache, ctx, slot)?
                    }
                };
                xs = layer.mixer_connection.write(&mixed, &flat(out)?, pass)?;

                let (mixed, normed) = layer.moe_connection.read(&xs, pass)?;
                let routed = layer.moe.forward(&by_sequence(normed)?, &features)?;
                xs = layer
                    .moe_connection
                    .write(&mixed, &flat(routed.out.clone())?, pass)?;

                let summary = (&routed.summary * (1.0 - HISTORY_DECAY))?;
                history = Some(match history {
                    Some(history) => ((history * HISTORY_DECAY)? + summary)?,
                    None => summary,
                });
                let attends = matches!(layer.mixer, Mixer::Attention(_));
                if attends || index + 1 == self.layers.len() {
                    let (entropy, largest) = routed.certainty()?;
                    metadata = Some([routed.summary, entropy, largest]);
                }
                if let Some(metadata) = metadata.as_ref().filter(|_| attends) {
                    self.remember(&xs, metadata, &wish, &mut bank)?;
                }
            }

            // the pass's own entry says where it left the token and whether it would go on
            let retrieved = self.memory.read(&mut xs, &bank)?;
            let state = xs.mean()?;
            let moved = (&state - &last_state)?;
            let ends = [Some(&state), Some(&retrieved), Some(&moved)];
            let features = self
                .memory
                .route([ends[0], ends[1], ends[2], history.as_ref()])?;
            wish = self
                .continuation
                .forward([ends[0], ends[1], ends[2], Some(&features)])?;
            if let Some(metadata) = &metadata {
                self.remember(&xs, metadata, &wish, &mut bank)?;
            }
            last_state = state;
        }

        let xs = by_sequence(xs.mean()?)?.to_dtype(self.dtype)?;
        let hidden = ctx.logits(&self.norm.forward(&xs)?)?;
        ctx.lm_head_scoring(&*self.lm_head, &hidden, None)
    }

    fn remember(
        &self,
        xs: &Streams,
        [summary, entropy, largest]: &[Tensor; 3],
        wish: &Tensor,
        bank: &mut Bank,
    ) -> Result<()> {
        let metadata = Tensor::cat(&[summary, entropy, largest, wish], D::Minus1)?;
        self.memory.write(&xs.mean()?, &metadata, bank)
    }
}

fn packed_query_lens(ctx: &ModelForwardContext<'_>) -> Result<Option<Vec<usize>>> {
    if !ctx.flash_params().packed {
        return Ok(None);
    }
    ctx.paged_input_metadata()
        .and_then(|metadata| metadata.query_lens.clone())
        .map(Some)
        .ok_or_else(|| inference_tensor::Error::msg("a packed Metis prompt needs query lengths"))
}

impl IsqModel for MetisModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("embedding").add(&self.embedding);
        uvb.pp("final_norm").add(&self.norm);
        uvb.add_tensor("stream_embeddings", self.stream_embeddings.clone());
        self.memory.residuals(&uvb.pp("depth_memory"));
        let continuation = uvb.pp("continuation");
        self.continuation
            .hidden
            .residuals(&continuation, "hidden", &HIDDEN_FEATURES);
        self.continuation
            .output
            .residuals(&continuation.pp("output"));
        for (index, layer) in self.layers.iter().enumerate() {
            let uvb = uvb.pp("layers").pp(index);
            layer
                .mixer_connection
                .residuals(&uvb.pp("mixer_connection"));
            layer.moe_connection.residuals(&uvb.pp("moe_connection"));
            let mixer = uvb.pp("mixer");
            match &layer.mixer {
                Mixer::Mamba(mamba) => mixer
                    .pp("impl")
                    .pp("mixer")
                    .extend(mamba.residual_tensors()),
                Mixer::Attention(attention) => {
                    mixer.add_tensor("pass_lora_down.weight", attention.lora_down.clone());
                    mixer.add_tensor("pass_lora_up.weight", attention.lora_up.clone());
                    let gates = attention.gates.iter().map(|&gate| gate as f32);
                    if let Ok(gates) = Tensor::new(gates.collect::<Vec<_>>(), &Device::Cpu) {
                        mixer.add_tensor("pass_gates_tanh", gates);
                    }
                }
            }
            let moe = uvb.pp("moe");
            layer.moe.router.residuals(&moe.pp("expert_router"));
            moe.add_tensor("selection_bias", layer.moe.selection_bias.clone());
            moe.add_tensor("expert_embeddings", layer.moe.expert_features.clone());
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for MetisModel {}
impl SpeculativeTargetMixin for MetisModel {}

impl NormalModel for MetisModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward(input_ids, ctx)
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn max_seq_len(&self) -> usize {
        self.cfg.max_position_embeddings
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.metadata
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        Arc::new(self.cfg.cache_config())
    }

    fn supports_packed_prefill(&self) -> bool {
        true
    }

    fn supports_decode_graphs(&self) -> bool {
        self.layers
            .iter()
            .all(|layer| layer.moe.experts.decode_is_device_only())
    }

    // offloaded experts route a larger batch on the host
    #[cfg(feature = "cuda")]
    fn cuda_decode_graph_max_tokens(&self) -> Option<usize> {
        let offloaded = |layer: &Layer| layer.moe.experts.is_offloaded();
        let any = self.layers.iter().any(offloaded);
        any.then_some(crate::moe::OFFLOADED_GRAPH_MAX_TOKENS)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn a_dense_of_one_output_reads_a_vector() -> anyhow::Result<()> {
        let device = Device::Cpu;
        let tensors = HashMap::from([
            ("weight".to_string(), Tensor::new(&[1f32, 2., 3.], &device)?),
            ("bias".to_string(), Tensor::new(&[0.5f32], &device)?),
        ]);
        let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
        let xs = Tensor::new(&[[1f32, 1., 1.], [0., 1., 0.]], &device)?;
        let ys = Dense::new(&vb)?.forward(&xs)?;
        assert_eq!(ys.to_vec2::<f32>()?, [[6.5], [2.5]]);
        Ok(())
    }
}
