//! A multi-token prediction head beside the stack (ERNIE 4.5's `mtp_*`, the DeepSeek-V3 layout):
//! `proj(concat(norm(embed(next token)), norm(target hidden)))` through one decoder block, then the target's `lm_head`
//! (after the head's own norm, when it has one). Its attention writes the paged pool's layer after the stack's, through
//! the sequence's block table, so a rejected draft's K/V is trimmed with the target's.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use inference_quant::{IsqType, QuantMethod, QuantizeOntoGuard, ShardedVarBuilder};
use inference_tensor::{D, Device, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams},
    kv_cache::KvCache,
    model::ModelForwardContext,
    paged_attention::{AttentionImplementation, PagedAttentionMeta},
    speculative::{
        SpeculativeGraphState, SpeculativeKvCache, SpeculativePrefillCtx, SpeculativeProposal,
        SpeculativeProposalBatch, SpeculativeProposeBatchCtx,
        mtp::{MtpDraft, MtpForwardInputs},
        paged_rows::make_paged_rows_metadata,
    },
    utils::unvarbuilder::UnVarBuilder,
};

use super::mtp_planes::{PlaneTables, RowPlanes};
use super::{
    AttentionBlock, DecoderLayer, DecoderSpec, DecoderStack, Ffn, LayerAttention, LayerBuilder,
    LayerFfn, LayerLoad, LayerNorms, Norm, StandardLayers,
};

// the placeholder cache a paged layer is handed but never appends to
const PLACEHOLDER_KV_DIM: usize = 2;

/// Where a stack's MTP head keeps its weights, under the stack's prefix.
#[derive(Clone, Copy, Debug)]
pub struct MtpSpec {
    pub embedding_norm: &'static str,
    pub hidden_norm: &'static str,
    /// `[2 * hidden, hidden]` over `concat(normed embedding, normed hidden)`.
    pub projection: &'static str,
    /// One decoder layer, named as the stack's layers are inside; empty when its tensors sit beside the norms.
    pub block: &'static str,
    /// The head's norm before `lm_head` (DeepSeek's `shared_head.norm`); ERNIE's feeds the block's output straight in.
    pub final_norm: Option<&'static str>,
    /// The block keeps a dense MLP though the stack's layers route over experts.
    pub dense_block: bool,
    /// Position 0 has no previous token, so its embedding is zeroed (vLLM's ERNIE and DeepSeek heads).
    pub mask_first_position: bool,
    pub place: MtpPlace,
    /// How many heads the checkpoint has, one a draft: each reads the head before it (Step-3.5's three). A single head
    /// drafts every token of a chain.
    pub heads: usize,
    /// Each head's own `lm_head`; the target's without one.
    pub lm_head: Option<&'static str>,
    /// The next chained draft reads the final norm's output, not the block's.
    pub chain_normed: bool,
    /// The head reads the target's hidden states from before the stack's final norm.
    pub reads_pre_norm: bool,
    /// The block attends as the stack's sliding layers do.
    pub sliding: bool,
    /// The block's norm before its feed-forward, when not named as the stack's layers name theirs.
    pub pre_ffn_norm: Option<&'static str>,
    /// The heads' own token embeddings under the stack's prefix, where they read some (dots3-note's); such a head comes
    /// from [`MtpHead::from_parts`] and [`MtpHead::with_embeddings`].
    pub embeddings: Option<&'static str>,
}

/// What an [`MtpSpec`]'s names sit under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpPlace {
    /// The stack's prefix.
    Stack,
    /// The checkpoint's root (EXAONE 4.5's `mtp.*`).
    Root,
    /// `layers.N` for the first head and on, N the stack's layer count.
    LayersAfterStack,
    /// `{0}.N` for head N (Hy4's `mtp_layers.0`).
    Numbered(&'static str),
}

impl MtpSpec {
    /// DeepSeek V3's names, in the layer after the stack's last.
    pub const DEEPSEEK: Self = Self {
        embedding_norm: "enorm",
        hidden_norm: "hnorm",
        projection: "eh_proj",
        block: "",
        final_norm: Some("shared_head.norm"),
        dense_block: false,
        mask_first_position: false,
        place: MtpPlace::LayersAfterStack,
        heads: 1,
        lm_head: None,
        chain_normed: true,
        reads_pre_norm: false,
        sliding: false,
        pre_ffn_norm: None,
        embeddings: None,
    };
}

#[derive(Clone, Copy)]
struct DraftRow {
    seq_id: usize,
    position: usize,
}

/// The token each row reads: host values, or a `[rows]` U32 tensor a device sampler left on the GPU.
enum RowTokens<'a> {
    Host(Vec<u32>),
    Device(&'a Tensor),
}

/// What every forward of a head reads besides its rows.
struct MtpPass<'a> {
    embed: &'a dyn Fn(&Tensor) -> Result<Tensor>,
    kv_cache: &'a [(Tensor, Tensor)],
    paged_meta: &'a PagedAttentionMeta,
}

// what a Vulkan sampled draft chain reads besides its first logits, draft and positions
struct VulkanDraftCtx<'a> {
    pass: &'a MtpPass<'a>,
    lm_head: &'a dyn QuantMethod,
    sequences: &'a [&'a dyn crate::speculative::DraftSequence],
    rng: &'a Arc<Mutex<rand_isaac::Isaac64Rng>>,
    n_predict: usize,
}

/// The target's last forward, post final norm: every row, and the rows its logits came from.
struct Capture {
    full: Tensor,
    selected: Tensor,
}

/// What a replayed decode graph hands the head: the captured forward's two hidden-state outputs.
struct MtpGraphState {
    full: Tensor,
    selected: Tensor,
}

impl SpeculativeGraphState for MtpGraphState {
    fn tensors(&self) -> Vec<Tensor> {
        vec![self.full.clone(), self.selected.clone()]
    }

    fn with_tensors(&self, tensors: Vec<Tensor>) -> Result<Box<dyn SpeculativeGraphState>> {
        let [full, selected]: [Tensor; 2] =
            tensors.try_into().map_err(|tensors: Vec<Tensor>| {
                inference_tensor::Error::msg(format!(
                    "the MTP graph state holds two hidden tensors, got {}",
                    tensors.len()
                ))
            })?;
        Ok(Box::new(Self { full, selected }))
    }

    fn for_real_batch(&self, real_batch: usize) -> Result<Box<dyn SpeculativeGraphState>> {
        let rows = |hidden: &Tensor| -> Result<Tensor> {
            let captured = hidden.dim(0)?;
            if real_batch > captured {
                inference_tensor::bail!(
                    "MTP batch {real_batch} exceeds the captured batch {captured}"
                );
            }
            hidden.narrow(0, 0, real_batch)
        };
        Ok(Box::new(Self {
            full: rows(&self.full)?,
            selected: rows(&self.selected)?,
        }))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The decoder block an [`MtpHead`] runs between its input projection and its final norm.
pub trait MtpBlock: Send + Sync {
    /// One block over `[rows, 1, hidden]`, its attention writing paged layer `kv_layer_idx`.
    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        kv_layer_idx: usize,
    ) -> Result<Tensor>;
    /// Whether this block can replay inside a CUDA decode graph.
    fn cuda_decode_graphs(&self) -> bool {
        true
    }
    /// The block's tensors ISQ leaves alone, under the head's prefix.
    fn add_residual(&self, uvb_m: &UnVarBuilder);
}

/// A stack's own decoder layer as the head's block, named as the stack's layers are inside.
pub struct StandardMtpBlock<A = AttentionBlock, F = Ffn> {
    layer: DecoderLayer<A, F>,
    block: &'static str,
    norm_names: super::NormNames,
    self_attn_name: &'static str,
    cuda_decode_graphs: bool,
}

impl<A, F> StandardMtpBlock<A, F> {
    pub fn new(
        layer: DecoderLayer<A, F>,
        block: &'static str,
        norm_names: super::NormNames,
        self_attn_name: &'static str,
        cuda_decode_graphs: bool,
    ) -> Self {
        Self {
            layer,
            block,
            norm_names,
            self_attn_name,
            cuda_decode_graphs,
        }
    }
}

impl<A: LayerAttention, F: LayerFfn> MtpBlock for StandardMtpBlock<A, F> {
    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        kv_layer_idx: usize,
    ) -> Result<Tensor> {
        self.layer.forward(
            xs,
            None,
            &AttentionMask::None,
            Some(kv_cache),
            ctx,
            kv_layer_idx,
            None,
        )
    }

    fn cuda_decode_graphs(&self) -> bool {
        self.cuda_decode_graphs
    }

    fn add_residual(&self, uvb_m: &UnVarBuilder) {
        let owned_b;
        let uvb_b = if self.block.is_empty() {
            uvb_m
        } else {
            owned_b = uvb_m.pp(self.block);
            &owned_b
        };
        if let (Some(norm), Some(name)) = (&self.layer.norms.input, self.norm_names.input) {
            norm.add_residual(&uvb_b.pp(name));
        }
        if let (Some(norm), Some(name)) = (&self.layer.norms.pre_ffn, self.norm_names.pre_ffn) {
            norm.add_residual(&uvb_b.pp(name));
        }
        if let (Some((post_attn, post_ffn)), Some(attn_name), Some(ffn_name)) = (
            &self.layer.norms.post,
            self.norm_names.post_attn,
            self.norm_names.post_ffn,
        ) {
            post_attn.add_residual(&uvb_b.pp(attn_name));
            post_ffn.add_residual(&uvb_b.pp(ffn_name));
        }
        self.layer
            .self_attn
            .add_residual(&uvb_b.pp(self.self_attn_name));
        self.layer
            .mlp
            .add_residual(&uvb_b.pp(self.layer.mlp.name()));
    }
}

/// A head over a model's own block type, for stacks that are not a [`super::DecoderStack`].
pub struct MtpHeadParts<B> {
    pub embedding_norm: Norm,
    pub hidden_norm: Norm,
    pub projection: Arc<dyn QuantMethod>,
    pub block: B,
    pub final_norm: Option<Norm>,
    /// The norms' names under the head's prefix; `projection`, `block` and `dense_block` are the model's business.
    pub names: MtpSpec,
    pub lm_head: Option<Arc<dyn QuantMethod>>,
    /// The paged layer the block's attention writes, after the stack's.
    pub kv_layer_idx: usize,
    pub device: Device,
    pub dtype: inference_tensor::DType,
}

/// How a head turns a token embedding and a hidden state into its block's input.
enum MtpInput {
    /// `projection(concat(norm(embedding), norm(hidden)))`, the MTP layout.
    Projected {
        embedding_norm: Norm,
        hidden_norm: Norm,
        projection: Arc<dyn QuantMethod>,
    },
    /// `concat(embedding, hidden)` as is, the block norming both halves itself (EAGLE-3).
    Concat,
}

/// A drafter's own reduced vocabulary, read out over the target's: each target id gathers its draft id's logit, and
/// an id outside the draft vocabulary the `-inf` column appended after it.
pub struct DraftVocab {
    /// `[target vocab]` U32 draft ids, `draft vocab` for an undraftable one.
    pub gather: Tensor,
    /// `[1, 1]` `-inf` in the logits' dtype.
    pub floor: Tensor,
}

/// A head over `concat(embedding, hidden)` (EAGLE-3's): its block, final norm and own `lm_head` over `vocab`.
pub struct MtpConcatParts<B> {
    pub block: B,
    pub final_norm: Norm,
    pub lm_head: Arc<dyn QuantMethod>,
    pub vocab: Option<DraftVocab>,
    pub names: MtpSpec,
    pub kv_layer_idx: usize,
    pub device: Device,
    pub dtype: inference_tensor::DType,
}

/// One trained head: what turns an embedding and a hidden state into a draft's, with a paged layer of its own.
struct MtpStage<B> {
    input: MtpInput,
    block: B,
    final_norm: Option<Norm>,
    // the head's own `lm_head`
    lm_head: Option<Arc<dyn QuantMethod>>,
    kv_layer_idx: usize,
    placeholder_kv: Mutex<KvCache>,
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    graphs: crate::speculative::mtp_graph::MtpGraphs,
}

impl<B> MtpStage<B> {
    fn new(
        input: MtpInput,
        block: B,
        final_norm: Option<Norm>,
        lm_head: Option<Arc<dyn QuantMethod>>,
        kv_layer_idx: usize,
    ) -> Self {
        Self {
            input,
            block,
            final_norm,
            lm_head,
            kv_layer_idx,
            placeholder_kv: Mutex::new(KvCache::new_normal(PLACEHOLDER_KV_DIM, 1, 1)),
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            graphs: Default::default(),
        }
    }
}

pub struct MtpHead<B: MtpBlock = StandardMtpBlock> {
    // one head for every draft of a chain, or one a draft
    stages: Vec<MtpStage<B>>,
    names: MtpSpec,
    prefix: Option<String>,
    // the heads' own, named by `names.embeddings`
    embeddings: Option<Arc<dyn QuantMethod>>,
    // the stack's layer count, which numbers `MtpPlace::LayersAfterStack`
    first_layer: usize,
    device: Device,
    dtype: inference_tensor::DType,
    n_predict: usize,
    // the target's `lm_head` at the drafts' own weight type; verification keeps the target's
    draft_lm_head: Option<Arc<dyn QuantMethod>>,
    draft_vocab: Option<DraftVocab>,
    capture: Mutex<Option<Capture>>,
    // the last prompt row's hidden state, whose next token is only known once it is sampled
    pending_tails: Mutex<HashMap<usize, (usize, Tensor)>>,
    // for a target that turns images' tokens by row and column
    planes: Option<RowPlanes>,
}

/// A chain of drafts under way: what the rows of the later heads start from, and each sequence's last position.
struct Chain {
    refresh: Vec<DraftRow>,
    refresh_tokens: Vec<u32>,
    refresh_hidden: Tensor,
    // each draft so far and the hidden state it is read with, `[batch]` and `[batch, hidden]`
    drafts: Vec<(Tensor, Tensor)>,
    seq_ids: Vec<usize>,
    cursor: Vec<usize>,
}

impl MtpHead<StandardMtpBlock> {
    /// The head on the device the stack's head and final norm use, as the paged layer after the stack's.
    pub(super) fn load<F>(
        spec: &DecoderSpec,
        mtp: &MtpSpec,
        vb_m: &ShardedVarBuilder,
        stack: &DecoderStack<AttentionBlock, F>,
        is_gptx: bool,
        loading_isq: bool,
        attention: &AttentionImplementation,
    ) -> Result<Self> {
        let mapper = &*stack.mapper;
        let device = stack.device.clone();
        let first_layer = spec.num_layers();
        let window = spec.sliding_window().filter(|_| mtp.sliding);
        let block_spec = DecoderSpec {
            moe: spec.moe.clone().filter(|_| !mtp.dense_block),
            layer_windows: vec![window; first_layer + mtp.heads],
            ..spec.clone()
        };
        let dtype = vb_m.dtype();
        let rope = match &spec.local_rope {
            Some(local) if window.is_some() => local,
            _ => &spec.rope,
        };
        let head_dim = spec.head_dim_of(window.is_some());
        let rope = spec.rope(rope, head_dim, vb_m, &device, is_gptx, dtype)?;
        let builder = StandardLayers {
            spec: &block_spec,
            ropes: HashMap::from([(device.location(), Arc::new(rope))]),
            local_ropes: None,
        };
        let stages = (0..mtp.heads)
            .map(|head| {
                let kv_layer_idx = first_layer + head;
                let vb_m = match mtp.place {
                    MtpPlace::Stack => vb_m.clone(),
                    MtpPlace::Root => vb_m.root(),
                    MtpPlace::LayersAfterStack => {
                        vb_m.pp(spec.module_names.layers).pp(kv_layer_idx)
                    }
                    MtpPlace::Numbered(layers) => vb_m.pp(layers).pp(head),
                };
                let comm = mapper.get_comm_for(kv_layer_idx)?;
                let load = LayerLoad {
                    mapper,
                    layer_idx: kv_layer_idx,
                    loading_isq,
                    comm: &comm,
                    device: &device,
                    attention,
                };
                let vb_block = vb_m.pp(mtp.block);
                let (self_attn, mlp) = builder.build(&load, vb_block.clone())?;
                let names = super::NormNames {
                    pre_ffn: mtp.pre_ffn_norm.or(spec.norm_names.pre_ffn),
                    ..spec.norm_names
                };
                let norm = |vb: ShardedVarBuilder| {
                    Norm::new(
                        spec.norm,
                        spec.hidden_size,
                        spec.rms_norm_eps,
                        mapper.set_nm_device(vb, false),
                    )
                };
                let layer = DecoderLayer {
                    streams: None,
                    pre_hook: None,
                    gated_residuals: None,
                    layer_gains: None,
                    residual_mlp: None,
                    parallel: spec.parallel_residual,
                    self_attn,
                    mlp,
                    norms: LayerNorms {
                        input: names
                            .input
                            .map(|name| norm(vb_block.pp(name)))
                            .transpose()?,
                        pre_ffn: names
                            .pre_ffn
                            .map(|name| norm(vb_block.pp(name)))
                            .transpose()?,
                        post: match (names.post_attn, names.post_ffn) {
                            (Some(post_attn), Some(post_ffn)) => {
                                Some((norm(vb_block.pp(post_attn))?, norm(vb_block.pp(post_ffn))?))
                            }
                            (None, None) => None,
                            _ => inference_tensor::bail!(
                                "an MTP head's layer names both post norms or neither"
                            ),
                        },
                    },
                };
                let input = MtpInput::Projected {
                    embedding_norm: norm(vb_m.pp(mtp.embedding_norm))?,
                    hidden_norm: norm(vb_m.pp(mtp.hidden_norm))?,
                    projection: spec.replicated_linear(
                        2 * spec.hidden_size,
                        spec.hidden_size,
                        false,
                        mapper.set_nm_device(vb_m.pp(mtp.projection), loading_isq),
                    )?,
                };
                let block = StandardMtpBlock::new(
                    layer,
                    mtp.block,
                    names,
                    spec.module_names.self_attn,
                    true,
                );
                let final_norm = mtp.final_norm.map(|name| norm(vb_m.pp(name))).transpose()?;
                let lm_head = mtp
                    .lm_head
                    .map(|name| {
                        spec.replicated_linear(
                            spec.hidden_size,
                            spec.vocab_size,
                            false,
                            mapper.set_nm_device(vb_m.pp(name), loading_isq),
                        )
                    })
                    .transpose()?;
                Ok(MtpStage::new(
                    input,
                    block,
                    final_norm,
                    lm_head,
                    kv_layer_idx,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::with_stages(stages, *mtp, device, dtype))
    }
}

impl<B: MtpBlock> MtpHead<B> {
    // each draft step ranked, drawn and chained on the device: no read-back until the verifier's
    fn vulkan_sampled_drafts(
        &self,
        ctx: VulkanDraftCtx<'_>,
        first: Tensor,
        mut draft: MtpDraft,
        chain: &mut Chain,
    ) -> Result<SpeculativeProposalBatch> {
        use rand::Rng;
        let batch = ctx.sequences.len();
        let device = draft.chain_hidden.device().clone();
        let (mut tokens, mut ids, mut probs) = (Vec::new(), Vec::new(), Vec::new());
        let mut step_logits = first;
        for step in 0..ctx.n_predict {
            let mut packed = Vec::with_capacity(batch);
            let mut params =
                Vec::with_capacity(batch * inference_tensor::vulkan::RANKED_DRAW_PARAM_WORDS);
            for (row, seq) in ctx.sequences.iter().enumerate() {
                let sampler = seq.sampler();
                packed.push(inference_tensor::vulkan::ranked_top_k(
                    &step_logits.narrow(0, row, 1)?,
                    sampler.ranked_temperature(),
                )?);
                let uniform: f32 = seq
                    .sampling_rng(ctx.rng)
                    .lock()
                    .expect("could not lock rng mutex")
                    .random();
                params.extend(sampler.ranked_draw_params(uniform));
            }
            let packed = Tensor::cat(&packed, 0)?;
            let params = Tensor::from_vec(
                params,
                (batch, inference_tensor::vulkan::RANKED_DRAW_PARAM_WORDS),
                &device,
            )?;
            let (step_ids, step_probs, drafts) =
                inference_tensor::vulkan::ranked_draw(&packed, &params)?;
            ids.push(step_ids);
            probs.push(step_probs);
            tokens.push(drafts.clone());
            if step + 1 == ctx.n_predict {
                break;
            }
            draft = self.next_draft(ctx.pass, chain, RowTokens::Device(&drafts), &draft)?;
            step_logits = self.draft_logits(step + 1, ctx.lm_head, &draft.logits_hidden)?;
        }
        // [batch, n_predict] tokens, [batch, n_predict, K] supports
        let tokens = Tensor::stack(&tokens, 1)?;
        let (ids, probs) = (Tensor::stack(&ids, 1)?, Tensor::stack(&probs, 1)?);
        let proposals = (0..batch)
            .map(|row| {
                Ok(SpeculativeProposal {
                    tree_parents: None,
                    tokens: crate::speculative::SpeculativeTokens::from_device(tokens.get(row)?)?,
                    distribution: Some(
                        crate::speculative::SpeculativeProposalDistribution::SparseProbs(
                            crate::speculative::SparseSpeculativeProbs::new(
                                ids.get(row)?,
                                probs.get(row)?,
                            )?,
                        ),
                    ),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SpeculativeProposalBatch::new(proposals))
    }

    fn with_stages(
        stages: Vec<MtpStage<B>>,
        names: MtpSpec,
        device: Device,
        dtype: inference_tensor::DType,
    ) -> Self {
        Self {
            first_layer: stages.first().map_or(0, |stage| stage.kv_layer_idx),
            stages,
            names,
            prefix: None,
            embeddings: None,
            device,
            dtype,
            n_predict: 0,
            draft_lm_head: None,
            draft_vocab: None,
            capture: Mutex::new(None),
            pending_tails: Mutex::new(HashMap::new()),
            planes: None,
        }
    }

    pub fn from_parts(parts: MtpHeadParts<B>) -> Self {
        let input = MtpInput::Projected {
            embedding_norm: parts.embedding_norm,
            hidden_norm: parts.hidden_norm,
            projection: parts.projection,
        };
        let stage = MtpStage::new(
            input,
            parts.block,
            parts.final_norm,
            parts.lm_head,
            parts.kv_layer_idx,
        );
        Self::with_stages(vec![stage], parts.names, parts.device, parts.dtype)
    }

    pub fn with_embeddings(mut self, embeddings: Option<Arc<dyn QuantMethod>>) -> Self {
        self.embeddings = embeddings;
        self
    }

    /// Turns the rows as the target turned them, from the positions [`Self::record_planes`] gets.
    pub fn set_plane_tables(&mut self, rope: Arc<dyn PlaneTables>) {
        self.planes = Some(RowPlanes::new(rope));
    }

    /// A step's positions, `[planes, batch, rows]` for a prompt and none for text that counts on from it.
    pub fn record_planes(&self, positions: Option<&Tensor>) -> Result<()> {
        match &self.planes {
            Some(planes) if self.n_predict > 0 => planes.record(positions),
            _ => Ok(()),
        }
    }

    /// Forgets sequences that are done.
    pub fn release(&self, seq_ids: &[usize]) {
        if let Some(planes) = &self.planes {
            planes.release(seq_ids);
        }
    }

    /// The paged layers the heads write, one each.
    pub fn num_heads(&self) -> usize {
        self.stages.len()
    }

    /// A head whose block reads `concat(embedding, hidden)` itself and drafts through its own `lm_head`.
    pub fn concat(parts: MtpConcatParts<B>) -> Self {
        let MtpConcatParts {
            block,
            final_norm,
            lm_head,
            vocab,
            names,
            kv_layer_idx,
            device,
            dtype,
        } = parts;
        let input = MtpInput::Concat;
        let stage = MtpStage::new(input, block, Some(final_norm), Some(lm_head), kv_layer_idx);
        Self {
            draft_vocab: vocab,
            ..Self::with_stages(vec![stage], names, device, dtype)
        }
    }

    /// Places this head's ISQ residual tensors under `prefix` inside the stack's prefix.
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = Some(prefix.into());
        self
    }

    /// The first head's block.
    pub fn block(&self) -> &B {
        &self.stages[0].block
    }

    // the head that writes draft `step`
    fn stage(&self, step: usize) -> &MtpStage<B> {
        &self.stages[step.min(self.stages.len() - 1)]
    }

    /// Draft logits over the target's vocabulary: through `lm_head`, then scattered from a reduced draft vocabulary.
    fn draft_logits(
        &self,
        step: usize,
        lm_head: &dyn QuantMethod,
        hidden: &Tensor,
    ) -> Result<Tensor> {
        let lm_head = self.stage(step).lm_head.as_deref().unwrap_or(lm_head);
        let logits = lm_head.forward(hidden)?;
        let Some(vocab) = &self.draft_vocab else {
            return Ok(logits);
        };
        let rows = logits.dim(0)?;
        let floor = vocab
            .floor
            .to_dtype(logits.dtype())?
            .broadcast_as((rows, 1))?
            .contiguous()?;
        Tensor::cat(&[&logits, &floor], 1)?.index_select(&vocab.gather, 1)
    }

    pub fn at_root(&self) -> bool {
        self.names.place == MtpPlace::Root
    }

    pub fn reads_pre_norm(&self) -> bool {
        self.names.reads_pre_norm
    }

    pub fn n_predict(&self) -> usize {
        self.n_predict
    }

    /// Drafts through a copy of `lm_head` quantized to `isq`; `None` drafts through the target's own head.
    pub fn set_draft_lm_head(
        &mut self,
        lm_head: &Arc<dyn QuantMethod>,
        isq: Option<IsqType>,
    ) -> Result<()> {
        if matches!(self.stages[0].input, MtpInput::Concat) {
            return Ok(());
        }
        let Some(isq) = isq else {
            self.draft_lm_head = None;
            return Ok(());
        };
        let device = lm_head.dtype_and_device().1;
        let quantized = |head: &Arc<dyn QuantMethod>| {
            head.clone().apply_isq(
                Some(isq),
                device.clone(),
                &std::sync::atomic::AtomicUsize::new(0),
                None,
                QuantizeOntoGuard::new(),
            )
        };
        if self.stages[0].lm_head.is_none() {
            self.draft_lm_head = Some(quantized(lm_head)?);
        }
        for own in self.stages.iter_mut().filter_map(|s| s.lm_head.as_mut()) {
            *own = quantized(own)?;
        }
        Ok(())
    }

    pub fn set_n_predict(&mut self, n_predict: usize) {
        self.n_predict = n_predict;
        *self.capture.lock().expect("mtp capture poisoned") = None;
        self.pending_tails
            .lock()
            .expect("mtp tails poisoned")
            .clear();
    }

    /// Keeps the target's hidden states the head reads while drafting is on.
    pub fn record(&self, full: &Tensor, selected: &Tensor) {
        if self.n_predict > 0 {
            *self.capture.lock().expect("mtp capture poisoned") = Some(Capture {
                full: full.clone(),
                selected: selected.clone(),
            });
        }
    }

    /// The capture a decode graph's forward just made, which its replays hand back through [`MtpHead::install`].
    pub fn take_graph_state(&self) -> Option<Box<dyn SpeculativeGraphState>> {
        let capture = self.capture.lock().expect("mtp capture poisoned");
        capture.as_ref().map(|capture| {
            Box::new(MtpGraphState {
                full: capture.full.clone(),
                selected: capture.selected.clone(),
            }) as Box<dyn SpeculativeGraphState>
        })
    }

    pub fn install(&self, state: &dyn SpeculativeGraphState) -> Result<()> {
        let state = state
            .as_any()
            .downcast_ref::<MtpGraphState>()
            .ok_or_else(|| {
                inference_tensor::Error::msg("foreign speculative graph state for an MTP head")
            })?;
        *self.capture.lock().expect("mtp capture poisoned") = Some(Capture {
            full: state.full.clone(),
            selected: state.selected.clone(),
        });
        Ok(())
    }

    /// The last forward's selected hidden rows, `(batch_idx, row)` each, as `[rows, hidden]`.
    pub fn target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        let capture = self.capture.lock().expect("mtp capture poisoned");
        let Some(capture) = capture.as_ref() else {
            return Ok(None);
        };
        let rows = rows
            .iter()
            .map(|&(batch_idx, row)| capture.selected.get(batch_idx)?.narrow(0, row, 1))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Tensor::cat(&rows, 0)?))
    }

    /// One query per row, each its own batch entry at its position; `hidden` is `[rows, hidden]`. The draft's
    /// `logits_hidden` feeds `lm_head` and its `chain_hidden` (the block's output) the next chained draft, `[rows, hidden]`
    /// each. A drafting step replays it from a CUDA graph per row count.
    fn forward_rows(
        &self,
        stage: &MtpStage<B>,
        pass: &MtpPass<'_>,
        rows: &[DraftRow],
        tokens: RowTokens<'_>,
        hidden: &Tensor,
    ) -> Result<MtpDraft> {
        let MtpPass {
            embed,
            kv_cache,
            paged_meta,
        } = *pass;
        let n = rows.len();
        let seq_ids = rows.iter().map(|row| row.seq_id).collect::<Vec<_>>();
        let starts = rows.iter().map(|row| row.position).collect::<Vec<_>>();
        let context_lens = starts.iter().map(|p| p + 1).collect::<Vec<_>>();
        let hidden = hidden
            .to_device(&self.device)?
            .to_dtype(self.dtype)?
            .reshape((n, 1, ()))?
            .contiguous()?;
        let tables = match &self.planes {
            Some(planes) => {
                let rows = rows.iter().map(|row| (row.seq_id, row.position));
                planes.tables(rows, self.dtype, &self.device)?
            }
            None => None,
        };
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        let by_index = tables.is_none();
        let forward = |inputs: MtpForwardInputs<'_>| {
            self.forward_inputs(stage, embed, inputs, tables.clone(), kv_cache)
        };
        // a position-0 row's zeroed embedding is masked on the host, which a graph would bake in
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if stage.block.cuda_decode_graphs()
            && by_index
            && paged_meta.sliding_window.is_none()
            && !(self.names.mask_first_position && starts.contains(&0))
        {
            let (k, v) = &kv_cache[stage.kv_layer_idx];
            let run = crate::speculative::mtp_graph::MtpGraphRun {
                shape: (n, 1),
                tokens: match &tokens {
                    RowTokens::Host(tokens) => {
                        crate::speculative::mtp_graph::MtpGraphTokens::Host(tokens)
                    }
                    RowTokens::Device(tokens) => {
                        crate::speculative::mtp_graph::MtpGraphTokens::Device(tokens)
                    }
                },
                head_positions: &[],
                positions: &context_lens,
                starts: &starts,
                target_hidden: &hidden,
                decode_rows: crate::speculative::paged_rows::make_paged_rows_decode_rows(
                    &seq_ids,
                    &context_lens,
                    paged_meta,
                    &self.device,
                )?,
                kv: vec![k.id(), v.id()],
            };
            if let Some(draft) = stage.graphs.forward(&run, &forward)? {
                return Self::flatten(draft, n);
            }
        }
        let metadata = make_paged_rows_metadata(&seq_ids, &context_lens, paged_meta, &self.device)?;
        let tokens = match tokens {
            RowTokens::Host(tokens) => Tensor::from_vec(tokens, (n, 1), &self.device)?,
            RowTokens::Device(tokens) => tokens.reshape((n, 1))?,
        };
        let draft = forward(MtpForwardInputs {
            tokens: &tokens,
            positions: None,
            target_hidden: &hidden,
            metadata: &metadata,
            starts: &starts,
        })?;
        Self::flatten(draft, n)
    }

    fn flatten(draft: MtpDraft, rows: usize) -> Result<MtpDraft> {
        Ok(MtpDraft {
            logits_hidden: draft.logits_hidden.reshape((rows, ()))?,
            chain_hidden: draft.chain_hidden.reshape((rows, ()))?,
        })
    }

    /// The drafter forward over device inputs, eager or under a graph capture: `[n, 1]` tokens and `[n, 1, hidden]`
    /// target hidden states, roped from `inputs.metadata`'s positions or else `inputs.starts`.
    fn forward_inputs(
        &self,
        stage: &MtpStage<B>,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
        inputs: MtpForwardInputs<'_>,
        tables: Option<(Tensor, Tensor)>,
        kv_cache: &[(Tensor, Tensor)],
    ) -> Result<MtpDraft> {
        let n = inputs.starts.len();
        let mut embeds = match &self.embeddings {
            Some(own) => own.embedding_forward(inputs.tokens, self.dtype)?,
            None => embed(inputs.tokens)?,
        };
        if self.names.mask_first_position && inputs.starts.contains(&0) {
            let keep = inputs
                .starts
                .iter()
                .map(|&position| f32::from(u8::from(position != 0)))
                .collect::<Vec<_>>();
            let keep = Tensor::from_vec(keep, (n, 1, 1), &self.device)?.to_dtype(embeds.dtype())?;
            embeds = embeds.broadcast_mul(&keep)?;
        }
        let xs = match &stage.input {
            MtpInput::Projected {
                embedding_norm,
                hidden_norm,
                projection,
            } => projection.forward(&Tensor::cat(
                &[
                    embedding_norm.forward(&embeds)?,
                    hidden_norm.forward(inputs.target_hidden)?,
                ],
                D::Minus1,
            )?)?,
            MtpInput::Concat => Tensor::cat(&[&embeds, inputs.target_hidden], D::Minus1)?,
        };
        let logit_rows = vec![(0, 1); n];
        let flash = FlashParams::empty(false);
        let mut ctx = ModelForwardContext::new(
            inputs.starts,
            &logit_rows,
            inputs.starts,
            Some((kv_cache, inputs.metadata)),
            &flash,
        );
        if let Some((cos, sin)) = tables {
            ctx.set_rope_tables(cos, sin);
        }
        // nothing is kept in it, so a forward that panicked holding it left nothing behind
        let mut placeholder = stage
            .placeholder_kv
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let block_out = stage
            .block
            .forward(&xs, &mut placeholder, &mut ctx, stage.kv_layer_idx)?;
        let logits_hidden = match &stage.final_norm {
            Some(norm) => norm.forward(&block_out)?,
            None => block_out.clone(),
        };
        let chain_hidden = if self.names.chain_normed {
            logits_hidden.clone()
        } else {
            block_out
        };
        Ok(MtpDraft {
            logits_hidden,
            chain_hidden,
        })
    }

    // the heads the configured number of drafts goes through
    fn active_stages(&self) -> &[MtpStage<B>] {
        &self.stages[..self.stages.len().min(self.n_predict.max(1))]
    }

    /// The draft after `draft`, whose tokens are `drafts`. A lone head reads that one row more. The next of several has
    /// K/V of its own, so it reads the kept rows and every draft so far.
    fn next_draft(
        &self,
        pass: &MtpPass<'_>,
        chain: &mut Chain,
        drafts: RowTokens<'_>,
        draft: &MtpDraft,
    ) -> Result<MtpDraft> {
        let batch = chain.seq_ids.len();
        if self.stages.len() == 1 {
            let rows = chain
                .seq_ids
                .iter()
                .zip(chain.cursor.iter_mut())
                .map(|(&seq_id, position)| {
                    *position += 1;
                    DraftRow {
                        seq_id,
                        position: *position,
                    }
                })
                .collect::<Vec<_>>();
            return self.forward_rows(&self.stages[0], pass, &rows, drafts, &draft.chain_hidden);
        }
        let drafts = match drafts {
            RowTokens::Host(drafts) => Tensor::from_vec(drafts, (batch,), &self.device)?,
            RowTokens::Device(drafts) => drafts.reshape((batch,))?,
        };
        chain.drafts.push((drafts, draft.chain_hidden.clone()));
        let refresh = Tensor::from_vec(
            chain.refresh_tokens.clone(),
            (chain.refresh_tokens.len(),),
            &self.device,
        )?;
        let (mut tokens, mut hidden) = (vec![&refresh], vec![&chain.refresh_hidden]);
        let mut rows = chain.refresh.clone();
        for (step, (drafts, states)) in chain.drafts.iter().enumerate() {
            tokens.push(drafts);
            hidden.push(states);
            rows.extend(
                chain
                    .seq_ids
                    .iter()
                    .zip(&chain.cursor)
                    .map(|(&seq_id, position)| DraftRow {
                        seq_id,
                        position: position + 1 + step,
                    }),
            );
        }
        let out = self.forward_rows(
            self.stage(chain.drafts.len()),
            pass,
            &rows,
            RowTokens::Device(&Tensor::cat(&tokens, 0)?),
            &Tensor::cat(&hidden, 0)?,
        )?;
        let last = |t: Tensor| t.narrow(0, rows.len() - batch, batch)?.contiguous();
        Ok(MtpDraft {
            logits_hidden: last(out.logits_hidden)?,
            chain_hidden: last(out.chain_hidden)?,
        })
    }

    /// Catches the heads up over a prompt chunk: row p takes token p+1 and the target's hidden at p, except the last
    /// prompt row, kept until its next token is sampled.
    pub fn prefill(
        &self,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
        ctx: SpeculativePrefillCtx<'_>,
    ) -> Result<()> {
        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache;
        let full = match self.capture.lock().expect("mtp capture poisoned").as_ref() {
            Some(capture) => capture.full.clone(),
            None => return Ok(()),
        };
        let mut rows = Vec::new();
        let mut tokens = Vec::new();
        let mut hidden_rows = Vec::new();
        let mut tails = self.pending_tails.lock().expect("mtp tails poisoned");
        for (i, &seq_id) in ctx.seq_ids.iter().enumerate() {
            let batch_idx = ctx.batch_indices[i];
            let toks = ctx.tokens[i];
            let (start, end) = ctx.chunk_ranges[i];
            if end <= start || full.dim(1)? < end - start {
                inference_tensor::bail!(
                    "MTP prefill rows out of range: chunk=({start}, {end}), hidden rows={}",
                    full.dim(1)?
                );
            }
            if let Some(planes) = &self.planes {
                planes.read_chunk(seq_id, batch_idx, start, end);
            }
            let seq_hidden = full.get(batch_idx)?;
            // a chunk after the first resumes from the tail its predecessor left
            if let Some((position, hidden)) = tails.remove(&seq_id)
                && position + 1 == start
            {
                rows.push(DraftRow { seq_id, position });
                tokens.push(toks[start]);
                hidden_rows.push(hidden);
            }
            let last = end - 1;
            tails.insert(seq_id, (last, seq_hidden.narrow(0, last - start, 1)?));
            for position in start..last {
                rows.push(DraftRow { seq_id, position });
                tokens.push(toks[position + 1]);
            }
            if last > start {
                hidden_rows.push(seq_hidden.narrow(0, 0, last - start)?);
            }
        }
        drop(tails);
        if rows.is_empty() {
            return Ok(());
        }
        let hidden = Tensor::cat(&hidden_rows, 0)?;
        let pass = MtpPass {
            embed,
            kv_cache,
            paged_meta,
        };
        for stage in self.active_stages() {
            self.forward_rows(
                stage,
                &pass,
                &rows,
                RowTokens::Host(tokens.clone()),
                &hidden,
            )?;
        }
        Ok(())
    }

    /// Drafts `ctx.proposal_len` tokens per sequence: a refresh over the rows the last verify kept (and any prompt
    /// tail), then a chain of single-row steps, each fed the previous draft.
    pub fn propose(
        &self,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
        lm_head: &dyn QuantMethod,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        let lm_head = self.draft_lm_head.as_deref().unwrap_or(lm_head);
        let n_predict = ctx.proposal_len;
        let batch = ctx.sequences.len();
        if batch == 0 || n_predict == 0 {
            return Ok(None);
        }
        if n_predict > self.n_predict {
            inference_tensor::bail!(
                "MTP proposal length {n_predict} is outside the configured range 1..={}",
                self.n_predict
            );
        }
        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache;
        if kv_cache.len() < self.first_layer + self.stages.len() {
            inference_tensor::bail!("the paged cache has no MTP layer");
        }
        let selected = match self.capture.lock().expect("mtp capture poisoned").as_ref() {
            Some(capture) => capture.selected.clone(),
            None => return Ok(None),
        };
        {
            let mut kv_mgr = crate::get_mut_arcmutex!(paged_meta.kv_cache_manager);
            for (seq_id, base_len) in ctx.seq_ids.iter().zip(ctx.base_lens) {
                if kv_mgr
                    .allocate_slots(*seq_id, base_len + n_predict, &[])
                    .is_none()
                {
                    return Ok(None);
                }
            }
        }

        let mut rows = Vec::new();
        let mut row_tokens = Vec::new();
        let mut hidden_rows = Vec::with_capacity(batch);
        let mut last_rows = Vec::with_capacity(batch);
        let mut tails = self.pending_tails.lock().expect("mtp tails poisoned");
        for (i, seq) in ctx.sequences.iter().enumerate() {
            let (batch_idx, count) = ctx.target_rows[i];
            let base_len = ctx.base_lens[i];
            let toks = seq.get_toks();
            if count == 0 || base_len < count || toks.len() <= base_len {
                inference_tensor::bail!(
                    "MTP refresh rows out of range: base_len={base_len}, count={count}, toks={}",
                    toks.len()
                );
            }
            let seq_id = ctx.seq_ids[i];
            if let Some((position, hidden)) = tails.remove(&seq.id())
                && position + 1 < toks.len()
            {
                rows.push(DraftRow { seq_id, position });
                row_tokens.push(toks[position + 1]);
                hidden_rows.push(hidden);
            }
            for r in 0..count {
                let position = base_len - count + r;
                rows.push(DraftRow { seq_id, position });
                row_tokens.push(toks[position + 1]);
            }
            hidden_rows.push(selected.get(batch_idx)?.narrow(0, 0, count)?);
            last_rows.push(rows.len() - 1);
        }
        tails.retain(|seq_id, _| ctx.seq_ids.contains(seq_id));
        drop(tails);
        let hidden = Tensor::cat(&hidden_rows, 0)?;
        let pass = MtpPass {
            embed,
            kv_cache,
            paged_meta,
        };
        // the heads past this chain's drafts still have to read the rows it keeps
        for stage in self.active_stages().iter().skip(n_predict) {
            let tokens = RowTokens::Host(row_tokens.clone());
            self.forward_rows(stage, &pass, &rows, tokens, &hidden)?;
        }
        let out = self.forward_rows(
            &self.stages[0],
            &pass,
            &rows,
            RowTokens::Host(row_tokens.clone()),
            &hidden,
        )?;
        #[allow(clippy::cast_possible_truncation)]
        let last = Tensor::from_vec(
            last_rows.iter().map(|&row| row as u32).collect::<Vec<_>>(),
            (batch,),
            out.chain_hidden.device(),
        )?;
        let mut draft = MtpDraft {
            logits_hidden: out.logits_hidden.index_select(&last, 0)?,
            chain_hidden: out.chain_hidden.index_select(&last, 0)?,
        };
        let mut chain = Chain {
            cursor: last_rows.iter().map(|&row| rows[row].position).collect(),
            seq_ids: ctx.seq_ids.to_vec(),
            refresh: rows,
            refresh_tokens: row_tokens,
            refresh_hidden: hidden
                .to_device(&self.device)?
                .to_dtype(draft.chain_hidden.dtype())?,
            drafts: Vec::new(),
        };

        // drafts left on the device reach the verifier without a read-back of their own
        #[cfg(feature = "cuda")]
        {
            let device = draft.chain_hidden.device().clone();
            let sampler = crate::speculative::proposer::CudaDraftSampler::new(
                ctx.sequences,
                n_predict,
                &device,
                &ctx.rng,
            )?;
            let greedy =
                device.is_cuda() && ctx.sequences.iter().all(|seq| seq.sampler().is_argmax());
            if sampler.is_some() || greedy {
                let mut steps = Vec::with_capacity(n_predict);
                let mut samples = Vec::with_capacity(n_predict);
                let mut logits = Vec::with_capacity(n_predict);
                for step in 0..n_predict {
                    let step_logits = self.draft_logits(step, lm_head, &draft.logits_hidden)?;
                    let vocab = step_logits.dim(D::Minus1)?;
                    let drafts = match &sampler {
                        Some(sampler) => {
                            let sample = sampler.sample_on_device(step, &step_logits)?;
                            let drafts = sample.tokens.clone();
                            samples.push(sample);
                            drafts
                        }
                        None => {
                            let drafts = greedy_device_drafts(&step_logits)?;
                            logits.push(step_logits);
                            drafts
                        }
                    };
                    steps.push(drafts.clone());
                    if step + 1 == n_predict {
                        break;
                    }
                    // a row with no finite logits drafts an invalid id, which the embedding must not read
                    #[allow(clippy::cast_possible_truncation)]
                    let drafts = drafts.clamp(0u32, (vocab - 1) as u32)?;
                    draft =
                        self.next_draft(&pass, &mut chain, RowTokens::Device(&drafts), &draft)?;
                }
                // [batch, n_predict]
                let tokens = Tensor::stack(&steps, 1)?;
                let stack = |parts: Vec<&Tensor>| Tensor::stack(&parts, 1);
                let sparse = (!samples.is_empty())
                    .then(|| {
                        Ok::<_, inference_tensor::Error>((
                            stack(samples.iter().map(|sample| &sample.ids).collect())?,
                            stack(samples.iter().map(|sample| &sample.probs).collect())?,
                        ))
                    })
                    .transpose()?;
                let logits = (!logits.is_empty())
                    .then(|| stack(logits.iter().collect()))
                    .transpose()?;
                let proposals = (0..batch)
                    .map(|row| {
                        let tokens =
                            crate::speculative::SpeculativeTokens::from_device(tokens.get(row)?)?;
                        let distribution = match (&sparse, &logits) {
                            (Some((ids, probs)), _) => {
                                crate::speculative::SpeculativeProposalDistribution::SparseProbs(
                                    crate::speculative::SparseSpeculativeProbs::new(
                                        ids.get(row)?,
                                        probs.get(row)?,
                                    )?,
                                )
                            }
                            (None, Some(logits)) => {
                                crate::speculative::SpeculativeProposalDistribution::Logits(
                                    logits.get(row)?,
                                )
                            }
                            (None, None) => {
                                unreachable!("a device draft step keeps its distribution")
                            }
                        };
                        Ok(SpeculativeProposal {
                            tree_parents: None,
                            tokens,
                            distribution: Some(distribution),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                return Ok(Some(SpeculativeProposalBatch::new(proposals)));
            }
        }

        // sampled drafts on a Vulkan GPU stay there too: each step ranked and drawn on the device, the support it drew
        // from kept as the proposal's distribution for the verifier (a grammar's verify reads only the tokens)
        if draft.chain_hidden.device().is_vulkan()
            && ctx.sequences.iter().all(|seq| !seq.sampler().is_argmax())
        {
            let first = self.draft_logits(0, lm_head, &draft.logits_hidden)?;
            if ctx
                .sequences
                .iter()
                .all(|seq| seq.sampler().can_draw_on_vulkan(&first))
            {
                return self
                    .vulkan_sampled_drafts(
                        VulkanDraftCtx {
                            pass: &pass,
                            lm_head,
                            sequences: ctx.sequences,
                            rng: &ctx.rng,
                            n_predict,
                        },
                        first,
                        draft,
                        &mut chain,
                    )
                    .map(Some);
            }
        }

        // greedy drafts on a Vulkan GPU stay there: each step's argmax feeds the next without a read-back
        if draft.chain_hidden.device().is_vulkan()
            && ctx.sequences.iter().all(|seq| seq.sampler().is_argmax())
        {
            let mut steps = Vec::with_capacity(n_predict);
            let mut logits = Vec::with_capacity(n_predict);
            for step in 0..n_predict {
                let step_logits = self.draft_logits(step, lm_head, &draft.logits_hidden)?;
                let drafts = step_logits
                    .argmax(D::Minus1)?
                    .to_dtype(inference_tensor::DType::U32)?;
                steps.push(drafts.clone());
                logits.push(step_logits);
                if step + 1 == n_predict {
                    break;
                }
                // an argmax is always a vocabulary id, so no clamp (a host round trip on Vulkan)
                draft = self.next_draft(&pass, &mut chain, RowTokens::Device(&drafts), &draft)?;
            }
            // [batch, n_predict] tokens, [batch, n_predict, vocab] logits
            let tokens = Tensor::stack(&steps, 1)?;
            let logits = Tensor::stack(&logits, 1)?;
            let proposals = (0..batch)
                .map(|row| {
                    Ok(SpeculativeProposal {
                        tree_parents: None,
                        tokens: crate::speculative::SpeculativeTokens::from_device(
                            tokens.get(row)?,
                        )?,
                        distribution: Some(
                            crate::speculative::SpeculativeProposalDistribution::Logits(
                                logits.get(row)?,
                            ),
                        ),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Some(SpeculativeProposalBatch::new(proposals)));
        }

        let mut contexts = ctx
            .sequences
            .iter()
            .map(|seq| seq.get_toks().to_vec())
            .collect::<Vec<_>>();
        let mut tokens = vec![Vec::with_capacity(n_predict); batch];
        let mut logits = Vec::with_capacity(n_predict);
        // each step's ranked supports per row, kept while every step's row drew from one
        let mut supports: Option<Vec<Vec<crate::sampler::RankedProbs>>> =
            Some((0..batch).map(|_| Vec::with_capacity(n_predict)).collect());
        for step in 0..n_predict {
            let step_logits = self.draft_logits(step, lm_head, &draft.logits_hidden)?;
            let (drafts, step_supports) = crate::speculative::proposer::sample_ranked_draft_rows(
                &step_logits,
                ctx.sequences,
                &mut contexts,
                &ctx.rng,
            )?;
            match (supports.as_mut(), step_supports) {
                (Some(rows), Some(step_rows)) => {
                    for (row, support) in rows.iter_mut().zip(step_rows) {
                        row.push(support);
                    }
                }
                _ => supports = None,
            }
            logits.push(step_logits);
            for (i, draft) in drafts.iter().enumerate() {
                tokens[i].push(*draft);
            }
            if step + 1 == n_predict {
                break;
            }
            draft = self.next_draft(&pass, &mut chain, RowTokens::Host(drafts), &draft)?;
        }
        // the draws' own supports, on the host, so the verifier need not rank the draft logits again
        if let Some(rows) = supports
            && let Some(distributions) = sparse_host_distributions(&rows)?
        {
            let proposals = tokens
                .into_iter()
                .zip(distributions)
                .map(|(tokens, distribution)| SpeculativeProposal {
                    tree_parents: None,
                    tokens: crate::speculative::SpeculativeTokens::Host(tokens),
                    distribution: Some(distribution),
                })
                .collect();
            return Ok(Some(SpeculativeProposalBatch::new(proposals)));
        }
        // [n_predict, batch, vocab] -> per sequence [n_predict, vocab]
        let logits = Tensor::stack(&logits, 1)?;
        let proposals = tokens
            .into_iter()
            .enumerate()
            .map(|(row, tokens)| Ok(SpeculativeProposal::with_logits(tokens, logits.get(row)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(SpeculativeProposalBatch::new(proposals)))
    }

    /// The tensors ISQ leaves alone, under the stack's prefix.
    pub fn add_residual(&self, uvb_m: &UnVarBuilder) {
        let owned_head;
        let uvb_head = match &self.prefix {
            Some(prefix) => {
                owned_head = uvb_m.pp(prefix);
                &owned_head
            }
            None => uvb_m,
        };
        if let (Some(own), Some(name)) = (&self.embeddings, self.names.embeddings) {
            uvb_head.pp(name).add(own);
        }
        for (head, stage) in self.stages.iter().enumerate() {
            let owned_stage;
            let uvb_head = match self.names.place {
                MtpPlace::LayersAfterStack => {
                    owned_stage = uvb_head.pp("layers").pp(self.first_layer + head);
                    &owned_stage
                }
                MtpPlace::Numbered(layers) => {
                    owned_stage = uvb_head.pp(layers).pp(head);
                    &owned_stage
                }
                MtpPlace::Stack | MtpPlace::Root => uvb_head,
            };
            if let MtpInput::Projected {
                embedding_norm,
                hidden_norm,
                ..
            } = &stage.input
            {
                embedding_norm.add_residual(&uvb_head.pp(self.names.embedding_norm));
                hidden_norm.add_residual(&uvb_head.pp(self.names.hidden_norm));
            }
            if let (Some(norm), Some(name)) = (&stage.final_norm, self.names.final_norm) {
                norm.add_residual(&uvb_head.pp(name));
            }
            stage.block.add_residual(uvb_head);
        }
    }
}

/// Built-in MTP head erased over its block type for storage inside [`super::CausalLm`].
pub(super) trait BuiltinMtpHead: ChainHead {
    fn at_root(&self) -> bool;
    fn num_heads(&self) -> usize;
    fn reads_pre_norm(&self) -> bool;
    fn set_n_predict(&mut self, n_predict: usize);
    fn set_draft_lm_head(
        &mut self,
        lm_head: &Arc<dyn QuantMethod>,
        isq: Option<IsqType>,
    ) -> Result<()>;
    fn record(&self, full: &Tensor, selected: &Tensor);
    fn add_residual(&self, uvb_m: &UnVarBuilder);
    fn as_chain(&self) -> &dyn ChainHead;
}

impl<B: MtpBlock + 'static> BuiltinMtpHead for MtpHead<B> {
    fn at_root(&self) -> bool {
        MtpHead::at_root(self)
    }
    fn num_heads(&self) -> usize {
        MtpHead::num_heads(self)
    }
    fn reads_pre_norm(&self) -> bool {
        MtpHead::reads_pre_norm(self)
    }
    fn set_n_predict(&mut self, n_predict: usize) {
        MtpHead::set_n_predict(self, n_predict);
    }
    fn set_draft_lm_head(
        &mut self,
        lm_head: &Arc<dyn QuantMethod>,
        isq: Option<IsqType>,
    ) -> Result<()> {
        MtpHead::set_draft_lm_head(self, lm_head, isq)
    }
    fn record(&self, full: &Tensor, selected: &Tensor) {
        MtpHead::record(self, full, selected);
    }
    fn add_residual(&self, uvb_m: &UnVarBuilder) {
        MtpHead::add_residual(self, uvb_m);
    }
    fn as_chain(&self) -> &dyn ChainHead {
        self
    }
}

/// What a stack's drafting asks of its chained head, whatever the head's block.
pub(super) trait ChainHead: Send + Sync {
    fn n_predict(&self) -> usize;
    fn take_graph_state(&self) -> Option<Box<dyn SpeculativeGraphState>>;
    fn install(&self, state: &dyn SpeculativeGraphState) -> Result<()>;
    fn target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>>;
    fn prefill(
        &self,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
        ctx: SpeculativePrefillCtx<'_>,
    ) -> Result<()>;
    fn propose(
        &self,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
        lm_head: &dyn QuantMethod,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>>;
}

impl<B: MtpBlock> ChainHead for MtpHead<B> {
    fn n_predict(&self) -> usize {
        MtpHead::n_predict(self)
    }
    fn take_graph_state(&self) -> Option<Box<dyn SpeculativeGraphState>> {
        MtpHead::take_graph_state(self)
    }
    fn install(&self, state: &dyn SpeculativeGraphState) -> Result<()> {
        MtpHead::install(self, state)
    }
    fn target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        MtpHead::target_hiddens(self, rows)
    }
    fn prefill(
        &self,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
        ctx: SpeculativePrefillCtx<'_>,
    ) -> Result<()> {
        MtpHead::prefill(self, embed, ctx)
    }
    fn propose(
        &self,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
        lm_head: &dyn QuantMethod,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        MtpHead::propose(self, embed, lm_head, ctx)
    }
}

// each sequence's draft supports as sparse `[n_predict, width]` host rows; `None` where a sequence's widths differ
fn sparse_host_distributions(
    rows: &[Vec<crate::sampler::RankedProbs>],
) -> Result<Option<Vec<crate::speculative::SpeculativeProposalDistribution>>> {
    let mut out = Vec::with_capacity(rows.len());
    for steps in rows {
        let Some(width) = steps.first().map(|step| step.tokens.len()) else {
            return Ok(None);
        };
        if steps.iter().any(|step| step.tokens.len() != width) {
            return Ok(None);
        }
        let ids = steps
            .iter()
            .flat_map(|step| step.tokens.iter().copied())
            .collect();
        let probs = steps
            .iter()
            .flat_map(|step| step.sampling.iter().copied())
            .collect();
        let shape = (steps.len(), width);
        out.push(
            crate::speculative::SpeculativeProposalDistribution::SparseProbs(
                crate::speculative::SparseSpeculativeProbs::new(
                    Tensor::from_vec(ids, shape, &Device::Cpu)?,
                    Tensor::from_vec(probs, shape, &Device::Cpu)?,
                )?,
            ),
        );
    }
    Ok(Some(out))
}

/// Each row's argmax as a `[rows]` U32 tensor, left on the device.
#[cfg(feature = "cuda")]
fn greedy_device_drafts(logits: &Tensor) -> Result<Tensor> {
    let logits = logits
        .to_dtype(inference_tensor::DType::F32)?
        .contiguous()?;
    let top1 = crate::ops::cuda_top1_logits_f32_packed_batched(&logits)?;
    // packed rows are (value, id), the id exact in F32 below 2^24
    top1.packed
        .narrow(1, 1, 1)?
        .squeeze(1)?
        .to_dtype(inference_tensor::DType::U32)?
        .contiguous()
}
