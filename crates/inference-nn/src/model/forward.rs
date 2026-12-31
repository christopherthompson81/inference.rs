use std::{
    collections::{HashMap, hash_map::Entry},
    sync::Arc,
};

use inference_quant::QuantMethod;
use inference_tensor::{DType, Device, DeviceLocation, Tensor};
use rand_isaac::Isaac64Rng;

use crate::{
    attention::FlashParams,
    gdn::RecurrentBatchKind,
    kv_cache::KvCache,
    layers::masker::PastKvLenCache,
    model::BlockDenoisingProgressEmitter,
    paged_attention::{PagedAttentionInputMetadata, block_hash::MultimodalAttentionPolicy},
    sampler::Sampler,
    vision::token_experts::TokenExperts,
};

// rows of one sequence the head writes on the device at once when all of them do not fit (a 248K vocabulary: 64 MB of
// f32 logits)
const LM_HEAD_DEVICE_ROWS: usize = 64;
// the driver's name for a failed device allocation, as an error displays it
const DEVICE_OUT_OF_MEMORY: &str = "CUDA_ERROR_OUT_OF_MEMORY";

pub type DeviceTensorMap = HashMap<DeviceLocation, Tensor>;

pub fn metadata_rope_positions<'a>(
    metadata: &'a PagedAttentionInputMetadata,
    device: &Device,
) -> Option<&'a Tensor> {
    metadata
        .rope_positions
        .as_ref()
        .and_then(|positions| positions.get(&device.location()))
}

pub enum ForwardCache<'a> {
    Normal(&'a mut [KvCache]),
    Paged {
        kv_cache: &'a [(Tensor, Tensor)],
        metadata: &'a PagedAttentionInputMetadata,
    },
    None,
}

impl<'a> ForwardCache<'a> {
    pub fn from_paged(
        metadata: Option<(&'a [(Tensor, Tensor)], &'a PagedAttentionInputMetadata)>,
    ) -> Self {
        match metadata {
            Some((kv_cache, metadata)) => Self::Paged { kv_cache, metadata },
            None => Self::None,
        }
    }

    pub fn paged_metadata(&self) -> Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)> {
        match self {
            Self::Paged { kv_cache, metadata } => Some((kv_cache.to_vec(), metadata)),
            Self::Normal(_) | Self::None => None,
        }
    }

    pub fn paged_layer(
        &self,
        layer_idx: usize,
    ) -> Option<((Tensor, Tensor), &PagedAttentionInputMetadata)> {
        match self {
            Self::Paged { kv_cache, metadata } => Some((kv_cache[layer_idx].clone(), metadata)),
            Self::Normal(_) | Self::None => None,
        }
    }

    pub fn rope_positions(&self, device: &Device) -> Option<&Tensor> {
        match self {
            Self::Paged { metadata, .. } => metadata_rope_positions(metadata, device),
            Self::Normal(_) | Self::None => None,
        }
    }

    pub fn is_final_prompt_chunk(&self) -> bool {
        match self {
            Self::Paged { metadata, .. } => metadata.is_final_prompt_chunk,
            Self::Normal(_) | Self::None => true,
        }
    }

    pub fn is_first_prompt_chunk(&self) -> bool {
        match self {
            Self::Paged { metadata, .. } => metadata.is_first_prompt_chunk,
            Self::Normal(_) | Self::None => true,
        }
    }

    pub fn needs_logits(&self) -> bool {
        match self {
            Self::Paged { metadata, .. } => metadata.needs_logits,
            Self::Normal(_) | Self::None => true,
        }
    }

    fn row_scorer(&self) -> Option<&crate::logits_reference::RowScorerHandle> {
        match self {
            Self::Paged { metadata, .. } => metadata.row_scorer.as_ref(),
            Self::Normal(_) | Self::None => None,
        }
    }
}

pub enum ForwardPositions<'a> {
    Text { seqlen_offsets: &'a [usize] },
    Mrope { position_ids: &'a Tensor },
    None,
}

struct RopeTables {
    computed: (Tensor, Tensor),
    on_device: HashMap<DeviceLocation, (Tensor, Tensor)>,
    rows: HashMap<DeviceLocation, Tensor>,
}

pub enum ForwardMaskCache<'a> {
    Normal(&'a [KvCache]),
    Paged(&'a [usize]),
}

pub fn recurrent_batch_kind_for_input(
    is_prompt: bool,
    has_staged_speculative_batch: bool,
) -> RecurrentBatchKind {
    if is_prompt {
        RecurrentBatchKind::Prefill
    } else if has_staged_speculative_batch {
        RecurrentBatchKind::SpeculativeDecode
    } else {
        RecurrentBatchKind::Decode
    }
}

#[derive(Clone, Debug)]
pub struct RecurrentMetadata {
    batch_kind: RecurrentBatchKind,
    state_indices: Tensor,
    state_indices_host: Option<Vec<u32>>,
}

impl RecurrentMetadata {
    pub fn new(
        batch_kind: RecurrentBatchKind,
        state_indices: Tensor,
        state_indices_host: Option<Vec<u32>>,
    ) -> Self {
        Self {
            batch_kind,
            state_indices,
            state_indices_host,
        }
    }

    pub fn batch_kind(&self) -> RecurrentBatchKind {
        self.batch_kind
    }

    pub fn state_indices(&self) -> &Tensor {
        &self.state_indices
    }

    pub fn state_indices_host(&self) -> Option<&[u32]> {
        self.state_indices_host.as_deref()
    }
}

impl PastKvLenCache for ForwardMaskCache<'_> {
    fn get_past_kv_len(&self) -> inference_tensor::Result<usize> {
        match self {
            Self::Normal(cache) => Ok(cache
                .iter()
                .map(KvCache::current_seq_len)
                .max()
                .unwrap_or(0)),
            Self::Paged(offsets) => offsets.get_past_kv_len(),
        }
    }
}

/// Each batch row's tokens, led by up to `preceding` tokens from before the chunk, for a model that hashes recent
/// token history (Qwen3.8-Flash-Next's n-gram embedding).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TokenWindow {
    pub rows: Vec<TokenWindowRow>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenWindowRow {
    pub tokens: Vec<u32>,
    // how many of `tokens` precede the chunk; fewer than requested at the sequence's start
    pub preceding: usize,
}

impl TokenWindow {
    /// The window of the one-token decode step after this one's, whose rows decoded `tokens`: each row's tokens move up
    /// by its new token, keeping at most `preceding` before it.
    pub fn advanced(&self, tokens: &[u32], preceding: usize) -> Self {
        let rows = self
            .rows
            .iter()
            .zip(tokens)
            .map(|(row, &token)| {
                let mut tokens = row.tokens.clone();
                tokens.push(token);
                let drop = tokens.len().saturating_sub(preceding + 1);
                tokens.drain(..drop);
                TokenWindowRow {
                    preceding: tokens.len() - 1,
                    tokens,
                }
            })
            .collect();
        Self { rows }
    }

    /// The u32s of a row in [`Self::decode_rows`] for a step of `query_len` tokens: its count of real preceding
    /// tokens, then `preceding` slots holding them right-aligned, then the step's tokens.
    pub fn decode_width(preceding: usize, query_len: usize) -> usize {
        preceding + 1 + query_len
    }

    /// Every row in the fixed layout of [`Self::decode_width`], or `None` unless each row carries `query_len` tokens.
    pub fn decode_rows(&self, preceding: usize, query_len: usize) -> Option<Vec<u32>> {
        let width = Self::decode_width(preceding, query_len);
        let mut out = vec![0u32; self.rows.len() * width];
        for (row, slots) in self.rows.iter().zip(out.chunks_mut(width)) {
            if row.tokens.len() != row.preceding + query_len {
                return None;
            }
            let real = row.preceding.min(preceding);
            slots[0] = u32::try_from(real).ok()?;
            let kept = real + query_len;
            slots[width - kept..].copy_from_slice(&row.tokens[row.tokens.len() - kept..]);
        }
        Some(out)
    }

    /// The window [`Self::decode_rows`] laid out.
    pub fn from_decode_rows(rows: &[u32], preceding: usize, query_len: usize) -> Self {
        let width = Self::decode_width(preceding, query_len);
        Self {
            rows: rows
                .chunks(width)
                .map(|slots| {
                    let real = (slots[0] as usize).min(preceding);
                    TokenWindowRow {
                        tokens: slots[width - query_len - real..].to_vec(),
                        preceding: real,
                    }
                })
                .collect(),
        }
    }
}

/// What a model asks the text inputs processor for: this many tokens before every chunk.
#[derive(Clone, Copy, Debug)]
pub struct TokenWindowRequest {
    pub preceding: usize,
}

/// One batch row's sequence as the engine holds it, for a model that needs more of it than the step's tokens.
#[derive(Clone)]
pub struct SequenceRow {
    /// The whole sequence, prompt first
    pub tokens: Vec<u32>,
    pub prompt_len: usize,
    pub sampler: Arc<Sampler>,
    /// The request's own random stream, when it named a seed
    pub rng: Option<Arc<std::sync::Mutex<Isaac64Rng>>>,
    /// How many tokens the request may still generate, when it named a limit
    pub remaining: Option<usize>,
    /// Where a block-diffusion model reports its steps, when the request streams
    pub progress: Option<BlockDenoisingProgressEmitter>,
}

/// What a model asks the text inputs processor for to get a [`SequenceRow`] for each batch row.
#[derive(Clone, Copy, Debug)]
pub struct SequenceRowsRequest;

pub struct ModelForwardContext<'a> {
    cache: ForwardCache<'a>,
    positions: ForwardPositions<'a>,
    rope_positions: HashMap<(DeviceLocation, usize), Tensor>,
    rope_tables: Option<RopeTables>,
    position_planes: Option<Tensor>,
    token_experts: Option<TokenExperts>,
    context_lens: &'a [(usize, usize)],
    position_ids: &'a [usize],
    flash_params: &'a FlashParams,
    recurrent_metadata: Option<RecurrentMetadata>,
    recurrent_batch_kind: Option<RecurrentBatchKind>,
    requires_full_prefill_queries: bool,
    token_window: Option<&'a TokenWindow>,
    sequence_rows: &'a [SequenceRow],
    // a captured decode step's window, `[rows, TokenWindow::decode_width]` u32 on the device
    decode_token_window: Option<&'a Tensor>,
    // a scoring request's scorer where no paged metadata carries it
    row_scorer: Option<&'a crate::logits_reference::RowScorerHandle>,
}

impl<'a> ModelForwardContext<'a> {
    pub fn new(
        seqlen_offsets: &'a [usize],
        context_lens: &'a [(usize, usize)],
        position_ids: &'a [usize],
        metadata: Option<(&'a [(Tensor, Tensor)], &'a PagedAttentionInputMetadata)>,
        flash_params: &'a FlashParams,
    ) -> Self {
        Self {
            cache: ForwardCache::from_paged(metadata),
            positions: ForwardPositions::Text { seqlen_offsets },
            rope_positions: HashMap::new(),
            rope_tables: None,
            position_planes: None,
            token_experts: None,
            context_lens,
            position_ids,
            flash_params,
            recurrent_metadata: None,
            recurrent_batch_kind: None,
            requires_full_prefill_queries: false,
            token_window: None,
            sequence_rows: &[],
            decode_token_window: None,
            row_scorer: None,
        }
    }

    pub fn with_cache(
        cache: ForwardCache<'a>,
        seqlen_offsets: &'a [usize],
        context_lens: &'a [(usize, usize)],
        position_ids: &'a [usize],
        flash_params: &'a FlashParams,
    ) -> Self {
        Self {
            cache,
            positions: ForwardPositions::Text { seqlen_offsets },
            rope_positions: HashMap::new(),
            rope_tables: None,
            position_planes: None,
            token_experts: None,
            context_lens,
            position_ids,
            flash_params,
            recurrent_metadata: None,
            recurrent_batch_kind: None,
            requires_full_prefill_queries: false,
            token_window: None,
            sequence_rows: &[],
            decode_token_window: None,
            row_scorer: None,
        }
    }

    pub fn with_recurrent_batch_kind(mut self, recurrent_batch_kind: RecurrentBatchKind) -> Self {
        self.recurrent_batch_kind = Some(recurrent_batch_kind);
        self
    }

    /// The batch kind and, for a hybrid cache, its state indices for this forward.
    pub fn with_recurrent_cache(
        self,
        cache: &crate::kv_cache::EitherCache,
        batch_kind: RecurrentBatchKind,
    ) -> Self {
        self.with_recurrent_batch_kind(batch_kind)
            .with_recurrent_metadata(cache.recurrent_metadata(batch_kind))
    }

    pub fn with_recurrent_metadata(
        mut self,
        recurrent_metadata: Option<RecurrentMetadata>,
    ) -> Self {
        if let Some(metadata) = recurrent_metadata.as_ref() {
            self.recurrent_batch_kind = Some(metadata.batch_kind());
        }
        self.recurrent_metadata = recurrent_metadata;
        self
    }

    /// The (cos, sin) a model computed from its own positions, as M-RoPE does, for its layers to share.
    pub fn set_rope_tables(&mut self, cos: Tensor, sin: Tensor) {
        self.rope_tables = Some(RopeTables {
            computed: (cos, sin),
            on_device: HashMap::new(),
            rows: HashMap::new(),
        });
    }

    /// The tables [`Self::set_rope_tables`] stored, moved to `device` once.
    pub fn rope_tables(&mut self, device: &Device) -> inference_tensor::Result<&(Tensor, Tensor)> {
        let Some(tables) = self.rope_tables.as_mut() else {
            inference_tensor::bail!("this forward set no RoPE tables");
        };
        if let Entry::Vacant(entry) = tables.on_device.entry(device.location()) {
            let (cos, sin) = &tables.computed;
            entry.insert((cos.to_device(device)?, sin.to_device(device)?));
        }
        Ok(&tables.on_device[&device.location()])
    }

    pub fn has_rope_tables(&self) -> bool {
        self.rope_tables.is_some()
    }

    /// `0..rows` on `device`: a token's row of tables that have one for each of the step's tokens.
    pub fn rope_table_rows(
        &mut self,
        device: &Device,
        rows: usize,
    ) -> inference_tensor::Result<Tensor> {
        let Some(tables) = self.rope_tables.as_mut() else {
            inference_tensor::bail!("this forward set no RoPE tables");
        };
        Ok(match tables.rows.entry(device.location()) {
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => {
                let end = u32::try_from(rows).map_err(inference_tensor::Error::wrap)?;
                entry.insert(Tensor::arange(0u32, end, device)?).clone()
            }
        })
    }

    /// Stores multi-plane position ids (`[planes, batch, seq_len]`) for per-layer M-RoPE with distinct thetas.
    pub fn set_position_planes(&mut self, planes: Tensor) {
        self.position_planes = Some(planes);
    }

    pub fn position_planes(&self) -> Option<&Tensor> {
        self.position_planes.as_ref()
    }

    /// Which of the step's tokens each layer's vision weights take.
    pub fn set_token_experts(&mut self, experts: Option<TokenExperts>) {
        self.token_experts = experts;
    }

    pub fn token_experts(&self) -> Option<&TokenExperts> {
        self.token_experts.as_ref()
    }

    pub fn require_full_prefill_queries(&mut self) {
        self.requires_full_prefill_queries = true;
    }

    pub fn requires_full_prefill_queries(&self) -> bool {
        self.requires_full_prefill_queries
    }

    pub fn cache(&self) -> &ForwardCache<'a> {
        &self.cache
    }

    pub fn is_paged(&self) -> bool {
        matches!(self.cache, ForwardCache::Paged { .. })
    }

    pub fn seqlen_offsets(&self) -> &[usize] {
        match self.positions {
            ForwardPositions::Text { seqlen_offsets } => seqlen_offsets,
            ForwardPositions::Mrope { .. } | ForwardPositions::None => &[],
        }
    }

    pub fn context_lens(&self) -> &[(usize, usize)] {
        self.context_lens
    }

    pub fn position_ids(&self) -> &[usize] {
        self.position_ids
    }

    pub fn position_ids_vec(&self) -> Vec<usize> {
        self.position_ids.to_vec()
    }

    pub fn flash_params(&self) -> &FlashParams {
        self.flash_params
    }

    pub fn recurrent_metadata(&self) -> Option<&RecurrentMetadata> {
        self.recurrent_metadata.as_ref()
    }

    pub fn recurrent_batch_kind(&self) -> Option<RecurrentBatchKind> {
        self.recurrent_batch_kind
    }

    pub fn with_token_window(mut self, token_window: Option<&'a TokenWindow>) -> Self {
        self.token_window = token_window;
        self
    }

    pub fn token_window(&self) -> Option<&TokenWindow> {
        self.token_window
    }

    pub fn with_sequence_rows(mut self, rows: &'a [SequenceRow]) -> Self {
        self.sequence_rows = rows;
        self
    }

    /// Each batch row's sequence, for a model whose [`crate::model::NormalModel::reads_sequence_rows`] holds.
    pub fn sequence_rows(&self) -> &'a [SequenceRow] {
        self.sequence_rows
    }

    pub fn with_row_scorer(
        mut self,
        scorer: Option<&'a crate::logits_reference::RowScorerHandle>,
    ) -> Self {
        self.row_scorer = scorer;
        self
    }

    fn scorer(&self) -> Option<&crate::logits_reference::RowScorerHandle> {
        self.cache.row_scorer().or(self.row_scorer)
    }

    /// The groups a scoring request's prompt ends in ([`crate::logits_reference::RowScorer::prompt_groups`]).
    pub fn prompt_groups(&self) -> &[usize] {
        self.scorer().map_or(&[], |scorer| scorer.0.prompt_groups())
    }

    pub fn with_decode_token_window(mut self, window: Option<&'a Tensor>) -> Self {
        self.decode_token_window = window;
        self
    }

    /// A captured decode step's window in [`TokenWindow::decode_rows`]' layout, refreshed before each replay.
    pub fn decode_token_window(&self) -> Option<&Tensor> {
        self.decode_token_window
    }

    pub fn prompt_chunk_attention_policy(&self) -> MultimodalAttentionPolicy {
        self.paged_input_metadata()
            .map_or(MultimodalAttentionPolicy::Causal, |metadata| {
                metadata.prompt_chunk_attention_policy
            })
    }

    pub fn paged_metadata(&self) -> Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)> {
        self.cache.paged_metadata()
    }

    pub fn paged_input_metadata(&self) -> Option<&PagedAttentionInputMetadata> {
        match &self.cache {
            ForwardCache::Paged { metadata, .. } => Some(*metadata),
            ForwardCache::Normal(_) | ForwardCache::None => None,
        }
    }

    pub fn paged_layer(
        &self,
        layer_idx: usize,
    ) -> Option<((Tensor, Tensor), &PagedAttentionInputMetadata)> {
        self.cache.paged_layer(layer_idx)
    }

    pub fn text_positions(
        &mut self,
        device: &Device,
        seq_len: usize,
    ) -> inference_tensor::Result<Option<&Tensor>> {
        if self.flash_params.packed {
            let positions = self.cache.rope_positions(device).ok_or_else(|| {
                inference_tensor::Error::msg("packed prefill is missing RoPE positions")
            })?;
            return Ok(Some(positions));
        }
        if self.cache.rope_positions(device).is_some() {
            return Ok(self.cache.rope_positions(device));
        }
        let ForwardPositions::Text { seqlen_offsets } = self.positions else {
            return Ok(None);
        };
        let location = device.location();
        let key = (location, seq_len);
        if let Entry::Vacant(entry) = self.rope_positions.entry(key) {
            entry.insert(text_positions_tensor(seqlen_offsets, seq_len, device)?);
        }
        Ok(self.rope_positions.get(&key))
    }

    pub fn text_positions_from_offsets(
        &self,
        seqlen_offsets: &[usize],
        seq_len: usize,
        device: &Device,
    ) -> inference_tensor::Result<Tensor> {
        text_positions_tensor(seqlen_offsets, seq_len, device)
    }

    pub fn is_first_prompt_chunk(&self) -> bool {
        self.cache.is_first_prompt_chunk()
    }

    /// Whether these prompt tokens are their sequences' first, with no earlier chunk or kept prefix before them.
    pub fn starts_sequences(&self) -> bool {
        self.is_first_prompt_chunk() && self.seqlen_offsets().iter().all(|&offset| offset == 0)
    }

    pub fn is_final_prompt_chunk(&self) -> bool {
        self.cache.is_final_prompt_chunk()
    }

    pub fn needs_logits(&self) -> bool {
        self.cache.needs_logits()
    }

    /// [`Self::lm_head_scoring_with`] the model's final `softcap`, if any.
    pub fn lm_head_scoring(
        &self,
        head: &dyn QuantMethod,
        xs: &Tensor,
        softcap: Option<f32>,
    ) -> inference_tensor::Result<Tensor> {
        self.lm_head_scoring_with(head, xs, &|logits| match softcap {
            Some(cap) => inference_quant::softcap(&logits, cap),
            None => Ok(logits),
        })
    }

    /// As [`Self::lm_head`] then what the model does to its logits, `capped` (nothing else may follow the head): a
    /// scoring request's scorer takes the logits a slice at a time where they are computed, so the whole prompt's need
    /// not fit or cross to the host, and a one-column placeholder is returned.
    pub fn lm_head_scoring_with(
        &self,
        head: &dyn QuantMethod,
        xs: &Tensor,
        capped: &dyn Fn(Tensor) -> inference_tensor::Result<Tensor>,
    ) -> inference_tensor::Result<Tensor> {
        let Some(scorer) = self.scorer().filter(|_| self.needs_logits()) else {
            return capped(self.lm_head(head, xs)?);
        };
        if xs.rank() != 3 || xs.dim(0)? != 1 {
            return capped(self.lm_head(head, xs)?);
        }
        let rows = xs.dim(1)?;
        scorer.0.score_hidden(&xs.squeeze(0)?)?;
        let skipped = scorer
            .0
            .last_rows()
            .map_or(0, |last| rows.saturating_sub(last));
        #[cfg(feature = "cuda")]
        let exl3 = head.exl3_layer().is_some();
        #[cfg(not(feature = "cuda"))]
        let exl3 = false;
        let xs = if (head.get_qtensor().is_some() || exl3) && xs.dtype() != DType::F32 {
            &xs.to_dtype(DType::F32)?
        } else {
            xs
        };
        for first in (skipped..rows).step_by(LM_HEAD_DEVICE_ROWS) {
            let n = LM_HEAD_DEVICE_ROWS.min(rows - first);
            let logits = capped(head.forward(&xs.narrow(1, first, n)?.contiguous()?)?)?;
            scorer.0.score(&logits.squeeze(0)?)?;
        }
        Tensor::zeros((1, rows, 1), DType::F32, xs.device())
    }

    /// Runs `head` on the selected rows, or returns a rank-preserving placeholder when the pipeline
    /// discards this forward's logits.
    pub fn lm_head(&self, head: &dyn QuantMethod, xs: &Tensor) -> inference_tensor::Result<Tensor> {
        if self.needs_logits() {
            // GGUF and EXL3 heads sum in f32 whatever they read, so an f32 input keeps the logits from rounding to bf16
            #[cfg(feature = "cuda")]
            let exl3 = head.exl3_layer().is_some();
            #[cfg(not(feature = "cuda"))]
            let exl3 = false;
            let xs = if (head.get_qtensor().is_some() || exl3) && xs.dtype() != DType::F32 {
                &xs.to_dtype(DType::F32)?
            } else {
                xs
            };
            let rows = if xs.rank() == 3 { xs.dim(1)? } else { 1 };
            let whole = head.forward(xs);
            // every row of a prompt (scoring it) is a whole vocabulary a row, which a device holding the weights
            // close to its limit may not fit: those logits leave it a chunk at a time
            let out_of_memory =
                |err: &inference_tensor::Error| err.to_string().contains(DEVICE_OUT_OF_MEMORY);
            if let Err(err) = &whole
                && xs.device().is_cuda()
                && rows > LM_HEAD_DEVICE_ROWS
                && out_of_memory(err)
            {
                let chunks = (0..rows)
                    .step_by(LM_HEAD_DEVICE_ROWS)
                    .map(|first| {
                        let n = LM_HEAD_DEVICE_ROWS.min(rows - first);
                        head.forward(&xs.narrow(1, first, n)?.contiguous()?)?
                            .to_device(&Device::Cpu)
                    })
                    .collect::<inference_tensor::Result<Vec<_>>>()?;
                return Tensor::cat(&chunks, 1);
            }
            return whole;
        }
        let mut dims = xs.dims().to_vec();
        *dims
            .last_mut()
            .expect("selected hidden states have a feature axis") = 1;
        Tensor::zeros(dims, xs.dtype(), xs.device())
    }

    pub fn mask_cache<'b>(&'b self, normal_cache: &'b [KvCache]) -> ForwardMaskCache<'b> {
        match self.cache {
            ForwardCache::Paged { .. } => ForwardMaskCache::Paged(self.seqlen_offsets()),
            ForwardCache::Normal(_) | ForwardCache::None => ForwardMaskCache::Normal(normal_cache),
        }
    }

    pub fn logits(&self, logits: &Tensor) -> inference_tensor::Result<Tensor> {
        let devices = [logits.device().clone()];
        let selection = if self.flash_params.packed {
            let query_lens = self
                .paged_input_metadata()
                .and_then(|metadata| metadata.query_lens.as_deref())
                .ok_or_else(|| {
                    inference_tensor::Error::msg("packed prefill requires logical query lengths")
                })?;
            LogitsSelection::from_packed_context_lens(
                logits,
                self.context_lens,
                query_lens,
                &devices,
            )?
        } else {
            LogitsSelection::from_context_lens(logits, self.context_lens, &devices)?
        };
        selection.select(logits)
    }
}

pub fn text_positions_tensor(
    seqlen_offsets: &[usize],
    seq_len: usize,
    device: &Device,
) -> inference_tensor::Result<Tensor> {
    let mut positions = Vec::with_capacity(seqlen_offsets.len() * seq_len);
    for offset in seqlen_offsets {
        for seq_idx in 0..seq_len {
            positions.push(u32::try_from(offset + seq_idx).map_err(inference_tensor::Error::wrap)?);
        }
    }
    Tensor::from_vec(positions, (seqlen_offsets.len() * seq_len,), device)
}

pub fn decode_positions_tensor(
    position_ids: &[usize],
    seq_len: usize,
    device: &Device,
) -> inference_tensor::Result<Tensor> {
    let mut positions = Vec::with_capacity(position_ids.len() * seq_len);
    for end in position_ids {
        let start = end.checked_sub(seq_len).ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "decode position end {end} is smaller than query length {seq_len}"
            ))
        })?;
        for position in start..*end {
            positions.push(u32::try_from(position).map_err(inference_tensor::Error::wrap)?);
        }
    }
    Tensor::from_vec(positions, (position_ids.len() * seq_len,), device)
}

#[derive(Clone, Debug)]
pub enum LogitsSelection {
    Decode {
        start: usize,
        len: usize,
    },
    Indices {
        indices: DeviceTensorMap,
        batch: usize,
        len: usize,
    },
    PackedIndices {
        indices: DeviceTensorMap,
        batch: usize,
        len: usize,
    },
    All,
}

impl LogitsSelection {
    pub fn from_context_lens(
        source: &Tensor,
        context_lens: &[(usize, usize)],
        devices: &[Device],
    ) -> inference_tensor::Result<Self> {
        let dims = source.dims();
        if dims.len() < 2 {
            inference_tensor::bail!("logits selection source must have rank >= 2");
        }
        let batch = dims[0];
        let seq_len = dims[1];
        if context_lens.len() != batch {
            inference_tensor::bail!(
                "logits selection batch mismatch: {} spans for batch {batch}",
                context_lens.len()
            );
        }
        let Some((first_start, first_len)) = context_lens.first().copied() else {
            inference_tensor::bail!("logits selection requires at least one span");
        };
        for (start, len) in context_lens.iter().copied() {
            let end = start
                .checked_add(len)
                .ok_or_else(|| inference_tensor::Error::msg("logits selection span overflow"))?;
            if end > seq_len {
                inference_tensor::bail!(
                    "logits selection span ({start}, {len}) exceeds sequence length {seq_len}"
                );
            }
        }
        if context_lens.iter().all(|span| *span == (0, seq_len)) {
            return Ok(Self::All);
        }
        if context_lens
            .iter()
            .all(|span| *span == (first_start, first_len))
        {
            return Ok(Self::Decode {
                start: first_start,
                len: first_len,
            });
        }

        if context_lens.iter().any(|(_, len)| *len != first_len) {
            inference_tensor::bail!("ragged logits selection spans are not supported");
        }

        let mut flat_indices = Vec::with_capacity(batch * first_len);
        for (batch_idx, (start, len)) in context_lens.iter().copied().enumerate() {
            let end = start + len;
            for pos in start..end {
                let idx = batch_idx
                    .checked_mul(seq_len)
                    .and_then(|idx| idx.checked_add(pos))
                    .ok_or_else(|| {
                        inference_tensor::Error::msg("logits selection index overflow")
                    })?;
                flat_indices.push(u32::try_from(idx).map_err(inference_tensor::Error::wrap)?);
            }
        }

        let cpu_indices = Tensor::from_vec(flat_indices, (batch * first_len,), &Device::Cpu)?;
        let mut indices = HashMap::new();
        for device in devices {
            indices.insert(device.location(), cpu_indices.to_device(device)?);
        }
        Ok(Self::Indices {
            indices,
            batch,
            len: first_len,
        })
    }

    pub fn from_packed_context_lens(
        source: &Tensor,
        context_lens: &[(usize, usize)],
        query_lens: &[usize],
        devices: &[Device],
    ) -> inference_tensor::Result<Self> {
        let (physical_batch, physical_seq_len, _) = source.dims3()?;
        if context_lens.len() != query_lens.len() {
            inference_tensor::bail!(
                "packed logits selection length mismatch: {} spans for {} queries",
                context_lens.len(),
                query_lens.len()
            );
        }
        let total_tokens = query_lens.iter().sum::<usize>();
        if physical_batch * physical_seq_len != total_tokens {
            inference_tensor::bail!(
                "packed logits selection token mismatch: source has {} rows, queries have {total_tokens}",
                physical_batch * physical_seq_len
            );
        }
        let Some((_, output_len)) = context_lens.first().copied() else {
            inference_tensor::bail!("packed logits selection requires at least one span");
        };
        if context_lens.iter().any(|(_, len)| *len != output_len) {
            inference_tensor::bail!("ragged packed logits selection spans are not supported");
        }

        let mut indices = Vec::with_capacity(context_lens.len() * output_len);
        let mut base = 0usize;
        for ((start, len), query_len) in context_lens.iter().copied().zip(query_lens) {
            let end = start.checked_add(len).ok_or_else(|| {
                inference_tensor::Error::msg("packed logits selection span overflow")
            })?;
            if end > *query_len {
                inference_tensor::bail!(
                    "packed logits selection span ({start}, {len}) exceeds query length {query_len}"
                );
            }
            for position in start..end {
                indices
                    .push(u32::try_from(base + position).map_err(inference_tensor::Error::wrap)?);
            }
            base += query_len;
        }

        let batch = query_lens.len();
        let cpu_indices = Tensor::from_vec(indices, (batch * output_len,), &Device::Cpu)?;
        let mut device_indices = HashMap::new();
        for device in devices {
            device_indices.insert(device.location(), cpu_indices.to_device(device)?);
        }
        Ok(Self::PackedIndices {
            indices: device_indices,
            batch,
            len: output_len,
        })
    }

    pub fn select(&self, logits: &Tensor) -> inference_tensor::Result<Tensor> {
        match self {
            Self::All => Ok(logits.clone()),
            Self::Decode { start, len } => {
                let seq_len = logits.dim(1)?;
                if *start == 0 && *len == seq_len {
                    Ok(logits.clone())
                } else {
                    // past one row the cut is strided, and a quantized head's matmul takes contiguous rows only
                    logits.narrow(1, *start, *len)?.contiguous()
                }
            }
            Self::Indices {
                indices,
                batch,
                len,
            } => {
                let (logits_batch, seq_len, hidden) = logits.dims3()?;
                if logits_batch != *batch {
                    inference_tensor::bail!(
                        "logits selection batch mismatch: logits batch {logits_batch}, selection batch {batch}"
                    );
                }
                let indices = indices.get(&logits.device().location()).ok_or_else(|| {
                    inference_tensor::Error::msg("missing logits selection indices")
                })?;
                let flat = logits.reshape((logits_batch * seq_len, hidden))?;
                flat.index_select(indices, 0)?
                    .reshape((*batch, *len, hidden))
            }
            Self::PackedIndices {
                indices,
                batch,
                len,
            } => {
                let (physical_batch, physical_seq_len, hidden) = logits.dims3()?;
                let indices = indices.get(&logits.device().location()).ok_or_else(|| {
                    inference_tensor::Error::msg("missing logits selection indices")
                })?;
                logits
                    .reshape((physical_batch * physical_seq_len, hidden))?
                    .index_select(indices, 0)?
                    .reshape((*batch, *len, hidden))
            }
        }
    }
}

pub fn extract_logits(
    logits: &Tensor,
    context_lens: Vec<(usize, usize)>,
) -> inference_tensor::Result<Tensor> {
    LogitsSelection::from_context_lens(logits, &context_lens, &[logits.device().clone()])?
        .select(logits)
}

#[cfg(test)]
mod tests {
    use inference_tensor::{Device, Result, Tensor};

    use super::*;

    #[test]
    fn a_decode_window_keeps_each_rows_real_tokens() {
        let row = |tokens: &[u32], preceding| TokenWindowRow {
            tokens: tokens.to_vec(),
            preceding,
        };
        // a full row, one at the sequence's start, and one that brought more history than asked
        let window = TokenWindow {
            rows: vec![row(&[7, 8, 9], 2), row(&[5], 0), row(&[1, 2, 3, 4], 3)],
        };
        let rows = window.decode_rows(2, 1).unwrap();
        assert_eq!(rows, vec![2, 7, 8, 9, 0, 0, 0, 5, 2, 2, 3, 4]);
        let back = TokenWindow::from_decode_rows(&rows, 2, 1);
        let tokens = back
            .rows
            .iter()
            .map(|r| (r.tokens.clone(), r.preceding))
            .collect::<Vec<_>>();
        assert_eq!(
            tokens,
            vec![(vec![7, 8, 9], 2), (vec![5], 0), (vec![2, 3, 4], 2)]
        );
        // a prompt chunk has no decode layout
        assert!(
            TokenWindow {
                rows: vec![row(&[1, 2], 0)]
            }
            .decode_rows(2, 1)
            .is_none()
        );
    }

    #[test]
    fn a_verify_window_keeps_every_query_token() {
        let row = |tokens: &[u32], preceding| TokenWindowRow {
            tokens: tokens.to_vec(),
            preceding,
        };
        let window = TokenWindow {
            rows: vec![row(&[6, 7, 8, 9, 10], 2), row(&[4, 5, 6], 0)],
        };
        let rows = window.decode_rows(2, 3).unwrap();
        assert_eq!(rows, vec![2, 6, 7, 8, 9, 10, 0, 0, 0, 4, 5, 6]);
        let back = TokenWindow::from_decode_rows(&rows, 2, 3);
        let tokens = back
            .rows
            .iter()
            .map(|r| (r.tokens.clone(), r.preceding))
            .collect::<Vec<_>>();
        assert_eq!(tokens, vec![(vec![6, 7, 8, 9, 10], 2), (vec![4, 5, 6], 0)]);
        // a row with one token too few for the step
        assert!(window.decode_rows(2, 4).is_none());
    }

    // equal-length prompt rows (a request's `n` choices) cut to their last token come out contiguous, as a quantized
    // head's matmul needs
    #[test]
    fn equal_rows_cut_to_their_last_token_are_contiguous() -> Result<()> {
        let hidden = Tensor::arange(0f32, 24.0, &Device::Cpu)?.reshape((3, 4, 2))?;
        let selected = extract_logits(&hidden, vec![(3, 1); 3])?;
        assert!(selected.is_contiguous());
        assert_eq!(
            selected.flatten_all()?.to_vec1::<f32>()?,
            vec![6.0, 7.0, 14.0, 15.0, 22.0, 23.0]
        );
        Ok(())
    }

    #[test]
    fn ordinary_batch_expands_each_sequence_offset() -> Result<()> {
        let offsets = [4, 12];
        let context_lens = [(0, 1), (0, 1)];
        let position_ids = [3, 3];
        let flash_params = FlashParams::empty(true);
        let mut ctx =
            ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash_params);

        assert_eq!(
            ctx.text_positions(&Device::Cpu, 3)?
                .unwrap()
                .to_vec1::<u32>()?,
            vec![4, 5, 6, 12, 13, 14]
        );
        Ok(())
    }

    #[test]
    fn packed_batch_uses_ragged_token_positions() -> Result<()> {
        let offsets = [4, 12];
        let context_lens = [(2, 1), (1, 1)];
        let position_ids = [3, 2];
        let packed_positions = Tensor::new(&[4u32, 5, 6, 12, 13], &Device::Cpu)?;
        let mut metadata = PagedAttentionInputMetadata::dummy(&Device::Cpu)?;
        metadata.rope_positions = Some(HashMap::from([(Device::Cpu.location(), packed_positions)]));
        let mut flash_params = FlashParams::empty(true);
        flash_params.packed = true;
        let kv_cache = Vec::new();
        let mut ctx = ModelForwardContext::new(
            &offsets,
            &context_lens,
            &position_ids,
            Some((kv_cache.as_slice(), &metadata)),
            &flash_params,
        );

        assert_eq!(
            ctx.text_positions(&Device::Cpu, 5)?
                .unwrap()
                .to_vec1::<u32>()?,
            vec![4, 5, 6, 12, 13]
        );
        Ok(())
    }
}
