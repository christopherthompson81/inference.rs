//! Qwen3.8-Flash-Next's PLE: hashed bigram and trigram embeddings gated into every hyper-connection stream, plus a
//! dilated depthwise conv whose last positions are each sequence's recurrent state (`Qwen4ExpTextPLELayer`).

use std::sync::Arc;

use inference_quant::{
    MappedBlocks, QuantMethod, STORED_BLOCKS, ShardedVarBuilder, StoredBlocks, exl3::ring,
};
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::config::{PleConfig, PleHash, TextConfig};
use super::hyper::GroupedRmsNorm;
use crate::kv_cache::RecurrentStatePool;
use crate::layers::contains_tensor_or_weight_source;
use crate::model::TokenWindow;
use crate::utils::unvarbuilder::UnVarBuilder;

const MASK64: u128 = (1 << 64) - 1;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
// the n-gram table's place under the layer
const TABLE_PATH: [&str; 2] = ["ple_embedding", "ngram_embedding"];
// a ModelOpt FP8 table's one scale, beside its shards
const TABLE_SCALE: &str = "weight_scale";
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
// each PLE layer offsets its seed by this prime
const LAYER_SEED_PRIME: u64 = 10_007;
// the reference keeps the gate's square root away from zero
const GATE_FLOOR: f64 = 1e-6;
// query rows (batch rows times their tokens) one host gather serves: every graph batch bucket
#[cfg(feature = "cuda")]
const PLE_HOST_ROWS: usize = inference_nn::cuda::graph_capture::CUDA_GRAPH_MAX_BATCH_BUCKET;
// the longest step a host gather serves: a speculative verify window
#[cfg(feature = "cuda")]
const PLE_HOST_TOKENS: usize = 8;

fn splitmix64(value: u64) -> u64 {
    let value = value.wrapping_add(SPLITMIX_GAMMA);
    let value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    let value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

impl PleHash {
    /// The reference's constants for the PLE at `ple_index` (its position in `ple_layer_ids`).
    pub fn derive(cfg: &TextConfig, ple: &PleConfig, ple_index: u64) -> Self {
        let fields = &cfg.flash_next;
        let multiplier_max = (i64::MAX as u64) / (cfg.vocab_size as u64).max(1);
        let half_bound = (multiplier_max / 2).max(1);
        let base_seed = fields.seed.wrapping_add(LAYER_SEED_PRIME * ple_index);
        let layer_multipliers = (0..ple.ngram_size as u64)
            .map(|index| {
                let value = (u128::from(base_seed)
                    + u128::from(SPLITMIX_GAMMA) * u128::from(index + 1))
                    & MASK64;
                #[allow(clippy::cast_possible_truncation)]
                let value = value as u64;
                2 * (splitmix64(value) % half_bound) + 1
            })
            .collect();
        let heads = ple.ngram_heads() as u64;
        let (mut head_offsets, mut head_vocab_sizes) = (Vec::new(), Vec::new());
        let (mut total, mut prime) = (0, fields.ngram_vocab_size_base - 1);
        // head h's table size is the (global h + 1)-th prime from the base on; heads run in order, so step on
        for _ in 0..ple_index * heads {
            prime += 1;
            while !is_prime(prime) {
                prime += 1;
            }
        }
        for _ in 0..heads {
            prime += 1;
            while !is_prime(prime) {
                prime += 1;
            }
            head_offsets.push(total);
            head_vocab_sizes.push(prime);
            total += prime;
        }
        Self {
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        }
    }

    /// The table rows `total` rounds up to.
    pub fn padded_rows(&self, divisor: usize) -> usize {
        let total = self.head_vocab_sizes.iter().sum::<u64>() as usize;
        total.div_ceil(divisor) * divisor
    }
}

/// Every chunk position's `ngram_heads` table rows, `[rows of the batch * chunk len, heads]`; a padded position takes
/// row 0, which the forward masks.
fn ngram_rows(
    window: &TokenWindow,
    hash: &PleHash,
    ple: &PleConfig,
    chunk_len: usize,
) -> Result<(Vec<u32>, Vec<usize>)> {
    let heads = ple.ngram_heads();
    let context = ple.ngram_size - 1;
    let mut ids = Vec::with_capacity(window.rows.len() * chunk_len * heads);
    let mut real_lens = Vec::with_capacity(window.rows.len());
    for row in &window.rows {
        // the history the reference sees: EOS before the sequence's start
        let missing = context.saturating_sub(row.preceding);
        let skipped = row.preceding.saturating_sub(context);
        let mut history = vec![ple.eos_token_id; missing];
        history.extend_from_slice(&row.tokens[skipped..]);
        let real_len = row.tokens.len() - row.preceding;
        if real_len > chunk_len {
            inference_tensor::bail!(
                "a PLE row has {real_len} tokens for a {chunk_len}-token chunk"
            );
        }
        real_lens.push(real_len);
        for position in 0..chunk_len {
            if position >= real_len {
                ids.extend(std::iter::repeat_n(0, heads));
                continue;
            }
            let t = context + position;
            // shift k reads t - k unless an EOS sits strictly between, which resets the n-gram to EOS
            let shifted = |k: usize| {
                if (t - k + 1..t).any(|p| history[p] == ple.eos_token_id) {
                    ple.eos_token_id
                } else {
                    history[t - k]
                }
            };
            for ngram in 2..=ple.ngram_size {
                let mut mixed = u64::from(shifted(0)) * hash.layer_multipliers[0];
                for (k, multiplier) in hash
                    .layer_multipliers
                    .iter()
                    .enumerate()
                    .take(ngram)
                    .skip(1)
                {
                    mixed ^= u64::from(shifted(k)) * multiplier;
                }
                let first_head = (ngram - 2) * ple.heads_per_ngram;
                for head in first_head..first_head + ple.heads_per_ngram {
                    let row = mixed % hash.head_vocab_sizes[head] + hash.head_offsets[head];
                    ids.push(u32::try_from(row).map_err(inference_tensor::Error::wrap)?);
                }
            }
        }
    }
    Ok((ids, real_lens))
}

// a chunk's tokens past which its gather starts ahead on a thread (a short step's gather is quick inline)
const PLE_PROMPT_AHEAD_TOKENS: usize = 64;

/// A prompt chunk's table rows gathered on a thread of their own: the window and chunk length they are for.
struct PromptGather {
    window: TokenWindow,
    len: usize,
    rows: std::thread::JoinHandle<Result<(Tensor, Vec<usize>)>>,
}

/// What hashing a window into table rows and gathering them needs, shared with the host gather.
pub(super) struct NgramLookup {
    cfg: PleConfig,
    hash: PleHash,
    table: NgramTable,
}

impl NgramLookup {
    // `[rows * chunk_len * heads, head_dim]` f32 on the host, with each row's real length
    fn rows(&self, window: &TokenWindow, chunk_len: usize) -> Result<(Tensor, Vec<usize>)> {
        let (ids, real_lens) = ngram_rows(window, &self.hash, &self.cfg, chunk_len)?;
        Ok((self.table.gather(&ids, DType::F32)?, real_lens))
    }
}

/// The n-gram table, one tensor (GGUF) or the checkpoint's row shards, kept on the host.
enum NgramTable {
    // (first row, rows, the shard), one for a whole table
    Shards(Vec<(usize, usize, Arc<dyn QuantMethod>)>),
    // a GGUF's table read in place from its mapping: tens of GB of which each token reads a few rows
    Mapped(MappedBlocks),
    // the blocks of a GGUF's table in a UQFF written from it
    Stored(StoredBlocks),
    // an EXL3 checkpoint's table, kept as exllamav3's trellis rings and decoded a row at a time
    Rings(ring::NgramRings),
    // a ModelOpt checkpoint's table: E4M3 row shards under one scale for the whole table
    Fp8(Fp8Shards),
}

struct Fp8Shards {
    // (first row, rows, the shard's E4M3 rows)
    shards: Vec<(usize, usize, Tensor)>,
    scale: f32,
}

fn shard_name(part: usize) -> String {
    format!("shard_{part}.weight")
}

impl NgramTable {
    fn load(cfg: &TextConfig, rows: usize, head_dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let table = |vb: ShardedVarBuilder, rows: usize| {
            inference_quant::ReplicatedLayer::new(
                head_dim,
                rows,
                &cfg.quantization_config,
                false,
                vb,
            )
        };
        if let Some(blocks) = vb
            .weight_source()
            .and_then(|source| source.mapped_blocks(&vb.prefix()))
            // a converter may pad the table further than the hash reads (ggml-org's: 160,003,584 rows of 160,003,200)
            .filter(|blocks| {
                blocks.dims.len() == 2 && blocks.dims[0] >= rows && blocks.dims[1] == head_dim
            })
        {
            return Ok(Self::Mapped(blocks));
        }
        // a UQFF holds a plain table among its layers
        let stored = |name: &str| contains_tensor_or_weight_source(&vb, name);
        // a recording checkpoint holds every name it is asked about, so the plain names rule the others out
        let plain = stored("weight") || stored(&shard_name(0));
        // an EXL3 conversion's rings, from it or a UQFF of it, whose config names no EXL3
        if !plain && vb.contains_tensor(&ring::ring_shard_name(0)) {
            return Ok(Self::Rings(Self::load_rings(rows, head_dim, &vb)?));
        }
        if !plain && vb.contains_tensor(STORED_BLOCKS) {
            let blocks = StoredBlocks::load(&vb)?;
            let [stored_rows, cols] = blocks.dims();
            if stored_rows < rows || cols != head_dim {
                inference_tensor::bail!(
                    "a stored n-gram table of {stored_rows} x {cols}, the hash needs {rows} x {head_dim}"
                );
            }
            return Ok(Self::Stored(blocks));
        }
        if stored("weight") {
            return Ok(Self::Shards(vec![(0, rows, table(vb, rows)?)]));
        }
        let parts = (0..).take_while(|part| stored(&shard_name(*part))).count();
        if parts == 0 {
            inference_tensor::bail!("PLE has neither an n-gram table nor its shards");
        }
        if vb.contains_tensor(TABLE_SCALE) && !vb.contains_tensor(&format!("shard_0.{TABLE_SCALE}"))
        {
            return Ok(Self::Fp8(Self::load_fp8(parts, head_dim, &vb)?));
        }
        // the reference splits the table into equal row chunks, the last one shorter
        let chunk = rows.div_ceil(parts);
        let mut shards = Vec::with_capacity(parts);
        for part in 0..parts {
            let vb = vb.pp(format!("shard_{part}"));
            let shard_rows = vb
                .tensor_shape("weight")
                .map_or(chunk.min(rows - part * chunk), |shape| shape[0]);
            let first = shards.last().map_or(0, |(first, rows, _)| first + rows);
            shards.push((first, shard_rows, table(vb, shard_rows)?));
        }
        Ok(Self::Shards(shards))
    }

    fn load_fp8(parts: usize, head_dim: usize, vb: &ShardedVarBuilder) -> Result<Fp8Shards> {
        let scale = vb
            .get_unchecked_dtype(TABLE_SCALE, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let [scale] = scale[..] else {
            inference_tensor::bail!(
                "an FP8 n-gram table takes one scale, this one {}",
                scale.len()
            );
        };
        let mut shards = Vec::with_capacity(parts);
        for part in 0..parts {
            let shard = vb.get_unchecked_dtype(&shard_name(part), DType::F8E4M3)?;
            let (shard_rows, cols) = shard.dims2()?;
            if cols != head_dim {
                inference_tensor::bail!(
                    "FP8 n-gram shard {part} rows are {cols} wide, the table's {head_dim}"
                );
            }
            let first = shards.last().map_or(0, |(first, rows, _)| first + rows);
            shards.push((first, shard_rows, shard));
        }
        Ok(Fp8Shards { shards, scale })
    }

    // exllamav3's quantized table (`shard_N.trellis` rings, a bias per hash head)
    fn load_rings(
        rows: usize,
        head_dim: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<ring::NgramRings> {
        if head_dim != ring::NGRAM_ROW {
            inference_tensor::bail!("EXL3 n-gram rings are 160 wide, this table's rows {head_dim}");
        }
        let mut shards = Vec::new();
        for part in 0.. {
            let name = ring::ring_shard_name(part);
            if !vb.contains_tensor(&name) {
                break;
            }
            shards.push(vb.get_unchecked_dtype(&name, DType::I16)?);
        }
        let head_bias = vb
            .get_unchecked_dtype(ring::HEAD_BIAS, DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let head_offsets = vb
            .get_unchecked_dtype(ring::HEAD_OFFSETS, DType::I64)?
            .to_vec1::<i64>()?;
        let table = ring::NgramRings::new(shards, head_bias, head_offsets)?;
        if table.rows() < rows {
            inference_tensor::bail!(
                "EXL3 n-gram rings hold {} rows, the hash needs {rows}",
                table.rows()
            );
        }
        Ok(table)
    }

    /// The rows `ids`, `[ids, head_dim]` at `dtype`, gathered on the host shard by shard.
    fn gather(&self, ids: &[u32], dtype: inference_tensor::DType) -> Result<Tensor> {
        let rows = |values: Vec<f32>| {
            let cols = values.len() / ids.len().max(1);
            Tensor::from_vec(values, (ids.len(), cols), &Device::Cpu)?.to_dtype(dtype)
        };
        match self {
            Self::Rings(rings) => {
                let mut values = vec![0f32; ids.len() * ring::NGRAM_ROW];
                rings.gather(ids, &mut values)?;
                rows(values)
            }
            Self::Mapped(blocks) => rows(blocks.gather_rows(ids)?),
            Self::Stored(blocks) => rows(blocks.gather_rows(ids)?),
            Self::Fp8(fp8) => {
                let ranges = fp8.shards.iter().map(|(first, rows, _)| (*first, *rows));
                gather_sharded(ids, ranges, |shard, local| {
                    fp8.shards[shard]
                        .2
                        .index_select(local, 0)?
                        .to_dtype(DType::F32)?
                        .affine(f64::from(fp8.scale), 0.)?
                        .to_dtype(dtype)
                })
            }
            Self::Shards(shards) => {
                if let [(_, _, table)] = shards.as_slice() {
                    let ids = Tensor::from_vec(ids.to_vec(), (ids.len(),), &Device::Cpu)?;
                    return table.embedding_forward(&ids, dtype);
                }
                let ranges = shards.iter().map(|(first, rows, _)| (*first, *rows));
                gather_sharded(ids, ranges, |shard, local| {
                    shards[shard].2.embedding_forward(local, dtype)
                })
            }
        }
    }

    /// What a UQFF keeps of the table beside its layers, plain shards being such; `load` reads it back.
    fn residual_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        match self {
            Self::Shards(_) => Ok(Vec::new()),
            Self::Rings(rings) => rings.tensors(),
            Self::Mapped(blocks) => blocks.stored()?.tensors(),
            Self::Stored(blocks) => blocks.tensors(),
            Self::Fp8(fp8) => {
                let shards = fp8.shards.iter().enumerate();
                let scale = Tensor::new(&[fp8.scale], &Device::Cpu)?;
                Ok(shards
                    .map(|(part, (_, _, shard))| (shard_name(part), shard.clone()))
                    .chain([(TABLE_SCALE.to_string(), scale)])
                    .collect())
            }
        }
    }
}

/// Rows `ids` of a table split into row shards (`(first row, rows)` each), gathered shard by shard by `gather`.
fn gather_sharded(
    ids: &[u32],
    ranges: impl Iterator<Item = (usize, usize)>,
    gather: impl Fn(usize, &Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let mut parts = Vec::new();
    let mut order = vec![0u32; ids.len()];
    let mut next = 0u32;
    for (shard, (first, rows)) in ranges.enumerate() {
        let (positions, local): (Vec<usize>, Vec<u32>) = ids
            .iter()
            .enumerate()
            .filter(|(_, id)| (first..first + rows).contains(&(**id as usize)))
            .map(|(position, id)| (position, *id - first as u32))
            .unzip();
        if local.is_empty() {
            continue;
        }
        for position in positions {
            order[position] = next;
            next += 1;
        }
        let local = Tensor::from_vec(local.clone(), (local.len(),), &Device::Cpu)?;
        parts.push(gather(shard, &local)?);
    }
    if next as usize != ids.len() {
        inference_tensor::bail!("an n-gram id falls outside every PLE table shard");
    }
    let order = Tensor::from_vec(order, (ids.len(),), &Device::Cpu)?;
    Tensor::cat(&parts, 0)?.index_select(&order, 0)
}

/// Where a forward's token window is: the host's, or a decode step's in `TokenWindow::decode_rows`' layout on the
/// device (a captured step's, refreshed before each replay).
#[derive(Clone)]
pub(super) enum PleTokens<'a> {
    Host(&'a TokenWindow),
    Device(&'a Tensor),
    /// A one-token decode step's rows (`PleLayer::decode_rows`), already on the device.
    Staged(Tensor),
}

pub(super) struct PleLayer {
    cfg: PleConfig,
    // the n-gram table stays on the host; each forward gathers its rows there
    lookup: Arc<NgramLookup>,
    #[cfg(feature = "cuda")]
    host_gather: std::sync::OnceLock<host_gather::HostGather>,
    // a prompt chunk's gather started on a thread when its forward began, for this layer's forward to join
    prompt_ahead: std::sync::Mutex<Option<PromptGather>>,
    key_proj: Arc<dyn QuantMethod>,
    value_proj: Arc<dyn QuantMethod>,
    norm_key: GroupedRmsNorm,
    norm_query: GroupedRmsNorm,
    norm_conv: GroupedRmsNorm,
    // `[streams * hidden, kernel]`
    conv: Tensor,
    streams: usize,
    hidden: usize,
}

impl PleLayer {
    /// `vb_quant` and `vb_plain` are the layer's `ple` prefix on its device; `vb_table` the table's, on the host.
    pub(super) fn load(
        cfg: &TextConfig,
        ple: PleConfig,
        hash: PleHash,
        streams: usize,
        vb_quant: ShardedVarBuilder,
        vb_plain: ShardedVarBuilder,
        vb_table: ShardedVarBuilder,
    ) -> Result<Self> {
        let width = streams * cfg.hidden_size;
        let rows = hash.padded_rows(cfg.flash_next.make_ngram_vocab_size_divisible_by);
        let linear = |vb: ShardedVarBuilder, inputs: usize, outputs: usize| {
            inference_quant::ReplicatedLayer::new(
                inputs,
                outputs,
                &cfg.quantization_config,
                false,
                vb,
            )
        };
        let conv = vb_plain
            .pp("conv1d")
            .get((width, 1, ple.conv_kernel), "weight")?;
        let table = NgramTable::load(
            cfg,
            rows,
            ple.head_dim(),
            vb_table.pp(TABLE_PATH[0]).pp(TABLE_PATH[1]),
        )?;
        if let NgramTable::Rings(rings) = &table
            && !rings
                .head_offsets()
                .iter()
                .map(|&o| o as u64)
                .eq(hash.head_offsets.iter().copied())
        {
            inference_tensor::bail!(
                "the EXL3 n-gram table's heads start at {:?}, the hash's at {:?}",
                rings.head_offsets(),
                hash.head_offsets
            );
        }
        Ok(Self {
            lookup: Arc::new(NgramLookup {
                cfg: ple,
                hash,
                table,
            }),
            #[cfg(feature = "cuda")]
            host_gather: std::sync::OnceLock::new(),
            prompt_ahead: std::sync::Mutex::new(None),
            key_proj: linear(vb_quant.pp("key_proj"), ple.embed_dim, width)?,
            value_proj: linear(vb_quant.pp("value_proj"), ple.embed_dim, cfg.hidden_size)?,
            norm_key: GroupedRmsNorm::new(
                width,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_plain.pp("norm_key"),
            )?,
            norm_query: GroupedRmsNorm::new(
                width,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_plain.pp("norm_query"),
            )?,
            norm_conv: GroupedRmsNorm::new(
                width,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_plain.pp("norm_conv"),
            )?,
            conv: conv.squeeze(1)?,
            cfg: ple,
            streams,
            hidden: cfg.hidden_size,
        })
    }

    /// The tokens before each chunk the n-gram hash reads.
    pub(super) fn preceding_tokens(&self) -> usize {
        self.cfg.ngram_size - 1
    }

    /// The conv state each sequence keeps: the last `conv_state_len` normed inputs of every channel.
    pub(super) fn state_config(&self) -> crate::kv_cache::RecurrentLayerConfig {
        crate::kv_cache::RecurrentLayerConfig {
            conv_dim: self.streams * self.hidden,
            conv_width: self.cfg.conv_state_len(),
            state: crate::kv_cache::RecurrentStateSpec::Opaque { dims: vec![1] },
            recurrent_dtype: None,
        }
    }

    /// What PLE adds to the streams `xs` `[b, len, streams * hidden]`, updating each sequence's conv state; with
    /// `keep_history`, also the conv history (`[b, state + len, width]`) a speculative commit narrows to the kept rows.
    pub(super) fn forward(
        &self,
        xs: &Tensor,
        tokens: PleTokens<'_>,
        pool: &mut RecurrentStatePool,
        indices: &Tensor,
        keep_history: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (batch, len, _) = xs.dims3()?;
        let (embeddings, real_lens) = self.embeddings(tokens, batch, len, xs.device())?;
        let state = pool
            .gather_conv_state(indices)?
            .transpose(1, 2)?
            .to_dtype(xs.dtype())?;
        let (out, history) = self.mix(xs, &embeddings, &real_lens, &state)?;
        let state_len = self.cfg.conv_state_len();
        let next_state = real_lens
            .iter()
            .enumerate()
            .map(|(row, real)| history.narrow(0, row, 1)?.narrow(1, *real, state_len))
            .collect::<Result<Vec<_>>>()?;
        let next_state = Tensor::cat(&next_state, 0)?
            .transpose(1, 2)?
            .to_dtype(pool.conv_dtype())?
            .contiguous()?;
        pool.scatter_conv_state(indices, &next_state)?;
        Ok((out, keep_history.then_some(history)))
    }

    /// What gathering this layer's table rows needs, for a gather on another thread.
    pub(super) fn lookup(&self) -> Arc<NgramLookup> {
        self.lookup.clone()
    }

    /// A one-token decode step's rows `[batch * heads, head_dim]` f32 on the host, which `PleTokens::Staged` carries.
    pub(super) fn decode_rows(&self, window: &TokenWindow) -> Result<Tensor> {
        let (rows, real_lens) = self.lookup.rows(window, 1)?;
        if real_lens.iter().any(|&real| real != 1) {
            inference_tensor::bail!("staged PLE rows are a one-token decode step's");
        }
        Ok(rows)
    }

    /// What PLE adds to the streams `xs` of sequences that start with these chunks (no conv state before them).
    pub(super) fn forward_alone(&self, xs: &Tensor, window: &TokenWindow) -> Result<Tensor> {
        let (batch, len, width) = xs.dims3()?;
        if window.rows.len() != batch {
            inference_tensor::bail!(
                "PLE has {} token rows for a {batch}-row batch",
                window.rows.len()
            );
        }
        let (rows, real_lens) = self.lookup.rows(window, len)?;
        let state = Tensor::zeros(
            (batch, self.cfg.conv_state_len(), width),
            xs.dtype(),
            xs.device(),
        )?;
        Ok(self
            .mix(xs, &rows.to_device(xs.device())?, &real_lens, &state)?
            .0)
    }

    // the gated n-gram values plus their dilated conv over `state` (`[b, state, width]`) and this chunk, with the history
    #[allow(clippy::cast_precision_loss)]
    fn mix(
        &self,
        xs: &Tensor,
        embeddings: &Tensor,
        real_lens: &[usize],
        state: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (batch, len, width) = xs.dims3()?;
        let heads = self.cfg.ngram_heads();
        let embeddings = embeddings
            .reshape((batch, len, heads * self.cfg.head_dim()))?
            .to_dtype(xs.dtype())?;

        let split = (batch, len, self.streams, self.hidden);
        let key = self
            .norm_key
            .forward(&self.key_proj.forward(&embeddings)?)?
            .reshape(split)?;
        let value = self.value_proj.forward(&embeddings)?;
        let query = self.norm_query.forward(xs)?.reshape(split)?;
        let gate = ((key * query)?.sum_keepdim(D::Minus1)? / (self.hidden as f64).sqrt())?;
        let gate = (gate.abs()?.clamp(GATE_FLOOR, f64::INFINITY)?.sqrt()? * gate.sign()?)?;
        let gated = inference_tensor::nn::ops::sigmoid(&gate)?
            .broadcast_mul(&value.unsqueeze(2)?)?
            .reshape((batch, len, width))?;

        // padded positions carry nothing into the streams or the conv; with none (a decode step), nothing is masked
        let mask = if real_lens.iter().all(|&real| real >= len) {
            None
        } else {
            Some(
                Tensor::from_vec(
                    real_lens
                        .iter()
                        .flat_map(|real| {
                            (0..len).map(move |position| f32::from(u8::from(position < *real)))
                        })
                        .collect::<Vec<_>>(),
                    (batch, len, 1),
                    xs.device(),
                )?
                .to_dtype(xs.dtype())?,
            )
        };
        let masked = |t: Tensor| match &mask {
            Some(mask) => t.broadcast_mul(mask),
            None => Ok(t),
        };
        let gated = masked(gated)?;
        let normed = masked(self.norm_conv.forward(&gated)?)?;

        let history = Tensor::cat(&[state, &normed], 1)?;
        let dilation = self.cfg.ngram_size;
        let mut conv = None;
        for tap in 0..self.cfg.conv_kernel {
            let term = history.narrow(1, tap * dilation, len)?.broadcast_mul(
                &self
                    .conv
                    .narrow(1, tap, 1)?
                    .squeeze(1)?
                    .to_dtype(xs.dtype())?,
            )?;
            conv = Some(match conv {
                Some(sum) => (sum + term)?,
                None => term,
            });
        }
        let conv = inference_tensor::nn::ops::silu(&conv.expect("PLE conv has a kernel"))?;
        let out = masked((gated + conv)?)?;
        Ok((out, history))
    }

    // `[batch * len * heads, head_dim]` f32 on `device`, with each row's real length
    fn embeddings(
        &self,
        tokens: PleTokens<'_>,
        batch: usize,
        len: usize,
        device: &Device,
    ) -> Result<(Tensor, Vec<usize>)> {
        // a CUDA decode step gathers in a host function, so it never waits on the host and a graph can replay it
        #[cfg(feature = "cuda")]
        if let Device::Cuda(cuda) = device
            && let Some(window) = self.decode_window(tokens.clone(), batch, len, device)?
        {
            return Ok((
                self.host_gather(cuda)?.gather(&window, len)?,
                vec![len; batch],
            ));
        }
        let window = match tokens {
            PleTokens::Host(window) => window,
            PleTokens::Staged(rows) => return Ok((rows, vec![len; batch])),
            PleTokens::Device(window) => inference_tensor::bail!(
                "PLE reads a device token window ({:?}) only on a CUDA decode step",
                window.shape()
            ),
        };
        if window.rows.len() != batch {
            inference_tensor::bail!(
                "PLE has {} token rows for a {batch}-row batch",
                window.rows.len()
            );
        }
        let ahead = self
            .prompt_ahead
            .lock()
            .expect("PLE prompt gather poisoned")
            .take()
            .filter(|ahead| ahead.len == len && ahead.window == *window);
        let (rows, real_lens) = match ahead {
            Some(ahead) => ahead
                .rows
                .join()
                .map_err(|_| inference_tensor::Error::msg("the PLE prompt gather panicked"))??,
            None => self.lookup.rows(window, len)?,
        };
        Ok((rows.to_device(device)?, real_lens))
    }

    /// Starts a prompt chunk's table gather on a thread when the forward begins: the reads (page faults into a
    /// mapped table of tens of GB, ~20 ms for 4,096 tokens) then overlap the layers before this one on the device.
    pub(super) fn gather_prompt_ahead(&self, tokens: PleTokens<'_>, len: usize) {
        let PleTokens::Host(window) = tokens else {
            return;
        };
        if len <= PLE_PROMPT_AHEAD_TOKENS {
            return;
        }
        let lookup = self.lookup.clone();
        let for_thread = window.clone();
        let rows = std::thread::spawn(move || lookup.rows(&for_thread, len));
        *self
            .prompt_ahead
            .lock()
            .expect("PLE prompt gather poisoned") = Some(PromptGather {
            window: window.clone(),
            len,
            rows,
        });
    }

    // A CUDA decode step's token window in `TokenWindow::decode_rows`' layout on `device`, when the host gather serves it
    #[cfg(feature = "cuda")]
    fn decode_window(
        &self,
        tokens: PleTokens<'_>,
        batch: usize,
        len: usize,
        device: &Device,
    ) -> Result<Option<Tensor>> {
        if len > PLE_HOST_TOKENS || batch * len > PLE_HOST_ROWS {
            return Ok(None);
        }
        let preceding = self.preceding_tokens();
        match tokens {
            PleTokens::Staged(_) => Ok(None),
            PleTokens::Device(window) => Ok(Some(window.clone())),
            PleTokens::Host(window) => window
                .decode_rows(preceding, len)
                .map(|rows| {
                    Tensor::from_vec(
                        rows,
                        (batch, TokenWindow::decode_width(preceding, len)),
                        device,
                    )
                })
                .transpose(),
        }
    }

    /// Starts a CUDA decode step's host gather when the step starts, so it overlaps the layers before this one; the
    /// layer's forward joins it.
    #[cfg(feature = "cuda")]
    pub(super) fn gather_ahead(
        &self,
        tokens: PleTokens<'_>,
        batch: usize,
        len: usize,
    ) -> Result<()> {
        let device = self.conv.device();
        let Device::Cuda(cuda) = device else {
            return Ok(());
        };
        let gather = self.host_gather(cuda)?;
        match self.decode_window(tokens, batch, len, device)? {
            Some(window) => gather.start(&window, len),
            None => {
                gather.forget();
                Ok(())
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn host_gather(
        &self,
        device: &inference_tensor::CudaDevice,
    ) -> Result<&host_gather::HostGather> {
        if let Some(gather) = self.host_gather.get() {
            return Ok(gather);
        }
        let gather = host_gather::HostGather::new(self.lookup.clone(), device)?;
        Ok(self.host_gather.get_or_init(|| gather))
    }

    /// Sets each listed row's conv state to the window ending at its kept rows of a stashed `history`.
    pub(super) fn commit_kept_rows(
        &self,
        history: &Tensor,
        indices: &Tensor,
        rows: &[(usize, usize)],
        pool: &mut RecurrentStatePool,
    ) -> Result<()> {
        let state_len = self.cfg.conv_state_len();
        for &(row, keep) in rows {
            let state = history
                .narrow(0, row, 1)?
                .narrow(1, keep, state_len)?
                .transpose(1, 2)?
                .to_dtype(pool.conv_dtype())?
                .contiguous()?;
            pool.scatter_conv_state(&indices.narrow(0, row, 1)?, &state)?;
        }
        Ok(())
    }

    pub(super) fn residual_tensors(&self, uvb: &UnVarBuilder) {
        self.norm_key.residual_tensors(&uvb.pp("norm_key"));
        self.norm_query.residual_tensors(&uvb.pp("norm_query"));
        self.norm_conv.residual_tensors(&uvb.pp("norm_conv"));
        uvb.pp("conv1d").add_tensor(
            "weight",
            self.conv.unsqueeze(1).expect("conv weight is 2-D"),
        );
        let table = self.lookup.table.residual_tensors();
        uvb.pp(TABLE_PATH[0])
            .pp(TABLE_PATH[1])
            .extend(table.expect("host tensors of known shapes"));
    }
}

#[cfg(feature = "cuda")]
mod host_gather {
    use std::sync::Arc;

    use inference_nn::cuda::mapped::{mapped_buffer, mapped_host, tensor_ptr};
    use inference_tensor::cuda::cudarc::driver::{CudaEvent, CudaSlice, CudaStream, result};
    use inference_tensor::{CudaDevice, DType, Device, Result, Tensor};

    use super::{NgramLookup, PLE_HOST_ROWS, PLE_HOST_TOKENS, TokenWindow};

    /// What the host function reads and writes: the lookup and the mapped window and rows.
    struct Shared {
        lookup: Arc<NgramLookup>,
        window: CudaSlice<u32>,
        rows: CudaSlice<f32>,
    }

    impl Shared {
        fn preceding(&self) -> usize {
            self.lookup.cfg.ngram_size - 1
        }

        fn width(&self, len: usize) -> usize {
            TokenWindow::decode_width(self.preceding(), len)
        }

        fn row_len(&self) -> usize {
            self.lookup.cfg.ngram_heads() * self.lookup.cfg.head_dim()
        }

        fn gather(&self, batch: usize, len: usize) -> Result<()> {
            let window = TokenWindow::from_decode_rows(
                mapped_host(&self.window, batch * self.width(len)),
                self.preceding(),
                len,
            );
            let (rows, _) = self.lookup.rows(&window, len)?;
            let rows = rows.flatten_all()?.to_vec1::<f32>()?;
            mapped_host(&self.rows, rows.len()).copy_from_slice(&rows);
            Ok(())
        }
    }

    /// One step shape's host function argument; the layer owns it, so a pointer to one stays valid.
    struct Call {
        shared: Arc<Shared>,
        batch: usize,
        len: usize,
    }

    unsafe extern "C" fn gather_host(data: *mut std::ffi::c_void) {
        // SAFETY: `data` is a `Call` the layer owns for its whole life
        let call = unsafe { &*data.cast::<Call>() };
        if let Err(err) = call.shared.gather(call.batch, call.len) {
            // the step then adds nothing rather than stale rows
            tracing::error!("PLE failed to gather its n-gram rows on the host: {err}");
            mapped_host(
                &call.shared.rows,
                call.batch * call.len * call.shared.row_len(),
            )
            .fill(0.0);
        }
    }

    /// A decode step's rows gathered on the host without the stream waiting: the window goes out to mapped memory,
    /// a host function on a side stream hashes and gathers, and the rows come back, joined before the stream moves on.
    pub(super) struct HostGather {
        shared: Arc<Shared>,
        // by step length, then batch rows
        calls: Vec<Vec<Call>>,
        side: Arc<CudaStream>,
        device: CudaDevice,
        ahead: std::sync::Mutex<Option<Pending>>,
    }

    /// A gather started ahead of its layer: the rows it lands in, and the side stream's event once they have.
    struct Pending {
        rows: Tensor,
        landed: CudaEvent,
        batch: usize,
        len: usize,
    }

    impl HostGather {
        pub(super) fn new(lookup: Arc<NgramLookup>, device: &CudaDevice) -> Result<Self> {
            let stream = device.cuda_stream();
            // a step's window is at most a one-token row's width per query row
            let width = TokenWindow::decode_width(lookup.cfg.ngram_size - 1, 1);
            let row_len = lookup.cfg.ngram_heads() * lookup.cfg.head_dim();
            let shared = Arc::new(Shared {
                lookup,
                window: mapped_buffer(&stream, PLE_HOST_ROWS * width)?,
                rows: mapped_buffer(&stream, PLE_HOST_ROWS * row_len)?,
            });
            let calls = (1..=PLE_HOST_TOKENS)
                .map(|len| {
                    (1..=PLE_HOST_ROWS / len)
                        .map(|batch| Call {
                            shared: shared.clone(),
                            batch,
                            len,
                        })
                        .collect()
                })
                .collect();
            Ok(Self {
                shared,
                calls,
                side: stream
                    .context()
                    .new_stream()
                    .map_err(inference_tensor::Error::wrap)?,
                device: device.clone(),
                ahead: std::sync::Mutex::new(None),
            })
        }

        /// The rows of each window row's `len` step tokens, `[batch * len * heads, head_dim]` f32: the gather `start`
        /// began for this step when there is one, else a new one.
        pub(super) fn gather(&self, window: &Tensor, len: usize) -> Result<Tensor> {
            let batch = window.dim(0)?;
            let pending = match self.ahead.lock().expect("PLE gather poisoned").take() {
                Some(pending) if pending.batch == batch && pending.len == len => pending,
                _ => self.launch(window, len)?,
            };
            self.device
                .cuda_stream()
                .wait(&pending.landed)
                .map_err(inference_tensor::Error::wrap)?;
            Ok(pending.rows)
        }

        /// Queues the gather of a step's rows for its layer's `gather` to join.
        pub(super) fn start(&self, window: &Tensor, len: usize) -> Result<()> {
            let pending = self.launch(window, len)?;
            *self.ahead.lock().expect("PLE gather poisoned") = Some(pending);
            Ok(())
        }

        /// Drops a started gather nothing joined, so a later step cannot take its rows.
        pub(super) fn forget(&self) {
            self.ahead.lock().expect("PLE gather poisoned").take();
        }

        fn launch(&self, window: &Tensor, len: usize) -> Result<Pending> {
            let (batch, width) = window.dims2()?;
            if batch == 0
                || len == 0
                || len > PLE_HOST_TOKENS
                || batch * len > PLE_HOST_ROWS
                || width != self.shared.width(len)
            {
                inference_tensor::bail!(
                    "a PLE host gather serves up to {PLE_HOST_ROWS} query rows of up to {PLE_HOST_TOKENS} tokens, got \
                     {:?} for {len}",
                    window.shape()
                );
            }
            let cfg = &self.shared.lookup.cfg;
            let window = window.to_dtype(DType::U32)?.contiguous()?;
            let out = Tensor::zeros(
                (batch * len * cfg.ngram_heads(), cfg.head_dim()),
                DType::F32,
                &Device::Cuda(self.device.clone()),
            )?;
            let main = self.device.cuda_stream();
            let side = &self.side;
            let wrap = inference_tensor::Error::wrap;
            // SAFETY: the mapped buffers hold the largest batch; the window's copy out precedes the event the side
            // stream waits on, the host function reads it after that, and the stream waits for the side stream's copy
            // of the rows within the step, so the next step cannot overwrite a buffer still in use
            unsafe {
                result::memcpy_dtoh_async(
                    mapped_host(&self.shared.window, batch * width),
                    tensor_ptr::<u32>(&window, &main)?,
                    main.cu_stream(),
                )
                .map_err(wrap)?;
                side.wait(&main.record_event(None).map_err(wrap)?)
                    .map_err(wrap)?;
                let call = &self.calls[len - 1][batch - 1] as *const Call as *mut std::ffi::c_void;
                result::stream::launch_host_function(side.cu_stream(), gather_host, call)
                    .map_err(wrap)?;
                result::memcpy_htod_async(
                    tensor_ptr::<f32>(&out, side)?,
                    mapped_host(&self.shared.rows, batch * len * self.shared.row_len()),
                    side.cu_stream(),
                )
                .map_err(wrap)?;
            }
            Ok(Pending {
                rows: out,
                landed: side.record_event(None).map_err(wrap)?,
                batch,
                len,
            })
        }
    }
}

/// One-token decode steps' rows for every PLE layer, gathered on a thread of their own once the tokens they hash are
/// read back, into a host gate the step waits on: a replayed step is submitted before the token before it exists.
pub(super) struct DecodeGather {
    jobs: std::sync::Mutex<std::sync::mpsc::Sender<GatherJob>>,
    failed: Arc<std::sync::Mutex<Option<String>>>,
    // per batch size: the payload is that batch's rows
    gates:
        std::sync::Mutex<std::collections::HashMap<usize, Arc<inference_tensor::vulkan::HostGate>>>,
}

struct GatherJob {
    gate: Arc<inference_tensor::vulkan::HostGate>,
    // the window before `tokens`; none continues from the last job's
    window: Option<TokenWindow>,
    tokens: inference_tensor::vulkan::PendingU32s,
}

impl DecodeGather {
    pub(super) fn new(lookups: Vec<Arc<NgramLookup>>, preceding: usize) -> Result<Self> {
        let (jobs, received) = std::sync::mpsc::channel::<GatherJob>();
        let failed = Arc::new(std::sync::Mutex::new(None));
        let report = failed.clone();
        std::thread::Builder::new()
            .name("ple-gather".into())
            .spawn(move || {
                let mut last: Option<TokenWindow> = None;
                for job in received {
                    let window = job.window.or(last.take());
                    let gathered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        Self::gather(&lookups, preceding, window, job.tokens, &job.gate)
                    }));
                    let failure = match gathered {
                        Ok(Ok(window)) => {
                            last = Some(window);
                            None
                        }
                        Ok(Err(err)) => Some(err.to_string()),
                        Err(_) => Some("the gather panicked".to_string()),
                    };
                    // rung whatever happened: the device waits on it without end; the next staging reports the failure
                    let rung = job.gate.ring();
                    if let Some(failure) = failure.or(rung.err().map(|err| err.to_string())) {
                        *report.lock().expect("PLE gather report poisoned") = Some(failure);
                    }
                }
            })
            .map_err(inference_tensor::Error::wrap)?;
        Ok(Self {
            jobs: std::sync::Mutex::new(jobs),
            failed,
            gates: std::sync::Mutex::new(std::collections::HashMap::new()),
        })
    }

    fn gather(
        lookups: &[Arc<NgramLookup>],
        preceding: usize,
        window: Option<TokenWindow>,
        tokens: inference_tensor::vulkan::PendingU32s,
        gate: &inference_tensor::vulkan::HostGate,
    ) -> Result<TokenWindow> {
        let Some(window) = window else {
            inference_tensor::bail!("a PLE gather continues from a window it never had");
        };
        let tokens = tokens.finish()?;
        let window = window.advanced(&tokens, preceding);
        let mut bytes = Vec::new();
        for lookup in lookups {
            let (rows, real_lens) = lookup.rows(&window, 1)?;
            if real_lens.iter().any(|&real| real != 1) {
                inference_tensor::bail!("gated PLE rows are a one-token decode step's");
            }
            for value in rows.flatten_all()?.to_vec1::<f32>()? {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        gate.write(&bytes)?;
        Ok(window)
    }

    /// Records into `staged` (on the device) the rows of `window` (none: the last call's) advanced by `tokens`, which
    /// the device holds once what is recorded so far runs; the copy waits on the device for this thread's gather.
    pub(super) fn stage(
        &self,
        window: Option<&TokenWindow>,
        tokens: &Tensor,
        staged: &Tensor,
    ) -> Result<()> {
        if let Some(err) = self
            .failed
            .lock()
            .expect("PLE gather report poisoned")
            .take()
        {
            inference_tensor::bail!("a gated PLE gather failed: {err}");
        }
        let batch = tokens.elem_count();
        let gate = {
            let mut gates = self.gates.lock().expect("PLE gates poisoned");
            match gates.get(&batch) {
                Some(gate) => gate.clone(),
                None => {
                    let bytes = staged.elem_count() * staged.dtype().size_in_bytes();
                    let gate = Arc::new(inference_tensor::vulkan::HostGate::new(
                        staged.device(),
                        bytes,
                    )?);
                    gates.insert(batch, gate.clone());
                    gate
                }
            }
        };
        // the read goes out in a submit of its own, ahead of the batch the wait is in: the gather waits for it alone
        // (that flush also submits the last step's wait: the gate's page is read once a submission, as it must be)
        let pending = inference_tensor::vulkan::read_u32_later(&tokens.flatten_all()?)?;
        gate.wait_then_copy(staged)?;
        let job = GatherJob {
            gate: gate.clone(),
            window: window.cloned(),
            tokens: pending,
        };
        if self
            .jobs
            .lock()
            .expect("PLE gather jobs poisoned")
            .send(job)
            .is_err()
        {
            // a recorded wait must be rung; the rows it copies are stale, so the step fails
            gate.ring()?;
            inference_tensor::bail!("the PLE gather thread is gone");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{PleHash, splitmix64};

    #[test]
    fn splitmix_matches_its_published_first_output() {
        // splitmix64 seeded with 0 yields 0xE220A8397B1DCDAF first (Vigna's reference)
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
    }

    #[test]
    fn head_tables_are_consecutive_primes_from_the_base() {
        let hash = PleHash {
            layer_multipliers: Vec::new(),
            head_offsets: vec![0, 20_000_003],
            head_vocab_sizes: vec![20_000_003, 20_000_023],
        };
        assert_eq!(
            hash.padded_rows(128),
            (20_000_003 + 20_000_023usize).div_ceil(128) * 128
        );
        assert!(super::is_prime(20_000_003) && super::is_prime(20_000_023));
        assert!((20_000_004..20_000_023).all(|v| !super::is_prime(v)));
    }
}
