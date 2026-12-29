//! Scoring logits against a reference distribution in llama-perplexity's KL-divergence base encoding, and reading
//! such a base file (its tokens, chunk layout and per-row records).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use inference_tensor::{DType, Device, Result, Tensor};

// reference log-probs at or below this add nothing to the divergence, as llama-perplexity sums it
const REFERENCE_LOG_PROB_FLOOR: f64 = -16.0;
// rows of the divergence computed at once, which bounds its temporaries (a few `[rows, vocab]` f32 tensors)
const DIVERGENCE_ROWS: usize = 64;
const KLD_BASE_MAGIC: &[u8; 8] = b"_logits_";
// a record codes log-probs this far below the row's top as 0, and the range above in this many steps
const KLD_BASE_RANGE: f32 = 16.0;
const KLD_BASE_STEPS: f32 = 65535.0;

/// Reference log-probabilities for consecutive logits rows from `first_row`, in llama-perplexity's KL-divergence base
/// encoding: row `r`'s token `t` has `log p = scales[r] * codes[r * width + t] + floors[r]`.
#[derive(Debug, Clone, Default)]
pub struct LogitsReference {
    pub first_row: usize,
    /// Codes per row, at least the model's vocabulary (the ones past it are ignored).
    pub width: usize,
    pub scales: Vec<f32>,
    pub floors: Vec<f32>,
    /// `scales.len() * width` little-endian u16 codes.
    pub codes: Vec<u8>,
}

impl LogitsReference {
    /// Fails on a row whose scale or floor is not finite: no comparison holds against its NaN log-probs, so it would
    /// score as a perfect match.
    pub fn check_finite(&self) -> Result<()> {
        let mut rows = self.scales.iter().zip(&self.floors);
        if let Some(row) = rows.position(|(scale, floor)| !(scale.is_finite() && floor.is_finite()))
        {
            inference_tensor::bail!(
                "the KL divergence base has log-probabilities that are not finite (row {}); write it again",
                self.first_row + row
            );
        }
        Ok(())
    }
}

/// Per reference row: `KL(reference || model)`, whether both put the same token on top, and the reference log-prob of
/// the prompt's next token.
#[derive(Debug, Clone, Default)]
pub struct Divergence {
    pub kld: Vec<f32>,
    pub same_top: Vec<bool>,
    pub reference_logprobs: Vec<f32>,
}

// each row's first index of its maximum, as llama-perplexity picks the top token (a device argmax may take any tie)
fn first_max(rows: &Tensor, positions: &Tensor) -> inference_tensor::Result<Tensor> {
    let at_max = rows.broadcast_eq(&rows.max_keepdim(1)?)?;
    let width = u32::try_from(positions.dim(1)?).map_err(inference_tensor::Error::wrap)?;
    let past = positions.affine(0.0, f64::from(width))?;
    at_max
        .where_cond(
            &positions.broadcast_as(rows.shape())?,
            &past.broadcast_as(rows.shape())?,
        )?
        .min(1)
}

/// A reference's base log-probabilities decoded on a device, for scoring any number of logits against it.
pub struct DecodedReference {
    first_row: usize,
    blocks: Vec<DecodedBlock>,
    positions: Tensor,
    reference_logprobs: Vec<f32>,
}

// up to DIVERGENCE_ROWS rows of a decoded reference: their log-probabilities, which of them count, and their top
struct DecodedBlock {
    start: usize,
    len: usize,
    base: Tensor,
    counted: Tensor,
    top: Tensor,
}

/// `reference` decoded on `device` for `vocab`-wide logits over `tokens`.
pub fn decode_reference(
    reference: &LogitsReference,
    tokens: &[u32],
    vocab: usize,
    device: &Device,
) -> inference_tensor::Result<DecodedReference> {
    let n = reference.scales.len();
    let width = reference.width;
    if reference.floors.len() != n || reference.codes.len() != 2 * n * width || width < vocab {
        inference_tensor::bail!(
            "a reference of {n} rows of {width} does not fit a vocab of {vocab}"
        );
    }
    let positions = vocab_positions(vocab, device)?;
    let mut blocks = Vec::new();
    let mut reference_logprobs = Vec::with_capacity(n);
    for start in (0..n).step_by(DIVERGENCE_ROWS) {
        let (block, logprobs) = decode_block(
            reference,
            tokens,
            vocab,
            &positions,
            start,
            DIVERGENCE_ROWS.min(reference.scales.len() - start),
        )?;
        reference_logprobs.extend(logprobs);
        blocks.push(block);
    }
    Ok(DecodedReference {
        first_row: reference.first_row,
        blocks,
        positions,
        reference_logprobs,
    })
}

fn vocab_positions(vocab: usize, device: &Device) -> inference_tensor::Result<Tensor> {
    let vocab = u32::try_from(vocab).map_err(inference_tensor::Error::wrap)?;
    Tensor::arange(0, vocab, device)?
        .to_dtype(DType::F32)?
        .unsqueeze(0)
}

// The reference's rows start..start + DIVERGENCE_ROWS decoded on `positions`' device, and their next tokens'
// log-probabilities.
fn decode_block(
    reference: &LogitsReference,
    tokens: &[u32],
    vocab: usize,
    positions: &Tensor,
    start: usize,
    len: usize,
) -> inference_tensor::Result<(DecodedBlock, Vec<f32>)> {
    let device = positions.device();
    let width = reference.width;
    let vocab_u32 = u32::try_from(vocab).map_err(inference_tensor::Error::wrap)?;
    {
        let bytes = &reference.codes[2 * start * width..][..2 * len * width];
        let pairs = Tensor::from_slice(bytes, (len, width, 2), device)?.narrow(1, 0, vocab)?;
        let codes = pairs
            .narrow(2, 0, 1)?
            .to_dtype(DType::F32)?
            .add(
                &pairs
                    .narrow(2, 1, 1)?
                    .to_dtype(DType::F32)?
                    .affine(256.0, 0.0)?,
            )?
            .squeeze(2)?;
        let column = |values: &[f32]| Tensor::from_slice(&values[start..][..len], (len, 1), device);
        let base = codes
            .broadcast_mul(&column(&reference.scales)?)?
            .broadcast_add(&column(&reference.floors)?)?;
        let counted = base.gt(REFERENCE_LOG_PROB_FLOOR)?.to_dtype(DType::F32)?;
        let top = first_max(&base, positions)?;
        let next = tokens[reference.first_row + start + 1..][..len]
            .iter()
            .map(|&token| token.min(vocab_u32 - 1))
            .collect::<Vec<_>>();
        let next = Tensor::from_slice(&next, (len, 1), device)?;
        let logprobs = base.gather(&next, 1)?.flatten_all()?.to_vec1::<f32>()?;
        Ok((
            DecodedBlock {
                start,
                len,
                base,
                counted,
                top,
            },
            logprobs,
        ))
    }
}

/// One scored row of the host path: the target token's log-probability (`None` past the vocabulary) and, where the
/// reference covers the row, its divergence, top-token agreement and reference log-probability of the target.
pub struct HostRow {
    pub logprob: Option<f32>,
    pub divergence: Option<(f32, bool, f32)>,
}

/// Scores `rows` consecutive rows of `vocab` f32 logits (row-major in `logits`) from absolute row `first`, each
/// predicting `tokens[row + 1]`, against `reference` where it covers them: one pass over a row's logits and one over
/// its reference codes, rows in parallel, nothing the size of the whole prompt.
// sums run in f64; a row's results are stored as f32
#[allow(clippy::cast_possible_truncation)]
pub fn score_rows_host(
    logits: &[f32],
    first: usize,
    vocab: usize,
    tokens: &[u32],
    reference: Option<&LogitsReference>,
) -> Vec<HostRow> {
    logits
        .par_chunks(vocab)
        .enumerate()
        .map(|(i, x)| {
            let row = first + i;
            let (mut max, mut top) = (f32::NEG_INFINITY, 0);
            for (j, &v) in x.iter().enumerate() {
                if v > max {
                    (max, top) = (v, j);
                }
            }
            let lse = max
                + x.iter()
                    .map(|&v| f64::from((v - max).exp()))
                    .sum::<f64>()
                    .ln() as f32;
            let target = tokens[row + 1] as usize;
            let logprob = (target < vocab).then(|| x[target] - lse);
            let divergence = reference.and_then(|reference| {
                let k = row.checked_sub(reference.first_row)?;
                if k >= reference.scales.len() {
                    return None;
                }
                let (scale, floor) = (reference.scales[k], reference.floors[k]);
                let codes = &reference.codes[2 * k * reference.width..][..2 * vocab];
                let (mut kld, mut base_max, mut base_top) = (0.0f64, f32::NEG_INFINITY, 0);
                for (j, pair) in codes.as_chunks::<2>().0.iter().enumerate() {
                    let base = f32::from(u16::from_le_bytes(*pair)) * scale + floor;
                    if base > base_max {
                        (base_max, base_top) = (base, j);
                    }
                    if f64::from(base) > REFERENCE_LOG_PROB_FLOOR {
                        kld += f64::from(base.exp() * (base - (x[j] - lse)));
                    }
                }
                let next = target.min(vocab - 1);
                let next_base =
                    f32::from(u16::from_le_bytes([codes[2 * next], codes[2 * next + 1]])) * scale
                        + floor;
                Some((kld as f32, top == base_top, next_base))
            });
            HostRow {
                logprob,
                divergence,
            }
        })
        .collect()
}

/// Takes a prompt's logits a slice at a time, `(rows, vocab)` on the device that computed them, in row order: the
/// final head hands them over as it computes them instead of returning the whole prompt's.
pub trait RowScorer: Send + Sync {
    fn score(&self, logits: &Tensor) -> inference_tensor::Result<()>;

    /// How many of a forward's last rows `score` takes, all by default.
    fn last_rows(&self) -> Option<usize> {
        None
    }

    /// Takes the normed hidden states the head reads, `(rows, width)`, a forward's all at once and before its logits.
    fn score_hidden(&self, _hidden: &Tensor) -> inference_tensor::Result<()> {
        Ok(())
    }

    /// The lengths of the groups of tokens the prompt ends in, which a bidirectional prompt hides from each other: a
    /// group reads itself and what comes before all of them, which reads everything.
    fn prompt_groups(&self) -> &[usize] {
        &[]
    }
}

/// A [`RowScorer`] the paged metadata can carry.
#[derive(Clone)]
pub struct RowScorerHandle(pub std::sync::Arc<dyn RowScorer>);

impl std::fmt::Debug for RowScorerHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RowScorerHandle")
    }
}

#[derive(Default)]
struct ScorerState {
    next_row: usize,
    vocab: usize,
    positions: Option<Tensor>,
    logprobs: Vec<Option<f32>>,
    divergence: Divergence,
    records: Vec<u8>,
}

/// Scores a prompt's rows where the head computes them: each row's log-probability of the next token and, where
/// `reference` covers it, its divergence, all on the logits' device, keeping only per-row results.
pub struct ReferenceScorer {
    tokens: Vec<u32>,
    reference: Option<LogitsReference>,
    record_from: Option<usize>,
    // the row the first logits handed over predict from
    first_row: usize,
    state: std::sync::Mutex<ScorerState>,
}

/// What a [`ReferenceScorer`] gathered: the vocab, per predicting row the next token's log-probability (`None` past
/// the vocabulary), and the divergence where a reference covered the rows.
pub struct ScoredRows {
    pub vocab: usize,
    pub logprobs: Vec<Option<f32>>,
    pub divergence: Option<Divergence>,
    /// Each predicting row's [`base_record`] from the requested row on, concatenated.
    pub records: Option<Vec<u8>>,
}

impl ReferenceScorer {
    /// With `record_from`, also encodes each predicting row from that one on as a [`base_record`].
    pub fn new(
        tokens: Vec<u32>,
        reference: Option<LogitsReference>,
        record_from: Option<usize>,
    ) -> Self {
        Self {
            tokens,
            reference,
            record_from,
            first_row: 0,
            state: std::sync::Mutex::default(),
        }
    }

    /// Takes rows from `row` on (decode steps after a prompt of `row` tokens) instead of from the prompt's first.
    pub fn from_row(mut self, row: usize) -> Self {
        self.first_row = row;
        self.state
            .get_mut()
            .expect("scorer state poisoned")
            .next_row = row;
        self
    }

    pub fn reference(&self) -> Option<&LogitsReference> {
        self.reference.as_ref()
    }

    /// The rows scored, when every predicting row from the first was; `None` when they were never handed over.
    pub fn finish(&self) -> Option<ScoredRows> {
        let state = std::mem::take(&mut *self.state.lock().expect("scorer state poisoned"));
        (self.first_row + state.logprobs.len() + 1 == self.tokens.len()).then(|| ScoredRows {
            vocab: state.vocab,
            logprobs: state.logprobs,
            divergence: self.reference.as_ref().map(|_| state.divergence),
            records: self.record_from.map(|_| state.records),
        })
    }
}

impl RowScorer for ReferenceScorer {
    fn score(&self, logits: &Tensor) -> inference_tensor::Result<()> {
        let mut state = self.state.lock().expect("scorer state poisoned");
        let (rows, vocab) = logits.dims2()?;
        let first = state.next_row;
        state.next_row += rows;
        state.vocab = vocab;
        // the last row predicts nothing in the prompt
        let rows = rows.min((self.tokens.len() - 1).saturating_sub(first));
        if rows == 0 {
            return Ok(());
        }
        let device = logits.device();
        let ours = inference_tensor::nn::ops::log_softmax(
            &logits.narrow(0, 0, rows)?.to_dtype(DType::F32)?,
            1,
        )?;
        let vocab_u32 = u32::try_from(vocab).map_err(inference_tensor::Error::wrap)?;
        let targets = &self.tokens[first + 1..][..rows];
        let gathered = targets
            .iter()
            .map(|&t| t.min(vocab_u32 - 1))
            .collect::<Vec<_>>();
        let gathered = Tensor::from_slice(&gathered, (rows, 1), device)?;
        let picked = ours.gather(&gathered, 1)?.flatten_all()?.to_vec1::<f32>()?;
        state.logprobs.extend(
            picked
                .into_iter()
                .zip(targets)
                .map(|(lp, &t)| (t < vocab_u32).then_some(lp)),
        );
        if let Some(from) = self.record_from
            && first + rows > from
        {
            let lo = from.max(first);
            let host = logits
                .narrow(0, lo - first, first + rows - lo)?
                .to_dtype(DType::F32)?;
            state
                .records
                .extend(base_records(&host.flatten_all()?.to_vec1::<f32>()?, vocab)?);
        }
        let Some(reference) = &self.reference else {
            return Ok(());
        };
        let lo = first.max(reference.first_row);
        let hi = (first + rows).min(reference.first_row + reference.scales.len());
        if lo >= hi {
            return Ok(());
        }
        if state.positions.is_none() {
            state.positions = Some(vocab_positions(vocab, device)?);
        }
        let positions = state.positions.clone().expect("positions set above");
        let (block, reference_logprobs) = decode_block(
            reference,
            &self.tokens,
            vocab,
            &positions,
            lo - reference.first_row,
            hi - lo,
        )?;
        state
            .divergence
            .reference_logprobs
            .extend(reference_logprobs);
        let mut divergence = std::mem::take(&mut state.divergence);
        let local =
            |start: usize, len: usize| ours.narrow(0, start + reference.first_row - first, len);
        block_divergence(&local, 0, &block, &positions, &mut divergence)?;
        state.divergence = divergence;
        Ok(())
    }
}

/// Per row from the reference's first row, the KL divergence of `logits` `(rows, vocab)` from the reference, our top
/// token's agreement with its top, and the reference's log-probability of the next token.
pub fn divergence(
    logits: &Tensor,
    tokens: &[u32],
    reference: &LogitsReference,
) -> inference_tensor::Result<Divergence> {
    let (rows, vocab) = logits.dims2()?;
    divergence_rows(
        rows,
        vocab,
        logits.device(),
        &|start, len| logits.narrow(0, start, len),
        tokens,
        reference,
    )
}

/// As [`divergence`], over `rows` rows of `vocab` logits that `slice(start, len)` returns a block at a time on `device`,
/// so the whole `(rows, vocab)` matrix never needs to exist at once.
pub fn divergence_rows(
    rows: usize,
    vocab: usize,
    device: &Device,
    slice: &dyn Fn(usize, usize) -> inference_tensor::Result<Tensor>,
    tokens: &[u32],
    reference: &LogitsReference,
) -> inference_tensor::Result<Divergence> {
    if reference.first_row + reference.scales.len() >= rows {
        inference_tensor::bail!(
            "a reference of {} rows from row {} does not fit {rows} rows",
            reference.scales.len(),
            reference.first_row
        );
    }
    if reference.floors.len() != reference.scales.len()
        || reference.codes.len() != 2 * reference.scales.len() * reference.width
        || reference.width < vocab
    {
        inference_tensor::bail!(
            "a reference of {} rows of {} does not fit a vocab of {vocab}",
            reference.scales.len(),
            reference.width
        );
    }
    // a block decoded, scored and dropped at a time: a long prompt's decoded reference would not fit beside the model
    let positions = vocab_positions(vocab, device)?;
    let mut out = Divergence::default();
    for start in (0..reference.scales.len()).step_by(DIVERGENCE_ROWS) {
        let (block, logprobs) = decode_block(
            reference,
            tokens,
            vocab,
            &positions,
            start,
            DIVERGENCE_ROWS.min(reference.scales.len() - start),
        )?;
        out.reference_logprobs.extend(logprobs);
        block_divergence(slice, reference.first_row, &block, &positions, &mut out)?;
    }
    Ok(out)
}

/// As [`divergence`], against a reference decoded once.
pub fn divergence_decoded(
    logits: &Tensor,
    reference: &DecodedReference,
) -> inference_tensor::Result<Divergence> {
    divergence_sliced(&|start, len| logits.narrow(0, start, len), reference)
}

fn divergence_sliced(
    slice: &dyn Fn(usize, usize) -> inference_tensor::Result<Tensor>,
    reference: &DecodedReference,
) -> inference_tensor::Result<Divergence> {
    let mut out = Divergence {
        reference_logprobs: reference.reference_logprobs.clone(),
        ..Default::default()
    };
    for block in &reference.blocks {
        block_divergence(
            slice,
            reference.first_row,
            block,
            &reference.positions,
            &mut out,
        )?;
    }
    Ok(out)
}

fn block_divergence(
    slice: &dyn Fn(usize, usize) -> inference_tensor::Result<Tensor>,
    first_row: usize,
    block: &DecodedBlock,
    positions: &Tensor,
    out: &mut Divergence,
) -> inference_tensor::Result<()> {
    let ours =
        inference_tensor::nn::ops::log_softmax(&slice(first_row + block.start, block.len)?, 1)?;
    let kld = block
        .base
        .exp()?
        .mul(&block.base.sub(&ours)?)?
        .mul(&block.counted)?
        .sum(1)?
        .to_vec1::<f32>()?;
    let same = first_max(&ours, positions)?
        .eq(&block.top)?
        .to_vec1::<u8>()?;
    out.kld.extend(kld);
    out.same_top.extend(same.into_iter().map(|same| same != 0));
    Ok(())
}

/// A llama-perplexity KL-divergence base: `n_chunk` chunks of `n_ctx` tokens, each chunk's second half recorded as
/// rows of `n_vocab` codes (see [`LogitsReference`]).
pub struct KldBase {
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub n_chunk: usize,
    pub tokens: Vec<u32>,
    path: PathBuf,
    reader: BufReader<File>,
}

impl KldBase {
    /// The base at `path`, its header and tokens read; the records follow chunk by chunk through [`Self::next_chunk`].
    pub fn open(path: &Path) -> Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != KLD_BASE_MAGIC {
            inference_tensor::bail!(
                "{} is not a llama-perplexity KL divergence base",
                path.display()
            );
        }
        let mut int = || -> Result<usize> {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b)?;
            usize::try_from(i32::from_le_bytes(b)).map_err(inference_tensor::Error::wrap)
        };
        let (n_ctx, n_vocab, n_chunk) = (int()?, int()?, int()?);
        let mut bytes = vec![0u8; 4 * n_ctx * n_chunk];
        reader.read_exact(&mut bytes)?;
        let tokens = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::try_from(i32::from_le_bytes(*b)).map_err(inference_tensor::Error::wrap))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            n_ctx,
            n_vocab,
            n_chunk,
            tokens,
            path: path.to_path_buf(),
            reader,
        })
    }

    /// The first scored row of a chunk (llama-perplexity scores the second half, each row predicting the next token).
    pub fn first_row(&self) -> usize {
        self.n_ctx / 2
    }

    /// The next chunk's records as a reference from [`Self::first_row`].
    pub fn next_chunk(&mut self) -> Result<LogitsReference> {
        let first = self.first_row();
        let rows = self.n_ctx - 1 - first;
        let width = 2 * self.n_vocab.div_ceil(2);
        let record = 2 * (width + 4);
        let mut bytes = vec![0u8; record * rows];
        self.reader.read_exact(&mut bytes)?;
        let mut reference = LogitsReference {
            first_row: first,
            width,
            codes: Vec::with_capacity(rows * 2 * width),
            ..Default::default()
        };
        for row in bytes.chunks_exact(record) {
            let float =
                |at: usize| f32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]);
            reference.scales.push(float(0));
            reference.floors.push(float(4));
            reference.codes.extend_from_slice(&row[8..]);
        }
        if let Err(error) = reference.check_finite() {
            inference_tensor::bail!("{}: {error}", self.path.display());
        }
        Ok(reference)
    }
}

/// [`base_record`] of each row of `logits` (row-major, `n_vocab` a row), rows in parallel, concatenated.
pub fn base_records(logits: &[f32], n_vocab: usize) -> Result<Vec<u8>> {
    let records = logits
        .par_chunks(n_vocab)
        .map(|row| base_record(row, n_vocab))
        .collect::<Result<Vec<_>>>()?;
    Ok(records.concat())
}

/// `logits` (one row) as a base record of `n_vocab` codes, as llama-perplexity writes one: scale and floor as two f32,
/// then a u16 per token (the ones past the logits and those over the range below the top at 0). Fails on logits with a
/// NaN or no finite maximum, which have no log-probabilities.
// a code is at most the step count, and the log-sum-exp narrows to the record's f32
#[allow(clippy::cast_possible_truncation)]
pub fn base_record(logits: &[f32], n_vocab: usize) -> Result<Vec<u8>> {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min_logit = logits
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min)
        .max(max_logit - KLD_BASE_RANGE);
    let log_sum_exp = logits
        .iter()
        .map(|v| f64::from((v - max_logit).exp()))
        .sum::<f64>()
        .ln() as f32;
    let scale = (max_logit - min_logit) / KLD_BASE_STEPS;
    let floor = min_logit - max_logit - log_sum_exp;
    if !(scale.is_finite() && floor.is_finite()) {
        inference_tensor::bail!(
            "the model's logits are not finite, so they cannot be a KL divergence base"
        );
    }
    let mut record = Vec::with_capacity(2 * n_vocab.div_ceil(2) * 2 + 8);
    record.extend_from_slice(&scale.to_le_bytes());
    record.extend_from_slice(&floor.to_le_bytes());
    for i in 0..2 * n_vocab.div_ceil(2) {
        let code = match logits.get(i) {
            Some(&v) if scale > 0.0 && v > min_logit => ((v - min_logit) / scale).round() as u16,
            _ => 0,
        };
        record.extend_from_slice(&code.to_le_bytes());
    }
    Ok(record)
}

/// A new KL-divergence base written chunk by chunk: the header and every chunk's tokens first, then each chunk's
/// records from [`KldBase::first_row`] on.
pub struct KldBaseWriter {
    writer: BufWriter<File>,
    n_vocab: usize,
}

impl KldBaseWriter {
    pub fn create(path: &Path, n_ctx: usize, n_vocab: usize, tokens: &[u32]) -> Result<Self> {
        let mut writer = BufWriter::new(File::create(path)?);
        writer.write_all(KLD_BASE_MAGIC)?;
        let n_chunk = tokens.len() / n_ctx;
        for v in [n_ctx, n_vocab, n_chunk] {
            writer.write_all(
                &i32::try_from(v)
                    .map_err(inference_tensor::Error::wrap)?
                    .to_le_bytes(),
            )?;
        }
        for &token in &tokens[..n_chunk * n_ctx] {
            writer.write_all(
                &i32::try_from(token)
                    .map_err(inference_tensor::Error::wrap)?
                    .to_le_bytes(),
            )?;
        }
        Ok(Self { writer, n_vocab })
    }

    /// One chunk's scored rows of logits (`rows x n_vocab`, row-major), encoded side by side.
    pub fn write_chunk(&mut self, logits: &[f32]) -> Result<()> {
        self.write_records(&base_records(logits, self.n_vocab)?)
    }

    /// One chunk's records, already encoded (a prompt scoring's `records`).
    pub fn write_records(&mut self, records: &[u8]) -> Result<()> {
        Ok(self.writer.write_all(records)?)
    }

    pub fn finish(mut self) -> Result<()> {
        Ok(self.writer.flush()?)
    }
}

/// A KL-divergence base to write: the text, the tokens a chunk, the most chunks and the file.
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, serde::Serialize, inference_json::FromJson)]
#[serde(deny_unknown_fields)]
pub struct KldBaseJob {
    #[cfg_attr(feature = "utoipa", schema(value_type = String))]
    pub text: PathBuf,
    pub n_ctx: usize,
    pub chunks: usize,
    #[cfg_attr(feature = "utoipa", schema(value_type = String))]
    pub output: PathBuf,
}

impl KldBaseJob {
    /// The tokens the base covers, whole chunks of `tokens` (the text's, from its BOS) up to the job's most.
    pub fn cut<'a>(&self, tokens: &'a [u32]) -> Result<&'a [u32]> {
        let chunks = self.chunks.min(tokens.len() / self.n_ctx.max(1));
        if chunks == 0 {
            inference_tensor::bail!(
                "{} holds {} tokens, less than one chunk of {}",
                self.text.display(),
                tokens.len(),
                self.n_ctx
            );
        }
        Ok(&tokens[..chunks * self.n_ctx])
    }
}

/// `tokens` as the chunks a base's are run in, each from the BOS where the vocab adds one when encoding, as
/// llama-perplexity's do.
pub fn base_chunks(tokens: &[u32], n_ctx: usize, bos: Option<u32>) -> Vec<Vec<u32>> {
    tokens
        .chunks(n_ctx)
        .map(|chunk| {
            let mut chunk = chunk.to_vec();
            if let Some(bos) = bos {
                chunk[0] = bos;
            }
            chunk
        })
        .collect()
}

/// A model's score against one base: llama-perplexity's KL divergence summary, and each chunk's mean.
#[derive(Debug, Clone, serde::Serialize, inference_json::FromJson)]
pub struct KldScore {
    pub kld_base: String,
    pub n_ctx: usize,
    pub positions: usize,
    pub kld: f64,
    pub median: f64,
    pub p99: f64,
    /// Percent of positions whose top token is the base's.
    pub same_top: f64,
    pub ppl: f64,
    pub base_ppl: f64,
    pub chunk_klds: Vec<f64>,
}

/// One model's scores (the model's own, or a candidate's), one a base in the order given.
#[derive(Debug, Clone, serde::Serialize, inference_json::FromJson)]
pub struct KldRun {
    pub name: String,
    pub scores: Vec<KldScore>,
}

impl std::fmt::Display for KldRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, score) in self.scores.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(
                f,
                "`{}` on `{}`: KLD over {} positions ({} chunks of {}): mean {:.5}, median {:.5}, p99 {:.4}, \
                 same top {:.2}%, PPL {:.4} (base {:.4})",
                self.name,
                score.kld_base,
                score.positions,
                score.chunk_klds.len(),
                score.n_ctx,
                score.kld,
                score.median,
                score.p99,
                score.same_top,
                score.ppl,
                score.base_ppl
            )?;
        }
        Ok(())
    }
}

/// A run's divergence from one base as its chunks are scored.
#[derive(Default)]
pub struct KldTally {
    klds: Vec<f32>,
    chunk_klds: Vec<f64>,
    same: usize,
    nll: f64,
    base_nll: f64,
}

impl KldTally {
    /// One chunk's rows, `nll` the summed negative log-likelihood of the tokens they predict.
    #[allow(clippy::cast_precision_loss)]
    pub fn add_chunk(&mut self, divergence: Divergence, nll: f64) {
        let sum = divergence.kld.iter().map(|&k| f64::from(k)).sum::<f64>();
        self.chunk_klds.push(sum / divergence.kld.len() as f64);
        self.same += divergence.same_top.iter().filter(|&&s| s).count();
        self.nll += nll;
        let base = divergence.reference_logprobs.iter();
        self.base_nll -= base.map(|&l| f64::from(l)).sum::<f64>();
        self.klds.extend(divergence.kld);
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn finish(mut self, base: &Path, n_ctx: usize) -> Result<KldScore> {
        if self.klds.is_empty() {
            inference_tensor::bail!("{} scored no positions", base.display());
        }
        let n = self.klds.len() as f64;
        let kld = self.klds.iter().map(|&k| f64::from(k)).sum::<f64>() / n;
        self.klds.sort_by(f32::total_cmp);
        let quantile =
            |hundredths: usize| f64::from(self.klds[(self.klds.len() - 1) * hundredths / 100]);
        Ok(KldScore {
            kld_base: base.display().to_string(),
            n_ctx,
            positions: self.klds.len(),
            kld,
            median: quantile(50),
            p99: quantile(99),
            same_top: 100.0 * self.same as f64 / n,
            ppl: (self.nll / n).exp(),
            base_ppl: (self.base_nll / n).exp(),
            chunk_klds: self.chunk_klds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the scorer fed uneven slices, as the head hands them over, against the tensor-op divergence of the whole
    #[test]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn a_scorer_fed_slices_scores_as_the_whole() -> Result<()> {
        let (rows, vocab, first, n) = (11, 200, 2, 7);
        let logits = Tensor::randn(0f32, 3., (rows, vocab), &Device::Cpu)?;
        let tokens = (0..rows)
            .map(|i| ((i * 53) % vocab) as u32)
            .collect::<Vec<_>>();
        let codes = (0..n * vocab)
            .flat_map(|i| (((i * 104_729) % 65536) as u16).to_le_bytes())
            .collect::<Vec<_>>();
        let reference = LogitsReference {
            first_row: first,
            width: vocab,
            scales: vec![16.0 / 65535.0; n],
            floors: (0..n).map(|i| -18.0 - i as f32).collect(),
            codes,
        };
        let expected = divergence(&logits, &tokens, &reference)?;
        let scorer = ReferenceScorer::new(tokens.clone(), Some(reference), None);
        for (start, len) in [(0, 3), (3, 1), (4, 5), (9, 2)] {
            scorer.score(&logits.narrow(0, start, len)?)?;
        }
        let scored = scorer.finish().expect("every predicting row scored");
        let logprobs = inference_tensor::nn::ops::log_softmax(&logits, 1)?.to_vec2::<f32>()?;
        for (row, lp) in scored.logprobs.iter().enumerate() {
            assert!(
                (lp.unwrap() - logprobs[row][tokens[row + 1] as usize]).abs() < 1e-5,
                "row {row}"
            );
        }
        let got = scored.divergence.expect("a reference");
        assert_eq!(got.kld.len(), n);
        for i in 0..n {
            assert!(
                (got.kld[i] - expected.kld[i]).abs() < 1e-5 * (1. + expected.kld[i].abs()),
                "kld {i}"
            );
            assert_eq!(got.same_top[i], expected.same_top[i], "top {i}");
            assert!((got.reference_logprobs[i] - expected.reference_logprobs[i]).abs() < 1e-6);
        }
        Ok(())
    }

    // the fused host pass against the tensor-op divergence, on random logits and a random coded reference
    #[test]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn host_rows_score_as_the_tensor_ops() -> Result<()> {
        let (rows, vocab, first, n) = (9, 300, 3, 5);
        let logits = Tensor::randn(0f32, 3., (rows, vocab), &Device::Cpu)?;
        let tokens = (0..rows)
            .map(|i| ((i * 37) % vocab) as u32)
            .collect::<Vec<_>>();
        let codes = (0..n * vocab)
            .flat_map(|i| (((i * 7919) % 65536) as u16).to_le_bytes())
            .collect::<Vec<_>>();
        let reference = LogitsReference {
            first_row: first,
            width: vocab,
            scales: vec![16.0 / 65535.0; n],
            floors: (0..n).map(|i| -20.0 - i as f32).collect(),
            codes,
        };
        let expected = divergence(&logits, &tokens, &reference)?;
        let flat = logits
            .narrow(0, 0, rows - 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let host = score_rows_host(&flat, 0, vocab, &tokens, Some(&reference));
        let logprobs = inference_tensor::nn::ops::log_softmax(&logits, 1)?.to_vec2::<f32>()?;
        for (row, scored) in host.iter().enumerate() {
            let want = logprobs[row][tokens[row + 1] as usize];
            assert!((scored.logprob.unwrap() - want).abs() < 1e-4, "row {row}");
        }
        let covered = host
            .iter()
            .filter_map(|row| row.divergence)
            .collect::<Vec<_>>();
        assert_eq!(covered.len(), n);
        for (i, (kld, same, lp)) in covered.iter().enumerate() {
            assert!(
                (kld - expected.kld[i]).abs() < 1e-4 * (1. + expected.kld[i].abs()),
                "kld {i}"
            );
            assert_eq!(*same, expected.same_top[i], "top {i}");
            assert!(
                (lp - expected.reference_logprobs[i]).abs() < 1e-5,
                "reference logprob {i}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_tally_sums_chunks_of_any_length() -> Result<()> {
        let chunk = |kld: &[f32]| Divergence {
            kld: kld.to_vec(),
            same_top: kld.iter().map(|&k| k < 1.0).collect(),
            reference_logprobs: vec![-1.0; kld.len()],
        };
        let mut tally = KldTally::default();
        tally.add_chunk(chunk(&[0.0, 2.0, 4.0]), 6.0);
        tally.add_chunk(chunk(&[0.5]), 2.0);
        let score = tally.finish(Path::new("base"), 8)?;
        assert_eq!((score.positions, score.n_ctx), (4, 8));
        assert_eq!(score.chunk_klds, [2.0, 0.5]);
        assert_eq!(
            (score.kld, score.median, score.same_top),
            (1.625, 0.5, 50.0)
        );
        assert_eq!((score.ppl, score.base_ppl), (2f64.exp(), 1f64.exp()));
        assert!(KldTally::default().finish(Path::new("base"), 8).is_err());
        Ok(())
    }

    #[test]
    fn a_base_covers_whole_chunks_each_from_the_bos() -> Result<()> {
        let mut job = KldBaseJob {
            text: PathBuf::from("text"),
            n_ctx: 3,
            chunks: 40,
            output: PathBuf::from("base"),
        };
        let tokens = [9, 1, 2, 3, 4, 5, 6];
        assert_eq!(job.cut(&tokens)?, &tokens[..6]);
        assert_eq!(
            base_chunks(job.cut(&tokens)?, 3, Some(9)),
            [vec![9, 1, 2], vec![9, 4, 5]]
        );
        job.chunks = 1;
        assert_eq!(job.cut(&tokens)?, &tokens[..3]);
        job.n_ctx = 8;
        assert!(job.cut(&tokens).is_err());
        Ok(())
    }

    // a written base reads back as its tokens and each scored row's log-softmax, to the code's step
    #[test]
    fn written_base_reads_back_as_log_probs() -> Result<()> {
        let (n_ctx, vocab, chunks) = (8, 5, 2);
        let dir = tempfile::tempdir().map_err(inference_tensor::Error::wrap)?;
        let path = dir.path().join("base.kld");
        let tokens = (0u32..).take(n_ctx * chunks + 3).collect::<Vec<_>>();
        let rows = n_ctx - 1 - n_ctx / 2;
        let mut v = 0f32;
        let logits = (0..chunks * rows * vocab)
            .map(|_| {
                v = (v * 1.7 + 0.9) % 7.0;
                v - 3.5
            })
            .collect::<Vec<_>>();
        let mut writer = KldBaseWriter::create(&path, n_ctx, vocab, &tokens)?;
        for chunk in logits.chunks(rows * vocab) {
            writer.write_chunk(chunk)?;
        }
        writer.finish()?;
        let mut base = KldBase::open(&path)?;
        assert_eq!(
            (base.n_ctx, base.n_vocab, base.n_chunk),
            (n_ctx, vocab, chunks)
        );
        assert_eq!(base.tokens, tokens[..n_ctx * chunks]);
        for chunk in logits.chunks(rows * vocab) {
            let reference = base.next_chunk()?;
            for (r, row) in chunk.chunks(vocab).enumerate() {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max + row.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
                for (t, &v) in row.iter().enumerate() {
                    let at = 2 * (r * reference.width + t);
                    let code = u16::from_le_bytes([reference.codes[at], reference.codes[at + 1]]);
                    let logp = reference.scales[r] * f32::from(code) + reference.floors[r];
                    assert!(
                        (logp - (v - lse)).abs() < 1e-3,
                        "row {r} token {t}: {logp} vs {}",
                        v - lse
                    );
                }
            }
        }
        Ok(())
    }

    // llama-perplexity's own bases can hold such rows, and so can those written before the writer refused them
    #[test]
    fn a_base_that_is_not_finite_is_neither_written_nor_read() -> Result<()> {
        let vocab = 4;
        for row in [
            [f32::NAN; 4],
            [1.0, f32::NAN, 0.0, 0.0],
            [f32::INFINITY, 1.0, 0.0, 0.0],
            [f32::NEG_INFINITY; 4],
        ] {
            assert!(base_record(&row, vocab).is_err(), "{row:?}");
        }
        // a masked token is a finite record
        base_record(&[f32::NEG_INFINITY, 1.0, 0.0, 0.0], vocab)?;

        let dir = tempfile::tempdir().map_err(inference_tensor::Error::wrap)?;
        let path = dir.path().join("base.kld");
        let good = base_record(&[0.5, 1.0, 0.0, -2.0], vocab)?;
        for at in [0, 4] {
            let mut bad = good.clone();
            bad[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            // chunks of 6 tokens record rows 3 and 4
            let mut writer = KldBaseWriter::create(&path, 6, vocab, &[0; 12])?;
            for record in [&good, &good, &good, &bad] {
                writer.write_records(record)?;
            }
            writer.finish()?;
            let mut base = KldBase::open(&path)?;
            base.next_chunk()?;
            let error = base.next_chunk().expect_err("a NaN row").to_string();
            assert!(
                error.contains("base.kld") && error.contains("row 4"),
                "{error}"
            );
        }
        Ok(())
    }
}
