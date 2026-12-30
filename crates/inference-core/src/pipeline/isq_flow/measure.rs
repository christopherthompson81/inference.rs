//! Measurements over a model's activations, in place of serving it: each linear's input Hessian, and KL-divergence
//! bases scored or written. The model is on the host and its layers stream through a device one at a time, so it may
//! exceed the device; Hessians also collect over a model resident on its devices.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use inference_nn::logits_reference::{
    KldBase, KldBaseJob, KldBaseWriter, KldRun, KldScore, KldTally, base_chunks, decode_reference,
    divergence_decoded,
};
use inference_nn::model::{LayerStream, StreamedLayer};
use inference_nn::utils::memory_usage::MemoryUsage;
use inference_quant::gptaq::DriftMoments;
use inference_quant::{
    GgufMatMul, QuantMethod, QuantMethodConfig, ShardedVarBuilder, TrackedModule,
};
use inference_tensor::quantized::{GgmlDType, QStorage, QTensor};
use inference_tensor::{D, DType, Device, Tensor, profile};
use tracing::info;

use super::drive::{
    CalibrationCtx, CalibrationDrive, CalibrationRows, calibration_tokens, run_calibration,
};
use crate::pipeline::isq::{HessiansConfig, KldScoreConfig, LayersNotStreamed, MeasureConfig};

pub(super) const HEAD: &str = "lm_head";
pub(super) const TIED_EMBEDDING: &str = "embed_tokens";
/// The name the model's own scores go under, beside its candidates'.
pub const MODEL_RUN: &str = "model";
// linears exllamav3 keeps in full precision: a MoE layer's router and the GDN's b and a
const KEPT_DENSE: &[&str] = &[".gate", ".in_proj_b", ".in_proj_a", ".in_proj_ba"];
const SHARED_INPUTS: &[(&str, &[&str])] = &[
    ("qkv", &["q_proj", "k_proj", "v_proj"]),
    ("gate_up", &["gate_proj", "up_proj"]),
];
// chunks of base records read ahead of the device in a scoring run (254 MB each at a 248K vocab, 1K context)
const BASE_READ_AHEAD: usize = 2;
// read-ahead of the next layer's weights: the read size, and the gap below which neighbouring tensors read as one
const PREFETCH_CHUNK: usize = 8 << 20;
const PREFETCH_MERGE_GAP: u64 = 1 << 20;
// the Hessians one resident pass collects at once (f32 `[in, in]` per layer); more layers take more passes
const HESSIAN_PASS_BYTES: usize = 4 << 30;
// stacked experts whose per-expert Hessians would take more than this are written as one, their mean
const SPLIT_EXPERT_HESSIANS_BYTES: usize = 1 << 30;
const GATE_UP_PROJS: &[&str] = &["gate_proj", "up_proj", "gate_up_proj"];
const SHARED_EXPERT: &str = "shared_expert";
const GGUF_MAGIC: &[u8] = b"GGUF";
const GGUF_BLOCK: &str = "blk.";
// device memory a streamed run leaves beside its states: a layer and a candidate's, a batch's activations, the head
pub(super) const STATE_RESERVE_BYTES: usize = 6 << 30;
// chunks a plain streamed pass runs through a layer in one call
pub(super) const STREAM_BATCH_CHUNKS: usize = 8;
// set to a directory (with a twin), each layer's MoE input in the model and the twin is written there, row for row
const STREAM_ROUTER_DUMP_ENV: &str = "INFERENCE_STREAM_ROUTER_DUMP";
const ROUTER_INPUT_MODULE: &str = "mlp.shared_expert.gate_proj";
// diagnostics: a streamed run that collects nothing, records its final log-probabilities, or compares them with a record
const STREAM_SCORE_ONLY_ENV: &str = "INFERENCE_STREAM_SCORE_ONLY";
const STREAM_LOGITS_OUT_ENV: &str = "INFERENCE_STREAM_LOGITS_OUT";
const STREAM_LOGITS_REF_ENV: &str = "INFERENCE_STREAM_LOGITS_REF";
const LOGP_TENSOR: &str = "logp";

/// The files a model loaded from, which a streamed run reads layer by layer and an EXL3 write copies from.
pub(crate) struct CheckpointFiles<'a> {
    pub weights: &'a [PathBuf],
    #[cfg_attr(not(feature = "cuda"), expect(dead_code))]
    pub config: &'a PathBuf,
    pub overlays: Option<&'a MeasureOverlays>,
}

/// The checkpoints a streamed measurement reads beside the model's: a twin that runs beside it, or the candidates.
#[derive(Default)]
pub(crate) struct MeasureOverlays {
    pub twin: Option<ShardedVarBuilder>,
    pub candidates: Vec<StreamCandidate>,
    /// The model's GGUF, for a run that replaces its tensors as it goes.
    pub source: Option<GgufSource>,
}

/// A GGUF and how the model's weights bind to it.
pub(crate) struct GgufSource {
    pub archive: Arc<inference_quant::GgufArchive>,
    pub bindings: inference_quant::GgufBindingMap,
    pub dtype: DType,
}

impl GgufSource {
    /// The model's weights from `archive`, this one's or one with an overlay.
    pub fn weights(&self, archive: Arc<inference_quant::GgufArchive>) -> Result<ShardedVarBuilder> {
        let source = inference_quant::GgufWeightSource::new(archive, &self.bindings, self.dtype)?;
        Ok(Arc::new(source).sharded_var_builder(Device::Cpu))
    }
}

/// A variant of the model scored beside it: the model with some tensors replaced (an overlay), built from `weights`,
/// which touch the checkpoint layers in `layers`, the embedding (`embed`) or the head (`head`).
pub(crate) struct StreamCandidate {
    pub name: String,
    pub weights: ShardedVarBuilder,
    pub layers: std::collections::BTreeSet<usize>,
    pub embed: bool,
    pub head: bool,
}

/// Runs what `config` names over a loaded model. A streamed run (`ctx.stream_device`) of a model that does not stream
/// fails with [`LayersNotStreamed`].
pub(crate) fn measure(
    drive: &dyn CalibrationDrive,
    modules: &[TrackedModule],
    config: &MeasureConfig,
    source: &CheckpointFiles<'_>,
    ctx: &CalibrationCtx<'_>,
) -> Result<()> {
    let streaming = match ctx.stream_device {
        Some(device) => Streaming {
            stream: drive.layer_stream().ok_or(LayersNotStreamed)?,
            device,
            source,
        },
        None => {
            let MeasureConfig::Hessians(config) = config else {
                anyhow::bail!("only Hessians are collected over a model loaded whole");
            };
            return write_hessians_resident(
                drive,
                modules,
                config,
                hessian_column_order(source.weights)?,
                ctx,
            );
        }
    };
    match config {
        MeasureConfig::Hessians(config) => {
            if let (Some(twin), None) =
                (&config.twin, source.overlays.and_then(|o| o.twin.as_ref()))
            {
                anyhow::bail!(
                    "the twin `{}` runs beside a model loaded from GGUF",
                    twin.display()
                );
            }
            let chunks = calibration_tokens(&config.calibration_file, ctx)?
                .chunks(config.chunk_size)
                .map(|chunk| ctx.bos_tok_id.iter().chain(chunk).copied().collect())
                .collect();
            run_streamed(streaming, chunks, StreamedRun::Collect(config))
        }
        MeasureConfig::Score(config) => {
            if source.overlays.map_or(0, |o| o.candidates.len()) != config.candidates.len() {
                anyhow::bail!("candidates are scored over a model loaded from GGUF");
            }
            let mut chunks = Vec::new();
            let mut bases = Vec::with_capacity(config.bases.len());
            for path in &config.bases {
                let base = KldBase::open(path)?;
                let first = chunks.len();
                chunks.extend(base_chunks(&base.tokens, base.n_ctx, ctx.bos_tok_id));
                bases.push(ScoredBase {
                    path: path.clone(),
                    base,
                    chunks: first..chunks.len(),
                });
            }
            anyhow::ensure!(!chunks.is_empty(), "no KL divergence base to score against");
            run_streamed(streaming, chunks, StreamedRun::Score(&mut bases, config))
        }
        MeasureConfig::WriteBase(job) => write_kld_base(streaming, job, ctx),
        MeasureConfig::Quantize(config) => super::in_order::quantize(streaming, config, ctx),
    }
}

/// The text is tokenized with its special tokens (and the BOS before it where encoding adds one).
fn write_kld_base(
    streaming: Streaming<'_>,
    job: &KldBaseJob,
    ctx: &CalibrationCtx<'_>,
) -> Result<()> {
    // added tokens (a chat template's) match in the text either way; the template's own BOS stays out
    let text = calibration_tokens(&job.text, ctx)?;
    let tokens = ctx.bos_tok_id.into_iter().chain(text).collect::<Vec<_>>();
    let tokens = job.cut(&tokens)?;
    let chunks = base_chunks(tokens, job.n_ctx, ctx.bos_tok_id);
    let head = streaming.stream.head();
    let vocab = match head.weight_dims() {
        Some(dims) => dims[0],
        None => head.dequantize_w()?.dim(0)?,
    };
    let mut writer = KldBaseWriter::create(&job.output, job.n_ctx, vocab, tokens)?;
    let n_chunk = chunks.len();
    run_streamed(streaming, chunks, StreamedRun::WriteBase(&mut writer))?;
    writer.finish()?;
    info!(
        "Wrote a base of {n_chunk} chunks of {} tokens to `{}`.",
        job.n_ctx,
        job.output.display()
    );
    Ok(())
}

fn hessian_column_order(weights: &[PathBuf]) -> Result<crate::gguf_imatrix::HessianColumnOrder> {
    use std::io::Read;
    let Some(first) = weights.first() else {
        return Ok(crate::gguf_imatrix::HessianColumnOrder::Checkpoint);
    };
    let mut file = std::fs::File::open(first)?;
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_ok() && magic == GGUF_MAGIC {
        Ok(crate::gguf_imatrix::HessianColumnOrder::Gguf)
    } else {
        Ok(crate::gguf_imatrix::HessianColumnOrder::Checkpoint)
    }
}

// the layers collect in passes over the calibration text whose Hessians fit `HESSIAN_PASS_BYTES`
fn write_hessians_resident(
    drive: &dyn CalibrationDrive,
    modules: &[TrackedModule],
    config: &HessiansConfig,
    column_order: crate::gguf_imatrix::HessianColumnOrder,
    ctx: &CalibrationCtx<'_>,
) -> Result<()> {
    if config.twin.is_some() {
        anyhow::bail!(
            "a twin runs beside a streamed model, a layer of each at a time; drop `--resident`"
        );
    }
    let tokens = calibration_tokens(&config.calibration_file, ctx)?;
    std::fs::create_dir_all(&config.output)?;
    crate::gguf_imatrix::write_hessian_meta(&config.output, column_order)?;
    let group = modules.iter().filter(|m| encoded(m)).collect::<Vec<_>>();
    let dims = group
        .iter()
        .map(|m| weight_dims(m))
        .collect::<Result<Vec<_>>>()?;
    // of the linears outside the layers the head alone is collected: by its usual names, or the most outputs
    let outside = |i: usize| layer_of(&group[i].key).is_none();
    let named = |name: &str| (0..group.len()).find(|&i| outside(i) && group[i].key.ends_with(name));
    let widest = || {
        let outer = (0..group.len()).filter(|&i| outside(i));
        outer.max_by_key(|&i| dims[i][0])
    };
    let head = named(HEAD)
        .or_else(|| named(TIED_EMBEDDING))
        .or_else(widest);
    let head = |i: usize| head == Some(i);
    let ranks = dims.iter().map(Vec::len).collect::<Vec<_>>();
    let sources = hessian_sources(&group, &ranks, config.per_expert);
    let mut passes: Vec<Vec<usize>> = Vec::new();
    let mut bytes = 0;
    let collected = |i: usize| sources[i] == i && (head(i) || !outside(i));
    for (i, dims) in dims.iter().enumerate().filter(|&(i, _)| collected(i)) {
        let copies = if dims.len() == 3 { dims[0] } else { 1 };
        let in_dim = dims.last().context("a weight has a shape")?;
        let size = copies * in_dim * in_dim * DType::F32.size_in_bytes();
        if passes.is_empty() || bytes + size > HESSIAN_PASS_BYTES {
            passes.push(Vec::new());
            bytes = 0;
        }
        bytes += size;
        passes.last_mut().context("a pass was pushed")?.push(i);
    }
    info!(
        "Collecting Hessians for {} layers from `{}` ({} tokens) in {} pass(es).",
        group.len(),
        config.calibration_file.display(),
        tokens.len(),
        passes.len()
    );
    for pass in passes {
        for &i in &pass {
            group[i].ct.begin_track_hessian()?;
        }
        run_calibration(drive, &tokens, config.chunk_size, CalibrationRows::All, ctx)?;
        for source in pass {
            let Some(h) = take_hessian(group[source])? else {
                continue;
            };
            let h = h.to_device(&Device::Cpu)?;
            for (i, module) in group.iter().enumerate() {
                // a stack reading another's input (up beside gate) is found through it, not written again
                let follows = config.per_expert && i != source && h.rank() == 3;
                if sources[i] != source || follows {
                    continue;
                }
                // an embedding that recorded rows was multiplied as the tied head
                let key = if head(i) { HEAD } else { &module.key };
                match h.rank() {
                    3 => save_expert_hessians(&config.output, key, h.clone(), config.per_expert)?,
                    _ => save_hessian(&config.output, key, h.clone())?,
                }
            }
        }
    }
    info!("Wrote the Hessians to `{}`.", config.output.display());
    Ok(())
}

// the layer a module belongs to, so layers run in order and the rest (the head) after them
pub(super) fn layer_of(key: &str) -> Option<usize> {
    key.split('.').find_map(|part| part.parse().ok())
}

// a shard's bytes `[start, end)`
pub(super) type Run = (PathBuf, u64, u64);

// a GGUF tensor's layer, from its `blk.<n>.` name
fn gguf_layer_of(name: &str) -> Option<usize> {
    name.strip_prefix(GGUF_BLOCK)?
        .split('.')
        .next()?
        .parse()
        .ok()
}

// the file runs streamed layer `layer` reads, taken out of `ranges`
pub(super) fn take_ranges(
    ranges: &mut BTreeMap<usize, Vec<Run>>,
    stream: &dyn LayerStream,
    layer: usize,
) -> Option<Vec<Run>> {
    if layer >= stream.num_layers() {
        return None;
    }
    let runs = stream
        .checkpoint_layers(layer)
        .iter()
        .filter_map(|l| ranges.remove(l))
        .flatten()
        .collect::<Vec<_>>();
    (!runs.is_empty()).then_some(runs)
}

// each layer's tensor bytes in the source shards (safetensors or GGUF), as runs with near neighbours merged
pub(super) fn layer_ranges(weights: &[PathBuf]) -> Result<BTreeMap<usize, Vec<Run>>> {
    use std::io::Read;
    let mut layers: BTreeMap<usize, Vec<Run>> = BTreeMap::new();
    let mut ggufs = Vec::new();
    for path in weights {
        let mut file = std::fs::File::open(path)?;
        let mut len = [0u8; 8];
        file.read_exact(&mut len)?;
        if len.starts_with(GGUF_MAGIC) {
            ggufs.push(path);
            continue;
        }
        let len = u64::from_le_bytes(len);
        let mut header = vec![0u8; usize::try_from(len)?];
        file.read_exact(&mut header)?;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)?;
        let base = 8 + len;
        for (name, info) in &header {
            let (Some(layer), Some([start, end])) = (
                layer_of(name),
                info.get("data_offsets")
                    .and_then(|o| serde_json::from_value::<[u64; 2]>(o.clone()).ok()),
            ) else {
                continue;
            };
            layers
                .entry(layer)
                .or_default()
                .push((path.clone(), base + start, base + end));
        }
    }
    // together, since a split file's shards do not open alone
    if !ggufs.is_empty() {
        for archive in inference_quant::GgufArchive::open_components(ggufs)? {
            for (name, info) in archive.tensors() {
                if let (Some(layer), Some(range)) = (gguf_layer_of(name), info.data_range()) {
                    layers.entry(layer).or_default().push((
                        archive.shards()[info.shard_index()].path().to_path_buf(),
                        range.start as u64,
                        range.end as u64,
                    ));
                }
            }
        }
    }
    for runs in layers.values_mut() {
        runs.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
        let mut merged: Vec<Run> = Vec::with_capacity(runs.len());
        for (path, start, end) in runs.drain(..) {
            match merged.last_mut() {
                Some(last) if last.0 == path && start <= last.2 + PREFETCH_MERGE_GAP => {
                    last.2 = last.2.max(end);
                }
                _ => merged.push((path, start, end)),
            }
        }
        *runs = merged;
    }
    Ok(layers)
}

// reads `runs` so their pages are cached when the layer builds from the mapped shards; a failure only loses the hint
pub(super) fn prefetch(runs: Vec<Run>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buf = vec![0u8; PREFETCH_CHUNK];
        for (path, start, end) in runs {
            if let Err(e) = read_run(&path, start, end, &mut buf) {
                tracing::debug!("reading ahead `{}` failed: {e}", path.display());
                return;
            }
        }
    })
}

fn read_run(path: &Path, start: u64, end: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    file.seek(SeekFrom::Start(start))?;
    let mut left = end - start;
    while left > 0 {
        let n = usize::try_from(left).map_or(buf.len(), |l| l.min(buf.len()));
        file.read_exact(&mut buf[..n])?;
        left -= n as u64;
    }
    Ok(())
}

// the linears of a standard decoder layer that read one input, so collect one Hessian: q/k/v, and gate/up (of the
// dense MLP, the shared expert and the stacked experts alike, whose rows route the same)
pub(super) fn shared_input(key: &str) -> Option<String> {
    let (parent, proj) = key.rsplit_once('.')?;
    let group = SHARED_INPUTS
        .iter()
        .find(|(_, projs)| projs.contains(&proj))?
        .0;
    Some(format!("{parent}.{group}"))
}

// whether exllamav3's converter encodes the linear, which is when its Hessian is wanted
pub(super) fn encoded(module: &TrackedModule) -> bool {
    !KEPT_DENSE.iter().any(|k| module.key.ends_with(k))
}

// the Hessian `module` collected, or `None` when no row reached it (an embedding read only by lookup)
pub(super) fn take_hessian(module: &TrackedModule) -> Result<Option<Tensor>> {
    if module
        .ct
        .stats_snapshot()
        .is_some_and(|(_, rows)| rows == 0)
    {
        let _ = module.ct.end_track_stats();
        return Ok(None);
    }
    Ok(Some(
        module
            .ct
            .end_track_stats()
            .map_err(|e| anyhow::anyhow!("`{}`: {e}", module.key))?,
    ))
}

// a module's weight shape (`[E, out, in]` for stacked experts)
pub(super) fn weight_dims(module: &TrackedModule) -> Result<Vec<usize>> {
    let layer = module.ct.resolve()?;
    // a quantized GGUF source's layers hold their blocks (collecting from a quantized model's activations)
    layer
        .unquant_weight_bias()
        .map(|(w, _)| w.dims().to_vec())
        .or_else(|| layer.get_qtensor().map(|q| q.shape().dims().to_vec()))
        .or_else(|| layer.weight_dims())
        .with_context(|| format!("`{}` holds no weight", module.key))
}

// where each module of `group` takes its Hessian: from itself, the first reading the same input, or (stacked gate and
// up experts, unless `per_expert`) the shared expert of its layer
fn hessian_sources(group: &[&TrackedModule], ranks: &[usize], per_expert: bool) -> Vec<usize> {
    let gate_up = |m: &TrackedModule| {
        let proj = m.key.rsplit_once('.').map_or("", |(_, proj)| proj);
        GATE_UP_PROJS.contains(&proj)
    };
    let mut shared = HashMap::new();
    for (i, (m, &rank)) in group.iter().zip(ranks).enumerate() {
        if rank == 2 && !per_expert && m.key.contains(SHARED_EXPERT) && gate_up(m) {
            shared.entry(layer_of(&m.key)).or_insert(i);
        }
    }
    let mut first = HashMap::new();
    let sources = group.iter().zip(ranks).enumerate();
    sources
        .map(|(i, (m, &rank))| match shared.get(&layer_of(&m.key)) {
            Some(&shared) if rank == 3 && gate_up(m) => shared,
            _ => match shared_input(&m.key) {
                Some(input) => *first.entry(input).or_insert(i),
                None => i,
            },
        })
        .collect()
}

// a Hessian written as `<key>.safetensors` holding `hin`, exllamav3's `--hessians` layout
fn save_hessian(dir: &Path, key: &str, h: Tensor) -> Result<()> {
    inference_tensor::safetensors::save(
        &HashMap::from([(crate::gguf_imatrix::HESSIAN_TENSOR.to_string(), h)]),
        dir.join(format!("{key}.safetensors")),
    )?;
    Ok(())
}

// GPTAQ's statistics as `<key>.safetensors`: the twin's Hessian `hin` and the cross moment `dxx`
fn save_hessian_pair(dir: &Path, key: &str, h: Tensor, cross: Tensor) -> Result<()> {
    inference_tensor::safetensors::save(
        &HashMap::from([
            (crate::gguf_imatrix::HESSIAN_TENSOR.to_string(), h),
            (crate::gguf_imatrix::CROSS_TENSOR.to_string(), cross),
        ]),
        dir.join(format!("{key}.safetensors")),
    )?;
    Ok(())
}

// one dense input's GPTAQ statistics over the chunks: `X_q^T X_q` and `(X_fp - X_q)^T X_q`, `X_fp` the model's
// inputs to the linear and `X_q` the twin's, row for row (the twin routed as the model)
struct Gptaq {
    index: usize,
    model: TrackedModule,
    twin: TrackedModule,
    moments: Option<DriftMoments>,
}

impl Gptaq {
    // this chunk's inputs of both, taken and folded in
    fn add_chunk(&mut self) -> Result<()> {
        let model = self.model.ct.take_captured_inputs()?;
        let twin = self.twin.ct.take_captured_inputs()?;
        if model.len() != twin.len() {
            anyhow::bail!(
                "`{}`: {} inputs in the model against {} in the twin",
                self.model.key,
                model.len(),
                twin.len()
            );
        }
        for (xf, xq) in model.iter().zip(&twin) {
            add_moments(&mut self.moments, DriftMoments::of(xf, xq)?)?;
        }
        Ok(())
    }

    // both over the rows, on the host
    fn finish(self) -> Result<Option<(Tensor, Tensor)>> {
        Ok(self.moments.map(|moments| moments.a_row()).transpose()?)
    }
}

pub(super) fn add_moments(sum: &mut Option<DriftMoments>, moments: DriftMoments) -> Result<()> {
    *sum = Some(match sum.take() {
        Some(sum) => sum.sum(&moments)?,
        None => moments,
    });
    Ok(())
}

// a Hessian as its packed upper triangle (row-major, `i <= j`): exact at half the bytes, where bf16's rounding left
// rank-deficient expert Hessians indefinite past GPTQ's damping
fn save_upper_hessian(dir: &Path, key: &str, h: &Tensor) -> Result<()> {
    let n = h.dim(0)?;
    let full = h.flatten_all()?.to_vec1::<f32>()?;
    let upper = (0..n)
        .flat_map(|i| full[i * n + i..(i + 1) * n].iter().copied())
        .collect::<Vec<_>>();
    let len = upper.len();
    inference_tensor::safetensors::save(
        &HashMap::from([(
            crate::gguf_imatrix::HESSIAN_UPPER_TENSOR.to_string(),
            Tensor::from_vec(upper, len, &Device::Cpu)?,
        )]),
        dir.join(format!("{key}.safetensors")),
    )?;
    Ok(())
}

// a stacked projection's per-expert Hessians `[E, in, in]`: each as `<experts>.<e>.<proj>` (packed upper triangles
// when `each` keeps stacks past SPLIT_EXPERT_HESSIANS_BYTES whole), or, past that, their mean under the stack's own key
fn save_expert_hessians(dir: &Path, key: &str, h: Tensor, each: bool) -> Result<()> {
    let large = h.elem_count() * 4 > SPLIT_EXPERT_HESSIANS_BYTES;
    if large && !each {
        return save_hessian(dir, key, h.mean(0)?);
    }
    let (experts, proj) = key
        .rsplit_once('.')
        .with_context(|| format!("`{key}` names no projection"))?;
    for e in 0..h.dim(0)? {
        let key = format!("{experts}.{e}.{proj}");
        if large {
            save_upper_hessian(dir, &key, &h.get(e)?.to_device(&Device::Cpu)?)?;
        } else {
            save_hessian(dir, &key, h.get(e)?)?;
        }
    }
    Ok(())
}

// one linear's statistics for the background writer, on the host: a stack's per-expert Hessians, a Hessian, or GPTAQ's
// pair
enum SaveJob {
    Experts(String, Tensor),
    Single(String, Tensor),
    Pair(String, Tensor, Tensor),
}

impl SaveJob {
    fn save(self, dir: &Path, each: bool) -> Result<()> {
        match self {
            Self::Experts(key, h) => save_expert_hessians(dir, &key, h, each),
            Self::Single(key, h) => save_hessian(dir, &key, h),
            Self::Pair(key, h, cross) => save_hessian_pair(dir, &key, h, cross),
        }
    }
}

fn join_writer(writer: std::thread::JoinHandle<Result<()>>) -> Result<()> {
    writer
        .join()
        .map_err(|_| anyhow::anyhow!("the Hessian writer panicked"))?
}

// `states` run through `layer`, chunks of one length up to `STREAM_BATCH_CHUNKS` to a call, left on the GPU when
// `resident` (else brought back to the host)
fn forward_batched(
    layer: &dyn StreamedLayer,
    states: &[Tensor],
    chunks: &[Vec<u32>],
    gpu: &Device,
    resident: bool,
) -> Result<Vec<Tensor>> {
    let mut out = Vec::with_capacity(states.len());
    let mut i = 0;
    while i < states.len() {
        let dims = states[i].dims();
        let mut j = i + 1;
        while j < states.len() && j - i < STREAM_BATCH_CHUNKS && states[j].dims() == dims {
            j += 1;
        }
        let xs = Tensor::cat(
            &states[i..j]
                .iter()
                .map(|s| s.to_device(gpu))
                .collect::<inference_tensor::Result<Vec<_>>>()?,
            0,
        )?;
        let tokens = chunks[i..j].iter().map(Vec::as_slice).collect::<Vec<_>>();
        let ys = layer.forward_tokens(&xs, &tokens)?;
        // the next layer builds on another thread's stream, which reuses only frees that have completed: unsynced,
        // the batches queued ahead keep theirs pending and the pool grows past the device (Cascade-3's 480 chunks)
        gpu.synchronize()?;
        for k in 0..j - i {
            let y = ys.narrow(0, k, 1)?;
            out.push(if resident {
                y
            } else {
                y.to_device(&Device::Cpu)?
            });
        }
        i = j;
    }
    Ok(out)
}

// what a streamed run does with the states: collect each linear's Hessian into a directory, score the final logits
// against a KL-divergence base, or write them as a new one
enum StreamedRun<'a> {
    Collect(&'a HessiansConfig),
    Score(&'a mut [ScoredBase], &'a KldScoreConfig),
    WriteBase(&'a mut KldBaseWriter),
}

// a base to score and the run's chunks that are its own
struct ScoredBase {
    path: PathBuf,
    base: KldBase,
    chunks: std::ops::Range<usize>,
}

// where a streamed run reads and runs its layers
#[derive(Clone, Copy)]
pub(super) struct Streaming<'a> {
    pub stream: &'a dyn LayerStream,
    pub device: &'a Device,
    pub source: &'a CheckpointFiles<'a>,
}

fn run_streamed(
    streaming: Streaming<'_>,
    chunks: Vec<Vec<u32>>,
    mut run: StreamedRun<'_>,
) -> Result<()> {
    let Streaming {
        stream,
        device: gpu,
        source,
    } = streaming;
    let _pool = crate::retain_memory_pool(gpu);
    let collect = match &run {
        StreamedRun::Collect(config) => {
            std::fs::create_dir_all(&config.output)?;
            crate::gguf_imatrix::write_hessian_meta(
                &config.output,
                hessian_column_order(source.weights)?,
            )?;
            Some(*config)
        }
        StreamedRun::Score(..) | StreamedRun::WriteBase(_) => None,
    };
    let dir = collect.map(|config| config.output.as_path());
    let each = collect.is_some_and(|config| config.per_expert);
    // a scoring run collects nothing, so the experts take the engine's kernels instead of the collecting gather path
    let score_only = dir.is_none() || std::env::var_os(STREAM_SCORE_ONLY_ENV).is_some();
    let mut ranges = layer_ranges(source.weights)?;
    let mut states = Vec::new();
    for ids in &chunks {
        states.push(stream.embed(&Tensor::new(ids.as_slice(), &Device::Cpu)?.unsqueeze(0)?)?);
    }
    let layers = stream.num_layers();
    // each candidate shares the model's states until its embedding or a layer it replaces sets its own apart
    let no_overlays = MeasureOverlays::default();
    let MeasureOverlays {
        twin, candidates, ..
    } = source.overlays.unwrap_or(&no_overlays);
    // the states stay on the GPU when they fit beside a layer, so they never cross the bus
    let state_bytes: usize = states
        .iter()
        .map(|s| s.elem_count() * s.dtype().size_in_bytes())
        .sum();
    let resident = gpu.is_cpu()
        || state_bytes * (1 + candidates.len())
            <= MemoryUsage
                .query(gpu)?
                .available()
                .saturating_sub(STATE_RESERVE_BYTES);
    if resident {
        states = states
            .iter()
            .map(|s| s.to_device(gpu))
            .collect::<inference_tensor::Result<_>>()?;
    }
    info!(
        "Streaming {layers} layers through {:?}, {} chunks of states on {}.",
        gpu.location(),
        states.len(),
        if resident { "it" } else { "the host" }
    );
    // the twin runs its own states beside: each of its layers on the states its layers before gave, routed as the
    // model's own layer routed unless it takes its own routes
    let free_routes = collect.is_some_and(|config| config.twin_free_routes);
    let mut twin_states = twin.as_ref().map(|_| states.clone());
    let mut candidate_states = candidates
        .iter()
        .map(|candidate| -> Result<Option<Vec<Tensor>>> {
            if !candidate.embed {
                return Ok(None);
            }
            let ids = chunks
                .iter()
                .map(|ids| Tensor::new(ids.as_slice(), &Device::Cpu)?.unsqueeze(0))
                .collect::<inference_tensor::Result<Vec<_>>>()?;
            stream
                .embed_from(&ids, &candidate.weights)?
                .into_iter()
                .map(|state| {
                    Ok(if resident {
                        state.to_device(gpu)?
                    } else {
                        state
                    })
                })
                .collect::<Result<Vec<_>>>()
                .map(Some)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut ahead: Option<std::thread::JoinHandle<()>> = None;
    let mut writing: Option<std::thread::JoinHandle<Result<()>>> = None;
    // the next layer builds on a thread while this one runs; a twin or candidates build beside it on the same trackers
    let build_ahead = twin.is_none() && candidates.is_empty();
    let read_offset = if build_ahead { 2 } else { 1 };
    std::thread::scope(|scope| -> Result<()> {
        let mut next: Option<
            std::thread::ScopedJoinHandle<'_, inference_tensor::Result<Box<dyn StreamedLayer>>>,
        > = None;
        for layer_idx in 0..layers {
            let start = std::time::Instant::now();
            if let Some(reading) = ahead.take() {
                let _span = profile::span("stream.read_wait", None);
                let _ = reading.join();
            }
            ahead = take_ranges(&mut ranges, stream, layer_idx + read_offset).map(prefetch);
            let span = profile::span("stream.build", Some(gpu));
            let layer = match next.take() {
                Some(building) => building
                    .join()
                    .map_err(|_| anyhow::anyhow!("the layer builder panicked"))??,
                None => stream.build_layer(layer_idx, gpu)?,
            };
            drop(span);
            if build_ahead && layer_idx + 1 < layers {
                // the load's capture settings are thread-local
                let isq = inference_quant::get_immediate_isq();
                next = Some(scope.spawn(move || {
                    inference_quant::set_immediate_isq_params(isq);
                    let layer = stream.build_layer(layer_idx + 1, gpu)?;
                    // its uploads ran on this thread's stream
                    gpu.synchronize()?;
                    Ok(layer)
                }));
            }
            let twin_layer = twin
                .as_ref()
                .map(|weights| stream.build_layer_from(layer_idx, gpu, weights))
                .transpose()?;
            let group = layer
                .modules()
                .iter()
                .filter(|m| encoded(m))
                .collect::<Vec<_>>();
            let ranks = group
                .iter()
                .map(|m| Ok(weight_dims(m)?.len()))
                .collect::<Result<Vec<_>>>()?;
            let sources = hessian_sources(&group, &ranks, each);
            // with a twin a collection pairs each dense input of the two (GPTAQ's statistics): the twin's own Hessian,
            // and its inputs' cross moment with the drift from the model's
            let dump_dir = std::env::var_os(STREAM_ROUTER_DUMP_ENV);
            let gptaq = twin_layer.is_some() && dir.is_some() && dump_dir.is_none();
            let mut pairs = Vec::new();
            if let (true, Some(twin_layer)) = (gptaq, &twin_layer) {
                for (i, module) in group.iter().enumerate() {
                    if sources[i] != i || ranks[i] != 2 {
                        continue;
                    }
                    let Some(twin) = twin_layer.modules().iter().find(|m| m.key == module.key)
                    else {
                        continue;
                    };
                    module.ct.begin_capture_inputs()?;
                    twin.ct.begin_capture_inputs()?;
                    pairs.push(Gptaq {
                        index: i,
                        model: (*module).clone(),
                        twin: twin.clone(),
                        moments: None,
                    });
                }
            }
            let mut router_dump =
                dump_dir
                    .zip(twin_layer.as_ref())
                    .and_then(|(dir, twin_layer)| {
                        let model = group
                            .iter()
                            .find(|m| m.key.ends_with(ROUTER_INPUT_MODULE))?;
                        let twin = twin_layer.modules().iter().find(|m| m.key == model.key)?;
                        Some((
                            PathBuf::from(dir),
                            (*model).clone(),
                            twin.clone(),
                            Vec::new(),
                            Vec::new(),
                        ))
                    });
            if let Some((_, model, twin, _, _)) = &router_dump {
                model.ct.begin_capture_inputs()?;
                twin.ct.begin_capture_inputs()?;
            }
            for (i, module) in group.iter().enumerate() {
                if sources[i] == i && !score_only && !gptaq && router_dump.is_none() {
                    module.ct.begin_track_hessian()?;
                }
            }
            let forward_span = profile::span("stream.forward", Some(gpu));
            let before = (!candidates.is_empty()).then(|| states.clone());
            // one pass collects the Hessians and runs the states on (the layer as loaded, so no second pass is needed);
            // a plain pass batches chunks of one length, which the MoE's per-call costs (a launch per expert)
            // dominate. Batching moves the BF16 sums, so a base is written and scored batched alike
            let batched = twin_layer.is_none() && pairs.is_empty() && router_dump.is_none();
            if batched {
                states = forward_batched(&*layer, &states, &chunks, gpu, resident)?;
            }
            for (i, state) in states.iter_mut().enumerate().filter(|_| !batched) {
                if twin_layer.is_some() && !free_routes {
                    inference_nn::ops::record_routes();
                }
                let next = layer.forward_tokens(&state.to_device(gpu)?, &[&chunks[i]])?;
                *state = if resident {
                    next
                } else {
                    next.to_device(&Device::Cpu)?
                };
                if let (Some(twin_layer), Some(twin_states)) = (&twin_layer, &mut twin_states) {
                    if !free_routes {
                        inference_nn::ops::replay_routes(inference_nn::ops::take_recorded_routes());
                    }
                    let twin_state = &mut twin_states[i];
                    let next =
                        twin_layer.forward_tokens(&twin_state.to_device(gpu)?, &[&chunks[i]]);
                    inference_nn::ops::stop_replaying_routes();
                    *twin_state = if resident {
                        next?
                    } else {
                        next?.to_device(&Device::Cpu)?
                    };
                }
                for pair in &mut pairs {
                    pair.add_chunk()?;
                }
                if let Some((_, model, twin, xf, xq)) = &mut router_dump {
                    for x in model.ct.take_captured_inputs()? {
                        xf.push(x.to_dtype(DType::BF16)?.to_device(&Device::Cpu)?);
                    }
                    for x in twin.ct.take_captured_inputs()? {
                        xq.push(x.to_dtype(DType::BF16)?.to_device(&Device::Cpu)?);
                    }
                }
            }
            let dumping = router_dump.is_some();
            if let Some((dir, _, _, xf, xq)) = router_dump {
                std::fs::create_dir_all(&dir)?;
                inference_tensor::safetensors::save(
                    &HashMap::from([
                        ("xf".to_string(), Tensor::cat(&xf, 0)?),
                        ("xq".to_string(), Tensor::cat(&xq, 0)?),
                    ]),
                    dir.join(format!("layer{layer_idx}.safetensors")),
                )?;
            }
            // a candidate names checkpoint layers (`blk.N`), which a streamed layer may fuse several of
            let read = stream.checkpoint_layers(layer_idx);
            let replaces =
                |candidate: &StreamCandidate| read.iter().any(|l| candidate.layers.contains(l));
            // each candidate replacing this layer builds on a thread while the one before it runs
            let mut builds = candidates
                .iter()
                .filter(|candidate| replaces(candidate))
                .map(|candidate| {
                    let isq = inference_quant::get_immediate_isq();
                    move || {
                        inference_quant::set_immediate_isq_params(isq);
                        let layer = stream.build_layer_from(layer_idx, gpu, &candidate.weights)?;
                        gpu.synchronize()?;
                        Ok(layer)
                    }
                })
                .collect::<std::collections::VecDeque<_>>();
            let mut building = builds.pop_front().map(|build| scope.spawn(build));
            for (candidate, own_states) in candidates.iter().zip(&mut candidate_states) {
                let replaced = replaces(candidate);
                let input = match own_states.take() {
                    Some(own) => own,
                    None if replaced => before.clone().context("the states before the layer")?,
                    None => continue,
                };
                let own_layer = match replaced {
                    true => {
                        let _span = profile::span("stream.candidate_build", None);
                        let built: inference_tensor::Result<Box<dyn StreamedLayer>> = building
                            .take()
                            .context("a candidate's layer build")?
                            .join()
                            .map_err(|_| anyhow::anyhow!("a candidate's layer builder panicked"))?;
                        building = builds.pop_front().map(|build| scope.spawn(build));
                        Some(built?)
                    }
                    false => None,
                };
                let run_layer = own_layer.as_deref().unwrap_or(&*layer);
                *own_states = Some(forward_batched(run_layer, &input, &chunks, gpu, resident)?);
            }
            drop(forward_span);
            let hessians_span = profile::span("stream.hessians", Some(gpu));
            let mut hessians = vec![None; group.len()];
            let mut crosses = vec![None; group.len()];
            for (i, module) in group.iter().enumerate() {
                if sources[i] == i && !score_only && !gptaq && !dumping {
                    hessians[i] = take_hessian(module)?
                        .map(|h| h.to_device(&Device::Cpu))
                        .transpose()?;
                }
            }
            for pair in pairs {
                let index = pair.index;
                if let Some((h, cross)) = pair.finish()? {
                    hessians[index] = Some(h);
                    crosses[index] = Some(cross);
                }
            }
            let mut jobs = Vec::new();
            for (i, module) in group.iter().enumerate() {
                let (Some(h), Some(_)) = (&hessians[sources[i]], dir) else {
                    continue;
                };
                let h = h.to_device(&Device::Cpu)?;
                jobs.push(match h.rank() {
                    // a stack reading another's input (up beside gate) is found through it, not written again
                    3 if each && sources[i] != i => continue,
                    3 => SaveJob::Experts(module.key.clone(), h),
                    _ => match &crosses[sources[i]] {
                        Some(cross) => {
                            SaveJob::Pair(module.key.clone(), h, cross.to_device(&Device::Cpu)?)
                        }
                        None => SaveJob::Single(module.key.clone(), h),
                    },
                });
            }
            // the files written beside the next layer's work, one layer's at a time
            if let Some(previous) = writing.take() {
                join_writer(previous)?;
            }
            if let Some(dir) = dir {
                let dir = dir.to_path_buf();
                writing = Some(std::thread::spawn(move || {
                    jobs.into_iter().try_for_each(|job| job.save(&dir, each))
                }));
            }
            drop(hessians_span);
            drop(group);
            drop(layer);
            info!(
                "Layer {}/{layers} in {:.1}s.",
                layer_idx + 1,
                start.elapsed().as_secs_f32()
            );
        }
        Ok(())
    })?;
    if let Some(previous) = writing.take() {
        join_writer(previous)?;
    }
    match &mut run {
        StreamedRun::Collect(config) => {
            // the head reads the final norm's width, which a hyper-connection mixer narrows from the states'
            let mut hessian: Option<Tensor> = None;
            let mut rows = 0;
            for state in &states {
                let xs = stream
                    .final_norm(&state.to_device(gpu)?)?
                    .to_device(gpu)?
                    .to_dtype(DType::F32)?;
                let xs = xs.reshape(((), xs.dim(xs.rank() - 1)?))?;
                rows += xs.dim(0)?;
                let moment = xs.t()?.matmul(&xs)?;
                hessian = Some(match hessian {
                    Some(sum) => (sum + moment)?,
                    None => moment,
                });
            }
            let hessian =
                (hessian.context("no calibration states")? / f64::from(u32::try_from(rows)?))?;
            save_hessian(&config.output, HEAD, hessian.to_device(&Device::Cpu)?)?;
            info!("Wrote the Hessians to `{}`.", config.output.display());
        }
        StreamedRun::Score(bases, config) => {
            let mut runs = vec![ScoredRun {
                name: MODEL_RUN.to_string(),
                states: &states,
                head: None,
            }];
            for (candidate, own) in candidates.iter().zip(&candidate_states) {
                runs.push(ScoredRun {
                    name: candidate.name.clone(),
                    states: own.as_deref().unwrap_or(&states),
                    head: candidate
                        .head
                        .then(|| stream.head_from(gpu, &candidate.weights))
                        .transpose()?,
                });
            }
            let _span = profile::span("stream.score", Some(gpu));
            let mut scored = runs
                .iter()
                .map(|run| KldRun {
                    name: run.name.clone(),
                    scores: Vec::new(),
                })
                .collect::<Vec<_>>();
            for base in bases.iter_mut() {
                let scores = score_states(stream, &runs, &chunks, base, gpu)?;
                for (run, score) in scored.iter_mut().zip(scores) {
                    run.scores.push(score);
                }
            }
            report_kld_runs(&scored, config.scores_out.as_deref())?;
        }
        StreamedRun::WriteBase(writer) => {
            let _span = profile::span("stream.write_base", Some(gpu));
            write_base_states(stream, &states, &chunks, writer, gpu)?
        }
    }
    if let Some(path) = std::env::var_os(STREAM_LOGITS_OUT_ENV) {
        stream_logits(stream, &states, gpu, LogitsUse::Record(Path::new(&path)))?;
    }
    if let Some(path) = std::env::var_os(STREAM_LOGITS_REF_ENV) {
        stream_logits(stream, &states, gpu, LogitsUse::Compare(Path::new(&path)))?;
    }
    Ok(())
}

// the output head on the streaming device: a chunk's logits from its final states
struct Head {
    weight: HeadWeight,
    vocab: usize,
    device: Device,
    dtype: DType,
}

enum HeadWeight {
    // `(hidden, vocab)`
    Dense(Tensor, Option<Tensor>),
    // a quantized head runs the kernel that serves it, whose activations round too
    Quantized(GgufMatMul),
}

impl Head {
    fn new(head: &Arc<dyn QuantMethod>, gpu: &Device, dtype: DType) -> Result<Self> {
        let on = |weight, vocab| Self {
            weight,
            vocab,
            device: gpu.clone(),
            dtype,
        };
        // a zero input leaves the bias alone
        let own_bias = || -> Result<Option<Tensor>> {
            if !head.has_bias() {
                return Ok(None);
            }
            let (_, hidden) = head.dequantize_w()?.dims2()?;
            let (dtype, device) = head.dtype_and_device();
            let zero = Tensor::zeros((1, hidden), dtype, &device)?;
            Ok(Some(head.forward(&zero)?.flatten_all()?))
        };
        let place = |t: Tensor| t.to_dtype(dtype)?.to_device(gpu);
        let (weight, bias) = match head.get_qtensor() {
            Some(q) => {
                let storage = QStorage::from_data(q.data()?, gpu, q.dtype())?;
                let q = QTensor::new(storage, q.shape())?;
                if !matches!(q.dtype(), GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16) {
                    let vocab = q.shape().dims2()?.0;
                    let q = GgufMatMul::new(QuantMethodConfig::Gguf {
                        q_weight: Arc::new(q),
                        b: own_bias()?.map(place).transpose()?,
                    })?;
                    return Ok(on(HeadWeight::Quantized(q), vocab));
                }
                (q.dequantize(gpu)?, own_bias()?)
            }
            None => match head.unquant_weight_bias() {
                Some((weight, bias)) => (weight, bias),
                None => (head.dequantize_w()?, own_bias()?),
            },
        };
        let (weight, bias) = (place(weight)?.t()?, bias.map(place).transpose()?);
        let vocab = weight.dim(1)?;
        Ok(on(HeadWeight::Dense(weight, bias), vocab))
    }

    // `(tokens, vocab)` in f32 for the final `state` of one chunk, over the rows `rows` alone
    fn logits(
        &self,
        stream: &dyn LayerStream,
        state: &Tensor,
        rows: std::ops::Range<usize>,
    ) -> Result<Tensor> {
        let xs = stream
            .final_norm(&state.to_device(&self.device)?)?
            .to_device(&self.device)?
            .to_dtype(self.dtype)?
            .squeeze(0)?
            .narrow(0, rows.start, rows.len())?;
        let logits = match &self.weight {
            HeadWeight::Dense(weight, Some(bias)) => xs.matmul(weight)?.broadcast_add(bias)?,
            HeadWeight::Dense(weight, None) => xs.matmul(weight)?,
            HeadWeight::Quantized(head) => head.forward(&xs.unsqueeze(0)?)?.squeeze(0)?,
        };
        Ok(stream.finish_logits(logits.to_dtype(DType::F32)?)?)
    }
}

// the precision the head runs in: the final norm's, half floats as BF16
fn head_dtype(stream: &dyn LayerStream, state: &Tensor) -> Result<DType> {
    let normed = stream.final_norm(&state.narrow(1, 0, 1)?)?;
    Ok(match normed.dtype() {
        DType::F32 => DType::F32,
        _ => DType::BF16,
    })
}

// each chunk's final logits over its second half (llama-perplexity's scored rows) into the base
fn write_base_states(
    stream: &dyn LayerStream,
    states: &[Tensor],
    chunks: &[Vec<u32>],
    writer: &mut KldBaseWriter,
    gpu: &Device,
) -> Result<()> {
    let dtype = head_dtype(stream, states.first().context("no chunks")?)?;
    let head = Head::new(&stream.head(), gpu, dtype)?;
    for (state, tokens) in states.iter().zip(chunks) {
        let logits = head.logits(stream, state, tokens.len() / 2..tokens.len() - 1)?;
        writer.write_chunk(&logits.flatten_all()?.to_vec1::<f32>()?)?;
    }
    Ok(())
}

// each run's final logits against the base's records chunk by chunk, reported as llama-perplexity's KLD summary
fn score_states(
    stream: &dyn LayerStream,
    runs: &[ScoredRun<'_>],
    chunks: &[Vec<u32>],
    scored: &mut ScoredBase,
    gpu: &Device,
) -> Result<Vec<KldScore>> {
    let first_state = &runs[0].states[scored.chunks.start];
    let dtype = head_dtype(stream, first_state)?;
    let head_span = profile::span("score.dense_head", Some(gpu));
    let model_head = Head::new(&stream.head(), gpu, dtype)?;
    drop(head_span);
    let heads = runs
        .iter()
        .map(|run| {
            run.head
                .as_ref()
                .map(|head| Head::new(head, gpu, dtype))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut tallies = runs.iter().map(|_| KldTally::default()).collect::<Vec<_>>();
    let ScoredBase {
        path,
        base,
        chunks: own,
    } = scored;
    let (first, n_ctx, reads) = (base.first_row(), base.n_ctx, own.len());
    // the base's records read on a thread, chunks ahead of the GPU's work on them
    let (tx, rx) = std::sync::mpsc::sync_channel(BASE_READ_AHEAD);
    std::thread::scope(|scope| -> Result<()> {
        scope.spawn(move || {
            for _ in 0..reads {
                let chunk = base.next_chunk();
                let failed = chunk.is_err();
                if tx.send(chunk).is_err() || failed {
                    return;
                }
            }
        });
        for c in own.clone() {
            let tokens = &chunks[c];
            // one read and decode of the chunk's base records serves every run
            let wait = profile::span("score.read_wait", None);
            let reference = rx.recv().context("the base reader stopped")??;
            drop(wait);
            let decode = profile::span("score.decode", Some(gpu));
            let reference = decode_reference(&reference, tokens, model_head.vocab, gpu)?;
            drop(decode);
            for ((run, head), tally) in runs.iter().zip(&heads).zip(&mut tallies) {
                let head_span = profile::span("score.head", Some(gpu));
                let head = head.as_ref().unwrap_or(&model_head);
                let logits = head.logits(stream, &run.states[c], 0..tokens.len())?;
                drop(head_span);
                let kl_span = profile::span("score.divergence", Some(gpu));
                let divergence = divergence_decoded(&logits, &reference)?;
                drop(kl_span);
                let _nll_span = profile::span("score.nll", Some(gpu));
                let rows = divergence.kld.len();
                let next =
                    Tensor::from_slice(&tokens[first + 1..first + 1 + rows], (rows, 1), gpu)?;
                let logp = inference_tensor::nn::ops::log_softmax(
                    &logits.narrow(0, first, rows)?,
                    D::Minus1,
                )?;
                // summed on the host, as Metal has no F64
                let nll = -logp
                    .gather(&next, 1)?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F64)?
                    .sum_all()?
                    .to_scalar::<f64>()?;
                tally.add_chunk(divergence, nll);
            }
        }
        Ok(())
    })?;
    Ok(tallies
        .into_iter()
        .map(|tally| tally.finish(path, n_ctx))
        .collect::<inference_tensor::Result<Vec<_>>>()?)
}

/// Logs each run's scores as llama-perplexity's KLD summary, and writes them all to `out` as JSON when given.
pub fn report_kld_runs(runs: &[KldRun], out: Option<&Path>) -> Result<()> {
    for run in runs {
        info!("{run}");
    }
    if let Some(out) = out {
        std::fs::write(out, serde_json::to_string_pretty(runs)?)
            .with_context(|| format!("writing the scores to `{}`", out.display()))?;
    }
    Ok(())
}

// one model a streamed scoring run scores: its final states and, where it has its own, its head
struct ScoredRun<'a> {
    name: String,
    states: &'a [Tensor],
    head: Option<Arc<dyn QuantMethod>>,
}

// a diagnostic over a streamed run's final states: record its log-probabilities, or compare them with a recording
#[derive(Clone, Copy)]
enum LogitsUse<'a> {
    Record(&'a Path),
    Compare(&'a Path),
}

// each chunk's log-probabilities (f16, every position) saved as `<dir>/<chunk>.safetensors`, or read back and the KL
// divergence of this run from the recorded one reported per position (mean, p99) with the top token's agreement
fn stream_logits(
    stream: &dyn LayerStream,
    states: &[Tensor],
    gpu: &Device,
    use_: LogitsUse<'_>,
) -> Result<()> {
    let head = Head::new(&stream.head(), gpu, DType::BF16)?;
    if let LogitsUse::Record(dir) = use_ {
        std::fs::create_dir_all(dir)?;
    }
    let (mut klds, mut same) = (Vec::new(), 0usize);
    // the positions past half a chunk, as llama-perplexity scores them
    let mut late = Vec::new();
    for (i, state) in states.iter().enumerate() {
        let logits = head.logits(stream, state, 0..state.dim(1)?)?;
        let logp = inference_tensor::nn::ops::log_softmax(&logits, D::Minus1)?;
        match use_ {
            LogitsUse::Record(dir) => inference_tensor::safetensors::save(
                &HashMap::from([(
                    LOGP_TENSOR.to_string(),
                    logp.to_dtype(DType::F16)?.to_device(&Device::Cpu)?,
                )]),
                dir.join(format!("{i}.safetensors")),
            )?,
            LogitsUse::Compare(dir) => {
                let ref_logp =
                    inference_tensor::safetensors::load(dir.join(format!("{i}.safetensors")), gpu)?
                        .remove(LOGP_TENSOR)
                        .context("a recorded chunk holds no log-probabilities")?
                        .to_dtype(DType::F32)?;
                let kld = (ref_logp.exp()? * (&ref_logp - &logp)?)?
                    .sum(D::Minus1)?
                    .to_vec1::<f32>()?;
                late.extend_from_slice(&kld[kld.len() / 2..]);
                klds.extend(kld);
                let agree = ref_logp.argmax(D::Minus1)?.eq(&logp.argmax(D::Minus1)?)?;
                same +=
                    usize::try_from(agree.to_dtype(DType::U32)?.sum_all()?.to_scalar::<u32>()?)?;
            }
        }
    }
    if let LogitsUse::Compare(_) = use_ {
        let n = klds.len();
        let count = f64::from(u32::try_from(n)?);
        let mean = klds.iter().map(|&k| f64::from(k)).sum::<f64>() / count;
        klds.sort_by(f32::total_cmp);
        let late_mean = late.iter().map(|&k| f64::from(k)).sum::<f64>()
            / f64::from(u32::try_from(late.len().max(1))?);
        info!(
            "Streamed KLD over {n} positions: mean {mean:.5} (second halves {late_mean:.5}), p99 {:.4}, same top {:.2}%",
            klds[n * 99 / 100],
            100.0 * f64::from(u32::try_from(same)?) / count
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{layer_of, layer_ranges, prefetch};

    #[test]
    fn modules_order_by_their_layer() {
        assert_eq!(layer_of("model.layers.12.self_attn.q_proj"), Some(12));
        assert_eq!(
            layer_of("model.language_model.layers.3.mlp.down_proj"),
            Some(3)
        );
        assert_eq!(layer_of("transformer.h.4.attn.c_attn"), Some(4));
        assert_eq!(layer_of("model.layers.2.mlp.experts.7.up_proj"), Some(2));
        assert_eq!(layer_of("lm_head"), None);
    }

    #[test]
    fn a_split_ggufs_layers_read_ahead_from_their_own_shards() -> anyhow::Result<()> {
        use inference_tensor::{
            DType, Device, Tensor,
            quantized::{GgmlDType, QTensor, gguf_file},
        };
        let dir = tempfile::tempdir()?;
        let weight = Tensor::zeros((1, 32), DType::F32, &Device::Cpu)?;
        let weight = QTensor::quantize(&weight, GgmlDType::F32)?;
        let [split_no, split_count] = [gguf_file::Value::U16(0), gguf_file::Value::U16(2)];
        let second = gguf_file::Value::U16(1);
        let tensors = gguf_file::Value::I32(2);
        let mut paths = Vec::new();
        for (i, no) in [&split_no, &second].into_iter().enumerate() {
            let path = dir.path().join(format!("model-{i}.gguf"));
            let name = format!("blk.{i}.ffn_up.weight");
            gguf_file::write(
                &mut std::fs::File::create(&path)?,
                &[
                    ("split.no", no),
                    ("split.count", &split_count),
                    ("split.tensors.count", &tensors),
                ],
                &[(name.as_str(), &weight)],
            )?;
            paths.push(path);
        }
        let ranges = layer_ranges(&paths)?;
        assert_eq!(ranges.len(), 2);
        for (i, path) in paths.iter().enumerate() {
            assert_eq!(ranges[&i].len(), 1);
            assert_eq!(ranges[&i][0].0.canonicalize()?, path.canonicalize()?);
        }
        Ok(())
    }

    #[test]
    fn a_layers_tensors_read_ahead_as_merged_runs() -> anyhow::Result<()> {
        use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let data = vec![0u8; 64];
        let tensors = [
            "model.layers.0.a.weight",
            "model.layers.0.b.weight",
            "model.layers.1.a.weight",
            "model.embed_tokens.weight",
        ]
        .map(|name| Ok::<_, anyhow::Error>((name, TensorView::new(Dtype::U8, vec![64], &data)?)));
        serialize_to_file(
            tensors.into_iter().collect::<anyhow::Result<Vec<_>>>()?,
            None,
            &path,
        )?;
        let mut ranges = layer_ranges(std::slice::from_ref(&path))?;
        assert_eq!(ranges.keys().copied().collect::<Vec<_>>(), [0, 1]);
        let layer0 = &ranges[&0];
        assert_eq!(layer0.len(), 1, "neighbouring tensors read as one run");
        assert_eq!(layer0[0].2 - layer0[0].1, 128);
        let file = std::fs::metadata(&path)?.len();
        assert!(ranges.values().flatten().all(|&(_, _, end)| end <= file));
        prefetch(ranges.remove(&1).unwrap()).join().unwrap();
        Ok(())
    }
}
