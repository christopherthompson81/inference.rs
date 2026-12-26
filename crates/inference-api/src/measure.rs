//! Measurements over a model instead of serving it: its KL divergence from llama-perplexity bases, a base written from
//! it, its linears' input Hessians. The model streams a layer at a time through the device from the host, so it may be
//! larger than the device; one that cannot stream, or `Placement::Resident`, loads whole onto it.

use std::path::{Path, PathBuf};

use inference_core::logits_reference::{KldTally, base_chunks};
use inference_core::{
    GGUF_MULTI_FILE_DELIMITER, KvProfile, LayersNotStreamed, MODEL_RUN, report_kld_runs,
};
use tracing::{info, warn};

use crate::engine::{
    AutoDeviceMapParams, Engine, EngineLoadError, EngineSpec, KldScoreConfig, MeasureConfig,
    MmprojSelection, ModelDType, ModelSelected, PagedCacheLayers, PagedCacheLayersState,
    PagedCacheType, RuntimeSpec, TokenSource,
};
use crate::engine_logits::{
    KldBase, KldBaseJob, KldBaseWriter, KldRun, LogitsOutput, LogitsReference, PromptInput,
    PromptLogits, PromptLogitsRequest,
};
use crate::operations::TokenizeRequest;
use crate::uqff::{QuantPolicy, resolve_model_source};

const GGUF_EXTENSION: &str = "gguf";

/// How a measurement holds the model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Placement {
    /// A layer at a time on the device; whole when the model does not stream.
    #[default]
    Streamed,
    Resident,
}

/// How a loaded engine runs a base's chunks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScoringPath {
    /// One prompt pass a chunk.
    #[default]
    Prompt,
    /// The recorded rows through decode steps over a paged cache, each token fed as generation feeds its sampled ones.
    Decode,
}

/// Loads `spec`'s model to measure what `config` names. `path` is how a model held whole scores.
pub async fn measure(
    spec: EngineSpec,
    mut config: MeasureConfig,
    placement: Placement,
    path: ScoringPath,
) -> anyhow::Result<()> {
    if placement == Placement::Streamed {
        if run_load(with_measurement(&spec, config.clone())?).await? {
            return Ok(());
        }
        if let MeasureConfig::Hessians(hessians) = &config
            && hessians.twin.is_some()
        {
            anyhow::bail!("a twin runs beside a streamed model, and this one does not stream");
        }
        warn!(
            "This model does not build its layers one at a time to stream them; loading it whole."
        );
    }
    match &mut config {
        MeasureConfig::Hessians(hessians) => {
            hessians.resident = true;
            run_load(with_measurement(&spec, config)?).await?;
        }
        MeasureConfig::Score(score) => {
            let runs = score_resident(&spec, score, path).await?;
            report_kld_runs(&runs, score.scores_out.as_deref())?;
        }
        MeasureConfig::WriteBase(job) => {
            let engine = Engine::load(spec).await?;
            let written = write_base(&engine, job).await;
            engine.shutdown().await.map_err(anyhow::Error::msg)?;
            written?;
        }
    }
    Ok(())
}

/// Runs a load that measures or writes the model and ends with it; `false` when it was to stream a model that does not.
pub async fn run_load(spec: EngineSpec) -> anyhow::Result<bool> {
    match Engine::load(spec).await {
        Ok(engine) => {
            engine.shutdown().await.map_err(anyhow::Error::msg)?;
            Ok(true)
        }
        Err(EngineLoadError::Load(error)) if error.is::<LayersNotStreamed>() => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn with_measurement(spec: &EngineSpec, config: MeasureConfig) -> anyhow::Result<EngineSpec> {
    let mut spec = spec.clone();
    *spec
        .model
        .as_mut()
        .and_then(ModelSelected::measure_mut)
        .ok_or_else(|| anyhow::anyhow!("only text and multimodal models are measured"))? =
        Some(config);
    Ok(spec)
}

// the model and each candidate in turn, each loaded whole
async fn score_resident(
    spec: &EngineSpec,
    config: &KldScoreConfig,
    path: ScoringPath,
) -> anyhow::Result<Vec<KldRun>> {
    let mut runs = Vec::with_capacity(1 + config.candidates.len());
    for candidate in std::iter::once(None).chain(config.candidates.iter().map(Some)) {
        let mut spec = spec.clone();
        let mut name = MODEL_RUN.to_string();
        if let Some(candidate) = candidate {
            let Some(ModelSelected::GGUF {
                quantized_filename, ..
            }) = &mut spec.model
            else {
                anyhow::bail!("candidates are scored over a model loaded from GGUF");
            };
            name = candidate.display().to_string();
            quantized_filename.push_str(GGUF_MULTI_FILE_DELIMITER);
            quantized_filename.push_str(&candidate.canonicalize()?.to_string_lossy());
        }
        let engine = Engine::load(spec).await?;
        let run = score_bases(&engine, name, &config.bases, path).await;
        engine.shutdown().await.map_err(anyhow::Error::msg)?;
        runs.push(run?);
    }
    Ok(runs)
}

/// A loaded engine's model scored against each base, named `name` in the result.
pub async fn score_bases(
    engine: &Engine,
    name: String,
    bases: &[impl AsRef<Path>],
    path: ScoringPath,
) -> anyhow::Result<KldRun> {
    let bos = added_bos(engine).await?;
    let mut run = KldRun {
        name,
        scores: Vec::with_capacity(bases.len()),
    };
    for base_path in bases {
        let base_path = base_path.as_ref();
        let mut base = KldBase::open(base_path)?;
        let mut tally = KldTally::default();
        for chunk in base_chunks(&base.tokens, base.n_ctx, bos) {
            let reference = base.next_chunk()?;
            let first = reference.first_row;
            let decode_from = (path == ScoringPath::Decode).then_some(first);
            let scored = score_chunk(engine, chunk, Some(reference), None, decode_from).await?;
            let divergence = scored
                .divergence
                .ok_or_else(|| anyhow::anyhow!("prompt scoring returned no divergence"))?;
            // token_logprobs[i] scores token i, the one row i - 1 predicts
            let nll = -scored.token_logprobs[first + 1..first + 1 + divergence.kld.len()]
                .iter()
                .map(|l| f64::from(l.unwrap_or(f32::NAN)))
                .sum::<f64>();
            tally.add_chunk(divergence, nll);
        }
        run.scores.push(tally.finish(base_path, base.n_ctx)?);
    }
    Ok(run)
}

/// Which layers' K/V a sweep stores as `probe` in turn, the rest as the model was loaded, and what earns one a floor.
#[derive(Debug, Clone)]
pub struct KvSweepConfig {
    pub bases: Vec<PathBuf>,
    pub probe: PagedCacheType,
    /// Every layer with a paged K/V cache when unset.
    pub layers: Option<Vec<usize>>,
    /// The perplexity cost over the unprobed model's, as a share of it, past which a layer keeps 8 bits.
    pub threshold: f64,
    /// The profile's name.
    pub name: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct KvLayerCost {
    pub layer: usize,
    /// The mean over the bases of the perplexity's relative change.
    pub cost: f64,
    pub run: KldRun,
}

/// A sweep's scores and the KV cache profile they make, an entry of `kv_profiles.json`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct KvSweep {
    pub unprobed: KldRun,
    pub layers: Vec<KvLayerCost>,
    pub profile: KvProfile,
}

/// Loads `spec`'s model once and scores it, as decoding reads its paged cache, with each layer in turn at the probe.
pub async fn sweep_kv_layers(spec: EngineSpec, config: &KvSweepConfig) -> anyhow::Result<KvSweep> {
    let engine = Engine::load(spec).await?;
    let sweep = sweep_loaded(&engine, config).await;
    engine.shutdown().await.map_err(anyhow::Error::msg)?;
    sweep
}

async fn sweep_loaded(engine: &Engine, config: &KvSweepConfig) -> anyhow::Result<KvSweep> {
    let loaded = cache_layers(engine, None).await?;
    let probed = match &config.layers {
        Some(layers) => layers.clone(),
        None => loaded.layers.keys().copied().collect(),
    };
    if let Some(layer) = probed.iter().find(|l| !loaded.layers.contains_key(l)) {
        anyhow::bail!("layer {layer} keeps no paged K/V cache");
    }
    let score = |name| score_bases(engine, name, &config.bases, ScoringPath::Decode);
    let unprobed = score(MODEL_RUN.to_string()).await?;
    info!("{unprobed}");
    let mut layers = Vec::with_capacity(probed.len());
    for layer in probed {
        let name = format!("{layer}={}", config.probe);
        let types: PagedCacheLayers = name.parse().map_err(anyhow::Error::msg)?;
        cache_layers(engine, Some(types)).await?;
        let run = score(name).await?;
        let changes = run.scores.iter().zip(&unprobed.scores);
        let cost = changes
            .map(|(probed, plain)| probed.ppl / plain.ppl - 1.0)
            .sum::<f64>()
            / run.scores.len() as f64;
        info!("{run}, a perplexity {:+.2}%", 100.0 * cost);
        layers.push(KvLayerCost { layer, cost, run });
    }
    let sensitive = layers
        .iter()
        .filter(|probed| probed.cost > config.threshold)
        .map(|probed| probed.layer);
    let profile = KvProfile::protecting(config.name.clone(), loaded.fingerprint, sensitive);
    Ok(KvSweep {
        unprobed,
        layers,
        profile,
    })
}

/// What each layer of a loaded engine's model stores its paged K/V as, after setting it by `layers` over the base type
/// the model was loaded with. The weights stay and the cache is emptied, so no request may be running.
pub async fn cache_layers(
    engine: &Engine,
    layers: Option<PagedCacheLayers>,
) -> anyhow::Result<PagedCacheLayersState> {
    crate::operations::paged_cache_layers(engine.state(), layers)
        .await
        .map_err(anyhow::Error::msg)
}

/// Writes a base from a loaded engine's model, its records encoded where the head computes them.
pub async fn write_base(engine: &Engine, job: &KldBaseJob) -> anyhow::Result<()> {
    let bos = added_bos(engine).await?;
    let tokens = tokenize(engine, std::fs::read_to_string(&job.text)?).await?;
    let tokens = job.cut(&tokens)?;
    let mut writer = None;
    for chunk in base_chunks(tokens, job.n_ctx, bos) {
        let scored = score_chunk(engine, chunk, None, Some(job.n_ctx / 2), None).await?;
        let records = scored
            .records
            .ok_or_else(|| anyhow::anyhow!("prompt scoring returned no records"))?;
        let writer = match &mut writer {
            Some(writer) => writer,
            None => writer.insert(KldBaseWriter::create(
                &job.output,
                job.n_ctx,
                scored.vocab_size,
                tokens,
            )?),
        };
        writer.write_records(&records)?;
    }
    if let Some(writer) = writer {
        writer.finish()?;
    }
    info!(
        "Wrote a base of {} chunks of {} tokens to `{}`.",
        tokens.len() / job.n_ctx,
        job.n_ctx,
        job.output.display()
    );
    Ok(())
}

async fn score_chunk(
    engine: &Engine,
    tokens: Vec<u32>,
    reference: Option<LogitsReference>,
    record_from: Option<usize>,
    decode_from: Option<usize>,
) -> anyhow::Result<PromptLogits> {
    engine
        .prompt_logits(PromptLogitsRequest {
            model: None,
            prompt: PromptInput::Tokens(tokens),
            output: LogitsOutput::Logprobs,
            audio: Vec::new(),
            record_from,
            decode_from,
            reference,
        })
        .await
        .map_err(anyhow::Error::msg)
}

async fn tokenize(engine: &Engine, text: String) -> anyhow::Result<Vec<u32>> {
    let request = TokenizeRequest {
        model: None,
        text,
        add_special_tokens: true,
    };
    Ok(engine
        .tokenize(request)
        .await
        .map_err(anyhow::Error::msg)?
        .tokens)
}

// the BOS encoding adds, which llama-perplexity starts each chunk with
async fn added_bos(engine: &Engine) -> anyhow::Result<Option<u32>> {
    Ok(tokenize(engine, String::new()).await?.first().copied())
}

/// `model_id` (a GGUF file, a split one's shards `;`-separated, or a model) resolved to load in `dtype`.
pub async fn measured_model(
    model_id: String,
    tok_model_id: Option<String>,
    dtype: ModelDType,
    token_source: &TokenSource,
) -> anyhow::Result<ModelSelected> {
    // a split GGUF's shards `;`-separated, in one directory
    let shards = model_id
        .split(GGUF_MULTI_FILE_DELIMITER)
        .map(Path::new)
        .collect::<Vec<_>>();
    let gguf = shards[0];
    let model = if shards
        .iter()
        .all(|shard| shard.is_file() && shard.extension().is_some_and(|e| e == GGUF_EXTENSION))
    {
        ModelSelected::GGUF {
            tok_model_id,
            quantized_model_id: gguf
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .map_or_else(|| ".".into(), |p| p.display().to_string()),
            quantized_filename: shards
                .iter()
                .filter_map(|shard| shard.file_name())
                .map(|f| f.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(GGUF_MULTI_FILE_DELIMITER),
            quant: None,
            tokenizer_json: None,
            mmproj_filename: None,
            // a multimodal-only architecture loads with the projector published beside its file
            mmproj_selection: MmprojSelection::Any,
            lora_adapters: Vec::new(),
            lora_runtime_config: None,
            dtype,
            topology: None,
            organization: None,
            write_uqff: None,
            imatrix: None,
            calibration_file: None,
            measure: None,
            max_edge: None,
            max_seq_len: AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
            max_batch_size: AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE,
            max_num_images: None,
            max_image_length: None,
            hf_cache_path: None,
            matformer_config_path: None,
            matformer_slice_name: None,
        }
    } else {
        ModelSelected::Run {
            model_id,
            quant: None,
            tokenizer_json: None,
            dtype,
            topology: None,
            organization: None,
            write_uqff: None,
            from_uqff: None,
            imatrix: None,
            calibration_file: None,
            measure: None,
            exl3_out: None,
            max_edge: None,
            max_seq_len: AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
            max_batch_size: AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE,
            max_num_images: None,
            max_image_length: None,
            hf_cache_path: None,
            matformer_config_path: None,
            matformer_slice_name: None,
        }
    };
    Ok(
        resolve_model_source(model, token_source, false, QuantPolicy::GgufInput)
            .await?
            .model,
    )
}

/// An engine over `model` that holds one sequence and no cache beside it.
pub fn measuring_spec(
    model: ModelSelected,
    device: Option<String>,
    token_source: &TokenSource,
) -> EngineSpec {
    EngineSpec {
        model: Some(model),
        model_id: None,
        runtime: RuntimeSpec {
            max_seqs: Some(1),
            prefix_cache_n: Some(0),
            paged_attn: Some(false),
            token_source: Some(token_source.to_string()),
            device,
            ..Default::default()
        },
        ..Default::default()
    }
}
