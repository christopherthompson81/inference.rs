//! Quantize command implementation for UQFF generation

use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::Result;
use tracing::{info, warn};

use inference_api::{
    Engine, EngineSpec, asr_gguf,
    engine::{
        HessiansConfig, InOrderQuantizeConfig, IsqType, KldScoreConfig, MeasureConfig, ModelDType,
        ModelSelected, NormalLoaderType, PagedCacheSpec, RuntimeSpec, UqffWriteConfig,
        expand_isq_value, named_device,
    },
    engine_logits::{KldBase, KldBaseJob},
    gguf_requantize, hidream_gguf, initialize_logging,
    measure::{
        KvSweepConfig, Placement, ScoringPath, measure, measured_model, measuring_spec, run_load,
        sweep_kv_layers,
    },
    quant_recipe::{
        self, Recipe, RefineConfig, RefineStart, Scoring, SweepTable, Target, write_json,
    },
    uqff::{QuantPolicy, resolve_model_source},
};

use super::serve::{self, extract_device_settings};
use crate::args::{
    AdapterOptions, AsrQuantizeOptions, CacheOptions, DeviceOptions, Exl3QuantizeOptions,
    FormatOptions, GgufQuantizeOptions, GlobalOptions, HessiansOptions, HiDreamQuantizeOptions,
    ImatrixConvertOptions, KldOptions, KvLayersOptions, MatformerSelection, MmprojOptions,
    ModelSourceOptions, ModelType, MultimodalAdapterOptions, MultimodalOptions,
    NemotronTranscribeAudioOptions, OuttypeChoice, QuantizationOptions, QuantizeDeviceOptions,
    QuantizeModelSourceOptions, QuantizeModelType, QuantizeMultimodalOptions,
    QuantizeQuantizationOptions, QuantizerChoice, RecipeCommand, RecipeScoringOptions,
    RecipeSourceOptions, WorldgenQuantizeOptions,
};

const MIB: f64 = (1u64 << 20) as f64;
// a KLD base's chunks are 512 tokens by default; the paged cache a quantized-cache score runs through takes a few
const KLD_PAGED_CONTEXT: usize = 4096;
// tokens past a chunk's the paged cache is sized for: the planner's context comes out a block short of what it is asked
const KLD_PAGED_SLACK: usize = 64;
const CPU_DEVICE: &str = "cpu";
const REFINE_STATE: &str = "refine.json";
const REPORT_HESSIANS_ENV: &str = "INFERENCE_GPTQ_REPORT_HESSIANS";

/// Extract ISQ values from the QuantizeModelType
fn get_isq_values(model_type: &QuantizeModelType) -> &[String] {
    match model_type {
        QuantizeModelType::Auto { quantization, .. } => &quantization.in_situ_quant,
        QuantizeModelType::Text { quantization, .. } => &quantization.in_situ_quant,
        QuantizeModelType::Multimodal { quantization, .. } => &quantization.in_situ_quant,
        QuantizeModelType::Embedding { quantization, .. } => &quantization.in_situ_quant,
    }
}

/// Extract the output path from the QuantizeModelType
fn get_output_path(model_type: &QuantizeModelType) -> &PathBuf {
    match model_type {
        QuantizeModelType::Auto { output, .. } => &output.output_path,
        QuantizeModelType::Text { output, .. } => &output.output_path,
        QuantizeModelType::Multimodal { output, .. } => &output.output_path,
        QuantizeModelType::Embedding { output, .. } => &output.output_path,
    }
}

/// Extract the model ID from the QuantizeModelType
fn get_model_id(model_type: &QuantizeModelType) -> &str {
    match model_type {
        QuantizeModelType::Auto { model, .. }
        | QuantizeModelType::Text { model, .. }
        | QuantizeModelType::Multimodal { model, .. } => model
            .model_id
            .as_deref()
            .expect("quantize model source was normalized"),
        QuantizeModelType::Embedding { model, .. } => &model.model_id,
    }
}

/// Extract the no_readme flag from the QuantizeModelType
fn get_no_readme(model_type: &QuantizeModelType) -> bool {
    match model_type {
        QuantizeModelType::Auto { output, .. } => output.no_readme,
        QuantizeModelType::Text { output, .. } => output.no_readme,
        QuantizeModelType::Multimodal { output, .. } => output.no_readme,
        QuantizeModelType::Embedding { output, .. } => output.no_readme,
    }
}

/// Extract the README override flags from the QuantizeModelType
fn get_readme_overrides(model_type: &QuantizeModelType) -> (Option<String>, Option<String>) {
    match model_type {
        QuantizeModelType::Auto { output, .. }
        | QuantizeModelType::Text { output, .. }
        | QuantizeModelType::Multimodal { output, .. }
        | QuantizeModelType::Embedding { output, .. } => {
            (output.uqff_base_model.clone(), output.uqff_repo_id.clone())
        }
    }
}

/// Writes a speech recogniser's `.nemo` as an `asr` GGUF.
pub fn run_asr_quantize(options: AsrQuantizeOptions, global: GlobalOptions) -> Result<()> {
    initialize_logging();
    let policy = asr_gguf::QuantPolicy::parse(&options.policy, &options.keep)?;
    let summary = asr_gguf::write_asr_gguf(
        &options.model_id,
        options.revision,
        &global.token_source,
        &options.output_path,
        &policy,
    )?;
    report_gguf(&options.output_path, &summary);
    Ok(())
}

/// Writes a HiDream-O1 checkpoint as a GGUF.
pub fn run_hidream_quantize(options: HiDreamQuantizeOptions, global: GlobalOptions) -> Result<()> {
    initialize_logging();
    let summary = hidream_gguf::write_hidream_gguf(
        &options.model_id,
        options.revision,
        &global.token_source,
        &options.output_path,
        &options.matrices,
        &options.keep,
    )?;
    report_gguf(&options.output_path, &summary);
    Ok(())
}

/// Rewrites a float GGUF with the given per-tensor types.
pub async fn run_gguf_quantize(options: GgufQuantizeOptions, global: GlobalOptions) -> Result<()> {
    initialize_logging();
    let mut rules = options.tensor_types.clone();
    if let Some(recipe) = &options.recipe {
        rules.extend(Recipe::read(recipe)?.tensor_types());
    }
    if options.calibration_file.is_some() {
        return quantize_in_order(options, rules, &global).await;
    }
    let gpu = (!options.cpu)
        .then(|| gguf_requantize::quantizer_gpu(options.hessians.is_some()))
        .flatten();
    #[cfg(feature = "cuda")]
    if let Some(inference_tensor::Device::Cuda(dev)) = &gpu {
        // SAFETY: every quantizer runs on the device's one stream, so no use crosses streams; the
        // per-buffer events otherwise cost a create and destroy each (most of a stack's GPTQ setup)
        unsafe { dev.disable_event_tracking() };
    }
    if let (None, Some(dir)) = (&options.model, &options.checkpoint)
        && gguf_requantize::is_inkling2_checkpoint(dir)
        && rules.is_empty()
        && options.outtype.is_none()
    {
        anyhow::ensure!(
            options.hessians.is_none(),
            "`--hessians` takes `--tensor-type` rules: Inkling 2's own recipe has no error feedback"
        );
        return write_inkling2_recipe(&options, dir, gpu);
    }
    let mut requantizer = gguf_requantize::Requantizer::open(&gguf_requantize::RequantizeInputs {
        model: options.model,
        checkpoint: options.checkpoint,
        convert: gguf_requantize::ConvertOptions {
            outtype: options.outtype.map(|t| match t {
                OuttypeChoice::F32 => gguf_requantize::FloatType::F32,
                OuttypeChoice::F16 => gguf_requantize::FloatType::F16,
                OuttypeChoice::Bf16 => gguf_requantize::FloatType::Bf16,
            }),
            tokenizer_pre: options.tokenizer_pre,
        },
        imatrix: options.imatrix,
        quantizer: options.quantizer.into(),
        hessians: options.hessians,
        hessian_weights_only: options.hessian_weights_only,
        gptq_damp: options.gptq_damp,
        // a diagnostic: GPTQ's report measured over another calibration's Hessians
        report_hessians: std::env::var_os(REPORT_HESSIANS_ENV).map(PathBuf::from),
        gpu,
    })?;
    requantizer.plan.rules = gguf_requantize::tensor_rules(&rules)?;
    requantizer.plan.reuse = options.reuse;
    requantizer.plan.only = options.only.as_deref().map(regex::Regex::new).transpose()?;
    let progress = |i: usize, n: usize, name: &str| info!("[{}/{n}] {name}", i + 1);
    let summary = requantizer.write(&options.output_path, progress)?;
    report_requantize(&options.output_path, &summary);
    Ok(())
}

async fn quantize_in_order(
    options: GgufQuantizeOptions,
    tensor_types: Vec<String>,
    global: &GlobalOptions,
) -> Result<()> {
    let (Some(model), Some(calibration_file)) = (options.model, options.calibration_file) else {
        unreachable!("clap requires `-m` with `--calibration-file`");
    };
    let config = InOrderQuantizeConfig {
        calibration_file,
        output: options.output_path,
        tensor_types,
        chunk_size: options.chunk_size,
        gptq_damp: options.gptq_damp,
        imatrix: options.imatrix,
        llama_cpp: matches!(options.quantizer, QuantizerChoice::LlamaCpp),
    };
    // a drift is a small difference of activations, which bf16 would round away
    let model = model.to_string_lossy().into_owned();
    let model = measured_model(model, None, ModelDType::F32, &global.token_source).await?;
    let device = options.cpu.then(|| CPU_DEVICE.to_string());
    measure(
        measuring_spec(model, device, &global.token_source),
        MeasureConfig::Quantize(config),
        Placement::Streamed,
        ScoringPath::Prompt,
    )
    .await
}

impl From<QuantizerChoice> for gguf_requantize::Quantizer {
    fn from(choice: QuantizerChoice) -> Self {
        match choice {
            QuantizerChoice::LlamaCpp => Self::LlamaCpp,
            QuantizerChoice::IkLlama => Self::IkLlama,
        }
    }
}

/// Finds a model's tensor groups, prices their types, allocates them, scores recipes and refines one.
pub async fn run_recipe(command: RecipeCommand, global: GlobalOptions) -> Result<()> {
    initialize_logging();
    match command {
        RecipeCommand::Groups {
            source,
            device,
            wide,
            output,
        } => {
            let recipe = recipe_groups(&source.into(), device.as_deref(), wide)?;
            write_json(&output, &recipe)
        }
        RecipeCommand::Sweep {
            source,
            scoring,
            recipe,
            output,
        } => {
            let inputs = source.into();
            let scoring = scoring.on(&global);
            let recipe = recipe_or_groups(recipe.as_deref(), &inputs, &scoring)?;
            let table = quant_recipe::sweep(&inputs, &scoring, &recipe).await?;
            write_json(&output, &table)
        }
        RecipeCommand::Allocate {
            sweep,
            max_bytes,
            max_kld,
            output,
        } => {
            let table = SweepTable::read(&sweep)?;
            let target = match (max_bytes, max_kld) {
                (Some(bytes), _) => Target::MaxBytes(bytes),
                (None, Some(kld)) => Target::MaxKld(kld),
                (None, None) => unreachable!("clap requires a target"),
            };
            let Some((recipe, bytes, kld)) = quant_recipe::allocate(&table, target) else {
                anyhow::bail!("no choice of the swept types meets the target");
            };
            info!("Predicted: {bytes} B, KLD {kld:.5}");
            report_recipe(&recipe);
            write_json(&output, &recipe)
        }
        RecipeCommand::Measure {
            source,
            scoring,
            recipes,
            output,
        } => {
            let named = recipes
                .iter()
                .map(|path| Ok((path.display().to_string(), Recipe::read(path)?)))
                .collect::<Result<Vec<_>>>()?;
            let scoring = scoring.on(&global);
            let measured = quant_recipe::measure_recipes(&source.into(), &scoring, &named).await?;
            for recipe in &measured {
                info!(
                    "{} B, KLD {:+.5} +/- {:.5} from the first: {}",
                    recipe.bytes, recipe.delta, recipe.error, recipe.run
                );
            }
            match output {
                Some(output) => write_json(&output, &measured),
                None => Ok(()),
            }
        }
        RecipeCommand::Refine(options) => {
            let inputs = options.source.into();
            let scoring = options.scoring.on(&global);
            let recipe = options.recipe.as_deref();
            let start = match &options.resume {
                Some(state) => RefineStart::Resume(quant_recipe::RefineState::read(state)?),
                None => RefineStart::Recipe(recipe_or_groups(recipe, &inputs, &scoring)?),
            };
            let config = RefineConfig {
                max_bytes: options.max_bytes,
                rounds: options.rounds,
                pairs: options.pairs,
                state: options
                    .state
                    .or(options.resume)
                    .unwrap_or_else(|| scoring.work.join(REFINE_STATE)),
            };
            let state = quant_recipe::refine(&inputs, &scoring, start, &config).await?;
            report_recipe(&state.recipe);
            if !state.settled {
                info!(
                    "The rounds ran out with moves still helping: `--resume {}` goes on",
                    config.state.display()
                );
            }
            write_json(&options.output, &state.recipe)
        }
    }
}

fn recipe_groups(
    inputs: &gguf_requantize::RequantizeInputs,
    device: Option<&str>,
    wide: bool,
) -> Result<Recipe> {
    let device = named_device(device)?;
    let source = gguf_requantize::Requantizer::open(inputs)?;
    let found = quant_recipe::discover(source.header(), &device, wide);
    if !found.left.is_empty() {
        info!(
            "{} matrices of no group stay as the source stores them: {}",
            found.left.len(),
            found.left.join(", ")
        );
    }
    report_recipe(&found.recipe);
    Ok(found.recipe)
}

fn recipe_or_groups(
    recipe: Option<&Path>,
    inputs: &gguf_requantize::RequantizeInputs,
    scoring: &Scoring,
) -> Result<Recipe> {
    recipe.map_or_else(
        || recipe_groups(inputs, scoring.device.as_deref(), false),
        Recipe::read,
    )
}

fn report_recipe(recipe: &Recipe) {
    for group in &recipe.groups {
        let types = group.ladder.types().collect::<Vec<_>>().join(", ");
        info!(
            "  {:20} {:8} of {types}: {}",
            group.name, group.ty, group.pattern
        );
    }
    for rule in &recipe.rules {
        info!("  {rule}");
    }
}

impl From<RecipeSourceOptions> for gguf_requantize::RequantizeInputs {
    fn from(options: RecipeSourceOptions) -> Self {
        let hessians = options.hessians.is_some();
        Self {
            gpu: (!options.cpu)
                .then(|| gguf_requantize::quantizer_gpu(hessians))
                .flatten(),
            model: options.model,
            checkpoint: options.checkpoint,
            convert: gguf_requantize::ConvertOptions {
                outtype: None,
                tokenizer_pre: options.tokenizer_pre,
            },
            imatrix: options.imatrix,
            quantizer: options.quantizer.into(),
            hessians: options.hessians,
            hessian_weights_only: false,
            gptq_damp: options.gptq_damp,
            report_hessians: None,
        }
    }
}

impl RecipeScoringOptions {
    fn on(self, global: &GlobalOptions) -> Scoring {
        Scoring {
            bases: self.kld_base,
            tok_model_id: self.tok_model_id,
            device: self.device,
            token_source: global.token_source.clone(),
            work: self.work,
        }
    }
}

#[cfg(not(feature = "models-ssm"))]
fn write_inkling2_recipe(
    _options: &GgufQuantizeOptions,
    _dir: &Path,
    _gpu: Option<inference_tensor::Device>,
) -> Result<()> {
    anyhow::bail!(
        "This build has no SSM models, which the Inkling 2 recipe needs: build with `models-ssm`"
    )
}

#[cfg(feature = "models-ssm")]
fn write_inkling2_recipe(
    options: &GgufQuantizeOptions,
    dir: &Path,
    gpu: Option<inference_tensor::Device>,
) -> Result<()> {
    let write = || {
        gguf_requantize::write_inkling2_recipe(
            dir,
            &options.output_path,
            gguf_requantize::Inkling2Recipe::C,
            gpu.clone(),
            |i, n, name| info!("[{}/{n}] {name}", i + 1),
        )
    };
    let summary = match inference_tensor::utils::smt_gemm_pool() {
        Some(pool) => pool.install(write)?,
        None => write()?,
    };
    report_requantize(&options.output_path, &summary);
    Ok(())
}

fn report_requantize(output: &Path, summary: &gguf_requantize::RequantizeSummary) {
    if !summary.without_imatrix.is_empty() {
        warn!(
            "{} quantized tensors had no imatrix entry: {}",
            summary.without_imatrix.len(),
            summary.without_imatrix.join(", ")
        );
    }
    let types = summary
        .by_type
        .iter()
        .map(|(name, count, bytes)| format!("{count} {name} ({:.1} MiB)", *bytes as f64 / MIB))
        .collect::<Vec<_>>()
        .join(", ");
    info!(
        "Wrote {} ({:.2} GiB from {:.2} GiB, {} of {} tensors quantized, {} reused): {types}",
        output.display(),
        summary.bytes_out as f64 / MIB / 1024.0,
        summary.bytes_in as f64 / MIB / 1024.0,
        summary.quantized,
        summary.tensors,
        summary.reused,
    );
}

/// Loading with `exl3_out` set writes the EXL3 model; the engine is shut down once it has.
pub async fn run_exl3_quantize(options: Exl3QuantizeOptions, global: GlobalOptions) -> Result<()> {
    initialize_logging();
    let model = ModelSelected::Run {
        model_id: options.model_id,
        quant: None,
        tokenizer_json: None,
        // the host's auto dtype is f32, twice what a streamed model holds in RAM
        dtype: if options.resident {
            inference_api::engine::ModelDType::Auto
        } else {
            inference_api::engine::ModelDType::BF16
        },
        topology: None,
        organization: None,
        write_uqff: None,
        from_uqff: None,
        imatrix: None,
        calibration_file: Some(options.calibration_file),
        measure: None,
        exl3_out: Some(inference_api::engine::Exl3WriteConfig {
            output: options.output_path,
            bits: options.bits,
            head_bits: options.head_bits,
            codebook: options.codebook,
            resident: options.resident,
        }),
        max_edge: None,
        max_seq_len: inference_api::engine::AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
        max_batch_size: inference_api::engine::AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE,
        max_num_images: None,
        max_image_length: None,
        hf_cache_path: None,
        matformer_config_path: None,
        matformer_slice_name: None,
    };
    let model = resolve_model_source(model, &global.token_source, false, QuantPolicy::GgufInput)
        .await?
        .model;
    let mut spec = measuring_spec(model, options.device, &global.token_source);
    if !run_load(spec.clone()).await? {
        warn!(
            "This model does not build its layers one at a time to stream them; loading it whole."
        );
        if let Some(ModelSelected::Run {
            exl3_out: Some(config),
            ..
        }) = &mut spec.model
        {
            config.resident = true;
        }
        run_load(spec).await?;
    }
    Ok(())
}

fn placement(resident: bool) -> Placement {
    if resident {
        Placement::Resident
    } else {
        Placement::Streamed
    }
}

/// Score against KL-divergence bases, or with `--text` write one.
pub async fn run_kld(options: KldOptions, global: GlobalOptions) -> Result<()> {
    initialize_logging();
    let dtype = options.dtype.unwrap_or(if options.resident {
        ModelDType::Auto
    } else {
        ModelDType::BF16
    });
    let model = measured_model(
        options.model_id,
        options.tok_model_id,
        dtype,
        &global.token_source,
    )
    .await?;
    let paged = options.cache_type.is_some() || options.decode;
    let (config, n_ctx) = match options.text {
        Some(text) => {
            let [output] = &options.kld_base[..] else {
                anyhow::bail!("`--text` writes one `--kld-base`");
            };
            let job = KldBaseJob {
                text,
                n_ctx: options.ctx,
                chunks: options.chunks,
                output: output.clone(),
            };
            (MeasureConfig::WriteBase(job), options.ctx)
        }
        None => {
            let longest = longest_chunk(&options.kld_base)?;
            let score = KldScoreConfig {
                bases: options.kld_base,
                candidates: options.candidate,
                scores_out: options.scores_out,
            };
            (MeasureConfig::Score(score), longest)
        }
    };
    let mut spec = measuring_spec(model, options.device, &global.token_source);
    spec.runtime.residual_activations = options.residual_activations;
    // a paged cache would take the memory the full logits need, unless its storage is what is measured or decode
    // steps score (generation's path); then it is sized for a chunk
    spec.runtime.paged_attn = Some(paged);
    spec.runtime.paged_cache = PagedCacheSpec {
        context_len: paged.then(|| paged_context(n_ctx)),
        cache_type: options.cache_type.unwrap_or_default(),
        cache_layers: options.cache_layers.unwrap_or_default(),
        ..Default::default()
    };
    let path = if options.decode {
        ScoringPath::Decode
    } else {
        ScoringPath::Prompt
    };
    measure(spec, config, placement(options.resident), path).await
}

fn longest_chunk(bases: &[PathBuf]) -> Result<usize> {
    let mut longest = 0;
    for base in bases {
        longest = longest.max(KldBase::open(base)?.n_ctx);
    }
    Ok(longest)
}

fn paged_context(chunk: usize) -> usize {
    (chunk + KLD_PAGED_SLACK).max(KLD_PAGED_CONTEXT)
}

/// Sweep which layers' K/V cache a low bit width hurts.
pub async fn run_kv_layers(options: KvLayersOptions, global: GlobalOptions) -> Result<()> {
    initialize_logging();
    let name = options.name.unwrap_or_else(|| options.model_id.clone());
    let model = measured_model(
        options.model_id,
        options.tok_model_id,
        options.dtype,
        &global.token_source,
    )
    .await?;
    let mut spec = measuring_spec(model, options.device, &global.token_source);
    spec.runtime.paged_attn = Some(true);
    spec.runtime.paged_cache = PagedCacheSpec {
        context_len: Some(paged_context(longest_chunk(&options.kld_base)?)),
        cache_type: options.cache_type,
        ..Default::default()
    };
    let config = KvSweepConfig {
        bases: options.kld_base,
        probe: options.probe,
        layers: options.layers.map(|layers| layers.0),
        threshold: options.threshold,
        name,
    };
    let sweep = sweep_kv_layers(spec, &config).await?;
    if let Some(output) = options.output_path {
        std::fs::write(output, serde_json::to_string_pretty(&sweep)?)?;
    }
    println!("{}", serde_json::to_string_pretty(&sweep.profile)?);
    Ok(())
}

/// Collect a model's Hessians over a calibration text.
pub async fn run_hessians(options: HessiansOptions, global: GlobalOptions) -> Result<()> {
    initialize_logging();
    let model = measured_model(
        options.model_id,
        options.tok_model_id,
        ModelDType::BF16,
        &global.token_source,
    )
    .await?;
    let config = HessiansConfig {
        calibration_file: options.calibration_file,
        output: options.output_path,
        chunk_size: options.chunk_size,
        per_expert: options.per_expert,
        twin: options.twin,
        twin_free_routes: options.twin_free_routes,
        resident: options.resident,
    };
    measure(
        measuring_spec(model, options.device, &global.token_source),
        MeasureConfig::Hessians(config),
        placement(options.resident),
        ScoringPath::Prompt,
    )
    .await
}

/// Converts a `.cimatrix` to llama.cpp's imatrix under a GGUF's tensor names.
pub fn run_imatrix_convert(options: ImatrixConvertOptions) -> Result<()> {
    initialize_logging();
    let mapping = gguf_requantize::cimatrix_for_gguf(&options.cimatrix, &options.gguf)?;
    if !mapping.unmatched.is_empty() {
        info!(
            "{} entries bind to no tensor of the GGUF: {}",
            mapping.unmatched.len(),
            mapping.unmatched.join(", ")
        );
    }
    if mapping.unseen_experts > 0 {
        warn!(
            "{} expert slices saw no tokens; they take llama.cpp's stand-in importance",
            mapping.unseen_experts
        );
    }
    gguf_requantize::save_legacy_imatrix(&mapping.entries, &options.dataset, &options.output_path)?;
    info!(
        "Wrote {} entries to {}",
        mapping.entries.len(),
        options.output_path.display()
    );
    Ok(())
}

/// Writes Nemotron 3.5 Transcribe's audio GGUF from its checkpoint.
pub fn run_nemotron_transcribe_audio(options: NemotronTranscribeAudioOptions) -> Result<()> {
    initialize_logging();
    let written = gguf_requantize::write_nemotron_transcribe_audio_gguf(
        &options.model,
        &options.output_path,
    )?;
    info!(
        "Wrote {} audio tensors to {} ({:.1} MiB)",
        written,
        options.output_path.display(),
        std::fs::metadata(&options.output_path)?.len() as f64 / MIB
    );
    Ok(())
}

/// Writes a checkpoint's towers as one mmproj GGUF.
pub fn run_mmproj_quantize(options: MmprojOptions) -> Result<()> {
    initialize_logging();
    let summary = gguf_requantize::write_mmproj(
        &options.model,
        &options.output_path,
        options.matrix_type.as_deref(),
    )?;
    info!(
        "Wrote {} {} projector tensors to {} ({:.1} MiB)",
        summary.tensors,
        summary.architecture,
        options.output_path.display(),
        summary.bytes as f64 / MIB
    );
    Ok(())
}

/// Lays the world-generation checkpoints out for distribution.
pub fn run_worldgen_quantize(options: WorldgenQuantizeOptions) -> Result<()> {
    initialize_logging();
    let files = inference_jobs::worldgen_package::write_worldgen_package(
        &options.models,
        &options.output_path,
        &options.matrices,
    )?;
    for file in &files {
        match &file.gguf {
            Some(summary) => report_gguf(&file.path, summary),
            None => info!(
                "Placed {} ({:.1} MiB)",
                file.path.display(),
                file.bytes as f64 / MIB
            ),
        }
    }
    let total: u64 = files.iter().map(|f| f.bytes).sum();
    info!(
        "{} files, {:.1} GiB",
        files.len(),
        total as f64 / MIB / 1024.0
    );
    Ok(())
}

fn report_gguf(path: &Path, summary: &inference_api::GgufWriteSummary) {
    let types = summary
        .types
        .iter()
        .map(|(name, count)| format!("{count} {name}"))
        .collect::<Vec<_>>()
        .join(", ");
    info!(
        "Wrote {} ({:.1} MiB): {types}",
        path.display(),
        summary.bytes as f64 / MIB
    );
}

/// Run UQFF quantization and generation, supporting multiple ISQ types.
pub async fn run_quantize(model_type: QuantizeModelType, global: GlobalOptions) -> Result<()> {
    initialize_logging();

    let isq_values = get_isq_values(&model_type);
    let base_output = get_output_path(&model_type).clone();
    let file_mode = base_output.extension().is_some_and(|ext| ext == "uqff");
    let model_id = get_model_id(&model_type).to_string();
    let no_readme = get_no_readme(&model_type);
    let (flag_base_model, flag_repo_id) = get_readme_overrides(&model_type);

    // Expand numeric ISQ shorthands into concrete variants (both Metal and non-Metal),
    // then deduplicate by IsqType.
    let mut seen_strings = HashSet::new();
    let mut seen_types = HashSet::new();
    let mut expanded_isq: Vec<IsqType> = Vec::new();
    for val in isq_values {
        if !seen_strings.insert(val.to_lowercase()) {
            warn!("Duplicate --isq value '{}'; skipping.", val);
            continue;
        }
        let types = expand_isq_value(val)?;
        for tp in types {
            if seen_types.insert(tp) {
                expanded_isq.push(tp);
            }
        }
    }

    // Multiple expanded ISQ types require directory output mode
    if expanded_isq.len() > 1 && file_mode {
        anyhow::bail!(
            "Cannot use multiple --isq values with a .uqff output path (ISQ setting produced multiple expanded ISQ values). \
             Use a directory path (e.g., -o output/) to auto-name files per ISQ type."
        );
    }

    let effective_output = if file_mode {
        base_output.clone()
    } else if expanded_isq.len() == 1 {
        base_output.join(format!("{}.uqff", expanded_isq[0]))
    } else {
        base_output.clone()
    };
    let write_uqff = UqffWriteConfig::with_types(effective_output.clone(), expanded_isq.clone())
        .artifact_only()
        .with_report_metadata(
            Some(flag_base_model.clone().unwrap_or_else(|| model_id.clone())),
            flag_repo_id.clone(),
        );
    let requested = expanded_isq
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");

    let (model_selected, cpu, device_layers) = convert_to_model_selected(&model_type, write_uqff)?;
    let model_selected = resolve_model_source(
        model_selected,
        &global.token_source,
        cpu,
        QuantPolicy::GgufInput,
    )
    .await?
    .model;
    if !file_mode {
        std::fs::create_dir_all(&base_output)?;
    }
    info!(
        "Starting UQFF generation for ISQ=[{}] -> `{}`",
        requested,
        effective_output.display()
    );
    let is_multimodal = matches!(&model_type, QuantizeModelType::Multimodal { .. })
        || matches!(
            &model_selected,
            ModelSelected::GGUF {
                mmproj_filename: Some(_),
                ..
            }
        );

    // Loading with write_uqff set writes the files; the engine is shut down once it has.
    let spec = EngineSpec {
        model: Some(model_selected),
        model_id: None,
        runtime: RuntimeSpec {
            device: cpu.then(|| "cpu".to_string()),
            max_seqs: Some(1),
            prefix_cache_n: Some(0),
            paged_attn: Some(false),
            token_source: Some(global.token_source.to_string()),
            device_layers,
            ..Default::default()
        },
        ..Default::default()
    };
    let engine = Engine::load(spec).await?;
    engine.shutdown().await.map_err(anyhow::Error::msg)?;

    info!("UQFF generation for ISQ=[{}] complete!", requested);

    // Generate README.md model card and upload hint in directory mode
    if !file_mode {
        let (base_model, repo_id) = if no_readme {
            (model_id.clone(), flag_repo_id)
        } else if flag_base_model.is_some() || flag_repo_id.is_some() {
            // CLI flags provided, skip interactive prompts
            (
                flag_base_model.unwrap_or_else(|| model_id.clone()),
                flag_repo_id,
            )
        } else {
            prompt_readme_details(&model_id)
        };

        if !no_readme
            && let Err(e) =
                generate_model_card(&base_output, &base_model, repo_id.as_deref(), is_multimodal)
        {
            warn!("Failed to generate README.md: {}", e);
        }

        print_upload_hint(&base_output, repo_id.as_deref(), &model_id);
    }

    Ok(())
}

/// Prompt the user for base model and upload destination to populate the README.
fn prompt_readme_details(default_model_id: &str) -> (String, Option<String>) {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    // Ask for base model
    eprintln!();
    eprint!("Base model for the README (press Enter for '{default_model_id}'): ",);
    io::stderr().flush().ok();
    let base_model = lines
        .next()
        .and_then(|l| l.ok())
        .map(|l| l.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_model_id.to_string());

    // Ask for upload destination
    eprint!("HF repo where this will be uploaded (e.g. 'user/model-UQFF', press Enter to skip): ");
    io::stderr().flush().ok();
    let repo_id = lines
        .next()
        .and_then(|l| l.ok())
        .map(|l| l.trim().to_string())
        .filter(|s| !s.is_empty());

    eprintln!();
    (base_model, repo_id)
}

/// Generate a README.md model card in the UQFF output directory.
fn generate_model_card(
    output_dir: &Path,
    base_model: &str,
    repo_id: Option<&str>,
    is_multimodal: bool,
) -> Result<()> {
    // Scan the output directory for .uqff files and group by prefix
    let mut groups: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for entry in std::fs::read_dir(output_dir)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("uqff") {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
                // Group shards: strip trailing numeric suffix (e.g., "q4k-0" -> "q4k")
                let key = if let Some((pre, suf)) = stem.rsplit_once('-') {
                    if suf.chars().all(|c| c.is_ascii_digit()) {
                        pre.to_string()
                    } else {
                        stem.to_string()
                    }
                } else {
                    stem.to_string()
                };
                groups.entry(key).or_default().push(path);
            }
        }
    }

    if groups.is_empty() {
        warn!("No .uqff files found in output directory, skipping README.md generation");
        return Ok(());
    }

    let repo_display = repo_id.unwrap_or("<REPO_ID>");

    let has_afq = groups.keys().any(|k| k.to_lowercase().starts_with("afq"));
    let afq_note = if has_afq {
        "**Note:** AFQ variants are optimized for Apple Silicon / Metal."
    } else {
        ""
    };

    let mut output = format!(
        r#"---
tags:
  - uqff
  - inference.rs
base_model: {base_model}
base_model_relation: quantized
---

# `{base_model}`, UQFF quantization

Generated with [inference.rs](https://github.com/christopherthompson81/inference.rs) {inference_version}. Documentation: [UQFF docs](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/quantization/uqff.mdx).

1) **Flexible** 🌀: Multiple quantization formats in *one* file format with *one* framework to run them all.
2) **Versioned**: Embedded semantic-version metadata lets inference.rs detect incompatible artifacts before loading.
3) **Easy** 🤗: Download UQFF models *easily* and *quickly* from Hugging Face, or use a local file.
4) **Customizable** 🛠️: Make and publish your own UQFF files in minutes.

## Install

Install [inference.rs](https://github.com/christopherthompson81/inference.rs) ([full guide](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/quickstart.mdx)):

**Linux/macOS:**
```
curl --proto '=https' --tlsv1.2 -sSf https://raw.githubusercontent.com/christopherthompson81/inference.rs/master/install.sh | sh
```

**Windows (PowerShell):**
```
irm https://raw.githubusercontent.com/christopherthompson81/inference.rs/master/install.ps1 | iex
```

## Examples

{afq_note}

|Quantization|Command|
|--|--|
"#,
        inference_version = inference_api::INFERENCE_RS_VERSION,
    );

    let model_type = if is_multimodal { "multimodal " } else { "" };

    for (prefix, paths) in &groups {
        // Sort shards by numeric suffix
        let mut paths_sorted = paths.clone();
        paths_sorted.sort_by_key(|p| {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
            if let Some((_, suf)) = stem.rsplit_once('-') {
                suf.parse::<u64>().unwrap_or(u64::MAX)
            } else {
                u64::MAX
            }
        });

        // Use only the first shard file (auto-discovery handles the rest)
        let first_file = paths_sorted[0]
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();

        let quant_name = prefix.to_uppercase();
        output += &format!(
            "|{quant_name}|`inference run {model_type}-m {repo_display} --from-uqff {first_file}`|\n"
        );
    }

    let readme_path = output_dir.join("README.md");
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&readme_path)?;
    file.write_all(output.as_bytes())?;

    info!("Generated model card at `{}`", readme_path.display());
    Ok(())
}

/// Print the hf cli upload command for the user.
fn print_upload_hint(output_dir: &Path, repo_id: Option<&str>, model_id: &str) {
    let repo = if let Some(id) = repo_id {
        id.to_string()
    } else {
        let model_name = Path::new(model_id)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(model_id);
        format!("<YOUR_USERNAME>/{model_name}-UQFF")
    };

    info!("To upload your UQFF to Hugging Face, run:");
    info!(
        "  hf upload {repo} {} --repo-type model --private",
        output_dir.display()
    );
}

/// The `ModelSelected` to load for UQFF output: quantize's arguments go through `serve`'s conversion.
fn convert_to_model_selected(
    model_type: &QuantizeModelType,
    write_uqff: UqffWriteConfig,
) -> Result<(ModelSelected, bool, Option<Vec<String>>)> {
    let mut model_type = as_model_type(model_type);
    serve::normalize_quant_flags(&mut model_type)?;
    let (cpu, device_layers) = extract_device_settings(&model_type);
    let mut selected =
        serve::convert_to_model_selected(&model_type, &MatformerSelection::default())?;
    *selected
        .write_uqff_mut()
        .expect("every kind quantize accepts can write a UQFF") = Some(write_uqff);
    Ok((selected, cpu, device_layers))
}

fn as_model_type(model_type: &QuantizeModelType) -> ModelType {
    let source =
        |model: &QuantizeModelSourceOptions, arch: Option<NormalLoaderType>| ModelSourceOptions {
            model_id: model
                .model_id
                .clone()
                .expect("quantize model source was normalized"),
            tokenizer: model.tokenizer.clone(),
            arch,
            dtype: model.dtype,
            hf_overrides: None,
            max_model_len: None,
            residual_activations: None,
        };
    let quantization =
        |options: &QuantizeQuantizationOptions, quant: Option<String>| QuantizationOptions {
            quant,
            in_situ_quant: None,
            from_uqff: None,
            isq_organization: options.isq_organization,
            imatrix: options.imatrix.clone(),
            calibration_file: options.calibration_file.clone(),
        };
    let multimodal = |options: &QuantizeMultimodalOptions| MultimodalOptions {
        encoder_cache_memory_mb: None,
        max_edge: options.max_edge,
        max_num_images: options.max_num_images,
        max_image_length: options.max_image_length,
    };
    match model_type {
        QuantizeModelType::Auto {
            model,
            quantization: options,
            device,
            multimodal: multimodal_options,
            ..
        } => ModelType::Auto {
            model: source(model, None),
            format: model.format.to_format_options(),
            adapter: AdapterOptions::default(),
            quantization: quantization(options, model.quant.clone()),
            device: device_options(device),
            cache: CacheOptions::default(),
            multimodal: multimodal(multimodal_options),
        },
        QuantizeModelType::Text {
            model,
            arch,
            quantization: options,
            device,
            ..
        } => ModelType::Text {
            model: source(model, arch.clone()),
            format: model.format.to_format_options(),
            adapter: AdapterOptions::default(),
            quantization: quantization(options, model.quant.clone()),
            device: device_options(device),
            cache: CacheOptions::default(),
        },
        QuantizeModelType::Multimodal {
            model,
            quantization: options,
            device,
            multimodal: multimodal_options,
            ..
        } => ModelType::Multimodal {
            model: source(model, None),
            format: model.format.to_format_options(),
            adapter: MultimodalAdapterOptions::default(),
            quantization: quantization(options, model.quant.clone()),
            device: device_options(device),
            cache: CacheOptions::default(),
            multimodal: multimodal(multimodal_options),
        },
        QuantizeModelType::Embedding {
            model,
            quantization: options,
            device,
            ..
        } => ModelType::Embedding {
            model: ModelSourceOptions {
                model_id: model.model_id.clone(),
                tokenizer: model.tokenizer.clone(),
                arch: None,
                dtype: model.dtype,
                hf_overrides: None,
                max_model_len: None,
                residual_activations: None,
            },
            format: FormatOptions::default(),
            quantization: quantization(options, None),
            device: device_options(device),
            cache: CacheOptions::default(),
        },
    }
}

fn device_options(device: &QuantizeDeviceOptions) -> DeviceOptions {
    DeviceOptions {
        cpu: device.cpu,
        vulkan: false,
        device_layers: device.device_layers.clone(),
        topology: device.topology.clone(),
        hf_cache: device.hf_cache.clone(),
        max_seq_len: device.max_seq_len,
        max_batch_size: device.max_batch_size,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use clap::Parser;

    use super::*;
    use crate::args::{Cli, Command, ModelType, QuantizeCommand, resolve_quantize_command};

    fn parse(args: &[&str]) -> QuantizeModelType {
        let cli = Cli::try_parse_from(
            ["inference", "quantize"]
                .into_iter()
                .chain(args.iter().copied()),
        )
        .unwrap();
        let Command::Quantize {
            model_type,
            default_quantize,
        } = cli.command
        else {
            unreachable!()
        };
        match resolve_quantize_command(model_type, default_quantize).unwrap() {
            QuantizeCommand::Uqff(model_type) => *model_type,
            QuantizeCommand::Asr(_)
            | QuantizeCommand::HiDreamO1(_)
            | QuantizeCommand::Worldgen(_)
            | QuantizeCommand::Gguf(_)
            | QuantizeCommand::Imatrix(_)
            | QuantizeCommand::NemotronTranscribeAudio(_)
            | QuantizeCommand::Mmproj(_)
            | QuantizeCommand::Exl3(_)
            | QuantizeCommand::Hessians(_)
            | QuantizeCommand::KvLayers(_)
            | QuantizeCommand::Recipe(_)
            | QuantizeCommand::Kld(_) => {
                unreachable!("these tests quantize UQFF")
            }
        }
    }

    #[test]
    fn multimodal_model_card_commands_parse() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("q4k.uqff"), []).unwrap();

        generate_model_card(&root, "org/base", Some("org/quantized"), true).unwrap();
        let readme = fs::read_to_string(root.join("README.md")).unwrap();
        let command = readme
            .lines()
            .find(|line| line.starts_with("|Q4K|"))
            .and_then(|line| line.split('`').nth(1))
            .expect("Q4K command in generated model card");
        assert_eq!(
            command,
            "inference run multimodal -m org/quantized --from-uqff q4k.uqff"
        );

        let cli = Cli::try_parse_from(command.split_whitespace()).unwrap();
        let Command::Run {
            model_type:
                Some(ModelType::Multimodal {
                    model,
                    quantization,
                    ..
                }),
            ..
        } = cli.command
        else {
            panic!("expected a multimodal run command")
        };
        assert_eq!(model.model_id, "org/quantized");
        assert_eq!(quantization.from_uqff.as_deref(), Some("q4k.uqff"));

        fs::remove_dir_all(root).unwrap();
    }

    async fn resolved(
        model_type: &QuantizeModelType,
        output: &Path,
        isq: IsqType,
    ) -> Result<ModelSelected> {
        let write_uqff = UqffWriteConfig::with_types(output.to_path_buf(), vec![isq]);
        let (selected, _, _) = convert_to_model_selected(model_type, write_uqff)?;
        let resolved = resolve_model_source(
            selected,
            &inference_api::engine::TokenSource::None,
            true,
            QuantPolicy::GgufInput,
        )
        .await?;
        Ok(resolved.model)
    }

    #[tokio::test]
    async fn gguf_artifact_and_projector_are_selected_for_uqff_output() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        for file in [
            "model-Q4_K_S.gguf",
            "model-Q4_K_M.gguf",
            "mmproj-F16.gguf",
            "mmproj-BF16.gguf",
        ] {
            fs::write(root.join(file), []).unwrap();
        }
        let output = root.join("output.uqff");
        let model_type = parse(&[
            "-m",
            &root.to_string_lossy(),
            "--quant",
            "4",
            "--isq",
            "q8_0",
            "--dtype",
            "bf16",
            "-o",
            &output.to_string_lossy(),
        ]);
        assert_eq!(get_isq_values(&model_type), ["q8_0"]);

        let selected = resolved(&model_type, &output, IsqType::Q8_0).await.unwrap();
        let ModelSelected::GGUF {
            quantized_filename,
            mmproj_filename,
            write_uqff,
            ..
        } = selected
        else {
            panic!("expected GGUF source")
        };
        assert_eq!(quantized_filename, "model-Q4_K_M.gguf");
        assert_eq!(mmproj_filename.as_deref(), Some("mmproj-BF16.gguf"));
        let write_uqff = write_uqff.expect("GGUF source should write UQFF");
        assert_eq!(write_uqff.output, output);
        assert_eq!(write_uqff.types, [IsqType::Q8_0]);

        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn exact_gguf_preserves_asset_and_projector_overrides() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("model-Q4_K_M.gguf"), []).unwrap();
        fs::write(root.join("custom-mmproj.gguf"), []).unwrap();
        let output = root.join("output.uqff");
        let model_type = parse(&[
            "-m",
            &root.to_string_lossy(),
            "-f",
            "model-Q4_K_M.gguf",
            "--mmproj",
            "custom-mmproj.gguf",
            "--tok-model-id",
            "org/base",
            "--isq",
            "q5k",
            "-o",
            &output.to_string_lossy(),
        ]);

        let selected = resolved(&model_type, &output, IsqType::Q5K).await.unwrap();
        let ModelSelected::GGUF {
            tok_model_id,
            quantized_filename,
            mmproj_filename,
            ..
        } = selected
        else {
            panic!("expected GGUF source")
        };
        assert_eq!(tok_model_id.as_deref(), Some("org/base"));
        assert_eq!(quantized_filename, "model-Q4_K_M.gguf");
        assert_eq!(mmproj_filename.as_deref(), Some("custom-mmproj.gguf"));

        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn direct_local_gguf_discovers_only_a_sibling_projector() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        let unrelated = root.join("unrelated");
        fs::create_dir_all(&unrelated).unwrap();
        let model_path = root.join("model.gguf");
        fs::write(&model_path, []).unwrap();
        fs::write(root.join("mmproj-BF16.gguf"), []).unwrap();
        fs::write(root.join("model.safetensors"), []).unwrap();
        fs::write(unrelated.join("mmproj-BF16.gguf"), []).unwrap();
        let output = root.join("output.uqff");
        let model_type = parse(&[
            "-f",
            &model_path.to_string_lossy(),
            "--isq",
            "q4k",
            "-o",
            &output.to_string_lossy(),
        ]);

        let selected = resolved(&model_type, &output, IsqType::Q4K).await.unwrap();
        let ModelSelected::GGUF {
            quantized_filename,
            mmproj_filename,
            ..
        } = selected
        else {
            panic!("expected GGUF source")
        };
        assert_eq!(quantized_filename, "model.gguf");
        assert_eq!(mmproj_filename.as_deref(), Some("mmproj-BF16.gguf"));

        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn multimodal_gguf_requires_a_projector() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("model-Q4_K_M.gguf"), []).unwrap();
        let output = root.join("output.uqff");
        let model_type = parse(&[
            "multimodal",
            "-m",
            &root.to_string_lossy(),
            "-f",
            "model-Q4_K_M.gguf",
            "--isq",
            "q4k",
            "-o",
            &output.to_string_lossy(),
        ]);

        let error = resolved(&model_type, &output, IsqType::Q4K)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("projector"), "{error}");

        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn mixed_source_directory_requires_explicit_gguf_format() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("model-Q4_K_M.gguf"), []).unwrap();
        fs::write(root.join("model.safetensors"), []).unwrap();
        let output = root.join("output.uqff");
        let root_arg = root.to_string_lossy().into_owned();
        let output_arg = output.to_string_lossy().into_owned();
        let args = [
            "-m",
            root_arg.as_str(),
            "--quant",
            "4",
            "--isq",
            "q8_0",
            "-o",
            output_arg.as_str(),
        ];

        let ambiguous = parse(&args);
        let error = resolved(&ambiguous, &output, IsqType::Q8_0)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("--format gguf"), "{error}");

        let mut explicit_args = args.to_vec();
        explicit_args.extend(["--format", "gguf"]);
        let explicit = parse(&explicit_args);
        let selected = resolved(&explicit, &output, IsqType::Q8_0).await.unwrap();
        assert!(matches!(
            selected,
            ModelSelected::GGUF { ref quantized_filename, .. } if quantized_filename == "model-Q4_K_M.gguf"
        ));

        fs::remove_dir_all(root).unwrap();
    }
}
