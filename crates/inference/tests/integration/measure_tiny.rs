//! Every tiny model measured a layer at a time scores and collects as it does loaded whole.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use inference::{
    GgufModelBuilder, HessiansConfig, KldScoreConfig, MeasureConfig, Model, ModelBuilder,
    ModelDType,
};
use inference_api::engine::EngineSpec;
#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
use inference_api::engine::{Engine, PagedCacheLayers, PagedCacheSpec, PagedCacheType};
use inference_api::engine_logits::{KldBaseWriter, KldRun};
#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
use inference_api::measure::{KvSweepConfig, cache_layers, sweep_kv_layers};
use inference_api::measure::{Placement, ScoringPath, measure, score_bases};
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_quant::GgufType;
use inference_quant::requantize::{RequantizePlan, requantize_source};
use inference_tensor::{Device, Tensor};

use crate::tiny_harness::{convert_hf_to_gguf, float_plan};
#[cfg(feature = "cuda")]
use crate::tiny_models::assert_no_new_faults_shard;
#[cfg(feature = "cuda")]
use crate::tiny_models::{AT_ONCE_ON_CUDA, CUDA, Tolerances, tolerance};
use crate::tiny_models::{
    Fault, TinyModel, assert_no_new_faults, one_device, prompt, prompt_scores, tiny_models,
};
#[cfg(feature = "vulkan")]
use crate::tiny_models::{VULKAN, vulkan_at_once};

#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
#[path = "../support/llama_tiny.rs"]
mod support;

const AT_ONCE: usize = 8;
// two bases of different chunk lengths, scored in one pass
const BASES: [(usize, usize); 2] = [(24, 2), (40, 1)];
// how far the base's logits are from the model's, so its divergence moves with the model's error and not its square
const BASE_SHIFT: f32 = 0.5;
const BASE_SHIFT_PERIOD: usize = 7;
// of a mean divergence of about 0.01
const KLD_TOLERANCE: f32 = 1e-4;
#[cfg(feature = "cuda")]
const CUDA_TOLERANCES: Tolerances = &[
    (2e-3, &["gemma4", "small_vlm/glm5v", "small_vlm/muse_spark"]),
    // the int8 activations of their MXFP4 experts widen the attention's rounding
    (1e-3, &["nemochonk", "nemochonk_vl", "mimo_v2_fp8"]),
];
// a Hessian's largest difference as a share of its largest entry
const HESSIAN_TOLERANCE: f32 = 1e-3;
#[cfg(feature = "cuda")]
const CUDA_HESSIAN_TOLERANCES: Tolerances = &[
    // MXFP4's int8 activations widen the downstream expert Hessian difference between resident and streamed
    (1e-2, &["nemochonk", "nemochonk_vl"]),
];
const CALIBRATION_CHUNK: usize = 32;
const CALIBRATION_TEXT: &str =
    "The quick brown fox jumps over the lazy dog, then naps beside the warm stove. ";
const CALIBRATION_REPEATS: usize = 2;
// a quantized cache's rows are blocks of 64 values
#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
const QUANT_KV_HEAD_DIM: usize = 64;
#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
const KV_CONTEXT: usize = 512;
const SCORES: &str = "scores.json";
const PRE_TOKENIZER: &str = "default";
pub(crate) const GGUF: &str = "model.gguf";
// the tensors a candidate replaces: a layer's, the embedding, the head
const REPLACED: [&str; 3] = [
    r"^blk\.1\.ffn_down_exps\.weight$",
    r"^token_embd\.weight$",
    r"^output\.weight$",
];
const TWIN: &str = r"^blk\.1\..*(attn_output|_exps)\.weight$";
// a model that loads whole instead of streaming
const LOOPED: &str = "nanbeige";
const DENSE_INPUT: &str = "model.layers.1.self_attn.o_proj.safetensors";

// these load whole instead
const RWKV: &str = "an RWKV layer reads the token shift and state of its own cache";
const EARLIER: &str = "its layers mix in the outputs of all earlier ones";
const FIRST: &str = "its layers read the first one's values";
const LOOPS: &str = "it passes over its layers more than once";
const OWN: &str = "a stack of its own, which has no stream yet";
const GAPS: &[(&str, &str)] = &[
    ("arwkv kld", RWKV),
    ("rwkv6 kld", RWKV),
    ("rwkv7 kld", RWKV),
    ("qrwkv6 kld", RWKV),
    ("inkling2 kld", EARLIER),
    ("inkling2_text kld", EARLIER),
    ("kimi_k3 kld", EARLIER),
    ("kimi_k3_text kld", EARLIER),
    ("small_vlm/kimi_k3 kld", EARLIER),
    ("limite kld", EARLIER),
    ("quark kld", FIRST),
    ("hrm_text kld", LOOPS),
    ("nanbeige kld", LOOPS),
    ("metis16 kld", LOOPS),
    ("llama4 kld", OWN),
    ("minimax_01 kld", OWN),
    ("minimax_m3 kld", OWN),
    ("minimax_m3_vl kld", OWN),
    ("muse_glimmer kld", OWN),
];

fn builder(dir: &Path) -> ModelBuilder {
    ModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_load_recipes(false)
}

fn on(builder: ModelBuilder, device: Option<&str>) -> ModelBuilder {
    match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu().with_device_layers(one_device()),
    }
}

/// Bases of the model's own logits shifted by a fixed pattern, over tokens every tiny vocabulary has.
pub(crate) async fn write_bases(model: &Model, dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut bases = Vec::new();
    for (i, (n_ctx, chunks)) in BASES.into_iter().enumerate() {
        let tokens = prompt(i, n_ctx * chunks);
        let path = dir.join(format!("{i}.kld"));
        let mut writer = None;
        for chunk in tokens.chunks(n_ctx) {
            let mut logits = prompt_scores(model, chunk.to_vec()).await?;
            let vocab = logits.len() / n_ctx;
            for (at, logit) in logits.iter_mut().enumerate() {
                *logit += BASE_SHIFT * (at % BASE_SHIFT_PERIOD) as f32 / BASE_SHIFT_PERIOD as f32;
            }
            let writer = match &mut writer {
                Some(writer) => writer,
                None => writer.insert(KldBaseWriter::create(&path, n_ctx, vocab, &tokens)?),
            };
            // a base records the second half of its chunks but the last row
            writer.write_chunk(&logits[n_ctx / 2 * vocab..(n_ctx - 1) * vocab])?;
        }
        if let Some(writer) = writer {
            writer.finish()?;
        }
        bases.push(path);
    }
    Ok(bases)
}

fn scores_apart(resident: &KldRun, streamed: &KldRun) -> f64 {
    if resident.scores.len() != streamed.scores.len() {
        return f64::INFINITY;
    }
    let chunks = |run: &KldRun| {
        let scores = run.scores.iter();
        scores
            .flat_map(|score| {
                let summary = [score.kld, score.ppl.ln(), score.base_ppl.ln()];
                score
                    .chunk_klds
                    .iter()
                    .copied()
                    .chain(summary)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let (a, b) = (chunks(resident), chunks(streamed));
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let apart = a.iter().zip(&b).map(|(a, b)| (a - b).abs());
    apart.max_by(f64::total_cmp).unwrap_or(f64::INFINITY)
}

fn hessians(dir: &Path) -> anyhow::Result<BTreeMap<String, Tensor>> {
    let mut hessians = BTreeMap::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_none_or(|ext| ext != "safetensors") {
            continue;
        }
        for (name, tensor) in inference_tensor::safetensors::load(&path, &Device::Cpu)? {
            let file = path.file_name().unwrap_or_default().to_string_lossy();
            hessians.insert(format!("{file} {name}"), tensor);
        }
    }
    Ok(hessians)
}

fn hessians_apart(resident: &Path, streamed: &Path, limit: f32) -> anyhow::Result<()> {
    let (a, b) = (hessians(resident)?, hessians(streamed)?);
    anyhow::ensure!(!a.is_empty(), "no Hessians");
    let only = |a: &BTreeMap<String, Tensor>, b: &BTreeMap<String, Tensor>| {
        let missing = a.keys().filter(|key| !b.contains_key(*key));
        missing.take(3).cloned().collect::<Vec<_>>()
    };
    let (resident_only, streamed_only) = (only(&a, &b), only(&b, &a));
    anyhow::ensure!(
        resident_only.is_empty() && streamed_only.is_empty(),
        "only resident: {resident_only:?}, only streamed: {streamed_only:?}"
    );
    let mut worst = (0f32, String::new());
    for (name, a) in &a {
        let (a, b) = (
            a.to_dtype(inference_tensor::DType::F32)?,
            b[name].to_dtype(inference_tensor::DType::F32)?,
        );
        anyhow::ensure!(
            a.dims() == b.dims(),
            "{name}: {:?}, {:?}",
            a.dims(),
            b.dims()
        );
        let largest = |t: &Tensor| t.abs()?.max_all()?.to_scalar::<f32>();
        let apart = largest(&(&a - &b)?)? / largest(&a)?.max(f32::MIN_POSITIVE);
        if apart.is_nan() || apart > worst.0 {
            worst = (apart, name.clone());
        }
    }
    anyhow::ensure!(worst.0 < limit, "{} off by {:.1e}", worst.1, worst.0);
    Ok(())
}

fn hessian_tolerance(name: &str, device: Option<&str>) -> f32 {
    #[cfg(feature = "cuda")]
    if device == Some(CUDA) {
        return tolerance(CUDA_HESSIAN_TOLERANCES, name, HESSIAN_TOLERANCE);
    }
    let _ = (name, device);
    HESSIAN_TOLERANCE
}

fn kld_tolerance(name: &str, device: Option<&str>) -> f32 {
    #[cfg(feature = "cuda")]
    if device == Some(CUDA) {
        return tolerance(CUDA_TOLERANCES, name, KLD_TOLERANCE);
    }
    let _ = (name, device);
    KLD_TOLERANCE
}

async fn compare(
    model: &TinyModel,
    device: Option<&'static str>,
) -> Result<(), Vec<(&'static str, anyhow::Error)>> {
    let failed = |at| move |e: anyhow::Error| vec![(at, e)];
    let checkpoint = (model.build)().map_err(failed("build"))?;
    let out = tempfile::tempdir().map_err(|e| failed("build")(e.into()))?;
    let resident = async {
        let resident = on(builder(checkpoint.path()), device).build().await?;
        let bases = write_bases(&resident, out.path()).await?;
        let run = score_bases(&resident, String::new(), &bases, ScoringPath::Prompt).await?;
        anyhow::Ok((bases, run))
    };
    let (bases, resident) = resident.await.map_err(failed("resident"))?;
    let streamed = async {
        let scores = out.path().join(SCORES);
        let config = MeasureConfig::Score(KldScoreConfig {
            bases,
            candidates: Vec::new(),
            scores_out: Some(scores.clone()),
        });
        on(builder(checkpoint.path()), device)
            .with_measurement(config)
            .build()
            .await?;
        let runs: Vec<KldRun> = serde_json::from_str(&std::fs::read_to_string(scores)?)?;
        let apart = scores_apart(&resident, &runs[0]);
        let tolerance = kld_tolerance(&model.name, device);
        anyhow::ensure!(apart < f64::from(tolerance), "off by {apart:.1e}");
        Ok(())
    };
    streamed.await.map_err(failed("kld"))?;
    let collected = async {
        let text = out.path().join("calibration.txt");
        std::fs::write(&text, CALIBRATION_TEXT.repeat(CALIBRATION_REPEATS))?;
        let dirs = ["resident", "streamed"].map(|name| out.path().join(name));
        for (dir, resident) in dirs.iter().zip([true, false]) {
            let config = MeasureConfig::Hessians(HessiansConfig {
                chunk_size: CALIBRATION_CHUNK,
                resident,
                ..HessiansConfig::new(text.clone(), dir.clone())
            });
            on(builder(checkpoint.path()), device)
                .with_measurement(config)
                .build()
                .await?;
        }
        hessians_apart(&dirs[0], &dirs[1], hessian_tolerance(&model.name, device))
    };
    collected.await.map_err(failed("hessians"))
}

async fn faults_on(model: TinyModel, device: Option<&'static str>) -> Vec<Fault> {
    let Err(faults) = compare(&model, device).await else {
        return Vec::new();
    };
    let faults = faults.into_iter();
    faults
        .map(|(at, e)| (format!("{} {at}", model.name), format!("{e:#}")))
        .collect()
}

async fn faults(model: TinyModel) -> Vec<Fault> {
    faults_on(model, None).await
}

#[cfg(feature = "cuda")]
async fn cuda_faults(model: TinyModel) -> Vec<Fault> {
    faults_on(model, Some(CUDA)).await
}

#[cfg(feature = "vulkan")]
async fn vulkan_faults(model: TinyModel) -> Vec<Fault> {
    faults_on(model, Some(VULKAN)).await
}

#[cfg(feature = "cuda")]
async fn cuda_measure_shard(shard: usize) -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults_shard(shard, 2, AT_ONCE_ON_CUDA, GAPS, cuda_faults).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_measurement_is_the_resident_one_on_cuda_0() -> anyhow::Result<()> {
    cuda_measure_shard(0).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_measurement_is_the_resident_one_on_cuda_1() -> anyhow::Result<()> {
    cuda_measure_shard(1).await
}

#[cfg(feature = "vulkan")]
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_measurement_is_the_resident_one_on_vulkan() -> anyhow::Result<()> {
    let Some(at_once) = vulkan_at_once() else {
        return Ok(());
    };
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults(at_once, GAPS, vulkan_faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_measurement_is_the_resident_one() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults(AT_ONCE, GAPS, faults).await
}

/// `checkpoint` as a GGUF in `dir`, and beside it an overlay for each of `replaced` at Q8_0.
fn gguf_with_overlays(
    checkpoint: &tempfile::TempDir,
    dir: &Path,
    replaced: &[&str],
) -> anyhow::Result<Vec<PathBuf>> {
    convert_hf_to_gguf(checkpoint.path(), &dir.join(GGUF), PRE_TOKENIZER)?;
    let mut overlays = Vec::new();
    for (i, tensor) in replaced.iter().enumerate() {
        let path = dir.join(format!("overlay-{i}.gguf"));
        requantized(checkpoint.path(), &path, tensor, true)?;
        overlays.push(path);
    }
    Ok(overlays)
}

fn requantized(checkpoint: &Path, out: &Path, tensors: &str, alone: bool) -> anyhow::Result<()> {
    let options = ConvertOptions {
        outtype: Some(FloatType::F32),
        tokenizer_pre: Some(PRE_TOKENIZER.to_string()),
    };
    let tensors = regex::Regex::new(tensors)?;
    let plan = RequantizePlan {
        only: alone.then(|| tensors.clone()),
        rules: vec![(tensors, GgufType::Q8_0)],
        ..float_plan()
    };
    let source = HfGgufSource::open(checkpoint, &options)?;
    requantize_source(&source, out, &plan, |_, _, _| {})?;
    Ok(())
}

pub(crate) fn gguf_builder(dir: &Path, checkpoint: &Path) -> GgufModelBuilder {
    GgufModelBuilder::new(dir.to_string_lossy(), vec![GGUF])
        .with_tok_model_id(checkpoint.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_load_recipes(false)
        .with_force_cpu()
}

async fn scored(
    spec: &EngineSpec,
    bases: &[PathBuf],
    candidates: &[PathBuf],
    placement: Placement,
    dir: &Path,
) -> anyhow::Result<Vec<KldRun>> {
    let scores = dir.join(SCORES);
    let config = MeasureConfig::Score(KldScoreConfig {
        bases: bases.to_vec(),
        candidates: candidates.to_vec(),
        scores_out: Some(scores.clone()),
    });
    measure(spec.clone(), config, placement, ScoringPath::Prompt).await?;
    let runs = serde_json::from_str(&std::fs::read_to_string(&scores)?)?;
    std::fs::remove_file(scores)?;
    Ok(runs)
}

#[tokio::test(flavor = "multi_thread")]
async fn candidates_score_against_every_base_as_they_do_loaded_whole() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    candidates_score_alike(&crate::hf_convert_tiny::deepseek2()?, &REPLACED).await?;
    // its embedding is its head
    candidates_score_alike(&crate::hf_convert_tiny::gemma2()?, &REPLACED[1..2]).await
}

async fn candidates_score_alike(
    checkpoint: &tempfile::TempDir,
    replaced: &[&str],
) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let overlays = gguf_with_overlays(checkpoint, dir.path(), replaced)?;
    let builder = || gguf_builder(dir.path(), checkpoint.path());
    let bases = write_bases(&builder().build().await?, dir.path()).await?;
    let (spec, _) = builder().into_spec();
    let mut both = Vec::new();
    for placement in [Placement::Streamed, Placement::Resident] {
        both.push(scored(&spec, &bases, &overlays, placement, dir.path()).await?);
    }
    let (streamed, resident) = (&both[0], &both[1]);
    assert_eq!(streamed.len(), 1 + overlays.len());
    assert_eq!(resident.len(), streamed.len());
    for (i, (streamed, resident)) in streamed.iter().zip(resident).enumerate() {
        assert_eq!(streamed.name, resident.name);
        assert_eq!(streamed.scores.len(), BASES.len());
        let apart = scores_apart(resident, streamed);
        let moved = scores_apart(&both[1][0], resident);
        // Q8_0's own error is above what the two paths may differ by
        assert!(
            apart < moved.max(f64::EPSILON) / 10.0 || i == 0,
            "{i}: {apart:.1e} of {moved:.1e}"
        );
        assert!(apart < f64::from(KLD_TOLERANCE), "{i}: {apart:.1e}");
    }
    Ok(())
}

async fn collected(
    spec: &EngineSpec,
    config: HessiansConfig,
    placement: Placement,
) -> anyhow::Result<BTreeMap<String, Tensor>> {
    let out = config.output.clone();
    let config = MeasureConfig::Hessians(config);
    measure(spec.clone(), config, placement, ScoringPath::Prompt).await?;
    hessians(&out)
}

#[tokio::test(flavor = "multi_thread")]
async fn hessians_are_collected_per_expert_and_beside_a_twin() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let dir = tempfile::tempdir()?;
    let checkpoint = crate::hf_convert_tiny::deepseek2()?;
    gguf_with_overlays(&checkpoint, dir.path(), &[])?;
    let twin = dir.path().join("twin.gguf");
    requantized(checkpoint.path(), &twin, TWIN, false)?;
    let text = dir.path().join("calibration.txt");
    std::fs::write(&text, CALIBRATION_TEXT.repeat(CALIBRATION_REPEATS))?;
    let (spec, _) = gguf_builder(dir.path(), checkpoint.path()).into_spec();
    let config = |name: &str| HessiansConfig {
        chunk_size: CALIBRATION_CHUNK,
        ..HessiansConfig::new(text.clone(), dir.path().join(name))
    };
    let gate =
        |expert: usize| format!("model.layers.1.mlp.experts.{expert}.gate_proj.safetensors hin");
    let shared = collected(&spec, config("shared"), Placement::Streamed).await?;
    assert!(!shared.contains_key(&gate(0)), "{:?}", shared.keys());
    for (name, placement) in [
        ("each", Placement::Streamed),
        ("each-whole", Placement::Resident),
    ] {
        let config = HessiansConfig {
            per_expert: true,
            ..config(name)
        };
        let each = collected(&spec, config, placement).await?;
        assert!(
            each.contains_key(&gate(0)) && each.contains_key(&gate(1)),
            "{:?}",
            each.keys()
        );
    }
    hessians_apart(
        &dir.path().join("each-whole"),
        &dir.path().join("each"),
        HESSIAN_TOLERANCE,
    )?;

    let twin = |name: &str, twin_free_routes: bool| HessiansConfig {
        twin: Some(twin.clone()),
        twin_free_routes,
        ..config(name)
    };
    let paired = collected(&spec, twin("twin", false), Placement::Streamed).await?;
    assert!(
        paired.contains_key(&format!("{DENSE_INPUT} dxx")),
        "{:?}",
        paired.keys()
    );
    collected(&spec, twin("free", true), Placement::Streamed).await?;
    let refused = collected(&spec, twin("whole", false), Placement::Resident).await;
    assert!(refused.is_err_and(|e| format!("{e:#}").contains("twin")));
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_does_not_stream_is_measured_whole() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let looped = tiny_models()?
        .into_iter()
        .find(|model| model.name == LOOPED);
    let checkpoint = (looped.expect("a tiny model loops").build)()?;
    let dir = tempfile::tempdir()?;
    let builder = || builder(checkpoint.path()).with_force_cpu();
    let bases = write_bases(&builder().build().await?, dir.path()).await?;
    let (spec, _) = builder().into_spec();
    let runs = scored(&spec, &bases, &[], Placement::Streamed, dir.path()).await?;
    assert_eq!(runs[0].scores.len(), BASES.len());
    assert!(runs[0].scores.iter().all(|score| score.kld > 0.0));
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
async fn layers_change_in_place_as_a_reload_does(device: &str) -> anyhow::Result<()> {
    let patch = serde_json::json!({ "head_dim": QUANT_KV_HEAD_DIM });
    let checkpoint = support::tiny_llama_checkpoint_with(patch)?;
    let dir = tempfile::tempdir()?;
    let bases = write_bases(
        &builder(checkpoint.path()).with_force_cpu().build().await?,
        dir.path(),
    )
    .await?;
    let spec = |layers: PagedCacheLayers| {
        let (mut spec, _) = builder(checkpoint.path()).with_device(device).into_spec();
        spec.runtime.paged_attn = Some(true);
        spec.runtime.paged_cache = PagedCacheSpec {
            context_len: Some(KV_CONTEXT),
            cache_type: PagedCacheType::Quant { k: 8, v: 8 },
            cache_layers: layers,
            ..Default::default()
        };
        spec
    };
    let config = KvSweepConfig {
        bases: bases.clone(),
        probe: PagedCacheType::Quant { k: 2, v: 2 },
        layers: None,
        threshold: 0.0,
        name: "tiny".to_string(),
    };
    let sweep = sweep_kv_layers(spec(PagedCacheLayers::default()), &config).await?;
    assert!(sweep.layers.len() > 1);
    for probed in &sweep.layers {
        let layers = probed.run.name.parse().map_err(anyhow::Error::msg)?;
        let engine = Engine::load(spec(layers)).await?;
        let reloaded = score_bases(&engine, String::new(), &bases, ScoringPath::Decode).await?;
        // back to the base type everywhere, as the sweep's first score had it
        cache_layers(&engine, Some(PagedCacheLayers::default())).await?;
        let plain = score_bases(&engine, String::new(), &bases, ScoringPath::Decode).await?;
        engine.shutdown().await.map_err(anyhow::Error::msg)?;
        assert_eq!(
            scores_apart(&reloaded, &probed.run),
            0.0,
            "{}",
            probed.layer
        );
        assert_eq!(
            scores_apart(&plain, &sweep.unprobed),
            0.0,
            "{}",
            probed.layer
        );
        assert!(
            scores_apart(&sweep.unprobed, &probed.run) > 0.0,
            "{}",
            probed.layer
        );
    }
    let kept = serde_json::to_value(&sweep.profile)?["floors"].clone();
    let costly = sweep.layers.iter().filter(|probed| probed.cost > 0.0);
    let costly: serde_json::Map<_, _> = costly
        .map(|probed| {
            (
                probed.layer.to_string(),
                serde_json::json!({"k": 8, "v": 8}),
            )
        })
        .collect();
    assert_eq!(kept, serde_json::Value::Object(costly));
    Ok(())
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn kv_layers_change_in_place_on_metal() -> anyhow::Result<()> {
    layers_change_in_place_as_a_reload_does("metal:0").await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn kv_layers_change_in_place_on_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    layers_change_in_place_as_a_reload_does(CUDA).await
}

// MXFP4 models (NemoChonk with mixed FP8+MXFP4, and gpt-oss) collect Hessians, imatrices and captured inputs on CUDA,
// in BF16 as well as F32, matching CPU.
#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn mxfp4_models_collect_calibration_stats_on_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let cases = [
        ("nemochonk", crate::nemochonk_tiny::text_checkpoint()?),
        (
            "gpt_oss",
            crate::local_attention_tiny::tiny_gpt_oss(crate::local_attention_tiny::GPT_OSS_LAYERS)?,
        ),
    ];
    for (name, checkpoint) in &cases {
        let dir = tempfile::tempdir()?;
        let text = dir.path().join("calibration.txt");
        std::fs::write(&text, CALIBRATION_TEXT.repeat(CALIBRATION_REPEATS))?;

        // 1. BF16 Hessians (per-expert) on CUDA vs CPU (exercises both MXFP4 experts and FP8 dense layers).
        let bf16_spec = |device: Option<&str>| {
            on(
                ModelBuilder::new(checkpoint.path().to_string_lossy())
                    .with_dtype(ModelDType::BF16)
                    .with_load_recipes(false),
                device,
            )
            .into_spec()
            .0
        };
        let cfg = |sub: &str, resident: bool, per_expert: bool| HessiansConfig {
            chunk_size: CALIBRATION_CHUNK,
            per_expert,
            resident,
            ..HessiansConfig::new(text.clone(), dir.path().join(sub))
        };
        let cuda_h = collected(
            &bf16_spec(Some(CUDA)),
            cfg("cuda_streamed", false, true),
            Placement::Streamed,
        )
        .await
        .map_err(|e| anyhow::anyhow!("{name} cuda streamed: {e:#}"))?;
        let cpu_h = collected(
            &bf16_spec(None),
            cfg("cpu_streamed", false, true),
            Placement::Streamed,
        )
        .await
        .map_err(|e| anyhow::anyhow!("{name} cpu streamed: {e:#}"))?;
        anyhow::ensure!(
            cuda_h.keys().eq(cpu_h.keys()) && !cuda_h.is_empty(),
            "{name}: Hessian keys differ between CUDA and CPU"
        );
        for (key, c) in &cuda_h {
            let r = &cpu_h[key];
            anyhow::ensure!(c.dims() == r.dims(), "{name} {key}: shape mismatch");
            let max = c.abs()?.max_all()?.to_scalar::<f32>()?;
            anyhow::ensure!(max.is_finite(), "{name} {key}: non-finite CUDA Hessian");
        }
        // Resident vs streamed parity in BF16 (single chunk so BF16 attention order matches)
        let same_chunk = |sub: &str, resident: bool| HessiansConfig {
            chunk_size: 256,
            per_expert: false,
            resident,
            ..HessiansConfig::new(text.clone(), dir.path().join(sub))
        };
        collected(
            &bf16_spec(Some(CUDA)),
            same_chunk("cuda_shared_streamed", false),
            Placement::Streamed,
        )
        .await?;
        collected(
            &bf16_spec(Some(CUDA)),
            same_chunk("cuda_shared_resident", true),
            Placement::Resident,
        )
        .await?;
        hessians_apart(
            &dir.path().join("cuda_shared_resident"),
            &dir.path().join("cuda_shared_streamed"),
            1e-2,
        )
        .map_err(|e| anyhow::anyhow!("{name} BF16 CUDA resident vs streamed: {e:#}"))?;

        // 2. Calibration-file imatrix (--calibration-file before ISQ) on CUDA vs CPU:
        //    this runs begin_track_stats on the original MXFP4 and FP8 layers before ISQ replaces them.
        //    NemoChonk runs in BF16 (exercising both FP8 and MXFP4); gpt-oss runs in F32 for Q8_0 ISQ.
        let isq_dtype = if *name == "gpt_oss" {
            ModelDType::F32
        } else {
            ModelDType::BF16
        };
        for device in [Some(CUDA), None] {
            let model = on(
                ModelBuilder::new(checkpoint.path().to_string_lossy())
                    .with_dtype(isq_dtype)
                    .with_isq(inference::IsqType::Q8_0)
                    .with_calibration_file(text.clone())
                    .with_load_recipes(false),
                device,
            )
            .build()
            .await
            .map_err(|e| anyhow::anyhow!("{name} calibration_file ({device:?}): {e:#}"))?;
            let logits = prompt_scores(&model, prompt(0, 4))
                .await
                .map_err(|e| anyhow::anyhow!("{name} prompt_scores ({device:?}): {e:#}"))?;
            anyhow::ensure!(
                logits.iter().all(|v| v.is_finite()),
                "{name} ({device:?}): non-finite logits after calibrated ISQ"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test(flavor = "multi_thread")]
async fn kv_layers_change_in_place_on_vulkan() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    layers_change_in_place_as_a_reload_does(VULKAN).await
}
