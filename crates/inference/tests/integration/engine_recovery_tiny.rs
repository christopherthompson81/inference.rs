//! A panic on the engine thread ends the engine: the requests it held fail, and the next one finds a new engine that
//! answers as a freshly loaded one, with every K/V block and recurrent slot of the ended engine free.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use inference::{
    Model, ModelDType, MultimodalModelBuilder, PagedAttentionMetaBuilder, RequestBuilder,
    TextMessageRole, TextMessages, TextModelBuilder,
};
use inference_tensor::Tensor;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

#[path = "../support/llama_tiny.rs"]
mod llama;
#[path = "../support/llava_tiny.rs"]
mod llava;
#[path = "../support/traces.rs"]
mod traces;
use traces::Trace;

use crate::qwen3_5_text_tiny::{GRAPH_HEAD_DIM, tiny_dflash, tiny_qwen3_5_text};
use crate::small_vlm_tiny::picture;
use crate::tiny_harness::image_request;

const PROMPTS: [&str; 4] = [
    "hello",
    "tell me everything about the quick brown fox and the lazy dog it jumps over, from the start.",
    "one two three four five six seven",
    "tell me everything about the quick brown fox and the lazy dog it sleeps beside, to the end.",
];
const MAX_LEN: usize = 12;
// longer than the crash takes to arrive, so this request is decoding when the engine ends
const HELD_LEN: usize = 200;
// the failing request has decoded this many tokens, so it holds blocks, a slot and a drafter's state
const STEPS_BEFORE_PANIC: usize = 3;
const CRASHES: usize = 3;
const DRAFTS: usize = 2;
const DFLASH_WINDOW: usize = 16;
const PATIENCE: Duration = Duration::from_secs(60);
const POLL: Duration = Duration::from_millis(20);
const PANIC_TEXT: &str = "injected on the engine thread";
const ACTIVE_BLOCKS: &str = "inference_kv_cache_blocks_active";
const HELD_GAUGES: [&str; 5] = [
    ACTIVE_BLOCKS,
    "inference_kv_cache_blocks_available",
    "inference_kv_cache_blocks_prefix_cached",
    "inference_recurrent_state_slots_used",
    "inference_recurrent_state_snapshot_slots",
];

fn request(prompt: &str) -> RequestBuilder {
    RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, prompt))
}

async fn traces_of(model: &Model) -> anyhow::Result<Vec<(Trace, usize)>> {
    let mut traces = Vec::new();
    for prompt in PROMPTS {
        traces.push(traces::greedy(model, request(prompt), MAX_LEN).await?);
    }
    Ok(traces)
}

fn held(metrics: &PrometheusHandle) -> Vec<String> {
    let mut held = metrics
        .render()
        .lines()
        .filter(|line| HELD_GAUGES.iter().any(|gauge| line.starts_with(gauge)))
        .map(str::to_string)
        .collect::<Vec<_>>();
    held.sort();
    held
}

// What an idle engine holds: the last step publishes before the reply's blocks are free.
async fn held_idle(metrics: &PrometheusHandle) -> anyhow::Result<Vec<String>> {
    let started = Instant::now();
    loop {
        tokio::time::sleep(10 * POLL).await;
        let held = held(metrics);
        let busy = held
            .iter()
            .any(|line| line.starts_with(ACTIVE_BLOCKS) && !line.ends_with(" 0"));
        if !busy {
            return Ok(held);
        }
        anyhow::ensure!(
            started.elapsed() < PATIENCE,
            "an idle engine holds blocks: {held:?}"
        );
    }
}

// the gauges settle just after the last reply
async fn await_held(metrics: &PrometheusHandle, expected: &[String]) -> anyhow::Result<()> {
    let started = Instant::now();
    loop {
        let held = held(metrics);
        if held == expected {
            return Ok(());
        }
        anyhow::ensure!(
            started.elapsed() < PATIENCE,
            "held after a crash: {held:?}, by a fresh engine: {expected:?}"
        );
        tokio::time::sleep(POLL).await;
    }
}

// Ends the engine while one request decodes beside the one that panics.
async fn crash(model: &Model) -> anyhow::Result<()> {
    let (started, decoding) = tokio::sync::oneshot::channel();
    let held = traces::greedy_streamed(model, request(PROMPTS[1]), HELD_LEN, started);
    let failing = async {
        decoding.await?;
        let steps = AtomicUsize::new(0);
        let panics = move |logits: &Tensor, _: &[u32]| {
            assert!(
                steps.fetch_add(1, Ordering::Relaxed) < STEPS_BEFORE_PANIC,
                "{PANIC_TEXT}"
            );
            Ok(logits.clone())
        };
        let request = request(PROMPTS[2])
            .set_sampler_max_len(HELD_LEN)
            .add_logits_processor(Arc::new(panics));
        anyhow::Ok(model.send_chat_request(request).await)
    };
    let (held, failing) = tokio::time::timeout(PATIENCE, async { tokio::join!(held, failing) })
        .await
        .map_err(|_| anyhow::anyhow!("a request of the ended engine was never answered"))?;
    anyhow::ensure!(failing?.is_err(), "the panicking request was answered");
    anyhow::ensure!(held.is_err(), "the panic did not end the engine");
    Ok(())
}

async fn assert_recovers(load: impl AsyncFnOnce() -> anyhow::Result<Model>) -> anyhow::Result<()> {
    assert_recovers_drafting(load, false).await
}

async fn assert_recovers_drafting(
    load: impl AsyncFnOnce() -> anyhow::Result<Model>,
    drafts: bool,
) -> anyhow::Result<()> {
    let metrics = PrometheusBuilder::new().install_recorder()?;
    let model = load().await?;
    let expected = traces_of(&model).await?;
    anyhow::ensure!(drafts == (drafted(&model)? > 0), "drafts: {drafts}");
    let expected_held = held_idle(&metrics).await?;
    for crashed in 1..=CRASHES {
        crash(&model).await?;
        let after = traces_of(&model)
            .await
            .map_err(|e| anyhow::anyhow!("after crash {crashed}: {e:#}"))?;
        for (prompt, (after, expected)) in after.iter().zip(&expected).enumerate() {
            anyhow::ensure!(
                after.1 == expected.1 && traces::close(&after.0, &expected.0, tolerance()),
                "prompt {prompt} after crash {crashed}: {after:?}, before: {expected:?}"
            );
        }
        await_held(&metrics, &expected_held).await?;
    }
    Ok(())
}

fn tolerance() -> f32 {
    if cfg!(feature = "cuda") { 1e-2 } else { 1e-5 }
}

fn text(dir: &Path, device: &str) -> TextModelBuilder {
    let builder = TextModelBuilder::new(dir.to_string_lossy());
    if cfg!(feature = "cuda") {
        // decodes through captured graphs, which F32 does not
        builder.with_dtype(ModelDType::BF16)
    } else {
        builder.with_dtype(ModelDType::F32).with_device(device)
    }
}

fn paged() -> anyhow::Result<inference::PagedCacheSpec> {
    Ok(PagedAttentionMetaBuilder::default().build()?)
}

async fn plain_paged_model_on(device: &str) -> anyhow::Result<()> {
    let dir = llama::tiny_llama_checkpoint()?;
    assert_recovers(async || {
        Ok(text(dir.path(), device)
            .with_paged_attn(paged()?)
            .build()
            .await?)
    })
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_plain_paged_model_recovers() -> anyhow::Result<()> {
    plain_paged_model_on("cpu").await
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn a_plain_paged_model_recovers_on_metal() -> anyhow::Result<()> {
    plain_paged_model_on("metal:0").await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_plain_model_without_paged_attention_recovers() -> anyhow::Result<()> {
    let dir = llama::tiny_llama_checkpoint()?;
    assert_recovers(async || Ok(text(dir.path(), "cpu").build().await?)).await
}

async fn hybrid_paged_model_on(device: &str) -> anyhow::Result<()> {
    let dir = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    assert_recovers(async || {
        Ok(text(dir.path(), device)
            .with_paged_attn(paged()?)
            .build()
            .await?)
    })
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_hybrid_paged_model_recovers() -> anyhow::Result<()> {
    hybrid_paged_model_on("cpu").await
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn a_hybrid_paged_model_recovers_on_metal() -> anyhow::Result<()> {
    hybrid_paged_model_on("metal:0").await
}

// on one thread a load does no trial run, whose snapshot a restarted engine would not hold
#[tokio::test]
async fn a_hybrid_model_without_paged_attention_recovers() -> anyhow::Result<()> {
    let dir = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    assert_recovers(async || Ok(text(dir.path(), "cpu").build().await?)).await
}

async fn compressor_pool_on(device: &str) -> anyhow::Result<()> {
    let (dir, ..) = crate::deepseek_v4_vl_tiny::build_tiny_dsv4_vl(1, 0.0)?;
    assert_recovers(async || {
        let builder = MultimodalModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_paged_attn(paged()?);
        let builder = if cfg!(feature = "cuda") {
            builder
        } else {
            builder.with_device(device)
        };
        Ok(builder.build().await?)
    })
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_a_compressor_pool_recovers() -> anyhow::Result<()> {
    compressor_pool_on("cpu").await
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_a_compressor_pool_recovers_on_metal() -> anyhow::Result<()> {
    compressor_pool_on("metal:0").await
}

async fn sliding_pool_on(device: &str) -> anyhow::Result<()> {
    let dir = crate::local_attention_tiny::tiny_gemma4()?;
    assert_recovers(async || {
        let builder = MultimodalModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_paged_attn(paged()?);
        let builder = if cfg!(feature = "cuda") {
            builder
        } else {
            builder.with_device(device)
        };
        Ok(builder.build().await?)
    })
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_a_sliding_pool_recovers() -> anyhow::Result<()> {
    sliding_pool_on("cpu").await
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_a_sliding_pool_recovers_on_metal() -> anyhow::Result<()> {
    sliding_pool_on("metal:0").await
}

fn drafted(model: &Model) -> anyhow::Result<usize> {
    let stats = model.speculative_stats()?;
    Ok(stats.data.iter().map(|model| model.drafts).sum())
}

async fn external_drafter_on(device: &str) -> anyhow::Result<()> {
    let drafter = tiny_dflash(DFLASH_WINDOW)?;
    let dir = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    assert_recovers_drafting(
        async || {
            Ok(text(dir.path(), device)
                .with_paged_attn(paged()?)
                .with_mtp_model(drafter.path().to_string_lossy(), Some(DRAFTS))
                .build()
                .await?)
        },
        true,
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_an_external_drafter_recovers() -> anyhow::Result<()> {
    external_drafter_on("cpu").await
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_an_external_drafter_recovers_on_metal() -> anyhow::Result<()> {
    external_drafter_on("metal:0").await
}

async fn builtin_drafter_on(device: &str) -> anyhow::Result<()> {
    let dir = tiny_qwen3_5_text(GRAPH_HEAD_DIM, true)?;
    assert_recovers_drafting(
        async || {
            Ok(text(dir.path(), device)
                .with_paged_attn(paged()?)
                .with_builtin_mtp(Some(DRAFTS))
                .build()
                .await?)
        },
        true,
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_a_builtin_drafter_recovers() -> anyhow::Result<()> {
    builtin_drafter_on("cpu").await
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_a_builtin_drafter_recovers_on_metal() -> anyhow::Result<()> {
    builtin_drafter_on("metal:0").await
}

// An operation that is no generation finds the ended engine as well.
#[tokio::test(flavor = "multi_thread")]
async fn an_operation_restarts_an_ended_engine() -> anyhow::Result<()> {
    let dir = llama::tiny_llama_checkpoint()?;
    let model = text(dir.path(), "cpu").build().await?;
    let body = serde_json::json!({ "text": PROMPTS[0] }).to_string();
    let expected = model.tokenize_json(body.as_bytes()).await?;
    crash(&model).await?;
    assert_eq!(model.tokenize_json(body.as_bytes()).await?, expected);
    Ok(())
}

// The processor unwraps the crop size its config lacks, so it panics on a picture: that request alone fails.
#[tokio::test(flavor = "multi_thread")]
async fn a_panic_reading_a_picture_fails_only_its_request() -> anyhow::Result<()> {
    let dir = llava::tiny_llava15()?;
    let path = dir.path().join("preprocessor_config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    config.as_object_mut().unwrap().remove("crop_size");
    std::fs::write(path, config.to_string())?;
    for paged_attn in [false, true] {
        let builder = MultimodalModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .with_prefix_cache_n(None);
        let builder = if paged_attn {
            builder.with_paged_attn(paged()?)
        } else {
            builder
        };
        let model = builder.build().await?;
        let (started, _) = tokio::sync::oneshot::channel();
        let alone = traces::greedy_streamed(&model, request(PROMPTS[0]), HELD_LEN, started).await?;

        let (started, decoding) = tokio::sync::oneshot::channel();
        let beside = traces::greedy_streamed(&model, request(PROMPTS[0]), HELD_LEN, started);
        let failing = async {
            decoding.await?;
            let request = image_request("Describe.", vec![picture((56, 56))], 1);
            anyhow::Ok(model.send_chat_request(request).await)
        };
        let (beside, failing) = tokio::join!(beside, failing);
        let error = failing?.expect_err("the picture cannot be read");
        assert!(
            matches!(&error, inference::error::Error::Api(e) if e.kind == inference::ApiErrorKind::Internal),
            "{error:?}"
        );
        let beside = beside?;
        assert!(
            traces::close(&beside, &alone, tolerance()),
            "paged {paged_attn}: {beside:?} beside the panic, {alone:?} alone"
        );
    }
    Ok(())
}
