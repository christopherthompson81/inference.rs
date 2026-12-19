//! Muse Glimmer on a tiny random-weight checkpoint: an image prompt on the CPU, and external DFlash drafters on CUDA
//! whose drafts keep the target's greedy output across its sliding window.

use std::path::Path;

use image::{DynamicImage, Rgb, RgbImage};
use inference::{
    Model, ModelDType, MultimodalMessages, MultimodalModelBuilder, PagedAttentionMetaBuilder,
    RequestBuilder, TextMessageRole,
};

#[path = "../support/decode_graphs.rs"]
mod decode_graphs;
#[path = "../support/muse_glimmer_tiny.rs"]
mod support;
#[path = "../support/tiny_drafter.rs"]
mod tiny_drafter;
#[path = "../support/traces.rs"]
mod traces;

use support::{HIDDEN, SLIDING_WINDOW, TEXT_LAYERS, VOCAB, tiny_muse_glimmer};

const PROMPT: &str = "describe";
const IMAGE_SIDE: u32 = 56;
const IMAGE_MAX_LEN: usize = 4;
// the image's merged patches between its start and end tokens, in place of the template's one placeholder
const MIN_IMAGE_PROMPT_TOKENS: usize = 3;
// past the sliding window, so verify steps attend over a window that has dropped keys
const MAX_LEN: usize = 2 * SLIDING_WINDOW;
const DFLASH_BLOCK: usize = 4;
const DFLASH_N_PREDICT: usize = 2;
// every drafter layer windowed, which its decode graphs need
const DFLASH_WINDOW: usize = 32;
const DFLASH_COMPONENT: &str = "dflash";
// words of a prompt whose cached prefix reaches past the drafter's window, so its repeat hits the cache
const CACHED_PROMPT_WORDS: usize = 24;
const CACHED_PROMPT_DECODE: usize = 8;
// a sliding layer's output and the full layer's
const DRAFTER_TARGET: tiny_drafter::DrafterTarget = tiny_drafter::DrafterTarget {
    hidden: HIDDEN,
    vocab: VOCAB,
    taps: &[1, TEXT_LAYERS - 1],
};

// A deterministic gradient, so the vision tokens are the same every run.
fn image() -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(IMAGE_SIDE, IMAGE_SIDE, |x, y| {
        Rgb([
            (x * 255 / IMAGE_SIDE) as u8,
            (y * 255 / IMAGE_SIDE) as u8,
            90,
        ])
    }))
}

// An image reaches the text model as its merged patches, and the reply decodes from it.
#[tokio::test]
async fn an_image_prompt_decodes_on_the_cpu() -> anyhow::Result<()> {
    let checkpoint = tiny_muse_glimmer()?;
    let model = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let prompt_tokens = |request: RequestBuilder| {
        let model = &model;
        async move {
            let response = model
                .send_chat_request(
                    request
                        .set_sampler_max_len(IMAGE_MAX_LEN)
                        .set_sampler_topk(1),
                )
                .await?;
            anyhow::ensure!(
                response.usage.completion_tokens > 0,
                "the model generated nothing"
            );
            anyhow::Ok(response.usage.prompt_tokens)
        }
    };
    let text = prompt_tokens(RequestBuilder::from(
        MultimodalMessages::new().add_message(TextMessageRole::User, PROMPT),
    ))
    .await?;
    let with_image = prompt_tokens(RequestBuilder::from(
        MultimodalMessages::new().add_image_message(TextMessageRole::User, PROMPT, vec![image()]),
    ))
    .await?;
    anyhow::ensure!(
        with_image >= text + MIN_IMAGE_PROMPT_TOKENS,
        "an image prompt took {with_image} tokens to the text prompt's {text}"
    );
    Ok(())
}

async fn paged_model(checkpoint: &Path, drafter: Option<&Path>) -> anyhow::Result<Model> {
    let builder = MultimodalModelBuilder::new(checkpoint.to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    let builder = match drafter {
        Some(drafter) => builder.with_mtp_model(drafter.to_string_lossy(), Some(DFLASH_N_PREDICT)),
        None => builder,
    };
    Ok(builder.build().await?)
}

// The drafter drafts, its and the target's graphs replay (verify steps included), and greedy output is the target's own
async fn check_drafts_keep_greedy_output(drafter: &Path) -> anyhow::Result<()> {
    let snapshotter = decode_graphs::recorder();
    let checkpoint = tiny_muse_glimmer()?;
    let plain = paged_model(checkpoint.path(), None).await?;
    // concurrent rounds batch in arrival order, which moves this checkpoint's BF16 rows; solo runs schedule alike
    let expected = decode_graphs::solo_traces(&plain, MAX_LEN).await?;
    drop(plain);
    // drains the plain model's counters
    decode_graphs::Counters::take(&snapshotter);
    let model = paged_model(checkpoint.path(), Some(drafter)).await?;
    // before the rounds, so both models' solo prompts start from an empty prefix cache
    let traces = decode_graphs::solo_traces(&model, MAX_LEN).await?;
    decode_graphs::rounds(&model, MAX_LEN).await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_replayed(&counters);
    decode_graphs::assert_only_prompts_skip(&counters);
    decode_graphs::assert_component_replayed(&counters, DFLASH_COMPONENT);
    let stats = model.speculative_stats()?;
    let drafts: usize = stats.data.iter().map(|m| m.drafts).sum();
    anyhow::ensure!(drafts > 0, "the drafter never drafted: {stats:?}");
    // verify batches rows unlike plain decode, so a BF16 near tie may break the other way
    decode_graphs::assert_rounds_up_to_ties(&[traces], &[expected]);
    Ok(())
}

fn tiny_dflash() -> anyhow::Result<tempfile::TempDir> {
    tiny_drafter::tiny_drafter(
        &DRAFTER_TARGET,
        serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": DFLASH_BLOCK,
            "layer_types": ["sliding_attention"],
            "sliding_window": DFLASH_WINDOW,
        }),
        None,
    )
}

#[tokio::test]
async fn dflash_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dflash()?;
    check_drafts_keep_greedy_output(drafter.path()).await
}

// a prompt resumed from the prefix cache leaves the drafter the tokens it rebuilds its window from
#[tokio::test]
async fn a_cached_prompt_still_drafts() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_muse_glimmer()?;
    let drafter = tiny_dflash()?;
    let model = paged_model(checkpoint.path(), Some(drafter.path())).await?;
    let prompt = (0..CACHED_PROMPT_WORDS)
        .map(|i| format!("word{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let drafts = |model: &Model| -> anyhow::Result<usize> {
        Ok(model
            .speculative_stats()?
            .data
            .iter()
            .map(|m| m.drafts)
            .sum())
    };
    decode_graphs::prompt_trace(&model, &prompt, CACHED_PROMPT_DECODE).await?;
    let first = drafts(&model)?;
    anyhow::ensure!(first > 0, "the first request never drafted");
    decode_graphs::prompt_trace(&model, &prompt, CACHED_PROMPT_DECODE).await?;
    let second = drafts(&model)? - first;
    anyhow::ensure!(second > 0, "the repeated prompt never drafted");
    Ok(())
}

// DFlash 2: dynamic convs around each drafter sublayer and the candidate selector picking each draft
#[tokio::test]
async fn dflash2_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_drafter::tiny_dflash2(
        &DRAFTER_TARGET,
        serde_json::json!({
            "block_size": DFLASH_BLOCK,
            "layer_types": ["sliding_attention"],
            "sliding_window": DFLASH_WINDOW,
        }),
    )?;
    check_drafts_keep_greedy_output(drafter.path()).await
}

// DFlash 2 draft trees across sliding and full layers keep the target's greedy output and replay tree graphs
#[tokio::test]
async fn dflash2_draft_tree_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_muse_glimmer()?;
    let drafter = tiny_drafter::tiny_dflash2(
        &DRAFTER_TARGET,
        serde_json::json!({
            "block_size": DFLASH_BLOCK,
            "layer_types": ["sliding_attention"],
            "sliding_window": DFLASH_WINDOW,
        }),
    )?;
    let plain = paged_model(checkpoint.path(), None).await?;
    let expected = decode_graphs::solo_traces(&plain, MAX_LEN).await?;
    drop(plain);

    let snapshotter = decode_graphs::recorder();
    let model = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_BLOCK))
        .with_mtp_draft_tree()
        .build()
        .await?;
    let traces = decode_graphs::solo_traces(&model, MAX_LEN).await?;
    decode_graphs::rounds(&model, MAX_LEN).await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    anyhow::ensure!(
        counters.total("inference_speculative_tree_steps_total", &[]) > 0,
        "no step verified a tree: {counters:?}"
    );
    let target = ("component", "target");
    let events = |labels: &[(&str, &str)]| counters.total(decode_graphs::EVENTS, labels);
    anyhow::ensure!(
        events(&[target, ("event", "replay"), ("outcome", "success")]) > 0
            && events(&[target, ("outcome", "failure")]) == 0
            && events(&[target, ("event", "eager_fallback")]) == 0,
        "tree steps did not replay graphs: {counters:?}"
    );
    decode_graphs::assert_rounds_up_to_ties(&[traces], &[expected]);
    Ok(())
}
