//! The image and video input paths of the Qwen-VL models, and a LoRA adapter on one, on tiny random-weight checkpoints.

use std::path::Path;

use image::{DynamicImage, Rgb, RgbImage};
use inference::{
    LoraModelBuilder, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder,
    RequestBuilder, TextMessageRole, TextModelBuilder, VideoInput,
};
use inference_tensor::{Device, Tensor};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/qwen_vl_tiny.rs"]
mod support;
#[path = "../support/tiny_drafter.rs"]
mod tiny_drafter;
use support::{
    MOE_HIDDEN, QWEN3_5_MOE_VOCAB, tiny_exaone4_5, tiny_exaone4_5_mtp, tiny_flash_next_vl,
    tiny_qwen2_5_vl, tiny_qwen2_vl, tiny_qwen3_5_moe, tiny_qwen3_5_moe_mtp, tiny_qwen3_5_mtp,
    tiny_qwen3_vl, tiny_qwen3_vl_moe,
};

const PROMPT: &str = "describe";
// Long enough that a shared prefix runs past the media into whole paged blocks; paged hits never end inside media.
const LONG_PROMPT: &str = "describe every part of this picture in order, from the top left corner to the bottom right one.";
const MAX_LEN: usize = 6;
// Shorter than LONG_PROMPT, so a window that leaked into the mask would cut what the prompt attends to
const UNUSED_WINDOW: usize = 2;
// Side lengths that resize to different patch grids, so each image yields its own token count.
const IMAGE_SIDES: [(u32, u32); 2] = [(56, 56), (84, 56)];
const VIDEO_FRAMES: usize = 4;
const VIDEO_FPS: f64 = 2.0;

const ON_GPU: bool = cfg!(any(feature = "cuda", feature = "metal"));
const PREFIX_CACHE_SEQS: usize = 16;
// Cached or chunked KV comes from a different prefill than a full recompute, so logprobs match only to rounding.
const LOGPROB_TOLERANCE: f32 = 1e-3;
// GPU and CPU BF16 runs round differently at each layer; on the tiny Qwen3.5-MoE they agree on every id within
// 0.17, where BF16 against F32 on CPU already moves ids and logprobs by over 1.
const BF16_LOGPROB_TOLERANCE: f32 = 0.25;
// Flash-Next's worst step moves further on Metal: a median of 0.25 over 80 checkpoints, 0.26 on this one's image
const FLASH_NEXT_BF16_TOLERANCE: f32 = if cfg!(feature = "metal") {
    0.3
} else {
    BF16_LOGPROB_TOLERANCE
};
const TOP_IDS: usize = 4;
// a decode that parts from its pin sooner checks too little
const PIN_MIN_AGREED: usize = 4;
// Long enough for several draft-and-verify rounds.
const MTP_MAX_LEN: usize = 16;
const MTP_N_PREDICT: usize = 2;
const DFLASH_N_PREDICT: usize = 3;
const DRAFTER_WINDOW: usize = 32;
const DFLASH_TAPS: [usize; 2] = [1, 3];
// The verify and decode kernels move BF16 logprobs by up to 0.035 on the tiny Qwen3.5-MoE; a closer top two can swap.
const MTP_TIE_MARGIN: f32 = 0.1;
// So a run that parts at once fails instead of comparing nothing.
const MTP_MIN_AGREED: usize = 4;
// A scheduler spin never completes either request, so the mixed-batch check fails on this instead of hanging.
const MIXED_BATCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

fn builder(dir: &Path) -> MultimodalModelBuilder {
    let builder = MultimodalModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
    // GPU builds take the paged path, so `--cuda` covers paged media prefill.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let builder = builder.with_paged_attn(
        inference::PagedAttentionMetaBuilder::default()
            .build()
            .unwrap(),
    );
    if ON_GPU {
        builder
    } else {
        builder.with_force_cpu()
    }
}

async fn build(dir: &Path) -> anyhow::Result<Model> {
    Ok(builder(dir).build().await?)
}

// A deterministic gradient, so the pixels (and so the vision tokens) are the same every run.
fn image(width: u32, height: u32, seed: u8) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
        Rgb([
            (x * 255 / width) as u8 ^ seed,
            (y * 255 / height) as u8,
            seed.wrapping_mul(37),
        ])
    }))
}

fn video() -> VideoInput {
    let frames = (0..VIDEO_FRAMES)
        .map(|i| image(56, 56, i as u8 * 50))
        .collect();
    VideoInput::from_frames(frames, VIDEO_FPS, None)
}

fn greedy(request: RequestBuilder) -> RequestBuilder {
    request
        .set_sampler_max_len(MAX_LEN)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(1)
}

async fn greedy_ids(model: &Model, request: RequestBuilder) -> anyhow::Result<(Vec<u32>, usize)> {
    let response = model.send_chat_request(greedy(request)).await?;
    let ids = response.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .map(|toks| {
            toks.iter()
                .map(|t| t.top_logprobs[0].token_id)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    anyhow::ensure!(!ids.is_empty(), "the model generated nothing");
    Ok((ids, response.usage.prompt_tokens))
}

fn images(sides: &[(u32, u32)]) -> RequestBuilder {
    let images = sides
        .iter()
        .enumerate()
        .map(|(i, &(w, h))| image(w, h, i as u8 * 90))
        .collect();
    RequestBuilder::from(MultimodalMessages::new().add_image_message(
        TextMessageRole::User,
        PROMPT,
        images,
    ))
}

fn videos() -> RequestBuilder {
    prompted_video(PROMPT)
}

fn prompted_video(prompt: &str) -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_video_message(
        TextMessageRole::User,
        prompt,
        vec![video()],
    ))
}

/// Greedy ids and prompt length for one image, two images of different sizes, and one video.
async fn traces(model: &Model) -> anyhow::Result<Vec<(Vec<u32>, usize)>> {
    Ok(vec![
        greedy_ids(model, images(&IMAGE_SIDES[..1])).await?,
        greedy_ids(model, images(&IMAGE_SIDES)).await?,
        greedy_ids(model, videos()).await?,
    ])
}

async fn qwen2_vl_images_and_video() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen2_vl()?;
    let model = build(checkpoint.path()).await?;
    let traces = traces(&model).await?;
    // 27 text tokens, a start/end pair per medium; a 56x56 image is 4 merged patches, the 84x56 one resizes to 28x56
    // (2) under max_pixels, the 4-frame video is 2 temporal by 2x2 (8)
    // CUDA's paged prefill splits at the image and must decode as eager does; see qwen2vl_paged_media_investigation.md
    let expected = vec![
        (vec![237, 100, 34, 185, 26, 163], 33),
        (vec![257, 257, 187, 143, 256, 31], 37),
        (vec![5, 74, 256, 166, 32, 236], 37),
    ];
    assert_eq!(traces, expected);
    Ok(())
}

async fn qwen3_vl_images_and_video() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_vl()?;
    let model = build(checkpoint.path()).await?;
    let traces = traces(&model).await?;
    // the video prompt adds a timestamp per temporal patch in front of each frame's pads
    let expected = vec![
        (vec![91, 91, 91, 91, 91, 91], 33),
        (vec![91, 142, 39, 91, 225, 39], 37),
        (vec![161, 213, 91, 161, 213, 91], 61),
    ];
    assert_eq!(traces, expected);
    Ok(())
}

async fn qwen2_5_vl_images_and_video() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen2_5_vl()?;
    let model = build(checkpoint.path()).await?;
    let traces = traces(&model).await?;
    // Qwen2-VL's token counts; paged and eager agree here too
    let expected = vec![
        (vec![17, 158, 154, 184, 90, 248], 33),
        (vec![68, 152, 192, 133, 101, 133], 37),
        (vec![3, 244, 153, 27, 31, 153], 37),
    ];
    assert_eq!(traces, expected);
    Ok(())
}

// EXAONE 4.5 takes Qwen2.5-VL's media path with 1D positions and its own delimiters, and two images decode apart
async fn exaone4_5_images_and_video() -> anyhow::Result<()> {
    let checkpoint = tiny_exaone4_5()?;
    let model = build(checkpoint.path()).await?;
    let traces = traces(&model).await?;
    let prompt_tokens = traces.iter().map(|(_, prompt)| *prompt).collect::<Vec<_>>();
    // Qwen2.5-VL's counts and the newline EXAONE writes after each medium
    assert_eq!(prompt_tokens, vec![33 + 1, 37 + 2, 37 + 1]);
    let other_image = greedy_ids(&model, images(&IMAGE_SIDES[1..])).await?;
    assert_ne!(traces[0].0, other_image.0, "two images decode alike");
    Ok(())
}

async fn qwen3_vl_moe_images_and_video() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_vl_moe()?;
    let model = build(checkpoint.path()).await?;
    let traces = traces(&model).await?;
    // Qwen3-VL's token counts; the experts run on every layer
    let expected = vec![
        (vec![79, 86, 79, 86, 86, 86], 33),
        (vec![249, 86, 10, 10, 86, 167], 37),
        (vec![9, 80, 254, 251, 9, 106], 61),
    ];
    assert_eq!(traces, expected);
    Ok(())
}

// each step's likeliest ids with their logprobs
async fn top_steps(model: &Model, request: RequestBuilder) -> anyhow::Result<Vec<Vec<(u32, f32)>>> {
    let request = greedy(request).set_sampler_topn_logprobs(TOP_IDS);
    let response = model.send_chat_request(request).await?;
    let steps = response.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .ok_or_else(|| anyhow::anyhow!("the model generated nothing"))?;
    Ok(steps
        .iter()
        .map(|t| {
            t.top_logprobs
                .iter()
                .map(|t| (t.token_id, t.logprob))
                .collect()
        })
        .collect())
}

// (token, logprob) per greedy step and the prompt tokens served from the prefix cache.
async fn trace(model: &Model, request: RequestBuilder) -> anyhow::Result<(Vec<(u32, f32)>, usize)> {
    let response = model.send_chat_request(greedy(request)).await?;
    let steps = response.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .map(|toks| {
            toks.iter()
                .map(|t| (t.top_logprobs[0].token_id, t.top_logprobs[0].logprob))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    anyhow::ensure!(!steps.is_empty(), "the model generated nothing");
    let cached = response
        .usage
        .prompt_tokens_details
        .as_ref()
        .map_or(0, |details| details.cached_tokens);
    Ok((steps, cached))
}

fn same_decode(a: &[(u32, f32)], b: &[(u32, f32)]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.0 == y.0 && (x.1 - y.1).abs() < LOGPROB_TOLERANCE)
}

// Same-size images give identical prompts, so only the registered media span keeps their cached blocks apart.
fn same_size_image(seed: u8) -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_image_message(
        TextMessageRole::User,
        LONG_PROMPT,
        vec![image(56, 56, seed)],
    ))
}

async fn prefix_cache_serves_only_the_same_media(dir: &Path) -> anyhow::Result<()> {
    // The SDK turns the prefix cache on by default, so the reference model has it off.
    let fresh = builder(dir).with_prefix_cache_n(None).build().await?;
    let (fresh_a, _) = trace(&fresh, same_size_image(1)).await?;
    let (fresh_b, _) = trace(&fresh, same_size_image(200)).await?;
    let (fresh_video, _) = trace(&fresh, prompted_video(LONG_PROMPT)).await?;

    let warm = builder(dir)
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .build()
        .await?;
    trace(&warm, same_size_image(1)).await?;
    let (b, _) = trace(&warm, same_size_image(200)).await?;
    anyhow::ensure!(
        same_decode(&b, &fresh_b),
        "image b was served image a's blocks: {b:?}"
    );
    let (a, cached) = trace(&warm, same_size_image(1)).await?;
    anyhow::ensure!(cached > 0, "image a was not served from the prefix cache");
    anyhow::ensure!(
        same_decode(&a, &fresh_a),
        "a prefix hit changed image a: {fresh_a:?} vs {a:?}"
    );
    trace(&warm, prompted_video(LONG_PROMPT)).await?;
    let (video, cached) = trace(&warm, prompted_video(LONG_PROMPT)).await?;
    // The non-paged prefix cacher never serves sequences with video; paged attention caches their blocks.
    anyhow::ensure!(
        (cached > 0) == ON_GPU,
        "video prefix hit {cached} tokens, expected a hit only with paged attention"
    );
    anyhow::ensure!(
        same_decode(&video, &fresh_video),
        "a prefix hit changed the video: {video:?}"
    );
    Ok(())
}

// With the prefix cache on, the batched image request would reuse the first run's media blocks instead of prefilling.
async fn text_in_the_batch_leaves_media_unchanged(dir: &Path) -> anyhow::Result<()> {
    let model = builder(dir).with_prefix_cache_n(None).build().await?;
    let (alone, _) = trace(&model, images(&IMAGE_SIDES)).await?;
    let text = RequestBuilder::new()
        .add_message(TextMessageRole::User, PROMPT)
        .set_sampler_max_len(MAX_LEN);
    let (batched, text) = tokio::time::timeout(MIXED_BATCH_TIMEOUT, async {
        tokio::join!(
            trace(&model, images(&IMAGE_SIDES)),
            model.send_chat_request(text)
        )
    })
    .await?;
    text?;
    let (batched, _) = batched?;
    anyhow::ensure!(
        same_decode(&batched, &alone),
        "a text-only request in the batch changed the image output: {alone:?} vs {batched:?}"
    );
    Ok(())
}

async fn qwen2_vl_prefix_cache_serves_only_the_same_media() -> anyhow::Result<()> {
    prefix_cache_serves_only_the_same_media(tiny_qwen2_vl()?.path()).await
}

async fn qwen3_vl_prefix_cache_serves_only_the_same_media() -> anyhow::Result<()> {
    prefix_cache_serves_only_the_same_media(tiny_qwen3_vl()?.path()).await
}

async fn qwen2_vl_text_in_the_batch_leaves_media_unchanged() -> anyhow::Result<()> {
    text_in_the_batch_leaves_media_unchanged(tiny_qwen2_vl()?.path()).await
}

async fn qwen3_vl_text_in_the_batch_leaves_media_unchanged() -> anyhow::Result<()> {
    text_in_the_batch_leaves_media_unchanged(tiny_qwen3_vl()?.path()).await
}

// Qwen3.5-MoE runs the Qwen3.5 text model with sparse feed-forwards. On CUDA its GDN layers need BF16 (the causal
// conv kernel takes F16/BF16), so a GPU build checks its paged, deferred-state decode against the same checkpoint on CPU.
async fn qwen3_5_moe_traces(model: &Model) -> anyhow::Result<[Vec<(u32, f32)>; 2]> {
    let text = RequestBuilder::new().add_message(TextMessageRole::User, PROMPT);
    // random weights favour one continuation for any prompt, so the logprobs carry what the prompt changes
    let (text, _) = trace(model, text).await?;
    let (image, _) = trace(model, images(&IMAGE_SIDES[..1])).await?;
    Ok([text, image])
}

// Each step's log-probability of the pinned id, up to a step that picks another: `tolerance` there leaves only a tie.
fn assert_follows_pin(
    steps: &[Vec<(u32, f32)>],
    pinned: &[(u32, f32)],
    tolerance: f32,
) -> anyhow::Result<()> {
    anyhow::ensure!(steps.len() == pinned.len(), "decode length: {steps:?}");
    for (i, (top, (id, logprob))) in steps.iter().zip(pinned).enumerate() {
        let close = top
            .iter()
            .any(|t| t.0 == *id && (t.1 - logprob).abs() < tolerance);
        let swapped = top[0].0 != *id;
        anyhow::ensure!(
            close && (!swapped || i >= PIN_MIN_AGREED),
            "decode moved at step {i}: {steps:?}, pinned {pinned:?}"
        );
        if swapped {
            break;
        }
    }
    Ok(())
}

// The F32 CPU decode is pinned; a BF16 GPU decode may swap its late near ties (0.3 apart). A BF16 CPU decode is no
// reference: at a near-tie step its rounding picks a different id on arm64 than on x86.
async fn qwen3_5_moe_text_and_image() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_5_moe()?;
    let expected_text = [
        (260, -0.91792876),
        (174, -0.0019233831),
        (4, -0.18916462),
        (49, -0.6902862),
        (79, -0.08116475),
        (244, -0.87973154),
    ];
    let expected_image = [
        (260, -0.91860574),
        (174, -0.0017912925),
        (4, -0.16398197),
        (49, -0.80053025),
        (79, -0.063517146),
        (244, -0.8995498),
    ];
    let (model, tolerance) = if ON_GPU {
        let model = builder(checkpoint.path())
            .with_dtype(ModelDType::BF16)
            .build()
            .await?;
        (model, BF16_LOGPROB_TOLERANCE)
    } else {
        (build(checkpoint.path()).await?, LOGPROB_TOLERANCE)
    };
    let text = RequestBuilder::new().add_message(TextMessageRole::User, PROMPT);
    let text = top_steps(&model, text).await?;
    let image = top_steps(&model, images(&IMAGE_SIDES[..1])).await?;
    assert_follows_pin(&text, &expected_text, tolerance)?;
    assert_follows_pin(&image, &expected_image, tolerance)
}

fn assert_decodes_as(
    decode: &[(u32, f32)],
    pinned: &[(u32, f32)],
    tolerance: f32,
) -> anyhow::Result<()> {
    let close = decode.len() == pinned.len()
        && decode
            .iter()
            .zip(pinned)
            .all(|(d, p)| d.0 == p.0 && (d.1 - p.1).abs() < tolerance);
    anyhow::ensure!(close, "decode moved: {decode:?}, pinned {pinned:?}");
    Ok(())
}

// Flash-Next reads each row's token window (PLE n-grams, QSA spans) beside the image inputs. The F32 CPU decode is
// pinned, and Metal's must match it; in BF16 on the GPU only the image decode is, within its rounding, since the random
// text decode has a near tie at its second step that BF16 breaks the other way.
async fn flash_next_text_and_image() -> anyhow::Result<()> {
    let checkpoint = tiny_flash_next_vl()?;
    let expected_text = [
        (181, -2.2262557),
        (177, -0.9776185),
        (208, -1.7997849),
        (79, -1.2319181),
        (147, -2.196763),
        (161, -1.2565179),
    ];
    let expected_image = [
        (40, -2.2087302),
        (133, -0.34926957),
        (55, -1.8613057),
        (106, -1.1794639),
        (241, -1.7585764),
        (261, -1.5969937),
    ];
    // F32 where the GDN kernels take it, which on CUDA they do not
    if !cfg!(feature = "cuda") {
        let model = build(checkpoint.path()).await?;
        let [text, image] = qwen3_5_moe_traces(&model).await?;
        assert_decodes_as(&text, &expected_text, LOGPROB_TOLERANCE)?;
        assert_decodes_as(&image, &expected_image, LOGPROB_TOLERANCE)?;
    }
    if !ON_GPU {
        return Ok(());
    }
    let model = builder(checkpoint.path())
        .with_dtype(ModelDType::BF16)
        .build()
        .await?;
    let [text, image] = qwen3_5_moe_traces(&model).await?;
    assert_decodes_as(&image, &expected_image, FLASH_NEXT_BF16_TOLERANCE)?;
    anyhow::ensure!(
        text.len() == expected_text.len(),
        "the text decode stopped early: {text:?}"
    );
    Ok(())
}

// Steps, each the greedy id and logprob with the runner-up's logprob.
async fn mtp_trace(model: &Model, request: RequestBuilder) -> anyhow::Result<Vec<(u32, f32, f32)>> {
    let request = request
        .set_sampler_max_len(MTP_MAX_LEN)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(2);
    let response = model.send_chat_request(request).await?;
    let steps = response.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .map(|toks| {
            toks.iter()
                .map(|t| {
                    let runner_up = t
                        .top_logprobs
                        .get(1)
                        .map_or(f32::NEG_INFINITY, |r| r.logprob);
                    (
                        t.top_logprobs[0].token_id,
                        t.top_logprobs[0].logprob,
                        runner_up,
                    )
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    anyhow::ensure!(!steps.is_empty(), "the model generated nothing");
    Ok(steps)
}

// Greedy verification keeps the target's own tokens, so drafting may only swap a token where the
// target's top two are within rounding (verification runs the multi-token kernels), and the runs part there.
// Drafting reads and writes paged KV, so only GPU builds run it.
async fn drafts_keep_greedy_output(
    checkpoint: &Path,
    drafting: impl FnOnce(MultimodalModelBuilder) -> MultimodalModelBuilder,
) -> anyhow::Result<()> {
    let plain = builder(checkpoint)
        .with_dtype(ModelDType::BF16)
        .build()
        .await?;
    let mtp = drafting(builder(checkpoint).with_dtype(ModelDType::BF16))
        .build()
        .await?;
    let requests = || {
        [
            RequestBuilder::new().add_message(TextMessageRole::User, PROMPT),
            images(&IMAGE_SIDES[..1]),
        ]
    };
    for (plain_request, mtp_request) in requests().into_iter().zip(requests()) {
        let expected = mtp_trace(&plain, plain_request).await?;
        let drafted = mtp_trace(&mtp, mtp_request).await?;
        let agreed = expected
            .iter()
            .zip(&drafted)
            .take_while(|(e, d)| e.0 == d.0)
            .count();
        let close = expected
            .iter()
            .zip(&drafted)
            .take(agreed)
            .all(|(e, d)| (e.1 - d.1).abs() < BF16_LOGPROB_TOLERANCE);
        // a swap is only allowed where the target's own top two were within rounding
        let swap_is_a_tie = match expected.get(agreed) {
            Some((_, top, runner_up)) => agreed < drafted.len() && top - runner_up < MTP_TIE_MARGIN,
            None => drafted.len() == expected.len(),
        };
        anyhow::ensure!(
            close && swap_is_a_tie && agreed >= MTP_MIN_AGREED.min(expected.len()),
            "drafting changed the greedy output at step {agreed}: {drafted:?} vs {expected:?}"
        );
    }
    let verified = |model: &Model| -> anyhow::Result<(usize, usize)> {
        let stats = model.speculative_stats()?;
        Ok(stats.data.iter().fold((0, 0), |(drafts, proposed), m| {
            (drafts + m.drafts, proposed + m.draft_tokens_proposed)
        }))
    };
    anyhow::ensure!(verified(&plain)? == (0, 0), "the plain model drafted");
    // a random-weight head agrees with the target only by chance, so acceptance is left to real checkpoints
    let (drafts, proposed) = verified(&mtp)?;
    anyhow::ensure!(
        drafts > 0 && proposed >= drafts,
        "verified {drafts} drafts of {proposed} tokens"
    );
    Ok(())
}

async fn builtin_mtp_keeps_greedy_output(checkpoint: tempfile::TempDir) -> anyhow::Result<()> {
    drafts_keep_greedy_output(checkpoint.path(), |builder| {
        builder.with_builtin_mtp(Some(MTP_N_PREDICT))
    })
    .await
}

// Refused drafts have the linear attention, the PLE convolutions and the indexer caches to undo after an image too, and
// a full-attention drafter keeps its context in paged layers beside the indexer's
async fn flash_next_dflash_keeps_greedy_output() -> anyhow::Result<()> {
    if !ON_GPU {
        return Ok(());
    }
    let checkpoint = tiny_flash_next_vl()?;
    let target = tiny_drafter::DrafterTarget {
        hidden: MOE_HIDDEN,
        vocab: QWEN3_5_MOE_VOCAB,
        taps: &DFLASH_TAPS,
    };
    let block_size = DFLASH_N_PREDICT + 1;
    let windowed = serde_json::json!({
        "architectures": ["DFlashDraftModel"],
        "block_size": block_size,
        "layer_types": ["sliding_attention"],
        "sliding_window": DRAFTER_WINDOW,
    });
    let full = serde_json::json!({
        "architectures": ["DFlashDraftModel"],
        "block_size": block_size,
        "layer_types": ["full_attention"],
    });
    let full2 = serde_json::json!({
        "block_size": block_size,
        "layer_types": ["full_attention"],
    });
    for (name, drafter) in [
        (
            "windowed",
            tiny_drafter::tiny_drafter(&target, windowed, None)?,
        ),
        ("full", tiny_drafter::tiny_drafter(&target, full, None)?),
        ("full DFlash 2", tiny_drafter::tiny_dflash2(&target, full2)?),
    ] {
        drafts_keep_greedy_output(checkpoint.path(), |builder| {
            builder.with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_N_PREDICT))
        })
        .await
        .map_err(|error| error.context(name))?;
    }
    Ok(())
}

async fn qwen3_5_builtin_mtp_keeps_greedy_output() -> anyhow::Result<()> {
    if !ON_GPU {
        return Ok(());
    }
    builtin_mtp_keeps_greedy_output(tiny_qwen3_5_mtp()?).await
}

async fn exaone4_5_builtin_mtp_keeps_greedy_output() -> anyhow::Result<()> {
    if !ON_GPU {
        return Ok(());
    }
    builtin_mtp_keeps_greedy_output(tiny_exaone4_5_mtp()?).await
}

async fn qwen3_5_moe_builtin_mtp_keeps_greedy_output() -> anyhow::Result<()> {
    if !ON_GPU {
        return Ok(());
    }
    builtin_mtp_keeps_greedy_output(tiny_qwen3_5_moe_mtp()?).await
}

// A system prompt long enough that its cached blocks carry recurrent snapshots, and messages after it of several
// lengths, so each packed query starts past a cached prefix at its own offset
const SHARED_SYSTEM_REPEATS: usize = 30;
const SHARED_SUFFIXES: [&str; 3] = ["a", "say what the second part shows", "and the last part"];

fn shared_prefix_request(suffix: &str) -> RequestBuilder {
    RequestBuilder::new()
        .add_message(
            TextMessageRole::System,
            LONG_PROMPT.repeat(SHARED_SYSTEM_REPEATS),
        )
        .add_message(TextMessageRole::User, suffix)
}

// Text prompts sharing a cached system prompt prefill together through the multimodal input path, packed, each from
// its cached prefix, and decode as each does alone.
async fn qwen3_5_prompts_sharing_a_cached_prefix_prefill_together() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_moe()?;
    let model = builder(checkpoint.path())
        .with_dtype(ModelDType::BF16)
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .build()
        .await?;
    let mut alone = Vec::new();
    let mut alone_cached = Vec::new();
    for suffix in SHARED_SUFFIXES {
        let (steps, cached) = trace(&model, shared_prefix_request(suffix)).await?;
        alone.push(steps);
        alone_cached.push(cached);
    }
    let together = futures::future::join_all(
        SHARED_SUFFIXES.map(|suffix| trace(&model, shared_prefix_request(suffix))),
    )
    .await
    .into_iter()
    .collect::<anyhow::Result<Vec<_>>>()?;
    let together_cached = together.iter().map(|t| t.1).collect::<Vec<_>>();
    for ((together, cached), alone) in together.into_iter().zip(&alone) {
        anyhow::ensure!(
            cached > 0,
            "the shared system prompt missed the cache: cached tokens alone {alone_cached:?}, together {together_cached:?}"
        );
        anyhow::ensure!(
            together.len() == alone.len()
                && together
                    .iter()
                    .zip(alone)
                    .all(|(a, b)| { a.0 == b.0 && (a.1 - b.1).abs() < BF16_LOGPROB_TOLERANCE }),
            "a prompt packed beside others decoded {together:?}, alone {alone:?}"
        );
    }
    Ok(())
}

// Qwen3-VL's text layers are all full attention, so a window its config names must not reach the mask.
async fn qwen3_vl_ignores_a_configured_sliding_window() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_vl()?;
    let request = || {
        RequestBuilder::from(
            MultimodalMessages::new().add_message(TextMessageRole::User, LONG_PROMPT),
        )
    };
    let (expected, _) = trace(&build(checkpoint.path()).await?, request()).await?;

    let config_path = checkpoint.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;
    config["text_config"]["sliding_window"] = UNUSED_WINDOW.into();
    std::fs::write(&config_path, serde_json::to_string(&config)?)?;
    let (actual, _) = trace(&build(checkpoint.path()).await?, request()).await?;
    anyhow::ensure!(
        same_decode(&expected, &actual),
        "a configured window changed decoding: {actual:?} vs {expected:?}"
    );
    Ok(())
}

const ADAPTER: &str = "q-proj-adapter";
const ADAPTER_RANK: usize = 2;
// From qwen2_vl/config.json, written by make_tiny.py.
const QWEN2_VL_HIDDEN: usize = 128;
const QWEN2_VL_LAYERS: usize = 2;

// A rank-2 PEFT adapter on every text layer's q_proj, large enough to move the tiny model's logits.
fn write_q_proj_adapter(dir: &Path) -> anyhow::Result<()> {
    std::fs::write(
        dir.join("adapter_config.json"),
        format!(
            r#"{{"r":{ADAPTER_RANK},"lora_alpha":{ADAPTER_RANK},"target_modules":["q_proj"]}}"#
        ),
    )?;
    let ramp = |rows: usize, cols: usize, scale: f32| {
        let data = (0..rows * cols)
            .map(|i| ((i % 7) as f32 - 3.0) * scale)
            .collect::<Vec<_>>();
        Tensor::from_vec(data, (rows, cols), &Device::Cpu)
    };
    let mut tensors = std::collections::HashMap::new();
    for layer in 0..QWEN2_VL_LAYERS {
        let prefix = format!("base_model.model.model.layers.{layer}.self_attn.q_proj");
        tensors.insert(
            format!("{prefix}.lora_A.weight"),
            ramp(ADAPTER_RANK, QWEN2_VL_HIDDEN, 0.3)?,
        );
        tensors.insert(
            format!("{prefix}.lora_B.weight"),
            ramp(QWEN2_VL_HIDDEN, ADAPTER_RANK, 0.5)?,
        );
    }
    inference_tensor::safetensors::save(&tensors, dir.join("adapter_model.safetensors"))?;
    Ok(())
}

async fn a_lora_adapter_on_a_multimodal_model_applies_only_when_selected() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen2_vl()?;
    let adapter = tempfile::tempdir()?;
    write_q_proj_adapter(adapter.path())?;
    let base = build(checkpoint.path()).await?;
    let base_trace = trace(&base, images(&IMAGE_SIDES[..1])).await?;
    // without an architecture the LoRA load detects the multimodal model, as the CLI does
    let text =
        TextModelBuilder::new(checkpoint.path().to_string_lossy()).with_dtype(ModelDType::F32);
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let text = text.with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
    let text = if ON_GPU { text } else { text.with_force_cpu() };
    let lora = LoraModelBuilder::from_text_model_builder(text)
        .with_adapter(ADAPTER, adapter.path().to_string_lossy())
        .build()
        .await?;
    let unselected = trace(&lora, images(&IMAGE_SIDES[..1])).await?;
    assert!(
        same_decode(&unselected.0, &base_trace.0),
        "{unselected:?} vs {base_trace:?}"
    );
    let adapted = trace(&lora, images(&IMAGE_SIDES[..1]).set_adapter(ADAPTER)).await?;
    assert!(
        adapted
            .0
            .iter()
            .map(|s| s.0)
            .ne(base_trace.0.iter().map(|s| s.0)),
        "the adapter did not change the image decode"
    );
    Ok(())
}

async fn qwen_vl_spelled_placeholders_stay_text() -> anyhow::Result<()> {
    for checkpoint in [tiny_qwen2_vl()?, tiny_qwen3_vl()?] {
        let model = build(checkpoint.path()).await?;
        crate::tiny_harness::spelled_placeholders_stay_text(
            &model,
            &image(56, 56, 0),
            &[
                "<|image_pad|>",
                "<|video_pad|>",
                "<|vision_start|>",
                "<|im_end|>",
            ],
        )
        .await?;
    }
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        qwen_vl_spelled_placeholders_stay_text: 348,
        qwen2_vl_images_and_video: 348,
        qwen3_vl_images_and_video: 348,
        qwen2_5_vl_images_and_video: 348,
        exaone4_5_images_and_video: 348,
        qwen3_vl_moe_images_and_video: 348,
        qwen2_vl_prefix_cache_serves_only_the_same_media: 362,
        qwen3_vl_prefix_cache_serves_only_the_same_media: 362,
        qwen2_vl_text_in_the_batch_leaves_media_unchanged: 348,
        qwen3_vl_text_in_the_batch_leaves_media_unchanged: 348,
        qwen3_5_moe_text_and_image: 388,
        qwen3_5_prompts_sharing_a_cached_prefix_prefill_together: 388,
        flash_next_text_and_image: 394,
        flash_next_dflash_keeps_greedy_output: 534,
        qwen3_5_builtin_mtp_keeps_greedy_output: 534,
        exaone4_5_builtin_mtp_keeps_greedy_output: 534,
        qwen3_5_moe_builtin_mtp_keeps_greedy_output: 514,
        qwen3_vl_ignores_a_configured_sliding_window: 348,
        a_lora_adapter_on_a_multimodal_model_applies_only_when_selected: 362,
    ]
);
