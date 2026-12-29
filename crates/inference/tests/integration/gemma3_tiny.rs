//! Gemma 3's text and image paths on a tiny random-weight checkpoint: its image tokens attend to each other both
//! ways, its sliding and global layers take different RoPE, and GPU builds take the paged media-prefix path.

use std::path::Path;

use image::{DynamicImage, Rgb, RgbImage};
use inference::{
    IsqType, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder, RequestBuilder,
    TextMessageRole,
};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/decode_graphs.rs"]
mod decode_graphs;
#[path = "../support/gemma3_tiny.rs"]
mod support;
#[path = "../support/traces.rs"]
mod traces;
pub(crate) use support::tiny_gemma3;
use traces::{close, uqff_files};

const PROMPT: &str = "describe";
// Longer than the sliding window and long enough that a shared prefix runs past the image into whole paged blocks.
const LONG_PROMPT: &str = "describe every part of this picture in order, from the top left corner to the bottom right one.";
const MAX_LEN: usize = 6;
const IMAGE_SIDE: u32 = 48;
const ON_GPU: bool = cfg!(any(feature = "cuda", feature = "metal"));
const PREFIX_CACHE_SEQS: usize = 16;
// Cached or chunked KV comes from a different prefill than a full recompute, so logprobs match only to rounding.
const LOGPROB_TOLERANCE: f32 = 1e-3;
// A CPU run repeats exactly, so the pins hold to well under the gap between the image and text traces.
#[cfg(not(any(feature = "cuda", feature = "metal")))]
const PIN_TOLERANCE: f32 = 1e-5;
// Part of the engine's refusal to requantize a model with no tracked layers.
const NOT_AN_ISQ_LOAD: &str = "loaded with ISQ";
// Part of the loader's refusal of a dtype the model overflows.
pub(crate) const REFUSES_F16: &str = "cannot run in F16";
// The tower's own size, so no resize stands between ours and the reference.
const REFERENCE_SIDE: u32 = 32;
const REFERENCE_STEPS: usize = 4;
const REFERENCE_CHUNK: usize = 16;
const REFERENCE_TOLERANCE: f32 = if cfg!(feature = "cuda") { 3e-3 } else { 1e-4 };
const VISIBLE: f32 = 5.0 * REFERENCE_TOLERANCE;
const BATCH_ROUNDS: usize = 4;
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

// A deterministic gradient, so the pixels (and so the image tokens) are the same every run.
fn image(seed: u8) -> DynamicImage {
    square_image(IMAGE_SIDE, seed)
}

fn square_image(side: u32, seed: u8) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(side, side, |x, y| {
        Rgb([
            (x * 255 / side) as u8 ^ seed,
            (y * 255 / side) as u8,
            seed.wrapping_mul(37),
        ])
    }))
}

fn image_request(prompt: &str, seed: u8) -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_image_message(
        TextMessageRole::User,
        prompt,
        vec![image(seed)],
    ))
}

fn text_request(prompt: &str) -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_message(TextMessageRole::User, prompt))
}

async fn trace(model: &Model, request: RequestBuilder) -> anyhow::Result<(traces::Trace, usize)> {
    traces::greedy(model, request, MAX_LEN).await
}

async fn gemma3_prefix_cache_serves_only_the_same_image() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    // The SDK turns the prefix cache on by default, so the reference model has it off.
    let fresh = builder(checkpoint.path())
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let (fresh_a, _) = trace(&fresh, image_request(LONG_PROMPT, 1)).await?;
    let (fresh_b, _) = trace(&fresh, image_request(LONG_PROMPT, 200)).await?;

    let warm = builder(checkpoint.path())
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .build()
        .await?;
    trace(&warm, image_request(LONG_PROMPT, 1)).await?;
    let (b, _) = trace(&warm, image_request(LONG_PROMPT, 200)).await?;
    anyhow::ensure!(
        close(&b, &fresh_b, LOGPROB_TOLERANCE),
        "image b was served image a's blocks: {b:?}"
    );
    let (a, cached) = trace(&warm, image_request(LONG_PROMPT, 1)).await?;
    // Only the paged prefix cache serves Gemma 3 image prompts; the sequence cacher has no media features to match
    anyhow::ensure!(
        (cached > 0) == ON_GPU,
        "image a hit {cached} cached tokens, expected a hit only with paged attention"
    );
    anyhow::ensure!(
        close(&a, &fresh_a, LOGPROB_TOLERANCE),
        "a prefix hit changed image a: {fresh_a:?} vs {a:?}"
    );
    Ok(())
}

// With the prefix cache on, the batched image request would reuse the first run's image blocks instead of prefilling.
async fn gemma3_text_in_the_batch_leaves_the_image_unchanged() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    let model = builder(checkpoint.path())
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let (alone, _) = trace(&model, image_request(PROMPT, 7)).await?;
    let text = text_request(PROMPT).set_sampler_max_len(MAX_LEN);
    let (batched, text) = tokio::time::timeout(MIXED_BATCH_TIMEOUT, async {
        tokio::join!(
            trace(&model, image_request(PROMPT, 7)),
            model.send_chat_request(text)
        )
    })
    .await?;
    text?;
    let (batched, _) = batched?;
    anyhow::ensure!(
        close(&batched, &alone, LOGPROB_TOLERANCE),
        "a text-only request in the batch changed the image output: {alone:?} vs {batched:?}"
    );
    Ok(())
}

// The paged sliding layers take the sliding mask, so a prompt past the window decodes as the non-paged model does.
#[cfg(any(feature = "cuda", feature = "metal"))]
#[tokio::test]
async fn gemma3_paged_prompt_past_the_window_matches_the_non_paged_one() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    let paged = builder(checkpoint.path())
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let plain = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let requests: [fn() -> RequestBuilder; 2] = [
        || text_request(LONG_PROMPT),
        || image_request(LONG_PROMPT, 3),
    ];
    for request in requests {
        let (want, _) = trace(&plain, request()).await?;
        let (got, _) = trace(&paged, request()).await?;
        anyhow::ensure!(
            close(&got, &want, LOGPROB_TOLERANCE),
            "paged decode left the non-paged one: {want:?} vs {got:?}"
        );
    }
    Ok(())
}

// Pins CPU decoding of an image and a text prompt: image tokens attend both ways, sliding layers use the local RoPE.
#[cfg(not(any(feature = "cuda", feature = "metal")))]
#[tokio::test]
async fn gemma3_image_and_text_decode_as_recorded() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    let model = builder(checkpoint.path())
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let (image, _) = trace(&model, image_request(LONG_PROMPT, 3)).await?;
    let (text, _) = trace(&model, text_request(LONG_PROMPT)).await?;
    let expected_image: &[(u32, f32)] = &[
        (11, -3.6861477),
        (11, -3.690665),
        (11, -3.701621),
        (11, -3.7091784),
        (11, -3.7074802),
        (11, -3.7126014),
    ];
    let expected_text: &[(u32, f32)] = &[
        (11, -3.6884634),
        (11, -3.6927276),
        (11, -3.703736),
        (11, -3.7107918),
        (11, -3.7083218),
        (11, -3.7133746),
    ];
    anyhow::ensure!(
        close(&image, expected_image, PIN_TOLERANCE),
        "image decode moved: {image:?}"
    );
    anyhow::ensure!(
        close(&text, expected_text, PIN_TOLERANCE),
        "text decode moved: {text:?}"
    );
    Ok(())
}

// The second request for the same image takes its encoder output from the cache and decodes the same.
async fn gemma3_repeated_image_hits_the_encoder_cache() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    // with the prefix cache on, the repeat would reuse KV blocks and never reach the encoder
    let model = builder(checkpoint.path())
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let encoder_cache = |model: &Model| -> anyhow::Result<(usize, usize)> {
        let stats = model.cache_stats()?;
        let cache = stats.data[0]
            .encoder_cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no encoder cache"))?;
        Ok((cache.hits, cache.misses))
    };
    let (first, _) = trace(&model, image_request(PROMPT, 9)).await?;
    let (hits, misses) = encoder_cache(&model)?;
    anyhow::ensure!(
        hits == 0 && misses > 0,
        "first image: {hits} hits, {misses} misses"
    );
    let (second, _) = trace(&model, image_request(PROMPT, 9)).await?;
    let (repeat_hits, repeat_misses) = encoder_cache(&model)?;
    anyhow::ensure!(
        repeat_hits > 0 && repeat_misses == misses,
        "repeated image: {repeat_hits} hits, {repeat_misses} misses"
    );
    anyhow::ensure!(
        close(&first, &second, LOGPROB_TOLERANCE),
        "a cached encoder output changed decoding: {first:?} vs {second:?}"
    );
    Ok(())
}

// An in-situ quantized load writes UQFF and serves it on its device; a later load of the file decodes the same.
async fn gemma3_isq_load_and_a_reload_of_its_uqff_decode_alike() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    let uqff_dir = tempfile::tempdir()?;
    let quantized = builder(checkpoint.path())
        .with_isq(IsqType::Q8_0)
        .write_uqff(uqff_dir.path().join("model.uqff"))
        .build()
        .await?;
    let (expected, _) = trace(&quantized, image_request(PROMPT, 4)).await?;
    drop(quantized);

    let written = uqff_files(uqff_dir.path())?;
    anyhow::ensure!(!written.is_empty(), "no UQFF written");
    let reloaded = builder(checkpoint.path())
        .from_uqff(vec![written[0].clone()])
        .build()
        .await?;
    let (actual, _) = trace(&reloaded, image_request(PROMPT, 4)).await?;
    anyhow::ensure!(
        close(&expected, &actual, LOGPROB_TOLERANCE),
        "the UQFF reload moved: {actual:?} vs {expected:?}"
    );
    Ok(())
}

// Requantizing an ISQ load in place works from the loaded weights, so Q8_0 then Q4_0 is pinned, not a Q4_0 load.
#[cfg(not(any(feature = "cuda", feature = "metal")))]
#[tokio::test]
async fn gemma3_re_isq_decodes_as_recorded() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    let model = builder(checkpoint.path())
        .with_isq(IsqType::Q8_0)
        .build()
        .await?;
    let (before, _) = trace(&model, image_request(PROMPT, 6)).await?;
    model.re_isq_model(IsqType::Q4_0).await?;
    let (after, _) = trace(&model, image_request(PROMPT, 6)).await?;
    // every Q8_0 path (the x86 tiles, the compact dot products) quantizes activations per 32, as ggml does
    let expected_before: &[(u32, f32)] = &[
        (11, -3.6783395),
        (11, -3.678008),
        (11, -3.688088),
        (11, -3.6991017),
        (11, -3.6988003),
        (11, -3.6956322),
    ];
    // Q4_0's NEON and AVX dot products sum in a different order
    let expected_after: &[(u32, f32)] = if cfg!(target_arch = "aarch64") {
        &[
            (11, -3.6810696),
            (11, -3.6798675),
            (11, -3.687006),
            (11, -3.701216),
            (11, -3.6990685),
            (11, -3.6998081),
        ]
    } else {
        &[
            (11, -3.681465),
            (11, -3.6800666),
            (11, -3.6870623),
            (11, -3.7020814),
            (11, -3.6991875),
            (11, -3.6998081),
        ]
    };
    anyhow::ensure!(
        close(&before, expected_before, PIN_TOLERANCE),
        "Q8_0 decode moved: {before:?}"
    );
    anyhow::ensure!(
        close(&after, expected_after, PIN_TOLERANCE),
        "requantized decode moved: {after:?}"
    );
    Ok(())
}

// A model loaded without ISQ tracks no layers to requantize, and the call says so.
async fn gemma3_re_isq_without_an_isq_load_fails() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    let model = builder(checkpoint.path()).build().await?;
    let error = model.re_isq_model(IsqType::Q8_0).await.err();
    anyhow::ensure!(
        error
            .as_ref()
            .is_some_and(|e| e.to_string().contains(NOT_AN_ISQ_LOAD)),
        "re-ISQ of an unquantized load: {error:?}"
    );
    Ok(())
}

// The published checkpoints' activations pass F16's range, so the load fails and does not answer with broken logits.
async fn gemma3_refuses_f16() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    let f16 = builder(checkpoint.path()).with_dtype(ModelDType::F16);
    let error = f16.build().await.err().map(|e| format!("{e:#}"));
    anyhow::ensure!(
        error.as_ref().is_some_and(|e| e.contains(REFUSES_F16)),
        "an F16 load: {error:?}"
    );
    Ok(())
}

// Random weights settle on one token, so the pins mostly guard the graph path running at all.
const GRAPH_IMAGE_TRACE: &[(u32, f32)] = &[
    (11, -3.6849756),
    (11, -3.6883585),
    (11, -3.7020524),
    (11, -3.707307),
    (11, -3.7069917),
    (11, -3.7139778),
];
const GRAPH_TRACES: [&[(u32, f32)]; decode_graphs::GRAPH_PROMPTS.len()] = [
    &[
        (11, -3.6839383),
        (11, -3.6869273),
        (11, -3.6875715),
        (11, -3.6954334),
        (11, -3.6972377),
        (11, -3.700204),
    ],
    &[
        (11, -3.68789),
        (11, -3.687997),
        (11, -3.6993887),
        (11, -3.7050138),
        (11, -3.7048666),
        (11, -3.7056303),
    ],
    &[
        (11, -3.6786876),
        (11, -3.678305),
        (11, -3.6871538),
        (11, -3.6996465),
        (11, -3.6990786),
        (11, -3.7034485),
    ],
    &[
        (11, -3.6857686),
        (11, -3.6900928),
        (11, -3.7089043),
        (11, -3.722483),
        (11, -3.722449),
        (11, -3.7166421),
    ],
    &[
        (11, -3.6844528),
        (11, -3.687066),
        (11, -3.691625),
        (11, -3.7050107),
        (11, -3.70397),
        (11, -3.6996493),
    ],
];

// An image request, then rounds of concurrent text requests, on a bf16 paged build (graphs need both).
async fn image_then_text_rounds(
    snapshotter: &metrics_util::debugging::Snapshotter,
) -> anyhow::Result<(decode_graphs::Counters, decode_graphs::Counters)> {
    let checkpoint = tiny_gemma3()?;
    let model = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let (image, _) = trace(&model, image_request(LONG_PROMPT, 3)).await?;
    let image_counters = decode_graphs::Counters::take(snapshotter);
    decode_graphs::assert_trace(&image, GRAPH_IMAGE_TRACE, &image);
    let rounds = decode_graphs::rounds(&model, MAX_LEN).await?;
    decode_graphs::assert_traces(&rounds, &GRAPH_TRACES);
    Ok((image_counters, decode_graphs::Counters::take(snapshotter)))
}

// The multimodal pipeline's decode steps replay graphs for an image request and for the text requests after it.
#[tokio::test]
async fn gemma3_decode_after_an_image_replays_cuda_graphs() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    let (image, text) = image_then_text_rounds(&snapshotter).await?;
    decode_graphs::assert_replayed(&image);
    let replays = text.total(
        decode_graphs::EVENTS,
        &[("event", "replay"), ("outcome", "success")],
    );
    assert!(
        replays > 0,
        "text decode after the image never replayed: {text:?}"
    );
    decode_graphs::assert_no_fallback(&text);
    Ok(())
}

#[tokio::test]
async fn gemma3_decode_without_cuda_graphs_matches() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    decode_graphs::disable_graphs();
    let snapshotter = decode_graphs::recorder();
    let (image, text) = image_then_text_rounds(&snapshotter).await?;
    decode_graphs::assert_disabled(&image);
    decode_graphs::assert_disabled(&text);
    Ok(())
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Answer {
    ids: Vec<u32>,
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Published {
    chats: Vec<Answer>,
    /// The least a chat's first log-probabilities move when its images' tokens attend causally.
    causal_images: f32,
}

type Turn = (TextMessageRole, &'static str, &'static [u8]);

// Prompts of one length (an image adds 10 tokens), so they share a batch, with their images in different places.
const EQUAL_CHATS: [&[Turn]; 5] = [
    &[(
        TextMessageRole::User,
        "what is this, and where? tell me all!!",
        &[3],
    )],
    &[(
        TextMessageRole::User,
        "what are these two out here?",
        &[90, 14],
    )],
    &[
        (TextMessageRole::User, "hi", &[]),
        (TextMessageRole::Assistant, "yes", &[]),
        (TextMessageRole::User, "and what is it?!", &[200]),
    ],
    &[
        (TextMessageRole::User, "", &[61]),
        (TextMessageRole::Assistant, "no", &[]),
        (TextMessageRole::User, "really? look again.", &[]),
    ],
    &[(
        TextMessageRole::User,
        "nothing to look at here, only words, so say some",
        &[],
    )],
];

fn equal_chat(turns: &[Turn]) -> RequestBuilder {
    let messages = turns.iter().fold(
        MultimodalMessages::new(),
        |messages, (role, text, seeds)| match seeds {
            [] => messages.add_message(role.clone(), text),
            seeds => {
                let images = seeds.iter().map(|&seed| square_image(REFERENCE_SIDE, seed));
                messages.add_image_message(role.clone(), text, images.collect())
            }
        },
    );
    messages.into()
}

/// The largest difference of an answer's log-probabilities from the published code's.
async fn off_by(model: &Model, chat: &[Turn], answer: &Answer) -> anyhow::Result<f32> {
    let vocab = answer.logits[0].len();
    let request = equal_chat(chat)
        .set_sampler_max_len(answer.tokens.len())
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(vocab);
    let response = model.send_chat_request(request).await?;
    anyhow::ensure!(
        response.usage.prompt_tokens == answer.ids.len(),
        "{} prompt tokens for {}",
        response.usage.prompt_tokens,
        answer.ids.len()
    );
    let steps = response.choices[0].logprobs.as_ref();
    let steps = steps.and_then(|logprobs| logprobs.content.as_ref());
    let steps = steps.ok_or_else(|| anyhow::anyhow!("no logprobs"))?;
    anyhow::ensure!(steps.len() == answer.tokens.len(), "{} steps", steps.len());
    let mut worst = 0f32;
    for (step, logits) in steps.iter().zip(&answer.logits) {
        let expected = crate::tiny_harness::log_softmax(logits);
        for entry in &step.top_logprobs {
            worst = worst.max((entry.logprob - expected[entry.token_id as usize]).abs());
        }
    }
    Ok(worst)
}

// Each prompt answers as published, alone and beside others whose images lie elsewhere, whole and in chunks.
#[tokio::test]
async fn gemma3_batched_images_answer_as_published() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than the tolerance
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let checkpoint = tiny_gemma3()?;
    let golden: Published = crate::tiny_harness::transformers_golden("gemma3", || {
        let chats = EQUAL_CHATS.map(|turns| {
            let turns = turns.iter().map(|(role, text, images)| {
                let role = match role {
                    TextMessageRole::Assistant => "model",
                    _ => "user",
                };
                serde_json::json!({"role": role, "text": text, "images": images})
            });
            serde_json::json!({"turns": turns.collect::<Vec<_>>()})
        });
        let payload = serde_json::json!({
            "ckpt_dir": checkpoint.path().to_string_lossy(),
            "chats": chats,
            "max_len": REFERENCE_STEPS,
        });
        crate::tiny_harness::run_transformers_reference("gemma3", &payload)
    })?;
    let length = golden.chats[0].ids.len();
    assert!(golden.chats.iter().all(|chat| chat.ids.len() == length));
    let mut failures = Vec::new();
    for paged in [false, true] {
        for chunk in [None, Some(REFERENCE_CHUNK)] {
            let mut builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_prefix_cache_n(None);
            if !ON_GPU {
                builder = builder.with_force_cpu();
            }
            if paged {
                builder = builder
                    .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
            }
            if let Some(tokens) = chunk {
                builder = builder.with_max_prefill_chunk_tokens(tokens);
            }
            let model = builder.build().await?;
            let label = format!("paged={paged} chunk={chunk:?}");
            let mut check = |how: &str, i: usize, off: anyhow::Result<f32>| match off {
                Ok(off) if off < REFERENCE_TOLERANCE => {}
                off => failures.push(format!("{label}, chat {i} {how}: {off:?}")),
            };
            let chats = || EQUAL_CHATS.iter().zip(&golden.chats);
            for (i, (chat, answer)) in chats().enumerate() {
                check("alone", i, off_by(&model, chat, answer).await);
            }
            // requests reach the scheduler one by one, so a round may split them
            for _ in 0..BATCH_ROUNDS {
                let together = chats().map(|(chat, answer)| off_by(&model, chat, answer));
                let together = futures::future::join_all(together).await;
                for (i, off) in together.into_iter().enumerate() {
                    check("batched", i, off);
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    anyhow::ensure!(
        golden.causal_images > VISIBLE,
        "the reference hides a causal image: {}",
        golden.causal_images
    );
    Ok(())
}

async fn gemma3_spelled_placeholders_stay_text() -> anyhow::Result<()> {
    let checkpoint = tiny_gemma3()?;
    let model = builder(checkpoint.path()).build().await?;
    crate::tiny_harness::spelled_placeholders_stay_text(
        &model,
        &image(1),
        &["<start_of_image>", "<image_soft_token>", "<end_of_turn>"],
    )
    .await
}

concurrent_cases!(
    concurrent_cases,
    [
        gemma3_spelled_placeholders_stay_text: 348,
        gemma3_prefix_cache_serves_only_the_same_image: 360,
        gemma3_text_in_the_batch_leaves_the_image_unchanged: 348,
        gemma3_repeated_image_hits_the_encoder_cache: 348,
        gemma3_isq_load_and_a_reload_of_its_uqff_decode_alike: 348,
        gemma3_re_isq_without_an_isq_load_fails: 348,
        gemma3_refuses_f16: 1,
    ]
);
