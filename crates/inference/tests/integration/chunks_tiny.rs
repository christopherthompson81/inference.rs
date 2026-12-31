//! Every tiny generative checkpoint reads a prompt in small chunks as in one: alone, beside another prompt and a
//! decode, and with a picture or a clip that the chunks end in. On the GPUs, as the CPU reads every prompt whole.

use inference::Model;
use tokio::sync::oneshot;

#[cfg(feature = "cuda")]
use crate::tiny_models::{AT_ONCE_ON_CUDA, CUDA, assert_no_new_faults_shard};
use crate::tiny_models::{
    Chunks, Fault, Load, Medium, Steps, TinyModel, Tolerances, answer, differing, media_answer,
    prompt, streamed, tolerance,
};
#[cfg(feature = "vulkan")]
use crate::tiny_models::{VULKAN, assert_no_new_faults, vulkan_at_once};

// a whole prompt runs on CUDA's half-precision attention, its later chunks on the paged one: these models' whole answers
// are as far from the CPU's, and their chunked ones closer
#[cfg(feature = "cuda")]
const CUDA_TOLERANCE: f32 = 1e-2;
#[cfg(feature = "cuda")]
const CUDA_TOLERANCES: Tolerances = &[(
    5e-2,
    &[
        "apertus",
        "audio_flamingo3",
        "ernie4_5_moe",
        "gpt_oss",
        "muse_glimmer",
        "olmo",
        "qwen2_5_vl",
        "qwen2_vl",
        "small_vlm/cogvlm",
        "small_vlm/glm5v",
        "small_vlm/internvl_internlm2",
        "small_vlm/janus_pro",
        "small_vlm/mistral_small4",
        "small_vlm/muse_spark",
        "small_vlm/phi4_vision",
        "small_vlm/qwen3_omni",
        "small_vlm/sarashina2_vision",
        "spark2_5",
    ],
)];
#[cfg(feature = "vulkan")]
const VULKAN_TOLERANCE: f32 = 1e-3;
// a chunk reads the ones before it from the f16 cache: these models move as far on the CPU between an f16 and an f32 one
#[cfg(feature = "vulkan")]
const VULKAN_TOLERANCES: Tolerances = &[
    (
        1e-2,
        &[
            "deepseek_v32",
            "deepseek_v4",
            "hy4",
            "hy4_flash",
            "llama4",
            "small_vlm/hy4_flash_vl",
        ],
    ),
    (3e-2, &["glm_moe_dsa"]),
    (3e-1, &["dots3", "glm_moe_dsa_fp8"]),
    // the int8 activations of its MXFP4 experts widen the cache's rounding
    (5e-3, &["nemochonk", "nemochonk_vl"]),
];
const ALONE: Chunks = Chunks { prompt: 8, step: 8 };
// a step has room for a chunk of each of two prompts
const BESIDE_OTHERS: Chunks = Chunks {
    prompt: 13,
    step: 26,
};
const REQUESTS: [&str; 3] = ["long", "other", "media"];
// each prompt's first position in the token sequence, its length and the steps asked for
const LONG: (usize, usize, usize) = (0, 41, 3);
const OTHER: (usize, usize, usize) = (5, 29, 3);
const HERALD: (usize, usize, usize) = (4, 4, 7);
const MEDIA_STEPS: usize = 3;

#[cfg(feature = "cuda")]
const CUDA_GAPS: &[(&str, &str)] = &[(
    "sarvam_mla other alone",
    "the whole prompt's rounding picks another of two experts scored 2e-4 apart",
)];
// the same, but by which requests share the step too, so by chance
#[cfg(feature = "cuda")]
const CUDA_EITHER_WAY: &str = "sarvam_mla other beside others";
#[cfg(feature = "vulkan")]
const VULKAN_GAPS: &[(&str, &str)] = &[];

type Answers = [anyhow::Result<Steps>; REQUESTS.len()];

async fn text(model: &Model, asked: (usize, usize, usize)) -> anyhow::Result<Steps> {
    answer(model, &prompt(asked.0, asked.1), asked.2).await
}

async fn media(model: &Model, medium: Medium) -> anyhow::Result<Steps> {
    if !medium.is_read() {
        return Ok(vec![vec![(0, 0.0)]]);
    }
    media_answer(model, medium, MEDIA_STEPS).await
}

async fn alone(model: &Model, medium: Medium) -> Answers {
    [
        text(model, LONG).await,
        text(model, OTHER).await,
        media(model, medium).await,
    ]
}

async fn together(model: &Model, medium: Medium) -> Answers {
    let (started, decoding) = oneshot::channel();
    let herald = prompt(HERALD.0, HERALD.1);
    let (_, answers) = tokio::join!(streamed(model, &herald, HERALD.2, started), async {
        // a failed stream drops its end, and the others tell
        let _ = decoding.await;
        tokio::join!(text(model, LONG), text(model, OTHER), media(model, medium))
    });
    answers.into()
}

async fn faults_on(model: &TinyModel, device: &'static str, tolerance: f32) -> Vec<Fault> {
    let how = Load::paged(Some(device));
    let dir = (model.build)().expect("a checkpoint");
    let answers = async |chunks: Option<Chunks>, beside: bool| {
        let how = Load {
            chunks,
            ..how.clone()
        };
        let loaded = model.load(&dir, how).await?;
        anyhow::Ok(if beside {
            together(&loaded, model.medium).await
        } else {
            alone(&loaded, model.medium).await
        })
    };
    let expected = match answers(None, false).await {
        Ok(expected) => expected,
        Err(e) => return vec![(format!("{} load", model.name), format!("{e:#}"))],
    };
    let mut faults = Vec::new();
    for (how, chunks, beside) in [
        ("alone", ALONE, false),
        ("beside others", BESIDE_OTHERS, true),
    ] {
        let case = |request: &str| format!("{} {request} {how}", model.name);
        match answers(Some(chunks), beside).await {
            Ok(answers) => {
                let answers = REQUESTS.iter().zip(expected.iter().zip(&answers));
                faults.extend(answers.filter_map(|(request, (expected, answer))| {
                    Some((case(request), differing(expected, answer, tolerance)?))
                }));
            }
            Err(e) => faults.push((case("load"), format!("{e:#}"))),
        }
    }
    faults
}

#[cfg(feature = "cuda")]
async fn cuda_faults(model: TinyModel) -> Vec<Fault> {
    let tolerance = tolerance(CUDA_TOLERANCES, &model.name, CUDA_TOLERANCE);
    let mut faults = faults_on(&model, CUDA, tolerance).await;
    faults.retain(|(case, _)| case != CUDA_EITHER_WAY);
    faults
}

#[cfg(feature = "cuda")]
async fn cuda_chunks_shard(shard: usize) -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        eprintln!("SKIP: no CUDA device");
        return Ok(());
    }
    assert_no_new_faults_shard(shard, 4, AT_ONCE_ON_CUDA, CUDA_GAPS, cuda_faults).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_is_read_in_chunks_as_whole_on_cuda_0() -> anyhow::Result<()> {
    cuda_chunks_shard(0).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_is_read_in_chunks_as_whole_on_cuda_1() -> anyhow::Result<()> {
    cuda_chunks_shard(1).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_is_read_in_chunks_as_whole_on_cuda_2() -> anyhow::Result<()> {
    cuda_chunks_shard(2).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_is_read_in_chunks_as_whole_on_cuda_3() -> anyhow::Result<()> {
    cuda_chunks_shard(3).await
}

#[cfg(feature = "vulkan")]
async fn vulkan_faults(model: TinyModel) -> Vec<Fault> {
    let tolerance = tolerance(VULKAN_TOLERANCES, &model.name, VULKAN_TOLERANCE);
    faults_on(&model, VULKAN, tolerance).await
}

#[cfg(feature = "vulkan")]
#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_is_read_in_chunks_as_whole_on_vulkan() -> anyhow::Result<()> {
    let Some(at_once) = vulkan_at_once() else {
        return Ok(());
    };
    assert_no_new_faults(at_once, VULKAN_GAPS, vulkan_faults).await
}
