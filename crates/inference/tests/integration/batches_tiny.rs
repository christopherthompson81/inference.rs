//! Every tiny generative checkpoint answers a request beside others as it does alone: a short prompt, a long one, one
//! that comes while the others decode, one with a picture or a clip, and a stream of the same tokens' probabilities.

use inference::Model;
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use tempfile::TempDir;
use tokio::sync::oneshot;

#[cfg(feature = "cuda")]
use crate::tiny_models::{AT_ONCE_ON_CUDA, CUDA};
use crate::tiny_models::{
    Fault, Load, Medium, Steps, TinyModel, answer, assert_no_new_faults_shard, differing,
    media_answer, prompt, streamed,
};
#[cfg(feature = "metal")]
use crate::tiny_models::{METAL, tiny_models};
#[cfg(feature = "vulkan")]
use crate::tiny_models::{Tolerances, VULKAN, assert_no_new_faults, tolerance, vulkan_at_once};

const AT_ONCE: usize = 8;
const TOLERANCE: f32 = 1e-3;
// padded prompts attend over their f32 keys and values, a lone one over the f16 cache. These models move as far on the
// CPU between an f16 and an f32 cache
#[cfg(feature = "vulkan")]
const VULKAN_TOLERANCE: f32 = 5e-3;
#[cfg(feature = "vulkan")]
const VULKAN_TOLERANCES: Tolerances = &[(
    3e-2,
    &[
        "apertus",
        "beam",
        "ernie4_5_moe",
        "gpt_oss",
        "llama",
        "olmo",
        "spark2_5",
    ],
)];
// the f16 cache against an f32 one, by which these too move as far on the CPU
#[cfg(feature = "vulkan")]
const VULKAN_CPU_TOLERANCE: f32 = 2e-2;
#[cfg(feature = "vulkan")]
const VULKAN_CPU_TOLERANCES: Tolerances = &[
    (
        5e-2,
        &[
            "gpt_oss",
            "kimi_k3_text",
            "ling3",
            "llava_next",
            "olmo",
            "qwen2_5_vl",
            "qwen2_vl",
            "small_vlm/cogvlm",
            "small_vlm/cogvlm2",
            "small_vlm/sarashina2_vision",
        ],
    ),
    // Vulkan runs the tower in bf16, with which the CPU's answers move as far
    (
        3e-1,
        &[
            "qwen3_vl",
            "qwen3_vl_moe",
            "small_vlm/lighton_ocr3",
            "small_vlm/qwen3_omni",
        ],
    ),
    // the bf16 tower too, which moves the CPU's answer by 2.0e-2 and with an f32 one Vulkan's is within 2e-3
    (3e-2, &["small_vlm/lfm3_omni"]),
    // sparse attention cuts scores to 0, and which of the equal ones it keeps is the sort's choice
    (3e-1, &["glm5_next", "glm5_next_vl", "hy4_flash"]),
    // Vulkan rounds the activations of MXFP4 experts to int8; with these experts in BF16 it is within 5e-4
    (5e-2, &["nemochonk", "nemochonk_vl"]),
];
const REQUESTS: [&str; 5] = ["stream", "short", "long", "late", "media"];
// each prompt's first position in the token sequence, its length and the steps asked for
const SHORT: (usize, usize, usize) = (3, 4, 4);
const LONG: (usize, usize, usize) = (0, 41, 9);
const LATE: (usize, usize, usize) = (5, 13, 5);
const MEDIA_STEPS: usize = 4;
// as many as run at once by default
#[cfg(feature = "metal")]
const EQUAL_LENGTH_STARTS: [usize; 4] = [0, 1, 2, 3];

const GAPS: &[(&str, &str)] = &[];
#[cfg(feature = "cuda")]
const CUDA_GAPS: &[(&str, &str)] = &[];
#[cfg(feature = "vulkan")]
const VULKAN_GAPS: &[(&str, &str)] = &[
    ("smallthinker against the CPU late", F16_CACHE_FLIP),
    ("small_vlm/ling3_vl against the CPU long", F16_CACHE_FLIP),
    (
        "small_vlm/ling3_vl against the CPU media",
        "the bf16 tower moves an unlikely token",
    ),
    ("nemochonk against the CPU long", INT8_FLIP),
    ("nemochonk_vl against the CPU long", INT8_FLIP),
];
#[cfg(feature = "vulkan")]
const INT8_FLIP: &str = "MXFP4's int8 activations tip a close choice of expert or key at one token";
// as F16_CACHE_FLIP, but by which requests share the step, so by chance
#[cfg(feature = "vulkan")]
const VULKAN_EITHER_WAY: &str = "smallthinker paged late";
#[cfg(feature = "vulkan")]
const F16_CACHE_FLIP: &str = "the f16 cache's rounding picks another of two experts scored alike";

type Answers = [anyhow::Result<Steps>; REQUESTS.len()];

async fn short(model: &Model) -> anyhow::Result<Steps> {
    answer(model, &prompt(SHORT.0, SHORT.1), SHORT.2).await
}

async fn long(model: &Model) -> anyhow::Result<Steps> {
    answer(model, &prompt(LONG.0, LONG.1), LONG.2).await
}

async fn late(model: &Model) -> anyhow::Result<Steps> {
    answer(model, &prompt(LATE.0, LATE.1), LATE.2).await
}

async fn media(model: &Model, medium: Medium) -> anyhow::Result<Steps> {
    if !medium.is_read() {
        return Ok(vec![vec![(0, 0.0)]]);
    }
    media_answer(model, medium, MEDIA_STEPS).await
}

// as long as the short one, since without paged attention only equal lengths share a step
fn herald() -> Vec<u32> {
    prompt(SHORT.0 + 1, SHORT.1)
}

async fn alone(model: &Model, medium: Medium) -> Answers {
    [
        answer(model, &herald(), LONG.2).await,
        short(model).await,
        long(model).await,
        late(model).await,
        media(model, medium).await,
    ]
}

async fn together(model: &Model, medium: Medium) -> Answers {
    let (started, decoding) = oneshot::channel();
    let first = herald();
    let (streamed, short, long, late, media) = tokio::join!(
        streamed(model, &first, LONG.2, started),
        short(model),
        long(model),
        async {
            // a failed stream drops its end, and the others tell
            let _ = decoding.await;
            late(model).await
        },
        media(model, medium),
    );
    [streamed, short, long, late, media]
}

// the faults, and the answers each request had alone
async fn swept(
    model: &TinyModel,
    dir: &TempDir,
    how: Load,
    tolerance: f32,
) -> (Vec<Fault>, Option<Answers>) {
    let paged = if how.paged { " paged" } else { "" };
    let case = |request: &str| format!("{}{paged} {request}", model.name);
    let loaded = match model.load(dir, how).await {
        Ok(loaded) => loaded,
        Err(e) => return (vec![(case("load"), format!("{e:#}"))], None),
    };
    let alone = alone(&loaded, model.medium).await;
    let together = together(&loaded, model.medium).await;
    let answers = REQUESTS.iter().zip(alone.iter().zip(&together));
    let faults = answers.filter_map(|(request, (alone, together))| {
        Some((case(request), differing(alone, together, tolerance)?))
    });
    (faults.collect(), Some(alone))
}

async fn cpu_faults(model: TinyModel) -> Vec<Fault> {
    let dir = (model.build)().expect("a checkpoint");
    let (mut faults, _) = swept(&model, &dir, Load::default(), TOLERANCE).await;
    if inference_nn::utils::paged_attn_supported_on(&inference_tensor::Device::Cpu) {
        faults.extend(swept(&model, &dir, Load::paged(None), TOLERANCE).await.0);
    }
    faults
}

async fn cpu_batches_shard(shard: usize) -> anyhow::Result<()> {
    // the default f16 cache rounds by more
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults_shard(shard, 4, AT_ONCE, GAPS, cpu_faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_beside_others_as_alone_0() -> anyhow::Result<()> {
    cpu_batches_shard(0).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_beside_others_as_alone_1() -> anyhow::Result<()> {
    cpu_batches_shard(1).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_beside_others_as_alone_2() -> anyhow::Result<()> {
    cpu_batches_shard(2).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_beside_others_as_alone_3() -> anyhow::Result<()> {
    cpu_batches_shard(3).await
}

// Without paged attention, Metal's default, only equal lengths share a step, which the requests above seldom reach
#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn equal_length_requests_to_gpt_oss_are_answered_together_as_alone_on_metal()
-> anyhow::Result<()> {
    let models = tiny_models()?;
    let model = models.iter().find(|model| model.name == "gpt_oss");
    let model = model.expect("a tiny gpt-oss");
    let how = Load {
        device: Some(METAL),
        ..Load::default()
    };
    let loaded = model.load(&(model.build)()?, how).await?;
    let request = |first| {
        let loaded = &loaded;
        async move { answer(loaded, &prompt(first, LONG.1), LONG.2).await }
    };
    let mut alone = Vec::new();
    for first in EQUAL_LENGTH_STARTS {
        alone.push(request(first).await);
    }
    let together = futures::future::join_all(EQUAL_LENGTH_STARTS.map(request)).await;
    let faults = alone.iter().zip(&together);
    let faults = faults.filter_map(|(alone, together)| differing(alone, together, TOLERANCE));
    let faults = faults.collect::<Vec<_>>();
    anyhow::ensure!(faults.is_empty(), "{faults:#?}");
    Ok(())
}

#[cfg(feature = "cuda")]
async fn cuda_faults(model: TinyModel) -> Vec<Fault> {
    let dir = (model.build)().expect("a checkpoint");
    swept(&model, &dir, Load::paged(Some(CUDA)), TOLERANCE)
        .await
        .0
}

#[cfg(feature = "cuda")]
async fn cuda_batches_shard(shard: usize) -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        eprintln!("SKIP: no CUDA device");
        return Ok(());
    }
    assert_no_new_faults_shard(shard, 2, AT_ONCE_ON_CUDA, CUDA_GAPS, cuda_faults).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_beside_others_as_alone_on_cuda_0() -> anyhow::Result<()> {
    cuda_batches_shard(0).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_beside_others_as_alone_on_cuda_1() -> anyhow::Result<()> {
    cuda_batches_shard(1).await
}

#[cfg(feature = "vulkan")]
async fn vulkan_faults(model: TinyModel) -> Vec<Fault> {
    let dir = (model.build)().expect("a checkpoint");
    let how = Load::paged(Some(VULKAN));
    let beside_others = tolerance(VULKAN_TOLERANCES, &model.name, VULKAN_TOLERANCE);
    let (mut faults, alone) = swept(&model, &dir, how, beside_others).await;
    faults.retain(|(case, _)| case != VULKAN_EITHER_WAY);
    let Some(alone) = alone else {
        return faults;
    };
    let case = |request: &str| format!("{} against the CPU {request}", model.name);
    let cpu = match model.load(&dir, Load::default()).await {
        Ok(cpu) => cpu,
        Err(e) => {
            faults.push((case("load"), format!("{e:#}")));
            return faults;
        }
    };
    let expected = self::alone(&cpu, model.medium).await;
    let tolerance = tolerance(VULKAN_CPU_TOLERANCES, &model.name, VULKAN_CPU_TOLERANCE);
    let answers = REQUESTS.iter().zip(expected.iter().zip(&alone));
    faults.extend(answers.filter_map(|(request, (expected, alone))| {
        Some((case(request), differing(expected, alone, tolerance)?))
    }));
    faults
}

#[cfg(feature = "vulkan")]
#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_beside_others_as_alone_on_vulkan() -> anyhow::Result<()> {
    // the CPU is what Vulkan is held to, so without its rounding
    unsafe {
        std::env::set_var(CPU_KV_F32_ENV, "1");
        std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1");
    }
    let Some(at_once) = vulkan_at_once() else {
        return Ok(());
    };
    assert_no_new_faults(at_once, VULKAN_GAPS, vulkan_faults).await
}
