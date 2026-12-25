//! Every tiny generative checkpoint answers a request beside others as it does alone: a short prompt, a long one, one
//! that comes while the others decode, one with a picture or a clip, and a stream of the same tokens' probabilities.

use inference::Model;
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use tokio::sync::oneshot;

use crate::tiny_models::{
    Fault, Load, Medium, Steps, TinyModel, answer, apart, assert_no_new_faults, load, media_answer,
    prompt, streamed,
};

const AT_ONCE: usize = 8;
#[cfg(feature = "cuda")]
const AT_ONCE_ON_CUDA: usize = 4;
const TOLERANCE: f32 = 1e-3;
// the FP8 kernels read and write BF16: alone, a CUDA prefill and decode of the same tokens already differ by 2e-2
const CUDA_TOLERANCES: &[(&str, f32)] = &[("glm_moe_dsa_fp8", 5e-2), ("mimo_v2_fp8", 5e-3)];
const REQUESTS: [&str; 5] = ["stream", "short", "long", "late", "media"];
// each prompt's first position in the token sequence, its length and the steps asked for
const SHORT: (usize, usize, usize) = (3, 4, 4);
const LONG: (usize, usize, usize) = (0, 41, 9);
const LATE: (usize, usize, usize) = (5, 13, 5);
const MEDIA_STEPS: usize = 4;

const GAPS: &[(&str, &str)] = &[];
#[cfg(feature = "cuda")]
const CUDA_GAPS: &[(&str, &str)] = &[];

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

async fn faults_on(model: &TinyModel, device: Option<&'static str>, paged: bool) -> Vec<Fault> {
    let case = |request: &str| match paged {
        true => format!("{} paged {request}", model.name),
        false => format!("{} {request}", model.name),
    };
    let loaded = async {
        let dir = (model.build)()?;
        let loaded = load(
            dir.path(),
            model.medium,
            Load {
                device,
                paged,
                ..Load::default()
            },
        )
        .await?;
        anyhow::Ok((dir, loaded))
    };
    let (_dir, loaded) = match loaded.await {
        Ok(loaded) => loaded,
        Err(e) => return vec![(case("load"), format!("{e:#}"))],
    };
    let wider = CUDA_TOLERANCES.iter().find(|(name, _)| *name == model.name);
    let tolerance = wider
        .filter(|_| device.is_some())
        .map_or(TOLERANCE, |(_, tolerance)| *tolerance);
    let alone = alone(&loaded, model.medium).await;
    let together = together(&loaded, model.medium).await;
    let mut faults = Vec::new();
    for ((request, alone), together) in REQUESTS.iter().zip(alone).zip(together) {
        let what = match (alone, together) {
            (Ok(alone), Ok(together)) => {
                let apart = apart(&alone, &together);
                if apart < tolerance {
                    continue;
                }
                let tokens = |steps: &Steps| steps.iter().map(|top| top[0]).collect::<Vec<_>>();
                format!(
                    "off by {apart:.1e}, {:?} alone, {:?} beside others",
                    tokens(&alone),
                    tokens(&together)
                )
            }
            (alone, together) => {
                let failure =
                    |answer: anyhow::Result<Steps>| answer.err().map(|e| format!("{e:#}"));
                format!(
                    "alone {:?}, beside others {:?}",
                    failure(alone),
                    failure(together)
                )
            }
        };
        faults.push((case(request), what));
    }
    faults
}

async fn cpu_faults(model: TinyModel) -> Vec<Fault> {
    let mut faults = faults_on(&model, None, false).await;
    // a GPU build has no paged attention on the CPU
    if inference_nn::utils::paged_attn_supported_on(&inference_tensor::Device::Cpu) {
        faults.extend(faults_on(&model, None, true).await);
    }
    faults
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_beside_others_as_alone() -> anyhow::Result<()> {
    // the default f16 cache rounds by more
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults(AT_ONCE, GAPS, cpu_faults).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_beside_others_as_alone_on_cuda() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        eprintln!("SKIP: no CUDA device");
        return Ok(());
    }
    assert_no_new_faults(AT_ONCE_ON_CUDA, CUDA_GAPS, |model| async move {
        faults_on(&model, Some("cuda:0"), true).await
    })
    .await
}
