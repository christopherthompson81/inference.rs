//! A tiny LFM2-Audio in the published layout, as safetensors and as llama.cpp's converted pair, answering chats with
//! and without clips as LiquidAI's `liquid_audio` does (scripts/lfm2_audio_tiny_reference.py regenerates the fixtures).

use std::path::Path;

use inference::{
    AudioInput, GgufModelBuilder, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder,
    PagedAttentionMetaBuilder, RequestBuilder, TextMessageRole,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;

#[path = "../support/traces.rs"]
mod traces;

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/lfm2_audio_tiny"
);
const CHECKPOINT_FILES: [&str; 5] = [
    "chat_template.jinja",
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
];
const GGUF: &str = "model.gguf";
const MMPROJ: &str = "mmproj.gguf";
// rounding the clip's samples once more moves the reference by 3e-3
const CPU_TOL: f32 = 5e-3;
const CUDA_TOL: f32 = 2e-2;
// a mistake the script tried must move some logit by this much
const VISIBLE: f32 = 5.0 * CUDA_TOL;
// a reload computes as the load that wrote it, so only rounding parts them
const UQFF_TOL: f32 = 1e-3;

#[derive(serde::Deserialize)]
struct Chat {
    system: Option<String>,
    /// the samples of the clip each audio part takes
    clips: Vec<usize>,
    text: String,
    prompt_tokens: usize,
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

#[derive(serde::Deserialize)]
struct Golden {
    chats: Vec<Chat>,
    /// how far each mistake moves some logit
    wrong: std::collections::BTreeMap<String, f32>,
}

fn golden() -> anyhow::Result<Golden> {
    let path = Path::new(FIXTURES).join("golden.json");
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

fn copied(files: &[&str]) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in files {
        std::fs::copy(Path::new(FIXTURES).join(file), dir.path().join(file))?;
    }
    Ok(dir)
}

fn request(chat: &Chat) -> anyhow::Result<RequestBuilder> {
    let clip = AudioInput::from_bytes(&std::fs::read(Path::new(FIXTURES).join("clip.wav"))?)?;
    let clips = chat
        .clips
        .iter()
        .map(|&samples| AudioInput {
            samples: clip.samples[..samples].to_vec(),
            ..clip.clone()
        })
        .collect::<Vec<_>>();
    let mut messages = MultimodalMessages::new();
    if let Some(system) = &chat.system {
        messages = messages.add_message(TextMessageRole::System, system);
    }
    messages = match clips.is_empty() {
        true => messages.add_message(TextMessageRole::User, &chat.text),
        false => messages.add_audio_message(TextMessageRole::User, &chat.text, clips),
    };
    Ok(messages.into())
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum = logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln() + max;
    logits.iter().map(|l| l - sum).collect()
}

/// The largest difference of a greedy answer's log-probabilities from the reference's, every token at every step, and
/// the prompt tokens the prefix cache served.
async fn difference(model: &Model, chat: &Chat) -> anyhow::Result<(f32, usize)> {
    let vocab = chat.logits[0].len();
    let response = model
        .send_chat_request(
            request(chat)?
                .set_sampler_max_len(chat.tokens.len())
                .set_sampler_topk(1)
                .return_logprobs(true)
                .set_sampler_topn_logprobs(vocab),
        )
        .await?;
    anyhow::ensure!(
        response.usage.prompt_tokens == chat.prompt_tokens,
        "{} prompt tokens for {}",
        response.usage.prompt_tokens,
        chat.prompt_tokens
    );
    let steps = response.choices[0]
        .logprobs
        .as_ref()
        .and_then(|logprobs| logprobs.content.as_ref())
        .ok_or_else(|| anyhow::anyhow!("no logprobs"))?;
    anyhow::ensure!(steps.len() == chat.tokens.len(), "{} steps", steps.len());
    let mut worst = 0f32;
    for (step, (token, logits)) in steps.iter().zip(chat.tokens.iter().zip(&chat.logits)) {
        anyhow::ensure!(
            step.top_logprobs.len() == vocab,
            "not every log-probability"
        );
        let expected = log_softmax(logits);
        for entry in &step.top_logprobs {
            worst = worst.max((entry.logprob - expected[entry.token_id as usize]).abs());
        }
        let ours = step.top_logprobs[0].token_id;
        anyhow::ensure!(ours == *token, "{ours} for {token}, off by {worst}");
    }
    let cached = response
        .usage
        .prompt_tokens_details
        .as_ref()
        .map_or(0, |details| details.cached_tokens);
    Ok((worst, cached))
}

async fn load(dir: &Path, gguf: bool, cuda: bool, paged: bool) -> anyhow::Result<Model> {
    macro_rules! place {
        ($builder:expr) => {{
            let mut builder = $builder.with_dtype(ModelDType::F32);
            builder = match cuda {
                true => builder.with_device("cuda:0"),
                false => builder.with_force_cpu(),
            };
            if paged {
                builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
            }
            Ok(builder.build().await?)
        }};
    }
    let id = dir.to_string_lossy();
    match gguf {
        true => place!(GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ])),
        false => place!(MultimodalModelBuilder::new(id)),
    }
}

#[tokio::test]
async fn chats_answer_as_the_published_code() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let has_cuda = cfg!(feature = "cuda") && inference_tensor::Device::new_cuda(0).is_ok();
    let checkpoint = copied(&CHECKPOINT_FILES)?;
    let pair = copied(&[GGUF, MMPROJ])?;
    let mut failures = Vec::new();
    for cuda in [false, true].into_iter().filter(|cuda| !cuda || has_cuda) {
        let tol = if cuda { CUDA_TOL } else { CPU_TOL };
        for (gguf, paged) in [(false, false), (false, true), (true, false), (true, true)] {
            let dir = if gguf { &pair } else { &checkpoint };
            let label = format!("gguf={gguf} cuda={cuda} paged={paged}");
            let model = load(dir.path(), gguf, cuda, paged).await?;
            // each alone, then all at once over the prefixes those left behind
            let mut alone = Vec::new();
            for chat in &golden.chats {
                alone.push(difference(&model, chat).await);
            }
            let together =
                futures::future::join_all(golden.chats.iter().map(|chat| difference(&model, chat)))
                    .await;
            // the last chat's text runs past the block its clip ends in
            match together.last() {
                Some(Ok((_, 0))) if paged && cuda => {
                    failures.push(format!("{label}: the prefix cache served nothing"));
                }
                _ => {}
            }
            for (round, results) in [("alone", alone), ("together", together)] {
                for (i, result) in results.into_iter().enumerate() {
                    eprintln!("{label} chat {i} {round}: {result:?}");
                    match result {
                        Ok((worst, _)) if worst < tol => {}
                        other => failures.push(format!("{label} chat {i} {round}: {other:?}")),
                    }
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

// the UQFF an ISQ load writes reloads, its residual tensors under the names the model reads, and decodes alike
#[tokio::test]
async fn an_isq_load_writes_a_uqff_that_reloads_and_decodes_alike() -> anyhow::Result<()> {
    let golden = golden()?;
    let chat = &golden.chats[1];
    let checkpoint = copied(&CHECKPOINT_FILES)?;
    let builder = |dir: &Path| {
        MultimodalModelBuilder::new(dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
    };
    let request = || request(chat).expect("the fixture's clip reads");
    let steps = chat.tokens.len();
    let (written, read) =
        traces::isq_and_uqff_reload_traces(checkpoint.path(), builder, request, steps).await?;
    anyhow::ensure!(
        traces::close(&written, &read, UQFF_TOL),
        "the UQFF reload moved: {read:?} vs {written:?}"
    );
    Ok(())
}
