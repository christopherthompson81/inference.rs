//! A tiny Llama on Metal where a second thread uses the device: a measurement builds each layer while the one before it
//! runs, and an ISQ load quantizes on workers while it reads. Each scores as on the CPU. Chats served together answer
//! as they do alone.
#![cfg(feature = "metal")]

use std::path::Path;

use inference::{
    HessiansConfig, IsqType, MeasureConfig, Model, ModelDType, PagedAttentionMetaBuilder,
    PromptInput, PromptLogitsRequest, RequestBuilder, TextMessageRole, TextMessages,
    TextModelBuilder,
};
use inference_api::engine_logits::KldBaseJob;
use inference_api::measure::{ScoringPath, score_bases};
use inference_tensor::Device;

#[path = "../support/llama_tiny.rs"]
mod support;
#[path = "../support/traces.rs"]
mod traces;

const LAYERS: usize = 8;
const KV_HEADS: usize = 2;
const TEXT: &str =
    "The quick brown fox jumps over the lazy dog while the river runs past the old mill. ";
const TEXT_REPEATS: usize = 16;
const CONTEXT: usize = 48;
const CHUNKS: usize = 3;
const TOKENS: [u32; 12] = [1, 15, 40, 7, 99, 3, 61, 22, 8, 130, 5, 77];
const KLD_TOLERANCE: f64 = 1e-4;
const HESSIAN_TOLERANCE: f32 = 1e-3;
const LOGPROB_TOLERANCE: f32 = 0.2;
const CHATS: [&str; 4] = ["say a", "say b", "say c", "say d"];
const CHAT_TOKENS: usize = 16;
const CHAT_TOLERANCE: f32 = 1e-3;

fn checkpoint() -> anyhow::Result<tempfile::TempDir> {
    checkpoint_with(KV_HEADS)
}

fn checkpoint_with(kv_heads: usize) -> anyhow::Result<tempfile::TempDir> {
    let checkpoint = support::tiny_llama_checkpoint_with(serde_json::json!({
        "num_hidden_layers": LAYERS,
        "num_key_value_heads": kv_heads,
    }))?;
    std::fs::write(
        checkpoint.path().join("text.txt"),
        TEXT.repeat(TEXT_REPEATS),
    )?;
    Ok(checkpoint)
}

fn builder(dir: &Path) -> TextModelBuilder {
    TextModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32)
}

#[tokio::test]
async fn a_streamed_base_matches_the_cpu() -> anyhow::Result<()> {
    let checkpoint = checkpoint()?;
    let base = checkpoint.path().join("base.kld");
    builder(checkpoint.path())
        .with_measurement(MeasureConfig::WriteBase(KldBaseJob {
            text: checkpoint.path().join("text.txt"),
            n_ctx: CONTEXT,
            chunks: CHUNKS,
            output: base.clone(),
        }))
        .build()
        .await?;
    let cpu = builder(checkpoint.path()).with_force_cpu().build().await?;
    let run = score_bases(&cpu, String::new(), &[base], ScoringPath::Prompt).await?;
    let (kld, base_ppl) = (run.scores[0].kld, run.scores[0].base_ppl);
    // a base of NaN rows has a KLD of 0
    anyhow::ensure!(
        base_ppl.is_finite() && kld.abs() < KLD_TOLERANCE,
        "the streamed base, of perplexity {base_ppl}, sits {kld} from the CPU's model"
    );
    Ok(())
}

#[tokio::test]
async fn streamed_hessians_match_the_cpu() -> anyhow::Result<()> {
    let checkpoint = checkpoint()?;
    let dirs = ["cpu", "metal"].map(|name| checkpoint.path().join(name));
    for (dir, on_cpu) in dirs.iter().zip([true, false]) {
        let builder =
            builder(checkpoint.path()).with_measurement(MeasureConfig::Hessians(HessiansConfig {
                chunk_size: CONTEXT,
                ..HessiansConfig::new(checkpoint.path().join("text.txt"), dir.clone())
            }));
        if on_cpu {
            builder.with_force_cpu()
        } else {
            builder
        }
        .build()
        .await?;
    }
    for layer in 0..LAYERS {
        let file = format!("model.layers.{layer}.mlp.down_proj.safetensors");
        let [cpu, metal] = [0, 1].map(|i| {
            let tensors = inference_tensor::safetensors::load(dirs[i].join(&file), &Device::Cpu)?;
            anyhow::Ok(tensors["hin"].clone())
        });
        let (cpu, metal) = (cpu?, metal?);
        let largest = |t: &inference_tensor::Tensor| t.abs()?.max_all()?.to_scalar::<f32>();
        let apart = largest(&(&cpu - &metal)?)? / largest(&cpu)?;
        anyhow::ensure!(apart < HESSIAN_TOLERANCE, "layer {layer}: {apart} apart");
    }
    Ok(())
}

async fn score(model: &Model) -> anyhow::Result<Vec<f32>> {
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(TOKENS.to_vec()),
            output: Default::default(),
            audio: Vec::new(),
        })
        .await?;
    let logprobs = scored.token_logprobs.iter().skip(1);
    Ok(logprobs.map(|l| l.unwrap_or(f32::NAN)).collect())
}

#[tokio::test]
async fn an_isq_load_scores_as_on_the_cpu() -> anyhow::Result<()> {
    let checkpoint = checkpoint()?;
    let build = || builder(checkpoint.path()).with_isq(IsqType::Q8_0);
    let cpu = score(&build().with_force_cpu().build().await?).await?;
    let metal = score(&build().build().await?).await?;
    anyhow::ensure!(
        cpu.iter()
            .zip(&metal)
            .all(|(a, b)| (a - b).abs() < LOGPROB_TOLERANCE),
        "CPU {cpu:?}, Metal {metal:?}"
    );
    Ok(())
}

#[tokio::test]
async fn chats_served_together_answer_as_alone() -> anyhow::Result<()> {
    let mut differ = Vec::new();
    // a single K/V head leaves a dimension of 1 before the matrices of a batch
    for kv_heads in [1, KV_HEADS] {
        let checkpoint = checkpoint_with(kv_heads)?;
        for paged in [true, false] {
            let mut builder = builder(checkpoint.path()).with_prefix_cache_n(None);
            if paged {
                builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
            }
            let model = builder.build().await?;
            let chat = |text| {
                let messages = TextMessages::new().add_message(TextMessageRole::User, text);
                traces::greedy(&model, RequestBuilder::from(messages), CHAT_TOKENS)
            };
            let mut alone = Vec::new();
            for text in CHATS {
                alone.push(chat(text).await?.0);
            }
            let [a, b, c, d] = CHATS.map(chat);
            let (a, b, c, d) = tokio::try_join!(a, b, c, d)?;
            for (i, (alone, together)) in alone.iter().zip([a.0, b.0, c.0, d.0]).enumerate() {
                if !traces::close(alone, &together, CHAT_TOLERANCE) {
                    differ.push(format!("chat {i}, {kv_heads} K/V heads, paged {paged}"));
                }
            }
        }
    }
    anyhow::ensure!(differ.is_empty(), "differ from alone: {differ:?}");
    Ok(())
}
