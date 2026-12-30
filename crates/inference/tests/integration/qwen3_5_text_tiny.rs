//! A tiny random-weight Qwen3.5 text checkpoint: the one text loader whose runtime config differs from the checkpoint's.

use std::path::Path;

use inference::{
    IsqType, LogitsOutput, MemoryGpuConfig, Model, ModelDType, PagedAttentionMetaBuilder,
    PromptInput, PromptLogitsRequest, RequestBuilder, TextMessageRole, TextMessages,
    TextModelBuilder,
};
use inference_models_qwen::qwen3_5::{Qwen3_5TextModel, TextConfig};
use inference_nn::paged_attention::AttentionImplementation;

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/decode_graphs.rs"]
mod decode_graphs;
#[path = "../support/recording.rs"]
mod recording;
#[path = "../support/tiny_drafter.rs"]
mod tiny_drafter;
#[path = "../support/tiny_eagle3.rs"]
mod tiny_eagle3;
#[path = "../support/traces.rs"]
mod traces;

const DECLARED_CONTEXT: u64 = 1024;
const RUNTIME_LIMIT: usize = 256;
// a paged cache sized well under a long declared context (the cache rounds up to whole MB, ~1K tokens here)
const PAGED_CONTEXT: usize = 128;
const LONG_CONTEXT: u64 = 1 << 20;
const NUM_LAYERS: usize = 4;
const VOCAB: usize = 266;
// the target's hidden size, which a DFlash drafter must share
const HIDDEN: usize = 64;
pub(crate) const HEAD_DIM: usize = 32;
// 32 decodes through the gather, which a graph cannot capture
pub(crate) const GRAPH_HEAD_DIM: usize = 64;
const PARTIAL_ROTARY_FACTOR: f64 = 0.25;
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

pub(crate) fn tiny_qwen3_5_text(head_dim: usize, mtp: bool) -> anyhow::Result<tempfile::TempDir> {
    tiny_qwen3_5_text_with(head_dim, mtp, serde_json::json!({}))
}

/// As [`tiny_qwen3_5_text`], with `patch`'s keys overriding the config's; weights are seeded by name, so alike.
fn tiny_qwen3_5_text_with(
    head_dim: usize,
    mtp: bool,
    patch: serde_json::Value,
) -> anyhow::Result<tempfile::TempDir> {
    let rotary_pairs = (head_dim as f64 * PARTIAL_ROTARY_FACTOR) as usize / 2;
    // split 2:1:1 over the rotated pairs, the shape of Qwen3.5's own sections
    let section = rotary_pairs / 4;
    let mut config = serde_json::json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "head_dim": head_dim,
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 128,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "hidden_act": "silu",
        "max_position_embeddings": DECLARED_CONTEXT,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": PARTIAL_ROTARY_FACTOR,
            "mrope_section": [2 * section, section, section]
        },
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "tie_word_embeddings": false
    });
    if mtp {
        config["mtp_num_hidden_layers"] = 1.into();
    }
    for (key, value) in patch.as_object().expect("a config patch is a JSON object") {
        config[key] = value.clone();
    }
    let scratch = tempfile::tempdir()?;
    let config_path = scratch.path().join("config.json");
    std::fs::write(&config_path, config.to_string())?;
    let files = [
        config_path,
        format!("{FIXTURES}/paddleocr_vl/tiny/tokenizer.json").into(),
        format!("{FIXTURES}/llama_tiny/tokenizer_config.json").into(),
        format!("{FIXTURES}/llama_tiny/chat_template.jinja").into(),
    ];
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    let cfg: TextConfig = serde_json::from_value(config)?;
    // the joint head reads its last layer in whichever shape the file has, under GGUF's names or the published ones
    let shapes = [(
        "decision.scorer_out.weight".to_string(),
        vec![JOINT_HEAD_WIDTH],
    )];
    recording::record_checkpoint_seeded_with_shapes(
        &files,
        NUM_LAYERS + usize::from(mtp),
        &["mtp.d2t", "residual_scorer.0.weight"],
        shapes.into(),
        |vb, metadata| {
            Qwen3_5TextModel::new(
                &cfg,
                vb,
                false,
                mtp,
                None,
                metadata,
                AttentionImplementation::Eager,
            )
            .map(|_| ())
        },
    )
}

async fn a_uqff_keeps_the_checkpoint_context_when_written_under_max_model_len() -> anyhow::Result<()>
{
    let checkpoint = tiny_qwen3_5_text(HEAD_DIM, false)?;
    let uqff = tempfile::tempdir()?;
    TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_isq(IsqType::Q8_0)
        .with_max_model_len(RUNTIME_LIMIT)
        .write_uqff(uqff.path().join("model.uqff"))
        .build()
        .await?;
    let written: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(uqff.path().join("config.json"))?)?;
    assert_eq!(written["max_position_embeddings"], DECLARED_CONTEXT);
    Ok(())
}

// two prompts that differ only in their last token
const PROMPT: [u32; 4] = [40, 41, 42, 43];
const OTHER_LAST: u32 = 44;
const BIDIRECTIONAL_DIFF: f32 = 1e-4;

async fn first_row_logits(model: &Model, prompt: &[u32]) -> anyhow::Result<Vec<f32>> {
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(prompt.to_vec()),
            output: LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    let logits = scored.logits.expect("the request asked for logits");
    Ok(logits[..scored.vocab_size].to_vec())
}

/// How far the first row's logits move when the prompt's last token changes.
async fn first_row_shift(model: &Model) -> anyhow::Result<f32> {
    let mut other = PROMPT;
    other[PROMPT.len() - 1] = OTHER_LAST;
    let (a, b) = (
        first_row_logits(model, &PROMPT).await?,
        first_row_logits(model, &other).await?,
    );
    Ok(a.iter()
        .zip(&b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max))
}

async fn assert_bidirectional_prompt(cuda: bool) -> anyhow::Result<()> {
    for causal in [true, false] {
        let checkpoint = tiny_qwen3_5_text_with(
            GRAPH_HEAD_DIM,
            false,
            serde_json::json!({"is_causal": causal}),
        )?;
        let builder = TextModelBuilder::new(checkpoint.path().to_string_lossy());
        let builder = if cuda {
            builder
                .with_dtype(ModelDType::BF16)
                .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        } else {
            builder.with_dtype(ModelDType::F32).with_force_cpu()
        };
        let shift = first_row_shift(&builder.build().await?).await?;
        // the recurrent layers stay causal, so only the full-attention layers carry the later token back
        if causal {
            assert_eq!(shift, 0.0, "a causal first row saw a later token");
        } else {
            assert!(
                shift > BIDIRECTIONAL_DIFF,
                "a bidirectional first row moved {shift}"
            );
        }
    }
    Ok(())
}

async fn a_bidirectional_prompt_reaches_back_from_later_tokens() -> anyhow::Result<()> {
    assert_bidirectional_prompt(false).await
}

async fn a_paged_gpu_bidirectional_prompt_reaches_back_from_later_tokens() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    assert_bidirectional_prompt(true).await
}

async fn a_paged_cache_smaller_than_the_model_caps_its_listed_length() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let patch = serde_json::json!({"max_position_embeddings": LONG_CONTEXT});
    let checkpoint = tiny_qwen3_5_text_with(GRAPH_HEAD_DIM, false, patch)?;
    let paged = PagedAttentionMetaBuilder::default()
        .with_gpu_memory(MemoryGpuConfig::ContextSize(PAGED_CONTEXT))
        .build()?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(paged)
        .build()
        .await?;
    let listed = serde_json::to_value(model.models()?)?;
    let len = listed["data"][0]["max_model_len"].as_u64().unwrap();
    // at least the size asked for, and nowhere near the checkpoint's own context
    assert!(
        len >= PAGED_CONTEXT as u64 && len < LONG_CONTEXT / 64,
        "{listed}"
    );
    // a prompt past it is refused as one that can never fit, not left waiting
    let prompt = PromptInput::Tokens((0..len as u32 + 1).map(|t| 40 + t % 200).collect());
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt,
            output: LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await;
    assert!(scored.is_err());
    Ok(())
}

// wider than the vocabulary, so every prompt token indexes a row
const DECISION_HEAD_SIZE: usize = 300;

async fn a_decision_head_replaces_the_vocabulary_logits() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_5_text_with(
        HEAD_DIM,
        false,
        serde_json::json!({"decision_head_size": DECISION_HEAD_SIZE}),
    )?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(PROMPT.to_vec()),
            output: LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    assert_eq!(scored.vocab_size, DECISION_HEAD_SIZE);
    let rows = scored.logits.expect("the request asked for logits");
    assert!(rows.iter().all(|v| v.is_finite()) && rows.iter().any(|v| *v != 0.0));
    Ok(())
}

// a joint decision head (clef) loads after the trunk, whose output is then the normed hidden state
async fn a_joint_head_returns_the_hidden_states() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_5_text_with(
        HEAD_DIM,
        false,
        serde_json::json!({"joint_head": {
            "width": JOINT_HEAD_WIDTH, "feedforward": 32, "heads": 2, "routing_layers": 1, "layers": 1, "norm_eps": 1e-5
        }}),
    )?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(PROMPT.to_vec()),
            output: LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    assert_eq!(scored.vocab_size, HIDDEN);
    Ok(())
}

const JOINT_HEAD_WIDTH: usize = 16;
const GRAPH_MAX_LEN: usize = 8;
const MTP_N_PREDICT: usize = 2;
// plain decoding of a split keeps f16 K/V on the CPU, drafting the paged cache's
const SPLIT_LOGPROB_TOLERANCE: f32 = 0.05;
const DFLASH_BLOCK: usize = 4;
const DRAFTER_TARGET: tiny_drafter::DrafterTarget = tiny_drafter::DrafterTarget {
    hidden: HIDDEN,
    vocab: VOCAB,
    taps: &[1, 3],
};
const DFLASH_N_PREDICT: usize = 2;
// up to 7 drafts, so an autotuned drafter chooses between 3, 5 and 7
const AUTO_DFLASH_BLOCK: usize = 8;
// every drafter layer windowed, which its decode graphs need
const DFLASH_WINDOW: usize = 32;
const DFLASH_COMPONENT: &str = "dflash";
const MTP_COMPONENT: &str = "mtp";
// DSpark drafts from the anchor row too, so its block of 3 rows yields as many drafts as DFlash's 4
const DSPARK_BLOCK: usize = 3;
const DSPARK_MARKOV_RANK: usize = 8;

async fn paged_gpu_model(mtp: bool) -> anyhow::Result<(tempfile::TempDir, Model)> {
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, mtp)?;
    let builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
    let builder = if mtp {
        builder.with_builtin_mtp(Some(MTP_N_PREDICT))
    } else {
        builder
    };
    let model = builder.build().await?;
    Ok((checkpoint, model))
}

async fn paged_gpu_rounds() -> anyhow::Result<decode_graphs::Rounds> {
    let (_checkpoint, model) = paged_gpu_model(false).await?;
    decode_graphs::rounds(&model, GRAPH_MAX_LEN).await
}

// Each GRAPH_PROMPTS entry's greedy (token, logprob) per step.
const GRAPH_TRACES: [&[(u32, f32)]; decode_graphs::GRAPH_PROMPTS.len()] = [
    &[
        (9, -0.4501265),
        (193, -0.76926416),
        (189, -0.28025556),
        (217, -1.1754965),
        (21, -2.0956717),
        (55, -0.82508224),
        (172, -0.029812645),
        (193, -0.99381155),
    ],
    &[
        (9, -0.5188245),
        (193, -0.9457299),
        (189, -0.28283915),
        (217, -1.089729),
        (21, -1.7542188),
        (55, -1.1566712),
        (172, -0.02740049),
        (241, -1.1313995),
    ],
    &[
        (9, -0.5884266),
        (193, -0.8403543),
        (189, -0.24684215),
        (217, -1.145189),
        (125, -1.9596578),
        (14, -0.29733655),
        (240, -1.6873292),
        (68, -0.5975468),
    ],
    &[
        (9, -0.45637178),
        (193, -0.66758424),
        (189, -0.25932452),
        (217, -0.9372047),
        (21, -1.8989222),
        (55, -0.8179172),
        (172, -0.033267055),
        (193, -0.8706901),
    ],
    &[
        (9, -0.64795035),
        (193, -0.70973366),
        (189, -0.32321578),
        (217, -1.0392342),
        (80, -1.9292932),
        (2, -0.9089281),
    ],
];

// Hybrid decode steps (attention and recurrent layers) replay captured graphs and give the eager output.
#[tokio::test]
async fn hybrid_paged_gpu_decode_replays_cuda_graphs() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    let rounds = paged_gpu_rounds().await?;
    decode_graphs::assert_replayed(&decode_graphs::Counters::take(&snapshotter));
    decode_graphs::assert_traces_up_to_ties(&rounds, &GRAPH_TRACES);
    Ok(())
}

#[tokio::test]
async fn hybrid_paged_gpu_decode_without_cuda_graphs_matches() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    decode_graphs::disable_graphs();
    let snapshotter = decode_graphs::recorder();
    let rounds = paged_gpu_rounds().await?;
    decode_graphs::assert_disabled(&decode_graphs::Counters::take(&snapshotter));
    decode_graphs::assert_traces_up_to_ties(&rounds, &GRAPH_TRACES);
    Ok(())
}

// With a drafter attached, graphs capture the fixed-width verify steps and the head's drafts; greedy output holds.
#[tokio::test]
async fn hybrid_builtin_mtp_replays_verify_graphs() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    let (_checkpoint, model) = paged_gpu_model(true).await?;
    let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_replayed(&counters);
    decode_graphs::assert_only_prompts_skip(&counters);
    decode_graphs::assert_component_replayed(&counters, MTP_COMPONENT);
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    assert!(drafts > 0, "MTP never drafted");
    decode_graphs::assert_traces_up_to_ties(&rounds, &GRAPH_TRACES);
    Ok(())
}

// target ids a head's rows are listed at: a scramble of the whole vocabulary, as the published tables' rank order is
const DRAFT_ID_STRIDE: usize = 5;

// two opposite rows this large answer every step with one of them, so an untrained head's drafts are taken too
const LOUD_IDS: [usize; 2] = [70, 71];
const LOUD_ROW: f64 = 10.0;

/// Rewrites `checkpoint`'s LM head with two loud rows; `reduced` gives the MTP head its own copy of it, the rows
/// scrambled, with their target ids.
fn write_heads(checkpoint: &Path, reduced: bool) -> anyhow::Result<()> {
    use inference_tensor::{DType, Device, Tensor, safetensors};
    const HEAD: &str = "lm_head.weight";
    let ids = (0..VOCAB)
        .map(|row| i32::try_from(row * DRAFT_ID_STRIDE % VOCAB))
        .collect::<Result<Vec<_>, _>>()?;
    let ids = Tensor::new(ids.as_slice(), &Device::Cpu)?;
    for entry in std::fs::read_dir(checkpoint)? {
        let file = entry?.path();
        if file.extension().is_none_or(|ext| ext != "safetensors") {
            continue;
        }
        let mut tensors = safetensors::load(&file, &Device::Cpu)?;
        if let Some(head) = tensors.get(HEAD) {
            let [up, down] = LOUD_IDS;
            let loud = Tensor::ones((1, HIDDEN), head.dtype(), &Device::Cpu)?;
            let head = head
                .slice_assign(&[up..up + 1, 0..HIDDEN], &(&loud * LOUD_ROW)?)?
                .slice_assign(&[down..down + 1, 0..HIDDEN], &(&loud * -LOUD_ROW)?)?;
            if reduced {
                let rows = head.index_select(&ids.to_dtype(DType::U32)?, 0)?;
                tensors.insert(format!("mtp.{HEAD}"), rows);
                tensors.insert("mtp.d2t".to_string(), ids.clone());
            }
            tensors.insert(HEAD.to_string(), head);
            safetensors::save(&tensors, &file)?;
            return Ok(());
        }
    }
    anyhow::bail!("the checkpoint has no `{HEAD}`")
}

// The head drafting through an LM head of its own in another row order drafts what it does through the model's.
#[tokio::test]
async fn an_mtp_head_with_its_own_vocabulary_drafts_as_with_the_models() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, true)?;
    let mut runs = Vec::new();
    for reduced in [false, true] {
        write_heads(checkpoint.path(), reduced)?;
        let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
            .with_builtin_mtp(Some(MTP_N_PREDICT))
            .build()
            .await?;
        let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
        let stats = model.speculative_stats()?.data;
        let accepted = stats.iter().map(|m| m.draft_tokens_accepted).sum::<usize>();
        anyhow::ensure!(
            accepted > 0,
            "nothing accepted, reduced {reduced}: {stats:?}"
        );
        let ids = rounds
            .iter()
            .flatten()
            .map(|trace| trace.iter().map(|(id, _)| *id).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        runs.push((ids, accepted));
    }
    assert_eq!(runs[0], runs[1], "(tokens, accepted) of each head");
    Ok(())
}

// Attention and recurrent layers on both devices: the built-in head drafts and greedy output holds.
#[tokio::test]
async fn hybrid_builtin_mtp_drafts_for_layers_split_with_the_cpu() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, true)?;
    let mut runs = Vec::new();
    for drafting in [false, true] {
        let mut builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
            .with_device_layers(vec![format!("0:{}", NUM_LAYERS / 2)]);
        if drafting {
            builder = builder.with_builtin_mtp(Some(MTP_N_PREDICT));
        }
        let model = builder.build().await?;
        for prompt in decode_graphs::GRAPH_PROMPTS {
            let messages = TextMessages::new().add_message(TextMessageRole::User, prompt);
            runs.push(
                traces::greedy(&model, messages.into(), GRAPH_MAX_LEN)
                    .await?
                    .0,
            );
        }
        let stats = model.speculative_stats()?.data;
        assert_eq!(drafting, stats.iter().map(|m| m.drafts).sum::<usize>() > 0);
    }
    let (plain, drafted) = runs.split_at(decode_graphs::GRAPH_PROMPTS.len());
    for (plain, drafted) in plain.iter().zip(drafted) {
        assert!(
            traces::close(plain, drafted, SPLIT_LOGPROB_TOLERANCE),
            "{plain:?} vs {drafted:?}"
        );
    }
    Ok(())
}

// A v1 DFlash drafter sized to the graph fixture: it reuses the target's embeddings and head, and taps two layers.
pub(crate) fn tiny_dflash(window: usize) -> anyhow::Result<tempfile::TempDir> {
    tiny_drafter::tiny_drafter(
        &DRAFTER_TARGET,
        serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": DFLASH_BLOCK,
            "layer_types": ["sliding_attention"],
            "sliding_window": window,
        }),
        None,
    )
}

// A DSpark drafter on the same backbone: a Markov head, drafts from the anchor row, windowed or full attention.
fn tiny_dspark(window: Option<usize>) -> anyhow::Result<tempfile::TempDir> {
    let layer_type = if window.is_some() {
        "sliding_attention"
    } else {
        "full_attention"
    };
    tiny_drafter::tiny_drafter(
        &DRAFTER_TARGET,
        serde_json::json!({
            "architectures": ["DSparkDraftModel"],
            "block_size": DSPARK_BLOCK,
            "layer_types": [layer_type],
            "sliding_window": window,
            "markov_rank": DSPARK_MARKOV_RANK,
            "markov_head_type": "vanilla",
        }),
        Some(DSPARK_MARKOV_RANK),
    )
}

// An external DFlash drafter on a text model drafts, both its and the target's graphs replay, and greedy output holds.
#[tokio::test]
async fn hybrid_dflash_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    let drafter = tiny_dflash(DFLASH_WINDOW)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_N_PREDICT))
        .build()
        .await?;
    let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_replayed(&counters);
    decode_graphs::assert_only_prompts_skip(&counters);
    decode_graphs::assert_component_replayed(&counters, DFLASH_COMPONENT);
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    assert!(drafts > 0, "DFlash never drafted");
    decode_graphs::assert_traces_up_to_ties(&rounds, &GRAPH_TRACES);
    Ok(())
}

// a tree of this many drafts over a 4-position block, from this many candidates per position: the first level takes
// all but one, the rest go a level deeper
const TREE_NODES: usize = 15;
const TREE_BLOCK: usize = 5;
const TREE_CANDIDATES: usize = 12;
// GDN heads as wide as the fused verify kernel, whose transition log a tree verify needs
const TREE_GDN_HEAD_DIM: usize = 128;

// The chain the tree test compares with: as many drafts as the tree's block holds
const TREE_CHAIN_DRAFTS: usize = TREE_BLOCK - 1;
// replies long enough for several tree steps to accept
const TREE_MAX_LEN: usize = 24;

// A UBTree drafter verifying draft trees (rows at their depth's position, attention over ancestors, GDN state along
// each path, the accepted path moved into place) gives what it gives verifying chains. Each prompt decodes alone:
// batched, the two accept differently, so they batch different sequences together, and the fused 128-wide GDN
// verify's reductions follow the batch's shape. That verify drifts from plain decode alike either way.
#[tokio::test]
async fn hybrid_ubtree_draft_trees_keep_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_text_with(
        GRAPH_HEAD_DIM,
        false,
        serde_json::json!({
            "linear_key_head_dim": TREE_GDN_HEAD_DIM,
            "linear_value_head_dim": TREE_GDN_HEAD_DIM,
        }),
    )?;
    let drafter = tiny_drafter::tiny_ubtree(&DRAFTER_TARGET, TREE_BLOCK, TREE_CANDIDATES)?;
    let builder = |drafts: usize| {
        TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(
                inference::PagedAttentionMetaBuilder::default()
                    .build()
                    .unwrap(),
            )
            .with_mtp_model(drafter.path().to_string_lossy(), Some(drafts))
    };
    let chains =
        decode_graphs::solo_traces(&builder(TREE_CHAIN_DRAFTS).build().await?, TREE_MAX_LEN)
            .await?;
    let snapshotter = decode_graphs::recorder();
    let model = builder(TREE_NODES).with_mtp_draft_tree().build().await?;
    let traces = decode_graphs::solo_traces(&model, TREE_MAX_LEN).await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    assert!(
        counters.total("inference_speculative_tree_steps_total", &[]) > 0,
        "no step verified a tree: {counters:?}"
    );
    // tree graphs are captured at their first step rather than at startup, and replayed after
    let target = ("component", "target");
    let events = |labels: &[(&str, &str)]| counters.total(decode_graphs::EVENTS, labels);
    assert!(
        events(&[target, ("event", "replay"), ("outcome", "success")]) > 0
            && events(&[target, ("outcome", "failure")]) == 0
            && events(&[target, ("event", "eager_fallback")]) == 0,
        "tree steps did not replay graphs: {counters:?}"
    );
    let stats = model.speculative_stats()?;
    let accepted: usize = stats.data.iter().map(|m| m.draft_tokens_accepted).sum();
    assert!(accepted > 0, "no tree node was accepted");
    decode_graphs::assert_rounds_up_to_ties(&[traces], &[chains]);
    Ok(())
}

// a reply a regex forces from its first token on
const FORCED_REPLY: &str = "abcabcabcabcabcabcabcabc";
const FORCED_REPLY_MAX_TOKENS: usize = 48;

// A reply its grammar forces drafts the forced tokens, which verification takes whatever the drafter guessed; the
// random-weight drafter's own guesses would mostly miss
async fn a_grammar_forced_reply_lands_every_draft() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dflash(DFLASH_WINDOW)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_N_PREDICT))
        .build()
        .await?;
    let request = serde_json::json!({
        "model": "default", "max_tokens": FORCED_REPLY_MAX_TOKENS, "temperature": 0.0,
        "messages": [{"role": "user", "content": "abc"}],
        "grammar": {"type": "regex", "value": FORCED_REPLY},
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .chat_json(request.to_string().as_bytes(), Default::default())
            .await?,
    )?;
    let content = response["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    anyhow::ensure!(
        content == FORCED_REPLY,
        "the forced reply came out {content:?}"
    );
    let (proposed, accepted) = model
        .speculative_stats()?
        .data
        .iter()
        .fold((0, 0), |(p, a), m| {
            (p + m.draft_tokens_proposed, a + m.draft_tokens_accepted)
        });
    anyhow::ensure!(proposed > 0, "the forced reply never drafted");
    anyhow::ensure!(
        accepted == proposed,
        "{accepted} of {proposed} drafts landed in a reply the grammar forced"
    );
    Ok(())
}

// the tokenizer's last two added tokens, renamed into a think block's markers
const THINK_TOKEN_IDS: [u64; 2] = [264, 265];
const THINK_TAGS: [&str; 2] = ["<think>", "</think>"];
// a generation prompt left inside an open think block, as Qwen's thinking template leaves it
const THINK_TEMPLATE: &str = "{%- for message in messages -%}{{- message['role'] + ': ' + message['content'] + '\\n' \
    -}}{%- endfor -%}{%- if add_generation_prompt -%}{{- 'assistant: <think>\\n' -}}{%- endif -%}\
    {#- </think> -#}";
// reasoning tokens before the budget closes the block
const THINK_BUDGET: usize = 4;

// A reply grammar held back through the reasoning still drafts what it forces once the block closes: the drafter's
// verify steps run unconstrained through the reasoning and constrained after it
async fn a_grammar_after_reasoning_lands_its_forced_drafts() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dflash(DFLASH_WINDOW)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let path = checkpoint.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    for added in tokenizer["added_tokens"]
        .as_array_mut()
        .into_iter()
        .flatten()
    {
        if let Some(at) = THINK_TOKEN_IDS.iter().position(|id| added["id"] == *id) {
            added["content"] = THINK_TAGS[at].into();
        }
    }
    std::fs::write(&path, tokenizer.to_string())?;
    std::fs::write(
        checkpoint.path().join("chat_template.jinja"),
        THINK_TEMPLATE,
    )?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_N_PREDICT))
        .build()
        .await?;
    let request = serde_json::json!({
        "model": "default", "max_tokens": FORCED_REPLY_MAX_TOKENS, "temperature": 0.0,
        "messages": [{"role": "user", "content": "abc"}], "thinking_budget": THINK_BUDGET,
        // random weights may pick EOS before the budget closes the block
        "logit_bias": {"2": -100.0},
        "grammar": {"type": "regex", "value": FORCED_REPLY},
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .chat_json(request.to_string().as_bytes(), Default::default())
            .await?,
    )?;
    let message = &response["choices"][0]["message"];
    anyhow::ensure!(
        message["reasoning_content"]
            .as_str()
            .is_some_and(|reasoning| !reasoning.is_empty()),
        "no reasoning before the reply: {message}"
    );
    anyhow::ensure!(
        message["content"] == FORCED_REPLY,
        "the forced reply after the reasoning came out {message}"
    );
    let (proposed, accepted) = model
        .speculative_stats()?
        .data
        .iter()
        .fold((0, 0), |(p, a), m| {
            (p + m.draft_tokens_proposed, a + m.draft_tokens_accepted)
        });
    anyhow::ensure!(
        accepted > 0,
        "none of {proposed} drafts landed, though the grammar forced the reply"
    );
    Ok(())
}

// An EAGLE 3.1 drafter (per-tap norms, normed chain) over three of the tiny target's four layers, in its own vocabulary
const EAGLE3: tiny_eagle3::Eagle3Shape = tiny_eagle3::Eagle3Shape {
    hidden: HIDDEN,
    heads: 2,
    kv_heads: 1,
    head_dim: GRAPH_HEAD_DIM,
    intermediate: 128,
    vocab: VOCAB,
    draft_vocab: 64,
    tap_layer_ids: [1, 2, 4],
    eagle31: true,
};
const EAGLE3_N_PREDICT: usize = 2;

// An EAGLE-3 drafter on the hybrid target drafts from its taps, the drafter's graphs replay, and greedy output holds.
#[tokio::test]
async fn hybrid_eagle3_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    let drafter = tiny_eagle3::tiny_eagle3(&EAGLE3)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(EAGLE3_N_PREDICT))
        .build()
        .await?;
    let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_replayed(&counters);
    decode_graphs::assert_component_replayed(&counters, MTP_COMPONENT);
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    assert!(drafts > 0, "EAGLE-3 never drafted");
    decode_graphs::assert_traces_up_to_ties(&rounds, &GRAPH_TRACES);
    Ok(())
}

// An autotuned DFlash drafter drafts shorter blocks than its largest, and greedy output holds.
async fn hybrid_autotuned_dflash_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_drafter::tiny_drafter(
        &DRAFTER_TARGET,
        serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": AUTO_DFLASH_BLOCK,
            "layer_types": ["sliding_attention"],
            "sliding_window": DFLASH_WINDOW,
        }),
        None,
    )?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), None)
        .with_mtp_auto_depth()
        .build()
        .await?;
    let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    assert!(drafts > 0, "DFlash never drafted");
    decode_graphs::assert_traces_up_to_ties(&rounds, &GRAPH_TRACES);
    // a reply reports its own drafts beside the server-wide counters
    let request = RequestBuilder::new()
        .add_message(TextMessageRole::User, "count")
        .set_sampler_max_len(GRAPH_MAX_LEN)
        .set_sampler_topk(1);
    let spec = model.send_chat_request(request).await?.usage.speculative;
    let spec = spec.expect("a DFlash reply reports its drafts");
    assert!(
        spec.steps > 0 && spec.accepted_tokens <= spec.proposed_tokens,
        "{spec:?}"
    );
    Ok(())
}

// A windowed DSpark drafter chains its Markov head inside the drafter's decode graph, and greedy output holds.
#[tokio::test]
async fn hybrid_dspark_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    let drafter = tiny_dspark(Some(DFLASH_WINDOW))?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DSPARK_BLOCK))
        .build()
        .await?;
    let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_component_replayed(&counters, DFLASH_COMPONENT);
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    assert!(drafts > 0, "DSpark never drafted");
    decode_graphs::assert_traces_up_to_ties(&rounds, &GRAPH_TRACES);
    Ok(())
}

// A windowed DSpine drafter, its code writes and serial refinement inside the drafter's decode graph, keeps greedy
// output; a sampled request drafts from its candidate distributions.
#[tokio::test]
async fn hybrid_dspine_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    let drafter = tiny_drafter::tiny_dspine(
        &DRAFTER_TARGET,
        serde_json::json!({
            "block_size": DFLASH_BLOCK,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "sliding_window": DFLASH_WINDOW,
        }),
    )?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_BLOCK - 1))
        .build()
        .await?;
    let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_component_replayed(&counters, DFLASH_COMPONENT);
    decode_graphs::assert_traces_up_to_ties(&rounds, &GRAPH_TRACES);
    let drafts = |model: &Model| -> anyhow::Result<usize> {
        Ok(model
            .speculative_stats()?
            .data
            .iter()
            .map(|m| m.drafts)
            .sum())
    };
    let greedy_drafts = drafts(&model)?;
    assert!(greedy_drafts > 0, "DSpine never drafted");
    let sampled = model
        .send_chat_request(
            RequestBuilder::new()
                .add_message(TextMessageRole::User, decode_graphs::GRAPH_PROMPTS[0])
                .set_sampler_temperature(1.0)
                .set_sampler_max_len(GRAPH_MAX_LEN),
        )
        .await?;
    assert_eq!(sampled.usage.completion_tokens, GRAPH_MAX_LEN);
    assert!(
        drafts(&model)? > greedy_drafts,
        "DSpine never drafted a sampled request"
    );
    Ok(())
}

// A full-attention DSpark drafter, the published shape, drafts on the eager path and greedy output holds.
async fn hybrid_dspark_with_full_attention_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dspark(None)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DSPARK_BLOCK))
        .build()
        .await?;
    let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    assert!(drafts > 0, "DSpark never drafted");
    decode_graphs::assert_traces_up_to_ties(&rounds, &GRAPH_TRACES);
    Ok(())
}

// Beside a quantized target cache, a full-attention drafter's layers stay BF16, and greedy output matches the target's
async fn a_full_attention_drafter_runs_beside_a_quantized_cache() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let paged = || {
        inference::PagedAttentionMetaBuilder::default()
            .with_paged_cache_type(inference::PagedCacheType::Quant { k: 8, v: 8 })
            .build()
    };
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let plain = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(paged()?)
        .build()
        .await?;
    let expected = decode_graphs::rounds(&plain, GRAPH_MAX_LEN).await?;
    drop(plain);
    let drafter = tiny_dspark(None)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(paged()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DSPARK_BLOCK))
        .build()
        .await?;
    let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    assert!(drafts > 0, "DSpark never drafted");
    let expected: Vec<&[(u32, f32)]> = expected.last().unwrap().iter().map(Vec::as_slice).collect();
    // speculative verification batches rows unlike plain decode, and this checkpoint has near ties
    decode_graphs::assert_traces_up_to_ties(&rounds, &expected);
    Ok(())
}

// On Metal the drafter's RoPE runs through the Metal rotary kernels, with per-batch caches.
#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_dflash_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    let drafter = tiny_dflash(DFLASH_WINDOW)?;
    let (_checkpoint, plain) = paged_gpu_model(false).await?;
    let expected = decode_graphs::rounds(&plain, GRAPH_MAX_LEN).await?;
    drop(plain);
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_N_PREDICT))
        .build()
        .await?;
    let rounds = decode_graphs::rounds(&model, GRAPH_MAX_LEN).await?;
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    assert!(drafts > 0, "DFlash never drafted");
    // the last round decodes every prompt
    let expected: Vec<&[(u32, f32)]> = expected.last().unwrap().iter().map(Vec::as_slice).collect();
    decode_graphs::assert_traces(&rounds, &expected);
    Ok(())
}

// past the Metal recurrence kernel's chunked threshold
#[cfg(feature = "metal")]
const METAL_PROMPT_LEN: usize = 90;
#[cfg(feature = "metal")]
const METAL_REPLY_LEN: usize = 12;
#[cfg(feature = "metal")]
const METAL_TURN_LEN: usize = 9;
#[cfg(feature = "metal")]
const METAL_TURNS: usize = 3;

// A chat on Metal goes on from the recurrent state its last turn left, and each reply token scores as when one prefill
// reads all before it, which carries no state between forwards.
#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_chat_turns_carry_the_recurrent_state() -> anyhow::Result<()> {
    // the recurrence kernel for any head width, and one of the fixed widths
    for (gdn_head_dim, paged) in [(16, false), (64, false), (64, true)] {
        let checkpoint = tiny_qwen3_5_text_with(
            GRAPH_HEAD_DIM,
            false,
            serde_json::json!({
                "linear_key_head_dim": gdn_head_dim,
                "linear_value_head_dim": gdn_head_dim,
            }),
        )?;
        let load = async |kept| {
            let builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
                .with_dtype(ModelDType::BF16)
                .with_prefix_cache_n(kept);
            let builder = if paged {
                builder.with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
            } else {
                builder
            };
            builder.build().await
        };
        let keeping = load(Some(PREFIX_CACHE_SEQS)).await?;
        let plain = load(None).await?;
        let mut history = agent_tokens(METAL_PROMPT_LEN, 0);
        for turn in 0..METAL_TURNS {
            let (reply, cached) = agent_turn(&keeping, &history, METAL_REPLY_LEN).await?;
            anyhow::ensure!(
                (cached > 0) == (turn > 0),
                "paged {paged}, turn {turn} took {cached} tokens from the cache"
            );
            let mut expected = traces::Trace::new();
            for (token, _) in &reply {
                expected.extend(agent_turn(&plain, &history, 1).await?.0);
                history.push(*token);
            }
            // a near tie may break the other way, at the same logprob; the prefills read the reply's own tokens
            let close =
                |(a, b): (&(u32, f32), &(u32, f32))| (a.1 - b.1).abs() < BATCHED_LOGPROB_TOLERANCE;
            anyhow::ensure!(
                reply.len() == METAL_REPLY_LEN && reply.iter().zip(&expected).all(close),
                "GDN heads of {gdn_head_dim}, paged {paged}, turn {turn}: {reply:?}, prefilled: {expected:?}"
            );
            history.extend(agent_tokens(METAL_TURN_LEN, turn + 1));
        }
    }
    Ok(())
}

const PREFIX_CACHE_SEQS: usize = 4;
const PREFIX_MAX_LEN: usize = 6;
const CACHED_LOGPROB_TOLERANCE: f32 = 1e-3;
// several paged blocks long, so the snapshot boundary falls inside the prompt
const PREFIX_PROMPT: &str = "a hybrid model keeps a recurrent state beside its attention cache, so a prefix hit has \
    to restore that state at the cached boundary before the rest of the prompt runs; this sentence is long enough \
    to fill several blocks of the paged cache and leave a tail after the last full one.";

// The repeat of a prompt restores the paged recurrent snapshot with the cached blocks and decodes the same.
// A non-paged hybrid prefix only matches where its finished sequence ended, which a repeated prompt never reaches.
async fn a_repeated_prompt_restores_the_recurrent_prefix() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    // the CUDA recurrence kernels take f16/bf16
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let request = || {
        RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, PREFIX_PROMPT))
    };
    let (first, first_cached) = traces::greedy(&model, request(), PREFIX_MAX_LEN).await?;
    let (second, second_cached) = traces::greedy(&model, request(), PREFIX_MAX_LEN).await?;
    anyhow::ensure!(
        first_cached == 0 && second_cached > 0,
        "cached prompt tokens: {first_cached} then {second_cached}"
    );
    anyhow::ensure!(
        traces::close(&first, &second, CACHED_LOGPROB_TOLERANCE),
        "a prefix hit changed decoding: {first:?} vs {second:?}"
    );
    Ok(())
}

// wider than a paged block, as real drafters' windows are (2048), so a turn's reply never spans the replay window
const AGENT_DFLASH_WINDOW: usize = 128;
// token-exact turns, so the reply's blocks match on the next turn: the prompt ends mid-block, its snapshot sits at
// the last full block, and the reply carries the cache one block past it
const AGENT_PROMPT_LEN: usize = 400;
const AGENT_REPLY_LEN: usize = 40;
const AGENT_FOLLOW_UP_LEN: usize = 20;
const AGENT_TOKEN_STRIDE: usize = 7;

fn agent_tokens(len: usize, offset: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((offset + i * AGENT_TOKEN_STRIDE) % (VOCAB - 2)) as u32)
        .collect()
}

async fn agent_model(
    checkpoint: &std::path::Path,
    drafter: &std::path::Path,
) -> anyhow::Result<Model> {
    Ok(TextModelBuilder::new(checkpoint.to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.to_string_lossy(), Some(DFLASH_N_PREDICT))
        .build()
        .await?)
}

// A greedy completion of `prompt` token ids: each generated token with its logprob, and the cached prompt tokens
async fn agent_turn(
    model: &Model,
    prompt: &[u32],
    max_tokens: usize,
) -> anyhow::Result<(traces::Trace, usize)> {
    let request = serde_json::json!({
        "model": "default", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
        "logprobs": 1, "ignore_eos": true,
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .completion_json(request.to_string().as_bytes())
            .await?,
    )?;
    let trace = response["choices"][0]["logprobs"]["content"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("no logprobs in {response}"))?
        .iter()
        .map(|step| {
            let top = &step["top_logprobs"][0];
            (
                top["token_id"].as_u64().unwrap_or_default() as u32,
                top["logprob"].as_f64().unwrap_or_default() as f32,
            )
        })
        .collect();
    let cached = response["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or_default() as usize;
    Ok((trace, cached))
}

// suffixes of unequal length, so two prompts over the shared prefix pack into one prefill step
const SHARED_SUFFIX_LENS: [usize; 4] = [12, 37, 5, 23];
const SHARED_REPLY_LEN: usize = 8;
// BF16 rows batched beside others round otherwise than alone
const BATCHED_LOGPROB_TOLERANCE: f32 = 0.06;

// Prompts sharing a cached prefix (one system prompt, different messages) prefill together, packed, from the restored
// recurrent state, and decode as each does alone.
async fn prompts_sharing_a_cached_prefix_prefill_together() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let shared = agent_tokens(AGENT_PROMPT_LEN, 0);
    agent_turn(&model, &shared, 1).await?;
    let prompts = SHARED_SUFFIX_LENS.map(|len| {
        let mut prompt = shared.clone();
        prompt.extend(agent_tokens(len, len));
        prompt
    });
    let mut alone = Vec::new();
    for prompt in &prompts {
        alone.push(agent_turn(&model, prompt, SHARED_REPLY_LEN).await?.0);
    }
    let together = futures::future::join_all(
        prompts
            .iter()
            .map(|prompt| agent_turn(&model, prompt, SHARED_REPLY_LEN)),
    )
    .await
    .into_iter()
    .collect::<anyhow::Result<Vec<_>>>()?;
    for (together, alone) in together.into_iter().zip(&alone) {
        anyhow::ensure!(together.1 > 0, "the shared prefix missed the cache");
        anyhow::ensure!(
            traces::close(&together.0, alone, BATCHED_LOGPROB_TOLERANCE),
            "a prompt packed beside another decoded {:?}, alone {alone:?}",
            together.0
        );
    }
    Ok(())
}

// the next turn keeps this much of a longer reply: past a block of it, short of the snapshot its warm-up takes
const EDITED_REPLY_LEN: usize = 100;
const EDITED_REPLY_KEPT: usize = 60;

// An agent's next turn that cuts the reply short matches the reply's blocks past the previous prompt's snapshot, not
// the reply warm-up's own; with a DFlash drafter that snapshot still restores, drafter checkpoint included, and decodes
// as a cold run does.
async fn a_dflash_agent_turn_resumes_at_the_previous_prompt_snapshot() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dflash(AGENT_DFLASH_WINDOW)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = agent_model(checkpoint.path(), drafter.path()).await?;
    let first = agent_tokens(AGENT_PROMPT_LEN, 0);
    let (reply, _) = agent_turn(&model, &first, EDITED_REPLY_LEN).await?;
    let mut next = first;
    next.extend(reply[..EDITED_REPLY_KEPT].iter().map(|&(token, _)| token));
    next.extend(agent_tokens(AGENT_FOLLOW_UP_LEN, 1));
    let (warm, cached) = agent_turn(&model, &next, PREFIX_MAX_LEN).await?;
    drop(model);
    let gpu = RestartPlacement::Gpu;
    let cold = cold_turn(checkpoint.path(), Some(drafter.path()), gpu, &next).await?;
    anyhow::ensure!(
        cached == PROMPT_SNAPSHOT_TOKENS,
        "the next turn resumed at {cached}, not the prompt's snapshot ({PROMPT_SNAPSHOT_TOKENS})"
    );
    anyhow::ensure!(
        traces::close(&warm, &cold, CACHED_LOGPROB_TOLERANCE),
        "a prefix hit changed decoding: {warm:?} vs {cold:?}"
    );
    Ok(())
}

// under a block, so no reply warm-up runs and only the reply's own decode snapshots carry the next turn
const SHORT_PROMPT_LEN: usize = 20;
// this checkpoint's last verify step of the reply ends at 64 computed tokens, after an earlier one landed on 32
const BOUNDARY_REPLY_LEN: usize = 45;
const BOUNDARY_REPLY_SNAPSHOT_TOKENS: usize = 64;

// A reply whose final verify step lands on a block boundary snapshots there with its drafter checkpoint, though the
// sequence never drafts again, and the next turn resumes at it and decodes as a cold run does.
async fn a_dflash_reply_ending_on_a_block_boundary_snapshots_there() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dflash(AGENT_DFLASH_WINDOW)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = agent_model(checkpoint.path(), drafter.path()).await?;
    let first = agent_tokens(SHORT_PROMPT_LEN, 0);
    let (reply, _) = agent_turn(&model, &first, BOUNDARY_REPLY_LEN).await?;
    let mut next = first;
    next.extend(reply.iter().map(|&(token, _)| token));
    next.extend(agent_tokens(AGENT_FOLLOW_UP_LEN, 1));
    let (warm, cached) = agent_turn(&model, &next, PREFIX_MAX_LEN).await?;
    drop(model);
    let cold_model = agent_model(checkpoint.path(), drafter.path()).await?;
    let (cold, _) = agent_turn(&cold_model, &next, PREFIX_MAX_LEN).await?;
    anyhow::ensure!(
        cached == BOUNDARY_REPLY_SNAPSHOT_TOKENS,
        "the next turn resumed at {cached}, not the reply's final boundary ({BOUNDARY_REPLY_SNAPSHOT_TOKENS})"
    );
    anyhow::ensure!(
        traces::close(&warm, &cold, DECODED_KV_LOGPROB_TOLERANCE),
        "resuming at the reply's final boundary changed decoding: {warm:?} vs {cold:?}"
    );
    Ok(())
}

// the writer thread stores a prefix well within this
const STORE_POLL: std::time::Duration = std::time::Duration::from_millis(50);
const STORE_POLLS: usize = 200;

#[derive(Clone, Copy)]
enum RestartPlacement {
    Gpu,
    Cpu,
    GpuCpuSplit,
}

async fn stored_model_on(
    checkpoint: &std::path::Path,
    drafter: Option<&std::path::Path>,
    store: Option<&std::path::Path>,
    placement: RestartPlacement,
) -> anyhow::Result<Model> {
    let mut builder = placed_builder(checkpoint, drafter, placement)?;
    if let Some(store) = store {
        builder = builder.with_prefix_cache_dir(store.to_string_lossy(), None);
    }
    Ok(builder.build().await?)
}

// `prompt` decoded by a fresh engine that prefills it in the chunks a run resumed at the prompt snapshot does: cuBLAS
// picks a kernel by row count, and on Blackwell even this model's BF16 rows round otherwise in another chunk
async fn cold_turn(
    checkpoint: &std::path::Path,
    drafter: Option<&std::path::Path>,
    placement: RestartPlacement,
    prompt: &[u32],
) -> anyhow::Result<traces::Trace> {
    let model = placed_builder(checkpoint, drafter, placement)?
        .with_prefix_cache_ram(TINY_RAM_STORE_GIB)
        .with_prefix_cache_checkpoint_tokens(PROMPT_SNAPSHOT_TOKENS)
        .build()
        .await?;
    let (cold, cached) = agent_turn(&model, prompt, PREFIX_MAX_LEN).await?;
    anyhow::ensure!(cached == 0, "a cold run reused {cached} tokens");
    Ok(cold)
}

fn placed_builder(
    checkpoint: &std::path::Path,
    drafter: Option<&std::path::Path>,
    placement: RestartPlacement,
) -> anyhow::Result<TextModelBuilder> {
    let mut builder = TextModelBuilder::new(checkpoint.to_string_lossy())
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
    builder = match placement {
        RestartPlacement::Gpu => builder.with_dtype(ModelDType::BF16),
        RestartPlacement::Cpu => builder.with_dtype(ModelDType::F32).with_force_cpu(),
        RestartPlacement::GpuCpuSplit => builder
            .with_dtype(ModelDType::F32)
            .with_device("cuda:0")
            .with_device_layers(vec![format!("0:{}", NUM_LAYERS / 2)]),
    };
    if let Some(drafter) = drafter {
        builder = builder.with_mtp_model(drafter.to_string_lossy(), Some(DFLASH_N_PREDICT));
    }
    Ok(builder)
}

async fn stored_model(
    checkpoint: &std::path::Path,
    drafter: Option<&std::path::Path>,
    store: Option<&std::path::Path>,
) -> anyhow::Result<Model> {
    stored_model_on(checkpoint, drafter, store, RestartPlacement::Gpu).await
}

fn stored_entries(store: &std::path::Path) -> usize {
    walkdir_count(store, "key.bin")
}

fn walkdir_count(dir: &std::path::Path, name: &str) -> usize {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| {
            let path = entry.path();
            if path.is_dir() {
                walkdir_count(&path, name)
            } else {
                usize::from(path.file_name().is_some_and(|n| n == name))
            }
        })
        .sum()
}

// A prefix written to the disk store restores in a fresh engine (a restart), and the next turn decodes as a cold run
async fn check_restart_restores_on(
    drafter: Option<&std::path::Path>,
    placement: RestartPlacement,
) -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let store = tempfile::tempdir()?;
    let first = agent_tokens(AGENT_PROMPT_LEN, 0);
    let mut next = first.clone();
    next.extend(agent_tokens(AGENT_FOLLOW_UP_LEN, 1));
    {
        let model =
            stored_model_on(checkpoint.path(), drafter, Some(store.path()), placement).await?;
        agent_turn(&model, &first, PREFIX_MAX_LEN).await?;
        for _ in 0..STORE_POLLS {
            if stored_entries(store.path()) > 0 {
                break;
            }
            tokio::time::sleep(STORE_POLL).await;
        }
    }
    anyhow::ensure!(
        stored_entries(store.path()) > 0,
        "no prefix reached the disk store"
    );
    let restarted =
        stored_model_on(checkpoint.path(), drafter, Some(store.path()), placement).await?;
    let (warm, cached) = agent_turn(&restarted, &next, PREFIX_MAX_LEN).await?;
    drop(restarted);
    let cold = cold_turn(checkpoint.path(), drafter, placement, &next).await?;
    anyhow::ensure!(
        cached == PROMPT_SNAPSHOT_TOKENS,
        "the restarted engine resumed at {cached}, not the prompt's snapshot ({PROMPT_SNAPSHOT_TOKENS})"
    );
    anyhow::ensure!(
        traces::close(&warm, &cold, CACHED_LOGPROB_TOLERANCE),
        "a restored prefix changed decoding: {warm:?} vs {cold:?}"
    );
    Ok(())
}

async fn check_restart_restores(drafter: Option<&std::path::Path>) -> anyhow::Result<()> {
    check_restart_restores_on(drafter, RestartPlacement::Gpu).await
}

async fn a_stored_prefix_restores_after_a_restart() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    check_restart_restores(None).await
}

async fn a_stored_prefix_restores_on_cpu_after_a_restart() -> anyhow::Result<()> {
    check_restart_restores_on(None, RestartPlacement::Cpu).await
}

async fn a_stored_prefix_restores_on_a_gpu_cpu_split_after_a_restart() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    check_restart_restores_on(None, RestartPlacement::GpuCpuSplit).await
}

async fn a_stored_prefix_restores_with_its_dflash_checkpoint_after_a_restart() -> anyhow::Result<()>
{
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dflash(AGENT_DFLASH_WINDOW)?;
    check_restart_restores(Some(drafter.path())).await
}

// A full-attention drafter's context sits in the target's blocks, so the disk store keeps it and a restart restores it
async fn a_stored_prefix_restores_with_a_full_attention_drafter_after_a_restart()
-> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dspark(None)?;
    check_restart_restores(Some(drafter.path())).await
}

// a ChatML-style template over the fixture tokenizer's special `<|begin_of_sentence|>`, so each turn opens with one token
const TURN_TEMPLATE: &str = "{%- for message in messages -%}<|begin_of_sentence|>{{ message['role'] }}: \
{{ message['content'] }}\n{%- endfor -%}{%- if add_generation_prompt -%}<|begin_of_sentence|>assistant: {%- endif -%}";
const SHARED_HISTORY_CHARS: usize = 300;
const FINAL_MESSAGE_CHARS: usize = 120;

async fn chat_cached_tokens(model: &Model, history: &str, last: &str) -> anyhow::Result<usize> {
    let request = serde_json::json!({
        "model": "default", "max_tokens": 2, "temperature": 0.0,
        "messages": [
            {"role": "user", "content": history},
            {"role": "assistant", "content": "noted"},
            {"role": "user", "content": last},
        ],
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .chat_json(request.to_string().as_bytes(), Default::default())
            .await?,
    )?;
    Ok(response["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or_default() as usize)
}

// A request that replaces only the final message resumes where that message starts, not at its first token: the
// previous prompt's recurrent state is also kept there, short of the last full block the final message runs into
async fn a_new_final_message_resumes_at_the_previous_one() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    std::fs::write(checkpoint.path().join("chat_template.jinja"), TURN_TEMPLATE)?;
    let model = stored_model(checkpoint.path(), None, None).await?;
    let history = "abc ".repeat(SHARED_HISTORY_CHARS / 4);
    chat_cached_tokens(&model, &history, &"first ".repeat(FINAL_MESSAGE_CHARS / 6)).await?;
    let cached =
        chat_cached_tokens(&model, &history, &"other ".repeat(FINAL_MESSAGE_CHARS / 6)).await?;
    anyhow::ensure!(
        cached >= SHARED_HISTORY_CHARS / 2,
        "the changed final message reused only {cached} tokens"
    );
    Ok(())
}

// a template opening each role with its own token (system `<s>`, user `</s>`, the reply `<|begin_of_sentence|>`), every
// turn closed by `<|end_of_sentence|>`: the generation prompt's token opens no earlier turn
const ROLE_TOKEN_TEMPLATE: &str = "{%- for message in messages -%}{%- if message['role'] == 'system' -%}<s>\
{%- else -%}</s>{%- endif -%}{{ message['content'] }}<|end_of_sentence|>{%- endfor -%}\
{%- if add_generation_prompt -%}<|begin_of_sentence|>{%- endif -%}";

// The same with a token per role, a system prompt shared and a different user message: the user turn's start is found
// from where the system turn ends
async fn a_new_user_message_after_role_tokens_resumes_after_the_system_prompt() -> anyhow::Result<()>
{
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    std::fs::write(
        checkpoint.path().join("chat_template.jinja"),
        ROLE_TOKEN_TEMPLATE,
    )?;
    let model = stored_model(checkpoint.path(), None, None).await?;
    let system = "abc ".repeat(SHARED_HISTORY_CHARS / 4);
    let cached_tokens = |last: String| {
        let request = serde_json::json!({
            "model": "default", "max_tokens": 2, "temperature": 0.0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": last}],
        });
        let model = &model;
        async move {
            let response: serde_json::Value = serde_json::from_str(
                &model
                    .chat_json(request.to_string().as_bytes(), Default::default())
                    .await?,
            )?;
            anyhow::Ok(
                response["usage"]["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or_default() as usize,
            )
        }
    };
    cached_tokens("first ".repeat(FINAL_MESSAGE_CHARS / 6)).await?;
    let cached = cached_tokens("other ".repeat(FINAL_MESSAGE_CHARS / 6)).await?;
    anyhow::ensure!(
        cached >= SHARED_HISTORY_CHARS / 2,
        "the changed user message reused only {cached} tokens"
    );
    Ok(())
}

// sequences served at once: past the recurrent pool's initial 9 slots, where its spare slots run out
const FULL_POOL_SEQS: usize = 9;
// a reply long enough that every slot stays taken while the request past them waits
const FULL_POOL_REPLY_LEN: usize = 48;

// The same with a host prefix store and one request more than the sequence slots, all sent together: while every slot
// runs a request the pool still has its prefix snapshot slots, so the shared system prompt's state is kept and the
// request that waited resumes there
async fn a_full_recurrent_pool_still_keeps_the_system_prompt() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    std::fs::write(
        checkpoint.path().join("chat_template.jinja"),
        ROLE_TOKEN_TEMPLATE,
    )?;
    let store = tempfile::tempdir()?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .with_prefix_cache_dir(store.path().to_string_lossy(), None)
        .with_max_num_seqs(FULL_POOL_SEQS)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let system = "abc ".repeat(SHARED_HISTORY_CHARS / 4);
    let cached_tokens = |last: String| {
        let request = serde_json::json!({
            "model": "default", "max_tokens": FULL_POOL_REPLY_LEN, "temperature": 0.0, "ignore_eos": true,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": last}],
        });
        let model = &model;
        async move {
            let response: serde_json::Value = serde_json::from_str(
                &model
                    .chat_json(request.to_string().as_bytes(), Default::default())
                    .await?,
            )?;
            anyhow::Ok(
                response["usage"]["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or_default() as usize,
            )
        }
    };
    let cached = futures::future::join_all(
        (0..=FULL_POOL_SEQS)
            .map(|i| cached_tokens(format!("user {i} ").repeat(FINAL_MESSAGE_CHARS / 7))),
    )
    .await
    .into_iter()
    .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(
        cached
            .iter()
            .any(|&tokens| tokens >= SHARED_HISTORY_CHARS / 2),
        "with every slot running a request, the one that waited reused only {cached:?} tokens"
    );
    Ok(())
}

// distinct prompts sent before the first is extended: more than a disk-backed drafter keeps on the GPU
const EVICTING_PROMPTS: usize = 4;
// prompts past the GPU's prefixes that a model without a configured store must drop
const EXTRA_EVICTING_PROMPTS: usize = 2;

// a host store's size in GiB for the tiny model: far more than its prefixes take
const TINY_RAM_STORE_GIB: u64 = 1;

// Where a dropped prefix is kept: a directory, memory the request sizes, or the memory tier a model gets by default
#[derive(PartialEq)]
enum HostStore {
    Disk,
    Memory,
    Default,
}

// With a host store the drafter keeps few prefixes on the GPU; one it dropped restores from the store, drafter
// checkpoint included, and its next turn decodes as a cold run does
async fn check_dropped_prefix_restores(host: HostStore) -> anyhow::Result<()> {
    let drafter = tiny_dflash(AGENT_DFLASH_WINDOW)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let store = tempfile::tempdir()?;
    let in_memory = host != HostStore::Disk;
    let model = if in_memory {
        let builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
            .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
            .with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_N_PREDICT));
        match host {
            HostStore::Memory => builder.with_prefix_cache_ram(TINY_RAM_STORE_GIB),
            _ => builder,
        }
        .build()
        .await?
    } else {
        stored_model(checkpoint.path(), Some(drafter.path()), Some(store.path())).await?
    };
    // without a configured store the GPU keeps `PREFIX_CACHE_SEQS` drafter prefixes, so more prompts drop the first
    let evicting = if host == HostStore::Default {
        PREFIX_CACHE_SEQS + EXTRA_EVICTING_PROMPTS
    } else {
        EVICTING_PROMPTS
    };
    let prompts = (0..evicting)
        .map(|i| agent_tokens(AGENT_PROMPT_LEN, 1 + i))
        .collect::<Vec<_>>();
    for prompt in &prompts {
        agent_turn(&model, prompt, PREFIX_MAX_LEN).await?;
    }
    if !in_memory {
        for _ in 0..STORE_POLLS {
            if stored_entries(store.path()) >= EVICTING_PROMPTS {
                break;
            }
            tokio::time::sleep(STORE_POLL).await;
        }
        anyhow::ensure!(
            stored_entries(store.path()) >= EVICTING_PROMPTS,
            "the prompts did not all reach the disk store"
        );
    }
    let mut next = prompts[0].clone();
    next.extend(agent_tokens(AGENT_FOLLOW_UP_LEN, 0));
    let (warm, cached) = agent_turn(&model, &next, PREFIX_MAX_LEN).await?;
    drop(model);
    let gpu = RestartPlacement::Gpu;
    let cold = cold_turn(checkpoint.path(), Some(drafter.path()), gpu, &next).await?;
    anyhow::ensure!(
        cached == PROMPT_SNAPSHOT_TOKENS,
        "the dropped prefix resumed at {cached}, not the prompt's snapshot ({PROMPT_SNAPSHOT_TOKENS})"
    );
    anyhow::ensure!(
        traces::close(&warm, &cold, CACHED_LOGPROB_TOLERANCE),
        "a restored prefix changed decoding: {warm:?} vs {cold:?}"
    );
    Ok(())
}

// distinct prompts after the first: their snapshots take the recurrent pool's spare slots, the first's among them
const RECLAIMING_PROMPTS: usize = 6;
// prefixes kept past the pool's spare slots, so the first's entry outlives its snapshot
const RECLAIMING_PREFIX_SEQS: usize = 16;

// A prefix whose GPU snapshot the recurrent pool took back restores from the disk store: the GPU entry it leaves holds
// nothing, so it must not count as the longer prefix
async fn a_prefix_the_recurrent_pool_reclaimed_restores_from_the_disk_store() -> anyhow::Result<()>
{
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let store = tempfile::tempdir()?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_prefix_cache_n(Some(RECLAIMING_PREFIX_SEQS))
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_prefix_cache_dir(store.path().to_string_lossy(), None)
        .build()
        .await?;
    let prompts = (0..=RECLAIMING_PROMPTS)
        .map(|i| agent_tokens(AGENT_PROMPT_LEN, 1 + i))
        .collect::<Vec<_>>();
    agent_turn(&model, &prompts[0], PREFIX_MAX_LEN).await?;
    for _ in 0..STORE_POLLS {
        if stored_entries(store.path()) > 0 {
            break;
        }
        tokio::time::sleep(STORE_POLL).await;
    }
    anyhow::ensure!(
        stored_entries(store.path()) > 0,
        "the first prompt did not reach the disk store"
    );
    for prompt in &prompts[1..] {
        agent_turn(&model, prompt, PREFIX_MAX_LEN).await?;
    }
    let mut next = prompts[0].clone();
    next.extend(agent_tokens(AGENT_FOLLOW_UP_LEN, 0));
    let (warm, cached) = agent_turn(&model, &next, PREFIX_MAX_LEN).await?;
    drop(model);
    let cold = cold_turn(checkpoint.path(), None, RestartPlacement::Gpu, &next).await?;
    anyhow::ensure!(
        cached == PROMPT_SNAPSHOT_TOKENS,
        "the reclaimed prefix resumed at {cached}, not the prompt's snapshot ({PROMPT_SNAPSHOT_TOKENS})"
    );
    anyhow::ensure!(
        traces::close(&warm, &cold, CACHED_LOGPROB_TOLERANCE),
        "a restored prefix changed decoding: {warm:?} vs {cold:?}"
    );
    Ok(())
}

async fn a_prefix_the_drafter_dropped_restores_from_the_disk_store() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    check_dropped_prefix_restores(HostStore::Disk).await
}

async fn a_prefix_the_drafter_dropped_restores_from_the_memory_store() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    check_dropped_prefix_restores(HostStore::Memory).await
}

// a model given no prefix store keeps its dropped prefixes in its default memory tier
async fn a_prefix_the_drafter_dropped_restores_without_a_configured_store() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    check_dropped_prefix_restores(HostStore::Default).await
}

// the prompt's snapshot sits at its last full block before the end, the reply's one block further
const PROMPT_SNAPSHOT_TOKENS: usize = 384;
const REPLY_SNAPSHOT_TOKENS: usize = 416;
// The reply's first block is reused as the original request decoded it, where a cold run prefills it: the same tokens,
// logprobs a few hundredths apart (a decoded block reused by plain prefix caching drifts the same way)
const DECODED_KV_LOGPROB_TOLERANCE: f32 = 0.1;
const WARMUP_POLL: std::time::Duration = std::time::Duration::from_millis(20);
const WARMUP_POLLS: usize = 250;

// After a reply, the engine prefills it on top of the prompt's snapshot, so the next turn resumes past the reply
async fn check_reply_prefill(drafter: Option<&std::path::Path>) -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let model = stored_model(checkpoint.path(), drafter, None).await?;
    let first = agent_tokens(AGENT_PROMPT_LEN, 0);
    let (reply, _) = agent_turn(&model, &first, AGENT_REPLY_LEN).await?;
    let hits = || -> anyhow::Result<usize> {
        Ok(model
            .cache_stats()?
            .data
            .iter()
            .map(|m| m.prefix_cache_hits)
            .sum())
    };
    for _ in 0..WARMUP_POLLS {
        if hits()? > 0 {
            break;
        }
        tokio::time::sleep(WARMUP_POLL).await;
    }
    // the warm-up hit the prompt's snapshot; give its one decode step time to finish
    tokio::time::sleep(WARMUP_POLL * 10).await;
    let mut next = first;
    next.extend(reply.iter().map(|&(token, _)| token));
    next.extend(agent_tokens(AGENT_FOLLOW_UP_LEN, 1));
    let (warm, cached) = agent_turn(&model, &next, PREFIX_MAX_LEN).await?;
    drop(model);
    let cold_model = stored_model(checkpoint.path(), drafter, None).await?;
    let (cold, _) = agent_turn(&cold_model, &next, PREFIX_MAX_LEN).await?;
    anyhow::ensure!(
        cached == REPLY_SNAPSHOT_TOKENS,
        "the next turn resumed at {cached}, not past the reply ({REPLY_SNAPSHOT_TOKENS}; the prompt's snapshot is at \
         {PROMPT_SNAPSHOT_TOKENS})"
    );
    anyhow::ensure!(
        traces::close(&warm, &cold, DECODED_KV_LOGPROB_TOLERANCE),
        "resuming past the reply changed decoding: {warm:?} vs {cold:?}"
    );
    Ok(())
}

async fn a_finished_reply_is_prefilled_for_the_next_turn() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    check_reply_prefill(None).await
}

async fn a_finished_reply_is_prefilled_with_a_dflash_drafter() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dflash(AGENT_DFLASH_WINDOW)?;
    check_reply_prefill(Some(drafter.path())).await
}

// two blocks apart, so the prompt below diverges between checkpoints, past the last one before its own
const PROGRESSIVE_CHECKPOINT_TOKENS: usize = 64;
const PROGRESSIVE_DIVERGENCE: usize = 300;
const PROGRESSIVE_RAM_GIB: u64 = 1;

async fn progressive_model(
    checkpoint: &std::path::Path,
    drafter: &std::path::Path,
    checkpoint_tokens: usize,
) -> anyhow::Result<Model> {
    Ok(TextModelBuilder::new(checkpoint.to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.to_string_lossy(), Some(DFLASH_N_PREDICT))
        .with_prefix_cache_ram(PROGRESSIVE_RAM_GIB)
        .with_prefix_cache_checkpoint_tokens(checkpoint_tokens)
        .build()
        .await?)
}

// A prompt that diverges from a cached one well before its end resumes at the last progressive checkpoint before the
// divergence, and decodes as a cold run does; with none it starts over
async fn a_prompt_diverging_early_resumes_at_a_progressive_checkpoint() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let drafter = tiny_dflash(AGENT_DFLASH_WINDOW)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let first = agent_tokens(AGENT_PROMPT_LEN, 0);
    let mut diverged = first[..PROGRESSIVE_DIVERGENCE].to_vec();
    diverged.extend(agent_tokens(AGENT_PROMPT_LEN - PROGRESSIVE_DIVERGENCE, 3));
    let resumed = |checkpoint_tokens| {
        let (checkpoint, drafter, first, diverged) =
            (checkpoint.path(), drafter.path(), &first, &diverged);
        async move {
            let model = progressive_model(checkpoint, drafter, checkpoint_tokens).await?;
            agent_turn(&model, first, PREFIX_MAX_LEN).await?;
            agent_turn(&model, diverged, PREFIX_MAX_LEN).await
        }
    };
    let (_, without) = resumed(0).await?;
    let (warm, cached) = resumed(PROGRESSIVE_CHECKPOINT_TOKENS).await?;
    // a cold run split at the same checkpoints: BF16 prefill drifts about 0.02 in logprob between chunkings
    let cold_model = progressive_model(
        checkpoint.path(),
        drafter.path(),
        PROGRESSIVE_CHECKPOINT_TOKENS,
    )
    .await?;
    let (cold, _) = agent_turn(&cold_model, &diverged, PREFIX_MAX_LEN).await?;
    anyhow::ensure!(
        without == 0,
        "a prompt with no checkpoint before its divergence reused {without} tokens"
    );
    anyhow::ensure!(
        cached > PROGRESSIVE_DIVERGENCE - 2 * PROGRESSIVE_CHECKPOINT_TOKENS
            && cached <= PROGRESSIVE_DIVERGENCE,
        "the diverged prompt reused {cached} tokens"
    );
    anyhow::ensure!(
        traces::close(&warm, &cold, CACHED_LOGPROB_TOLERANCE),
        "a progressive checkpoint changed decoding: {warm:?} vs {cold:?}"
    );
    Ok(())
}

// the tiny drafter's 64-wide rows take a 32-element block type
const CACHED_DRAFTER_ISQ: &str = "q8_0";
const DRAFTER_CACHE_DIR: &str = "inference-rs/drafters";

async fn quantized_drafter_model(
    checkpoint: &std::path::Path,
    drafter: &std::path::Path,
) -> anyhow::Result<Model> {
    Ok(TextModelBuilder::new(checkpoint.to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.to_string_lossy(), Some(DFLASH_N_PREDICT))
        .with_mtp_draft_isq(CACHED_DRAFTER_ISQ)
        .build()
        .await?)
}

// A quantized drafter's weights are kept in the user's cache on its first load and read back on the next, which
// decodes exactly as the first did
#[tokio::test]
async fn a_quantized_drafter_is_read_back_from_the_cache() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let cache = tempfile::tempdir()?;
    // nextest runs each test in its own process, so no other thread reads the environment
    unsafe { std::env::set_var("XDG_CACHE_HOME", cache.path()) };
    let drafter = tiny_dflash(AGENT_DFLASH_WINDOW)?;
    let checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, false)?;
    let prompt = agent_tokens(AGENT_PROMPT_LEN, 0);
    let first = quantized_drafter_model(checkpoint.path(), drafter.path()).await?;
    let (cold, _) = agent_turn(&first, &prompt, PREFIX_MAX_LEN).await?;
    drop(first);
    let kept = cache.path().join(DRAFTER_CACHE_DIR);
    for _ in 0..STORE_POLLS {
        if walkdir_count_ext(&kept, "uqff") > 0 {
            break;
        }
        tokio::time::sleep(STORE_POLL).await;
    }
    anyhow::ensure!(
        walkdir_count_ext(&kept, "uqff") == 1,
        "no quantized drafter was kept"
    );
    let written = kept_modified(&kept)?;
    let second = quantized_drafter_model(checkpoint.path(), drafter.path()).await?;
    let (warm, _) = agent_turn(&second, &prompt, PREFIX_MAX_LEN).await?;
    drop(second);
    // a load that missed would quantize again and replace the file in the background
    tokio::time::sleep(STORE_POLL * 4).await;
    anyhow::ensure!(
        walkdir_count_ext(&kept, "uqff") == 1 && kept_modified(&kept)? == written,
        "the second load quantized the drafter again"
    );
    anyhow::ensure!(
        warm == cold,
        "the cached drafter changed decoding: {warm:?} vs {cold:?}"
    );
    Ok(())
}

fn kept_modified(dir: &std::path::Path) -> anyhow::Result<std::time::SystemTime> {
    let entry = std::fs::read_dir(dir)?
        .flatten()
        .find(|entry| entry.path().extension().is_some_and(|ext| ext == "uqff"))
        .ok_or_else(|| anyhow::anyhow!("no kept drafter in {}", dir.display()))?;
    Ok(entry.metadata()?.modified()?)
}

fn walkdir_count_ext(dir: &std::path::Path, extension: &str) -> usize {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == extension))
        .count()
}

const UQFF_PROMPT: &str = "a short prompt for the round trip";
const UQFF_MAX_LEN: usize = 8;
const UQFF_LOGPROB_TOLERANCE: f32 = 1e-5;

// The UQFF an ISQ load writes holds the layers it runs: GDN's in_proj_b/in_proj_a included, which a merge of their
// unquantized weights once kept running at full precision beside the quantized copies the file got.
async fn an_isq_load_and_a_reload_of_its_uqff_decode_alike() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_5_text(HEAD_DIM, false)?;
    let uqff = tempfile::tempdir()?;
    let request = || {
        RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, UQFF_PROMPT))
    };
    let quantized = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_isq(IsqType::Q8_0)
        .write_uqff(uqff.path().join("model.uqff"))
        .build()
        .await?;
    let (expected, _) = traces::greedy(&quantized, request(), UQFF_MAX_LEN).await?;
    drop(quantized);
    let written = traces::uqff_files(uqff.path())?;
    anyhow::ensure!(!written.is_empty(), "no UQFF written");
    let reloaded = inference::UqffTextModelBuilder::new(
        checkpoint.path().to_string_lossy(),
        vec![written[0].clone()],
    )
    .into_inner()
    .with_dtype(ModelDType::F32)
    .with_force_cpu()
    .build()
    .await?;
    let (actual, _) = traces::greedy(&reloaded, request(), UQFF_MAX_LEN).await?;
    anyhow::ensure!(
        traces::close(&expected, &actual, UQFF_LOGPROB_TOLERANCE),
        "the UQFF reload decodes differently: {expected:?} vs {actual:?}"
    );
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        a_uqff_keeps_the_checkpoint_context_when_written_under_max_model_len: 0,
        a_bidirectional_prompt_reaches_back_from_later_tokens: 0,
        a_paged_gpu_bidirectional_prompt_reaches_back_from_later_tokens: 348,
        a_paged_cache_smaller_than_the_model_caps_its_listed_length: 348,
        a_decision_head_replaces_the_vocabulary_logits: 0,
        a_joint_head_returns_the_hidden_states: 0,
        hybrid_autotuned_dflash_drafts_and_keeps_greedy_output: 620,
        hybrid_dspark_with_full_attention_keeps_greedy_output: 486,
        a_full_attention_drafter_runs_beside_a_quantized_cache: 486,
        a_repeated_prompt_restores_the_recurrent_prefix: 354,
        prompts_sharing_a_cached_prefix_prefill_together: 354,
        a_dflash_agent_turn_resumes_at_the_previous_prompt_snapshot: 454,
        a_dflash_reply_ending_on_a_block_boundary_snapshots_there: 420,
        a_stored_prefix_restores_after_a_restart: 388,
        a_stored_prefix_restores_on_cpu_after_a_restart: 0,
        a_stored_prefix_restores_on_a_gpu_cpu_split_after_a_restart: 388,
        a_stored_prefix_restores_with_its_dflash_checkpoint_after_a_restart: 422,
        a_stored_prefix_restores_with_a_full_attention_drafter_after_a_restart: 422,
        a_new_final_message_resumes_at_the_previous_one: 354,
        a_grammar_forced_reply_lands_every_draft: 454,
        a_grammar_after_reasoning_lands_its_forced_drafts: 454,
        a_new_user_message_after_role_tokens_resumes_after_the_system_prompt: 354,
        a_full_recurrent_pool_still_keeps_the_system_prompt: 388,
        a_prefix_the_drafter_dropped_restores_from_the_disk_store: 454,
        a_prefix_the_recurrent_pool_reclaimed_restores_from_the_disk_store: 388,
        a_prefix_the_drafter_dropped_restores_from_the_memory_store: 454,
        a_prefix_the_drafter_dropped_restores_without_a_configured_store: 454,
        a_finished_reply_is_prefilled_for_the_next_turn: 388,
        a_finished_reply_is_prefilled_with_a_dflash_drafter: 454,
        a_prompt_diverging_early_resumes_at_a_progressive_checkpoint: 422,
        an_isq_load_and_a_reload_of_its_uqff_decode_alike: 0,
    ]
);

async fn f32_model(checkpoint: &Path, drafter: Option<&Path>, mtp: bool) -> anyhow::Result<Model> {
    let builder = TextModelBuilder::new(checkpoint.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
    let builder = match (drafter, mtp) {
        (Some(drafter), _) => {
            builder.with_mtp_model(drafter.to_string_lossy(), Some(DFLASH_N_PREDICT))
        }
        (None, true) => builder.with_builtin_mtp(Some(MTP_N_PREDICT)),
        (None, false) => builder,
    };
    Ok(builder.build().await?)
}

// The speculative GDN kernels are 16-bit, so F32 (and residual) activations verify by replaying rejected prefixes, at
// both GDN head widths whose 16-bit verify differs (64: checkpoints, 128: transition log), and decode as plain F32.
#[tokio::test]
async fn f32_drafters_verify_by_replaying_gdn_prefixes() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let mtp_checkpoint = tiny_qwen3_5_text(GRAPH_HEAD_DIM, true)?;
    let wide = tiny_qwen3_5_text_with(
        GRAPH_HEAD_DIM,
        false,
        serde_json::json!({
            "linear_key_head_dim": TREE_GDN_HEAD_DIM,
            "linear_value_head_dim": TREE_GDN_HEAD_DIM,
        }),
    )?;
    let drafter = tiny_dflash(DFLASH_WINDOW)?;
    for (checkpoint, drafter, mtp) in [
        (mtp_checkpoint.path(), None, true),
        (wide.path(), Some(drafter.path()), false),
    ] {
        let plain =
            decode_graphs::solo_traces(&f32_model(checkpoint, None, false).await?, GRAPH_MAX_LEN)
                .await?;
        let model = f32_model(checkpoint, drafter, mtp).await?;
        let drafted = decode_graphs::solo_traces(&model, GRAPH_MAX_LEN).await?;
        let stats = model.speculative_stats()?;
        let drafts: usize = stats.data.iter().map(|m| m.drafts).sum();
        anyhow::ensure!(drafts > 0, "no drafts: {stats:?}");
        decode_graphs::assert_rounds_up_to_ties(&[drafted], &[plain]);
    }
    Ok(())
}
