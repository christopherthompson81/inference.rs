//! Tiny random-weight Mistral 4 (`Mistral4ForCausalLM`): verifies MLA attention with YaRN and
//! `llama_4_scaling_beta` query temperature scaling, plus stacked 3D MoE experts (`gate_up_proj` / `down_proj`).

use inference::{Model, ModelDType, RequestBuilder, TextMessageRole, TextModelBuilder};
use inference_models_deepseek::{
    deepseek_family::{MlaAttention, new_family_model},
    mistral4::Mistral4Config,
};
use inference_nn::paged_attention::AttentionImplementation;

#[path = "../support/recording.rs"]
mod recording;

const LLAMA_TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
const TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);
const LAYERS: usize = 2;
const VOCAB: usize = 266;
const HIDDEN: usize = 32;
const EXPERTS: usize = 4;
const MOE_INTERMEDIATE: usize = 64;
const MAX_LEN: usize = 4;

pub(crate) fn tiny_mistral4(scaling_beta: Option<f32>) -> anyhow::Result<tempfile::TempDir> {
    let config = serde_json::json!({
        "architectures": ["Mistral4ForCausalLM"],
        "model_type": "mistral4",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 64,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 2,
        "n_shared_experts": 1,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "routed_scaling_factor": 1.0,
        "first_k_dense_replace": 0,
        "moe_layer_freq": 1,
        "norm_topk_prob": true,
        "hidden_act": "silu",
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 16,
        "attention_bias": false,
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 1_000_000.0,
            "factor": 128.0,
            "original_max_position_embeddings": 4,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": scaling_beta
        }
    });
    let cfg: Mistral4Config = serde_json::from_value(config.clone())?;
    let staging = tempfile::tempdir()?;
    let mut files = recording::fixture_files(LLAMA_TINY)?;
    files.retain(|path| path.file_name().is_some_and(|n| n != "config.json"));
    let config_path = staging.path().join("config.json");
    std::fs::write(&config_path, config.to_string())?;
    files.push(config_path);
    files.push(std::path::PathBuf::from(TOKENIZER));

    let shapes = (0..LAYERS)
        .flat_map(|layer| {
            let p = format!("model.layers.{layer}.mlp.experts");
            [
                (
                    format!("{p}.gate_up_proj"),
                    vec![EXPERTS, 2 * MOE_INTERMEDIATE, HIDDEN],
                ),
                (
                    format!("{p}.down_proj"),
                    vec![EXPERTS, HIDDEN, MOE_INTERMEDIATE],
                ),
            ]
        })
        .collect();
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    recording::record_checkpoint_seeded_with_shapes(&files, LAYERS, &[], shapes, |vb, metadata| {
        new_family_model::<MlaAttention>(
            &cfg.family(),
            vb,
            true,
            metadata,
            AttentionImplementation::Eager,
        )
        .map(|_| ())
    })
}

async fn build(dir: &std::path::Path) -> anyhow::Result<Model> {
    Ok(TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?)
}

async fn step0_logprobs(model: &Model) -> anyhow::Result<Vec<(u32, f32)>> {
    let resp = model
        .send_chat_request(
            RequestBuilder::new()
                .add_message(TextMessageRole::User, "hello world from mistral four")
                .set_sampler_max_len(MAX_LEN)
                .set_sampler_topk(1)
                .return_logprobs(true)
                .set_sampler_topn_logprobs(5),
        )
        .await?;
    let content = resp.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .ok_or_else(|| anyhow::anyhow!("missing logprobs"))?;
    Ok(content[0]
        .top_logprobs
        .iter()
        .map(|t| (t.token_id, t.logprob))
        .collect())
}

#[tokio::test]
async fn mistral4_text_runs_with_stacked_experts_and_query_temperature() -> anyhow::Result<()> {
    let without_beta = tiny_mistral4(None)?;
    let with_beta = tiny_mistral4(Some(0.25))?;

    let lp_none = step0_logprobs(&build(without_beta.path()).await?).await?;
    let lp_beta = step0_logprobs(&build(with_beta.path()).await?).await?;
    assert_ne!(
        lp_none, lp_beta,
        "llama_4_scaling_beta must affect MLA query scaling and output logprobs"
    );
    Ok(())
}
