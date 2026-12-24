//! Tiny checkpoints with the published config fields, tensor names and dtypes, as safetensors and as llama.cpp's
//! converter writes them, against the logits of the model's own Python code (llama.cpp's where none is published) for a
//! prompt and cached decode steps. scripts/published_tiny_reference.py regenerates the fixtures.

use std::path::Path;

use inference::{
    GgufModelBuilder, IsqType, LogitsOutput, Model, ModelDType, PagedAttentionMetaBuilder,
    PromptInput, PromptLogitsRequest, TextModelBuilder,
};
use inference_nn::{kv_cache::CPU_KV_F32_ENV, loaders::QK_ROPE_LAYOUT_CONFIG_KEY};
use serde_json::{Value, json};

use crate::tiny_harness::{
    ReferenceLogits, assert_matches_reference_logits, max_abs_diff, reference_decode_diff,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/published_tiny");
const TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];
const GGUF: &str = "model.gguf";
const GGUF_ALONE: &str = "gguf";
const CPU_TOL: f32 = 2e-4;
// the prompt's attention kernel takes 16-bit operands
const CUDA_TOL: f32 = 2e-2;
// a wrong variant must miss the reference by this much for the fixture to count as able to see it
const VISIBLE: f32 = 5.0 * CUDA_TOL;

const GIVEN_TOKENS: [usize; 3] = [0, 2, 4];

#[derive(serde::Deserialize)]
struct Golden {
    prompt: Vec<u32>,
    #[serde(flatten)]
    reference: ReferenceLogits,
}

struct Published {
    name: &'static str,
    paged: bool,
    /// Whether llama.cpp's metadata says all the config does.
    gguf_alone: bool,
    /// Fields merged into the config, each set a mistake the fixture has to show.
    wrong: Vec<Value>,
}

fn adjacent_rope() -> Value {
    json!({QK_ROPE_LAYOUT_CONFIG_KEY: "adjacent"})
}

/// The CPU, and the GPU where there is one.
fn devices() -> Vec<Option<&'static str>> {
    let mut devices = vec![None];
    if cfg!(feature = "cuda") && inference_tensor::Device::new_cuda(0).is_ok() {
        devices.push(Some("cuda:0"));
    }
    devices
}

fn golden(name: &str) -> anyhow::Result<Golden> {
    let path = format!("{FIXTURES}/{name}/logits.json");
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

/// The fixture's safetensors checkpoint with `edit` applied to its config.
fn checkpoint(name: &str, edit: Option<&Value>) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let source = Path::new(FIXTURES);
    for file in TOKENIZER_FILES {
        std::fs::copy(source.join(file), dir.path().join(file))?;
    }
    let weights = "model.safetensors";
    std::fs::copy(source.join(name).join(weights), dir.path().join(weights))?;
    let config = std::fs::read_to_string(source.join(name).join("config.json"))?;
    let mut config: Value = serde_json::from_str(&config)?;
    for (key, value) in edit.and_then(Value::as_object).into_iter().flatten() {
        config[key] = value.clone();
    }
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    Ok(dir)
}

async fn load_safetensors(dir: &Path, device: Option<&str>, paged: bool) -> anyhow::Result<Model> {
    let mut builder = TextModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
    builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    if paged {
        builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(builder.build().await?)
}

async fn load_gguf(dir: &Path, device: Option<&str>, paged: bool) -> anyhow::Result<Model> {
    let mut builder = GgufModelBuilder::new(dir.to_string_lossy(), vec![GGUF.to_string()])
        .with_dtype(ModelDType::F32);
    builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    if paged {
        builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(builder.build().await?)
}

/// The largest difference of the prompt's last logits from the reference.
async fn prompt_difference(model: &Model, golden: &Golden) -> anyhow::Result<f32> {
    let reference = &golden.reference;
    let rows = reference.logits.len() + 1 - reference.tokens.len();
    let vocab = reference.logits[0].len();
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(golden.prompt.clone()),
            output: LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    let logits = scored.logits.expect("the request asked for logits");
    Ok(max_abs_diff(
        &logits[(golden.prompt.len() - rows) * vocab..],
        &reference.logits[..rows].concat(),
    ))
}

async fn check_published(case: Published) -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let name = case.name;
    let golden = golden(name)?;
    let dir = checkpoint(name, None)?;
    let with_config = Path::new(FIXTURES).join(name);
    let alone = tempfile::tempdir()?;
    std::fs::copy(with_config.join(GGUF), alone.path().join(GGUF))?;
    let mut failures = Vec::new();
    for device in devices() {
        for paged in [false, true] {
            if paged && !case.paged {
                continue;
            }
            let label = format!("{name} on {} paged={paged}", device.unwrap_or("cpu"));
            let tol = if device.is_some() { CUDA_TOL } else { CPU_TOL };
            for (format, model) in [
                (
                    "safetensors",
                    load_safetensors(dir.path(), device, paged).await,
                ),
                (GGUF_ALONE, load_gguf(alone.path(), device, paged).await),
                (
                    "gguf beside config.json",
                    load_gguf(&with_config, device, paged).await,
                ),
            ] {
                if format == GGUF_ALONE && !case.gguf_alone {
                    continue;
                }
                let label = format!("{label} {format}");
                let checked = match model {
                    Ok(model) => assert_matches_reference_logits(
                        &label,
                        &model,
                        &golden.prompt,
                        &golden.reference,
                        tol,
                    )
                    .await
                    .map(|_| ()),
                    Err(e) => Err(e),
                };
                if let Err(e) = checked {
                    failures.push(format!("{label}: {e:#}"));
                }
            }
        }
    }
    for edit in &case.wrong {
        let dir = checkpoint(name, Some(edit))?;
        let model = load_safetensors(dir.path(), None, false).await?;
        let difference = prompt_difference(&model, &golden).await?;
        eprintln!("{name} with {edit}: off by {difference:.3e}");
        if difference < VISIBLE {
            failures.push(format!(
                "{name}: {edit} moves the logits by only {difference}"
            ));
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// Prompts of different lengths together, each the golden one with some of its answer already given.
#[tokio::test]
async fn answers_the_same_in_a_batch() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let mut failures = Vec::new();
    for name in ["cohere", "cohere2", "cohere2_moe", "dots1", "dots3"] {
        let Golden { prompt, reference } = golden(name)?;
        let rows = reference.logits.len() - reference.tokens.len();
        let dir = checkpoint(name, None)?;
        for device in devices() {
            for paged in [false, true] {
                let label = format!("{name} on {} paged={paged}", device.unwrap_or("cpu"));
                let tol = if device.is_some() { CUDA_TOL } else { CPU_TOL };
                let model = load_safetensors(dir.path(), device, paged).await?;
                let answers = GIVEN_TOKENS.map(|given| {
                    let (known, wanted) = reference.tokens.split_at(given);
                    let prompt = [&prompt[..], known].concat();
                    let logits = &reference.logits[rows + given..];
                    let (label, model) = (&label, &model);
                    async move { reference_decode_diff(label, model, &prompt, wanted, logits).await }
                });
                for (given, diff) in GIVEN_TOKENS
                    .iter()
                    .zip(futures::future::join_all(answers).await)
                {
                    match diff {
                        Ok(diff) if diff < tol => {}
                        other => failures.push(format!("{label}, {given} given: {other:?}")),
                    }
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn maple() -> anyhow::Result<()> {
    check_published(Published {
        name: "maple",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"sliding_window": 9}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"swiglu_limit": 1e3}),
        ],
    })
    .await
}

#[tokio::test]
async fn arcee() -> anyhow::Result<()> {
    check_published(Published {
        name: "arcee",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_scaling": null})],
    })
    .await
}

#[tokio::test]
async fn cohere() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({QK_ROPE_LAYOUT_CONFIG_KEY: "half_split"}),
            json!({"rope_theta": 10_000}),
            json!({"logit_scale": 1.0}),
        ],
    })
    .await
}

// q and k norms with weights for each head
#[tokio::test]
async fn cohere_plus() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere_plus",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"use_qk_norm": false})],
    })
    .await
}

#[tokio::test]
async fn cohere2() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere2",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"sliding_window": 9}),
            json!({"sliding_window_pattern": 3}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
        ],
    })
    .await
}

#[tokio::test]
async fn cohere2_moe() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere2_moe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rms_norm_eps": null}),
            json!({"expert_selection_fn": "softmax"}),
            json!({"norm_topk_prob": true}),
            json!({"prefix_dense_sliding_window_pattern": 2}),
            json!({"layer_types": vec!["full_attention"; 5]}),
        ],
    })
    .await
}

#[tokio::test]
async fn dots1() -> anyhow::Result<()> {
    check_published(Published {
        name: "dots1",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_theta": 10000.0}),
            json!({"norm_topk_prob": false}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"num_experts_per_tok": 3}),
        ],
    })
    .await
}

#[tokio::test]
async fn dots3() -> anyhow::Result<()> {
    check_published(Published {
        name: "dots3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"apply_mla_qkv_lora_rescale": false}),
            json!({"swa_rope_theta": 80_000_000.0}),
            json!({"rope_theta": 50_000.0}),
            json!({"sliding_window_size": 24}),
            json!({"index_topk": 24}),
            json!({"norm_topk_prob": false}),
        ],
    })
    .await
}

#[tokio::test]
async fn plamo2() -> anyhow::Result<()> {
    check_published(Published {
        name: "plamo2",
        paged: true,
        gguf_alone: false,
        wrong: vec![
            adjacent_rope(),
            json!({"attention_window_size": 9}),
            json!({"full_attention_idx": null}),
            json!({"rope_local_theta": 1_000_000}),
            json!({"rope_theta": 10_000}),
        ],
    })
    .await
}

// what goes into PLaMo 2's Mamba `out_proj` takes a block scale past f16, the type quantized activations keep it in
#[tokio::test]
async fn plamo2_quantized_at_load() -> anyhow::Result<()> {
    const STEPS: usize = 6;
    let golden = golden("plamo2")?;
    let dir = checkpoint("plamo2", None)?;
    for device in devices() {
        let mut builder = TextModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_isq(IsqType::Q8_0);
        builder = match device {
            Some(device) => builder.with_device(device),
            None => builder.with_force_cpu(),
        };
        let request = json!({
            "model": "default", "prompt": golden.prompt, "max_tokens": STEPS, "temperature": 0.0, "ignore_eos": true,
        });
        let device = device.unwrap_or("cpu");
        // a step whose logits are not finite is an error
        let reply = builder
            .build()
            .await?
            .completion_json(request.to_string().as_bytes())
            .await
            .map_err(|error| anyhow::anyhow!("plamo2 as Q8_0 on {device}: {error}"))?;
        let reply: Value = serde_json::from_str(&reply)?;
        assert_eq!(
            reply["usage"]["completion_tokens"], STEPS,
            "{device}: {reply}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn plamo3() -> anyhow::Result<()> {
    check_published(Published {
        name: "plamo3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling_factor": 1.0}),
            json!({"rope_local_theta": 1_000_000}),
            json!({"window_size": 9}),
            json!({"sliding_window_pattern": 4}),
            json!({"scale_embedding": true}),
        ],
    })
    .await
}

#[tokio::test]
async fn apertus() -> anyhow::Result<()> {
    check_published(Published {
        name: "apertus",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({
                "xielu_alpha_p": [0.8, 0.8],
                "xielu_alpha_n": [0.8, 0.8],
                "xielu_beta": [0.5, 0.5],
                "xielu_eps": [-1e-6, -1e-6],
            }),
        ],
    })
    .await
}

#[tokio::test]
async fn nanbeige() -> anyhow::Result<()> {
    check_published(Published {
        name: "nanbeige",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"num_loops": 1}),
            json!({"skip_loop_final_norm": true}),
        ],
    })
    .await
}

#[tokio::test]
async fn jais2() -> anyhow::Result<()> {
    check_published(Published {
        name: "jais2",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_parameters": null})],
    })
    .await
}

#[tokio::test]
async fn jais() -> anyhow::Result<()> {
    check_published(Published {
        name: "jais",
        paged: false,
        gguf_alone: true,
        wrong: vec![
            json!({"max_alibi_bias": 4.0}),
            json!({"alibi_scaling": {"type": "linear", "train_seq_len": 16}}),
            json!({"mup_scale_qk_dot_by_d": false}),
            json!({"mup_embeddings_scale": 1.0}),
            json!({"mup_width_scale": 1.0}),
        ],
    })
    .await
}

#[tokio::test]
async fn plamo() -> anyhow::Result<()> {
    check_published(Published {
        name: "plamo",
        paged: true,
        gguf_alone: true,
        // without `n_shared_head` the tiled heads are read as groups
        wrong: vec![
            adjacent_rope(),
            json!({"n_shared_head": null, "num_key_value_heads": 5}),
        ],
    })
    .await
}

#[tokio::test]
async fn beam() -> anyhow::Result<()> {
    check_published(Published {
        name: "beam",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"sliding_window": 9}),
            json!({"n_group": null}),
            json!({"topk_group": 3}),
            json!({"final_logit_softcapping": null}),
        ],
    })
    .await
}

#[tokio::test]
async fn chameleon() -> anyhow::Result<()> {
    check_published(Published {
        name: "chameleon",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"swin_norm": true}),
            json!({"vocabulary_map": {}}),
        ],
    })
    .await
}

#[tokio::test]
async fn chameleon_swin() -> anyhow::Result<()> {
    check_published(Published {
        name: "chameleon_swin",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"swin_norm": false})],
    })
    .await
}

#[tokio::test]
async fn internlm2() -> anyhow::Result<()> {
    check_published(Published {
        name: "internlm2",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 10_000})],
    })
    .await
}

#[tokio::test]
async fn internlm3() -> anyhow::Result<()> {
    check_published(Published {
        name: "internlm3",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 10_000})],
    })
    .await
}

#[tokio::test]
async fn minicpm() -> anyhow::Result<()> {
    check_published(Published {
        name: "minicpm",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({"scale_emb": 1}),
            json!({"scale_depth": 1}),
            json!({"dim_model_base": 1}),
        ],
    })
    .await
}

#[tokio::test]
async fn minicpm3() -> anyhow::Result<()> {
    check_published(Published {
        name: "minicpm3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({"scale_emb": 1}),
            json!({"scale_depth": 1}),
            json!({"dim_model_base": 1}),
        ],
    })
    .await
}
