//! A tiny random-weight Llama: its load paths (plain, ISQ, UQFF, LoRA), in-place requantization, prefix cache and graphs.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

#[cfg(feature = "vulkan")]
use inference::PagedCacheType;
use inference::{
    IsqType, LogitsOutput, LogitsReference, LoraModelBuilder, Model, ModelDType, PromptInput,
    PromptLogitsRequest, RequestBuilder, TextMessageRole, TextMessages, TextModelBuilder,
    UqffTextModelBuilder,
};
use inference_tensor::{DType, Device, Tensor};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/decode_graphs.rs"]
mod decode_graphs;
#[path = "../support/llama_tiny.rs"]
mod support;
#[path = "../support/traces.rs"]
mod traces;
#[cfg(feature = "vulkan")]
use crate::tiny_harness::{assert_decode_close, greedy_decode};
use support::{tiny_llama_checkpoint, tiny_llama_checkpoint_with};
use traces::{close, greedy, greedy_streamed, uqff_files};

const PROMPT: &str = "hello";
// Long enough to fill whole paged blocks, so the paged prefix cache has something to match.
const LONG_PROMPT: &str =
    "tell me everything about the quick brown fox and the lazy dog it jumps over, from the start.";
const PREFIX_CACHE_SEQS: usize = 16;
const CALIBRATION_TEXT: &str = "hello world. the quick brown fox jumps over the lazy dog.";
const MAX_LEN: usize = 8;
const REPETITION_PENALTY: f32 = 1.8;
const FREQUENCY_PENALTY: f32 = 0.5;
const DRY_MULTIPLIER: f32 = 2.0;
const ADAPTER: &str = "q-proj-adapter";
const ADAPTER_RANK: usize = 2;
// From tests/fixtures/llama_tiny/config.json; q_proj is hidden x hidden there.
const TINY_LAYERS: usize = 2;
const TINY_HIDDEN: usize = 32;
// f32 on both sides: the GPU's summation order moves logprobs ~1e-6, which these large random weights grow to ~3e-3
const F32_LOGPROB_TOLERANCE: f32 = 1e-2;
// A CPU run repeats exactly.
const CPU_PIN_TOLERANCE: f32 = 1e-5;
// The paged kernel sums a row in another order than the plain cache's attention.
const CPU_PAGED_TOLERANCE: f32 = 1e-4;
// Cached KV comes from a different prefill than a recompute, so logprobs match only to rounding.
const CACHED_LOGPROB_TOLERANCE: f32 = 1e-3;
// how much more BF16 error a split model may show than the model all on the GPU
const SPLIT_ERROR_RATIO: f32 = 1.25;
// token ids the split test scores, inside the tiny vocabulary
const SPLIT_TOKENS: [u32; 12] = [1, 15, 40, 7, 99, 3, 61, 22, 8, 130, 5, 77];
// tokens a decode-scoring test feeds, inside the tiny vocabulary: the second half decodes
const DECODE_TOKENS: [u32; 16] = [1, 15, 40, 7, 99, 3, 61, 22, 8, 130, 5, 77, 41, 2, 96, 18];
// a reference record's 16-bit encoding, as the KLD it leaves against the logits it encodes
const REFERENCE_ROUNDING_KLD: f32 = 1e-4;
// Part of the engine's refusal to requantize a model with no tracked layers.
const NOT_AN_ISQ_LOAD: &str = "loaded with ISQ";

fn cpu_text_builder(dir: &Path) -> TextModelBuilder {
    TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
}

fn prompt_request() -> RequestBuilder {
    RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, PROMPT))
}

async fn greedy_ids(model: &Model) -> anyhow::Result<Vec<u32>> {
    let (trace, _) = greedy(model, prompt_request(), MAX_LEN).await?;
    Ok(trace.into_iter().map(|(id, _)| id).collect())
}

// (token, logprob) per greedy step, so an adapter that moves the logits shows even when the argmax holds.
async fn greedy_trace(model: &Model, adapter: Option<&str>) -> anyhow::Result<traces::Trace> {
    let request = match adapter {
        Some(adapter) => prompt_request().set_adapter(adapter),
        None => prompt_request(),
    };
    Ok(greedy(model, request, MAX_LEN).await?.0)
}

// A rank-2 PEFT adapter on every layer's q_proj, large enough to move the tiny model's logits.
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
    let mut tensors = HashMap::new();
    for layer in 0..TINY_LAYERS {
        let prefix = format!("base_model.model.model.layers.{layer}.self_attn.q_proj");
        tensors.insert(
            format!("{prefix}.lora_A.weight"),
            ramp(ADAPTER_RANK, TINY_HIDDEN, 0.3)?,
        );
        tensors.insert(
            format!("{prefix}.lora_B.weight"),
            ramp(TINY_HIDDEN, ADAPTER_RANK, 0.5)?,
        );
    }
    inference_tensor::safetensors::save(&tensors, dir.join("adapter_model.safetensors"))?;
    Ok(())
}

async fn a_text_checkpoint_loads_and_decodes_deterministically() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let model = cpu_text_builder(checkpoint.path()).build().await?;
    assert_eq!(greedy_ids(&model).await?, greedy_ids(&model).await?);
    Ok(())
}

async fn an_isq_load_and_a_reload_of_its_uqff_decode_alike() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let uqff_dir = tempfile::tempdir()?;
    let quantized = cpu_text_builder(checkpoint.path())
        .with_isq(IsqType::Q8_0)
        .write_uqff(uqff_dir.path().join("model.uqff"))
        .build()
        .await?;
    let quantized_ids = greedy_ids(&quantized).await?;
    drop(quantized);

    let written = uqff_files(uqff_dir.path())?;
    anyhow::ensure!(
        !written.is_empty(),
        "no UQFF written to {}",
        uqff_dir.path().display()
    );
    let reloaded = UqffTextModelBuilder::new(
        checkpoint.path().to_string_lossy(),
        vec![written[0].clone()],
    )
    .into_inner()
    .with_dtype(ModelDType::F32)
    .with_force_cpu()
    .build()
    .await?;
    assert_eq!(greedy_ids(&reloaded).await?, quantized_ids);
    Ok(())
}

// Requantizing an ISQ load in place works from the loaded weights, so Q8_0 then HQQ4 is pinned, not an HQQ4 load.
async fn an_isq_load_requantizes_in_place_as_recorded() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let model = cpu_text_builder(checkpoint.path())
        .with_isq(IsqType::Q8_0)
        .build()
        .await?;
    let before = greedy_trace(&model, None).await?;
    model.re_isq_model(IsqType::HQQ4).await?;
    let after = greedy_trace(&model, None).await?;
    let expected_before: &[(u32, f32)] = &[
        (155, -2.0968606),
        (210, -1.9850466),
        (120, -1.8510517),
        (18, -3.1753128),
        (202, -2.1321208),
        (210, -1.7131561),
        (120, -1.5091397),
        (189, -3.0938122),
    ];
    let expected_after: &[(u32, f32)] = &[
        (155, -1.9171935),
        (210, -2.1728337),
        (120, -2.0395246),
        (18, -3.3132489),
        (202, -2.1687129),
        (210, -1.8857474),
        (155, -2.4020855),
        (210, -1.3533674),
    ];
    anyhow::ensure!(
        close(&before, expected_before, CPU_PIN_TOLERANCE),
        "Q8_0 decode moved: {before:?}"
    );
    anyhow::ensure!(
        close(&after, expected_after, CPU_PIN_TOLERANCE),
        "requantized decode moved: {after:?}"
    );
    Ok(())
}

async fn re_isq_without_an_isq_load_fails() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let model = cpu_text_builder(checkpoint.path()).build().await?;
    let error = model.re_isq_model(IsqType::Q8_0).await.err();
    anyhow::ensure!(
        error
            .as_ref()
            .is_some_and(|e| e.to_string().contains(NOT_AN_ISQ_LOAD)),
        "re-ISQ of an unquantized load: {error:?}"
    );
    Ok(())
}

// The repeat of a prompt reuses the first run's cached prefix and decodes the same.
async fn a_repeated_prompt_hits_the_prefix_cache() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS));
    // GPU builds take the paged path, whose prefix cache matches whole blocks
    let builder = if cfg!(any(feature = "cuda", feature = "metal")) {
        builder.with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
    } else {
        builder.with_force_cpu()
    };
    let model = builder.build().await?;
    let request = || {
        RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, LONG_PROMPT))
    };
    let (first, first_cached) = greedy(&model, request(), MAX_LEN).await?;
    let (second, second_cached) = greedy(&model, request(), MAX_LEN).await?;
    anyhow::ensure!(
        first_cached == 0 && second_cached > 0,
        "cached prompt tokens: {first_cached} then {second_cached}"
    );
    anyhow::ensure!(
        close(&first, &second, CACHED_LOGPROB_TOLERANCE),
        "a prefix hit changed decoding: {first:?} vs {second:?}"
    );
    Ok(())
}

// Alone in its process, for the environment it sets.
#[tokio::test]
async fn paged_attention_on_the_cpu_answers_as_the_plain_cache() -> anyhow::Result<()> {
    unsafe {
        std::env::set_var(inference_nn::utils::REQUIRE_PAGED_ATTN_ENV, "1");
        // the plain cache is f16 by default, the paged one in the model's dtype
        std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1");
    }
    let checkpoint = tiny_llama_checkpoint()?;
    let plain = cpu_text_builder(checkpoint.path()).build().await?;
    let paged = cpu_text_builder(checkpoint.path())
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    for prompt in [PROMPT, LONG_PROMPT] {
        let request =
            || RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, prompt));
        let (expected, _) = greedy(&plain, request(), MAX_LEN).await?;
        let (answer, _) = greedy(&paged, request(), MAX_LEN).await?;
        anyhow::ensure!(
            close(&answer, &expected, CPU_PAGED_TOLERANCE),
            "{prompt}: {answer:?} paged, {expected:?} plain"
        );
    }
    Ok(())
}

// What a prompt's repeat samples from its cached prefix, penalties and a logits processor see the whole prompt for
async fn penalties_count_a_cached_prompt() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let builder = || {
        TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
    };
    // two choices sample on the pool, one in place
    let mut loads = vec![
        (builder().with_force_cpu(), 1),
        (builder().with_force_cpu(), 2),
    ];
    if cfg!(feature = "cuda") && Device::cuda_if_available(0)?.is_cuda() {
        let paged = inference::PagedAttentionMetaBuilder::default().build()?;
        loads.push((builder().with_paged_attn(paged), 1));
    }
    for (builder, choices) in loads {
        let model = builder.build().await?;
        let mut runs = Vec::new();
        for _ in 0..2 {
            let contexts = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
            let seen = contexts.clone();
            let request = RequestBuilder::from(
                TextMessages::new().add_message(TextMessageRole::User, LONG_PROMPT),
            )
            .set_sampler_n_choices(choices)
            .set_sampler_repetition_penalty(REPETITION_PENALTY)
            .set_sampler_frequency_penalty(FREQUENCY_PENALTY)
            .set_sampler_presence_penalty(FREQUENCY_PENALTY)
            .set_sampler_dry(inference::DrySampling {
                multiplier: DRY_MULTIPLIER,
                base: None,
                allowed_length: None,
                sequence_breakers: None,
            })
            .add_logits_processor(Arc::new(move |logits: &Tensor, context: &[u32]| {
                seen.lock().expect("contexts").push(context.to_vec());
                Ok(logits.clone())
            }));
            let (trace, cached) = greedy(&model, request, MAX_LEN).await?;
            let mut contexts = std::mem::take(&mut *contexts.lock().expect("contexts"));
            contexts.sort();
            runs.push((trace, cached, contexts));
        }
        let [(first, 0, whole), (second, cached, resumed)] = &runs[..] else {
            anyhow::bail!("the first run read a cached prompt");
        };
        anyhow::ensure!(*cached > 0, "the repeat missed the prefix cache");
        anyhow::ensure!(
            whole == resumed,
            "a prefix hit changed what the sampler sees: {:?} tokens, then {:?}",
            whole.iter().map(Vec::len).collect::<Vec<_>>(),
            resumed.iter().map(Vec::len).collect::<Vec<_>>()
        );
        anyhow::ensure!(
            close(first, second, CACHED_LOGPROB_TOLERANCE),
            "a prefix hit changed penalized decoding: {first:?} vs {second:?}"
        );
    }
    Ok(())
}

// A GPU load that writes UQFF serves the written file on the GPU, as a later load of it does, calibrated or not.
async fn a_gpu_isq_load_that_writes_uqff_serves_it() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_llama_checkpoint()?;
    let calibration = checkpoint.path().join("calibration.txt");
    std::fs::write(&calibration, CALIBRATION_TEXT)?;
    let gpu_builder =
        || TextModelBuilder::new(checkpoint.path().to_string_lossy()).with_dtype(ModelDType::F32);
    for calibrate in [false, true] {
        let uqff_dir = tempfile::tempdir()?;
        let builder = gpu_builder()
            .with_isq(IsqType::Q8_0)
            .write_uqff(uqff_dir.path().join("model.uqff"));
        let builder = if calibrate {
            builder.with_calibration_file(calibration.clone())
        } else {
            builder
        };
        let written = builder.build().await?;
        let served = greedy_trace(&written, None).await?;
        drop(written);
        let reloaded = gpu_builder()
            .from_uqff(uqff_files(uqff_dir.path())?)
            .build()
            .await?;
        let expected = greedy_trace(&reloaded, None).await?;
        anyhow::ensure!(
            close(&served, &expected, CACHED_LOGPROB_TOLERANCE),
            "calibrated {calibrate}: the written model decoded {served:?}, a load of its UQFF {expected:?}"
        );
    }
    Ok(())
}

async fn writing_uqff_while_loading_from_uqff_is_refused() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    // only resolved, never read: the conflict is refused first
    std::fs::write(checkpoint.path().join("in.uqff"), [])?;
    let result = cpu_text_builder(checkpoint.path())
        .from_uqff(vec!["in.uqff".into()])
        .write_uqff(checkpoint.path().join("out.uqff"))
        .build()
        .await;
    let error = result.err().map(|e| e.to_string()).unwrap_or_default();
    anyhow::ensure!(
        error.contains("while loading from UQFF"),
        "expected the write/read conflict, got {error:?}"
    );
    Ok(())
}

async fn an_isq_load_can_calibrate_on_a_text_file_first() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let calibration = checkpoint.path().join("calibration.txt");
    std::fs::write(&calibration, CALIBRATION_TEXT)?;
    let model = cpu_text_builder(checkpoint.path())
        .with_isq(IsqType::Q8_0)
        .with_calibration_file(calibration)
        .build()
        .await?;
    greedy_ids(&model).await?;
    Ok(())
}

// one Hessian per dense layer, square over its input and symmetric; layers reading one input (q, k and v; gate and
// up) record the same one
async fn a_hessian_collection_writes_each_layers_input_hessian() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let calibration = checkpoint.path().join("calibration.txt");
    std::fs::write(&calibration, CALIBRATION_TEXT)?;
    let out = tempfile::tempdir()?;
    cpu_text_builder(checkpoint.path())
        .with_measurement(inference::MeasureConfig::Hessians(
            inference::HessiansConfig::new(calibration, out.path().to_path_buf()),
        ))
        .build()
        .await?;
    let hessian = |key: &str| -> anyhow::Result<Tensor> {
        let file = out.path().join(format!("model.layers.0.{key}.safetensors"));
        Ok(inference_tensor::safetensors::load(&file, &Device::Cpu)?["hin"].clone())
    };
    let q = hessian("self_attn.q_proj")?;
    let (rows, cols) = q.dims2()?;
    anyhow::ensure!(rows == cols, "a {rows} x {cols} Hessian");
    let asymmetry = (&q - q.t()?)?.abs()?.max_all()?.to_scalar::<f32>()?;
    anyhow::ensure!(
        asymmetry < 1e-6,
        "q_proj's Hessian is not symmetric ({asymmetry})"
    );
    for (a, b) in [
        ("self_attn.q_proj", "self_attn.k_proj"),
        ("self_attn.q_proj", "self_attn.v_proj"),
        ("mlp.gate_proj", "mlp.up_proj"),
    ] {
        let diff = (hessian(a)? - hessian(b)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        anyhow::ensure!(
            diff == 0.0,
            "{a} and {b} read one input yet differ by {diff}"
        );
    }
    for key in ["self_attn.o_proj", "mlp.down_proj"] {
        anyhow::ensure!(hessian(key)?.dims2()?.0 > 0);
    }
    Ok(())
}

fn exl3_checkpoint(tied: bool) -> anyhow::Result<tempfile::TempDir> {
    let checkpoint = tiny_llama_checkpoint_with(serde_json::json!({
        "tie_word_embeddings": tied,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        // calibration chunks run 1024 tokens
        "max_position_embeddings": 2048,
    }))?;
    std::fs::write(
        checkpoint.path().join("calibration.txt"),
        CALIBRATION_TEXT.repeat(8),
    )?;
    Ok(checkpoint)
}

// the checkpoint written as EXL3 at 4.0 3inst, streamed a layer at a time or loaded whole
async fn write_exl3(checkpoint: &Path, resident: bool) -> anyhow::Result<tempfile::TempDir> {
    let out = tempfile::tempdir()?;
    TextModelBuilder::new(checkpoint.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_calibration_file(checkpoint.join("calibration.txt"))
        .with_exl3_out(inference::Exl3WriteConfig {
            output: out.path().to_path_buf(),
            bits: 4.0,
            head_bits: None,
            codebook: Some("3inst".to_string()),
            resident,
        })
        .build()
        .await?;
    Ok(out)
}

// an EXL3 write from a calibration file: every linear replaced by its trellis (the 266-row head padded to 384),
// the rest copied, and the written model loads and decodes
async fn an_exl3_write_loads_and_decodes() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = exl3_checkpoint(false)?;
    let out = write_exl3(checkpoint.path(), true).await?;
    let index: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        out.path().join("model.safetensors.index.json"),
    )?)?;
    let map = index["weight_map"].as_object().expect("a weight map");
    for key in [
        "model.layers.0.self_attn.q_proj",
        "model.layers.1.mlp.down_proj",
    ] {
        anyhow::ensure!(
            map.contains_key(&format!("{key}.trellis")),
            "{key} has no trellis"
        );
        anyhow::ensure!(
            !map.contains_key(&format!("{key}.weight")),
            "{key} kept its weight"
        );
    }
    anyhow::ensure!(map.contains_key("lm_head.trellis") && !map.contains_key("lm_head.weight"));
    anyhow::ensure!(map.contains_key("model.embed_tokens.weight"));
    let written = TextModelBuilder::new(out.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .build()
        .await?;
    greedy_ids(&written).await?;
    Ok(())
}

// a model streams through the GPU a layer at a time, each layer's Hessians over the states the encoded layers before
// it give, as the resident write's passes collect them: the same tensors written. Tied, the written head loads in place
// of the embedding
async fn a_streamed_exl3_write_writes_the_resident_ones_layers() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = exl3_checkpoint(true)?;
    let resident = write_exl3(checkpoint.path(), true).await?;
    let streamed = write_exl3(checkpoint.path(), false).await?;
    let read = |dir: &Path| -> anyhow::Result<std::collections::BTreeMap<String, Vec<f32>>> {
        let mut tensors = std::collections::BTreeMap::new();
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "safetensors") {
                for (name, t) in inference_tensor::safetensors::load(&path, &Device::Cpu)? {
                    let t = t.to_dtype(inference_tensor::DType::F32)?.flatten_all()?;
                    tensors.insert(name, t.to_vec1::<f32>()?);
                }
            }
        }
        Ok(tensors)
    };
    let (a, b) = (read(resident.path())?, read(streamed.path())?);
    anyhow::ensure!(a.keys().eq(b.keys()), "the writes hold different tensors");
    for (name, tensor) in &a {
        anyhow::ensure!(*tensor == b[name], "{name} differs");
    }
    let written = TextModelBuilder::new(streamed.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .build()
        .await?;
    greedy_ids(&written).await?;
    Ok(())
}

// An EXL3 checkpoint's embedding rings decode as they load; a UQFF keeps the table they decode to, whole
async fn an_exl3_embedding_reloads_from_uqff_as_it_loaded() -> anyhow::Result<()> {
    use inference_quant::exl3::ring::{EMBED_GROUP, dense_embedding, ring_words};
    const BITS: usize = 4;
    // 0.1 as f16
    const RING_SCALE: u16 = 0x2E66;
    const TABLE: &str = "model.embed_tokens";
    let checkpoint = tiny_llama_checkpoint_with(serde_json::json!({}))?;
    let config_path = checkpoint.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;
    config["quantization_config"] =
        serde_json::json!({"quant_method": "exl3", "version": "0.0.1", "bits": 4.0});
    std::fs::write(&config_path, config.to_string())?;
    let file = checkpoint.path().join("model.safetensors");
    let mut weights = inference_tensor::safetensors::load(&file, &Device::Cpu)?;
    let (rows, dim) = weights
        .remove(&format!("{TABLE}.weight"))
        .unwrap()
        .dims2()?;
    let words = ring_words(EMBED_GROUP, BITS);
    let mut state = 1u32;
    let trellis = (0..rows * words)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // a ring opens with its f16 scale
            let word = if i % words == 0 {
                RING_SCALE
            } else {
                (state >> 16) as u16
            };
            word.cast_signed()
        })
        .collect::<Vec<_>>();
    let signs = (0..EMBED_GROUP)
        .map(|i| if i % 3 == 0 { -1f32 } else { 1.0 })
        .collect::<Vec<_>>();
    let signs = Tensor::from_vec(signs, (1, EMBED_GROUP), &Device::Cpu)?.to_dtype(DType::F16)?;
    let table = dense_embedding(&trellis, &signs.flatten_all()?.to_vec1()?, rows, dim);
    let trellis = Tensor::from_vec(trellis, (rows, words), &Device::Cpu)?;
    weights.insert(format!("{TABLE}.trellis"), trellis);
    weights.insert(format!("{TABLE}.signs"), signs);
    inference_tensor::safetensors::save(&weights, &file)?;

    for ty in [IsqType::Q8_0, IsqType::AFQ8] {
        let uqff = tempfile::tempdir()?;
        let written = cpu_text_builder(checkpoint.path())
            .with_isq(ty)
            .write_uqff(uqff.path().join("model.uqff"))
            .build()
            .await?;
        let expected = greedy_trace(&written, None).await?;
        let residual = uqff.path().join("residual.safetensors");
        let residual = inference_tensor::safetensors::load(residual, &Device::Cpu)?;
        let kept = residual[&format!("{TABLE}.weight")]
            .flatten_all()?
            .to_vec1::<f32>()?;
        anyhow::ensure!(kept == table, "{ty}: the UQFF keeps another table");
        let reloaded =
            UqffTextModelBuilder::new(uqff.path().to_string_lossy(), uqff_files(uqff.path())?)
                .into_inner()
                .with_dtype(ModelDType::F32)
                .with_force_cpu()
                .build()
                .await?;
        let actual = greedy_trace(&reloaded, None).await?;
        anyhow::ensure!(actual == expected, "{ty}: {expected:?} became {actual:?}");
    }
    Ok(())
}

async fn a_lora_adapter_applies_only_when_a_request_selects_it() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let adapter = tempfile::tempdir()?;
    write_q_proj_adapter(adapter.path())?;
    let base = cpu_text_builder(checkpoint.path()).build().await?;
    let base_trace = greedy_trace(&base, None).await?;
    let lora = LoraModelBuilder::from_text_model_builder(cpu_text_builder(checkpoint.path()))
        .with_adapter(ADAPTER, adapter.path().to_string_lossy())
        .build()
        .await?;
    assert_eq!(greedy_trace(&lora, None).await?, base_trace);
    let adapted = greedy_trace(&lora, Some(ADAPTER)).await?;
    assert_ne!(adapted, base_trace, "the adapter did not change the decode");
    Ok(())
}

// fattn reads no head dim 16 cache, so a CUDA build decodes this one through the gather.
async fn paged_gpu_decode_through_the_gather_matches_the_cpu() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = tiny_llama_checkpoint()?;
    let cpu = greedy_trace(&cpu_text_builder(checkpoint.path()).build().await?, None).await?;
    let gpu = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let gpu = greedy_trace(&gpu, None).await?;
    let close = gpu.len() == cpu.len()
        && gpu
            .iter()
            .zip(&cpu)
            .all(|(g, c)| g.0 == c.0 && (g.1 - c.1).abs() < F32_LOGPROB_TOLERANCE);
    anyhow::ensure!(close, "GPU decode {gpu:?} differs from CPU {cpu:?}");
    Ok(())
}

// the tokenizer's last two added tokens, renamed into a think block's markers
const THINK_TOKEN_IDS: [u64; 2] = [264, 265];
const THINK_TAGS: [&str; 2] = ["<think>", "</think>"];
// a generation prompt left inside an open think block, as reasoning templates leave it
const THINK_TEMPLATE: &str = "{%- for message in messages -%}{{- message['role'] + ': ' + message['content'] + '\\n' \
    -}}{%- endfor -%}{%- if add_generation_prompt -%}{{- 'assistant: <think>\\n' -}}{%- endif -%}\
    {#- </think> -#}";
// tokens of reasoning before the budget closes the block
const THINK_BUDGET: usize = 4;
const THINK_MAX_TOKENS: usize = 64;

// A tiny Llama whose template opens a think block, with single-token markers to close it
fn tiny_thinking_llama() -> anyhow::Result<tempfile::TempDir> {
    let checkpoint = tiny_llama_checkpoint()?;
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
    Ok(checkpoint)
}

// A response schema shapes the reply after the reasoning, not the reasoning itself
async fn a_response_schema_waits_for_the_reasoning_to_close() -> anyhow::Result<()> {
    let checkpoint = tiny_thinking_llama()?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let request = serde_json::json!({
        "model": "default",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": THINK_MAX_TOKENS, "temperature": 0.0, "thinking_budget": THINK_BUDGET,
        "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "strict": true, "schema": {
            "type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
            "required": ["answer"], "additionalProperties": false,
        }}},
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .chat_json(request.to_string().as_bytes(), Default::default())
            .await?,
    )?;
    let message = &response["choices"][0]["message"];
    let reasoning = message["reasoning_content"].as_str().unwrap_or_default();
    let content = message["content"].as_str().unwrap_or_default();
    anyhow::ensure!(
        !reasoning.is_empty(),
        "no reasoning before the reply: {message}"
    );
    let reply: serde_json::Value = serde_json::from_str(content)
        .map_err(|e| anyhow::anyhow!("the reply is not the schema's JSON ({e}): {message}"))?;
    anyhow::ensure!(
        reply["answer"] == "yes" || reply["answer"] == "no",
        "the reply misses the schema: {message}"
    );
    Ok(())
}

// what turns mixed steps on, and the counter of decode rows they carried
const MIXED_STEPS_ENV: &str = "INFERENCE_RS_MIXED_PAGED_STEPS";
const MIXED_DECODE_ROWS: &str = "inference_paged_mixed_decode_rows_total";
const MIXED_DECODE_SKIPS: &str = "inference_paged_mixed_decode_skips_total";
// a decode long enough that a prompt arriving after its first tokens lands while it runs
const MIXED_DECODE_LEN: usize = 256;
const MIXED_PROMPT_LEN: usize = 8;
// packed prefill runs at BF16, where a decode row through the prefill kernels rounds otherwise than a decode step
const MIXED_LOGPROB_TOLERANCE: f32 = 0.06;

// Greedy traces agree until they first pick different tokens, and only where those tokens were near-ties: a long BF16
// trace on random weights meets ties, and one rounding apart then sends the rest elsewhere (to a stop token, maybe)
fn agree_until_a_tie(a: &[(u32, f32)], b: &[(u32, f32)], tolerance: f32) -> bool {
    match a
        .iter()
        .zip(b)
        .find(|(x, y)| x.0 != y.0 || (x.1 - y.1).abs() >= tolerance)
    {
        Some((x, y)) => (x.1 - y.1).abs() < tolerance,
        None => a.len() == b.len(),
    }
}

fn long_prompt_request() -> RequestBuilder {
    RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, LONG_PROMPT))
}

// A decode that rides another prompt's step, as a one-token chunk over its cached prefix, decodes as it does alone
#[tokio::test]
async fn a_decode_riding_a_prompt_step_decodes_as_alone() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    // SAFETY: before the first model loads, no other thread reads the environment
    unsafe { std::env::set_var(MIXED_STEPS_ENV, "1") };
    let checkpoint = tiny_llama_checkpoint_with(serde_json::json!({ "head_dim": GRAPH_HEAD_DIM }))?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_prefix_cache_n(None)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let alone_decode = greedy(&model, prompt_request(), MIXED_DECODE_LEN).await?.0;
    let alone_prompt = greedy(&model, long_prompt_request(), MIXED_PROMPT_LEN)
        .await?
        .0;
    decode_graphs::Counters::take(&snapshotter);
    let (started, decoding) = tokio::sync::oneshot::channel();
    let (decode, prompt) = tokio::join!(
        greedy_streamed(&model, prompt_request(), MIXED_DECODE_LEN, started),
        async {
            decoding.await?;
            greedy(&model, long_prompt_request(), MIXED_PROMPT_LEN).await
        }
    );
    let counters = decode_graphs::Counters::take(&snapshotter);
    let carried = counters.total(MIXED_DECODE_ROWS, &[]);
    // the scheduler's reasons for each prompt step that carried no decode, for a rare failure under load
    anyhow::ensure!(
        carried > 0,
        "no decode rode a prompt step; skips by reason: {:?}",
        counters.matching(MIXED_DECODE_SKIPS)
    );
    for (name, together, alone) in [
        ("decode", decode?, alone_decode),
        ("prompt", prompt?.0, alone_prompt),
    ] {
        anyhow::ensure!(
            agree_until_a_tie(&together, &alone, MIXED_LOGPROB_TOLERANCE),
            "the {name} beside the other {together:?} differs from it alone {alone:?}"
        );
    }
    Ok(())
}

// the committed config's 16 decodes through the gather, which a graph cannot capture
const GRAPH_HEAD_DIM: usize = 64;
#[cfg(feature = "vulkan")]
const KV_CHUNK: usize = 8;

// Each prompt's trace, per round of concurrent requests, at a head dim the flash decode kernels serve.
async fn paged_gpu_rounds() -> anyhow::Result<decode_graphs::Rounds> {
    let checkpoint = tiny_llama_checkpoint_with(serde_json::json!({ "head_dim": GRAPH_HEAD_DIM }))?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    decode_graphs::rounds(&model, MAX_LEN).await
}

// Each GRAPH_PROMPTS entry's greedy (token, logprob) per step.
const GRAPH_TRACES: [&[(u32, f32)]; decode_graphs::GRAPH_PROMPTS.len()] = [
    &[
        (121, -1.3651954),
        (134, -2.2569206),
        (230, -2.519556),
        (230, -1.539979),
        (169, -2.4789698),
        (134, -2.802221),
        (121, -1.9325787),
        (189, -1.9721572),
    ],
    &[
        (13, -2.5397305),
        (169, -2.925844),
        (134, -3.2152035),
        (121, -2.468901),
        (189, -2.3651981),
        (8, -2.78733),
        (121, -1.138626),
        (189, -2.3949344),
    ],
    &[
        (121, -1.5961162),
        (189, -2.2986858),
        (144, -2.1111917),
        (214, -2.229178),
        (123, -2.2322695),
        (5, -1.7348924),
        (214, -2.205392),
        (123, -2.4888473),
    ],
    &[
        (17, -2.6776829),
        (148, -2.6463716),
        (225, -2.8080559),
        (225, -2.8393962),
        (225, -2.7868881),
        (225, -2.7372813),
        (225, -2.7477746),
        (134, -2.7548532),
    ],
    &[
        (121, -2.3032737),
        (157, -2.968076),
        (6, -2.433681),
        (121, -2.014543),
        (189, -2.6645021),
        (8, -2.385579),
        (121, -1.1709063),
        (189, -2.7256854),
    ],
];

// Decode steps replay captured graphs and give the eager output.
#[tokio::test]
async fn paged_gpu_decode_replays_cuda_graphs() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    decode_graphs::assert_rounds_replay(paged_gpu_rounds, &GRAPH_TRACES).await
}

#[tokio::test]
async fn paged_gpu_decode_without_cuda_graphs_matches() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    decode_graphs::assert_rounds_without_graphs(paged_gpu_rounds, &GRAPH_TRACES).await
}

// A prompt's later chunks read the K/V before them out of a quantized cache as one pass over the whole prompt does.
#[cfg(feature = "vulkan")]
#[tokio::test]
async fn quantized_kv_reads_prompts_in_chunks_on_vulkan() -> anyhow::Result<()> {
    // the matrix cores' f16 sums depend on the chunk, and NVFP4's few codes widen that
    unsafe { std::env::set_var(inference_tensor::vulkan::NO_MATRIX_CORES_ENV, "1") };
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_llama_checkpoint_with(serde_json::json!({ "head_dim": GRAPH_HEAD_DIM }))?;
    let prompt = DECODE_TOKENS.repeat(3);
    for cache in [PagedCacheType::Quant { k: 8, v: 8 }, PagedCacheType::Nvfp4] {
        let mut traces = Vec::new();
        for chunk in [prompt.len(), KV_CHUNK] {
            let paged =
                inference::PagedAttentionMetaBuilder::default().with_paged_cache_type(cache);
            let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_device("vulkan:0")
                .with_paged_attn(paged.build()?)
                .with_max_prefill_chunk_tokens(chunk)
                .with_max_num_batched_tokens(chunk)
                .build()
                .await?;
            traces.push(greedy_decode(&model, &prompt, MAX_LEN).await?);
        }
        let label = format!("{cache} in chunks of {KV_CHUNK}");
        assert_decode_close(&label, &traces[0], &traces[1], F32_LOGPROB_TOLERANCE)?;
    }
    Ok(())
}

// Each position's logprob of the next of `tokens`, as one prefill scores them.
async fn score(model: &Model, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(tokens.to_vec()),
            output: Default::default(),
            audio: Vec::new(),
        })
        .await?;
    Ok(scored
        .token_logprobs
        .iter()
        .skip(1)
        .map(|logprob| logprob.unwrap_or(f32::NAN))
        .collect())
}

// A reference written from one prompt pass, scored through decode steps fed its tokens one at a time: the decode
// path computes those rows itself (no prompt row scored) and diverges from the prompt's by rounding only.
async fn decode_steps_score_a_prompt_reference_as_the_prompt_pass() -> anyhow::Result<()> {
    let checkpoint = tiny_llama_checkpoint()?;
    let model = cpu_text_builder(checkpoint.path()).build().await?;
    let request = |output, reference, decode_from| PromptLogitsRequest {
        reference,
        record_from: None,
        decode_from,
        model: None,
        prompt: PromptInput::Tokens(DECODE_TOKENS.to_vec()),
        output,
        audio: Vec::new(),
    };
    let full = model
        .prompt_logits(request(LogitsOutput::Logits, None, None))
        .await?;
    let (vocab, logits) = (full.vocab_size, full.logits.clone().expect("full logits"));
    let first = DECODE_TOKENS.len() / 2;
    let mut reference = LogitsReference {
        first_row: first,
        ..Default::default()
    };
    for row in first..DECODE_TOKENS.len() - 1 {
        let record = inference::base_record(&logits[row * vocab..][..vocab], vocab)?;
        reference
            .scales
            .push(f32::from_le_bytes(record[..4].try_into()?));
        reference
            .floors
            .push(f32::from_le_bytes(record[4..8].try_into()?));
        reference.width = (record.len() - 8) / 2;
        reference.codes.extend_from_slice(&record[8..]);
    }
    let decoded = model
        .prompt_logits(request(
            LogitsOutput::Logprobs,
            Some(reference),
            Some(first),
        ))
        .await?;
    let divergence = decoded.divergence.expect("a divergence");
    anyhow::ensure!(
        divergence.kld.len() == DECODE_TOKENS.len() - 1 - first
            && divergence
                .kld
                .iter()
                .all(|kld| kld.abs() < REFERENCE_ROUNDING_KLD)
            && divergence.same_top.iter().all(|same| *same),
        "decode rows diverge from the prompt's: {:?}",
        divergence.kld
    );
    for (token, (got, want)) in decoded
        .token_logprobs
        .iter()
        .zip(&full.token_logprobs)
        .enumerate()
    {
        let ok = match got {
            None => token <= first,
            Some(got) => {
                token > first && want.is_some_and(|w| (got - w).abs() < CACHED_LOGPROB_TOLERANCE)
            }
        };
        anyhow::ensure!(ok, "token {token}: {got:?} decoded vs {want:?} prompted");
    }
    Ok(())
}

// A layer on the CPU beside the GPU runs in F32 and hands BF16 back: the split model scores the F32 reference no worse
// than the model all on the GPU in BF16 does.
async fn a_model_split_across_gpu_and_cpu_scores_as_on_the_gpu() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_llama_checkpoint()?;
    let expected = score(
        &cpu_text_builder(checkpoint.path()).build().await?,
        &SPLIT_TOKENS,
    )
    .await?;
    let mean_error = |scored: &[f32]| {
        expected
            .iter()
            .zip(scored)
            .map(|(e, a)| (e - a).abs())
            .sum::<f32>()
            / expected.len() as f32
    };
    let bf16 =
        || TextModelBuilder::new(checkpoint.path().to_string_lossy()).with_dtype(ModelDType::BF16);
    let on_gpu = mean_error(&score(&bf16().build().await?, &SPLIT_TOKENS).await?);
    let split = bf16()
        .with_device_layers(vec![format!("0:{}", TINY_LAYERS / 2)])
        .build()
        .await?;
    let scored = score(&split, &SPLIT_TOKENS).await?;
    let split_error = mean_error(&scored);
    anyhow::ensure!(
        scored.len() == expected.len() && split_error <= on_gpu * SPLIT_ERROR_RATIO,
        "the split model scores worse: mean logprob error {split_error} against {on_gpu} on the GPU"
    );
    Ok(())
}

// A lazy model is registered without loading, loads on its first request, and then decodes as the same checkpoint
// loaded up front does.
async fn a_lazy_model_loads_on_its_first_request() -> anyhow::Result<()> {
    const LAZY_ID: &str = "lazy-copy";
    let dir = tiny_llama_checkpoint()?;
    let model = cpu_text_builder(dir.path()).build().await?;
    let spec = serde_json::json!({
        "model": {"Run": {"model_id": dir.path(), "dtype": "f32"}},
        "model_id": LAZY_ID,
        "lazy": true,
    });
    let added: serde_json::Value =
        serde_json::from_str(&model.add_model_json(spec.to_string().as_bytes()).await?)?;
    assert_eq!(added["status"], "unloaded", "{added}");
    let status = || {
        model.model_status(inference::ModelOperationRequest {
            model_id: LAZY_ID.to_string(),
        })
    };
    assert_eq!(status()?.status, inference::ModelStatus::Unloaded);

    let eager = greedy_ids(&model).await?;
    let (lazy, _) = greedy(&model, prompt_request().with_model(LAZY_ID), MAX_LEN).await?;
    assert_eq!(status()?.status, inference::ModelStatus::Loaded);
    let lazy = lazy.into_iter().map(|(id, _)| id).collect::<Vec<_>>();
    assert_eq!(eager, lazy, "the lazy copy decoded differently");
    Ok(())
}

// A CUDA model reports what its load took there, gives it back when unloaded, and keeps reporting it.
#[tokio::test(flavor = "multi_thread")]
async fn a_cuda_model_reports_its_memory() -> anyhow::Result<()> {
    // a KV pool well above the device's fixed per-process costs (cuBLAS workspace, kernel modules), which stay
    const KV_MB: usize = 256;
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_llama_checkpoint()?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(
            inference::PagedAttentionMetaBuilder::default()
                .with_gpu_memory(inference::MemoryGpuConfig::MbAmount(KV_MB))
                .build()?,
        )
        .build()
        .await?;
    let id = model
        .models()?
        .data
        .into_iter()
        .find(|m| m.default == Some(true))
        .map(|m| m.id)
        .ok_or_else(|| anyhow::anyhow!("no default model"))?;
    let op = || inference::ModelOperationRequest {
        model_id: id.clone(),
    };
    let loaded = model
        .model_status(op())?
        .memory
        .ok_or_else(|| anyhow::anyhow!("no memory reported"))?;
    assert_eq!(loaded.device, 0);
    assert!(loaded.bytes > 0, "{loaded:?}");
    #[cfg(feature = "cuda")]
    let free = || -> anyhow::Result<u64> {
        use inference_nn::utils::memory_usage::MemoryUsage;
        Ok(MemoryUsage.query(&Device::new_cuda(0)?)?.available() as u64)
    };
    #[cfg(feature = "cuda")]
    let before = free()?;
    model.unload_model(op())?;
    // eviction reads free memory right after an unload, so the engine must have let go of it by then
    #[cfg(feature = "cuda")]
    {
        let returned = free()?.saturating_sub(before);
        assert!(
            returned >= loaded.bytes / 2,
            "{returned} of {} returned",
            loaded.bytes
        );
    }
    let unloaded = model.model_status(op())?;
    assert_eq!(unloaded.memory.map(|m| m.bytes), Some(loaded.bytes));
    Ok(())
}

// A removed CUDA model's memory is back on the device when the removal returns: a load right after counts on it.
#[tokio::test(flavor = "multi_thread")]
async fn a_removed_cuda_model_frees_its_memory_before_returning() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    {
        use inference_nn::utils::memory_usage::MemoryUsage;
        // a KV pool well above the device's fixed per-process costs (cuBLAS workspace, kernel modules), which stay
        const KV_MB: usize = 256;
        let checkpoint = tiny_llama_checkpoint()?;
        let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(
                inference::PagedAttentionMetaBuilder::default()
                    .with_gpu_memory(inference::MemoryGpuConfig::MbAmount(KV_MB))
                    .build()?,
            )
            .build()
            .await?;
        let id = model
            .models()?
            .data
            .into_iter()
            .find(|m| m.default == Some(true))
            .map(|m| m.id)
            .ok_or_else(|| anyhow::anyhow!("no default model"))?;
        let op = || inference::ModelOperationRequest {
            model_id: id.clone(),
        };
        greedy_ids(&model).await?;
        let loaded = model
            .model_status(op())?
            .memory
            .ok_or_else(|| anyhow::anyhow!("no memory reported"))?;
        let free = || -> anyhow::Result<u64> {
            Ok(MemoryUsage.query(&Device::new_cuda(0)?)?.available() as u64)
        };
        let before = free()?;
        model.remove_model(op()).await?;
        let returned = free()?.saturating_sub(before);
        assert!(
            returned >= loaded.bytes / 2,
            "{returned} of {} returned",
            loaded.bytes
        );
    }
    Ok(())
}

// With the device nearly full, a request for a lazy model evicts the idle resident model to load; with room again, the
// evicted model loads back beside it on its next request.
#[tokio::test(flavor = "multi_thread")]
async fn a_full_device_evicts_the_idle_model() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    {
        use inference::{MemoryGpuConfig, PagedAttentionMetaBuilder};
        use inference_nn::utils::memory_usage::MemoryUsage;
        const LAZY_ID: &str = "lazy-copy";
        // the resident model's KV pool, so its eviction frees far more than the lazy one needs
        const RESIDENT_KV_MB: usize = 400;
        // the loader keeps this much of a GPU free for what runs beside a load
        const LOADER_RESERVE_BYTES: u64 = 512 << 20;
        const CHUNK_BYTES: u64 = 256 << 20;
        const IDLE: std::time::Duration = std::time::Duration::from_millis(1500);
        let device = Device::new_cuda(0)?;
        let checkpoint = tiny_llama_checkpoint()?;
        let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(
                PagedAttentionMetaBuilder::default()
                    .with_gpu_memory(MemoryGpuConfig::MbAmount(RESIDENT_KV_MB))
                    .build()?,
            )
            .build()
            .await?;
        let first = model
            .models()?
            .data
            .into_iter()
            .find(|m| m.default == Some(true))
            .map(|m| m.id)
            .ok_or_else(|| anyhow::anyhow!("no default model"))?;
        let status = |id: &str| -> anyhow::Result<inference::ModelStatus> {
            Ok(model
                .model_status(inference::ModelOperationRequest {
                    model_id: id.to_string(),
                })?
                .status)
        };
        let spec = serde_json::json!({
            "model": {"Run": {"model_id": checkpoint.path(), "dtype": "bf16"}},
            "model_id": LAZY_ID,
            "lazy": true,
        });
        model.add_model_json(spec.to_string().as_bytes()).await?;
        greedy_ids(&model).await?;
        tokio::time::sleep(IDLE).await;

        // fill the device to the loader's reserve, in synchronized chunks: a stream-ordered allocation reports running
        // out only at a later sync
        MemoryUsage.synchronize_cuda_context(&device)?;
        MemoryUsage.trim_cuda_memory_pool(&device, 0)?;
        // as a load counts it: the process-lifetime workspaces it would reuse are free to it
        let free = || -> anyhow::Result<u64> {
            Ok(MemoryUsage.query_for_load(&device)?.available() as u64)
        };
        let mut ballast = Vec::new();
        let mut chunk = CHUNK_BYTES;
        while free()? > LOADER_RESERVE_BYTES {
            chunk = chunk.min(free()? - LOADER_RESERVE_BYTES).max(1 << 20);
            match Tensor::zeros((chunk / 4) as usize, inference_tensor::DType::F32, &device)
                .and_then(|t| device.synchronize().map(|_| t))
            {
                Ok(t) => ballast.push(t),
                Err(_) if chunk > 1 << 20 => chunk /= 2,
                Err(_) => break,
            }
        }

        greedy(&model, prompt_request().with_model(LAZY_ID), MAX_LEN).await?;
        assert_eq!(status(LAZY_ID)?, inference::ModelStatus::Loaded);
        assert_eq!(status(&first)?, inference::ModelStatus::Unloaded);

        drop(ballast);
        greedy_ids(&model).await?;
        assert_eq!(status(&first)?, inference::ModelStatus::Loaded);
        assert_eq!(status(LAZY_ID)?, inference::ModelStatus::Loaded);
    }
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        a_text_checkpoint_loads_and_decodes_deterministically: 0,
        a_response_schema_waits_for_the_reasoning_to_close: 0,
        an_isq_load_and_a_reload_of_its_uqff_decode_alike: 0,
        an_isq_load_requantizes_in_place_as_recorded: 0,
        re_isq_without_an_isq_load_fails: 0,
        a_repeated_prompt_hits_the_prefix_cache: 346,
        penalties_count_a_cached_prompt: 346,
        a_gpu_isq_load_that_writes_uqff_serves_it: 348,
        writing_uqff_while_loading_from_uqff_is_refused: 0,
        an_isq_load_can_calibrate_on_a_text_file_first: 0,
        a_hessian_collection_writes_each_layers_input_hessian: 0,
        an_exl3_write_loads_and_decodes: 400,
        a_streamed_exl3_write_writes_the_resident_ones_layers: 400,
        an_exl3_embedding_reloads_from_uqff_as_it_loaded: 0,
        a_lora_adapter_applies_only_when_a_request_selects_it: 0,
        paged_gpu_decode_through_the_gather_matches_the_cpu: 348,
        a_model_split_across_gpu_and_cpu_scores_as_on_the_gpu: 354,
        decode_steps_score_a_prompt_reference_as_the_prompt_pass: 0,
        a_lazy_model_loads_on_its_first_request: 0,
    ]
);
