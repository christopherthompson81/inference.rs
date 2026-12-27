//! Tiny GGUFs written by llama.cpp's own converter against the logits llama.cpp computes from them, through a prompt long
//! enough for the sparse attention to drop tokens and the decode steps after it. scripts/llama_cpp_tiny_reference.py
//! regenerates the files. The tokenizer comes from the GGUF too.

use inference::{
    GgufModelBuilder, LogitsOutput, Model, ModelDType, PagedAttentionMetaBuilder, PromptInput,
    PromptLogitsRequest,
};

use inference_quant::GgufArchive;

use crate::{
    deepseek_v4_tiny::build_tiny_deepseek_v4,
    deepseek_v32_tiny::build_tiny_v32,
    tiny_harness::{
        LLAMA_CPP_GOLDENS_DIR, assert_max_diff, convert_hf_to_gguf_tempdir, llama_quantize_golden,
    },
};

const CPU_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_TOL: f32 = 5e-3;

#[derive(serde::Deserialize)]
struct Golden {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    first_row: usize,
    logits: Vec<Vec<f32>>,
}

async fn load(file: &str, device: Option<&str>, paged: bool) -> anyhow::Result<Model> {
    let mut builder = GgufModelBuilder::new(LLAMA_CPP_GOLDENS_DIR, vec![format!("{file}.gguf")])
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

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|x| (x - max).exp()).sum();
    logits.iter().map(|x| x - max - sum.ln()).collect()
}

// every vocabulary entry's log-probability at each greedy step
async fn decode_rows(
    model: &Model,
    golden: &Golden,
    steps: usize,
) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
    let vocab = golden.logits[0].len();
    let request = serde_json::json!({
        "model": "default",
        "prompt": golden.prompt,
        "max_tokens": steps,
        "temperature": 0.0,
        "logprobs": vocab,
        "ignore_eos": true,
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .completion_json(request.to_string().as_bytes())
            .await?,
    )?;
    response["choices"][0]["logprobs"]["content"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing logprobs in {response}"))?
        .iter()
        .map(|step| {
            let top = step["top_logprobs"].as_array().expect("top_logprobs array");
            anyhow::ensure!(top.len() == vocab, "{} logprobs", top.len());
            let id =
                |entry: &serde_json::Value| entry["token_id"].as_u64().expect("token id") as usize;
            let mut row = vec![f32::NAN; vocab];
            for entry in top {
                row[id(entry)] = entry["logprob"].as_f64().expect("logprob") as f32;
            }
            Ok((id(&top[0]) as u32, row))
        })
        .collect()
}

async fn check(
    name: &str,
    file: &str,
    device: Option<&str>,
    paged: bool,
    tol: f32,
) -> anyhow::Result<()> {
    let golden: Golden = serde_json::from_str(&std::fs::read_to_string(format!(
        "{LLAMA_CPP_GOLDENS_DIR}/{name}.json"
    ))?)?;
    let model = load(file, device, paged).await?;
    let label = format!("{file} on {} paged={paged}", device.unwrap_or("cpu"));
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
    let prompt_rows = golden.prompt.len() - golden.first_row;
    let prefill = assert_max_diff(
        &format!("{label} prompt"),
        &logits[golden.first_row * scored.vocab_size..],
        &golden.logits[..prompt_rows].concat(),
        tol,
    )?;

    // the prompt's last row gives the first generated token
    let expected = &golden.logits[prompt_rows - 1..];
    let steps = decode_rows(&model, &golden, expected.len()).await?;
    anyhow::ensure!(steps.len() == expected.len(), "{label}: decode length");
    let mut decode = 0f32;
    for (i, ((token, row), expected)) in steps.iter().zip(expected).enumerate() {
        let label = format!("{label} step {i}");
        let diff = assert_max_diff(&label, row, &log_softmax(expected), tol)?;
        decode = decode.max(diff);
        if let Some(wanted) = golden.tokens.get(i) {
            anyhow::ensure!(token == wanted, "{label}: token {token}, not {wanted}");
        }
    }
    eprintln!("{label}: max diff prompt {prefill:.3e}, decode {decode:.3e}");
    Ok(())
}

async fn check_on_cpu(name: &str, file: &str) -> anyhow::Result<()> {
    for paged in [false, true] {
        check(name, file, None, paged, CPU_TOL).await?;
    }
    Ok(())
}

async fn check_everywhere(name: &str, file: &str) -> anyhow::Result<()> {
    check_on_cpu(name, file).await?;
    #[cfg(feature = "cuda")]
    if inference_tensor::Device::new_cuda(0).is_ok() {
        for paged in [false, true] {
            check(name, file, Some("cuda:0"), paged, CUDA_TOL).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn deepseek_v32_matches_llama_cpp() -> anyhow::Result<()> {
    check_everywhere("deepseek_v32", "deepseek_v32").await
}

#[tokio::test]
async fn glm_moe_dsa_matches_llama_cpp() -> anyhow::Result<()> {
    check_everywhere("glm_moe_dsa", "glm_moe_dsa").await
}

#[tokio::test]
async fn deepseek_v4_matches_llama_cpp() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1") };
    // the CUDA MXFP4 kernel quantizes activations to int8, which changes the tokens the sparse attention keeps
    check_on_cpu("deepseek_v4", "deepseek_v4").await?;
    check_everywhere("deepseek_v4", "deepseek_v4_bf16_experts").await
}

// llama-quantize writes four dims for every tensor, whatever its rank
#[tokio::test]
async fn a_file_llama_quantize_rewrote_loads_as_before() -> anyhow::Result<()> {
    let name = "glm_moe_dsa";
    let original = std::path::PathBuf::from(format!("{LLAMA_CPP_GOLDENS_DIR}/{name}.gguf"));
    let rewritten = llama_quantize_golden(&format!("{name}_requantized.gguf"), &original)?;
    let [before, after] = [&original, &rewritten].map(GgufArchive::open_file);
    let (before, after) = (before?, after?);
    assert_eq!(before.tensors().len(), after.tensors().len());
    for (tensor, info) in before.tensors() {
        assert_eq!(after.tensor_info(tensor)?.shape(), info.shape(), "{tensor}");
    }
    check_everywhere(name, &format!("{name}_requantized")).await
}

fn tensor_roles(archive: &GgufArchive) -> std::collections::BTreeSet<String> {
    archive
        .tensors()
        .keys()
        .map(|name| match name.strip_prefix("blk.") {
            Some(rest) => rest.trim_start_matches(|c: char| c.is_ascii_digit()).into(),
            None => name.clone(),
        })
        .collect()
}

// llama.cpp refuses a file with a tensor it does not know, or with another score function for this architecture
#[test]
fn our_converter_writes_the_names_llama_cpp_reads() -> anyhow::Result<()> {
    for (golden, arch, checkpoint) in [
        ("deepseek_v32", "deepseek32", build_tiny_v32(6, true)?),
        ("deepseek_v4", "deepseek4", build_tiny_deepseek_v4(4)?),
    ] {
        let converted = convert_hf_to_gguf_tempdir(checkpoint.path(), "ours.gguf", "deepseek-v3")?;
        let ours = GgufArchive::open_file(converted.path().join("ours.gguf"))?;
        let theirs = GgufArchive::open_file(format!("{LLAMA_CPP_GOLDENS_DIR}/{golden}.gguf"))?;
        let known = tensor_roles(&theirs);
        let unknown: Vec<_> = tensor_roles(&ours).difference(&known).cloned().collect();
        anyhow::ensure!(unknown.is_empty(), "{golden}: llama.cpp has no {unknown:?}");
        let gating = |archive: &GgufArchive| {
            archive.metadata()[&format!("{arch}.expert_gating_func")].to_u32()
        };
        assert_eq!(gating(&ours)?, gating(&theirs)?, "{golden}");
    }
    Ok(())
}
