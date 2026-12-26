//! A tiny Llama in the GGML container that came before GGUF answers on each GPU as on the CPU.

use std::path::Path;

use inference::Model;
use inference_api::Engine;
use inference_api::engine::{EngineSpec, ModelSelected, RuntimeSpec};
use inference_tensor::Device;
use inference_tensor::quantized::gguf_file;

use crate::tiny_models::{prompt, prompt_scores, scores_apart};

#[path = "../support/llama_tiny.rs"]
mod llama;
#[path = "../support/llama_tiny_gguf.rs"]
mod tiny_gguf;

const GGML_FILE: &str = "tiny.ggml";
// ggjt, version 3
const GGJT_MAGIC: usize = 0x6767_6a74;
const GGJT_VERSION: usize = 3;
const ALIGNMENT: usize = 32;
// GGML's number for the file type and the tensor type
const F32: usize = 0;
const MULTIPLE_OF: usize = 1;
const PROMPT_TOKENS: usize = 24;
// the GPUs attend a prompt in half precision; attention heads read out of order are apart by 8
const TOLERANCE: f32 = 1e-1;

fn ggml_name(gguf: &str) -> String {
    match gguf {
        "token_embd.weight" => "tok_embeddings.weight".to_string(),
        "output_norm.weight" => "norm.weight".to_string(),
        "output.weight" => gguf.to_string(),
        layer => layer
            .replace("blk.", "layers.")
            .replace("attn_norm", "attention_norm")
            .replace("attn_q", "attention.wq")
            .replace("attn_k", "attention.wk")
            .replace("attn_v", "attention.wv")
            .replace("attn_output", "attention.wo")
            .replace("ffn_gate", "feed_forward.w1")
            .replace("ffn_down", "feed_forward.w2")
            .replace("ffn_up", "feed_forward.w3"),
    }
}

/// The tiny checkpoint as convert.py wrote GGML files, its tensors taken from the GGUF of the same rope layout.
fn write_tiny_ggml(checkpoint: &Path, dir: &Path) -> anyhow::Result<()> {
    let gguf = dir.join("tiny.gguf");
    tiny_gguf::write_tiny_gguf(checkpoint, &gguf, &[])?;
    let mut reader = std::fs::File::open(gguf)?;
    let content = gguf_file::Content::read(&mut reader)?;
    let mut tensors = Vec::new();
    for name in content.tensor_infos.keys() {
        let tensor = content.tensor(&mut reader, name, &Device::Cpu)?;
        tensors.push((ggml_name(name), tensor.dequantize(&Device::Cpu)?));
    }
    let embeddings = tensors
        .iter()
        .find(|(name, _)| name == "tok_embeddings.weight");
    let vocab = embeddings.expect("the embeddings").1.dim(0)?;

    let mut out = Vec::new();
    let put = |out: &mut Vec<u8>, value: usize| -> anyhow::Result<()> {
        out.extend(u32::try_from(value)?.to_le_bytes());
        Ok(())
    };
    let header = [
        GGJT_MAGIC,
        GGJT_VERSION,
        vocab,
        tiny_gguf::HIDDEN,
        MULTIPLE_OF,
        tiny_gguf::HEADS,
        tiny_gguf::LAYERS,
        tiny_gguf::HEAD_DIM,
        F32,
    ];
    for value in header {
        put(&mut out, value)?;
    }
    for _ in 0..vocab {
        // an empty token and its score
        put(&mut out, 0)?;
        out.extend(0f32.to_le_bytes());
    }
    for (name, tensor) in &tensors {
        put(&mut out, tensor.dims().len())?;
        put(&mut out, name.len())?;
        put(&mut out, F32)?;
        for &dim in tensor.dims().iter().rev() {
            put(&mut out, dim)?;
        }
        out.extend(name.as_bytes());
        out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
        let values = tensor.flatten_all()?.to_vec1::<f32>()?;
        out.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    }
    std::fs::write(dir.join(GGML_FILE), out)?;
    Ok(())
}

async fn load(checkpoint: &Path, dir: &Path, device: &str) -> anyhow::Result<Model> {
    let model = serde_json::json!({"GGML": {
        "tok_model_id": checkpoint,
        "quantized_model_id": dir,
        "quantized_filename": GGML_FILE,
        "gqa": tiny_gguf::HEADS / tiny_gguf::KV_HEADS,
        "dtype": "f32",
    }});
    let spec = EngineSpec {
        model: Some(serde_json::from_value::<ModelSelected>(model)?),
        runtime: RuntimeSpec {
            device: Some(device.to_string()),
            ..RuntimeSpec::default()
        },
        ..EngineSpec::default()
    };
    Ok(Engine::load(spec).await?.into())
}

#[tokio::test]
async fn a_ggml_file_answers_on_a_gpu_as_on_the_cpu() -> anyhow::Result<()> {
    let checkpoint = llama::tiny_llama_checkpoint()?;
    let dir = tempfile::tempdir()?;
    write_tiny_ggml(checkpoint.path(), dir.path())?;
    let scores = async |device: &str| {
        let model = load(checkpoint.path(), dir.path(), device).await?;
        prompt_scores(&model, prompt(0, PROMPT_TOKENS)).await
    };
    let expected = scores("cpu").await?;
    let gpus = [
        ("cuda:0", Device::new_cuda(0).is_ok()),
        ("vulkan:0", Device::new_vulkan(0).is_ok()),
    ];
    for (gpu, _) in gpus.into_iter().filter(|(_, opens)| *opens) {
        let apart = scores_apart(&expected, &scores(gpu).await?);
        anyhow::ensure!(apart < TOLERANCE, "{gpu} is off by {apart}");
    }
    Ok(())
}
