//! The op matrix (`inference_tensor::op_matrix`) over quantized whole models (GGUF Q8_0/Q4_K/Q6_K/IQ4_XS/IQ4_KT/
//! MXFP4, ISQ Q8_0/Q4_K), runtime LoRA, control vectors, speculative drafters (EAGLE-3, built-in MTP, DFlash,
//! DFlash 2, DSpine), and remaining unswept architectures (Mamba-2, Falcon-Mamba, Jamba, GraniteMoE, OLMoE, Inkling 2,
//! Nemotron Omni, Voxtral Realtime) on CPU, CUDA, and Vulkan in F32, BF16, and F16.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use inference::{
    AudioInput, ChatCompletionResponse, GgufModelBuilder, IsqType, LoraModelBuilder, MessageMedia,
    Model, ModelDType, MultimodalMessages, MultimodalModelBuilder, PagedAttentionMetaBuilder,
    RequestBuilder, TextMessageRole, TextMessages, TextModelBuilder,
};
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_quant::dequantize_rows;
use inference_quant::requantize::{
    DEFAULT_GPTQ_DAMP, Quantizer, RequantizePlan, requantize_source, writable_type,
};
use inference_tensor::op_matrix::{Case, Entry, Inputs, check_gaps, sweep_models};
use inference_tensor::quantized::cpu_exact;
use inference_tensor::quantized::gguf_file::Header;
use inference_tensor::{DType, Device, Tensor};

#[path = "../../support/llama_tiny_gguf.rs"]
mod llama_gguf;
#[path = "../../support/llama_tiny.rs"]
mod llama_support;
#[path = "../../support/muse_glimmer_tiny.rs"]
mod muse_glimmer;
#[path = "../../support/tiny_drafter.rs"]
mod tiny_drafter;
#[path = "../../support/tiny_eagle3.rs"]
mod tiny_eagle3;
#[path = "../../support/voxtral_tiny.rs"]
mod voxtral;

use super::{
    BASELINE_FACTOR, DECODE_FROM, check_matrix, device_name, exact_cpu, gap_list, held_to_limits,
    model_dtype, runtime, scores, updating_limits, write_limits,
};

const QUANT_HIDDEN: usize = 256;
const QUANT_INTERMEDIATE: usize = 256;
const QUANT_HEADS: usize = 4;
const QUANT_KV_HEADS: usize = 2;
const ADAPTER_NAME: &str = "qk-adapter";
const GGUF_FILE: &str = "tiny.gguf";
const PROMPT_TEXT: &str =
    "an EAGLE-3 or DFlash drafter reads target layers and drafts tokens in a block";
const DRAFT_MAX_LEN: usize = 8;
const TOPN_LOGPROBS: usize = 512;
const MIN_F32_TOL: f32 = 2e-3;
const MIN_F16_TOL: f32 = 2e-3;
const MIN_BF16_TOL: f32 = 1.5e-2;
const RATE_16K: u32 = 16_000;

fn quant_llama_checkpoint() -> anyhow::Result<tempfile::TempDir> {
    llama_support::tiny_llama_checkpoint_with(serde_json::json!({
        "hidden_size": QUANT_HIDDEN,
        "intermediate_size": QUANT_INTERMEDIATE,
        "num_attention_heads": QUANT_HEADS,
        "num_key_value_heads": QUANT_KV_HEADS,
    }))
}

fn convert_quant_gguf(checkpoint: &Path, quant_name: &str) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let source = HfGgufSource::open(
        checkpoint,
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some("default".to_string()),
        },
    )?;
    let ty = writable_type(quant_name)?;
    let plan = RequantizePlan {
        rules: vec![(regex::Regex::new(r"^blk\..*\.weight$")?, ty)],
        imatrix: None,
        quantizer: Quantizer::LlamaCpp,
        reuse: Vec::new(),
        only: None,
        gpu: None,
        hessians: None,
        hessian_weights_only: false,
        gptq_damp: DEFAULT_GPTQ_DAMP,
        report_hessians: None,
        checkpoint: None,
    };
    requantize_source(&source, &dir.path().join(GGUF_FILE), &plan, |_, _, _| {})?;
    Ok(dir)
}

// `checkpoint` as a GGUF of f32 tensors with the values the GGUF in `quantized` decodes to
fn decoded_gguf(
    checkpoint: &Path,
    quantized: &Path,
    quant_name: &str,
) -> anyhow::Result<tempfile::TempDir> {
    let ty = writable_type(quant_name)?;
    let dir = convert_quant_gguf(checkpoint, "f32")?;
    let mut from = File::open(quantized.join(GGUF_FILE))?;
    let mut to = File::options()
        .read(true)
        .write(true)
        .open(dir.path().join(GGUF_FILE))?;
    let (from_header, to_header) = (Header::read(&mut from)?, Header::read(&mut to)?);
    for (name, info) in &from_header.tensor_infos {
        if info.ggml_dtype != ty.id() {
            continue;
        }
        let (rows, cols) = info.shape.dims2()?;
        let row_bytes = ty
            .row_bytes(cols)
            .ok_or_else(|| anyhow::anyhow!("{name}: {cols} columns"))?;
        let mut blocks = vec![0u8; rows * row_bytes];
        from.seek(SeekFrom::Start(
            from_header.tensor_data_offset + info.offset,
        ))?;
        from.read_exact(&mut blocks)?;
        let values = dequantize_rows(ty, cols, &blocks)?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        to.seek(SeekFrom::Start(
            to_header.tensor_data_offset + to_header.tensor_infos[name].offset,
        ))?;
        to.write_all(&bytes)?;
    }
    Ok(dir)
}

fn write_control_vector(dir: &Path, hidden: usize) -> anyhow::Result<std::path::PathBuf> {
    let path = dir.join("steer.safetensors");
    let data: Vec<f32> = (0..hidden)
        .map(|i| ((i as f32) * 0.37).sin() * 0.4)
        .collect();
    let tensors = HashMap::from([("direction.1".to_string(), Tensor::new(data, &Device::Cpu)?)]);
    inference_tensor::safetensors::save(&tensors, &path)?;
    Ok(path)
}

async fn score_prefill_and_decode(model: &Model) -> anyhow::Result<Tensor> {
    let rows = [
        scores(model, None).await?,
        scores(model, Some(DECODE_FROM)).await?,
    ];
    let width = rows[0].len();
    anyhow::ensure!(
        rows[1].len() == width,
        "decode scored {} rows, prefill {width}",
        rows[1].len()
    );
    Ok(Tensor::from_vec(rows.concat(), (2, width), &Device::Cpu)?)
}

fn step0_centered_logprobs(resp: &ChatCompletionResponse) -> anyhow::Result<Vec<f32>> {
    let step = resp.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .and_then(|toks| toks.first())
        .ok_or_else(|| anyhow::anyhow!("missing step-0 logprobs"))?;
    let mut entries: Vec<(u32, f32)> = step
        .top_logprobs
        .iter()
        .map(|entry| (entry.token_id, entry.logprob))
        .collect();
    anyhow::ensure!(!entries.is_empty(), "empty top_logprobs");
    entries.sort_by_key(|&(tok, _)| tok);
    let mean = entries.iter().map(|&(_, lp)| lp).sum::<f32>() / entries.len() as f32;
    Ok(entries.into_iter().map(|(_, lp)| lp - mean).collect())
}

fn run_gguf(
    rt: &tokio::runtime::Runtime,
    gguf_dir: &Path,
    tok_dir: &Path,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    rt.block_on(async {
        let model = GgufModelBuilder::new(gguf_dir.to_string_lossy().to_string(), vec![GGUF_FILE])
            .with_tok_model_id(tok_dir.to_string_lossy().to_string())
            .with_dtype(dtype)
            .with_device(device)
            .with_logging()
            .build()
            .await?;
        score_prefill_and_decode(&model).await
    })
    .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))
}

fn run_isq(
    rt: &tokio::runtime::Runtime,
    ckpt_dir: &Path,
    isq: IsqType,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    rt.block_on(async {
        let model = TextModelBuilder::new(ckpt_dir.to_string_lossy().to_string())
            .with_dtype(dtype)
            .with_device(device)
            .with_isq(isq)
            .with_logging()
            .build()
            .await?;
        score_prefill_and_decode(&model).await
    })
    .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))
}

fn run_lora(
    rt: &tokio::runtime::Runtime,
    ckpt_dir: &Path,
    gguf_dir: Option<&Path>,
    adapter_dir: &Path,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    rt.block_on(async {
        let model = if let Some(gdir) = gguf_dir {
            GgufModelBuilder::new(gdir.to_string_lossy().to_string(), vec![GGUF_FILE])
                .with_tok_model_id(ckpt_dir.to_string_lossy().to_string())
                .with_dtype(dtype)
                .with_device(device)
                .with_lora_adapter(ADAPTER_NAME, adapter_dir.to_string_lossy().to_string())
                .with_logging()
                .build()
                .await?
        } else {
            LoraModelBuilder::from_text_model_builder(
                TextModelBuilder::new(ckpt_dir.to_string_lossy().to_string())
                    .with_dtype(dtype)
                    .with_device(device)
                    .with_logging(),
            )
            .with_adapter(ADAPTER_NAME, adapter_dir.to_string_lossy().to_string())
            .build()
            .await?
        };
        let req =
            RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, "hello"))
                .set_adapter(ADAPTER_NAME)
                .set_sampler_max_len(4)
                .set_sampler_topk(1)
                .return_logprobs(true)
                .set_sampler_topn_logprobs(TOPN_LOGPROBS);
        let resp = model.send_chat_request(req).await?;
        let row = step0_centered_logprobs(&resp)?;
        let n = row.len();
        anyhow::Ok(Tensor::from_vec(row, (1, n), &Device::Cpu)?)
    })
    .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))
}

fn run_control_vector(
    rt: &tokio::runtime::Runtime,
    ckpt_dir: &Path,
    vector_path: &Path,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    rt.block_on(async {
        let model = TextModelBuilder::new(ckpt_dir.to_string_lossy().to_string())
            .with_dtype(dtype)
            .with_device(device)
            .with_control_vector(vector_path.to_string_lossy().to_string(), 1.0)
            .with_logging()
            .build()
            .await?;
        score_prefill_and_decode(&model).await
    })
    .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))
}

enum DrafterKind {
    External {
        drafter: Arc<tempfile::TempDir>,
        multimodal: bool,
        n_predict: usize,
    },
    ExternalFile {
        _dir: Arc<tempfile::TempDir>,
        path: Arc<std::path::PathBuf>,
        n_predict: usize,
    },
    BuiltinMtp {
        n_predict: usize,
    },
}

fn run_drafter(
    rt: &tokio::runtime::Runtime,
    ckpt_dir: &Path,
    kind: &DrafterKind,
    plain_only: bool,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let is_ref = i.is_reference();
    let use_drafter = !is_ref && !plain_only;
    let (device, dtype) = if is_ref {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    rt.block_on(async {
        let multimodal = matches!(
            kind,
            DrafterKind::External {
                multimodal: true,
                ..
            }
        );
        let model = if multimodal {
            let mut b = MultimodalModelBuilder::new(ckpt_dir.to_string_lossy().to_string())
                .with_dtype(dtype)
                .with_device(device)
                .with_logging();
            if use_drafter {
                b = b.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
                if let DrafterKind::External {
                    drafter, n_predict, ..
                } = kind
                {
                    b = b.with_mtp_model(
                        drafter.path().to_string_lossy().to_string(),
                        Some(*n_predict),
                    );
                }
            }
            b.build().await?
        } else {
            let mut b = TextModelBuilder::new(ckpt_dir.to_string_lossy().to_string())
                .with_dtype(dtype)
                .with_device(device)
                .with_logging();
            if use_drafter {
                b = b.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
                match kind {
                    DrafterKind::External {
                        drafter, n_predict, ..
                    } => {
                        b = b.with_mtp_model(
                            drafter.path().to_string_lossy().to_string(),
                            Some(*n_predict),
                        );
                    }
                    DrafterKind::ExternalFile {
                        path, n_predict, ..
                    } => {
                        b = b.with_mtp_model(path.to_string_lossy().to_string(), Some(*n_predict));
                    }
                    DrafterKind::BuiltinMtp { n_predict } => {
                        b = b.with_builtin_mtp(Some(*n_predict));
                    }
                }
            }
            b.build().await?
        };
        let req = RequestBuilder::from(
            TextMessages::new().add_message(TextMessageRole::User, PROMPT_TEXT),
        )
        .set_sampler_max_len(DRAFT_MAX_LEN)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(TOPN_LOGPROBS);
        let resp = model.send_chat_request(req).await?;
        if use_drafter {
            let drafts: usize = model
                .speculative_stats()?
                .data
                .iter()
                .map(|m| m.drafts)
                .sum();
            anyhow::ensure!(drafts > 0, "drafter never drafted on {device}");
        }
        let row = step0_centered_logprobs(&resp)?;
        let n = row.len();
        Ok(Tensor::from_vec(row, (1, n), &Device::Cpu)?)
    })
    .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))
}

fn run_text_arch(
    rt: &tokio::runtime::Runtime,
    ckpt_dir: &Path,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    rt.block_on(async {
        let model = TextModelBuilder::new(ckpt_dir.to_string_lossy().to_string())
            .with_dtype(dtype)
            .with_device(device)
            .with_prefix_cache_n(None)
            .with_load_recipes(false)
            .with_logging()
            .build()
            .await?;
        score_prefill_and_decode(&model).await
    })
    .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))
}

fn run_nemotron_omni(
    rt: &tokio::runtime::Runtime,
    ckpt_dir: &Path,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    rt.block_on(async {
        let model = MultimodalModelBuilder::new(ckpt_dir.to_string_lossy().to_string())
            .with_dtype(dtype)
            .with_device(device)
            .with_logging()
            .build()
            .await?;
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(40, 40, |x, y| {
            image::Rgb([(x * 5) as u8, (y * 8) as u8, ((x + y) * 3) as u8])
        }));
        let pcm: Vec<f32> = (0..8_000)
            .map(|k| (2.0 * std::f32::consts::PI * 440.0 * k as f32 / RATE_16K as f32).sin() * 0.3)
            .collect();
        let audio = AudioInput {
            samples: pcm,
            sample_rate: RATE_16K,
            channels: 1,
        };
        let messages = MultimodalMessages::new().add_multimodal_message(
            TextMessageRole::User,
            "Describe it.",
            MessageMedia {
                images: vec![img],
                audios: vec![audio],
                videos: Vec::new(),
            },
        );
        let req = RequestBuilder::from(messages)
            .set_sampler_max_len(2)
            .set_sampler_topk(1)
            .return_logprobs(true)
            .set_sampler_topn_logprobs(TOPN_LOGPROBS);
        let resp = model.send_chat_request(req).await?;
        let row = step0_centered_logprobs(&resp)?;
        let n = row.len();
        anyhow::Ok(Tensor::from_vec(row, (1, n), &Device::Cpu)?)
    })
    .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))
}

fn run_voxtral_realtime(
    rt: &tokio::runtime::Runtime,
    ckpt_dir: &Path,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    rt.block_on(async {
        let model = MultimodalModelBuilder::new(ckpt_dir.to_string_lossy().to_string())
            .with_dtype(dtype)
            .with_device(device)
            .with_logging()
            .build()
            .await?;
        let pcm: Vec<f32> = (0..(2 * RATE_16K as usize))
            .map(|k| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * k as f32 / RATE_16K as f32).sin())
            .collect();
        let clip = AudioInput {
            samples: pcm,
            sample_rate: RATE_16K,
            channels: 1,
        };
        let req = RequestBuilder::from(MultimodalMessages::new().add_audio_message(
            TextMessageRole::User,
            "Hi",
            vec![clip],
        ))
        .set_sampler_max_len(2)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(TOPN_LOGPROBS);
        let resp = model.send_chat_request(req).await?;
        let row = step0_centered_logprobs(&resp)?;
        let n = row.len();
        anyhow::Ok(Tensor::from_vec(row, (1, n), &Device::Cpu)?)
    })
    .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))
}

fn cases(rt: &Arc<tokio::runtime::Runtime>, device: &Device) -> Vec<Case> {
    let mut out = Vec::new();

    // 1. Quantized GGUF & ISQ whole models (256-wide Llama so 256-element quant blocks work)
    let quant_ckpt = Arc::new(quant_llama_checkpoint().expect("tiny 256-wide llama"));
    for (name, quant) in [
        ("gguf_llama_q8_0", "q8_0"),
        ("gguf_llama_q4_k", "q4_k"),
        ("gguf_llama_q6_k", "q6_k"),
        ("gguf_llama_iq4_xs", "iq4_xs"),
        ("gguf_llama_iq4_kt", "iq4_kt"),
        ("gguf_llama_mxfp4", "mxfp4"),
        ("gguf_llama_nvfp4", "nvfp4"),
    ] {
        let gdir = Arc::new(
            convert_quant_gguf(quant_ckpt.path(), quant)
                .unwrap_or_else(|e| panic!("converting {name}: {e:#}")),
        );
        // the CPU rounds activations to int8 for these types; Metal and the exact path do not: decode them for theirs
        let reference_dir = if device.is_metal() || cpu_exact() {
            let decoded = decoded_gguf(quant_ckpt.path(), gdir.path(), quant);
            Arc::new(decoded.unwrap_or_else(|e| panic!("decoding {name}: {e:#}")))
        } else {
            Arc::clone(&gdir)
        };
        let tdir = Arc::clone(&quant_ckpt);
        let rt = Arc::clone(rt);
        let case = Case::new(name, move |i| {
            let decoded = i.is_reference() || i.device().is_cpu() && !cpu_exact();
            let gguf = if decoded { &reference_dir } else { &gdir };
            run_gguf(&rt, gguf.path(), tdir.path(), i)
        })
        .fixed_reference();
        // the exact path's F32 run reads the quantized file, its reference the decoded one
        out.push(if cpu_exact() {
            case.clone().share_reference_from(&case)
        } else {
            case
        });
    }
    for (name, isq) in [
        ("isq_llama_q8_0", IsqType::Q8_0),
        ("isq_llama_q4_k", IsqType::Q4K),
    ] {
        let dir = Arc::clone(&quant_ckpt);
        let rt = Arc::clone(rt);
        out.push(Case::new(name, move |i| run_isq(&rt, dir.path(), isq, i)).fixed_reference());
    }

    // 2. LoRA & Control Vectors
    let tiny_llama = Arc::new(llama_support::tiny_llama_checkpoint().expect("tiny llama"));
    let lora_adapter = Arc::new(tempfile::tempdir().expect("lora tempdir"));
    crate::gguf_lora_tiny::write_qk_adapter(lora_adapter.path()).expect("lora adapter");
    let lora_gguf = Arc::new(tempfile::tempdir().expect("lora gguf tempdir"));
    llama_gguf::write_tiny_gguf(tiny_llama.path(), &lora_gguf.path().join(GGUF_FILE), &[])
        .expect("tiny llama gguf");
    {
        let ckpt = Arc::clone(&tiny_llama);
        let ad = Arc::clone(&lora_adapter);
        let rt = Arc::clone(rt);
        out.push(
            Case::new("lora_llama", move |i| {
                run_lora(&rt, ckpt.path(), None, ad.path(), i)
            })
            .fixed_reference(),
        );
    }
    {
        let ckpt = Arc::clone(&tiny_llama);
        let gdir = Arc::clone(&lora_gguf);
        let ad = Arc::clone(&lora_adapter);
        let rt = Arc::clone(rt);
        out.push(
            Case::new("lora_llama_gguf", move |i| {
                run_lora(&rt, ckpt.path(), Some(gdir.path()), ad.path(), i)
            })
            .fixed_reference(),
        );
    }
    let cv_dir = Arc::new(tempfile::tempdir().expect("cv tempdir"));
    let cv_path = Arc::new(write_control_vector(cv_dir.path(), 32).expect("control vector"));
    {
        let ckpt = Arc::clone(&tiny_llama);
        let _keep = Arc::clone(&cv_dir);
        let path = Arc::clone(&cv_path);
        let rt = Arc::clone(rt);
        out.push(
            Case::new("control_vector_llama", move |i| {
                let _ = &_keep;
                run_control_vector(&rt, ckpt.path(), &path, i)
            })
            .fixed_reference(),
        );
    }

    // 3. Remaining unswept architectures
    let text_archs: Vec<(&'static str, anyhow::Result<tempfile::TempDir>)> = vec![
        (
            "mamba2",
            crate::mamba_tiny::checkpoint(crate::mamba_tiny::Kind::Mamba2),
        ),
        (
            "falcon_mamba",
            crate::mamba_tiny::checkpoint(crate::mamba_tiny::Kind::FalconMamba),
        ),
        (
            "jamba",
            crate::mamba_tiny::checkpoint(crate::mamba_tiny::Kind::Jamba),
        ),
        (
            "granite_moe",
            crate::granite_tiny::tiny_granite_moe_shared(),
        ),
        ("olmoe", crate::olmo_tiny::tiny_olmoe()),
        ("inkling2", crate::inkling2_tiny::checkpoint()),
    ];
    for (name, dir) in text_archs {
        let dir = Arc::new(dir.unwrap_or_else(|e| panic!("building {name}: {e:#}")));
        let rt = Arc::clone(rt);
        out.push(Case::new(name, move |i| run_text_arch(&rt, dir.path(), i)).fixed_reference());
    }
    let omni_dir = Arc::new(crate::nemotron_omni_tiny::checkpoint().expect("tiny nemotron omni"));
    {
        let rt = Arc::clone(rt);
        out.push(
            Case::new("nemotron_omni", move |i| {
                run_nemotron_omni(&rt, omni_dir.path(), i)
            })
            .fixed_reference(),
        );
    }
    let voxtral_dir = Arc::new(voxtral::consolidated_checkpoint().expect("tiny voxtral realtime"));
    {
        let rt = Arc::clone(rt);
        out.push(
            Case::new("voxtral_realtime", move |i| {
                run_voxtral_realtime(&rt, voxtral_dir.path(), i)
            })
            .fixed_reference(),
        );
    }

    out
}

fn drafter_case_pairs(rt: &Arc<tokio::runtime::Runtime>) -> (Vec<Case>, Vec<Case>) {
    let mut plain_out = Vec::new();
    let mut drafter_out = Vec::new();
    let mut push = |name: &'static str, ckpt: Arc<tempfile::TempDir>, kind: DrafterKind| {
        let kind = Arc::new(kind);
        let (rt_p, ckpt_p, kind_p) = (Arc::clone(rt), Arc::clone(&ckpt), Arc::clone(&kind));
        let plain = Case::new(name, move |i| {
            run_drafter(&rt_p, ckpt_p.path(), &kind_p, true, i)
        })
        .fixed_reference();
        let rt_d = Arc::clone(rt);
        let drafter = Case::new(name, move |i| {
            run_drafter(&rt_d, ckpt.path(), &kind, false, i)
        })
        .share_reference_from(&plain);
        plain_out.push(plain);
        drafter_out.push(drafter);
    };

    let eagle_target = Arc::new(
        llama_support::tiny_llama_checkpoint_with(serde_json::json!({ "num_hidden_layers": 4 }))
            .expect("4-layer tiny llama"),
    );
    let eagle_shape = tiny_eagle3::Eagle3Shape {
        hidden: 32,
        heads: 2,
        kv_heads: 1,
        head_dim: 16,
        intermediate: 64,
        vocab: 266,
        draft_vocab: 64,
        tap_layer_ids: [1, 2, 4],
        eagle31: false,
    };
    let eagle_drafter = Arc::new(tiny_eagle3::tiny_eagle3(&eagle_shape).expect("tiny eagle3"));
    let eagle_gguf_file = Arc::new(
        tiny_eagle3::tiny_eagle3_gguf(&eagle_shape, eagle_drafter.path()).expect("eagle3 gguf"),
    );
    push(
        "eagle3_llama",
        Arc::clone(&eagle_target),
        DrafterKind::External {
            drafter: Arc::clone(&eagle_drafter),
            multimodal: false,
            n_predict: 2,
        },
    );
    {
        let dir = Arc::new(tempfile::tempdir().expect("eagle3 gguf holder"));
        let dst = Arc::new(dir.path().join("eagle3.gguf"));
        std::fs::copy(eagle_gguf_file.path(), &*dst).expect("copy eagle3 gguf");
        push(
            "eagle3_llama_gguf",
            eagle_target,
            DrafterKind::ExternalFile {
                _dir: dir,
                path: dst,
                n_predict: 2,
            },
        );
    }
    let qwen_mtp_ckpt =
        Arc::new(crate::qwen3_5_text_tiny::tiny_qwen3_5_text(64, true).expect("tiny qwen3_5 mtp"));
    push(
        "qwen3_5_builtin_mtp",
        qwen_mtp_ckpt,
        DrafterKind::BuiltinMtp { n_predict: 2 },
    );
    let qwen_ckpt =
        Arc::new(crate::qwen3_5_text_tiny::tiny_qwen3_5_text(64, false).expect("tiny qwen3_5"));
    let qwen_target = tiny_drafter::DrafterTarget {
        hidden: 64,
        vocab: 266,
        taps: &[1, 3],
    };
    let dflash_drafter = Arc::new(
        tiny_drafter::tiny_drafter(
            &qwen_target,
            serde_json::json!({
                "architectures": ["DFlashDraftModel"],
                "block_size": 4,
                "layer_types": ["sliding_attention"],
                "sliding_window": 32,
            }),
            None,
        )
        .expect("tiny dflash"),
    );
    push(
        "dflash_qwen3_5",
        Arc::clone(&qwen_ckpt),
        DrafterKind::External {
            drafter: dflash_drafter,
            multimodal: false,
            n_predict: 2,
        },
    );
    let dspine_drafter = Arc::new(
        tiny_drafter::tiny_dspine(
            &qwen_target,
            serde_json::json!({
                "block_size": 4,
                "layer_types": ["sliding_attention", "sliding_attention"],
                "sliding_window": 32,
            }),
        )
        .expect("tiny dspine"),
    );
    push(
        "dspine_qwen3_5",
        qwen_ckpt,
        DrafterKind::External {
            drafter: dspine_drafter,
            multimodal: false,
            n_predict: 3,
        },
    );
    let glimmer_ckpt = Arc::new(muse_glimmer::tiny_muse_glimmer().expect("tiny muse glimmer"));
    let glimmer_target = tiny_drafter::DrafterTarget {
        hidden: muse_glimmer::HIDDEN,
        vocab: muse_glimmer::VOCAB,
        taps: &[1, muse_glimmer::TEXT_LAYERS - 1],
    };
    let dflash2_drafter = Arc::new(
        tiny_drafter::tiny_dflash2(
            &glimmer_target,
            serde_json::json!({
                "block_size": 4,
                "layer_types": ["sliding_attention"],
                "sliding_window": 32,
            }),
        )
        .expect("tiny dflash2"),
    );
    push(
        "dflash2_glimmer",
        glimmer_ckpt,
        DrafterKind::External {
            drafter: dflash2_drafter,
            multimodal: true,
            n_predict: 3,
        },
    );
    (plain_out, drafter_out)
}

fn with_baseline(cases: Vec<Case>, baseline: &[Entry]) -> Vec<Case> {
    let cpu = |case: &str, dtype: DType| {
        baseline
            .iter()
            .find(|e| e.case == case && e.dtype == Some(dtype))
            .and_then(|e| e.measured)
    };
    cases
        .into_iter()
        .map(|mut case| {
            for (dtype, floor) in [
                (DType::F32, MIN_F32_TOL),
                (DType::BF16, MIN_BF16_TOL),
                (DType::F16, MIN_F16_TOL),
            ] {
                let from = if dtype == DType::F32 {
                    DType::F16
                } else {
                    dtype
                };
                let tol =
                    cpu(&case.name, from).map_or(floor, |err| (BASELINE_FACTOR * err).max(floor));
                case = case.with_dtype_tolerance(dtype, tol);
            }
            case
        })
        .collect()
}

fn check(device: &Device, backend: &str) {
    let rt = runtime();
    let extras = || {
        check_matrix(
            device,
            cases(&rt, device),
            with_baseline,
            "extras",
            &format!("{backend}-extras"),
        );
        Ok(())
    };
    let drafters = || {
        if inference_nn::utils::paged_attn_supported_on(device) {
            check_drafters(device, backend, &rt);
        }
        Ok(())
    };
    // a list that differs does not keep the next one's cases from running
    inference_tensor::gpu_cases::run(&[("extras", &extras), ("drafters", &drafters)]);
}

fn check_drafters(device: &Device, backend: &str, rt: &Arc<tokio::runtime::Runtime>) {
    let (plain_cases, drafter_cases) = drafter_case_pairs(rt);
    let drafters = if updating_limits() {
        let drafter_baseline = sweep_models(&Device::Cpu, &plain_cases);
        let drafters = with_baseline(drafter_cases, &drafter_baseline);
        write_limits(&drafters, "drafters");
        drafters
    } else {
        held_to_limits(
            device,
            drafter_cases,
            with_baseline,
            "drafters",
            str::to_string,
        )
    };
    check_gaps(
        &sweep_models(device, &drafters),
        &gap_list(&format!("{backend}-drafters")),
    );
}

#[test]
fn cpu_extras_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[test]
fn exact_cpu_extras_matrix_matches_its_gap_list() {
    exact_cpu();
    check(&Device::Cpu, "cpu-exact");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_extras_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check(&device, "cuda");
}

#[cfg(feature = "metal")]
#[test]
fn metal_extras_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check(&device, "metal");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_extras_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check(&device, &format!("vulkan-{vendor}"));
}
