//! Tiny synthetic tests for GLM-4V / GLM-4.6V-Flash (`Glm4vForConditionalGeneration`),
//! GLM-OCR (`GlmOcrForConditionalGeneration`), and GLM-4.5V / GLM-4.6V
//! (`Glm4vMoeForConditionalGeneration`). Covers official `transformers` F32 parity, CPU eager/paged,
//! encoder cache, pixel sensitivity, mixed-media batches, native GGUF round-trips without a base
//! config JSON (including standalone text-only M-RoPE `glm4`), CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use inference::{
    GgufModelBuilder, ModelDType, MultimodalMessages, MultimodalModelBuilder,
    PagedAttentionMetaBuilder, RequestBuilder, TextMessageRole, VideoInput,
};
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_models_deepseek::glm4v::Glm4vSpecificArgs;
use inference_models_deepseek::glm4v::{Glm4vConfig, Glm4vModel, Glm4vMoeConfig, Glm4vMoeModel};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::model::{ModelForwardContext, MultimodalModel, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::requantize::{
    DEFAULT_GPTQ_DAMP, Quantizer, RequantizePlan, requantize_source,
};
use inference_tensor::{
    DType, Device, Tensor,
    quantized::{
        GgmlDType, QTensor,
        gguf_file::{self, Value as GgufValue},
    },
};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

const BASE_TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);

const SPECIAL_TOKENS: [&str; 6] = [
    "<|begin_of_image|>",
    "<|image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|video|>",
    "<|end_of_video|>",
];
const FIRST_SPECIAL_ID: usize = 266;
const IMAGE_START_ID: usize = FIRST_SPECIAL_ID;
const IMAGE_TOKEN_ID: usize = FIRST_SPECIAL_ID + 1;
const IMAGE_END_ID: usize = FIRST_SPECIAL_ID + 2;
const VIDEO_START_ID: usize = FIRST_SPECIAL_ID + 3;
const VIDEO_TOKEN_ID: usize = FIRST_SPECIAL_ID + 4;
const VIDEO_END_ID: usize = FIRST_SPECIAL_ID + 5;
const VOCAB: usize = FIRST_SPECIAL_ID + SPECIAL_TOKENS.len();

const OPENAI_CLIP_MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const OPENAI_CLIP_STD: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

const V_PATCH: usize = 4;
const V_TEMPORAL: usize = 2;
const V_MERGE: usize = 2;
const V_HIDDEN: usize = 32;
const V_HEADS: usize = 4;
const V_DEPTH: usize = 2;
const V_POS_SIDE: usize = 4;
const V_IMAGE_SIZE: usize = V_POS_SIDE * V_PATCH;
const MERGER_INTER: usize = 64;
const PARITY_IMG_SIZE: u32 = 16;
const IMG_SIZE: u32 = 80;

// Text geometry shared across tiny checkpoints: rotary_dim = 16 (or 32 for GLM-OCR full RoPE).
const T_HIDDEN: usize = 64;
const T_INTER: usize = 96;
const T_LAYERS: usize = 2;
const T_HEADS: usize = 2;
const T_KV_HEADS: usize = 1;
const T_HEAD_DIM: usize = 32;
const OCR_HEADS: usize = 4;
const OCR_KV_HEADS: usize = 2;
const MAX_POS: usize = 512;

// MoE geometry: layer 0 dense, layer 1 MoE.
const MOE_INTER: usize = 32;
const MOE_EXPERTS: usize = 4;
const MOE_SHARED: usize = 1;
const MOE_TOPK: usize = 2;

const WEIGHT_STD: f32 = 0.08;
const MAX_LEN: usize = 4;
// Default CPU F16 KV cache rounding reaches ~1.1e-3 (~1.5e-6 with INFERENCE_RS_CPU_KV_F32=1).
const PARITY_TOL: f32 = 2e-3;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

fn float_plan() -> RequantizePlan {
    RequantizePlan {
        rules: Vec::new(),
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
    }
}

fn rand_tensor(rng: &mut StdRng, shape: &[usize], std_dev: f32) -> anyhow::Result<Tensor> {
    let normal = Normal::new(0f32, std_dev)?;
    let count = shape.iter().product::<usize>();
    let data = (0..count).map(|_| normal.sample(rng)).collect::<Vec<_>>();
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?)
}

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    Ok((rand_tensor(rng, shape, 0.08)? + 1.0)?)
}

fn synthetic_image(w: u32, h: u32, seed: u8) -> image::DynamicImage {
    let mut img = image::RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let r = (x.wrapping_mul(17).wrapping_add(y.wrapping_mul(31)) as u8).wrapping_add(seed);
            let g = (x.wrapping_mul(29).wrapping_add(y.wrapping_mul(13)) as u8)
                .wrapping_add(seed.wrapping_mul(3));
            let b = (x.wrapping_mul(7).wrapping_add(y.wrapping_mul(43)) as u8)
                .wrapping_add(seed.wrapping_mul(5));
            img.put_pixel(x, y, image::Rgb([r, g, b]));
        }
    }
    image::DynamicImage::ImageRgb8(img)
}

fn normalize_and_patchify(frames: &[&image::DynamicImage]) -> anyhow::Result<Tensor> {
    let w = frames[0].width() as usize;
    let h = frames[0].height() as usize;
    let hw = h * w;
    let mut frames_chw = Vec::with_capacity(frames.len());
    for img in frames {
        let rgb = img.to_rgb8();
        let mut chw = vec![0f32; 3 * hw];
        for y in 0..h {
            for x in 0..w {
                let px = rgb.get_pixel(x as u32, y as u32).0;
                let idx = y * w + x;
                for c in 0..3 {
                    let v = f64::from(px[c]) / 255.0;
                    chw[c * hw + idx] = ((v - OPENAI_CLIP_MEAN[c]) / OPENAI_CLIP_STD[c]) as f32;
                }
            }
        }
        frames_chw.push(chw);
    }
    let grid_t = frames_chw.len() / V_TEMPORAL;
    let gh = h / V_PATCH;
    let gw = w / V_PATCH;
    let patch_dim = 3 * V_TEMPORAL * V_PATCH * V_PATCH;
    let mut out = Vec::with_capacity(grid_t * gh * gw * patch_dim);
    for t in 0..grid_t {
        for hb in 0..(gh / V_MERGE) {
            for wb in 0..(gw / V_MERGE) {
                for mh in 0..V_MERGE {
                    for mw in 0..V_MERGE {
                        let pr = hb * V_MERGE + mh;
                        let pc = wb * V_MERGE + mw;
                        for c in 0..3 {
                            for dt in 0..V_TEMPORAL {
                                for py in 0..V_PATCH {
                                    let y = pr * V_PATCH + py;
                                    let row = c * hw + y * w + pc * V_PATCH;
                                    out.extend_from_slice(
                                        &frames_chw[t * V_TEMPORAL + dt][row..row + V_PATCH],
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Tensor::from_vec(
        out,
        (grid_t * gh * gw, patch_dim),
        &Device::Cpu,
    )?)
}

fn write_tokenizer(dir: &Path, processor_class: &str) -> anyhow::Result<()> {
    let mut tok: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(BASE_TOKENIZER)?)?;
    let existing_added: Vec<(String, usize)> = tok["added_tokens"]
        .as_array()
        .expect("added_tokens array")
        .iter()
        .filter_map(|t| {
            Some((
                t.get("content")?.as_str()?.to_string(),
                t.get("id")?.as_u64()? as usize,
            ))
        })
        .collect();
    {
        let added = tok["added_tokens"]
            .as_array_mut()
            .expect("added_tokens array");
        for (offset, content) in SPECIAL_TOKENS.iter().enumerate() {
            added.push(serde_json::json!({
                "id": FIRST_SPECIAL_ID + offset,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
    }
    {
        let vocab = tok["model"]["vocab"]
            .as_object_mut()
            .expect("model.vocab object");
        for (content, id) in existing_added {
            vocab
                .entry(content)
                .or_insert_with(|| serde_json::json!(id));
        }
        for (offset, content) in SPECIAL_TOKENS.iter().enumerate() {
            vocab.insert(
                (*content).to_string(),
                serde_json::json!(FIRST_SPECIAL_ID + offset),
            );
        }
    }
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok)?)?;
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>"
        })
        .to_string(),
    )?;
    let pre = serde_json::json!({
        "patch_size": V_PATCH,
        "merge_size": V_MERGE,
        "temporal_patch_size": V_TEMPORAL,
        "size": {
            "shortest_edge": 12_544,
            "longest_edge": 9_633_792
        },
        "image_mean": OPENAI_CLIP_MEAN,
        "image_std": OPENAI_CLIP_STD,
        "processor_class": processor_class
    });
    let vid_pre = serde_json::json!({
        "patch_size": V_PATCH,
        "merge_size": V_MERGE,
        "temporal_patch_size": V_TEMPORAL,
        "size": {
            "shortest_edge": 12_544,
            "longest_edge": 47_040_000
        },
        "image_mean": OPENAI_CLIP_MEAN,
        "image_std": OPENAI_CLIP_STD,
        "processor_class": processor_class
    });
    std::fs::write(
        dir.join("preprocessor_config.json"),
        serde_json::to_string(&pre)?,
    )?;
    std::fs::write(
        dir.join("video_preprocessor_config.json"),
        serde_json::to_string(&vid_pre)?,
    )?;
    Ok(())
}

fn insert_vision(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    is_glm_ocr: bool,
) -> anyhow::Result<()> {
    let v_head_dim = V_HIDDEN / V_HEADS;
    let mlp_inter = if is_glm_ocr { MERGER_INTER } else { T_HIDDEN };
    let proj_inter = if is_glm_ocr {
        T_HIDDEN * 3
    } else {
        MERGER_INTER
    };
    let attn_bias = is_glm_ocr;
    let proj_bias = is_glm_ocr;
    let mlp_bias = is_glm_ocr;

    weights.insert(
        "model.visual.patch_embed.proj.weight".into(),
        rand_tensor(
            rng,
            &[V_HIDDEN, 3, V_TEMPORAL, V_PATCH, V_PATCH],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        "model.visual.patch_embed.proj.bias".into(),
        rand_tensor(rng, &[V_HIDDEN], WEIGHT_STD)?,
    );
    if !is_glm_ocr {
        weights.insert(
            "model.visual.post_conv_layernorm.weight".into(),
            near_one(rng, &[V_HIDDEN])?,
        );
        weights.insert(
            "model.visual.embeddings.position_embedding.weight".into(),
            rand_tensor(rng, &[V_POS_SIDE * V_POS_SIDE, V_HIDDEN], WEIGHT_STD)?,
        );
    }
    for i in 0..V_DEPTH {
        let p = format!("model.visual.blocks.{i}");
        weights.insert(format!("{p}.norm1.weight"), near_one(rng, &[V_HIDDEN])?);
        weights.insert(format!("{p}.norm2.weight"), near_one(rng, &[V_HIDDEN])?);
        weights.insert(
            format!("{p}.attn.qkv.weight"),
            rand_tensor(rng, &[3 * V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        if attn_bias {
            weights.insert(
                format!("{p}.attn.qkv.bias"),
                rand_tensor(rng, &[3 * V_HIDDEN], 0.02)?,
            );
        }
        if is_glm_ocr {
            weights.insert(
                format!("{p}.attn.q_norm.weight"),
                near_one(rng, &[v_head_dim])?,
            );
            weights.insert(
                format!("{p}.attn.k_norm.weight"),
                near_one(rng, &[v_head_dim])?,
            );
        }
        weights.insert(
            format!("{p}.attn.proj.weight"),
            rand_tensor(rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        if proj_bias {
            weights.insert(
                format!("{p}.attn.proj.bias"),
                rand_tensor(rng, &[V_HIDDEN], 0.02)?,
            );
        }
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            rand_tensor(rng, &[mlp_inter, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            rand_tensor(rng, &[mlp_inter, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            rand_tensor(rng, &[V_HIDDEN, mlp_inter], WEIGHT_STD)?,
        );
        if mlp_bias {
            weights.insert(
                format!("{p}.mlp.gate_proj.bias"),
                rand_tensor(rng, &[mlp_inter], 0.02)?,
            );
            weights.insert(
                format!("{p}.mlp.up_proj.bias"),
                rand_tensor(rng, &[mlp_inter], 0.02)?,
            );
            weights.insert(
                format!("{p}.mlp.down_proj.bias"),
                rand_tensor(rng, &[V_HIDDEN], 0.02)?,
            );
        }
    }
    weights.insert(
        "model.visual.post_layernorm.weight".into(),
        near_one(rng, &[V_HIDDEN])?,
    );
    weights.insert(
        "model.visual.downsample.weight".into(),
        rand_tensor(rng, &[T_HIDDEN, V_HIDDEN, V_MERGE, V_MERGE], WEIGHT_STD)?,
    );
    weights.insert(
        "model.visual.downsample.bias".into(),
        rand_tensor(rng, &[T_HIDDEN], 0.02)?,
    );
    weights.insert(
        "model.visual.merger.proj.weight".into(),
        rand_tensor(rng, &[T_HIDDEN, T_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "model.visual.merger.post_projection_norm.weight".into(),
        near_one(rng, &[T_HIDDEN])?,
    );
    weights.insert(
        "model.visual.merger.post_projection_norm.bias".into(),
        rand_tensor(rng, &[T_HIDDEN], 0.02)?,
    );
    weights.insert(
        "model.visual.merger.gate_proj.weight".into(),
        rand_tensor(rng, &[proj_inter, T_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "model.visual.merger.up_proj.weight".into(),
        rand_tensor(rng, &[proj_inter, T_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "model.visual.merger.down_proj.weight".into(),
        rand_tensor(rng, &[T_HIDDEN, proj_inter], WEIGHT_STD)?,
    );
    Ok(())
}

fn insert_dense_glm4_layer(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    layer: usize,
    heads: usize,
    kv_heads: usize,
    qkv_bias: bool,
) -> anyhow::Result<()> {
    let p = format!("model.language_model.layers.{layer}");
    let q_dim = heads * T_HEAD_DIM;
    let kv_dim = kv_heads * T_HEAD_DIM;
    weights.insert(
        format!("{p}.input_layernorm.weight"),
        near_one(rng, &[T_HIDDEN])?,
    );
    weights.insert(
        format!("{p}.post_self_attn_layernorm.weight"),
        near_one(rng, &[T_HIDDEN])?,
    );
    weights.insert(
        format!("{p}.post_attention_layernorm.weight"),
        near_one(rng, &[T_HIDDEN])?,
    );
    weights.insert(
        format!("{p}.post_mlp_layernorm.weight"),
        near_one(rng, &[T_HIDDEN])?,
    );
    weights.insert(
        format!("{p}.self_attn.q_proj.weight"),
        rand_tensor(rng, &[q_dim, T_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.self_attn.k_proj.weight"),
        rand_tensor(rng, &[kv_dim, T_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.self_attn.v_proj.weight"),
        rand_tensor(rng, &[kv_dim, T_HIDDEN], WEIGHT_STD)?,
    );
    if qkv_bias {
        weights.insert(
            format!("{p}.self_attn.q_proj.bias"),
            rand_tensor(rng, &[q_dim], 0.02)?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.bias"),
            rand_tensor(rng, &[kv_dim], 0.02)?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.bias"),
            rand_tensor(rng, &[kv_dim], 0.02)?,
        );
    }
    weights.insert(
        format!("{p}.self_attn.o_proj.weight"),
        rand_tensor(rng, &[T_HIDDEN, q_dim], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.mlp.gate_up_proj.weight"),
        rand_tensor(rng, &[2 * T_INTER, T_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.mlp.down_proj.weight"),
        rand_tensor(rng, &[T_HIDDEN, T_INTER], WEIGHT_STD)?,
    );
    Ok(())
}

fn build_tiny_glm4v(
    is_glm_ocr: bool,
    seed: u64,
) -> anyhow::Result<(tempfile::TempDir, HashMap<String, Tensor>, String)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut weights = HashMap::new();
    let qkv_bias = !is_glm_ocr;
    let (heads, kv_heads) = if is_glm_ocr {
        (OCR_HEADS, OCR_KV_HEADS)
    } else {
        (T_HEADS, T_KV_HEADS)
    };
    let partial = if is_glm_ocr { 1.0f64 } else { 0.5f64 };
    let mrope_section = if is_glm_ocr {
        [4usize, 6, 6]
    } else {
        [2usize, 3, 3]
    };

    weights.insert(
        "model.language_model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], 0.1)?,
    );
    for l in 0..T_LAYERS {
        insert_dense_glm4_layer(&mut rng, &mut weights, l, heads, kv_heads, qkv_bias)?;
    }
    if is_glm_ocr {
        insert_dense_glm4_layer(&mut rng, &mut weights, T_LAYERS, heads, kv_heads, qkv_bias)?;
        let mtp = format!("model.language_model.layers.{T_LAYERS}");
        weights.insert(
            format!("{mtp}.eh_proj.weight"),
            rand_tensor(&mut rng, &[T_HIDDEN, 2 * T_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{mtp}.embed_tokens.weight"),
            rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], 0.1)?,
        );
        weights.insert(
            format!("{mtp}.enorm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
        weights.insert(
            format!("{mtp}.hnorm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
        weights.insert(
            format!("{mtp}.shared_head.head.weight"),
            rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{mtp}.shared_head.norm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
    }
    weights.insert(
        "model.language_model.norm.weight".into(),
        near_one(&mut rng, &[T_HIDDEN])?,
    );
    weights.insert(
        "lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], WEIGHT_STD)?,
    );
    insert_vision(&mut rng, &mut weights, is_glm_ocr)?;

    let (arch, model_type, text_model_type, proc_cls, rope_theta) = if is_glm_ocr {
        (
            "GlmOcrForConditionalGeneration",
            "glm_ocr",
            "glm_ocr_text",
            "Glm46VProcessor",
            10_000.0,
        )
    } else {
        (
            "Glm4vForConditionalGeneration",
            "glm4v",
            "glm4v_text",
            "Glm4vProcessor",
            10_000.0,
        )
    };
    let mut text_cfg = serde_json::json!({
        "model_type": text_model_type,
        "vocab_size": VOCAB,
        "hidden_size": T_HIDDEN,
        "intermediate_size": T_INTER,
        "num_hidden_layers": T_LAYERS,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": T_HEAD_DIM,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": MAX_POS,
        "attention_bias": qkv_bias,
        "tie_word_embeddings": false,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": rope_theta,
            "partial_rotary_factor": partial,
            "mrope_section": mrope_section
        }
    });
    if is_glm_ocr {
        text_cfg["num_nextn_predict_layers"] = serde_json::json!(1);
    }
    let config_val = serde_json::json!({
        "architectures": [arch],
        "model_type": model_type,
        "image_token_id": IMAGE_TOKEN_ID,
        "video_token_id": VIDEO_TOKEN_ID,
        "image_start_token_id": IMAGE_START_ID,
        "image_end_token_id": IMAGE_END_ID,
        "video_start_token_id": VIDEO_START_ID,
        "video_end_token_id": VIDEO_END_ID,
        "tie_word_embeddings": false,
        "text_config": text_cfg,
        "vision_config": {
            "depth": V_DEPTH,
            "hidden_size": V_HIDDEN,
            "intermediate_size": MERGER_INTER,
            "num_heads": V_HEADS,
            "in_channels": 3,
            "patch_size": V_PATCH,
            "temporal_patch_size": V_TEMPORAL,
            "spatial_merge_size": V_MERGE,
            "out_hidden_size": T_HIDDEN,
            "image_size": V_IMAGE_SIZE,
            "rms_norm_eps": 1e-5,
            "attention_bias": is_glm_ocr,
            "hidden_act": "silu"
        }
    });
    let config = serde_json::to_string_pretty(&config_val)?;
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("config.json"), &config)?;
    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    write_tokenizer(dir.path(), proc_cls)?;
    Ok((dir, weights, config))
}

fn build_tiny_glm4v_moe(
    seed: u64,
) -> anyhow::Result<(tempfile::TempDir, HashMap<String, Tensor>, String)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut weights = HashMap::new();
    let q_dim = T_HEADS * T_HEAD_DIM;
    let kv_dim = T_KV_HEADS * T_HEAD_DIM;

    weights.insert(
        "model.language_model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], 0.1)?,
    );
    for l in 0..T_LAYERS {
        let p = format!("model.language_model.layers.{l}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            rand_tensor(&mut rng, &[q_dim, T_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            rand_tensor(&mut rng, &[kv_dim, T_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            rand_tensor(&mut rng, &[kv_dim, T_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.bias"),
            rand_tensor(&mut rng, &[q_dim], 0.02)?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.bias"),
            rand_tensor(&mut rng, &[kv_dim], 0.02)?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.bias"),
            rand_tensor(&mut rng, &[kv_dim], 0.02)?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[T_HIDDEN, q_dim], WEIGHT_STD)?,
        );
        if l == 0 {
            weights.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_tensor(&mut rng, &[T_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_tensor(&mut rng, &[T_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_tensor(&mut rng, &[T_HIDDEN, T_INTER], WEIGHT_STD)?,
            );
        } else {
            weights.insert(
                format!("{p}.mlp.gate.weight"),
                rand_tensor(&mut rng, &[MOE_EXPERTS, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.gate.e_score_correction_bias"),
                rand_tensor(&mut rng, &[MOE_EXPERTS], 0.02)?,
            );
            let shared_inter = MOE_INTER * MOE_SHARED;
            weights.insert(
                format!("{p}.mlp.shared_experts.gate_proj.weight"),
                rand_tensor(&mut rng, &[shared_inter, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.shared_experts.up_proj.weight"),
                rand_tensor(&mut rng, &[shared_inter, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.shared_experts.down_proj.weight"),
                rand_tensor(&mut rng, &[T_HIDDEN, shared_inter], WEIGHT_STD)?,
            );
            for e in 0..MOE_EXPERTS {
                let ep = format!("{p}.mlp.experts.{e}");
                weights.insert(
                    format!("{ep}.gate_proj.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{ep}.up_proj.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{ep}.down_proj.weight"),
                    rand_tensor(&mut rng, &[T_HIDDEN, MOE_INTER], WEIGHT_STD)?,
                );
            }
        }
    }
    weights.insert(
        "model.language_model.norm.weight".into(),
        near_one(&mut rng, &[T_HIDDEN])?,
    );
    weights.insert(
        "lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], WEIGHT_STD)?,
    );
    insert_vision(&mut rng, &mut weights, false)?;

    let config_val = serde_json::json!({
        "architectures": ["Glm4vMoeForConditionalGeneration"],
        "model_type": "glm4v_moe",
        "image_token_id": IMAGE_TOKEN_ID,
        "video_token_id": VIDEO_TOKEN_ID,
        "image_start_token_id": IMAGE_START_ID,
        "image_end_token_id": IMAGE_END_ID,
        "video_start_token_id": VIDEO_START_ID,
        "video_end_token_id": VIDEO_END_ID,
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "glm4v_moe_text",
            "vocab_size": VOCAB,
            "hidden_size": T_HIDDEN,
            "intermediate_size": T_INTER,
            "moe_intermediate_size": MOE_INTER,
            "num_hidden_layers": T_LAYERS,
            "num_attention_heads": T_HEADS,
            "num_key_value_heads": T_KV_HEADS,
            "head_dim": T_HEAD_DIM,
            "n_routed_experts": MOE_EXPERTS,
            "n_shared_experts": MOE_SHARED,
            "num_experts_per_tok": MOE_TOPK,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 1.0,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true,
            "use_qk_norm": false,
            "attention_bias": true,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": MAX_POS,
            "tie_word_embeddings": false,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 3, 3]
            }
        },
        "vision_config": {
            "depth": V_DEPTH,
            "hidden_size": V_HIDDEN,
            "intermediate_size": MERGER_INTER,
            "num_heads": V_HEADS,
            "in_channels": 3,
            "patch_size": V_PATCH,
            "temporal_patch_size": V_TEMPORAL,
            "spatial_merge_size": V_MERGE,
            "out_hidden_size": T_HIDDEN,
            "image_size": V_IMAGE_SIZE,
            "rms_norm_eps": 1e-5,
            "attention_bias": false,
            "hidden_act": "silu"
        }
    });
    let config = serde_json::to_string_pretty(&config_val)?;
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("config.json"), &config)?;
    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    write_tokenizer(dir.path(), "Glm4vProcessor")?;
    Ok((dir, weights, config))
}

fn export_glm4v_gguf(
    hf_dir: &Path,
    tensors: &HashMap<String, Tensor>,
    is_glm_ocr: bool,
) -> anyhow::Result<(tempfile::TempDir, String, String)> {
    let gguf_dir = tempfile::tempdir()?;
    let text_file = "text.gguf".to_string();
    let mmproj_file = "mmproj.gguf".to_string();
    let source = HfGgufSource::open(
        hf_dir,
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some("default".to_string()),
        },
    )?;
    requantize_source(
        &source,
        &gguf_dir.path().join(&text_file),
        &float_plan(),
        |_, _, _| {},
    )?;

    let meta: Vec<(&str, GgufValue)> = vec![
        ("general.architecture", GgufValue::String("clip".into())),
        ("clip.has_vision_encoder", GgufValue::Bool(true)),
        ("clip.projector_type", GgufValue::String("glm4v".into())),
        (
            "clip.vision.embedding_length",
            GgufValue::U32(V_HIDDEN as u32),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufValue::U32(MERGER_INTER as u32),
        ),
        ("clip.vision.block_count", GgufValue::U32(V_DEPTH as u32)),
        (
            "clip.vision.attention.head_count",
            GgufValue::U32(V_HEADS as u32),
        ),
        ("clip.vision.patch_size", GgufValue::U32(V_PATCH as u32)),
        (
            "clip.vision.spatial_merge_size",
            GgufValue::U32(V_MERGE as u32),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon",
            GgufValue::F32(1e-5),
        ),
    ];

    let mut q_tensors: Vec<(String, QTensor)> = Vec::new();
    let push_t =
        |list: &mut Vec<(String, QTensor)>, name: String, t: &Tensor| -> anyhow::Result<()> {
            list.push((name, QTensor::quantize(&t.contiguous()?, GgmlDType::F32)?));
            Ok(())
        };

    let patch_w = &tensors["model.visual.patch_embed.proj.weight"];
    push_t(
        &mut q_tensors,
        "v.patch_embd.weight".into(),
        &patch_w.narrow(2, 0, 1)?.squeeze(2)?,
    )?;
    push_t(
        &mut q_tensors,
        "v.patch_embd.weight.1".into(),
        &patch_w.narrow(2, 1, 1)?.squeeze(2)?,
    )?;
    push_t(
        &mut q_tensors,
        "v.patch_embd.bias".into(),
        &tensors["model.visual.patch_embed.proj.bias"],
    )?;
    if !is_glm_ocr {
        push_t(
            &mut q_tensors,
            "v.norm_embd.weight".into(),
            &tensors["model.visual.post_conv_layernorm.weight"],
        )?;
        push_t(
            &mut q_tensors,
            "v.position_embd.weight".into(),
            &tensors["model.visual.embeddings.position_embedding.weight"],
        )?;
    }
    for i in 0..V_DEPTH {
        let s = format!("model.visual.blocks.{i}");
        let g = format!("v.blk.{i}");
        for (dst, src) in [
            ("ln1.weight", "norm1.weight"),
            ("ln2.weight", "norm2.weight"),
            ("attn_qkv.weight", "attn.qkv.weight"),
            ("attn_qkv.bias", "attn.qkv.bias"),
            ("attn_q_norm.weight", "attn.q_norm.weight"),
            ("attn_k_norm.weight", "attn.k_norm.weight"),
            ("attn_out.weight", "attn.proj.weight"),
            ("attn_out.bias", "attn.proj.bias"),
            ("ffn_gate.weight", "mlp.gate_proj.weight"),
            ("ffn_gate.bias", "mlp.gate_proj.bias"),
            ("ffn_up.weight", "mlp.up_proj.weight"),
            ("ffn_up.bias", "mlp.up_proj.bias"),
            ("ffn_down.weight", "mlp.down_proj.weight"),
            ("ffn_down.bias", "mlp.down_proj.bias"),
        ] {
            let full = format!("{s}.{src}");
            if let Some(t) = tensors.get(&full) {
                push_t(&mut q_tensors, format!("{g}.{dst}"), t)?;
            }
        }
    }
    for (dst, src) in [
        ("v.post_ln.weight", "model.visual.post_layernorm.weight"),
        ("mm.patch_merger.weight", "model.visual.downsample.weight"),
        ("mm.patch_merger.bias", "model.visual.downsample.bias"),
        ("mm.model.fc.weight", "model.visual.merger.proj.weight"),
        (
            "mm.post_norm.weight",
            "model.visual.merger.post_projection_norm.weight",
        ),
        (
            "mm.post_norm.bias",
            "model.visual.merger.post_projection_norm.bias",
        ),
        ("mm.gate.weight", "model.visual.merger.gate_proj.weight"),
        ("mm.up.weight", "model.visual.merger.up_proj.weight"),
        ("mm.down.weight", "model.visual.merger.down_proj.weight"),
    ] {
        push_t(&mut q_tensors, dst.into(), &tensors[src])?;
    }

    let mut file = std::fs::File::create(gguf_dir.path().join(&mmproj_file))?;
    let meta_refs: Vec<(&str, &GgufValue)> = meta.iter().map(|(k, v)| (*k, v)).collect();
    let refs: Vec<(&str, &QTensor)> = q_tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    gguf_file::write(&mut file, &meta_refs, &refs)?;
    Ok((gguf_dir, text_file, mmproj_file))
}

fn python_reference_logits(
    dir: &Path,
    family: &str,
    prompt_ids: &[u32],
    pixel_values: &[f32],
    grid_thw: &[[usize; 3]],
    is_video: bool,
) -> anyhow::Result<Vec<f32>> {
    let script = r#"
import json, sys, torch
from safetensors.torch import load_file

ckpt_dir, family = sys.argv[1], sys.argv[2]
payload = json.loads(sys.stdin.read())
raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
text_cfg = dict(raw_cfg["text_config"])
text_cfg["_attn_implementation"] = "eager"
vis_cfg = dict(raw_cfg["vision_config"])
vis_cfg["_attn_implementation"] = "eager"

if family == "glm4v":
    from transformers.models.glm4v.configuration_glm4v import Glm4vConfig
    from transformers.models.glm4v.modeling_glm4v import Glm4vForConditionalGeneration
    cfg = Glm4vConfig(
        text_config=text_cfg, vision_config=vis_cfg,
        image_token_id=raw_cfg["image_token_id"],
        video_token_id=raw_cfg["video_token_id"],
        image_start_token_id=raw_cfg["image_start_token_id"],
        image_end_token_id=raw_cfg["image_end_token_id"],
        video_start_token_id=raw_cfg["video_start_token_id"],
        video_end_token_id=raw_cfg["video_end_token_id"],
        tie_word_embeddings=False,
    )
    model = Glm4vForConditionalGeneration(cfg).float().eval()
elif family == "glm_ocr":
    from transformers.models.glm_ocr.configuration_glm_ocr import GlmOcrConfig
    from transformers.models.glm_ocr.modeling_glm_ocr import GlmOcrForConditionalGeneration
    cfg = GlmOcrConfig(
        text_config=text_cfg, vision_config=vis_cfg,
        image_token_id=raw_cfg["image_token_id"],
        video_token_id=raw_cfg["video_token_id"],
        image_start_token_id=raw_cfg["image_start_token_id"],
        image_end_token_id=raw_cfg["image_end_token_id"],
        video_start_token_id=raw_cfg["video_start_token_id"],
        video_end_token_id=raw_cfg["video_end_token_id"],
        tie_word_embeddings=False,
    )
    model = GlmOcrForConditionalGeneration(cfg).float().eval()
else:
    from transformers.models.glm4v_moe.configuration_glm4v_moe import Glm4vMoeConfig
    from transformers.models.glm4v_moe.modeling_glm4v_moe import Glm4vMoeForConditionalGeneration
    cfg = Glm4vMoeConfig(
        text_config=text_cfg, vision_config=vis_cfg,
        image_token_id=raw_cfg["image_token_id"],
        video_token_id=raw_cfg["video_token_id"],
        image_start_token_id=raw_cfg["image_start_token_id"],
        image_end_token_id=raw_cfg["image_end_token_id"],
        video_start_token_id=raw_cfg["video_start_token_id"],
        video_end_token_id=raw_cfg["video_end_token_id"],
        tie_word_embeddings=False,
    )
    model = Glm4vMoeForConditionalGeneration(cfg).float().eval()

raw = load_file(f"{ckpt_dir}/model.safetensors")
num_layers = text_cfg["num_hidden_layers"]
mapped = {}
for k, v in raw.items():
    if k.startswith("model.language_model.layers."):
        lid = int(k.split(".")[3])
        if lid >= num_layers:
            continue
        if family == "glm4v_moe" and ".mlp.experts." in k:
            continue
    mapped[k] = v.float()

if family == "glm4v_moe":
    n_exp = text_cfg["n_routed_experts"]
    for lid in range(num_layers):
        p = f"model.language_model.layers.{lid}.mlp.experts"
        if f"{p}.0.gate_proj.weight" not in raw:
            continue
        gu = torch.stack([
            torch.cat([raw[f"{p}.{e}.gate_proj.weight"], raw[f"{p}.{e}.up_proj.weight"]], dim=0)
            for e in range(n_exp)
        ], dim=0).float()
        dn = torch.stack([raw[f"{p}.{e}.down_proj.weight"] for e in range(n_exp)], dim=0).float()
        mapped[f"{p}.gate_up_proj"] = gu
        mapped[f"{p}.down_proj"] = dn

missing, unexpected = model.load_state_dict(mapped, strict=True)
assert not missing and not unexpected, (missing, unexpected)

ids = torch.tensor([payload["input_ids"]], dtype=torch.long)
mm_type = torch.zeros_like(ids, dtype=torch.long)
tok_val = raw_cfg["image_token_id"]
mm_type[ids == tok_val] = 2 if payload["is_video"] else 1
pv = torch.tensor(payload["pixel_values"], dtype=torch.float32).reshape(payload["pv_rows"], -1)
grid = torch.tensor(payload["grid_thw"], dtype=torch.long)
with torch.no_grad():
    if payload["is_video"]:
        out = model(
            input_ids=ids, mm_token_type_ids=mm_type,
            pixel_values_videos=pv, video_grid_thw=grid, use_cache=False,
        )
    else:
        out = model(
            input_ids=ids, mm_token_type_ids=mm_type,
            pixel_values=pv, image_grid_thw=grid, use_cache=False,
        )
print(json.dumps(out.logits[0, -1].tolist()))
"#;
    let pv_rows: usize = grid_thw.iter().map(|g| g[0] * g[1] * g[2]).sum();
    let payload = serde_json::json!({
        "input_ids": prompt_ids,
        "pixel_values": pixel_values,
        "pv_rows": pv_rows,
        "grid_thw": grid_thw,
        "is_video": is_video,
    })
    .to_string();
    use std::io::Write;
    let mut child = Command::new("python3")
        .args(["-c", script, &dir.to_string_lossy(), family])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(payload.as_bytes())?;
    let output = child.wait_with_output()?;
    anyhow::ensure!(
        output.status.success(),
        "python reference ({family}) failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn load_raw_dense(tensors: HashMap<String, Tensor>, config: &str) -> anyhow::Result<Glm4vModel> {
    let cfg = Glm4vConfig::from_json(config)?;
    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, Device::Cpu);
    let metadata = NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(DummyDeviceMapper {
            nm_device: Device::Cpu,
        }),
        loading_isq: false,
        real_device: Device::Cpu,
        multi_progress: Arc::new(inference_nn::utils::progress::new_multi_progress()),
        matformer_slicing_config: None,
        rope_pairing: None,
    };
    Ok(Glm4vModel::new(
        &cfg,
        vb,
        metadata,
        AttentionImplementation::Eager,
    )?)
}

fn load_raw_moe(tensors: HashMap<String, Tensor>, config: &str) -> anyhow::Result<Glm4vMoeModel> {
    let cfg = Glm4vMoeConfig::from_json(config)?;
    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, Device::Cpu);
    let metadata = NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(DummyDeviceMapper {
            nm_device: Device::Cpu,
        }),
        loading_isq: false,
        real_device: Device::Cpu,
        multi_progress: Arc::new(inference_nn::utils::progress::new_multi_progress()),
        matformer_slicing_config: None,
        rope_pairing: None,
    };
    Ok(Glm4vMoeModel::new(
        &cfg,
        vb,
        metadata,
        AttentionImplementation::Eager,
    )?)
}

fn run_raw_forward(
    model: &dyn MultimodalModel,
    prompt_ids: &[u32],
    pv: Tensor,
    clip_grids: Vec<(usize, usize, usize)>,
) -> anyhow::Result<Vec<f32>> {
    let input_ids = Tensor::from_vec(prompt_ids.to_vec(), (1, prompt_ids.len()), &Device::Cpu)?;
    let seq_len = prompt_ids.len();
    let seqlen_offsets = [0usize];
    let context_lens = [(seq_len - 1, 1)];
    let position_ids = [0usize];
    let flash_params = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(
        &seqlen_offsets,
        &context_lens,
        &position_ids,
        None,
        &flash_params,
    );
    let args = Box::new(Glm4vSpecificArgs {
        prompt_ids: vec![prompt_ids.to_vec()],
        clip_grids: vec![clip_grids],
        clip_hashes: Vec::new(),
        vision_rows: vec![0],
    });
    let logits = model.forward(&input_ids, Some(pv), args, &mut ctx)?;
    Ok(logits.squeeze(0)?.squeeze(0)?.to_vec1::<f32>()?)
}

fn assert_max_diff(label: &str, a: &[f32], b: &[f32], tol: f32) -> anyhow::Result<f32> {
    anyhow::ensure!(
        a.len() == b.len(),
        "{label}: len {} != {}",
        a.len(),
        b.len()
    );
    let max_diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    anyhow::ensure!(
        max_diff < tol,
        "{label}: max_diff {max_diff} exceeds tol {tol}"
    );
    Ok(max_diff)
}

fn image_request(images: Vec<image::DynamicImage>) -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_image_message(
        TextMessageRole::User,
        "Describe.",
        images,
    ))
    .set_sampler_max_len(MAX_LEN)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1)
}

fn video_request(videos: Vec<VideoInput>) -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_video_message(
        TextMessageRole::User,
        "Watch.",
        videos,
    ))
    .set_sampler_max_len(MAX_LEN)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1)
}

fn text_request(prompt: &str) -> RequestBuilder {
    let mut msgs = inference::TextMessages::new();
    msgs = msgs.add_message(TextMessageRole::User, prompt);
    RequestBuilder::from(msgs)
        .set_sampler_max_len(MAX_LEN)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(1)
}

fn trace(resp: &inference::ChatCompletionResponse) -> Vec<(u32, f32)> {
    resp.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .map(|toks| {
            toks.iter()
                .map(|t| (t.top_logprobs[0].token, t.top_logprobs[0].logprob))
                .collect()
        })
        .unwrap_or_default()
}

fn assert_trace_matches(label: &str, a: &[(u32, f32)], b: &[(u32, f32)], tol: f32) {
    assert_eq!(a.len(), b.len(), "{label}: trace len mismatch");
    for (i, ((ta, la), (tb, lb))) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(ta, tb, "{label} step {i}: token {ta} != {tb}");
        assert!(
            (la - lb).abs() < tol,
            "{label} step {i}: logprob {la} vs {lb} (diff {}, tol {tol})",
            (la - lb).abs()
        );
    }
}

#[test]
fn glm4v_glm_ocr_and_glm4v_moe_match_transformers() -> anyhow::Result<()> {
    let img = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 7);
    let img_pv = normalize_and_patchify(&[&img, &img])?;
    let img_prompt: Vec<u32> = vec![
        11,
        IMAGE_START_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_END_ID as u32,
        57,
        203,
        4,
    ];
    let f0 = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 11);
    let f1 = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 22);
    let f2 = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 33);
    let f3 = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 44);
    let vid_pv = normalize_and_patchify(&[&f0, &f1, &f2, &f3])?;
    let vid_prompt: Vec<u32> = vec![
        11,
        VIDEO_START_ID as u32,
        IMAGE_START_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_END_ID as u32,
        42,
        IMAGE_START_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_END_ID as u32,
        43,
        VIDEO_END_ID as u32,
        57,
    ];

    // 1. Glm4vForConditionalGeneration (image + video)
    let (dir4, t4, cfg4) = build_tiny_glm4v(false, 0x4100_0001)?;
    let py4_img = python_reference_logits(
        dir4.path(),
        "glm4v",
        &img_prompt,
        &img_pv.flatten_all()?.to_vec1::<f32>()?,
        &[[1, 4, 4]],
        false,
    )?;
    let rs4_img = run_raw_forward(
        &load_raw_dense(t4.clone(), &cfg4)?,
        &img_prompt,
        img_pv.clone(),
        vec![(1, 4, 4)],
    )?;
    let d4i = assert_max_diff("glm4v image parity", &rs4_img, &py4_img, PARITY_TOL)?;

    let py4_vid = python_reference_logits(
        dir4.path(),
        "glm4v",
        &vid_prompt,
        &vid_pv.flatten_all()?.to_vec1::<f32>()?,
        &[[2, 4, 4]],
        true,
    )?;
    let rs4_vid = run_raw_forward(
        &load_raw_dense(t4, &cfg4)?,
        &vid_prompt,
        vid_pv.clone(),
        vec![(1, 4, 4), (1, 4, 4)],
    )?;
    let d4v = assert_max_diff("glm4v video parity", &rs4_vid, &py4_vid, PARITY_TOL)?;

    // 2. GlmOcrForConditionalGeneration (image, with extra NextN layer in checkpoint)
    let (dir_ocr, t_ocr, cfg_ocr) = build_tiny_glm4v(true, 0x4200_0002)?;
    let py_ocr = python_reference_logits(
        dir_ocr.path(),
        "glm_ocr",
        &img_prompt,
        &img_pv.flatten_all()?.to_vec1::<f32>()?,
        &[[1, 4, 4]],
        false,
    )?;
    let rs_ocr = run_raw_forward(
        &load_raw_dense(t_ocr, &cfg_ocr)?,
        &img_prompt,
        img_pv.clone(),
        vec![(1, 4, 4)],
    )?;
    let d_ocr = assert_max_diff("glm_ocr image parity", &rs_ocr, &py_ocr, PARITY_TOL)?;

    // 3. Glm4vMoeForConditionalGeneration (image + video)
    let (dir_moe, t_moe, cfg_moe) = build_tiny_glm4v_moe(0x4500_0003)?;
    let py_moe_img = python_reference_logits(
        dir_moe.path(),
        "glm4v_moe",
        &img_prompt,
        &img_pv.flatten_all()?.to_vec1::<f32>()?,
        &[[1, 4, 4]],
        false,
    )?;
    let rs_moe_img = run_raw_forward(
        &load_raw_moe(t_moe.clone(), &cfg_moe)?,
        &img_prompt,
        img_pv,
        vec![(1, 4, 4)],
    )?;
    let dmi = assert_max_diff(
        "glm4v_moe image parity",
        &rs_moe_img,
        &py_moe_img,
        PARITY_TOL,
    )?;

    let py_moe_vid = python_reference_logits(
        dir_moe.path(),
        "glm4v_moe",
        &vid_prompt,
        &vid_pv.flatten_all()?.to_vec1::<f32>()?,
        &[[2, 4, 4]],
        true,
    )?;
    let rs_moe_vid = run_raw_forward(
        &load_raw_moe(t_moe, &cfg_moe)?,
        &vid_prompt,
        vid_pv,
        vec![(1, 4, 4), (1, 4, 4)],
    )?;
    let dmv = assert_max_diff(
        "glm4v_moe video parity",
        &rs_moe_vid,
        &py_moe_vid,
        PARITY_TOL,
    )?;

    eprintln!(
        "glm4v parity ok: 4v img={d4i:.3e} vid={d4v:.3e}, ocr img={d_ocr:.3e}, moe img={dmi:.3e} vid={dmv:.3e}"
    );
    Ok(())
}

#[tokio::test]
async fn glm4v_cpu_eager_paged_cache_sensitivity_and_gguf() -> anyhow::Result<()> {
    let img_a = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 1)];
    let img_b = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 99)];
    let video_a = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 10),
            synthetic_image(IMG_SIZE, IMG_SIZE, 20),
            synthetic_image(IMG_SIZE, IMG_SIZE, 30),
            synthetic_image(IMG_SIZE, IMG_SIZE, 40),
        ],
        2.0,
        None,
    );

    // 1. GLM-4V
    let (dir4, t4, _) = build_tiny_glm4v(false, 0x4100_0011)?;
    let eager4 = MultimodalModelBuilder::new(dir4.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let paged4 = MultimodalModelBuilder::new(dir4.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_prefix_cache_n(Some(16))
        .build()
        .await?;
    let e4a = trace(
        &eager4
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let e4a_rep = trace(
        &eager4
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    // Put different text before the image so the KV prefix cache misses and exercises the encoder cache.
    let mut alt_msgs = MultimodalMessages::new();
    alt_msgs = alt_msgs.add_message(TextMessageRole::System, "System prefix.");
    alt_msgs = alt_msgs.add_image_message(TextMessageRole::User, "Describe.", img_a.clone());
    let alt_req = RequestBuilder::from(alt_msgs)
        .set_sampler_max_len(MAX_LEN)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(1);
    let _ = eager4.send_chat_request(alt_req).await?;
    let stats2 = eager4.cache_stats()?;
    let cache2 = stats2.data[0]
        .encoder_cache
        .as_ref()
        .expect("encoder cache");
    assert!(
        cache2.hits > 0 && cache2.misses > 0,
        "encoder cache hits={} misses={}",
        cache2.hits,
        cache2.misses
    );
    assert_trace_matches("glm4v eager repeat", &e4a, &e4a_rep, LOGPROB_TOL);
    let p4a = trace(
        &paged4
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let p4b = trace(
        &paged4
            .send_chat_request(image_request(img_b.clone()))
            .await?,
    );
    assert_trace_matches("glm4v eager vs paged", &e4a, &p4a, LOGPROB_TOL);
    let diff = p4a
        .iter()
        .zip(&p4b)
        .map(|((_, la), (_, lb))| (la - lb).abs())
        .fold(0f32, f32::max);
    assert!(
        p4a.iter().zip(&p4b).any(|((ta, _), (tb, _))| ta != tb) || diff > 1e-4,
        "glm4v different images produced identical output"
    );
    let e4v = trace(
        &eager4
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    let e4v_rep = trace(
        &eager4
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches("glm4v video eager repeat", &e4v, &e4v_rep, LOGPROB_TOL);
    let p4v = trace(
        &paged4
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches("glm4v video eager vs paged", &e4v, &p4v, LOGPROB_TOL);

    let (gguf4_dir, tf4, mm4) = export_glm4v_gguf(dir4.path(), &t4, false)?;
    let gguf4 = GgufModelBuilder::new(gguf4_dir.path().to_string_lossy(), vec![tf4.clone()])
        .with_mmproj_files(vec![mm4])
        .with_tokenizer_json(dir4.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let g4a = trace(
        &gguf4
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    assert_trace_matches("glm4v gguf image vs hf", &e4a, &g4a, LOGPROB_TOL);
    let g4v = trace(
        &gguf4
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches("glm4v gguf video vs hf", &e4v, &g4v, LOGPROB_TOL);

    // Standalone text-only M-RoPE `glm4` GGUF verifies `NormalToNeox` pairing override.
    let e4_txt = trace(&eager4.send_chat_request(text_request("Hello GLM")).await?);
    let gguf4_txt = GgufModelBuilder::new(gguf4_dir.path().to_string_lossy(), vec![tf4])
        .with_tokenizer_json(dir4.path().join("tokenizer.json").to_string_lossy())
        .with_jinja_explicit(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../inference-models-deepseek/src/glm4v/chat_template.jinja"
        ))
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let g4_txt = trace(
        &gguf4_txt
            .send_chat_request(text_request("Hello GLM"))
            .await?,
    );
    assert_trace_matches(
        "glm4 text-only mrope gguf vs hf",
        &e4_txt,
        &g4_txt,
        LOGPROB_TOL,
    );

    // 2. GLM-OCR (with NextN layer 2 skipped cleanly in both HF and GGUF)
    let (dir_ocr, t_ocr, _) = build_tiny_glm4v(true, 0x4200_0022)?;
    let eager_ocr = MultimodalModelBuilder::new(dir_ocr.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let paged_ocr = MultimodalModelBuilder::new(dir_ocr.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let eo = trace(
        &eager_ocr
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let po = trace(
        &paged_ocr
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    assert_trace_matches("glm_ocr eager vs paged", &eo, &po, LOGPROB_TOL);

    let (gguf_ocr_dir, tf_ocr, mm_ocr) = export_glm4v_gguf(dir_ocr.path(), &t_ocr, true)?;
    let gguf_ocr = GgufModelBuilder::new(gguf_ocr_dir.path().to_string_lossy(), vec![tf_ocr])
        .with_mmproj_files(vec![mm_ocr])
        .with_tokenizer_json(dir_ocr.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let go = trace(
        &gguf_ocr
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    assert_trace_matches("glm_ocr gguf image vs hf", &eo, &go, LOGPROB_TOL);

    // 3. GLM-4.5V MoE
    let (dir_moe, t_moe, _) = build_tiny_glm4v_moe(0x4500_0033)?;
    let eager_moe = MultimodalModelBuilder::new(dir_moe.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let paged_moe = MultimodalModelBuilder::new(dir_moe.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let em = trace(
        &eager_moe
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let pm = trace(
        &paged_moe
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    assert_trace_matches("glm4v_moe eager vs paged", &em, &pm, LOGPROB_TOL);
    let emv = trace(
        &eager_moe
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    let pmv = trace(
        &paged_moe
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches("glm4v_moe video eager vs paged", &emv, &pmv, LOGPROB_TOL);

    let (gguf_moe_dir, tf_moe, mm_moe) = export_glm4v_gguf(dir_moe.path(), &t_moe, false)?;
    let gguf_moe = GgufModelBuilder::new(gguf_moe_dir.path().to_string_lossy(), vec![tf_moe])
        .with_mmproj_files(vec![mm_moe])
        .with_tokenizer_json(dir_moe.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let gm = trace(&gguf_moe.send_chat_request(image_request(img_a)).await?);
    assert_trace_matches("glm4v_moe gguf image vs hf", &em, &gm, LOGPROB_TOL);
    let gmv = trace(
        &gguf_moe
            .send_chat_request(video_request(vec![video_a]))
            .await?,
    );
    assert_trace_matches("glm4v_moe gguf video vs hf", &emv, &gmv, LOGPROB_TOL);

    // Mixed-media batch check (image + text-only) on paged GLM-4V.
    let (r_img, r_txt) = tokio::try_join!(
        paged4.send_chat_request(image_request(vec![synthetic_image(IMG_SIZE, IMG_SIZE, 3)])),
        paged4.send_chat_request(text_request("Mixed batch text")),
    )?;
    assert_eq!(trace(&r_img).len(), MAX_LEN);
    assert_eq!(trace(&r_txt).len(), MAX_LEN);
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm4v_glm_ocr_and_moe_cuda_paged_match_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let img = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 5)];
    let video = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 15),
            synthetic_image(IMG_SIZE, IMG_SIZE, 25),
            synthetic_image(IMG_SIZE, IMG_SIZE, 35),
            synthetic_image(IMG_SIZE, IMG_SIZE, 45),
        ],
        2.0,
        None,
    );
    for (label, (dir, _, _), test_video) in [
        ("glm4v", build_tiny_glm4v(false, 0x4100_0101)?, true),
        ("glm_ocr", build_tiny_glm4v(true, 0x4200_0102)?, false),
        ("glm4v_moe", build_tiny_glm4v_moe(0x4500_0103)?, true),
    ] {
        let cpu = MultimodalModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
        let cuda = MultimodalModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device("cuda:0")
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .build()
            .await?;
        let c_img = trace(&cpu.send_chat_request(image_request(img.clone())).await?);
        let g_img = trace(&cuda.send_chat_request(image_request(img.clone())).await?);
        assert_trace_matches(
            &format!("{label} cuda image vs cpu"),
            &c_img,
            &g_img,
            CUDA_LOGPROB_TOL,
        );
        if test_video {
            let c_vid = trace(
                &cpu.send_chat_request(video_request(vec![video.clone()]))
                    .await?,
            );
            let g_vid = trace(
                &cuda
                    .send_chat_request(video_request(vec![video.clone()]))
                    .await?,
            );
            assert_trace_matches(
                &format!("{label} cuda video vs cpu"),
                &c_vid,
                &g_vid,
                CUDA_LOGPROB_TOL,
            );
        }
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm4v_glm_ocr_and_moe_vulkan_paged_match_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let img = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 9)];
    for (label, (dir, _, _)) in [
        ("glm4v", build_tiny_glm4v(false, 0x4100_0201)?),
        ("glm_ocr", build_tiny_glm4v(true, 0x4200_0202)?),
        ("glm4v_moe", build_tiny_glm4v_moe(0x4500_0203)?),
    ] {
        let cpu = MultimodalModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
        let vk = MultimodalModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device("vulkan:0")
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .build()
            .await?;
        let c_img = trace(&cpu.send_chat_request(image_request(img.clone())).await?);
        let v_img = trace(&vk.send_chat_request(image_request(img.clone())).await?);
        assert_trace_matches(
            &format!("{label} vulkan image vs cpu"),
            &c_img,
            &v_img,
            VULKAN_LOGPROB_TOL,
        );
    }
    Ok(())
}
