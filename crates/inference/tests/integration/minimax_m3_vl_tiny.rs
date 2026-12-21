//! Tiny synthetic tests for MiniMax-M3 multimodal (`MiniMaxM3SparseForConditionalGeneration`):
//! Conv3d patch embed, 3D axial RoPE (with temporal rotation and unrotated tail), dual-stage GELU
//! patch-merge projector over the sparse-attention MoE text backbone, `transformers` F32 image and
//! video parity, media sensitivity, encoder cache hit, native `minimax-m3` + `minimax_m3` mmproj
//! GGUF round-trip without a base config JSON, CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use inference::{
    GgufModelBuilder, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder,
    PagedAttentionMetaBuilder, RequestBuilder, TextMessageRole, VideoInput,
};
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_gguf::mmproj_writer::write_mmproj;
use inference_models_other::minimax_m3_vl::{
    Config, MinimaxM3ClipSpec, MinimaxM3VlModel, MinimaxM3VlSpecificArgs,
    inputs_processor::{
        IMAGE_TOKEN, OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, VIDEO_TOKEN, VISION_END_TOKEN,
        VISION_START_TOKEN,
    },
};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::model::{ModelForwardContext, MultimodalModel, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::requantize::{
    DEFAULT_GPTQ_DAMP, Quantizer, RequantizePlan, requantize_source,
};
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
const TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);
const FIXTURE_FILES: [&str; 3] = [
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer_config.json",
];

// Base fixture tokenizer has 266 tokens; 4 added media tokens bring vocab to 270.
const VISION_START_ID: u32 = 266;
const IMAGE_TOKEN_ID: u32 = 267;
const VISION_END_ID: u32 = 268;
const VIDEO_TOKEN_ID: u32 = 269;
const VOCAB: usize = 270;

const HIDDEN: usize = 64;
const DENSE_INTER: usize = 96;
const MOE_INTER: usize = 48;
const SHARED_INTER: usize = 48;
const LAYERS: usize = 4;
const MOE_LAYER_FREQ: [u8; LAYERS] = [0, 1, 1, 1];
const SPARSE_ATTENTION_FREQ: [u8; LAYERS] = [0, 1, 1, 1];
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const ROTARY_DIM: usize = 16;
const INDEX_HEADS: usize = 2;
const INDEX_DIM: usize = 32;
const BLOCK_SIZE: usize = 4;
const TOPK_BLOCKS: usize = 2;
const LOCAL_BLOCKS: usize = 1;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const N_SHARED_EXPERTS: usize = 1;
const ROUTED_SCALING: f64 = 2.0;
const SWIGLU_ALPHA: f64 = 1.702;
const SWIGLU_LIMIT: f64 = 7.0;
const MAX_POS: usize = 512;
const RMS_EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 5_000_000.0;

// V_HEADS=3, V_HIDDEN=48 => V_HEAD_DIM=16 => ah=2, rot_dim=12, unrotated tail pad=4.
const V_HIDDEN: usize = 48;
const V_INTER: usize = 96;
const V_LAYERS: usize = 2;
const V_HEADS: usize = 3;
const V_PATCH: usize = 14;
const V_TEMPORAL: usize = 2;
const V_MERGE: usize = 2;
const V_IMAGE_SIZE: usize = 224;
const V_PROJECTOR_HIDDEN: usize = 64;
const V_LN_EPS: f64 = 1e-5;
const V_ROPE_THETA: f64 = 10_000.0;

const IMG_SIZE: u32 = 56;
const WEIGHT_STD: f32 = 0.06;
const WEIGHT_SEED: u64 = 0x4d33_564c;
const MAX_LEN: usize = 4;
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
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| normal.sample(rng)).collect();
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?)
}

fn near_zero(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    rand_tensor(rng, shape, 0.05)
}

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    Ok((rand_tensor(rng, shape, 0.05)? + 1.0)?)
}

fn write_extended_tokenizer(dest: &Path) -> anyhow::Result<()> {
    let raw = std::fs::read_to_string(TOKENIZER)?;
    let mut tok: serde_json::Value = serde_json::from_str(&raw)?;
    let added = tok
        .get_mut("added_tokens")
        .and_then(|v| v.as_array_mut())
        .ok_or_else(|| anyhow::anyhow!("tokenizer missing added_tokens"))?;
    for (id, content) in [
        (VISION_START_ID, VISION_START_TOKEN),
        (IMAGE_TOKEN_ID, IMAGE_TOKEN),
        (VISION_END_ID, VISION_END_TOKEN),
        (VIDEO_TOKEN_ID, VIDEO_TOKEN),
    ] {
        added.push(serde_json::json!({
            "id": id,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    std::fs::write(dest, serde_json::to_string(&tok)?)?;
    Ok(())
}

fn build_tiny_minimax_m3_vl(
    seed: u64,
) -> anyhow::Result<(tempfile::TempDir, HashMap<String, Tensor>, String)> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    write_extended_tokenizer(&dir.path().join("tokenizer.json"))?;

    // Override chat_template.jinja so image/video parts emit MiniMax-M3 placeholder tokens.
    let template =
        include_str!("../../../inference-models-other/src/minimax_m3_vl/chat_template.jinja");
    std::fs::write(dir.path().join("chat_template.jinja"), template)?;

    let preproc = serde_json::json!({
        "image_mean": OPENAI_CLIP_MEAN,
        "image_std": OPENAI_CLIP_STD,
        "patch_size": V_PATCH,
        "merge_size": V_MERGE,
        "temporal_patch_size": V_TEMPORAL,
        "min_pixels": 4 * 28 * 28,
        "max_pixels": 451_584,
    });
    std::fs::write(
        dir.path().join("preprocessor_config.json"),
        serde_json::to_string_pretty(&preproc)?,
    )?;

    let config = serde_json::json!({
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "model_type": "minimax_m3_vl",
        "image_token_index": IMAGE_TOKEN_ID,
        "video_token_index": VIDEO_TOKEN_ID,
        "projector_hidden_size": V_PROJECTOR_HIDDEN,
        "tie_word_embeddings": false,
        "img_token_compression_config": {
            "image_token_compression_method": "patch_merge",
            "spatial_merge_size": V_MERGE,
            "temporal_patch_size": V_TEMPORAL,
        },
        "vision_config": {
            "hidden_size": V_HIDDEN,
            "intermediate_size": V_INTER,
            "num_hidden_layers": V_LAYERS,
            "num_attention_heads": V_HEADS,
            "num_channels": 3,
            "image_size": V_IMAGE_SIZE,
            "patch_size": V_PATCH,
            "temporal_patch_size": V_TEMPORAL,
            "spatial_merge_size": V_MERGE,
            "projection_dim": V_PROJECTOR_HIDDEN,
            "hidden_act": "gelu",
            "layer_norm_eps": V_LN_EPS,
            "rope_theta": V_ROPE_THETA,
            "img_token_compression_config": {
                "image_token_compression_method": "patch_merge",
                "spatial_merge_size": V_MERGE,
                "temporal_patch_size": V_TEMPORAL,
            }
        },
        "text_config": {
            "model_type": "minimax_m3_vl_text",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": MOE_INTER,
            "dense_intermediate_size": DENSE_INTER,
            "shared_intermediate_size": SHARED_INTER,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "hidden_act": "swigluoai",
            "swiglu_alpha": SWIGLU_ALPHA,
            "swiglu_limit": SWIGLU_LIMIT,
            "max_position_embeddings": MAX_POS,
            "rms_norm_eps": RMS_EPS,
            "use_gemma_norm": true,
            "rope_theta": ROPE_THETA,
            "rotary_dim": ROTARY_DIM,
            "num_local_experts": EXPERTS,
            "num_experts_per_tok": TOP_K,
            "n_shared_experts": N_SHARED_EXPERTS,
            "routed_scaling_factor": ROUTED_SCALING,
            "moe_layer_freq": MOE_LAYER_FREQ,
            "sparse_attention_config": {
                "use_sparse_attention": true,
                "sparse_num_index_heads": INDEX_HEADS,
                "sparse_index_dim": INDEX_DIM,
                "sparse_block_size": BLOCK_SIZE,
                "sparse_topk_blocks": TOPK_BLOCKS,
                "sparse_local_block": LOCAL_BLOCKS,
                "sparse_init_block": 0,
                "sparse_attention_freq": SPARSE_ATTENTION_FREQ,
            },
            "tie_word_embeddings": false
        }
    });
    let config_str = serde_json::to_string_pretty(&config)?;
    std::fs::write(dir.path().join("config.json"), &config_str)?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut weights: HashMap<String, Tensor> = HashMap::new();
    let q_width = HEADS * HEAD_DIM;
    let kv_width = KV_HEADS * HEAD_DIM;

    weights.insert(
        "language_model.model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "language_model.model.norm.weight".into(),
        near_zero(&mut rng, &[HIDDEN])?,
    );
    weights.insert(
        "language_model.lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for layer in 0..LAYERS {
        let p = format!("language_model.model.layers.{layer}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_zero(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_zero(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            rand_tensor(&mut rng, &[q_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            rand_tensor(&mut rng, &[kv_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            rand_tensor(&mut rng, &[kv_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, q_width], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.q_norm.weight"),
            near_zero(&mut rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_norm.weight"),
            near_zero(&mut rng, &[HEAD_DIM])?,
        );
        if SPARSE_ATTENTION_FREQ[layer] != 0 {
            weights.insert(
                format!("{p}.self_attn.index_q_proj.weight"),
                rand_tensor(&mut rng, &[INDEX_HEADS * INDEX_DIM, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.self_attn.index_k_proj.weight"),
                rand_tensor(&mut rng, &[INDEX_DIM, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.self_attn.index_q_norm.weight"),
                near_zero(&mut rng, &[INDEX_DIM])?,
            );
            weights.insert(
                format!("{p}.self_attn.index_k_norm.weight"),
                near_zero(&mut rng, &[INDEX_DIM])?,
            );
        }
        if MOE_LAYER_FREQ[layer] == 0 {
            weights.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_tensor(&mut rng, &[DENSE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_tensor(&mut rng, &[DENSE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, DENSE_INTER], WEIGHT_STD)?,
            );
        } else {
            weights.insert(
                format!("{p}.block_sparse_moe.gate.weight"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.block_sparse_moe.e_score_correction_bias"),
                rand_tensor(&mut rng, &[EXPERTS], 0.2)?,
            );
            for e in 0..EXPERTS {
                let ep = format!("{p}.block_sparse_moe.experts.{e}");
                weights.insert(
                    format!("{ep}.w1.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{ep}.w2.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
                );
                weights.insert(
                    format!("{ep}.w3.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
            }
            let sp = format!("{p}.block_sparse_moe.shared_experts");
            weights.insert(
                format!("{sp}.gate_proj.weight"),
                rand_tensor(&mut rng, &[SHARED_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{sp}.up_proj.weight"),
                rand_tensor(&mut rng, &[SHARED_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{sp}.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, SHARED_INTER], WEIGHT_STD)?,
            );
        }
    }

    // Native MiniMax-M3 vision tower + dual-stage GELU projector weights.
    let vt = "vision_tower.vision_model";
    weights.insert(
        format!("{vt}.embeddings.patch_embedding.weight"),
        rand_tensor(
            &mut rng,
            &[V_HIDDEN, 3, V_TEMPORAL, V_PATCH, V_PATCH],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        format!("{vt}.pre_layrnorm.weight"),
        near_one(&mut rng, &[V_HIDDEN])?,
    );
    weights.insert(
        format!("{vt}.pre_layrnorm.bias"),
        near_zero(&mut rng, &[V_HIDDEN])?,
    );
    for layer in 0..V_LAYERS {
        let lp = format!("{vt}.encoder.layers.{layer}");
        for ln in ["layer_norm1", "layer_norm2"] {
            weights.insert(
                format!("{lp}.{ln}.weight"),
                near_one(&mut rng, &[V_HIDDEN])?,
            );
            weights.insert(format!("{lp}.{ln}.bias"), near_zero(&mut rng, &[V_HIDDEN])?);
        }
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            weights.insert(
                format!("{lp}.self_attn.{proj}.weight"),
                rand_tensor(&mut rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{lp}.self_attn.{proj}.bias"),
                near_zero(&mut rng, &[V_HIDDEN])?,
            );
        }
        weights.insert(
            format!("{lp}.mlp.fc1.weight"),
            rand_tensor(&mut rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{lp}.mlp.fc1.bias"),
            near_zero(&mut rng, &[V_INTER])?,
        );
        weights.insert(
            format!("{lp}.mlp.fc2.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{lp}.mlp.fc2.bias"),
            near_zero(&mut rng, &[V_HIDDEN])?,
        );
    }
    weights.insert(
        "multi_modal_projector.linear_1.weight".into(),
        rand_tensor(&mut rng, &[V_PROJECTOR_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "multi_modal_projector.linear_1.bias".into(),
        near_zero(&mut rng, &[V_PROJECTOR_HIDDEN])?,
    );
    weights.insert(
        "multi_modal_projector.linear_2.weight".into(),
        rand_tensor(&mut rng, &[HIDDEN, V_PROJECTOR_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "multi_modal_projector.linear_2.bias".into(),
        near_zero(&mut rng, &[HIDDEN])?,
    );
    weights.insert(
        "patch_merge_mlp.linear_1.weight".into(),
        rand_tensor(
            &mut rng,
            &[V_PROJECTOR_HIDDEN, HIDDEN * V_MERGE * V_MERGE],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        "patch_merge_mlp.linear_1.bias".into(),
        near_zero(&mut rng, &[V_PROJECTOR_HIDDEN])?,
    );
    weights.insert(
        "patch_merge_mlp.linear_2.weight".into(),
        rand_tensor(&mut rng, &[HIDDEN, V_PROJECTOR_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "patch_merge_mlp.linear_2.bias".into(),
        near_zero(&mut rng, &[HIDDEN])?,
    );

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok((dir, weights, config_str))
}

fn synthetic_image(width: u32, height: u32, offset: u32) -> image::DynamicImage {
    image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(width, height, |x, y| {
        image::Rgb([
            ((x * 13 + y * 7 + offset * 29) % 251) as u8,
            ((x * 5 + y * 19 + offset * 43) % 241) as u8,
            ((x * 11 + y * 3 + offset * 61) % 239) as u8,
        ])
    }))
}

fn patchify_frames(
    frames: &[&image::DynamicImage],
) -> anyhow::Result<(Tensor, (usize, usize, usize))> {
    let h = IMG_SIZE as usize;
    let w = IMG_SIZE as usize;
    let hw = h * w;
    let gh = h / V_PATCH;
    let gw = w / V_PATCH;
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
    let pad = (V_TEMPORAL - (frames_chw.len() % V_TEMPORAL)) % V_TEMPORAL;
    if let Some(last) = frames_chw.last().cloned() {
        for _ in 0..pad {
            frames_chw.push(last.clone());
        }
    }
    let grid_t = frames_chw.len() / V_TEMPORAL;
    let patch_dim = 3 * V_TEMPORAL * V_PATCH * V_PATCH;
    let mut out = Vec::with_capacity(grid_t * gh * gw * patch_dim);
    for chunk in frames_chw.chunks(V_TEMPORAL) {
        for hb in 0..(gh / V_MERGE) {
            for wb in 0..(gw / V_MERGE) {
                for mh in 0..V_MERGE {
                    for mw in 0..V_MERGE {
                        let pr = hb * V_MERGE + mh;
                        let pc = wb * V_MERGE + mw;
                        for c in 0..3 {
                            for frame in chunk {
                                for py in 0..V_PATCH {
                                    let y = pr * V_PATCH + py;
                                    let row = c * hw + y * w + pc * V_PATCH;
                                    out.extend_from_slice(&frame[row..row + V_PATCH]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((
        Tensor::from_vec(out, (grid_t * gh * gw, patch_dim), &Device::Cpu)?,
        (grid_t, gh, gw),
    ))
}

fn python_reference_logits(
    dir: &Path,
    prompt_ids: &[u32],
    pv: &Tensor,
    grid: (usize, usize, usize),
    is_video: bool,
) -> anyhow::Result<Vec<f32>> {
    let script = r#"
import json, sys, torch
from safetensors.torch import load_file
from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLConfig
from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration

ckpt_dir = sys.argv[1]
payload = json.loads(sys.stdin.read())
raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
tc = raw_cfg["text_config"]
vc = raw_cfg["vision_config"]
cfg = MiniMaxM3VLConfig(
    image_token_index=raw_cfg["image_token_index"],
    video_token_index=raw_cfg["video_token_index"],
    projector_hidden_size=raw_cfg["projector_hidden_size"],
    tie_word_embeddings=raw_cfg["tie_word_embeddings"],
    vision_config={
        "hidden_size": vc["hidden_size"],
        "intermediate_size": vc["intermediate_size"],
        "num_hidden_layers": vc["num_hidden_layers"],
        "num_attention_heads": vc["num_attention_heads"],
        "num_channels": vc["num_channels"],
        "image_size": vc["image_size"],
        "patch_size": vc["patch_size"],
        "temporal_patch_size": vc["temporal_patch_size"],
        "spatial_merge_size": vc["spatial_merge_size"],
        "hidden_act": vc["hidden_act"],
        "layer_norm_eps": vc["layer_norm_eps"],
        "rope_parameters": {"rope_type": "axial", "rope_theta": vc["rope_theta"]},
        "_attn_implementation": "eager",
    },
    text_config={
        "vocab_size": tc["vocab_size"],
        "hidden_size": tc["hidden_size"],
        "intermediate_size": tc["intermediate_size"],
        "dense_intermediate_size": tc["dense_intermediate_size"],
        "shared_intermediate_size": tc["shared_intermediate_size"],
        "num_hidden_layers": tc["num_hidden_layers"],
        "num_attention_heads": tc["num_attention_heads"],
        "num_key_value_heads": tc["num_key_value_heads"],
        "head_dim": tc["head_dim"],
        "max_position_embeddings": tc["max_position_embeddings"],
        "rms_norm_eps": tc["rms_norm_eps"],
        "num_local_experts": tc["num_local_experts"],
        "num_experts_per_tok": tc["num_experts_per_tok"],
        "routed_scaling_factor": tc["routed_scaling_factor"],
        "rotary_dim": tc["rotary_dim"],
        "swiglu_alpha": tc["swiglu_alpha"],
        "swiglu_limit": tc["swiglu_limit"],
        "tie_word_embeddings": tc["tie_word_embeddings"],
        "moe_layer_freq": tc["moe_layer_freq"],
        "sparse_attention_config": tc["sparse_attention_config"],
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": tc["rope_theta"],
            "partial_rotary_factor": tc["rotary_dim"] / tc["head_dim"],
        },
        "_attn_implementation": "eager",
    },
)
model = MiniMaxM3SparseForConditionalGeneration(cfg).float().eval()

raw = load_file(f"{ckpt_dir}/model.safetensors")
mapped = {}
for k, v in raw.items():
    if k.startswith("language_model."):
        sk = k.removeprefix("language_model.")
        if ".block_sparse_moe.experts." in sk:
            continue
        if ".mlp.gate_proj.weight" in sk or ".mlp.up_proj.weight" in sk:
            continue
        if ".block_sparse_moe.shared_experts.gate_proj.weight" in sk or ".block_sparse_moe.shared_experts.up_proj.weight" in sk:
            continue
        if sk == "lm_head.weight":
            mapped["lm_head.weight"] = v.float()
            continue
        if ".self_attn.index_" in sk:
            sk = sk.replace(".self_attn.index_", ".self_attn.indexer.")
        elif ".block_sparse_moe.gate.weight" in sk:
            sk = sk.replace(".block_sparse_moe.gate.weight", ".mlp.gate.weight")
        elif ".block_sparse_moe.e_score_correction_bias" in sk:
            sk = sk.replace(".block_sparse_moe.e_score_correction_bias", ".mlp.gate.e_score_correction_bias")
        elif ".block_sparse_moe.shared_experts.down_proj.weight" in sk:
            sk = sk.replace(".block_sparse_moe.shared_experts.", ".mlp.shared_experts.")
        mapped["model.language_model." + sk.removeprefix("model.")] = v.float()
    elif k.startswith("vision_tower.vision_model."):
        sk = k.removeprefix("vision_tower.vision_model.")
        sk = sk.replace("embeddings.patch_embedding.weight", "embeddings.proj.weight")
        sk = sk.replace("encoder.layers.", "layers.")
        mapped["model.vision_tower." + sk] = v.float()
    elif k.startswith("multi_modal_projector."):
        mapped["model." + k] = v.float()
    elif k.startswith("patch_merge_mlp."):
        mapped["model.multi_modal_projector.merge_" + k.removeprefix("patch_merge_mlp.")] = v.float()

n_exp = tc["num_local_experts"]
moe_freq = tc["moe_layer_freq"]
for lid in range(tc["num_hidden_layers"]):
    p = f"language_model.model.layers.{lid}"
    dp = f"model.language_model.layers.{lid}"
    if moe_freq[lid] == 0:
        mapped[f"{dp}.mlp.gate_up_proj.weight"] = torch.cat([
            raw[f"{p}.mlp.gate_proj.weight"],
            raw[f"{p}.mlp.up_proj.weight"],
        ], dim=0).float()
    else:
        sp = f"{p}.block_sparse_moe.experts"
        mapped[f"{dp}.mlp.experts.gate_up_proj"] = torch.stack([
            torch.cat([raw[f"{sp}.{e}.w1.weight"], raw[f"{sp}.{e}.w3.weight"]], dim=0)
            for e in range(n_exp)
        ], dim=0).float()
        mapped[f"{dp}.mlp.experts.down_proj"] = torch.stack(
            [raw[f"{sp}.{e}.w2.weight"] for e in range(n_exp)], dim=0
        ).float()
        shp = f"{p}.block_sparse_moe.shared_experts"
        mapped[f"{dp}.mlp.shared_experts.gate_up_proj.weight"] = torch.cat([
            raw[f"{shp}.gate_proj.weight"],
            raw[f"{shp}.up_proj.weight"],
        ], dim=0).float()

missing, unexpected = model.load_state_dict(mapped, strict=True)
assert not missing and not unexpected, (missing, unexpected)

ids = torch.tensor([payload["ids"]], dtype=torch.long)
pv = torch.tensor(payload["pv"], dtype=torch.float32).reshape(payload["pv_shape"])
grid = torch.tensor([payload["grid"]], dtype=torch.long)
with torch.no_grad():
    if payload["is_video"]:
        out = model(input_ids=ids, pixel_values_videos=pv, video_grid_thw=grid, use_cache=False)
    else:
        out = model(input_ids=ids, pixel_values=pv, image_grid_thw=grid, use_cache=False)
print(json.dumps(out.logits[0, -1].float().tolist()))
"#;
    let payload = serde_json::json!({
        "ids": prompt_ids,
        "pv": pv.flatten_all()?.to_vec1::<f32>()?,
        "pv_shape": pv.dims(),
        "grid": [grid.0, grid.1, grid.2],
        "is_video": is_video,
    });
    use std::io::Write;
    let mut child = Command::new("python3")
        .args(["-c", script, &dir.to_string_lossy()])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(payload.to_string().as_bytes())?;
    let output = child.wait_with_output()?;
    anyhow::ensure!(
        output.status.success(),
        "python reference (minimax_m3_vl) failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn load_raw_vl_model(
    tensors: HashMap<String, Tensor>,
    config: &str,
) -> anyhow::Result<MinimaxM3VlModel> {
    let cfg = Config::from_json(config)?;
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
    Ok(MinimaxM3VlModel::new(
        &cfg,
        vb,
        true,
        metadata,
        AttentionImplementation::Eager,
    )?)
}

fn run_raw_forward(
    model: &MinimaxM3VlModel,
    prompt_ids: &[u32],
    pv: Tensor,
    grid: (usize, usize, usize),
    is_video: bool,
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
    let args = Box::new(MinimaxM3VlSpecificArgs {
        clips: vec![MinimaxM3ClipSpec {
            grid,
            hash: None,
            is_video,
        }],
    });
    let logits = model.forward(&input_ids, Some(pv), args, &mut ctx)?;
    Ok(logits.squeeze(0)?.squeeze(0)?.to_vec1::<f32>()?)
}

fn export_minimax_m3_vl_gguf(hf_dir: &Path) -> anyhow::Result<(tempfile::TempDir, String, String)> {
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
    write_mmproj(hf_dir, &gguf_dir.path().join(&mmproj_file), Some("f32"))?;
    Ok((gguf_dir, text_file, mmproj_file))
}

fn image_request(images: Vec<image::DynamicImage>) -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_image_message(
        TextMessageRole::User,
        "Describe this image briefly.",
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
        "Watch this clip briefly.",
        videos,
    ))
    .set_sampler_max_len(MAX_LEN)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1)
}

fn mixed_request(images: Vec<image::DynamicImage>, videos: Vec<VideoInput>) -> RequestBuilder {
    RequestBuilder::from(
        MultimodalMessages::new()
            .add_image_message(TextMessageRole::User, "Image first.", images)
            .add_video_message(TextMessageRole::User, "Then video.", videos),
    )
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

fn encoder_cache_stats(model: &Model) -> anyhow::Result<(usize, usize)> {
    let stats = model.cache_stats()?;
    let cache = stats.data[0]
        .encoder_cache
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("no encoder cache"))?;
    Ok((cache.hits, cache.misses))
}

#[test]
fn minimax_m3_vl_matches_transformers_image_and_video() -> anyhow::Result<()> {
    let (hf_dir, tensors, config) = build_tiny_minimax_m3_vl(WEIGHT_SEED)?;
    let img_model = load_raw_vl_model(tensors.clone(), &config)?;

    // Single image: 56x56 -> (1, 4, 4) -> 4 merged tokens; 18 tokens total (> 4 indexer blocks).
    let img = synthetic_image(IMG_SIZE, IMG_SIZE, 1);
    let (img_pv, img_grid) = patchify_frames(&[&img])?;
    let img_prompt = vec![
        1,
        11,
        42,
        57,
        VISION_START_ID,
        IMAGE_TOKEN_ID,
        IMAGE_TOKEN_ID,
        IMAGE_TOKEN_ID,
        IMAGE_TOKEN_ID,
        VISION_END_ID,
        9,
        101,
        203,
        4,
        15,
        77,
        88,
        120,
    ];
    let py_img = python_reference_logits(hf_dir.path(), &img_prompt, &img_pv, img_grid, false)?;
    let rs_img = run_raw_forward(&img_model, &img_prompt, img_pv, img_grid, false)?;
    let img_diff = assert_max_diff("minimax_m3_vl image parity", &rs_img, &py_img, PARITY_TOL)?;

    // 4-frame video: 56x56 -> (2, 4, 4) -> t=0,1 axial RoPE active, 8 merged tokens (22 tokens total).
    // Use a fresh model instance so the eager KV cache and indexer keys start empty.
    let vid_model = load_raw_vl_model(tensors, &config)?;
    let f0 = synthetic_image(IMG_SIZE, IMG_SIZE, 2);
    let f1 = synthetic_image(IMG_SIZE, IMG_SIZE, 17);
    let f2 = synthetic_image(IMG_SIZE, IMG_SIZE, 33);
    let f3 = synthetic_image(IMG_SIZE, IMG_SIZE, 49);
    let (vid_pv, vid_grid) = patchify_frames(&[&f0, &f1, &f2, &f3])?;
    let vid_prompt = vec![
        1,
        19,
        31,
        VISION_START_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VISION_END_ID,
        VISION_START_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VISION_END_ID,
        44,
        65,
        88,
        120,
        31,
        9,
        77,
    ];
    let py_vid = python_reference_logits(hf_dir.path(), &vid_prompt, &vid_pv, vid_grid, true)?;
    let rs_vid = run_raw_forward(&vid_model, &vid_prompt, vid_pv, vid_grid, true)?;
    let vid_diff = assert_max_diff("minimax_m3_vl video parity", &rs_vid, &py_vid, PARITY_TOL)?;
    eprintln!("minimax_m3_vl parity ok: image={img_diff:.3e}, video={vid_diff:.3e}");
    Ok(())
}

#[tokio::test]
async fn minimax_m3_vl_cpu_media_sensitivity_cache_and_gguf_roundtrip() -> anyhow::Result<()> {
    let (hf_dir, _, _) = build_tiny_minimax_m3_vl(WEIGHT_SEED + 1)?;
    let eager = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_prefix_cache_n(None)
        .with_force_cpu()
        .build()
        .await?;
    let paged = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_prefix_cache_n(Some(16))
        .build()
        .await?;

    let img_a = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 3)];
    let img_b = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 91)];
    let video_a = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 5),
            synthetic_image(IMG_SIZE, IMG_SIZE, 15),
            synthetic_image(IMG_SIZE, IMG_SIZE, 25),
            synthetic_image(IMG_SIZE, IMG_SIZE, 35),
        ],
        2.0,
        None,
    );

    let eager_a = trace(
        &eager
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let (hits, misses) = encoder_cache_stats(&eager)?;
    anyhow::ensure!(
        hits == 0 && misses > 0,
        "first image: {hits} hits, {misses} misses"
    );
    let eager_a_repeat = trace(
        &eager
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let (repeat_hits, repeat_misses) = encoder_cache_stats(&eager)?;
    anyhow::ensure!(
        repeat_hits > 0 && repeat_misses == misses,
        "repeated image: {repeat_hits} hits, {repeat_misses} misses"
    );
    assert_trace_matches(
        "minimax_m3_vl cache repeat",
        &eager_a,
        &eager_a_repeat,
        1e-4,
    );

    let eager_b = trace(&eager.send_chat_request(image_request(img_b)).await?);
    anyhow::ensure!(
        eager_a != eager_b,
        "distinct images produced identical traces: {eager_a:?}"
    );

    let paged_a = trace(
        &paged
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    assert_trace_matches(
        "minimax_m3_vl image eager vs paged",
        &eager_a,
        &paged_a,
        LOGPROB_TOL,
    );
    let paged_a_repeat = trace(
        &paged
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    assert_trace_matches(
        "minimax_m3_vl paged prefix cache repeat",
        &paged_a,
        &paged_a_repeat,
        LOGPROB_TOL,
    );

    let vid_eager = trace(
        &eager
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    let vid_paged = trace(
        &paged
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches(
        "minimax_m3_vl video eager vs paged",
        &vid_eager,
        &vid_paged,
        LOGPROB_TOL,
    );

    let mixed_eager = trace(
        &eager
            .send_chat_request(mixed_request(img_a.clone(), vec![video_a.clone()]))
            .await?,
    );
    let mixed_paged = trace(
        &paged
            .send_chat_request(mixed_request(img_a.clone(), vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches(
        "minimax_m3_vl mixed eager vs paged",
        &mixed_eager,
        &mixed_paged,
        LOGPROB_TOL,
    );

    // Native `minimax-m3` + `minimax_m3` mmproj GGUF round-trip without a base config JSON.
    let (gguf_dir, text_file, mmproj_file) = export_minimax_m3_vl_gguf(hf_dir.path())?;
    let gguf = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![text_file])
        .with_mmproj_files(vec![mmproj_file])
        .with_tokenizer_json(hf_dir.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let gguf_img = trace(&gguf.send_chat_request(image_request(img_a)).await?);
    assert_trace_matches(
        "minimax_m3_vl gguf image vs hf",
        &eager_a,
        &gguf_img,
        LOGPROB_TOL,
    );
    let gguf_vid = trace(&gguf.send_chat_request(video_request(vec![video_a])).await?);
    assert_trace_matches(
        "minimax_m3_vl gguf video vs hf",
        &vid_eager,
        &gguf_vid,
        LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn minimax_m3_vl_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_minimax_m3_vl(WEIGHT_SEED + 2)?;
    let cpu = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let img = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 7)];
    let video = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 9),
            synthetic_image(IMG_SIZE, IMG_SIZE, 19),
            synthetic_image(IMG_SIZE, IMG_SIZE, 29),
            synthetic_image(IMG_SIZE, IMG_SIZE, 39),
        ],
        2.0,
        None,
    );
    let c_img = trace(&cpu.send_chat_request(image_request(img.clone())).await?);
    let g_img = trace(&cuda.send_chat_request(image_request(img)).await?);
    assert_trace_matches(
        "minimax_m3_vl cuda image vs cpu",
        &c_img,
        &g_img,
        CUDA_LOGPROB_TOL,
    );
    let c_vid = trace(
        &cpu.send_chat_request(video_request(vec![video.clone()]))
            .await?,
    );
    let g_vid = trace(&cuda.send_chat_request(video_request(vec![video])).await?);
    assert_trace_matches(
        "minimax_m3_vl cuda video vs cpu",
        &c_vid,
        &g_vid,
        CUDA_LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn minimax_m3_vl_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_minimax_m3_vl(WEIGHT_SEED + 3)?;
    let cpu = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let vk = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let img = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 11)];
    let video = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 13),
            synthetic_image(IMG_SIZE, IMG_SIZE, 23),
            synthetic_image(IMG_SIZE, IMG_SIZE, 33),
            synthetic_image(IMG_SIZE, IMG_SIZE, 43),
        ],
        2.0,
        None,
    );
    let c_img = trace(&cpu.send_chat_request(image_request(img.clone())).await?);
    let v_img = trace(&vk.send_chat_request(image_request(img)).await?);
    assert_trace_matches(
        "minimax_m3_vl vulkan image vs cpu",
        &c_img,
        &v_img,
        VULKAN_LOGPROB_TOL,
    );
    let c_vid = trace(
        &cpu.send_chat_request(video_request(vec![video.clone()]))
            .await?,
    );
    let v_vid = trace(&vk.send_chat_request(video_request(vec![video])).await?);
    assert_trace_matches(
        "minimax_m3_vl vulkan video vs cpu",
        &c_vid,
        &v_vid,
        VULKAN_LOGPROB_TOL,
    );
    Ok(())
}
