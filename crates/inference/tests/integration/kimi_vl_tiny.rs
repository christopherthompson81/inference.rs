//! Tiny random-weight Kimi-VL (`KimiVLForConditionalGeneration` / `MoonViT`) and Kimi-K2.5
//! (`KimiK25ForConditionalGeneration` / `MoonViT3d`) end-to-end tests:
//! bicubic 2D pos_emb interpolation, 2D RoPE, temporal sinusoidal embeddings + `sd2_tpool` video
//! pooling, prefix/encoder caching, native GGUF `deepseek2` + `kimivl`/`kimik25` mmproj loading
//! (with `kimik25` permuted `attn_qkv`), CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;

use inference::{
    GgufModelBuilder, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder,
    PagedAttentionMetaBuilder, RequestBuilder, TextMessageRole, VideoInput,
};
use inference_tensor::Tensor;
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{
    MoonVitMmprojExportSpec, ReferenceLogits, assert_matches_reference_logits, convert_hf_to_gguf,
    llama_quantize_golden, near_one as near_one_std, rand_tensor, run_transformers_reference,
    synthetic_image, trace, transformers_golden, write_extended_tokenizer,
    write_moonvit_mmproj_gguf,
};

const BASE_TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);

const KIMI_SPECIAL_TOKENS: [&str; 11] = [
    "<|im_system|>",
    "<|im_user|>",
    "<|im_assistant|>",
    "<|im_middle|>",
    "<|im_end|>",
    "<|media_start|>",
    "<|media_begin|>",
    "<|media_content|>",
    "<|media_end|>",
    "<|media_pad|>",
    "<|kimi_k25_video_placeholder|>",
];
const FIRST_SPECIAL_ID: usize = 266;
const MEDIA_PAD_ID: usize = FIRST_SPECIAL_ID + 9; // `<|media_pad|>` = 275
const VOCAB: usize = FIRST_SPECIAL_ID + KIMI_SPECIAL_TOKENS.len(); // 277

const V_PATCH: usize = 4;
const V_HIDDEN: usize = 32;
const V_INTER: usize = 64;
const V_LAYERS: usize = 2;
const V_HEADS: usize = 2;
const V_POS_SIDE: usize = 4;
const V_MERGE: usize = 2;

const T_HIDDEN: usize = 64;
const T_INTER: usize = 128;
const T_MOE_INTER: usize = 64;
const T_LAYERS: usize = 2;
const T_HEADS: usize = 2;
const T_EXPERTS: usize = 4;
const T_TOP_K: usize = 2;
const T_NOPE: usize = 16;
const T_V_HEAD: usize = 16;

const WEIGHT_STD: f32 = 0.05;
const MAX_LEN: usize = 4;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

const INT4_GROUP: usize = 32;
const INT4_PER_WORD: usize = 8;
const INT4_HALF_RANGE: f32 = 7.5;
const INT4_PROMPT: [u32; 12] = [11, 57, 203, 4, 98, 140, 33, 77, 19, 64, 222, 5];
const INT4_DECODE_STEPS: usize = 6;
const INT4_TOL: f32 = 3e-2;
#[cfg(feature = "cuda")]
const INT4_CUDA_TOL: f32 = 1e-1;
#[cfg(feature = "vulkan")]
const INT4_VULKAN_TOL: f32 = 1e-1;
const INT4_DECODED_TOL: f32 = 1e-4;
#[cfg(any(feature = "cuda", feature = "vulkan"))]
const INT4_DECODED_GPU_TOL: f32 = 5e-3;

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    near_one_std(rng, shape, 0.05)
}

fn write_kimi_tokenizer(dir: &Path) -> anyhow::Result<()> {
    write_extended_tokenizer(dir, BASE_TOKENIZER, FIRST_SPECIAL_ID, &KIMI_SPECIAL_TOKENS)?;
    std::fs::write(
        dir.join("preprocessor_config.json"),
        serde_json::json!({
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5]
        })
        .to_string(),
    )?;
    Ok(())
}

struct TinySpec {
    is_k25: bool,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    seed: u64,
}

/// The published K2.5 and K2.6 `quantization_config`, which sits in the text config.
fn int4_quantization_config() -> serde_json::Value {
    serde_json::json!({
        "config_groups": {
            "group_0": {
                "input_activations": null,
                "output_activations": null,
                "targets": ["Linear"],
                "weights": {
                    "actorder": null,
                    "block_structure": null,
                    "dynamic": false,
                    "group_size": 32,
                    "num_bits": 4,
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "group",
                    "symmetric": true,
                    "type": "int"
                }
            }
        },
        "format": "pack-quantized",
        "ignore": [
            "re:.*self_attn.*",
            "re:.*shared_experts.*",
            "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
            "re:.*lm_head.*",
            "re:vision_tower.*",
            "re:mm_projector.*"
        ],
        "kv_cache_scheme": null,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed"
    })
}

/// A weight as compressed-tensors' `pack-quantized` int4 stores it: 8 codes `q + 8` to an I32, the first in the low
/// bits, and a BF16 scale to each 32 values; with them the values this leaves.
fn pack_int4(weight: &Tensor) -> anyhow::Result<([(&'static str, Tensor); 3], Tensor)> {
    let cpu = &inference_tensor::Device::Cpu;
    let (rows, cols) = weight.dims2()?;
    let values = weight.flatten_all()?.to_vec1::<f32>()?;
    let scales = values
        .as_chunks::<INT4_GROUP>()
        .0
        .iter()
        .map(|group| group.iter().fold(0f32, |m, v| m.max(v.abs())) / INT4_HALF_RANGE)
        .collect::<Vec<_>>();
    let scales = Tensor::from_vec(scales, (rows, cols / INT4_GROUP), cpu)?
        .to_dtype(inference_tensor::DType::BF16)?;
    let rounded = scales
        .to_dtype(inference_tensor::DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut decoded = Vec::with_capacity(values.len());
    let words = values
        .as_chunks::<INT4_PER_WORD>()
        .0
        .iter()
        .enumerate()
        .map(|(i, chunk)| {
            let scale = rounded[i * INT4_PER_WORD / INT4_GROUP];
            let codes = chunk.map(|v| (v / scale).round_ties_even().clamp(-8.0, 7.0));
            decoded.extend(codes.map(|q| q * scale));
            let word = codes.iter().rev();
            word.fold(0u32, |word, q| word << 4 | (q + 8.0) as u32) as i32
        })
        .collect::<Vec<_>>();
    let packed = [
        (
            "weight_packed",
            Tensor::from_vec(words, (rows, cols / INT4_PER_WORD), cpu)?,
        ),
        ("weight_scale", scales),
        (
            "weight_shape",
            Tensor::from_vec(vec![rows as i32, cols as i32], 2, cpu)?,
        ),
    ];
    Ok((packed, Tensor::from_vec(decoded, (rows, cols), cpu)?))
}

/// The published K2.5: its config's keys, tensor names, dtypes and quantization, with small sizes; or, `decoded`, the
/// same values with none.
pub(crate) fn build_tiny_k25_int4(decoded: bool) -> anyhow::Result<tempfile::TempDir> {
    let spec = TinySpec {
        is_k25: true,
        kv_lora_rank: 32,
        qk_rope_head_dim: 16,
        seed: 0x4B32_3504,
    };
    let (dir, tensors, mut config) = build_tiny_checkpoint(&spec)?;
    let vision = config["vision_config"].take();
    config["vision_config"] = serde_json::json!({
        "init_pos_emb_height": V_POS_SIDE,
        "init_pos_emb_time": 4,
        "init_pos_emb_width": V_POS_SIDE,
        "merge_kernel_size": [V_MERGE, V_MERGE],
        "merge_type": "sd2_tpool",
        "mm_hidden_size": V_HIDDEN,
        "mm_projector_type": "patchmerger",
        "patch_size": V_PATCH,
        "pos_emb_type": "divided_fixed",
        "projector_hidden_act": "gelu",
        "projector_ln_eps": vision["projector_ln_eps"],
        "text_hidden_size": T_HIDDEN,
        "video_attn_type": "spatial_temporal",
        "vt_hidden_size": V_HIDDEN,
        "vt_intermediate_size": V_INTER,
        "vt_num_attention_heads": V_HEADS,
        "vt_num_hidden_layers": V_LAYERS
    });
    config["dtype"] = "bfloat16".into();
    config["use_unified_vision_chunk"] = true.into();
    config["video_placeholder"] = "<|kimi_k25_video_placeholder|>".into();
    let text = &mut config["text_config"];
    text["model_type"] = "kimi_k2".into();
    text["rope_theta"] = 50000.0.into();
    text["rope_scaling"] = serde_json::json!({
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 64.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 4096,
        "type": "yarn"
    });
    text["num_nextn_predict_layers"] = 0.into();
    if !decoded {
        text["quantization_config"] = int4_quantization_config();
    }
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let mut stored = HashMap::new();
    for (name, tensor) in tensors {
        if name.contains(".mlp.experts.") {
            let module = name.strip_suffix("weight").expect("experts hold weights");
            let (packed, values) = pack_int4(&tensor)?;
            if decoded {
                stored.insert(name, values);
                continue;
            }
            for (part, tensor) in packed {
                stored.insert(format!("{module}{part}"), tensor);
            }
        } else if name.ends_with("e_score_correction_bias") {
            stored.insert(name, tensor);
        } else {
            stored.insert(name, tensor.to_dtype(inference_tensor::DType::BF16)?);
        }
    }
    inference_tensor::safetensors::save(&stored, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn k25_int4_reference(dir: &Path) -> anyhow::Result<ReferenceLogits> {
    transformers_golden("kimi_k25_int4", || {
        run_transformers_reference(
            "pack_quantized",
            &serde_json::json!({
                "ckpt_dir": dir.to_string_lossy(),
                "config": "text_config",
                "prefix": "language_model.",
                "prompt": INT4_PROMPT,
                "decode_steps": INT4_DECODE_STEPS,
            }),
        )
    })
}

fn build_tiny_checkpoint(
    spec: &TinySpec,
) -> anyhow::Result<(
    tempfile::TempDir,
    HashMap<String, Tensor>,
    serde_json::Value,
)> {
    let dir = tempfile::tempdir()?;
    write_kimi_tokenizer(dir.path())?;

    let q_lora_rank: Option<usize> = if spec.is_k25 { Some(16) } else { None };
    let mut vision_cfg = serde_json::json!({
        "patch_size": V_PATCH,
        "hidden_size": V_HIDDEN,
        "intermediate_size": V_INTER,
        "num_hidden_layers": V_LAYERS,
        "num_attention_heads": V_HEADS,
        "init_pos_emb_height": V_POS_SIDE,
        "init_pos_emb_width": V_POS_SIDE,
        "merge_kernel_size": [V_MERGE, V_MERGE],
        "layer_norm_eps": 1e-5,
    });
    if spec.is_k25 {
        vision_cfg["init_pos_emb_time"] = serde_json::json!(4);
        vision_cfg["projector_ln_eps"] = serde_json::json!(1e-5);
    }

    let text_cfg = serde_json::json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "vocab_size": VOCAB,
        "max_position_embeddings": 256,
        "hidden_size": T_HIDDEN,
        "intermediate_size": T_INTER,
        "moe_intermediate_size": T_MOE_INTER,
        "num_hidden_layers": T_LAYERS,
        "num_attention_heads": T_HEADS,
        "num_key_value_heads": T_HEADS,
        "n_shared_experts": 1,
        "n_routed_experts": T_EXPERTS,
        "routed_scaling_factor": if spec.is_k25 { 2.827 } else { 2.446 },
        "kv_lora_rank": spec.kv_lora_rank,
        "q_lora_rank": q_lora_rank,
        "qk_rope_head_dim": spec.qk_rope_head_dim,
        "v_head_dim": T_V_HEAD,
        "qk_nope_head_dim": T_NOPE,
        "topk_method": "noaux_tc",
        "n_group": 1,
        "topk_group": 1,
        "num_experts_per_tok": T_TOP_K,
        "moe_layer_freq": 1,
        "first_k_dense_replace": 1,
        "norm_topk_prob": true,
        "scoring_func": "sigmoid",
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "attention_bias": false,
        "tie_word_embeddings": false
    });

    let config = serde_json::json!({
        "architectures": [if spec.is_k25 { "KimiK25ForConditionalGeneration" } else { "KimiVLForConditionalGeneration" }],
        "model_type": if spec.is_k25 { "kimi_k25" } else { "kimi_vl" },
        "media_placeholder_token_id": MEDIA_PAD_ID,
        "vision_config": vision_cfg,
        "text_config": text_cfg,
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;

    let mut rng = StdRng::seed_from_u64(spec.seed);
    let mut tensors: HashMap<String, Tensor> = HashMap::new();

    // MoonViT / MoonViT3d vision weights
    tensors.insert(
        "vision_tower.patch_embed.proj.weight".into(),
        rand_tensor(&mut rng, &[V_HIDDEN, 3, V_PATCH, V_PATCH], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.patch_embed.proj.bias".into(),
        rand_tensor(&mut rng, &[V_HIDDEN], 0.02)?,
    );
    tensors.insert(
        "vision_tower.patch_embed.pos_emb.weight".into(),
        rand_tensor(&mut rng, &[V_POS_SIDE, V_POS_SIDE, V_HIDDEN], WEIGHT_STD)?,
    );
    for i in 0..V_LAYERS {
        let p = format!("vision_tower.encoder.blocks.{i}");
        tensors.insert(
            format!("{p}.norm0.weight"),
            near_one(&mut rng, &[V_HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.norm0.bias"),
            rand_tensor(&mut rng, &[V_HIDDEN], 0.02)?,
        );
        tensors.insert(
            format!("{p}.norm1.weight"),
            near_one(&mut rng, &[V_HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.norm1.bias"),
            rand_tensor(&mut rng, &[V_HIDDEN], 0.02)?,
        );
        tensors.insert(
            format!("{p}.wqkv.weight"),
            rand_tensor(&mut rng, &[3 * V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.wqkv.bias"),
            rand_tensor(&mut rng, &[3 * V_HIDDEN], 0.02)?,
        );
        tensors.insert(
            format!("{p}.wo.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.wo.bias"),
            rand_tensor(&mut rng, &[V_HIDDEN], 0.02)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc0.weight"),
            rand_tensor(&mut rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc0.bias"),
            rand_tensor(&mut rng, &[V_INTER], 0.02)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc1.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc1.bias"),
            rand_tensor(&mut rng, &[V_HIDDEN], 0.02)?,
        );
    }
    tensors.insert(
        "vision_tower.encoder.final_layernorm.weight".into(),
        near_one(&mut rng, &[V_HIDDEN])?,
    );
    tensors.insert(
        "vision_tower.encoder.final_layernorm.bias".into(),
        rand_tensor(&mut rng, &[V_HIDDEN], 0.02)?,
    );

    // PatchMergerMLP projector
    let merged_dim = V_HIDDEN * V_MERGE * V_MERGE;
    let (proj_root, l1, l2) = if spec.is_k25 {
        ("mm_projector", "mm_projector.proj.0", "mm_projector.proj.2")
    } else {
        (
            "multi_modal_projector",
            "multi_modal_projector.linear_1",
            "multi_modal_projector.linear_2",
        )
    };
    tensors.insert(
        format!("{proj_root}.pre_norm.weight"),
        near_one(&mut rng, &[V_HIDDEN])?,
    );
    tensors.insert(
        format!("{proj_root}.pre_norm.bias"),
        rand_tensor(&mut rng, &[V_HIDDEN], 0.02)?,
    );
    tensors.insert(
        format!("{l1}.weight"),
        rand_tensor(&mut rng, &[merged_dim, merged_dim], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l1}.bias"),
        rand_tensor(&mut rng, &[merged_dim], 0.02)?,
    );
    tensors.insert(
        format!("{l2}.weight"),
        rand_tensor(&mut rng, &[T_HIDDEN, merged_dim], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l2}.bias"),
        rand_tensor(&mut rng, &[T_HIDDEN], 0.02)?,
    );

    // DeepSeek-V3 text weights under `language_model.`
    tensors.insert(
        "language_model.model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], 0.1)?,
    );
    tensors.insert(
        "language_model.model.norm.weight".into(),
        near_one(&mut rng, &[T_HIDDEN])?,
    );
    tensors.insert(
        "language_model.lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], 0.1)?,
    );
    let q_head = T_NOPE + spec.qk_rope_head_dim;
    for i in 0..T_LAYERS {
        let lp = format!("language_model.model.layers.{i}");
        tensors.insert(
            format!("{lp}.input_layernorm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
        tensors.insert(
            format!("{lp}.post_attention_layernorm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
        if let Some(qr) = q_lora_rank {
            tensors.insert(
                format!("{lp}.self_attn.q_a_proj.weight"),
                rand_tensor(&mut rng, &[qr, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{lp}.self_attn.q_a_layernorm.weight"),
                near_one(&mut rng, &[qr])?,
            );
            tensors.insert(
                format!("{lp}.self_attn.q_b_proj.weight"),
                rand_tensor(&mut rng, &[T_HEADS * q_head, qr], WEIGHT_STD)?,
            );
        } else {
            tensors.insert(
                format!("{lp}.self_attn.q_proj.weight"),
                rand_tensor(&mut rng, &[T_HEADS * q_head, T_HIDDEN], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
            rand_tensor(
                &mut rng,
                &[spec.kv_lora_rank + spec.qk_rope_head_dim, T_HIDDEN],
                WEIGHT_STD,
            )?,
        );
        tensors.insert(
            format!("{lp}.self_attn.kv_a_layernorm.weight"),
            near_one(&mut rng, &[spec.kv_lora_rank])?,
        );
        tensors.insert(
            format!("{lp}.self_attn.kv_b_proj.weight"),
            rand_tensor(
                &mut rng,
                &[T_HEADS * (T_NOPE + T_V_HEAD), spec.kv_lora_rank],
                WEIGHT_STD,
            )?,
        );
        tensors.insert(
            format!("{lp}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[T_HIDDEN, T_HEADS * T_V_HEAD], WEIGHT_STD)?,
        );
        if i == 0 {
            tensors.insert(
                format!("{lp}.mlp.gate_proj.weight"),
                rand_tensor(&mut rng, &[T_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{lp}.mlp.up_proj.weight"),
                rand_tensor(&mut rng, &[T_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{lp}.mlp.down_proj.weight"),
                rand_tensor(&mut rng, &[T_HIDDEN, T_INTER], WEIGHT_STD)?,
            );
        } else {
            // Larger router std prevents top-k tie flips under GPU float rounding.
            tensors.insert(
                format!("{lp}.mlp.gate.weight"),
                rand_tensor(&mut rng, &[T_EXPERTS, T_HIDDEN], 0.5)?,
            );
            tensors.insert(
                format!("{lp}.mlp.gate.e_score_correction_bias"),
                rand_tensor(&mut rng, &[T_EXPERTS], 0.05)?,
            );
            for e in 0..T_EXPERTS {
                let ep = format!("{lp}.mlp.experts.{e}");
                tensors.insert(
                    format!("{ep}.gate_proj.weight"),
                    rand_tensor(&mut rng, &[T_MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{ep}.up_proj.weight"),
                    rand_tensor(&mut rng, &[T_MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{ep}.down_proj.weight"),
                    rand_tensor(&mut rng, &[T_HIDDEN, T_MOE_INTER], WEIGHT_STD)?,
                );
            }
            tensors.insert(
                format!("{lp}.mlp.shared_experts.gate_proj.weight"),
                rand_tensor(&mut rng, &[T_MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{lp}.mlp.shared_experts.up_proj.weight"),
                rand_tensor(&mut rng, &[T_MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{lp}.mlp.shared_experts.down_proj.weight"),
                rand_tensor(&mut rng, &[T_HIDDEN, T_MOE_INTER], WEIGHT_STD)?,
            );
        }
    }

    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    Ok((dir, tensors, config))
}

/// Converts the text side to a `deepseek2` GGUF and writes a llama.cpp-layout `kimivl` or `kimik25`
/// mmproj GGUF (including `KimiK25Model.permute` on `wq`/`wk` weights & biases for `kimik25`).
fn export_text_and_mmproj_gguf(
    hf_dir: &Path,
    tensors: &HashMap<String, Tensor>,
    config: &serde_json::Value,
    is_k25: bool,
) -> anyhow::Result<(tempfile::TempDir, String, String)> {
    // Stage a standalone DeepSeekV3 text dir so HfGgufSource converts it to `deepseek2` GGUF.
    let text_stage = tempfile::tempdir()?;
    std::fs::copy(
        hf_dir.join("tokenizer.json"),
        text_stage.path().join("tokenizer.json"),
    )?;
    std::fs::copy(
        hf_dir.join("tokenizer_config.json"),
        text_stage.path().join("tokenizer_config.json"),
    )?;
    std::fs::write(
        text_stage.path().join("config.json"),
        serde_json::to_string_pretty(&config["text_config"])?,
    )?;
    let mut text_only: HashMap<String, Tensor> = HashMap::new();
    for (k, v) in tensors {
        if let Some(rest) = k.strip_prefix("language_model.") {
            text_only.insert(rest.to_string(), v.clone());
        }
    }
    inference_tensor::safetensors::save(&text_only, text_stage.path().join("model.safetensors"))?;

    let gguf_dir = tempfile::tempdir()?;
    let text_file = "text.gguf".to_string();
    let mmproj_file = "mmproj.gguf".to_string();
    convert_hf_to_gguf(
        text_stage.path(),
        &gguf_dir.path().join(&text_file),
        "kimi-k2",
    )?;
    let (projector, pos_emb_dims, flatten_pos_emb_side, proj_root, proj_l1, proj_l2) = if is_k25 {
        (
            "kimik25",
            Some((V_POS_SIDE, V_POS_SIDE, 4)),
            None,
            "mm_projector",
            "mm_projector.proj.0",
            "mm_projector.proj.2",
        )
    } else {
        (
            "kimivl",
            None,
            Some(V_POS_SIDE),
            "multi_modal_projector",
            "multi_modal_projector.linear_1",
            "multi_modal_projector.linear_2",
        )
    };
    write_moonvit_mmproj_gguf(
        &gguf_dir.path().join(&mmproj_file),
        tensors,
        &MoonVitMmprojExportSpec {
            projector_type: projector,
            v_hidden: V_HIDDEN,
            v_inter: V_INTER,
            v_layers: V_LAYERS,
            v_heads: V_HEADS,
            v_patch: V_PATCH,
            v_merge: V_MERGE,
            t_hidden: T_HIDDEN,
            pos_emb_dims,
            flatten_pos_emb_side,
            fused_qkv_permuted: is_k25,
            proj_root,
            proj_l1,
            proj_l2,
        },
    )?;

    Ok((gguf_dir, text_file, mmproj_file))
}

fn assert_trace_matches(label: &str, a: &[(u32, f32)], b: &[(u32, f32)], tol: f32) {
    assert!(!a.is_empty(), "{label}: empty output");
    crate::tiny_harness::assert_trace_matches(label, a, b, tol);
}

pub(crate) fn build_tiny_kimi_vl() -> anyhow::Result<tempfile::TempDir> {
    let spec = TinySpec {
        is_k25: false,
        kv_lora_rank: 32,
        qk_rope_head_dim: 16,
        seed: 0x4B56_4C01,
    };
    Ok(build_tiny_checkpoint(&spec)?.0)
}

pub(crate) async fn build_hf_cpu(dir: &Path, paged: bool) -> anyhow::Result<Model> {
    let mut b = MultimodalModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(Some(16));
    if paged {
        b = b.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(b.build().await?)
}

fn image_request(images: Vec<image::DynamicImage>) -> RequestBuilder {
    crate::tiny_harness::image_request("Describe.", images, MAX_LEN)
}

#[tokio::test]
async fn kimi_vl_tiny_images_expand_cache_and_match_gguf() -> anyhow::Result<()> {
    let spec = TinySpec {
        is_k25: false,
        kv_lora_rank: 32,
        qk_rope_head_dim: 16,
        seed: 0x4B56_4C01,
    };
    let (hf_dir, tensors, config) = build_tiny_checkpoint(&spec)?;
    let hf_model = build_hf_cpu(hf_dir.path(), false).await?;

    // (16x24 -> 6x4 patches -> 3x2 = 6 merged tokens) + (16x16 -> 4x4 patches -> 2x2 = 4 merged tokens)
    let imgs = vec![synthetic_image(16, 24, 1), synthetic_image(16, 16, 2)];
    let first = hf_model
        .send_chat_request(image_request(imgs.clone()))
        .await?;
    let repeat = hf_model
        .send_chat_request(image_request(imgs.clone()))
        .await?;
    let first_trace = trace(&first);
    assert_trace_matches(
        "kimi_vl repeat cache",
        &first_trace,
        &trace(&repeat),
        LOGPROB_TOL,
    );

    // Native GGUF `deepseek2` + `kimivl` mmproj (no base HF repository).
    let (gguf_dir, text_file, mmproj_file) =
        export_text_and_mmproj_gguf(hf_dir.path(), &tensors, &config, false)?;
    let gguf_model = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![text_file])
        .with_mmproj_files(vec![mmproj_file])
        .with_tokenizer_json(hf_dir.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(Some(16))
        .build()
        .await?;
    let gguf_resp = gguf_model.send_chat_request(image_request(imgs)).await?;
    assert_trace_matches(
        "kimi_vl gguf vs hf",
        &first_trace,
        &trace(&gguf_resp),
        LOGPROB_TOL,
    );
    Ok(())
}

// llama-quantize writes four dims for every tensor, whatever its rank
#[tokio::test]
async fn kimi_vl_mmproj_llama_quantize_rewrote_loads_as_before() -> anyhow::Result<()> {
    let spec = TinySpec {
        is_k25: false,
        kv_lora_rank: 32,
        qk_rope_head_dim: 16,
        seed: 0x4B56_4C01,
    };
    let (hf_dir, tensors, config) = build_tiny_checkpoint(&spec)?;
    let (gguf_dir, text_file, mmproj_file) =
        export_text_and_mmproj_gguf(hf_dir.path(), &tensors, &config, false)?;
    let rewritten = llama_quantize_golden(
        "kimi_vl_mmproj_requantized.gguf",
        &gguf_dir.path().join(&mmproj_file),
    )?;
    let rewritten_file = "requantized.gguf".to_string();
    std::fs::copy(rewritten, gguf_dir.path().join(&rewritten_file))?;
    let mut traces = Vec::new();
    for mmproj in [mmproj_file, rewritten_file] {
        let model =
            GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![text_file.clone()])
                .with_mmproj_files(vec![mmproj])
                .with_tokenizer_json(hf_dir.path().join("tokenizer.json").to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu()
                .build()
                .await?;
        let images = vec![synthetic_image(16, 24, 1), synthetic_image(16, 16, 2)];
        traces.push(trace(
            &model.send_chat_request(image_request(images)).await?,
        ));
    }
    assert_eq!(traces[0].len(), MAX_LEN);
    assert_eq!(traces[0], traces[1]);
    Ok(())
}

#[tokio::test]
async fn kimi_k25_tiny_image_video_cache_and_match_gguf() -> anyhow::Result<()> {
    let spec = TinySpec {
        is_k25: true,
        kv_lora_rank: 32,
        qk_rope_head_dim: 16,
        seed: 0x4B32_3502,
    };
    let (hf_dir, tensors, config) = build_tiny_checkpoint(&spec)?;
    let hf_model = build_hf_cpu(hf_dir.path(), false).await?;

    // Non-square image (24x16 -> 4x6 patches -> 2x3 = 6 merged tokens) + cached repeat
    let imgs = vec![synthetic_image(24, 16, 3)];
    let img_first = hf_model
        .send_chat_request(image_request(imgs.clone()))
        .await?;
    let img_repeat = hf_model
        .send_chat_request(image_request(imgs.clone()))
        .await?;
    let img_trace = trace(&img_first);
    assert_trace_matches(
        "kimi_k25 image repeat",
        &img_trace,
        &trace(&img_repeat),
        LOGPROB_TOL,
    );

    // 3-frame video chunk exercising `MoonViT3d` temporal sinusoid + `sd2_tpool` temporal mean pooling
    let video = VideoInput::from_frames(
        vec![
            synthetic_image(16, 16, 10),
            synthetic_image(16, 16, 20),
            synthetic_image(16, 16, 30),
        ],
        2.0,
        None,
    );
    let vid_req = RequestBuilder::from(MultimodalMessages::new().add_video_message(
        TextMessageRole::User,
        "Watch.",
        vec![video.clone()],
    ))
    .set_sampler_max_len(MAX_LEN)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1);
    let vid_resp = hf_model.send_chat_request(vid_req).await?;
    let vid_trace = trace(&vid_resp);
    assert_eq!(vid_trace.len(), MAX_LEN);

    // Native GGUF `deepseek2` + `kimik25` mmproj (with permuted `wq`/`wk` inside fused `attn_qkv`).
    let (gguf_dir, text_file, mmproj_file) =
        export_text_and_mmproj_gguf(hf_dir.path(), &tensors, &config, true)?;
    let gguf_model = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![text_file])
        .with_mmproj_files(vec![mmproj_file])
        .with_tokenizer_json(hf_dir.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(Some(16))
        .build()
        .await?;
    let gguf_img = gguf_model.send_chat_request(image_request(imgs)).await?;
    assert_trace_matches(
        "kimi_k25 gguf image vs hf",
        &img_trace,
        &trace(&gguf_img),
        LOGPROB_TOL,
    );

    let gguf_vid_req = RequestBuilder::from(MultimodalMessages::new().add_video_message(
        TextMessageRole::User,
        "Watch.",
        vec![video],
    ))
    .set_sampler_max_len(MAX_LEN)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1);
    let gguf_vid = gguf_model.send_chat_request(gguf_vid_req).await?;
    assert_trace_matches(
        "kimi_k25 gguf video vs hf",
        &vid_trace,
        &trace(&gguf_vid),
        LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn kimi_vl_and_k25_tiny_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    for (is_k25, seed) in [(false, 0x4B56_C001), (true, 0x4B32_C002)] {
        let spec = TinySpec {
            is_k25,
            kv_lora_rank: 512,
            qk_rope_head_dim: 64,
            seed,
        };
        let (hf_dir, _, _) = build_tiny_checkpoint(&spec)?;
        let cpu = build_hf_cpu(hf_dir.path(), false).await?;
        let cuda = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .build()
            .await?;
        let imgs = vec![synthetic_image(24, 16, 7)];
        let cpu_resp = cpu.send_chat_request(image_request(imgs.clone())).await?;
        let cuda_resp = cuda.send_chat_request(image_request(imgs)).await?;
        assert_trace_matches(
            if is_k25 {
                "kimi_k25 cuda vs cpu"
            } else {
                "kimi_vl cuda vs cpu"
            },
            &trace(&cpu_resp),
            &trace(&cuda_resp),
            CUDA_LOGPROB_TOL,
        );
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn kimi_vl_and_k25_tiny_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    for (is_k25, seed) in [(false, 0x4B56_A001), (true, 0x4B32_A002)] {
        let spec = TinySpec {
            is_k25,
            kv_lora_rank: 32,
            qk_rope_head_dim: 16,
            seed,
        };
        let (hf_dir, _, _) = build_tiny_checkpoint(&spec)?;
        let cpu = build_hf_cpu(hf_dir.path(), false).await?;
        let vk = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .build()
            .await?;
        let imgs = vec![synthetic_image(24, 16, 9)];
        let cpu_resp = cpu.send_chat_request(image_request(imgs.clone())).await?;
        let vk_resp = vk.send_chat_request(image_request(imgs)).await?;
        assert_trace_matches(
            if is_k25 {
                "kimi_k25 vulkan vs cpu"
            } else {
                "kimi_vl vulkan vs cpu"
            },
            &trace(&cpu_resp),
            &trace(&vk_resp),
            VULKAN_LOGPROB_TOL,
        );
    }
    Ok(())
}

#[tokio::test]
async fn kimi_k25_int4_experts_match_transformers() -> anyhow::Result<()> {
    // the reference's cache is F32, ours F16 by default
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_k25_int4(false)?;
    let reference = k25_int4_reference(dir.path())?;
    for paged in [false, true] {
        let label = format!("kimi_k25 int4 cpu paged={paged}");
        let model = build_hf_cpu(dir.path(), paged).await?;
        assert_matches_reference_logits(&label, &model, &INT4_PROMPT, &reference, INT4_TOL).await?;
    }
    // Q4_0's kernels round activations to int8; without that the two engines agree far closer
    let dir = build_tiny_k25_int4(true)?;
    let model = build_hf_cpu(dir.path(), true).await?;
    let label = "kimi_k25 int4 decoded";
    let tol = INT4_DECODED_TOL;
    assert_matches_reference_logits(label, &model, &INT4_PROMPT, &reference, tol).await?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "vulkan"))]
async fn k25_int4_matches_on(device: &str, packed_tol: f32) -> anyhow::Result<()> {
    let reference = k25_int4_reference(build_tiny_k25_int4(false)?.path())?;
    // the last keeps the experts in host memory, most of them cached on the device
    for (decoded, paged, cached, tol) in [
        (true, true, None, INT4_DECODED_GPU_TOL),
        (false, false, None, packed_tol),
        (false, true, None, packed_tol),
        (false, true, Some(T_EXPERTS - 1), packed_tol),
    ] {
        let dir = build_tiny_k25_int4(decoded)?;
        let label =
            format!("kimi_k25 int4 {device} decoded={decoded} paged={paged} cached={cached:?}");
        let mut builder = MultimodalModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device(device);
        if paged {
            builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
        }
        if let Some(experts) = cached {
            builder = builder.with_moe_expert_cache(experts);
        }
        let model = builder.build().await?;
        assert_matches_reference_logits(&label, &model, &INT4_PROMPT, &reference, tol).await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn kimi_k25_int4_experts_cuda_match_transformers() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    k25_int4_matches_on("cuda:0", INT4_CUDA_TOL).await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn kimi_k25_int4_experts_vulkan_match_transformers() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    k25_int4_matches_on("vulkan:0", INT4_VULKAN_TOL).await
}
