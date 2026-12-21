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
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_quant::requantize::{
    DEFAULT_GPTQ_DAMP, Quantizer, RequantizePlan, requantize_source,
};
use inference_tensor::{
    Device, Tensor,
    quantized::{
        QTensor,
        gguf_file::{self, Value as GgufValue},
    },
};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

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
const T_MOE_INTER: usize = 48;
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
    let count: usize = shape.iter().product();
    let data: Vec<f32> = (0..count).map(|_| normal.sample(rng)).collect();
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?)
}

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    Ok((rand_tensor(rng, shape, 0.05)? + 1.0)?)
}

fn write_kimi_tokenizer(dir: &Path) -> anyhow::Result<()> {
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
        for (offset, content) in KIMI_SPECIAL_TOKENS.iter().enumerate() {
            let id = FIRST_SPECIAL_ID + offset;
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
        for (offset, content) in KIMI_SPECIAL_TOKENS.iter().enumerate() {
            let id = FIRST_SPECIAL_ID + offset;
            vocab.insert((*content).to_string(), serde_json::json!(id));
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
    let source = HfGgufSource::open(
        text_stage.path(),
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some("kimi-k2".to_string()),
        },
    )?;
    requantize_source(
        &source,
        &gguf_dir.path().join(&text_file),
        &float_plan(),
        |_, _, _| {},
    )?;

    // Build llama.cpp-layout mmproj GGUF.
    let projector = if is_k25 { "kimik25" } else { "kimivl" };
    let mut meta: Vec<(&str, GgufValue)> = vec![
        ("general.architecture", GgufValue::String("clip".into())),
        ("clip.has_vision_encoder", GgufValue::Bool(true)),
        ("clip.projector_type", GgufValue::String(projector.into())),
        (
            "clip.vision.embedding_length",
            GgufValue::U32(V_HIDDEN as u32),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufValue::U32(V_INTER as u32),
        ),
        ("clip.vision.block_count", GgufValue::U32(V_LAYERS as u32)),
        (
            "clip.vision.attention.head_count",
            GgufValue::U32(V_HEADS as u32),
        ),
        ("clip.vision.patch_size", GgufValue::U32(V_PATCH as u32)),
        (
            "clip.vision.projector.scale_factor",
            GgufValue::U32(V_MERGE as u32),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon",
            GgufValue::F32(1e-5),
        ),
        (
            "clip.vision.projection_dim",
            GgufValue::U32(T_HIDDEN as u32),
        ),
    ];
    if is_k25 {
        meta.push(("vision.pos_emb_height", GgufValue::U32(V_POS_SIDE as u32)));
        meta.push(("vision.pos_emb_width", GgufValue::U32(V_POS_SIDE as u32)));
        meta.push(("vision.pos_emb_time", GgufValue::U32(4)));
    }

    let mut q_tensors: Vec<(String, QTensor)> = Vec::new();
    let push_t =
        |list: &mut Vec<(String, QTensor)>, name: String, t: &Tensor| -> anyhow::Result<()> {
            list.push((
                name,
                QTensor::quantize(
                    &t.contiguous()?,
                    inference_tensor::quantized::GgmlDType::F32,
                )?,
            ));
            Ok(())
        };

    push_t(
        &mut q_tensors,
        "v.patch_embd.weight".into(),
        &tensors["vision_tower.patch_embed.proj.weight"],
    )?;
    push_t(
        &mut q_tensors,
        "v.patch_embd.bias".into(),
        &tensors["vision_tower.patch_embed.proj.bias"],
    )?;
    let pos_emb = &tensors["vision_tower.patch_embed.pos_emb.weight"];
    if is_k25 {
        push_t(&mut q_tensors, "v.position_embd.weight".into(), pos_emb)?;
    } else {
        // `KimiVLModel.modify_tensors` flattens pos_emb to (H*W, C).
        push_t(
            &mut q_tensors,
            "v.position_embd.weight".into(),
            &pos_emb.reshape((V_POS_SIDE * V_POS_SIDE, V_HIDDEN))?,
        )?;
    }
    push_t(
        &mut q_tensors,
        "v.post_ln.weight".into(),
        &tensors["vision_tower.encoder.final_layernorm.weight"],
    )?;
    push_t(
        &mut q_tensors,
        "v.post_ln.bias".into(),
        &tensors["vision_tower.encoder.final_layernorm.bias"],
    )?;

    let head_dim = V_HIDDEN / V_HEADS;
    let permute_qk_weight = |w: &Tensor| -> anyhow::Result<Tensor> {
        Ok(w.reshape((V_HEADS, head_dim / 4, 2, 2, V_HIDDEN))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .reshape((V_HIDDEN, V_HIDDEN))?)
    };
    let permute_qk_bias = |b: &Tensor| -> anyhow::Result<Tensor> {
        Ok(b.reshape((V_HEADS, head_dim / 4, 2, 2))?
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((V_HIDDEN,))?)
    };

    for i in 0..V_LAYERS {
        let p = format!("vision_tower.encoder.blocks.{i}");
        let g = format!("v.blk.{i}");
        push_t(
            &mut q_tensors,
            format!("{g}.ln1.weight"),
            &tensors[&format!("{p}.norm0.weight")],
        )?;
        push_t(
            &mut q_tensors,
            format!("{g}.ln1.bias"),
            &tensors[&format!("{p}.norm0.bias")],
        )?;
        push_t(
            &mut q_tensors,
            format!("{g}.ln2.weight"),
            &tensors[&format!("{p}.norm1.weight")],
        )?;
        push_t(
            &mut q_tensors,
            format!("{g}.ln2.bias"),
            &tensors[&format!("{p}.norm1.bias")],
        )?;
        push_t(
            &mut q_tensors,
            format!("{g}.attn_out.weight"),
            &tensors[&format!("{p}.wo.weight")],
        )?;
        push_t(
            &mut q_tensors,
            format!("{g}.attn_out.bias"),
            &tensors[&format!("{p}.wo.bias")],
        )?;
        push_t(
            &mut q_tensors,
            format!("{g}.ffn_up.weight"),
            &tensors[&format!("{p}.mlp.fc0.weight")],
        )?;
        push_t(
            &mut q_tensors,
            format!("{g}.ffn_up.bias"),
            &tensors[&format!("{p}.mlp.fc0.bias")],
        )?;
        push_t(
            &mut q_tensors,
            format!("{g}.ffn_down.weight"),
            &tensors[&format!("{p}.mlp.fc1.weight")],
        )?;
        push_t(
            &mut q_tensors,
            format!("{g}.ffn_down.bias"),
            &tensors[&format!("{p}.mlp.fc1.bias")],
        )?;

        let wqkv = &tensors[&format!("{p}.wqkv.weight")];
        let bqkv = &tensors[&format!("{p}.wqkv.bias")];
        let wq = wqkv.narrow(0, 0, V_HIDDEN)?;
        let wk = wqkv.narrow(0, V_HIDDEN, V_HIDDEN)?;
        let wv = wqkv.narrow(0, 2 * V_HIDDEN, V_HIDDEN)?;
        let bq = bqkv.narrow(0, 0, V_HIDDEN)?;
        let bk = bqkv.narrow(0, V_HIDDEN, V_HIDDEN)?;
        let bv = bqkv.narrow(0, 2 * V_HIDDEN, V_HIDDEN)?;
        if is_k25 {
            let perm_w = Tensor::cat(
                &[&permute_qk_weight(&wq)?, &permute_qk_weight(&wk)?, &wv],
                0,
            )?;
            let perm_b = Tensor::cat(&[&permute_qk_bias(&bq)?, &permute_qk_bias(&bk)?, &bv], 0)?;
            push_t(&mut q_tensors, format!("{g}.attn_qkv.weight"), &perm_w)?;
            push_t(&mut q_tensors, format!("{g}.attn_qkv.bias"), &perm_b)?;
        } else {
            push_t(&mut q_tensors, format!("{g}.attn_q.weight"), &wq)?;
            push_t(&mut q_tensors, format!("{g}.attn_k.weight"), &wk)?;
            push_t(&mut q_tensors, format!("{g}.attn_v.weight"), &wv)?;
            push_t(&mut q_tensors, format!("{g}.attn_q.bias"), &bq)?;
            push_t(&mut q_tensors, format!("{g}.attn_k.bias"), &bk)?;
            push_t(&mut q_tensors, format!("{g}.attn_v.bias"), &bv)?;
        }
    }

    let (proj_root, l1, l2) = if is_k25 {
        ("mm_projector", "mm_projector.proj.0", "mm_projector.proj.2")
    } else {
        (
            "multi_modal_projector",
            "multi_modal_projector.linear_1",
            "multi_modal_projector.linear_2",
        )
    };
    push_t(
        &mut q_tensors,
        "mm.input_norm.weight".into(),
        &tensors[&format!("{proj_root}.pre_norm.weight")],
    )?;
    push_t(
        &mut q_tensors,
        "mm.input_norm.bias".into(),
        &tensors[&format!("{proj_root}.pre_norm.bias")],
    )?;
    push_t(
        &mut q_tensors,
        "mm.1.weight".into(),
        &tensors[&format!("{l1}.weight")],
    )?;
    push_t(
        &mut q_tensors,
        "mm.1.bias".into(),
        &tensors[&format!("{l1}.bias")],
    )?;
    push_t(
        &mut q_tensors,
        "mm.2.weight".into(),
        &tensors[&format!("{l2}.weight")],
    )?;
    push_t(
        &mut q_tensors,
        "mm.2.bias".into(),
        &tensors[&format!("{l2}.bias")],
    )?;

    let mut file = std::fs::File::create(gguf_dir.path().join(&mmproj_file))?;
    let meta_refs: Vec<(&str, &GgufValue)> = meta.iter().map(|(k, v)| (*k, v)).collect();
    let refs: Vec<(&str, &QTensor)> = q_tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    gguf_file::write(&mut file, &meta_refs, &refs)?;

    Ok((gguf_dir, text_file, mmproj_file))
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
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    assert!(!a.is_empty(), "{label}: empty output");
    for (step, ((ta, la), (tb, lb))) in a.iter().zip(b).enumerate() {
        assert_eq!(ta, tb, "{label} step {step}: token {ta} != {tb}");
        let diff = (la - lb).abs();
        assert!(
            diff < tol,
            "{label} step {step}: logprob {la} vs {lb} (diff {diff})"
        );
    }
}

async fn build_hf_cpu(dir: &Path, paged: bool) -> anyhow::Result<Model> {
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
