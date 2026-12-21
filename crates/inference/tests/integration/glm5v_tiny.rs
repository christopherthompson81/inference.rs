//! Tiny random-weight GLM-5V (`Glm5vForConditionalGeneration`) end-to-end tests:
//! MoonViT3d image and temporal-chunked video encoding, sensitivity and encoder cache hits,
//! root `model.*` GLM-MoE-DSA text weights with shared DSA indexers, optional built-in NextN/MTP,
//! native GGUF `glm-dsa` + `kimik25` mmproj round-trip, CUDA paged MLA, and Vulkan paged cache.

use std::collections::HashMap;
use std::path::Path;

use inference::{
    GgufModelBuilder, ModelDType, MultimodalMessages, MultimodalModelBuilder,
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

const GLM5V_SPECIAL_TOKENS: [&str; 4] = [
    "<|begin_of_image|>",
    "<|image|>",
    "<|end_of_image|>",
    "<|glm5v_video_placeholder|>",
];
const FIRST_SPECIAL_ID: usize = 266;
const IMAGE_TOKEN_ID: usize = FIRST_SPECIAL_ID + 1;
const VOCAB: usize = FIRST_SPECIAL_ID + GLM5V_SPECIAL_TOKENS.len();

const V_PATCH: usize = 4;
const V_HIDDEN: usize = 32;
const V_INTER: usize = 64;
const V_LAYERS: usize = 2;
const V_HEADS: usize = 2;
const V_POS_SIDE: usize = 4;
const V_POS_TIME: usize = 2;
const V_MERGE: usize = 2;

const T_HIDDEN: usize = 64;
const T_INTER: usize = 128;
const T_MOE_INTER: usize = 48;
const T_LAYERS: usize = 2;
const T_HEADS: usize = 2;
const T_EXPERTS: usize = 4;
const T_TOP_K: usize = 2;
const T_Q_LORA: usize = 32;
const T_KV_LORA: usize = 32;
const T_NOPE: usize = 16;
const T_ROPE: usize = 16;
const T_V_HEAD: usize = 16;
const T_INDEX_HEADS: usize = 8;
const T_INDEX_HEAD_DIM: usize = 32;
const T_SPARSE_TOPK: usize = 6;
const MAX_POS: usize = 256;

const WEIGHT_STD: f32 = 0.05;
const WEIGHT_SEED: u64 = 0x6150_5701;
const MAX_LEN: usize = 4;
#[cfg(not(any(all(feature = "cuda", target_family = "unix"), feature = "metal")))]
const MTP_N_PREDICT: usize = 2;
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

fn write_glm5v_tokenizer(dir: &Path) -> anyhow::Result<()> {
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
        for (offset, content) in GLM5V_SPECIAL_TOKENS.iter().enumerate() {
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
        for (offset, content) in GLM5V_SPECIAL_TOKENS.iter().enumerate() {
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

fn build_tiny_glm5v(
    with_mtp: bool,
) -> anyhow::Result<(
    tempfile::TempDir,
    HashMap<String, Tensor>,
    serde_json::Value,
)> {
    let dir = tempfile::tempdir()?;
    write_glm5v_tokenizer(dir.path())?;

    let indexer_types = ["full", "shared"];
    let mut text_config = serde_json::json!({
        "model_type": "glm_moe_dsa",
        "vocab_size": VOCAB,
        "hidden_size": T_HIDDEN,
        "intermediate_size": T_INTER,
        "moe_intermediate_size": T_MOE_INTER,
        "num_hidden_layers": T_LAYERS,
        "num_attention_heads": T_HEADS,
        "num_key_value_heads": T_HEADS,
        "n_shared_experts": 1,
        "n_routed_experts": T_EXPERTS,
        "routed_scaling_factor": 2.5,
        "kv_lora_rank": T_KV_LORA,
        "q_lora_rank": T_Q_LORA,
        "qk_rope_head_dim": T_ROPE,
        "v_head_dim": T_V_HEAD,
        "qk_nope_head_dim": T_NOPE,
        "n_group": 1,
        "topk_group": 1,
        "num_experts_per_tok": T_TOP_K,
        "norm_topk_prob": true,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 1000000.0
        },
        "attention_bias": false,
        "index_topk": T_SPARSE_TOPK,
        "index_head_dim": T_INDEX_HEAD_DIM,
        "index_n_heads": T_INDEX_HEADS,
        "first_k_dense_replace": 1,
        "indexer_types": indexer_types
    });
    if with_mtp {
        text_config["num_nextn_predict_layers"] = serde_json::json!(1);
    }

    let config = serde_json::json!({
        "architectures": ["Glm5vForConditionalGeneration"],
        "model_type": "glm5v",
        "media_placeholder_token_id": IMAGE_TOKEN_ID,
        "video_placeholder": "<|glm5v_video_placeholder|>",
        "vision_config": {
            "patch_size": V_PATCH,
            "num_channels": 3,
            "hidden_size": V_HIDDEN,
            "intermediate_size": V_INTER,
            "num_hidden_layers": V_LAYERS,
            "num_attention_heads": V_HEADS,
            "init_pos_emb_height": V_POS_SIDE,
            "init_pos_emb_width": V_POS_SIDE,
            "init_pos_emb_time": V_POS_TIME,
            "merge_kernel_size": [V_MERGE, V_MERGE],
            "layer_norm_eps": 1e-5,
            "projector_ln_eps": 1e-5,
            "mm_projector_type": "patchmerger"
        },
        "text_config": text_config
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();

    // MoonViT3d vision tower
    tensors.insert(
        "vision_tower.patch_embed.proj.weight".into(),
        rand_tensor(&mut rng, &[V_HIDDEN, 3, V_PATCH, V_PATCH], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.patch_embed.proj.bias".into(),
        rand_tensor(&mut rng, &[V_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.patch_embed.pos_emb.weight".into(),
        rand_tensor(&mut rng, &[V_POS_SIDE, V_POS_SIDE, V_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.encoder.final_layernorm.weight".into(),
        near_one(&mut rng, &[V_HIDDEN])?,
    );
    tensors.insert(
        "vision_tower.encoder.final_layernorm.bias".into(),
        rand_tensor(&mut rng, &[V_HIDDEN], 0.01)?,
    );
    for i in 0..V_LAYERS {
        let p = format!("vision_tower.encoder.blocks.{i}");
        tensors.insert(
            format!("{p}.norm0.weight"),
            near_one(&mut rng, &[V_HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.norm0.bias"),
            rand_tensor(&mut rng, &[V_HIDDEN], 0.01)?,
        );
        tensors.insert(
            format!("{p}.norm1.weight"),
            near_one(&mut rng, &[V_HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.norm1.bias"),
            rand_tensor(&mut rng, &[V_HIDDEN], 0.01)?,
        );
        tensors.insert(
            format!("{p}.wqkv.weight"),
            rand_tensor(&mut rng, &[3 * V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.wqkv.bias"),
            rand_tensor(&mut rng, &[3 * V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.wo.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.wo.bias"),
            rand_tensor(&mut rng, &[V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc0.weight"),
            rand_tensor(&mut rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc0.bias"),
            rand_tensor(&mut rng, &[V_INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc1.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc1.bias"),
            rand_tensor(&mut rng, &[V_HIDDEN], WEIGHT_STD)?,
        );
    }

    // PatchMerger projector (`linear_1` / `linear_2` matching GLM-5.2-Vision checkpoints)
    let merged_dim = V_HIDDEN * V_MERGE * V_MERGE;
    tensors.insert(
        "mm_projector.pre_norm.weight".into(),
        near_one(&mut rng, &[V_HIDDEN])?,
    );
    tensors.insert(
        "mm_projector.pre_norm.bias".into(),
        rand_tensor(&mut rng, &[V_HIDDEN], 0.01)?,
    );
    tensors.insert(
        "mm_projector.linear_1.weight".into(),
        rand_tensor(&mut rng, &[merged_dim, merged_dim], WEIGHT_STD)?,
    );
    tensors.insert(
        "mm_projector.linear_1.bias".into(),
        rand_tensor(&mut rng, &[merged_dim], WEIGHT_STD)?,
    );
    tensors.insert(
        "mm_projector.linear_2.weight".into(),
        rand_tensor(&mut rng, &[T_HIDDEN, merged_dim], WEIGHT_STD)?,
    );
    tensors.insert(
        "mm_projector.linear_2.bias".into(),
        rand_tensor(&mut rng, &[T_HIDDEN], WEIGHT_STD)?,
    );

    // Root `model.*` and `lm_head.weight` (no `language_model.` prefix in GLM-5V)
    tensors.insert(
        "model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert("model.norm.weight".into(), near_one(&mut rng, &[T_HIDDEN])?);
    tensors.insert(
        "lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, T_HIDDEN], WEIGHT_STD)?,
    );

    let insert_layer = |tensors: &mut HashMap<String, Tensor>,
                        rng: &mut StdRng,
                        l: usize,
                        is_dense: bool,
                        with_indexer: bool|
     -> anyhow::Result<()> {
        let p = format!("model.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[T_HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[T_HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.self_attn.q_a_proj.weight"),
            rand_tensor(rng, &[T_Q_LORA, T_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.q_a_layernorm.weight"),
            near_one(rng, &[T_Q_LORA])?,
        );
        tensors.insert(
            format!("{p}.self_attn.q_b_proj.weight"),
            rand_tensor(rng, &[T_HEADS * (T_NOPE + T_ROPE), T_Q_LORA], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            rand_tensor(rng, &[T_KV_LORA + T_ROPE, T_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.kv_a_layernorm.weight"),
            near_one(rng, &[T_KV_LORA])?,
        );
        tensors.insert(
            format!("{p}.self_attn.kv_b_proj.weight"),
            rand_tensor(rng, &[T_HEADS * (T_NOPE + T_V_HEAD), T_KV_LORA], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(rng, &[T_HIDDEN, T_HEADS * T_V_HEAD], WEIGHT_STD)?,
        );
        if with_indexer {
            tensors.insert(
                format!("{p}.self_attn.indexer.wq_b.weight"),
                rand_tensor(
                    rng,
                    &[T_INDEX_HEADS * T_INDEX_HEAD_DIM, T_Q_LORA],
                    WEIGHT_STD,
                )?,
            );
            tensors.insert(
                format!("{p}.self_attn.indexer.wk.weight"),
                rand_tensor(rng, &[T_INDEX_HEAD_DIM, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.indexer.k_norm.weight"),
                near_one(rng, &[T_INDEX_HEAD_DIM])?,
            );
            tensors.insert(
                format!("{p}.self_attn.indexer.k_norm.bias"),
                rand_tensor(rng, &[T_INDEX_HEAD_DIM], 0.05)?,
            );
            tensors.insert(
                format!("{p}.self_attn.indexer.weights_proj.weight"),
                rand_tensor(rng, &[T_INDEX_HEADS, T_HIDDEN], WEIGHT_STD)?,
            );
        }
        if is_dense {
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_tensor(rng, &[T_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_tensor(rng, &[T_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_tensor(rng, &[T_HIDDEN, T_INTER], WEIGHT_STD)?,
            );
        } else {
            tensors.insert(
                format!("{p}.mlp.gate.weight"),
                rand_tensor(rng, &[T_EXPERTS, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.mlp.gate.e_score_correction_bias"),
                rand_tensor(rng, &[T_EXPERTS], 0.1)?,
            );
            tensors.insert(
                format!("{p}.mlp.shared_experts.gate_proj.weight"),
                rand_tensor(rng, &[T_MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.mlp.shared_experts.up_proj.weight"),
                rand_tensor(rng, &[T_MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.mlp.shared_experts.down_proj.weight"),
                rand_tensor(rng, &[T_HIDDEN, T_MOE_INTER], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.mlp.experts.gate_up_proj"),
                rand_tensor(rng, &[T_EXPERTS, 2 * T_MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.mlp.experts.down_proj"),
                rand_tensor(rng, &[T_EXPERTS, T_HIDDEN, T_MOE_INTER], WEIGHT_STD)?,
            );
        }
        Ok(())
    };

    for (l, &idx_type) in indexer_types.iter().enumerate() {
        insert_layer(&mut tensors, &mut rng, l, l == 0, idx_type == "full")?;
    }
    if with_mtp {
        let p = format!("model.layers.{T_LAYERS}");
        tensors.insert(
            format!("{p}.enorm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.hnorm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.eh_proj.weight"),
            rand_tensor(&mut rng, &[T_HIDDEN, 2 * T_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.shared_head.norm.weight"),
            near_one(&mut rng, &[T_HIDDEN])?,
        );
        insert_layer(&mut tensors, &mut rng, T_LAYERS, false, false)?;
    }

    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    Ok((dir, tensors, config))
}

fn export_glm5v_gguf(
    hf_dir: &Path,
    tensors: &HashMap<String, Tensor>,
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
        ("clip.projector_type", GgufValue::String("kimik25".into())),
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
        ("vision.pos_emb_height", GgufValue::U32(V_POS_SIDE as u32)),
        ("vision.pos_emb_width", GgufValue::U32(V_POS_SIDE as u32)),
        ("vision.pos_emb_time", GgufValue::U32(V_POS_TIME as u32)),
    ];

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
    push_t(
        &mut q_tensors,
        "v.position_embd.weight".into(),
        &tensors["vision_tower.patch_embed.pos_emb.weight"],
    )?;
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
        for (dst, src) in [
            ("ln1.weight", "norm0.weight"),
            ("ln1.bias", "norm0.bias"),
            ("ln2.weight", "norm1.weight"),
            ("ln2.bias", "norm1.bias"),
            ("attn_out.weight", "wo.weight"),
            ("attn_out.bias", "wo.bias"),
            ("ffn_up.weight", "mlp.fc0.weight"),
            ("ffn_up.bias", "mlp.fc0.bias"),
            ("ffn_down.weight", "mlp.fc1.weight"),
            ("ffn_down.bias", "mlp.fc1.bias"),
        ] {
            push_t(
                &mut q_tensors,
                format!("{g}.{dst}"),
                &tensors[&format!("{p}.{src}")],
            )?;
        }
        let wqkv = &tensors[&format!("{p}.wqkv.weight")];
        let bqkv = &tensors[&format!("{p}.wqkv.bias")];
        let perm_w = Tensor::cat(
            &[
                &permute_qk_weight(&wqkv.narrow(0, 0, V_HIDDEN)?)?,
                &permute_qk_weight(&wqkv.narrow(0, V_HIDDEN, V_HIDDEN)?)?,
                &wqkv.narrow(0, 2 * V_HIDDEN, V_HIDDEN)?,
            ],
            0,
        )?;
        let perm_b = Tensor::cat(
            &[
                &permute_qk_bias(&bqkv.narrow(0, 0, V_HIDDEN)?)?,
                &permute_qk_bias(&bqkv.narrow(0, V_HIDDEN, V_HIDDEN)?)?,
                &bqkv.narrow(0, 2 * V_HIDDEN, V_HIDDEN)?,
            ],
            0,
        )?;
        push_t(&mut q_tensors, format!("{g}.attn_qkv.weight"), &perm_w)?;
        push_t(&mut q_tensors, format!("{g}.attn_qkv.bias"), &perm_b)?;
    }

    for (dst, src) in [
        ("mm.input_norm.weight", "mm_projector.pre_norm.weight"),
        ("mm.input_norm.bias", "mm_projector.pre_norm.bias"),
        ("mm.1.weight", "mm_projector.linear_1.weight"),
        ("mm.1.bias", "mm_projector.linear_1.bias"),
        ("mm.2.weight", "mm_projector.linear_2.weight"),
        ("mm.2.bias", "mm_projector.linear_2.bias"),
    ] {
        push_t(&mut q_tensors, dst.into(), &tensors[src])?;
    }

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

#[tokio::test]
async fn glm5v_tiny_cpu_image_video_sensitivity_and_cache() -> anyhow::Result<()> {
    let (hf_dir, tensors, _config) = build_tiny_glm5v(false)?;
    let eager = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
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

    let imgs_a = vec![synthetic_image(24, 16, 1)];
    let imgs_b = vec![synthetic_image(24, 16, 99)];
    let eager_a = trace(
        &eager
            .send_chat_request(image_request(imgs_a.clone()))
            .await?,
    );
    let paged_a = trace(
        &paged
            .send_chat_request(image_request(imgs_a.clone()))
            .await?,
    );
    let paged_a_repeat = trace(
        &paged
            .send_chat_request(image_request(imgs_a.clone()))
            .await?,
    );
    let paged_b = trace(&paged.send_chat_request(image_request(imgs_b)).await?);

    assert_trace_matches("glm5v eager vs paged", &eager_a, &paged_a, LOGPROB_TOL);
    assert_trace_matches("glm5v image repeat", &paged_a, &paged_a_repeat, LOGPROB_TOL);
    let max_diff = paged_a
        .iter()
        .zip(&paged_b)
        .map(|((_, la), (_, lb))| (la - lb).abs())
        .fold(0f32, f32::max);
    let token_diff = paged_a
        .iter()
        .zip(&paged_b)
        .any(|((ta, _), (tb, _))| ta != tb);
    anyhow::ensure!(
        token_diff || max_diff > 1e-4,
        "different images produced identical outputs (max diff {max_diff})"
    );

    // 3-frame video chunk exercises MoonViT3d temporal embeddings + mean pooling.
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
    let vid_trace = trace(&paged.send_chat_request(vid_req).await?);
    assert_eq!(vid_trace.len(), MAX_LEN);

    // Native GGUF `glm-dsa` + `kimik25` mmproj round-trip.
    let (gguf_dir, text_file, mmproj_file) = export_glm5v_gguf(hf_dir.path(), &tensors)?;
    let gguf = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![text_file])
        .with_mmproj_files(vec![mmproj_file])
        .with_tokenizer_json(hf_dir.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(Some(16))
        .build()
        .await?;
    let gguf_img = trace(&gguf.send_chat_request(image_request(imgs_a)).await?);
    assert_trace_matches("glm5v gguf image vs hf", &eager_a, &gguf_img, LOGPROB_TOL);

    let gguf_vid_req = RequestBuilder::from(MultimodalMessages::new().add_video_message(
        TextMessageRole::User,
        "Watch.",
        vec![video],
    ))
    .set_sampler_max_len(MAX_LEN)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1);
    let gguf_vid = trace(&gguf.send_chat_request(gguf_vid_req).await?);
    assert_trace_matches("glm5v gguf video vs hf", &vid_trace, &gguf_vid, LOGPROB_TOL);
    Ok(())
}

// GPU builds disable CPU PagedAttention, which MTP requires.
#[cfg(not(any(all(feature = "cuda", target_family = "unix"), feature = "metal")))]
#[tokio::test]
async fn glm5v_tiny_mtp_cpu_matches_target() -> anyhow::Result<()> {
    let (hf_dir, _, _) = build_tiny_glm5v(true)?;
    let plain = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let mtp = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let imgs = vec![synthetic_image(24, 16, 3)];
    let plain_trace = trace(&plain.send_chat_request(image_request(imgs.clone())).await?);
    let mtp_trace = trace(&mtp.send_chat_request(image_request(imgs)).await?);
    let drafts: usize = mtp.speculative_stats()?.data.iter().map(|m| m.drafts).sum();
    anyhow::ensure!(drafts > 0, "GLM-5V MTP head never drafted");
    assert_trace_matches("glm5v mtp vs target", &plain_trace, &mtp_trace, LOGPROB_TOL);
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm5v_tiny_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_glm5v(false)?;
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
    let imgs = vec![synthetic_image(24, 16, 7)];
    let cpu_resp = trace(&cpu.send_chat_request(image_request(imgs.clone())).await?);
    let cuda_resp = trace(&cuda.send_chat_request(image_request(imgs)).await?);
    assert_trace_matches("glm5v cuda vs cpu", &cpu_resp, &cuda_resp, CUDA_LOGPROB_TOL);
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm5v_tiny_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_glm5v(false)?;
    let cpu = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let vk = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let imgs = vec![synthetic_image(24, 16, 9)];
    let cpu_resp = trace(&cpu.send_chat_request(image_request(imgs.clone())).await?);
    let vk_resp = trace(&vk.send_chat_request(image_request(imgs)).await?);
    assert_trace_matches(
        "glm5v vulkan vs cpu",
        &cpu_resp,
        &vk_resp,
        VULKAN_LOGPROB_TOL,
    );
    Ok(())
}
