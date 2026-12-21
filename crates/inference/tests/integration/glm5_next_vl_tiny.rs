//! Tiny random-weight GLM-5.3-Flash multimodal (`Glm5NextForConditionalGeneration`) tests:
//! shared GLM-4V/5V vision tower (axial 2D RoPE, per-head QK-norm, clamped SwiGLU, Conv2d
//! downsample, SwiGLU patch merger), official `transformers` F32 image and video parity,
//! sensitivity, encoder cache hits, native GGUF `glm5-next` + `glm5v` mmproj round-trip,
//! built-in NextN/MTP with KDA replay rollback, CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use inference::{
    GgufModelBuilder, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder,
    PagedAttentionMetaBuilder, RequestBuilder, TextMessageRole, VideoInput,
};
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_models_deepseek::glm5_next_vl::{Config, Glm5NextVlModel, Glm5NextVlSpecificArgs};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::gdn::RecurrentBatchKind;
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
const V_INTER: usize = 64;
const V_LAYERS: usize = 2;
const V_HEADS: usize = 4;
const V_PROJ_INTER: usize = 64;
const V_SWIGLU_LIMIT: f64 = 10.0;
const PARITY_IMG_SIZE: u32 = 16;
const IMG_SIZE: u32 = 32;

const HIDDEN: usize = 64;
const INTERMEDIATE: usize = 64;
const MOE_INTERMEDIATE: usize = 32;
const LAYERS: usize = 4;
const DSA_LAYER: usize = 3;
const HEADS: usize = 2;
const KDA_HEADS: usize = 2;
const KDA_HEAD_DIM: usize = 64;
const KDA_WIDTH: usize = KDA_HEADS * KDA_HEAD_DIM;
const CONV: usize = 4;
const GATE_LOWER_BOUND: f64 = -5.0;
const Q_LORA: usize = 32;
const KV_LORA: usize = 16;
const QK_NOPE: usize = 16;
const QK_ROPE: usize = 0;
const V_HEAD: usize = 16;
const INDEX_HEADS: usize = 2;
const INDEX_HEAD_DIM: usize = 8;
const INDEX_TOPK: usize = 8;
const INDEX_KPOOL: usize = 4;
const HC_MULT: usize = 4;
const HC_SINKHORN_ITERS: usize = 20;
const HC_EPS: f64 = 1e-6;
const EXPERTS: usize = 4;
const SHARED_EXPERTS: usize = 1;
const TOP_K_EXPERTS: usize = 2;
const FIRST_K_DENSE: usize = 1;
const SWIGLU_LIMIT: f64 = 10.0;
const MAX_POS: usize = 256;

const WEIGHT_STD: f32 = 0.06;
const WEIGHT_SEED: u64 = 0x6153_0003;
const MAX_LEN: usize = 4;
// Default CPU KV cache is f16; INFERENCE_RS_CPU_KV_F32=1 matches even tighter.
const PARITY_TOL: f32 = 5e-4;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;
#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
const MTP_N_PREDICT: usize = 2;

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

fn write_tokenizer(dir: &Path) -> anyhow::Result<()> {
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
    std::fs::write(
        dir.join("preprocessor_config.json"),
        serde_json::json!({
            "patch_size": V_PATCH,
            "merge_size": V_MERGE,
            "temporal_patch_size": V_TEMPORAL,
            "min_image_tokens": 16,
            "max_image_tokens": 64,
            "image_mean": OPENAI_CLIP_MEAN,
            "image_std": OPENAI_CLIP_STD
        })
        .to_string(),
    )?;
    Ok(())
}

fn insert_hc(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    p: &str,
    kind: &str,
) -> anyhow::Result<()> {
    let mix_dim = (2 + HC_MULT) * HC_MULT;
    weights.insert(
        format!("{p}.hc_{kind}_fn"),
        rand_tensor(rng, &[mix_dim, HC_MULT * HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.hc_{kind}_base"),
        rand_tensor(rng, &[mix_dim], 0.1)?,
    );
    weights.insert(format!("{p}.hc_{kind}_scale"), rand_tensor(rng, &[3], 0.1)?);
    Ok(())
}

fn insert_mla(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    p: &str,
    with_kpool_indexer: bool,
) -> anyhow::Result<()> {
    weights.insert(
        format!("{p}.self_attn.q_a_proj.weight"),
        rand_tensor(rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.self_attn.q_a_layernorm.weight"),
        near_one(rng, &[Q_LORA])?,
    );
    weights.insert(
        format!("{p}.self_attn.q_b_proj.weight"),
        rand_tensor(rng, &[HEADS * (QK_NOPE + QK_ROPE), Q_LORA], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
        rand_tensor(rng, &[KV_LORA + QK_ROPE, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.self_attn.kv_a_layernorm.weight"),
        near_one(rng, &[KV_LORA])?,
    );
    weights.insert(
        format!("{p}.self_attn.kv_b_proj.weight"),
        rand_tensor(rng, &[HEADS * (QK_NOPE + V_HEAD), KV_LORA], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.self_attn.o_proj.weight"),
        rand_tensor(rng, &[HIDDEN, HEADS * V_HEAD], WEIGHT_STD)?,
    );
    if with_kpool_indexer {
        let idx = format!("{p}.self_attn.indexer");
        weights.insert(
            format!("{idx}.wq_b.weight"),
            rand_tensor(rng, &[INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{idx}.wk.weight"),
            rand_tensor(rng, &[INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{idx}.k_norm.weight"),
            near_one(rng, &[INDEX_HEAD_DIM])?,
        );
        weights.insert(
            format!("{idx}.k_norm.bias"),
            rand_tensor(rng, &[INDEX_HEAD_DIM], 0.05)?,
        );
        weights.insert(
            format!("{idx}.weights_proj.weight"),
            rand_tensor(rng, &[INDEX_HEADS, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{idx}.index_kpool_compress_gate"),
            rand_tensor(rng, &[INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{idx}.index_kpool_compress_ape"),
            rand_tensor(rng, &[INDEX_KPOOL, INDEX_HEAD_DIM], 0.2)?,
        );
    }
    Ok(())
}

fn insert_moe(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    p: &str,
) -> anyhow::Result<()> {
    weights.insert(
        format!("{p}.mlp.gate.weight"),
        rand_tensor(rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.mlp.gate.e_score_correction_bias"),
        rand_tensor(rng, &[EXPERTS], 0.2)?,
    );
    weights.insert(
        format!("{p}.mlp.shared_experts.gate_proj.weight"),
        rand_tensor(
            rng,
            &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        format!("{p}.mlp.shared_experts.up_proj.weight"),
        rand_tensor(
            rng,
            &[MOE_INTERMEDIATE * SHARED_EXPERTS, HIDDEN],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        format!("{p}.mlp.shared_experts.down_proj.weight"),
        rand_tensor(
            rng,
            &[HIDDEN, MOE_INTERMEDIATE * SHARED_EXPERTS],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        format!("{p}.mlp.experts.gate_up_proj"),
        rand_tensor(rng, &[EXPERTS, 2 * MOE_INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{p}.mlp.experts.down_proj"),
        rand_tensor(rng, &[EXPERTS, HIDDEN, MOE_INTERMEDIATE], WEIGHT_STD)?,
    );
    Ok(())
}

fn build_tiny_glm5_next_vl(
    with_mtp: bool,
) -> anyhow::Result<(tempfile::TempDir, HashMap<String, Tensor>, String)> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;

    let mut text_config = serde_json::json!({
        "model_type": "glm5_next_text",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "n_shared_experts": SHARED_EXPERTS,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "first_k_dense_replace": FIRST_K_DENSE,
        "swiglu_limit": SWIGLU_LIMIT,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": 1e-5,
        "attention_bias": false,
    });
    let text_extra = serde_json::json!({
        "mla_use_nope": true,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "index_n_heads": INDEX_HEADS,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_topk": INDEX_TOPK,
        "index_kpool": INDEX_KPOOL,
        "index_kpool_always_select_tail": true,
        "indexer_types": vec!["full"; LAYERS],
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "deepseek_sparse_attention"
        ],
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "hc_mult": HC_MULT,
        "hc_sinkhorn_iters": HC_SINKHORN_ITERS,
        "hc_eps": HC_EPS,
        "linear_attn_config": {
            "num_heads": KDA_HEADS,
            "head_dim": KDA_HEAD_DIM,
            "short_conv_kernel_size": CONV,
            "gate_lower_bound": GATE_LOWER_BOUND,
            "full_attn_layers": [DSA_LAYER]
        }
    });
    if let (Some(dst), Some(src)) = (text_config.as_object_mut(), text_extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    if with_mtp {
        text_config["num_nextn_predict_layers"] = serde_json::json!(1);
    }

    let vision_config = serde_json::json!({
        "depth": V_LAYERS,
        "hidden_size": V_HIDDEN,
        "intermediate_size": V_INTER,
        "num_heads": V_HEADS,
        "in_channels": 3,
        "patch_size": V_PATCH,
        "temporal_patch_size": V_TEMPORAL,
        "spatial_merge_size": V_MERGE,
        "out_hidden_size": HIDDEN,
        "projection_intermediate_size": V_PROJ_INTER,
        "rms_norm_eps": 1e-5,
        "swiglu_limit": V_SWIGLU_LIMIT,
        "attention_bias": true,
        "hidden_act": "silu",
        "rope_parameters": {
            "rope_type": "axial",
            "rope_theta": 10000.0
        }
    });

    let config = serde_json::json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "tie_word_embeddings": false,
        "image_token_id": IMAGE_TOKEN_ID,
        "image_start_token_id": IMAGE_START_ID,
        "image_end_token_id": IMAGE_END_ID,
        "video_start_token_id": VIDEO_START_ID,
        "video_end_token_id": VIDEO_END_ID,
        "vision_config": vision_config,
        "text_config": text_config,
    })
    .to_string();
    std::fs::write(dir.path().join("config.json"), &config)?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut weights = HashMap::new();

    // GLM-4V/5V vision tower under `model.visual.*`
    let v = "model.visual";
    weights.insert(
        format!("{v}.patch_embed.proj.weight"),
        rand_tensor(
            rng,
            &[V_HIDDEN, 3, V_TEMPORAL, V_PATCH, V_PATCH],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        format!("{v}.patch_embed.proj.bias"),
        rand_tensor(rng, &[V_HIDDEN], WEIGHT_STD)?,
    );
    let v_head_dim = V_HIDDEN / V_HEADS;
    for i in 0..V_LAYERS {
        let p = format!("{v}.blocks.{i}");
        weights.insert(format!("{p}.norm1.weight"), near_one(rng, &[V_HIDDEN])?);
        weights.insert(format!("{p}.norm2.weight"), near_one(rng, &[V_HIDDEN])?);
        weights.insert(
            format!("{p}.attn.qkv.weight"),
            rand_tensor(rng, &[3 * V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.attn.qkv.bias"),
            rand_tensor(rng, &[3 * V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.attn.q_norm.weight"),
            near_one(rng, &[v_head_dim])?,
        );
        weights.insert(
            format!("{p}.attn.k_norm.weight"),
            near_one(rng, &[v_head_dim])?,
        );
        weights.insert(
            format!("{p}.attn.proj.weight"),
            rand_tensor(rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.attn.proj.bias"),
            rand_tensor(rng, &[V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            rand_tensor(rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.bias"),
            rand_tensor(rng, &[V_INTER], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            rand_tensor(rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.bias"),
            rand_tensor(rng, &[V_INTER], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            rand_tensor(rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.bias"),
            rand_tensor(rng, &[V_HIDDEN], WEIGHT_STD)?,
        );
    }
    weights.insert(
        format!("{v}.post_layernorm.weight"),
        near_one(rng, &[V_HIDDEN])?,
    );
    weights.insert(
        format!("{v}.downsample.weight"),
        rand_tensor(rng, &[HIDDEN, V_HIDDEN, V_MERGE, V_MERGE], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.downsample.bias"),
        rand_tensor(rng, &[HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.merger.proj.weight"),
        rand_tensor(rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.merger.post_projection_norm.weight"),
        near_one(rng, &[HIDDEN])?,
    );
    weights.insert(
        format!("{v}.merger.post_projection_norm.bias"),
        rand_tensor(rng, &[HIDDEN], 0.02)?,
    );
    weights.insert(
        format!("{v}.merger.gate_proj.weight"),
        rand_tensor(rng, &[V_PROJ_INTER, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.merger.up_proj.weight"),
        rand_tensor(rng, &[V_PROJ_INTER, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.merger.down_proj.weight"),
        rand_tensor(rng, &[HIDDEN, V_PROJ_INTER], WEIGHT_STD)?,
    );

    // Language model under `model.language_model.*`
    weights.insert(
        "model.language_model.embed_tokens.weight".to_string(),
        rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "model.language_model.norm.weight".to_string(),
        near_one(rng, &[HIDDEN])?,
    );
    weights.insert(
        "lm_head.weight".to_string(),
        rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for l in 0..LAYERS {
        let p = format!("model.language_model.layers.{l}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        insert_hc(rng, &mut weights, &p, "attn")?;
        insert_hc(rng, &mut weights, &p, "ffn")?;

        if l == DSA_LAYER {
            insert_mla(rng, &mut weights, &p, true)?;
        } else {
            let a = format!("{p}.self_attn");
            for name in ["q_proj", "k_proj", "v_proj"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, HIDDEN], WEIGHT_STD)?,
                );
            }
            for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, 1, CONV], WEIGHT_STD)?,
                );
            }
            for name in ["f_a_proj", "g_a_proj"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
            }
            for name in ["f_b_proj", "g_b_proj"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, KDA_HEAD_DIM], WEIGHT_STD)?,
                );
            }
            weights.insert(
                format!("{a}.b_proj.weight"),
                rand_tensor(rng, &[KDA_HEADS, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(format!("{a}.dt_bias"), rand_tensor(rng, &[KDA_WIDTH], 0.2)?);
            weights.insert(format!("{a}.A_log"), rand_tensor(rng, &[KDA_HEADS], 0.3)?);
            weights.insert(
                format!("{a}.o_norm.weight"),
                near_one(rng, &[KDA_HEAD_DIM])?,
            );
            weights.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(rng, &[HIDDEN, KDA_WIDTH], WEIGHT_STD)?,
            );
        }

        if l < FIRST_K_DENSE {
            for (name, shape) in [
                ("gate_proj", [INTERMEDIATE, HIDDEN]),
                ("up_proj", [INTERMEDIATE, HIDDEN]),
                ("down_proj", [HIDDEN, INTERMEDIATE]),
            ] {
                weights.insert(
                    format!("{p}.mlp.{name}.weight"),
                    rand_tensor(rng, &shape, WEIGHT_STD)?,
                );
            }
        } else {
            insert_moe(rng, &mut weights, &p)?;
        }
    }

    if with_mtp {
        let p = format!("model.language_model.layers.{LAYERS}");
        weights.insert(format!("{p}.enorm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.hnorm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(
            format!("{p}.eh_proj.weight"),
            rand_tensor(rng, &[HIDDEN, 2 * HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.shared_head.norm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        insert_mla(rng, &mut weights, &p, false)?;
        insert_moe(rng, &mut weights, &p)?;
    }

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok((dir, weights, config))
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

fn normalize_and_patchify(frames: &[&image::DynamicImage]) -> anyhow::Result<Tensor> {
    let h = PARITY_IMG_SIZE as usize;
    let w = PARITY_IMG_SIZE as usize;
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
    let patch_dim = 3 * V_TEMPORAL * V_PATCH * V_PATCH;
    let grid_t = frames_chw.len() / V_TEMPORAL;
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

fn export_glm5_next_vl_gguf(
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
        ("clip.projector_type", GgufValue::String("glm5v".into())),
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
            "clip.vision.spatial_merge_size",
            GgufValue::U32(V_MERGE as u32),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon",
            GgufValue::F32(1e-5),
        ),
        (
            "clip.vision.swiglu_clamp",
            GgufValue::F32(V_SWIGLU_LIMIT as f32),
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
    for i in 0..V_LAYERS {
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
            push_t(
                &mut q_tensors,
                format!("{g}.{dst}"),
                &tensors[&format!("{s}.{src}")],
            )?;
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

fn python_reference_vl_logits(
    dir: &Path,
    prompt_ids: &[u32],
    pixel_values: &[f32],
    grid_thw: &[[usize; 3]],
    is_video: bool,
) -> anyhow::Result<Vec<f32>> {
    let script = r#"
import json, sys, torch
from safetensors.torch import load_file
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

ckpt_dir = sys.argv[1]
payload = json.loads(sys.stdin.read())
raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
text_cfg = dict(raw_cfg["text_config"])
text_cfg["layer_types"] = [
    "indexed_attention" if t != "linear_attention" else t
    for t in text_cfg["layer_types"]
]
text_cfg["_attn_implementation"] = "eager"
text_cfg["pad_token_id"] = None
vis_cfg = dict(raw_cfg["vision_config"])
vis_cfg["_attn_implementation"] = "eager"
cfg = Glm5NextConfig(
    text_config=text_cfg,
    vision_config=vis_cfg,
    image_token_id=raw_cfg["image_token_id"],
    image_start_token_id=raw_cfg["image_start_token_id"],
    image_end_token_id=raw_cfg["image_end_token_id"],
    video_start_token_id=raw_cfg["video_start_token_id"],
    video_end_token_id=raw_cfg["video_end_token_id"],
    tie_word_embeddings=False,
)
model = Glm5NextForConditionalGeneration(cfg).float().eval()

raw = load_file(f"{ckpt_dir}/model.safetensors")
mapped = {}
num_layers = cfg.text_config.num_hidden_layers
for k, v in raw.items():
    if k.startswith("model.language_model.layers."):
        rest = k[len("model.language_model.layers."):]
        lid_str, suffix = rest.split(".", 1)
        if int(lid_str) >= num_layers:
            continue
        if suffix in ("self_attn.q_conv1d.weight", "self_attn.k_conv1d.weight", "self_attn.v_conv1d.weight"):
            continue
        if suffix.startswith("hc_attn_"):
            suffix = "attn_hc." + suffix[len("hc_attn_"):]
        elif suffix.startswith("hc_ffn_"):
            suffix = "ffn_hc." + suffix[len("hc_ffn_"):]
        elif suffix in ("self_attn.f_a_proj.weight", "self_attn.f_b_proj.weight", "self_attn.dt_bias", "self_attn.A_log"):
            suffix = "self_attn.forget_gate." + suffix[len("self_attn."):]
        mapped[f"model.language_model.layers.{lid_str}.{suffix}"] = v.float()
    else:
        mapped[k] = v.float()

for l in range(num_layers):
    q_key = f"model.language_model.layers.{l}.self_attn.q_conv1d.weight"
    if q_key in raw:
        conv = torch.cat([
            raw[q_key],
            raw[f"model.language_model.layers.{l}.self_attn.k_conv1d.weight"],
            raw[f"model.language_model.layers.{l}.self_attn.v_conv1d.weight"],
        ], dim=0).float()
        mapped[f"model.language_model.layers.{l}.self_attn.conv1d.weight"] = conv

missing, unexpected = model.load_state_dict(mapped, strict=True)
assert not missing and not unexpected, (missing, unexpected)

ids = torch.tensor([payload["input_ids"]], dtype=torch.long)
pv = torch.tensor(payload["pixel_values"], dtype=torch.float32).reshape(payload["pv_rows"], -1)
grid = torch.tensor(payload["grid_thw"], dtype=torch.long)
with torch.no_grad():
    if payload["is_video"]:
        out = model(input_ids=ids, pixel_values_videos=pv, video_grid_thw=grid, use_cache=False)
    else:
        out = model(input_ids=ids, pixel_values=pv, image_grid_thw=grid, use_cache=False)
print(json.dumps(out.logits[0, -1].tolist()))
"#;
    let gh = (PARITY_IMG_SIZE as usize) / V_PATCH;
    let gw = (PARITY_IMG_SIZE as usize) / V_PATCH;
    let pv_rows: usize = grid_thw.iter().map(|g| g[0] * g[1] * g[2]).sum();
    assert_eq!(
        gh * gw * grid_thw.iter().map(|g| g[0]).sum::<usize>(),
        pv_rows
    );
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
        .args(["-c", script, &dir.to_string_lossy()])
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
        "python reference failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn load_raw_vl_model(
    tensors: HashMap<String, Tensor>,
    config: &str,
) -> anyhow::Result<Glm5NextVlModel> {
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
    Ok(Glm5NextVlModel::new(
        &cfg,
        vb,
        metadata,
        AttentionImplementation::Eager,
    )?)
}

fn run_raw_forward(
    model: &Glm5NextVlModel,
    prompt_ids: &[u32],
    pv: Tensor,
    grids: Vec<(usize, usize, usize)>,
) -> anyhow::Result<Vec<f32>> {
    {
        let mut hybrid = model.cache().hybrid();
        let slot = hybrid.allocate_seq(0)? as u32;
        let idx = Tensor::new(&[slot], &Device::Cpu)?;
        hybrid.set_state_indices_with_host(Some(idx), Some(vec![slot]))?;
    }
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
    )
    .with_recurrent_cache(model.cache(), RecurrentBatchKind::Prefill);
    let args = Box::new(Glm5NextVlSpecificArgs {
        grids,
        clip_hashes: Vec::new(),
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

#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
fn total_drafts(model: &Model) -> anyhow::Result<usize> {
    Ok(model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum())
}

#[test]
fn glm5_next_vl_tiny_matches_transformers_image_and_video() -> anyhow::Result<()> {
    let (hf_dir, tensors, config) = build_tiny_glm5_next_vl(false)?;

    // Image prompt: [1, 4, 4] -> 4 merged tokens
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
    let py_img = python_reference_vl_logits(
        hf_dir.path(),
        &img_prompt,
        &img_pv.flatten_all()?.to_vec1::<f32>()?,
        &[[1, 4, 4]],
        false,
    )?;
    let rs_model_img = load_raw_vl_model(tensors.clone(), &config)?;
    let rs_img = run_raw_forward(&rs_model_img, &img_prompt, img_pv, vec![(1, 4, 4)])?;
    let img_diff = assert_max_diff("glm5_next_vl image parity", &rs_img, &py_img, PARITY_TOL)?;

    // Video prompt: 4 frames -> [2, 4, 4] -> 2 per-frame slices of 4 merged tokens each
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
    let py_vid = python_reference_vl_logits(
        hf_dir.path(),
        &vid_prompt,
        &vid_pv.flatten_all()?.to_vec1::<f32>()?,
        &[[2, 4, 4]],
        true,
    )?;
    let rs_model_vid = load_raw_vl_model(tensors, &config)?;
    let rs_vid = run_raw_forward(
        &rs_model_vid,
        &vid_prompt,
        vid_pv,
        vec![(1, 4, 4), (1, 4, 4)],
    )?;
    let vid_diff = assert_max_diff("glm5_next_vl video parity", &rs_vid, &py_vid, PARITY_TOL)?;

    // Ensure placeholders in tokenizer/config match constants.
    assert_eq!(VIDEO_TOKEN_ID, 270);
    assert_eq!(VIDEO_END_ID, 271);
    eprintln!(
        "glm5_next_vl parity ok: image max_diff={img_diff:.3e}, video max_diff={vid_diff:.3e}"
    );
    Ok(())
}

#[tokio::test]
async fn glm5_next_vl_tiny_cpu_media_sensitivity_cache_gguf_and_mtp() -> anyhow::Result<()> {
    let (hf_dir, tensors, _config) = build_tiny_glm5_next_vl(true)?;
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

    let encoder_cache = |model: &Model| -> anyhow::Result<(usize, usize)> {
        let stats = model.cache_stats()?;
        let cache = stats.data[0]
            .encoder_cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no encoder cache"))?;
        Ok((cache.hits, cache.misses))
    };

    let img_a = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 1)];
    let img_b = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 99)];
    let eager_a = trace(
        &eager
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let (hits, misses) = encoder_cache(&eager)?;
    anyhow::ensure!(
        hits == 0 && misses > 0,
        "first image: {hits} hits, {misses} misses"
    );
    let eager_a_repeat = trace(
        &eager
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let (repeat_hits, repeat_misses) = encoder_cache(&eager)?;
    anyhow::ensure!(
        repeat_hits > 0 && repeat_misses == misses,
        "repeated image: {repeat_hits} hits, {repeat_misses} misses"
    );
    assert_trace_matches(
        "glm5_next_vl eager repeat",
        &eager_a,
        &eager_a_repeat,
        LOGPROB_TOL,
    );
    let paged_a = trace(
        &paged
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let paged_a_repeat = trace(
        &paged
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let paged_b = trace(
        &paged
            .send_chat_request(image_request(img_b.clone()))
            .await?,
    );

    assert_trace_matches(
        "glm5_next_vl eager vs paged",
        &eager_a,
        &paged_a,
        LOGPROB_TOL,
    );
    assert_trace_matches(
        "glm5_next_vl image repeat",
        &paged_a,
        &paged_a_repeat,
        LOGPROB_TOL,
    );
    let img_diff = paged_a
        .iter()
        .zip(&paged_b)
        .map(|((_, la), (_, lb))| (la - lb).abs())
        .fold(0f32, f32::max);
    let img_tok_diff = paged_a
        .iter()
        .zip(&paged_b)
        .any(|((ta, _), (tb, _))| ta != tb);
    anyhow::ensure!(
        img_tok_diff || img_diff > 1e-4,
        "different images produced identical outputs (max diff {img_diff})"
    );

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
    let video_b = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 101),
            synthetic_image(IMG_SIZE, IMG_SIZE, 102),
            synthetic_image(IMG_SIZE, IMG_SIZE, 103),
            synthetic_image(IMG_SIZE, IMG_SIZE, 104),
        ],
        2.0,
        None,
    );
    let vid_eager_a = trace(
        &eager
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    let vid_paged_a = trace(
        &paged
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches(
        "glm5_next_vl video eager vs paged",
        &vid_eager_a,
        &vid_paged_a,
        LOGPROB_TOL,
    );
    let vid_b = trace(
        &eager
            .send_chat_request(video_request(vec![video_b]))
            .await?,
    );
    let vid_diff = vid_eager_a
        .iter()
        .zip(&vid_b)
        .map(|((_, la), (_, lb))| (la - lb).abs())
        .fold(0f32, f32::max);
    let vid_tok_diff = vid_eager_a
        .iter()
        .zip(&vid_b)
        .any(|((ta, _), (tb, _))| ta != tb);
    anyhow::ensure!(
        vid_tok_diff || vid_diff > 1e-4,
        "different videos produced identical outputs (max diff {vid_diff})"
    );

    // Mixed image + video prompt in one turn.
    let mixed_trace = trace(
        &eager
            .send_chat_request(mixed_request(img_a.clone(), vec![video_a.clone()]))
            .await?,
    );
    assert_eq!(mixed_trace.len(), MAX_LEN);
    let mixed_paged_trace = trace(
        &paged
            .send_chat_request(mixed_request(img_a.clone(), vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches(
        "glm5_next_vl mixed eager vs paged",
        &mixed_trace,
        &mixed_paged_trace,
        LOGPROB_TOL,
    );

    // Native GGUF `glm5-next` + `glm5v` mmproj round-trip without a base config JSON.
    let (gguf_dir, text_file, mmproj_file) = export_glm5_next_vl_gguf(hf_dir.path(), &tensors)?;
    let gguf = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![text_file])
        .with_mmproj_files(vec![mmproj_file])
        .with_tokenizer_json(hf_dir.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(Some(16))
        .build()
        .await?;
    let gguf_img = trace(&gguf.send_chat_request(image_request(img_a.clone())).await?);
    assert_trace_matches(
        "glm5_next_vl gguf image vs hf",
        &eager_a,
        &gguf_img,
        LOGPROB_TOL,
    );
    let gguf_vid = trace(&gguf.send_chat_request(video_request(vec![video_a])).await?);
    assert_trace_matches(
        "glm5_next_vl gguf video vs hf",
        &vid_eager_a,
        &gguf_vid,
        LOGPROB_TOL,
    );

    // Built-in NextN/MTP with KDA replay rollback on CPU.
    #[cfg(not(any(all(feature = "cuda", target_family = "unix"), feature = "metal")))]
    {
        let mtp = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .with_builtin_mtp(Some(MTP_N_PREDICT))
            .build()
            .await?;
        let mtp_trace = trace(&mtp.send_chat_request(image_request(img_a)).await?);
        anyhow::ensure!(
            total_drafts(&mtp)? > 0,
            "GLM-5.3-Flash multimodal MTP head never drafted"
        );
        assert_trace_matches(
            "glm5_next_vl cpu mtp vs target",
            &paged_a,
            &mtp_trace,
            LOGPROB_TOL,
        );
    }

    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm5_next_vl_tiny_cuda_paged_and_mtp() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_glm5_next_vl(true)?;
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
    let imgs = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 5)];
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
    let cpu_img = trace(&cpu.send_chat_request(image_request(imgs.clone())).await?);
    let cuda_img = trace(&cuda.send_chat_request(image_request(imgs.clone())).await?);
    assert_trace_matches(
        "glm5_next_vl cuda image vs cpu",
        &cpu_img,
        &cuda_img,
        CUDA_LOGPROB_TOL,
    );
    let cpu_vid = trace(
        &cpu.send_chat_request(video_request(vec![video.clone()]))
            .await?,
    );
    let cuda_vid = trace(&cuda.send_chat_request(video_request(vec![video])).await?);
    assert_trace_matches(
        "glm5_next_vl cuda video vs cpu",
        &cpu_vid,
        &cuda_vid,
        CUDA_LOGPROB_TOL,
    );
    drop(cuda);

    let cuda_mtp = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let cuda_mtp_img = trace(&cuda_mtp.send_chat_request(image_request(imgs)).await?);
    anyhow::ensure!(
        total_drafts(&cuda_mtp)? > 0,
        "GLM-5.3-Flash CUDA multimodal MTP head never drafted"
    );
    assert_trace_matches(
        "glm5_next_vl cuda mtp vs cpu",
        &cpu_img,
        &cuda_mtp_img,
        CUDA_LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm5_next_vl_tiny_vulkan_paged_and_mtp() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_glm5_next_vl(true)?;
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
    let imgs = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 9)];
    let video = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 19),
            synthetic_image(IMG_SIZE, IMG_SIZE, 29),
            synthetic_image(IMG_SIZE, IMG_SIZE, 39),
            synthetic_image(IMG_SIZE, IMG_SIZE, 49),
        ],
        2.0,
        None,
    );
    let cpu_img = trace(&cpu.send_chat_request(image_request(imgs.clone())).await?);
    let vk_img = trace(&vk.send_chat_request(image_request(imgs.clone())).await?);
    assert_trace_matches(
        "glm5_next_vl vulkan image vs cpu",
        &cpu_img,
        &vk_img,
        VULKAN_LOGPROB_TOL,
    );
    let cpu_vid = trace(
        &cpu.send_chat_request(video_request(vec![video.clone()]))
            .await?,
    );
    let vk_vid = trace(&vk.send_chat_request(video_request(vec![video])).await?);
    assert_trace_matches(
        "glm5_next_vl vulkan video vs cpu",
        &cpu_vid,
        &vk_vid,
        VULKAN_LOGPROB_TOL,
    );
    drop(vk);

    let vk_mtp = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let vk_mtp_img = trace(&vk_mtp.send_chat_request(image_request(imgs)).await?);
    anyhow::ensure!(
        total_drafts(&vk_mtp)? > 0,
        "GLM-5.3-Flash Vulkan multimodal MTP head never drafted"
    );
    assert_trace_matches(
        "glm5_next_vl vulkan mtp vs cpu",
        &cpu_img,
        &vk_mtp_img,
        VULKAN_LOGPROB_TOL,
    );
    Ok(())
}
