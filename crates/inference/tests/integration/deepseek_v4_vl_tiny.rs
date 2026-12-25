//! Tiny random-weight DeepSeek-V4 Vision (`DeepSeek-V4-Flash-Vision-Exp`, GGUF `deepseek4v`)
//! end-to-end tests: native-resolution ViT with 2D axial NeoX RoPE, 3x3 unfold aligner,
//! N-layout sentinel block assembly (odd rows + non-zero `lead_pad`), `bias_vl` MoE routing
//! bias on both hash and top-k layers, intra-image bidirectional visibility, native GGUF
//! `deepseek4` + `deepseek4v` mmproj round-trip, CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[cfg(any(feature = "cuda", feature = "vulkan"))]
use inference::PagedAttentionMetaBuilder;
use inference::{GgufModelBuilder, ModelDType, MultimodalModelBuilder, RequestBuilder};
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
use inference_models_deepseek::deepseek_v4::{DeepseekV4, DeepseekV4Config, Dsv4ImageSpan};
use inference_models_deepseek::deepseek_v4_vl::{
    Config as DeepSeekV4VlConfig, vision::DeepseekV4VisionTower,
};
use inference_nn::{
    attention::FlashParams,
    device_map::DummyDeviceMapper,
    model::{ModelForwardContext, NormalLoadingMetadata},
    paged_attention::AttentionImplementation,
    utils::varbuilder_utils::from_mmaped_safetensors,
};
use inference_quant::requantize::requantize_source;
use inference_tensor::{
    DType, Device, Tensor,
    quantized::{
        QTensor,
        gguf_file::{self, Value as GgufValue},
    },
};
use rand::{SeedableRng, rngs::StdRng};

use crate::deepseek_v4_published_tiny::{ExpertDtype, publish, save_stored, set_quantization};
use crate::tiny_harness::{
    float_plan, near_one as near_one_std, rand_tensor, synthetic_image, trace,
};

#[path = "../support/traces.rs"]
mod traces;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
const TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);
const FIXTURE_FILES: [&str; 2] = ["generation_config.json", "tokenizer_config.json"];
const TEXT_GGUF: &str = "deepseek_v4_vl_text.gguf";
const MMPROJ_GGUF: &str = "deepseek_v4_vl_mmproj.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 32;
const MOE_INTER: usize = 32;
const LAYERS: usize = 4;
const HEADS: usize = 4;
const HEAD_DIM: usize = 32;
const Q_LORA: usize = 16;
const QK_ROPE: usize = 8;
const O_GROUPS: usize = 2;
// a published output group is whole FP8 blocks of rows
const O_LORA: usize = 128;
const HC_MULT: usize = 4;
const EXPERTS: usize = 6;
const SHARED: usize = 1;
const TOPK: usize = 2;
const SW: usize = 8;
const INDEX_HEADS: usize = 8;
const INDEX_HEAD_DIM: usize = 16;
const INDEX_TOPK: usize = 4;
const MAX_POS: usize = 512;

const V_LAYERS: usize = 2;
const V_DIM: usize = 32;
const V_HEADS: usize = 4;
const V_INTER: usize = 64;
const V_PATCH: usize = 4;
const V_RATIO: usize = 3;
const V_MAX_TOK: usize = 64;

const WEIGHT_STD: f32 = 0.12;
const MAX_LEN: usize = 4;
const LOGPROB_TOL: f32 = 5e-3;
const UQFF_STEPS: usize = 6;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    near_one_std(rng, shape, 0.1)
}

pub(crate) fn build_tiny_dsv4_vl(
    seed: u64,
    bias_vl_shift: f32,
) -> anyhow::Result<(
    tempfile::TempDir,
    HashMap<String, Tensor>,
    serde_json::Value,
)> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{% for m in messages %}{{ m['content'] }}{% endfor %}",
    )?;

    let layer_types = [
        "sliding_attention",
        "heavily_compressed_attention",
        "compressed_sparse_attention",
        "compressed_sparse_attention",
    ];
    let mlp_types = ["hash_moe", "hash_moe", "moe", "moe"];

    let mut config = serde_json::json!({
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": MOE_INTER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "q_lora_rank": Q_LORA,
        "partial_rotary_factor": (QK_ROPE as f64) / (HEAD_DIM as f64),
        "num_experts_per_tok": TOPK,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": SHARED,
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": true,
        "routed_scaling_factor": 1.5,
        "max_position_embeddings": MAX_POS,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "rope_parameters": {
            "main": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": (QK_ROPE as f64) / (HEAD_DIM as f64)
            },
            "compress": {
                "rope_type": "yarn",
                "rope_theta": 160000.0,
                "partial_rotary_factor": (QK_ROPE as f64) / (HEAD_DIM as f64),
                "factor": 4.0,
                "original_max_position_embeddings": 128,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "attention_factor": 1.0
            }
        },
        "layer_types": layer_types,
        "mlp_layer_types": mlp_types,
        "hc_mult": HC_MULT,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "swiglu_limit": 2.0,
        "sliding_window": SW,
        "o_groups": O_GROUPS,
        "o_lora_rank": O_LORA,
        "index_n_heads": INDEX_HEADS,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_topk": INDEX_TOPK,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "tie_word_embeddings": false
    });
    let obj = config.as_object_mut().expect("object");
    obj.insert("vision_n_layers".into(), serde_json::json!(V_LAYERS));
    obj.insert("vision_dim".into(), serde_json::json!(V_DIM));
    obj.insert("vision_n_heads".into(), serde_json::json!(V_HEADS));
    obj.insert("vision_inter_dim".into(), serde_json::json!(V_INTER));
    obj.insert("vision_patch_size".into(), serde_json::json!(V_PATCH));
    obj.insert("vision_rope_theta".into(), serde_json::json!(10000.0));
    obj.insert("vision_downsample_ratio".into(), serde_json::json!(V_RATIO));
    obj.insert("vision_max_n_token".into(), serde_json::json!(V_MAX_TOK));
    obj.insert("vision_min_pixels".into(), serde_json::json!(0));
    obj.insert("vision_max_wh_ratio".into(), serde_json::json!(8));
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let rng = &mut StdRng::seed_from_u64(seed);
    let hc_dim = HC_MULT * HIDDEN;
    let hc_mix = (2 + HC_MULT) * HC_MULT;
    let in_per_group = HEADS * HEAD_DIM / O_GROUPS;

    let mut w = HashMap::new();
    w.insert(
        "embed.weight".to_string(),
        rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    w.insert("norm.weight".to_string(), near_one(rng, &[HIDDEN])?);
    w.insert(
        "head.weight".to_string(),
        rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    w.insert(
        "hc_head_fn".to_string(),
        rand_tensor(rng, &[HC_MULT, hc_dim], WEIGHT_STD)?,
    );
    w.insert(
        "hc_head_base".to_string(),
        rand_tensor(rng, &[HC_MULT], 0.2)?,
    );
    w.insert(
        "hc_head_scale".to_string(),
        (rand_tensor(rng, &[1], 0.2)? + 0.5)?,
    );

    for (l, &ltype) in layer_types.iter().enumerate() {
        let p = format!("layers.{l}");
        w.insert(format!("{p}.attn_norm.weight"), near_one(rng, &[HIDDEN])?);
        w.insert(format!("{p}.ffn_norm.weight"), near_one(rng, &[HIDDEN])?);
        for hn in ["hc_attn", "hc_ffn"] {
            w.insert(
                format!("{p}.{hn}_fn"),
                rand_tensor(rng, &[hc_mix, hc_dim], WEIGHT_STD)?,
            );
            w.insert(format!("{p}.{hn}_base"), rand_tensor(rng, &[hc_mix], 0.2)?);
            w.insert(
                format!("{p}.{hn}_scale"),
                (rand_tensor(rng, &[3], 0.2)? + 0.5)?,
            );
        }

        let a = format!("{p}.attn");
        w.insert(
            format!("{a}.wq_a.weight"),
            rand_tensor(rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
        );
        w.insert(format!("{a}.q_norm.weight"), near_one(rng, &[Q_LORA])?);
        w.insert(
            format!("{a}.wq_b.weight"),
            rand_tensor(rng, &[HEADS * HEAD_DIM, Q_LORA], WEIGHT_STD)?,
        );
        w.insert(
            format!("{a}.wkv.weight"),
            rand_tensor(rng, &[HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        w.insert(format!("{a}.kv_norm.weight"), near_one(rng, &[HEAD_DIM])?);
        w.insert(
            format!("{a}.wo_a.weight"),
            rand_tensor(rng, &[O_GROUPS * O_LORA, in_per_group], WEIGHT_STD)?,
        );
        w.insert(
            format!("{a}.wo_b.weight"),
            rand_tensor(rng, &[HIDDEN, O_GROUPS * O_LORA], WEIGHT_STD)?,
        );
        w.insert(format!("{a}.attn_sink"), rand_tensor(rng, &[HEADS], 0.2)?);

        match ltype {
            "heavily_compressed_attention" => {
                let c = format!("{a}.compressor");
                w.insert(
                    format!("{c}.wkv.weight"),
                    rand_tensor(rng, &[HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                w.insert(
                    format!("{c}.wgate.weight"),
                    rand_tensor(rng, &[HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                w.insert(format!("{c}.ape"), rand_tensor(rng, &[128, HEAD_DIM], 0.2)?);
                w.insert(format!("{c}.norm.weight"), near_one(rng, &[HEAD_DIM])?);
            }
            "compressed_sparse_attention" => {
                let c = format!("{a}.compressor");
                w.insert(
                    format!("{c}.wkv.weight"),
                    rand_tensor(rng, &[2 * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                w.insert(
                    format!("{c}.wgate.weight"),
                    rand_tensor(rng, &[2 * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                w.insert(
                    format!("{c}.ape"),
                    rand_tensor(rng, &[4, 2 * HEAD_DIM], 0.2)?,
                );
                w.insert(format!("{c}.norm.weight"), near_one(rng, &[HEAD_DIM])?);
                let idx = format!("{a}.indexer");
                w.insert(
                    format!("{idx}.wq_b.weight"),
                    rand_tensor(rng, &[INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA], WEIGHT_STD)?,
                );
                w.insert(
                    format!("{idx}.weights_proj.weight"),
                    rand_tensor(rng, &[INDEX_HEADS, HIDDEN], WEIGHT_STD)?,
                );
                w.insert(
                    format!("{idx}.compressor.wkv.weight"),
                    rand_tensor(rng, &[2 * INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                w.insert(
                    format!("{idx}.compressor.wgate.weight"),
                    rand_tensor(rng, &[2 * INDEX_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
                );
                w.insert(
                    format!("{idx}.compressor.ape"),
                    rand_tensor(rng, &[4, 2 * INDEX_HEAD_DIM], 0.2)?,
                );
                w.insert(
                    format!("{idx}.compressor.norm.weight"),
                    near_one(rng, &[INDEX_HEAD_DIM])?,
                );
            }
            _ => {}
        }

        let m = format!("{p}.ffn");
        w.insert(
            format!("{m}.gate.weight"),
            rand_tensor(rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
        );
        if mlp_types[l] == "hash_moe" {
            let mut tid = Vec::with_capacity(VOCAB * TOPK);
            for tok in 0..VOCAB {
                let e0 = (tok + l) % EXPERTS;
                let mut e1 = (tok * 3 + l + 1) % EXPERTS;
                if e1 == e0 {
                    e1 = (e0 + 1) % EXPERTS;
                }
                tid.push(e0 as i64);
                tid.push(e1 as i64);
            }
            w.insert(
                format!("{m}.gate.tid2eid"),
                Tensor::from_vec(tid, (VOCAB, TOPK), &Device::Cpu)?,
            );
        } else {
            w.insert(format!("{m}.gate.bias"), rand_tensor(rng, &[EXPERTS], 0.3)?);
        }
        let mut bvl = rand_tensor(rng, &[EXPERTS], 0.4)?;
        if bias_vl_shift != 0.0 {
            let shift = Tensor::from_vec(
                (0..EXPERTS)
                    .map(|e| {
                        if e >= EXPERTS - 2 {
                            bias_vl_shift
                        } else {
                            -bias_vl_shift
                        }
                    })
                    .collect(),
                (EXPERTS,),
                &Device::Cpu,
            )?;
            bvl = (bvl + shift)?;
        }
        w.insert(format!("{m}.gate.bias_vl"), bvl);
        for e in 0..EXPERTS {
            w.insert(
                format!("{m}.experts.{e}.w1.weight"),
                rand_tensor(rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            w.insert(
                format!("{m}.experts.{e}.w3.weight"),
                rand_tensor(rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            w.insert(
                format!("{m}.experts.{e}.w2.weight"),
                rand_tensor(rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
            );
        }
        w.insert(
            format!("{m}.shared_experts.w1.weight"),
            rand_tensor(rng, &[MOE_INTER * SHARED, HIDDEN], WEIGHT_STD)?,
        );
        w.insert(
            format!("{m}.shared_experts.w3.weight"),
            rand_tensor(rng, &[MOE_INTER * SHARED, HIDDEN], WEIGHT_STD)?,
        );
        w.insert(
            format!("{m}.shared_experts.w2.weight"),
            rand_tensor(rng, &[HIDDEN, MOE_INTER * SHARED], WEIGHT_STD)?,
        );
    }

    // Vision tower weights (upstream `vision.*`, `aligner.*`, `image_*`)
    let patch_feats = 3 * V_PATCH * V_PATCH;
    w.insert(
        "vision.patch_embed.proj.weight".to_string(),
        rand_tensor(rng, &[V_DIM, patch_feats], WEIGHT_STD)?,
    );
    w.insert(
        "vision.patch_embed.proj.bias".to_string(),
        rand_tensor(rng, &[V_DIM], 0.05)?,
    );
    for i in 0..V_LAYERS {
        let b = format!("vision.blocks.{i}");
        w.insert(format!("{b}.norm1.weight"), near_one(rng, &[V_DIM])?);
        w.insert(format!("{b}.norm2.weight"), near_one(rng, &[V_DIM])?);
        w.insert(
            format!("{b}.attn.wqkv.weight"),
            rand_tensor(rng, &[3 * V_DIM, V_DIM], WEIGHT_STD)?,
        );
        w.insert(
            format!("{b}.attn.wqkv.bias"),
            rand_tensor(rng, &[3 * V_DIM], 0.05)?,
        );
        w.insert(
            format!("{b}.attn.wo.weight"),
            rand_tensor(rng, &[V_DIM, V_DIM], WEIGHT_STD)?,
        );
        w.insert(
            format!("{b}.attn.wo.bias"),
            rand_tensor(rng, &[V_DIM], 0.05)?,
        );
        w.insert(
            format!("{b}.mlp.w1.weight"),
            rand_tensor(rng, &[2 * V_INTER, V_DIM], WEIGHT_STD)?,
        );
        w.insert(
            format!("{b}.mlp.w2.weight"),
            rand_tensor(rng, &[V_DIM, V_INTER], WEIGHT_STD)?,
        );
    }
    w.insert("vision.norm.weight".to_string(), near_one(rng, &[V_DIM])?);
    w.insert(
        "aligner.w1.weight".to_string(),
        rand_tensor(rng, &[HIDDEN, V_DIM * V_RATIO * V_RATIO], WEIGHT_STD)?,
    );
    w.insert(
        "aligner.w1.bias".to_string(),
        rand_tensor(rng, &[HIDDEN], 0.05)?,
    );
    w.insert(
        "aligner.w2.weight".to_string(),
        rand_tensor(rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    w.insert(
        "aligner.w2.bias".to_string(),
        rand_tensor(rng, &[HIDDEN], 0.05)?,
    );
    for s in ["image_start", "image_end", "image_newline", "image_pad"] {
        w.insert(s.to_string(), rand_tensor(rng, &[HIDDEN], 0.2)?);
    }

    inference_tensor::safetensors::save(&w, dir.path().join("model.safetensors"))?;
    Ok((dir, w, config))
}

fn push_f32_qtensor(
    out: &mut Vec<(String, QTensor)>,
    name: String,
    tensor: &Tensor,
) -> anyhow::Result<()> {
    let t = tensor.to_dtype(DType::F32)?.contiguous()?;
    out.push((
        name,
        QTensor::quantize(&t, inference_tensor::quantized::GgmlDType::F32)?,
    ));
    Ok(())
}

fn export_gguf_and_mmproj(
    hf_dir: &Path,
    w: &HashMap<String, Tensor>,
) -> anyhow::Result<(tempfile::TempDir, String, String)> {
    let gguf_dir = tempfile::tempdir()?;
    let source = HfGgufSource::open(
        hf_dir,
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some("deepseek-v3".to_string()),
        },
    )?;
    requantize_source(
        &source,
        &gguf_dir.path().join(TEXT_GGUF),
        &float_plan(),
        |_, _, _| {},
    )?;

    let patch_area = V_PATCH * V_PATCH * V_RATIO * V_RATIO;
    let meta: Vec<(&str, GgufValue)> = vec![
        ("general.architecture", GgufValue::String("clip".into())),
        ("clip.has_vision_encoder", GgufValue::Bool(true)),
        (
            "clip.projector_type",
            GgufValue::String("deepseek4v".into()),
        ),
        ("clip.vision.block_count", GgufValue::U32(V_LAYERS as u32)),
        ("clip.vision.embedding_length", GgufValue::U32(V_DIM as u32)),
        (
            "clip.vision.attention.head_count",
            GgufValue::U32(V_HEADS as u32),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufValue::U32(V_INTER as u32),
        ),
        ("clip.vision.patch_size", GgufValue::U32(V_PATCH as u32)),
        (
            "clip.vision.projector.scale_factor",
            GgufValue::U32(V_RATIO as u32),
        ),
        ("clip.vision.image_min_pixels", GgufValue::U32(0)),
        (
            "clip.vision.image_max_pixels",
            GgufValue::U32((V_MAX_TOK * patch_area) as u32),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon",
            GgufValue::F32(1e-6),
        ),
        ("clip.vision.rope.freq_base", GgufValue::F32(10000.0)),
    ];

    let mut q_tensors = Vec::new();
    let patch_conv = w["vision.patch_embed.proj.weight"].reshape((V_DIM, 3, V_PATCH, V_PATCH))?;
    push_f32_qtensor(&mut q_tensors, "v.patch_embd.weight".into(), &patch_conv)?;
    push_f32_qtensor(
        &mut q_tensors,
        "v.patch_embd.bias".into(),
        &w["vision.patch_embed.proj.bias"],
    )?;
    for i in 0..V_LAYERS {
        let b = format!("vision.blocks.{i}");
        let g = format!("v.blk.{i}");
        push_f32_qtensor(
            &mut q_tensors,
            format!("{g}.ln1.weight"),
            &w[&format!("{b}.norm1.weight")],
        )?;
        push_f32_qtensor(
            &mut q_tensors,
            format!("{g}.ln2.weight"),
            &w[&format!("{b}.norm2.weight")],
        )?;
        push_f32_qtensor(
            &mut q_tensors,
            format!("{g}.attn_qkv.weight"),
            &w[&format!("{b}.attn.wqkv.weight")],
        )?;
        push_f32_qtensor(
            &mut q_tensors,
            format!("{g}.attn_qkv.bias"),
            &w[&format!("{b}.attn.wqkv.bias")],
        )?;
        push_f32_qtensor(
            &mut q_tensors,
            format!("{g}.attn_out.weight"),
            &w[&format!("{b}.attn.wo.weight")],
        )?;
        push_f32_qtensor(
            &mut q_tensors,
            format!("{g}.attn_out.bias"),
            &w[&format!("{b}.attn.wo.bias")],
        )?;
        let w1 = &w[&format!("{b}.mlp.w1.weight")];
        push_f32_qtensor(
            &mut q_tensors,
            format!("{g}.ffn_gate.weight"),
            &w1.narrow(0, 0, V_INTER)?,
        )?;
        push_f32_qtensor(
            &mut q_tensors,
            format!("{g}.ffn_up.weight"),
            &w1.narrow(0, V_INTER, V_INTER)?,
        )?;
        push_f32_qtensor(
            &mut q_tensors,
            format!("{g}.ffn_down.weight"),
            &w[&format!("{b}.mlp.w2.weight")],
        )?;
    }
    push_f32_qtensor(
        &mut q_tensors,
        "v.post_ln.weight".into(),
        &w["vision.norm.weight"],
    )?;
    push_f32_qtensor(
        &mut q_tensors,
        "mm.1.weight".into(),
        &w["aligner.w1.weight"],
    )?;
    push_f32_qtensor(&mut q_tensors, "mm.1.bias".into(), &w["aligner.w1.bias"])?;
    push_f32_qtensor(
        &mut q_tensors,
        "mm.2.weight".into(),
        &w["aligner.w2.weight"],
    )?;
    push_f32_qtensor(&mut q_tensors, "mm.2.bias".into(), &w["aligner.w2.bias"])?;
    push_f32_qtensor(
        &mut q_tensors,
        "v.token_embd.img_start".into(),
        &w["image_start"],
    )?;
    push_f32_qtensor(
        &mut q_tensors,
        "v.token_embd.img_end".into(),
        &w["image_end"],
    )?;
    push_f32_qtensor(
        &mut q_tensors,
        "v.image_newline".into(),
        &w["image_newline"],
    )?;
    push_f32_qtensor(
        &mut q_tensors,
        "v.token_embd.img_pad".into(),
        &w["image_pad"],
    )?;

    let mut file = std::fs::File::create(gguf_dir.path().join(MMPROJ_GGUF))?;
    let meta_refs: Vec<(&str, &GgufValue)> = meta.iter().map(|(k, v)| (*k, v)).collect();
    let refs: Vec<(&str, &QTensor)> = q_tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    gguf_file::write(&mut file, &meta_refs, &refs)?;
    Ok((gguf_dir, TEXT_GGUF.to_string(), MMPROJ_GGUF.to_string()))
}

fn image_request(images: Vec<image::DynamicImage>) -> RequestBuilder {
    crate::tiny_harness::image_request("Describe.", images, MAX_LEN)
}

fn assert_trace_matches(label: &str, a: &[(u32, f32)], b: &[(u32, f32)], tol: f32) {
    assert!(!a.is_empty(), "{label}: empty output");
    crate::tiny_harness::assert_trace_matches(label, a, b, tol);
}

fn max_diff_tensor(a: &Tensor, b: &Tensor) -> anyhow::Result<f32> {
    let av = a.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let bv = b.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    assert_eq!(av.len(), bv.len());
    Ok(av
        .iter()
        .zip(&bv)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max))
}

#[tokio::test]
async fn deepseek_v4_vl_spelled_placeholders_stay_text() -> anyhow::Result<()> {
    let (dir, _, _) = build_tiny_dsv4_vl(0xD504_7001, 0.0)?;
    let model = MultimodalModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    // three spellings for one image place nothing
    crate::tiny_harness::spelled_placeholders_stay_text(
        &model,
        &synthetic_image(20, 28, 1),
        &["<image>", "</think>"],
    )
    .await
}

#[tokio::test]
async fn deepseek_v4_vl_tiny_hf_gguf_and_sensitivity() -> anyhow::Result<()> {
    let (hf_dir, weights, _) = build_tiny_dsv4_vl(0xD504_7001, 0.0)?;
    let (hf_bvl_dir, _, _) = build_tiny_dsv4_vl(0xD504_7001, 5.0)?;

    let hf_model = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let hf_bvl = MultimodalModelBuilder::new(hf_bvl_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;

    // 20x28 -> 5x7 patches -> 2x3 aligner grid (odd n_llm_h = 3).
    let img = synthetic_image(20, 28, 1);
    let first = hf_model
        .send_chat_request(image_request(vec![img.clone()]))
        .await?;
    let repeat = hf_model
        .send_chat_request(image_request(vec![img.clone()]))
        .await?;
    let first_trace = trace(&first);
    assert_trace_matches(
        "dsv4_vl repeat cache",
        &first_trace,
        &trace(&repeat),
        LOGPROB_TOL,
    );

    // Perturbing `bias_vl` must alter image-token routing and output logprobs.
    let bvl_trace = trace(
        &hf_bvl
            .send_chat_request(image_request(vec![img.clone()]))
            .await?,
    );
    let bvl_delta = first_trace
        .iter()
        .zip(&bvl_trace)
        .map(|((_, a), (_, b))| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        bvl_delta > 1e-3,
        "bias_vl perturbation had no effect ({bvl_delta})"
    );

    // Native GGUF `deepseek4` + `deepseek4v` mmproj (no base HF config needed).
    let (gguf_dir, text_file, mmproj_file) = export_gguf_and_mmproj(hf_dir.path(), &weights)?;
    let gguf_model = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![text_file])
        .with_mmproj_files(vec![mmproj_file])
        .with_tokenizer_json(hf_dir.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let gguf_trace = trace(
        &gguf_model
            .send_chat_request(image_request(vec![img]))
            .await?,
    );
    assert_trace_matches("dsv4_vl gguf vs hf", &first_trace, &gguf_trace, LOGPROB_TOL);
    Ok(())
}

/// The vision files store the text model as the text files do, and the vision tower in BF16.
#[tokio::test]
async fn deepseek_v4_vl_published_layout_matches_its_decoded_weights() -> anyhow::Result<()> {
    let (dir, weights, mut config) = build_tiny_dsv4_vl(0xD504_7003, 0.0)?;
    let (stored, decoded) = publish(&weights, ExpertDtype::Fp4)?;
    let img = synthetic_image(20, 28, 1);
    let mut traces = Vec::new();
    for packed in [false, true] {
        if packed {
            save_stored(&stored, dir.path())?;
            set_quantization(&mut config, ExpertDtype::Fp4);
            std::fs::write(dir.path().join("config.json"), config.to_string())?;
        } else {
            inference_tensor::safetensors::save(&decoded, dir.path().join("model.safetensors"))?;
        }
        let model = MultimodalModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
        let request = image_request(vec![img.clone()]);
        traces.push(trace(&model.send_chat_request(request).await?));
    }
    assert_trace_matches(
        "dsv4_vl packed vs decoded",
        &traces[0],
        &traces[1],
        LOGPROB_TOL,
    );
    Ok(())
}

/// The vision tower is stored too, so a picture is answered from the UQFF alone as by the load that wrote it.
#[tokio::test]
async fn deepseek_v4_vl_uqff_reloads_as_written() -> anyhow::Result<()> {
    let (dir, weights, mut config) = build_tiny_dsv4_vl(0xD504_7003, 0.0)?;
    save_stored(&publish(&weights, ExpertDtype::Fp4)?.0, dir.path())?;
    set_quantization(&mut config, ExpertDtype::Fp4);
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let mut devices = vec!["cpu"];
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_ok() {
        devices.push("cuda:0");
    }
    for device in devices {
        let (written, read) = traces::isq_and_uqff_reload_traces(
            dir.path(),
            |dir| {
                MultimodalModelBuilder::new(dir.to_string_lossy())
                    .with_dtype(ModelDType::F32)
                    .with_device(device)
            },
            || image_request(vec![synthetic_image(20, 28, 1)]),
            UQFF_STEPS,
        )
        .await?;
        assert_trace_matches("dsv4_vl from UQFF", &written, &read, LOGPROB_TOL);
    }
    Ok(())
}

#[test]
fn deepseek_v4_vl_bidirectional_span_propagates_backwards() -> anyhow::Result<()> {
    let (hf_dir, _, _) = build_tiny_dsv4_vl(0xD504_7002, 0.0)?;
    let cfg_str = std::fs::read_to_string(hf_dir.path().join("config.json"))?;
    let cfg = DeepseekV4Config::from_json(&cfg_str)?;
    let vb = from_mmaped_safetensors(
        vec![hf_dir.path().join("model.safetensors")],
        Some(DType::F32),
        &Device::Cpu,
        Vec::new(),
        true,
        None,
        |_| true,
        Arc::new(|_| inference_nn::utils::varbuilder_utils::DeviceForLoadTensor::Base),
    )?;
    let meta = NormalLoadingMetadata {
        mapper: Box::new(DummyDeviceMapper {
            nm_device: Device::Cpu,
        }),
        loading_isq: false,
        real_device: Device::Cpu,
        multi_progress: Arc::new(indicatif::MultiProgress::new()),
        matformer_slicing_config: None,
        rope_pairing: None,
        paged_kv: None,
    };
    let model = DeepseekV4::new(&cfg, vb, meta, AttentionImplementation::Eager)?;
    let input_ids = Tensor::from_vec(vec![2u32, 0, 0, 0, 0, 0, 3], (1, 7), &Device::Cpu)?;
    let base_emb = model.embed(&input_ids)?;
    let mut mod_vec = base_emb.to_vec3::<f32>()?;
    for v in &mut mod_vec[0][5] {
        *v += 3.0;
    }
    let mod_emb = Tensor::from_vec(
        mod_vec.into_iter().flatten().flatten().collect::<Vec<_>>(),
        base_emb.shape(),
        &Device::Cpu,
    )?;
    let mask = Tensor::from_vec(vec![0u8, 1, 1, 1, 1, 1, 0], (7,), &Device::Cpu)?;
    let spans = vec![vec![Dsv4ImageSpan { start: 1, end: 5 }]];
    let offsets = [0usize];
    let ctx_lens = [(0usize, 7usize)];
    let pos_ids: Vec<usize> = (0..7).collect();
    let flash = FlashParams::empty(false);

    let mut ctx_a = ModelForwardContext::new(&offsets, &ctx_lens, &pos_ids, None, &flash);
    let out_a =
        model.forward_embeds(base_emb, &input_ids, Some(&mask), Some(&spans), &mut ctx_a)?;
    let mut ctx_b = ModelForwardContext::new(&offsets, &ctx_lens, &pos_ids, None, &flash);
    let out_b = model.forward_embeds(mod_emb, &input_ids, Some(&mask), Some(&spans), &mut ctx_b)?;

    // Position 2 (before modified position 5) must change under intra-image bidirectional visibility.
    let diff_pos2 = max_diff_tensor(&out_a.narrow(1, 2, 1)?, &out_b.narrow(1, 2, 1)?)?;
    assert!(
        diff_pos2 > 1e-4,
        "intra-image bidirectional attention did not propagate backwards (diff={diff_pos2})"
    );
    Ok(())
}

#[test]
fn deepseek_v4_pytorch_parity_when_fixture_present() -> anyhow::Result<()> {
    let Ok(fixture) = std::env::var("DSV4_PARITY_FIXTURE") else {
        eprintln!(
            "SKIP deepseek_v4_pytorch_parity_when_fixture_present: DSV4_PARITY_FIXTURE unset"
        );
        return Ok(());
    };
    let dir = Path::new(&fixture);
    let cfg_str = std::fs::read_to_string(dir.join("config.json"))?;
    let vl_cfg = DeepSeekV4VlConfig::parse(&cfg_str)?;
    let ref_tensors =
        inference_tensor::safetensors::load(dir.join("ref.safetensors"), &Device::Cpu)?;
    let meta_i64 = ref_tensors["meta"].to_vec1::<i64>()?;
    let (n_vit_h, n_vit_w, n_llm_h, n_llm_w, start_pos, lead_pad, _block_len) = (
        meta_i64[0] as usize,
        meta_i64[1] as usize,
        meta_i64[2] as usize,
        meta_i64[3] as usize,
        meta_i64[4] as usize,
        meta_i64[5] as usize,
        meta_i64[6] as usize,
    );

    let vb = from_mmaped_safetensors(
        vec![dir.join("model.safetensors")],
        Some(DType::F32),
        &Device::Cpu,
        Vec::new(),
        true,
        None,
        |_| true,
        Arc::new(|_| inference_nn::utils::varbuilder_utils::DeviceForLoadTensor::Base),
    )?;
    let tower = DeepseekV4VisionTower::load(&vl_cfg.vision, vb.clone())?;
    let aligner_out = tower.encode_aligner(&ref_tensors["patches"], n_vit_h, n_vit_w)?;
    let d_align = max_diff_tensor(&aligner_out, &ref_tensors["aligner_out"])?;
    eprintln!("PyTorch parity aligner_out max_abs_diff = {d_align:.3e}");
    assert!(d_align < 1e-5, "aligner_out diff {d_align}");

    let block = tower.assemble_block(&aligner_out, n_llm_h, n_llm_w, lead_pad)?;
    let d_block = max_diff_tensor(&block, &ref_tensors["assembled_block"])?;
    eprintln!("PyTorch parity assembled_block max_abs_diff = {d_block:.3e}");
    assert!(d_block < 1e-5, "assembled_block diff {d_block}");

    let load_meta = NormalLoadingMetadata {
        mapper: Box::new(DummyDeviceMapper {
            nm_device: Device::Cpu,
        }),
        loading_isq: false,
        real_device: Device::Cpu,
        multi_progress: Arc::new(indicatif::MultiProgress::new()),
        matformer_slicing_config: None,
        rope_pairing: None,
        paged_kv: None,
    };
    let text_model = DeepseekV4::new(&vl_cfg.text, vb, load_meta, AttentionImplementation::Eager)?;
    let input_ids = ref_tensors["input_ids"].to_dtype(DType::U32)?;
    let seq_len = input_ids.dim(1)?;
    let base_emb = text_model.embed(&input_ids)?;
    let prefix = base_emb.narrow(1, 0, start_pos)?;
    let block_3d = block.unsqueeze(0)?;
    let suffix_start = start_pos + block.dim(0)?;
    let suffix = base_emb.narrow(1, suffix_start, seq_len - suffix_start)?;
    let merged = Tensor::cat(&[&prefix, &block_3d, &suffix], 1)?;
    let mask = ref_tensors["image_mask"].reshape((seq_len,))?;
    let spans = vec![vec![Dsv4ImageSpan {
        start: start_pos + lead_pad,
        end: suffix_start - 1,
    }]];
    let offsets = [0usize];
    let ctx_lens = [(0usize, seq_len)];
    let pos_ids: Vec<usize> = (0..seq_len).collect();
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &ctx_lens, &pos_ids, None, &flash);
    let vl_logits =
        text_model.forward_embeds(merged, &input_ids, Some(&mask), Some(&spans), &mut ctx)?;
    let d_vl = max_diff_tensor(&vl_logits, &ref_tensors["vl_logits"])?;
    eprintln!("PyTorch parity vl_logits max_abs_diff = {d_vl:.3e}");
    assert!(d_vl < 1e-4, "vl_logits diff {d_vl}");

    let (mtp_logits, mtp_chain) = text_model.mtp_draft_logits_direct(
        &ref_tensors["mtp_embeds"],
        &ref_tensors["mtp_h_in"],
        &[4],
    )?;
    let d_chain = max_diff_tensor(&mtp_chain, &ref_tensors["mtp_chain_hidden"])?;
    let d_mtp = max_diff_tensor(&mtp_logits, &ref_tensors["mtp_logits"])?;
    eprintln!(
        "PyTorch parity mtp_chain max_abs_diff = {d_chain:.3e}, mtp_logits max_abs_diff = {d_mtp:.3e}"
    );
    assert!(d_chain < 1e-5, "mtp_chain diff {d_chain}");
    assert!(d_mtp < 1e-4, "mtp_logits diff {d_mtp}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn deepseek_v4_vl_tiny_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIP deepseek_v4_vl_tiny_cuda_paged_matches_cpu: no CUDA device");
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_dsv4_vl(0xD504_7003, 0.0)?;
    let cpu = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let img = synthetic_image(20, 28, 7);
    let c = trace(
        &cpu.send_chat_request(image_request(vec![img.clone()]))
            .await?,
    );
    let g = trace(&cuda.send_chat_request(image_request(vec![img])).await?);
    assert_trace_matches("dsv4_vl cuda paged vs cpu", &c, &g, CUDA_LOGPROB_TOL);
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn deepseek_v4_vl_tiny_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        eprintln!("SKIP deepseek_v4_vl_tiny_vulkan_paged_matches_cpu: no Vulkan device");
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_dsv4_vl(0xD504_7004, 0.0)?;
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
    let img = synthetic_image(20, 28, 9);
    let c = trace(
        &cpu.send_chat_request(image_request(vec![img.clone()]))
            .await?,
    );
    let v = trace(&vk.send_chat_request(image_request(vec![img])).await?);
    assert_trace_matches("dsv4_vl vulkan paged vs cpu", &c, &v, VULKAN_LOGPROB_TOL);
    Ok(())
}
