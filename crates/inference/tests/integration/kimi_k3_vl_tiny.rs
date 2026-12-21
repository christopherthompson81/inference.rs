//! Tiny random-weight Kimi-K3 multimodal (`KimiK3ForConditionalGeneration`) end-to-end tests:
//! MoonViT3d RMSNorm bias-free vision tower with bilinear pos_emb interpolation and
//! `qkv_hidden_size != vt_hidden_size`, `PatchMergerMLPV2` projector, hybrid KDA/MLA decoder
//! with latent MoE + `situ` + cross-layer residual attention, image sensitivity, text-only
//! fallback on the multimodal model, PyTorch F32 parity (when `KIMI_K3_PARITY_FIXTURE` is set),
//! CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;

use image::{DynamicImage, Rgb, RgbImage};
#[cfg(any(feature = "cuda", feature = "vulkan"))]
use inference::PagedAttentionMetaBuilder;
use inference::{
    ModelDType, MultimodalMessages, MultimodalModelBuilder, RequestBuilder, TextMessageRole,
};
use inference_nn::vision::moonvit::{MoonVitModel, MoonVitPatchMergerV2Projector};
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

const BASE_TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);

const KIMI_K3_SPECIAL_TOKENS: [&str; 10] = [
    "<|im_system|>",
    "<|im_user|>",
    "<|im_assistant|>",
    "<|im_middle|>",
    "<|im_end|>",
    "<|media_begin|>",
    "<|media_content|>",
    "<|media_end|>",
    "<|media_pad|>",
    "<|kimi_image_placeholder|>",
];
const FIRST_SPECIAL_ID: usize = 266;
const MEDIA_PAD_ID: usize = FIRST_SPECIAL_ID + 8; // `<|media_pad|>` = 274
const VOCAB: usize = FIRST_SPECIAL_ID + KIMI_K3_SPECIAL_TOKENS.len(); // 276

const V_PATCH: usize = 4;
const V_HIDDEN: usize = 32;
const V_QKV_HIDDEN: usize = 48; // 2 heads * head_dim 24 != V_HIDDEN
const V_INTER: usize = 64;
const V_LAYERS: usize = 2;
const V_HEADS: usize = 2;
const V_POS_SIDE: usize = 4;
const V_POS_TIME: usize = 4;
const V_MERGE: usize = 2;

const T_HIDDEN: usize = 64;
const T_LATENT: usize = 32;
const T_INTER: usize = 64;
const T_MOE_INTER: usize = 32;
const T_LAYERS: usize = 3;
const FULL_ATTN_LAYERS: [usize; 1] = [2]; // 1-based: layer 0,2 KDA; layer 1 MLA
const KDA_HEADS: usize = 2;
const KDA_HEAD_DIM: usize = 64;
const KDA_WIDTH: usize = KDA_HEADS * KDA_HEAD_DIM;
const CONV: usize = 4;
const MLA_HEADS: usize = 2;
const Q_LORA: usize = 32;
const KV_LORA: usize = 512;
const NOPE: usize = 16;
const ROPE: usize = 64;
const V_HEAD: usize = 16;
const EXPERTS: usize = 4;
const TOP_K_EXPERTS: usize = 2;
const ATTN_RES_BLOCK_SIZE: usize = 2;
const SITU_BETA: f64 = 4.0;
const SITU_LINEAR_BETA: f64 = 25.0;
const GATE_LOWER_BOUND: f64 = -5.0;

const WEIGHT_STD: f32 = 0.08;
const MAX_LEN: usize = 4;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

fn rand_tensor(rng: &mut StdRng, shape: &[usize], std_dev: f32) -> anyhow::Result<Tensor> {
    let normal = Normal::new(0f32, std_dev)?;
    let count: usize = shape.iter().product();
    let data: Vec<f32> = (0..count).map(|_| normal.sample(rng)).collect();
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?)
}

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    Ok((rand_tensor(rng, shape, 0.05)? + 1.0)?)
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
        for (offset, content) in KIMI_K3_SPECIAL_TOKENS.iter().enumerate() {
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
        for (offset, content) in KIMI_K3_SPECIAL_TOKENS.iter().enumerate() {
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
        dir.join("generation_config.json"),
        serde_json::json!({"eos_token_id": 2}).to_string(),
    )?;
    Ok(())
}

fn build_tiny_kimi_k3_vl(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;

    let vision_config = serde_json::json!({
        "patch_size": V_PATCH,
        "init_pos_emb_height": V_POS_SIDE,
        "init_pos_emb_width": V_POS_SIDE,
        "init_pos_emb_time": V_POS_TIME,
        "pos_emb_type": "divided_fixed",
        "pos_emb_interpolation_mode": "bilinear",
        "vt_num_attention_heads": V_HEADS,
        "vt_num_hidden_layers": V_LAYERS,
        "vt_hidden_size": V_HIDDEN,
        "vt_intermediate_size": V_INTER,
        "qkv_hidden_size": V_QKV_HIDDEN,
        "norm_type": "rmsnorm",
        "mlp_type": "mlp2",
        "activation_func": "gelu_pytorch_tanh",
        "attn_bias": false,
        "linear_bias": false,
        "patch_embed_proj_bias": false,
        "merge_kernel_size": [V_MERGE, V_MERGE],
        "merge_type": "sd2_tpool",
        "mm_hidden_size": V_HIDDEN,
        "mm_projector_type": "patchmergerv2",
        "projector_hidden_act": "gelu",
        "projector_ln_eps": 1e-5,
        "text_hidden_size": T_HIDDEN
    });
    let text_config = serde_json::json!({
        "model_type": "kimi_linear",
        "vocab_size": VOCAB,
        "hidden_size": T_HIDDEN,
        "intermediate_size": T_INTER,
        "num_hidden_layers": T_LAYERS,
        "num_attention_heads": MLA_HEADS,
        "num_key_value_heads": MLA_HEADS,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": NOPE,
        "qk_rope_head_dim": ROPE,
        "v_head_dim": V_HEAD,
        "mla_use_nope": true,
        "num_experts": EXPERTS,
        "num_experts_per_token": TOP_K_EXPERTS,
        "moe_intermediate_size": T_MOE_INTER,
        "num_shared_experts": 1,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "moe_renormalize": true,
        "moe_router_activation_func": "sigmoid",
        "routed_scaling_factor": 1.5,
        "num_expert_group": 1,
        "topk_group": 1,
        "routed_expert_hidden_size": T_LATENT,
        "attn_res_block_size": ATTN_RES_BLOCK_SIZE,
        "hidden_act": "situ",
        "activation_situ_beta": SITU_BETA,
        "activation_situ_linear_beta": SITU_LINEAR_BETA,
        "model_max_length": 512,
        "linear_attn_config": {
            "full_attn_layers": FULL_ATTN_LAYERS,
            "head_dim": KDA_HEAD_DIM,
            "num_heads": KDA_HEADS,
            "short_conv_kernel_size": CONV,
            "gate_lower_bound": GATE_LOWER_BOUND
        }
    });
    let config = serde_json::json!({
        "architectures": ["KimiK3ForConditionalGeneration"],
        "model_type": "kimi_k3",
        "image_placeholder": "<|kimi_image_placeholder|>",
        "media_placeholder_token_id": MEDIA_PAD_ID,
        "vision_config": vision_config,
        "text_config": text_config
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    std::fs::write(
        dir.path().join("preprocessor_config.json"),
        serde_json::json!({
            "media_proc_cfg": {
                "in_patch_limit": 65536,
                "patch_size": V_PATCH,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "merge_kernel_size": V_MERGE,
                "fixed_output_tokens": null,
                "patch_limit_on_one_side": 512,
                "transparent_bg_config": {
                    "pattern": "chessboard",
                    "chessboard_square_size": 8,
                    "chessboard_square_on_top_left": true,
                    "chessboard_white_value": 255,
                    "chessboard_gray_value": 180
                },
                "transparent_bg_fill_stage": "after_resize"
            }
        })
        .to_string(),
    )?;

    let rng = &mut StdRng::seed_from_u64(seed);
    let mut weights = HashMap::new();

    // MoonViT3d RMSNorm bias-free vision tower.
    weights.insert(
        "vision_tower.patch_embed.proj.weight".to_string(),
        rand_tensor(rng, &[V_HIDDEN, 3, V_PATCH, V_PATCH], WEIGHT_STD)?,
    );
    weights.insert(
        "vision_tower.patch_embed.pos_emb.weight".to_string(),
        rand_tensor(rng, &[V_POS_SIDE, V_POS_SIDE, V_HIDDEN], WEIGHT_STD)?,
    );
    for layer in 0..V_LAYERS {
        let b = format!("vision_tower.encoder.blocks.{layer}");
        weights.insert(format!("{b}.norm0.weight"), near_one(rng, &[V_HIDDEN])?);
        weights.insert(format!("{b}.norm1.weight"), near_one(rng, &[V_HIDDEN])?);
        weights.insert(
            format!("{b}.wqkv.weight"),
            rand_tensor(rng, &[3 * V_QKV_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{b}.wo.weight"),
            rand_tensor(rng, &[V_HIDDEN, V_QKV_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{b}.mlp.fc0.weight"),
            rand_tensor(rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{b}.mlp.fc1.weight"),
            rand_tensor(rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
    }
    weights.insert(
        "vision_tower.encoder.final_layernorm.weight".to_string(),
        near_one(rng, &[V_HIDDEN])?,
    );

    // PatchMergerMLPV2 projector (no biases, post RMSNorm).
    let merged_dim = V_HIDDEN * V_MERGE * V_MERGE;
    weights.insert(
        "mm_projector.proj.0.weight".to_string(),
        rand_tensor(rng, &[merged_dim, merged_dim], WEIGHT_STD)?,
    );
    weights.insert(
        "mm_projector.proj.2.weight".to_string(),
        rand_tensor(rng, &[T_HIDDEN, merged_dim], WEIGHT_STD)?,
    );
    weights.insert(
        "mm_projector.post_norm.weight".to_string(),
        near_one(rng, &[T_HIDDEN])?,
    );

    // Hybrid KDA + MLA latent MoE language model.
    weights.insert(
        "language_model.model.embed_tokens.weight".to_string(),
        rand_tensor(rng, &[VOCAB, T_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "language_model.model.norm.weight".to_string(),
        near_one(rng, &[T_HIDDEN])?,
    );
    weights.insert(
        "language_model.lm_head.weight".to_string(),
        rand_tensor(rng, &[VOCAB, T_HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        "language_model.model.output_attn_res_norm.weight".to_string(),
        near_one(rng, &[T_HIDDEN])?,
    );
    weights.insert(
        "language_model.model.output_attn_res_proj.weight".to_string(),
        rand_tensor(rng, &[1, T_HIDDEN], 0.2)?,
    );
    for layer in 0..T_LAYERS {
        let l = format!("language_model.model.layers.{layer}");
        weights.insert(
            format!("{l}.input_layernorm.weight"),
            near_one(rng, &[T_HIDDEN])?,
        );
        weights.insert(
            format!("{l}.post_attention_layernorm.weight"),
            near_one(rng, &[T_HIDDEN])?,
        );
        for res_prefix in ["self_attention_res", "mlp_res"] {
            weights.insert(
                format!("{l}.{res_prefix}_norm.weight"),
                near_one(rng, &[T_HIDDEN])?,
            );
            weights.insert(
                format!("{l}.{res_prefix}_proj.weight"),
                rand_tensor(rng, &[1, T_HIDDEN], 0.2)?,
            );
        }
        let a = format!("{l}.self_attn");
        if FULL_ATTN_LAYERS.contains(&(layer + 1)) {
            weights.insert(
                format!("{a}.q_a_proj.weight"),
                rand_tensor(rng, &[Q_LORA, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.q_a_layernorm.weight"),
                near_one(rng, &[Q_LORA])?,
            );
            weights.insert(
                format!("{a}.q_b_proj.weight"),
                rand_tensor(rng, &[MLA_HEADS * (NOPE + ROPE), Q_LORA], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.kv_a_proj_with_mqa.weight"),
                rand_tensor(rng, &[KV_LORA + ROPE, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.kv_a_layernorm.weight"),
                near_one(rng, &[KV_LORA])?,
            );
            weights.insert(
                format!("{a}.kv_b_proj.weight"),
                rand_tensor(rng, &[MLA_HEADS * (NOPE + V_HEAD), KV_LORA], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.g_proj.weight"),
                rand_tensor(rng, &[MLA_HEADS * V_HEAD, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(rng, &[T_HIDDEN, MLA_HEADS * V_HEAD], WEIGHT_STD)?,
            );
        } else {
            for proj in ["q_proj", "k_proj", "v_proj", "g_proj"] {
                weights.insert(
                    format!("{a}.{proj}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, T_HIDDEN], WEIGHT_STD)?,
                );
            }
            for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                weights.insert(
                    format!("{a}.{conv}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, 1, CONV], WEIGHT_STD)?,
                );
            }
            weights.insert(
                format!("{a}.f_a_proj.weight"),
                rand_tensor(rng, &[KDA_HEAD_DIM, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.f_b_proj.weight"),
                rand_tensor(rng, &[KDA_WIDTH, KDA_HEAD_DIM], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.b_proj.weight"),
                rand_tensor(rng, &[KDA_HEADS, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.dt_bias"),
                rand_tensor(rng, &[KDA_WIDTH], WEIGHT_STD)?,
            );
            weights.insert(format!("{a}.A_log"), rand_tensor(rng, &[KDA_HEADS], 0.3)?);
            weights.insert(
                format!("{a}.o_norm.weight"),
                near_one(rng, &[KDA_HEAD_DIM])?,
            );
            weights.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(rng, &[T_HIDDEN, KDA_WIDTH], WEIGHT_STD)?,
            );
        }

        if layer == 0 {
            weights.insert(
                format!("{l}.mlp.gate_proj.weight"),
                rand_tensor(rng, &[T_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{l}.mlp.up_proj.weight"),
                rand_tensor(rng, &[T_INTER, T_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{l}.mlp.down_proj.weight"),
                rand_tensor(rng, &[T_HIDDEN, T_INTER], WEIGHT_STD)?,
            );
            continue;
        }
        let m = format!("{l}.block_sparse_moe");
        weights.insert(
            format!("{m}.gate.weight"),
            rand_tensor(rng, &[EXPERTS, T_HIDDEN], 0.4)?,
        );
        weights.insert(
            format!("{m}.gate.e_score_correction_bias"),
            rand_tensor(rng, &[EXPERTS], 0.2)?,
        );
        weights.insert(
            format!("{m}.routed_expert_down_proj.weight"),
            rand_tensor(rng, &[T_LATENT, T_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.routed_expert_norm.weight"),
            near_one(rng, &[T_LATENT])?,
        );
        weights.insert(
            format!("{m}.routed_expert_up_proj.weight"),
            rand_tensor(rng, &[T_HIDDEN, T_LATENT], WEIGHT_STD)?,
        );
        for e in 0..EXPERTS {
            let ep = format!("{m}.experts.{e}");
            weights.insert(
                format!("{ep}.w1.weight"),
                rand_tensor(rng, &[T_MOE_INTER, T_LATENT], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{ep}.w3.weight"),
                rand_tensor(rng, &[T_MOE_INTER, T_LATENT], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{ep}.w2.weight"),
                rand_tensor(rng, &[T_LATENT, T_MOE_INTER], WEIGHT_STD)?,
            );
        }
        weights.insert(
            format!("{m}.shared_experts.gate_proj.weight"),
            rand_tensor(rng, &[T_MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.shared_experts.up_proj.weight"),
            rand_tensor(rng, &[T_MOE_INTER, T_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.shared_experts.down_proj.weight"),
            rand_tensor(rng, &[T_HIDDEN, T_MOE_INTER], WEIGHT_STD)?,
        );
    }

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn synthetic_image(w: u32, h: u32, seed: u8) -> DynamicImage {
    let mut img = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            img.put_pixel(
                x,
                y,
                Rgb([
                    ((x * 37 + y * 13 + u32::from(seed) * 53) % 256) as u8,
                    ((x * 19 + y * 41 + u32::from(seed) * 29) % 256) as u8,
                    ((x * 23 + y * 29 + u32::from(seed) * 71) % 256) as u8,
                ]),
            );
        }
    }
    DynamicImage::ImageRgb8(img)
}

fn image_request(image: DynamicImage) -> RequestBuilder {
    let messages =
        MultimodalMessages::new().add_image_message(TextMessageRole::User, "describe", vec![image]);
    RequestBuilder::from(messages)
        .set_sampler_max_len(MAX_LEN)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(1)
}

fn text_request() -> RequestBuilder {
    let messages = MultimodalMessages::new().add_message(TextMessageRole::User, "hello world");
    RequestBuilder::from(messages)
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

fn max_trace_diff(a: &[(u32, f32)], b: &[(u32, f32)]) -> f32 {
    a.iter()
        .zip(b)
        .map(|((_, la), (_, lb))| (la - lb).abs())
        .fold(0.0f32, f32::max)
}

fn assert_trace_matches(label: &str, expected: &[(u32, f32)], actual: &[(u32, f32)], tol: f32) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    for (i, ((et, el), (at, al))) in expected.iter().zip(actual).enumerate() {
        assert_eq!(et, at, "{label}: token mismatch at step {i}");
        assert!(
            (el - al).abs() < tol,
            "{label}: logprob diff {} >= tol {tol} at step {i} ({el} vs {al})",
            (el - al).abs()
        );
    }
}

#[tokio::test]
async fn kimi_k3_vl_tiny_hf_and_image_sensitivity() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_kimi_k3_vl(0x4B33_8101)?;
    let model = MultimodalModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;

    // 24x16 -> 6x4 patches (tests bilinear pos_emb interp from 4x4 grid!).
    let img_a = synthetic_image(24, 16, 1);
    let img_b = synthetic_image(24, 16, 9);
    let trace_a = trace(
        &model
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let trace_a_repeat = trace(&model.send_chat_request(image_request(img_a)).await?);
    let trace_b = trace(&model.send_chat_request(image_request(img_b)).await?);
    let trace_text = trace(&model.send_chat_request(text_request()).await?);

    assert_trace_matches("kimi_k3_vl cache repeat", &trace_a, &trace_a_repeat, 1e-4);
    assert_eq!(trace_text.len(), MAX_LEN);
    let img_delta = max_trace_diff(&trace_a, &trace_b);
    assert!(
        img_delta > 1e-3,
        "different images produced nearly identical logprobs ({img_delta})"
    );
    Ok(())
}

#[test]
fn kimi_k3_vl_pytorch_vision_parity_when_fixture_present() -> anyhow::Result<()> {
    let Ok(fixture) = std::env::var("KIMI_K3_PARITY_FIXTURE") else {
        eprintln!(
            "SKIP kimi_k3_vl_pytorch_vision_parity_when_fixture_present: KIMI_K3_PARITY_FIXTURE unset"
        );
        return Ok(());
    };
    let dir = Path::new(&fixture);
    let cfg_str = std::fs::read_to_string(dir.join("config.json"))?;
    let cfg = inference_models_deepseek::kimi_k3_vl::Config::from_json(&cfg_str)?;
    let refs = inference_tensor::safetensors::load(dir.join("ref.safetensors"), &Device::Cpu)?;
    let thw = refs["grid_thw"].to_vec1::<i64>()?;
    let (t, h, w) = (thw[0] as usize, thw[1] as usize, thw[2] as usize);
    let vb = ShardedSafeTensors::wrap(
        inference_tensor::safetensors::load(dir.join("model.safetensors"), &Device::Cpu)?,
        DType::F32,
        Device::Cpu,
    );
    let mv_cfg = cfg.moonvit_config();
    let vision = MoonVitModel::load(vb.pp("vision_tower"), &mv_cfg)?;
    let projector = MoonVitPatchMergerV2Projector::load(
        vb.pp("mm_projector"),
        mv_cfg.hidden_size,
        mv_cfg.merge_kernel_size,
        cfg.text_config.hidden_size,
        cfg.projector_ln_eps(),
    )?;
    let merged = vision.forward_clip(&refs["pixel_values"], (t, h, w))?;
    let d_merged = (&merged - &refs["merged"])?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    let projected = projector.forward(&merged)?;
    let d_proj = (&projected - &refs["projected"])?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    eprintln!("Kimi-K3 PyTorch vision parity: merged={d_merged:.3e}, projected={d_proj:.3e}");
    assert!(d_merged < 1e-5, "merged max_abs_diff {d_merged}");
    assert!(d_proj < 1e-5, "projected max_abs_diff {d_proj}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn kimi_k3_vl_tiny_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIP kimi_k3_vl_tiny_cuda_paged_matches_cpu: no CUDA device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_kimi_k3_vl(0x4B33_8102)?;
    let cpu = MultimodalModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda = MultimodalModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let img = synthetic_image(24, 16, 3);
    let c = trace(&cpu.send_chat_request(image_request(img.clone())).await?);
    let g = trace(&cuda.send_chat_request(image_request(img)).await?);
    assert_trace_matches("kimi_k3_vl cuda paged vs cpu", &c, &g, CUDA_LOGPROB_TOL);
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn kimi_k3_vl_tiny_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        eprintln!("SKIP kimi_k3_vl_tiny_vulkan_paged_matches_cpu: no Vulkan device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_kimi_k3_vl(0x4B33_8103)?;
    let cpu = MultimodalModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let vk = MultimodalModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let img = synthetic_image(24, 16, 5);
    let c = trace(&cpu.send_chat_request(image_request(img.clone())).await?);
    let v = trace(&vk.send_chat_request(image_request(img)).await?);
    assert_trace_matches("kimi_k3_vl vulkan paged vs cpu", &c, &v, VULKAN_LOGPROB_TOL);
    Ok(())
}
