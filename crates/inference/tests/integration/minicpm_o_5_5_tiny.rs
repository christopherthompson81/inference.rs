//! End-to-end tiny checkpoint tests for `openbmb/MiniCPM-o-5_5` (Qwen3.5 MoE text + MiniCPM-V 4.7 vision + Whisper audio).

use std::collections::HashMap;
use std::path::Path;

use image::{DynamicImage, Rgb, RgbImage};
use inference::{
    AudioInput, MessageMedia, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder,
    RequestBuilder, TextMessageRole,
};
use inference_tensor::{DType, Device, Tensor};
use serde_json::json;
use tempfile::TempDir;

const VOCAB_SIZE: usize = 64;
const HIDDEN: usize = 64;
const NUM_HEADS: usize = 2;
const NUM_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const NUM_EXPERTS: usize = 4;
const MOE_INTER: usize = 32;
const LIN_K_HEADS: usize = 2;
const LIN_V_HEADS: usize = 4;
const LIN_K_DIM: usize = 16;
const LIN_V_DIM: usize = 16;
const LIN_CONV_K: usize = 4;

const V_HIDDEN: usize = 32;
const V_INTER: usize = 64;
const V_PATCH: usize = 14;
const V_IMAGE: usize = 56; // 4x4 grid -> after 16x downsample (2x2 vit_merger + 2x2 resampler) = 1x1 = 1 token

const A_DMODEL: usize = 32;
const A_FFN: usize = 64;
const A_MELS: usize = 80;
const A_MAX_POS: usize = 128;
const A_POOL_STEP: usize = 5;

const SAMPLE_RATE: u32 = 16_000;

fn det_tensor(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let mut s = seed | 1;
    let vals: Vec<f32> = (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            (((v >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale
        })
        .collect();
    Tensor::from_vec(vals, shape, &Device::Cpu).unwrap()
}

fn ones(shape: &[usize]) -> Tensor {
    Tensor::ones(shape, DType::F32, &Device::Cpu).unwrap()
}

fn zeros(shape: &[usize]) -> Tensor {
    Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap()
}

fn add_linear(
    map: &mut HashMap<String, Tensor>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
    bias: bool,
    seed: u64,
) {
    map.insert(
        format!("{prefix}.weight"),
        det_tensor(&[out_f, in_f], seed, 0.04),
    );
    if bias {
        map.insert(format!("{prefix}.bias"), zeros(&[out_f]));
    }
}

fn add_ln(map: &mut HashMap<String, Tensor>, prefix: &str, dim: usize) {
    map.insert(format!("{prefix}.weight"), ones(&[dim]));
    map.insert(format!("{prefix}.bias"), zeros(&[dim]));
}

fn write_tiny_checkpoint() -> anyhow::Result<TempDir> {
    let dir = TempDir::new()?;
    let root = dir.path();

    let rope_parameters = json!({
        "mrope_interleaved": true,
        "mrope_section": [2, 1, 1],
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "rope_type": "default"
    });
    let slice_config = json!({
        "patch_size": V_PATCH,
        "max_slice_nums": 4,
        "scale_resolution": V_IMAGE
    });
    let vision_config = json!({
        "model_type": "minicpmv4_7_vision",
        "hidden_size": V_HIDDEN,
        "intermediate_size": V_INTER,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_channels": 3,
        "image_size": V_IMAGE,
        "patch_size": V_PATCH,
        "layer_norm_eps": 1e-6,
        "hidden_act": "gelu_pytorch_tanh"
    });
    let audio_config = json!({
        "model_type": "whisper",
        "d_model": A_DMODEL,
        "encoder_layers": 2,
        "encoder_attention_heads": 2,
        "encoder_ffn_dim": A_FFN,
        "num_mel_bins": A_MELS,
        "max_source_positions": A_MAX_POS
    });
    let mut config = json!({
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "mrope_mode": "canvas",
        "version": "5.5",
        "dtype": "float32",
        "attention_bias": false,
        "attn_output_gate": true,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": HIDDEN,
        "intermediate_size": MOE_INTER,
        "num_hidden_layers": 2,
        "num_attention_heads": NUM_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "num_experts": NUM_EXPERTS,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": MOE_INTER,
        "shared_expert_intermediate_size": MOE_INTER
    });
    let extra = json!({
        "layer_types": ["linear_attention", "full_attention"],
        "full_attention_interval": 2,
        "linear_conv_kernel_dim": LIN_CONV_K,
        "linear_key_head_dim": LIN_K_DIM,
        "linear_num_key_heads": LIN_K_HEADS,
        "linear_num_value_heads": LIN_V_HEADS,
        "linear_value_head_dim": LIN_V_DIM,
        "max_position_embeddings": 1024,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "rope_parameters": rope_parameters,
        "tie_word_embeddings": false,
        "vocab_size": VOCAB_SIZE,
        "insert_layer_id": 0,
        "downsample_mode": "16x",
        "slice_mode": true,
        "slice_config": slice_config,
        "vision_config": vision_config,
        "init_vision": true,
        "init_audio": true,
        "audio_pool_step": A_POOL_STEP,
        "audio_chunk_length": 1.0,
        "audio_config": audio_config
    });
    config
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    std::fs::write(
        root.join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;

    let preproc = json!({
        "patch_size": V_PATCH,
        "scale_resolution": V_IMAGE,
        "max_slice_nums": 4,
        "slice_mode": false,
        "use_image_id": false,
        "norm_mean": [0.5, 0.5, 0.5],
        "norm_std": [0.5, 0.5, 0.5]
    });
    std::fs::write(
        root.join("preprocessor_config.json"),
        serde_json::to_string_pretty(&preproc)?,
    )?;

    // Build a minimal word-level tokenizer containing all special tokens used by MiniCPM-o 5.5
    let mut vocab = serde_json::Map::new();
    let specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<unk>",
        "<image>",
        "</image>",
        "<slice>",
        "</slice>",
        "<image_id>",
        "</image_id>",
        "<|audio_start|>",
        "<|audio_end|>",
        "\n",
        "user",
        "assistant",
        "hello",
        "world",
        "describe",
        "this",
        "0",
        "1",
    ];
    for (i, tok) in specials.iter().enumerate() {
        vocab.insert((*tok).to_string(), json!(i));
    }
    for i in specials.len()..VOCAB_SIZE {
        vocab.insert(format!("tok_{i}"), json!(i));
    }
    let added: Vec<_> = specials[..12]
        .iter()
        .enumerate()
        .map(|(i, tok)| {
            json!({
                "id": i,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    let tokenizer = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    std::fs::write(
        root.join("tokenizer.json"),
        serde_json::to_string_pretty(&tokenizer)?,
    )?;

    let chat_template = concat!(
        "{%- for message in messages -%}",
        "<|im_start|>{{ message.role }}\n",
        "{%- if message.content is string -%}",
        "{{ message.content }}",
        "{%- else -%}",
        "{%- for item in message.content -%}",
        "{%- if 'image' in item or 'image_url' in item or item.type == 'image' -%}",
        "(<image>./</image>)",
        "{%- elif 'audio' in item or 'audio_url' in item or item.type == 'audio' or 'input_audio' in item -%}",
        "<audio>./</audio>",
        "{%- elif 'text' in item -%}",
        "{{ item.text }}",
        "{%- endif -%}",
        "{%- endfor -%}",
        "{%- endif -%}",
        "<|im_end|>\n",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
    );
    let tok_cfg = json!({
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "unk_token": "<unk>",
        "chat_template": chat_template
    });
    std::fs::write(
        root.join("tokenizer_config.json"),
        serde_json::to_string_pretty(&tok_cfg)?,
    )?;

    // Build safetensors matching openbmb/MiniCPM-o-5_5 exact tensor keys
    let mut tensors: HashMap<String, Tensor> = HashMap::new();

    // LLM under llm.*
    tensors.insert(
        "llm.model.embed_tokens.weight".to_string(),
        det_tensor(&[VOCAB_SIZE, HIDDEN], 1, 0.05),
    );
    tensors.insert(
        "llm.lm_head.weight".to_string(),
        det_tensor(&[VOCAB_SIZE, HIDDEN], 2, 0.05),
    );
    tensors.insert("llm.model.norm.weight".to_string(), zeros(&[HIDDEN]));

    // Layer 0: linear_attention (GDN) + MoE
    let l0 = "llm.model.layers.0";
    tensors.insert(format!("{l0}.input_layernorm.weight"), zeros(&[HIDDEN]));
    tensors.insert(
        format!("{l0}.post_attention_layernorm.weight"),
        zeros(&[HIDDEN]),
    );
    let k_dim = LIN_K_HEADS * LIN_K_DIM;
    let v_dim = LIN_V_HEADS * LIN_V_DIM;
    let qkv_dim = 2 * k_dim + v_dim;
    add_linear(
        &mut tensors,
        &format!("{l0}.linear_attn.in_proj_qkv"),
        qkv_dim,
        HIDDEN,
        false,
        10,
    );
    add_linear(
        &mut tensors,
        &format!("{l0}.linear_attn.in_proj_z"),
        v_dim,
        HIDDEN,
        false,
        11,
    );
    add_linear(
        &mut tensors,
        &format!("{l0}.linear_attn.in_proj_a"),
        LIN_V_HEADS,
        HIDDEN,
        false,
        12,
    );
    add_linear(
        &mut tensors,
        &format!("{l0}.linear_attn.in_proj_b"),
        LIN_V_HEADS,
        HIDDEN,
        false,
        13,
    );
    add_linear(
        &mut tensors,
        &format!("{l0}.linear_attn.out_proj"),
        HIDDEN,
        v_dim,
        false,
        14,
    );
    tensors.insert(
        format!("{l0}.linear_attn.conv1d.weight"),
        det_tensor(&[qkv_dim, 1, LIN_CONV_K], 15, 0.04),
    );
    tensors.insert(format!("{l0}.linear_attn.A_log"), zeros(&[LIN_V_HEADS]));
    tensors.insert(format!("{l0}.linear_attn.dt_bias"), zeros(&[LIN_V_HEADS]));
    tensors.insert(format!("{l0}.linear_attn.norm.weight"), ones(&[LIN_V_DIM]));

    // Layer 1: full_attention (with attn_output_gate) + MoE
    let l1 = "llm.model.layers.1";
    tensors.insert(format!("{l1}.input_layernorm.weight"), zeros(&[HIDDEN]));
    tensors.insert(
        format!("{l1}.post_attention_layernorm.weight"),
        zeros(&[HIDDEN]),
    );
    add_linear(
        &mut tensors,
        &format!("{l1}.self_attn.q_proj"),
        NUM_HEADS * HEAD_DIM * 2,
        HIDDEN,
        false,
        20,
    );
    add_linear(
        &mut tensors,
        &format!("{l1}.self_attn.k_proj"),
        NUM_KV_HEADS * HEAD_DIM,
        HIDDEN,
        false,
        21,
    );
    add_linear(
        &mut tensors,
        &format!("{l1}.self_attn.v_proj"),
        NUM_KV_HEADS * HEAD_DIM,
        HIDDEN,
        false,
        22,
    );
    add_linear(
        &mut tensors,
        &format!("{l1}.self_attn.o_proj"),
        HIDDEN,
        NUM_HEADS * HEAD_DIM,
        false,
        23,
    );
    tensors.insert(format!("{l1}.self_attn.q_norm.weight"), zeros(&[HEAD_DIM]));
    tensors.insert(format!("{l1}.self_attn.k_norm.weight"), zeros(&[HEAD_DIM]));

    // MoE weights for both layers
    for (li, prefix) in [l0, l1].iter().enumerate() {
        let base = 30 + (li as u64) * 10;
        add_linear(
            &mut tensors,
            &format!("{prefix}.mlp.gate"),
            NUM_EXPERTS,
            HIDDEN,
            false,
            base,
        );
        tensors.insert(
            format!("{prefix}.mlp.experts.gate_up_proj"),
            det_tensor(&[NUM_EXPERTS, 2 * MOE_INTER, HIDDEN], base + 1, 0.04),
        );
        tensors.insert(
            format!("{prefix}.mlp.experts.down_proj"),
            det_tensor(&[NUM_EXPERTS, HIDDEN, MOE_INTER], base + 2, 0.04),
        );
        add_linear(
            &mut tensors,
            &format!("{prefix}.mlp.shared_expert.gate_proj"),
            MOE_INTER,
            HIDDEN,
            false,
            base + 3,
        );
        add_linear(
            &mut tensors,
            &format!("{prefix}.mlp.shared_expert.up_proj"),
            MOE_INTER,
            HIDDEN,
            false,
            base + 4,
        );
        add_linear(
            &mut tensors,
            &format!("{prefix}.mlp.shared_expert.down_proj"),
            HIDDEN,
            MOE_INTER,
            false,
            base + 5,
        );
        add_linear(
            &mut tensors,
            &format!("{prefix}.mlp.shared_expert_gate"),
            1,
            HIDDEN,
            false,
            base + 6,
        );
    }

    // Vision tower under vpm.* + resampler.mlp.0.*
    let v_grid = V_IMAGE / V_PATCH;
    tensors.insert(
        "vpm.embeddings.patch_embedding.weight".to_string(),
        det_tensor(&[V_HIDDEN, 3, V_PATCH, V_PATCH], 100, 0.04),
    );
    tensors.insert(
        "vpm.embeddings.patch_embedding.bias".to_string(),
        zeros(&[V_HIDDEN]),
    );
    tensors.insert(
        "vpm.embeddings.position_embedding.weight".to_string(),
        det_tensor(&[v_grid * v_grid, V_HIDDEN], 101, 0.02),
    );
    for li in 0..2 {
        let lp = format!("vpm.encoder.layers.{li}");
        let b = 110 + (li as u64) * 10;
        add_ln(&mut tensors, &format!("{lp}.layer_norm1"), V_HIDDEN);
        add_ln(&mut tensors, &format!("{lp}.layer_norm2"), V_HIDDEN);
        add_linear(
            &mut tensors,
            &format!("{lp}.self_attn.q_proj"),
            V_HIDDEN,
            V_HIDDEN,
            true,
            b,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.self_attn.k_proj"),
            V_HIDDEN,
            V_HIDDEN,
            true,
            b + 1,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.self_attn.v_proj"),
            V_HIDDEN,
            V_HIDDEN,
            true,
            b + 2,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.self_attn.out_proj"),
            V_HIDDEN,
            V_HIDDEN,
            true,
            b + 3,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.mlp.fc1"),
            V_INTER,
            V_HIDDEN,
            true,
            b + 4,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.mlp.fc2"),
            V_HIDDEN,
            V_INTER,
            true,
            b + 5,
        );
    }
    add_ln(&mut tensors, "vpm.post_layernorm", V_HIDDEN);
    // vpm.vit_merger (2x2 window merger)
    let v_merged = 4 * V_HIDDEN;
    let v_win_inter = 4 * V_INTER;
    add_ln(&mut tensors, "vpm.vit_merger.layer_norm1", V_HIDDEN);
    add_linear(
        &mut tensors,
        "vpm.vit_merger.self_attn.q_proj",
        V_HIDDEN,
        V_HIDDEN,
        true,
        150,
    );
    add_linear(
        &mut tensors,
        "vpm.vit_merger.self_attn.k_proj",
        V_HIDDEN,
        V_HIDDEN,
        true,
        151,
    );
    add_linear(
        &mut tensors,
        "vpm.vit_merger.self_attn.v_proj",
        V_HIDDEN,
        V_HIDDEN,
        true,
        152,
    );
    add_linear(
        &mut tensors,
        "vpm.vit_merger.self_attn.out_proj",
        V_HIDDEN,
        V_HIDDEN,
        true,
        153,
    );
    add_ln(&mut tensors, "vpm.vit_merger.pre_norm", v_merged);
    add_linear(
        &mut tensors,
        "vpm.vit_merger.linear_1",
        v_win_inter,
        v_merged,
        true,
        154,
    );
    add_linear(
        &mut tensors,
        "vpm.vit_merger.linear_2",
        V_HIDDEN,
        v_win_inter,
        true,
        155,
    );
    // resampler.mlp.0
    add_ln(&mut tensors, "resampler.mlp.0.pre_norm", v_merged);
    add_linear(
        &mut tensors,
        "resampler.mlp.0.linear_1",
        v_merged,
        v_merged,
        true,
        160,
    );
    add_linear(
        &mut tensors,
        "resampler.mlp.0.linear_2",
        HIDDEN,
        v_merged,
        true,
        161,
    );

    // Whisper audio encoder under apm.* + audio_projection_layer.*
    tensors.insert(
        "apm.conv1.weight".to_string(),
        det_tensor(&[A_DMODEL, A_MELS, 3], 200, 0.04),
    );
    tensors.insert("apm.conv1.bias".to_string(), zeros(&[A_DMODEL]));
    tensors.insert(
        "apm.conv2.weight".to_string(),
        det_tensor(&[A_DMODEL, A_DMODEL, 3], 201, 0.04),
    );
    tensors.insert("apm.conv2.bias".to_string(), zeros(&[A_DMODEL]));
    tensors.insert(
        "apm.embed_positions.weight".to_string(),
        det_tensor(&[A_MAX_POS, A_DMODEL], 202, 0.02),
    );
    for li in 0..2 {
        let lp = format!("apm.layers.{li}");
        let b = 210 + (li as u64) * 10;
        add_ln(
            &mut tensors,
            &format!("{lp}.self_attn_layer_norm"),
            A_DMODEL,
        );
        add_ln(&mut tensors, &format!("{lp}.final_layer_norm"), A_DMODEL);
        add_linear(
            &mut tensors,
            &format!("{lp}.self_attn.q_proj"),
            A_DMODEL,
            A_DMODEL,
            true,
            b,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.self_attn.k_proj"),
            A_DMODEL,
            A_DMODEL,
            false,
            b + 1,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.self_attn.v_proj"),
            A_DMODEL,
            A_DMODEL,
            true,
            b + 2,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.self_attn.out_proj"),
            A_DMODEL,
            A_DMODEL,
            true,
            b + 3,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.fc1"),
            A_FFN,
            A_DMODEL,
            true,
            b + 4,
        );
        add_linear(
            &mut tensors,
            &format!("{lp}.fc2"),
            A_DMODEL,
            A_FFN,
            true,
            b + 5,
        );
    }
    add_ln(&mut tensors, "apm.layer_norm", A_DMODEL);
    add_linear(
        &mut tensors,
        "audio_projection_layer.linear1",
        HIDDEN,
        A_DMODEL,
        true,
        240,
    );
    add_linear(
        &mut tensors,
        "audio_projection_layer.linear2",
        HIDDEN,
        HIDDEN,
        true,
        241,
    );

    inference_tensor::safetensors::save(&tensors, root.join("model.safetensors"))?;
    Ok(dir)
}

fn solid_image(rgb: [u8; 3]) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_pixel(
        V_IMAGE as u32,
        V_IMAGE as u32,
        Rgb(rgb),
    ))
}

fn sine_clip(freq_hz: f32) -> AudioInput {
    let samples = (0..SAMPLE_RATE as usize / 2)
        .map(|i| 0.3 * (std::f32::consts::TAU * freq_hz * i as f32 / SAMPLE_RATE as f32).sin())
        .collect();
    AudioInput {
        samples,
        sample_rate: SAMPLE_RATE,
        channels: 1,
    }
}

async fn build_model(dir: &Path, force_cpu: bool) -> anyhow::Result<Model> {
    let mut b = MultimodalModelBuilder::new(dir.display().to_string()).with_dtype(ModelDType::F32);
    if force_cpu {
        b = b.with_force_cpu();
    }
    Ok(b.build().await?)
}

#[tokio::test]
async fn minicpm_o_5_5_text_image_audio_omni_cpu() -> anyhow::Result<()> {
    let ckpt = write_tiny_checkpoint()?;
    let model = build_model(ckpt.path(), true).await?;

    // 1. Text-only
    let text_req = RequestBuilder::from(
        MultimodalMessages::new().add_message(TextMessageRole::User, "hello world"),
    )
    .set_sampler_max_len(4)
    .set_sampler_topk(1);
    let text_resp = model.send_chat_request(text_req).await?;
    assert!(text_resp.usage.completion_tokens > 0);

    // 2. Image + text
    let img_req = RequestBuilder::from(MultimodalMessages::new().add_multimodal_message(
        TextMessageRole::User,
        "describe this",
        MessageMedia {
            images: vec![solid_image([220, 40, 40])],
            ..MessageMedia::default()
        },
    ))
    .set_sampler_max_len(4)
    .set_sampler_topk(1);
    let img_resp = model.send_chat_request(img_req).await?;
    assert!(img_resp.usage.completion_tokens > 0);
    assert!(img_resp.usage.prompt_tokens > text_resp.usage.prompt_tokens);

    // 3. Audio + text
    let aud_req = RequestBuilder::from(MultimodalMessages::new().add_multimodal_message(
        TextMessageRole::User,
        "describe this",
        MessageMedia {
            audios: vec![sine_clip(440.0)],
            ..MessageMedia::default()
        },
    ))
    .set_sampler_max_len(4)
    .set_sampler_topk(1);
    let aud_resp = model.send_chat_request(aud_req).await?;
    assert!(aud_resp.usage.completion_tokens > 0);
    assert!(aud_resp.usage.prompt_tokens > text_resp.usage.prompt_tokens);

    // 4. Combined Image + Audio + Text omni prompt
    let omni_req = RequestBuilder::from(MultimodalMessages::new().add_multimodal_message(
        TextMessageRole::User,
        "describe this",
        MessageMedia {
            images: vec![solid_image([40, 200, 80])],
            audios: vec![sine_clip(880.0)],
            ..MessageMedia::default()
        },
    ))
    .set_sampler_max_len(4)
    .set_sampler_topk(1);
    let omni_resp = model.send_chat_request(omni_req).await?;
    assert!(omni_resp.usage.completion_tokens > 0);
    assert!(omni_resp.usage.prompt_tokens > img_resp.usage.prompt_tokens);
    assert!(omni_resp.usage.prompt_tokens > aud_resp.usage.prompt_tokens);
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn minicpm_o_5_5_omni_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let ckpt = write_tiny_checkpoint()?;
    let model = build_model(ckpt.path(), false).await?;
    let omni_req = RequestBuilder::from(MultimodalMessages::new().add_multimodal_message(
        TextMessageRole::User,
        "describe this",
        MessageMedia {
            images: vec![solid_image([120, 180, 240])],
            audios: vec![sine_clip(660.0)],
            ..MessageMedia::default()
        },
    ))
    .set_sampler_max_len(4)
    .set_sampler_topk(1);
    let resp = model.send_chat_request(omni_req).await?;
    assert!(resp.usage.completion_tokens > 0);
    Ok(())
}
