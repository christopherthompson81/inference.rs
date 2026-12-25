//! Shared helpers for tiny random-weight integration tests.
#![allow(dead_code)]

use anyhow::Context;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use inference::{
    ChatRequest, GgufModelBuilder, Model, ModelDType, MultimodalMessages,
    PagedAttentionMetaBuilder, PromptInput, PromptLogitsRequest, RequestBuilder, TextMessageRole,
    TextMessages, TextModelBuilder, VideoInput,
};
use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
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
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

#[path = "../support/traces.rs"]
mod traces;

const TEXT_GGUF_NAME: &str = "text.gguf";
const MMPROJ_GGUF_NAME: &str = "mmproj.gguf";
const NORM_EPS: f32 = 1e-5;
const FP8_BLOCK: usize = 128;
const F8E4M3_MAX: f32 = 448.0;
pub(crate) const UPDATE_TRANSFORMERS_GOLDENS_ENV: &str = "INFERENCE_UPDATE_TRANSFORMERS_GOLDENS";
const TRANSFORMERS_GOLDENS_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/transformers_goldens"
);
pub(crate) const LLAMA_CPP_GOLDENS_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/llama_cpp_goldens"
);
const LLAMA_QUANTIZE_ENV: &str = "INFERENCE_UPDATE_LLAMA_QUANTIZE_GOLDENS";
const TRANSFORMERS_REF_SCRIPT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../scripts/transformers_tiny_reference.py"
);

/// The control tokens of `ids`.
pub(crate) fn control_tokens(tokenizer: &Path, ids: &[u32]) -> anyhow::Result<Vec<u32>> {
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer).map_err(anyhow::Error::msg)?;
    let control = inference_nn::prompt_text::control_spellings(&tokenizer);
    let control = control
        .iter()
        .filter_map(|token| tokenizer.token_to_id(token))
        .collect::<Vec<_>>();
    Ok(ids
        .iter()
        .copied()
        .filter(|id| control.contains(id))
        .collect())
}

pub(crate) fn float_plan() -> RequantizePlan {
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

pub(crate) fn convert_hf_to_gguf(
    hf_dir: &Path,
    out_path: &Path,
    tokenizer_pre: &str,
) -> anyhow::Result<()> {
    let source = HfGgufSource::open(
        hf_dir,
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some(tokenizer_pre.to_string()),
        },
    )?;
    requantize_source(&source, out_path, &float_plan(), |_, _, _| {})?;
    Ok(())
}

pub(crate) fn convert_hf_to_gguf_tempdir(
    hf_dir: &Path,
    filename: &str,
    tokenizer_pre: &str,
) -> anyhow::Result<tempfile::TempDir> {
    let out = tempfile::tempdir()?;
    convert_hf_to_gguf(hf_dir, &out.path().join(filename), tokenizer_pre)?;
    Ok(out)
}

pub(crate) fn push_f32_qtensor(
    list: &mut Vec<(String, QTensor)>,
    name: String,
    tensor: &Tensor,
) -> anyhow::Result<()> {
    list.push((
        name,
        QTensor::quantize(&tensor.contiguous()?, GgmlDType::F32)?,
    ));
    Ok(())
}

pub(crate) fn write_mmproj_gguf(
    path: &Path,
    meta: &[(&str, GgufValue)],
    tensors: &[(String, QTensor)],
) -> anyhow::Result<()> {
    let mut file = std::fs::File::create(path)?;
    let meta_refs: Vec<(&str, &GgufValue)> = meta.iter().map(|(k, v)| (*k, v)).collect();
    let refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    gguf_file::write(&mut file, &meta_refs, &refs)?;
    Ok(())
}

pub(crate) struct GlmMmprojExportSpec<'a> {
    pub(crate) projector_type: &'a str,
    pub(crate) v_hidden: usize,
    pub(crate) v_ffn: usize,
    pub(crate) v_depth: usize,
    pub(crate) v_heads: usize,
    pub(crate) v_patch: usize,
    pub(crate) v_merge: usize,
    pub(crate) swiglu_clamp: Option<f32>,
    pub(crate) include_post_conv_and_pos_emb: bool,
}

pub(crate) fn export_glm_vl_gguf(
    hf_dir: &Path,
    tensors: &HashMap<String, Tensor>,
    spec: &GlmMmprojExportSpec<'_>,
) -> anyhow::Result<(tempfile::TempDir, String, String)> {
    let gguf_dir = tempfile::tempdir()?;
    let text_file = TEXT_GGUF_NAME.to_string();
    let mmproj_file = MMPROJ_GGUF_NAME.to_string();
    convert_hf_to_gguf(hf_dir, &gguf_dir.path().join(&text_file), "default")?;

    let mut meta: Vec<(&str, GgufValue)> = vec![
        ("general.architecture", GgufValue::String("clip".into())),
        ("clip.has_vision_encoder", GgufValue::Bool(true)),
        (
            "clip.projector_type",
            GgufValue::String(spec.projector_type.into()),
        ),
        (
            "clip.vision.embedding_length",
            GgufValue::U32(spec.v_hidden as u32),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufValue::U32(spec.v_ffn as u32),
        ),
        (
            "clip.vision.block_count",
            GgufValue::U32(spec.v_depth as u32),
        ),
        (
            "clip.vision.attention.head_count",
            GgufValue::U32(spec.v_heads as u32),
        ),
        (
            "clip.vision.patch_size",
            GgufValue::U32(spec.v_patch as u32),
        ),
        (
            "clip.vision.spatial_merge_size",
            GgufValue::U32(spec.v_merge as u32),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon",
            GgufValue::F32(NORM_EPS),
        ),
    ];
    if let Some(clamp) = spec.swiglu_clamp {
        meta.push(("clip.vision.swiglu_clamp", GgufValue::F32(clamp)));
    }

    let mut q_tensors = Vec::new();
    let patch_w = &tensors["model.visual.patch_embed.proj.weight"];
    push_f32_qtensor(
        &mut q_tensors,
        "v.patch_embd.weight".into(),
        &patch_w.narrow(2, 0, 1)?.squeeze(2)?,
    )?;
    push_f32_qtensor(
        &mut q_tensors,
        "v.patch_embd.weight.1".into(),
        &patch_w.narrow(2, 1, 1)?.squeeze(2)?,
    )?;
    push_f32_qtensor(
        &mut q_tensors,
        "v.patch_embd.bias".into(),
        &tensors["model.visual.patch_embed.proj.bias"],
    )?;
    if spec.include_post_conv_and_pos_emb {
        push_f32_qtensor(
            &mut q_tensors,
            "v.norm_embd.weight".into(),
            &tensors["model.visual.post_conv_layernorm.weight"],
        )?;
        push_f32_qtensor(
            &mut q_tensors,
            "v.position_embd.weight".into(),
            &tensors["model.visual.embeddings.position_embedding.weight"],
        )?;
    }
    for i in 0..spec.v_depth {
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
            if let Some(t) = tensors.get(&format!("{s}.{src}")) {
                push_f32_qtensor(&mut q_tensors, format!("{g}.{dst}"), t)?;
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
        push_f32_qtensor(&mut q_tensors, dst.into(), &tensors[src])?;
    }

    write_mmproj_gguf(&gguf_dir.path().join(&mmproj_file), &meta, &q_tensors)?;
    Ok((gguf_dir, text_file, mmproj_file))
}

pub(crate) struct MoonVitMmprojExportSpec<'a> {
    pub(crate) projector_type: &'a str,
    pub(crate) v_hidden: usize,
    pub(crate) v_inter: usize,
    pub(crate) v_layers: usize,
    pub(crate) v_heads: usize,
    pub(crate) v_patch: usize,
    pub(crate) v_merge: usize,
    pub(crate) t_hidden: usize,
    pub(crate) pos_emb_dims: Option<(usize, usize, usize)>,
    pub(crate) flatten_pos_emb_side: Option<usize>,
    pub(crate) fused_qkv_permuted: bool,
    pub(crate) proj_root: &'a str,
    pub(crate) proj_l1: &'a str,
    pub(crate) proj_l2: &'a str,
}

pub(crate) fn write_moonvit_mmproj_gguf(
    path: &Path,
    tensors: &HashMap<String, Tensor>,
    spec: &MoonVitMmprojExportSpec<'_>,
) -> anyhow::Result<()> {
    let mut meta: Vec<(&str, GgufValue)> = vec![
        ("general.architecture", GgufValue::String("clip".into())),
        ("clip.has_vision_encoder", GgufValue::Bool(true)),
        (
            "clip.projector_type",
            GgufValue::String(spec.projector_type.into()),
        ),
        (
            "clip.vision.embedding_length",
            GgufValue::U32(spec.v_hidden as u32),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufValue::U32(spec.v_inter as u32),
        ),
        (
            "clip.vision.block_count",
            GgufValue::U32(spec.v_layers as u32),
        ),
        (
            "clip.vision.attention.head_count",
            GgufValue::U32(spec.v_heads as u32),
        ),
        (
            "clip.vision.patch_size",
            GgufValue::U32(spec.v_patch as u32),
        ),
        (
            "clip.vision.projector.scale_factor",
            GgufValue::U32(spec.v_merge as u32),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon",
            GgufValue::F32(NORM_EPS),
        ),
        (
            "clip.vision.projection_dim",
            GgufValue::U32(spec.t_hidden as u32),
        ),
    ];
    if let Some((h, w, t)) = spec.pos_emb_dims {
        meta.push(("vision.pos_emb_height", GgufValue::U32(h as u32)));
        meta.push(("vision.pos_emb_width", GgufValue::U32(w as u32)));
        meta.push(("vision.pos_emb_time", GgufValue::U32(t as u32)));
    }

    let mut q_tensors = Vec::new();
    push_f32_qtensor(
        &mut q_tensors,
        "v.patch_embd.weight".into(),
        &tensors["vision_tower.patch_embed.proj.weight"],
    )?;
    push_f32_qtensor(
        &mut q_tensors,
        "v.patch_embd.bias".into(),
        &tensors["vision_tower.patch_embed.proj.bias"],
    )?;
    let pos_emb = &tensors["vision_tower.patch_embed.pos_emb.weight"];
    if let Some(side) = spec.flatten_pos_emb_side {
        // Kimi-VL mmproj flattens pos_emb to (H*W, C).
        push_f32_qtensor(
            &mut q_tensors,
            "v.position_embd.weight".into(),
            &pos_emb.reshape((side * side, spec.v_hidden))?,
        )?;
    } else {
        push_f32_qtensor(&mut q_tensors, "v.position_embd.weight".into(), pos_emb)?;
    }
    push_f32_qtensor(
        &mut q_tensors,
        "v.post_ln.weight".into(),
        &tensors["vision_tower.encoder.final_layernorm.weight"],
    )?;
    push_f32_qtensor(
        &mut q_tensors,
        "v.post_ln.bias".into(),
        &tensors["vision_tower.encoder.final_layernorm.bias"],
    )?;

    let head_dim = spec.v_hidden / spec.v_heads;
    let permute_qk_weight = |w: &Tensor| -> anyhow::Result<Tensor> {
        Ok(
            w.reshape((spec.v_heads, head_dim / 4, 2, 2, spec.v_hidden))?
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?
                .reshape((spec.v_hidden, spec.v_hidden))?,
        )
    };
    let permute_qk_bias = |b: &Tensor| -> anyhow::Result<Tensor> {
        Ok(b.reshape((spec.v_heads, head_dim / 4, 2, 2))?
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((spec.v_hidden,))?)
    };

    for i in 0..spec.v_layers {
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
            push_f32_qtensor(
                &mut q_tensors,
                format!("{g}.{dst}"),
                &tensors[&format!("{p}.{src}")],
            )?;
        }
        let wqkv = &tensors[&format!("{p}.wqkv.weight")];
        let bqkv = &tensors[&format!("{p}.wqkv.bias")];
        let wq = wqkv.narrow(0, 0, spec.v_hidden)?;
        let wk = wqkv.narrow(0, spec.v_hidden, spec.v_hidden)?;
        let wv = wqkv.narrow(0, 2 * spec.v_hidden, spec.v_hidden)?;
        let bq = bqkv.narrow(0, 0, spec.v_hidden)?;
        let bk = bqkv.narrow(0, spec.v_hidden, spec.v_hidden)?;
        let bv = bqkv.narrow(0, 2 * spec.v_hidden, spec.v_hidden)?;
        if spec.fused_qkv_permuted {
            let perm_w = Tensor::cat(
                &[&permute_qk_weight(&wq)?, &permute_qk_weight(&wk)?, &wv],
                0,
            )?;
            let perm_b = Tensor::cat(&[&permute_qk_bias(&bq)?, &permute_qk_bias(&bk)?, &bv], 0)?;
            push_f32_qtensor(&mut q_tensors, format!("{g}.attn_qkv.weight"), &perm_w)?;
            push_f32_qtensor(&mut q_tensors, format!("{g}.attn_qkv.bias"), &perm_b)?;
        } else {
            push_f32_qtensor(&mut q_tensors, format!("{g}.attn_q.weight"), &wq)?;
            push_f32_qtensor(&mut q_tensors, format!("{g}.attn_k.weight"), &wk)?;
            push_f32_qtensor(&mut q_tensors, format!("{g}.attn_v.weight"), &wv)?;
            push_f32_qtensor(&mut q_tensors, format!("{g}.attn_q.bias"), &bq)?;
            push_f32_qtensor(&mut q_tensors, format!("{g}.attn_k.bias"), &bk)?;
            push_f32_qtensor(&mut q_tensors, format!("{g}.attn_v.bias"), &bv)?;
        }
    }

    for (dst, src) in [
        (
            "mm.input_norm.weight",
            format!("{}.pre_norm.weight", spec.proj_root),
        ),
        (
            "mm.input_norm.bias",
            format!("{}.pre_norm.bias", spec.proj_root),
        ),
        ("mm.1.weight", format!("{}.weight", spec.proj_l1)),
        ("mm.1.bias", format!("{}.bias", spec.proj_l1)),
        ("mm.2.weight", format!("{}.weight", spec.proj_l2)),
        ("mm.2.bias", format!("{}.bias", spec.proj_l2)),
    ] {
        push_f32_qtensor(&mut q_tensors, dst.into(), &tensors[&src])?;
    }

    write_mmproj_gguf(path, &meta, &q_tensors)
}

pub(crate) fn rand_tensor(
    rng: &mut StdRng,
    shape: &[usize],
    std_dev: f32,
) -> anyhow::Result<Tensor> {
    let normal = Normal::new(0f32, std_dev)?;
    let count: usize = shape.iter().product();
    let data: Vec<f32> = (0..count).map(|_| normal.sample(rng)).collect();
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?)
}

pub(crate) fn near_one(rng: &mut StdRng, shape: &[usize], std_dev: f32) -> anyhow::Result<Tensor> {
    Ok((rand_tensor(rng, shape, std_dev)? + 1.0)?)
}

pub(crate) fn write_extended_tokenizer(
    dir: &Path,
    base_tokenizer: &str,
    first_special_id: usize,
    special_tokens: &[&str],
) -> anyhow::Result<()> {
    let mut tok: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(base_tokenizer)?)?;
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
        for (offset, content) in special_tokens.iter().enumerate() {
            added.push(serde_json::json!({
                "id": first_special_id + offset,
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
        for (offset, content) in special_tokens.iter().enumerate() {
            vocab.insert(
                (*content).to_string(),
                serde_json::json!(first_special_id + offset),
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
    Ok(())
}

pub(crate) fn synthetic_image(width: u32, height: u32, offset: u32) -> image::DynamicImage {
    image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(width, height, |x, y| {
        image::Rgb([
            ((x * 13 + y * 7 + offset * 29) % 251) as u8,
            ((x * 5 + y * 19 + offset * 43) % 241) as u8,
            ((x * 11 + y * 3 + offset * 61) % 239) as u8,
        ])
    }))
}

pub(crate) fn patchify_rgb_frames(
    frames: &[&image::DynamicImage],
    mean: [f64; 3],
    std: [f64; 3],
    temporal: usize,
    patch: usize,
    merge: usize,
) -> anyhow::Result<(Tensor, (usize, usize, usize))> {
    let h = frames[0].height() as usize;
    let w = frames[0].width() as usize;
    let hw = h * w;
    let gh = h / patch;
    let gw = w / patch;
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
                    chw[c * hw + idx] = ((v - mean[c]) / std[c]) as f32;
                }
            }
        }
        frames_chw.push(chw);
    }
    let pad = (temporal - (frames_chw.len() % temporal)) % temporal;
    if let Some(last) = frames_chw.last().cloned() {
        for _ in 0..pad {
            frames_chw.push(last.clone());
        }
    }
    let grid_t = frames_chw.len() / temporal;
    let patch_dim = 3 * temporal * patch * patch;
    let mut out = Vec::with_capacity(grid_t * gh * gw * patch_dim);
    for chunk in frames_chw.chunks(temporal) {
        for hb in 0..(gh / merge) {
            for wb in 0..(gw / merge) {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let pr = hb * merge + mh;
                        let pc = wb * merge + mw;
                        for c in 0..3 {
                            for frame in chunk {
                                for py in 0..patch {
                                    let y = pr * patch + py;
                                    let row = c * hw + y * w + pc * patch;
                                    out.extend_from_slice(&frame[row..row + patch]);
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

#[derive(Clone, Copy)]
pub(crate) struct MlaDims {
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) q_lora: usize,
    pub(crate) kv_lora: usize,
    pub(crate) qk_nope: usize,
    pub(crate) qk_rope: usize,
    pub(crate) v_head: usize,
    pub(crate) weight_std: f32,
    pub(crate) norm_std: f32,
}

pub(crate) fn insert_mla_weights(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    prefix: &str,
    dims: MlaDims,
) -> anyhow::Result<()> {
    weights.insert(
        format!("{prefix}.self_attn.q_a_proj.weight"),
        rand_tensor(rng, &[dims.q_lora, dims.hidden], dims.weight_std)?,
    );
    weights.insert(
        format!("{prefix}.self_attn.q_a_layernorm.weight"),
        near_one(rng, &[dims.q_lora], dims.norm_std)?,
    );
    weights.insert(
        format!("{prefix}.self_attn.q_b_proj.weight"),
        rand_tensor(
            rng,
            &[dims.heads * (dims.qk_nope + dims.qk_rope), dims.q_lora],
            dims.weight_std,
        )?,
    );
    weights.insert(
        format!("{prefix}.self_attn.kv_a_proj_with_mqa.weight"),
        rand_tensor(
            rng,
            &[dims.kv_lora + dims.qk_rope, dims.hidden],
            dims.weight_std,
        )?,
    );
    weights.insert(
        format!("{prefix}.self_attn.kv_a_layernorm.weight"),
        near_one(rng, &[dims.kv_lora], dims.norm_std)?,
    );
    weights.insert(
        format!("{prefix}.self_attn.kv_b_proj.weight"),
        rand_tensor(
            rng,
            &[dims.heads * (dims.qk_nope + dims.v_head), dims.kv_lora],
            dims.weight_std,
        )?,
    );
    weights.insert(
        format!("{prefix}.self_attn.o_proj.weight"),
        rand_tensor(
            rng,
            &[dims.hidden, dims.heads * dims.v_head],
            dims.weight_std,
        )?,
    );
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct DsaIndexerDims {
    pub(crate) hidden: usize,
    pub(crate) q_lora: usize,
    pub(crate) index_heads: usize,
    pub(crate) index_head_dim: usize,
    pub(crate) weight_std: f32,
    pub(crate) norm_std: f32,
    pub(crate) bias_std: f32,
    pub(crate) kpool: Option<usize>,
}

pub(crate) fn insert_dsa_indexer_weights(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    prefix: &str,
    dims: DsaIndexerDims,
) -> anyhow::Result<()> {
    let idx = format!("{prefix}.self_attn.indexer");
    weights.insert(
        format!("{idx}.wq_b.weight"),
        rand_tensor(
            rng,
            &[dims.index_heads * dims.index_head_dim, dims.q_lora],
            dims.weight_std,
        )?,
    );
    weights.insert(
        format!("{idx}.wk.weight"),
        rand_tensor(rng, &[dims.index_head_dim, dims.hidden], dims.weight_std)?,
    );
    weights.insert(
        format!("{idx}.k_norm.weight"),
        near_one(rng, &[dims.index_head_dim], dims.norm_std)?,
    );
    weights.insert(
        format!("{idx}.k_norm.bias"),
        rand_tensor(rng, &[dims.index_head_dim], dims.bias_std)?,
    );
    weights.insert(
        format!("{idx}.weights_proj.weight"),
        rand_tensor(rng, &[dims.index_heads, dims.hidden], dims.weight_std)?,
    );
    if let Some(kpool) = dims.kpool {
        weights.insert(
            format!("{idx}.index_kpool_compress_gate"),
            rand_tensor(rng, &[dims.index_head_dim, dims.hidden], dims.weight_std)?,
        );
        weights.insert(
            format!("{idx}.index_kpool_compress_ape"),
            rand_tensor(rng, &[kpool, dims.index_head_dim], 0.2)?,
        );
    }
    Ok(())
}

/// The two tokens [`check_mtp_indexer`]'s models choose between, so that a draft is taken about every other time.
const INDEXER_ANSWERS: [usize; 2] = [5, 6];
const INDEXER_STEPS: usize = 40;
const INDEXER_DRAFTS: usize = 2;
/// What scales the MTP layer's attention, whose share in a draft is small with random weights.
const INDEXER_ATTENTION: f64 = 20.0;
const COUNT_POLL: std::time::Duration = std::time::Duration::from_millis(20);
const COUNT_POLLS: usize = 25;

/// The MTP layer at `mtp` reads the keys its own indexer selects: turning the selection round changes which drafts are
/// taken and no answer, a GGUF drafts as its checkpoint, and a checkpoint without that indexer still drafts.
pub(crate) async fn check_mtp_indexer(
    dir: &Path,
    mtp: &str,
    device: Option<&str>,
    prompt: &[u32],
) -> anyhow::Result<()> {
    let weights = inference_tensor::safetensors::load(dir.join("model.safetensors"), &Device::Cpu)?;
    let head = weights["lm_head.weight"].clone();
    let (vocab, hidden) = head.dims2()?;
    let row = head.get(0)?.to_vec1::<f32>()?;
    let mut two = vec![0f32; vocab * hidden];
    for (token, sign) in std::iter::zip(INDEXER_ANSWERS, [1.0, -1.0]) {
        for (to, from) in two[token * hidden..].iter_mut().zip(&row) {
            *to = sign * from;
        }
    }
    let indexer = format!("{mtp}.self_attn.indexer.");
    let scorer = format!("{indexer}weights_proj.weight");
    let mut counts = Vec::new();
    let mut answers = Vec::new();
    for variant in ["plain", "own", "turned", "gguf", "without"] {
        let mut weights = weights.clone();
        weights.insert(
            "lm_head.weight".to_string(),
            Tensor::from_vec(two.clone(), (vocab, hidden), &Device::Cpu)?,
        );
        let output = weights[&format!("{mtp}.self_attn.o_proj.weight")].clone();
        weights.insert(
            format!("{mtp}.self_attn.o_proj.weight"),
            (output * INDEXER_ATTENTION)?,
        );
        match variant {
            "turned" => {
                let turned = weights[&scorer].neg()?;
                weights.insert(scorer.clone(), turned);
            }
            "without" => weights.retain(|name, _| !name.starts_with(&indexer)),
            _ => {}
        }
        let copy = tempfile::tempdir()?;
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            std::fs::copy(entry.path(), copy.path().join(entry.file_name()))?;
        }
        inference_tensor::safetensors::save(&weights, copy.path().join("model.safetensors"))?;
        let place = copy.path().to_string_lossy().into_owned();
        macro_rules! built {
            ($builder:expr) => {{
                let builder = $builder
                    .with_dtype(ModelDType::F32)
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
                let builder = match device {
                    Some(device) => builder.with_device(device),
                    None => builder.with_force_cpu(),
                };
                match variant {
                    "plain" => builder.build().await?,
                    _ => {
                        let builder = builder.with_builtin_mtp(Some(INDEXER_DRAFTS));
                        builder.build().await?
                    }
                }
            }};
        }
        let model = if variant == "gguf" {
            let gguf = convert_hf_to_gguf_tempdir(copy.path(), "indexer.gguf", "default")?;
            let files = vec!["indexer.gguf"];
            built!(
                GgufModelBuilder::new(gguf.path().to_string_lossy(), files)
                    .with_tok_model_id(place)
            )
        } else {
            built!(TextModelBuilder::new(place))
        };
        let answer = greedy_decode(&model, prompt, INDEXER_STEPS).await?;
        answers.push(answer.iter().map(|(token, _)| *token).collect::<Vec<_>>());
        if variant == "plain" {
            continue;
        }
        // the last step is counted after the answer leaves
        let mut count = (0, 0);
        for _ in 0..COUNT_POLLS {
            tokio::time::sleep(COUNT_POLL).await;
            let stats = model.speculative_stats()?.data;
            count = (
                stats.iter().map(|stats| stats.draft_tokens_proposed).sum(),
                stats.iter().map(|stats| stats.draft_tokens_accepted).sum(),
            );
        }
        eprintln!("{variant}: {} of {} drafts taken", count.1, count.0);
        counts.push(count);
    }
    anyhow::ensure!(
        answers.iter().all(|answer| *answer == answers[0]),
        "drafts changed the answer: {answers:?}"
    );
    let [own, turned, gguf, without] = counts[..] else {
        anyhow::bail!("four models draft");
    };
    anyhow::ensure!(own != turned, "the MTP layer's selection changes nothing");
    anyhow::ensure!(
        own == gguf,
        "a GGUF drafts {gguf:?}, its checkpoint {own:?}"
    );
    anyhow::ensure!(without.0 > 0, "no draft without the MTP layer's indexer");
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct PackedMoeDims {
    pub(crate) hidden: usize,
    pub(crate) moe_intermediate: usize,
    pub(crate) experts: usize,
    pub(crate) shared_experts: usize,
    pub(crate) weight_std: f32,
}

pub(crate) fn insert_packed_moe_weights(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    prefix: &str,
    dims: PackedMoeDims,
) -> anyhow::Result<()> {
    let shared_width = dims.moe_intermediate * dims.shared_experts;
    weights.insert(
        format!("{prefix}.mlp.gate.weight"),
        rand_tensor(rng, &[dims.experts, dims.hidden], dims.weight_std)?,
    );
    weights.insert(
        format!("{prefix}.mlp.gate.e_score_correction_bias"),
        rand_tensor(rng, &[dims.experts], 0.2)?,
    );
    weights.insert(
        format!("{prefix}.mlp.shared_experts.gate_proj.weight"),
        rand_tensor(rng, &[shared_width, dims.hidden], dims.weight_std)?,
    );
    weights.insert(
        format!("{prefix}.mlp.shared_experts.up_proj.weight"),
        rand_tensor(rng, &[shared_width, dims.hidden], dims.weight_std)?,
    );
    weights.insert(
        format!("{prefix}.mlp.shared_experts.down_proj.weight"),
        rand_tensor(rng, &[dims.hidden, shared_width], dims.weight_std)?,
    );
    weights.insert(
        format!("{prefix}.mlp.experts.gate_up_proj"),
        rand_tensor(
            rng,
            &[dims.experts, 2 * dims.moe_intermediate, dims.hidden],
            dims.weight_std,
        )?,
    );
    weights.insert(
        format!("{prefix}.mlp.experts.down_proj"),
        rand_tensor(
            rng,
            &[dims.experts, dims.hidden, dims.moe_intermediate],
            dims.weight_std,
        )?,
    );
    Ok(())
}

pub(crate) fn insert_dense_swiglu_weights(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    prefix: &str,
    hidden: usize,
    intermediate: usize,
    weight_std: f32,
) -> anyhow::Result<()> {
    for (name, shape) in [
        ("gate_proj", [intermediate, hidden]),
        ("up_proj", [intermediate, hidden]),
        ("down_proj", [hidden, intermediate]),
    ] {
        weights.insert(
            format!("{prefix}.mlp.{name}.weight"),
            rand_tensor(rng, &shape, weight_std)?,
        );
    }
    Ok(())
}

pub(crate) async fn load_hf_cpu(dir: &Path, paged: bool) -> anyhow::Result<Model> {
    let mut b = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu();
    if paged {
        b = b.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(b.build().await?)
}

#[cfg(feature = "cuda")]
pub(crate) async fn load_hf_cuda(
    dir: &Path,
    dtype: ModelDType,
    paged: bool,
) -> anyhow::Result<Model> {
    let mut b = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(dtype)
        .with_device("cuda:0");
    if paged {
        b = b.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(b.build().await?)
}

pub(crate) async fn load_gguf_cpu(
    gguf_dir: &Path,
    gguf_file: &str,
    tok_dir: &Path,
    paged: bool,
) -> anyhow::Result<Model> {
    let mut b =
        inference::GgufModelBuilder::new(gguf_dir.to_string_lossy(), vec![gguf_file.to_string()])
            .with_tok_model_id(tok_dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu();
    if paged {
        b = b.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(b.build().await?)
}

pub(crate) async fn prompt_logprobs_raw(
    model: &Model,
    tokens: Vec<u32>,
) -> anyhow::Result<Vec<Option<f32>>> {
    let request = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(tokens),
        output: Default::default(),
        audio: Vec::new(),
    };
    Ok(model.prompt_logits(request).await?.token_logprobs)
}

pub(crate) async fn prompt_logprobs(model: &Model, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
    Ok(prompt_logprobs_raw(model, tokens.to_vec())
        .await?
        .into_iter()
        .skip(1)
        .map(|v| v.unwrap_or(f32::NAN))
        .collect())
}

pub(crate) async fn last_token_logits(
    model: &Model,
    prompt_ids: &[u32],
    vocab: usize,
) -> anyhow::Result<Vec<f32>> {
    let out = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(prompt_ids.to_vec()),
            output: inference::LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    let flat = out.logits.expect("the request asked for logits");
    anyhow::ensure!(
        flat.len() >= vocab && flat.len() % vocab == 0,
        "unexpected logits len {}",
        flat.len()
    );
    Ok(flat[flat.len() - vocab..].to_vec())
}

pub(crate) async fn greedy_decode(
    model: &Model,
    prompt: &[u32],
    max_tokens: usize,
) -> anyhow::Result<Vec<(u32, f32)>> {
    let request = serde_json::json!({
        "model": "default",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": 1,
        "ignore_eos": true,
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .completion_json(request.to_string().as_bytes())
            .await?,
    )?;
    let steps = response["choices"][0]["logprobs"]["content"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing logprobs in {response}"))?;
    Ok(steps
        .iter()
        .map(|step| {
            let top = &step["top_logprobs"][0];
            (
                top["token_id"].as_u64().unwrap_or_default() as u32,
                top["logprob"].as_f64().unwrap_or_default() as f32,
            )
        })
        .collect())
}

pub(crate) fn plain_chat(prompt: &str) -> RequestBuilder {
    RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, prompt))
}

pub(crate) fn chat_request(prompt: &str, max_len: usize) -> RequestBuilder {
    plain_chat(prompt)
        .set_sampler_max_len(max_len)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(1)
}

pub(crate) fn image_request(
    prompt: &str,
    images: Vec<image::DynamicImage>,
    max_len: usize,
) -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_image_message(
        TextMessageRole::User,
        prompt,
        images,
    ))
    .set_sampler_max_len(max_len)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1)
}

/// A placeholder spelled in the text beside a real image is as long as any other text, wherever it stands, and leaves
/// the image its place. The tiny vocabularies merge nothing, so ordinary text of the same length has as many tokens.
pub(crate) async fn spelled_placeholders_stay_text(
    model: &Model,
    image: &image::DynamicImage,
    placeholders: &[&str],
) -> anyhow::Result<()> {
    let prompt_tokens = async |text: &str| -> anyhow::Result<usize> {
        let prompt = format!("{text}a{text}\n{text}");
        let request = image_request(&prompt, vec![image.clone()], 1);
        Ok(model.send_chat_request(request).await?.usage.prompt_tokens)
    };
    for placeholder in placeholders {
        let harmless = prompt_tokens(&"z".repeat(placeholder.chars().count())).await?;
        let spelled = prompt_tokens(placeholder)
            .await
            .map_err(|error| anyhow::anyhow!("{placeholder}: {error}"))?;
        anyhow::ensure!(
            spelled == harmless,
            "{placeholder}: {spelled} prompt tokens instead of {harmless}"
        );
    }
    Ok(())
}

pub(crate) fn video_request(
    prompt: &str,
    videos: Vec<VideoInput>,
    max_len: usize,
) -> RequestBuilder {
    RequestBuilder::from(MultimodalMessages::new().add_video_message(
        TextMessageRole::User,
        prompt,
        videos,
    ))
    .set_sampler_max_len(max_len)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1)
}

pub(crate) fn mixed_media_request(
    images: Vec<image::DynamicImage>,
    videos: Vec<VideoInput>,
    max_len: usize,
) -> RequestBuilder {
    RequestBuilder::from(
        MultimodalMessages::new()
            .add_image_message(TextMessageRole::User, "Image first.", images)
            .add_video_message(TextMessageRole::User, "Then video.", videos),
    )
    .set_sampler_max_len(max_len)
    .set_sampler_topk(1)
    .return_logprobs(true)
    .set_sampler_topn_logprobs(1)
}

pub(crate) fn trace(resp: &inference::ChatCompletionResponse) -> Vec<(u32, f32)> {
    resp.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .map(|toks| {
            toks.iter()
                .map(|t| (t.top_logprobs[0].token_id, t.top_logprobs[0].logprob))
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn assert_trace_matches(label: &str, a: &[(u32, f32)], b: &[(u32, f32)], tol: f32) {
    assert_eq!(a.len(), b.len(), "{label}: trace len mismatch");
    for (i, ((ta, la), (tb, lb))) in a.iter().zip(b).enumerate() {
        assert_eq!(ta, tb, "{label} step {i}: token {ta} != {tb}");
        assert!(
            (la - lb).abs() < tol,
            "{label} step {i}: logprob {la} vs {lb} (diff {}, tol {tol})",
            (la - lb).abs()
        );
    }
}

pub(crate) fn assert_logprobs_close(
    label: &str,
    a: &[f32],
    b: &[f32],
    tol: f32,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        a.len() == b.len(),
        "{label}: len {} != {}",
        a.len(),
        b.len()
    );
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        anyhow::ensure!(
            (x - y).abs() < tol,
            "{label}[{i}]: {x} vs {y} (diff {}, tol {tol})",
            (x - y).abs()
        );
    }
    Ok(())
}

pub(crate) fn assert_decode_close(
    label: &str,
    a: &[(u32, f32)],
    b: &[(u32, f32)],
    tol: f32,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        a.len() == b.len(),
        "{label}: len {} != {}",
        a.len(),
        b.len()
    );
    for (i, (&(ta, la), &(tb, lb))) in a.iter().zip(b).enumerate() {
        anyhow::ensure!(ta == tb, "{label} step {i}: token {ta} != {tb}");
        anyhow::ensure!(
            (la - lb).abs() < tol,
            "{label} step {i}: logprob {la} vs {lb} (diff {}, tol {tol})",
            (la - lb).abs()
        );
    }
    Ok(())
}

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

pub(crate) fn assert_max_diff(label: &str, a: &[f32], b: &[f32], tol: f32) -> anyhow::Result<f32> {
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

pub(crate) fn total_drafts(model: &Model) -> anyhow::Result<usize> {
    Ok(model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum())
}

pub(crate) fn encoder_cache_stats(model: &Model) -> anyhow::Result<(usize, usize)> {
    let stats = model.cache_stats()?;
    let cache = stats.data[0]
        .encoder_cache
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("no encoder cache"))?;
    Ok((cache.hits, cache.misses))
}

pub(crate) async fn assert_step_by_step_decode_scores_as_one_prefill(
    dir: &Path,
    label: &str,
    max_len: usize,
    tol: f32,
) -> anyhow::Result<()> {
    // no prefix cache, so the scoring request is one prefill rather than a suffix over the decode steps' state
    let model = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let prompt = "say something";
    let (decoded, _) = traces::greedy(&model, plain_chat(prompt), max_len).await?;
    let mut tokens = model
        .tokenize_chat(ChatRequest::from(plain_chat(prompt)).request)
        .await?
        .tokens;
    tokens.extend(decoded.iter().map(|(token, _)| *token));
    let scored = prompt_logprobs_raw(&model, tokens).await?;
    let prefilled = scored[scored.len() - decoded.len()..]
        .iter()
        .map(|logprob| logprob.unwrap_or(f32::NAN));
    for (step, ((_, decoded), prefilled)) in decoded.iter().zip(prefilled).enumerate() {
        anyhow::ensure!(
            (decoded - prefilled).abs() < tol,
            "{label} step {step}: decoded {decoded}, one prefill {prefilled}"
        );
    }
    Ok(())
}

pub(crate) async fn assert_repeated_prompt_resumes_to_same_text(
    dir: &Path,
    label: &str,
    max_len: usize,
) -> anyhow::Result<()> {
    let model = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let request = || {
        plain_chat("hello there")
            .set_sampler_max_len(max_len)
            .set_sampler_topk(1)
    };
    let first = model.send_chat_request(request()).await?;
    let second = model.send_chat_request(request()).await?;
    let text = |r: &inference::ChatCompletionResponse| {
        r.choices[0].message.content.clone().unwrap_or_default()
    };
    anyhow::ensure!(
        first.usage.completion_tokens > 0,
        "the model generated nothing"
    );
    assert_eq!(text(&first), text(&second), "{label}");
    Ok(())
}

pub(crate) async fn assert_long_prompt_scores_on_cuda_as_cpu(
    dir: &Path,
    label: &str,
    long_repeats: usize,
    max_len: usize,
    tol: f32,
) -> anyhow::Result<()> {
    let build = |cpu: bool| {
        let builder = TextModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
        if cpu {
            builder.with_force_cpu()
        } else {
            builder
        }
        .build()
    };
    let (cpu, gpu) = (build(true).await?, build(false).await?);
    let tokens = cpu
        .tokenize_chat(
            ChatRequest::from(plain_chat(&"say something long ".repeat(long_repeats))).request,
        )
        .await?
        .tokens;
    let (expected, actual) = (
        prompt_logprobs_raw(&cpu, tokens.clone()).await?,
        prompt_logprobs_raw(&gpu, tokens).await?,
    );
    for (position, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
        if let (Some(expected), Some(actual)) = (expected, actual) {
            anyhow::ensure!(
                (expected - actual).abs() < tol,
                "{label} position {position}: CPU {expected}, CUDA {actual}"
            );
        }
    }
    // the CUDA decode (replaying its captured step) scores each token as the CPU scores the whole sequence
    let (decoded, _) = traces::greedy(&gpu, plain_chat("say something"), max_len).await?;
    anyhow::ensure!(!decoded.is_empty(), "{label}: CUDA decoded nothing");
    let mut tokens = cpu
        .tokenize_chat(ChatRequest::from(plain_chat("say something")).request)
        .await?
        .tokens;
    tokens.extend(decoded.iter().map(|(token, _)| *token));
    let scored = prompt_logprobs_raw(&cpu, tokens).await?;
    let prefilled = scored[scored.len() - decoded.len()..]
        .iter()
        .map(|logprob| logprob.unwrap_or(f32::NAN));
    for (step, ((_, decoded), prefilled)) in decoded.iter().zip(prefilled).enumerate() {
        anyhow::ensure!(
            (decoded - prefilled).abs() < tol,
            "{label} step {step}: CUDA decoded {decoded}, CPU prefill {prefilled}"
        );
    }
    Ok(())
}

pub(crate) fn transformers_golden<T, F>(name: &str, generate: F) -> anyhow::Result<T>
where
    T: serde::Serialize + serde::de::DeserializeOwned,
    F: FnOnce() -> anyhow::Result<T>,
{
    let path = Path::new(TRANSFORMERS_GOLDENS_DIR).join(format!("{name}.json"));
    if std::env::var_os(UPDATE_TRANSFORMERS_GOLDENS_ENV).is_some() {
        let value = generate()?;
        std::fs::create_dir_all(TRANSFORMERS_GOLDENS_DIR)?;
        std::fs::write(&path, format!("{}\n", serde_json::to_string(&value)?))?;
        return Ok(value);
    }
    let contents = std::fs::read_to_string(&path).map_err(|e| {
        anyhow::anyhow!(
            "reading golden {} (set {UPDATE_TRANSFORMERS_GOLDENS_ENV}=1 to regenerate): {e}",
            path.display()
        )
    })?;
    Ok(serde_json::from_str(&contents)?)
}

/// `original` as llama.cpp's `llama-quantize` rewrites it with every tensor's type kept: the committed file, which a
/// run with the program's path in [`LLAMA_QUANTIZE_ENV`] writes anew.
pub(crate) fn llama_quantize_golden(
    name: &str,
    original: &Path,
) -> anyhow::Result<std::path::PathBuf> {
    let golden = Path::new(LLAMA_CPP_GOLDENS_DIR).join(name);
    if let Some(program) = std::env::var_os(LLAMA_QUANTIZE_ENV) {
        let done = Command::new(program)
            .args([original, &golden])
            .args(["COPY", "1"])
            .output()?;
        anyhow::ensure!(
            done.status.success(),
            "llama-quantize failed: {}",
            String::from_utf8_lossy(&done.stderr)
        );
    }
    Ok(golden)
}

pub(crate) fn run_transformers_reference<T: serde::de::DeserializeOwned>(
    mode: &str,
    payload: &serde_json::Value,
) -> anyhow::Result<T> {
    let mut child = Command::new("python3")
        .args([TRANSFORMERS_REF_SCRIPT, mode])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(payload.to_string().as_bytes())?;
    let output = child.wait_with_output()?;
    anyhow::ensure!(
        output.status.success(),
        "python reference ({mode}) failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

/// Stores the weights as blockwise FP8 releases do: those `quantized` accepts (by module name) in E4M3 with an F32
/// `weight_scale_inv` per block, those `full` accepts in F32, the rest in BF16.
pub(crate) fn blockwise_fp8_weights(
    weights: HashMap<String, Tensor>,
    quantized: impl Fn(&str) -> bool,
    full: impl Fn(&str) -> bool,
) -> anyhow::Result<HashMap<String, Tensor>> {
    let mut stored = HashMap::new();
    for (name, weight) in weights {
        let Some(module) = name.strip_suffix(".weight").filter(|m| quantized(m)) else {
            let dtype = if full(&name) { DType::F32 } else { DType::BF16 };
            stored.insert(name, weight.to_dtype(dtype)?);
            continue;
        };
        let mut rows = weight.to_vec2::<f32>()?;
        let (height, width) = weight.dims2()?;
        let grid = (height.div_ceil(FP8_BLOCK), width.div_ceil(FP8_BLOCK));
        let mut scales = vec![0f32; grid.0 * grid.1];
        for (r, row) in rows.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                let scale = &mut scales[r / FP8_BLOCK * grid.1 + c / FP8_BLOCK];
                *scale = scale.max(value.abs() / F8E4M3_MAX);
            }
        }
        for (r, row) in rows.iter_mut().enumerate() {
            for (c, value) in row.iter_mut().enumerate() {
                *value /= scales[r / FP8_BLOCK * grid.1 + c / FP8_BLOCK];
            }
        }
        stored.insert(
            format!("{module}.weight_scale_inv"),
            Tensor::from_vec(scales, grid, &Device::Cpu)?,
        );
        stored.insert(
            name,
            Tensor::from_vec(rows.concat(), (height, width), &Device::Cpu)?
                .to_dtype(DType::F8E4M3)?,
        );
    }
    Ok(stored)
}

/// A reference's greedy continuation of a prompt, and its logits at the prompt's last positions (or all of them) and
/// then at each decode step.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct ReferenceLogits {
    pub(crate) tokens: Vec<u32>,
    pub(crate) logits: Vec<Vec<f32>>,
}

pub(crate) fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln() + max;
    logits.iter().map(|l| l - log_sum).collect()
}

// the engine's exponentials end near here, so that a token that cannot come is given about this or less
const LOWEST_LOGPROB: f32 = -80.;

/// The largest difference of a greedy decode's log-probabilities from `logits`' rows, one before each of `tokens`.
pub(crate) async fn reference_decode_diff(
    label: &str,
    model: &Model,
    prompt: &[u32],
    tokens: &[u32],
    logits: &[Vec<f32>],
) -> anyhow::Result<f32> {
    let vocab = logits[0].len();
    let request = serde_json::json!({
        "model": "default",
        "prompt": prompt,
        "max_tokens": tokens.len(),
        "temperature": 0.0,
        "logprobs": vocab,
        "ignore_eos": true,
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .completion_json(request.to_string().as_bytes())
            .await?,
    )?;
    let steps = response["choices"][0]["logprobs"]["content"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing logprobs in {response}"))?;
    anyhow::ensure!(steps.len() == tokens.len(), "{label}: decode len");
    let mut decode = 0f32;
    for (i, (step, &expected)) in steps.iter().zip(tokens).enumerate() {
        let top = step["top_logprobs"].as_array().expect("top_logprobs array");
        anyhow::ensure!(top.len() == vocab, "{label}: {} logprobs", top.len());
        let token = top[0]["token_id"].as_u64().unwrap_or_default() as u32;
        let wanted = log_softmax(&logits[i]);
        let diff = top
            .iter()
            .map(|entry| {
                let id = entry["token_id"].as_u64().unwrap_or_default() as usize;
                let logprob = entry["logprob"].as_f64().unwrap_or(f64::NAN) as f32;
                (logprob.max(LOWEST_LOGPROB) - wanted[id].max(LOWEST_LOGPROB)).abs()
            })
            .fold(0f32, f32::max);
        anyhow::ensure!(
            token == expected,
            "{label} step {i}: token {token} != {expected} (step diff {diff})"
        );
        decode = decode.max(diff);
    }
    Ok(decode)
}

/// Compares every prompt position's logits, then every vocabulary entry's log-probability at each cached greedy decode
/// step; returns the two largest differences.
pub(crate) async fn assert_matches_reference_logits(
    label: &str,
    model: &Model,
    prompt: &[u32],
    reference: &ReferenceLogits,
    tol: f32,
) -> anyhow::Result<(f32, f32)> {
    let vocab = reference.logits[0].len();
    let prompt_rows = reference.logits.len() + 1 - reference.tokens.len();
    anyhow::ensure!((1..=prompt.len()).contains(&prompt_rows));
    let out = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(prompt.to_vec()),
            output: inference::LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    let logits = out.logits.expect("the request asked for logits");
    let prefill = max_abs_diff(
        &logits[(prompt.len() - prompt_rows) * vocab..],
        &reference.logits[..prompt_rows].concat(),
    );

    let decode = reference_decode_diff(
        label,
        model,
        prompt,
        &reference.tokens,
        &reference.logits[prompt_rows - 1..],
    )
    .await
    .with_context(|| format!("prefill diff {prefill}"))?;
    eprintln!("{label}: max prefill diff {prefill:.3e}, max decode diff {decode:.3e}");
    anyhow::ensure!(
        prefill < tol && decode < tol,
        "{label}: prefill diff {prefill}, decode diff {decode}, tol {tol}"
    );
    Ok((prefill, decode))
}

pub(crate) fn zeros(
    shape: &[usize],
    device: &inference_tensor::Device,
) -> inference_tensor::Tensor {
    inference_tensor::Tensor::zeros(shape, inference_tensor::DType::F32, device).unwrap()
}

pub(crate) fn ones(shape: &[usize], device: &inference_tensor::Device) -> inference_tensor::Tensor {
    inference_tensor::Tensor::ones(shape, inference_tensor::DType::F32, device).unwrap()
}

pub(crate) fn loading_meta(
    device: &inference_tensor::Device,
) -> inference_nn::model::NormalLoadingMetadata {
    inference_nn::model::NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(inference_nn::device_map::DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: std::sync::Arc::new(indicatif::MultiProgress::new()),
        matformer_slicing_config: None,
        rope_pairing: None,
    }
}

/// Unloads the default model, which the next request loads again.
pub fn unload_default(model: &inference::Model) -> anyhow::Result<()> {
    let models = model.models()?.data;
    let loaded = models
        .iter()
        .find(|m| m.default == Some(true))
        .ok_or_else(|| anyhow::anyhow!("no default model in {models:?}"))?;
    model.unload_model(inference::ModelOperationRequest {
        model_id: loaded.id.clone(),
    })?;
    Ok(())
}
