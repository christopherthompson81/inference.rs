//! Mistral 3 / Pixtral mmproj spec (`Mistral3ForConditionalGeneration`, `LlavaForConditionalGeneration`).

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, opt_usize,
    preproc_f32_array, push_linear, push_vision_header, read_json, req_usize, text_hidden_size,
};

const FAMILY: &str = "Mistral 3/Pixtral";
const DEFAULT_EPS: f64 = 1e-5;
const IMG_BREAK_TOKEN: &str = "[IMG_BREAK]";

pub fn pixtral_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Mistral 3/Pixtral config has no `vision_config`")?;
    let model_type = vision["model_type"].as_str().unwrap_or_default();
    if model_type != "pixtral" {
        bail!("{FAMILY}: unsupported vision model_type `{model_type}` (expected `pixtral`)");
    }

    let layers = req_usize(vision, &["num_hidden_layers", "n_layers"], FAMILY)?;
    let heads = req_usize(vision, &["num_attention_heads"], FAMILY)?;
    let hidden_act = vision["hidden_act"]
        .as_str()
        .context("Pixtral `vision_config` has no `hidden_act`")?;

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, FAMILY)?,
            image_size: req_usize(vision, &["image_size"], FAMILY)?,
            patch_size: req_usize(vision, &["patch_size"], FAMILY)?,
            embedding_length: req_usize(vision, &["hidden_size"], FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], FAMILY)?,
            block_count: layers,
            head_count: heads,
            image_mean: preproc_f32_array(checkpoint, "image_mean", FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", FAMILY)?,
        },
    );
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("pixtral".into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(opt_f64(vision, &["layer_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32),
        ),
    ]);
    match hidden_act {
        "silu" => spec
            .metadata
            .push(("clip.use_silu".into(), Value::Bool(true))),
        "gelu" => spec
            .metadata
            .push(("clip.use_gelu".into(), Value::Bool(true))),
        other => bail!("{FAMILY}: unsupported `hidden_act` `{other}`"),
    }
    if let Some(merge) = opt_usize(&checkpoint.config, &["spatial_merge_size"]) {
        spec.metadata.push((
            "clip.vision.spatial_merge_size".into(),
            Value::U32(merge as u32),
        ));
    }

    spec.tensors.push(MmprojTensor::new(
        "v.patch_embd.weight",
        Source::tensor("vision_tower.patch_conv.weight"),
        Role::PatchConv,
    ));
    spec.tensors.push(MmprojTensor::new(
        "v.pre_ln.weight",
        Source::tensor("vision_tower.ln_pre.weight"),
        Role::Float,
    ));

    for layer in 0..layers {
        let src = format!("vision_tower.transformer.layers.{layer}");
        let dst = format!("v.blk.{layer}");
        for (gguf, hf) in [
            ("attn_q", "attention.q_proj"),
            ("attn_k", "attention.k_proj"),
        ] {
            spec.tensors.push(MmprojTensor::new(
                format!("{dst}.{gguf}.weight"),
                Source::tensor(format!("{src}.{hf}.weight")).rotary_permute(heads),
                Role::Matrix,
            ));
            let bias = format!("{src}.{hf}.bias");
            if checkpoint.contains(&bias) {
                spec.tensors.push(MmprojTensor::new(
                    format!("{dst}.{gguf}.bias"),
                    Source::tensor(bias).rotary_permute(heads),
                    Role::Float,
                ));
            }
        }
        for (gguf, hf) in [
            ("attn_v", "attention.v_proj"),
            ("attn_out", "attention.o_proj"),
            ("ffn_gate", "feed_forward.gate_proj"),
            ("ffn_up", "feed_forward.up_proj"),
            ("ffn_down", "feed_forward.down_proj"),
        ] {
            push_linear(
                checkpoint,
                &mut spec.tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
                Role::Matrix,
            );
        }
        spec.tensors.push(MmprojTensor::new(
            format!("{dst}.ln1.weight"),
            Source::tensor(format!("{src}.attention_norm.weight")),
            Role::Float,
        ));
        spec.tensors.push(MmprojTensor::new(
            format!("{dst}.ln2.weight"),
            Source::tensor(format!("{src}.ffn_norm.weight")),
            Role::Float,
        ));
    }

    if checkpoint.contains("multi_modal_projector.norm.weight") {
        spec.tensors.push(MmprojTensor::new(
            "mm.input_norm.weight",
            Source::tensor("multi_modal_projector.norm.weight"),
            Role::Float,
        ));
    }
    if checkpoint.contains("multi_modal_projector.patch_merger.merging_layer.weight") {
        spec.tensors.push(MmprojTensor::new(
            "mm.patch_merger.weight",
            Source::tensor("multi_modal_projector.patch_merger.merging_layer.weight"),
            Role::PatchConv,
        ));
    }
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.1",
        "multi_modal_projector.linear_1",
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.2",
        "multi_modal_projector.linear_2",
        Role::Matrix,
    );

    if let Some(break_id) = find_token_id(checkpoint, IMG_BREAK_TOKEN)?
        && break_id > 0
        && let Some(embed) = checkpoint
            .tensor_names()
            .iter()
            .find(|name| !name.contains("language_model.") && name.ends_with("embed_tokens.weight"))
    {
        spec.tensors.push(MmprojTensor::new(
            "v.token_embd.img_break",
            Source::tensor(embed.as_str()).row(break_id),
            Role::Float,
        ));
    }

    Ok(spec)
}

fn find_token_id(checkpoint: &Checkpoint, token: &str) -> Result<Option<usize>> {
    if let Some(tok_cfg) = read_json(checkpoint.dir(), "tokenizer_config.json")?
        && let Some(decoder) = tok_cfg
            .get("added_tokens_decoder")
            .and_then(|v| v.as_object())
    {
        for (id_str, data) in decoder {
            if data.get("content").and_then(|v| v.as_str()) == Some(token)
                && let Ok(id) = id_str.parse::<usize>()
            {
                return Ok(Some(id));
            }
        }
    }
    if let Some(tok) = read_json(checkpoint.dir(), "tokenizer.json")?
        && let Some(added) = tok.get("added_tokens").and_then(|v| v.as_array())
    {
        for entry in added {
            if entry.get("content").and_then(|v| v.as_str()) == Some(token)
                && let Some(id) = entry.get("id").and_then(|v| v.as_u64())
            {
                return Ok(Some(id as usize));
            }
        }
    }
    Ok(None)
}
