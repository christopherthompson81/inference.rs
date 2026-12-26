//! Mistral 3 / Pixtral mmproj spec (`Mistral3ForConditionalGeneration`, `LlavaForConditionalGeneration`), from
//! Hugging Face's checkpoint or Mistral's own.

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;

use crate::tekken::{TEKKEN_FILE, Tekken};

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, opt_usize,
    preproc_f32_array, push_linear, push_vision_header, read_json, req_usize, text_hidden_size,
};

const FAMILY: &str = "Mistral 3/Pixtral";
const DEFAULT_EPS: f64 = 1e-5;
const IMG_BREAK_TOKEN: &str = "[IMG_BREAK]";
/// The class vLLM runs Mistral's own checkpoints with a tower as.
pub const NATIVE: &str = "PixtralForConditionalGeneration";
const PATCH_MERGE: &str = "patch_merge";
// mistral_common's `DATASET_MEAN` and `DATASET_STD`
const NATIVE_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const NATIVE_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
const NATIVE_PROJECTOR: [(&str, &str, Role); 4] = [
    ("mm.input_norm", "pre_mm_projector_norm", Role::Float),
    (
        "mm.patch_merger",
        "patch_merger.merging_layer",
        Role::PatchConv,
    ),
    ("mm.1", "vision_language_adapter.w_in", Role::Matrix),
    ("mm.2", "vision_language_adapter.w_out", Role::Matrix),
];
const NATIVE_LAYER: [(&str, &str, Role); 9] = [
    ("attn_q", "attention.wq", Role::Matrix),
    ("attn_k", "attention.wk", Role::Matrix),
    ("attn_v", "attention.wv", Role::Matrix),
    ("attn_out", "attention.wo", Role::Matrix),
    ("ffn_gate", "feed_forward.w1", Role::Matrix),
    ("ffn_down", "feed_forward.w2", Role::Matrix),
    ("ffn_up", "feed_forward.w3", Role::Matrix),
    ("ln1", "attention_norm", Role::Float),
    ("ln2", "ffn_norm", Role::Float),
];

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

/// As `pixtral_mmproj_spec`, from Mistral's `params.json` and tensors, whose rotary pairs lie as llama.cpp's do.
pub fn native_pixtral_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let config = &checkpoint.config;
    let vision = &config["vision_encoder"];
    let layers = req_usize(vision, &["num_hidden_layers"], FAMILY)?;
    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: req_usize(config, &["dim"], FAMILY)?,
            image_size: req_usize(vision, &["image_size"], FAMILY)?,
            patch_size: req_usize(vision, &["patch_size"], FAMILY)?,
            embedding_length: req_usize(vision, &["hidden_size"], FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], FAMILY)?,
            block_count: layers,
            head_count: req_usize(vision, &["num_attention_heads"], FAMILY)?,
            image_mean: NATIVE_MEAN.to_vec(),
            image_std: NATIVE_STD.to_vec(),
        },
    );
    let float = |obj, key: &str| {
        let value = opt_f64(obj, &[key]);
        value.with_context(|| format!("{FAMILY}: params.json has no `{key}`"))
    };
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("pixtral".into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(float(config, "norm_eps")? as f32),
        ),
        (
            "clip.rope.freq_base".into(),
            Value::F32(float(vision, "rope_theta")? as f32),
        ),
        ("clip.use_silu".into(), Value::Bool(true)),
    ]);
    if config["gdp"].is_object() {
        let largest = req_usize(vision, &["max_image_size"], FAMILY)?;
        spec.metadata.extend([
            (
                "clip.vision.preproc_image_size".into(),
                Value::U32(u32::try_from(largest)?),
            ),
            (
                "clip.vision.image_resize_algo".into(),
                Value::String("bicubic_opencv".into()),
            ),
        ]);
    }
    if vision["mm_projector_id"].as_str() == Some(PATCH_MERGE) {
        let merge = req_usize(vision, &["spatial_merge_size"], FAMILY)?;
        spec.metadata.push((
            "clip.vision.spatial_merge_size".into(),
            Value::U32(u32::try_from(merge)?),
        ));
    }

    let tower = [
        ("v.patch_embd", "patch_conv", Role::PatchConv),
        ("v.pre_ln", "ln_pre", Role::Float),
    ];
    let tower = tower.map(|(gguf, name, role)| {
        let name = format!("vision_encoder.{name}");
        (gguf.to_string(), name, role)
    });
    let blocks = (0..layers).flat_map(|layer| {
        NATIVE_LAYER.map(|(gguf, name, role)| {
            let name = format!("vision_encoder.transformer.layers.{layer}.{name}");
            (format!("v.blk.{layer}.{gguf}"), name, role)
        })
    });
    let projector = NATIVE_PROJECTOR.into_iter();
    let projector = projector.filter(|(_, name, _)| checkpoint.contains(&format!("{name}.weight")));
    let projector = projector.map(|(gguf, name, role)| (gguf.into(), name.into(), role));
    for (gguf, name, role) in tower.into_iter().chain(blocks).chain(projector) {
        push_linear(checkpoint, &mut spec.tensors, &gguf, &name, role);
    }

    // some params.json give -1, and the tokenizer the id
    let break_id = match vision["image_break_token_id"].as_i64() {
        Some(id) if id >= 0 => Some(usize::try_from(id)?),
        _ => {
            let tekken = checkpoint.dir().join(TEKKEN_FILE);
            match tekken.is_file() {
                true => Tekken::read(&tekken)?.special(IMG_BREAK_TOKEN),
                false => find_token_id(checkpoint, IMG_BREAK_TOKEN)?,
            }
        }
    };
    let break_id = break_id.with_context(|| format!("{FAMILY}: no id for `{IMG_BREAK_TOKEN}`"))?;
    spec.tensors.push(MmprojTensor::new(
        "v.token_embd.img_break",
        Source::tensor("tok_embeddings.weight").row(break_id),
        Role::Float,
    ));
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
