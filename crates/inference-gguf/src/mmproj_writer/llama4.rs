//! Llama 4 mmproj spec (`Llama4ForConditionalGeneration`).

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, preproc_f32_array,
    push_linear, push_vision_header, req_usize, text_hidden_size,
};

const FAMILY: &str = "Llama 4";

pub fn llama4_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Llama 4 config has no `vision_config`")?;
    let hidden_act = vision["hidden_act"].as_str().unwrap_or_default();
    if hidden_act != "gelu" {
        bail!("{FAMILY}: expected `hidden_act = \"gelu\"`, found `{hidden_act}`");
    }
    let layers = req_usize(vision, &["num_hidden_layers", "n_layers"], FAMILY)?;
    let eps =
        opt_f64(vision, &["norm_eps"]).context("Llama 4 `vision_config` has no `norm_eps`")?;
    let ratio = opt_f64(vision, &["pixel_shuffle_ratio"])
        .context("Llama 4 `vision_config` has no `pixel_shuffle_ratio`")?;
    let scale = (1.0 / ratio) as usize;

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
            head_count: req_usize(vision, &["num_attention_heads"], FAMILY)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", FAMILY)?,
        },
    );
    spec.metadata.extend([
        ("clip.projector_type".into(), Value::String("llama4".into())),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(eps as f32),
        ),
        (
            "clip.vision.projector.scale_factor".into(),
            Value::U32(scale as u32),
        ),
        ("clip.use_gelu".into(), Value::Bool(true)),
    ]);

    spec.tensors.push(MmprojTensor::new(
        "mm.model.fc.weight",
        Source::tensor("multi_modal_projector.linear_1.weight"),
        Role::Matrix,
    ));
    spec.tensors.push(MmprojTensor::new(
        "v.class_embd",
        Source::tensor("vision_model.class_embedding"),
        Role::Float,
    ));
    spec.tensors.push(MmprojTensor::new(
        "v.patch_embd.weight",
        Source::tensor("vision_model.patch_embedding.linear.weight"),
        Role::PatchConv,
    ));
    spec.tensors.push(MmprojTensor::new(
        "v.position_embd.weight",
        Source::tensor("vision_model.positional_embedding_vlm"),
        Role::Float,
    ));
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.pre_ln",
        "vision_model.layernorm_pre",
        Role::Float,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.post_ln",
        "vision_model.layernorm_post",
        Role::Float,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.model.mlp.1",
        "vision_model.vision_adapter.mlp.fc1",
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.model.mlp.2",
        "vision_model.vision_adapter.mlp.fc2",
        Role::Matrix,
    );

    for layer in 0..layers {
        let src = format!("vision_model.model.layers.{layer}");
        let dst = format!("v.blk.{layer}");
        for (gguf, hf, role) in [
            ("ln1", "input_layernorm", Role::Float),
            ("attn_post_norm", "post_attention_layernorm", Role::Float),
            ("attn_q", "self_attn.q_proj", Role::Matrix),
            ("attn_k", "self_attn.k_proj", Role::Matrix),
            ("attn_v", "self_attn.v_proj", Role::Matrix),
            ("attn_out", "self_attn.o_proj", Role::Matrix),
            ("ffn_up", "mlp.fc1", Role::Matrix),
            ("ffn_down", "mlp.fc2", Role::Matrix),
        ] {
            push_linear(
                checkpoint,
                &mut spec.tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
                role,
            );
        }
    }

    Ok(spec)
}
