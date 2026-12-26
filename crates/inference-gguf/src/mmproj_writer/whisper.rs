//! Whisper-family audio mmproj specs: Qwen2-Audio, Audio Flamingo 3, Higgs Audio, Ultravox, MERaLiON-2, Voxtral, and GLM-ASR.

use anyhow::{Context, Result};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::Value as Json;

use super::{
    AudioHeader, Checkpoint, MmprojSpec, MmprojTensor, Role, Source, opt_f64, opt_usize,
    push_audio_header, push_linear, req_usize, text_hidden_size,
};

const DEFAULT_EPS: f64 = 1e-5;
const DEFAULT_MERALION_STACK: usize = 15;
const VOXTRAL_STACK: usize = 4;
const DEFAULT_GLM_PARTIAL_ROTARY: f64 = 0.5;

fn push_whisper_header(
    spec: &mut MmprojSpec,
    config: &Json,
    audio: &Json,
    projector: &str,
    family: &str,
) -> Result<(usize, usize, usize)> {
    let hidden = req_usize(audio, &["hidden_size", "d_model"], family)?;
    let ffn = req_usize(audio, &["intermediate_size", "encoder_ffn_dim"], family)?;
    let layers = req_usize(
        audio,
        &[
            "num_hidden_layers",
            "encoder_layers",
            "n_layers",
            "num_layers",
        ],
        family,
    )?;
    let heads = req_usize(
        audio,
        &["num_attention_heads", "encoder_attention_heads"],
        family,
    )?;
    let mel_bins = req_usize(audio, &["num_mel_bins"], family)?;
    let eps = opt_f64(audio, &["layer_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32;

    push_audio_header(
        &mut spec.metadata,
        &AudioHeader {
            projection_dim: text_hidden_size(config, family)?,
            embedding_length: hidden,
            feed_forward_length: ffn,
            block_count: layers,
            head_count: heads,
        },
    );
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String(projector.into()),
        ),
        (
            "clip.audio.num_mel_bins".into(),
            Value::U32(mel_bins as u32),
        ),
        (
            "clip.audio.attention.layer_norm_epsilon".into(),
            Value::F32(eps),
        ),
    ]);
    Ok((layers, heads, hidden))
}

pub(crate) fn push_whisper_convs(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    root: &str,
    conv_role: Role,
) -> Result<()> {
    for idx in [1, 2] {
        tensors.push(MmprojTensor::new(
            format!("a.conv1d.{idx}.weight"),
            Source::tensor(format!("{root}.conv{idx}.weight")),
            conv_role,
        ));
        let bias = format!("{root}.conv{idx}.bias");
        if checkpoint.contains(&bias) {
            let shape = checkpoint.shape(&bias)?;
            let c = *shape.first().context("empty conv bias")?;
            tensors.push(MmprojTensor::new(
                format!("a.conv1d.{idx}.bias"),
                Source::tensor(bias).reshape(vec![c, 1]),
                Role::Float,
            ));
        }
    }
    Ok(())
}

pub(crate) fn push_whisper_encoder(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    root: &str,
    layers: usize,
    conv_role: Role,
) -> Result<()> {
    push_whisper_convs(checkpoint, tensors, root, conv_role)?;
    let pos = format!("{root}.embed_positions.weight");
    if checkpoint.contains(&pos) {
        tensors.push(MmprojTensor::new(
            "a.position_embd.weight",
            Source::tensor(pos),
            Role::Float,
        ));
    }
    for norm in ["layer_norm", "ln_post"] {
        let src = format!("{root}.{norm}");
        if checkpoint.contains(&format!("{src}.weight")) {
            push_linear(checkpoint, tensors, "a.post_ln", &src, Role::Float);
            break;
        }
    }
    for layer in 0..layers {
        let src = format!("{root}.layers.{layer}");
        let dst = format!("a.blk.{layer}");
        for (gguf, hf, role) in [
            ("ln1", "self_attn_layer_norm", Role::Float),
            ("ln2", "final_layer_norm", Role::Float),
            ("attn_q", "self_attn.q_proj", Role::Matrix),
            ("attn_k", "self_attn.k_proj", Role::Matrix),
            ("attn_v", "self_attn.v_proj", Role::Matrix),
            ("attn_out", "self_attn.out_proj", Role::Matrix),
            ("ffn_up", "fc1", Role::Matrix),
            ("ffn_down", "fc2", Role::Matrix),
        ] {
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
                role,
            );
        }
    }
    Ok(())
}

pub fn qwen2_audio_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let audio = checkpoint
        .config
        .get("audio_config")
        .context("Qwen2-Audio config has no `audio_config`")?;
    let mut spec = MmprojSpec::default();
    let (layers, _, _) = push_whisper_header(
        &mut spec,
        &checkpoint.config,
        audio,
        "qwen2a",
        "Qwen2-Audio",
    )?;
    push_whisper_encoder(
        checkpoint,
        &mut spec.tensors,
        "audio_tower",
        layers,
        Role::Float16,
    )?;
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.fc",
        "multi_modal_projector.linear",
        Role::Matrix,
    );
    Ok(spec)
}

pub fn audio_flamingo3_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let audio = checkpoint
        .config
        .get("audio_config")
        .context("Audio Flamingo 3 config has no `audio_config`")?;
    let mut spec = MmprojSpec::default();
    let (layers, _, _) = push_whisper_header(
        &mut spec,
        &checkpoint.config,
        audio,
        "musicflamingo",
        "Audio Flamingo 3",
    )?;
    // Audio Flamingo 3 keeps conv weights in F32.
    push_whisper_encoder(
        checkpoint,
        &mut spec.tensors,
        "audio_tower",
        layers,
        Role::Float,
    )?;
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.mlp.1",
        "multi_modal_projector.linear_1",
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.mlp.2",
        "multi_modal_projector.linear_2",
        Role::Matrix,
    );
    Ok(spec)
}

pub fn higgs_audio_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let audio = checkpoint
        .config
        .get("audio_encoder_config")
        .context("Higgs Audio config has no `audio_encoder_config`")?;
    let mut spec = MmprojSpec::default();
    let (layers, _, _) = push_whisper_header(
        &mut spec,
        &checkpoint.config,
        audio,
        "higgs_audio",
        "Higgs Audio",
    )?;
    push_whisper_encoder(
        checkpoint,
        &mut spec.tensors,
        "audio_tower",
        layers,
        Role::Float16,
    )?;
    for (gguf, native, role) in [
        ("a.downsample.conv", "temporal", Role::Float16),
        ("mm.a.mlp.1", "linear1", Role::Matrix),
        ("mm.a.mlp.2", "linear2", Role::Matrix),
    ] {
        push_linear(
            checkpoint,
            &mut spec.tensors,
            gguf,
            &format!("audio_encoder_proj.{native}"),
            role,
        );
    }
    Ok(spec)
}

pub fn ultravox_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let audio = checkpoint
        .config
        .get("audio_config")
        .context("Ultravox config has no `audio_config`")?;
    let mut spec = MmprojSpec::default();
    let (layers, _, _) =
        push_whisper_header(&mut spec, &checkpoint.config, audio, "ultravox", "Ultravox")?;
    let stack = req_usize(&checkpoint.config, &["stack_factor"], "Ultravox")?;
    spec.metadata.push((
        "clip.audio.projector.stack_factor".into(),
        Value::U32(stack as u32),
    ));
    push_whisper_encoder(
        checkpoint,
        &mut spec.tensors,
        "audio_tower",
        layers,
        Role::Float16,
    )?;
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.norm_pre",
        "multi_modal_projector.ln_pre",
        Role::Float,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.norm_mid",
        "multi_modal_projector.ln_mid",
        Role::Float,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.mlp.1",
        "multi_modal_projector.linear_1",
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.mlp.2",
        "multi_modal_projector.linear_2",
        Role::Matrix,
    );
    Ok(spec)
}

pub fn meralion2_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let audio = checkpoint
        .config
        .get("speech_config")
        .context("MERaLiON-2 config has no `speech_config`")?;
    let mut spec = MmprojSpec::default();
    let (layers, _, _) = push_whisper_header(
        &mut spec,
        &checkpoint.config,
        audio,
        "meralion",
        "MERaLiON-2",
    )?;
    let stack = opt_usize(&checkpoint.config, &["speech_mlp_scale_factor"])
        .unwrap_or(DEFAULT_MERALION_STACK);
    spec.metadata.push((
        "clip.audio.projector.stack_factor".into(),
        Value::U32(stack as u32),
    ));
    push_whisper_encoder(
        checkpoint,
        &mut spec.tensors,
        "speech_encoder",
        layers,
        Role::Float16,
    )?;
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.norm_pre",
        "ln_speech",
        Role::Float,
    );
    for (gguf, hf) in [
        ("mm.a.mlp.0", "speech_audio_adapter.mlp_adapter.0"),
        ("mm.a.mlp.1", "speech_audio_adapter.gate_proj"),
        ("mm.a.mlp.2", "speech_audio_adapter.pool_proj"),
        ("mm.a.mlp.3", "speech_audio_adapter.out_proj"),
    ] {
        push_linear(checkpoint, &mut spec.tensors, gguf, hf, Role::Matrix);
    }
    Ok(spec)
}

pub fn voxtral_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let audio = checkpoint
        .config
        .get("audio_config")
        .context("Voxtral config has no `audio_config`")?;
    let mut spec = MmprojSpec::default();
    let (layers, _, _) =
        push_whisper_header(&mut spec, &checkpoint.config, audio, "voxtral", "Voxtral")?;
    spec.metadata.push((
        "clip.audio.projector.stack_factor".into(),
        Value::U32(VOXTRAL_STACK as u32),
    ));
    push_whisper_encoder(
        checkpoint,
        &mut spec.tensors,
        "audio_tower",
        layers,
        Role::Float16,
    )?;
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.mlp.1",
        "multi_modal_projector.linear_1",
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.mlp.2",
        "multi_modal_projector.linear_2",
        Role::Matrix,
    );
    Ok(spec)
}

pub fn glm_asr_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let audio = checkpoint
        .config
        .get("whisper_config")
        .or_else(|| checkpoint.config.get("audio_config"))
        .context("GLM-ASR config has no `whisper_config` or `audio_config`")?;
    let mut spec = MmprojSpec::default();
    let (layers, heads, hidden) =
        push_whisper_header(&mut spec, &checkpoint.config, audio, "glma", "GLM-ASR")?;
    let stack = opt_usize(&checkpoint.config, &["merge_factor"]).unwrap_or_else(|| {
        let ffn = opt_usize(audio, &["intermediate_size", "encoder_ffn_dim"]).unwrap_or(hidden);
        (ffn / hidden).max(1)
    });
    spec.metadata.push((
        "clip.audio.projector.stack_factor".into(),
        Value::U32(stack as u32),
    ));

    if checkpoint.contains("audio_encoder.whisper.conv1.weight") {
        // Original zai-org GLM-ASR layout matching llama.cpp's GlmASRWhisperEncoderModel.
        push_whisper_encoder(
            checkpoint,
            &mut spec.tensors,
            "audio_encoder.whisper",
            layers,
            Role::Float16,
        )?;
        if checkpoint.contains("audio_encoder.layer_norm.weight") {
            push_linear(
                checkpoint,
                &mut spec.tensors,
                "mm.a.norm_pre",
                "audio_encoder.layer_norm",
                Role::Float,
            );
        }
        push_linear(
            checkpoint,
            &mut spec.tensors,
            "mm.a.mlp.1",
            "audio_encoder.adapting.0",
            Role::Matrix,
        );
        push_linear(
            checkpoint,
            &mut spec.tensors,
            "mm.a.mlp.2",
            "audio_encoder.adapting.2",
            Role::Matrix,
        );
        let bos_eos = "audio_encoder.audio_bos_eos_token.weight";
        if checkpoint.contains(bos_eos) {
            spec.tensors.push(MmprojTensor::new(
                "v.boi",
                Source::tensor(bos_eos).row(0),
                Role::Float,
            ));
            spec.tensors.push(MmprojTensor::new(
                "v.eoi",
                Source::tensor(bos_eos).row(1),
                Role::Float,
            ));
        }
    } else {
        // Transformers `GlmAsrForConditionalGeneration` layout matching `glm_asr_bindings`.
        let head_dim = hidden / heads;
        let partial = audio
            .get("rope_parameters")
            .and_then(|r| opt_f64(r, &["partial_rotary_factor"]))
            .or_else(|| opt_f64(audio, &["partial_rotary_factor"]))
            .unwrap_or(DEFAULT_GLM_PARTIAL_ROTARY);
        let rot_dims = (head_dim as f64 * partial) as usize;

        push_whisper_convs(checkpoint, &mut spec.tensors, "audio_tower", Role::Float16)?;
        push_linear(
            checkpoint,
            &mut spec.tensors,
            "mm.a.norm_pre",
            "audio_tower.norm",
            Role::Float,
        );
        for layer in 0..layers {
            let src = format!("audio_tower.layers.{layer}");
            let dst = format!("a.blk.{layer}");
            for (gguf, hf) in [
                ("attn_q", "self_attn.q_proj"),
                ("attn_k", "self_attn.k_proj"),
            ] {
                spec.tensors.push(MmprojTensor::new(
                    format!("{dst}.{gguf}.weight"),
                    Source::tensor(format!("{src}.{hf}.weight"))
                        .partial_rotary_permute(heads, rot_dims),
                    Role::Matrix,
                ));
                let bias = format!("{src}.{hf}.bias");
                if checkpoint.contains(&bias) {
                    spec.tensors.push(MmprojTensor::new(
                        format!("{dst}.{gguf}.bias"),
                        Source::tensor(bias).partial_rotary_permute(heads, rot_dims),
                        Role::Float,
                    ));
                }
            }
            for (gguf, hf, role) in [
                ("ln1", "input_layernorm", Role::Float),
                ("ln2", "post_attention_layernorm", Role::Float),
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
        push_linear(
            checkpoint,
            &mut spec.tensors,
            "mm.a.mlp.1",
            "multi_modal_projector.linear_1",
            Role::Matrix,
        );
        push_linear(
            checkpoint,
            &mut spec.tensors,
            "mm.a.mlp.2",
            "multi_modal_projector.linear_2",
            Role::Matrix,
        );
    }
    Ok(spec)
}
