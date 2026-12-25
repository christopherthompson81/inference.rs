//! A tiny random-weight Nemotron 3.5 Transcribe under NeMo's names: the tiny Omni's Nemotron-H behind a speech encoder
//! and the tiny diarization model.

use std::collections::HashMap;

use inference_tensor::Tensor;
use rand::{SeedableRng, rngs::StdRng};
use serde_json::{Value, json};

use crate::nemotron_omni_tiny::{
    self as omni, HIDDEN, SOUND_TOKENS, near_one, random, text_weights,
};

const DIARIZATION: &str = include_str!("../fixtures/nemotron3_diarization_tiny/config.json");
const AUDIO_TOKEN: &str = "<|audio|>";
const TEXT_NAMES: [(&str, &str); 3] = [
    (
        "language_model.backbone.embeddings",
        "llm.model.embed_tokens",
    ),
    ("language_model.backbone.norm_f", "llm.model.norm"),
    ("language_model.backbone", "llm.model"),
];
const LM_HEAD: (&str, &str) = ("language_model", "llm");
const ENCODER_HIDDEN: usize = 16;
const ENCODER_HEADS: usize = 2;
const ENCODER_FFN: usize = 32;
const ENCODER_LAYERS: usize = 2;
const SUBSAMPLING: usize = 8;
const MEL_BINS: usize = 32;
// the diarization fixture's head
const HEAD_HIDDEN: usize = 8;
const SPEAKERS: usize = 4;
const WEIGHT_SEED: u64 = 0x7472_616e;

type Weights = HashMap<String, Tensor>;

fn config() -> anyhow::Result<Value> {
    Ok(json!({
        "architectures": ["Nemotron3_5TranscribeForConditionalGeneration"],
        "model_type": "nemotron3_5_transcribe",
        "audio_token_id": SOUND_TOKENS[0].1,
        "text_config": omni::config()["llm_config"].take(),
        "audio_config": {
            "asr_config": {
                "hidden_size": ENCODER_HIDDEN,
                "intermediate_size": ENCODER_FFN,
                "num_hidden_layers": ENCODER_LAYERS,
                "num_attention_heads": ENCODER_HEADS,
                "num_mel_bins": MEL_BINS,
                "max_position_embeddings": 512,
                "subsampling_factor": SUBSAMPLING,
                "rope_parameters": {"rope_theta": 10000.0},
            },
            "diarization_config": serde_json::from_str::<Value>(DIARIZATION)?,
        },
    }))
}

fn norm(rng: &mut StdRng, weights: &mut Weights, name: &str, size: usize) -> anyhow::Result<()> {
    weights.insert(format!("{name}.weight"), near_one(rng, &[size])?);
    weights.insert(format!("{name}.bias"), random(rng, &[size])?);
    Ok(())
}

fn linear(
    rng: &mut StdRng,
    weights: &mut Weights,
    name: &str,
    shape: &[usize],
) -> anyhow::Result<()> {
    weights.insert(format!("{name}.weight"), random(rng, shape)?);
    weights.insert(format!("{name}.bias"), random(rng, &shape[..1])?);
    Ok(())
}

fn encoder(
    rng: &mut StdRng,
    weights: &mut Weights,
    root: &str,
    qk_norms: bool,
) -> anyhow::Result<()> {
    let (h, ffn) = (ENCODER_HIDDEN, ENCODER_FFN);
    let embedder = random(rng, &[h, SUBSAMPLING * MEL_BINS])?;
    weights.insert(format!("{root}.pre_encode.proj.weight"), embedder);
    norm(rng, weights, &format!("{root}.embed_norm"), h)?;
    norm(rng, weights, &format!("{root}.final_norm"), h)?;
    for layer in 0..ENCODER_LAYERS {
        let block = format!("{root}.layers.{layer}");
        let qkv = random(rng, &[3 * h, h])?;
        weights.insert(format!("{block}.attn.w_qkv.weight"), qkv);
        for (name, shape) in [
            ("attn.out_proj", [h, h]),
            ("ffn.net.0", [ffn, h]),
            ("ffn.net.3", [h, ffn]),
        ] {
            linear(rng, weights, &format!("{block}.{name}"), &shape)?;
        }
        norm(rng, weights, &format!("{block}.norm1"), h)?;
        norm(rng, weights, &format!("{block}.norm2"), h)?;
        for name in ["attn.q_norm", "attn.k_norm"] {
            if qk_norms {
                norm(rng, weights, &format!("{block}.{name}"), h / ENCODER_HEADS)?;
            }
        }
    }
    Ok(())
}

fn weights() -> anyhow::Result<Weights> {
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut text = HashMap::new();
    text_weights(rng, &mut text)?;
    let mut weights = Weights::new();
    for (name, tensor) in text {
        let renamed = TEXT_NAMES.iter().chain([&LM_HEAD]).find_map(|(from, to)| {
            let rest = name.strip_prefix(from)?;
            Some(format!("{to}{rest}"))
        });
        weights.insert(renamed.expect("a decoder's tensor"), tensor);
    }
    let perception = "perception.encoder";
    encoder(
        rng,
        &mut weights,
        &format!("{perception}.asr_encoder"),
        true,
    )?;
    let diarizer = format!("{perception}.diarization_model");
    encoder(rng, &mut weights, &format!("{diarizer}.encoder"), false)?;
    let head = format!("{diarizer}.sortformer_modules");
    for (name, shape) in [
        ("encoder_proj", vec![HEAD_HIDDEN, ENCODER_HIDDEN]),
        (
            "subpixel_upsample",
            vec![HEAD_HIDDEN * SUBSAMPLING, HEAD_HIDDEN, 3],
        ),
        ("first_hidden_to_hidden", vec![HEAD_HIDDEN, HEAD_HIDDEN]),
        ("single_hidden_to_spks", vec![SPEAKERS, HEAD_HIDDEN]),
    ] {
        linear(rng, &mut weights, &format!("{head}.{name}"), &shape)?;
    }
    let silence = random(rng, &[ENCODER_HIDDEN])?;
    weights.insert(format!("{head}.learnable_sil_emb"), silence);
    norm(
        rng,
        &mut weights,
        &format!("{perception}.asr_norm"),
        ENCODER_HIDDEN,
    )?;
    norm(
        rng,
        &mut weights,
        &format!("{perception}.diar_norm"),
        SPEAKERS,
    )?;
    linear(
        rng,
        &mut weights,
        "perception.proj",
        &[HIDDEN, ENCODER_HIDDEN],
    )?;
    Ok(weights)
}

pub fn tiny_checkpoint() -> anyhow::Result<tempfile::TempDir> {
    let dir = omni::checkpoint()?;
    for file in ["tokenizer.json", "chat_template.jinja"] {
        let path = dir.path().join(file);
        let text = std::fs::read_to_string(&path)?.replace(SOUND_TOKENS[0].0, AUDIO_TOKEN);
        std::fs::write(path, text)?;
    }
    std::fs::write(dir.path().join("config.json"), config()?.to_string())?;
    inference_tensor::safetensors::save(&weights()?, dir.path().join("model.safetensors"))?;
    Ok(dir)
}
