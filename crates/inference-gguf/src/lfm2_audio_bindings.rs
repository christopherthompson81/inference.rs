//! LFM2-Audio from llama.cpp's GGUF pair: an `lfm2` text GGUF beside an `lfm2a` projector holding NeMo's FastConformer
//! and the MLP into LFM2. LiquidAI's LFM2.5-Audio repositories add what speaks: a `vocoder` file with the depthformer
//! and the audio embeddings, and a `tokenizer` file with the detokenizer.

use std::collections::HashMap;

use anyhow::{Context, Result};
use inference_nn::loaders::{AUDIO_DETOKENIZER_KEY, NormalLoaderType};
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::{Value as JsonValue, json};

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required_linear, map_usize, validate_architecture, validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    parakeet_audio_bindings::bind_encoder,
};

pub const PROJECTOR: &str = "lfm2a";
pub const TEXT_ARCHITECTURE: &str = "lfm2";
const FAMILY: &str = "LFM2-Audio";
const ENCODER: &str = "conformer";
const ADAPTER: &str = "audio_adapter.model";
// the adapter's modules that hold weights: a LayerNorm and two linears
const ADAPTER_LAYERS: [usize; 3] = [0, 1, 3];
const FIRST_CONV: &str = "a.conv1d.0.weight";
const DEPTHWISE: &str = "a.blk.0.conv_dw.weight";
const FEED_FORWARD: &str = "a.blk.0.ffn_up.weight";
// what llama.cpp's graph and features assume and no key records
const SUBSAMPLING_FACTOR: usize = 8;
const SAMPLE_RATE: usize = 16_000;
const N_FFT: usize = 512;
const WINDOW_SECONDS: f64 = 0.025;
const STRIDE_SECONDS: f64 = 0.01;

/// What the names of the `vocoder` and `tokenizer` files get in the merged archive; both share some with the text GGUF.
pub const VOCODER_PREFIX: &str = "vocoder.";
pub const DETOKENIZER_PREFIX: &str = "audio_detokenizer.";
const DEPTH_LINEAR: &str = "vocoder.depth_linear.weight";
const CODE_EMBEDDINGS: &str = "vocoder.emb.emb.weight";
const DEPTH_EMBEDDINGS: &str = "vocoder.depth_embeddings.";
const DETOKENIZER_HEAD: &str = "audio_detokenizer.dense_2.weight";
const DETOKENIZER_CONV: &str = "shortconv.conv";
// the checkpoint's names against the `vocoder` file's
const DEPTH_ATTENTION: (&str, &str) = (".bounded_attention.", ".attention.");
// the detokenizer's modules, llama.cpp's LFM2 name first
const DETOKENIZER_LAYER: [(&str, &str); 14] = [
    ("attn_norm", "operator_norm"),
    ("ffn_norm", "ffn_norm"),
    ("ffn_gate", "feed_forward.w1"),
    ("ffn_down", "feed_forward.w2"),
    ("ffn_up", "feed_forward.w3"),
    (DETOKENIZER_CONV, "conv.conv"),
    ("shortconv.in_proj", "conv.in_proj"),
    ("shortconv.out_proj", "conv.out_proj"),
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_output", "self_attn.out_proj"),
    ("attn_q_norm", "self_attn.q_layernorm"),
    ("attn_k_norm", "self_attn.k_layernorm"),
];
const DETOKENIZER_ENDS: [(&str, &str); 3] = [
    ("token_embd_norm.weight", "lfm.embedding_norm.weight"),
    ("dense_2.weight", "lin.weight"),
    ("dense_2.bias", "lin.bias"),
];
// how the published configs interleave a reply, which no key records
const INTERLEAVED_TEXT: usize = 6;
const INTERLEAVED_AUDIO: usize = 12;

pub fn build_lfm2_audio_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let text = build_normal_bindings(
        archive,
        &NormalLoaderType::Lfm2,
        CanonicalGgufArchitecture::Lfm2,
    )?;
    let mut bindings = build_from_parts(&TensorInventory::from_archive(archive), &text)?;
    if speaks(archive) {
        bind_speech(&tensor_shapes(archive), &mut bindings)?;
    }
    Ok(bindings)
}

fn speaks(archive: &GgufArchive) -> bool {
    [DEPTH_LINEAR, DETOKENIZER_HEAD]
        .iter()
        .all(|name| archive.contains_tensor(name))
}

fn tensor_shapes(archive: &GgufArchive) -> HashMap<String, Vec<usize>> {
    archive
        .tensors()
        .iter()
        .map(|(name, info)| (name.clone(), info.shape().to_vec()))
        .collect()
}

fn bind_speech(shapes: &HashMap<String, Vec<usize>>, bindings: &mut GgufBindingMap) -> Result<()> {
    let mut bind = |native: String, binding| bindings.insert(native, binding);
    for (stored, shape) in shapes {
        if stored == CODE_EMBEDDINGS {
            let native = format!("{DETOKENIZER_PREFIX}emb.emb.weight");
            bind(native, GgufTensorBinding::tensor(stored));
        } else if let Some(name) = stored.strip_prefix(VOCODER_PREFIX) {
            let native = name.replace(DEPTH_ATTENTION.1, DEPTH_ATTENTION.0);
            bind(native, GgufTensorBinding::tensor(stored));
        } else if let Some(name) = stored.strip_prefix(DETOKENIZER_PREFIX) {
            let mut binding = GgufTensorBinding::tensor(stored);
            let native = if let Some((_, native)) =
                DETOKENIZER_ENDS.iter().find(|(role, _)| *role == name)
            {
                (*native).to_string()
            } else {
                let Some((layer, module)) = name
                    .strip_prefix("blk.")
                    .and_then(|name| name.strip_suffix(".weight")?.split_once('.'))
                else {
                    continue;
                };
                let (role, native) = DETOKENIZER_LAYER
                    .iter()
                    .find(|(role, _)| *role == module)
                    .with_context(|| format!("{FAMILY}'s detokenizer has an unknown `{name}`"))?;
                if *role == DETOKENIZER_CONV {
                    binding = binding.reshape(vec![shape[0], 1, shape[1]]);
                }
                format!("lfm.layers.{layer}.{native}.weight")
            };
            bind(format!("{DETOKENIZER_PREFIX}{native}"), binding);
        }
    }
    Ok(())
}

/// `config` with what the `vocoder` and `tokenizer` files say of the speech, where the archive has both.
pub fn with_speech_config(archive: &GgufArchive, config: &str) -> Result<String> {
    if !speaks(archive) {
        return Ok(config.to_string());
    }
    let mut config: JsonValue = serde_json::from_str(config)?;
    let fields = config
        .as_object_mut()
        .context("the model config is not a JSON object")?;
    let speech = speech_config(archive.metadata(), &tensor_shapes(archive))?;
    for (key, value) in speech {
        fields.entry(key).or_insert(value);
    }
    Ok(config.to_string())
}

fn speech_config(
    metadata: &HashMap<String, Value>,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<serde_json::Map<String, JsonValue>> {
    let own_metadata = metadata
        .iter()
        .filter_map(|(key, value)| {
            Some((key.strip_prefix(DETOKENIZER_PREFIX)?.into(), value.clone()))
        })
        .chain([(
            "general.architecture".to_string(),
            Value::String(TEXT_ARCHITECTURE.to_string()),
        )])
        .collect::<HashMap<String, Value>>();
    let own_tensors = shapes
        .keys()
        .filter_map(|name| Some(name.strip_prefix(DETOKENIZER_PREFIX)?.to_string()))
        .collect::<Vec<_>>();
    let mut detokenizer =
        synthesize_normal_config_value(&NormalLoaderType::Lfm2, &own_metadata, &own_tensors)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    detokenizer["sliding_window"] =
        map_usize(&own_metadata, "lfm2.attention.sliding_window")?.into();
    detokenizer["output_size"] = shapes[DETOKENIZER_HEAD][0].into();
    let codebooks = shapes
        .keys()
        .filter(|name| name.starts_with(DEPTH_EMBEDDINGS) && name.ends_with(".embedding.weight"))
        .count();
    let depthformer = json!({
        "layers": map_usize(metadata, &format!("{VOCODER_PREFIX}depthformer_n_layer"))?,
        "dim": map_usize(metadata, &format!("{VOCODER_PREFIX}depthformer_n_embd"))?,
    });
    Ok(serde_json::Map::from_iter([
        ("codebooks".to_string(), codebooks.into()),
        ("depthformer".to_string(), depthformer),
        ("interleaved_n_text".to_string(), INTERLEAVED_TEXT.into()),
        ("interleaved_n_audio".to_string(), INTERLEAVED_AUDIO.into()),
        (AUDIO_DETOKENIZER_KEY.to_string(), detokenizer),
    ]))
}

fn build_from_parts(
    inventory: &TensorInventory<'_>,
    text: &GgufBindingMap,
) -> Result<GgufBindingMap> {
    let mut bindings = text
        .iter()
        .filter_map(|(native, binding)| {
            let native = native.strip_prefix("model.")?;
            Some((format!("lfm.{native}"), binding.clone()))
        })
        .collect::<GgufBindingMap>();
    bind_encoder(inventory, &mut bindings, ENCODER)?;
    for layer in ADAPTER_LAYERS {
        bind_required_linear(
            inventory,
            &mut bindings,
            &format!("{ADAPTER}.{layer}"),
            &format!("mm.a.mlp.{layer}"),
        )?;
    }
    Ok(bindings)
}

/// The projector GGUF's FastConformer under LFM2-Audio's names, added to `bindings` (d1-omni's projector carries it).
pub fn bind_lfm2_audio_encoder(archive: &GgufArchive, bindings: &mut GgufBindingMap) -> Result<()> {
    bind_encoder(&TensorInventory::from_archive(archive), bindings, ENCODER)
}

/// The published config's sections, from the merged text and projector GGUFs.
pub fn synthesize_lfm2_audio_config(archive: &GgufArchive) -> Result<String> {
    let shapes = tensor_shapes(archive)
        .into_iter()
        .filter(|(name, _)| {
            !name.starts_with(VOCODER_PREFIX) && !name.starts_with(DETOKENIZER_PREFIX)
        })
        .collect();
    lfm2_audio_config(archive.metadata(), &shapes)
}

fn lfm2_audio_config(
    metadata: &HashMap<String, Value>,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<String> {
    let tensor_names = shapes.keys().cloned().collect::<Vec<_>>();
    let text = synthesize_normal_config_value(&NormalLoaderType::Lfm2, metadata, &tensor_names)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let shape = |name: &str| {
        shapes
            .get(name)
            .filter(|shape| !shape.is_empty())
            .with_context(|| format!("{FAMILY} projector has no `{name}`"))
    };
    let width = map_usize(metadata, "clip.audio.embedding_length")?;
    let mels = map_usize(metadata, "clip.audio.num_mel_bins")?;
    let depthwise = shape(DEPTHWISE)?;
    let config = json!({
        "architectures": ["Lfm2AudioForConditionalGeneration"],
        "preprocessor": {
            "sample_rate": SAMPLE_RATE,
            "normalize": "per_feature",
            "window_size": WINDOW_SECONDS,
            "window_stride": STRIDE_SECONDS,
            "features": mels,
            "n_fft": N_FFT,
        },
        "encoder": {
            "feat_in": mels,
            "n_layers": map_usize(metadata, "clip.audio.block_count")?,
            "d_model": width,
            "n_heads": map_usize(metadata, "clip.audio.attention.head_count")?,
            // the published file's `clip.audio.feed_forward_length` is the model width
            "ff_expansion_factor": shape(FEED_FORWARD)?[0] / width,
            "subsampling": "dw_striding",
            "subsampling_factor": SUBSAMPLING_FACTOR,
            "subsampling_conv_channels": shape(FIRST_CONV)?[0],
            "self_attention_model": "rel_pos",
            "conv_kernel_size": depthwise[depthwise.len() - 1],
            "conv_norm_type": "batch_norm",
            "xscaling": false,
        },
        "lfm": text,
    });
    Ok(config.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    // the published pair's names and shapes, one block of each
    fn projector() -> HashMap<String, Vec<usize>> {
        let mut shapes = HashMap::from([
            (FIRST_CONV.to_string(), vec![256, 1, 3, 3]),
            ("a.conv1d.0.bias".to_string(), vec![256, 1, 1]),
            ("a.pre_encode.out.weight".to_string(), vec![512, 4096]),
            (DEPTHWISE.to_string(), vec![512, 9]),
            ("a.blk.0.conv_pw1.weight".to_string(), vec![1024, 512]),
            (FEED_FORWARD.to_string(), vec![2048, 512]),
        ]);
        for (layer, weight) in [(0, vec![512]), (1, vec![2048, 512]), (3, vec![2048, 2048])] {
            shapes.insert(format!("mm.a.mlp.{layer}.bias"), vec![weight[0]]);
            shapes.insert(format!("mm.a.mlp.{layer}.weight"), weight);
        }
        shapes
    }

    #[test]
    fn the_published_pair_binds_to_the_checkpoint_names() {
        let shapes = projector();
        let inventory = TensorInventory::new(
            shapes
                .iter()
                .map(|(name, shape)| (name.as_str(), shape.as_slice())),
        );
        let text = GgufBindingMap::new().with_binding(
            "model.embed_tokens.weight",
            GgufTensorBinding::tensor("token_embd.weight"),
        );
        let bindings = build_from_parts(&inventory, &text).unwrap();
        assert_eq!(
            bindings.get("lfm.embed_tokens.weight"),
            Some(&GgufTensorBinding::tensor("token_embd.weight"))
        );
        assert_eq!(
            bindings.get("conformer.layers.0.conv.depthwise_conv.weight"),
            Some(&GgufTensorBinding::tensor(DEPTHWISE).reshape(vec![512, 1, 9]))
        );
        assert_eq!(
            bindings.get("conformer.subsampling.layers.0.bias"),
            Some(&GgufTensorBinding::tensor("a.conv1d.0.bias").reshape(vec![256]))
        );
        assert_eq!(
            bindings.get("audio_adapter.model.3.weight"),
            Some(&GgufTensorBinding::tensor("mm.a.mlp.3.weight"))
        );
        // linears 1 and 2 of a Parakeet projector are not this one's
        assert_eq!(bindings.iter().count(), 1 + shapes.len());
    }

    // the published `vocoder` and `tokenizer` files' names and shapes, one layer of each kind
    #[test]
    fn the_files_that_speak_bind_to_the_checkpoint_names() {
        let shapes = HashMap::from(
            [
                (
                    "vocoder.audio_embedding.embedding.weight",
                    vec![16392, 2048],
                ),
                ("vocoder.depth_linear.weight", vec![8192, 2048]),
                (
                    "vocoder.depth_embeddings.0.embedding.weight",
                    vec![2049, 1024],
                ),
                (
                    "vocoder.depthformer.layers.0.operator.attention.q_layernorm.weight",
                    vec![32],
                ),
                ("vocoder.emb.emb.weight", vec![16384, 512]),
                ("vocoder.istft.window", vec![1280]),
                ("audio_detokenizer.token_embd.weight", vec![65536, 512]),
                ("audio_detokenizer.token_embd_norm.weight", vec![512]),
                (
                    "audio_detokenizer.blk.0.shortconv.conv.weight",
                    vec![512, 3],
                ),
                ("audio_detokenizer.blk.2.attn_q.weight", vec![512, 512]),
                ("audio_detokenizer.dense_2.weight", vec![1282, 512]),
                ("audio_detokenizer.dense_2.bias", vec![1282]),
            ]
            .map(|(name, shape)| (name.to_string(), shape)),
        );
        let mut bindings = GgufBindingMap::new();
        bind_speech(&shapes, &mut bindings).unwrap();
        let from = |native: &str| bindings.get(native).cloned();
        for (native, stored) in [
            (
                "audio_embedding.embedding.weight",
                "vocoder.audio_embedding.embedding.weight",
            ),
            ("depth_linear.weight", "vocoder.depth_linear.weight"),
            (
                "depthformer.layers.0.operator.bounded_attention.q_layernorm.weight",
                "vocoder.depthformer.layers.0.operator.attention.q_layernorm.weight",
            ),
            ("audio_detokenizer.emb.emb.weight", "vocoder.emb.emb.weight"),
            (
                "audio_detokenizer.lfm.embedding_norm.weight",
                "audio_detokenizer.token_embd_norm.weight",
            ),
            (
                "audio_detokenizer.lfm.layers.2.self_attn.q_proj.weight",
                "audio_detokenizer.blk.2.attn_q.weight",
            ),
            (
                "audio_detokenizer.lin.bias",
                "audio_detokenizer.dense_2.bias",
            ),
        ] {
            assert_eq!(
                from(native),
                Some(GgufTensorBinding::tensor(stored)),
                "{native}"
            );
        }
        assert_eq!(
            from("audio_detokenizer.lfm.layers.0.conv.conv.weight"),
            Some(
                GgufTensorBinding::tensor("audio_detokenizer.blk.0.shortconv.conv.weight")
                    .reshape(vec![512, 1, 3])
            )
        );
        let unknown = HashMap::from([(
            "audio_detokenizer.blk.0.ffn_extra.weight".to_string(),
            vec![512],
        )]);
        assert!(bind_speech(&unknown, &mut GgufBindingMap::new()).is_err());
    }
}
