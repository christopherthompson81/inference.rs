//! LFM2-Audio from llama.cpp's GGUF pair: an `lfm2` text GGUF beside an `lfm2a` projector holding NeMo's FastConformer
//! and the MLP into LFM2.

use std::collections::HashMap;

use anyhow::{Context, Result};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::json;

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

pub fn build_lfm2_audio_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let text = build_normal_bindings(
        archive,
        &NormalLoaderType::Lfm2,
        CanonicalGgufArchitecture::Lfm2,
    )?;
    build_from_parts(&TensorInventory::from_archive(archive), &text)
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
    let shapes = archive
        .tensors()
        .iter()
        .map(|(name, info)| (name.clone(), info.shape().to_vec()))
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
    use inference_quant::GgufTensorBinding;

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
}
