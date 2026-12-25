use super::*;

use crate::lfm2_audio::{
    Lfm2AudioConfig, Lfm2AudioModel, inputs_processor::AUDIO_TOKEN, speech::CODES,
};

const TEXT_LAYER_INDEX_PATTERN: &str = r"^lfm\.layers\.(\d+)\.";
// the longest clip the encoder's activations are budgeted for, in its frames of 80 ms
const MAX_CLIP_FRAMES: usize = 30 * 1000 / 80;

/// `MultimodalLoader` for LiquidAI's LFM2-Audio and LFM2.5-Audio (`Lfm2AudioForConditionalGeneration`).
pub struct Lfm2AudioLoader;

// a depthformer layer's q, k, v, o and feed-forward weights over its width squared, rounded up
const DEPTH_LAYER_SQUARES: usize = 11;

/// What a chat model that speaks its replies holds beside LFM2 and the tower.
#[derive(inference_json::FromJson)]
struct SpeechSizes {
    codebooks: Option<usize>,
    depthformer: Option<DepthformerSizes>,
    audio_detokenizer: Option<std::path::PathBuf>,
}

#[derive(inference_json::FromJson)]
struct DepthformerSizes {
    layers: usize,
    dim: usize,
}

fn speech_bytes(config: &str, hidden: usize, dtype: DType) -> Result<usize> {
    let SpeechSizes {
        codebooks: Some(codebooks),
        depthformer: Some(DepthformerSizes { layers, dim }),
        audio_detokenizer: Some(mut codec),
    } = serde_json::from_str(config)?
    else {
        return Ok(0);
    };
    let codes = codebooks * CODES * (dim + hidden);
    let weights = codes + codebooks * dim * hidden + layers * DEPTH_LAYER_SQUARES * dim * dim;
    if codec.is_dir() {
        codec.push("model.safetensors");
    }
    let codec = std::fs::metadata(codec)?.len();
    Ok(weights * dtype.size_in_bytes() + usize::try_from(codec)?)
}

pub struct Lfm2AudioPrefixer;

impl MultimodalPromptPrefixer for Lfm2AudioPrefixer {
    // the chat template renders a message's text only
    fn prefix_audio(&self, audio_indexes: Vec<usize>, prompt: &str) -> String {
        format!("{}{prompt}", AUDIO_TOKEN.repeat(audio_indexes.len()))
    }
}

impl Lfm2AudioLoader {
    fn text_config(config: &str) -> Result<String> {
        Ok(serde_json::to_string(
            &Lfm2AudioConfig::from_json(config)?.lfm,
        )?)
    }
}

impl MultimodalModelLoader for Lfm2AudioLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(Lfm2AudioModel::new(
            &Lfm2AudioConfig::from_json(config)?,
            config,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Lfm2AudioConfig::from_json(config)?))
    }
    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }
    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }
    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(Lfm2AudioPrefixer)
    }
    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Audio],
            output: vec![SupportedModality::Text],
        })
    }
    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        layer_indexed_device(
            TEXT_LAYER_INDEX_PATTERN,
            self.num_layers(config)?,
            loading_isq,
        )
    }
}

impl IsqModelLoader for Lfm2AudioLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^lfm\.embed_tokens\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^lfm\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|out_proj)\.weight$",
            r"^lfm\.layers\.(\d+)\.conv\.(in_proj|out_proj)\.weight$",
            r"^lfm\.layers\.(\d+)\.feed_forward\.(w1|w2|w3)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Lfm2AudioLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_seq_len,
            max_batch_size,
            max_num_images,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let cfg = Lfm2AudioConfig::from_json(config)?;
        let seq_len =
            max_seq_len.min(&ATTENTION_CHUNK_SIZE) + MAX_CLIP_FRAMES * max_num_images.max(&1);
        Ok(max_batch_size * cfg.lfm.num_attention_heads * seq_len * seq_len)
    }

    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal { max_batch_size, .. } = params else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let encoder = Lfm2AudioConfig::from_json(config)?.encoder;
        // the first subsampling conv's output, at half the mel's rate and bins, outgrows the attention scores
        let mel_frames = MAX_CLIP_FRAMES * encoder.subsampling_factor;
        let subsampling = encoder.subsampling_conv_channels * mel_frames * encoder.feat_in / 4;
        let attention = encoder.n_heads * MAX_CLIP_FRAMES * 2 * MAX_CLIP_FRAMES;
        Ok(max_batch_size * subsampling.max(attention))
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Lfm2AudioConfig::from_json(config)?;
        let text = &cfg.lfm;
        let (embed_pack, _) = super::language_model_pack_factors(
            quantization,
            "lfm.embed_tokens.weight",
            "lfm.embed_tokens.weight",
            true,
            dtype,
            weight_pack_factor,
        )?;
        let text_bytes = (text.hidden_size * text.vocab_size / embed_pack + text.hidden_size)
            * dtype.size_in_bytes();
        let e = &cfg.encoder;
        let h = e.d_model;
        // two feed-forwards, q/k/v/o and the position projection, the conv module's 2h and h pointwise and depthwise
        let layer = 4 * h * h * e.ff_expansion_factor + 8 * h * h + h * e.conv_kernel_size;
        let channels = e.subsampling_conv_channels;
        let subsampling = 2 * channels * channels + channels * e.feat_in / e.subsampling_factor * h;
        let adapter = (h + text.hidden_size) * text.hidden_size;
        // the tower stays in f32
        let tower = (e.n_layers * layer + subsampling + adapter) * DType::F32.size_in_bytes();
        Ok(text_bytes + tower + speech_bytes(config, text.hidden_size, dtype)?)
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        Lfm2Loader.layer_sizes_in_bytes(
            &Self::text_config(config)?,
            dtype,
            weight_pack_factor,
            matformer_config,
        )
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Lfm2AudioConfig::from_json(config)?.lfm.num_hidden_layers)
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Audio])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Lfm2Loader.model_config(&Self::text_config(config)?)
    }
}
