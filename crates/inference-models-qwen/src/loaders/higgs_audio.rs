use super::*;

use crate::higgs_audio::{
    Config as HiggsAudioConfig, HiggsAudioModel, LM_HEAD, PROJECTOR_HIDDEN, PROJECTOR_KERNEL,
    inputs_processor::{
        AUDIO_BOS, AUDIO_EOS, AUDIO_TOKEN, SAMPLE_RATE, chunk_samples, clip_tokens,
    },
};

const TEXT_LAYER_INDEX_PATTERN: &str = r"^layers\.(\d+)\.";
// a 30 s clip budgets the prompt's audio tokens
const MAX_CLIP_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
const CONV_KERNEL: usize = 3;

/// `MultimodalLoader` for Higgs Audio v3 STT (`HiggsAudio3Model`).
pub struct HiggsAudioLoader;

pub struct HiggsAudioPrefixer;

impl MultimodalPromptPrefixer for HiggsAudioPrefixer {
    // the chat template renders text only; the release's prompt puts the clip after its instruction
    fn prefix_audio(&self, audio_indexes: Vec<usize>, prompt: &str) -> String {
        let clips = format!("{AUDIO_BOS}{AUDIO_TOKEN}{AUDIO_EOS}").repeat(audio_indexes.len());
        format!("{prompt}{clips}")
    }
}

impl HiggsAudioLoader {
    fn text_config(config: &str) -> Result<String> {
        Ok(serde_json::to_string(
            &HiggsAudioConfig::parse(config)?.text(),
        )?)
    }
}

impl MultimodalModelLoader for HiggsAudioLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(HiggsAudioModel::new(
            &HiggsAudioConfig::parse(config)?,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(HiggsAudioConfig::parse(config)?))
    }
    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }
    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }
    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Audio],
            output: vec![SupportedModality::Text],
        })
    }
    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(HiggsAudioPrefixer)
    }
    fn audio_transcriber(&self, _config: &str) -> Option<AudioTranscriber> {
        Some(crate::higgs_audio::transcription::TRANSCRIBER)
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

impl IsqModelLoader for HiggsAudioLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^embed_tokens\.weight$",
            r"^audio_decoder_proj\.text_lm_head\.(weight|bias)$",
        ])
    }

    // anchored to the decoder, which sits at the checkpoint's root: the audio tower has `layers.N.self_attn` too
    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^audio_decoder_proj\.text_lm_head\.(weight|bias)$",
            r"^layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(weight|bias)$",
            r"^layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.(weight|bias)$",
        ])
    }
    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for HiggsAudioLoader {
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
        let cfg = HiggsAudioConfig::parse(config)?;
        let clip = clip_tokens(MAX_CLIP_SAMPLES, chunk_samples(cfg.chunk_size_seconds));
        let seq_len = max_seq_len.min(&ATTENTION_CHUNK_SIZE) + clip * max_num_images.max(&1);
        Ok(max_batch_size * cfg.text_config.num_attention_heads * seq_len * seq_len)
    }
    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal { max_batch_size, .. } = params else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let ac = HiggsAudioConfig::parse(config)?.audio_encoder_config;
        // a 30 s window's attention scores, more than a batch of 4 s chunks takes
        let positions = ac.max_source_positions;
        Ok(max_batch_size * ac.encoder_attention_heads * positions * positions)
    }
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = HiggsAudioConfig::parse(config)?;
        let tc = cfg.text();
        let (embed_pack, head_pack) = super::language_model_pack_factors(
            quantization,
            "embed_tokens.weight",
            &format!("{LM_HEAD}.weight"),
            tc.tie_word_embeddings,
            dtype,
            weight_pack_factor,
        )?;
        let vocab = tc.hidden_size * tc.vocab_size;
        let text = vocab / embed_pack + vocab / head_pack + tc.hidden_size;
        let ac = &cfg.audio_encoder_config;
        let (d, ffn, inner) = (ac.d_model, ac.encoder_ffn_dim, PROJECTOR_HIDDEN);
        let convs = (ac.num_mel_bins * d * CONV_KERNEL + d) + (d * d * CONV_KERNEL + d);
        // q, v and out carry biases, k does not; two layer norms
        let layer = 4 * d * d + 3 * d + 2 * d * ffn + ffn + d + 4 * d;
        let audio = convs + ac.max_source_positions * d + ac.encoder_layers * layer + 2 * d;
        let projector = (d * PROJECTOR_KERNEL + d)
            + (d * inner + inner)
            + (inner * tc.hidden_size + tc.hidden_size);
        Ok((text + audio + projector) * dtype.size_in_bytes())
    }
    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        Qwen3Loader.layer_sizes_in_bytes(
            &Self::text_config(config)?,
            dtype,
            weight_pack_factor,
            matformer_config,
        )
    }
    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(HiggsAudioConfig::parse(config)?
            .text_config
            .num_hidden_layers)
    }
    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Audio])
    }
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Qwen3Loader.model_config(&Self::text_config(config)?)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use inference_nn::audio::whisper::WhisperEncoder;
    use inference_nn::testing::load_synthesized;

    use super::*;
    use crate::higgs_audio::Projector;

    const TINY: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../inference/tests/fixtures/higgs_audio_tiny/config.json"
    );

    // the device map sizes the audio tower, the projector and the embeddings by non_mapped_size_in_bytes
    #[test]
    fn non_mapped_size_counts_the_loaded_audio_tower_and_projector() -> anyhow::Result<()> {
        let config = std::fs::read_to_string(TINY)?;
        let cfg = HiggsAudioConfig::parse(&config)?;
        let (audio, hidden) = (&cfg.audio_encoder_config, cfg.text_config.hidden_size);
        let (_, names) = load_synthesized(&[], HashMap::new(), DType::F32, |vb| {
            WhisperEncoder::new(&audio.encoder(), vb.pp("audio_tower"))?;
            Projector::new(audio.d_model, hidden, vb.pp("projector"))?;
            Ok(())
        })?;
        let text = 2 * cfg.text_config.vocab_size * hidden + hidden;
        let bytes = HiggsAudioLoader.non_mapped_size_in_bytes(
            &config,
            DType::F32,
            inference_quant::PackFactor::ONE,
            None,
            None,
        )?;
        let elements = text + names.values().sum::<usize>();
        assert_eq!(bytes, elements * DType::F32.size_in_bytes());
        Ok(())
    }
}
