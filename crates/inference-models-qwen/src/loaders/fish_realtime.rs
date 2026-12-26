use super::{
    qwen3_5::{
        MULTIMODAL_EMBEDDING_NAMES, StackTower, decoder_layer_elems, embedding_and_head_elems,
        flash_next_promoted_regexes, isq_layer_regexes, isq_layer_regexes_moqe, layer_extra_elems,
        mtp_head_elems, mtp_head_expert_weights, prompt_activation_bytes_per_token, qwen3_5_stack,
        skipped_tensor_bytes, text_mapped_act_elems, with_qsa_layers,
    },
    *,
};
use crate::fish_realtime::{
    FishRealtimeConfig, FishRealtimeModel, PIECE_BLOCKS,
    inputs_processor::{AUDIO_END, AUDIO_START, AUDIO_TOKEN},
};
use crate::qwen3_asr::{audio::audio_token_count, config::AudioAttention};

/// `MultimodalLoader` for Fish Audio Realtime's thinker (`FishOmniModel` without an audio decoder).
pub struct FishRealtimeLoader;

struct FishRealtimePrefixer;

impl MultimodalPromptPrefixer for FishRealtimePrefixer {
    // the chat template refuses audio items, so the clips go in as text
    fn prefix_audio(&self, audio_indexes: Vec<usize>, prompt: &str) -> String {
        let clips = format!("{AUDIO_START}{AUDIO_TOKEN}{AUDIO_END}").repeat(audio_indexes.len());
        format!("{clips}{prompt}")
    }
}

impl StackTower for FishRealtimeConfig {
    const KIND: NonMappedSubModel = NonMappedSubModel::Audio;

    fn weight_elems(&self) -> usize {
        self.audio_config.weight_elems()
    }

    fn mapped_act_elems(&self, params: &AutoDeviceMapParams) -> Result<usize> {
        text_mapped_act_elems(&self.text_config, params)
    }

    // a piece's first convolution or its attention scores over the kept keys, clips encoded one at a time
    fn act_elems(&self, _params: &AutoDeviceMapParams) -> Result<usize> {
        let audio = &self.audio_config;
        let conv = PIECE_BLOCKS
            * audio.downsample_hidden_size
            * audio.num_mel_bins.div_ceil(2)
            * audio.n_window;
        let kept = match audio.attention {
            AudioAttention::Causal { window, .. } => window,
            AudioAttention::Windows => 0,
        };
        let tokens = PIECE_BLOCKS * audio_token_count(2 * audio.n_window, audio.n_window);
        Ok(conv.max(audio.encoder_attention_heads * tokens * (tokens + kept)))
    }
}

impl MultimodalModelLoader for FishRealtimeLoader {
    fn runtime_config<'a>(
        &self,
        config: &'a str,
        max_model_len: Option<usize>,
    ) -> Result<Cow<'a, str>> {
        super::qwen3_5::runtime_config(config, max_model_len)
    }

    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(FishRealtimeModel::new(
            &FishRealtimeConfig::parse(config)?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(FishRealtimeConfig::parse(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(FishRealtimePrefixer)
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Audio],
            output: vec![SupportedModality::Text],
        })
    }
}

qwen3_5_stack!(
    FishRealtimeLoader,
    FishRealtimeConfig,
    FishRealtimeConfig::parse,
    |config: &str| anyhow::Ok(FishRealtimeConfig::parse(config)?.text_config.is_moe())
);
