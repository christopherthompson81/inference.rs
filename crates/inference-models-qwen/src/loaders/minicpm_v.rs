use super::{
    qwen3_5::{
        MULTIMODAL_EMBEDDING_NAMES, StackTower, decoder_layer_elems, embedding_and_head_elems,
        flash_next_promoted_regexes, isq_layer_regexes, isq_layer_regexes_moqe, layer_extra_elems,
        mtp_head_elems, mtp_head_expert_weights, prompt_activation_bytes_per_token, qwen3_5_stack,
        skipped_tensor_bytes, with_qsa_layers,
    },
    *,
};
use crate::minicpm_v::{MiniCpmVConfig, MiniCpmVModel};

/// `MultimodalLoader` for MiniCPM-V 4.6 and 4.7 and MiniCPM-OCR 1.0 (`MiniCPMV4_6ForConditionalGeneration`,
/// `MiniCPMV4_7ForConditionalGeneration`, `MiniCPMOcrForConditionalGeneration`).
pub struct MiniCpmVLoader;

struct MiniCpmVPrefixer;

const MAX_VIDEO_FRAMES: usize = 128;

// the chat template places the images
impl MultimodalPromptPrefixer for MiniCpmVPrefixer {}

fn parse_config(config: &str) -> Result<MiniCpmVConfig> {
    let cfg = MiniCpmVConfig::from_json(config)?;
    cfg.text_config.check_experts(cfg.text_config.is_moe())?;
    Ok(cfg)
}

impl StackTower for MiniCpmVConfig {
    fn weight_elems(&self) -> usize {
        self.tower_elems()
    }

    fn mapped_act_elems(&self, params: &AutoDeviceMapParams) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_seq_len,
            max_batch_size,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let tokens = *max_seq_len.min(&ATTENTION_CHUNK_SIZE);
        Ok(max_batch_size * self.text_config.num_attention_heads * tokens * tokens)
    }

    // images are encoded one at a time
    fn act_elems(&self, _params: &AutoDeviceMapParams) -> Result<usize> {
        Ok(self.tower_act_elems())
    }
}

impl MultimodalModelLoader for MiniCpmVLoader {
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
        Ok(Box::new(MiniCpmVModel::new(
            &parse_config(config)?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(parse_config(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_encoder_cache(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(MiniCpmVPrefixer)
    }

    fn video_frame_sampling(
        &self,
        _config: &str,
        _processor: &PreProcessorConfig,
    ) -> VideoFrameSampling {
        VideoFrameSampling::Seconds {
            max_frames: MAX_VIDEO_FRAMES,
        }
    }

    fn modalities(&self, config: &str) -> Result<Modalities> {
        let mut input = vec![SupportedModality::Text, SupportedModality::Vision];
        if parse_config(config)?.video_token().is_some() {
            input.push(SupportedModality::Video);
        }
        Ok(Modalities {
            input,
            output: vec![SupportedModality::Text],
        })
    }
}

qwen3_5_stack!(
    MiniCpmVLoader,
    MiniCpmVConfig,
    parse_config,
    |config: &str| anyhow::Ok(parse_config(config)?.text_config.is_moe())
);
