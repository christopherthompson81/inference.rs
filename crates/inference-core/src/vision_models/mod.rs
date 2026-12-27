use crate::attention::FlashParams;
use crate::paged_attention::PagedAttentionInputMetadata;
use std::{any::Any, sync::Arc};

use inference_tensor::Tensor;

/// `MultimodalProcessorFactory` per loader, from (model config, processor config, preprocessor config, max edge).
macro_rules! processor_factory {
    ($($loader:ty),+ => |$model_config:pat_param, $processor_config:pat_param, $preprocessor_config:pat_param,
        $max_edge:pat_param| $body:expr) => {
        $(impl $crate::pipeline::MultimodalProcessorFactory for $loader {
            fn get_processor(
                &self,
                $model_config: &str,
                $processor_config: Option<$crate::vision_models::processor_config::ProcessorConfig>,
                $preprocessor_config: $crate::vision_models::preprocessor_config::PreProcessorConfig,
                $max_edge: Option<u32>,
            ) -> anyhow::Result<std::sync::Arc<dyn $crate::pipeline::Processor + Send + Sync>> {
                Ok($body)
            }
        })+
    };
}

#[cfg(feature = "models-deepseek")]
pub(crate) mod bailing_moe_v3_vl;
#[cfg(feature = "models-llama")]
pub(crate) mod cogvlm;
#[cfg(feature = "models-other")]
pub(crate) mod cohere2_vision;
#[cfg(feature = "models-deepseek")]
pub(crate) mod deepseek_ocr;
#[cfg(feature = "models-deepseek")]
pub(crate) mod deepseek_v4;
#[cfg(feature = "models-deepseek")]
pub(crate) mod dots3_note;
#[cfg(feature = "models-qwen")]
pub(crate) mod dots_ocr;
#[cfg(feature = "models-qwen")]
pub(crate) mod fish_realtime;
#[cfg(feature = "models-gemma")]
pub(crate) mod gemma3;
#[cfg(feature = "models-gemma")]
pub(crate) mod gemma3n;
#[cfg(feature = "models-gemma")]
pub(crate) mod gemma4;
#[cfg(feature = "models-deepseek")]
pub(crate) mod glm4v;
#[cfg(feature = "models-deepseek")]
pub(crate) mod glm5_next_vl;
#[cfg(feature = "models-deepseek")]
pub(crate) mod glm5v;
#[cfg(feature = "models-llama")]
pub(crate) mod glm_asr;
#[cfg(feature = "models-ssm")]
pub(crate) mod granite4_vision;
#[cfg(feature = "models-ssm")]
pub(crate) mod granite_speech;
#[cfg(feature = "models-qwen")]
pub(crate) mod higgs_audio;
#[cfg(feature = "models-other")]
pub(crate) mod hunyuan_vl;
#[cfg(feature = "models-deepseek")]
pub(crate) mod hy4_flash_vl;
#[cfg(feature = "models-llama")]
pub(crate) mod idefics2;
#[cfg(feature = "models-llama")]
pub(crate) mod idefics3;
#[cfg(feature = "models-ssm")]
pub(crate) mod inkling2;
#[cfg(feature = "models-qwen")]
pub(crate) mod internvl;
#[cfg(feature = "models-llama")]
pub(crate) mod janus_pro;
#[cfg(feature = "models-deepseek")]
pub(crate) mod kimi_k3;
#[cfg(feature = "models-deepseek")]
pub(crate) mod kimi_vl;
#[cfg(feature = "models-ssm")]
pub(crate) mod lfm2_audio;
#[cfg(feature = "models-ssm")]
pub(crate) mod lfm2_vl;
#[cfg(feature = "models-ssm")]
pub(crate) mod lfm3_vl;
#[cfg(feature = "models-qwen")]
pub(crate) mod lighton_ocr;
#[cfg(feature = "models-llama")]
pub(crate) mod llama4;
#[cfg(feature = "models-llama")]
pub(crate) mod llava;
#[cfg(feature = "models-qwen")]
pub(crate) mod mage_vl;
#[cfg(feature = "models-gemma")]
pub(crate) mod meralion2;
#[cfg(feature = "models-other")]
pub(crate) mod mimo_v2_mm;
#[cfg(feature = "models-qwen")]
pub(crate) mod minicpm_v;
#[cfg(feature = "models-qwen")]
pub(crate) mod minicpmo;
#[cfg(feature = "models-other")]
pub(crate) mod minimax_m3_vl;
#[cfg(feature = "models-llama")]
pub(crate) mod mistral3;
#[cfg(feature = "models-deepseek")]
pub(crate) mod mistral4;
#[cfg(feature = "models-llama")]
pub(crate) mod mllama;
#[cfg(feature = "models-qwen")]
pub(crate) mod muse_glimmer;
#[cfg(feature = "models-qwen")]
pub(crate) mod muse_spark;
#[cfg(feature = "models-deepseek")]
pub(crate) mod nemochonk;
#[cfg(feature = "models-ssm")]
pub(crate) mod nemotron_omni;
#[cfg(feature = "models-ssm")]
pub(crate) mod nemotron_transcribe;
#[cfg(feature = "models-other")]
pub(crate) mod paddleocr_vl;
#[cfg(feature = "models-phi")]
pub(crate) mod phi3;
#[cfg(feature = "models-phi")]
pub(crate) mod phi4;
#[cfg(feature = "models-phi")]
pub(crate) mod phi4_vision;
#[cfg(feature = "models-qwen")]
pub(crate) mod qwen2_5_omni;
#[cfg(feature = "models-qwen")]
pub(crate) mod qwen2_audio;
#[cfg(feature = "models-qwen")]
pub(crate) mod qwen2vl;
#[cfg(feature = "models-qwen")]
pub(crate) mod qwen3_asr;
#[cfg(feature = "models-qwen")]
pub(crate) mod qwen3_omni;
#[cfg(feature = "models-qwen")]
pub(crate) mod qwen3_vl;
#[cfg(feature = "models-llama")]
pub(crate) mod sarashina2_vision;
#[cfg(feature = "models-qwen")]
pub(crate) mod sensenova_u1;
#[cfg(feature = "models-other")]
pub(crate) mod step3p7;
#[cfg(feature = "models-llama")]
pub(crate) mod ultravox;
#[cfg(feature = "models-qwen")]
pub(crate) mod vibevoice_asr;
#[cfg(feature = "models-llama")]
pub(crate) mod voxtral;
#[cfg(feature = "models-llama")]
pub(crate) mod voxtral_chat;
#[cfg(feature = "models-deepseek")]
pub(crate) mod youtu_vl;

#[cfg(all(
    test,
    feature = "models-gemma",
    feature = "models-llama",
    feature = "models-other",
    feature = "models-phi",
    feature = "models-ssm"
))]
mod image_processor_tests;
pub(crate) mod media_host;
pub(crate) use inference_nn::media_inputs::{preprocessor_config, processor_config};

use crate::gdn::RecurrentBatchKind;

pub struct ModelInputs {
    pub input_ids: Tensor,
    pub seqlen_offsets: Vec<usize>,
    pub context_lens: Vec<(usize, usize)>,
    pub position_ids: Vec<usize>,
    pub pixel_values: Option<Tensor>,
    pub model_specific_args: Box<dyn Any>,
    pub paged_attn_meta: Option<PagedAttentionInputMetadata>,
    pub flash_meta: FlashParams,
    pub recurrent_batch_kind: RecurrentBatchKind,
    pub adapter_leases: Arc<[Option<crate::AdapterLease>]>,
    pub token_window: Option<crate::model::TokenWindow>,
}

pub(crate) fn adapter_leases(
    input_seqs: &[&mut crate::sequence::Sequence],
    seq_indices: &[usize],
) -> Arc<[Option<crate::AdapterLease>]> {
    seq_indices
        .iter()
        .map(|&index| input_seqs[index].adapter_lease().cloned())
        .collect::<Vec<_>>()
        .into()
}
