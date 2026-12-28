pub use crate::model::MultimodalModel;
use std::borrow::Cow;
use std::fmt::Debug;
use std::sync::Arc;

use anyhow::Result;
use inference_quant::ShardedVarBuilder;
use inference_quant::log::once_log_debug;
use inference_tensor::DType;

use regex::Regex;

use super::{
    AutoDeviceMapQuantization, DeviceMappedModelLoader, NonMappedSubModel, NormalLoadingMetadata,
};

use crate::device_map::DeviceMapper;
use crate::matformer::MatformerSliceConfig;
use crate::paged_attention::{AttentionImplementation, ModelConfigLike};
use crate::pipeline::isq::IsqModelLoader;
use crate::pipeline::loaders::AutoDeviceMapParams;
use crate::pipeline::{Modalities, MultimodalPromptPrefixer, Processor};
use crate::utils::varbuilder_utils::DeviceForLoadTensor;
use crate::vision_models::preprocessor_config::PreProcessorConfig;
use crate::vision_models::processor_config::ProcessorConfig;

pub use inference_nn::loaders::MultimodalModelLoader;

/// The chat-template half of a multimodal loader, which stays with the engine's `Processor`.
pub(crate) trait MultimodalProcessorFactory {
    fn get_processor(
        &self,
        model_config: &str,
        processor_config: Option<ProcessorConfig>,
        preprocessor_config: PreProcessorConfig,
        max_edge: Option<u32>,
    ) -> Result<Arc<dyn Processor + Send + Sync>>;
}

pub use inference_nn::loaders::MultimodalLoaderType;

// Expands `loader()` and `get_processor()` from the architecture table in `inference_nn::loaders`.
macro_rules! multimodal_loader_dispatch {
    ($($variant:ident {
        cli: $cli:tt $(| $cli_alias:tt)*,
        hf: $hf:literal $(| $hf_alias:literal)*,
        loader: $loader:ident
        $(, feature: $feature:literal)? $(,)?
    }),* $(,)?) => {
        pub(crate) trait MultimodalLoaderTypeExt {
            fn loader(&self) -> Result<Box<dyn MultimodalModelLoader>>;

            fn get_processor(
                &self,
                model_config: &str,
                processor_config: Option<ProcessorConfig>,
                preprocessor_config: PreProcessorConfig,
                max_edge: Option<u32>,
            ) -> Result<Arc<dyn Processor + Send + Sync>>;
        }

        impl MultimodalLoaderTypeExt for MultimodalLoaderType {
            fn loader(&self) -> Result<Box<dyn MultimodalModelLoader>> {
                if self.is_unproven_on_published_weights() {
                    super::warn_unproven_weights(self);
                }
                match self {
                    $(
                        $(#[cfg(feature = $feature)])?
                        Self::$variant => Ok($loader::boxed()),
                        $(
                            #[cfg(not(feature = $feature))]
                            Self::$variant => anyhow::bail!(
                                "architecture `{}` is not built in; enable the `{}` feature",
                                $cli,
                                $feature
                            ),
                        )?
                    )*
                }
            }

            #[cfg_attr(
                not(any(
                    feature = "models-deepseek",
                    feature = "models-gemma",
                    feature = "models-llama",
                    feature = "models-other",
                    feature = "models-phi",
                    feature = "models-qwen",
                    feature = "models-ssm"
                )),
                allow(unused_variables)
            )]
            fn get_processor(
                &self,
                model_config: &str,
                processor_config: Option<ProcessorConfig>,
                preprocessor_config: PreProcessorConfig,
                max_edge: Option<u32>,
            ) -> Result<Arc<dyn Processor + Send + Sync>> {
                match self {
                    $(
                        $(#[cfg(feature = $feature)])?
                        Self::$variant => anyhow::Context::with_context(
                            $loader.get_processor(
                                model_config,
                                processor_config,
                                preprocessor_config,
                                max_edge,
                            ),
                            || format!("reading the configs of a `{self}` model"),
                        ),
                        $(
                            #[cfg(not(feature = $feature))]
                            Self::$variant => anyhow::bail!(
                                "architecture `{}` is not built in; enable the `{}` feature",
                                $cli,
                                $feature
                            ),
                        )?
                    )*
                }
            }
        }
    };
}

inference_nn::multimodal_loader_table!(multimodal_loader_dispatch);

mod auto;
pub use auto::*;
#[cfg(feature = "models-deepseek")]
pub use inference_models_deepseek::loaders::{
    BailingMoeV3VlLoader, DeepSeekV4VlLoader, DeepseekOcrLoader, Dots3NoteMmLoader, Glm4vLoader,
    Glm4vMoeLoader, Glm5NextVlLoader, Glm5vLoader, Hy4FlashVlLoader, KimiK3VlLoader, KimiK25Loader,
    KimiVlLoader, MistralSmall4Loader, NemoChonkVlLoader, YoutuVlLoader,
};
#[cfg(feature = "models-gemma")]
pub use inference_models_gemma::loaders::{
    DiffusionGemmaLoader, Gemma3Loader, Gemma3nLoader, Gemma4Loader, MERaLiON2Loader,
};
#[cfg(feature = "models-llama")]
pub use inference_models_llama::loaders::{
    CogVlmLoader, GlmAsrLoader, Idefics2Loader, Idefics3Loader, JanusProLoader, LLaVALoader,
    LLaVANextLoader, Mistral3Loader, Sarashina2VisionLoader, UltravoxLoader, VLlama4Loader,
    VLlamaLoader, VoxtralChatLoader, VoxtralLoader,
};
#[cfg(feature = "models-other")]
pub use inference_models_other::loaders::{
    Cohere2VisionLoader, HunYuanVLLoader, MimoV2MmLoader, MinimaxM3VlLoader, PaddleOcrVlLoader,
    Step3VlLoader, Step3p7Loader,
};
#[cfg(feature = "models-phi")]
pub use inference_models_phi::loaders::{Phi3VLoader, Phi4MMLoader, Phi4VisionLoader};
#[cfg(feature = "models-qwen")]
pub use inference_models_qwen::loaders::{
    AudioFlamingo3Loader, DotsOcrLoader, Exaone4_5Loader, FishRealtimeLoader, HiggsAudioLoader,
    InternVlLoader, LightOnOcrLoader, MageVlLoader, MiniCpmOLoader, MiniCpmVLoader,
    MuseGlimmerLoader, MuseSparkLoader, Qwen2_5OmniLoader, Qwen2_5VLLoader, Qwen2AudioLoader,
    Qwen2VLLoader, Qwen3_5Loader, Qwen3_5MoeLoader, Qwen3AsrLoader, Qwen3OmniMoeLoader,
    Qwen3VLLoader, Qwen3VLMoELoader, SenseNovaU1Loader, VibeVoiceAsrLoader,
};
#[cfg(feature = "models-ssm")]
pub use inference_models_ssm::loaders::{
    Granite4VisionLoader, GraniteSpeechLoader, Inkling2VlLoader, Lfm2AudioLoader, Lfm2VlLoader,
    Lfm3VlLoader, NemotronOmniLoader, NemotronTranscribeLoader,
};

#[cfg(all(
    test,
    feature = "models-deepseek",
    feature = "models-gemma",
    feature = "models-llama",
    feature = "models-other",
    feature = "models-phi",
    feature = "models-qwen",
    feature = "models-ssm"
))]
mod tests;
