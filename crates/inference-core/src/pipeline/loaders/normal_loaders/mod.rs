pub use crate::model::{NormalLoadingMetadata, NormalModel};
use std::{borrow::Cow, fmt::Debug};

use crate::matformer::MatformerSliceConfig;

use crate::{
    paged_attention::{AttentionImplementation, ModelConfigLike},
    pipeline::isq::IsqModelLoader,
};
use anyhow::Result;
use inference_quant::log::once_log_debug;
use inference_tensor::DType;

use inference_quant::ShardedVarBuilder;

use regex::Regex;

use super::{AutoDeviceMapParams, AutoDeviceMapQuantization, DeviceMappedModelLoader};

pub use inference_nn::loaders::NormalModelLoader;

pub use inference_nn::loaders::NormalLoaderType;

// Expands `loader()` from the architecture table in `inference_nn::loaders`.
macro_rules! normal_loader_dispatch {
    ($($variant:ident {
        cli: $cli:tt,
        hf: $hf:literal $(| $hf_alias:literal)*,
        model_type: $model_type:literal $(| $model_type_alias:literal)*,
        loader: $loader:ident
        $(, feature: $feature:literal)? $(,)?
    }),* $(,)?) => {
        pub(crate) trait NormalLoaderTypeExt {
            fn loader(&self) -> Result<Box<dyn NormalModelLoader>>;
        }

        impl NormalLoaderTypeExt for NormalLoaderType {
            fn loader(&self) -> Result<Box<dyn NormalModelLoader>> {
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
        }
    };
}

inference_nn::normal_loader_table!(normal_loader_dispatch);

mod auto;
pub use auto::*;
#[cfg(feature = "models-deepseek")]
pub use inference_models_deepseek::loaders::{
    BailingMoeV3Loader, DeepSeekV2Loader, DeepSeekV3Loader, DeepSeekV4Loader, DeepSeekV32Loader,
    Dots3NoteLoader, GLM4Loader, GLM4MoeLiteLoader, GLM4MoeLoader, Glm5NextLoader, GlmLoopLoader,
    GlmMoeDsaLoader, Hy4FlashLoader, Hy4Loader, KimiK3Loader, KimiLinearLoader, MiniCpm3Loader,
    Mistral4Loader, MistralLarge4Loader, NemoChonkLoader, PlmLoader, Raon1MiniLoader,
    SarvamMlaLoader, Xing4_0Loader,
};
#[cfg(feature = "models-gemma")]
pub use inference_models_gemma::loaders::{Gemma2Loader, GemmaLoader};
#[cfg(feature = "models-llama")]
pub use inference_models_llama::loaders::{
    ApertusLoader, ArceeLoader, ChameleonLoader, InternLm2Loader, InternLm3Loader, LladaLoader,
    LlamaLoader, MiniCpmLoader, MistralLoader, MixtralLoader, NanbeigeLoader, SmolLm3Loader,
};
#[cfg(feature = "models-other")]
pub use inference_models_other::loaders::{
    AfmoeLoader, AionLoader, ArcticLoader, BaichuanLoader, BailingMoeLoader, BailingMoeV2Loader,
    BeamLoader, BigCodeLoader, BitNetLoader, BloomLoader, ChatGlmLoader, Cohere2Loader,
    CohereLoader, DbrxLoader, DeciLoader, DomynEdgeLoader, ErgoLoader, Ernie4_5Loader,
    Ernie4_5MoeLoader, Exaone4Loader, ExaoneLoader, ExaoneMoeLoader, FalconLoader, FlintLoader,
    Gpt2Loader, GptNeoXLoader, GptOssLoader, GrokLoader, HrmTextLoader, HunYuanDenseV1Loader,
    HunYuanMoEV1Loader, Hy3Loader, Jais2Loader, JaisLoader, K2HorizonLoader, LimiteLoader,
    MaincoderLoader, MaionCoderLoader, MapleLoader, MellumLoader, MimoV2Loader, MiniCpm5MoeLoader,
    Minimax01Loader, MinimaxM2Loader, MinimaxM3Loader, MptLoader, NemotronLoader, Olmo2Loader,
    OlmoLoader, OlmoeLoader, OpenElmLoader, OrionLoader, Plamo3Loader, PlamoLoader, RefactLoader,
    RicursiveLoader, SarvamMoeLoader, SeedOssLoader, SmallThinkerLoader, Spark2_5Loader,
    StableLmLoader, Starcoder2Loader, Step3p5Loader, T5Loader, TalkieLoader, XverseLoader,
};
#[cfg(feature = "models-phi")]
pub use inference_models_phi::loaders::{Phi2Loader, Phi3_5MoELoader, Phi3Loader};
#[cfg(feature = "models-qwen")]
pub use inference_models_qwen::loaders::{
    Dots1Loader, DreamLoader, GroveMoeLoader, LladaMoeLoader, Qwen2Loader, Qwen2MoeLoader,
    Qwen3_5MoeTextLoader, Qwen3_5TextLoader, Qwen3Loader, Qwen3MoELoader, Qwen3NextLoader,
    QwenLoader, Rnd1Loader,
};
#[cfg(feature = "models-ssm")]
pub use inference_models_ssm::loaders::{
    ArwkvLoader, FalconH1Loader, GraniteMoeHybridLoader, Inkling2Loader, JambaLoader, Lfm2Loader,
    Mamba2Loader, MambaLoader, MetisLoader, NemotronHLoader, Plamo2Loader, Qrwkv6Loader,
    QuarkLoader, Rwkv6Loader, Rwkv7Loader, Zaya1Loader,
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
