use inference_nn::loaders::NormalLoaderType;
pub use inference_nn::model::RopePairing;
use std::{error::Error, fmt, str::FromStr};

pub const NORMAL_LOADER_TYPE_COUNT: usize = 149;

/// Models with no GGUF binding of their own: naming another's architecture here would make that one ambiguous. InternLM's
/// GGUFs load as Llama, whose layout llama.cpp converts them to.
pub const LOADERS_WITHOUT_GGUF: &[NormalLoaderType] = &[
    NormalLoaderType::InternLm2,
    NormalLoaderType::InternLm3,
    NormalLoaderType::SarvamMla,
];
pub const GGUF_LOADER_COUNT: usize = NORMAL_LOADER_TYPE_COUNT - LOADERS_WITHOUT_GGUF.len();
pub const CANONICAL_GGUF_ARCHITECTURE_COUNT: usize = 148;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanonicalGgufArchitecture {
    Llama,
    Mistral3,
    Gemma,
    Gemma2,
    Phi2,
    Phi3,
    PhiMoe,
    Qwen,
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
    Qwen3Next,
    Qwen35,
    Qwen35Moe,
    Qwen4Exp,
    CloverMoe,
    Starcoder2,
    DeepSeek2,
    /// DeepSeek-V2's tensors and metadata under its own name.
    Mistral4,
    MistralLarge4,
    DeepSeek32,
    DeepSeek4,
    DeepSeek41,
    Glm4,
    Glm4Moe,
    GlmDsa,
    GlmLoop,
    Glm5Next,
    NemoChonk,
    SmolLm3,
    Granite,
    GraniteMoe,
    GraniteHybrid,
    GraniteSwa,
    Olmo,
    Olmo2,
    Ernie45,
    Ernie45Moe,
    Olmoe,
    GptOss,
    HunYuanDense,
    HunYuanMoe,
    HyV3,
    HyV4,
    HyV4Flash,
    Xing4_0,
    Step35,
    Mimo2,
    Lfm2,
    Lfm3,
    Lfm2Moe,
    Inkling2Loop,
    SeedOss,
    T5,
    Exaone,
    Exaone4,
    ExaoneMoe,
    CommandR,
    Cohere2,
    Cohere2Moe,
    Dots1,
    Dots3Note,
    Minimax01,
    MinimaxM2,
    MinimaxM3,
    NemotronH,
    NemotronHMoe,
    FalconH1,
    Mamba2,
    Mamba,
    Jamba,
    Rwkv7,
    Rwkv6,
    Arwkv7,
    Rwkv6Qwen2,
    KimiLinear,
    Raon1Mini,
    KimiK3,
    KimiK31,
    Llada,
    LladaMoe,
    Dream,
    Rnd1,
    Chameleon,
    Afmoe,
    Laguna,
    Kolibri1,
    Bienenelfe1,
    Spark2_5,
    SmallThinker,
    GroveMoe,
    Gpt2,
    GptNeoX,
    Bloom,
    Mpt,
    Refact,
    ChatGlm,
    Maincoder,
    MaionCoder,
    DomynEdge,
    Quark,
    Limite,
    Metis16,
    MiniCpm5Moe,
    Grok,
    Nemotron,
    Dbrx,
    Arctic,
    Talkie,
    OpenElm,
    Deci,
    Plm,
    HrmText,
    Orion,
    Xverse,
    StableLm,
    CodeShell,
    StarCoder,
    Falcon,
    Baichuan,
    Flint,
    Mellum,
    Aion,
    Ricursive,
    Zaya1,
    Ergo,
    K2Horizon,
    BailingMoe,
    BailingMoe2,
    BailingMoe3,
    InternLm2,
    PanguEmbedded,
    MiniCpm,
    MiniCpm3,
    Arcee,
    Apertus,
    Nanbeige,
    Jais2,
    Plamo,
    Plamo2,
    Plamo3,
    Jais,
    Beam,
    Maple,
    BitNet,
    /// `BitNet`, as Microsoft's bitnet.cpp writes it
    BitNetB158,
    /// `BitNet`, as ik_llama.cpp writes it
    BitNet25,
}

impl CanonicalGgufArchitecture {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Mistral3 => "mistral3",
            Self::Gemma => "gemma",
            Self::Gemma2 => "gemma2",
            Self::Phi2 => "phi2",
            Self::Phi3 => "phi3",
            Self::PhiMoe => "phimoe",
            Self::Qwen => "qwen",
            Self::Qwen2 => "qwen2",
            Self::Qwen2Moe => "qwen2moe",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen3Next => "qwen3next",
            Self::Qwen35 => "qwen35",
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen4Exp => "qwen4exp",
            Self::CloverMoe => "clover_moe",
            Self::Starcoder2 => "starcoder2",
            Self::DeepSeek2 => "deepseek2",
            Self::Mistral4 => "mistral4",
            Self::MistralLarge4 => "mistral-large4",
            Self::DeepSeek32 => "deepseek32",
            Self::DeepSeek4 => "deepseek4",
            Self::DeepSeek41 => "deepseek41",
            Self::Glm4 => "glm4",
            Self::Glm4Moe => "glm4moe",
            Self::GlmDsa => "glm-dsa",
            Self::GlmLoop => "glm-loop",
            Self::Glm5Next => "glm5-next",
            Self::NemoChonk => super::nemochonk_bindings::TEXT_ARCHITECTURE,
            Self::SmolLm3 => "smollm3",
            Self::Granite => "granite",
            Self::GraniteMoe => "granitemoe",
            Self::GraniteHybrid => "granitehybrid",
            Self::GraniteSwa => "granite_swa",
            Self::Olmo => "olmo",
            Self::Olmo2 => "olmo2",
            Self::Ernie45 => "ernie4_5",
            Self::Ernie45Moe => "ernie4_5-moe",
            Self::Olmoe => "olmoe",
            Self::GptOss => "gpt-oss",
            Self::HunYuanDense => "hunyuan-dense",
            Self::HunYuanMoe => "hunyuan-moe",
            Self::Lfm2 => "lfm2",
            Self::Lfm3 => "lfm3",
            Self::Lfm2Moe => "lfm2moe",
            Self::Inkling2Loop => "inkling2_loop",
            Self::SeedOss => "seed_oss",
            Self::T5 => "t5",
            Self::Exaone => "exaone",
            Self::Exaone4 => "exaone4",
            Self::ExaoneMoe => "exaone-moe",
            Self::HyV3 => "hy_v3",
            Self::HyV4 => "hy_v4",
            Self::HyV4Flash => "hy_v4_flash",
            Self::Xing4_0 => "xing4_0",
            Self::Step35 => "step35",
            Self::Mimo2 => "mimo2",
            Self::CommandR => "command-r",
            Self::Cohere2 => "cohere2",
            Self::Cohere2Moe => "cohere2moe",
            Self::Dots1 => "dots1",
            Self::Dots3Note => "dots3note",
            Self::Minimax01 => "minimax-01",
            Self::MinimaxM2 => "minimax-m2",
            Self::MinimaxM3 => "minimax-m3",
            Self::NemotronH => "nemotron_h",
            Self::NemotronHMoe => "nemotron_h_moe",
            Self::FalconH1 => "falcon-h1",
            Self::Mamba2 => "mamba2",
            Self::Mamba => "mamba",
            Self::Jamba => "jamba",
            Self::Rwkv7 => "rwkv7",
            Self::Rwkv6 => "rwkv6",
            Self::Arwkv7 => "arwkv7",
            Self::Rwkv6Qwen2 => "rwkv6qwen2",
            Self::KimiLinear => "kimi-linear",
            Self::Raon1Mini => "raon1",
            Self::KimiK3 => "kimi-k3",
            Self::KimiK31 => "kimi-k31",
            Self::Llada => "llada",
            Self::LladaMoe => "llada-moe",
            Self::Dream => "dream",
            Self::Rnd1 => "rnd1",
            Self::Chameleon => "chameleon",
            Self::Afmoe => "afmoe",
            Self::Laguna => "laguna",
            Self::Kolibri1 => "kolibri1",
            Self::Bienenelfe1 => "bienenelfe1",
            Self::Spark2_5 => "spark2_5",
            Self::SmallThinker => "smallthinker",
            Self::GroveMoe => "grovemoe",
            Self::Gpt2 => "gpt2",
            Self::GptNeoX => "gptneox",
            Self::Bloom => "bloom",
            Self::Mpt => "mpt",
            Self::Refact => "refact",
            Self::ChatGlm => "chatglm",
            Self::Maincoder => "maincoder",
            Self::MaionCoder => "maion-coder",
            Self::DomynEdge => "domynedge",
            Self::Quark => "quark",
            Self::Limite => "limite",
            Self::Metis16 => "metis16",
            Self::MiniCpm5Moe => "minicpm5_moe",
            Self::Grok => "grok",
            Self::Nemotron => "nemotron",
            Self::Dbrx => "dbrx",
            Self::Arctic => "arctic",
            Self::Talkie => "talkie",
            Self::OpenElm => "openelm",
            Self::Deci => "deci",
            Self::Plm => "plm",
            Self::HrmText => "hrm_text",
            Self::Orion => "orion",
            Self::Xverse => "xverse",
            Self::StableLm => "stablelm",
            Self::CodeShell => "codeshell",
            Self::StarCoder => "starcoder",
            Self::Falcon => "falcon",
            Self::Baichuan => "baichuan",
            Self::Flint => "flint",
            Self::Mellum => "mellum",
            Self::Aion => "aion",
            Self::Ricursive => "ricursive",
            Self::Zaya1 => "zaya1",
            Self::Ergo => "ergo",
            Self::K2Horizon => "k2-horizon",
            Self::BailingMoe => "bailingmoe",
            Self::BailingMoe2 => "bailingmoe2",
            Self::BailingMoe3 => "bailingmoe3",
            Self::InternLm2 => "internlm2",
            Self::PanguEmbedded => "pangu-embedded",
            Self::MiniCpm => "minicpm",
            Self::MiniCpm3 => "minicpm3",
            Self::Arcee => "arcee",
            Self::Apertus => "apertus",
            Self::Nanbeige => "nanbeige",
            Self::Jais2 => "jais2",
            Self::Plamo => "plamo",
            Self::Plamo2 => "plamo2",
            Self::Plamo3 => "plamo3",
            Self::Jais => "jais",
            Self::Beam => "beam",
            Self::Maple => "maple",
            Self::BitNet => "bitnet",
            Self::BitNetB158 => "bitnet-b1.58",
            Self::BitNet25 => "bitnet-25",
        }
    }
}

impl fmt::Display for CanonicalGgufArchitecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CanonicalGgufArchitecture {
    type Err = NormalGgufRegistryError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "llama" => Ok(Self::Llama),
            "mistral3" => Ok(Self::Mistral3),
            "gemma" => Ok(Self::Gemma),
            "gemma2" => Ok(Self::Gemma2),
            "phi2" => Ok(Self::Phi2),
            "phi3" => Ok(Self::Phi3),
            "phimoe" => Ok(Self::PhiMoe),
            "qwen" => Ok(Self::Qwen),
            "qwen2" => Ok(Self::Qwen2),
            "qwen2moe" => Ok(Self::Qwen2Moe),
            "qwen3" => Ok(Self::Qwen3),
            "qwen3moe" => Ok(Self::Qwen3Moe),
            "qwen3next" => Ok(Self::Qwen3Next),
            "qwen35" => Ok(Self::Qwen35),
            "qwen35moe" => Ok(Self::Qwen35Moe),
            "qwen4exp" => Ok(Self::Qwen4Exp),
            "clover_moe" => Ok(Self::CloverMoe),
            "starcoder2" => Ok(Self::Starcoder2),
            "deepseek2" => Ok(Self::DeepSeek2),
            "mistral4" => Ok(Self::Mistral4),
            "mistral-large4" => Ok(Self::MistralLarge4),
            "deepseek32" => Ok(Self::DeepSeek32),
            "deepseek4" => Ok(Self::DeepSeek4),
            "deepseek41" => Ok(Self::DeepSeek41),
            "glm4" => Ok(Self::Glm4),
            "glm4moe" => Ok(Self::Glm4Moe),
            "glm-dsa" => Ok(Self::GlmDsa),
            "glm-loop" => Ok(Self::GlmLoop),
            "glm5-next" => Ok(Self::Glm5Next),
            super::nemochonk_bindings::TEXT_ARCHITECTURE => Ok(Self::NemoChonk),
            "smollm3" => Ok(Self::SmolLm3),
            "granite" => Ok(Self::Granite),
            "granitemoe" => Ok(Self::GraniteMoe),
            "granitehybrid" => Ok(Self::GraniteHybrid),
            "granite_swa" => Ok(Self::GraniteSwa),
            "olmo" => Ok(Self::Olmo),
            "olmo2" => Ok(Self::Olmo2),
            "ernie4_5" => Ok(Self::Ernie45),
            "ernie4_5-moe" => Ok(Self::Ernie45Moe),
            "olmoe" => Ok(Self::Olmoe),
            "gpt-oss" => Ok(Self::GptOss),
            "hunyuan-dense" => Ok(Self::HunYuanDense),
            "hunyuan-moe" => Ok(Self::HunYuanMoe),
            "lfm2" => Ok(Self::Lfm2),
            "lfm3" => Ok(Self::Lfm3),
            "lfm2moe" => Ok(Self::Lfm2Moe),
            "inkling2_loop" => Ok(Self::Inkling2Loop),
            "seed_oss" => Ok(Self::SeedOss),
            "t5" => Ok(Self::T5),
            "exaone" => Ok(Self::Exaone),
            "exaone4" => Ok(Self::Exaone4),
            "exaone-moe" => Ok(Self::ExaoneMoe),
            "hy_v3" => Ok(Self::HyV3),
            "hy_v4" => Ok(Self::HyV4),
            "hy_v4_flash" => Ok(Self::HyV4Flash),
            "xing4_0" => Ok(Self::Xing4_0),
            "step35" => Ok(Self::Step35),
            "mimo2" => Ok(Self::Mimo2),
            "command-r" => Ok(Self::CommandR),
            "cohere2" => Ok(Self::Cohere2),
            "cohere2moe" => Ok(Self::Cohere2Moe),
            "dots1" => Ok(Self::Dots1),
            "dots3note" => Ok(Self::Dots3Note),
            "minimax-01" => Ok(Self::Minimax01),
            "minimax-m2" => Ok(Self::MinimaxM2),
            "minimax-m3" => Ok(Self::MinimaxM3),
            "nemotron_h" => Ok(Self::NemotronH),
            "nemotron_h_moe" => Ok(Self::NemotronHMoe),
            "falcon-h1" => Ok(Self::FalconH1),
            "mamba2" => Ok(Self::Mamba2),
            "mamba" => Ok(Self::Mamba),
            "jamba" => Ok(Self::Jamba),
            "rwkv7" => Ok(Self::Rwkv7),
            "rwkv6" => Ok(Self::Rwkv6),
            "arwkv7" => Ok(Self::Arwkv7),
            "rwkv6qwen2" => Ok(Self::Rwkv6Qwen2),
            "kimi-linear" => Ok(Self::KimiLinear),
            "raon1" => Ok(Self::Raon1Mini),
            "kimi-k3" => Ok(Self::KimiK3),
            "kimi-k31" => Ok(Self::KimiK31),
            "llada" => Ok(Self::Llada),
            "llada-moe" => Ok(Self::LladaMoe),
            "dream" => Ok(Self::Dream),
            "rnd1" => Ok(Self::Rnd1),
            "chameleon" => Ok(Self::Chameleon),
            "afmoe" => Ok(Self::Afmoe),
            "laguna" => Ok(Self::Laguna),
            "kolibri1" => Ok(Self::Kolibri1),
            "bienenelfe1" => Ok(Self::Bienenelfe1),
            "spark2_5" => Ok(Self::Spark2_5),
            "smallthinker" => Ok(Self::SmallThinker),
            "grovemoe" => Ok(Self::GroveMoe),
            "gpt2" => Ok(Self::Gpt2),
            "gptneox" => Ok(Self::GptNeoX),
            "bloom" => Ok(Self::Bloom),
            "mpt" => Ok(Self::Mpt),
            "refact" => Ok(Self::Refact),
            "chatglm" => Ok(Self::ChatGlm),
            "maincoder" => Ok(Self::Maincoder),
            "maion-coder" => Ok(Self::MaionCoder),
            "domynedge" => Ok(Self::DomynEdge),
            "quark" => Ok(Self::Quark),
            "limite" => Ok(Self::Limite),
            "metis16" => Ok(Self::Metis16),
            "minicpm5_moe" => Ok(Self::MiniCpm5Moe),
            "grok" => Ok(Self::Grok),
            "nemotron" => Ok(Self::Nemotron),
            "dbrx" => Ok(Self::Dbrx),
            "arctic" => Ok(Self::Arctic),
            "talkie" => Ok(Self::Talkie),
            "openelm" => Ok(Self::OpenElm),
            "deci" => Ok(Self::Deci),
            "plm" => Ok(Self::Plm),
            "hrm_text" => Ok(Self::HrmText),
            "orion" => Ok(Self::Orion),
            "xverse" => Ok(Self::Xverse),
            "stablelm" => Ok(Self::StableLm),
            "codeshell" => Ok(Self::CodeShell),
            "starcoder" => Ok(Self::StarCoder),
            "falcon" => Ok(Self::Falcon),
            "baichuan" => Ok(Self::Baichuan),
            "flint" => Ok(Self::Flint),
            "mellum" => Ok(Self::Mellum),
            "aion" => Ok(Self::Aion),
            "ricursive" => Ok(Self::Ricursive),
            "zaya1" => Ok(Self::Zaya1),
            "ergo" => Ok(Self::Ergo),
            "k2-horizon" => Ok(Self::K2Horizon),
            "bailingmoe" => Ok(Self::BailingMoe),
            "bailingmoe2" => Ok(Self::BailingMoe2),
            "bailingmoe3" => Ok(Self::BailingMoe3),
            "internlm2" => Ok(Self::InternLm2),
            "pangu-embedded" => Ok(Self::PanguEmbedded),
            "minicpm" => Ok(Self::MiniCpm),
            "minicpm3" => Ok(Self::MiniCpm3),
            "arcee" => Ok(Self::Arcee),
            "apertus" => Ok(Self::Apertus),
            "nanbeige" => Ok(Self::Nanbeige),
            "jais2" => Ok(Self::Jais2),
            "plamo" => Ok(Self::Plamo),
            "plamo2" => Ok(Self::Plamo2),
            "plamo3" => Ok(Self::Plamo3),
            "jais" => Ok(Self::Jais),
            "beam" => Ok(Self::Beam),
            "maple" => Ok(Self::Maple),
            "bitnet" => Ok(Self::BitNet),
            "bitnet-b1.58" => Ok(Self::BitNetB158),
            "bitnet-25" => Ok(Self::BitNet25),
            _ => Err(NormalGgufRegistryError::UnknownArchitecture(
                value.to_string(),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufLayout {
    Direct,
    ConverterPermutedQk,
    ShiftedRmsNorm,
    FusedQkvRowSlices,
    FusedGateUp,
    StackedExperts,
    SplitMlaKvB,
    PerLayerInventory,
    GraniteSsm,
    GraniteSplitGateUp,
    GptOssSeparatedMxfp4,
    Qwen3NextSplitQkvzGroupedBa,
    Qwen35SplitQkvzSplitBetaAlpha,
    SqueezedShortConv,
}

#[derive(Debug)]
pub struct GgufSchema {
    pub architecture: CanonicalGgufArchitecture,
    pub compatible_loaders: &'static [NormalLoaderType],
    pub rope_pairing: RopePairing,
    pub required_metadata: &'static [&'static str],
    pub required_tensors: &'static [&'static str],
    pub unsupported_metadata: &'static [&'static str],
}

#[derive(Debug)]
pub struct NativeModelAdapter {
    pub loader: NormalLoaderType,
    pub architectures: &'static [CanonicalGgufArchitecture],
    pub layouts: &'static [GgufLayout],
}

#[derive(Debug)]
pub struct GgufDescriptor<'a> {
    pub architecture: CanonicalGgufArchitecture,
    pub metadata_keys: &'a [&'a str],
    pub tensor_names: &'a [&'a str],
    general_name: Option<&'a str>,
    general_basename: Option<&'a str>,
}

impl<'a> GgufDescriptor<'a> {
    pub fn new(
        architecture: &str,
        metadata_keys: &'a [&'a str],
        tensor_names: &'a [&'a str],
    ) -> Result<Self, NormalGgufRegistryError> {
        Ok(Self {
            architecture: architecture.parse()?,
            metadata_keys,
            tensor_names,
            general_name: None,
            general_basename: None,
        })
    }

    pub fn with_model_identity(
        mut self,
        general_name: Option<&'a str>,
        general_basename: Option<&'a str>,
    ) -> Self {
        self.general_name = general_name;
        self.general_basename = general_basename;
        self
    }

    pub fn has_metadata(&self, pattern: &str) -> bool {
        self.metadata_keys
            .iter()
            .any(|key| metadata_key_matches(self.architecture, pattern, key))
    }

    pub fn has_tensor(&self, marker: &str) -> bool {
        self.tensor_names.iter().any(|name| name.contains(marker))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionReason {
    SingleCandidate,
    ExplicitOverride,
    ExpertInventory,
    ModelIdentity,
    TensorInventory,
    SlidingWindow,
    DenseLlamaDefault,
}

#[derive(Debug)]
pub struct ResolvedNativeModelAdapter {
    pub adapter: &'static NativeModelAdapter,
    pub reason: ResolutionReason,
}

#[derive(Debug)]
pub enum NormalGgufRegistryError {
    UnknownArchitecture(String),
    MissingMetadata {
        architecture: CanonicalGgufArchitecture,
        pattern: &'static str,
    },
    MissingMetadataAlternative {
        architecture: CanonicalGgufArchitecture,
        alternatives: &'static [&'static str],
    },
    MissingTensor {
        architecture: CanonicalGgufArchitecture,
        marker: &'static str,
    },
    UnsupportedMetadata {
        architecture: CanonicalGgufArchitecture,
        pattern: &'static str,
    },
    SchemaArchitectureMismatch {
        expected: CanonicalGgufArchitecture,
        actual: CanonicalGgufArchitecture,
    },
    ExplicitOverrideIncompatible {
        architecture: CanonicalGgufArchitecture,
        loader: NormalLoaderType,
    },
    AmbiguousArchitecture {
        architecture: CanonicalGgufArchitecture,
        candidates: &'static [NormalLoaderType],
    },
    MistralIdentityRequiresExternalConfig {
        architecture: CanonicalGgufArchitecture,
    },
    NoAdapter(CanonicalGgufArchitecture),
}

impl fmt::Display for NormalGgufRegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownArchitecture(value) => {
                write!(f, "Unknown normal-model GGUF architecture `{value}`")
            }
            Self::MissingMetadata {
                architecture,
                pattern,
            } => write!(
                f,
                "GGUF architecture `{architecture}` is missing metadata `{pattern}`"
            ),
            Self::MissingMetadataAlternative {
                architecture,
                alternatives,
            } => write!(
                f,
                "GGUF architecture `{architecture}` is missing one of {alternatives:?}"
            ),
            Self::MissingTensor {
                architecture,
                marker,
            } => write!(
                f,
                "GGUF architecture `{architecture}` is missing a tensor matching `{marker}`"
            ),
            Self::UnsupportedMetadata {
                architecture,
                pattern,
            } => write!(
                f,
                "GGUF architecture `{architecture}` uses unsupported metadata `{pattern}`"
            ),
            Self::SchemaArchitectureMismatch { expected, actual } => write!(
                f,
                "GGUF schema `{expected}` cannot validate architecture `{actual}`"
            ),
            Self::ExplicitOverrideIncompatible {
                architecture,
                loader,
            } => write!(
                f,
                "Normal loader `{loader}` is incompatible with GGUF architecture `{architecture}`"
            ),
            Self::AmbiguousArchitecture {
                architecture,
                candidates,
            } => {
                write!(
                    f,
                    "GGUF architecture `{architecture}` requires an explicit normal loader override: "
                )?;
                for (index, candidate) in candidates.iter().enumerate() {
                    if index != 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{candidate}")?;
                }
                Ok(())
            }
            Self::MistralIdentityRequiresExternalConfig { architecture } => write!(
                f,
                "GGUF architecture `{architecture}` appears to be a Mistral model, but the file \
                 does not encode whether sliding-window attention is required; provide its \
                 original Hugging Face model with `--tok-model-id <model-id>`"
            ),
            Self::NoAdapter(architecture) => {
                write!(
                    f,
                    "GGUF architecture `{architecture}` has no normal-model adapter"
                )
            }
        }
    }
}

impl Error for NormalGgufRegistryError {}

pub const COMMON_METADATA_REQUIREMENTS: &[&str] = &[
    "general.architecture",
    "{arch}.context_length",
    "{arch}.embedding_length",
    "{arch}.block_count",
    "{arch}.attention.head_count",
];

pub const COMMON_METADATA_ALTERNATIVES: &[&[&str]] = &[
    &["{arch}.vocab_size", "tokenizer.ggml.tokens"],
    &[
        "{arch}.attention.layer_norm_rms_epsilon",
        "{arch}.attention.layer_norm_epsilon",
    ],
];

pub const COMMON_TENSOR_REQUIREMENTS: &[&str] = &["token_embd.weight"];

const NO_REQUIREMENTS: &[&str] = &[];
const MOE_METADATA: &[&str] = &["{arch}.expert_count", "{arch}.expert_used_count"];
const MAION_CODER_METADATA: &[&str] = &[
    "{arch}.expert_count",
    "{arch}.expert_used_count",
    "{arch}.moe_latent_size",
    "{arch}.interleave_moe_layer_step",
];
const MINICPM5_MOE_METADATA: &[&str] = &[
    "{arch}.expert_count",
    "{arch}.expert_used_count",
    "{arch}.expert_feed_forward_length",
    "{arch}.expert_weights_scale",
];
const METIS16_METADATA: &[&str] = &[
    "{arch}.metis.pass_count",
    "{arch}.metis.memory_length",
    "{arch}.metis.route_length",
    "{arch}.metis.continuation_logit_limit",
    "{arch}.attention.pass_lora_rank",
    "{arch}.hyper_connection.count",
    "{arch}.moe_latent_size",
    "{arch}.expert_count",
    "{arch}.expert_used_count",
    "{arch}.expert_feed_forward_length",
    "{arch}.expert_shared_feed_forward_length",
    "{arch}.ssm.conv_kernel",
    "{arch}.ssm.inner_size",
    "{arch}.ssm.state_size",
    "{arch}.ssm.time_step_rank",
    "{arch}.ssm.group_count",
];
const LIMITE_METADATA: &[&str] = &[
    "{arch}.attention.scale",
    "{arch}.attention.sliding_window",
    "{arch}.attention.sliding_window_pattern",
    "{arch}.rope.dimension_count",
];
const QUARK_METADATA: &[&str] = &[
    "{arch}.attention.sliding_window",
    "{arch}.attention.sliding_window_pattern",
    "{arch}.shortconv.l_cache",
    "{arch}.rope.freq_base_swa",
];
const DOMYN_EDGE_METADATA: &[&str] = &[
    "{arch}.attention.rope_pattern",
    "{arch}.attention.sliding_window_pattern",
    "{arch}.attention.key_length_swa",
];
const MAION_CODER_TENSORS: &[&str] = &[
    ".ffn_gate_inp.",
    ".ffn_gate_exps.",
    ".ffn_up_exps.",
    ".ffn_down_exps.",
    ".ffn_latent_down.",
    ".ffn_latent_up.",
];
const T5_METADATA: &[&str] = &["{arch}.attention.relative_buckets_count"];
const T5_TENSORS: &[&str] = &["enc.blk.", "dec.blk."];
const MLA_METADATA: &[&str] = &[
    "{arch}.attention.kv_lora_rank",
    "{arch}.attention.key_length_mla",
    "{arch}.attention.value_length_mla",
];
const GRANITE_HYBRID_METADATA: &[&str] = &[
    "{arch}.expert_count",
    "{arch}.expert_used_count",
    "{arch}.ssm.conv_kernel",
    "{arch}.ssm.inner_size",
    "{arch}.ssm.state_size",
];
const QWEN3_NEXT_METADATA: &[&str] = &[
    "{arch}.expert_count",
    "{arch}.expert_used_count",
    "{arch}.full_attention_interval",
    "{arch}.ssm.conv_kernel",
    "{arch}.ssm.inner_size",
    "{arch}.ssm.state_size",
];
const QWEN35_METADATA: &[&str] = &[
    "{arch}.full_attention_interval",
    "{arch}.rope.dimension_sections",
    "{arch}.ssm.conv_kernel",
    "{arch}.ssm.group_count",
    "{arch}.ssm.inner_size",
    "{arch}.ssm.state_size",
    "{arch}.ssm.time_step_rank",
];
const QWEN35_MOE_METADATA: &[&str] = &[
    "{arch}.expert_count",
    "{arch}.expert_used_count",
    "{arch}.expert_feed_forward_length",
    "{arch}.full_attention_interval",
    "{arch}.rope.dimension_sections",
    "{arch}.ssm.conv_kernel",
    "{arch}.ssm.group_count",
    "{arch}.ssm.inner_size",
    "{arch}.ssm.state_size",
    "{arch}.ssm.time_step_rank",
];
const CLOVER_MOE_METADATA: &[&str] = &[
    "{arch}.expert_count",
    "{arch}.expert_used_count",
    "{arch}.expert_feed_forward_length",
    "{arch}.expert_shared_count",
    "{arch}.ssm.conv_kernel",
    "{arch}.ssm.group_count",
    "{arch}.ssm.inner_size",
    "{arch}.ssm.state_size",
    "{arch}.ssm.time_step_rank",
];
const LFM2_METADATA: &[&str] = &["{arch}.shortconv.l_cache"];
const LFM3_METADATA: &[&str] = &[
    "{arch}.shortconv.l_cache",
    "{arch}.attention.sliding_window",
    "{arch}.attention.sliding_window_pattern",
    "{arch}.rope.freq_base_swa",
];
const INKLING2_LOOP_METADATA: &[&str] = &[
    "{arch}.shortconv.l_cache",
    "{arch}.loop.start",
    "{arch}.loop.end",
    "{arch}.loop.count",
    "{arch}.loop.gate_rank",
    "{arch}.attn_res.block_size",
    "{arch}.attention.relative_extent",
];
const INKLING2_LOOP_TENSORS: &[&str] = &[".attn_rel_bias.", ".loop_msg_query."];
const LFM2_MOE_METADATA: &[&str] = &[
    "{arch}.shortconv.l_cache",
    "{arch}.expert_count",
    "{arch}.expert_used_count",
];

const MOE_TENSORS: &[&str] = &[
    ".ffn_gate_inp.",
    ".ffn_gate_exps.",
    ".ffn_up_exps.",
    ".ffn_down_exps.",
];
const MLA_TENSORS: &[&str] = &[".attn_k_b.", ".attn_v_b."];
const DSA_METADATA: &[&str] = &[
    "{arch}.attention.kv_lora_rank",
    "{arch}.attention.key_length_mla",
    "{arch}.attention.value_length_mla",
    "{arch}.attention.indexer.head_count",
    "{arch}.attention.indexer.key_length",
    "{arch}.attention.indexer.top_k",
];
const DSA_TENSORS: &[&str] = &[
    ".attn_k_b.",
    ".attn_v_b.",
    ".indexer.k_norm.",
    ".indexer.proj.",
    ".indexer.attn_k.",
    ".indexer.attn_q_b.",
];
const DEEPSEEK4_METADATA: &[&str] = &[
    "{arch}.attention.q_lora_rank",
    "{arch}.attention.sliding_window",
    "{arch}.attention.output_group_count",
    "{arch}.attention.output_lora_rank",
    "{arch}.attention.compress_ratios",
    "{arch}.attention.compress_rope_freq_base",
    "{arch}.hyper_connection.count",
    "{arch}.hyper_connection.sinkhorn_iterations",
    "{arch}.hyper_connection.epsilon",
    "{arch}.expert_count",
    "{arch}.expert_used_count",
];
const DEEPSEEK4_TENSORS: &[&str] = &[
    ".hc_attn_fn.",
    ".attn_output_a.",
    ".attn_output_b.",
    ".attn_sinks.",
];
const SSM_TENSORS: &[&str] = &[".ssm_a", ".ssm_conv1d."];
// llama.cpp converts Qwen3.5 / Qwen3.5 MoE / Flash-Next beta and alpha as one `ssm_beta_alpha` weight, or as the two
const QWEN35_MOE_TENSORS: &[&str] = &[
    ".ffn_gate_inp.",
    ".ffn_gate_exps.",
    ".ffn_up_exps.",
    ".ffn_down_exps.",
    ".ssm_a",
    ".ssm_conv1d.",
];
const QWEN35_TENSORS: &[&str] = &[".ssm_a", ".ssm_conv1d."];
const QWEN4EXP_TENSORS: &[&str] = QWEN35_MOE_TENSORS;
const SHORTCONV_TENSORS: &[&str] = &[".shortconv.conv.", ".shortconv.in_proj."];

const GLM_MROPE_UNSUPPORTED: &[&str] = &[];

const LLAMA_LOADERS: &[NormalLoaderType] = &[
    NormalLoaderType::Llama,
    NormalLoaderType::Mistral,
    NormalLoaderType::Mixtral,
];
const MISTRAL_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Mistral];
const GEMMA_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Gemma];
const GEMMA2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Gemma2];
const PHI2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Phi2];
const PHI3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Phi3];
const PHIMOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Phi3_5MoE];
const QWEN_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qwen];
const QWEN2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qwen2];
const QWEN2_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qwen2Moe];
const QWEN3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qwen3];
const QWEN3_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qwen3Moe];
const QWEN3_NEXT_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qwen3Next];
const QWEN35_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qwen3_5];
const QWEN35_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qwen3_5Moe];
const QWEN4EXP_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qwen4Exp];
const CLOVER_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::CloverMoe];
const STARCODER2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Starcoder2];
const DEEPSEEK2_LOADERS: &[NormalLoaderType] = &[
    NormalLoaderType::DeepSeekV2,
    NormalLoaderType::DeepSeekV3,
    NormalLoaderType::GLM4MoeLite,
];
const MISTRAL4_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Mistral4];
const MISTRAL_LARGE4_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::MistralLarge4];
const DEEPSEEK32_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::DeepSeekV32];
const DEEPSEEK4_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::DeepSeekV4];
const GLM4_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::GLM4];
const GLM4_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::GLM4Moe];
const GLM_DSA_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::GlmMoeDsa];
const GLM_LOOP_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::GlmLoop];
const GLM5_NEXT_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Glm5Next];
const NEMOCHONK_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::NemoChonk];
const NEMOCHONK_TENSORS: &[&str] = &[".ssm_beta.", ".hc_attn_read."];
const SMOLLM3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::SmolLm3];
const GRANITE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Granite];
const GRANITE_MOE_LOADERS: &[NormalLoaderType] = &[
    NormalLoaderType::GraniteMoe,
    NormalLoaderType::GraniteMoeShared,
];
const GRANITE_HYBRID_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::GraniteMoeHybrid];
const NEMOTRON_H_LOADERS: &[NormalLoaderType] = &[
    NormalLoaderType::NemotronH,
    NormalLoaderType::NemotronHPuzzle,
];
const FALCON_H1_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::FalconH1];
const MAMBA2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Mamba2];
// Falcon-Mamba converts as mamba with `ssm.dt_b_c_rms`; the synthesized config carries it
const MAMBA_LOADERS: &[NormalLoaderType] =
    &[NormalLoaderType::Mamba, NormalLoaderType::FalconMamba];
const JAMBA_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Jamba];
const RWKV7_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Rwkv7];
const RWKV6_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Rwkv6];
const ARWKV7_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Arwkv];
const RWKV6_QWEN2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Qrwkv6];
const KIMI_LINEAR_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::KimiLinear];
const RAON1_MINI_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Raon1Mini];
const KIMI_K3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::KimiK3];
// the KDA layers' decay LoRA
const KIMI_LINEAR_TENSORS: &[&str] = &[".ssm_f_a."];
// both RWKV versions fuse their token-shift mixes into one tensor
const RWKV7_TENSORS: &[&str] = &[".time_mix_lerp_fused."];
const OLMO_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Olmo];
// Olmo 3 converts as olmo2 with a sliding-window pattern
const OLMO2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Olmo2, NormalLoaderType::Olmo3];
const OLMOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Olmoe];
const ERNIE45_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Ernie4_5];
const ERNIE45_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Ernie4_5Moe];
const GRANITE_SWA_LOADERS: &[NormalLoaderType] = &[
    NormalLoaderType::GraniteSwa,
    NormalLoaderType::GraniteMoeSwa,
];
const GRANITE_SWA_METADATA: &[&str] = &[
    "{arch}.attention.sliding_window",
    "{arch}.attention.sliding_window_pattern",
];
const GPT_OSS_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::GptOss];
const HUNYUAN_DENSE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::HunYuanDenseV1];
const HUNYUAN_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::HunYuanMoEV1];
const LFM2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Lfm2];
const LFM3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Lfm3];
const LFM2_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Lfm2Moe];
const INKLING2_LOOP_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Inkling2Loop];
const SEED_OSS_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::SeedOss];
const T5_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::T5];
const LLADA_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Llada];
const LLADA_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::LladaMoe];
const DREAM_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Dream];
const RND1_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Rnd1];
const CHAMELEON_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Chameleon];
const AFMOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Afmoe];
const SPARK2_5_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Spark2_5];
const SMALLTHINKER_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::SmallThinker];
const GROVEMOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::GroveMoe];
const GPT2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Gpt2];
const GPT_NEOX_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::GptNeoX];
const BLOOM_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Bloom];
const MPT_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Mpt];
const FALCON_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Falcon];
const BIG_CODE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::BigCode];
const STABLE_LM_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::StableLm];
const XVERSE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Xverse];
const ORION_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Orion];
const GROK_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Grok];
const NEMOTRON_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Nemotron];
const DBRX_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Dbrx];
const ARCTIC_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Arctic];
const TALKIE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Talkie];
const OPENELM_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::OpenElm];
const DECI_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Deci];
const PLM_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Plm];
const HRM_TEXT_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::HrmText];
const MAINCODER_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Maincoder];
const MAION_CODER_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::MaionCoder];
const MINICPM5_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::MiniCpm5Moe];
const METIS16_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Metis16];
const LIMITE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Limite];
const QUARK_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Quark];
const DOMYN_EDGE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::DomynEdge];
const CHAT_GLM_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::ChatGlm];
const REFACT_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Refact];
const BAICHUAN_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Baichuan];
const FLINT_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Flint];
const MELLUM_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Mellum];
const AION_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Aion];
const RICURSIVE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Ricursive];
const ZAYA1_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Zaya1];
const ERGO_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Ergo];
const K2_HORIZON_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::K2Horizon];
const BAILING_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::BailingMoe];
const BAILING_MOE2_LOADERS: &[NormalLoaderType] =
    &[NormalLoaderType::BailingMoeV2, NormalLoaderType::SarvamMoe];
const BAILING_MOE3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::BailingMoeV3];
const INTERNLM2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Llama];
const PANGU_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Llama];
const MINICPM_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::MiniCpm];
const MINICPM3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::MiniCpm3];
const ARCEE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Arcee];
const APERTUS_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Apertus];
const NANBEIGE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Nanbeige];
const JAIS2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Jais2];
const PLAMO_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Plamo];
const PLAMO2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Plamo2];
const PLAMO3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Plamo3];
const JAIS_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Jais];
const BEAM_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Beam];
const MAPLE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Maple];
const BITNET_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::BitNet];
const EXAONE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Exaone];
const EXAONE4_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Exaone4];
const HY3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Hy3];
const HY4_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Hy4];
const HY4_FLASH_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Hy4Flash];
const XING4_0_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Xing4_0];
const STEP35_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Step3p5];
const MIMO2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::MimoV2];
const EXAONE_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::ExaoneMoe];
const COMMAND_R_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Cohere];
const COHERE2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Cohere2];
const COHERE2_MOE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Cohere2Moe];
const DOTS1_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Dots1];
const DOTS3_NOTE_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Dots3Note];
const MINIMAX_01_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::Minimax01];
const MINIMAX_M2_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::MinimaxM2];
const MINIMAX_M3_LOADERS: &[NormalLoaderType] = &[NormalLoaderType::MinimaxM3];

pub const GGUF_SCHEMAS: &[GgufSchema; CANONICAL_GGUF_ARCHITECTURE_COUNT] = &[
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Llama,
        compatible_loaders: LLAMA_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Mistral3,
        compatible_loaders: MISTRAL_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Gemma,
        compatible_loaders: GEMMA_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Gemma2,
        compatible_loaders: GEMMA2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Phi2,
        compatible_loaders: PHI2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Phi3,
        compatible_loaders: PHI3_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::PhiMoe,
        compatible_loaders: PHIMOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Qwen,
        compatible_loaders: QWEN_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Qwen2,
        compatible_loaders: QWEN2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Qwen3,
        compatible_loaders: QWEN3_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Qwen2Moe,
        compatible_loaders: QWEN2_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Qwen3Moe,
        compatible_loaders: QWEN3_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Qwen3Next,
        compatible_loaders: QWEN3_NEXT_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: QWEN3_NEXT_METADATA,
        required_tensors: SSM_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Qwen35,
        compatible_loaders: QWEN35_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: QWEN35_METADATA,
        required_tensors: QWEN35_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Qwen35Moe,
        compatible_loaders: QWEN35_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: QWEN35_MOE_METADATA,
        required_tensors: QWEN35_MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Qwen4Exp,
        compatible_loaders: QWEN4EXP_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: QWEN35_MOE_METADATA,
        required_tensors: QWEN4EXP_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::CloverMoe,
        compatible_loaders: CLOVER_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: CLOVER_MOE_METADATA,
        required_tensors: QWEN35_MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Starcoder2,
        compatible_loaders: STARCODER2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::DeepSeek2,
        compatible_loaders: DEEPSEEK2_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MLA_METADATA,
        required_tensors: MLA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Mistral4,
        compatible_loaders: MISTRAL4_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MLA_METADATA,
        required_tensors: MLA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::MistralLarge4,
        compatible_loaders: MISTRAL_LARGE4_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: DSA_METADATA,
        required_tensors: DSA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::DeepSeek32,
        compatible_loaders: DEEPSEEK32_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: DSA_METADATA,
        required_tensors: DSA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::DeepSeek4,
        compatible_loaders: DEEPSEEK4_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: DEEPSEEK4_METADATA,
        required_tensors: DEEPSEEK4_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::DeepSeek41,
        compatible_loaders: DEEPSEEK4_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: DEEPSEEK4_METADATA,
        required_tensors: DEEPSEEK4_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Glm4,
        compatible_loaders: GLM4_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: GLM_MROPE_UNSUPPORTED,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Glm4Moe,
        compatible_loaders: GLM4_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: GLM_MROPE_UNSUPPORTED,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::GlmDsa,
        compatible_loaders: GLM_DSA_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: DSA_METADATA,
        required_tensors: DSA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::GlmLoop,
        compatible_loaders: GLM_LOOP_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: DSA_METADATA,
        required_tensors: DSA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // no positions: the pairing is never used
    GgufSchema {
        architecture: CanonicalGgufArchitecture::NemoChonk,
        compatible_loaders: NEMOCHONK_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MOE_METADATA,
        required_tensors: NEMOCHONK_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Glm5Next,
        compatible_loaders: GLM5_NEXT_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: KIMI_LINEAR_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::SmolLm3,
        compatible_loaders: SMOLLM3_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Granite,
        compatible_loaders: GRANITE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::GraniteMoe,
        compatible_loaders: GRANITE_MOE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::GraniteHybrid,
        compatible_loaders: GRANITE_HYBRID_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: GRANITE_HYBRID_METADATA,
        required_tensors: SSM_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::GraniteSwa,
        compatible_loaders: GRANITE_SWA_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: GRANITE_SWA_METADATA,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // llama.cpp permutes OLMo 1's q/k as Llama's, not OLMo 2's or OLMoE's
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Olmo,
        compatible_loaders: OLMO_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Olmo2,
        compatible_loaders: OLMO2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // llama.cpp ropes ERNIE over adjacent pairs and keeps the checkpoint's q/k order
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Ernie45,
        compatible_loaders: ERNIE45_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Ernie45Moe,
        compatible_loaders: ERNIE45_MOE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Olmoe,
        compatible_loaders: OLMOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::GptOss,
        compatible_loaders: GPT_OSS_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::HunYuanDense,
        compatible_loaders: HUNYUAN_DENSE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::HunYuanMoe,
        compatible_loaders: HUNYUAN_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Lfm2,
        compatible_loaders: LFM2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: LFM2_METADATA,
        required_tensors: SHORTCONV_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Lfm3,
        compatible_loaders: LFM3_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: LFM3_METADATA,
        required_tensors: SHORTCONV_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Lfm2Moe,
        compatible_loaders: LFM2_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: LFM2_MOE_METADATA,
        required_tensors: SHORTCONV_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // no RoPE: a relative-position bias carries the positions
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Inkling2Loop,
        compatible_loaders: INKLING2_LOOP_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: INKLING2_LOOP_METADATA,
        required_tensors: INKLING2_LOOP_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // NoPE attention: the pairing is never used
    GgufSchema {
        architecture: CanonicalGgufArchitecture::NemotronH,
        compatible_loaders: NEMOTRON_H_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: SSM_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::NemotronHMoe,
        compatible_loaders: NEMOTRON_H_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: SSM_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // llama.cpp ropes it NeoX-style and leaves q/k as the checkpoint has them
    GgufSchema {
        architecture: CanonicalGgufArchitecture::FalconH1,
        compatible_loaders: FALCON_H1_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: SSM_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // no attention: the pairing is never used
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Mamba2,
        compatible_loaders: MAMBA2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: SSM_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Mamba,
        compatible_loaders: MAMBA_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: SSM_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // no attention: the pairing is never used
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Rwkv6,
        compatible_loaders: RWKV6_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: RWKV7_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Rwkv7,
        compatible_loaders: RWKV7_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: RWKV7_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Arwkv7,
        compatible_loaders: ARWKV7_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: RWKV7_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // its MLA layers carry no positions: the pairing is never used
    GgufSchema {
        architecture: CanonicalGgufArchitecture::KimiLinear,
        compatible_loaders: KIMI_LINEAR_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: KIMI_LINEAR_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Raon1Mini,
        compatible_loaders: RAON1_MINI_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: KIMI_LINEAR_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // its MLA layers carry no positions: the pairing is never used
    GgufSchema {
        architecture: CanonicalGgufArchitecture::KimiK3,
        compatible_loaders: KIMI_K3_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: KIMI_LINEAR_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::KimiK31,
        compatible_loaders: KIMI_K3_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: KIMI_LINEAR_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Rwkv6Qwen2,
        compatible_loaders: RWKV6_QWEN2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: RWKV7_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    // NoPE attention: the pairing is never used
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Jamba,
        compatible_loaders: JAMBA_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: SSM_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::SeedOss,
        compatible_loaders: SEED_OSS_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::T5,
        compatible_loaders: T5_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: T5_METADATA,
        required_tensors: T5_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Llada,
        compatible_loaders: LLADA_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::LladaMoe,
        compatible_loaders: LLADA_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Dream,
        compatible_loaders: DREAM_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Rnd1,
        compatible_loaders: RND1_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Chameleon,
        compatible_loaders: CHAMELEON_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Afmoe,
        compatible_loaders: AFMOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Laguna,
        compatible_loaders: AFMOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Kolibri1,
        compatible_loaders: AFMOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Bienenelfe1,
        compatible_loaders: AFMOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Spark2_5,
        compatible_loaders: SPARK2_5_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::SmallThinker,
        compatible_loaders: SMALLTHINKER_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::GroveMoe,
        compatible_loaders: GROVEMOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Gpt2,
        compatible_loaders: GPT2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Bloom,
        compatible_loaders: BLOOM_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Mpt,
        compatible_loaders: MPT_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Falcon,
        compatible_loaders: FALCON_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::StarCoder,
        compatible_loaders: BIG_CODE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::CodeShell,
        compatible_loaders: BIG_CODE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::StableLm,
        compatible_loaders: STABLE_LM_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Xverse,
        compatible_loaders: XVERSE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Orion,
        compatible_loaders: ORION_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Grok,
        compatible_loaders: GROK_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Nemotron,
        compatible_loaders: NEMOTRON_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Dbrx,
        compatible_loaders: DBRX_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Arctic,
        compatible_loaders: ARCTIC_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Talkie,
        compatible_loaders: TALKIE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::OpenElm,
        compatible_loaders: OPENELM_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Deci,
        compatible_loaders: DECI_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Plm,
        compatible_loaders: PLM_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::HrmText,
        compatible_loaders: HRM_TEXT_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Maincoder,
        compatible_loaders: MAINCODER_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::MaionCoder,
        compatible_loaders: MAION_CODER_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MAION_CODER_METADATA,
        required_tensors: MAION_CODER_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::MiniCpm5Moe,
        compatible_loaders: MINICPM5_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MINICPM5_MOE_METADATA,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Metis16,
        compatible_loaders: METIS16_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: METIS16_METADATA,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Limite,
        compatible_loaders: LIMITE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: LIMITE_METADATA,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Quark,
        compatible_loaders: QUARK_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: QUARK_METADATA,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::DomynEdge,
        compatible_loaders: DOMYN_EDGE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: DOMYN_EDGE_METADATA,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::ChatGlm,
        compatible_loaders: CHAT_GLM_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Refact,
        compatible_loaders: REFACT_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Baichuan,
        compatible_loaders: BAICHUAN_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::GptNeoX,
        compatible_loaders: GPT_NEOX_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Flint,
        compatible_loaders: FLINT_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Mellum,
        compatible_loaders: MELLUM_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Aion,
        compatible_loaders: AION_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Ricursive,
        compatible_loaders: RICURSIVE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Zaya1,
        compatible_loaders: ZAYA1_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Ergo,
        compatible_loaders: ERGO_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::K2Horizon,
        compatible_loaders: K2_HORIZON_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::BailingMoe,
        compatible_loaders: BAILING_MOE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::BailingMoe2,
        compatible_loaders: BAILING_MOE2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::BailingMoe3,
        compatible_loaders: BAILING_MOE3_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::InternLm2,
        compatible_loaders: INTERNLM2_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::PanguEmbedded,
        compatible_loaders: PANGU_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::MiniCpm,
        compatible_loaders: MINICPM_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::MiniCpm3,
        compatible_loaders: MINICPM3_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Arcee,
        compatible_loaders: ARCEE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Apertus,
        compatible_loaders: APERTUS_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Nanbeige,
        compatible_loaders: NANBEIGE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Jais2,
        compatible_loaders: JAIS2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Plamo,
        compatible_loaders: PLAMO_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Plamo2,
        compatible_loaders: PLAMO2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Plamo3,
        compatible_loaders: PLAMO3_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Jais,
        compatible_loaders: JAIS_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Beam,
        compatible_loaders: BEAM_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Maple,
        compatible_loaders: MAPLE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::BitNet,
        compatible_loaders: BITNET_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::BitNetB158,
        compatible_loaders: BITNET_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::BitNet25,
        compatible_loaders: BITNET_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Exaone,
        compatible_loaders: EXAONE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::CommandR,
        compatible_loaders: COMMAND_R_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Cohere2,
        compatible_loaders: COHERE2_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Cohere2Moe,
        compatible_loaders: COHERE2_MOE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Dots1,
        compatible_loaders: DOTS1_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Dots3Note,
        compatible_loaders: DOTS3_NOTE_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: DSA_METADATA,
        required_tensors: DSA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::HyV3,
        compatible_loaders: HY3_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::HyV4,
        compatible_loaders: HY4_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: DSA_METADATA,
        required_tensors: DSA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::HyV4Flash,
        compatible_loaders: HY4_FLASH_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: DSA_METADATA,
        required_tensors: DSA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Xing4_0,
        compatible_loaders: XING4_0_LOADERS,
        rope_pairing: RopePairing::Adjacent,
        required_metadata: MLA_METADATA,
        required_tensors: MLA_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Step35,
        compatible_loaders: STEP35_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Mimo2,
        compatible_loaders: MIMO2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::ExaoneMoe,
        compatible_loaders: EXAONE_MOE_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Exaone4,
        compatible_loaders: EXAONE4_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: NO_REQUIREMENTS,
        required_tensors: NO_REQUIREMENTS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::Minimax01,
        compatible_loaders: MINIMAX_01_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::MinimaxM2,
        compatible_loaders: MINIMAX_M2_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
    GgufSchema {
        architecture: CanonicalGgufArchitecture::MinimaxM3,
        compatible_loaders: MINIMAX_M3_LOADERS,
        rope_pairing: RopePairing::HalfSplit,
        required_metadata: MOE_METADATA,
        required_tensors: MOE_TENSORS,
        unsupported_metadata: NO_REQUIREMENTS,
    },
];

pub const NORMAL_MODEL_ADAPTERS: &[NativeModelAdapter; GGUF_LOADER_COUNT] = &[
    NativeModelAdapter {
        loader: NormalLoaderType::Mistral,
        architectures: &[
            CanonicalGgufArchitecture::Llama,
            CanonicalGgufArchitecture::Mistral3,
        ],
        layouts: &[GgufLayout::Direct, GgufLayout::ConverterPermutedQk],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Gemma,
        architectures: &[CanonicalGgufArchitecture::Gemma],
        layouts: &[GgufLayout::Direct, GgufLayout::ShiftedRmsNorm],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Mixtral,
        architectures: &[CanonicalGgufArchitecture::Llama],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::ConverterPermutedQk,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Llama,
        architectures: &[
            CanonicalGgufArchitecture::Llama,
            CanonicalGgufArchitecture::InternLm2,
            CanonicalGgufArchitecture::PanguEmbedded,
        ],
        layouts: &[GgufLayout::Direct, GgufLayout::ConverterPermutedQk],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Phi2,
        architectures: &[CanonicalGgufArchitecture::Phi2],
        layouts: &[GgufLayout::Direct, GgufLayout::FusedQkvRowSlices],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Phi3,
        architectures: &[CanonicalGgufArchitecture::Phi3],
        layouts: &[GgufLayout::Direct, GgufLayout::FusedGateUp],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qwen,
        architectures: &[CanonicalGgufArchitecture::Qwen],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qwen2,
        architectures: &[CanonicalGgufArchitecture::Qwen2],
        layouts: &[GgufLayout::Direct, GgufLayout::PerLayerInventory],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qwen2Moe,
        architectures: &[CanonicalGgufArchitecture::Qwen2Moe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Gemma2,
        architectures: &[CanonicalGgufArchitecture::Gemma2],
        layouts: &[GgufLayout::Direct, GgufLayout::ShiftedRmsNorm],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Starcoder2,
        architectures: &[CanonicalGgufArchitecture::Starcoder2],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Phi3_5MoE,
        architectures: &[CanonicalGgufArchitecture::PhiMoe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::FusedGateUp,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::DeepSeekV2,
        architectures: &[CanonicalGgufArchitecture::DeepSeek2],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Mistral4,
        architectures: &[CanonicalGgufArchitecture::Mistral4],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::FusedGateUp,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::MistralLarge4,
        architectures: &[CanonicalGgufArchitecture::MistralLarge4],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::DeepSeekV3,
        architectures: &[CanonicalGgufArchitecture::DeepSeek2],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::DeepSeekV32,
        architectures: &[CanonicalGgufArchitecture::DeepSeek32],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::DeepSeekV4,
        architectures: &[
            CanonicalGgufArchitecture::DeepSeek4,
            CanonicalGgufArchitecture::DeepSeek41,
        ],
        layouts: &[GgufLayout::Direct, GgufLayout::StackedExperts],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qwen3,
        architectures: &[CanonicalGgufArchitecture::Qwen3],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GLM4,
        architectures: &[CanonicalGgufArchitecture::Glm4],
        layouts: &[GgufLayout::Direct, GgufLayout::FusedGateUp],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GLM4MoeLite,
        architectures: &[CanonicalGgufArchitecture::DeepSeek2],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GLM4Moe,
        architectures: &[CanonicalGgufArchitecture::Glm4Moe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::FusedGateUp,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GlmMoeDsa,
        architectures: &[CanonicalGgufArchitecture::GlmDsa],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GlmLoop,
        architectures: &[CanonicalGgufArchitecture::GlmLoop],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::NemoChonk,
        architectures: &[CanonicalGgufArchitecture::NemoChonk],
        layouts: &[GgufLayout::Direct, GgufLayout::StackedExperts],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Glm5Next,
        architectures: &[CanonicalGgufArchitecture::Glm5Next],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qwen3Moe,
        architectures: &[CanonicalGgufArchitecture::Qwen3Moe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::SmolLm3,
        architectures: &[CanonicalGgufArchitecture::SmolLm3],
        layouts: &[GgufLayout::Direct, GgufLayout::ConverterPermutedQk],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Granite,
        architectures: &[CanonicalGgufArchitecture::Granite],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::ConverterPermutedQk,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSplitGateUp,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GraniteMoe,
        architectures: &[CanonicalGgufArchitecture::GraniteMoe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::ConverterPermutedQk,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSplitGateUp,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GraniteMoeShared,
        architectures: &[CanonicalGgufArchitecture::GraniteMoe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::ConverterPermutedQk,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSplitGateUp,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GraniteMoeHybrid,
        architectures: &[CanonicalGgufArchitecture::GraniteHybrid],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::ConverterPermutedQk,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSsm,
            GgufLayout::GraniteSplitGateUp,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GraniteSwa,
        architectures: &[CanonicalGgufArchitecture::GraniteSwa],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::ConverterPermutedQk,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSplitGateUp,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GraniteMoeSwa,
        architectures: &[CanonicalGgufArchitecture::GraniteSwa],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::ConverterPermutedQk,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSplitGateUp,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Olmo,
        architectures: &[CanonicalGgufArchitecture::Olmo],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::ConverterPermutedQk,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Olmo2,
        architectures: &[CanonicalGgufArchitecture::Olmo2],
        layouts: &[GgufLayout::Direct, GgufLayout::PerLayerInventory],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Olmo3,
        architectures: &[CanonicalGgufArchitecture::Olmo2],
        layouts: &[GgufLayout::Direct, GgufLayout::PerLayerInventory],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Ernie4_5,
        architectures: &[CanonicalGgufArchitecture::Ernie45],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Ernie4_5Moe,
        architectures: &[CanonicalGgufArchitecture::Ernie45Moe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Olmoe,
        architectures: &[CanonicalGgufArchitecture::Olmoe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GptOss,
        architectures: &[CanonicalGgufArchitecture::GptOss],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::GptOssSeparatedMxfp4,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::HunYuanDenseV1,
        architectures: &[CanonicalGgufArchitecture::HunYuanDense],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::HunYuanMoEV1,
        architectures: &[CanonicalGgufArchitecture::HunYuanMoe],
        layouts: &[GgufLayout::Direct, GgufLayout::StackedExperts],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qwen3Next,
        architectures: &[CanonicalGgufArchitecture::Qwen3Next],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::Qwen3NextSplitQkvzGroupedBa,
            GgufLayout::ShiftedRmsNorm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qwen3_5,
        architectures: &[CanonicalGgufArchitecture::Qwen35],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::PerLayerInventory,
            GgufLayout::Qwen35SplitQkvzSplitBetaAlpha,
            GgufLayout::ShiftedRmsNorm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qwen3_5Moe,
        architectures: &[CanonicalGgufArchitecture::Qwen35Moe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::Qwen35SplitQkvzSplitBetaAlpha,
            GgufLayout::ShiftedRmsNorm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qwen4Exp,
        architectures: &[CanonicalGgufArchitecture::Qwen4Exp],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::Qwen35SplitQkvzSplitBetaAlpha,
            GgufLayout::ShiftedRmsNorm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::CloverMoe,
        architectures: &[CanonicalGgufArchitecture::CloverMoe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::Qwen35SplitQkvzSplitBetaAlpha,
            GgufLayout::ShiftedRmsNorm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Lfm2,
        architectures: &[CanonicalGgufArchitecture::Lfm2],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::PerLayerInventory,
            GgufLayout::SqueezedShortConv,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Lfm3,
        architectures: &[CanonicalGgufArchitecture::Lfm3],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::PerLayerInventory,
            GgufLayout::SqueezedShortConv,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Inkling2Loop,
        architectures: &[CanonicalGgufArchitecture::Inkling2Loop],
        layouts: &[GgufLayout::Direct, GgufLayout::StackedExperts],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Lfm2Moe,
        architectures: &[CanonicalGgufArchitecture::Lfm2Moe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::SqueezedShortConv,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::FalconH1,
        architectures: &[CanonicalGgufArchitecture::FalconH1],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSsm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Mamba2,
        architectures: &[CanonicalGgufArchitecture::Mamba2],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSsm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Mamba,
        architectures: &[CanonicalGgufArchitecture::Mamba],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSsm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Rwkv6,
        architectures: &[CanonicalGgufArchitecture::Rwkv6],
        layouts: &[GgufLayout::Direct, GgufLayout::PerLayerInventory],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Rwkv7,
        architectures: &[CanonicalGgufArchitecture::Rwkv7],
        layouts: &[GgufLayout::Direct, GgufLayout::PerLayerInventory],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Arwkv,
        architectures: &[CanonicalGgufArchitecture::Arwkv7],
        layouts: &[GgufLayout::Direct, GgufLayout::PerLayerInventory],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::KimiLinear,
        architectures: &[CanonicalGgufArchitecture::KimiLinear],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Raon1Mini,
        architectures: &[CanonicalGgufArchitecture::Raon1Mini],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::KimiK3,
        architectures: &[
            CanonicalGgufArchitecture::KimiK3,
            CanonicalGgufArchitecture::KimiK31,
        ],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Qrwkv6,
        architectures: &[CanonicalGgufArchitecture::Rwkv6Qwen2],
        layouts: &[GgufLayout::Direct, GgufLayout::PerLayerInventory],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Jamba,
        architectures: &[CanonicalGgufArchitecture::Jamba],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSsm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::FalconMamba,
        architectures: &[CanonicalGgufArchitecture::Mamba],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSsm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::NemotronH,
        architectures: &[
            CanonicalGgufArchitecture::NemotronH,
            CanonicalGgufArchitecture::NemotronHMoe,
        ],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSsm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::NemotronHPuzzle,
        architectures: &[
            CanonicalGgufArchitecture::NemotronH,
            CanonicalGgufArchitecture::NemotronHMoe,
        ],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
            GgufLayout::GraniteSsm,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::SeedOss,
        architectures: &[CanonicalGgufArchitecture::SeedOss],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::T5,
        architectures: &[CanonicalGgufArchitecture::T5],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Llada,
        architectures: &[CanonicalGgufArchitecture::Llada],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Dream,
        architectures: &[CanonicalGgufArchitecture::Dream],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::LladaMoe,
        architectures: &[CanonicalGgufArchitecture::LladaMoe],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Rnd1,
        architectures: &[CanonicalGgufArchitecture::Rnd1],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Chameleon,
        architectures: &[CanonicalGgufArchitecture::Chameleon],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Afmoe,
        architectures: &[
            CanonicalGgufArchitecture::Afmoe,
            CanonicalGgufArchitecture::Laguna,
            CanonicalGgufArchitecture::Kolibri1,
            CanonicalGgufArchitecture::Bienenelfe1,
        ],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Spark2_5,
        architectures: &[CanonicalGgufArchitecture::Spark2_5],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::SmallThinker,
        architectures: &[CanonicalGgufArchitecture::SmallThinker],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GroveMoe,
        architectures: &[CanonicalGgufArchitecture::GroveMoe],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Gpt2,
        architectures: &[CanonicalGgufArchitecture::Gpt2],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Bloom,
        architectures: &[CanonicalGgufArchitecture::Bloom],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Mpt,
        architectures: &[CanonicalGgufArchitecture::Mpt],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Falcon,
        architectures: &[CanonicalGgufArchitecture::Falcon],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::BigCode,
        architectures: &[
            CanonicalGgufArchitecture::StarCoder,
            CanonicalGgufArchitecture::CodeShell,
        ],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::StableLm,
        architectures: &[CanonicalGgufArchitecture::StableLm],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Xverse,
        architectures: &[CanonicalGgufArchitecture::Xverse],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Orion,
        architectures: &[CanonicalGgufArchitecture::Orion],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Grok,
        architectures: &[CanonicalGgufArchitecture::Grok],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Nemotron,
        architectures: &[CanonicalGgufArchitecture::Nemotron],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Dbrx,
        architectures: &[CanonicalGgufArchitecture::Dbrx],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Arctic,
        architectures: &[CanonicalGgufArchitecture::Arctic],
        layouts: &[GgufLayout::ConverterPermutedQk],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Talkie,
        architectures: &[CanonicalGgufArchitecture::Talkie],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::OpenElm,
        architectures: &[CanonicalGgufArchitecture::OpenElm],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Deci,
        architectures: &[CanonicalGgufArchitecture::Deci],
        layouts: &[GgufLayout::ConverterPermutedQk],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Plm,
        architectures: &[CanonicalGgufArchitecture::Plm],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::HrmText,
        architectures: &[CanonicalGgufArchitecture::HrmText],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Maincoder,
        architectures: &[CanonicalGgufArchitecture::Maincoder],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::MaionCoder,
        architectures: &[CanonicalGgufArchitecture::MaionCoder],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::MiniCpm5Moe,
        architectures: &[CanonicalGgufArchitecture::MiniCpm5Moe],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Metis16,
        architectures: &[CanonicalGgufArchitecture::Metis16],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Limite,
        architectures: &[CanonicalGgufArchitecture::Limite],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Quark,
        architectures: &[CanonicalGgufArchitecture::Quark],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::DomynEdge,
        architectures: &[CanonicalGgufArchitecture::DomynEdge],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::ChatGlm,
        architectures: &[CanonicalGgufArchitecture::ChatGlm],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Refact,
        architectures: &[CanonicalGgufArchitecture::Refact],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Baichuan,
        architectures: &[CanonicalGgufArchitecture::Baichuan],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::GptNeoX,
        architectures: &[CanonicalGgufArchitecture::GptNeoX],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Flint,
        architectures: &[CanonicalGgufArchitecture::Flint],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Mellum,
        architectures: &[CanonicalGgufArchitecture::Mellum],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Aion,
        architectures: &[CanonicalGgufArchitecture::Aion],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Ricursive,
        architectures: &[CanonicalGgufArchitecture::Ricursive],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Zaya1,
        architectures: &[CanonicalGgufArchitecture::Zaya1],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Ergo,
        architectures: &[CanonicalGgufArchitecture::Ergo],
        layouts: &[GgufLayout::Direct, GgufLayout::StackedExperts],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::K2Horizon,
        architectures: &[CanonicalGgufArchitecture::K2Horizon],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::BailingMoe,
        architectures: &[CanonicalGgufArchitecture::BailingMoe],
        layouts: &[GgufLayout::ConverterPermutedQk],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::BailingMoeV2,
        architectures: &[CanonicalGgufArchitecture::BailingMoe2],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::SarvamMoe,
        architectures: &[CanonicalGgufArchitecture::BailingMoe2],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::BailingMoeV3,
        architectures: &[CanonicalGgufArchitecture::BailingMoe3],
        layouts: &[GgufLayout::Direct, GgufLayout::SplitMlaKvB],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::MiniCpm,
        architectures: &[CanonicalGgufArchitecture::MiniCpm],
        layouts: &[GgufLayout::ConverterPermutedQk],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::MiniCpm3,
        architectures: &[CanonicalGgufArchitecture::MiniCpm3],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Arcee,
        architectures: &[CanonicalGgufArchitecture::Arcee],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Apertus,
        architectures: &[CanonicalGgufArchitecture::Apertus],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Nanbeige,
        architectures: &[CanonicalGgufArchitecture::Nanbeige],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Jais2,
        architectures: &[CanonicalGgufArchitecture::Jais2],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Plamo,
        architectures: &[CanonicalGgufArchitecture::Plamo],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Plamo2,
        architectures: &[CanonicalGgufArchitecture::Plamo2],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Plamo3,
        architectures: &[CanonicalGgufArchitecture::Plamo3],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Jais,
        architectures: &[CanonicalGgufArchitecture::Jais],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Beam,
        architectures: &[CanonicalGgufArchitecture::Beam],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Maple,
        architectures: &[CanonicalGgufArchitecture::Maple],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::BitNet,
        architectures: &[
            CanonicalGgufArchitecture::BitNet,
            CanonicalGgufArchitecture::BitNetB158,
            CanonicalGgufArchitecture::BitNet25,
        ],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Exaone,
        architectures: &[CanonicalGgufArchitecture::Exaone],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Cohere,
        architectures: &[CanonicalGgufArchitecture::CommandR],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Cohere2,
        architectures: &[CanonicalGgufArchitecture::Cohere2],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Cohere2Moe,
        architectures: &[CanonicalGgufArchitecture::Cohere2Moe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::FusedGateUp,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Dots1,
        architectures: &[CanonicalGgufArchitecture::Dots1],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::FusedGateUp,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Dots3Note,
        architectures: &[CanonicalGgufArchitecture::Dots3Note],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Hy3,
        architectures: &[CanonicalGgufArchitecture::HyV3],
        layouts: &[GgufLayout::Direct, GgufLayout::StackedExperts],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Hy4,
        architectures: &[CanonicalGgufArchitecture::HyV4],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Hy4Flash,
        architectures: &[CanonicalGgufArchitecture::HyV4Flash],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Xing4_0,
        architectures: &[CanonicalGgufArchitecture::Xing4_0],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::SplitMlaKvB,
            GgufLayout::StackedExperts,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Step3p5,
        architectures: &[CanonicalGgufArchitecture::Step35],
        layouts: &[GgufLayout::Direct, GgufLayout::StackedExperts],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::MimoV2,
        architectures: &[CanonicalGgufArchitecture::Mimo2],
        layouts: &[GgufLayout::Direct, GgufLayout::StackedExperts],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::ExaoneMoe,
        architectures: &[CanonicalGgufArchitecture::ExaoneMoe],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Exaone4,
        architectures: &[CanonicalGgufArchitecture::Exaone4],
        layouts: &[GgufLayout::Direct],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::Minimax01,
        architectures: &[CanonicalGgufArchitecture::Minimax01],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::MinimaxM2,
        architectures: &[CanonicalGgufArchitecture::MinimaxM2],
        layouts: &[GgufLayout::Direct, GgufLayout::StackedExperts],
    },
    NativeModelAdapter {
        loader: NormalLoaderType::MinimaxM3,
        architectures: &[CanonicalGgufArchitecture::MinimaxM3],
        layouts: &[
            GgufLayout::Direct,
            GgufLayout::StackedExperts,
            GgufLayout::PerLayerInventory,
        ],
    },
];

impl GgufSchema {
    pub fn validate(&self, descriptor: &GgufDescriptor<'_>) -> Result<(), NormalGgufRegistryError> {
        if self.architecture != descriptor.architecture {
            return Err(NormalGgufRegistryError::SchemaArchitectureMismatch {
                expected: self.architecture,
                actual: descriptor.architecture,
            });
        }

        for pattern in COMMON_METADATA_REQUIREMENTS
            .iter()
            .chain(self.required_metadata)
        {
            if !descriptor.has_metadata(pattern) {
                return Err(NormalGgufRegistryError::MissingMetadata {
                    architecture: self.architecture,
                    pattern,
                });
            }
        }

        for alternatives in COMMON_METADATA_ALTERNATIVES {
            if !alternatives
                .iter()
                .any(|pattern| descriptor.has_metadata(pattern))
            {
                return Err(NormalGgufRegistryError::MissingMetadataAlternative {
                    architecture: self.architecture,
                    alternatives,
                });
            }
        }

        for marker in COMMON_TENSOR_REQUIREMENTS
            .iter()
            .chain(self.required_tensors)
        {
            if !descriptor.has_tensor(marker) {
                return Err(NormalGgufRegistryError::MissingTensor {
                    architecture: self.architecture,
                    marker,
                });
            }
        }

        for pattern in self.unsupported_metadata {
            if descriptor.has_metadata(pattern) {
                return Err(NormalGgufRegistryError::UnsupportedMetadata {
                    architecture: self.architecture,
                    pattern,
                });
            }
        }

        Ok(())
    }
}

pub fn schema_for(architecture: CanonicalGgufArchitecture) -> &'static GgufSchema {
    GGUF_SCHEMAS
        .iter()
        .find(|schema| schema.architecture == architecture)
        .expect("canonical GGUF architecture is missing its schema")
}

pub fn adapter_for(loader: &NormalLoaderType) -> Option<&'static NativeModelAdapter> {
    NORMAL_MODEL_ADAPTERS
        .iter()
        .find(|adapter| &adapter.loader == loader)
}

pub fn resolve_native_adapter(
    descriptor: &GgufDescriptor<'_>,
    explicit_override: Option<NormalLoaderType>,
) -> Result<ResolvedNativeModelAdapter, NormalGgufRegistryError> {
    let schema = schema_for(descriptor.architecture);
    schema.validate(descriptor)?;

    if let Some(loader) = explicit_override {
        let Some(adapter) = adapter_for(&loader) else {
            return Err(NormalGgufRegistryError::NoAdapter(descriptor.architecture));
        };
        if !adapter.architectures.contains(&descriptor.architecture) {
            return Err(NormalGgufRegistryError::ExplicitOverrideIncompatible {
                architecture: descriptor.architecture,
                loader,
            });
        }
        return Ok(ResolvedNativeModelAdapter {
            adapter,
            reason: ResolutionReason::ExplicitOverride,
        });
    }

    if descriptor.architecture == CanonicalGgufArchitecture::Llama {
        let (loader, reason) = if descriptor.has_metadata("{arch}.expert_count")
            || descriptor.has_tensor(".ffn_gate_exps.")
        {
            (NormalLoaderType::Mixtral, ResolutionReason::ExpertInventory)
        } else if descriptor.has_metadata("{arch}.attention.sliding_window") {
            (NormalLoaderType::Mistral, ResolutionReason::SlidingWindow)
        } else if llama_mistral_identity_hint(descriptor) {
            return Err(
                NormalGgufRegistryError::MistralIdentityRequiresExternalConfig {
                    architecture: descriptor.architecture,
                },
            );
        } else {
            (NormalLoaderType::Llama, ResolutionReason::DenseLlamaDefault)
        };
        return Ok(ResolvedNativeModelAdapter {
            adapter: adapter_for(&loader).expect("llama resolver references a missing adapter"),
            reason,
        });
    }

    if descriptor.architecture == CanonicalGgufArchitecture::DeepSeek2 {
        let (loader, reason) = if let Some(loader) = deepseek2_identity_hint(descriptor) {
            (loader, ResolutionReason::ModelIdentity)
        } else if !descriptor.has_tensor(".exp_probs_b") {
            (
                NormalLoaderType::DeepSeekV2,
                ResolutionReason::TensorInventory,
            )
        } else {
            // GLM-4.7-Flash's decoder is DeepSeek-V3's with fewer options, so a file of neither name runs on it
            (
                NormalLoaderType::DeepSeekV3,
                ResolutionReason::TensorInventory,
            )
        };
        return Ok(ResolvedNativeModelAdapter {
            adapter: adapter_for(&loader).expect("deepseek2 resolver references a missing adapter"),
            reason,
        });
    }

    // a Puzzle checkpoint's GGUF carries its per-layer experts in arrays, which `nemotron_h` reads as they are
    if matches!(
        descriptor.architecture,
        CanonicalGgufArchitecture::NemotronH | CanonicalGgufArchitecture::NemotronHMoe
    ) {
        return Ok(ResolvedNativeModelAdapter {
            adapter: adapter_for(&NormalLoaderType::NemotronH)
                .expect("nemotron_h resolver references a missing adapter"),
            reason: ResolutionReason::ModelIdentity,
        });
    }

    // Falcon-Mamba is `mamba` with `ssm.dt_b_c_rms` set, which the synthesized config carries to the one loader both
    // run on
    if descriptor.architecture == CanonicalGgufArchitecture::Mamba {
        return Ok(ResolvedNativeModelAdapter {
            adapter: adapter_for(&NormalLoaderType::Mamba)
                .expect("mamba resolver references a missing adapter"),
            reason: ResolutionReason::ModelIdentity,
        });
    }

    if descriptor.architecture == CanonicalGgufArchitecture::Olmo2 {
        let loader = if descriptor.has_metadata("{arch}.attention.sliding_window_pattern") {
            NormalLoaderType::Olmo3
        } else {
            NormalLoaderType::Olmo2
        };
        return Ok(ResolvedNativeModelAdapter {
            adapter: adapter_for(&loader).expect("olmo2 resolver references a missing adapter"),
            reason: ResolutionReason::SlidingWindow,
        });
    }

    if descriptor.architecture == CanonicalGgufArchitecture::GraniteSwa {
        let loader = if descriptor.has_metadata("{arch}.expert_count") {
            NormalLoaderType::GraniteMoeSwa
        } else {
            NormalLoaderType::GraniteSwa
        };
        return Ok(ResolvedNativeModelAdapter {
            adapter: adapter_for(&loader)
                .expect("granite_swa resolver references a missing adapter"),
            reason: ResolutionReason::ExpertInventory,
        });
    }

    if descriptor.architecture == CanonicalGgufArchitecture::GraniteMoe {
        // llama.cpp writes Granite MoE with a shared expert under `granitemoe`, plus the shexp tensors
        let loader = if descriptor.has_tensor(".ffn_gate_shexp.") {
            NormalLoaderType::GraniteMoeShared
        } else {
            NormalLoaderType::GraniteMoe
        };
        return Ok(ResolvedNativeModelAdapter {
            adapter: adapter_for(&loader)
                .expect("granitemoe resolver references a missing adapter"),
            reason: ResolutionReason::TensorInventory,
        });
    }

    if descriptor.architecture == CanonicalGgufArchitecture::BailingMoe2 {
        // Sarvam-30B's files say nothing of it, and are Ling 2.0's in every value
        return Ok(ResolvedNativeModelAdapter {
            adapter: adapter_for(&NormalLoaderType::BailingMoeV2)
                .expect("bailingmoe2 resolver references a missing adapter"),
            reason: ResolutionReason::SingleCandidate,
        });
    }

    if schema.compatible_loaders.len() != 1 {
        return Err(NormalGgufRegistryError::AmbiguousArchitecture {
            architecture: descriptor.architecture,
            candidates: schema.compatible_loaders,
        });
    }

    let adapter = adapter_for(&schema.compatible_loaders[0])
        .ok_or(NormalGgufRegistryError::NoAdapter(descriptor.architecture))?;
    Ok(ResolvedNativeModelAdapter {
        adapter,
        reason: ResolutionReason::SingleCandidate,
    })
}

fn llama_mistral_identity_hint(descriptor: &GgufDescriptor<'_>) -> bool {
    descriptor
        .general_basename
        .or(descriptor.general_name)
        .is_some_and(|identity| {
            identity
                .split(|character: char| !character.is_ascii_alphanumeric())
                .find(|component| !component.is_empty())
                .is_some_and(|component| component.eq_ignore_ascii_case("mistral"))
        })
}

fn deepseek2_identity_hint(descriptor: &GgufDescriptor<'_>) -> Option<NormalLoaderType> {
    descriptor
        .general_name
        .into_iter()
        .chain(descriptor.general_basename)
        .find_map(|identity| {
            let compact = identity
                .chars()
                .filter(|character| character.is_ascii_alphanumeric())
                .map(|character| character.to_ascii_lowercase())
                .collect::<String>();
            if compact.contains("glm4") {
                Some(NormalLoaderType::GLM4MoeLite)
            } else if compact.contains("deepseekv3") || compact.contains("deepseekr1") {
                Some(NormalLoaderType::DeepSeekV3)
            } else if compact.contains("deepseekv2")
                || compact.contains("deepseekcoderv2")
                || compact.contains("deepseekllmv2")
            {
                Some(NormalLoaderType::DeepSeekV2)
            } else {
                None
            }
        })
}

fn metadata_key_matches(architecture: CanonicalGgufArchitecture, pattern: &str, key: &str) -> bool {
    let Some(suffix) = pattern.strip_prefix("{arch}") else {
        return key == pattern;
    };
    key.strip_prefix(architecture.as_str()) == Some(suffix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use strum::IntoEnumIterator;

    fn expand_metadata(architecture: CanonicalGgufArchitecture, pattern: &str) -> String {
        pattern.replace("{arch}", architecture.as_str())
    }

    fn valid_fixture(
        schema: &GgufSchema,
        extra_metadata: &[&str],
        extra_tensors: &[&str],
    ) -> (Vec<String>, Vec<String>) {
        let mut metadata = COMMON_METADATA_REQUIREMENTS
            .iter()
            .chain(schema.required_metadata)
            .map(|pattern| expand_metadata(schema.architecture, pattern))
            .collect::<Vec<_>>();
        metadata.extend(
            COMMON_METADATA_ALTERNATIVES
                .iter()
                .map(|alternatives| expand_metadata(schema.architecture, alternatives[0])),
        );
        metadata.extend(
            extra_metadata
                .iter()
                .map(|pattern| expand_metadata(schema.architecture, pattern)),
        );

        let mut tensors = COMMON_TENSOR_REQUIREMENTS
            .iter()
            .chain(schema.required_tensors)
            .map(ToString::to_string)
            .collect::<Vec<_>>();
        tensors.extend(extra_tensors.iter().map(ToString::to_string));
        (metadata, tensors)
    }

    fn descriptor_from_fixture<'a>(
        schema: &GgufSchema,
        metadata: &'a [String],
        tensors: &'a [String],
    ) -> GgufDescriptor<'a> {
        let metadata = metadata.iter().map(String::as_str).collect::<Vec<_>>();
        let tensors = tensors.iter().map(String::as_str).collect::<Vec<_>>();
        GgufDescriptor::new(
            schema.architecture.as_str(),
            Box::leak(metadata.into_boxed_slice()),
            Box::leak(tensors.into_boxed_slice()),
        )
        .unwrap()
    }

    #[test]
    fn normal_loader_registry_is_exhaustive() {
        assert_eq!(NormalLoaderType::iter().count(), NORMAL_LOADER_TYPE_COUNT);

        let mut loaders = HashSet::new();
        for adapter in NORMAL_MODEL_ADAPTERS {
            assert!(loaders.insert(adapter.loader.to_string()));
        }
        for loader in NormalLoaderType::iter() {
            assert_ne!(
                loaders.contains(&loader.to_string()),
                LOADERS_WITHOUT_GGUF.contains(&loader),
                "{loader}"
            );
        }
    }

    #[test]
    fn canonical_schema_registry_is_exhaustive_and_round_trips() {
        assert_eq!(GGUF_SCHEMAS.len(), CANONICAL_GGUF_ARCHITECTURE_COUNT);
        let mut architectures = HashSet::new();
        for schema in GGUF_SCHEMAS {
            assert!(architectures.insert(schema.architecture));
            assert_eq!(
                schema
                    .architecture
                    .as_str()
                    .parse::<CanonicalGgufArchitecture>()
                    .unwrap(),
                schema.architecture
            );
            assert_eq!(
                schema
                    .architecture
                    .as_str()
                    .to_ascii_uppercase()
                    .parse::<CanonicalGgufArchitecture>()
                    .unwrap(),
                schema.architecture
            );
        }
        assert!("qwen3_moe".parse::<CanonicalGgufArchitecture>().is_err());
    }

    #[test]
    fn single_model_architectures_resolve_without_an_override() {
        for (architecture, loader) in [
            (
                CanonicalGgufArchitecture::SeedOss,
                NormalLoaderType::SeedOss,
            ),
            (
                CanonicalGgufArchitecture::HunYuanMoe,
                NormalLoaderType::HunYuanMoEV1,
            ),
        ] {
            let schema = schema_for(architecture);
            let (metadata, tensors) = valid_fixture(schema, &[], &[]);
            let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
            let resolved = resolve_native_adapter(&descriptor, None).unwrap();
            assert_eq!(resolved.adapter.loader, loader);
        }
    }

    #[test]
    fn schema_and_adapter_coverage_is_reciprocal() {
        for schema in GGUF_SCHEMAS {
            assert!(!schema.compatible_loaders.is_empty());
            for loader in schema.compatible_loaders {
                let adapter = adapter_for(loader).unwrap();
                assert!(adapter.architectures.contains(&schema.architecture));
            }
        }
        for adapter in NORMAL_MODEL_ADAPTERS {
            assert!(!adapter.architectures.is_empty());
            assert!(!adapter.layouts.is_empty());
            for architecture in adapter.architectures {
                assert!(
                    schema_for(*architecture)
                        .compatible_loaders
                        .contains(&adapter.loader)
                );
            }
        }
    }

    #[test]
    fn every_schema_accepts_its_minimal_valid_fixture() {
        for schema in GGUF_SCHEMAS {
            let (metadata, tensors) = valid_fixture(schema, &[], &[]);
            let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
            schema.validate(&descriptor).unwrap();
        }
    }

    #[test]
    fn rope_pairing_matches_converter_layouts() {
        let adjacent = [
            CanonicalGgufArchitecture::Llama,
            CanonicalGgufArchitecture::Mistral3,
            CanonicalGgufArchitecture::DeepSeek2,
            CanonicalGgufArchitecture::Mistral4,
            CanonicalGgufArchitecture::MistralLarge4,
            CanonicalGgufArchitecture::DeepSeek32,
            CanonicalGgufArchitecture::DeepSeek4,
            CanonicalGgufArchitecture::DeepSeek41,
            CanonicalGgufArchitecture::Glm4,
            CanonicalGgufArchitecture::GlmDsa,
            CanonicalGgufArchitecture::GlmLoop,
            CanonicalGgufArchitecture::Glm5Next,
            CanonicalGgufArchitecture::NemoChonk,
            CanonicalGgufArchitecture::HyV4,
            CanonicalGgufArchitecture::HyV4Flash,
            CanonicalGgufArchitecture::Xing4_0,
            CanonicalGgufArchitecture::SmolLm3,
            CanonicalGgufArchitecture::Granite,
            CanonicalGgufArchitecture::GraniteMoe,
            CanonicalGgufArchitecture::GraniteHybrid,
            CanonicalGgufArchitecture::GraniteSwa,
            CanonicalGgufArchitecture::Olmo,
            CanonicalGgufArchitecture::ChatGlm,
            CanonicalGgufArchitecture::Maincoder,
            CanonicalGgufArchitecture::Xverse,
            CanonicalGgufArchitecture::Ernie45,
            CanonicalGgufArchitecture::Ernie45Moe,
            CanonicalGgufArchitecture::InternLm2,
            CanonicalGgufArchitecture::MiniCpm,
            CanonicalGgufArchitecture::Arcee,
            CanonicalGgufArchitecture::CommandR,
            CanonicalGgufArchitecture::Cohere2,
            CanonicalGgufArchitecture::Cohere2Moe,
            CanonicalGgufArchitecture::Dots3Note,
            CanonicalGgufArchitecture::Nanbeige,
            CanonicalGgufArchitecture::Chameleon,
            CanonicalGgufArchitecture::Llada,
            CanonicalGgufArchitecture::BailingMoe,
            CanonicalGgufArchitecture::BailingMoe3,
            CanonicalGgufArchitecture::Baichuan,
            CanonicalGgufArchitecture::Arctic,
            CanonicalGgufArchitecture::Deci,
            CanonicalGgufArchitecture::Plm,
            CanonicalGgufArchitecture::Limite,
        ];
        for architecture in adjacent {
            assert_eq!(schema_for(architecture).rope_pairing, RopePairing::Adjacent);
        }
        for schema in GGUF_SCHEMAS {
            if !adjacent.contains(&schema.architecture) {
                assert_eq!(schema.rope_pairing, RopePairing::HalfSplit);
            }
        }
    }

    #[test]
    fn exceptional_layouts_are_declared() {
        let cases = [
            (NormalLoaderType::Gemma, GgufLayout::ShiftedRmsNorm),
            (NormalLoaderType::Gemma2, GgufLayout::ShiftedRmsNorm),
            (NormalLoaderType::DeepSeekV2, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::DeepSeekV3, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::Mistral4, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::MistralLarge4, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::DeepSeekV32, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::GLM4MoeLite, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::GlmMoeDsa, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::GlmLoop, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::Glm5Next, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::Dots3Note, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::Hy4, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::Hy4Flash, GgufLayout::SplitMlaKvB),
            (NormalLoaderType::Xing4_0, GgufLayout::SplitMlaKvB),
            (
                NormalLoaderType::GraniteMoeHybrid,
                GgufLayout::GraniteSplitGateUp,
            ),
            (NormalLoaderType::GptOss, GgufLayout::GptOssSeparatedMxfp4),
            (
                NormalLoaderType::Qwen3Next,
                GgufLayout::Qwen3NextSplitQkvzGroupedBa,
            ),
            (
                NormalLoaderType::Qwen3_5,
                GgufLayout::Qwen35SplitQkvzSplitBetaAlpha,
            ),
        ];
        for (loader, layout) in cases {
            assert!(adapter_for(&loader).unwrap().layouts.contains(&layout));
        }
    }

    #[test]
    fn llama_inventory_resolution_is_deterministic() {
        let schema = schema_for(CanonicalGgufArchitecture::Llama);

        let (dense_metadata, dense_tensors) = valid_fixture(schema, &[], &[]);
        let descriptor = descriptor_from_fixture(schema, &dense_metadata, &dense_tensors);
        let resolved = resolve_native_adapter(&descriptor, None).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::Llama);
        assert_eq!(resolved.reason, ResolutionReason::DenseLlamaDefault);

        let (metadata, tensors) = valid_fixture(schema, &["{arch}.attention.sliding_window"], &[]);
        let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
        let resolved = resolve_native_adapter(&descriptor, None).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::Mistral);
        assert_eq!(resolved.reason, ResolutionReason::SlidingWindow);

        let (metadata, tensors) = valid_fixture(
            schema,
            &["{arch}.expert_count"],
            &["blk.0.ffn_gate_exps.weight"],
        );
        let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
        let resolved = resolve_native_adapter(&descriptor, None).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::Mixtral);
        assert_eq!(resolved.reason, ResolutionReason::ExpertInventory);

        for (name, basename) in [
            (Some("Mistral 7B Instruct v0.3"), None),
            (Some("Mistral Small 24B Instruct 2501"), None),
            (None, Some("Mistral-Nemo")),
        ] {
            let descriptor = descriptor_from_fixture(schema, &dense_metadata, &dense_tensors)
                .with_model_identity(name, basename);
            let error = resolve_native_adapter(&descriptor, None).unwrap_err();
            assert!(matches!(
                error,
                NormalGgufRegistryError::MistralIdentityRequiresExternalConfig {
                    architecture: CanonicalGgufArchitecture::Llama
                }
            ));
            assert!(error.to_string().contains("--tok-model-id"));
        }

        for (name, basename) in [
            (Some("Llama 3.1 8B Instruct"), None),
            (Some("SmolLM2 1.7B Instruct"), None),
            (Some("Mixtral 8x7B Instruct v0.1"), None),
            (Some("Ministral 8B Instruct 2410"), None),
            (Some("Ministral 3 14B Instruct 2512"), None),
            (Some("OpenHermes 2.5 Mistral 7B"), Some("OpenHermes")),
            (Some("Mistral 7B Instruct"), Some("OpenHermes")),
        ] {
            let descriptor = descriptor_from_fixture(schema, &dense_metadata, &dense_tensors)
                .with_model_identity(name, basename);
            let resolved = resolve_native_adapter(&descriptor, None).unwrap();
            assert_eq!(resolved.adapter.loader, NormalLoaderType::Llama);
            assert_eq!(resolved.reason, ResolutionReason::DenseLlamaDefault);
        }

        let descriptor = descriptor_from_fixture(schema, &dense_metadata, &dense_tensors)
            .with_model_identity(Some("Mistral 7B Instruct v0.3"), Some("Mistral"));
        let resolved = resolve_native_adapter(&descriptor, Some(NormalLoaderType::Llama)).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::Llama);
        assert_eq!(resolved.reason, ResolutionReason::ExplicitOverride);

        let resolved =
            resolve_native_adapter(&descriptor, Some(NormalLoaderType::Mistral)).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::Mistral);
        assert_eq!(resolved.reason, ResolutionReason::ExplicitOverride);
    }

    #[test]
    fn deepseek2_resolves_identity_inventory_and_explicit_override() {
        let schema = schema_for(CanonicalGgufArchitecture::DeepSeek2);
        let (metadata, tensors) = valid_fixture(schema, &[], &[]);
        let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
        let resolved = resolve_native_adapter(&descriptor, None).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::DeepSeekV2);
        assert_eq!(resolved.reason, ResolutionReason::TensorInventory);

        let (metadata, tensors) = valid_fixture(schema, &[], &["blk.0.exp_probs_b"]);
        let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
        let resolved = resolve_native_adapter(&descriptor, None).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::DeepSeekV3);
        assert_eq!(resolved.reason, ResolutionReason::TensorInventory);

        for (name, basename, expected) in [
            (
                Some("DeepSeek-Coder-V2-Instruct"),
                None,
                NormalLoaderType::DeepSeekV2,
            ),
            (Some("DeepSeek-R1"), None, NormalLoaderType::DeepSeekV3),
            (None, Some("GLM-4.5-Air"), NormalLoaderType::GLM4MoeLite),
        ] {
            let descriptor = descriptor_from_fixture(schema, &metadata, &tensors)
                .with_model_identity(name, basename);
            let resolved = resolve_native_adapter(&descriptor, None).unwrap();
            assert_eq!(resolved.adapter.loader, expected);
            assert_eq!(resolved.reason, ResolutionReason::ModelIdentity);
        }

        let descriptor = descriptor_from_fixture(schema, &metadata, &tensors)
            .with_model_identity(Some("GLM-4.5-Air"), None);
        let resolved =
            resolve_native_adapter(&descriptor, Some(NormalLoaderType::DeepSeekV3)).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::DeepSeekV3);
        assert_eq!(resolved.reason, ResolutionReason::ExplicitOverride);

        let error = resolve_native_adapter(&descriptor, Some(NormalLoaderType::Qwen3)).unwrap_err();
        assert!(matches!(
            error,
            NormalGgufRegistryError::ExplicitOverrideIncompatible { .. }
        ));
    }

    #[test]
    fn unsupported_semantics_fail_validation() {
        for architecture in [
            CanonicalGgufArchitecture::Glm4,
            CanonicalGgufArchitecture::Glm4Moe,
        ] {
            let schema = schema_for(architecture);
            let (metadata, tensors) =
                valid_fixture(schema, &["{arch}.rope.dimension_sections"], &[]);
            let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
            assert!(schema.validate(&descriptor).is_ok());
        }

        let schema = schema_for(CanonicalGgufArchitecture::Mistral3);
        let (metadata, tensors) =
            valid_fixture(schema, &["{arch}.attention.temperature_scale"], &[]);
        let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
        assert!(schema.validate(&descriptor).is_ok());
    }

    #[test]
    fn missing_required_metadata_and_tensors_fail_validation() {
        let schema = schema_for(CanonicalGgufArchitecture::Qwen3Next);
        let (metadata, tensors) = valid_fixture(schema, &[], &[]);

        let metadata_without_ssm = metadata
            .iter()
            .filter(|key| !key.ends_with(".ssm.state_size"))
            .map(String::as_str)
            .collect::<Vec<_>>();
        let tensor_refs = tensors.iter().map(String::as_str).collect::<Vec<_>>();
        let descriptor = GgufDescriptor::new(
            schema.architecture.as_str(),
            &metadata_without_ssm,
            &tensor_refs,
        )
        .unwrap();
        assert!(matches!(
            schema.validate(&descriptor),
            Err(NormalGgufRegistryError::MissingMetadata { .. })
        ));

        let metadata_refs = metadata.iter().map(String::as_str).collect::<Vec<_>>();
        let tensors_without_ssm = tensors
            .iter()
            .filter(|name| !name.contains(".ssm_a"))
            .map(String::as_str)
            .collect::<Vec<_>>();
        let descriptor = GgufDescriptor::new(
            schema.architecture.as_str(),
            &metadata_refs,
            &tensors_without_ssm,
        )
        .unwrap();
        assert!(matches!(
            schema.validate(&descriptor),
            Err(NormalGgufRegistryError::MissingTensor { .. })
        ));
    }

    #[test]
    fn qwen35moe_metadata_and_inventory_resolve_to_moe_text() {
        let metadata = [
            "general.architecture",
            "qwen35moe.context_length",
            "qwen35moe.embedding_length",
            "qwen35moe.block_count",
            "qwen35moe.attention.head_count",
            "qwen35moe.vocab_size",
            "qwen35moe.attention.layer_norm_rms_epsilon",
            "qwen35moe.expert_count",
            "qwen35moe.expert_used_count",
            "qwen35moe.expert_feed_forward_length",
            "qwen35moe.full_attention_interval",
            "qwen35moe.rope.dimension_sections",
            "qwen35moe.ssm.conv_kernel",
            "qwen35moe.ssm.group_count",
            "qwen35moe.ssm.inner_size",
            "qwen35moe.ssm.state_size",
            "qwen35moe.ssm.time_step_rank",
        ];
        let tensors = [
            "token_embd.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
            "blk.0.ssm_a",
            "blk.0.ssm_conv1d.weight",
            "blk.0.ssm_alpha.weight",
            "blk.0.ssm_beta.weight",
        ];
        let descriptor = GgufDescriptor::new("qwen35moe", &metadata, &tensors).unwrap();
        assert_eq!(
            descriptor.architecture,
            CanonicalGgufArchitecture::Qwen35Moe
        );
        schema_for(descriptor.architecture)
            .validate(&descriptor)
            .unwrap();
        let resolved = resolve_native_adapter(&descriptor, None).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::Qwen3_5Moe);
        assert_eq!(resolved.reason, ResolutionReason::SingleCandidate);
    }

    #[test]
    fn qwen4exp_with_merged_beta_alpha_resolves_to_flash_next() {
        let schema = schema_for(CanonicalGgufArchitecture::Qwen4Exp);
        let (metadata, mut tensors) = valid_fixture(schema, &[], &[]);
        tensors.retain(|name| !name.contains(".ssm_alpha.") && !name.contains(".ssm_beta."));
        tensors.push("blk.0.ssm_beta_alpha.weight".to_string());
        let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
        schema.validate(&descriptor).unwrap();
        let resolved = resolve_native_adapter(&descriptor, None).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::Qwen4Exp);
    }

    #[test]
    fn clover_moe_metadata_and_inventory_resolve_without_mrope_sections() {
        let metadata = [
            "general.architecture",
            "clover_moe.context_length",
            "clover_moe.embedding_length",
            "clover_moe.block_count",
            "clover_moe.attention.head_count",
            "clover_moe.vocab_size",
            "clover_moe.attention.layer_norm_rms_epsilon",
            "clover_moe.expert_count",
            "clover_moe.expert_used_count",
            "clover_moe.expert_feed_forward_length",
            "clover_moe.expert_shared_count",
            "clover_moe.attention.recurrent_layers",
            "clover_moe.ssm.conv_kernel",
            "clover_moe.ssm.group_count",
            "clover_moe.ssm.inner_size",
            "clover_moe.ssm.state_size",
            "clover_moe.ssm.time_step_rank",
        ];
        let tensors = [
            "token_embd.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
            "blk.0.ssm_a",
            "blk.0.ssm_conv1d.weight",
            "blk.0.ssm_alpha.weight",
            "blk.0.ssm_beta.weight",
        ];
        let descriptor = GgufDescriptor::new("clover_moe", &metadata, &tensors).unwrap();
        assert_eq!(
            descriptor.architecture,
            CanonicalGgufArchitecture::CloverMoe
        );
        schema_for(descriptor.architecture)
            .validate(&descriptor)
            .unwrap();
        let resolved = resolve_native_adapter(&descriptor, None).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::CloverMoe);
        assert_eq!(resolved.reason, ResolutionReason::SingleCandidate);
    }

    #[test]
    fn qwen35_metadata_and_inventory_resolve_to_dense_text() {
        let schema = schema_for(CanonicalGgufArchitecture::Qwen35);
        let (metadata, tensors) = valid_fixture(schema, &[], &[]);
        let descriptor = descriptor_from_fixture(schema, &metadata, &tensors);
        let resolved = resolve_native_adapter(&descriptor, None).unwrap();
        assert_eq!(resolved.adapter.loader, NormalLoaderType::Qwen3_5);
        assert_eq!(resolved.reason, ResolutionReason::SingleCandidate);
    }
}
