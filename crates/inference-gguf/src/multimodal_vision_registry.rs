use anyhow::{Result, bail};
use inference_quant::{GgufArchive, GgufBindingMap};

use inference_nn::loaders::MultimodalLoaderType;

use super::{
    cogvlm_bindings::{self, build_cogvlm_bindings, synthesize_cogvlm_config},
    cohere2_vision_bindings::{
        self, build_cohere2_vision_bindings, synthesize_cohere2_vision_config,
    },
    deepseek_ocr_bindings::{self, build_deepseek_ocr_bindings, synthesize_deepseek_ocr_config},
    deepseek_v4_vision_bindings::{
        self, build_deepseek_v4_vision_bindings, synthesize_deepseek_v4_vision_config,
    },
    dots_ocr_bindings::{self, build_dots_ocr_bindings, synthesize_dots_ocr_config},
    dots3_note_bindings::{self, build_dots3_note_mm_bindings, synthesize_dots3_note_mm_config},
    fish_realtime_bindings::{self, build_fish_realtime_bindings, synthesize_fish_realtime_config},
    glm_asr_bindings::{self, build_glm_asr_bindings, synthesize_glm_asr_config},
    glm4v_vision_bindings::{
        self, build_glm4v_bindings, build_glm4v_moe_bindings, build_glm5_next_vl_bindings,
        synthesize_glm4v_config, synthesize_glm4v_moe_config, synthesize_glm5_next_vl_config,
    },
    granite_multimodal_bindings::{
        self, build_granite_speech_bindings, build_granite4_vision_bindings,
    },
    higgs_audio_bindings::{self, build_higgs_audio_bindings, synthesize_higgs_audio_config},
    hunyuan_vl_bindings::{self, build_hunyuan_vl_bindings, synthesize_hunyuan_vl_config},
    hy4_flash_vl_bindings::{self, build_hy4_flash_vl_bindings, synthesize_hy4_flash_vl_config},
    idefics3_bindings::build_idefics3_bindings,
    internvl_bindings::{self, build_internvl_bindings, synthesize_internvl_config},
    janus_pro_bindings::{self, build_janus_pro_bindings, synthesize_janus_pro_config},
    kimi_vl_bindings::{
        self, build_glm5v_bindings, build_kimi_k3_bindings, build_kimi_k25_bindings,
        build_kimi_vl_bindings, synthesize_glm5v_config, synthesize_kimi_k3_config,
        synthesize_kimi_k25_config, synthesize_kimi_vl_config,
    },
    lfm2_audio_bindings::{self, build_lfm2_audio_bindings, synthesize_lfm2_audio_config},
    lfm2_vl_bindings::build_lfm2_vl_bindings,
    lfm3_audio_bindings,
    lfm3_vl_bindings::{self, build_lfm3_vl_bindings, synthesize_lfm3_vl_config},
    lighton_ocr_bindings::{self, build_lighton_ocr_bindings, synthesize_lighton_ocr_config},
    ling3_vl_bindings::{self, build_ling3_vl_bindings, synthesize_ling3_vl_config},
    llama4_bindings::build_llama4_bindings,
    mage_vl_bindings::{self, build_mage_vl_bindings, synthesize_mage_vl_config},
    mimo_v2_mm_bindings::{self, build_mimo_v2_mm_bindings, synthesize_mimo_v2_mm_config},
    minicpm_v_bindings::{self, build_minicpm_v_bindings, synthesize_minicpm_v_config},
    minimax_m3_vision_bindings::{
        self, build_minimax_m3_vl_bindings, synthesize_minimax_m3_vl_config,
    },
    mistral3_bindings::{self, build_mistral3_bindings},
    mistral4_bindings::{self, build_mistral_small4_bindings, synthesize_mistral_small4_config},
    multimodal_binding_utils::{metadata_string, projector_type},
    muse_glimmer_bindings::{self, build_muse_glimmer_bindings},
    muse_spark_bindings::{self, build_muse_spark_bindings, synthesize_muse_spark_config},
    nemochonk_bindings::{self, build_nemochonk_vl_bindings, synthesize_nemochonk_vl_config},
    nemotron_omni_bindings::{
        self, build_nemotron_omni_bindings, build_nemotron_omni_checkpoint_bindings,
        synthesize_nemotron_omni_config,
    },
    nemotron_transcribe_bindings::{
        self, build_nemotron_transcribe_bindings, nemotron_transcribe_config,
    },
    normal_registry::RopePairing,
    paddleocr_vl_bindings::{self, build_paddleocr_vl_bindings},
    phi4_vision_bindings::{self, build_phi4_vision_bindings, synthesize_phi4_vision_config},
    qwen2_audio_bindings::{
        self, build_audio_flamingo3_bindings, build_qwen2_audio_bindings,
        synthesize_audio_flamingo3_config, synthesize_qwen2_audio_config,
    },
    sarashina2_vision_bindings::{
        self, build_sarashina2_vision_bindings, synthesize_sarashina2_vision_config,
    },
    sensenova_u1_bindings::{self, build_sensenova_u1_bindings, synthesize_sensenova_u1_config},
    step3_vl_bindings::{self, build_step3_vl_bindings, synthesize_step3_vl_config},
    ultravox_bindings::{self, build_ultravox_bindings, synthesize_ultravox_config},
    voxtral_bindings::{self, build_voxtral_bindings, synthesize_voxtral_config},
    youtu_vl_bindings::{self, build_youtu_vl_bindings, synthesize_youtu_vl_config},
};
#[cfg(any(test, feature = "models-gemma"))]
use super::{
    gemma3_bindings::build_gemma3_bindings,
    gemma3n_bindings::build_gemma3n_bindings,
    meralion2_bindings::{build_meralion2_bindings, synthesize_meralion2_config},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeMultimodalGgufFamily {
    AudioFlamingo3,
    CogVlm,
    DeepseekOcr,
    DeepSeekV4Vl,
    Gemma3,
    Gemma3n,
    Glm4v,
    Glm4vMoe,
    Glm5NextVl,
    Glm5v,
    GlmAsr,
    Granite4Vision,
    GraniteSpeech,
    FishRealtime,
    HiggsAudio,
    Idefics3,
    Inkling2,
    InternVl,
    /// Its text ropes adjacent pairs, as Llama's does.
    InternVlInternLm,
    DotsOcr,
    JanusPro,
    KimiK25,
    KimiK3,
    KimiVl,
    LightOnOcr,
    MageVl,
    Cohere2Vision,
    Mistral3,
    MistralSmall4,
    NemoChonkVl,
    Llama4,
    Lfm2Audio,
    Lfm2Vl,
    Lfm3Vl,
    MiniCpmV,
    MinimaxM3Vl,
    MERaLiON2,
    MuseGlimmer,
    MuseSpark,
    NemotronOmni,
    /// Nemotron-H Omni's towers from the checkpoint's own safetensors shard (no published projector has Nano Omni's).
    NemotronOmniCheckpoint,
    /// Nano VL's tiled C-RADIO under llama.cpp's `nemotron_v2_vl` layout.
    NemotronV2Vl,
    NemotronTranscribe,
    PaddleOcrVl,
    Phi4Vision,
    Qwen2Audio,
    Sarashina2Vision,
    SenseNovaU1,
    HunyuanVl,
    Hy4FlashVl,
    Step3Vl,
    Step3p7,
    Ultravox,
    VoxtralChat,
    YoutuVl,
    Ling3Vl,
    MimoV2Mm,
    Dots3NoteMm,
}

pub struct NativeMultimodalGguf {
    pub loader_type: MultimodalLoaderType,
    pub bindings: GgufBindingMap,
    pub rope_pairing: RopePairing,
    /// The config the GGUFs' metadata describes, for families that need no base repository.
    pub config: Option<String>,
}

/// Whether the merged GGUFs' text model and projector are one of these families' pairs.
pub fn is_native_multimodal_gguf(archive: &GgufArchive) -> Result<bool> {
    let architecture = metadata_string(archive, "general.architecture")?;
    let projector = projector_type(archive)?;
    Ok(FAMILY_NAMES
        .iter()
        .any(|&(name, text, _)| Some(name) == projector && Some(text) == architecture))
}

pub fn resolve_native_multimodal_gguf(
    archive: &GgufArchive,
) -> Result<Option<NativeMultimodalGguf>> {
    let architecture = metadata_string(archive, "general.architecture")?
        .ok_or_else(|| anyhow::anyhow!("GGUF metadata `general.architecture` is required"))?;
    let Some(family) = family_from_names(architecture, projector_type(archive)?)? else {
        return Ok(None);
    };
    Ok(Some(NativeMultimodalGguf {
        loader_type: family.loader_type(),
        bindings: family.build_bindings(archive)?,
        rope_pairing: family.rope_pairing(),
        config: family.synthesize_config(archive)?,
    }))
}

/// Whether a text GGUF of `architecture` beside a `projector` describes its own config, so loading needs no base
/// repository.
pub fn describes_own_config(architecture: &str, projector: &str) -> bool {
    matches!(
        family_from_names(architecture, Some(projector)),
        Ok(Some(
            NativeMultimodalGgufFamily::AudioFlamingo3
                | NativeMultimodalGgufFamily::DeepseekOcr
                | NativeMultimodalGgufFamily::DeepSeekV4Vl
                | NativeMultimodalGgufFamily::Glm4v
                | NativeMultimodalGgufFamily::Glm4vMoe
                | NativeMultimodalGgufFamily::Glm5NextVl
                | NativeMultimodalGgufFamily::Glm5v
                | NativeMultimodalGgufFamily::GlmAsr
                | NativeMultimodalGgufFamily::FishRealtime
                | NativeMultimodalGgufFamily::HiggsAudio
                | NativeMultimodalGgufFamily::Inkling2
                | NativeMultimodalGgufFamily::KimiK25
                | NativeMultimodalGgufFamily::KimiK3
                | NativeMultimodalGgufFamily::KimiVl
                | NativeMultimodalGgufFamily::MERaLiON2
                | NativeMultimodalGgufFamily::MiniCpmV
                | NativeMultimodalGgufFamily::MinimaxM3Vl
                | NativeMultimodalGgufFamily::NemotronOmni
                | NativeMultimodalGgufFamily::NemotronV2Vl
                | NativeMultimodalGgufFamily::NemotronTranscribe
                | NativeMultimodalGgufFamily::Lfm2Audio
                | NativeMultimodalGgufFamily::InternVl
                | NativeMultimodalGgufFamily::InternVlInternLm
                | NativeMultimodalGgufFamily::DotsOcr
                | NativeMultimodalGgufFamily::JanusPro
                | NativeMultimodalGgufFamily::SenseNovaU1
                | NativeMultimodalGgufFamily::HunyuanVl
                | NativeMultimodalGgufFamily::Step3Vl
                | NativeMultimodalGgufFamily::Step3p7
                | NativeMultimodalGgufFamily::CogVlm
                | NativeMultimodalGgufFamily::LightOnOcr
                | NativeMultimodalGgufFamily::MageVl
                | NativeMultimodalGgufFamily::MistralSmall4
                | NativeMultimodalGgufFamily::NemoChonkVl
                | NativeMultimodalGgufFamily::Cohere2Vision
                | NativeMultimodalGgufFamily::Sarashina2Vision
                | NativeMultimodalGgufFamily::Phi4Vision
                | NativeMultimodalGgufFamily::Qwen2Audio
                | NativeMultimodalGgufFamily::Ultravox
                | NativeMultimodalGgufFamily::VoxtralChat
                | NativeMultimodalGgufFamily::YoutuVl
                | NativeMultimodalGgufFamily::Lfm3Vl
                | NativeMultimodalGgufFamily::Ling3Vl
                | NativeMultimodalGgufFamily::MimoV2Mm
                | NativeMultimodalGgufFamily::Dots3NoteMm
                | NativeMultimodalGgufFamily::MuseSpark
                | NativeMultimodalGgufFamily::Hy4FlashVl
        ))
    )
}

impl NativeMultimodalGgufFamily {
    fn loader_type(self) -> MultimodalLoaderType {
        match self {
            Self::AudioFlamingo3 => MultimodalLoaderType::AudioFlamingo3,
            Self::CogVlm => MultimodalLoaderType::CogVlm,
            Self::DeepseekOcr => MultimodalLoaderType::DeepseekOcr,
            Self::DeepSeekV4Vl => MultimodalLoaderType::DeepSeekV4Vl,
            Self::Gemma3 => MultimodalLoaderType::Gemma3,
            Self::Gemma3n => MultimodalLoaderType::Gemma3n,
            Self::Glm4v => MultimodalLoaderType::Glm4v,
            Self::Glm4vMoe => MultimodalLoaderType::Glm4vMoe,
            Self::Glm5NextVl => MultimodalLoaderType::Glm5NextVl,
            Self::Glm5v => MultimodalLoaderType::Glm5v,
            Self::GlmAsr => MultimodalLoaderType::GlmAsr,
            Self::Granite4Vision => MultimodalLoaderType::Granite4Vision,
            Self::GraniteSpeech => MultimodalLoaderType::GraniteSpeech,
            Self::FishRealtime => MultimodalLoaderType::FishRealtime,
            Self::HiggsAudio => MultimodalLoaderType::HiggsAudio,
            Self::Idefics3 => MultimodalLoaderType::Idefics3,
            Self::Inkling2 => MultimodalLoaderType::Inkling2Vl,
            Self::InternVl | Self::InternVlInternLm => MultimodalLoaderType::InternVl,
            Self::DotsOcr => MultimodalLoaderType::DotsOcr,
            Self::JanusPro => MultimodalLoaderType::JanusPro,
            Self::KimiK25 => MultimodalLoaderType::KimiK25,
            Self::KimiK3 => MultimodalLoaderType::KimiK3Vl,
            Self::KimiVl => MultimodalLoaderType::KimiVl,
            Self::LightOnOcr => MultimodalLoaderType::LightOnOcr,
            Self::MageVl => MultimodalLoaderType::MageVl,
            Self::Mistral3 => MultimodalLoaderType::Mistral3,
            Self::MistralSmall4 => MultimodalLoaderType::MistralSmall4,
            Self::NemoChonkVl => MultimodalLoaderType::NemoChonkVl,
            Self::Cohere2Vision => MultimodalLoaderType::Cohere2Vision,
            Self::Llama4 => MultimodalLoaderType::Llama4,
            Self::Lfm2Audio => MultimodalLoaderType::Lfm2Audio,
            Self::Lfm2Vl => MultimodalLoaderType::Lfm2Vl,
            Self::Lfm3Vl => MultimodalLoaderType::Lfm3Vl,
            Self::MiniCpmV => MultimodalLoaderType::MiniCpmV,
            Self::MinimaxM3Vl => MultimodalLoaderType::MinimaxM3Vl,
            Self::MERaLiON2 => MultimodalLoaderType::MERaLiON2,
            Self::MuseGlimmer => MultimodalLoaderType::MuseGlimmer,
            Self::MuseSpark => MultimodalLoaderType::MuseSpark,
            Self::NemotronOmni | Self::NemotronOmniCheckpoint | Self::NemotronV2Vl => {
                MultimodalLoaderType::NemotronOmni
            }
            Self::NemotronTranscribe => MultimodalLoaderType::NemotronTranscribe,
            Self::PaddleOcrVl => MultimodalLoaderType::PaddleOcrVl,
            Self::Phi4Vision => MultimodalLoaderType::Phi4Vision,
            Self::Qwen2Audio => MultimodalLoaderType::Qwen2Audio,
            Self::Sarashina2Vision => MultimodalLoaderType::Sarashina2Vision,
            Self::SenseNovaU1 => MultimodalLoaderType::SenseNovaU1,
            Self::HunyuanVl => MultimodalLoaderType::HunYuanVL,
            Self::Hy4FlashVl => MultimodalLoaderType::Hy4FlashVl,
            Self::Step3Vl => MultimodalLoaderType::Step3Vl,
            Self::Step3p7 => MultimodalLoaderType::Step3p7,
            Self::Ultravox => MultimodalLoaderType::Ultravox,
            Self::VoxtralChat => MultimodalLoaderType::VoxtralChat,
            Self::YoutuVl => MultimodalLoaderType::YoutuVl,
            Self::Ling3Vl => MultimodalLoaderType::BailingMoeV3Vl,
            Self::MimoV2Mm => MultimodalLoaderType::MimoV2Mm,
            Self::Dots3NoteMm => MultimodalLoaderType::Dots3NoteMm,
        }
    }

    fn synthesize_config(self, archive: &GgufArchive) -> Result<Option<String>> {
        match self {
            Self::AudioFlamingo3 => synthesize_audio_flamingo3_config(archive).map(Some),
            Self::DeepseekOcr => synthesize_deepseek_ocr_config(archive).map(Some),
            Self::DeepSeekV4Vl => synthesize_deepseek_v4_vision_config(archive).map(Some),
            Self::Glm4v => synthesize_glm4v_config(archive).map(Some),
            Self::Glm4vMoe => synthesize_glm4v_moe_config(archive).map(Some),
            Self::Glm5NextVl => synthesize_glm5_next_vl_config(archive).map(Some),
            Self::Glm5v => synthesize_glm5v_config(archive).map(Some),
            Self::GlmAsr => synthesize_glm_asr_config(archive).map(Some),
            Self::FishRealtime => synthesize_fish_realtime_config(archive).map(Some),
            Self::HiggsAudio => synthesize_higgs_audio_config(archive).map(Some),
            Self::Inkling2 => {
                super::inkling2_vision_bindings::synthesize_inkling2_vision_config(archive)
                    .map(Some)
            }
            Self::KimiK25 => synthesize_kimi_k25_config(archive).map(Some),
            Self::KimiK3 => synthesize_kimi_k3_config(archive).map(Some),
            Self::KimiVl => synthesize_kimi_vl_config(archive).map(Some),
            Self::MiniCpmV => synthesize_minicpm_v_config(archive).map(Some),
            Self::MinimaxM3Vl => synthesize_minimax_m3_vl_config(archive).map(Some),
            #[cfg(any(test, feature = "models-gemma"))]
            Self::MERaLiON2 => synthesize_meralion2_config(archive).map(Some),
            Self::NemotronOmni | Self::NemotronV2Vl => {
                synthesize_nemotron_omni_config(archive).map(Some)
            }
            Self::NemotronTranscribe => nemotron_transcribe_config(archive).map(Some),
            Self::Lfm2Audio => synthesize_lfm2_audio_config(archive).map(Some),
            Self::InternVl | Self::InternVlInternLm => {
                synthesize_internvl_config(archive).map(Some)
            }
            Self::DotsOcr => synthesize_dots_ocr_config(archive).map(Some),
            Self::JanusPro => synthesize_janus_pro_config(archive).map(Some),
            Self::Sarashina2Vision => synthesize_sarashina2_vision_config(archive).map(Some),
            Self::LightOnOcr => synthesize_lighton_ocr_config(archive).map(Some),
            Self::MageVl => synthesize_mage_vl_config(archive).map(Some),
            Self::MistralSmall4 => synthesize_mistral_small4_config(archive).map(Some),
            Self::NemoChonkVl => synthesize_nemochonk_vl_config(archive).map(Some),
            Self::Cohere2Vision => synthesize_cohere2_vision_config(archive).map(Some),
            Self::Phi4Vision => synthesize_phi4_vision_config(archive).map(Some),
            Self::Qwen2Audio => synthesize_qwen2_audio_config(archive).map(Some),
            Self::HunyuanVl => synthesize_hunyuan_vl_config(archive).map(Some),
            Self::Hy4FlashVl => synthesize_hy4_flash_vl_config(archive).map(Some),
            Self::Step3Vl | Self::Step3p7 => synthesize_step3_vl_config(archive).map(Some),
            Self::Ultravox => synthesize_ultravox_config(archive).map(Some),
            Self::VoxtralChat => synthesize_voxtral_config(archive).map(Some),
            Self::CogVlm => synthesize_cogvlm_config(archive).map(Some),
            Self::SenseNovaU1 => synthesize_sensenova_u1_config(archive).map(Some),
            Self::YoutuVl => synthesize_youtu_vl_config(archive).map(Some),
            Self::Lfm3Vl => synthesize_lfm3_vl_config(archive).map(Some),
            Self::Ling3Vl => synthesize_ling3_vl_config(archive).map(Some),
            Self::MimoV2Mm => synthesize_mimo_v2_mm_config(archive).map(Some),
            Self::Dots3NoteMm => synthesize_dots3_note_mm_config(archive).map(Some),
            Self::MuseSpark => synthesize_muse_spark_config(archive).map(Some),
            _ => Ok(None),
        }
    }

    fn rope_pairing(self) -> RopePairing {
        match self {
            // llama.cpp's Ernie 4.5 converter keeps q/k in Hugging Face's half-split order
            // llama.cpp's qwen2 converter keeps q/k half-split too, and DeepSeek-OCR's text ropes NeoX-style
            Self::AudioFlamingo3
            | Self::DeepseekOcr
            | Self::Gemma3
            | Self::Gemma3n
            // llama.cpp permutes glm4 Q/K to half-split (NeoX) for M-RoPE; glm4moe is already half-split.
            | Self::Glm4v
            | Self::Glm4vMoe
            | Self::FishRealtime
            | Self::HiggsAudio
            | Self::Lfm2Audio
            | Self::Lfm2Vl
            | Self::Lfm3Vl
            | Self::MERaLiON2
            | Self::MiniCpmV
            | Self::MinimaxM3Vl
            | Self::PaddleOcrVl
            | Self::Phi4Vision
            | Self::Qwen2Audio
            | Self::DotsOcr
            | Self::InternVl
            | Self::LightOnOcr
            | Self::MageVl
            | Self::SenseNovaU1
            | Self::HunyuanVl
            | Self::Step3Vl
            | Self::Step3p7
            | Self::MimoV2Mm
            | Self::CogVlm => RopePairing::HalfSplit,
            Self::Glm5NextVl
            | Self::Glm5v
            | Self::GlmAsr
            | Self::DeepSeekV4Vl
            | Self::Granite4Vision
            | Self::GraniteSpeech
            | Self::Idefics3
            // no rotary positions in these two text models
            | Self::Inkling2
            | Self::KimiK3
            | Self::InternVlInternLm
            | Self::JanusPro
            | Self::KimiK25
            | Self::KimiVl
            | Self::Mistral3
            | Self::MistralSmall4
            | Self::NemoChonkVl
            | Self::Cohere2Vision
            | Self::Llama4
            | Self::Sarashina2Vision
            | Self::MuseGlimmer
            | Self::MuseSpark
            // NoPE attention: no rotary pairing applies
            | Self::NemotronOmni
            | Self::NemotronOmniCheckpoint
            | Self::NemotronV2Vl
            | Self::NemotronTranscribe
            | Self::Ultravox
            | Self::VoxtralChat
            | Self::YoutuVl
            | Self::Dots3NoteMm
            | Self::Ling3Vl
            | Self::Hy4FlashVl => RopePairing::Adjacent,
        }
    }

    fn build_bindings(self, archive: &GgufArchive) -> Result<GgufBindingMap> {
        match self {
            #[cfg(any(test, feature = "models-gemma"))]
            Self::Gemma3 => build_gemma3_bindings(archive),
            #[cfg(any(test, feature = "models-gemma"))]
            Self::Gemma3n => build_gemma3n_bindings(archive),
            #[cfg(any(test, feature = "models-gemma"))]
            Self::MERaLiON2 => build_meralion2_bindings(archive),
            #[cfg(not(any(test, feature = "models-gemma")))]
            Self::Gemma3 | Self::Gemma3n | Self::MERaLiON2 => {
                bail!("GGUF Gemma 3 models are not built in; enable the `models-gemma` feature")
            }
            Self::AudioFlamingo3 => build_audio_flamingo3_bindings(archive),
            Self::DeepseekOcr => build_deepseek_ocr_bindings(archive),
            Self::DeepSeekV4Vl => build_deepseek_v4_vision_bindings(archive),
            Self::Glm4v => build_glm4v_bindings(archive),
            Self::Glm4vMoe => build_glm4v_moe_bindings(archive),
            Self::Glm5NextVl => build_glm5_next_vl_bindings(archive),
            Self::Glm5v => build_glm5v_bindings(archive),
            Self::GlmAsr => build_glm_asr_bindings(archive),
            Self::Granite4Vision => build_granite4_vision_bindings(archive),
            Self::GraniteSpeech => build_granite_speech_bindings(archive),
            Self::FishRealtime => build_fish_realtime_bindings(archive),
            Self::HiggsAudio => build_higgs_audio_bindings(archive),
            Self::Idefics3 => build_idefics3_bindings(archive),
            Self::Inkling2 => {
                super::inkling2_vision_bindings::build_inkling2_vision_bindings(archive)
            }
            Self::KimiK25 => build_kimi_k25_bindings(archive),
            Self::KimiK3 => build_kimi_k3_bindings(archive),
            Self::KimiVl => build_kimi_vl_bindings(archive),
            Self::Mistral3 => build_mistral3_bindings(archive),
            Self::MistralSmall4 => build_mistral_small4_bindings(archive),
            Self::NemoChonkVl => build_nemochonk_vl_bindings(archive),
            Self::Cohere2Vision => build_cohere2_vision_bindings(archive),
            Self::Llama4 => build_llama4_bindings(archive),
            Self::Lfm2Audio => build_lfm2_audio_bindings(archive),
            Self::Lfm2Vl => build_lfm2_vl_bindings(archive),
            Self::Lfm3Vl => build_lfm3_vl_bindings(archive),
            Self::InternVl | Self::InternVlInternLm => build_internvl_bindings(archive),
            Self::DotsOcr => build_dots_ocr_bindings(archive),
            Self::JanusPro => build_janus_pro_bindings(archive),
            Self::Sarashina2Vision => build_sarashina2_vision_bindings(archive),
            Self::LightOnOcr => build_lighton_ocr_bindings(archive),
            Self::MageVl => build_mage_vl_bindings(archive),
            Self::MiniCpmV => build_minicpm_v_bindings(archive),
            Self::MinimaxM3Vl => build_minimax_m3_vl_bindings(archive),
            Self::MuseGlimmer => build_muse_glimmer_bindings(archive),
            Self::MuseSpark => build_muse_spark_bindings(archive),
            Self::NemotronOmni => build_nemotron_omni_bindings(archive),
            Self::NemotronOmniCheckpoint => build_nemotron_omni_checkpoint_bindings(archive),
            Self::NemotronV2Vl => nemotron_omni_bindings::build_nemotron_v2_vl_bindings(archive),
            Self::NemotronTranscribe => build_nemotron_transcribe_bindings(archive),
            Self::PaddleOcrVl => build_paddleocr_vl_bindings(archive),
            Self::Phi4Vision => build_phi4_vision_bindings(archive),
            Self::Qwen2Audio => build_qwen2_audio_bindings(archive),
            Self::HunyuanVl => build_hunyuan_vl_bindings(archive),
            Self::Hy4FlashVl => build_hy4_flash_vl_bindings(archive),
            Self::Step3Vl | Self::Step3p7 => build_step3_vl_bindings(archive),
            Self::Ultravox => build_ultravox_bindings(archive),
            Self::VoxtralChat => build_voxtral_bindings(archive),
            Self::YoutuVl => build_youtu_vl_bindings(archive),
            Self::Ling3Vl => build_ling3_vl_bindings(archive),
            Self::MimoV2Mm => build_mimo_v2_mm_bindings(archive),
            Self::Dots3NoteMm => build_dots3_note_mm_bindings(archive),
            Self::SenseNovaU1 => build_sensenova_u1_bindings(archive),
            Self::CogVlm => build_cogvlm_bindings(archive),
        }
    }
}

// (vision projector type, the text architecture it pairs with, family)
const FAMILY_NAMES: [(&str, &str, NativeMultimodalGgufFamily); 71] = [
    (
        cohere2_vision_bindings::PROJECTOR,
        cohere2_vision_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Cohere2Vision,
    ),
    (
        cohere2_vision_bindings::PROJECTOR,
        cohere2_vision_bindings::MOE_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Cohere2Vision,
    ),
    (
        deepseek_ocr_bindings::PROJECTOR,
        deepseek_ocr_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::DeepseekOcr,
    ),
    (
        deepseek_v4_vision_bindings::PROJECTOR,
        deepseek_v4_vision_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::DeepSeekV4Vl,
    ),
    (
        deepseek_v4_vision_bindings::PROJECTOR_41,
        deepseek_v4_vision_bindings::TEXT_ARCHITECTURE_41,
        NativeMultimodalGgufFamily::DeepSeekV4Vl,
    ),
    (
        deepseek_ocr_bindings::PROJECTOR_2,
        deepseek_ocr_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::DeepseekOcr,
    ),
    ("gemma3", "gemma3", NativeMultimodalGgufFamily::Gemma3),
    ("gemma3nv", "gemma3n", NativeMultimodalGgufFamily::Gemma3n),
    (
        glm4v_vision_bindings::GLM4V_PROJECTOR,
        glm4v_vision_bindings::GLM4_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Glm4v,
    ),
    (
        glm4v_vision_bindings::GLM4V_PROJECTOR,
        glm4v_vision_bindings::GLM4_MOE_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Glm4vMoe,
    ),
    (
        glm4v_vision_bindings::GLM5V_PROJECTOR,
        glm4v_vision_bindings::GLM5_NEXT_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Glm5NextVl,
    ),
    (
        glm_asr_bindings::PROJECTOR,
        glm_asr_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::GlmAsr,
    ),
    (
        granite_multimodal_bindings::VISION_PROJECTOR,
        granite_multimodal_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Granite4Vision,
    ),
    (
        granite_multimodal_bindings::SPEECH_PROJECTOR,
        granite_multimodal_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::GraniteSpeech,
    ),
    (
        fish_realtime_bindings::PROJECTOR,
        fish_realtime_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::FishRealtime,
    ),
    (
        higgs_audio_bindings::PROJECTOR,
        higgs_audio_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::HiggsAudio,
    ),
    ("idefics3", "llama", NativeMultimodalGgufFamily::Idefics3),
    (
        super::inkling2_vision_bindings::PROJECTOR,
        super::inkling2_vision_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Inkling2,
    ),
    (
        kimi_vl_bindings::KIMI_VL_PROJECTOR,
        kimi_vl_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::KimiVl,
    ),
    (
        kimi_vl_bindings::KIMI_K25_PROJECTOR,
        kimi_vl_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::KimiK25,
    ),
    (
        kimi_vl_bindings::KIMI_K3_PROJECTOR,
        kimi_vl_bindings::KIMI_K3_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::KimiK3,
    ),
    (
        kimi_vl_bindings::KIMI_K31_PROJECTOR,
        kimi_vl_bindings::KIMI_K31_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::KimiK3,
    ),
    (
        kimi_vl_bindings::KIMI_K25_PROJECTOR,
        kimi_vl_bindings::GLM5V_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Glm5v,
    ),
    (
        mistral3_bindings::PROJECTOR,
        "mistral3",
        NativeMultimodalGgufFamily::Mistral3,
    ),
    (
        mistral3_bindings::PROJECTOR,
        mistral4_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::MistralSmall4,
    ),
    (
        mistral3_bindings::PROJECTOR,
        nemochonk_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::NemoChonkVl,
    ),
    (
        qwen2_audio_bindings::AF3_PROJECTOR,
        qwen2_audio_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::AudioFlamingo3,
    ),
    ("llama4", "llama4", NativeMultimodalGgufFamily::Llama4),
    ("lfm2", "lfm2", NativeMultimodalGgufFamily::Lfm2Vl),
    (
        lfm2_audio_bindings::PROJECTOR,
        lfm2_audio_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Lfm2Audio,
    ),
    (
        minimax_m3_vision_bindings::MINIMAX_M3_PROJECTOR,
        minimax_m3_vision_bindings::MINIMAX_M3_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::MinimaxM3Vl,
    ),
    ("meralion", "gemma2", NativeMultimodalGgufFamily::MERaLiON2),
    (
        muse_glimmer_bindings::PROJECTOR,
        "muse-glimmer",
        NativeMultimodalGgufFamily::MuseGlimmer,
    ),
    (
        muse_glimmer_bindings::PROJECTOR_1_5,
        "muse-glimmer",
        NativeMultimodalGgufFamily::MuseGlimmer,
    ),
    (
        muse_glimmer_bindings::PROJECTOR,
        muse_spark_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::MuseSpark,
    ),
    (
        nemotron_omni_bindings::PROJECTOR,
        nemotron_omni_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::NemotronOmni,
    ),
    (
        nemotron_transcribe_bindings::PROJECTOR,
        nemotron_transcribe_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::NemotronTranscribe,
    ),
    (
        inference_quant::CHECKPOINT_PROJECTOR,
        nemotron_omni_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::NemotronOmniCheckpoint,
    ),
    (
        inference_quant::CHECKPOINT_PROJECTOR,
        nemotron_omni_bindings::DENSE_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::NemotronOmniCheckpoint,
    ),
    (
        nemotron_omni_bindings::V2_VL_PROJECTOR,
        nemotron_omni_bindings::DENSE_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::NemotronV2Vl,
    ),
    (
        paddleocr_vl_bindings::PROJECTOR,
        paddleocr_vl_bindings::ARCHITECTURE,
        NativeMultimodalGgufFamily::PaddleOcrVl,
    ),
    (
        qwen2_audio_bindings::PROJECTOR,
        qwen2_audio_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Qwen2Audio,
    ),
    (
        ultravox_bindings::PROJECTOR,
        ultravox_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Ultravox,
    ),
    (
        voxtral_bindings::PROJECTOR,
        voxtral_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::VoxtralChat,
    ),
    (
        lighton_ocr_bindings::PROJECTOR,
        lighton_ocr_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::LightOnOcr,
    ),
    (
        mage_vl_bindings::PROJECTOR,
        mage_vl_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::MageVl,
    ),
    (
        youtu_vl_bindings::PROJECTOR,
        youtu_vl_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::YoutuVl,
    ),
    (
        lfm3_vl_bindings::PROJECTOR,
        lfm3_vl_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Lfm3Vl,
    ),
    (
        lfm3_audio_bindings::PROJECTOR,
        lfm3_vl_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Lfm3Vl,
    ),
    (
        ling3_vl_bindings::PROJECTOR,
        ling3_vl_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Ling3Vl,
    ),
    (
        mimo_v2_mm_bindings::PROJECTOR,
        mimo_v2_mm_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::MimoV2Mm,
    ),
    (
        dots3_note_bindings::PROJECTOR,
        dots3_note_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Dots3NoteMm,
    ),
    (
        phi4_vision_bindings::PROJECTOR,
        phi4_vision_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Phi4Vision,
    ),
    (
        minicpm_v_bindings::PROJECTOR_4_6,
        minicpm_v_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::MiniCpmV,
    ),
    (
        minicpm_v_bindings::PROJECTOR_4_7,
        minicpm_v_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::MiniCpmV,
    ),
    (
        minicpm_v_bindings::PROJECTOR_4_7,
        minicpm_v_bindings::MOE_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::MiniCpmV,
    ),
    (
        minicpm_v_bindings::PROJECTOR_OCR,
        minicpm_v_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::MiniCpmV,
    ),
    (
        internvl_bindings::PROJECTOR,
        "qwen2",
        NativeMultimodalGgufFamily::InternVl,
    ),
    (
        internvl_bindings::PROJECTOR,
        "qwen3",
        NativeMultimodalGgufFamily::InternVl,
    ),
    (
        internvl_bindings::PROJECTOR,
        "qwen3moe",
        NativeMultimodalGgufFamily::InternVl,
    ),
    (
        internvl_bindings::PROJECTOR,
        "internlm2",
        NativeMultimodalGgufFamily::InternVlInternLm,
    ),
    (
        internvl_bindings::PROJECTOR,
        "llama",
        NativeMultimodalGgufFamily::InternVlInternLm,
    ),
    (
        janus_pro_bindings::PROJECTOR,
        janus_pro_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::JanusPro,
    ),
    (
        dots_ocr_bindings::PROJECTOR,
        dots_ocr_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::DotsOcr,
    ),
    (
        sarashina2_vision_bindings::PROJECTOR,
        sarashina2_vision_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Sarashina2Vision,
    ),
    (
        cogvlm_bindings::PROJECTOR,
        cogvlm_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::CogVlm,
    ),
    (
        sensenova_u1_bindings::PROJECTOR,
        sensenova_u1_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::SenseNovaU1,
    ),
    (
        hunyuan_vl_bindings::PROJECTOR,
        hunyuan_vl_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::HunyuanVl,
    ),
    (
        hy4_flash_vl_bindings::PROJECTOR,
        hy4_flash_vl_bindings::TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Hy4FlashVl,
    ),
    (
        step3_vl_bindings::PROJECTOR,
        step3_vl_bindings::QWEN_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Step3Vl,
    ),
    (
        step3_vl_bindings::PROJECTOR,
        step3_vl_bindings::STEP_TEXT_ARCHITECTURE,
        NativeMultimodalGgufFamily::Step3p7,
    ),
];

fn family_from_names(
    architecture: &str,
    projector: Option<&str>,
) -> Result<Option<NativeMultimodalGgufFamily>> {
    // text GGUFs that also load without their projector
    if projector.is_none() {
        match architecture {
            "llama4" => return Ok(Some(NativeMultimodalGgufFamily::Llama4)),
            "muse-glimmer" => return Ok(Some(NativeMultimodalGgufFamily::MuseGlimmer)),
            _ => {}
        }
    }
    // a checkpoint projector pairs with several text architectures, so the pair picks the family
    let Some((projector, expected, family)) = projector.and_then(|projector| {
        let named = || {
            FAMILY_NAMES
                .iter()
                .filter(move |(name, ..)| *name == projector)
        };
        named()
            .find(|(_, text, _)| *text == architecture)
            .or_else(|| named().next())
    }) else {
        return Ok(None);
    };
    require_architecture(architecture, expected, projector)?;
    Ok(Some(*family))
}

/// Whether `architecture` is the text side of a native multimodal GGUF family (loaded with its projector).
pub fn is_multimodal_text_architecture(architecture: &str) -> bool {
    FAMILY_NAMES
        .iter()
        .any(|(_, expected, _)| *expected == architecture)
}

fn require_architecture(architecture: &str, expected: &str, projector: &str) -> Result<()> {
    if architecture != expected {
        bail!(
            "vision projector `{projector}` requires `{expected}` GGUF architecture, \
             found `{architecture}`"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_supported_converter_pairs() {
        for (architecture, projector, family, pairing) in [
            (
                "gemma3",
                "gemma3",
                NativeMultimodalGgufFamily::Gemma3,
                RopePairing::HalfSplit,
            ),
            (
                "gemma3n",
                "gemma3nv",
                NativeMultimodalGgufFamily::Gemma3n,
                RopePairing::HalfSplit,
            ),
            (
                "llama",
                "idefics3",
                NativeMultimodalGgufFamily::Idefics3,
                RopePairing::Adjacent,
            ),
            (
                "mistral3",
                "pixtral",
                NativeMultimodalGgufFamily::Mistral3,
                RopePairing::Adjacent,
            ),
            (
                "nemochonk",
                "pixtral",
                NativeMultimodalGgufFamily::NemoChonkVl,
                RopePairing::Adjacent,
            ),
            (
                "llama4",
                "llama4",
                NativeMultimodalGgufFamily::Llama4,
                RopePairing::Adjacent,
            ),
            (
                "lfm2",
                "lfm2",
                NativeMultimodalGgufFamily::Lfm2Vl,
                RopePairing::HalfSplit,
            ),
            (
                "lfm2",
                "lfm2a",
                NativeMultimodalGgufFamily::Lfm2Audio,
                RopePairing::HalfSplit,
            ),
            (
                "muse-glimmer",
                "muse-glimmer",
                NativeMultimodalGgufFamily::MuseGlimmer,
                RopePairing::Adjacent,
            ),
            (
                "muse-glimmer",
                "muse-glimmer-1.5",
                NativeMultimodalGgufFamily::MuseGlimmer,
                RopePairing::Adjacent,
            ),
            (
                "paddleocr",
                "paddleocr",
                NativeMultimodalGgufFamily::PaddleOcrVl,
                RopePairing::HalfSplit,
            ),
            (
                "nemotron_h_moe",
                "nemotron_omni",
                NativeMultimodalGgufFamily::NemotronOmni,
                RopePairing::Adjacent,
            ),
            (
                "llama",
                "glma",
                NativeMultimodalGgufFamily::GlmAsr,
                RopePairing::Adjacent,
            ),
            (
                "qwen35moe",
                "fish_rt_a",
                NativeMultimodalGgufFamily::FishRealtime,
                RopePairing::HalfSplit,
            ),
            (
                "qwen3",
                "higgs_audio",
                NativeMultimodalGgufFamily::HiggsAudio,
                RopePairing::HalfSplit,
            ),
            (
                "gemma2",
                "meralion",
                NativeMultimodalGgufFamily::MERaLiON2,
                RopePairing::HalfSplit,
            ),
            (
                "qwen2",
                "qwen2a",
                NativeMultimodalGgufFamily::Qwen2Audio,
                RopePairing::HalfSplit,
            ),
            (
                "qwen2",
                "musicflamingo",
                NativeMultimodalGgufFamily::AudioFlamingo3,
                RopePairing::HalfSplit,
            ),
            (
                "llama",
                "ultravox",
                NativeMultimodalGgufFamily::Ultravox,
                RopePairing::Adjacent,
            ),
            (
                "nemotron_h_moe",
                "nemotron_transcribe",
                NativeMultimodalGgufFamily::NemotronTranscribe,
                RopePairing::Adjacent,
            ),
            (
                "nemotron_h_moe",
                inference_quant::CHECKPOINT_PROJECTOR,
                NativeMultimodalGgufFamily::NemotronOmniCheckpoint,
                RopePairing::Adjacent,
            ),
            (
                "nemotron_h",
                inference_quant::CHECKPOINT_PROJECTOR,
                NativeMultimodalGgufFamily::NemotronOmniCheckpoint,
                RopePairing::Adjacent,
            ),
            (
                "deepseek2",
                "kimivl",
                NativeMultimodalGgufFamily::KimiVl,
                RopePairing::Adjacent,
            ),
            (
                "deepseek2",
                "kimik25",
                NativeMultimodalGgufFamily::KimiK25,
                RopePairing::Adjacent,
            ),
            (
                "kimi-k3",
                "kimik3",
                NativeMultimodalGgufFamily::KimiK3,
                RopePairing::Adjacent,
            ),
            (
                "glm-dsa",
                "kimik25",
                NativeMultimodalGgufFamily::Glm5v,
                RopePairing::Adjacent,
            ),
            (
                "glm4",
                "glm4v",
                NativeMultimodalGgufFamily::Glm4v,
                RopePairing::HalfSplit,
            ),
            (
                "glm4moe",
                "glm4v",
                NativeMultimodalGgufFamily::Glm4vMoe,
                RopePairing::HalfSplit,
            ),
            (
                "glm5-next",
                "glm5v",
                NativeMultimodalGgufFamily::Glm5NextVl,
                RopePairing::Adjacent,
            ),
            (
                "deepseek4",
                "deepseek4v",
                NativeMultimodalGgufFamily::DeepSeekV4Vl,
                RopePairing::Adjacent,
            ),
            (
                "deepseek41",
                "deepseek41v",
                NativeMultimodalGgufFamily::DeepSeekV4Vl,
                RopePairing::Adjacent,
            ),
            (
                "minimax-m3",
                "minimax_m3",
                NativeMultimodalGgufFamily::MinimaxM3Vl,
                RopePairing::HalfSplit,
            ),
            (
                "qwen3",
                "lightonocr",
                NativeMultimodalGgufFamily::LightOnOcr,
                RopePairing::HalfSplit,
            ),
            (
                "qwen3",
                "magevl",
                NativeMultimodalGgufFamily::MageVl,
                RopePairing::HalfSplit,
            ),
            (
                "deepseek2",
                "youtuvl",
                NativeMultimodalGgufFamily::YoutuVl,
                RopePairing::Adjacent,
            ),
            (
                "lfm3",
                "lfm3vl",
                NativeMultimodalGgufFamily::Lfm3Vl,
                RopePairing::HalfSplit,
            ),
            (
                "bailingmoe3",
                "ling3vl",
                NativeMultimodalGgufFamily::Ling3Vl,
                RopePairing::Adjacent,
            ),
            (
                "mimo2",
                "mimovl",
                NativeMultimodalGgufFamily::MimoV2Mm,
                RopePairing::HalfSplit,
            ),
            (
                "dots3note",
                "dots3note_v",
                NativeMultimodalGgufFamily::Dots3NoteMm,
                RopePairing::Adjacent,
            ),
            (
                "muse-spark",
                "muse-glimmer",
                NativeMultimodalGgufFamily::MuseSpark,
                RopePairing::Adjacent,
            ),
            (
                "phi3",
                "phi4",
                NativeMultimodalGgufFamily::Phi4Vision,
                RopePairing::HalfSplit,
            ),
            (
                "qwen35",
                "minicpmv4_6",
                NativeMultimodalGgufFamily::MiniCpmV,
                RopePairing::HalfSplit,
            ),
            (
                "qwen35moe",
                "minicpmv4_7",
                NativeMultimodalGgufFamily::MiniCpmV,
                RopePairing::HalfSplit,
            ),
            (
                "qwen35",
                "minicpm_ocr_1_0",
                NativeMultimodalGgufFamily::MiniCpmV,
                RopePairing::HalfSplit,
            ),
            (
                "qwen3",
                "internvl",
                NativeMultimodalGgufFamily::InternVl,
                RopePairing::HalfSplit,
            ),
            (
                "internlm2",
                "internvl",
                NativeMultimodalGgufFamily::InternVlInternLm,
                RopePairing::Adjacent,
            ),
            (
                "qwen2",
                "dots_ocr",
                NativeMultimodalGgufFamily::DotsOcr,
                RopePairing::HalfSplit,
            ),
            (
                "llama",
                "janus_pro",
                NativeMultimodalGgufFamily::JanusPro,
                RopePairing::Adjacent,
            ),
            (
                "llama",
                "qwen2vl_merger",
                NativeMultimodalGgufFamily::Sarashina2Vision,
                RopePairing::Adjacent,
            ),
            (
                "cogvlm",
                "cogvlm",
                NativeMultimodalGgufFamily::CogVlm,
                RopePairing::HalfSplit,
            ),
            (
                "sensenova_u1",
                "sensenova_u1",
                NativeMultimodalGgufFamily::SenseNovaU1,
                RopePairing::HalfSplit,
            ),
            (
                "hunyuan_vl",
                "hunyuanvl",
                NativeMultimodalGgufFamily::HunyuanVl,
                RopePairing::HalfSplit,
            ),
            (
                "qwen3",
                "step3vl",
                NativeMultimodalGgufFamily::Step3Vl,
                RopePairing::HalfSplit,
            ),
            (
                "step35",
                "step3vl",
                NativeMultimodalGgufFamily::Step3p7,
                RopePairing::HalfSplit,
            ),
        ] {
            let detected = family_from_names(architecture, Some(projector))
                .unwrap()
                .unwrap();
            assert_eq!(detected, family);
            assert_eq!(detected.rope_pairing(), pairing);
        }
    }

    #[test]
    fn rejects_cross_family_projector_pair() {
        let error = family_from_names("llama", Some("pixtral")).unwrap_err();
        assert!(error.to_string().contains("requires `mistral3`"));
    }

    #[test]
    fn leaves_other_projectors_for_other_registries() {
        assert_eq!(
            family_from_names("qwen3vl", Some("qwen3vl_merger")).unwrap(),
            None
        );
        assert_eq!(family_from_names("gemma4", Some("gemma4v")).unwrap(), None);
    }

    #[test]
    fn excludes_non_intersecting_converter_formats() {
        for (architecture, projector) in [
            ("qwen2", "resampler"),
            ("phi3", "phi3v"),
            ("llama", "idefics2"),
        ] {
            assert_eq!(
                family_from_names(architecture, Some(projector)).unwrap(),
                None
            );
        }
    }
}
