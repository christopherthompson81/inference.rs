//! Speech models: Dia, with its DAC decoder and BS.1770 loudness normalization, Kokoro and Qwen3-TTS to speak; Parakeet and
//! Whisper to transcribe.

use std::sync::Arc;

use inference_nn::{attention, layers, ops, utils as nn_utils};

mod bidirectional;
mod bpe;
mod bs1770;
mod capabilities;
pub mod chatterbox;
pub mod cohere_asr;
pub mod cohere_asr_v2;
mod dac;
mod dia;
pub mod diarization;
pub mod drama3;
pub mod ecapa;
pub mod fish_s2;
pub mod gguf_layout;
pub mod hibiki;
mod hubert;
pub mod kokoro;
mod llama_cpp;
pub mod mimi;
pub mod minimax_music3;
mod music;
pub mod nemo;
pub mod omnivoice;
pub mod outetts;
pub mod parakeet;
pub mod pocket_tts;
pub mod qwen3_tts;
pub mod silero;
mod stack;
mod text_decoder;
pub mod tinyasr;
mod transcript;
pub mod utils;
pub mod voxcpm2;
pub mod voxlingua;
pub mod wavtokenizer;
mod weight_norm;
pub mod whisper;
pub mod yue2;
pub mod zonos3;

pub use capabilities::{OptionUse, SpeechCapabilities};
pub use dia::{DiaConfig, DiaPipeline};
pub use music::{
    GeneratedMusic, MUSIC_STOPPED, MusicCapabilities, MusicOptions, MusicProgress, Noise,
    ScoreMode, Stopped, Watch,
};
pub use transcript::{
    ProgressFn, Spoken, TRANSCRIPTION_STOPPED, TimedText, Transcription, TranscriptionOptions,
    TranscriptionProgress,
};

#[derive(Clone, Copy, Debug)]
pub enum SpeechGenerationConfig {
    Dia {
        max_tokens: Option<usize>,
        cfg_scale: f32,
        temperature: f32,
        top_p: f32,
        top_k: Option<usize>,
    },
    Kokoro {
        speed: f32,
    },
    Qwen3Tts {
        sampling: qwen3_tts::Sampling,
    },
    PocketTts {
        sampling: pocket_tts::PocketTtsSampling,
    },
    OmniVoice {
        sampling: omnivoice::OmniVoiceSampling,
    },
    Chatterbox {
        sampling: chatterbox::ChatterboxSampling,
    },
    OuteTts {
        sampling: outetts::OuteTtsSampling,
    },
    VoxCpm2 {
        sampling: voxcpm2::VoxCpm2Sampling,
    },
    Zonos3 {
        sampling: zonos3::Zonos3Sampling,
    },
    FishS2 {
        sampling: fish_s2::FishS2Sampling,
    },
    Drama3 {
        sampling: drama3::Drama3Sampling,
    },
    Yue2 {
        sampling: yue2::Yue2Sampling,
    },
    MiniMaxMusic3 {
        sampling: minimax_music3::MiniMaxMusic3Sampling,
    },
    /// the model's own sampling stands for what is `None`
    Lfm2Audio {
        temperature: Option<f32>,
        top_k: Option<usize>,
        max_frames: Option<usize>,
    },
}

/// How LFM2-Audio and LFM3 sample the codes they speak; a temperature of 0 takes the likeliest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lfm2AudioSampling {
    pub temperature: f32,
    /// 0 keeps every code
    pub top_k: usize,
    pub max_frames: usize,
    /// what a code of the last `repetition_window` frames is made less likely by; LFM3 alone reads the two
    pub repetition_penalty: f32,
    pub repetition_window: usize,
}

impl Default for Lfm2AudioSampling {
    // the temperature and top k of the model card's speech example
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 64,
            max_frames: 4096,
            repetition_penalty: 1.0,
            repetition_window: 0,
        }
    }
}

impl SpeechGenerationConfig {
    pub fn dia_default() -> Self {
        Self::Dia {
            max_tokens: None,
            cfg_scale: 3.,
            temperature: 1.3,
            top_p: 0.95,
            top_k: Some(35),
        }
    }

    pub fn kokoro_default() -> Self {
        Self::Kokoro { speed: 1. }
    }

    pub fn pocket_tts_default() -> Self {
        Self::PocketTts {
            sampling: pocket_tts::PocketTtsSampling::default(),
        }
    }

    pub fn omnivoice_default() -> Self {
        Self::OmniVoice {
            sampling: omnivoice::OmniVoiceSampling::default(),
        }
    }

    pub fn chatterbox_default() -> Self {
        Self::Chatterbox {
            sampling: chatterbox::ChatterboxSampling::default(),
        }
    }

    pub fn outetts_default() -> Self {
        Self::OuteTts {
            sampling: outetts::OuteTtsSampling::default(),
        }
    }

    pub fn voxcpm2_default() -> Self {
        Self::VoxCpm2 {
            sampling: voxcpm2::VoxCpm2Sampling::default(),
        }
    }

    pub fn zonos3_default() -> Self {
        Self::Zonos3 {
            sampling: zonos3::Zonos3Sampling::default(),
        }
    }

    pub fn fish_s2_default() -> Self {
        Self::FishS2 {
            sampling: fish_s2::FishS2Sampling::default(),
        }
    }

    pub fn drama3_default() -> Self {
        Self::Drama3 {
            sampling: drama3::Drama3Sampling::default(),
        }
    }

    pub fn yue2_default() -> Self {
        Self::Yue2 {
            sampling: yue2::Yue2Sampling::default(),
        }
    }

    pub fn minimax_music3_default() -> Self {
        Self::MiniMaxMusic3 {
            sampling: minimax_music3::MiniMaxMusic3Sampling::default(),
        }
    }

    pub fn lfm2_audio_default() -> Self {
        Self::Lfm2Audio {
            temperature: None,
            top_k: None,
            max_frames: None,
        }
    }

    pub fn qwen3_tts_default() -> Self {
        Self::Qwen3Tts {
            sampling: qwen3_tts::Sampling::default(),
        }
    }
}

/// What one speech request asks for beyond its input text; each model reads the fields it understands.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, inference_json::FromJson)]
pub struct SpeechOptions {
    /// A voice name, or several separated by commas to blend them.
    pub voice: Option<String>,
    pub speed: Option<f32>,
    /// The model's own phoneme string, spoken instead of the input text.
    pub phonemes: Option<String>,
    /// Seeds the model's sampling noise; unset draws a fresh seed.
    pub seed: Option<u64>,
    /// How to speak, or for a voice design model the voice itself (Qwen3-TTS, OmniVoice, VoxCPM2).
    pub instructions: Option<String>,
    /// The language to speak, by name (Qwen3-TTS, OmniVoice, multilingual Chatterbox, OuteTTS); unset lets the model pick.
    pub language: Option<String>,
    /// A clip of the voice to speak in, for a model that clones voices (Qwen3-TTS Base, OmniVoice, Chatterbox, VoxCPM2,
    /// ZONOS3, Fish Audio S2 Pro and Drama 3).
    #[serde(skip)]
    pub reference: Option<Arc<SpeechReference>>,
}

/// A voice to clone: a clip of it, and optionally what the clip says.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechReference {
    /// Mono samples.
    pub pcm: Vec<f32>,
    pub sample_rate: u32,
    /// The clip's transcript; with it the model continues the clip, without it it takes the voice alone.
    pub text: Option<String>,
}

impl SpeechReference {
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn seconds(&self) -> f32 {
        self.pcm.len() as f32 / self.sample_rate as f32
    }
}

#[derive(Clone, Debug)]
pub struct SpeechGenerationOutput {
    pub pcm: Arc<Vec<f32>>,
    pub rate: usize,
    pub channels: usize,
    /// The input's words in order with when each is spoken, for a model that reads text and can tell (Kokoro).
    pub words: Option<Vec<SpokenWord>>,
}

/// A word of the input and when it is spoken, in seconds from the start of the audio.
#[derive(Clone, Debug, PartialEq)]
pub struct SpokenWord {
    pub text: String,
    /// The word's canonical IPA, as the phonemizer read it; empty when it can't be placed on the word.
    pub ipa: String,
    pub start: f64,
    pub end: f64,
}

inference_nn::json_config!(dia::DiaConfig);
