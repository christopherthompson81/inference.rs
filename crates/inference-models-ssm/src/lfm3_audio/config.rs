use inference_models_speech::Lfm2AudioSampling;
use inference_quant::ShardedVarBuilder;
use serde_json::Value;

use crate::lfm2;

const AUDIO_ENCODER: &str = "audio_encoder_config";
/// How many of a clip's frames the encoder makes one token of.
pub const ENCODER_STRIDE: usize = 8;

/// Where a checkpoint keeps the parts that hear and speak: LFM3-Audio's names or LFM3-Omni's.
#[derive(Clone, Copy, Debug)]
pub struct AudioNames {
    pub text: &'static str,
    pub downsample: &'static str,
    pub encoder: &'static str,
    pub adapter: &'static str,
    /// the adapter's norm and its two linears
    pub adapter_layers: [&'static str; 3],
    pub codes: &'static str,
    /// the module of `depth_linear`, `mask_embedding` and `depth_embeddings`, the root where empty
    pub depth: &'static str,
    pub depthformer: &'static str,
}

const AUDIO_NAMES: AudioNames = AudioNames {
    text: "lfm.model",
    downsample: "encoder.downsample",
    encoder: "encoder.lfm.lfm",
    adapter: "mlp.model",
    adapter_layers: ["0", "1", "3"],
    codes: "codebook_embedding",
    depth: "",
    depthformer: "depthformer.model",
};
const OMNI_NAMES: AudioNames = AudioNames {
    text: "model.language_model",
    downsample: "model.audio_encoder.downsample",
    encoder: "model.audio_encoder.lfm",
    adapter: "model.audio_projector",
    adapter_layers: ["layer_norm", "linear_1", "linear_2"],
    codes: "model.codebook_embedding",
    depth: "model.depth_decoder",
    depthformer: "model.depth_decoder.model",
};

impl AudioNames {
    pub(crate) fn depth_vb(&self, vb: &ShardedVarBuilder) -> ShardedVarBuilder {
        match self.depth {
            "" => vb.clone(),
            depth => vb.pp(depth),
        }
    }
}

/// The encoder a clip is heard with.
#[derive(Clone, Debug)]
pub struct EncoderConfig {
    pub mels: usize,
    pub channels: usize,
    /// an LFM2 whose attention reads `window` tokens back
    pub stack: lfm2::Config,
    pub window: usize,
}

impl EncoderConfig {
    /// The convolutions and the linear after them; the MLP is small beside these.
    pub(crate) fn front_elems(&self) -> usize {
        let flat = self.channels * self.mels / ENCODER_STRIDE;
        2 * self.channels.pow(2) + flat * self.stack.hidden_size
    }
}

/// How speech is spelled and set among the text.
#[derive(Clone, Debug)]
pub struct SpeechConfig {
    pub codebooks: usize,
    /// a codebook's codes and the one that ends the audio
    pub rows: usize,
    /// the codebooks each pass spells
    pub schedule: Vec<usize>,
    pub depth: lfm2::Config,
    pub interleaved_text: usize,
    pub interleaved_audio: usize,
    pub sampling: Lfm2AudioSampling,
}

/// The audio side of LFM3-Audio's config, or of LFM3-Omni's.
#[derive(Clone, Debug)]
pub struct AudioConfig {
    pub names: AudioNames,
    pub text: lfm2::Config,
    pub encoder: EncoderConfig,
    /// absent from a projector that only hears
    pub speech: Option<SpeechConfig>,
}

/// Whether `config` is that of an LFM3 with an audio encoder.
pub fn hears(config: &Value) -> bool {
    config.get(AUDIO_ENCODER).is_some() || config["depthformer"]["model_type"] == "lfm3"
}

/// The sampling of the published `generation_config.json`, which a GGUF records in its own keys.
fn sampling(config: &Value, published: Lfm2AudioSampling) -> Lfm2AudioSampling {
    let own = &config["audio_sampling"];
    let number = |key: &str, published: f32| match own[key].as_f64() {
        #[allow(clippy::cast_possible_truncation)]
        Some(value) => value as f32,
        None => published,
    };
    let count = |key: &str, published: usize| {
        let value = own[key]
            .as_u64()
            .and_then(|value| usize::try_from(value).ok());
        value.unwrap_or(published)
    };
    Lfm2AudioSampling {
        temperature: number("audio_temperature", published.temperature),
        top_k: count("audio_top_k", published.top_k),
        repetition_penalty: number("audio_repetition_penalty", published.repetition_penalty),
        repetition_window: count("audio_repetition_window", published.repetition_window),
        ..published
    }
}

fn part<T: inference_json::FromJson>(config: &Value, name: &str) -> anyhow::Result<T> {
    let value = config
        .pointer(name)
        .ok_or_else(|| anyhow::anyhow!("an LFM3 audio config has no `{name}`"))?;
    T::from_json(value).map_err(|error| anyhow::anyhow!("`{name}`: {error}"))
}

impl AudioConfig {
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let config: Value = serde_json::from_str(json)?;
        let size = |name: &str| part::<usize>(&config, name);
        if config.get("depthformer").is_some() {
            let codebooks = size("/codebooks")?;
            let passes = size("/maskgit_steps")?;
            anyhow::ensure!(
                (1..=codebooks).contains(&passes),
                "{passes} passes cannot spell {codebooks} codebooks"
            );
            let mut schedule = vec![codebooks / passes; passes];
            schedule[passes - 1] += codebooks % passes;
            return Ok(Self {
                names: AUDIO_NAMES,
                text: part(&config, "/lfm")?,
                encoder: EncoderConfig {
                    mels: size("/encoder/dim_in")?,
                    channels: size("/encoder/dim_conv")?,
                    stack: part(&config, "/encoder/lfm")?,
                    window: size("/encoder/sliding_window")?,
                },
                speech: Some(SpeechConfig {
                    codebooks,
                    rows: size("/audio_vocab_size")?,
                    schedule,
                    depth: part(&config, "/depthformer")?,
                    interleaved_text: size("/interleaved_n_text")?,
                    interleaved_audio: size("/interleaved_n_audio")?,
                    sampling: sampling(
                        &config,
                        Lfm2AudioSampling {
                            temperature: 1.0,
                            top_k: 128,
                            repetition_penalty: 1.1,
                            repetition_window: 4096,
                            ..Lfm2AudioSampling::default()
                        },
                    ),
                }),
            });
        }
        let encoder = format!("/{AUDIO_ENCODER}");
        let speech = || -> anyhow::Result<SpeechConfig> {
            Ok(SpeechConfig {
                codebooks: size("/num_codebooks")?,
                rows: size("/codebook_size")?,
                schedule: part(&config, "/maskgit_schedule")?,
                depth: part(&config, "/depth_config")?,
                interleaved_text: size("/interleaved_n_text")?,
                interleaved_audio: size("/interleaved_n_audio")?,
                sampling: sampling(
                    &config,
                    Lfm2AudioSampling {
                        temperature: 0.4,
                        top_k: 0,
                        repetition_penalty: 1.2,
                        repetition_window: 64,
                        ..Lfm2AudioSampling::default()
                    },
                ),
            })
        };
        Ok(Self {
            names: OMNI_NAMES,
            text: part(&config, "/text_config")?,
            encoder: EncoderConfig {
                mels: size(&format!("{encoder}/num_mel_bins"))?,
                channels: size(&format!("{encoder}/conv_channels"))?,
                stack: part(&config, &format!("{encoder}/text_config"))?,
                window: size(&format!("{encoder}/sliding_window"))?,
            },
            speech: config
                .get("depth_config")
                .is_some()
                .then(speech)
                .transpose()?,
        })
    }
}
