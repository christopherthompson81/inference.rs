use super::speech_backbone::BackboneLoad;
use super::{
    AdapterPaths, AnyMoePipelineMixin, Cache, CacheManagerMixin, EitherCache, ForwardInputsResult,
    GeneralMetadata, InputProcessorOutput, InputsProcessor, InputsProcessorType, IsqPipelineMixin,
    Loader, MessagesAction, MetadataMixin, ModelCategory, ModelKind, ModelPaths,
    PreProcessingMixin, Processor, TokenSource, audiocpp,
};
use crate::device_map::{self, DeviceMapper};
use crate::distributed::{WorkerTransferData, use_ring};
use crate::paged_attention::PagedAttentionMeta;
use crate::pipeline::LoadOptions;
use crate::pipeline::{
    ChatTemplate, EmbeddingModulePaths, Modalities, MultimodalLoaderType, SupportedModality,
};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::{Abandonment, Sequence};
use crate::utils::progress::ProgressScopeGuard;
use crate::utils::varbuilder_utils::DeviceForLoadTensor;
use crate::utils::varbuilder_utils::from_mmaped_safetensors;
use crate::verified_download::{Expected, download};
use crate::{DeviceMapSetting, MessageContent, Pipeline, SpeechGenerationConfig, distributed};
use anyhow::Result;
use futures::future::BoxFuture;
use hf_hub::{Repo, RepoType, api::sync::ApiRepo};
use indexmap::IndexMap;
use inference_gguf::audiocpp::AudioCppGguf;
use inference_models_speech::chatterbox::{self, Chatterbox, ChatterboxFiles, Edition};
use inference_models_speech::drama3::{self, Drama3};
use inference_models_speech::fish_s2::{self, FishS2, FishS2Config};
use inference_models_speech::gguf_layout::{self, Family, Found};
use inference_models_speech::kokoro::{GGUF_EXTENSION, KokoroConfig, KokoroTts, is_kokoro_gguf};
use inference_models_speech::minimax_music3::{self, MiniMaxMusic3};
use inference_models_speech::omnivoice::{self, OmniVoice, OmniVoiceConfig};
use inference_models_speech::outetts::{self, OuteTts};
use inference_models_speech::pocket_tts::{self, PocketTts};
use inference_models_speech::qwen3_tts::{self, Qwen3Tts, Qwen3TtsConfig};
use inference_models_speech::voxcpm2::{self, VoxCpm2, VoxCpm2Config};
use inference_models_speech::wavtokenizer::is_wavtokenizer_gguf;
use inference_models_speech::yue2::{self, Yue2, Yue2Config};
use inference_models_speech::zonos3::{self, Zonos3, Zonos3Config};
use inference_models_speech::{
    DiaConfig, DiaPipeline, MusicCapabilities, MusicOptions, SpeechCapabilities, SpeechOptions,
    Watch,
};
#[cfg(feature = "models-ssm")]
use inference_models_ssm::lfm2_audio::speech::{self as lfm2_speech, Lfm2AudioSpeaker};
use inference_quant::IsqType;
use inference_tensor::nn::VarBuilder;
use inference_tensor::{Device, Tensor};
use rand_isaac::Isaac64Rng;
use regex::Regex;
use serde::Serialize;
use std::any::Any;
use std::collections::HashMap;
use std::env;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use tokenizers::Tokenizer;
use tokio::sync::Mutex;

const SAFETENSORS_EXTENSION: &str = "safetensors";
const DIA_DAC_MODEL: &str = "EricB/dac_44khz";
pub(super) const CHATTERBOX: &str = "chatterbox";
// the watermark network of the `resemble-perth` package that Chatterbox's own code loads
const PERTH_FILE: &str = "perth_net_250000.pth.tar";
const PERTH_URL: &str = "https://raw.githubusercontent.com/resemble-ai/Perth/ff1c8ac55a976971245cdd53c18d6131ca00d993/\
                         src/perth/perth_net/pretrained/implicit/";
const PERTH_SHA256: &str = "a15bce457ebc53ce5e6c9c3f11df78cf7ee2bf9cdab0a798902135b4c4027670";
const PERTH_SIZE: u64 = 37_429_684;
// the most a request takes on a GPU beside the loaded Drama 3: 1734 MiB measured, for a clip of 30 s and a full context
const DRAMA3_WORKING_BYTES: usize = 1792 << 20;
const KOKORO_VOICES_DIR: &str = "voices";
const KOKORO_SAFETENSORS: &str = "model.safetensors";
const KOKORO_CONFIG: &str = "config.json";
// a Kokoro package names its tensors `kokoro/<name>`
const AUDIOCPP_KOKORO_SOURCE: &str = "kokoro";
// a Qwen3-TTS package's sources: the talker's weights and its speech tokenizer's (the codec)
const AUDIOCPP_QWEN3_TTS_TALKER: &str = "model_weights";
const AUDIOCPP_QWEN3_TTS_CODEC: &str = "speech_tokenizer_weights";

#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Copy, Debug, inference_json::FromJson, Serialize, PartialEq, strum::EnumIter)]
pub enum SpeechLoaderType {
    #[serde(rename = "dia")]
    Dia,
    #[serde(rename = "kokoro")]
    Kokoro,
    #[serde(rename = "qwen3_tts")]
    Qwen3Tts,
    #[serde(rename = "pocket_tts")]
    PocketTts,
    #[serde(rename = "omnivoice")]
    OmniVoice,
    #[serde(rename = "chatterbox")]
    Chatterbox,
    #[serde(rename = "outetts")]
    OuteTts,
    #[serde(rename = "voxcpm2")]
    VoxCpm2,
    #[serde(rename = "zonos3")]
    Zonos3,
    #[serde(rename = "fish_s2")]
    FishS2,
    #[serde(rename = "drama3")]
    Drama3,
    /// writes music
    #[serde(rename = "yue2")]
    Yue2,
    /// writes music
    #[serde(rename = "minimax_music3")]
    MiniMaxMusic3,
    /// LFM2-Audio, and LFM3-Audio and LFM3-Omni
    #[serde(rename = "lfm2_audio", alias = "lfm3_audio", alias = "lfm3_omni")]
    Lfm2Audio,
}

impl FromStr for SpeechLoaderType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "dia" => Ok(Self::Dia),
            "kokoro" => Ok(Self::Kokoro),
            "qwen3_tts" => Ok(Self::Qwen3Tts),
            "pocket_tts" | "pockettts" => Ok(Self::PocketTts),
            "omnivoice" => Ok(Self::OmniVoice),
            "chatterbox" => Ok(Self::Chatterbox),
            "outetts" => Ok(Self::OuteTts),
            "voxcpm2" => Ok(Self::VoxCpm2),
            "zonos3" => Ok(Self::Zonos3),
            "fish_s2" => Ok(Self::FishS2),
            "drama3" => Ok(Self::Drama3),
            "yue2" => Ok(Self::Yue2),
            minimax_music3::MODEL_TYPE => Ok(Self::MiniMaxMusic3),
            "lfm2_audio" | "lfm3_audio" | "lfm3_omni" => Ok(Self::Lfm2Audio),
            a => Err(format!(
                "Unknown architecture `{a}`. Possible architectures: `dia`, `kokoro`, `qwen3_tts`, `pocket_tts`, `omnivoice`, `chatterbox`, `outetts`, `voxcpm2`, `zonos3`, `fish_s2`, `drama3`, `yue2`, `minimax_music3`, `lfm2_audio`."
            )),
        }
    }
}

impl SpeechLoaderType {
    /// Whether the model writes songs rather than speaks.
    pub fn writes_music(self) -> bool {
        matches!(self, Self::Yue2 | Self::MiniMaxMusic3)
    }

    /// Auto-detect speech loader type from a config.json string.
    pub fn auto_detect_from_config(config: &str) -> Option<Self> {
        if pocket_tts::is_phonon(config) {
            return Some(Self::PocketTts);
        }
        if serde_json::from_str::<KokoroConfig>(config).is_ok() {
            return Some(Self::Kokoro);
        }
        if Qwen3TtsConfig::from_json(config).is_ok() {
            return Some(Self::Qwen3Tts);
        }
        if DiaConfig::from_json(config).is_ok() {
            return Some(Self::Dia);
        }
        if OmniVoiceConfig::from_json(config).is_ok() {
            return Some(Self::OmniVoice);
        }
        if VoxCpm2Config::from_json(config).is_ok() {
            return Some(Self::VoxCpm2);
        }
        if Zonos3Config::from_json(config).is_ok() {
            return Some(Self::Zonos3);
        }
        if FishS2Config::from_json(config).is_ok() {
            return Some(Self::FishS2);
        }
        if drama3::is_config(config) {
            return Some(Self::Drama3);
        }
        if Yue2Config::from_json(config).is_ok() {
            return Some(Self::Yue2);
        }
        if minimax_music3::is_config(config) {
            return Some(Self::MiniMaxMusic3);
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct SpeechModelPaths {
    weights: Vec<PathBuf>,
    config: PathBuf,
    voices: Vec<PathBuf>,
}

impl SpeechModelPaths {
    /// The directory the config is in, and the dtype `dtype` means on `device`, whose kernels are made sure of.
    fn dir_and_dtype(
        &self,
        dtype: &dyn crate::TryIntoDType,
        device: &Device,
    ) -> Result<(&std::path::Path, inference_tensor::DType)> {
        let dir = self
            .config
            .parent()
            .ok_or_else(|| anyhow::anyhow!("`{}` has no directory", self.config.display()))?;
        crate::pipeline::loading::ensure_cuda_kernels(std::slice::from_ref(device))?;
        let dtype = DeviceMapSetting::dummy()
            .into_mapper(usize::MAX, device, None, std::slice::from_ref(device))?
            .get_min_dtype(dtype)?;
        Ok((dir, dtype))
    }
}

impl ModelPaths for SpeechModelPaths {
    fn get_config_filename(&self) -> &PathBuf {
        &self.config
    }
    fn get_tokenizer_filename(&self) -> &PathBuf {
        unreachable!("Use `std::any::Any`.")
    }
    fn get_weight_filenames(&self) -> &[PathBuf] {
        &self.weights
    }
    fn get_template_filename(&self) -> &Option<PathBuf> {
        unreachable!("Use `std::any::Any`.")
    }
    fn get_gen_conf_filename(&self) -> Option<&PathBuf> {
        unreachable!("Use `std::any::Any`.")
    }
    fn get_preprocessor_config(&self) -> &Option<PathBuf> {
        unreachable!("Use `std::any::Any`.")
    }
    fn get_processor_config(&self) -> &Option<PathBuf> {
        unreachable!("Use `std::any::Any`.")
    }
    fn get_chat_template_explicit(&self) -> &Option<PathBuf> {
        unreachable!("Use `std::any::Any`.")
    }
    fn get_adapter_paths(&self) -> &AdapterPaths {
        unreachable!("Use `std::any::Any`.")
    }
    fn get_modules(&self) -> Option<&[EmbeddingModulePaths]> {
        unreachable!("Use `std::any::Any`.")
    }
}

pub struct SpeechProcessor;

impl Processor for SpeechProcessor {
    fn process(
        &self,
        _pipeline: &dyn Pipeline,
        _messages: Vec<IndexMap<String, MessageContent>>,
        _add_generation_prompt: bool,
        _add_special_tokens: bool,
        _enable_thinking: Option<bool>,
        _reasoning_effort: Option<crate::request::ReasoningEffort>,
        _tools: Vec<crate::Tool>,
    ) -> Result<(Vec<u32>, String)> {
        anyhow::bail!(
            "SpeechProcessor::process should not be used. It does not expect chat messages."
        )
    }
    fn inputs_processor(&self) -> Arc<dyn InputsProcessor> {
        Arc::new(SpeechInputsProcessor)
    }
    fn get_special_tokens(&self) -> &[&'static str] {
        &[]
    }
    fn template_action(&self) -> MessagesAction {
        // Just a default
        MessagesAction::FlattenOnlyText
    }
}

pub struct SpeechInputsProcessor;

#[derive(Clone)]
pub struct ModelInputs {
    pub(crate) prompts: Vec<String>,
    pub(crate) options: Vec<SpeechOptions>,
    // of a music request
    pub(crate) songs: Vec<(MusicOptions, Abandonment, Option<crate::MusicProgressHook>)>,
}

impl InputsProcessor for SpeechInputsProcessor {
    fn get_type(&self) -> InputsProcessorType {
        InputsProcessorType::Text
    }

    fn process_inputs(
        &self,
        _tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        _is_prompt: bool,
        _device: &Device,
        _no_kv_cache: bool,
        _last_n_context_len: Option<(usize, usize)>,
        _return_raw_logits: bool,
        _sliding_window: Option<usize>,
        _other_config: Option<Arc<dyn Any>>,
        _paged_attn_metadata: Option<PagedAttentionMeta>,
        _mapper: Option<&dyn DeviceMapper>,
    ) -> Result<InputProcessorOutput> {
        let inputs = ModelInputs {
            prompts: input_seqs
                .iter()
                .map(|seq| seq.get_initial_prompt().to_string())
                .collect(),
            options: input_seqs
                .iter()
                .map(|seq| seq.speech_options().cloned().unwrap_or_default())
                .collect(),
            songs: input_seqs
                .iter()
                .filter_map(|seq| {
                    let progress = seq.music_progress().cloned();
                    Some((seq.music_options()?.clone(), seq.abandonment(), progress))
                })
                .collect(),
        };
        Ok(InputProcessorOutput {
            inputs: Box::new(inputs),
            seq_indices: (0..input_seqs.len()).collect::<Vec<_>>(),
        })
    }
}

enum SpeechModel {
    Dia(Box<DiaPipeline>),
    Kokoro(Box<KokoroTts>),
    Qwen3Tts(Box<Qwen3Tts>),
    PocketTts(Box<PocketTts>),
    OmniVoice(Box<OmniVoice>),
    Chatterbox(Box<Chatterbox>),
    OuteTts(Box<OuteTts>),
    VoxCpm2(Box<VoxCpm2>),
    Zonos3(Box<Zonos3>),
    FishS2(Box<FishS2>),
    Drama3(Box<Drama3>),
    Yue2(Box<Yue2>),
    MiniMaxMusic3(Box<MiniMaxMusic3>),
    #[cfg(feature = "models-ssm")]
    Lfm2Audio(Box<Lfm2AudioSpeaker>),
}

pub struct SpeechPipeline {
    model_id: String,
    model: SpeechModel,
    metadata: Arc<GeneralMetadata>,
    dummy_cache: EitherCache,
    cfg: SpeechGenerationConfig,
}

pub struct SpeechLoader {
    pub model_id: String,
    pub dac_model_id: Option<String>,
    /// Unset reads the architecture from the model's `config.json`.
    pub arch: Option<SpeechLoaderType>,
    pub cfg: Option<SpeechGenerationConfig>,
}

/// A local Kokoro GGUF: the file itself, or the one `.gguf` in a directory without the release's `config.json`.
pub(crate) fn local_kokoro_gguf(model_id: &str) -> Option<PathBuf> {
    let path = std::path::Path::new(model_id);
    let file = if path.is_dir() {
        if path.join(KOKORO_CONFIG).exists() {
            return None;
        }
        let mut ggufs = std::fs::read_dir(path)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == GGUF_EXTENSION));
        match (ggufs.next(), ggufs.next()) {
            (Some(only), None) => only,
            _ => return None,
        }
    } else {
        path.to_path_buf()
    };
    is_kokoro_gguf(&file).then_some(file)
}

/// A local Qwen3-TTS GGUF pair: the talker (the file, or the one in a directory) and the mmproj beside it.
pub(crate) fn local_qwen3_tts_gguf(model_id: &str) -> Option<(PathBuf, PathBuf)> {
    qwen3_tts::gguf::files(std::path::Path::new(model_id))
}

/// A local pair of llama.cpp's Fish Audio S2 GGUFs, told by its mmproj: the other file is a Qwen3's.
pub(crate) fn local_fish_s2_gguf(model_id: &str) -> Option<(PathBuf, PathBuf)> {
    fish_s2::gguf::files(std::path::Path::new(model_id))
}

/// A local pair of llama.cpp's Drama 3 GGUFs, told by its mmproj: the other file is a Qwen3.5-MoE's.
pub(crate) fn local_drama3_gguf(model_id: &str) -> Option<(PathBuf, PathBuf)> {
    drama3::gguf::files(std::path::Path::new(model_id))
}

/// The local GGUFs that `model_id` names in a layout of `gguf_layout`, and the model they are of.
pub(crate) fn local_layout(model_id: &str) -> Result<Option<(SpeechLoaderType, Found)>> {
    let found = gguf_layout::find(std::path::Path::new(model_id))?;
    Ok(found.and_then(spoken))
}

/// The model `files` are all the GGUFs of, in a layout of `gguf_layout`.
pub(crate) fn given_layout(files: &[PathBuf]) -> Option<(SpeechLoaderType, Found)> {
    gguf_layout::given(files).and_then(spoken)
}

fn spoken(found: Found) -> Option<(SpeechLoaderType, Found)> {
    let arch = match found.layout.family {
        Family::Chatterbox => SpeechLoaderType::Chatterbox,
        Family::Kokoro => SpeechLoaderType::Kokoro,
        Family::CohereAsrV2 | Family::Hibiki => return None,
    };
    Some((arch, found))
}

impl SpeechLoader {
    pub(crate) fn load_layout(
        &self,
        found: SpeechLoaderType,
        files: Found,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        if let Some(arch) = self.arch.filter(|arch| *arch != found) {
            anyhow::bail!("`{}` is {}, not {arch:?}", self.model_id, files.layout.name)
        }
        let config = files.paths[0].clone();
        let mut weights = files.paths;
        if found == SpeechLoaderType::Chatterbox {
            weights.push(perth_weights(config.parent())?);
        }
        let paths = SpeechModelPaths {
            weights,
            config,
            voices: Vec::new(),
        };
        let loader = Self {
            model_id: self.model_id.clone(),
            dac_model_id: self.dac_model_id.clone(),
            arch: Some(found),
            cfg: self.cfg,
        };
        loader.load_model_from_path(&paths, options)
    }
}

fn detect_arch(config: &std::path::Path) -> Result<SpeechLoaderType> {
    if is_kokoro_gguf(config) {
        return Ok(SpeechLoaderType::Kokoro);
    }
    if qwen3_tts::gguf::is_qwen3_tts_gguf(config) {
        return Ok(SpeechLoaderType::Qwen3Tts);
    }
    let json = std::fs::read_to_string(config)?;
    // not in `auto_detect_from_config`: loaded with no architecture given, this model chats
    let class = &serde_json::from_str::<serde_json::Value>(&json)?["architectures"][0];
    let chats = [
        MultimodalLoaderType::Lfm2Audio,
        MultimodalLoaderType::Lfm3Audio,
        MultimodalLoaderType::Lfm3Omni,
    ];
    if chats.iter().any(|kind| *class == kind.causal_lm_name()) {
        return Ok(SpeechLoaderType::Lfm2Audio);
    }
    SpeechLoaderType::auto_detect_from_config(&json).ok_or_else(|| {
        anyhow::anyhow!(
            "`{}` is not the config of a Dia, Kokoro, Phonon, Qwen3-TTS, OmniVoice, VoxCPM2, ZONOS3, Fish Audio S2, Drama 3, YuE2, MiniMax-Music3, LFM2-Audio, LFM3-Audio or LFM3-Omni model; pass the architecture explicitly",
            config.display()
        )
    })
}

impl Loader for SpeechLoader {
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let silent = options.silent;
        let _progress_guard = ProgressScopeGuard::new(silent);
        if let Some(named) =
            audiocpp::find(&self.model_id, revision.as_deref(), &token_source, silent)?
        {
            let gguf = &named.package.gguf;
            let arch = audiocpp::speech_family(&named.family).ok_or_else(|| {
                anyhow::anyhow!(
                    "`{}` is an audio.cpp `{}` GGUF, not a speech model this loads",
                    gguf.display(),
                    named.family
                )
            })?;
            if let Some(given) = self.arch.filter(|given| *given != arch) {
                anyhow::bail!("`{}` is a {arch:?} GGUF, not {given:?}", gguf.display())
            }
            let voices = match arch {
                SpeechLoaderType::Kokoro => {
                    std::fs::read_dir(named.package.dir.join(KOKORO_VOICES_DIR))?
                        .map(|e| Ok(e?.path()))
                        .collect::<std::io::Result<Vec<_>>>()?
                }
                _ => Vec::new(),
            };
            let weights = match arch {
                SpeechLoaderType::Chatterbox => {
                    vec![
                        audiocpp::chatterbox_t3(&named)?,
                        perth_weights(gguf.parent())?,
                    ]
                }
                _ => vec![gguf.clone()],
            };
            let paths = SpeechModelPaths {
                weights,
                config: named.package.dir.join(KOKORO_CONFIG),
                voices,
            };
            return self.load_model_from_path(&paths, options);
        }
        if let Some(gguf) = local_kokoro_gguf(&self.model_id) {
            if let Some(arch) = self.arch.filter(|arch| *arch != SpeechLoaderType::Kokoro) {
                anyhow::bail!("`{}` is a Kokoro GGUF, not {arch:?}", gguf.display())
            }
            let paths = SpeechModelPaths {
                weights: vec![gguf.clone()],
                config: gguf,
                voices: Vec::new(),
            };
            return self.load_model_from_path(&paths, options);
        }
        if let Some((found, files)) = local_layout(&self.model_id)? {
            return self.load_layout(found, files, options);
        }
        let pairs = [
            (
                SpeechLoaderType::Qwen3Tts,
                local_qwen3_tts_gguf(&self.model_id),
            ),
            (SpeechLoaderType::FishS2, local_fish_s2_gguf(&self.model_id)),
            (SpeechLoaderType::Drama3, local_drama3_gguf(&self.model_id)),
        ];
        for (found, pair) in pairs {
            let Some((talker, mmproj)) = pair else {
                continue;
            };
            if let Some(arch) = self.arch.filter(|arch| *arch != found) {
                anyhow::bail!("`{}` is a {found:?} GGUF, not {arch:?}", talker.display())
            }
            let paths = SpeechModelPaths {
                weights: vec![talker.clone(), mmproj],
                config: talker,
                voices: Vec::new(),
            };
            // the text models of Fish Audio's say they are a Qwen3 and a Qwen3.5
            let loader = Self {
                model_id: self.model_id.clone(),
                dac_model_id: self.dac_model_id.clone(),
                arch: Some(found),
                cfg: self.cfg,
            };
            return loader.load_model_from_path(&paths, options);
        }
        let pocket_named = pocket_folder(&self.model_id).is_some();
        let arch = match self.arch {
            Some(arch) => arch,
            None if pocket_named => SpeechLoaderType::PocketTts,
            None if chatterbox_t3(&self.model_id).is_some() => SpeechLoaderType::Chatterbox,
            None => {
                let api = crate::pipeline::hf::build_api(&token_source, !silent)?;
                let rev = revision.clone().unwrap_or_else(|| "main".to_string());
                let api = api.repo(Repo::with_revision(
                    self.model_id.clone(),
                    RepoType::Model,
                    rev.clone(),
                ));
                let id = std::path::Path::new(&self.model_id);
                match crate::pipeline::hf::get_file(&api, id, "config.json", &rev) {
                    Ok(_) if has_outetts_tokens(&api, id, &rev) => SpeechLoaderType::OuteTts,
                    Ok(config) => detect_arch(&config)?,
                    // these have no config, and are told by their files
                    Err(err) => {
                        let files = crate::pipeline::hf::list_repo_files(&api, id, false, &rev)?;
                        if has_default_language(&files) {
                            SpeechLoaderType::PocketTts
                        } else if is_chatterbox(&files) {
                            SpeechLoaderType::Chatterbox
                        } else {
                            return Err(err);
                        }
                    }
                }
            }
        };
        if arch == SpeechLoaderType::Kokoro {
            let paths = kokoro_paths(&self.model_id, revision, &token_source, silent)?;
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::Qwen3Tts {
            let paths = qwen3_tts_paths(&self.model_id, revision, &token_source, silent)?;
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::Chatterbox {
            let paths = chatterbox_paths(&self.model_id, revision, &token_source, silent)?;
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::OuteTts {
            let paths = outetts_paths(&self.model_id, revision, &token_source, silent)?;
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::PocketTts {
            let paths =
                match phonon_paths(&self.model_id, revision.as_deref(), &token_source, silent)? {
                    Some(paths) => paths,
                    None => pocket_tts_paths(&self.model_id, revision, &token_source, silent)?,
                };
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::OmniVoice {
            let files = omnivoice::FILES;
            let paths = beside_config(&self.model_id, revision, &token_source, silent, &files)?;
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::VoxCpm2 {
            let files = voxcpm2::FILES;
            let paths = beside_config(&self.model_id, revision, &token_source, silent, &files)?;
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::Zonos3 {
            let paths = zonos3_paths(&self.model_id, revision, &token_source, silent)?;
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::FishS2 {
            let paths = fish_s2_paths(&self.model_id, revision, &token_source, silent)?;
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::Drama3 {
            anyhow::bail!(
                "`{}` is not a folder with Drama 3's GGUF and its mmproj, the one form it loads from: download both files \
                 of `ggml-org/drama-3-GGUF` into one folder and pass its path",
                self.model_id
            )
        }
        if arch == SpeechLoaderType::Yue2 {
            let vae = self.dac_model_id.as_deref();
            let paths = yue2_paths(&self.model_id, vae, revision, &token_source, silent)?;
            return self.load_model_from_path(&paths, options);
        }
        if arch == SpeechLoaderType::MiniMaxMusic3 {
            let paths = minimax_music3_paths(&self.model_id, revision, &token_source, silent)?;
            return self.load_model_from_path(&paths, options);
        }
        #[cfg(feature = "models-ssm")]
        if arch == SpeechLoaderType::Lfm2Audio {
            let paths = lfm2_audio_paths(&self.model_id, revision, &token_source, silent)?;
            return self.load_model_from_path(&paths, options);
        }
        let paths: anyhow::Result<Box<dyn ModelPaths>> = {
            // Main weights first, DAC is the final one.
            let mut weights = Vec::new();

            // Main model
            let config = {
                let api = crate::pipeline::hf::build_api(&token_source, !silent)?;
                let revision = revision.clone().unwrap_or("main".to_string());
                let api = api.repo(Repo::with_revision(
                    self.model_id.to_string(),
                    RepoType::Model,
                    revision.clone(),
                ));
                let model_id = std::path::Path::new(&self.model_id);

                let weight =
                    crate::pipeline::hf::get_file(&api, model_id, "model.safetensors", &revision)?;
                let config =
                    crate::pipeline::hf::get_file(&api, model_id, "config.json", &revision)?;
                weights.push(weight);
                config
            };

            // DAC model
            {
                let api = crate::pipeline::hf::build_api(&token_source, !silent)?;
                let revision = revision.unwrap_or("main".to_string());

                // Apply default here
                let dac_model = self
                    .dac_model_id
                    .clone()
                    .unwrap_or_else(|| DIA_DAC_MODEL.to_string());

                let api = api.repo(Repo::with_revision(
                    dac_model.clone(),
                    RepoType::Model,
                    revision.clone(),
                ));
                let model_id = std::path::Path::new(&dac_model);

                let weight =
                    crate::pipeline::hf::get_file(&api, model_id, "model.safetensors", &revision)?;
                weights.push(weight);
            }

            Ok(Box::new(SpeechModelPaths {
                weights,
                config,
                voices: Vec::new(),
            }))
        };
        self.load_model_from_path(paths?.as_ref(), options)
    }

    fn load_model_from_path(
        &self,
        paths: &dyn ModelPaths,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let LoadOptions {
            dtype,
            device,
            silent,
            mapper,
            in_situ_quant,
            embeddings_on_host,
            moe_expert_cache,
            ..
        } = options;
        let _progress_guard = ProgressScopeGuard::new(silent);
        let paths = paths
            .as_any()
            .downcast_ref::<SpeechModelPaths>()
            .expect("Path downcast failed.");

        if matches!(mapper, DeviceMapSetting::Map(_)) {
            anyhow::bail!("Device mapping is not supported for speech models.")
        }

        let arch = match self.arch {
            Some(arch) => arch,
            None => detect_arch(&paths.config)?,
        };
        if arch == SpeechLoaderType::Kokoro {
            if in_situ_quant.is_some() {
                anyhow::bail!("Kokoro does not support in-situ quantization.")
            }
            let Some(weights) = paths.weights.first() else {
                anyhow::bail!("Kokoro has no weight file")
            };
            let model = if let Some(found) = gguf_layout::given(&paths.weights) {
                KokoroTts::load_layout(&found, device)?
            } else if inference_gguf::audiocpp::is_audiocpp_gguf(weights) {
                let vb = AudioCppGguf::open(weights)?.dense_var_builder(
                    Some(AUDIOCPP_KOKORO_SOURCE),
                    inference_tensor::DType::F32,
                    device,
                    None,
                )?;
                KokoroTts::load_with(&paths.config, vb, &paths.voices)?
            } else {
                KokoroTts::load(&paths.config, weights, &paths.voices, device)?
            };
            // the data repo is public, and text input is optional: a failure here leaves `phonemes` requests working
            if let Err(err) = super::phonemizer_data::install(&TokenSource::None, !silent)
                .and_then(|()| Ok(model.prepare_text_input()?))
            {
                tracing::warn!("Kokoro's text input is unavailable until its data loads: {err}");
            }
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::Kokoro(Box::new(model)),
                inference_tensor::DType::F32,
                match self.cfg {
                    None => SpeechGenerationConfig::kokoro_default(),
                    Some(cfg @ SpeechGenerationConfig::Kokoro { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a Kokoro model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::Qwen3Tts {
            if in_situ_quant.is_some() {
                anyhow::bail!("Qwen3-TTS does not support in-situ quantization.")
            }
            crate::pipeline::loading::ensure_cuda_kernels(std::slice::from_ref(device))?;
            let dtype = DeviceMapSetting::dummy()
                .into_mapper(usize::MAX, device, None, std::slice::from_ref(device))?
                .get_min_dtype(dtype)?;
            let model = match paths.weights.as_slice() {
                [talker, mmproj] if qwen3_tts::gguf::is_qwen3_tts_gguf(talker) => {
                    Qwen3Tts::load_gguf(talker, mmproj, dtype, device)?
                }
                [gguf] if inference_gguf::audiocpp::is_audiocpp_gguf(gguf) => {
                    let package = AudioCppGguf::open(gguf)?;
                    let dir = paths.config.parent().ok_or_else(|| {
                        anyhow::anyhow!("`{}` has no directory", paths.config.display())
                    })?;
                    Qwen3Tts::load_with(
                        dir,
                        &package.var_builder(Some(AUDIOCPP_QWEN3_TTS_TALKER), dtype, device)?,
                        &package.var_builder(
                            Some(AUDIOCPP_QWEN3_TTS_CODEC),
                            inference_tensor::DType::F32,
                            device,
                        )?,
                        device,
                    )?
                }
                _ => {
                    let dir = paths.config.parent().ok_or_else(|| {
                        anyhow::anyhow!("`{}` has no directory", paths.config.display())
                    })?;
                    Qwen3Tts::load(dir, dtype, device)?
                }
            };
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::Qwen3Tts(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::qwen3_tts_default(),
                    Some(cfg @ SpeechGenerationConfig::Qwen3Tts { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a Qwen3-TTS model was given {cfg:?}"),
                },
            ))));
        }

        #[cfg(not(feature = "models-ssm"))]
        if arch == SpeechLoaderType::Lfm2Audio {
            anyhow::bail!("this build leaves out LFM2-Audio (the `models-ssm` feature)")
        }
        #[cfg(feature = "models-ssm")]
        if arch == SpeechLoaderType::Lfm2Audio {
            if in_situ_quant.is_some() {
                anyhow::bail!("LFM2-Audio does not support in-situ quantization when it speaks.")
            }
            let (dir, dtype) = paths.dir_and_dtype(dtype, device)?;
            let model = Lfm2AudioSpeaker::load(dir, dtype, device)?;
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::Lfm2Audio(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::lfm2_audio_default(),
                    Some(cfg @ SpeechGenerationConfig::Lfm2Audio { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("an LFM2-Audio model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::PocketTts {
            if in_situ_quant.is_some() {
                anyhow::bail!("Pocket TTS does not support in-situ quantization.")
            }
            let (dir, _) = paths.dir_and_dtype(dtype, device)?;
            let model = PocketTts::load(dir, &paths.voices, device)?;
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::PocketTts(Box::new(model)),
                inference_tensor::DType::F32,
                match self.cfg {
                    None => SpeechGenerationConfig::pocket_tts_default(),
                    Some(cfg @ SpeechGenerationConfig::PocketTts { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a Pocket TTS model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::OmniVoice {
            if in_situ_quant.is_some() {
                anyhow::bail!("OmniVoice does not support in-situ quantization.")
            }
            let (dir, dtype) = paths.dir_and_dtype(dtype, device)?;
            let model = OmniVoice::load(dir, dtype, device)?;
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::OmniVoice(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::omnivoice_default(),
                    Some(cfg @ SpeechGenerationConfig::OmniVoice { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("an OmniVoice model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::VoxCpm2 {
            if in_situ_quant.is_some() {
                anyhow::bail!("VoxCPM2 does not support in-situ quantization.")
            }
            let (dir, dtype) = paths.dir_and_dtype(dtype, device)?;
            let model = VoxCpm2::load(dir, dtype, device)?;
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::VoxCpm2(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::voxcpm2_default(),
                    Some(cfg @ SpeechGenerationConfig::VoxCpm2 { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a VoxCPM2 model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::Zonos3 {
            if in_situ_quant.is_some() {
                anyhow::bail!("ZONOS3 does not support in-situ quantization.")
            }
            let (dir, dtype) = paths.dir_and_dtype(dtype, device)?;
            let codec = paths.weights.last().and_then(|path| path.parent());
            let codec = codec.ok_or_else(|| anyhow::anyhow!("ZONOS3 loads with its codec"))?;
            let model = Zonos3::load(dir, codec, &paths.voices, dtype, device)?;
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::Zonos3(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::zonos3_default(),
                    Some(cfg @ SpeechGenerationConfig::Zonos3 { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a ZONOS3 model was given {cfg:?}"),
                },
            ))));
        }
        if arch == SpeechLoaderType::FishS2 {
            if in_situ_quant.is_some() {
                anyhow::bail!("Fish Audio S2 does not support in-situ quantization.")
            }
            let (dir, dtype) = paths.dir_and_dtype(dtype, device)?;
            let model = match paths.weights.as_slice() {
                [text, mmproj] if text.extension().is_some_and(|e| e == GGUF_EXTENSION) => {
                    FishS2::load_gguf(text, mmproj, dtype, device)?
                }
                weights => {
                    let is_shard = |path: &&PathBuf| {
                        path.extension().is_some_and(|e| e == SAFETENSORS_EXTENSION)
                    };
                    let shards = weights.iter().filter(is_shard).cloned().collect::<Vec<_>>();
                    FishS2::load(dir, &shards, dtype, device)?
                }
            };
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::FishS2(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::fish_s2_default(),
                    Some(cfg @ SpeechGenerationConfig::FishS2 { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a Fish Audio S2 model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::Drama3 {
            if in_situ_quant.is_some() {
                anyhow::bail!("Drama 3 does not support in-situ quantization.")
            }
            let (_, dtype) = paths.dir_and_dtype(dtype, device)?;
            let [text, mmproj] = paths.weights.as_slice() else {
                anyhow::bail!("Drama 3 loads from a GGUF and its mmproj")
            };
            // first, so that the language model's experts are planned around it
            let parts = drama3::gguf::read(mmproj, dtype, device)?;
            let (backbone, tokenizer) = super::speech_backbone::load(BackboneLoad {
                gguf: text,
                positions: parts.tower.config().positions,
                beside_bytes: DRAMA3_WORKING_BYTES,
                dtype,
                device,
                silent,
                embeddings_on_host,
                moe_expert_cache,
            })?;
            let model = Drama3::new(backbone, tokenizer, parts, device)?;
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::Drama3(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::drama3_default(),
                    Some(cfg @ SpeechGenerationConfig::Drama3 { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a Drama 3 model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::Yue2 {
            if in_situ_quant.is_some() {
                anyhow::bail!("YuE2 does not support in-situ quantization.")
            }
            let (dir, dtype) = paths.dir_and_dtype(dtype, device)?;
            let vae = paths.weights.last().and_then(|path| path.parent());
            let vae = vae.ok_or_else(|| anyhow::anyhow!("YuE2 loads with its audio decoder"))?;
            let model = Yue2::load(dir, vae, dtype, device)?;
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::Yue2(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::yue2_default(),
                    Some(cfg @ SpeechGenerationConfig::Yue2 { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a YuE2 model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::MiniMaxMusic3 {
            if in_situ_quant.is_some() {
                anyhow::bail!(
                    "MiniMax-Music3 does not support in-situ quantization; audio.cpp's GGUFs of it load"
                )
            }
            let (dir, dtype) = paths.dir_and_dtype(dtype, device)?;
            let model = if paths.weights.is_empty() {
                MiniMaxMusic3::load(dir, dtype, device)?
            } else {
                audiocpp::minimax_music3(dir, &paths.weights, dtype, device)?
            };
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::MiniMaxMusic3(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::minimax_music3_default(),
                    Some(cfg @ SpeechGenerationConfig::MiniMaxMusic3 { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a MiniMax-Music3 model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::Chatterbox {
            if in_situ_quant.is_some() {
                anyhow::bail!("Chatterbox does not support in-situ quantization.")
            }
            let (dir, dtype) = paths.dir_and_dtype(dtype, device)?;
            let Some(([t3, beside @ ..], watermark)) = paths
                .weights
                .split_last()
                .map(|(watermark, files)| (files, watermark))
            else {
                anyhow::bail!("Chatterbox loads a T3 and a watermark")
            };
            let files = ChatterboxFiles {
                dir: dir.to_path_buf(),
                t3: t3.clone(),
                watermark: watermark.clone(),
            };
            let parts = if beside.is_empty() {
                audiocpp::chatterbox_parts(t3, dir, watermark, dtype, device)?
            } else {
                let given = &paths.weights[..=beside.len()];
                let found = gguf_layout::given(given)
                    .ok_or_else(|| anyhow::anyhow!("these are not the files of a Chatterbox"))?;
                Some(chatterbox::llama_cpp::parts(
                    &found,
                    watermark.clone(),
                    dtype,
                    device,
                )?)
            };
            let model = match parts {
                Some(parts) => Chatterbox::new(parts, device)?,
                None => Chatterbox::load(&files, dtype, device)?,
            };
            // reads kanji and numbers; its data downloads when Japanese, or a number in Chinese, is first asked for
            if model.edition() == Edition::Multilingual
                && let Err(err) = super::phonemizer_data::install(&TokenSource::None, !silent)
            {
                tracing::warn!("Japanese and numbers in Chinese are unavailable: {err}");
            }
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::Chatterbox(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::chatterbox_default(),
                    Some(cfg @ SpeechGenerationConfig::Chatterbox { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("a Chatterbox model was given {cfg:?}"),
                },
            ))));
        }

        if arch == SpeechLoaderType::OuteTts {
            if in_situ_quant.is_some() {
                anyhow::bail!("OuteTTS does not support in-situ quantization.")
            }
            let (dir, dtype) = paths.dir_and_dtype(dtype, device)?;
            let codec = paths
                .weights
                .last()
                .ok_or_else(|| anyhow::anyhow!("OuteTTS loads a codec beside its model"))?;
            let model = OuteTts::load(dir, codec, dtype, device)?;
            return Ok(Arc::new(Mutex::new(SpeechPipeline::new(
                self.model_id.clone(),
                SpeechModel::OuteTts(Box::new(model)),
                dtype,
                match self.cfg {
                    None => SpeechGenerationConfig::outetts_default(),
                    Some(cfg @ SpeechGenerationConfig::OuteTts { .. }) => cfg,
                    Some(cfg) => anyhow::bail!("an OuteTTS model was given {cfg:?}"),
                },
            ))));
        }

        inference_quant::set_immediate_isq(
            in_situ_quant,
            vec![Regex::new(".*")?],
            inference_quant::IsqCaptureMode::Immediate,
        );

        let cfg = DiaConfig::from_json(&std::fs::read_to_string(&paths.config)?)?;

        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = &device {
            unsafe { dev.disable_event_tracking() };
        }
        let use_nccl = inference_quant::distributed::use_nccl();
        let available_devices = if let Ok(payload) = env::var(distributed::IS_DAEMON_FLAG) {
            let payload: WorkerTransferData = serde_json::from_str(&payload)?;
            let WorkerTransferData::Init { worker_rank, .. } = payload;
            vec![inference_tensor::Device::new_cuda(worker_rank + 1)?]
        } else if use_nccl || use_ring() {
            vec![inference_tensor::Device::new_cuda(0)?]
        } else {
            device_map::get_all_similar_devices(device)?
        };
        crate::pipeline::loading::ensure_cuda_kernels(&available_devices)?;

        let mapper =
            DeviceMapSetting::dummy().into_mapper(usize::MAX, device, None, &available_devices)?;
        let dtype = mapper.get_min_dtype(dtype)?;

        // Last weight is the dac.
        let model_weights = paths.weights[..paths.weights.len() - 1].to_vec();
        let vb = from_mmaped_safetensors(
            model_weights,
            Some(dtype),
            device,
            vec![None],
            silent,
            None,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )?;

        let dac_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[paths.weights.last().unwrap()], dtype, device)?
        };

        let model = DiaPipeline::new(&cfg, vb, dac_vb)?;
        Ok(Arc::new(Mutex::new(SpeechPipeline::new(
            self.model_id.clone(),
            SpeechModel::Dia(Box::new(model)),
            dtype,
            match self.cfg {
                None => SpeechGenerationConfig::dia_default(),
                Some(cfg @ SpeechGenerationConfig::Dia { .. }) => cfg,
                Some(cfg) => anyhow::bail!("a Dia model was given {cfg:?}"),
            },
        ))))
    }

    fn get_id(&self) -> String {
        self.model_id.clone()
    }

    fn get_kind(&self) -> ModelKind {
        ModelKind::Normal
    }
}

impl SpeechPipeline {
    fn new(
        model_id: String,
        model: SpeechModel,
        activation_dtype: inference_tensor::DType,
        cfg: SpeechGenerationConfig,
    ) -> Self {
        Self {
            model_id,
            model,
            metadata: Arc::new(GeneralMetadata {
                speech_sample_rate: None,
                prompt_chunk_tokens: None,
                max_seq_len: 1024,
                llg_factory: None,
                no_prefix_cache: false,
                num_hidden_layers: 1, // read only to size caches
                eos_tok: vec![],
                kind: ModelKind::Normal,
                no_kv_cache: true, // NOTE(EricLBuehler): no cache for these.
                activation_dtype,
                sliding_window: None,
                cache_config: None,
                cache_engine: None,
                model_metadata: None,
                modalities: Modalities {
                    input: vec![SupportedModality::Text],
                    output: vec![SupportedModality::Audio],
                },
                loaded_only_to_write: false,
                label_decision: None,
                token_vector_width: None,
                audio_transcriber: None,
                prompt_activation_bytes_per_token: None,
                residual_activations: false,
                bf16_matmuls: false,
                output_special_tokens: false,
                window_keeps_prompt: false,
            }),
            dummy_cache: EitherCache::Full(Cache::new(0)),
            cfg,
        }
    }
}

/// Kokoro's files: `config.json`, the `.pth` release (or `model.safetensors`), and every voice pack under `voices/`.
fn kokoro_paths(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    let revision = revision.unwrap_or_else(|| "main".to_string());
    let api = crate::pipeline::hf::build_api(token_source, !silent)?.repo(Repo::with_revision(
        model_id.to_string(),
        RepoType::Model,
        revision.clone(),
    ));
    let id = std::path::Path::new(model_id);
    let files: Vec<String> = if id.is_dir() {
        let mut files = Vec::new();
        // a missing voices directory falls through to the loader's "needs a voice pack" error
        let voices = std::fs::read_dir(id.join(KOKORO_VOICES_DIR))
            .into_iter()
            .flatten();
        for entry in std::fs::read_dir(id)?.chain(voices) {
            let path = entry?.path();
            if let Ok(rel) = path.strip_prefix(id) {
                files.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        files
    } else {
        crate::pipeline::hf::list_repo_files(&api, id, true, &revision)?
    };
    let weight = files
        .iter()
        .find(|f| f.as_str() == KOKORO_SAFETENSORS)
        .or_else(|| {
            files
                .iter()
                .find(|f| !f.contains('/') && f.ends_with(".pth"))
        })
        .ok_or_else(|| anyhow::anyhow!("{model_id} has no `.pth` or `{KOKORO_SAFETENSORS}`"))?;
    let mut voices = files
        .iter()
        .filter(|f| {
            f.strip_prefix(KOKORO_VOICES_DIR)
                .and_then(|f| f.strip_prefix('/'))
                .is_some_and(|f| f.ends_with(".pt") || f.ends_with(".bin"))
        })
        .map(|f| crate::pipeline::hf::get_file(&api, id, f, &revision))
        .collect::<Result<Vec<_>>>()?;
    voices.sort();
    Ok(SpeechModelPaths {
        weights: vec![crate::pipeline::hf::get_file(&api, id, weight, &revision)?],
        config: crate::pipeline::hf::get_file(&api, id, "config.json", &revision)?,
        voices,
    })
}

/// Whether a repo's files hold Pocket TTS's default language.
pub(crate) fn has_default_language(files: &[String]) -> bool {
    use pocket_tts::{DEFAULT_LANGUAGE, LANGUAGES_DIR, TOKENIZER, WEIGHTS};
    [WEIGHTS, TOKENIZER]
        .iter()
        .all(|name| files.contains(&format!("{LANGUAGES_DIR}/{DEFAULT_LANGUAGE}/{name}")))
}

/// The repo and the language's folder in it that `<owner>/<repo>/languages/<language>` names, or a local language folder.
pub(crate) fn pocket_folder(model_id: &str) -> Option<(String, String)> {
    let path = std::path::Path::new(model_id);
    if path.exists() {
        let whole = path.join(pocket_tts::LANGUAGES_DIR);
        let folder = format!(
            "{}/{}",
            pocket_tts::LANGUAGES_DIR,
            pocket_tts::DEFAULT_LANGUAGE
        );
        return if pocket_tts::is_language_dir(path) {
            Some((model_id.to_string(), String::new()))
        } else {
            pocket_tts::is_language_dir(&whole.join(pocket_tts::DEFAULT_LANGUAGE))
                .then(|| (model_id.to_string(), folder))
        };
    }
    let (repo, language) = model_id.split_once(&format!("/{}/", pocket_tts::LANGUAGES_DIR))?;
    let named = !language.is_empty() && !language.contains('/');
    named.then(|| {
        (
            repo.to_string(),
            format!("{}/{language}", pocket_tts::LANGUAGES_DIR),
        )
    })
}

/// A Phonon repo or folder's files, `None` for Kyutai's: its own voice, and those of its languages. A folder has the others
/// in a `voices/` of its own, and a repo takes them from Gradium's.
fn phonon_paths(
    model_id: &str,
    revision: Option<&str>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<Option<SpeechModelPaths>> {
    use pocket_tts::{
        PHONON_CONFIG, PHONON_TOKENIZER, PHONON_VOICE_FILE, PHONON_VOICE_LIST, PHONON_VOICES_DIR,
        PHONON_VOICES_REPO, PhononConfig, WEIGHTS, is_phonon, phonon_voices,
    };
    let id = std::path::Path::new(model_id);
    let local = id.exists();
    let other = if local {
        !id.join(PHONON_CONFIG).is_file()
    } else {
        pocket_folder(model_id).is_some()
    };
    if other {
        return Ok(None);
    }
    let main = "main".to_string();
    let hub = crate::pipeline::hf::build_api(token_source, !silent)?;
    let repo = |name: &str, revision: &str| {
        hub.repo(Repo::with_revision(
            name.to_string(),
            RepoType::Model,
            revision.to_string(),
        ))
    };
    let revision = revision.unwrap_or(&main);
    let api = repo(model_id, revision);
    let get = |file: &str| crate::pipeline::hf::get_file(&api, id, file, revision);
    if !local {
        let files = crate::pipeline::hf::list_repo_files(&api, id, true, revision)?;
        if !files.iter().any(|file| file == PHONON_CONFIG) {
            return Ok(None);
        }
    }
    let config = get(PHONON_CONFIG)?;
    let json = std::fs::read_to_string(&config)?;
    if !is_phonon(&json) {
        return Ok(None);
    }
    get(PHONON_TOKENIZER)?;
    let mut voices = vec![get(PHONON_VOICE_FILE)?];
    if local {
        if let Ok(entries) = std::fs::read_dir(id.join(PHONON_VOICES_DIR)) {
            for entry in entries {
                let path = entry?.path();
                if path.extension().is_some_and(|ext| ext == "safetensors") {
                    voices.push(path);
                }
            }
        }
    } else {
        let languages = serde_json::from_str::<PhononConfig>(&json)?.languages;
        let api = repo(PHONON_VOICES_REPO, &main);
        let id = std::path::Path::new(PHONON_VOICES_REPO);
        let get = |file: &str| crate::pipeline::hf::get_file(&api, id, file, &main);
        let list = phonon_voices(&std::fs::read_to_string(get(PHONON_VOICE_LIST)?)?)?;
        for voice in list
            .iter()
            .filter(|voice| languages.contains(&voice.language))
        {
            voices.push(get(&voice.filename)?);
        }
    }
    voices.sort();
    Ok(Some(SpeechModelPaths {
        weights: vec![get(WEIGHTS)?],
        config,
        voices,
    }))
}

/// One language of Pocket TTS: its weights, its tokenizer and every voice. A repo's name alone is its English.
fn pocket_tts_paths(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    let (repo, folder) = pocket_folder(model_id).unwrap_or_else(|| {
        let folder = format!(
            "{}/{}",
            pocket_tts::LANGUAGES_DIR,
            pocket_tts::DEFAULT_LANGUAGE
        );
        (model_id.to_string(), folder)
    });
    let within = |file: &str| match folder.as_str() {
        "" => file.to_string(),
        folder => format!("{folder}/{file}"),
    };
    let revision = revision.unwrap_or_else(|| "main".to_string());
    let api = crate::pipeline::hf::build_api(token_source, !silent)?.repo(Repo::with_revision(
        repo.clone(),
        RepoType::Model,
        revision.clone(),
    ));
    let id = std::path::Path::new(&repo);
    let get = |file: &str| crate::pipeline::hf::get_file(&api, id, file, &revision);
    let voices_dir = within(pocket_tts::VOICES_DIR);
    let names: Vec<String> = if id.is_dir() {
        std::fs::read_dir(id.join(&voices_dir))?
            .map(|entry| {
                let name = entry?.file_name();
                Ok(format!("{voices_dir}/{}", name.to_string_lossy()))
            })
            .collect::<std::io::Result<_>>()?
    } else {
        crate::pipeline::hf::list_repo_files(&api, id, true, &revision)?
    };
    let mut voices = names
        .iter()
        .filter(|name| {
            name.strip_prefix(&voices_dir)
                .and_then(|name| name.strip_prefix('/'))
                .is_some_and(|name| name.ends_with(".safetensors"))
        })
        .map(|name| get(name))
        .collect::<Result<Vec<_>>>()?;
    voices.sort();
    let weights = get(&within(pocket_tts::WEIGHTS))?;
    Ok(SpeechModelPaths {
        config: get(&within(pocket_tts::TOKENIZER))?,
        weights: vec![weights],
        voices,
    })
}

/// The T3 of a repo with Chatterbox's `files`, the English one where it has several.
fn t3_of(files: &[String]) -> Option<String> {
    let has = |file: &str| files.iter().any(|name| name == file);
    let whole = |name: &&String| Edition::of(name).is_some_and(|edition| has(edition.s3gen()));
    files
        .iter()
        .filter(whole)
        .min_by_key(|name| (name.as_str() != chatterbox::ENGLISH_T3, name.as_str()))
        .filter(|_| has(chatterbox::VOICE_ENCODER))
        .cloned()
}

/// Whether a repo's files are Chatterbox's.
pub(crate) fn is_chatterbox(files: &[String]) -> bool {
    t3_of(files).is_some()
}

/// The repo or directory and the T3 in it that `<owner>/<repo>/<T3's file>` or a local path names.
pub(crate) fn chatterbox_t3(model_id: &str) -> Option<(String, String)> {
    let path = std::path::Path::new(model_id);
    if path.is_dir() {
        let files = std::fs::read_dir(path)
            .ok()?
            .map(|entry| Some(entry.ok()?.file_name().to_string_lossy().into_owned()))
            .collect::<Option<Vec<_>>>()?;
        return t3_of(&files).map(|t3| (model_id.to_string(), t3));
    }
    let (repo, t3) = model_id.rsplit_once('/')?;
    Edition::of(t3).map(|_| (repo.to_string(), t3.to_string()))
}

/// The error for a GGUF of a Chatterbox in a layout not read here.
pub(super) fn chatterbox_gguf_refusal(name: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "`{name}` holds a Chatterbox as GGUF in a layout that is not supported. Chatterbox loads from its original \
        safetensors repositories, `ResembleAI/chatterbox`, `ResembleAI/chatterbox-turbo`, `ResembleAI/chatterbox-nano` \
        or `ResembleAI/chatterbox-flash`, from audio.cpp's GGUFs of the first two, such as \
        `audio-cpp/audio.cpp-gguf/Chatterbox-GGUF/chatterbox-q8_0.gguf`, and from a folder with both files of \
        `ggml-org/chatterbox-GGUF` or `ggml-org/chatterbox-turbo-GGUF`"
    )
}

/// Whether a repository without a config has only GGUF files of a Chatterbox.
pub(super) fn is_chatterbox_gguf(model_id: &str, files: &[String]) -> bool {
    let mut ggufs = files.iter().filter(|file| {
        std::path::Path::new(file)
            .extension()
            .is_some_and(|e| e == GGUF_EXTENSION)
    });
    let names = |text: &str| text.to_ascii_lowercase().contains(CHATTERBOX);
    ggufs.any(|file| names(model_id) || names(file))
}

/// Chatterbox's halves, voices and tokenizer beside the T3 that `model_id` names, and the watermark's weights.
fn chatterbox_paths(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    let named = chatterbox_t3(model_id);
    let repo = named
        .as_ref()
        .map_or_else(|| model_id.to_string(), |(repo, _)| repo.clone());
    let revision = revision.unwrap_or_else(|| "main".to_string());
    let api = crate::pipeline::hf::build_api(token_source, !silent)?.repo(Repo::with_revision(
        repo.clone(),
        RepoType::Model,
        revision.clone(),
    ));
    let id = std::path::Path::new(&repo);
    let get = |file: &str| crate::pipeline::hf::get_file(&api, id, file, &revision);
    let (t3, edition) = match named {
        Some((_, t3)) => Some(t3),
        None => t3_of(&crate::pipeline::hf::list_repo_files(
            &api, id, true, &revision,
        )?),
    }
    .and_then(|t3| Edition::of(&t3).map(|edition| (t3, edition)))
    .ok_or_else(|| anyhow::anyhow!("`{model_id}` has no T3 of a Chatterbox"))?;
    let config = get(edition.s3gen())?;
    get(chatterbox::VOICE_ENCODER)?;
    for file in edition.tokenizer() {
        get(file)?;
    }
    // a checkpoint without it only speaks in the voice of a clip
    if let Err(err) = get(chatterbox::BUILT_IN_VOICE) {
        tracing::info!("This Chatterbox has no voice of its own: {err}");
    }
    // nor does it read Chinese without this
    if edition == Edition::Multilingual
        && let Err(err) = get(chatterbox::CANGJIE_TABLE)
    {
        tracing::info!("This Chatterbox does not read Chinese: {err}");
    }
    let t3 = get(&t3)?;
    let watermark = perth_weights(config.parent())?;
    Ok(SpeechModelPaths {
        weights: vec![t3, watermark],
        config,
        voices: Vec::new(),
    })
}

/// Whether a checkpoint adds OuteTTS's tokens to its language model's; its config is that of any Qwen2.
fn has_outetts_tokens(api: &ApiRepo, id: &std::path::Path, revision: &str) -> bool {
    crate::pipeline::hf::get_file(api, id, outetts::ADDED_TOKENS, revision)
        .ok()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .is_some_and(|tokens| outetts::is_outetts(&tokens))
}

/// The codec beside a local OuteTTS: the authors' file, or a GGUF of it.
fn codec_beside(dir: &std::path::Path) -> Option<PathBuf> {
    let name = std::path::Path::new(outetts::CODEC_FILE).file_name()?;
    let published = dir.join(name);
    if published.exists() {
        return Some(published);
    }
    let files = std::fs::read_dir(dir).ok()?.flatten();
    files
        .map(|entry| entry.path())
        .filter(|path| is_wavtokenizer_gguf(path))
        .min()
}

/// OuteTTS's files, then its codec's decoder: beside a local checkpoint, or from the authors' repo.
fn outetts_paths(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    let files = outetts::FILES;
    let mut paths = beside_config(model_id, revision, token_source, silent, &files)?;
    let beside = paths.config.parent().and_then(codec_beside);
    paths.weights.push(match beside {
        Some(path) => path,
        None => {
            let revision = "main".to_string();
            let repo = outetts::CODEC_REPO.to_string();
            let repo = Repo::with_revision(repo, RepoType::Model, revision.clone());
            let api = crate::pipeline::hf::build_api(token_source, !silent)?.repo(repo);
            let id = std::path::Path::new(outetts::CODEC_REPO);
            crate::pipeline::hf::get_file(&api, id, outetts::CODEC_FILE, &revision)?
        }
    });
    Ok(paths)
}

/// Fish Audio S2's files, the shards its index names first.
fn fish_s2_paths(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    #[derive(inference_json::FromJson)]
    struct Index {
        weight_map: HashMap<String, String>,
    }
    let get =
        |files: &[&str]| beside_config(model_id, revision.clone(), token_source, silent, files);
    let index = std::fs::read_to_string(&get(&[fish_s2::INDEX])?.weights[0])?;
    let index: Index = serde_json::from_str(&index)?;
    let shards = index.weight_map.values().map(String::as_str);
    let shards = shards.collect::<std::collections::BTreeSet<_>>();
    let mut files = shards.into_iter().collect::<Vec<_>>();
    files.extend([fish_s2::CODEC, fish_s2::TOKENIZER]);
    get(&files)
}

/// ZONOS3's files and voices, then its codec's weights: beside a local checkpoint, or from the publisher's repo.
fn zonos3_paths(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    let revision = revision.unwrap_or_else(|| "main".to_string());
    let (at, files) = (Some(revision.clone()), zonos3::FILES);
    let mut paths = beside_config(model_id, at, token_source, silent, &files)?;
    let repo = Repo::with_revision(model_id.to_string(), RepoType::Model, revision.clone());
    let api = crate::pipeline::hf::build_api(token_source, !silent)?.repo(repo);
    let id = std::path::Path::new(model_id);
    let is_voice = |file: &str| file.ends_with(".safetensors");
    let voices = if id.is_dir() {
        // a checkpoint without voices speaks in a clip's, or in one it makes up
        let files = std::fs::read_dir(id.join(zonos3::VOICES_DIR));
        let paths = files.into_iter().flatten().flatten();
        paths
            .map(|entry| entry.path())
            .filter(|path| path.to_str().is_some_and(is_voice))
            .collect()
    } else {
        let dir = format!("{}/", zonos3::VOICES_DIR);
        crate::pipeline::hf::list_repo_files(&api, id, true, &revision)?
            .iter()
            .filter(|file| file.starts_with(&dir) && is_voice(file))
            .map(|file| crate::pipeline::hf::get_file(&api, id, file, &revision))
            .collect::<Result<Vec<_>>>()?
    };
    paths.voices = voices;
    let codec = id.join(zonos3::CODEC_DIR);
    let codec = if codec.is_dir() {
        codec.to_string_lossy().into_owned()
    } else {
        zonos3::CODEC_REPO.to_string()
    };
    let codec = beside_config(&codec, None, token_source, silent, &[zonos3::WEIGHTS])?;
    paths.weights.extend(codec.weights);
    Ok(paths)
}

/// YuE2's files, then its audio decoder's: `vae`'s, or beside a local checkpoint, or from the publisher's repo.
fn yue2_paths(
    model_id: &str,
    vae: Option<&str>,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    let mut paths = beside_config(model_id, revision, token_source, silent, &yue2::FILES)?;
    let beside = std::path::Path::new(model_id).join(yue2::VAE_DIR);
    let vae = match vae {
        Some(vae) => vae.to_string(),
        None if beside.is_dir() => beside.to_string_lossy().into_owned(),
        None => yue2::VAE_REPO.to_string(),
    };
    let vae = beside_config(&vae, None, token_source, silent, &[yue2::WEIGHTS])?;
    paths.weights.extend(vae.weights);
    Ok(paths)
}

/// MiniMax-Music3's config, with the rest of it where the config is: the publisher's folders, or audio.cpp's package, whose
/// parts are the weights.
fn minimax_music3_paths(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    let revision = revision.unwrap_or_else(|| "main".to_string());
    let repo = Repo::with_revision(model_id.to_string(), RepoType::Model, revision.clone());
    let api = crate::pipeline::hf::build_api(token_source, !silent)?.repo(repo);
    let id = std::path::Path::new(model_id);
    let get = |file: &str| crate::pipeline::hf::get_file(&api, id, file, &revision);
    let files = crate::pipeline::hf::list_repo_files(&api, id, true, &revision)?;
    let package = audiocpp::package_parts(model_id, &files, &minimax_music3::PARTS)?;
    let weights = match &package {
        Some(parts) => {
            for part in minimax_music3::PARTS {
                get(&audiocpp::part_config(part))?;
            }
            parts.iter().map(|part| get(part)).collect::<Result<_>>()?
        }
        None => {
            if !id.is_dir() {
                let of_a_part = |file: &&String| {
                    let part = file.split_once('/').map(|(part, _)| part);
                    part.is_some_and(|part| minimax_music3::PARTS.contains(&part))
                };
                for file in files.iter().filter(of_a_part) {
                    get(file)?;
                }
            }
            Vec::new()
        }
    };
    get(minimax_music3::TOKENIZER)?;
    Ok(SpeechModelPaths {
        weights,
        config: get(minimax_music3::CONFIG)?,
        voices: Vec::new(),
    })
}

/// Perth's weights beside a checkpoint, or its authors' own, downloaded once.
fn perth_weights(beside: Option<&std::path::Path>) -> Result<PathBuf> {
    if let Some(path) = beside
        .map(|dir| dir.join(PERTH_FILE))
        .filter(|path| path.exists())
    {
        return Ok(path);
    }
    let path = dirs::cache_dir()
        .ok_or_else(|| anyhow::anyhow!("no cache directory for `{PERTH_FILE}`"))?
        .join("inference-rs")
        .join("perth")
        .join(PERTH_FILE);
    if !path.exists() {
        anyhow::ensure!(
            !crate::pipeline::hf::is_hf_hub_offline(),
            "Chatterbox watermarks what it says, and downloads are off; put `{PERTH_FILE}` beside the checkpoint"
        );
        tracing::info!("Downloading Perth's watermark network from {PERTH_URL}{PERTH_FILE}");
        let expected = Expected {
            sha256: PERTH_SHA256,
            size: PERTH_SIZE,
        };
        download(&format!("{PERTH_URL}{PERTH_FILE}"), &expected, &path).map_err(|err| {
            anyhow::anyhow!(
                "Chatterbox watermarks what it says, and its watermark's weights did not download ({err:#}); put \
                 `{PERTH_FILE}` beside the checkpoint"
            )
        })?;
    }
    Ok(path)
}

/// Qwen3-TTS's files, all beside `config.json`: the talker, its tokenizer, and the codec under `speech_tokenizer/`.
fn qwen3_tts_paths(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    beside_config(model_id, revision, token_source, silent, &qwen3_tts::FILES)
}

#[cfg(feature = "models-ssm")]
fn lfm2_audio_paths(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<SpeechModelPaths> {
    let repo =
        super::paths::RepoFiles::open_strict(model_id, token_source, revision.clone(), silent)?;
    anyhow::ensure!(
        repo.fetch_audio_detokenizer()?,
        lfm2_speech::needs_detokenizer(&model_id)
    );
    let files = lfm2_speech::FILES;
    beside_config(model_id, revision, token_source, silent, &files)
}

/// A checkpoint's `config.json` and the `files` that load from its directory.
fn beside_config(
    model_id: &str,
    revision: Option<String>,
    token_source: &TokenSource,
    silent: bool,
    files: &[&str],
) -> Result<SpeechModelPaths> {
    let revision = revision.unwrap_or_else(|| "main".to_string());
    let api = crate::pipeline::hf::build_api(token_source, !silent)?.repo(Repo::with_revision(
        model_id.to_string(),
        RepoType::Model,
        revision.clone(),
    ));
    let id = std::path::Path::new(model_id);
    let get = |file: &str| crate::pipeline::hf::get_file(&api, id, file, &revision);
    let config = get("config.json")?;
    let mut weights = Vec::new();
    for file in files {
        weights.push(get(file)?);
    }
    Ok(SpeechModelPaths {
        weights,
        config,
        voices: Vec::new(),
    })
}

impl PreProcessingMixin for SpeechPipeline {
    fn get_processor(&self) -> Arc<dyn Processor> {
        Arc::new(SpeechProcessor)
    }
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        None
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for SpeechPipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> Result<()> {
        anyhow::bail!("Speech models do not support ISQ for now.")
    }
}

impl CacheManagerMixin for SpeechPipeline {
    fn clone_in_cache(&self, _seqs: &mut [&mut Sequence]) -> inference_tensor::Result<()> {
        Ok(())
    }
    fn clone_out_cache(&self, _seqs: &mut [&mut Sequence]) {}
    fn set_none_cache(
        &self,
        _seqs: &mut [&mut Sequence],
        _modify_draft_cache: bool,
        _load_preallocated_cache: bool,
    ) -> inference_tensor::Result<()> {
        Ok(())
    }
    fn cache(&self) -> &EitherCache {
        &self.dummy_cache
    }
}

impl MetadataMixin for SpeechPipeline {
    fn device(&self) -> Device {
        match &self.model {
            SpeechModel::Dia(model) => model.device().clone(),
            SpeechModel::Kokoro(model) => model.device().clone(),
            SpeechModel::Qwen3Tts(model) => model.device().clone(),
            SpeechModel::PocketTts(model) => model.device().clone(),
            SpeechModel::OmniVoice(model) => model.device().clone(),
            SpeechModel::Chatterbox(model) => model.device().clone(),
            SpeechModel::OuteTts(model) => model.device().clone(),
            SpeechModel::VoxCpm2(model) => model.device().clone(),
            SpeechModel::Zonos3(model) => model.device().clone(),
            SpeechModel::FishS2(model) => model.device().clone(),
            SpeechModel::Drama3(model) => model.device().clone(),
            SpeechModel::Yue2(model) => model.device().clone(),
            SpeechModel::MiniMaxMusic3(model) => model.device().clone(),
            #[cfg(feature = "models-ssm")]
            SpeechModel::Lfm2Audio(model) => model.device().clone(),
        }
    }
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }
    fn name(&self) -> String {
        self.model_id.clone()
    }
    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        None
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        None
    }
}

impl Pipeline for SpeechPipeline {
    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> inference_tensor::Result<ForwardInputsResult> {
        assert!(!return_raw_logits);

        let ModelInputs {
            prompts,
            options,
            songs,
        } = *inputs.downcast().expect("Downcast failed.");
        if self.category() == ModelCategory::Music {
            let songs = prompts.iter().zip(&songs);
            let results = songs.map(|(style, (options, abandonment, progress))| {
                let stopped = || abandonment.is_abandoned();
                let tell = |how_far| {
                    if let Some(progress) = progress {
                        (progress.0)(how_far);
                    }
                };
                let watch = Watch::new(&stopped, &tell);
                let song = match (&self.model, &self.cfg) {
                    (SpeechModel::Yue2(model), SpeechGenerationConfig::Yue2 { sampling }) => {
                        model.generate(style, options, sampling, &watch)
                    }
                    (
                        SpeechModel::MiniMaxMusic3(model),
                        SpeechGenerationConfig::MiniMaxMusic3 { sampling },
                    ) => model.generate(style, options, sampling, &watch),
                    _ => inference_tensor::bail!("a music model was given another's config"),
                };
                match song {
                    Ok(song) => Ok(Ok(song)),
                    // the engine's own failure, where any other is the request's
                    Err(err) => match err.downcast::<inference_tensor::Error>() {
                        Ok(err) => Err(err),
                        Err(err) => Ok(Err(err.to_string())),
                    },
                }
            });
            return Ok(ForwardInputsResult::Music {
                results: results.collect::<inference_tensor::Result<_>>()?,
            });
        }
        let mut outputs = Vec::new();
        for (prompt, options) in prompts.iter().zip(&options) {
            outputs.push(match (&self.model, self.cfg) {
                (SpeechModel::Dia(model), cfg) => model.generate(prompt, &cfg)?,
                (SpeechModel::Kokoro(model), SpeechGenerationConfig::Kokoro { speed }) => model
                    .generate(
                        prompt,
                        options,
                        speed,
                        options.seed.unwrap_or_else(rand::random),
                    )?,
                (SpeechModel::Kokoro(_), _) => {
                    inference_tensor::bail!("Kokoro was given another model's speech config")
                }
                (SpeechModel::Qwen3Tts(model), SpeechGenerationConfig::Qwen3Tts { sampling }) => {
                    model
                        .generate(
                            prompt,
                            options,
                            &sampling,
                            options.seed.unwrap_or_else(rand::random),
                        )
                        .map_err(inference_tensor::Error::msg)?
                }
                (SpeechModel::Qwen3Tts(_), _) => {
                    inference_tensor::bail!("Qwen3-TTS was given another model's speech config")
                }
                (SpeechModel::PocketTts(model), SpeechGenerationConfig::PocketTts { sampling }) => {
                    model
                        .generate(
                            prompt,
                            options,
                            &sampling,
                            options.seed.unwrap_or_else(rand::random),
                        )
                        .map_err(inference_tensor::Error::msg)?
                }
                (SpeechModel::PocketTts(_), _) => {
                    inference_tensor::bail!("Pocket TTS was given another model's speech config")
                }
                (SpeechModel::OmniVoice(model), SpeechGenerationConfig::OmniVoice { sampling }) => {
                    model
                        .generate(
                            prompt,
                            options,
                            &sampling,
                            options.seed.unwrap_or_else(rand::random),
                        )
                        .map_err(inference_tensor::Error::msg)?
                }
                (SpeechModel::OmniVoice(_), _) => {
                    inference_tensor::bail!("OmniVoice was given another model's speech config")
                }
                (
                    SpeechModel::Chatterbox(model),
                    SpeechGenerationConfig::Chatterbox { sampling },
                ) => model
                    .generate(
                        prompt,
                        options,
                        &sampling,
                        options.seed.unwrap_or_else(rand::random),
                    )
                    .map_err(inference_tensor::Error::msg)?,
                (SpeechModel::Chatterbox(_), _) => {
                    inference_tensor::bail!("Chatterbox was given another model's speech config")
                }
                (SpeechModel::OuteTts(model), SpeechGenerationConfig::OuteTts { sampling }) => {
                    model
                        .generate(
                            prompt,
                            options,
                            &sampling,
                            options.seed.unwrap_or_else(rand::random),
                        )
                        .map_err(inference_tensor::Error::msg)?
                }
                (SpeechModel::OuteTts(_), _) => {
                    inference_tensor::bail!("OuteTTS was given another model's speech config")
                }
                (SpeechModel::VoxCpm2(model), SpeechGenerationConfig::VoxCpm2 { sampling }) => {
                    model
                        .generate(
                            prompt,
                            options,
                            &sampling,
                            options.seed.unwrap_or_else(rand::random),
                        )
                        .map_err(inference_tensor::Error::msg)?
                }
                (SpeechModel::VoxCpm2(_), _) => {
                    inference_tensor::bail!("VoxCPM2 was given another model's speech config")
                }
                (SpeechModel::Zonos3(model), SpeechGenerationConfig::Zonos3 { sampling }) => model
                    .generate(
                        prompt,
                        options,
                        &sampling,
                        options.seed.unwrap_or_else(rand::random),
                    )
                    .map_err(inference_tensor::Error::msg)?,
                (SpeechModel::Zonos3(_), _) => {
                    inference_tensor::bail!("ZONOS3 was given another model's speech config")
                }
                (SpeechModel::FishS2(model), SpeechGenerationConfig::FishS2 { sampling }) => model
                    .generate(
                        prompt,
                        options,
                        &sampling,
                        options.seed.unwrap_or_else(rand::random),
                    )
                    .map_err(inference_tensor::Error::msg)?,
                (SpeechModel::FishS2(_), _) => {
                    inference_tensor::bail!("Fish Audio S2 was given another model's speech config")
                }
                (SpeechModel::Drama3(model), SpeechGenerationConfig::Drama3 { sampling }) => model
                    .generate(
                        prompt,
                        options,
                        &sampling,
                        options.seed.unwrap_or_else(rand::random),
                    )
                    .map_err(inference_tensor::Error::msg)?,
                (SpeechModel::Drama3(_), _) => {
                    inference_tensor::bail!("Drama 3 was given another model's speech config")
                }
                (SpeechModel::Yue2(_) | SpeechModel::MiniMaxMusic3(_), _) => {
                    unreachable!("songs are written above")
                }
                #[cfg(feature = "models-ssm")]
                (
                    SpeechModel::Lfm2Audio(model),
                    SpeechGenerationConfig::Lfm2Audio {
                        temperature,
                        top_k,
                        max_frames,
                    },
                ) => {
                    let own = model.sampling();
                    let sampling = inference_models_speech::Lfm2AudioSampling {
                        temperature: temperature.unwrap_or(own.temperature),
                        top_k: top_k.unwrap_or(own.top_k),
                        max_frames: max_frames.unwrap_or(own.max_frames),
                        ..own
                    };
                    model
                        .generate(
                            prompt,
                            options,
                            &sampling,
                            options.seed.unwrap_or_else(rand::random),
                        )
                        .map_err(inference_tensor::Error::msg)?
                }
                #[cfg(feature = "models-ssm")]
                (SpeechModel::Lfm2Audio(_), _) => {
                    inference_tensor::bail!("LFM2-Audio was given another model's speech config")
                }
            });
        }

        Ok(ForwardInputsResult::Speech { outputs })
    }

    fn sample_causal_gen<'a>(
        &'a self,
        _seqs: &'a mut [&mut Sequence],
        _logits: Vec<Tensor>,
        _prefix_cacher: &'a mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _srng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> BoxFuture<'a, Result<(), inference_tensor::Error>> {
        Box::pin(std::future::ready(Err(inference_tensor::Error::Msg(
            "`sample_causal_gen` is incompatible with `SpeechPipeline`".to_string(),
        )
        .bt())))
    }

    fn category(&self) -> ModelCategory {
        match &self.model {
            SpeechModel::Yue2(_) | SpeechModel::MiniMaxMusic3(_) => ModelCategory::Music,
            _ => ModelCategory::Speech,
        }
    }

    fn validate_music_options(&self, options: &MusicOptions) -> std::result::Result<(), String> {
        match self.cfg {
            SpeechGenerationConfig::Yue2 { sampling } => {
                Yue2::draws(options, &sampling).map(|_| ())
            }
            SpeechGenerationConfig::MiniMaxMusic3 { sampling } => {
                MiniMaxMusic3::draws(options, &sampling).map(|_| ())
            }
            _ => Ok(()),
        }
        .map_err(|err| err.to_string())
    }

    fn speech_capabilities(&self) -> Option<SpeechCapabilities> {
        Some(match &self.model {
            SpeechModel::Dia(_) => DiaPipeline::capabilities(),
            SpeechModel::Kokoro(model) => model.capabilities(),
            SpeechModel::Qwen3Tts(model) => model.capabilities(),
            SpeechModel::PocketTts(model) => model.capabilities(),
            SpeechModel::OmniVoice(_) => OmniVoice::capabilities(),
            SpeechModel::Chatterbox(model) => model.capabilities(),
            SpeechModel::OuteTts(model) => model.capabilities(),
            SpeechModel::VoxCpm2(_) => VoxCpm2::capabilities(),
            SpeechModel::Zonos3(model) => model.capabilities(),
            SpeechModel::FishS2(model) => model.capabilities(),
            SpeechModel::Drama3(model) => model.capabilities(),
            SpeechModel::Yue2(_) | SpeechModel::MiniMaxMusic3(_) => return None,
            #[cfg(feature = "models-ssm")]
            SpeechModel::Lfm2Audio(model) => model.capabilities(),
        })
    }

    fn music_capabilities(&self) -> Option<MusicCapabilities> {
        match self.cfg {
            SpeechGenerationConfig::Yue2 { sampling } => Some(Yue2::capabilities(&sampling)),
            SpeechGenerationConfig::MiniMaxMusic3 { sampling } => {
                Some(MiniMaxMusic3::capabilities(&sampling))
            }
            _ => None,
        }
    }

    fn validate_speech_options(&self, options: &SpeechOptions) -> std::result::Result<(), String> {
        match &self.model {
            // OpenAI clients always send a voice, so only a field no client sends by default is refused
            SpeechModel::Dia(_) if options.phonemes.is_some() => {
                Err("Dia speaks `input` text; it does not take `phonemes`".to_string())
            }
            SpeechModel::Dia(_) => Ok(()),
            SpeechModel::Kokoro(model) => model.validate(options).map_err(|err| err.to_string()),
            SpeechModel::Qwen3Tts(model) => model.validate(options).map_err(|err| err.to_string()),
            SpeechModel::PocketTts(model) => model.validate(options).map_err(|err| err.to_string()),
            SpeechModel::OmniVoice(_) => {
                OmniVoice::validate(options).map_err(|err| err.to_string())
            }
            SpeechModel::Chatterbox(model) => {
                model.validate(options).map_err(|err| err.to_string())
            }
            SpeechModel::OuteTts(model) => model.validate(options).map_err(|err| err.to_string()),
            SpeechModel::VoxCpm2(_) => VoxCpm2::validate(options).map_err(|err| err.to_string()),
            SpeechModel::Zonos3(model) => model.validate(options).map_err(|err| err.to_string()),
            SpeechModel::FishS2(model) => model.validate(options).map_err(|err| err.to_string()),
            SpeechModel::Drama3(model) => model.validate(options).map_err(|err| err.to_string()),
            // refused by its category
            SpeechModel::Yue2(_) | SpeechModel::MiniMaxMusic3(_) => Ok(()),
            #[cfg(feature = "models-ssm")]
            SpeechModel::Lfm2Audio(model) => model.validate(options).map_err(|err| err.to_string()),
        }
    }

    fn speech_preparation(&self, options: &SpeechOptions) -> Option<super::SpeechPreparation> {
        let SpeechModel::Kokoro(model) = &self.model else {
            return None;
        };
        let lang = model.text_language(options)?;
        Some(Box::new(move || {
            KokoroTts::prepare_language(lang).map_err(|err| err.to_string())
        }))
    }
}

impl AnyMoePipelineMixin for SpeechPipeline {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chatterbox_is_told_by_its_files() {
        let t3 = |files: &[&str]| {
            let files = files.iter().map(ToString::to_string).collect::<Vec<_>>();
            t3_of(&files)
        };
        let (first, meanflow) = ("s3gen.safetensors", "s3gen_meanflow.safetensors");
        let english = [
            "ve.safetensors",
            first,
            "t3_mtl23ls_v2.safetensors",
            "t3_cfg.safetensors",
        ];
        assert_eq!(t3(&english).as_deref(), Some("t3_cfg.safetensors"));
        assert_eq!(
            t3(&english[..3]).as_deref(),
            Some("t3_mtl23ls_v2.safetensors")
        );
        for name in ["t3_turbo_v1.safetensors", "t3_nano_v1.safetensors"] {
            let files = [name, first, meanflow, "ve.safetensors"];
            assert_eq!(t3(&files).as_deref(), Some(name));
            // neither speaks through the first S3Gen, nor without a voice encoder
            assert_eq!(t3(&files[..2]), None);
            assert_eq!(t3(&files[..3]), None);
        }
        assert_eq!(
            t3(&["t3_later_v1.safetensors", first, "ve.safetensors"]),
            None
        );

        let named = chatterbox_t3("someone/chatterbox/t3_nano_v1.safetensors");
        let named = named.expect("a T3's own name");
        assert_eq!(named.0, "someone/chatterbox");
        assert_eq!(chatterbox_t3("someone/chatterbox/s3gen.safetensors"), None);
    }
}
