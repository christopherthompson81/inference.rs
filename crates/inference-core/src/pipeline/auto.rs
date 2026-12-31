use super::hf::{
    RemoteAccessIssue, build_api_with_cache, hf_access_error, remote_issue_from_api_error,
};
use super::paths::NATIVE_CONFIG;
use super::{
    AutoMultimodalLoader, DiffusionLoaderBuilder, DiffusionLoaderType, EmbeddingLoaderBuilder,
    EmbeddingLoaderType, EmbeddingSpecificConfig, Loader, ModelKind, ModelPaths,
    MultimodalLoaderBuilder, MultimodalLoaderType, MultimodalSpecificConfig, NormalLoaderBuilder,
    NormalLoaderType, NormalSpecificConfig, SpeechLoader, TokenSource,
};
use crate::pipeline::LoadOptions;
use crate::utils::progress::ProgressScopeGuard;
use crate::{AutoDeviceMapParams, DeviceMapSetting, LoraAdapterSpec, LoraRuntimeConfig, Pipeline};
use anyhow::Result;
use hf_hub::{
    Cache, Repo, RepoType,
    api::sync::{ApiError, ApiRepo},
};
use inference_models_speech::outetts;
use inference_nn::loaders::{encode_non_finite_floats, is_nemochonk_params, refuse_original_janus};
use std::io;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use tracing::{debug, info, warn};

const SORTFORMER_NAME: &str = "sortformer";
const GGUF_EXTENSION: &str = "gguf";
const GPT_OSS: &str = "gpt_oss";
// a SpeechBrain repo's `config.json` names the inference class that reads it
const SPEECHBRAIN_INTERFACE: &str = "speechbrain_interface";
const SPEECHBRAIN_ENCODER_CLASSIFIER: &str = "EncoderClassifier";
// what a Hub recogniser's `.nemo` or repo is named for: Parakeet, the `stt_*` and other Conformers, Nemotron ASR
const ASR_NAMES: [&str; 5] = ["parakeet", "stt_", "conformer", "asr", "speech"];

/// Automatically selects the appropriate loader based on repository/config metadata.
pub struct AutoLoader {
    model_id: String,
    normal_builder: Mutex<Option<NormalLoaderBuilder>>,
    multimodal_builder: Mutex<Option<MultimodalLoaderBuilder>>,
    embedding_builder: Mutex<Option<EmbeddingLoaderBuilder>>,
    loader: Mutex<Option<Box<dyn Loader>>>,
    hf_cache_path: Option<PathBuf>,
    hf_config_overrides: Option<super::HfConfigOverrides>,
    max_model_len: Option<usize>,
    dynamic_lora_enabled: bool,
    // the load writes EXL3, which takes a multimodal checkpoint's text model alone
    writes_exl3: bool,
}

pub struct AutoLoaderBuilder {
    normal_cfg: NormalSpecificConfig,
    multimodal_cfg: MultimodalSpecificConfig,
    embedding_cfg: EmbeddingSpecificConfig,
    chat_template: Option<String>,
    tokenizer_json: Option<String>,
    model_id: String,
    jinja_explicit: Option<String>,
    no_kv_cache: bool,
    lora_adapters: Option<Vec<LoraAdapterSpec>>,
    lora_runtime_config: Option<LoraRuntimeConfig>,
    hf_cache_path: Option<PathBuf>,
    mtp: bool,
    mtp_checkpoint: Option<PathBuf>,
    encoder_cache_memory_bytes: Option<usize>,
}

impl AutoLoaderBuilder {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        normal_cfg: NormalSpecificConfig,
        multimodal_cfg: MultimodalSpecificConfig,
        embedding_cfg: EmbeddingSpecificConfig,
        chat_template: Option<String>,
        tokenizer_json: Option<String>,
        model_id: String,
        no_kv_cache: bool,
        jinja_explicit: Option<String>,
    ) -> Self {
        Self {
            normal_cfg,
            multimodal_cfg,
            embedding_cfg,
            chat_template,
            tokenizer_json,
            model_id,
            jinja_explicit,
            no_kv_cache,
            lora_adapters: None,
            lora_runtime_config: None,
            hf_cache_path: None,
            mtp: false,
            mtp_checkpoint: None,
            encoder_cache_memory_bytes: None,
        }
    }

    /// Load the MTP head built into the checkpoint so it can drive speculative decoding.
    pub fn with_mtp(mut self, mtp: bool) -> Self {
        self.mtp = mtp;
        self
    }

    /// A checkpoint directory the built-in MTP head's weights load from in place of the model's own.
    pub fn with_mtp_checkpoint(mut self, checkpoint: Option<PathBuf>) -> Self {
        self.mtp_checkpoint = checkpoint;
        self
    }

    pub fn with_encoder_cache_memory_bytes(mut self, max_bytes: Option<usize>) -> Self {
        if let Some(max_bytes) = max_bytes {
            assert!(max_bytes > 0, "encoder cache memory must be nonzero");
        }
        self.encoder_cache_memory_bytes = max_bytes;
        self
    }

    pub fn with_lora(
        mut self,
        adapters: Vec<LoraAdapterSpec>,
        runtime_config: LoraRuntimeConfig,
    ) -> Self {
        self.lora_adapters = Some(adapters);
        self.lora_runtime_config = Some(runtime_config);
        self
    }

    pub fn hf_cache_path(mut self, path: PathBuf) -> Self {
        self.hf_cache_path = Some(path);
        self
    }

    pub fn build(self) -> Box<dyn Loader> {
        let Self {
            normal_cfg,
            multimodal_cfg,
            embedding_cfg,
            chat_template,
            tokenizer_json,
            model_id,
            jinja_explicit,
            no_kv_cache,
            lora_adapters,
            lora_runtime_config,
            hf_cache_path,
            mtp,
            mtp_checkpoint,
            encoder_cache_memory_bytes,
        } = self;

        let hf_config_overrides = normal_cfg
            .hf_config_overrides
            .clone()
            .or(multimodal_cfg.hf_config_overrides.clone());
        let max_model_len = normal_cfg.max_model_len.or(multimodal_cfg.max_model_len);
        let writes_exl3 = normal_cfg.exl3_out.is_some();
        let mut normal_builder = NormalLoaderBuilder::new(
            normal_cfg,
            chat_template.clone(),
            tokenizer_json.clone(),
            Some(model_id.clone()),
            no_kv_cache,
            jinja_explicit.clone(),
        );
        if let (Some(adapters), Some(runtime_config)) = (lora_adapters.clone(), lora_runtime_config)
        {
            normal_builder = normal_builder.with_lora(adapters, runtime_config);
        }
        if let Some(ref path) = hf_cache_path {
            normal_builder = normal_builder.hf_cache_path(path.clone());
        }
        normal_builder = normal_builder
            .with_mtp(mtp)
            .with_mtp_checkpoint(mtp_checkpoint.clone());

        let mut multimodal_builder = MultimodalLoaderBuilder::new(
            multimodal_cfg,
            chat_template,
            tokenizer_json.clone(),
            Some(model_id.clone()),
            jinja_explicit,
        );
        if let (Some(adapters), Some(runtime_config)) = (lora_adapters.clone(), lora_runtime_config)
        {
            multimodal_builder = multimodal_builder.with_lora(adapters, runtime_config);
        }
        if let Some(ref path) = hf_cache_path {
            multimodal_builder = multimodal_builder.hf_cache_path(path.clone());
        }
        multimodal_builder = multimodal_builder
            .with_mtp(mtp)
            .with_mtp_checkpoint(mtp_checkpoint)
            .with_encoder_cache_memory_bytes(encoder_cache_memory_bytes);

        let mut embedding_builder =
            EmbeddingLoaderBuilder::new(embedding_cfg, tokenizer_json, Some(model_id.clone()));
        if let Some(ref path) = hf_cache_path {
            embedding_builder = embedding_builder.hf_cache_path(path.clone());
        }

        Box::new(AutoLoader {
            writes_exl3,
            model_id,
            normal_builder: Mutex::new(Some(normal_builder)),
            multimodal_builder: Mutex::new(Some(multimodal_builder)),
            embedding_builder: Mutex::new(Some(embedding_builder)),
            loader: Mutex::new(None),
            hf_cache_path,
            hf_config_overrides,
            max_model_len,
            dynamic_lora_enabled: lora_adapters.is_some(),
        })
    }
}

#[derive(inference_json::FromJson)]
struct AutoConfig {
    #[serde(default)]
    architectures: Vec<String>,
    model_type: Option<String>,
}

struct ConfigArtifacts {
    contents: Option<String>,
    /// Mistral's own config, of a repo with no `config.json`.
    native_config: Option<String>,
    sentence_transformers_present: bool,
    repo_files: Vec<String>,
    remote_access_issue: Option<RemoteAccessIssue>,
    /// The safetensors index, read only for a config whose architecture an image generator shares.
    weight_index: Option<String>,
    /// The tokens a checkpoint adds to its tokenizer, read only for a config that a speech model shares.
    added_tokens: Option<String>,
    /// The family of an audio.cpp GGUF.
    audiocpp_family: Option<String>,
}

enum Detected {
    Normal(NormalLoaderType),
    Multimodal(MultimodalLoaderType),
    Embedding(Option<EmbeddingLoaderType>),
    Diffusion(DiffusionLoaderType),
    Speech(crate::pipeline::SpeechLoaderType),
    Transcription(crate::pipeline::TranscriptionLoaderType),
    VoiceActivity,
    Diarization,
    LanguageId,
}

fn supports_dynamic_lora(detected: &Detected) -> bool {
    match detected {
        Detected::Normal(_) => true,
        Detected::Multimodal(loader) => super::multimodal::supports_dynamic_lora_loader(loader),
        _ => false,
    }
}

impl AutoLoader {
    fn try_get_file(
        api: &ApiRepo,
        model_id: &Path,
        file: &str,
        revision: &str,
    ) -> std::result::Result<Option<PathBuf>, ApiError> {
        crate::pipeline::hf::try_get_file(api, model_id, file, revision)
    }

    fn list_local_repo_files(model_root: &Path) -> Vec<String> {
        fn collect_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> io::Result<()> {
            for entry in std::fs::read_dir(dir)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_dir() {
                    collect_files(root, &path, out)?;
                } else if let Ok(rel) = path.strip_prefix(root) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
            Ok(())
        }

        if !model_root.is_dir() {
            return Vec::new();
        }

        let mut files = Vec::new();
        if collect_files(model_root, model_root, &mut files).is_err() {
            return Vec::new();
        }
        files
    }

    fn read_config_from_path(&self, paths: &dyn ModelPaths) -> Result<ConfigArtifacts> {
        local_config_artifacts(
            Path::new(&self.model_id),
            paths.get_config_filename(),
            |config| self.apply_config_overrides(config),
        )
    }

    fn read_config_from_hf(
        &self,
        revision: Option<String>,
        token_source: &TokenSource,
        silent: bool,
    ) -> Result<ConfigArtifacts> {
        let named =
            super::audiocpp::find(&self.model_id, revision.as_deref(), token_source, silent)?;
        if let Some(named) = named {
            let gguf = &named.package.gguf;
            anyhow::ensure!(
                !named.on_hub || super::audiocpp::speech_family(&named.family).is_some(),
                "an audio.cpp `{}` GGUF loads from a local file: `{}`",
                named.family,
                gguf.display()
            );
            return local_config_artifacts(gguf, &gguf.join("config.json"), |config| {
                self.apply_config_overrides(config)
            });
        }
        let cache = self.hf_cache_path.clone().map(Cache::new);
        let api = build_api_with_cache(token_source, !silent, cache)?;
        let revision = revision.unwrap_or_else(|| "main".to_string());
        let api = api.repo(Repo::with_revision(
            self.model_id.clone(),
            RepoType::Model,
            revision.clone(),
        ));
        let model_id = Path::new(&self.model_id);
        let mut remote_access_issue = None;
        let contents = match Self::try_get_file(&api, model_id, "config.json", &revision) {
            Ok(Some(path)) => Some(encode_non_finite_floats(&std::fs::read_to_string(&path)?)),
            Ok(None) => None,
            Err(err) => {
                let issue =
                    remote_issue_from_api_error(model_id, Some("config.json"), &revision, &err);
                warn!(
                    "Auto loader could not fetch `config.json` for `{}`: {}",
                    self.model_id, issue.message
                );
                remote_access_issue = Some(issue);
                None
            }
        };
        let contents = contents
            .map(|config| self.apply_config_overrides(&config))
            .transpose()?;
        let sentence_transformers_present =
            model_id.join("config_sentence_transformers.json").exists()
                || Self::fetch_sentence_transformers_config(&api, model_id, &revision);
        let repo_files = if model_id.exists() {
            Self::list_local_repo_files(model_id)
        } else {
            crate::pipeline::hf::list_repo_files(
                &api,
                std::path::Path::new(model_id),
                false,
                &revision,
            )?
        };
        let native_config = (contents.is_none() && repo_files.iter().any(|f| f == NATIVE_CONFIG))
            .then(|| Self::try_get_file(&api, model_id, NATIVE_CONFIG, &revision))
            .and_then(|path| std::fs::read_to_string(path.ok()??).ok())
            .map(|config| self.apply_config_overrides(&config))
            .transpose()?;
        let weight_index = if contents
            .as_deref()
            .is_some_and(DiffusionLoaderType::needs_weight_index)
            && repo_files
                .iter()
                .any(|f| f == DiffusionLoaderType::WEIGHT_INDEX)
        {
            match Self::try_get_file(&api, model_id, DiffusionLoaderType::WEIGHT_INDEX, &revision) {
                Ok(Some(path)) => std::fs::read_to_string(path).ok(),
                _ => None,
            }
        } else {
            None
        };
        let added_tokens = (contents.as_deref().is_some_and(may_be_outetts)
            && repo_files.iter().any(|f| f == outetts::ADDED_TOKENS))
        .then(|| Self::try_get_file(&api, model_id, outetts::ADDED_TOKENS, &revision))
        .and_then(|path| std::fs::read_to_string(path.ok()??).ok());
        Ok(ConfigArtifacts {
            contents,
            native_config,
            sentence_transformers_present,
            repo_files,
            remote_access_issue,
            weight_index,
            added_tokens,
            audiocpp_family: None,
        })
    }

    fn has_sentence_transformers_sibling(config_path: &Path) -> bool {
        config_path
            .parent()
            .map(|parent| parent.join("config_sentence_transformers.json").exists())
            .unwrap_or(false)
    }

    fn apply_config_overrides(&self, config: &str) -> Result<String> {
        match self.hf_config_overrides.as_ref() {
            Some(overrides) => overrides.apply(config),
            None => Ok(config.to_string()),
        }
    }

    fn fetch_sentence_transformers_config(api: &ApiRepo, model_id: &Path, revision: &str) -> bool {
        match crate::pipeline::hf::try_get_file(
            api,
            model_id,
            "config_sentence_transformers.json",
            revision,
        ) {
            Ok(Some(_)) => true,
            Ok(None) => false,
            Err(err) => {
                debug!(
                    "No `config_sentence_transformers.json` found for `{}`: {err}",
                    model_id.display()
                );
                false
            }
        }
    }

    // an EXL3 write takes a multimodal checkpoint's text model alone (only text stacks write EXL3)
    fn detect_for_load(&self, config: &ConfigArtifacts) -> Result<Detected> {
        let detected = detect(&self.model_id, config)?;
        if !matches!(detected, Detected::Multimodal(_)) || !self.writes_exl3 {
            return Ok(detected);
        }
        let text = config
            .contents
            .as_deref()
            .and_then(text_loader_of_multimodal);
        Ok(match text {
            Some(tp) => {
                info!("Taking the checkpoint's text model, loaded as `{tp}`.");
                Detected::Normal(tp)
            }
            None => detected,
        })
    }

    fn ensure_loader(&self, detected: Detected) -> Result<()> {
        let mut guard = self.loader.lock().unwrap();
        if guard.is_some() {
            return Ok(());
        }
        if self.dynamic_lora_enabled && !supports_dynamic_lora(&detected) {
            anyhow::bail!("dynamic LoRA is not supported for this model architecture");
        }
        if matches!(
            &detected,
            Detected::Embedding(_) | Detected::Diffusion(_) | Detected::Speech(_)
        ) && (self.max_model_len.is_some() || self.hf_config_overrides.is_some())
        {
            anyhow::bail!(
                "HF config overrides and max_model_len are supported only for text and multimodal models"
            );
        }
        match detected {
            Detected::Normal(tp) => {
                let builder = self
                    .normal_builder
                    .lock()
                    .unwrap()
                    .take()
                    .expect("builder taken");
                let loader = builder.build(Some(tp))?;
                *guard = Some(loader);
            }
            Detected::Multimodal(tp) => {
                let builder = self
                    .multimodal_builder
                    .lock()
                    .unwrap()
                    .take()
                    .expect("builder taken");
                let loader = builder.build(Some(tp))?;
                *guard = Some(loader);
            }
            Detected::Embedding(tp) => {
                let builder = self
                    .embedding_builder
                    .lock()
                    .unwrap()
                    .take()
                    .expect("builder taken");
                let loader = builder.build(tp)?;
                *guard = Some(loader);
            }
            Detected::Diffusion(tp) => {
                let loader = DiffusionLoaderBuilder::new(Some(self.model_id.clone())).build(tp);
                *guard = Some(loader);
            }
            Detected::Speech(tp) => {
                let loader: Box<dyn Loader> = Box::new(SpeechLoader {
                    model_id: self.model_id.clone(),
                    dac_model_id: None,
                    arch: Some(tp),
                    cfg: None,
                });
                *guard = Some(loader);
            }
            Detected::Transcription(tp) => {
                let loader: Box<dyn Loader> = Box::new(super::TranscriptionLoader {
                    model_id: self.model_id.clone(),
                    arch: Some(tp),
                    vad_model_id: None,
                });
                *guard = Some(loader);
            }
            Detected::VoiceActivity => {
                let loader: Box<dyn Loader> = Box::new(super::VoiceActivityLoader {
                    model_id: self.model_id.clone(),
                });
                *guard = Some(loader);
            }
            Detected::Diarization => {
                let loader: Box<dyn Loader> = Box::new(super::DiarizationLoader {
                    model_id: self.model_id.clone(),
                });
                *guard = Some(loader);
            }
            Detected::LanguageId => {
                let loader: Box<dyn Loader> = Box::new(super::LanguageIdLoader {
                    model_id: self.model_id.clone(),
                });
                *guard = Some(loader);
            }
        }
        Ok(())
    }
}

// a SpeechBrain `EncoderClassifier` repo with its label encoder and both checkpoints; the loader checks the
// hyperparams build an ECAPA-TDNN with an x-vector classifier
fn is_speechbrain_language_id(artifacts: &ConfigArtifacts) -> bool {
    let interface = artifacts
        .contents
        .as_deref()
        .and_then(|config| serde_json::from_str::<serde_json::Value>(config).ok())
        .and_then(|config| {
            config
                .get(SPEECHBRAIN_INTERFACE)
                .and_then(|v| v.as_str().map(str::to_string))
        });
    let has = |name: &str| artifacts.repo_files.iter().any(|f| f == name);
    use inference_models_speech::voxlingua;
    interface.as_deref() == Some(SPEECHBRAIN_ENCODER_CLASSIFIER)
        && [
            voxlingua::HYPERPARAMS,
            voxlingua::LABELS,
            voxlingua::EMBEDDING_MODEL,
            voxlingua::CLASSIFIER,
        ]
        .into_iter()
        .all(has)
}

// OuteTTS is a Qwen2 with tokens of its own
fn may_be_outetts(config: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config)
        .is_ok_and(|config| config["model_type"] == "qwen2")
}

// a repo of languages, each in a folder without a config
fn is_pocket_tts(model_id: &str, artifacts: &ConfigArtifacts) -> bool {
    use super::speech::{has_default_language, pocket_folder};
    artifacts.contents.is_none()
        && (pocket_folder(model_id).is_some() || has_default_language(&artifacts.repo_files))
}

fn detect(model_id: &str, artifacts: &ConfigArtifacts) -> Result<Detected> {
    let family = artifacts.audiocpp_family.as_deref();
    if let Some(tp) = family.and_then(super::audiocpp::speech_family) {
        info!("Detected an audio.cpp GGUF of a speech model.");
        return Ok(Detected::Speech(tp));
    }
    if is_pocket_tts(model_id, artifacts) {
        info!("Detected a Pocket TTS checkpoint.");
        return Ok(Detected::Speech(
            crate::pipeline::SpeechLoaderType::PocketTts,
        ));
    }
    if artifacts.contents.is_none()
        && (super::speech::chatterbox_t3(model_id).is_some()
            || super::speech::is_chatterbox(&artifacts.repo_files))
    {
        info!("Detected a Chatterbox checkpoint.");
        return Ok(Detected::Speech(
            crate::pipeline::SpeechLoaderType::Chatterbox,
        ));
    }
    if artifacts
        .added_tokens
        .as_deref()
        .is_some_and(outetts::is_outetts)
    {
        info!("Detected an OuteTTS checkpoint.");
        return Ok(Detected::Speech(crate::pipeline::SpeechLoaderType::OuteTts));
    }
    if super::loaders::decision_config(&artifacts.repo_files).is_some() {
        info!("Detected a decision checkpoint; using embedding loader `modernbertdecision`.");
        return Ok(Detected::Embedding(Some(
            EmbeddingLoaderType::ModernBertDecision,
        )));
    }
    if let Some(tp) = DiffusionLoaderType::auto_detect_from_files(&artifacts.repo_files) {
        return Ok(Detected::Diffusion(tp));
    }
    if let Some(tp) = artifacts
        .weight_index
        .as_deref()
        .and_then(|index| DiffusionLoaderType::auto_detect_from_weight_index(index, model_id))
    {
        return Ok(Detected::Diffusion(tp));
    }

    if let Some(ref config) = artifacts.contents
        && let Some(tp) = crate::pipeline::SpeechLoaderType::auto_detect_from_config(config)
    {
        return Ok(Detected::Speech(tp));
    }

    if let Some(ref config) = artifacts.contents
        && let Some(tp) = crate::pipeline::TranscriptionLoaderType::auto_detect_from_config(config)
    {
        return Ok(Detected::Transcription(tp));
    }

    if let Some(ref config) = artifacts.contents
        && crate::pipeline::DiarizationLoaderType::auto_detect_from_config(config).is_some()
    {
        return Ok(Detected::Diarization);
    }

    if is_speechbrain_language_id(artifacts) {
        info!("Detected a SpeechBrain ECAPA-TDNN classifier; routing as language identification.");
        return Ok(Detected::LanguageId);
    }

    if artifacts.sentence_transformers_present {
        if let Some(ref config) = artifacts.contents {
            let cfg: AutoConfig = serde_json::from_str(config)?;
            if let Some(name) = cfg.architectures.first()
                && let Ok(tp) = EmbeddingLoaderType::from_config(name, config)
            {
                info!(
                    "Detected `config_sentence_transformers.json`; using embedding loader `{tp}`."
                );
                return Ok(Detected::Embedding(Some(tp)));
            }
        }
        if artifacts.contents.is_none()
            && let Some(issue) = artifacts.remote_access_issue.as_ref()
        {
            return Err(hf_access_error(Path::new(model_id), issue));
        }
        info!("Detected `config_sentence_transformers.json`; routing via auto embedding loader.");
        return Ok(Detected::Embedding(None));
    }

    if let Some(ref config) = artifacts.contents
        && let Ok(cfg) = serde_json::from_str::<AutoConfig>(config)
        && let Some(tp) = cfg
            .architectures
            .first()
            .and_then(|name| EmbeddingLoaderType::from_encoder_name(name))
    {
        info!("Detected an encoder-only architecture; using embedding loader `{tp}`.");
        return Ok(Detected::Embedding(Some(tp)));
    }

    // a UQFF or a prepared directory carries the params under `config.json`
    if let Some(config) = (artifacts.contents.as_deref()).or(artifacts.native_config.as_deref())
        && is_nemochonk_params(config)
    {
        info!("Detected NemoChonk's `{NATIVE_CONFIG}`.");
        return Ok(if has_section(config, "vision_encoder") {
            Detected::Multimodal(MultimodalLoaderType::NemoChonkVl)
        } else {
            Detected::Normal(NormalLoaderType::NemoChonk)
        });
    }

    // Detect Mistral-native models that use params.json instead of config.json
    if artifacts.contents.is_none() && artifacts.repo_files.iter().any(|f| f == NATIVE_CONFIG) {
        // Voxtral uses params.json with a "multimodal" key containing "whisper_model_args"
        info!("Detected `params.json` in repo; routing as Voxtral.");
        return Ok(Detected::Multimodal(MultimodalLoaderType::Voxtral));
    }

    // a local path only: a Hub id would be listed here, before the loader runs
    if artifacts.contents.is_none()
        && std::path::Path::new(model_id).exists()
        && super::transcription::silero_gguf(model_id, None, &TokenSource::None, true).is_ok()
    {
        info!("Detected a Silero VAD GGUF; routing as voice activity detection.");
        return Ok(Detected::VoiceActivity);
    }

    if artifacts.contents.is_none()
        && Path::new(model_id).exists()
        && super::transcription::cohere_asr_v2_gguf(model_id, None, &TokenSource::None, true)
            .is_ok()
    {
        info!("Detected a Cohere Transcribe 2 GGUF; routing as transcription.");
        return Ok(Detected::Transcription(
            crate::pipeline::TranscriptionLoaderType::CohereAsrV2,
        ));
    }

    if artifacts.contents.is_none() && super::transcription::hibiki_ggufs(model_id)?.is_some() {
        info!("Detected Hibiki's GGUFs; routing as speech translation.");
        return Ok(Detected::Transcription(
            crate::pipeline::TranscriptionLoaderType::Hibiki,
        ));
    }

    if artifacts.contents.is_none()
        && super::transcription::local_tinylid_file(Path::new(model_id)).is_some()
    {
        info!("Detected a TinyLID `.bin` model; routing as language identification.");
        return Ok(Detected::LanguageId);
    }

    if artifacts.contents.is_none()
        && super::transcription::local_tinyasr_tzf(Path::new(model_id)).is_some()
    {
        info!("Detected a TinyASR `.tzf` model; routing as transcription.");
        return Ok(Detected::Transcription(
            crate::pipeline::TranscriptionLoaderType::TinyAsr,
        ));
    }

    // a local `.nemo` routes by its class, a Hub repo's by name (a multi-GB download to find it is not ours)
    if artifacts.contents.is_none() {
        let local = Path::new(model_id).exists();
        let names_sortformer = |s: &str| s.to_ascii_lowercase().contains(SORTFORMER_NAME);
        let with_extension = |ext: &str| -> Vec<&String> {
            artifacts
                .repo_files
                .iter()
                .filter(|f| Path::new(f).extension().is_some_and(|e| e == ext))
                .collect()
        };
        let nemos = with_extension(inference_models_speech::nemo::EXTENSION);
        let ggufs = with_extension(GGUF_EXTENSION);
        let probe = |find: fn(&str, Option<String>, &TokenSource, bool) -> Result<PathBuf>| {
            local && find(model_id, None, &TokenSource::None, true).is_ok()
        };
        let hub_sortformer = !local
            && nemos
                .iter()
                .any(|f| names_sortformer(f) || names_sortformer(model_id));
        if probe(super::transcription::sortformer_nemo) || hub_sortformer {
            info!("Detected a Streaming Sortformer `.nemo`; routing as speaker diarization.");
            return Ok(Detected::Diarization);
        }
        let names_asr = |s: &str| {
            let s = s.to_ascii_lowercase();
            ASR_NAMES.iter().any(|n| s.contains(n))
        };
        let hub_asr = !local
            && nemos
                .iter()
                .chain(&ggufs)
                .any(|f| names_asr(f) || names_asr(model_id));
        if probe(super::transcription::asr_nemo) || probe(super::transcription::asr_gguf) || hub_asr
        {
            info!("Detected a speech recognition `.nemo` or `asr` GGUF; routing as transcription.");
            return Ok(Detected::Transcription(
                crate::pipeline::TranscriptionLoaderType::Parakeet,
            ));
        }
    }

    if artifacts.contents.is_none()
        && let Some(tp) = DiffusionLoaderType::auto_detect_hidream_gguf(model_id)
    {
        return Ok(Detected::Diffusion(tp));
    }

    if artifacts.contents.is_none() && super::speech::local_qwen3_tts_gguf(model_id).is_some() {
        info!("Detected a Qwen3-TTS GGUF; routing as Qwen3-TTS.");
        return Ok(Detected::Speech(
            crate::pipeline::SpeechLoaderType::Qwen3Tts,
        ));
    }

    if artifacts.contents.is_none() && super::speech::local_fish_s2_gguf(model_id).is_some() {
        info!("Detected a Fish Audio S2 GGUF; routing as Fish Audio S2.");
        return Ok(Detected::Speech(crate::pipeline::SpeechLoaderType::FishS2));
    }

    if artifacts.contents.is_none() && super::speech::local_drama3_gguf(model_id).is_some() {
        info!("Detected a Drama 3 GGUF; routing as Drama 3.");
        return Ok(Detected::Speech(crate::pipeline::SpeechLoaderType::Drama3));
    }

    if artifacts.contents.is_none() && super::speech::local_kokoro_gguf(model_id).is_some() {
        info!("Detected a Kokoro GGUF; routing as Kokoro.");
        return Ok(Detected::Speech(crate::pipeline::SpeechLoaderType::Kokoro));
    }

    if artifacts.contents.is_none()
        && let Some((tp, found)) = super::speech::local_layout(model_id)?
    {
        info!("Detected {}; routing as {tp:?}.", found.layout.name);
        return Ok(Detected::Speech(tp));
    }

    if artifacts.contents.is_none()
        && super::speech::is_chatterbox_gguf(model_id, &artifacts.repo_files)
    {
        return Err(super::speech::chatterbox_gguf_refusal(model_id));
    }

    let config = artifacts.contents.as_ref().ok_or_else(|| {
        if let Some(issue) = artifacts.remote_access_issue.as_ref() {
            hf_access_error(Path::new(model_id), issue)
        } else {
            anyhow::anyhow!(
                "Auto loader could not determine model type: missing `config.json` and no diffusion/speech markers found."
            )
        }
    })?;
    let cfg: AutoConfig = serde_json::from_str(config)?;
    refuse_original_janus(config).map_err(|error| anyhow::anyhow!("`{model_id}`: {error}"))?;
    if cfg.architectures.is_empty()
        && let Some(tp) = cfg
            .model_type
            .as_deref()
            .and_then(NormalLoaderType::from_model_type)
    {
        return Ok(Detected::Normal(tp));
    }
    if let Some(tp) = inference_nn::loaders::loader_named_by_text_config(config) {
        return Ok(Detected::Multimodal(tp));
    }
    if cfg.architectures.len() != 1 {
        anyhow::bail!("Expected exactly one architecture in config");
    }
    let name = &cfg.architectures[0];
    super::d1_decision::check(config).map_err(|error| anyhow::anyhow!("`{model_id}`: {error}"))?;
    if let Ok(tp) = AutoMultimodalLoader::loader_type(config) {
        // Inkling 2, DeepSeek-V4, and Kimi-K3 share one class name across text-only and multimodal checkpoints
        if tp == MultimodalLoaderType::Inkling2Vl
            && !has_vision_config(config)
            && let Some(text) = text_loader_of_multimodal(config)
        {
            return Ok(Detected::Normal(text));
        }
        if tp == MultimodalLoaderType::DeepSeekV4Vl && !has_deepseek_v4_vision(config) {
            return Ok(Detected::Normal(NormalLoaderType::DeepSeekV4));
        }
        if tp == MultimodalLoaderType::KimiK3Vl && !has_vision_config(config) {
            return Ok(Detected::Normal(NormalLoaderType::KimiK3));
        }
        if tp == MultimodalLoaderType::MimoV2Mm && !has_vision_config(config) {
            return Ok(Detected::Normal(NormalLoaderType::MimoV2));
        }
        if tp == MultimodalLoaderType::Dots3NoteMm && !has_vision_config(config) {
            return Ok(Detected::Normal(NormalLoaderType::Dots3Note));
        }
        if tp == MultimodalLoaderType::Glm5NextVl && !has_vision_config(config) {
            return Ok(Detected::Normal(NormalLoaderType::Glm5Next));
        }
        if tp == MultimodalLoaderType::MinimaxM3Vl && !has_vision_config(config) {
            return Ok(Detected::Normal(NormalLoaderType::MinimaxM3));
        }
        // before its 42 GB are fetched
        if tp == MultimodalLoaderType::InternVl
            && internvl_text_model(config).as_deref() == Some(GPT_OSS)
        {
            anyhow::bail!(
                "`{model_id}` is an InternVL with a GPT-OSS text model, which is not supported. InternVL 3.5 with a \
                 Qwen3 text model is, such as `OpenGVLab/InternVL3_5-8B`."
            );
        }
        return Ok(Detected::Multimodal(tp));
    }
    match NormalLoaderType::from_causal_lm_name(name) {
        Ok(tp) => Ok(Detected::Normal(tp)),
        // a multimodal class with no multimodal loader runs its text model
        Err(err) => {
            let text = text_loader_of_multimodal(config).ok_or(err)?;
            warn!("`{name}` is not a class this engine knows; loading its text model as `{text}`.");
            Ok(Detected::Normal(text))
        }
    }
}

fn has_vision_config(config: &str) -> bool {
    has_section(config, "vision_config")
}

fn has_section(config: &str, section: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config)
        .is_ok_and(|config| config.get(section).is_some_and(|value| !value.is_null()))
}

/// The text model of an InternVL config, in either layout.
fn internvl_text_model(config: &str) -> Option<String> {
    let config: serde_json::Value = serde_json::from_str(config).ok()?;
    let text = config.get("llm_config").or(config.get("text_config"))?;
    Some(text["model_type"].as_str()?.to_string())
}

fn has_deepseek_v4_vision(config: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config).is_ok_and(|config| {
        // V4.1 nests what V4 has beside its text settings
        config
            .get("vision_n_layers")
            .or(config["vision_config"].get("num_hidden_layers"))
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|n| n > 0)
    })
}

// the text loader for a multimodal config's `text_config`, by its `model_type`
fn text_loader_of_multimodal(config: &str) -> Option<NormalLoaderType> {
    let config: serde_json::Value = serde_json::from_str(config).ok()?;
    NormalLoaderType::from_model_type(config["text_config"]["model_type"].as_str()?)
}

// A local model's config and file listing as detection reads them; `config_path` need not exist.
fn local_config_artifacts(
    model_root: &Path,
    config_path: &Path,
    apply_overrides: impl Fn(&str) -> Result<String>,
) -> Result<ConfigArtifacts> {
    // an audio.cpp GGUF routes by the checkpoint files it carries
    let package = inference_gguf::audiocpp::unpack(model_root)?;
    let audiocpp_family = package
        .as_ref()
        .map(|p| inference_gguf::audiocpp::AudioCppGguf::open(&p.gguf))
        .transpose()?
        .map(|gguf| gguf.family().to_string());
    let unpacked_config = package.as_ref().map(|p| p.dir.join("config.json"));
    let (model_root, config_path) = match (&package, &unpacked_config) {
        (Some(package), Some(config)) => (package.dir.as_path(), config.as_path()),
        _ => (model_root, config_path),
    };
    let contents = match std::fs::read_to_string(config_path) {
        Ok(contents) => Some(encode_non_finite_floats(&contents)),
        // a model that is one file has no config beside it
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            None
        }
        Err(err) => return Err(err.into()),
    };
    let contents = contents
        .map(|config| apply_overrides(&config))
        .transpose()?;
    let repo_files = if model_root.exists() {
        AutoLoader::list_local_repo_files(model_root)
    } else {
        Vec::new()
    };
    let native_config = (contents.is_none() && repo_files.iter().any(|f| f == NATIVE_CONFIG))
        .then(|| std::fs::read_to_string(model_root.join(NATIVE_CONFIG)).ok())
        .flatten()
        .map(|config| apply_overrides(&config))
        .transpose()?;
    let sentence_transformers_present = AutoLoader::has_sentence_transformers_sibling(config_path)
        || repo_files
            .iter()
            .any(|f| f == "config_sentence_transformers.json");
    let weight_index = contents
        .as_deref()
        .is_some_and(DiffusionLoaderType::needs_weight_index)
        .then(|| {
            let dir = config_path.parent()?;
            std::fs::read_to_string(dir.join(DiffusionLoaderType::WEIGHT_INDEX)).ok()
        })
        .flatten();
    let added_tokens = contents
        .as_deref()
        .is_some_and(may_be_outetts)
        .then(|| {
            let dir = config_path.parent()?;
            std::fs::read_to_string(dir.join(outetts::ADDED_TOKENS)).ok()
        })
        .flatten();
    Ok(ConfigArtifacts {
        contents,
        native_config,
        sentence_transformers_present,
        repo_files,
        remote_access_issue: None,
        weight_index,
        added_tokens,
        audiocpp_family,
    })
}

/// What the auto loader would load a model as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectedModelKind {
    Text,
    Multimodal,
    Embedding,
    ImageGeneration,
    Speech,
    Transcription,
    VoiceActivity,
    Diarization,
    LanguageId,
    Music,
}

/// A model's kind and, where the kind has several, the loader that serves it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedModel {
    pub kind: DetectedModelKind,
    pub loader: Option<String>,
}

impl From<Detected> for DetectedModel {
    fn from(detected: Detected) -> Self {
        let (kind, loader) = match detected {
            Detected::Normal(tp) => (DetectedModelKind::Text, Some(tp.to_string())),
            Detected::Multimodal(tp) => (DetectedModelKind::Multimodal, Some(tp.to_string())),
            Detected::Embedding(tp) => (DetectedModelKind::Embedding, tp.map(|tp| tp.to_string())),
            Detected::Diffusion(tp) => (DetectedModelKind::ImageGeneration, spec_name(&tp)),
            Detected::Speech(tp) if tp.writes_music() => (DetectedModelKind::Music, spec_name(&tp)),
            Detected::Speech(tp) => (DetectedModelKind::Speech, spec_name(&tp)),
            Detected::Transcription(tp) => (DetectedModelKind::Transcription, spec_name(&tp)),
            Detected::VoiceActivity => (DetectedModelKind::VoiceActivity, None),
            Detected::Diarization => (DetectedModelKind::Diarization, None),
            Detected::LanguageId => (DetectedModelKind::LanguageId, None),
        };
        Self { kind, loader }
    }
}

// the name a spec gives this loader type (`flux`, `dia`, `parakeet`)
fn spec_name(loader: &impl serde::Serialize) -> Option<String> {
    serde_json::to_value(loader)
        .ok()?
        .as_str()
        .map(str::to_string)
}

/// Routes a local model directory or file as loading it would, without loading it. A GGUF that only its
/// architecture identifies (a text model's) fails here: it carries no `config.json` to route by.
pub fn detect_local_model(path: &Path) -> Result<DetectedModel> {
    let artifacts = local_config_artifacts(path, &path.join("config.json"), |config| {
        Ok(config.to_string())
    })?;
    detect(&path.to_string_lossy(), &artifacts).map(Into::into)
}

fn device_map_for_detected(mapper: DeviceMapSetting, detected: &Detected) -> DeviceMapSetting {
    match (mapper, detected) {
        (
            DeviceMapSetting::Auto(AutoDeviceMapParams::Text {
                max_seq_len,
                max_batch_size,
            }),
            Detected::Multimodal(_),
        ) => DeviceMapSetting::Auto(AutoDeviceMapParams::Multimodal {
            max_seq_len,
            max_batch_size,
            max_image_shape: (
                AutoDeviceMapParams::DEFAULT_MAX_IMAGE_LENGTH,
                AutoDeviceMapParams::DEFAULT_MAX_IMAGE_LENGTH,
            ),
            max_num_images: AutoDeviceMapParams::DEFAULT_MAX_NUM_IMAGES,
        }),
        (
            DeviceMapSetting::Auto(AutoDeviceMapParams::Multimodal {
                max_seq_len,
                max_batch_size,
                ..
            }),
            Detected::Normal(_),
        ) => DeviceMapSetting::Auto(AutoDeviceMapParams::Text {
            max_seq_len,
            max_batch_size,
        }),
        (mapper, _) => mapper,
    }
}

impl Loader for AutoLoader {
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        options: LoadOptions<'_>,
    ) -> Result<Arc<tokio::sync::Mutex<dyn Pipeline + Send + Sync>>> {
        let silent = options.silent;
        let _progress_guard = ProgressScopeGuard::new(silent);
        let config = self.read_config_from_hf(revision.clone(), &token_source, silent)?;
        let detected = self.detect_for_load(&config)?;
        let options = LoadOptions {
            mapper: device_map_for_detected(options.mapper, &detected),
            ..options
        };
        self.ensure_loader(detected)?;
        self.loader
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .load_model_from_hf(revision, token_source, options)
    }

    fn load_model_from_path(
        &self,
        paths: &dyn ModelPaths,
        options: LoadOptions<'_>,
    ) -> Result<Arc<tokio::sync::Mutex<dyn Pipeline + Send + Sync>>> {
        let _progress_guard = ProgressScopeGuard::new(options.silent);
        let config = self.read_config_from_path(paths)?;
        let detected = self.detect_for_load(&config)?;
        let options = LoadOptions {
            mapper: device_map_for_detected(options.mapper, &detected),
            ..options
        };
        self.ensure_loader(detected)?;
        self.loader
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .load_model_from_path(paths, options)
    }

    fn get_id(&self) -> String {
        self.model_id.clone()
    }

    fn get_kind(&self) -> ModelKind {
        self.loader
            .lock()
            .unwrap()
            .as_ref()
            .map(|l| l.get_kind())
            .unwrap_or(ModelKind::Normal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn without_config(model_id: &str, repo_files: &[&str]) -> Result<Detected> {
        detect(
            model_id,
            &ConfigArtifacts {
                native_config: None,
                contents: None,
                sentence_transformers_present: false,
                repo_files: repo_files.iter().map(|f| f.to_string()).collect(),
                remote_access_issue: None,
                weight_index: None,
                added_tokens: None,
                audiocpp_family: None,
            },
        )
    }

    #[test]
    fn a_nemo_routes_by_its_class_or_its_hub_name() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let weight = inference_tensor::Tensor::zeros(
            1,
            inference_tensor::DType::F32,
            &inference_tensor::Device::Cpu,
        )?;
        let target =
            "target: nemo.collections.asr.models.sortformer_diar_models.SortformerEncLabelModel";
        let write = |name: &str, encoder: &str| -> Result<std::path::PathBuf> {
            let path = dir.path().join(name);
            let yaml =
                format!("{target}\nencoder:\n  _target_: nemo.collections.asr.modules.{encoder}\n");
            inference_models_speech::nemo::write_nemo(&path, &yaml, &[("w", &weight)], &[])?;
            Ok(path)
        };
        let sortformer = write("sortformer.nemo", "ConformerEncoder")?;
        let plain = write("plain.nemo", "TransformerEncoder")?;
        assert!(matches!(
            without_config(&sortformer.to_string_lossy(), &[])?,
            Detected::Diarization
        ));
        assert!(without_config(&plain.to_string_lossy(), &[]).is_err());
        assert!(matches!(
            without_config("org/sortformer-repo", &["README.md", "diar.nemo"])?,
            Detected::Diarization
        ));
        assert!(matches!(
            without_config("org/speech-recognizer", &["README.md", "asr.nemo"])?,
            Detected::Transcription(crate::pipeline::TranscriptionLoaderType::Parakeet)
        ));
        assert!(without_config("org/voice-cloner", &["README.md", "tts.nemo"]).is_err());
        let recognizer = dir.path().join("recognizer.nemo");
        let yaml = "target: nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel\n\
                    encoder:\n  _target_: nemo.collections.asr.modules.ConformerEncoder\n\
                    decoder:\n  _target_: nemo.collections.asr.modules.RNNTDecoder\n\
                    tokenizer:\n  type: bpe\n";
        inference_models_speech::nemo::write_nemo(&recognizer, yaml, &[("w", &weight)], &[])?;
        assert!(matches!(
            without_config(&recognizer.to_string_lossy(), &[])?,
            Detected::Transcription(crate::pipeline::TranscriptionLoaderType::Parakeet)
        ));
        Ok(())
    }

    #[test]
    fn a_chatterbox_gguf_names_the_repositories_that_load() -> Result<()> {
        let refused = |model_id, files: &[&str]| {
            let refusal = without_config(model_id, files).err().unwrap();
            let refusal = refusal.to_string();
            refusal.contains("`ResembleAI/chatterbox`")
                && refusal.contains("`audio-cpp/audio.cpp-gguf/")
        };
        assert!(refused("org/chatterbox-GGUF", &["t3-q4_k.gguf"]));
        assert!(refused(
            "org/voices",
            &["README.md", "Chatterbox-S3Gen-f16.gguf"]
        ));
        assert!(!refused("org/voices", &["README.md", "voice-f16.gguf"]));
        assert!(!refused("org/chatterbox-notes", &["README.md"]));
        // the original files win over a GGUF beside them
        assert!(matches!(
            without_config(
                "org/chatterbox",
                &[
                    "t3_cfg.safetensors",
                    "s3gen.safetensors",
                    "ve.safetensors",
                    "t3.gguf"
                ]
            )?,
            Detected::Speech(crate::pipeline::SpeechLoaderType::Chatterbox)
        ));
        Ok(())
    }

    // state-spaces' HF conversions of Mamba-2 write only `model_type`, which transformers' Auto classes go by
    #[test]
    fn a_config_without_architectures_is_detected_by_its_model_type() {
        let detected = detect(
            "local/mamba2",
            &ConfigArtifacts {
                native_config: None,
                contents: Some(r#"{"model_type":"mamba2","hidden_size":8}"#.to_string()),
                sentence_transformers_present: false,
                repo_files: Vec::new(),
                remote_access_issue: None,
                weight_index: None,
                added_tokens: None,
                audiocpp_family: None,
            },
        )
        .unwrap();
        assert!(matches!(
            detected,
            Detected::Normal(NormalLoaderType::Mamba2)
        ));
    }

    // Mage-VL-Cowork's config; one whose text class is no multimodal one is still refused
    #[test]
    fn a_config_whose_text_section_names_the_class_is_detected() {
        let detected = |class: &str| {
            let config = format!(
                r#"{{"model_type":"llava_onevision2","text_config":{{"architectures":["{class}"]}},"vision_config":{{}}}}"#
            );
            detect(
                "local/cowork",
                &ConfigArtifacts {
                    native_config: None,
                    contents: Some(config),
                    sentence_transformers_present: false,
                    repo_files: Vec::new(),
                    remote_access_issue: None,
                    weight_index: None,
                    added_tokens: None,
                    audiocpp_family: None,
                },
            )
        };
        assert!(matches!(
            detected("LlavaOnevision2ForConditionalGeneration").unwrap(),
            Detected::Multimodal(MultimodalLoaderType::MageVl)
        ));
        assert!(detected("Qwen3ForCausalLM").is_err());
    }

    #[test]
    fn janus_pro_in_its_original_layout_names_the_converted_weights() {
        for config in [
            r#"{"model_type":"multi_modality","language_config":{"model_type":"llama"}}"#,
            r#"{"architectures":["MultiModalityCausalLM"],"model_type":"multi_modality"}"#,
        ] {
            let artifacts = ConfigArtifacts {
                native_config: None,
                contents: Some(config.to_string()),
                sentence_transformers_present: false,
                repo_files: Vec::new(),
                remote_access_issue: None,
                weight_index: None,
                added_tokens: None,
                audiocpp_family: None,
            };
            let Err(error) = detect("deepseek-ai/Janus-Pro-7B", &artifacts) else {
                panic!("the original layout is taken for another model");
            };
            assert!(
                error
                    .to_string()
                    .contains("deepseek-community/Janus-Pro-7B")
            );
        }
    }

    #[test]
    fn internvl_over_gpt_oss_is_refused_in_both_layouts() {
        for config in [
            r#"{"architectures":["InternVLChatModel"],"llm_config":{"model_type":"gpt_oss"}}"#,
            r#"{"architectures":["InternVLForConditionalGeneration"],"text_config":{"model_type":"gpt_oss"}}"#,
        ] {
            let artifacts = ConfigArtifacts {
                native_config: None,
                contents: Some(config.to_string()),
                sentence_transformers_present: false,
                repo_files: Vec::new(),
                remote_access_issue: None,
                weight_index: None,
                added_tokens: None,
                audiocpp_family: None,
            };
            let Err(error) = detect("local/internvl", &artifacts) else {
                panic!("an unsupported text model is taken for a supported one");
            };
            assert!(error.to_string().contains("GPT-OSS"), "{error}");
        }
    }

    #[test]
    fn qwen3_5_moe_auto_detection_routes_dynamic_lora_to_multimodal() {
        let detected = detect(
            "Qwen/Qwen3.6-35B-A3B",
            &ConfigArtifacts {
                native_config: None,
                contents: Some(
                    r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"]}"#.to_string(),
                ),
                sentence_transformers_present: false,
                repo_files: Vec::new(),
                remote_access_issue: None,
                weight_index: None,
                added_tokens: None,
                audiocpp_family: None,
            },
        )
        .unwrap();

        assert!(matches!(
            detected,
            Detected::Multimodal(MultimodalLoaderType::Qwen3_5Moe)
        ));
    }

    // an EXL3 write of Qwen3.6 loads its text model through the text loader
    #[test]
    fn a_multimodal_config_names_its_text_loader() {
        let config = r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"],
            "text_config":{"model_type":"qwen3_5_moe_text"}}"#;
        assert_eq!(
            text_loader_of_multimodal(config),
            Some(NormalLoaderType::Qwen3_5Moe)
        );
        for model_type in ["qwen4_exp_text", "qwen4_moe_text"] {
            let config = format!(
                r#"{{"architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{{"model_type":"{model_type}"}}}}"#
            );
            assert_eq!(
                text_loader_of_multimodal(&config),
                Some(NormalLoaderType::Qwen4Exp)
            );
        }
        assert_eq!(text_loader_of_multimodal(r#"{"model_type":"llama"}"#), None);
        assert_eq!(
            text_loader_of_multimodal(
                r#"{"architectures":["Glm5NextForConditionalGeneration"],"text_config":{"model_type":"glm5_next_text"}}"#
            ),
            Some(NormalLoaderType::Glm5Next)
        );
    }

    // Inkling 2's class with its tower runs the multimodal model, without one its text model
    #[test]
    fn an_inkling2_checkpoint_runs_its_tower_only_when_it_has_one() {
        let detect_config = |config: &str| {
            detect(
                "thinkingmachines/Inkling-2-Mini",
                &ConfigArtifacts {
                    native_config: None,
                    contents: Some(config.to_string()),
                    sentence_transformers_present: false,
                    repo_files: Vec::new(),
                    remote_access_issue: None,
                    weight_index: None,
                    added_tokens: None,
                    audiocpp_family: None,
                },
            )
            .unwrap()
        };
        assert!(matches!(
            detect_config(
                r#"{"architectures":["Inkling2LoopForConditionalGeneration"],
                    "text_config":{"model_type":"inkling2_loop_text"}}"#
            ),
            Detected::Normal(NormalLoaderType::Inkling2Loop)
        ));
        assert!(matches!(
            detect_config(
                r#"{"architectures":["Inkling2LoopForConditionalGeneration"],
                    "text_config":{"model_type":"inkling2_loop_text"},"vision_config":{}}"#
            ),
            Detected::Multimodal(MultimodalLoaderType::Inkling2Vl)
        ));
        assert!(matches!(
            detect_config(r#"{"architectures":["DeepseekV4ForCausalLM"]}"#),
            Detected::Normal(NormalLoaderType::DeepSeekV4)
        ));
        assert!(matches!(
            detect_config(r#"{"architectures":["DeepseekV4ForCausalLM"],"vision_n_layers":0}"#),
            Detected::Normal(NormalLoaderType::DeepSeekV4)
        ));
        assert!(matches!(
            detect_config(r#"{"architectures":["DeepseekV4ForCausalLM"],"vision_n_layers":32}"#),
            Detected::Multimodal(MultimodalLoaderType::DeepSeekV4Vl)
        ));
        assert!(matches!(
            detect_config(
                r#"{"architectures":["DeepseekV41ForCausalLM"],"vision_config":{"num_hidden_layers":32}}"#
            ),
            Detected::Multimodal(MultimodalLoaderType::DeepSeekV4Vl)
        ));
        assert!(matches!(
            detect_config(r#"{"architectures":["DeepseekV41ForCausalLM"],"text_config":{}}"#),
            Detected::Normal(NormalLoaderType::DeepSeekV4)
        ));
        assert!(matches!(
            detect_config(
                r#"{"architectures":["KimiK3ForConditionalGeneration"],"text_config":{"model_type":"kimi_linear"}}"#
            ),
            Detected::Normal(NormalLoaderType::KimiK3)
        ));
        assert!(matches!(
            detect_config(
                r#"{"architectures":["KimiK3ForConditionalGeneration"],"text_config":{"model_type":"kimi_linear"},"vision_config":{}}"#
            ),
            Detected::Multimodal(MultimodalLoaderType::KimiK3Vl)
        ));
        assert!(matches!(
            detect_config(
                r#"{"architectures":["Glm5NextForConditionalGeneration"],"text_config":{"model_type":"glm5_next_text"}}"#
            ),
            Detected::Normal(NormalLoaderType::Glm5Next)
        ));
        assert!(matches!(
            detect_config(
                r#"{"architectures":["Glm5NextForConditionalGeneration"],"text_config":{"model_type":"glm5_next_text"},"vision_config":{}}"#
            ),
            Detected::Multimodal(MultimodalLoaderType::Glm5NextVl)
        ));
        assert!(matches!(
            detect_config(
                r#"{"architectures":["MiniMaxM3SparseForConditionalGeneration"],"text_config":{"model_type":"minimax_m3_vl_text"}}"#
            ),
            Detected::Normal(NormalLoaderType::MinimaxM3)
        ));
        assert!(matches!(
            detect_config(
                r#"{"architectures":["MiniMaxM3SparseForConditionalGeneration"],"text_config":{"model_type":"minimax_m3_vl_text"},"vision_config":{}}"#
            ),
            Detected::Multimodal(MultimodalLoaderType::MinimaxM3Vl)
        ));
    }

    #[test]
    fn dynamic_lora_auto_detection_accepts_supported_multimodal_language_models() {
        assert!(supports_dynamic_lora(&Detected::Normal(
            NormalLoaderType::Qwen3Moe
        )));
        for loader in [
            MultimodalLoaderType::Qwen2VL,
            MultimodalLoaderType::Qwen2_5VL,
            MultimodalLoaderType::Qwen3VL,
            MultimodalLoaderType::Qwen3VLMoE,
            MultimodalLoaderType::Qwen3_5,
            MultimodalLoaderType::Qwen3_5Moe,
            MultimodalLoaderType::Qwen4Exp,
            MultimodalLoaderType::Gemma3,
            MultimodalLoaderType::Gemma3n,
            MultimodalLoaderType::Idefics3,
            MultimodalLoaderType::Mistral3,
            MultimodalLoaderType::Llama4,
            MultimodalLoaderType::Lfm2Vl,
            MultimodalLoaderType::Lfm3Vl,
            MultimodalLoaderType::Gemma4,
            MultimodalLoaderType::MuseGlimmer,
        ] {
            assert!(supports_dynamic_lora(&Detected::Multimodal(loader)));
        }
        assert!(!supports_dynamic_lora(&Detected::Multimodal(
            MultimodalLoaderType::Phi3V
        )));
        assert!(!supports_dynamic_lora(&Detected::Embedding(None)));
    }

    #[test]
    fn multimodal_detection_promotes_text_auto_device_mapping() {
        let mapper = device_map_for_detected(
            DeviceMapSetting::Auto(AutoDeviceMapParams::Text {
                max_seq_len: 8192,
                max_batch_size: 3,
            }),
            &Detected::Multimodal(MultimodalLoaderType::Qwen3_5),
        );

        let DeviceMapSetting::Auto(AutoDeviceMapParams::Multimodal {
            max_seq_len,
            max_batch_size,
            max_image_shape,
            max_num_images,
        }) = mapper
        else {
            panic!("expected multimodal device mapping")
        };
        assert_eq!(max_seq_len, 8192);
        assert_eq!(max_batch_size, 3);
        assert_eq!(
            max_image_shape,
            (
                AutoDeviceMapParams::DEFAULT_MAX_IMAGE_LENGTH,
                AutoDeviceMapParams::DEFAULT_MAX_IMAGE_LENGTH,
            )
        );
        assert_eq!(max_num_images, AutoDeviceMapParams::DEFAULT_MAX_NUM_IMAGES);
    }
}
