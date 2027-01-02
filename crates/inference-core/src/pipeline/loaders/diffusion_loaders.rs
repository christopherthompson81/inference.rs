pub use crate::model::DiffusionModel;
use std::{
    collections::HashMap,
    fmt::Debug,
    path::{Path, PathBuf},
    str::FromStr,
};

use anyhow::{Context, Result};

use hf_hub::api::sync::ApiRepo;
use inference_quant::ShardedVarBuilder;

use regex::Regex;

use super::{ModelPaths, NormalLoadingMetadata};
use inference_models_diffusion::flux::{
    self,
    stepper::{
        FluxStepper, FluxStepperConfig, FluxStepperLoad, LocalTextEncoders, RepoFileFetcher,
    },
};
use inference_models_diffusion::{gguf, hidream, ideogram46};

use crate::pipeline::{EmbeddingModulePaths, hf, paths::AdapterPaths};

const AE_FILE: &str = "ae.safetensors";
const CLIP_L_FILE: &str = "clip_l.safetensors";
const FLUX_WEIGHTS_MISSING: &str =
    "Expected at least 1 .safetensors file matching the FLUX regex, please raise an issue.";
const FLUX_SAFETENSORS_PATTERN: &str = r"^flux\d+-(schnell|dev)\.safetensors$";
const FLUX_GGUF_PATTERN: &str = r"^flux\d+-(dev|schnell).*\.gguf$";
const T5_GGUF_PATTERN: &str = r"^t5.*\.gguf$";
const HIDREAM_ARCHITECTURE: &str = "Qwen3VLForConditionalGeneration";
const HIDREAM_DEV_MARKER: &str = "-dev";
// where a GGUF that ships no config or tokenizer takes them from
const HIDREAM_CONFIG_REPO: &str = "HiDream-ai/HiDream-O1-Image";
const HIDREAM_CONFIG_REVISION: &str = "main";
// a repo the caller names without a revision
const DEFAULT_REVISION: &str = "main";
// a hub cache snapshot sits under `models--<org>--<name>/snapshots/<sha>`
const HUB_CACHE_PREFIX: &str = "models--";

const IDEOGRAM46_COMFY_DIT_BF16: &str = "diffusion_models/ideogram_4.6_bf16.safetensors";
const IDEOGRAM46_COMFY_DIT_INT8: &str = "diffusion_models/ideogram_4.6_int8_convrot.safetensors";
const IDEOGRAM46_COMFY_TE_BF16: &str = "text_encoders/qwen3vl_8b_bf16.safetensors";
const IDEOGRAM46_COMFY_TE_INT8: &str = "text_encoders/qwen3vl_8b_int8_convrot.safetensors";
const IDEOGRAM46_COMFY_VAE: &str = "vae/flux2-vae.safetensors";
const IDEOGRAM46_DIFFUSERS_TRANSFORMER_CONFIG: &str = "transformer/config.json";
const IDEOGRAM46_DIFFUSERS_VAE_CONFIG: &str = "vae/config.json";
const IDEOGRAM46_DIFFUSERS_TE_CONFIG: &str = "text_encoder/config.json";
const IDEOGRAM46_DIFFUSERS_TOKENIZER: &str = "tokenizer/tokenizer.json";
const IDEOGRAM46_COMFY_TOKENIZER_REPO: &str = "Qwen/Qwen3-VL-8B-Instruct";
const IDEOGRAM46_COMFY_TOKENIZER_FILE: &str = "tokenizer.json";

#[derive(inference_json::FromJson)]
struct ArchitecturesOnly {
    #[serde(default)]
    architectures: Vec<String>,
}

#[derive(inference_json::FromJson)]
struct WeightIndex {
    weight_map: HashMap<String, String>,
}

fn hub_file_fetcher() -> Result<RepoFileFetcher> {
    let api = hf_hub::api::sync::ApiBuilder::from_env().build()?;
    Ok(Box::new(move |repo_id, revision, file| {
        let model_id = Path::new(repo_id);
        crate::model_source::ensure_hub_request(model_id, Some(file))
            .map_err(inference_tensor::Error::msg)?;
        if hf::is_hf_hub_offline() {
            return hf::offline_cache_repo(model_id, revision)
                .get(file)
                .ok_or_else(|| {
                    inference_tensor::Error::msg(hf::offline_missing_file_error(
                        model_id, file, revision,
                    ))
                });
        }
        api.repo(hf_hub::Repo::with_revision(
            repo_id.to_string(),
            hf_hub::RepoType::Model,
            revision.to_string(),
        ))
        .get(file)
        .map_err(inference_tensor::Error::msg)
    }))
}

pub trait DiffusionModelLoader: Send + Sync {
    /// The weight files, one group per var builder; called when no local layout gives them.
    fn get_model_paths(
        &self,
        api: &ApiRepo,
        model_id: &Path,
        revision: &str,
    ) -> Result<Vec<Vec<PathBuf>>>;
    /// If the model is being loaded with `load_model_from_hf` (so manual paths not provided), this will be called.
    fn get_config_filenames(
        &self,
        api: &ApiRepo,
        model_id: &Path,
        revision: &str,
    ) -> Result<Vec<PathBuf>>;
    /// The paths of a local layout that needs no hub listing, when `model_id` is one.
    fn local_paths(&self, _model_id: &Path) -> Result<Option<DiffusionModelPathsInner>> {
        Ok(None)
    }
    fn force_cpu_vb(&self) -> Vec<bool>;
    /// Whether this diffusion loader supports in-situ quantization (`--quant` / `--isq`).
    fn supports_isq(&self) -> bool {
        false
    }
    /// Target device for each weight group. Defaults to `Device::Cpu` where `force_cpu_vb()` is true,
    /// otherwise `primary`.
    fn vb_devices(
        &self,
        primary: &inference_tensor::Device,
        _available_devices: &[inference_tensor::Device],
        _in_situ_quant: Option<inference_quant::IsqType>,
    ) -> Vec<inference_tensor::Device> {
        self.force_cpu_vb()
            .into_iter()
            .map(|force_cpu| {
                if force_cpu {
                    inference_tensor::Device::Cpu
                } else {
                    primary.clone()
                }
            })
            .collect()
    }
    /// The model's name for each tensor of a GGUF weight group, `None` to skip it.
    fn gguf_native_name(&self) -> fn(&str) -> Option<String>;
    fn load(&self, inputs: DiffusionLoad) -> Result<Box<dyn DiffusionModel + Send + Sync>>;
}

/// Per weight group: `vbs` and `shapes` (GGUF files only); `configs` is empty when the layout ships none.
pub struct DiffusionLoad {
    pub configs: Vec<String>,
    pub vbs: Vec<ShardedVarBuilder>,
    pub shapes: Vec<Option<HashMap<String, Vec<usize>>>>,
    pub text_encoders: LocalTextEncoders,
    pub metadata: NormalLoadingMetadata,
    pub in_situ_quant: Option<inference_quant::IsqType>,
    pub silent: bool,
}

/// The single-file layout: a FLUX GGUF with `ae.safetensors`, and optionally a T5 GGUF and `clip_l.safetensors`.
struct FluxLocalFiles {
    transformer: PathBuf,
    ae: PathBuf,
    text_encoders: LocalTextEncoders,
}

fn only_match(names: &[String], regex: &Regex, what: &str, dir: &Path) -> Result<Option<PathBuf>> {
    let found = names
        .iter()
        .filter(|name| regex.is_match(name))
        .collect::<Vec<_>>();
    match found.as_slice() {
        [] => Ok(None),
        [name] => Ok(Some(dir.join(name))),
        many => anyhow::bail!(
            "`{}` holds several {what} files ({many:?}); keep one",
            dir.display()
        ),
    }
}

fn flux_local_files(dir: &Path) -> Result<Option<FluxLocalFiles>> {
    if !dir.is_dir() {
        return Ok(None);
    }
    let names = std::fs::read_dir(dir)?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .collect::<Vec<_>>();
    let Some(transformer) = only_match(&names, &Regex::new(FLUX_GGUF_PATTERN)?, "FLUX GGUF", dir)?
    else {
        return Ok(None);
    };
    if !names.iter().any(|name| name == AE_FILE) {
        anyhow::bail!("`{}` has a FLUX GGUF but no `{AE_FILE}`", dir.display());
    }
    Ok(Some(FluxLocalFiles {
        transformer,
        ae: dir.join(AE_FILE),
        text_encoders: LocalTextEncoders {
            t5: only_match(&names, &Regex::new(T5_GGUF_PATTERN)?, "T5 GGUF", dir)?,
            clip: names
                .iter()
                .any(|name| name == CLIP_L_FILE)
                .then(|| dir.join(CLIP_L_FILE)),
        },
    }))
}

#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Debug, inference_json::FromJson, serde::Serialize, PartialEq, strum::EnumIter)]
/// The architecture to load the diffusion model as.
pub enum DiffusionLoaderType {
    #[serde(rename = "flux")]
    Flux,
    #[serde(rename = "flux-offloaded")]
    FluxOffloaded,
    /// HiDream-O1-Image, sampled with UniPC and guidance.
    #[serde(rename = "hidream-o1")]
    HiDreamO1,
    /// HiDream-O1-Image-Dev, the distilled variant with its fixed schedule.
    #[serde(rename = "hidream-o1-dev")]
    HiDreamO1Dev,
    /// Ideogram 4.6 (Diffusers or ComfyUI BF16 checkpoints).
    #[serde(rename = "ideogram-4.6")]
    Ideogram46,
    /// Ideogram 4.6 ComfyUI INT8-convrot checkpoint.
    #[serde(rename = "ideogram-4.6-int8")]
    Ideogram46Int8,
}

impl FromStr for DiffusionLoaderType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "flux" => Ok(Self::Flux),
            "flux-offloaded" => Ok(Self::FluxOffloaded),
            "hidream-o1" => Ok(Self::HiDreamO1),
            "hidream-o1-dev" => Ok(Self::HiDreamO1Dev),
            "ideogram-4.6" => Ok(Self::Ideogram46),
            "ideogram-4.6-int8" => Ok(Self::Ideogram46Int8),
            a => Err(format!(
                "Unknown architecture `{a}`. Possible architectures: `flux`, `flux-offloaded`, `hidream-o1`, `hidream-o1-dev`, `ideogram-4.6`, `ideogram-4.6-int8`."
            )),
        }
    }
}

impl DiffusionLoaderType {
    pub const WEIGHT_INDEX: &str = "model.safetensors.index.json";

    /// Whether `config` names an architecture an image generator shares, so only its weights tell them apart.
    pub fn needs_weight_index(config: &str) -> bool {
        serde_json::from_str::<ArchitecturesOnly>(config)
            .is_ok_and(|c| c.architectures.iter().any(|a| a == HIDREAM_ARCHITECTURE))
    }

    /// HiDream-O1 from its pixel heads in the safetensors index; the Dev variant is told only by its name.
    pub fn auto_detect_from_weight_index(index: &str, model_id: &str) -> Option<Self> {
        let index: WeightIndex = serde_json::from_str(index).ok()?;
        if !index.weight_map.contains_key(hidream::PATCH_EMBED_TENSOR) {
            return None;
        }
        Some(Self::hidream_variant(&[Path::new(model_id)], model_id))
    }

    /// HiDream-O1 when `model_id` is a HiDream GGUF or a directory holding one; the file's name joins the variant rule.
    pub fn auto_detect_hidream_gguf(model_id: &str) -> Option<Self> {
        let gguf = hidream::local_gguf(Path::new(model_id))?;
        Some(Self::hidream_variant(
            &[&gguf, Path::new(model_id)],
            model_id,
        ))
    }

    // Dev when the last part of one of `paths`, or the hub cache entry it sits in, names `-dev`
    fn hidream_variant(paths: &[&Path], model_id: &str) -> Self {
        let names = paths.iter().flat_map(|path| {
            path.file_name().into_iter().chain(
                path.components()
                    .map(|c| c.as_os_str())
                    .filter(|c| c.to_string_lossy().starts_with(HUB_CACHE_PREFIX)),
            )
        });
        let dev = names
            .map(|n| n.to_string_lossy().to_lowercase())
            .any(|n| n.contains(HIDREAM_DEV_MARKER));
        let (tp, name) = if dev {
            (Self::HiDreamO1Dev, "hidream-o1-dev")
        } else {
            (Self::HiDreamO1, "hidream-o1")
        };
        tracing::info!(
            "Detected HiDream-O1 from its weights; loading `{model_id}` as `{name}` (choose with `hidream-o1` or `hidream-o1-dev`)"
        );
        tp
    }

    /// Auto-detect diffusion loader type from a repo file listing.
    /// Extend this when adding new diffusion pipelines.
    pub fn auto_detect_from_files(files: &[String]) -> Option<Self> {
        if Self::matches_flux(files) {
            return Some(Self::Flux);
        }
        if let Some(tp) = Self::matches_ideogram46_comfy(files) {
            return Some(tp);
        }
        if Self::matches_ideogram46_diffusers(files) {
            return Some(Self::Ideogram46);
        }
        None
    }

    fn matches_ideogram46_comfy(files: &[String]) -> Option<Self> {
        let has_bf16 = files.iter().any(|f| f == IDEOGRAM46_COMFY_DIT_BF16);
        let has_int8 = files.iter().any(|f| f == IDEOGRAM46_COMFY_DIT_INT8);
        if has_bf16 {
            Some(Self::Ideogram46)
        } else if has_int8 {
            Some(Self::Ideogram46Int8)
        } else {
            None
        }
    }

    fn matches_ideogram46_diffusers(files: &[String]) -> bool {
        let has_index = files.iter().any(|f| f == "model_index.json");
        let has_transformer = files
            .iter()
            .any(|f| f == IDEOGRAM46_DIFFUSERS_TRANSFORMER_CONFIG);
        let has_vae = files.iter().any(|f| f == IDEOGRAM46_DIFFUSERS_VAE_CONFIG);
        let has_te = files.iter().any(|f| f == IDEOGRAM46_DIFFUSERS_TE_CONFIG);
        let has_tok = files.iter().any(|f| f == IDEOGRAM46_DIFFUSERS_TOKENIZER);
        let has_second_te = files.iter().any(|f| f.starts_with("text_encoder_2/"));
        let has_scheduler = files.iter().any(|f| f.starts_with("scheduler/"));
        has_index
            && has_transformer
            && has_vae
            && has_te
            && has_tok
            && !has_second_te
            && !has_scheduler
    }

    fn matches_flux(files: &[String]) -> bool {
        let flux_regex = Regex::new(FLUX_SAFETENSORS_PATTERN);
        let Ok(flux_regex) = flux_regex else {
            return false;
        };
        let has_transformer = files.iter().any(|f| f == "transformer/config.json");
        let has_vae = files.iter().any(|f| f == "vae/config.json");
        let has_ae = files.iter().any(|f| f == "ae.safetensors");
        let has_flux = files.iter().any(|f| {
            let name = f.rsplit('/').next().unwrap_or(f);
            flux_regex.is_match(name)
        });

        let gguf_regex = Regex::new(FLUX_GGUF_PATTERN);
        let has_flux_gguf = gguf_regex.is_ok_and(|regex| files.iter().any(|f| regex.is_match(f)));
        has_ae && ((has_transformer && has_vae && has_flux) || has_flux_gguf)
    }
}

#[derive(Clone, Debug)]
pub struct DiffusionModelPathsInner {
    pub config_filenames: Vec<PathBuf>,
    /// One group of weight files per var builder.
    pub filenames: Vec<Vec<PathBuf>>,
    pub text_encoders: LocalTextEncoders,
}

#[derive(Clone, Debug)]
pub struct DiffusionModelPaths(pub DiffusionModelPathsInner);

impl ModelPaths for DiffusionModelPaths {
    fn get_config_filename(&self) -> &PathBuf {
        unreachable!("Use `std::any::Any`.")
    }
    fn get_tokenizer_filename(&self) -> &PathBuf {
        unreachable!("Use `std::any::Any`.")
    }
    fn get_weight_filenames(&self) -> &[PathBuf] {
        unreachable!("Use `std::any::Any`.")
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

// Flux loader

/// [`DiffusionLoader`] for a Flux Diffusion model.
///
/// [`DiffusionLoader`]: crate::pipeline::DiffusionLoader
pub struct FluxLoader {
    pub(crate) offload: bool,
}

impl DiffusionModelLoader for FluxLoader {
    fn get_model_paths(
        &self,
        api: &ApiRepo,
        model_id: &Path,
        revision: &str,
    ) -> Result<Vec<Vec<PathBuf>>> {
        let regex = Regex::new(FLUX_SAFETENSORS_PATTERN)?;
        let flux_name = crate::pipeline::hf::list_repo_files(api, model_id, true, revision)?
            .into_iter()
            .find(|x| regex.is_match(x))
            .context(FLUX_WEIGHTS_MISSING)?;
        let flux_file = crate::pipeline::hf::get_file(api, model_id, &flux_name, revision)?;
        let ae_file = crate::pipeline::hf::get_file(api, model_id, "ae.safetensors", revision)?;

        // NOTE(EricLBuehler): disgusting way of doing this but the 0th path is the flux, 1 is ae
        Ok(vec![vec![flux_file], vec![ae_file]])
    }
    fn get_config_filenames(
        &self,
        api: &ApiRepo,
        model_id: &Path,
        revision: &str,
    ) -> Result<Vec<PathBuf>> {
        let flux_file =
            crate::pipeline::hf::get_file(api, model_id, "transformer/config.json", revision)?;
        let ae_file = crate::pipeline::hf::get_file(api, model_id, "vae/config.json", revision)?;

        // NOTE(EricLBuehler): disgusting way of doing this but the 0th path is the flux, 1 is ae
        Ok(vec![flux_file, ae_file])
    }
    fn local_paths(&self, model_id: &Path) -> Result<Option<DiffusionModelPathsInner>> {
        Ok(
            flux_local_files(model_id)?.map(|files| DiffusionModelPathsInner {
                config_filenames: Vec::new(),
                filenames: vec![vec![files.transformer], vec![files.ae]],
                text_encoders: files.text_encoders,
            }),
        )
    }
    fn force_cpu_vb(&self) -> Vec<bool> {
        vec![self.offload, false]
    }
    fn gguf_native_name(&self) -> fn(&str) -> Option<String> {
        gguf::flux_native_name
    }
    fn load(&self, inputs: DiffusionLoad) -> Result<Box<dyn DiffusionModel + Send + Sync>> {
        let DiffusionLoad {
            configs,
            mut vbs,
            shapes,
            text_encoders,
            metadata: normal_loading_metadata,
            silent,
            ..
        } = inputs;
        let vae_vb = vbs.remove(1);
        let flux_vb = vbs.remove(0);
        if self.offload && flux_vb.weight_source().is_some() {
            anyhow::bail!(
                "a GGUF FLUX transformer is quantized and cannot be offloaded; use `flux`, not `flux-offloaded`"
            );
        }
        let (flux_cfg, vae_cfg) = match configs.as_slice() {
            [] => (
                flux::model::Config::from_weights(
                    shapes[0]
                        .as_ref()
                        .context("a FLUX checkpoint without configs must be a GGUF")?,
                )?,
                flux::autoencoder::Config::flux(),
            ),
            [flux_cfg, vae_cfg] => (
                flux::model::Config::from_json(flux_cfg)?,
                flux::autoencoder::Config::from_json(vae_cfg)?,
            ),
            other => anyhow::bail!("expected the FLUX and VAE configs, got {}", other.len()),
        };

        let flux_dtype = flux_vb.dtype();
        if flux_dtype != vae_vb.dtype() {
            anyhow::bail!(
                "Expected VAE and FLUX model VBs to be the same dtype, got {:?} and {flux_dtype:?}",
                vae_vb.dtype()
            );
        }

        Ok(Box::new(FluxStepper::new(
            FluxStepperConfig::default_for_guidance(flux_cfg.guidance_embeds),
            (flux_vb, &flux_cfg),
            (vae_vb, &vae_cfg),
            FluxStepperLoad {
                dtype: flux_dtype,
                device: &normal_loading_metadata.real_device,
                silent,
                offloaded: self.offload,
                fetch: hub_file_fetcher()?,
                text_encoders,
            },
        )?))
    }
}

/// [`DiffusionModelLoader`] for HiDream-O1-Image: one Qwen3-VL checkpoint, its config and its tokenizer.
pub struct HiDreamO1Loader {
    pub(crate) variant: hidream::Variant,
}

fn hidream_shards(names: impl IntoIterator<Item = String>) -> Result<Vec<String>> {
    let shards = hidream::weight_shards(names);
    anyhow::ensure!(
        !shards.is_empty(),
        "no `model*.safetensors` weights for HiDream-O1"
    );
    Ok(shards)
}

// the config and tokenizer beside a GGUF, else the base repo's: the full and Dev repos ship identical ones
fn hidream_gguf_configs(gguf: &Path) -> Result<Vec<PathBuf>> {
    let dir = gguf.parent().unwrap_or(Path::new("."));
    let local = [hidream::CONFIG_FILE, hidream::TOKENIZER_FILE].map(|name| dir.join(name));
    if local.iter().all(|p| p.is_file()) {
        return Ok(local.to_vec());
    }
    let fetch = hub_file_fetcher()?;
    [hidream::CONFIG_FILE, hidream::TOKENIZER_FILE]
        .iter()
        .map(|name| Ok(fetch(HIDREAM_CONFIG_REPO, HIDREAM_CONFIG_REVISION, name)?))
        .collect()
}

impl DiffusionModelLoader for HiDreamO1Loader {
    fn get_model_paths(
        &self,
        api: &ApiRepo,
        model_id: &Path,
        revision: &str,
    ) -> Result<Vec<Vec<PathBuf>>> {
        let names = crate::pipeline::hf::list_repo_files(api, model_id, true, revision)?;
        let shards = hidream_shards(names)?
            .iter()
            .map(|name| crate::pipeline::hf::get_file(api, model_id, name, revision))
            .collect::<Result<Vec<_>>>()?;
        Ok(vec![shards])
    }
    fn get_config_filenames(
        &self,
        api: &ApiRepo,
        model_id: &Path,
        revision: &str,
    ) -> Result<Vec<PathBuf>> {
        [hidream::CONFIG_FILE, hidream::TOKENIZER_FILE]
            .iter()
            .map(|name| crate::pipeline::hf::get_file(api, model_id, name, revision))
            .collect()
    }
    fn local_paths(&self, model_id: &Path) -> Result<Option<DiffusionModelPathsInner>> {
        if let Some(gguf) = hidream::local_gguf(model_id) {
            return Ok(Some(DiffusionModelPathsInner {
                config_filenames: hidream_gguf_configs(&gguf)?,
                filenames: vec![vec![gguf]],
                text_encoders: LocalTextEncoders::default(),
            }));
        }
        if !model_id.join(hidream::CONFIG_FILE).is_file() {
            return Ok(None);
        }
        let names = std::fs::read_dir(model_id)?
            .filter_map(|entry| entry.ok()?.file_name().into_string().ok());
        Ok(Some(DiffusionModelPathsInner {
            config_filenames: vec![
                model_id.join(hidream::CONFIG_FILE),
                model_id.join(hidream::TOKENIZER_FILE),
            ],
            filenames: vec![
                hidream_shards(names)?
                    .iter()
                    .map(|name| model_id.join(name))
                    .collect(),
            ],
            text_encoders: LocalTextEncoders::default(),
        }))
    }
    fn force_cpu_vb(&self) -> Vec<bool> {
        vec![false]
    }
    fn gguf_native_name(&self) -> fn(&str) -> Option<String> {
        gguf::hidream_native_name
    }
    fn load(&self, inputs: DiffusionLoad) -> Result<Box<dyn DiffusionModel + Send + Sync>> {
        let DiffusionLoad {
            configs,
            mut vbs,
            metadata,
            ..
        } = inputs;
        let [config, tokenizer] = configs.as_slice() else {
            anyhow::bail!("HiDream-O1 needs its config and tokenizer");
        };
        let config = hidream::model::Config::from_json(config)?;
        let tokenizer = tokenizers::Tokenizer::from_str(tokenizer).map_err(anyhow::Error::msg)?;
        let model = hidream::model::HiDreamO1::new(&config, vbs.remove(0), metadata)?;
        Ok(Box::new(hidream::HiDreamO1Pipeline::new(
            model,
            tokenizer,
            self.variant,
        )))
    }
}

/// Loader for Ideogram 4.6 (both Hugging Face Diffusers and ComfyUI BF16 / INT8-convrot layouts).
pub struct Ideogram46Loader {
    pub int8: bool,
}

impl Ideogram46Loader {
    fn is_comfy_dir(dir: &Path) -> bool {
        dir.join(IDEOGRAM46_COMFY_DIT_BF16).is_file()
            || dir.join(IDEOGRAM46_COMFY_DIT_INT8).is_file()
    }

    fn is_diffusers_dir(dir: &Path) -> bool {
        dir.join(IDEOGRAM46_DIFFUSERS_TRANSFORMER_CONFIG).is_file()
            && dir.join(IDEOGRAM46_DIFFUSERS_VAE_CONFIG).is_file()
            && dir.join(IDEOGRAM46_DIFFUSERS_TE_CONFIG).is_file()
    }

    fn sorted_safetensors_in(dir: &Path) -> Result<Vec<PathBuf>> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            anyhow::bail!("No `.safetensors` files found in `{}`", dir.display());
        }
        Ok(files)
    }

    fn comfy_tokenizer_path(local_dir: Option<&Path>) -> Result<PathBuf> {
        if let Some(dir) = local_dir {
            for candidate in [
                dir.join(IDEOGRAM46_DIFFUSERS_TOKENIZER),
                dir.join(IDEOGRAM46_COMFY_TOKENIZER_FILE),
            ] {
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
        let fetcher = hub_file_fetcher()?;
        fetcher(
            IDEOGRAM46_COMFY_TOKENIZER_REPO,
            DEFAULT_REVISION,
            IDEOGRAM46_COMFY_TOKENIZER_FILE,
        )
        .map_err(anyhow::Error::from)
    }

    fn comfy_files(&self) -> (&'static str, &'static str, &'static str) {
        if self.int8 {
            (
                IDEOGRAM46_COMFY_DIT_INT8,
                IDEOGRAM46_COMFY_VAE,
                IDEOGRAM46_COMFY_TE_INT8,
            )
        } else {
            (
                IDEOGRAM46_COMFY_DIT_BF16,
                IDEOGRAM46_COMFY_VAE,
                IDEOGRAM46_COMFY_TE_BF16,
            )
        }
    }
}

impl DiffusionModelLoader for Ideogram46Loader {
    fn get_model_paths(
        &self,
        api: &ApiRepo,
        model_id: &Path,
        revision: &str,
    ) -> Result<Vec<Vec<PathBuf>>> {
        let listing = crate::pipeline::hf::list_repo_files(api, model_id, true, revision)?;
        if DiffusionLoaderType::matches_ideogram46_comfy(&listing).is_some() {
            let (dit, vae, te) = self.comfy_files();
            return Ok(vec![
                vec![crate::pipeline::hf::get_file(api, model_id, dit, revision)?],
                vec![crate::pipeline::hf::get_file(api, model_id, vae, revision)?],
                vec![crate::pipeline::hf::get_file(api, model_id, te, revision)?],
            ]);
        }

        let collect_group = |prefix: &str| -> Result<Vec<PathBuf>> {
            let mut names: Vec<&String> = listing
                .iter()
                .filter(|f| f.starts_with(prefix) && f.ends_with(".safetensors"))
                .collect();
            names.sort();
            if names.is_empty() {
                anyhow::bail!(
                    "Expected `.safetensors` files under `{prefix}` in `{}`",
                    model_id.display()
                );
            }
            names
                .into_iter()
                .map(|f| crate::pipeline::hf::get_file(api, model_id, f, revision))
                .collect()
        };

        Ok(vec![
            collect_group("transformer/")?,
            collect_group("vae/")?,
            collect_group("text_encoder/")?,
        ])
    }

    fn get_config_filenames(
        &self,
        api: &ApiRepo,
        model_id: &Path,
        revision: &str,
    ) -> Result<Vec<PathBuf>> {
        let listing = crate::pipeline::hf::list_repo_files(api, model_id, true, revision)?;
        if DiffusionLoaderType::matches_ideogram46_comfy(&listing).is_some() {
            return Ok(vec![Self::comfy_tokenizer_path(None)?]);
        }
        [
            IDEOGRAM46_DIFFUSERS_TRANSFORMER_CONFIG,
            IDEOGRAM46_DIFFUSERS_VAE_CONFIG,
            IDEOGRAM46_DIFFUSERS_TE_CONFIG,
            IDEOGRAM46_DIFFUSERS_TOKENIZER,
        ]
        .iter()
        .map(|name| crate::pipeline::hf::get_file(api, model_id, name, revision))
        .collect()
    }

    fn local_paths(&self, model_id: &Path) -> Result<Option<DiffusionModelPathsInner>> {
        if !model_id.is_dir() {
            return Ok(None);
        }
        if Self::is_comfy_dir(model_id) {
            let (dit, vae, te) = self.comfy_files();
            let dit_path = model_id.join(dit);
            let vae_path = model_id.join(vae);
            let mut te_path = model_id.join(te);
            // Allow pairing a local BF16 DiT (e.g. for FP8/MXFP4 ISQ) with an existing INT8-convrot
            // text encoder without requiring the 17.5 GB BF16 text encoder download.
            if !self.int8 && !te_path.is_file() {
                let int8_te = model_id.join(IDEOGRAM46_COMFY_TE_INT8);
                if int8_te.is_file() {
                    te_path = int8_te;
                }
            }
            for p in [&dit_path, &vae_path, &te_path] {
                if !p.is_file() {
                    anyhow::bail!("Missing Ideogram 4.6 ComfyUI file `{}`", p.display());
                }
            }
            return Ok(Some(DiffusionModelPathsInner {
                filenames: vec![vec![dit_path], vec![vae_path], vec![te_path]],
                config_filenames: vec![Self::comfy_tokenizer_path(Some(model_id))?],
                text_encoders: LocalTextEncoders::default(),
            }));
        }
        if Self::is_diffusers_dir(model_id) {
            return Ok(Some(DiffusionModelPathsInner {
                filenames: vec![
                    Self::sorted_safetensors_in(&model_id.join("transformer"))?,
                    Self::sorted_safetensors_in(&model_id.join("vae"))?,
                    Self::sorted_safetensors_in(&model_id.join("text_encoder"))?,
                ],
                config_filenames: vec![
                    model_id.join(IDEOGRAM46_DIFFUSERS_TRANSFORMER_CONFIG),
                    model_id.join(IDEOGRAM46_DIFFUSERS_VAE_CONFIG),
                    model_id.join(IDEOGRAM46_DIFFUSERS_TE_CONFIG),
                    model_id.join(IDEOGRAM46_DIFFUSERS_TOKENIZER),
                ],
                text_encoders: LocalTextEncoders::default(),
            }));
        }
        Ok(None)
    }

    fn force_cpu_vb(&self) -> Vec<bool> {
        // Keep the Qwen3-VL-8B text encoder on CPU on single-GPU setups so DiT + FLUX.2 VAE fit in ~10 GB VRAM.
        vec![false, false, true]
    }

    fn supports_isq(&self) -> bool {
        true
    }

    fn vb_devices(
        &self,
        primary: &inference_tensor::Device,
        available_devices: &[inference_tensor::Device],
        in_situ_quant: Option<inference_quant::IsqType>,
    ) -> Vec<inference_tensor::Device> {
        if primary.is_cpu() {
            return vec![
                inference_tensor::Device::Cpu,
                inference_tensor::Device::Cpu,
                inference_tensor::Device::Cpu,
            ];
        }
        // On 2+ GPU setups, place FP8 / MXFP4 DiT on the highest compute-capability GPU
        // (e.g. sm_120 Blackwell over sm_86 Ampere) and Qwen3-VL on the other GPU.
        // For INT8-convrot / BF16, keep DiT on `primary` (e.g. sm_86 full-rate IMMA) and TE on secondary.
        let prefers_fp8_fp4_gpu = matches!(
            in_situ_quant,
            Some(inference_quant::IsqType::F8E4M3 | inference_quant::IsqType::MXFP4)
        );
        #[cfg(feature = "cuda")]
        let (dit_dev, te_dev) = if available_devices.len() >= 2 && prefers_fp8_fp4_gpu {
            let mut ranked: Vec<(usize, &inference_tensor::Device)> = available_devices
                .iter()
                .map(|d| {
                    let cc = match d {
                        inference_tensor::Device::Cuda(c) => c.compute_cap(),
                        _ => 0,
                    };
                    (cc, d)
                })
                .collect();
            ranked.sort_by_key(|(cap, _)| std::cmp::Reverse(*cap));
            (ranked[0].1.clone(), ranked[1].1.clone())
        } else if let Some(secondary) = available_devices.iter().find(|d| !d.same_device(primary)) {
            (primary.clone(), secondary.clone())
        } else {
            (primary.clone(), inference_tensor::Device::Cpu)
        };
        #[cfg(not(feature = "cuda"))]
        let (dit_dev, te_dev) = {
            let _ = prefers_fp8_fp4_gpu;
            if let Some(secondary) = available_devices.iter().find(|d| !d.same_device(primary)) {
                (primary.clone(), secondary.clone())
            } else {
                (primary.clone(), inference_tensor::Device::Cpu)
            }
        };

        if !te_dev.is_cpu() {
            tracing::info!(
                "Ideogram 4.6: placing DiT on ({:?}), VAE and Qwen3-VL text encoder on ({:?})",
                dit_dev.location(),
                te_dev.location()
            );
        }
        // a large image's whole decode needs more memory than the DiT leaves on a 16 GB card
        let vae_dev = if te_dev.is_cpu() {
            dit_dev.clone()
        } else {
            te_dev.clone()
        };
        vec![dit_dev, vae_dev, te_dev]
    }

    fn gguf_native_name(&self) -> fn(&str) -> Option<String> {
        |_| None
    }

    fn load(&self, inputs: DiffusionLoad) -> Result<Box<dyn DiffusionModel + Send + Sync>> {
        let DiffusionLoad {
            configs,
            mut vbs,
            in_situ_quant,
            ..
        } = inputs;
        if vbs.len() != 3 {
            anyhow::bail!(
                "Ideogram 4.6 expects 3 weight groups (transformer, vae, text_encoder), got {}",
                vbs.len()
            );
        }
        let (transformer_cfg, vae_cfg, te_cfg, tokenizer_json) = match configs.as_slice() {
            [tokenizer] => (
                ideogram46::TransformerConfig::default(),
                ideogram46::Flux2VaeConfig::default(),
                ideogram46::TextEncoderConfig::default(),
                tokenizer.as_str(),
            ),
            [transformer_cfg, vae_cfg, te_cfg, tokenizer] => (
                ideogram46::TransformerConfig::from_json(transformer_cfg)?,
                ideogram46::Flux2VaeConfig::from_json(vae_cfg)?,
                ideogram46::TextEncoderConfig::from_qwen3vl_json(te_cfg)?,
                tokenizer.as_str(),
            ),
            other => {
                anyhow::bail!(
                    "Ideogram 4.6 expects 1 (ComfyUI) or 4 (Diffusers) config files, got {}",
                    other.len()
                );
            }
        };

        let tokenizer =
            tokenizers::Tokenizer::from_str(tokenizer_json).map_err(anyhow::Error::msg)?;
        let vb_transformer = vbs.remove(0);
        let vb_vae = vbs.remove(0);
        let vb_te = vbs.remove(0);

        let transformer = ideogram46::Ideogram46Transformer::load(
            transformer_cfg,
            in_situ_quant,
            vb_transformer,
        )?;
        let vae = ideogram46::Flux2Vae::load(vae_cfg, vb_vae)?;
        let text_encoder = ideogram46::Ideogram46TextEncoder::load(te_cfg, None, vb_te)?;

        Ok(Box::new(ideogram46::Ideogram46Pipeline::new(
            transformer,
            vae,
            text_encoder,
            tokenizer,
        )))
    }
}

fn ggml_type(name: &str) -> Result<inference_tensor::quantized::GgmlDType> {
    Ok(inference_tensor::quantized::GgmlDType::from_name(name)?)
}

/// Writes the HiDream-O1 checkpoint `model_id` names (a directory or a Hub repo) to `out` as a ComfyUI-GGUF
/// file: its text stack's matrices in the type named `matrices`, each `fragment=type` of `keep` taking precedence.
pub fn write_hidream_gguf(
    model_id: &str,
    revision: Option<String>,
    token_source: &crate::pipeline::TokenSource,
    out: &Path,
    matrices: &str,
    keep: &[String],
) -> Result<crate::GgufWriteSummary> {
    let overrides = keep
        .iter()
        .map(|k| {
            let (fragment, dtype) = k
                .split_once('=')
                .with_context(|| format!("`{k}` is not fragment=type"))?;
            Ok((fragment.to_string(), ggml_type(dtype)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let policy = hidream::gguf_writer::Policy {
        matrices: ggml_type(matrices)?,
        overrides,
    };
    let local = Path::new(model_id);
    let dir = if local.join(hidream::CONFIG_FILE).is_file() {
        local.to_path_buf()
    } else {
        let revision = revision.unwrap_or_else(|| DEFAULT_REVISION.to_string());
        let api = hf::build_api(token_source, false)?.repo(hf_hub::Repo::with_revision(
            model_id.to_string(),
            hf_hub::RepoType::Model,
            revision.clone(),
        ));
        // the loader's own fetch, offline cache included; the hub cache keeps a revision's files in one directory
        HiDreamO1Loader {
            variant: hidream::Variant::Full,
        }
        .get_model_paths(&api, local, &revision)?;
        hf::get_file(&api, local, hidream::CONFIG_FILE, &revision)?
            .parent()
            .context("a snapshot file has a directory")?
            .to_path_buf()
    };
    let chosen = hidream::gguf_writer::write_gguf(&dir, out, &policy)?;
    crate::GgufWriteSummary::of(out, chosen.into_iter().map(|(_, d)| d))
}

#[cfg(test)]
mod tests {
    use super::{DiffusionLoaderType, flux_local_files};

    fn dir_with(files: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for file in files {
            std::fs::write(dir.path().join(file), []).unwrap();
        }
        dir
    }

    #[test]
    fn a_single_file_flux_layout_is_found_with_its_text_encoders() {
        let dir = dir_with(&[
            "flux1-dev-Q8_0.gguf",
            "ae.safetensors",
            "t5-v1_1-xxl-encoder-Q8_0.gguf",
            "clip_l.safetensors",
            "unrelated-model.gguf",
        ]);
        let files = flux_local_files(dir.path()).unwrap().unwrap();
        assert_eq!(files.transformer, dir.path().join("flux1-dev-Q8_0.gguf"));
        assert_eq!(files.ae, dir.path().join("ae.safetensors"));
        assert_eq!(
            files.text_encoders.t5.as_deref(),
            Some(dir.path().join("t5-v1_1-xxl-encoder-Q8_0.gguf").as_path())
        );
        assert_eq!(
            files.text_encoders.clip.as_deref(),
            Some(dir.path().join("clip_l.safetensors").as_path())
        );
    }

    #[test]
    fn a_flux_gguf_layout_needs_the_autoencoder_and_one_transformer() {
        assert!(flux_local_files(dir_with(&["flux1-dev-Q8_0.gguf"]).path()).is_err());
        let two = dir_with(&[
            "flux1-dev-Q8_0.gguf",
            "flux1-schnell-Q4_0.gguf",
            "ae.safetensors",
        ]);
        assert!(flux_local_files(two.path()).is_err());
        assert!(
            flux_local_files(dir_with(&["ae.safetensors"]).path())
                .unwrap()
                .is_none()
        );
        assert!(
            flux_local_files(std::path::Path::new("black-forest-labs/FLUX.1-dev"))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_flux_repo_listing_is_detected() {
        let files = [
            "flux1-dev.safetensors",
            "ae.safetensors",
            "transformer/config.json",
            "vae/config.json",
        ]
        .map(String::from);
        assert!(matches!(
            DiffusionLoaderType::auto_detect_from_files(&files),
            Some(DiffusionLoaderType::Flux)
        ));
        assert!(DiffusionLoaderType::auto_detect_from_files(&files[1..]).is_none());
        let gguf = [
            "flux1-dev-Q8_0.gguf",
            "ae.safetensors",
            "clip_l.safetensors",
        ]
        .map(String::from);
        assert!(matches!(
            DiffusionLoaderType::auto_detect_from_files(&gguf),
            Some(DiffusionLoaderType::Flux)
        ));
        assert!(DiffusionLoaderType::auto_detect_from_files(&gguf[..1]).is_none());
    }

    #[test]
    fn hidream_is_told_from_qwen3_vl_by_its_patch_embedding() {
        let config = r#"{"architectures": ["Qwen3VLForConditionalGeneration"]}"#;
        assert!(DiffusionLoaderType::needs_weight_index(config));
        assert!(!DiffusionLoaderType::needs_weight_index(
            r#"{"architectures": ["Qwen3ForCausalLM"]}"#
        ));
        let hidream = r#"{"weight_map": {"model.x_embedder.proj1.weight": "model-00001-of-00008.safetensors"}}"#;
        let chat = r#"{"weight_map": {"model.language_model.norm.weight": "model.safetensors"}}"#;
        assert_eq!(
            DiffusionLoaderType::auto_detect_from_weight_index(hidream, "org/Pixel-Model"),
            Some(DiffusionLoaderType::HiDreamO1)
        );
        assert_eq!(
            DiffusionLoaderType::auto_detect_from_weight_index(hidream, "/models/Pixel-Model-Dev"),
            Some(DiffusionLoaderType::HiDreamO1Dev)
        );
        assert_eq!(
            DiffusionLoaderType::auto_detect_from_weight_index(
                hidream,
                "/cache/models--org--Pixel-Model-Dev/snapshots/abc123"
            ),
            Some(DiffusionLoaderType::HiDreamO1Dev)
        );
        assert_eq!(
            DiffusionLoaderType::auto_detect_from_weight_index(hidream, "/home/my-dev/Pixel-Model"),
            Some(DiffusionLoaderType::HiDreamO1)
        );
        assert_eq!(
            DiffusionLoaderType::auto_detect_from_weight_index(chat, "org/Chat-Model"),
            None
        );
    }

    #[test]
    fn ideogram46_repo_listings_are_detected() {
        let comfy_both = [
            "diffusion_models/ideogram_4.6_bf16.safetensors",
            "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
            "text_encoders/qwen3vl_8b_bf16.safetensors",
            "vae/flux2-vae.safetensors",
        ]
        .map(String::from);
        assert_eq!(
            DiffusionLoaderType::auto_detect_from_files(&comfy_both),
            Some(DiffusionLoaderType::Ideogram46)
        );

        let comfy_int8_only = [
            "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
            "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            "vae/flux2-vae.safetensors",
        ]
        .map(String::from);
        assert_eq!(
            DiffusionLoaderType::auto_detect_from_files(&comfy_int8_only),
            Some(DiffusionLoaderType::Ideogram46Int8)
        );

        let diffusers = [
            "model_index.json",
            "transformer/config.json",
            "vae/config.json",
            "text_encoder/config.json",
            "tokenizer/tokenizer.json",
        ]
        .map(String::from);
        assert_eq!(
            DiffusionLoaderType::auto_detect_from_files(&diffusers),
            Some(DiffusionLoaderType::Ideogram46)
        );

        let with_second_te = [
            "model_index.json",
            "transformer/config.json",
            "vae/config.json",
            "text_encoder/config.json",
            "text_encoder_2/config.json",
            "tokenizer/tokenizer.json",
        ]
        .map(String::from);
        assert_eq!(
            DiffusionLoaderType::auto_detect_from_files(&with_second_te),
            None
        );
    }
}
