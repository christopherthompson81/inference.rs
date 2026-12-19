use std::{
    fs,
    path::{Path, PathBuf},
};

use hf_hub::{Repo, RepoType, api::sync::ApiRepo};
use inference_tensor::{DType, Device};

use crate::{
    paged_attention::PagedAttentionConfig,
    pipeline::{
        TokenSource,
        hf::{build_api, get_file, list_repo_files, try_get_file},
    },
    utils::normal::TryIntoDType,
};

pub use inference_nn::speculative::config::*;

/// The assistant checkpoint directory, downloading a hub id's config and weights first.
pub fn resolve_mtp_path(config: &MtpConfig) -> inference_tensor::Result<PathBuf> {
    let Some(model) = &config.model else {
        return config.resolve_path();
    };
    let path = PathBuf::from(model);
    if path.exists() || model.starts_with('.') || model.starts_with('/') {
        Ok(path)
    } else {
        resolve_hf_mtp_path(model)
    }
}

/// Swap an MTP assistant hub id for its local snapshot, so model code only ever sees a directory.
pub fn resolve_speculative_model(
    config: SpeculativeConfig,
) -> inference_tensor::Result<SpeculativeConfig> {
    match config {
        SpeculativeConfig::Mtp(mut mtp) if mtp.model.is_some() => {
            mtp.model = Some(resolve_mtp_path(&mtp)?.to_string_lossy().into_owned());
            Ok(SpeculativeConfig::Mtp(mtp))
        }
        other => Ok(other),
    }
}

const PICKLE_EXTENSIONS: &[&str] = &["bin", "pt", "pth"];

/// Returns a conservative runtime weight footprint for an external assistant checkpoint.
pub fn external_weight_size_in_bytes(
    config: &MtpConfig,
    target_dtype: DType,
) -> inference_tensor::Result<usize> {
    if config.is_builtin() {
        return Ok(0);
    }
    let path = resolve_mtp_path(config)?;
    // a single-file drafter (an EAGLE-3 GGUF) loads as it is stored
    if path.is_file() {
        let bytes = fs::metadata(&path)
            .map_err(inference_tensor::Error::wrap)?
            .len();
        return Ok(usize::try_from(bytes).unwrap_or(usize::MAX));
    }
    let files = fs::read_dir(&path)
        .map_err(|err| {
            inference_tensor::Error::msg(format!("failed to list {}: {err}", path.display()))
        })?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .collect::<Vec<_>>();
    let with_extension = |extensions: &[&str]| {
        let mut paths = files
            .iter()
            .filter(|path| {
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| extensions.contains(&ext))
            })
            .cloned()
            .collect::<Vec<_>>();
        paths.sort();
        paths
    };
    #[cfg_attr(not(feature = "drafters"), allow(unused_mut))]
    let mut weight_paths = with_extension(&["safetensors"]);
    #[cfg(feature = "drafters")]
    if let Some(dflash) = super::dflash::peek_config(&MtpConfig {
        model: Some(path.to_string_lossy().into_owned()),
        ..config.clone()
    })? {
        weight_paths.retain(|path| dflash.reads_weight_file(path));
    }
    // a pickled drafter (some EAGLE-3 checkpoints) reserves its size on disk
    let pickled = || -> Option<usize> {
        let bytes = with_extension(PICKLE_EXTENSIONS)
            .iter()
            .filter_map(|path| fs::metadata(path).ok())
            .map(|meta| usize::try_from(meta.len()).unwrap_or(usize::MAX))
            .fold(0usize, usize::saturating_add);
        (bytes > 0).then_some(bytes)
    };
    let bytes = crate::pipeline::checkpoint_runtime_size(&weight_paths, target_dtype)
        .map_err(inference_tensor::Error::msg)?
        .or_else(pickled)
        .ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "MTP model directory {} has no safetensors or pickle weights",
                path.display()
            ))
        })?;
    // the drafter quantizes each projection as it loads, so a set weight type is what stays resident; what it keeps
    // at the model dtype (DSpine's code bridge) stays whole
    let Some(isq) = config.drafter_isq else {
        return Ok(bytes);
    };
    #[cfg(feature = "drafters")]
    let kept = match super::dflash::peek_config(&MtpConfig {
        model: Some(path.to_string_lossy().into_owned()),
        ..config.clone()
    })? {
        Some(dflash) => {
            crate::pipeline::checkpoint_runtime_size_where(&weight_paths, target_dtype, |name| {
                dflash.stays_unquantized(name)
            })
            .map_err(inference_tensor::Error::msg)?
            .unwrap_or(0)
        }
        None => 0,
    };
    #[cfg(not(feature = "drafters"))]
    let kept = 0;
    Ok(kept + (bytes - kept) / isq.pack_factor(target_dtype))
}

/// Adds an external assistant's runtime weight footprint to a paged-cache memory reservation.
pub fn reserve_external_mtp_memory(
    cache_config: Option<PagedAttentionConfig>,
    mtp_config: Option<&MtpConfig>,
    dtype: &dyn TryIntoDType,
    device: &Device,
) -> anyhow::Result<Option<PagedAttentionConfig>> {
    reserve_external_mtp_memory_with_runtime(
        cache_config,
        mtp_config,
        MtpRuntimeConfig::default(),
        dtype,
        device,
    )
}

#[doc(hidden)]
pub fn reserve_external_mtp_memory_with_runtime(
    cache_config: Option<PagedAttentionConfig>,
    mtp_config: Option<&MtpConfig>,
    runtime: MtpRuntimeConfig,
    dtype: &dyn TryIntoDType,
    device: &Device,
) -> anyhow::Result<Option<PagedAttentionConfig>> {
    #[cfg(not(all(feature = "cuda", feature = "drafters", target_family = "unix")))]
    let _ = runtime;
    let Some(cache_config) = cache_config else {
        return Ok(None);
    };
    let Some(mtp_config) = mtp_config else {
        return Ok(Some(cache_config));
    };
    // a built-in head's verify graphs hold the target's extra rows as an external drafter's do
    if mtp_config.is_builtin() {
        let drafts = mtp_config
            .n_predict
            .unwrap_or(inference_nn::decoder::DEFAULT_MTP_N_PREDICT);
        return Ok(Some(
            cache_config
                .with_speculative_query_rows(drafts + 1)
                .with_speculative_auto_depth(mtp_config.auto_depth),
        ));
    }
    let dtype = dtype.try_into_dtype(&[device])?;
    #[cfg_attr(
        not(any(feature = "drafters", all(feature = "cuda", target_family = "unix"))),
        allow(unused_mut)
    )]
    let mut cache_config = cache_config;
    // an EAGLE-3 drafter's one layer keeps its K/V in the target's blocks, beside the target's layers
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    if device.is_cuda()
        && let Some(eagle3) =
            inference_nn::decoder::Eagle3Config::peek(&resolve_mtp_path(mtp_config)?)?
    {
        cache_config = cache_config.with_auxiliary_layers(eagle3.auxiliary_layers());
        // a recurrent target rolls a rejected tail back from per-draft checkpoints
        let drafts = mtp_config.n_predict.unwrap_or(eagle3.n_predict());
        cache_config = cache_config
            .with_recurrent_checkpoint_lanes(drafts + 1)?
            .with_speculative_query_rows(drafts + 1);
    }
    #[cfg_attr(not(feature = "drafters"), allow(unused_mut))]
    let mut drafter_runtime = 0usize;
    #[cfg_attr(not(feature = "drafters"), allow(unused_mut))]
    let mut drafter_host = 0usize;
    #[cfg(feature = "drafters")]
    let local_mtp = MtpConfig {
        model: Some(resolve_mtp_path(mtp_config)?.to_string_lossy().into_owned()),
        ..mtp_config.clone()
    };
    #[cfg(feature = "drafters")]
    if let Some(dflash_config) = super::dflash::peek_config(&local_mtp)? {
        // a tree's nodes spread over the block's positions, so it may hold more than one chain's drafts
        let max_drafts = if mtp_config.draft_tree {
            inference_nn::speculative::MAX_TREE_NODES
        } else {
            dflash_config.max_drafts()
        };
        let drafts = mtp_config
            .n_predict
            .unwrap_or(max_drafts.min(super::dflash::DEFAULT_MAX_DRAFTS));
        if drafts == 0 || drafts > max_drafts {
            anyhow::bail!(
                "requested {drafts} draft tokens but this DFlash drafter supports 1..={max_drafts}"
            );
        }
        cache_config = cache_config
            .with_recurrent_checkpoint_lanes(drafts + 1)?
            .with_speculative_query_rows(drafts + 1)
            .with_speculative_auto_depth(mtp_config.auto_depth);
        cache_config.recurrent_checkpoint_lanes_auto = mtp_config.n_predict.is_none();
        // a prompt step's taps and the drafter's prefill over them: packed prefill fills the scheduler's batched tokens
        // whatever the per-sequence chunk
        drafter_runtime = dflash_config.runtime_bytes(dtype, device).saturating_add(
            dflash_config.prompt_bytes_per_token(dtype)?
                * crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS,
        );
        drafter_host = dflash_config.host_bytes(dtype, device);
        // a full-attention drafter keeps its context in the target's blocks, which only the CUDA kernels read
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if device.is_cuda()
            && let Some(layers) = dflash_config.auxiliary_paged_layers()
        {
            cache_config = cache_config.with_auxiliary_layers(layers);
        }
    }
    let bytes = external_weight_size_in_bytes(mtp_config, dtype)?
        .saturating_sub(drafter_host)
        .checked_add(drafter_runtime)
        .ok_or_else(|| anyhow::anyhow!("external MTP memory reservation overflow"))?;
    let cache_config = cache_config.with_base_device_memory_reservation(bytes)?;
    // the windows follow the sequences the recurrent pool fits; one sequence's are reserved with the weights
    #[cfg(all(feature = "cuda", feature = "drafters", target_family = "unix"))]
    if device.is_cuda() && cache_config.serving_capacity.is_some() {
        let bytes_per_window = super::dflash::windowed_kv_cache_size_in_bytes(
            &local_mtp,
            1,
            0,
            crate::paged_attention::DEFAULT_PAGED_ATTENTION_BLOCK_SIZE,
        )?;
        if bytes_per_window > 0 {
            let mut windows = inference_nn::paged_attention::DrafterWindows {
                bytes_per_window,
                prefix_cache_capacity: runtime.prefix_cache_capacity(),
                reserved_bytes: 0,
            };
            windows.reserved_bytes = windows.bytes(
                1,
                crate::kv_cache::recurrent_pool_capacity(1, cache_config.recurrent_snapshot_slots),
            );
            return Ok(Some(cache_config.with_drafter_windows(windows)?));
        }
    }
    Ok(Some(cache_config))
}

fn build_hf_api(id: &str, revision: &str) -> inference_tensor::Result<ApiRepo> {
    let api = build_api(&TokenSource::CacheToken, true).map_err(inference_tensor::Error::msg)?;
    Ok(api.repo(Repo::with_revision(
        id.to_string(),
        RepoType::Model,
        revision.to_string(),
    )))
}

fn resolve_hf_mtp_path(id: &str) -> inference_tensor::Result<PathBuf> {
    let revision = "main";
    let api = build_hf_api(id, revision)?;
    let model_id = Path::new(id);

    let config_path =
        get_file(&api, model_id, "config.json", revision).map_err(inference_tensor::Error::msg)?;
    let files =
        list_repo_files(&api, model_id, true, revision).map_err(inference_tensor::Error::msg)?;
    let mut weight_files = files
        .iter()
        .filter(|file| file.ends_with(".safetensors"))
        .cloned()
        .collect::<Vec<_>>();
    weight_files.sort();
    if weight_files.is_empty() {
        inference_tensor::bail!("MTP model `{id}` does not contain safetensors weights");
    }
    for file in weight_files {
        get_file(&api, model_id, &file, revision).map_err(inference_tensor::Error::msg)?;
    }

    try_get_file(&api, model_id, "generation_config.json", revision)
        .map_err(|err| inference_tensor::Error::Msg(err.to_string()))?;

    config_path.parent().map(Path::to_path_buf).ok_or_else(|| {
        inference_tensor::Error::Msg(format!("config path has no parent: {config_path:?}"))
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use safetensors::{serialize_to_file, tensor::Dtype as SafeDtype, tensor::TensorView};
    use tempfile::{TempDir, tempdir};

    use super::*;

    fn external_checkpoint(config: &str) -> anyhow::Result<TempDir> {
        let dir = tempdir()?;
        let data = vec![0u8; 8];
        serialize_to_file(
            HashMap::from([(
                "layers.0.weight",
                TensorView::new(SafeDtype::BF16, vec![4], &data)?,
            )]),
            None,
            &dir.path().join("model.safetensors"),
        )?;
        fs::write(dir.path().join("config.json"), config)?;
        Ok(dir)
    }

    #[test]
    fn external_weight_size_uses_runtime_dtype() -> anyhow::Result<()> {
        let dir = external_checkpoint(r#"{"architectures":["GenericMtpModel"]}"#)?;
        let config = MtpConfig::new(dir.path().to_string_lossy().into_owned(), None);

        assert_eq!(external_weight_size_in_bytes(&config, DType::F32)?, 16);
        let cache_config = crate::PagedAttentionConfig::new(
            None,
            crate::MemoryGpuConfig::Utilization(0.9),
            crate::PagedCacheType::Auto,
        )?
        .with_base_device_memory_reservation(usize::MAX - 16)?;
        let cache_config = reserve_external_mtp_memory(
            Some(cache_config),
            Some(&config),
            &DType::F32,
            &Device::Cpu,
        )?
        .expect("cache config missing");
        assert_eq!(cache_config.recurrent_checkpoint_lanes, 1);
        assert!(!cache_config.recurrent_checkpoint_lanes_auto);
        let error = reserve_external_mtp_memory(
            Some(cache_config),
            Some(&config),
            &DType::F32,
            &Device::Cpu,
        )
        .expect_err("adding the checkpoint twice should overflow");
        assert!(
            error
                .to_string()
                .contains("paged attention device memory reservation overflow")
        );
        Ok(())
    }

    #[test]
    fn builtin_mtp_sizes_its_verify_rows() -> anyhow::Result<()> {
        let base = crate::PagedAttentionConfig::new(
            None,
            crate::MemoryGpuConfig::Utilization(0.9),
            crate::PagedCacheType::Auto,
        )?;
        let rows = |n_predict| -> anyhow::Result<usize> {
            let config = MtpConfig::builtin(n_predict);
            Ok(
                reserve_external_mtp_memory(Some(base), Some(&config), &DType::F32, &Device::Cpu)?
                    .expect("cache config missing")
                    .speculative_query_rows,
            )
        };
        assert_eq!(rows(Some(3))?, 4);
        assert_eq!(
            rows(None)?,
            inference_nn::decoder::DEFAULT_MTP_N_PREDICT + 1
        );
        Ok(())
    }

    #[test]
    #[cfg(feature = "drafters")]
    fn external_dflash_records_auto_and_explicit_checkpoint_depth() -> anyhow::Result<()> {
        let dir = external_checkpoint(
            r#"{
                "architectures": ["DFlashDraftModel"],
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "num_target_layers": 4,
                "block_size": 8
            }"#,
        )?;
        let base = crate::PagedAttentionConfig::new(
            None,
            crate::MemoryGpuConfig::Utilization(0.9),
            crate::PagedCacheType::Auto,
        )?;

        let auto = MtpConfig::new(dir.path().to_string_lossy().into_owned(), None);
        let auto = reserve_external_mtp_memory(Some(base), Some(&auto), &DType::F32, &Device::Cpu)?
            .expect("cache config missing");
        assert_eq!(auto.recurrent_checkpoint_lanes, 8);
        assert!(auto.recurrent_checkpoint_lanes_auto);

        let explicit = MtpConfig::new(dir.path().to_string_lossy().into_owned(), Some(3));
        let explicit =
            reserve_external_mtp_memory(Some(base), Some(&explicit), &DType::F32, &Device::Cpu)?
                .expect("cache config missing");
        assert_eq!(explicit.recurrent_checkpoint_lanes, 4);
        assert!(!explicit.recurrent_checkpoint_lanes_auto);
        Ok(())
    }
}
