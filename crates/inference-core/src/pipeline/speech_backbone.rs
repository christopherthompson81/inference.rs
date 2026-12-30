//! The language model a speech model is built on, loaded and planned as it is when it runs alone.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use inference_gguf::normal_bindings::build_normal_bindings;
use inference_gguf::normal_config::synthesize_normal_config;
use inference_gguf::normal_registry::{CanonicalGgufArchitecture, schema_for};
use inference_gguf::{GgufTokenizerConversion, convert_gguf_metadata_to_hf_tokenizer};
use inference_nn::loaders::NormalLoaderType;
use inference_nn::model::BackboneReader;
use inference_quant::{GgufArchive, GgufWeightSource};
use inference_tensor::{DType, Device};
use tokenizers::Tokenizer;

use super::loaders::{NormalLoaderTypeExt, stamp_qk_rope_layout};
use super::loading::{
    LoadSessionInputs, LoadSettings, ModelLoadInputs, PreparedSource, load_model, open_load_session,
};
use super::{AdapterPaths, IsqOrganization, LocalModelPaths};
use crate::DeviceMapSetting;
use crate::device_map::AutoDeviceMapParams;

pub(super) struct BackboneLoad<'a> {
    pub gguf: &'a Path,
    /// The longest a sequence gets.
    pub positions: usize,
    /// What the speech model takes of the GPU while it runs, beyond what it has loaded.
    pub beside_bytes: usize,
    pub dtype: DType,
    pub device: &'a Device,
    pub silent: bool,
    pub embeddings_on_host: bool,
    pub moe_expert_cache: Option<usize>,
}

/// A Qwen3.5-MoE GGUF, its experts in host memory when they do not fit.
pub(super) fn load(load: BackboneLoad<'_>) -> Result<(BackboneReader, Tokenizer)> {
    let kind = NormalLoaderType::Qwen3_5Moe;
    let architecture = CanonicalGgufArchitecture::Qwen35Moe;
    let archive = Arc::new(GgufArchive::open_file(load.gguf)?);
    let names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let config = synthesize_normal_config(&kind, archive.metadata(), &names)?;
    let rope_pairing = schema_for(architecture).rope_pairing;
    let config = stamp_qk_rope_layout(&config, rope_pairing)?;
    let bindings = build_normal_bindings(&archive, &kind, architecture)?;
    let GgufTokenizerConversion {
        tokenizer,
        bos,
        eos,
        unk,
        ..
    } = convert_gguf_metadata_to_hf_tokenizer(archive.metadata())?;
    let weights = GgufWeightSource::new(archive, &bindings, load.dtype)?;
    let weights = Arc::new(weights.with_device(load.device.clone()));
    let loader = kind.loader()?;
    let positions = loader.model_config(&config)?.max_seq_len();
    let positions = positions.min(load.positions);
    let config = loader
        .runtime_config(&config, Some(positions))?
        .into_owned();
    let files = vec![load.gguf.to_path_buf()];
    let source = PreparedSource {
        general_name: None,
        config: config.clone(),
        weights: weights.sharded_var_builder(Device::Cpu),
        tokenizer: tokenizer.clone(),
        generation_config: None,
        chat_template: None,
        bos_token: bos,
        eos_token: eos,
        unk_token: unk,
        processor_config: None,
        preprocessor_config: None,
        source_weight_files: files.clone(),
        rope_pairing,
        label_decision: None,
        switch: None,
        overlays: Default::default(),
    };
    let paths = LocalModelPaths {
        tokenizer_filename: PathBuf::new(),
        config_filename: PathBuf::new(),
        template_filename: None,
        filenames: files,
        adapter_paths: AdapterPaths::None,
        gen_conf: None,
        preprocessor_config: None,
        video_preprocessor_config: None,
        processor_config: None,
        chat_template_json_filename: None,
        companion_config: None,
        alignment_tokenizer: None,
        audio_codec_config: None,
        prompt_encoder: None,
    };
    let mut unpaged = None;
    let (session, mapper) = open_load_session(
        LoadSessionInputs {
            mapped: &*loader,
            isq: &*loader,
            config: &config,
            settings: LoadSettings {
                topology: None,
                organization: IsqOrganization::Default,
                write_uqff: None,
                from_uqff: false,
                has_imatrix: false,
                has_calibration: false,
                calibrated_write: false,
            },
            paths: &paths,
            device: load.device,
            dtype: &load.dtype,
            mapper: DeviceMapSetting::Auto(AutoDeviceMapParams::Text {
                max_seq_len: positions,
                max_batch_size: 1,
            }),
            in_situ_quant: None,
            uqff_files: None,
            prepared: Some(&source),
            has_lora: false,
            matformer: None,
            matformer_sizing: false,
            non_mapped_unpacked: false,
            auto_device_map_params: None,
            weight_target: "language model",
            embeddings_on_host: load.embeddings_on_host,
            moe_expert_cache: load.moe_expert_cache,
            beside_bytes: load.beside_bytes,
        },
        &mut unpaged,
    )?;
    let (model, ..) = load_model(
        &*loader,
        &session,
        mapper,
        ModelLoadInputs {
            config: &config,
            paths: &paths,
            silent: load.silent,
            organization: IsqOrganization::Default,
            from_uqff: false,
            write_uqff: false,
            prepared: Some(&source),
            lora: None,
        },
    )?;
    Ok((BackboneReader::new(model)?, tokenizer))
}
