//! Run inference-cli from a full TOML configuration.

use anyhow::Result;
use tracing::info;

use inference_api::{
    Engine, EngineSpec,
    engine::{AdapterSpec, ModelSpec, PagedCacheSpec, RuntimeSpec, SkillsSpec},
    initialize_logging,
};
use inference_server_core::metrics::install_prometheus_recorder;

use crate::args::{
    GlobalOptions, MatformerSelection, PagedAttentionOptions, RuntimeOptions, SandboxOptions,
};
use crate::commands::run::{InteractiveConfig, interactive_mode, require_adapter};
use crate::commands::serve::{
    AgenticInputs, adapter_spec_from_env, agentic_spec, apply_agent_mode,
    convert_to_model_selected, log_agent_runtime, runtime_options_spec, serve_engine, skills_root,
    validate_agent_options,
};
use crate::config::{CliConfig, load_cli_config};

/// Execute the CLI using a TOML configuration file.
pub async fn run_from_config(path: std::path::PathBuf) -> Result<()> {
    initialize_logging();

    let config = load_cli_config(&path)?;

    match config {
        CliConfig::Serve(cfg) => run_serve_config(*cfg).await,
        CliConfig::Run(cfg) => run_run_config(*cfg).await,
    }
}

async fn run_serve_config(cfg: crate::config::ServeConfig) -> Result<()> {
    let crate::config::ServeConfig {
        global,
        mut runtime,
        server,
        paged_attn,
        sandbox,
        models,
        default_model_id,
    } = cfg;

    if server.observability_config().metrics {
        install_prometheus_recorder();
    }
    let global = global.to_global_options()?;
    apply_agent_mode(&mut runtime);
    validate_agent_options(&runtime)?;
    log_agent_runtime(&runtime, server.max_tool_rounds);

    let spec = config_spec(ConfigSpecInputs {
        models: &models,
        default_model_id,
        runtime: &runtime,
        paged_attn,
        sandbox,
        global: &global,
        max_tool_rounds: server.max_tool_rounds,
        tool_dispatch_url: server.tool_dispatch_url.clone(),
        skills_root: Some(skills_root(&runtime)),
        adapters: adapter_spec_from_env(),
        throughput_logging: true,
    })?;
    serve_engine(spec, &server).await
}

async fn run_run_config(cfg: crate::config::RunConfig) -> Result<()> {
    let crate::config::RunConfig {
        global,
        mut runtime,
        paged_attn,
        sandbox,
        models,
        thinking,
        reasoning_effort,
        adapter,
    } = cfg;

    inference_api::engine_chat::resolve_reasoning_controls(thinking, reasoning_effort)?;

    let global = global.to_global_options()?;
    apply_agent_mode(&mut runtime);
    validate_agent_options(&runtime)?;
    log_agent_runtime(&runtime, None);
    let spec = config_spec(ConfigSpecInputs {
        models: &models,
        default_model_id: None,
        runtime: &runtime,
        paged_attn,
        sandbox,
        global: &global,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        skills_root: None,
        adapters: Default::default(),
        throughput_logging: false,
    })?;
    let engine = Engine::load(spec).await?;
    if let Some(alias) = adapter.as_deref() {
        require_adapter(&engine, alias).await?;
    }

    #[cfg(feature = "code-execution")]
    let do_code_exec = runtime.enable_code_execution;
    #[cfg(not(feature = "code-execution"))]
    let do_code_exec = false;
    #[cfg(feature = "code-execution")]
    let do_shell = runtime.enable_shell;
    #[cfg(not(feature = "code-execution"))]
    let do_shell = false;

    info!("Model(s) loaded, starting interactive mode...");

    interactive_mode(
        &engine,
        InteractiveConfig {
            do_search: runtime.enable_search,
            do_code_exec,
            do_shell,
            agent_permission: runtime.code_exec_permission.into(),
            enable_thinking: thinking,
            reasoning_effort,
            adapter,
            seed: global.seed,
        },
    )
    .await;

    Ok(())
}

fn build_model_specs(
    models: &[crate::config::ModelEntry],
    runtime: &RuntimeOptions,
) -> Result<(Vec<ModelSpec>, Option<&'static str>)> {
    let device = crate::config::models_device(models)?;
    let cpu = device == Some("cpu");

    let mut specs = Vec::new();
    for entry in models {
        let mut model_type = entry.to_model_type(cpu);
        let matformer = MatformerSelection {
            config_path: entry
                .matformer_config_path
                .clone()
                .or_else(|| runtime.matformer_config_path.clone()),
            slice_name: entry
                .matformer_slice_name
                .clone()
                .or_else(|| runtime.matformer_slice_name.clone()),
        };
        crate::commands::serve::normalize_quant_flags(&mut model_type)?;
        let model = convert_to_model_selected(&model_type, &matformer)?;
        specs.push(ModelSpec {
            model,
            // a lazy model is named before it loads: by the id it is configured with
            model_id: entry.lazy.then(|| entry.model_id.clone()),
            chat_template: entry
                .chat_template
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
            jinja_explicit: entry
                .jinja_explicit
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
            max_model_len: entry.max_model_len,
            residual_activations: entry.residual_activations,
            hf_config_overrides: entry.hf_overrides.clone(),
            device_layers: entry.device.device_layers.clone(),
            isq: crate::commands::serve::extract_isq_setting(&model_type),
            encoder_cache_memory_bytes: crate::commands::serve::extract_encoder_cache_memory_bytes(
                &model_type,
            )?,
            hf_revision: None,
            paged_context_len: None,
            paged_cache_type: None,
            paged_cache_layers: None,
            paged_kv_on_host: None,
            max_seqs: entry.max_seqs,
            mtp: None,
            lazy: entry.lazy,
            pinned: entry.pinned,
            control_vectors: None,
            recipe_vision: None,
        });
    }
    Ok((specs, device))
}

/// What a TOML config describes, before its models are resolved.
struct ConfigSpecInputs<'a> {
    models: &'a [crate::config::ModelEntry],
    default_model_id: Option<String>,
    runtime: &'a RuntimeOptions,
    paged_attn: PagedAttentionOptions,
    sandbox: SandboxOptions,
    global: &'a GlobalOptions,
    max_tool_rounds: Option<usize>,
    tool_dispatch_url: Option<String>,
    skills_root: Option<std::path::PathBuf>,
    adapters: AdapterSpec,
    throughput_logging: bool,
}

/// The engine a TOML config loads: every model it lists, sharing its runtime settings.
fn config_spec(inputs: ConfigSpecInputs<'_>) -> Result<EngineSpec> {
    let (models, device) = build_model_specs(inputs.models, inputs.runtime)?;
    let (
        paged_attn,
        memory_mb,
        memory_fraction,
        context_len,
        block_size,
        cache_type,
        cache_layers,
        kv_on_host,
    ) = inputs.paged_attn.into_builder_flags();
    let base = RuntimeSpec {
        device: device.map(str::to_string),
        seed: inputs.global.seed,
        token_source: Some(inputs.global.token_source.to_string()),
        log: inputs.global.log.clone(),
        paged_attn,
        paged_cache: PagedCacheSpec {
            context_len,
            memory_mb,
            memory_fraction,
            block_size,
            cache_type,
            cache_layers,
            kv_on_host,
        },
        ..Default::default()
    };
    Ok(EngineSpec {
        models,
        default_model_id: inputs.default_model_id,
        runtime: runtime_options_spec(inputs.runtime, base, inputs.throughput_logging)?,
        agentic: agentic_spec(AgenticInputs {
            runtime: inputs.runtime,
            sandbox: inputs.sandbox,
            max_tool_rounds: inputs.max_tool_rounds,
            tool_dispatch_url: inputs.tool_dispatch_url,
        })?,
        adapters: inputs.adapters,
        skills: SkillsSpec {
            root: inputs.skills_root,
        },
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use inference_api::engine::{AutoDeviceMapParams, ModelSelected};

    use super::*;

    #[test]
    fn a_model_without_device_or_format_tables_gets_the_cli_defaults() {
        let input = r#"
command = "serve"

[[models]]
model_id = "org/model"
"#;
        let CliConfig::Serve(config) = toml::from_str(input).unwrap() else {
            unreachable!()
        };
        let (models, _) = build_model_specs(&config.models, &config.runtime).unwrap();
        let ModelSelected::Run {
            max_seq_len,
            max_batch_size,
            ..
        } = models[0].model
        else {
            panic!("expected an auto-detected model")
        };
        assert_eq!(
            (max_seq_len, max_batch_size),
            (
                AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
                AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE
            )
        );
        assert_eq!(config.models[0].format.gqa, 1);
    }

    #[test]
    fn a_config_runs_its_models_on_the_device_they_all_name() {
        let config = |devices: [&str; 2]| {
            let input = format!(
                r#"
command = "serve"

[[models]]
model_id = "org/asr"
[models.device]
{}

[[models]]
model_id = "org/diarizer"
[models.device]
{}
"#,
                devices[0], devices[1]
            );
            let CliConfig::Serve(config) = toml::from_str(&input).unwrap() else {
                unreachable!()
            };
            build_model_specs(&config.models, &config.runtime).map(|(_, device)| device)
        };
        assert_eq!(
            config(["vulkan = true", "vulkan = true"]).unwrap(),
            Some(crate::commands::serve::VULKAN_DEVICE)
        );
        assert_eq!(
            config(["vulkan = true", ""]).unwrap(),
            Some(crate::commands::serve::VULKAN_DEVICE)
        );
        assert_eq!(config(["cpu = true", ""]).unwrap(), Some("cpu"));
        assert_eq!(config(["", ""]).unwrap(), None);
        assert!(config(["vulkan = true", "vulkan = false"]).is_err());
        assert!(config(["vulkan = true", "cpu = true"]).is_err());
    }

    #[tokio::test]
    async fn from_config_infers_gguf_for_an_exact_file() {
        let root = std::env::temp_dir().join(format!("inference-gguf-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("model.gguf"), []).unwrap();
        fs::write(root.join("mmproj-BF16.gguf"), []).unwrap();
        let input = format!(
            r#"
command = "run"

[[models]]
model_id = "{}"

[models.format]
quantized_file = "model.gguf"
mmproj = "mmproj-BF16.gguf"
"#,
            root.display()
        );
        let config: CliConfig = toml::from_str(&input).unwrap();
        let CliConfig::Run(config) = config else {
            unreachable!()
        };

        let (models, device) = build_model_specs(&config.models, &config.runtime).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(device, None);

        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn from_config_accepts_dynamic_lora_for_text_gguf() {
        let root = std::env::temp_dir().join(format!("inference-gguf-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("model-Q4_K_M.gguf"), []).unwrap();
        let input = format!(
            r#"
command = "serve"

[[models]]
model_id = "{}"

[models.format]
quantized_file = "model-Q4_K_M.gguf"

[models.adapter]
lora = [
  {{ alias = "code", source = "org/code-lora" }},
]
"#,
            root.display()
        );
        let config: CliConfig = toml::from_str(&input).unwrap();
        let CliConfig::Serve(config) = config else {
            unreachable!()
        };
        assert!(config.models[0].adapter.dynamic_lora_enabled());

        let (models, device) = build_model_specs(&config.models, &config.runtime).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(device, None);

        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn a_config_serves_each_of_its_models_with_their_own_settings() {
        let dirs = [0, 1].map(|_| {
            let dir =
                std::env::temp_dir().join(format!("inference-config-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&dir).unwrap();
            dir
        });
        let input = format!(
            r#"
command = "serve"
default_model_id = "second"

[paged_attn]
mode = "off"
block_size = 32

[[models]]
model_id = "{}"
chat_template = "first.jinja"

[[models]]
model_id = "{}"
"#,
            dirs[0].display(),
            dirs[1].display(),
        );
        let CliConfig::Serve(config) = toml::from_str(&input).unwrap() else {
            unreachable!()
        };
        let global = config.global.to_global_options().unwrap();
        let spec = config_spec(ConfigSpecInputs {
            models: &config.models,
            default_model_id: Some("second".to_string()),
            runtime: &config.runtime,
            paged_attn: config.paged_attn,
            sandbox: config.sandbox,
            global: &global,
            max_tool_rounds: None,
            tool_dispatch_url: None,
            skills_root: None,
            adapters: Default::default(),
            throughput_logging: true,
        })
        .unwrap();
        assert!(spec.model.is_none());
        assert_eq!(spec.models.len(), 2);
        assert_eq!(spec.models[0].chat_template.as_deref(), Some("first.jinja"));
        assert!(spec.models[1].chat_template.is_none());
        assert_eq!(spec.default_model_id.as_deref(), Some("second"));
        assert_eq!(
            (spec.runtime.paged_attn, spec.runtime.paged_cache.block_size),
            (Some(false), Some(32))
        );
        for dir in dirs {
            fs::remove_dir_all(dir).unwrap();
        }
    }
}
