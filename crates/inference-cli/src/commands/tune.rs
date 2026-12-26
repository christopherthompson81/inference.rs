use std::path::PathBuf;

use anyhow::Result;
use comfy_table::{Cell, Color, ContentArrangement, Table, presets::UTF8_FULL};

use inference_api::{
    engine::{ModelSelected, named_device},
    system::{AutoTuneRequest, FitStatus, QualityTier, auto_tune, default_tune_device},
};
use inference_tensor::Device;

use crate::args::{AdapterOptions, GlobalOptions, MatformerSelection, ModelType, TuneProfileArg};

use super::serve::{
    convert_to_model_selected, device_options, device_spec, extract_device_settings,
    extract_isq_setting, extract_quant_flag, normalize_quant_flags,
};

pub async fn run_tune(
    mut model_type: ModelType,
    global: GlobalOptions,
    profile: TuneProfileArg,
    json: bool,
    emit_config: Option<PathBuf>,
) -> Result<()> {
    validate_adapter_options(&model_type)?;
    normalize_quant_flags(&mut model_type)?;
    let model_selected = convert_to_model_selected(&model_type, &MatformerSelection::default())?;
    let requested = match extract_quant_flag(&model_type) {
        Some(v) if v.trim().eq_ignore_ascii_case("auto") => {
            anyhow::bail!("`--quant auto` is meaningless for `tune`; tune is the recommender")
        }
        Some(v) => Some(v),
        None => extract_isq_setting(&model_type),
    };
    let device = tune_device(&model_type)?;
    let requested_isq = requested
        .as_deref()
        .map(|s| {
            inference_api::engine::parse_isq_value(s, Some(&device))
                .map_err(|err| anyhow::anyhow!("Invalid quantization value: {err}"))
        })
        .transpose()?;

    let request = AutoTuneRequest {
        model: model_selected.clone(),
        token_source: global.token_source,
        hf_revision: None,
        device,
        profile: profile.into(),
        requested_isq,
    };

    let result = auto_tune(request)?;

    if let Some(ref path) = emit_config {
        let toml = emit_toml_config(&model_type, &model_selected, &result)?;
        std::fs::write(path, toml)?;
        println!("Wrote config to {}", path.display());
    }

    if json {
        let out = serde_json::to_string_pretty(&result)?;
        println!("{out}");
        return Ok(());
    }

    // Header
    println!();
    println!("Tuning Analysis");
    println!("===============");
    println!();
    println!("Model: {}", result.model_id);
    println!("Profile: {:?}", result.profile);
    println!("Backend: {}", result.backend);
    if result.total_vram_bytes > 0 {
        println!("Total VRAM: {:.1} GB", result.total_vram_bytes as f64 / 1e9);
    }
    println!();

    // Notes
    if !result.notes.is_empty() {
        for note in &result.notes {
            println!("[INFO] {note}");
        }
        println!();
    }

    // Analysis Matrix Table
    println!("Quantization Options");
    println!("--------------------");

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec![
            Cell::new("Quant"),
            Cell::new("Est. Size"),
            Cell::new("VRAM %"),
            Cell::new("Context Room"),
            Cell::new("Quality"),
            Cell::new("Status"),
        ]);

    for candidate in &result.candidates {
        let size_str = format!("{:.2} GB", candidate.estimated_size_bytes as f64 / 1e9);
        let vram_pct = format!("{:.0}%", candidate.vram_usage_percent * 100.0);
        let context_str = {
            let base = if candidate.max_context_tokens >= 1000 {
                format!("{}k", candidate.max_context_tokens / 1000)
            } else {
                format!("{}", candidate.max_context_tokens)
            };
            if candidate.context_is_model_max {
                format!("{base} (max)")
            } else {
                base
            }
        };

        let quality_str = match candidate.quality {
            QualityTier::Baseline => "Baseline",
            QualityTier::NearLossless => "Near-lossless",
            QualityTier::Good => "Good",
            QualityTier::Acceptable => "Acceptable",
            QualityTier::Degraded => "Degraded",
        };

        let (status_str, status_color) = match candidate.fit_status {
            FitStatus::Fits if candidate.recommended => ("🚀 Recommended", Color::Green),
            FitStatus::Fits => ("✅ Fits", Color::Green),
            FitStatus::Hybrid if candidate.recommended => {
                ("🚀 Recommended (Hybrid)", Color::Yellow)
            }
            FitStatus::Hybrid => ("⚠️ Hybrid", Color::Yellow),
            FitStatus::TooLarge => ("❌ Too Large", Color::Red),
        };

        table.add_row(vec![
            Cell::new(&candidate.isq_name),
            Cell::new(&size_str),
            Cell::new(&vram_pct),
            Cell::new(&context_str),
            Cell::new(quality_str),
            Cell::new(status_str).fg(status_color),
        ]);
    }

    println!("{table}");
    println!();

    // Warnings
    if !result.warnings.is_empty() {
        println!();
        for warning in &result.warnings {
            println!("[WARN] {warning}");
        }
    }

    // Recommended command
    println!();
    println!("Recommended Command");
    println!("-------------------");
    if let Some(ref path) = emit_config {
        println!("  inference from-config --file {}", path.display());
        println!();
        println!("Or equivalently:");
    }
    println!("  {}", result.recommended_command);
    println!();

    if let Some(mode) = &result.paged_attn_mode
        && mode != "off"
    {
        println!("[INFO] PagedAttention is available (mode: {mode})");
    }

    Ok(())
}

fn tune_device(model_type: &ModelType) -> Result<Device> {
    let (cpu, _device_layers) = extract_device_settings(model_type);
    match device_spec(model_type, cpu) {
        Some(device) => named_device(Some(&device)),
        None => Ok(default_tune_device()),
    }
}

fn validate_adapter_options(model_type: &ModelType) -> Result<()> {
    match model_type {
        ModelType::Auto { adapter, .. } | ModelType::Text { adapter, .. } => {
            reject_configured_adapters(adapter)
        }
        ModelType::Multimodal { adapter, .. } => {
            if adapter.dynamic_lora_enabled() {
                anyhow::bail!(
                    "tune does not account for adapter memory or emit adapter configuration; rerun without LoRA options"
                );
            }
            Ok(())
        }
        ModelType::Diffusion { .. } | ModelType::Speech { .. } | ModelType::Embedding { .. } => {
            Ok(())
        }
    }
}

fn reject_configured_adapters(adapter: &AdapterOptions) -> Result<()> {
    if adapter.dynamic_lora_enabled() {
        anyhow::bail!(
            "tune does not account for adapter memory or emit adapter configuration; rerun without LoRA options"
        );
    }
    Ok(())
}

fn emit_toml_config(
    model_type: &ModelType,
    model_selected: &ModelSelected,
    result: &inference_api::system::AutoTuneResult,
) -> Result<String> {
    let mut out = String::new();
    out.push_str("command = \"serve\"\n\n");
    out.push_str("[server]\n");
    out.push_str("host = \"0.0.0.0\"\n");
    out.push_str("port = 1234\n\n");
    out.push_str("[runtime]\n");
    out.push_str(&format!(
        "max_seqs = {}\n\n",
        inference_api::engine::DEFAULT_MAX_SEQS
    ));

    out.push_str("[[models]]\n");
    let kind = model_kind(model_type);
    if kind != "auto" {
        out.push_str(&format!("kind = \"{}\"\n", kind));
    }
    out.push_str(&format!("model_id = \"{}\"\n", result.model_id));
    if let Some(dtype) = model_dtype(model_selected) {
        out.push_str(&format!("dtype = \"{}\"\n", dtype));
    }
    if let ModelSelected::Plain {
        arch: Some(arch), ..
    }
    | ModelSelected::Lora {
        arch: Some(arch), ..
    } = model_selected
    {
        // the loader that was tuned; without it the config would auto-detect another
        out.push_str(&format!("arch = {}\n", serde_json::to_string(arch)?));
    }

    if let Some(isq) = result.recommended_isq {
        out.push_str("\n[models.quantization]\n");
        out.push_str(&format!("isq = \"{isq}\"\n"));
    }

    let vulkan = device_options(model_type).vulkan;
    if vulkan || result.device_layers_cli.is_some() {
        out.push_str("\n[models.device]\n");
    }
    if vulkan {
        out.push_str("vulkan = true\n");
    }
    if let Some(spec) = &result.device_layers_cli {
        let items = spec
            .split(';')
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!("\"{}\"", s))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!("device_layers = [{items}]\n"));
    }

    Ok(out)
}

fn model_kind(model_type: &ModelType) -> &'static str {
    match model_type {
        ModelType::Auto { .. } => "auto",
        ModelType::Text { .. } => "text",
        ModelType::Multimodal { .. } => "multimodal",
        ModelType::Diffusion { .. } => "diffusion",
        ModelType::Speech { .. } => "speech",
        ModelType::Embedding { .. } => "embedding",
    }
}

fn model_dtype(model_selected: &ModelSelected) -> Option<&'static str> {
    use inference_api::engine::ModelDType;
    Some(match model_selected.dtype() {
        ModelDType::Auto => "auto",
        ModelDType::F16 => "f16",
        ModelDType::BF16 => "bf16",
        ModelDType::F32 => "f32",
    })
}

#[cfg(test)]
mod tests {
    use inference_api::engine::LoraAdapterSpec;

    use super::*;
    use crate::args::DeviceOptions;

    #[test]
    fn an_emitted_config_keeps_the_tuned_architecture_and_device() {
        let model: ModelSelected = serde_json::from_value(serde_json::json!({
            "Plain": {"model_id": "org/model", "arch": "qwen3"}
        }))
        .unwrap();
        let result = inference_api::system::AutoTuneResult {
            model_id: "org/model".to_string(),
            profile: inference_api::system::TuneProfile::Balanced,
            backend: "cpu".to_string(),
            candidates: Vec::new(),
            recommended_isq: None,
            device_layers: None,
            device_layers_cli: None,
            paged_attn_mode: None,
            recommended_command: String::new(),
            total_vram_bytes: 0,
            warnings: Vec::new(),
            notes: Vec::new(),
        };
        let model_type = crate::args::resolve_model_type(
            None,
            crate::args::DefaultModelOptions {
                model_id: Some("org/model".to_string()),
                device: DeviceOptions {
                    vulkan: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let toml = emit_toml_config(&model_type, &model, &result).unwrap();
        let config: crate::config::CliConfig = toml::from_str(&toml).unwrap();
        let crate::config::CliConfig::Serve(config) = config else {
            unreachable!()
        };
        assert_eq!(config.models[0].device.vulkan, Some(true));
        // a build or machine without Vulkan refuses rather than tuning for another device
        match tune_device(&model_type) {
            Ok(device) => assert!(device.is_vulkan()),
            Err(error) => assert!(error.to_string().contains("vulkan:0")),
        }
        assert_eq!(
            config.models[0].arch,
            Some(inference_api::engine::NormalLoaderType::Qwen3)
        );
    }

    #[test]
    fn tune_rejects_adapter_configuration() {
        reject_configured_adapters(&AdapterOptions::default()).unwrap();

        let adapter = AdapterOptions {
            lora: vec![LoraAdapterSpec::new("code", "org/code-lora")],
            ..AdapterOptions::default()
        };
        let error = reject_configured_adapters(&adapter).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not account for adapter memory")
        );
    }
}
