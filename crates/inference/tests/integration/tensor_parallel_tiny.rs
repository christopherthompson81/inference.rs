//! Tensor-parallel NCCL load paths (plain, LoRA without and with a prepared source, and live updates disabled).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use inference::{
    GgufModelBuilder, LoraModelBuilder, Model, ModelDType, RequestBuilder, TextMessageRole,
    TextMessages, TextModelBuilder,
};
use inference_api::lora_adapters::{LoadLoraAdapterRequest, UnloadLoraAdapterRequest};
use inference_tensor::{Device, Tensor};

#[path = "../support/llama_tiny.rs"]
mod support;
use support::tiny_llama_checkpoint_with;
#[path = "../support/llama_tiny_gguf.rs"]
mod tiny_gguf;
use tiny_gguf::write_tiny_gguf;
#[path = "../support/traces.rs"]
mod traces;
use traces::{Trace, close, greedy};

const ROLE_ENV: &str = "INFERENCE_TP_TEST_ROLE";
const DIR_ENV: &str = "INFERENCE_TP_TEST_DIR";
const ROLE_SINGLE: &str = "single";
const ROLE_TP: &str = "tp";
const NO_NCCL_ENV: &str = "INFERENCE_RS_NO_NCCL";
const ALLOW_LORA_UPDATES_ENV: &str = "INFERENCE_RS_ALLOW_RUNTIME_LORA_UPDATING";
const LORA_ROOT_ENV: &str = "INFERENCE_RS_LORA_ADAPTER_ROOT";

const TP_LAYERS: usize = 2;
const TP_HIDDEN: usize = 64;
const TP_INTERMEDIATE: usize = 128;
const TP_HEADS: usize = 4;
const TP_KV_HEADS: usize = 2;
const TP_HEAD_DIM: usize = TP_HIDDEN / TP_HEADS;

const PROMPT: &str = "hello";
const MAX_LEN: usize = 8;
const ADAPTER: &str = "tp-qk-adapter";
const SECOND_ADAPTER: &str = "tp-live-adapter";
const ADAPTER_RANK: usize = 2;
const GGUF_FILE: &str = "tiny.gguf";
// All-reduce changes f32 summation order across ranks; same tolerance as llama_tiny's GPU vs CPU check.
const LOGPROB_TOLERANCE: f32 = 1e-2;

#[derive(serde::Serialize, serde::Deserialize)]
struct Traces {
    base: Trace,
    adapted: Option<Trace>,
}

fn has_two_cuda_devices() -> bool {
    match (Device::new_cuda(0), Device::new_cuda(1)) {
        (Ok(_), Ok(_)) => true,
        (d0, d1) => {
            eprintln!("SKIP: fewer than two CUDA devices (gpu0={d0:?}, gpu1={d1:?})");
            false
        }
    }
}

fn write_tp_checkpoint(root: &Path) -> anyhow::Result<PathBuf> {
    let checkpoint = tiny_llama_checkpoint_with(serde_json::json!({
        "hidden_size": TP_HIDDEN,
        "intermediate_size": TP_INTERMEDIATE,
        "num_attention_heads": TP_HEADS,
        "num_key_value_heads": TP_KV_HEADS,
        "num_hidden_layers": TP_LAYERS,
    }))?;
    let dest = root.join("checkpoint");
    std::fs::create_dir_all(&dest)?;
    for entry in std::fs::read_dir(checkpoint.path())? {
        let entry = entry?;
        std::fs::copy(entry.path(), dest.join(entry.file_name()))?;
    }
    Ok(dest)
}

fn write_tp_qk_adapter(dir: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join("adapter_config.json"),
        format!(
            r#"{{"r":{ADAPTER_RANK},"lora_alpha":{ADAPTER_RANK},"target_modules":["q_proj","k_proj"]}}"#
        ),
    )?;
    let ramp = |rows: usize, cols: usize, scale: f32| {
        let data = (0..rows * cols)
            .map(|i| ((i % 7) as f32 - 3.0) * scale)
            .collect::<Vec<_>>();
        Tensor::from_vec(data, (rows, cols), &Device::Cpu)
    };
    let mut tensors = HashMap::new();
    for layer in 0..TP_LAYERS {
        for (proj, out) in [
            ("q_proj", TP_HEADS * TP_HEAD_DIM),
            ("k_proj", TP_KV_HEADS * TP_HEAD_DIM),
        ] {
            let prefix = format!("base_model.model.model.layers.{layer}.self_attn.{proj}");
            tensors.insert(
                format!("{prefix}.lora_A.weight"),
                ramp(ADAPTER_RANK, TP_HIDDEN, 0.3)?,
            );
            tensors.insert(
                format!("{prefix}.lora_B.weight"),
                ramp(out, ADAPTER_RANK, 0.5)?,
            );
        }
    }
    inference_tensor::safetensors::save(&tensors, dir.join("adapter_model.safetensors"))?;
    Ok(())
}

async fn greedy_trace(model: &Model, adapter: Option<&str>) -> anyhow::Result<Trace> {
    let mut request =
        RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, PROMPT));
    if let Some(adapter) = adapter {
        request = request.set_adapter(adapter);
    }
    Ok(greedy(model, request, MAX_LEN).await?.0)
}

fn assert_close(tp: &[(u32, f32)], single: &[(u32, f32)], what: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        close(tp, single, LOGPROB_TOLERANCE),
        "{what}: TP {tp:?} differs from single-device {single:?}"
    );
    Ok(())
}

fn trace_path(root: &Path, role: &str) -> PathBuf {
    root.join(format!("trace_{role}.json"))
}

fn write_traces(root: &Path, role: &str, traces: &Traces) -> anyhow::Result<()> {
    std::fs::write(trace_path(root, role), serde_json::to_vec(traces)?)?;
    Ok(())
}

fn read_traces(root: &Path, role: &str) -> anyhow::Result<Traces> {
    Ok(serde_json::from_slice(&std::fs::read(trace_path(
        root, role,
    ))?)?)
}

fn run_child(
    test_name: &str,
    root: &Path,
    role: &str,
    extra_env: &[(&str, String)],
) -> anyhow::Result<()> {
    let exe = std::env::current_exe()?;
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", test_name, "--nocapture"]);
    cmd.env(ROLE_ENV, role);
    cmd.env(DIR_ENV, root);
    if role == ROLE_SINGLE {
        cmd.env(NO_NCCL_ENV, "1");
        // Single-device reference runs on GPU 0 alone, which also works on mixed-arch hosts.
        cmd.env("CUDA_VISIBLE_DEVICES", "0");
    } else {
        cmd.env_remove(NO_NCCL_ENV);
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let output = cmd.output()?;
    anyhow::ensure!(
        output.status.success(),
        "{test_name} ({role}) failed with {}:\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    Ok(())
}

async fn assert_live_updates_disabled(model: &Model, adapter_dir: &Path) -> anyhow::Result<()> {
    let unload_err = model
        .unload_lora_adapter(UnloadLoraAdapterRequest {
            lora_name: ADAPTER.to_string(),
            expected_generation: None,
            lora_int_id: None,
            model: None,
        })
        .await
        .expect_err("tensor-parallel LoRA must reject live unload");
    anyhow::ensure!(
        unload_err
            .to_string()
            .to_ascii_lowercase()
            .contains("tensor-parallel"),
        "unexpected unload error: {unload_err}"
    );

    let load_request: LoadLoraAdapterRequest = serde_json::from_value(serde_json::json!({
        "lora_name": SECOND_ADAPTER,
        "lora_path": adapter_dir.to_string_lossy(),
    }))?;
    let load_err = model
        .load_lora_adapter(load_request)
        .await
        .expect_err("tensor-parallel LoRA must reject live load");
    anyhow::ensure!(
        load_err
            .to_string()
            .to_ascii_lowercase()
            .contains("tensor-parallel"),
        "unexpected load error: {load_err}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn tensor_parallel_plain_load_matches_single_device() -> anyhow::Result<()> {
    const TEST_NAME: &str =
        "tensor_parallel_tiny::tensor_parallel_plain_load_matches_single_device";

    if let Ok(role) = std::env::var(ROLE_ENV) {
        let root = PathBuf::from(std::env::var(DIR_ENV)?);
        let model = TextModelBuilder::new(root.join("checkpoint").to_string_lossy())
            .with_dtype(ModelDType::F32)
            .build()
            .await?;
        let base = greedy_trace(&model, None).await?;
        write_traces(
            &root,
            &role,
            &Traces {
                base,
                adapted: None,
            },
        )?;
        drop(model);
        return Ok(());
    }

    if !has_two_cuda_devices() {
        eprintln!("SKIP: fewer than two CUDA devices");
        return Ok(());
    }

    let root = tempfile::tempdir()?;
    write_tp_checkpoint(root.path())?;

    run_child(TEST_NAME, root.path(), ROLE_SINGLE, &[])?;
    run_child(TEST_NAME, root.path(), ROLE_TP, &[])?;

    let single = read_traces(root.path(), ROLE_SINGLE)?;
    let tp = read_traces(root.path(), ROLE_TP)?;
    assert_close(&tp.base, &single.base, "tp plain load")?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn tensor_parallel_lora_without_prepared_source_matches_single_device() -> anyhow::Result<()>
{
    const TEST_NAME: &str =
        "tensor_parallel_tiny::tensor_parallel_lora_without_prepared_source_matches_single_device";

    if let Ok(role) = std::env::var(ROLE_ENV) {
        let root = PathBuf::from(std::env::var(DIR_ENV)?);
        let adapter_dir = root.join("adapter");
        let model = LoraModelBuilder::from_text_model_builder(
            TextModelBuilder::new(root.join("checkpoint").to_string_lossy())
                .with_dtype(ModelDType::F32),
        )
        .with_adapter(ADAPTER, adapter_dir.to_string_lossy())
        .build()
        .await?;
        let base = greedy_trace(&model, None).await?;
        let adapted = greedy_trace(&model, Some(ADAPTER)).await?;
        if role == ROLE_TP {
            assert_live_updates_disabled(&model, &adapter_dir).await?;
        }
        write_traces(
            &root,
            &role,
            &Traces {
                base,
                adapted: Some(adapted),
            },
        )?;
        drop(model);
        return Ok(());
    }

    if !has_two_cuda_devices() {
        eprintln!("SKIP: fewer than two CUDA devices");
        return Ok(());
    }

    let root = tempfile::tempdir()?;
    write_tp_checkpoint(root.path())?;
    write_tp_qk_adapter(&root.path().join("adapter"))?;
    let env = [
        (ALLOW_LORA_UPDATES_ENV, "1".to_string()),
        (LORA_ROOT_ENV, root.path().to_string_lossy().into_owned()),
    ];

    run_child(TEST_NAME, root.path(), ROLE_SINGLE, &env)?;
    run_child(TEST_NAME, root.path(), ROLE_TP, &env)?;

    let single = read_traces(root.path(), ROLE_SINGLE)?;
    let tp = read_traces(root.path(), ROLE_TP)?;
    let single_adapted = single.adapted.as_deref().expect("single adapted trace");
    let tp_adapted = tp.adapted.as_deref().expect("tp adapted trace");
    anyhow::ensure!(
        single_adapted != single.base.as_slice(),
        "the adapter did not change the single-device decode"
    );
    assert_close(&tp.base, &single.base, "tp lora (no prepared source) base")?;
    assert_close(
        tp_adapted,
        single_adapted,
        "tp lora (no prepared source) adapted",
    )?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn tensor_parallel_lora_with_prepared_source_matches_single_device() -> anyhow::Result<()> {
    const TEST_NAME: &str =
        "tensor_parallel_tiny::tensor_parallel_lora_with_prepared_source_matches_single_device";

    if let Ok(role) = std::env::var(ROLE_ENV) {
        let root = PathBuf::from(std::env::var(DIR_ENV)?);
        let adapter_dir = root.join("adapter");
        let model = GgufModelBuilder::new(root.join("gguf").to_string_lossy(), vec![GGUF_FILE])
            .with_tok_model_id(root.join("checkpoint").to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_lora_adapter(ADAPTER, adapter_dir.to_string_lossy())
            .build()
            .await?;
        let base = greedy_trace(&model, None).await?;
        let adapted = greedy_trace(&model, Some(ADAPTER)).await?;
        if role == ROLE_TP {
            assert_live_updates_disabled(&model, &adapter_dir).await?;
        }
        write_traces(
            &root,
            &role,
            &Traces {
                base,
                adapted: Some(adapted),
            },
        )?;
        drop(model);
        return Ok(());
    }

    if !has_two_cuda_devices() {
        eprintln!("SKIP: fewer than two CUDA devices");
        return Ok(());
    }

    let root = tempfile::tempdir()?;
    let checkpoint = write_tp_checkpoint(root.path())?;
    let gguf_dir = root.path().join("gguf");
    std::fs::create_dir_all(&gguf_dir)?;
    write_tiny_gguf(&checkpoint, &gguf_dir.join(GGUF_FILE), &[])?;
    write_tp_qk_adapter(&root.path().join("adapter"))?;
    let env = [
        (ALLOW_LORA_UPDATES_ENV, "1".to_string()),
        (LORA_ROOT_ENV, root.path().to_string_lossy().into_owned()),
    ];

    run_child(TEST_NAME, root.path(), ROLE_SINGLE, &env)?;
    run_child(TEST_NAME, root.path(), ROLE_TP, &env)?;

    let single = read_traces(root.path(), ROLE_SINGLE)?;
    let tp = read_traces(root.path(), ROLE_TP)?;
    let single_adapted = single.adapted.as_deref().expect("single adapted trace");
    let tp_adapted = tp.adapted.as_deref().expect("tp adapted trace");
    anyhow::ensure!(
        single_adapted != single.base.as_slice(),
        "the adapter did not change the single-device decode"
    );
    assert_close(
        &tp.base,
        &single.base,
        "tp lora (prepared gguf source) base",
    )?;
    assert_close(
        tp_adapted,
        single_adapted,
        "tp lora (prepared gguf source) adapted",
    )?;
    Ok(())
}
