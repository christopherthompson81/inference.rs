//! An AnyMoE model over tiny Llamas: it trains its gate at load, answers, and answers alike from the gate it saved.

use inference::{
    AnyMoeModelBuilder, Model, ModelDType, TextMessageRole, TextMessages, TextModelBuilder,
};
use inference_api::sdk::{AnyMoeConfig, AnyMoeExpertType};
use serde_json::json;

#[path = "../support/llama_tiny.rs"]
mod llama;
#[path = "../support/traces.rs"]
mod traces;

const EPOCHS: usize = 2;
const REPLY: usize = 4;
const TOLERANCE: f32 = 1e-3;

#[tokio::test(flavor = "multi_thread")]
async fn a_gate_is_trained_saved_and_loaded() -> anyhow::Result<()> {
    let base = llama::tiny_llama_checkpoint()?;
    let expert = llama::tiny_llama_checkpoint()?;
    let config = std::fs::read_to_string(base.path().join("config.json"))?;
    let config: serde_json::Value = serde_json::from_str(&config)?;
    let hidden_size = serde_json::from_value(config["hidden_size"].clone())?;
    let work = tempfile::tempdir()?;
    let rows = work.path().join("rows.json");
    let samples = json!({"rows": [{"prompt": "one", "expert": 0}, {"prompt": "two", "expert": 1}]});
    std::fs::write(&rows, samples.to_string())?;
    let gate = work.path().join("gate");
    let load = async |training: bool| -> anyhow::Result<Model> {
        let text = TextModelBuilder::new(base.path().to_string_lossy()).with_dtype(ModelDType::F32);
        let text = if cfg!(feature = "cuda") {
            text
        } else {
            text.with_force_cpu()
        };
        let config = AnyMoeConfig {
            hidden_size,
            lr: 1e-3,
            epochs: EPOCHS,
            batch_size: 1,
            expert_type: AnyMoeExpertType::FineTuned,
            gate_model_id: Some(gate.to_string_lossy().to_string()),
            training,
            loss_csv_path: None,
        };
        Ok(AnyMoeModelBuilder::from_text_builder(
            text,
            config,
            rows.display(),
            "model.layers",
            "mlp",
            vec![expert.path().display()],
            Vec::new(),
        )
        .build()
        .await?)
    };
    let ask = || TextMessages::new().add_message(TextMessageRole::User, "one two three");
    let trained = load(true).await?;
    let (expected, _) = traces::greedy(&trained, ask().into(), REPLY).await?;
    // the second time from the kept prefix
    let (again, _) = traces::greedy(&trained, ask().into(), REPLY).await?;
    assert!(
        traces::close(&again, &expected, TOLERANCE),
        "{again:?}, {expected:?}"
    );
    drop(trained);
    let (loaded, _) = traces::greedy(&load(false).await?, ask().into(), REPLY).await?;
    assert!(
        traces::close(&loaded, &expected, TOLERANCE),
        "{loaded:?}, {expected:?}"
    );
    Ok(())
}
