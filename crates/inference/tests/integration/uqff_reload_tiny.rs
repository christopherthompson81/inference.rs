//! Every tiny generative checkpoint written as a Q8_0 UQFF and loaded back scores as the model that wrote it.

use inference::{IsqType, Model, UqffWriteConfig};
use inference_nn::kv_cache::CPU_KV_F32_ENV;

use crate::tiny_models::{
    Fault, Load, Medium, Steps, TinyModel, apart, assert_no_new_faults, load, media_answer, prompt,
    prompt_scores, scores_apart,
};

#[path = "../support/traces.rs"]
mod traces;

const AT_ONCE: usize = 8;
const TOLERANCE: f32 = 1e-4;
const UQFF_FILE: &str = "model.uqff";
const PROMPT_TOKENS: usize = 24;
const MEDIA_STEPS: usize = 2;

const GAPS: &[(&str, &str)] = &[];

async fn scored(model: &Model, medium: Medium) -> anyhow::Result<(Vec<f32>, Steps)> {
    let logits = prompt_scores(model, prompt(0, PROMPT_TOKENS)).await?;
    let media = match medium.is_read() {
        true => media_answer(model, medium, MEDIA_STEPS).await?,
        false => vec![vec![(0, 0.0)]],
    };
    Ok((logits, media))
}

async fn reload(model: &TinyModel) -> Result<(), (&'static str, anyhow::Error)> {
    let checkpoint = (model.build)().map_err(|e| ("build", e))?;
    let written = tempfile::tempdir().map_err(|e| ("build", e.into()))?;
    let config = UqffWriteConfig::with_types(written.path().join(UQFF_FILE), vec![IsqType::Q8_0]);
    let writing = Load {
        write_uqff: Some(config),
        ..Load::default()
    };
    let writer = load(checkpoint.path(), model.medium, writing).await;
    let writer = writer.map_err(|e| ("write", e))?;
    let wrote = scored(&writer, model.medium).await;
    let (logits, media) = wrote.map_err(|e| ("writer", e))?;
    drop(writer);
    let read = async {
        let files = traces::published_uqff(checkpoint.path(), written.path())?;
        let reading = Load {
            from_uqff: Some(files),
            ..Load::default()
        };
        let reader = load(written.path(), model.medium, reading).await?;
        scored(&reader, model.medium).await
    };
    let (read_logits, read_media) = read.await.map_err(|e| ("reload", e))?;
    let text = scores_apart(&logits, &read_logits);
    let media = apart(&media, &read_media);
    if text < TOLERANCE && media < TOLERANCE {
        return Ok(());
    }
    let what = format!("text off by {text:.1e}, media by {media:.1e}");
    Err(("answer", anyhow::anyhow!(what)))
}

async fn faults(model: TinyModel) -> Vec<Fault> {
    match reload(&model).await {
        Ok(()) => Vec::new(),
        Err((at, e)) => vec![(format!("{} {at}", model.name), format!("{e:#}"))],
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_uqff_answers_as_the_model_that_wrote_it() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults(AT_ONCE, GAPS, faults).await
}
