//! What `/v1/models` says of an embedding model and the inventory of its files, held against what requests to the model
//! do.

use std::path::Path;

use inference::{
    EmbeddingCapabilities, EmbeddingModelBuilder, EmbeddingRequestBuilder, Model, ModelDType,
};
use inference_api::model_inventory::inspect_model;

use crate::{decision_tiny, gguf_embedding_tiny, lfm2_bidirectional_tiny};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/bert_embedding_tiny.rs"]
mod bert;

const PROMPT: &str = "hello there";
const PROMPTS_FILE: &str = "config_sentence_transformers.json";

async fn cpu_model(dir: &Path) -> anyhow::Result<Model> {
    Ok(EmbeddingModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?)
}

fn card(model: &Model) -> anyhow::Result<Option<EmbeddingCapabilities>> {
    Ok(model.models()?.data.swap_remove(0).embedding)
}

async fn reranks(model: &Model) -> anyhow::Result<bool> {
    let request = serde_json::json!({"query": "hello", "documents": ["hello there", "goodbye"]});
    Ok(model.rerank(serde_json::from_value(request)?).await.is_ok())
}

async fn embeds(model: &Model, task: Option<&str>) -> anyhow::Result<bool> {
    let mut request = EmbeddingRequestBuilder::new().add_prompt(PROMPT);
    if let Some(task) = task {
        request = request.with_task(task);
    }
    Ok(model.generate_embeddings(request.build()?).await.is_ok())
}

fn classifier(labels: usize) -> impl FnOnce(&mut serde_json::Value) {
    move |config| {
        config["architectures"] = serde_json::json!(["BertForSequenceClassification"]);
        config["id2label"] = (0..labels)
            .map(|i| (i.to_string(), format!("LABEL_{i}").into()))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
}

/// The card and the inventory both say `expected`, and a rerank request agrees.
async fn assert_reranks(model: &Model, file: &Path, expected: bool) -> anyhow::Result<()> {
    let does = card(model)?.expect("an embedding model's card says what it does");
    assert_eq!(does.reranks, expected, "{does:?}");
    assert_eq!(reranks(model).await?, expected);
    let listed = inspect_model(file)?;
    assert_eq!(listed.reranker, expected, "{listed:?}");
    Ok(())
}

async fn a_model_that_reranks_says_so() -> anyhow::Result<()> {
    let embedder = bert::tiny_bert_checkpoint(|_| {})?;
    let one_label = bert::tiny_bert_checkpoint(classifier(1))?;
    let two_labels = bert::tiny_bert_checkpoint(classifier(2))?;
    let colbert = lfm2_bidirectional_tiny::colbert()?;
    for (checkpoint, expected) in [
        (&embedder, false),
        (&one_label, true),
        (&two_labels, false),
        (&colbert, true),
    ] {
        let model = cpu_model(checkpoint.path()).await?;
        assert_reranks(&model, checkpoint.path(), expected).await?;
    }
    Ok(())
}

async fn a_gguf_that_reranks_says_so() -> anyhow::Result<()> {
    use gguf_embedding_tiny::{Arch, GGUF_FILE, bare_label_reranker, gguf_model, write_gguf};
    let (source, dir) = bare_label_reranker()?;
    let model = gguf_model(source.path(), dir.path()).await?;
    assert_reranks(&model, &dir.path().join(GGUF_FILE), true).await?;

    let source = bert::tiny_bert_checkpoint(|_| {})?;
    let dir = tempfile::tempdir()?;
    let file = dir.path().join(GGUF_FILE);
    let f32 = inference_tensor::quantized::GgmlDType::F32;
    write_gguf(source.path(), Arch::Bert, f32, &file)?;
    let model = gguf_model(source.path(), dir.path()).await?;
    assert_reranks(&model, &file, false).await
}

async fn the_tasks_listed_are_the_ones_taken() -> anyhow::Result<()> {
    let jina = bert::tiny_jina_v3_checkpoint()?;
    let model = cpu_model(jina.path()).await?;
    let does = card(&model)?.expect("an embedding model's card says what it does");
    assert_eq!(does.tasks, bert::JINA_V3_TASKS);
    for task in &does.tasks {
        assert!(embeds(&model, Some(task)).await?, "{task}");
    }
    assert!(!embeds(&model, Some("summarization")).await?);

    let plain = cpu_model(bert::tiny_bert_checkpoint(|_| {})?.path()).await?;
    assert!(card(&plain)?.is_some_and(|does| does.tasks.is_empty()));
    assert!(!embeds(&plain, Some(bert::JINA_V3_TASKS[0])).await?);
    Ok(())
}

async fn a_models_own_prompts_are_listed_as_written() -> anyhow::Result<()> {
    let checkpoint = bert::tiny_bert_checkpoint(|_| {})?;
    let prompts = async |settings: Option<serde_json::Value>| -> anyhow::Result<_> {
        if let Some(settings) = settings {
            std::fs::write(checkpoint.path().join(PROMPTS_FILE), settings.to_string())?;
        }
        let model = cpu_model(checkpoint.path()).await?;
        Ok(card(&model)?.expect("a card").prompts)
    };
    assert!(prompts(None).await?.is_empty());
    let versions = serde_json::json!({"__version__": {"transformers": "4.37.0"}});
    assert!(prompts(Some(versions)).await?.is_empty());
    let written = serde_json::json!({
        "prompts": {"query": "query: ", "passage": "", "sts": "task: similarity | "},
        "default_prompt_name": "query",
    });
    let listed = prompts(Some(written.clone())).await?;
    assert_eq!(serde_json::to_value(listed)?, written["prompts"]);
    Ok(())
}

async fn a_model_that_only_answers_decisions_has_no_embedding_section() -> anyhow::Result<()> {
    let (dir, _encoder) = decision_tiny::tiny_decision_checkpoint(serde_json::json!({}))?;
    let model = cpu_model(dir.path()).await?;
    assert_eq!(card(&model)?, None);
    assert!(!embeds(&model, None).await? && !reranks(&model).await?);
    let listed = inspect_model(dir.path())?;
    assert!(listed.decision && !listed.reranker, "{listed:?}");
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        a_model_that_reranks_says_so: 0,
        a_gguf_that_reranks_says_so: 0,
        the_tasks_listed_are_the_ones_taken: 0,
        a_models_own_prompts_are_listed_as_written: 0,
        a_model_that_only_answers_decisions_has_no_embedding_section: 0,
    ]
);
