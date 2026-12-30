//! `dimensions` of an embeddings request, on tiny random-weight encoders.

use std::path::Path;

use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference::{
    EmbeddingModelBuilder, EmbeddingRequestBuilder, EmbeddingVector, Model, ModelDType,
};
use inference_api::openai::EmbeddingEncodingFormat;

use crate::lfm2_bidirectional_tiny;

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/bert_embedding_tiny.rs"]
mod bert;

const PROMPTS: [&str; 2] = ["hello there", "the cat sat on the hill"];
const WIDTH: usize = 32;
const STATED: [usize; 2] = [8, 16];
const TOL: f32 = 1e-6;
// a published model's name and its own width
const PUBLISHED: &str = "snowflake-arctic-embed-m-v1.5";
const PUBLISHED_WIDTH: usize = 768;

async fn cpu_model(dir: &Path) -> anyhow::Result<Model> {
    Ok(EmbeddingModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?)
}

fn stated(config: &mut serde_json::Value) {
    config["matryoshka_dimensions"] = serde_json::json!(STATED);
}

/// The prompts' vectors, asked in `dimensions` as floats or in base64.
async fn embed(
    model: &Model,
    dimensions: Option<usize>,
    format: EmbeddingEncodingFormat,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let mut request = EmbeddingRequestBuilder::new().add_prompts(PROMPTS);
    if let Some(dimensions) = dimensions {
        request = request.with_dimensions(dimensions);
    }
    let mut request = request.build()?;
    request.encoding_format = Some(format);
    let response = model.generate_embeddings(request).await?;
    let vectors = response.data.into_iter().map(|data| match data.embedding {
        EmbeddingVector::Float(vector) => Ok(vector),
        EmbeddingVector::Base64(text) => {
            let bytes = BASE64_STANDARD.decode(text)?;
            let values = bytes.as_chunks::<4>().0.iter();
            Ok(values.map(|bytes| f32::from_le_bytes(*bytes)).collect())
        }
    });
    vectors.collect()
}

fn norm(vector: &[f32]) -> f32 {
    vector.iter().map(|value| value * value).sum::<f32>().sqrt()
}

/// Each length `model` takes gives the start of its full vectors, scaled to length 1.
async fn assert_cuts(model: &Model, lengths: &[usize]) -> anyhow::Result<()> {
    let full = embed(model, None, EmbeddingEncodingFormat::Float).await?;
    for &length in lengths {
        let cut = embed(model, Some(length), EmbeddingEncodingFormat::Float).await?;
        for (cut, full) in cut.iter().zip(&full) {
            assert_eq!(cut.len(), length);
            assert!((norm(cut) - 1.).abs() < TOL, "{length}: {}", norm(cut));
            let start = &full[..length];
            let scale = norm(start);
            for (cut, full) in cut.iter().zip(start) {
                assert!((cut - full / scale).abs() < TOL, "{length}");
            }
        }
        let base64 = embed(model, Some(length), EmbeddingEncodingFormat::Base64).await?;
        assert_eq!(base64, cut);
    }
    Ok(())
}

async fn refusal(model: &Model, dimensions: usize) -> anyhow::Result<String> {
    let answer = embed(model, Some(dimensions), EmbeddingEncodingFormat::Float).await;
    let Err(error) = answer else {
        anyhow::bail!("{dimensions} dimensions were not refused");
    };
    Ok(format!("{error:#}"))
}

async fn the_lengths_a_config_states_are_taken() -> anyhow::Result<()> {
    let checkpoint = bert::tiny_bert_checkpoint(stated)?;
    let lengths = [STATED[0], STATED[1], WIDTH];
    let model = cpu_model(checkpoint.path()).await?;
    assert_cuts(&model, &lengths).await?;
    for refused in [0, 1, 12, WIDTH + 1] {
        let message = refusal(&model, refused).await?;
        assert!(message.contains("8, 16, 32 dimensions"), "{message}");
    }

    std::fs::remove_file(checkpoint.path().join("modules.json"))?;
    let model = cpu_model(checkpoint.path()).await?;
    let full = embed(&model, None, EmbeddingEncodingFormat::Float).await?;
    assert!((norm(&full[0]) - 1.).abs() > TOL, "it normalizes itself");
    assert_cuts(&model, &lengths).await
}

async fn a_published_model_takes_its_cards_lengths() -> anyhow::Result<()> {
    let checkpoint = bert::tiny_bert_checkpoint(|config| {
        config["hidden_size"] = PUBLISHED_WIDTH.into();
    })?;
    std::fs::remove_file(checkpoint.path().join("modules.json"))?;
    let refused = cpu_model(checkpoint.path()).await?;
    let message = refusal(&refused, 256).await?;
    assert!(message.contains("not known to be trained"), "{message}");

    let parent = tempfile::tempdir()?;
    let named = parent.path().join(PUBLISHED);
    std::fs::rename(checkpoint.path(), &named)?;
    let model = cpu_model(&named).await?;
    assert_cuts(&model, &[256, PUBLISHED_WIDTH]).await?;
    let message = refusal(&model, 512).await?;
    assert!(message.contains("256, 768 dimensions"), "{message}");
    Ok(())
}

async fn models_with_no_vectors_to_cut_refuse() -> anyhow::Result<()> {
    let plain = bert::tiny_bert_checkpoint(|_| {})?;
    let model = cpu_model(plain.path()).await?;
    for length in [STATED[0], WIDTH] {
        let message = refusal(&model, length).await?;
        assert!(message.contains("its vectors have 32"), "{message}");
    }
    let classifier = bert::tiny_bert_checkpoint(|config| {
        stated(config);
        config["architectures"] = serde_json::json!(["BertForSequenceClassification"]);
        config["id2label"] = serde_json::json!({"0": "LABEL_0"});
    })?;
    let colbert = lfm2_bidirectional_tiny::colbert()?;
    for checkpoint in [&classifier, &colbert] {
        let model = cpu_model(checkpoint.path()).await?;
        let message = refusal(&model, STATED[0]).await?;
        assert!(message.contains("no embeddings to shorten"), "{message}");
    }
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        the_lengths_a_config_states_are_taken: 0,
        a_published_model_takes_its_cards_lengths: 0,
        models_with_no_vectors_to_cut_refuse: 0,
    ]
);
