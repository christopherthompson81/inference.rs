//! `dimensions` of an embeddings request, on tiny random-weight encoders.

use std::path::{Path, PathBuf};

use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference::{
    EmbeddingDimensions, EmbeddingModelBuilder, EmbeddingRequestBuilder, EmbeddingVector, Model,
    ModelDType,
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
const PUBLISHED_RANGE: &str = "nomic-embed-text-v2-moe";
const PUBLISHED_LEAST: usize = 256;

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

/// What the model's card says a request may ask for.
fn listed(model: &Model) -> anyhow::Result<Option<EmbeddingDimensions>> {
    let does = model.models()?.data.swap_remove(0).embedding;
    Ok(does.expect("an embedding model's card").dimensions)
}

fn list(sizes: &[usize]) -> Option<EmbeddingDimensions> {
    let sizes = sizes.to_vec();
    Some(EmbeddingDimensions::List { sizes })
}

/// A tiny encoder as wide as the published ones, in a directory with the name of one.
fn published(parent: &Path, name: &str) -> anyhow::Result<PathBuf> {
    let checkpoint = bert::tiny_bert_checkpoint(|config| {
        config["hidden_size"] = PUBLISHED_WIDTH.into();
    })?;
    std::fs::remove_file(checkpoint.path().join("modules.json"))?;
    let named = parent.join(name);
    std::fs::rename(checkpoint.path(), &named)?;
    Ok(named)
}

async fn the_lengths_a_config_states_are_taken() -> anyhow::Result<()> {
    let checkpoint = bert::tiny_bert_checkpoint(stated)?;
    let lengths = [STATED[0], STATED[1], WIDTH];
    let model = cpu_model(checkpoint.path()).await?;
    assert_eq!(listed(&model)?, list(&lengths));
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
    let parent = tempfile::tempdir()?;
    let other = cpu_model(&published(parent.path(), "embedder")?).await?;
    assert_eq!(listed(&other)?, None);
    let message = refusal(&other, 256).await?;
    assert!(message.contains("not known to be trained"), "{message}");

    let model = cpu_model(&published(parent.path(), PUBLISHED)?).await?;
    assert_eq!(listed(&model)?, list(&[256, PUBLISHED_WIDTH]));
    assert_cuts(&model, &[256, PUBLISHED_WIDTH]).await?;
    let message = refusal(&model, 512).await?;
    assert!(message.contains("256, 768 dimensions"), "{message}");
    Ok(())
}

async fn a_published_range_is_taken_whole() -> anyhow::Result<()> {
    let parent = tempfile::tempdir()?;
    let model = cpu_model(&published(parent.path(), PUBLISHED_RANGE)?).await?;
    let (min, max) = (PUBLISHED_LEAST, PUBLISHED_WIDTH);
    assert_eq!(
        listed(&model)?,
        Some(EmbeddingDimensions::Range { min, max })
    );
    assert_cuts(&model, &[min, min + 1, max - 1, max]).await?;
    for refused in [min - 1, max + 1] {
        let message = refusal(&model, refused).await?;
        assert!(message.contains("256 to 768 dimensions"), "{message}");
    }
    Ok(())
}

async fn models_with_no_vectors_to_cut_refuse() -> anyhow::Result<()> {
    let plain = bert::tiny_bert_checkpoint(|_| {})?;
    let model = cpu_model(plain.path()).await?;
    assert_eq!(listed(&model)?, None);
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
        assert_eq!(listed(&model)?, None);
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
        a_published_range_is_taken_whole: 0,
        models_with_no_vectors_to_cut_refuse: 0,
    ]
);
