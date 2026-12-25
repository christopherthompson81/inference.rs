//! Tiny checkpoints the loader told nothing about: a `config.json` with Python's bare `Infinity`, a model that shares its
//! class with a multimodal one, and one that shares it with another model.

use inference::{ModelBuilder, ModelDType};

use crate::tiny_models::{answer, prompt};
use crate::{mamba_tiny, published_tiny, small_vlm_tiny};

const PROMPT_TOKENS: usize = 8;
const STEPS: usize = 2;

#[tokio::test]
async fn a_checkpoint_loads_as_the_model_it_is() -> anyhow::Result<()> {
    let vlm = |name| {
        small_vlm_tiny::copied(
            &std::path::Path::new(small_vlm_tiny::FIXTURES).join(name),
            false,
        )
    };
    let mut failures = Vec::new();
    for (name, checkpoint) in [
        ("mamba2", mamba_tiny::checkpoint(mamba_tiny::Kind::Mamba2)?),
        ("dots3", published_tiny::checkpoint("dots3", None)?),
        ("mistral_small4", vlm("mistral_small4")?),
    ] {
        let model = ModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await;
        match model {
            Ok(model) => {
                let said = answer(&model, &prompt(0, PROMPT_TOKENS), STEPS).await?;
                assert_eq!(said.len(), STEPS, "{name}");
            }
            Err(e) => failures.push(format!("{name}: {e:#}")),
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    Ok(())
}
