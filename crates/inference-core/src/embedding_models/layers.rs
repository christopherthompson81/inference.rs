#![allow(clippy::cast_precision_loss)]

use inference_gguf::embedding_gguf::EmbeddingGgufPooling;
use inference_tensor::nn::Module;
use inference_tensor::{D, DType, IndexOp, Result, Tensor};

fn include_prompt() -> bool {
    true
}

/// How a pooling layer reduces the tokens, by sentence-transformers' names.
#[derive(inference_json::FromJson, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PoolingMode {
    Cls,
    Max,
    Mean,
    MeanSqrtLenTokens,
    #[serde(rename = "weightedmean")]
    WeightedMean,
    #[serde(rename = "lasttoken")]
    LastToken,
}

#[derive(inference_json::FromJson)]
#[serde(untagged)]
enum PoolingModes {
    One(PoolingMode),
    Several(Vec<PoolingMode>),
}

// sentence-transformers 6 names its modes in `pooling_mode`; earlier versions set a flag for each
#[derive(inference_json::FromJson)]
struct PoolingConfig {
    #[serde(alias = "word_embedding_dimension")]
    embedding_dimension: usize,
    pooling_mode: Option<PoolingModes>,
    #[serde(default)]
    pooling_mode_cls_token: bool,
    #[serde(default)]
    pooling_mode_max_tokens: bool,
    #[serde(default)]
    pooling_mode_mean_tokens: bool,
    #[serde(default)]
    pooling_mode_mean_sqrt_len_tokens: bool,
    #[serde(default)]
    pooling_mode_weightedmean_tokens: bool,
    #[serde(default)]
    pooling_mode_lasttoken: bool,
    #[serde(default = "include_prompt")]
    include_prompt: bool,
}

impl PoolingConfig {
    fn modes(&self) -> Vec<PoolingMode> {
        match &self.pooling_mode {
            Some(PoolingModes::One(mode)) => return vec![*mode],
            Some(PoolingModes::Several(modes)) => return modes.clone(),
            None => {}
        }
        let modes: Vec<_> = [
            (self.pooling_mode_cls_token, PoolingMode::Cls),
            (self.pooling_mode_max_tokens, PoolingMode::Max),
            (self.pooling_mode_mean_tokens, PoolingMode::Mean),
            (
                self.pooling_mode_mean_sqrt_len_tokens,
                PoolingMode::MeanSqrtLenTokens,
            ),
            (
                self.pooling_mode_weightedmean_tokens,
                PoolingMode::WeightedMean,
            ),
            (self.pooling_mode_lasttoken, PoolingMode::LastToken),
        ]
        .into_iter()
        .filter_map(|(set, mode)| set.then_some(mode))
        .collect();
        if modes.is_empty() {
            vec![PoolingMode::Mean]
        } else {
            modes
        }
    }
}

/// Pooling layer: each mode's vector, side by side.
#[derive(Debug, Clone)]
pub struct Pooling {
    embedding_dimension: usize,
    modes: Vec<PoolingMode>,
    include_prompt: bool,
}

impl Pooling {
    pub fn from_json(config: &str) -> serde_json::Result<Self> {
        let config: PoolingConfig = serde_json::from_str(config)?;
        Ok(Self {
            embedding_dimension: config.embedding_dimension,
            modes: config.modes(),
            include_prompt: config.include_prompt,
        })
    }

    /// Mean pooling over every token, the module sentence-transformers adds to a model that ships none.
    pub fn mean(embedding_dimension: usize) -> Self {
        Self::from_gguf(EmbeddingGgufPooling::Mean, embedding_dimension)
    }

    /// The one pooling a GGUF's `pooling_type` names.
    pub fn from_gguf(pooling: EmbeddingGgufPooling, embedding_dimension: usize) -> Self {
        let modes = match pooling {
            EmbeddingGgufPooling::Cls => vec![PoolingMode::Cls],
            EmbeddingGgufPooling::Mean => vec![PoolingMode::Mean],
            EmbeddingGgufPooling::Last => vec![PoolingMode::LastToken],
            EmbeddingGgufPooling::Rank => Vec::new(),
        };
        Self {
            embedding_dimension,
            modes,
            include_prompt: true,
        }
    }
}

impl Module for Pooling {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        if !self.include_prompt {
            inference_tensor::bail!("Only support include_prompt==true");
        }
        if xs.dim(D::Minus1)? != self.embedding_dimension {
            inference_tensor::bail!("xs does not match the expected embedding dimension.");
        }

        // batches hold equal-length prompts, so every token is real and the mask is all ones
        let seq_len = xs.dim(1)?;
        // the sum over a long input passes f16's range
        let divided_sum = |by: f64| (xs.to_dtype(DType::F32)?.sum(1)? / by)?.to_dtype(xs.dtype());
        let outputs = self
            .modes
            .iter()
            .map(|mode| match mode {
                PoolingMode::Cls => xs.i((.., 0, ..)),
                PoolingMode::Max => xs.max(1),
                PoolingMode::Mean => divided_sum(seq_len as f64),
                PoolingMode::MeanSqrtLenTokens => divided_sum((seq_len as f64).sqrt()),
                PoolingMode::WeightedMean => {
                    inference_tensor::bail!("weighted-mean pooling is not supported")
                }
                PoolingMode::LastToken => xs.i((.., seq_len - 1, ..)),
            })
            .collect::<Result<Vec<_>>>()?;

        Tensor::cat(&outputs, 1)
    }
}

/// Normalize layer
#[derive(inference_json::FromJson, Debug, Clone)]
pub struct Normalize;

impl Module for Normalize {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // bf16 rounds a unit vector's length by half a percent
        let xs = xs.to_dtype(DType::F32)?;
        let norm = (xs.sqr()?.sum(D::Minus1)? + 1e-12)?.sqrt()?;

        xs.broadcast_div(&norm.unsqueeze(D::Minus1)?)
    }
}

#[derive(inference_json::FromJson, Debug, Clone)]
pub enum DenseActivation {
    #[serde(alias = "torch.nn.modules.linear.Identity")]
    Identity,
}

/// Dense layer
#[derive(inference_json::FromJson, Debug, Clone)]
pub struct Dense {
    pub in_features: usize,
    pub out_features: usize,
    pub bias: bool,
    pub activation_function: DenseActivation,
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_tensor::Device;

    // one sequence of three 2-wide token states
    const STATES: [f32; 6] = [1.0, -4.0, 3.0, 2.0, 5.0, 8.0];
    const SEQ_LEN: usize = 3;
    const WIDTH: usize = 2;

    fn pooled(config: &str) -> Vec<f32> {
        let pooling = Pooling::from_json(config).unwrap();
        let xs = Tensor::from_slice(&STATES, (1, SEQ_LEN, WIDTH), &Device::Cpu).unwrap();
        pooling
            .forward(&xs)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    fn config(mode: &str) -> String {
        let mut config = serde_json::json!({
            "word_embedding_dimension": WIDTH,
            "pooling_mode_cls_token": false,
            "pooling_mode_mean_tokens": false,
            "pooling_mode_max_tokens": false,
            "pooling_mode_mean_sqrt_len_tokens": false,
        });
        config[mode] = true.into();
        config.to_string()
    }

    #[test]
    fn each_pooling_mode_reduces_the_tokens_as_sentence_transformers_does() {
        assert_eq!(pooled(&config("pooling_mode_cls_token")), [1.0, -4.0]);
        assert_eq!(pooled(&config("pooling_mode_mean_tokens")), [3.0, 2.0]);
        assert_eq!(pooled(&config("pooling_mode_max_tokens")), [5.0, 8.0]);
        let sqrt_len = (SEQ_LEN as f32).sqrt();
        let sums = [9.0 / sqrt_len, 6.0 / sqrt_len];
        let got = pooled(&config("pooling_mode_mean_sqrt_len_tokens"));
        assert!(
            got.iter().zip(sums).all(|(g, s)| (g - s).abs() < 1e-6),
            "{got:?}"
        );
        assert_eq!(pooled(&config("pooling_mode_lasttoken")), [5.0, 8.0]);
    }

    #[test]
    fn a_long_f16_input_pools_to_its_mean() -> Result<()> {
        const LONG: usize = 1010;
        const STATE: f32 = 72.0;
        let xs = Tensor::full(STATE, (1, LONG, WIDTH), &Device::Cpu)?.to_dtype(DType::F16)?;
        let mean = Pooling::mean(WIDTH).forward(&xs)?;
        assert_eq!(mean.dtype(), DType::F16);
        let mean = mean.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        assert_eq!(mean, [[STATE; WIDTH]]);
        Ok(())
    }

    #[test]
    fn a_config_names_its_modes_or_flags_them() {
        let named = |mode: serde_json::Value| {
            serde_json::json!({"embedding_dimension": WIDTH, "pooling_mode": mode}).to_string()
        };
        assert_eq!(pooled(&named("mean".into())), [3.0, 2.0]);
        assert_eq!(pooled(&named("lasttoken".into())), [5.0, 8.0]);
        assert_eq!(
            pooled(&named(serde_json::json!(["mean", "cls"]))),
            [3.0, 2.0, 1.0, -4.0]
        );
        // flags concatenate in sentence-transformers' own order, max before mean
        let mut both: serde_json::Value =
            serde_json::from_str(&config("pooling_mode_mean_tokens")).unwrap();
        both["pooling_mode_max_tokens"] = true.into();
        assert_eq!(pooled(&both.to_string()), [5.0, 8.0, 3.0, 2.0]);
    }

    #[test]
    fn a_bf16_embedding_normalizes_to_length_one() -> Result<()> {
        let xs = Tensor::arange(1f32, 769f32, &Device::Cpu)?
            .sin()?
            .reshape((1, 768))?;
        let unit = Normalize.forward(&xs.to_dtype(DType::BF16)?)?;
        let length = unit.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        assert!((length - 1.0).abs() < 1e-5, "{length}");
        Ok(())
    }
}
