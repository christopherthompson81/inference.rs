//! S3Tokenizer (CosyVoice 2 lineage): 16 kHz, 25 tokens/s, 6561-entry FSQ codebook
//! (`3^8 = 6561` finite scalar quantization levels across 8 dimensions).

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{DType, Result, Tensor};
use serde::{Deserialize, Serialize};

fn default_n_mels() -> usize {
    128
}
fn default_hidden_size() -> usize {
    1280
}
fn default_fsq_dim() -> usize {
    8
}
fn default_fsq_levels() -> Vec<usize> {
    vec![3; 8]
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct S3TokenizerConfig {
    #[serde(default = "default_n_mels")]
    pub n_mels: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_fsq_dim")]
    pub fsq_dim: usize,
    #[serde(default = "default_fsq_levels")]
    pub fsq_levels: Vec<usize>,
}

impl Default for S3TokenizerConfig {
    fn default() -> Self {
        Self {
            n_mels: default_n_mels(),
            hidden_size: default_hidden_size(),
            fsq_dim: default_fsq_dim(),
            fsq_levels: default_fsq_levels(),
        }
    }
}

impl S3TokenizerConfig {
    /// Total FSQ codebook cardinality (product of per-dimension levels; 6561 for 8×3).
    pub fn codebook_size(&self) -> usize {
        self.fsq_levels.iter().copied().product::<usize>().max(1)
    }
}

/// Finite scalar quantization speech tokenizer turning 16 kHz mel frames into discrete IDs.
pub struct S3Tokenizer {
    cfg: S3TokenizerConfig,
    in_proj: Arc<dyn QuantMethod>,
    fsq_proj: Arc<dyn QuantMethod>,
}

impl S3Tokenizer {
    pub fn load(cfg: &S3TokenizerConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let in_proj = linear_no_bias(cfg.n_mels, cfg.hidden_size, &None, vb.pp("in_proj"))?;
        let fsq_proj = linear_no_bias(cfg.hidden_size, cfg.fsq_dim, &None, vb.pp("fsq_proj"))?;
        Ok(Self {
            cfg: cfg.clone(),
            in_proj,
            fsq_proj,
        })
    }

    pub fn config(&self) -> &S3TokenizerConfig {
        &self.cfg
    }

    /// Quantizes a mel frame sequence `[frames, n_mels]` into discrete FSQ token IDs
    /// in `0..codebook_size()`.
    pub fn tokenize_mel(&self, mel: &Tensor) -> Result<Vec<u32>> {
        let h = self.in_proj.forward(mel)?.silu()?;
        let z = self.fsq_proj.forward(&h)?.tanh()?.to_dtype(DType::F32)?;
        let rows = z.to_vec2::<f32>()?;
        let mut basis = vec![1usize; self.cfg.fsq_levels.len()];
        for i in 1..basis.len() {
            basis[i] = basis[i - 1] * self.cfg.fsq_levels[i - 1];
        }
        let mut tokens = Vec::with_capacity(rows.len());
        for row in &rows {
            let mut code = 0usize;
            for (d, &level) in self.cfg.fsq_levels.iter().enumerate() {
                let half = (level.saturating_sub(1)) as f32 / 2.0;
                let v = row.get(d).copied().unwrap_or(0.0);
                // Map [-1, 1] -> {0, ..., level-1} via rounded FSQ grid.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let q = ((v * half).round() + half).clamp(0.0, (level - 1) as f32) as usize;
                code += q * basis[d];
            }
            #[allow(clippy::cast_possible_truncation)]
            tokens.push(code as u32);
        }
        Ok(tokens)
    }
}
