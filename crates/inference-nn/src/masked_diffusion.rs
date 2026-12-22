//! Masked-diffusion text generation (LLaDA, LLaDA-MoE, Dream, RND1).
//!
//! Runs full-sequence bidirectional denoising over a prompt plus masked canvas
//! without KV caching, committing the denoised token block through the engine's
//! `BlockGeneration` path.

use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::amoe::AnyMoeBaseModelMixin;
use crate::decoder::{AttentionBlock, CausalLm, Ffn, LayerAttention, LayerFfn};
use crate::kv_cache::EitherCache;
use crate::model::{IsqModel, ModelForwardContext, NormalModel};
use crate::paged_attention::{ModelConfigLike, ModelConfigMetadata};
use crate::speculative::SpeculativeTargetMixin;

const DEFAULT_STEPS: usize = 32;
const DEFAULT_CANVAS_LENGTH: usize = 32;
const DEFAULT_BLOCK_LENGTH: usize = 32;
const GUMBEL_EPS: f64 = 1e-20;

/// Confidence measure used to decide which masked tokens are unmasked each step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum RemaskStrategy {
    #[default]
    LowConfidence,
    Entropy,
    Random,
}

/// Parameters controlling masked-diffusion denoising.
#[derive(Debug, Clone)]
pub struct MaskedDiffusionParams {
    pub steps: usize,
    pub canvas_length: usize,
    pub block_length: usize,
    pub temperature: f64,
    pub cfg_scale: f64,
    pub remask: RemaskStrategy,
}

impl Default for MaskedDiffusionParams {
    fn default() -> Self {
        Self {
            steps: DEFAULT_STEPS,
            canvas_length: DEFAULT_CANVAS_LENGTH,
            block_length: DEFAULT_BLOCK_LENGTH,
            temperature: 0.0,
            cfg_scale: 0.0,
            remask: RemaskStrategy::LowConfidence,
        }
    }
}

#[derive(inference_json::FromJson)]
struct RawGenerationConfig {
    steps: Option<usize>,
    max_denoising_steps: Option<usize>,
    canvas_length: Option<usize>,
    block_length: Option<usize>,
    block_size: Option<usize>,
    temperature: Option<f64>,
    cfg_scale: Option<f64>,
    remask: Option<RemaskStrategy>,
}

impl MaskedDiffusionParams {
    pub fn from_generation_config(raw: &str) -> Self {
        let defaults = Self::default();
        let Ok(parsed) = serde_json::from_str::<RawGenerationConfig>(raw) else {
            return defaults;
        };
        let canvas_length = parsed
            .canvas_length
            .unwrap_or(defaults.canvas_length)
            .max(1);
        let block_length = parsed
            .block_length
            .or(parsed.block_size)
            .unwrap_or(canvas_length)
            .clamp(1, canvas_length);
        Self {
            steps: parsed
                .steps
                .or(parsed.max_denoising_steps)
                .unwrap_or(defaults.steps)
                .max(1),
            canvas_length,
            block_length,
            temperature: parsed.temperature.unwrap_or(defaults.temperature).max(0.0),
            cfg_scale: parsed.cfg_scale.unwrap_or(defaults.cfg_scale).max(0.0),
            remask: parsed.remask.unwrap_or(defaults.remask),
        }
    }
}

/// Per-architecture masked-diffusion metadata.
#[derive(Debug, Clone, Copy)]
pub struct MaskedDiffusionSpec {
    pub mask_token_id: u32,
    /// When true, logits at index `i - 1` predict token `i` (AR-style shift, as in Dream).
    pub shift_logits: bool,
}

fn num_transfer_tokens(remaining_masks: usize, remaining_steps: usize) -> usize {
    if remaining_steps <= 1 {
        remaining_masks
    } else {
        remaining_masks.div_ceil(remaining_steps)
    }
}

fn gumbel_argmax(logits_f32: &Tensor, temperature: f64) -> Result<Tensor> {
    if temperature <= 0.0 {
        return logits_f32.argmax(D::Minus1)?.to_dtype(DType::U32);
    }
    let scaled = (logits_f32 / temperature)?;
    let u = scaled.rand_like(GUMBEL_EPS, 1.0)?;
    let gumbel = u.log()?.neg()?.log()?.neg()?;
    (&scaled + gumbel)?.argmax(D::Minus1)?.to_dtype(DType::U32)
}

/// Denoise a canvas of `params.canvas_length` mask tokens appended to `prompt_ids`.
///
/// `forward_logits` takes a `[bs, total_len]` U32 tensor and returns `[bs, total_len, vocab]`.
/// Returns `(generated_tokens, denoise_duration)` with `generated_tokens` of shape `[bs, canvas_length]`.
pub fn denoise_sequence<F>(
    prompt_ids: &Tensor,
    params: &MaskedDiffusionParams,
    spec: MaskedDiffusionSpec,
    device: &Device,
    mut forward_logits: F,
) -> Result<(Tensor, Duration)>
where
    F: FnMut(&Tensor) -> Result<Tensor>,
{
    let (bs, prompt_len) = prompt_ids.dims2()?;
    let gen_len = params.canvas_length.max(1);
    let block_len = params.block_length.clamp(1, gen_len);
    let total_len = prompt_len + gen_len;

    let prompt_host = prompt_ids.to_dtype(DType::U32)?.to_vec2::<u32>()?;
    let mut seqs: Vec<Vec<u32>> = prompt_host
        .into_iter()
        .map(|mut row| {
            row.resize(total_len, spec.mask_token_id);
            row
        })
        .collect();

    let num_blocks = gen_len.div_ceil(block_len);
    let steps_per_block = (params.steps / num_blocks).max(1);
    let start = Instant::now();

    for block_idx in 0..num_blocks {
        let blk_start = prompt_len + block_idx * block_len;
        let blk_end = (blk_start + block_len).min(total_len);
        let blk_width = blk_end - blk_start;

        for step in 0..steps_per_block {
            let remaining_masks: Vec<Vec<usize>> = seqs
                .iter()
                .map(|row| {
                    (0..blk_width)
                        .filter(|&j| row[blk_start + j] == spec.mask_token_id)
                        .collect()
                })
                .collect();
            if remaining_masks.iter().all(Vec::is_empty) {
                break;
            }

            let flat: Vec<u32> = seqs.iter().flat_map(|r| r.iter().copied()).collect();
            let input = Tensor::from_vec(flat, (bs, total_len), device)?;
            let mut logits = forward_logits(&input)?.to_dtype(DType::F32)?;

            if params.cfg_scale > 0.0 && prompt_len > 0 {
                let mut uncond_seqs = seqs.clone();
                for row in &mut uncond_seqs {
                    for tok in row.iter_mut().take(prompt_len) {
                        *tok = spec.mask_token_id;
                    }
                }
                let uncond_flat: Vec<u32> =
                    uncond_seqs.iter().flat_map(|r| r.iter().copied()).collect();
                let uncond_input = Tensor::from_vec(uncond_flat, (bs, total_len), device)?;
                let uncond_logits = forward_logits(&uncond_input)?.to_dtype(DType::F32)?;
                logits =
                    (&uncond_logits + ((&logits - &uncond_logits)? * (params.cfg_scale + 1.0))?)?;
            }

            // Slice logits corresponding to block positions [blk_start..blk_end].
            let src_start = if spec.shift_logits {
                blk_start.saturating_sub(1)
            } else {
                blk_start
            };
            let blk_logits = logits.narrow(1, src_start, blk_width)?;
            let x0 = gumbel_argmax(&blk_logits, params.temperature)?.to_vec2::<u32>()?;

            let log_probs = inference_tensor::nn::ops::log_softmax(&blk_logits, D::Minus1)?;
            let probs = log_probs.exp()?;
            let scores: Vec<Vec<f32>> = match params.remask {
                RemaskStrategy::LowConfidence => {
                    let x0_idx = Tensor::from_vec(
                        x0.iter()
                            .flat_map(|r| r.iter().copied())
                            .collect::<Vec<_>>(),
                        (bs, blk_width, 1),
                        device,
                    )?;
                    probs
                        .gather(&x0_idx, D::Minus1)?
                        .squeeze(D::Minus1)?
                        .to_vec2::<f32>()?
                }
                RemaskStrategy::Entropy => {
                    (&probs * &log_probs)?.sum(D::Minus1)?.to_vec2::<f32>()?
                }
                RemaskStrategy::Random => {
                    Tensor::rand(0f32, 1f32, (bs, blk_width), device)?.to_vec2::<f32>()?
                }
            };

            let rem_steps = steps_per_block - step;
            for b in 0..bs {
                let masked = &remaining_masks[b];
                if masked.is_empty() {
                    continue;
                }
                let k = num_transfer_tokens(masked.len(), rem_steps).min(masked.len());
                let mut ranked: Vec<(usize, f32)> =
                    masked.iter().map(|&j| (j, scores[b][j])).collect();
                ranked.sort_by(|a, c| c.1.total_cmp(&a.1));
                for &(j, _) in ranked.iter().take(k) {
                    seqs[b][blk_start + j] = x0[b][j];
                }
            }
        }
    }

    let elapsed = start.elapsed();
    let out_flat: Vec<u32> = seqs
        .iter()
        .flat_map(|row| row[prompt_len..total_len].iter().copied())
        .collect();
    let out = Tensor::from_vec(out_flat, (bs, gen_len), device)?;
    Ok((out, elapsed))
}

/// Wraps a [`CausalLm`] to serve masked-diffusion text generation through the engine's
/// `BlockGeneration` path.
pub struct MaskedDiffusionLm<A = AttentionBlock, F = Ffn> {
    inner: CausalLm<A, F>,
    spec: MaskedDiffusionSpec,
    params: RwLock<MaskedDiffusionParams>,
    last_denoise_time: Mutex<Option<Duration>>,
}

impl<A, F> MaskedDiffusionLm<A, F> {
    pub fn new(inner: CausalLm<A, F>, spec: MaskedDiffusionSpec) -> Self {
        Self {
            inner,
            spec,
            params: RwLock::new(MaskedDiffusionParams::default()),
            last_denoise_time: Mutex::new(None),
        }
    }

    pub fn spec(&self) -> MaskedDiffusionSpec {
        self.spec
    }

    pub fn inner(&self) -> &CausalLm<A, F> {
        &self.inner
    }
}

impl<A: LayerAttention, F: LayerFfn> IsqModel for MaskedDiffusionLm<A, F> {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.inner.residual_tensors()
    }

    fn residual_tensors_moe_experts_only(&self) -> Option<Vec<(String, Tensor)>> {
        self.inner.residual_tensors_moe_experts_only()
    }
}

impl<A: LayerAttention, F: LayerFfn> AnyMoeBaseModelMixin for MaskedDiffusionLm<A, F> {}

impl<A: LayerAttention, F: LayerFfn> SpeculativeTargetMixin for MaskedDiffusionLm<A, F> {}

impl<A: LayerAttention, F: LayerFfn> NormalModel for MaskedDiffusionLm<A, F> {
    fn forward(&self, input_ids: &Tensor, _ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let params = self
            .params
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let (tokens, elapsed) =
            denoise_sequence(input_ids, &params, self.spec, self.inner.device(), |seq| {
                self.inner.forward_bidirectional(seq)
            })?;
        *self
            .last_denoise_time
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(elapsed);
        Ok(tokens)
    }

    fn device(&self) -> &Device {
        self.inner.device()
    }

    fn cache(&self) -> &EitherCache {
        self.inner.cache()
    }

    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }

    fn config(&self) -> &ModelConfigMetadata {
        self.inner.config()
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.inner.model_config()
    }

    fn bidirectional_prompt(&self) -> bool {
        true
    }

    fn is_block_diffusion(&self) -> bool {
        true
    }

    fn configure_block_diffusion(&self, generation_config_json: &str) {
        let parsed = MaskedDiffusionParams::from_generation_config(generation_config_json);
        *self
            .params
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = parsed;
    }

    fn take_block_denoise_time(&self) -> Option<Duration> {
        self.last_denoise_time
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denoise_unmasks_all_tokens_without_shift() -> Result<()> {
        let device = Device::Cpu;
        let prompt = Tensor::from_vec(vec![1u32, 2u32], (1, 2), &device)?;
        let params = MaskedDiffusionParams {
            steps: 2,
            canvas_length: 4,
            block_length: 4,
            temperature: 0.0,
            cfg_scale: 0.0,
            remask: RemaskStrategy::LowConfidence,
        };
        let spec = MaskedDiffusionSpec {
            mask_token_id: 9,
            shift_logits: false,
        };
        let vocab = 12usize;
        let (out, _) = denoise_sequence(&prompt, &params, spec, &device, |seq| {
            let (_bs, len) = seq.dims2()?;
            let mut data = vec![0.0f32; len * vocab];
            for pos in 0..len {
                // Predict token (pos % 7) at position pos.
                data[pos * vocab + (pos % 7)] = 10.0;
            }
            Tensor::from_vec(data, (1, len, vocab), &device)
        })?;
        assert_eq!(out.dims2()?, (1, 4));
        assert_eq!(out.to_vec2::<u32>()?, vec![vec![2, 3, 4, 5]]);
        Ok(())
    }

    #[test]
    fn denoise_shifts_logits_for_dream_style_models() -> Result<()> {
        let device = Device::Cpu;
        let prompt = Tensor::from_vec(vec![1u32, 2u32], (1, 2), &device)?;
        let params = MaskedDiffusionParams {
            steps: 2,
            canvas_length: 3,
            block_length: 3,
            temperature: 0.0,
            cfg_scale: 0.0,
            remask: RemaskStrategy::LowConfidence,
        };
        let spec = MaskedDiffusionSpec {
            mask_token_id: 9,
            shift_logits: true,
        };
        let vocab = 12usize;
        let (out, _) = denoise_sequence(&prompt, &params, spec, &device, |seq| {
            let (_bs, len) = seq.dims2()?;
            let mut data = vec![0.0f32; len * vocab];
            for pos in 0..len {
                // With shift_logits, logits[pos] predicts token pos + 1.
                data[pos * vocab + ((pos + 1) % 10)] = 10.0;
            }
            Tensor::from_vec(data, (1, len, vocab), &device)
        })?;
        assert_eq!(out.dims2()?, (1, 3));
        // Canvas starts at pos 2, reading logits at pos 1, 2, 3 -> predicting 2, 3, 4.
        assert_eq!(out.to_vec2::<u32>()?, vec![vec![2, 3, 4]]);
        Ok(())
    }
}
