//! Ideogram 4.6 flow-matching text-to-image and multi-reference image-editing pipeline.
//!
//! Supports both:
//! - Hugging Face Diffusers (`ideogram-ai/Ideogram-4.6-dev`)
//! - ComfyUI single-file checkpoints (`ideogram-ai/Ideogram-4.6-dev-Comfy`, BF16 and INT8-convrot)

pub mod text_encoder;
pub mod transformer;
pub mod vae;

use image::imageops::FilterType;
use inference_nn::attention::AttentionMask;
use inference_nn::model::DiffusionModel;
use inference_tensor::{DType, Device, Result, Tensor};
use tokenizers::Tokenizer;

use crate::DiffusionGenerationParams;
use crate::noise::SeededNoise;

pub use text_encoder::{Ideogram46TextEncoder, QWEN3_VL_ACTIVATION_LAYERS, TextEncoderConfig};
pub use transformer::{
    IMAGE_POSITION_OFFSET, INPUT_IMAGE_LATENT_INDICATOR, Ideogram46Transformer,
    LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR, SEQUENCE_PADDING_INDICATOR, TransformerConfig,
    compute_mrope_cos_sin,
};
pub use vae::{Flux2Vae, Flux2VaeConfig};

pub const DEFAULT_STEPS: usize = 12;
pub const DEFAULT_GUIDANCE_SCALE: f64 = 1.0;
pub const DEFAULT_MU: f64 = 1.25;
pub const DEFAULT_STD: f64 = 2.25;
pub const DEFAULT_ALPHA: f64 = 0.25;
pub const DEFAULT_LOGSNR_MIN: f64 = -15.0;
pub const DEFAULT_LOGSNR_MAX: f64 = 18.0;
pub const MAX_SEQUENCE_LENGTH: usize = 2048;
pub const DEFAULT_MIN_IMAGE_SIDE: usize = 256;
pub const MAX_IMAGE_SIDE: usize = 8192;
pub const MAX_IMAGE_PIXELS: usize = 4096 * 4096;
pub const MAX_ASPECT_RATIO: f64 = 6.0;
pub const MAX_REFERENCE_TOKENS: usize = 20_480;
pub const PATCH_SIZE: usize = 2;
pub const REFERENCE_PATCH_SIZE: usize = 4;

/// Acklam's rational approximation to the inverse standard normal CDF `Phi^{-1}(p)` in f64
/// (relative error < 1.15e-9 across `(0, 1)`).
pub fn ndtri(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Resolution-aware mean shift for Ideogram 4.6's logit-normal schedule.
pub fn resolution_aware_mu(height: usize, width: usize, base_mu: f64, alpha: f64) -> f64 {
    let pixels = (height * width) as f64;
    let base_pixels = (512 * 512) as f64;
    base_mu + alpha * (pixels / base_pixels).ln()
}

/// Returns `num_inference_steps + 1` decreasing sigmas in `[0, 1]` ending at `0.0`.
pub fn logit_normal_sigmas(
    num_inference_steps: usize,
    mu: f64,
    std: f64,
    logsnr_min: f64,
    logsnr_max: f64,
) -> Vec<f32> {
    let t_min = 1.0 / (1.0 + (0.5 * logsnr_max).exp());
    let t_max = 1.0 / (1.0 + (0.5 * logsnr_min).exp());
    let n = num_inference_steps.max(1);
    let mut ts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let s = (i as f64) / (n as f64);
        let z = ndtri(s);
        let y = mu + std * z;
        let sigmoid = if y >= 0.0 {
            1.0 / (1.0 + (-y).exp())
        } else {
            let e = y.exp();
            e / (1.0 + e)
        };
        let t = (1.0 - sigmoid).clamp(t_min, t_max);
        ts.push(t);
    }
    // sigmas = (1 - t).flip(0)[:-1], then append terminal 0.0
    let mut sigmas = Vec::with_capacity(n + 1);
    for &t in ts.iter().rev().take(n) {
        sigmas.push((1.0 - t) as f32);
    }
    sigmas.push(0.0f32);
    sigmas
}

fn reference_position_ids(grids: &[(usize, usize)], start_position: i64) -> Vec<[i64; 3]> {
    let mut blocks = Vec::new();
    let mut next_start: i64 = 0;
    let mut min_val = i64::MAX;
    for &(gh, gw) in grids {
        let offset = next_start + 1;
        for h in 0..gh {
            for w in 0..gw {
                let p = [offset, h as i64 + offset, w as i64 + offset];
                min_val = min_val.min(p[0]).min(p[1]).min(p[2]);
                blocks.push(p);
            }
        }
        next_start = offset + gh.max(gw) as i64;
    }
    for p in &mut blocks {
        p[0] = p[0] - min_val + start_position;
        p[1] = p[1] - min_val + start_position;
        p[2] = p[2] - min_val + start_position;
    }
    blocks
}

fn snap_reference_size(width: usize, height: usize, pixels_per_side: usize) -> (usize, usize) {
    let scale = (MAX_IMAGE_PIXELS as f64 / (width * height).max(1) as f64)
        .sqrt()
        .min(1.0);
    let nw = (((width as f64 * scale) as usize) / pixels_per_side * pixels_per_side)
        .max(pixels_per_side);
    let nh = (((height as f64 * scale) as usize) / pixels_per_side * pixels_per_side)
        .max(pixels_per_side);
    (nw, nh)
}

fn image_to_tensor_neg1_1(img: &image::DynamicImage, device: &Device) -> Result<Tensor> {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let raw = rgb.as_raw();
    let mut chw = vec![0.0f32; 3 * h * w];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let dst = y * w + x;
            chw[dst] = (raw[idx] as f32) / 127.5 - 1.0;
            chw[h * w + dst] = (raw[idx + 1] as f32) / 127.5 - 1.0;
            chw[2 * h * w + dst] = (raw[idx + 2] as f32) / 127.5 - 1.0;
        }
    }
    Tensor::from_vec(chw, (1, 3, h, w), device)
}

struct PackedConditioning {
    llm_features: Tensor,
    reference_latents: Option<Tensor>,
    position_ids: Vec<Vec<[i64; 3]>>,
    segment_ids: Option<Vec<Vec<i64>>>,
    indicator: Vec<Vec<i64>>,
    cond_len: usize,
}

pub struct Ideogram46Pipeline {
    pub transformer: Ideogram46Transformer,
    pub vae: Flux2Vae,
    pub text_encoder: Ideogram46TextEncoder,
    pub tokenizer: Tokenizer,
    pub min_image_side: usize,
    pub mu: f64,
    pub std: f64,
    pub alpha: f64,
    pub max_sequence_length: usize,
    device: Device,
}

impl Ideogram46Pipeline {
    pub fn new(
        transformer: Ideogram46Transformer,
        vae: Flux2Vae,
        text_encoder: Ideogram46TextEncoder,
        tokenizer: Tokenizer,
    ) -> Self {
        let device = transformer.device().clone();
        Self {
            transformer,
            vae,
            text_encoder,
            tokenizer,
            min_image_side: DEFAULT_MIN_IMAGE_SIDE,
            mu: DEFAULT_MU,
            std: DEFAULT_STD,
            alpha: DEFAULT_ALPHA,
            max_sequence_length: MAX_SEQUENCE_LENGTH,
            device,
        }
    }

    fn vae_scale_factor(&self) -> usize {
        self.vae.config.scale_factor()
    }

    fn encode_prompt_and_refs(
        &self,
        prompts: &[String],
        ref_images: &[image::DynamicImage],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<PackedConditioning> {
        let batch_size = prompts.len();
        let has_refs = !ref_images.is_empty();
        let pixels_per_ref = self.vae_scale_factor() * REFERENCE_PATCH_SIZE;

        // Encode shared reference images once per batch (all prompts in a DiffusionModel request share params.references).
        let (encoded_ref_tokens, ref_grids) = if has_refs {
            let mut latents = Vec::with_capacity(ref_images.len());
            let mut grids = Vec::with_capacity(ref_images.len());
            let mut total_ref_tokens = 0usize;
            for img in ref_images {
                let (tw, th) = snap_reference_size(
                    img.width() as usize,
                    img.height() as usize,
                    pixels_per_ref,
                );
                let resized = if (tw as u32, th as u32) != (img.width(), img.height()) {
                    img.resize_exact(tw as u32, th as u32, FilterType::CatmullRom)
                } else {
                    img.clone()
                };
                let pv = image_to_tensor_neg1_1(&resized, self.vae.device())?;
                let (tok, grid) = self.vae.encode_reference(&pv)?;
                total_ref_tokens += grid.0 * grid.1;
                if total_ref_tokens > MAX_REFERENCE_TOKENS {
                    inference_tensor::bail!(
                        "Ideogram 4.6 reference tokens ({total_ref_tokens}) exceed max {MAX_REFERENCE_TOKENS}"
                    );
                }
                latents.push(tok);
                grids.push(grid);
            }
            let cat = if latents.len() == 1 {
                latents.remove(0)
            } else {
                let refs: Vec<&Tensor> = latents.iter().collect();
                Tensor::cat(&refs, 0)?
            };
            (Some(cat), grids)
        } else {
            (None, Vec::new())
        };
        let num_ref = ref_grids.iter().map(|&(h, w)| h * w).sum::<usize>();

        // Tokenize chat-formatted prompts
        let mut tokenized = Vec::with_capacity(batch_size);
        let mut text_lengths = Vec::with_capacity(batch_size);
        for p in prompts {
            let mut text = format!("<|im_start|>user\n{p}<|im_end|>\n");
            if !has_refs {
                text.push_str("<|im_start|>assistant\n");
            }
            let enc = self
                .tokenizer
                .encode(text, false)
                .map_err(inference_tensor::Error::msg)?;
            let ids: Vec<u32> = enc.get_ids().to_vec();
            if ids.len() > self.max_sequence_length {
                inference_tensor::bail!(
                    "prompt has {} tokens, exceeds max_sequence_length={}",
                    ids.len(),
                    self.max_sequence_length
                );
            }
            text_lengths.push(ids.len());
            tokenized.push(ids);
        }

        let max_text = text_lengths.iter().copied().max().unwrap_or(0);
        let cond_len = max_text + num_ref;
        let num_image_tokens = grid_h * grid_w;
        let total_seq_len = cond_len + num_image_tokens;

        // Left-pad token_ids to max_text
        let mut padded_ids = Vec::with_capacity(batch_size);
        for ids in &tokenized {
            let pad = max_text - ids.len();
            let mut row = vec![0u32; max_text];
            row[pad..].copy_from_slice(ids);
            padded_ids.push(row);
        }

        let text_features = self
            .text_encoder
            .encode(&padded_ids, &text_lengths)?
            .to_device(&self.device)?;

        // Build position_ids, segment_ids, indicator for [pad][text][ref][image]
        let mut image_pos = Vec::with_capacity(num_image_tokens);
        for h in 0..grid_h {
            for w in 0..grid_w {
                image_pos.push([
                    IMAGE_POSITION_OFFSET,
                    h as i64 + IMAGE_POSITION_OFFSET,
                    w as i64 + IMAGE_POSITION_OFFSET,
                ]);
            }
        }

        let mut position_ids = Vec::with_capacity(batch_size);
        let mut segment_ids = Vec::with_capacity(batch_size);
        let mut indicator = Vec::with_capacity(batch_size);
        let mut any_pad = false;

        for &num_text in &text_lengths {
            let text_start = cond_len - num_text - num_ref;
            let ref_start = text_start + num_text;
            if text_start > 0 {
                any_pad = true;
            }
            let mut pos = vec![[0i64; 3]; total_seq_len];
            let mut seg = vec![SEQUENCE_PADDING_INDICATOR; total_seq_len];
            let mut ind = vec![SEQUENCE_PADDING_INDICATOR; total_seq_len];

            for j in 0..num_text {
                let p = j as i64;
                pos[text_start + j] = [p, p, p];
                ind[text_start + j] = LLM_TOKEN_INDICATOR;
            }
            if num_ref > 0 {
                let rpos = reference_position_ids(&ref_grids, num_text as i64);
                pos[ref_start..cond_len].copy_from_slice(&rpos);
                for slot in &mut ind[ref_start..cond_len] {
                    *slot = INPUT_IMAGE_LATENT_INDICATOR;
                }
            }
            pos[cond_len..].copy_from_slice(&image_pos);
            for slot in &mut ind[cond_len..] {
                *slot = OUTPUT_IMAGE_INDICATOR;
            }
            for slot in &mut seg[text_start..] {
                *slot = 1;
            }
            position_ids.push(pos);
            segment_ids.push(seg);
            indicator.push(ind);
        }

        // `text_features` already has shape [B, max_text, llm_dim] left-padded, and `text_start = max_text - num_text`.
        let llm_features = text_features.to_dtype(self.transformer.dtype())?;
        let reference_latents = if let Some(ref_tok) = encoded_ref_tokens {
            let ref_dim = ref_tok.dim(1)?;
            let mut full = if max_text > 0 {
                let zeros = Tensor::zeros((max_text, ref_dim), DType::F32, &self.device)?;
                Tensor::cat(&[&zeros, &ref_tok.to_device(&self.device)?], 0)?
            } else {
                ref_tok.to_device(&self.device)?
            };
            full = full
                .unsqueeze(0)?
                .repeat((batch_size, 1, 1))?
                .to_dtype(self.transformer.dtype())?;
            Some(full)
        } else {
            None
        };

        Ok(PackedConditioning {
            llm_features,
            reference_latents,
            position_ids,
            segment_ids: any_pad.then_some(segment_ids),
            indicator,
            cond_len,
        })
    }

    fn build_segment_mask(&self, segment_ids: Option<&[Vec<i64>]>) -> Result<AttentionMask> {
        let Some(segs) = segment_ids else {
            return Ok(AttentionMask::None);
        };
        let b = segs.len();
        let l = segs.first().map_or(0, Vec::len);
        let mut bias = vec![0.0f32; b * l * l];
        for (bi, row) in segs.iter().enumerate() {
            for qi in 0..l {
                for kj in 0..l {
                    if row[qi] != row[kj] {
                        bias[(bi * l + qi) * l + kj] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        let t = Tensor::from_vec(bias, (b, 1, l, l), &self.device)?
            .to_dtype(self.transformer.dtype())?;
        Ok(AttentionMask::Custom(t))
    }
}

impl DiffusionModel for Ideogram46Pipeline {
    fn validate(&self, params: &DiffusionGenerationParams) -> std::result::Result<(), String> {
        let step_px = self.vae_scale_factor() * PATCH_SIZE;
        let (w, h) = (params.width, params.height);
        if !w.is_multiple_of(step_px) || !h.is_multiple_of(step_px) {
            return Err(format!(
                "Ideogram 4.6 requires width ({w}) and height ({h}) divisible by {step_px}"
            ));
        }
        let min_s = w.min(h);
        let max_s = w.max(h);
        if min_s < self.min_image_side
            || max_s > MAX_IMAGE_SIDE
            || w * h > MAX_IMAGE_PIXELS
            || (max_s as f64) > MAX_ASPECT_RATIO * (min_s as f64)
        {
            return Err(format!(
                "Ideogram 4.6 size {w}x{h} out of supported bounds (sides {}..={MAX_IMAGE_SIDE}, max pixels {MAX_IMAGE_PIXELS}, max aspect {MAX_ASPECT_RATIO}:1)",
                self.min_image_side
            ));
        }
        Ok(())
    }

    fn forward(
        &mut self,
        prompts: Vec<String>,
        params: DiffusionGenerationParams,
    ) -> Result<Tensor> {
        let batch_size = prompts.len();
        let (width, height) = (params.width, params.height);
        let step_px = self.vae_scale_factor() * PATCH_SIZE;
        let (grid_h, grid_w) = (height / step_px, width / step_px);
        let num_image_tokens = grid_h * grid_w;
        let latent_dim = self.transformer.config.in_channels;

        let steps = params.steps.unwrap_or(DEFAULT_STEPS);
        let guidance_scale = params.guidance_scale.unwrap_or(DEFAULT_GUIDANCE_SCALE);
        let do_cfg = (guidance_scale - 1.0).abs() > 1e-6;

        let cond = self.encode_prompt_and_refs(&prompts, &params.references.0, grid_h, grid_w)?;
        let (cos, sin) = compute_mrope_cos_sin(
            &cond.position_ids,
            self.transformer.config.attention_head_dim,
            self.transformer.config.rope_theta,
            self.transformer.config.mrope_section,
            self.transformer.dtype(),
            &self.device,
        )?;
        let attn_mask = self.build_segment_mask(cond.segment_ids.as_deref())?;

        let neg_bundle = if do_cfg {
            let neg_prompts = vec![String::new(); batch_size];
            let neg = self.encode_prompt_and_refs(&neg_prompts, &[], grid_h, grid_w)?;
            let (ncos, nsin) = compute_mrope_cos_sin(
                &neg.position_ids,
                self.transformer.config.attention_head_dim,
                self.transformer.config.rope_theta,
                self.transformer.config.mrope_section,
                self.transformer.dtype(),
                &self.device,
            )?;
            let nmask = self.build_segment_mask(neg.segment_ids.as_deref())?;
            Some((neg, ncos, nsin, nmask))
        } else {
            None
        };

        let schedule_mu = resolution_aware_mu(height, width, self.mu, self.alpha);
        let sigmas = logit_normal_sigmas(
            steps,
            schedule_mu,
            self.std,
            DEFAULT_LOGSNR_MIN,
            DEFAULT_LOGSNR_MAX,
        );

        let mut noise = SeededNoise::new(params.seed.unwrap_or(0));
        let mut latents = noise.normal((batch_size, num_image_tokens, latent_dim), &self.device)?;

        let cond_z_pad = Tensor::zeros(
            (batch_size, cond.cond_len, latent_dim),
            DType::F32,
            &self.device,
        )?;

        for step_idx in 0..steps {
            let sigma = sigmas[step_idx];
            let sigma_next = sigmas[step_idx + 1];
            let t_model = 1.0f32 - sigma;
            let t_tensor =
                Tensor::from_vec(vec![t_model; batch_size], (batch_size,), &self.device)?
                    .to_dtype(self.transformer.dtype())?;

            let packed =
                Tensor::cat(&[&cond_z_pad, &latents], 1)?.to_dtype(self.transformer.dtype())?;
            let model_out = self.transformer.forward(
                &packed,
                &t_tensor,
                &cond.llm_features,
                cond.reference_latents.as_ref(),
                &cos,
                &sin,
                &attn_mask,
                &cond.indicator,
            )?;
            let mut v = model_out
                .narrow(1, cond.cond_len, num_image_tokens)?
                .to_dtype(DType::F32)?;

            if let Some((ref neg, ref ncos, ref nsin, ref nmask)) = neg_bundle {
                let neg_pad = Tensor::zeros(
                    (batch_size, neg.cond_len, latent_dim),
                    DType::F32,
                    &self.device,
                )?;
                let neg_packed =
                    Tensor::cat(&[&neg_pad, &latents], 1)?.to_dtype(self.transformer.dtype())?;
                let neg_out = self.transformer.forward(
                    &neg_packed,
                    &t_tensor,
                    &neg.llm_features,
                    None,
                    ncos,
                    nsin,
                    nmask,
                    &neg.indicator,
                )?;
                let v_neg = neg_out
                    .narrow(1, neg.cond_len, num_image_tokens)?
                    .to_dtype(DType::F32)?;
                v = (&v_neg + ((&v - &v_neg)? * guidance_scale)?)?;
            }

            // FlowMatchEuler step(-v, sigma): latents = latents + (sigma_next - sigma) * (-v)
            let dt = (sigma - sigma_next) as f64;
            latents = (&latents + (v * dt)?)?;
        }

        let decoded = self.vae.decode_packed(&latents, grid_h, grid_w)?;
        (decoded.clamp(-1.0f32, 1.0f32)? + 1.0)? * 127.5
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn max_seq_len(&self) -> usize {
        self.max_sequence_length
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_quant::{ShardedSafeTensors, ShardedVarBuilder};
    use std::collections::HashMap;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    fn tiny_tokenizer() -> Tokenizer {
        let vocab = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "user",
            "assistant",
            "a",
            "red",
            "cat",
            "blue",
            "dog",
        ]
        .iter()
        .enumerate()
        .map(|(i, tok)| ((*tok).to_string(), i as u32))
        .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<|endoftext|>".to_string())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(Whitespace));
        tok
    }

    fn det_tensor(shape: &[usize], seed: u64, scale: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let data: Vec<f32> = (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect();
        Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
    }

    fn insert_linear(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        bias: bool,
        int8_convrot: bool,
        seed: u64,
    ) {
        if int8_convrot {
            let n = out_dim * in_dim;
            let mut state = seed.wrapping_add(0x517C_C1B7_2722_0A95);
            let u8_data: Vec<u8> = (0..n)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    // Signed i8 in [-16, 15] stored as two's-complement u8
                    (((state >> 56) as i8) % 16) as u8
                })
                .collect();
            map.insert(
                format!("{prefix}.weight"),
                Tensor::from_vec(u8_data, (out_dim, in_dim), &Device::Cpu).unwrap(),
            );
            map.insert(
                format!("{prefix}.weight_scale"),
                Tensor::from_vec(vec![0.005f32; out_dim], (out_dim, 1), &Device::Cpu).unwrap(),
            );
            let meta = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":16}"#;
            map.insert(
                format!("{prefix}.comfy_quant"),
                Tensor::from_vec(meta.to_vec(), (meta.len(),), &Device::Cpu).unwrap(),
            );
        } else {
            map.insert(
                format!("{prefix}.weight"),
                det_tensor(&[out_dim, in_dim], seed, 0.05),
            );
        }
        if bias {
            map.insert(
                format!("{prefix}.bias"),
                det_tensor(&[out_dim], seed ^ 0xBEEF, 0.01),
            );
        }
    }

    fn insert_ones(map: &mut HashMap<String, Tensor>, key: &str, dim: usize) {
        map.insert(
            key.to_string(),
            Tensor::ones((dim,), DType::F32, &Device::Cpu).unwrap(),
        );
    }

    fn insert_zeros(map: &mut HashMap<String, Tensor>, key: &str, dim: usize) {
        map.insert(
            key.to_string(),
            Tensor::zeros((dim,), DType::F32, &Device::Cpu).unwrap(),
        );
    }

    fn build_tiny_transformer_vb(
        cfg: &TransformerConfig,
        comfy: bool,
        int8_convrot: bool,
    ) -> ShardedVarBuilder {
        let mut m = HashMap::new();
        let h = cfg.hidden_size();
        let hd = cfg.attention_head_dim;
        let inter = cfg.intermediate_size;
        let adaln = cfg.adaln_dim;

        insert_linear(&mut m, "t_embedding.mlp_in", h, h, true, int8_convrot, 1);
        insert_linear(&mut m, "t_embedding.mlp_out", h, h, true, int8_convrot, 2);
        insert_linear(&mut m, "adaln_proj", adaln, h, true, int8_convrot, 6);
        m.insert(
            "embed_image_indicator.weight".to_string(),
            det_tensor(&[2, h], 7, 0.05),
        );
        m.insert(
            "reference_latent_indicator.weight".to_string(),
            det_tensor(&[2, h], 8, 0.05),
        );
        insert_linear(
            &mut m,
            "input_proj",
            h,
            cfg.in_channels,
            true,
            int8_convrot,
            3,
        );
        insert_linear(
            &mut m,
            "ref_latent_proj",
            h,
            cfg.ref_in_channels,
            true,
            int8_convrot,
            4,
        );
        insert_ones(&mut m, "llm_cond_norm.weight", cfg.llm_features_dim);
        insert_linear(
            &mut m,
            "llm_cond_proj",
            h,
            cfg.llm_features_dim,
            true,
            int8_convrot,
            5,
        );

        for i in 0..cfg.num_layers {
            let p = format!("layers.{i}");
            let s = (i as u64 + 1) * 100;
            if comfy {
                insert_linear(
                    &mut m,
                    &format!("{p}.attention.qkv"),
                    h * 3,
                    h,
                    false,
                    int8_convrot,
                    s + 1,
                );
                insert_linear(
                    &mut m,
                    &format!("{p}.attention.o"),
                    h,
                    h,
                    false,
                    int8_convrot,
                    s + 2,
                );
            } else {
                insert_linear(
                    &mut m,
                    &format!("{p}.attention.to_q"),
                    h,
                    h,
                    false,
                    false,
                    s + 1,
                );
                insert_linear(
                    &mut m,
                    &format!("{p}.attention.to_k"),
                    h,
                    h,
                    false,
                    false,
                    s + 2,
                );
                insert_linear(
                    &mut m,
                    &format!("{p}.attention.to_v"),
                    h,
                    h,
                    false,
                    false,
                    s + 3,
                );
                insert_linear(
                    &mut m,
                    &format!("{p}.attention.to_out.0"),
                    h,
                    h,
                    false,
                    false,
                    s + 4,
                );
            }
            insert_ones(&mut m, &format!("{p}.attention.norm_q.weight"), hd);
            insert_ones(&mut m, &format!("{p}.attention.norm_k.weight"), hd);

            insert_linear(
                &mut m,
                &format!("{p}.feed_forward.w1"),
                inter,
                h,
                false,
                int8_convrot,
                s + 5,
            );
            insert_linear(
                &mut m,
                &format!("{p}.feed_forward.w2"),
                h,
                inter,
                false,
                int8_convrot,
                s + 6,
            );
            insert_linear(
                &mut m,
                &format!("{p}.feed_forward.w3"),
                inter,
                h,
                false,
                int8_convrot,
                s + 7,
            );
            insert_ones(&mut m, &format!("{p}.attention_norm1.weight"), h);
            insert_ones(&mut m, &format!("{p}.ffn_norm1.weight"), h);
            insert_ones(&mut m, &format!("{p}.attention_norm2.weight"), h);
            insert_ones(&mut m, &format!("{p}.ffn_norm2.weight"), h);
            insert_linear(
                &mut m,
                &format!("{p}.adaln_modulation"),
                4 * h,
                adaln,
                true,
                int8_convrot,
                s + 8,
            );
        }

        insert_linear(
            &mut m,
            "final_layer.adaln_modulation",
            h,
            adaln,
            true,
            int8_convrot,
            901,
        );
        insert_linear(
            &mut m,
            "final_layer.linear",
            cfg.in_channels,
            h,
            true,
            int8_convrot,
            902,
        );
        ShardedSafeTensors::wrap(m, DType::F32, Device::Cpu)
    }

    fn build_tiny_te_vb(
        cfg: &TextEncoderConfig,
        comfy: bool,
        int8_convrot: bool,
    ) -> ShardedVarBuilder {
        let mut m = HashMap::new();
        let root = if comfy { "model" } else { "language_model" };
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        if int8_convrot {
            insert_linear(
                &mut m,
                &format!("{root}.embed_tokens"),
                cfg.vocab_size,
                h,
                false,
                true,
                10,
            );
        } else {
            m.insert(
                format!("{root}.embed_tokens.weight"),
                det_tensor(&[cfg.vocab_size, h], 10, 0.05),
            );
        }

        for i in 0..cfg.num_hidden_layers {
            let p = format!("{root}.layers.{i}");
            let s = (i as u64 + 1) * 200;
            insert_linear(
                &mut m,
                &format!("{p}.self_attn.q_proj"),
                q_dim,
                h,
                false,
                int8_convrot,
                s + 1,
            );
            insert_linear(
                &mut m,
                &format!("{p}.self_attn.k_proj"),
                kv_dim,
                h,
                false,
                int8_convrot,
                s + 2,
            );
            insert_linear(
                &mut m,
                &format!("{p}.self_attn.v_proj"),
                kv_dim,
                h,
                false,
                int8_convrot,
                s + 3,
            );
            insert_linear(
                &mut m,
                &format!("{p}.self_attn.o_proj"),
                h,
                q_dim,
                false,
                int8_convrot,
                s + 4,
            );
            insert_ones(
                &mut m,
                &format!("{p}.self_attn.q_norm.weight"),
                cfg.head_dim,
            );
            insert_ones(
                &mut m,
                &format!("{p}.self_attn.k_norm.weight"),
                cfg.head_dim,
            );
            insert_linear(
                &mut m,
                &format!("{p}.mlp.gate_proj"),
                inter,
                h,
                false,
                int8_convrot,
                s + 5,
            );
            insert_linear(
                &mut m,
                &format!("{p}.mlp.up_proj"),
                inter,
                h,
                false,
                int8_convrot,
                s + 6,
            );
            insert_linear(
                &mut m,
                &format!("{p}.mlp.down_proj"),
                h,
                inter,
                false,
                int8_convrot,
                s + 7,
            );
            insert_ones(&mut m, &format!("{p}.input_layernorm.weight"), h);
            insert_ones(&mut m, &format!("{p}.post_attention_layernorm.weight"), h);
        }
        ShardedSafeTensors::wrap(m, DType::F32, Device::Cpu)
    }

    fn insert_conv(
        m: &mut HashMap<String, Tensor>,
        prefix: &str,
        c_out: usize,
        c_in: usize,
        k: usize,
        seed: u64,
    ) {
        m.insert(
            format!("{prefix}.weight"),
            det_tensor(&[c_out, c_in, k, k], seed, 0.05),
        );
        m.insert(
            format!("{prefix}.bias"),
            det_tensor(&[c_out], seed ^ 0xCAFE, 0.01),
        );
    }

    fn insert_gn(m: &mut HashMap<String, Tensor>, prefix: &str, c: usize) {
        insert_ones(m, &format!("{prefix}.weight"), c);
        insert_zeros(m, &format!("{prefix}.bias"), c);
    }

    fn insert_resnet(
        m: &mut HashMap<String, Tensor>,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        comfy: bool,
        seed: u64,
    ) {
        insert_gn(m, &format!("{prefix}.norm1"), c_in);
        insert_conv(m, &format!("{prefix}.conv1"), c_out, c_in, 3, seed + 1);
        insert_gn(m, &format!("{prefix}.norm2"), c_out);
        insert_conv(m, &format!("{prefix}.conv2"), c_out, c_out, 3, seed + 2);
        if c_in != c_out {
            let sc = if comfy {
                format!("{prefix}.nin_shortcut")
            } else {
                format!("{prefix}.conv_shortcut")
            };
            insert_conv(m, &sc, c_out, c_in, 1, seed + 3);
        }
    }

    fn insert_vae_attn(
        m: &mut HashMap<String, Tensor>,
        prefix: &str,
        c: usize,
        comfy: bool,
        seed: u64,
    ) {
        if comfy {
            insert_gn(m, &format!("{prefix}.norm"), c);
            insert_conv(m, &format!("{prefix}.q"), c, c, 1, seed + 1);
            insert_conv(m, &format!("{prefix}.k"), c, c, 1, seed + 2);
            insert_conv(m, &format!("{prefix}.v"), c, c, 1, seed + 3);
            insert_conv(m, &format!("{prefix}.proj_out"), c, c, 1, seed + 4);
        } else {
            insert_gn(m, &format!("{prefix}.group_norm"), c);
            insert_linear(m, &format!("{prefix}.to_q"), c, c, true, false, seed + 1);
            insert_linear(m, &format!("{prefix}.to_k"), c, c, true, false, seed + 2);
            insert_linear(m, &format!("{prefix}.to_v"), c, c, true, false, seed + 3);
            insert_linear(
                m,
                &format!("{prefix}.to_out.0"),
                c,
                c,
                true,
                false,
                seed + 4,
            );
        }
    }

    fn build_tiny_vae_vb(cfg: &Flux2VaeConfig, comfy: bool) -> ShardedVarBuilder {
        let mut m = HashMap::new();
        let z = cfg.latent_channels;
        let bn_ch = z * 4;
        insert_zeros(&mut m, "bn.running_mean", bn_ch);
        insert_ones(&mut m, "bn.running_var", bn_ch);

        let quant_prefix = if comfy {
            "encoder.quant_conv"
        } else {
            "quant_conv"
        };
        let post_quant_prefix = if comfy {
            "decoder.post_quant_conv"
        } else {
            "post_quant_conv"
        };
        insert_conv(&mut m, quant_prefix, 2 * z, 2 * z, 1, 1);
        insert_conv(&mut m, post_quant_prefix, z, z, 1, 2);

        // Encoder
        let ch0 = cfg.block_out_channels[0];
        let ch_last = *cfg.block_out_channels.last().unwrap();
        insert_conv(&mut m, "encoder.conv_in", ch0, cfg.in_channels, 3, 10);
        let mut prev_c = ch0;
        let n_levels = cfg.block_out_channels.len();
        for (lvl, &c) in cfg.block_out_channels.iter().enumerate() {
            for r in 0..cfg.layers_per_block {
                let p = if comfy {
                    format!("encoder.down.{lvl}.block.{r}")
                } else {
                    format!("encoder.down_blocks.{lvl}.resnets.{r}")
                };
                insert_resnet(&mut m, &p, prev_c, c, comfy, (lvl * 20 + r) as u64 + 100);
                prev_c = c;
            }
            if lvl + 1 < n_levels {
                let p = if comfy {
                    format!("encoder.down.{lvl}.downsample.conv")
                } else {
                    format!("encoder.down_blocks.{lvl}.downsamplers.0.conv")
                };
                insert_conv(&mut m, &p, c, c, 3, (lvl as u64) + 300);
            }
        }
        if comfy {
            insert_resnet(&mut m, "encoder.mid.block_1", ch_last, ch_last, true, 401);
            insert_vae_attn(&mut m, "encoder.mid.attn_1", ch_last, true, 402);
            insert_resnet(&mut m, "encoder.mid.block_2", ch_last, ch_last, true, 403);
            insert_gn(&mut m, "encoder.norm_out", ch_last);
        } else {
            insert_resnet(
                &mut m,
                "encoder.mid_block.resnets.0",
                ch_last,
                ch_last,
                false,
                401,
            );
            insert_vae_attn(
                &mut m,
                "encoder.mid_block.attentions.0",
                ch_last,
                false,
                402,
            );
            insert_resnet(
                &mut m,
                "encoder.mid_block.resnets.1",
                ch_last,
                ch_last,
                false,
                403,
            );
            insert_gn(&mut m, "encoder.conv_norm_out", ch_last);
        }
        insert_conv(&mut m, "encoder.conv_out", 2 * z, ch_last, 3, 405);

        // Decoder
        insert_conv(&mut m, "decoder.conv_in", ch_last, z, 3, 500);
        if comfy {
            insert_resnet(&mut m, "decoder.mid.block_1", ch_last, ch_last, true, 501);
            insert_vae_attn(&mut m, "decoder.mid.attn_1", ch_last, true, 502);
            insert_resnet(&mut m, "decoder.mid.block_2", ch_last, ch_last, true, 503);
            insert_gn(&mut m, "decoder.norm_out", ch0);
        } else {
            insert_resnet(
                &mut m,
                "decoder.mid_block.resnets.0",
                ch_last,
                ch_last,
                false,
                501,
            );
            insert_vae_attn(
                &mut m,
                "decoder.mid_block.attentions.0",
                ch_last,
                false,
                502,
            );
            insert_resnet(
                &mut m,
                "decoder.mid_block.resnets.1",
                ch_last,
                ch_last,
                false,
                503,
            );
            insert_gn(&mut m, "decoder.conv_norm_out", ch0);
        }
        let mut dec_prev = ch_last;
        for (i, &c) in cfg.block_out_channels.iter().rev().enumerate() {
            let comfy_lvl = n_levels - 1 - i;
            for r in 0..=cfg.layers_per_block {
                let p = if comfy {
                    format!("decoder.up.{comfy_lvl}.block.{r}")
                } else {
                    format!("decoder.up_blocks.{i}.resnets.{r}")
                };
                insert_resnet(&mut m, &p, dec_prev, c, comfy, (i * 20 + r) as u64 + 600);
                dec_prev = c;
            }
            if i + 1 < n_levels {
                let p = if comfy {
                    format!("decoder.up.{comfy_lvl}.upsample.conv")
                } else {
                    format!("decoder.up_blocks.{i}.upsamplers.0.conv")
                };
                insert_conv(&mut m, &p, c, c, 3, (i as u64) + 700);
            }
        }
        insert_conv(&mut m, "decoder.conv_out", cfg.out_channels, ch0, 3, 800);

        ShardedSafeTensors::wrap(m, DType::F32, Device::Cpu)
    }

    fn build_tiny_pipeline(comfy: bool, int8_convrot: bool) -> Ideogram46Pipeline {
        let te_cfg = TextEncoderConfig {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
        };
        let vae_cfg = Flux2VaeConfig {
            in_channels: 3,
            out_channels: 3,
            block_out_channels: vec![8, 16],
            layers_per_block: 1,
            latent_channels: 4,
            norm_num_groups: 4,
            batch_norm_eps: 1e-4,
            use_quant_conv: true,
            use_post_quant_conv: true,
        };
        let tr_cfg = TransformerConfig {
            in_channels: 16,     // 4 * 2 * 2
            ref_in_channels: 64, // 4 * 4 * 4
            num_layers: 2,
            attention_head_dim: 16,
            num_attention_heads: 2, // hidden_size = 32
            intermediate_size: 48,
            adaln_dim: 16,
            llm_features_dim: te_cfg.hidden_size * te_cfg.tap_layers().len(), // 32
            rope_theta: 5_000_000.0,
            mrope_section: [4, 2, 2], // sum = 8 = head_dim / 2
            norm_eps: 1e-5,
        };

        let tr = Ideogram46Transformer::load(
            tr_cfg.clone(),
            None,
            build_tiny_transformer_vb(&tr_cfg, comfy, int8_convrot),
        )
        .unwrap();
        let vae = Flux2Vae::load(vae_cfg.clone(), build_tiny_vae_vb(&vae_cfg, comfy)).unwrap();
        let te = Ideogram46TextEncoder::load(
            te_cfg.clone(),
            None,
            build_tiny_te_vb(&te_cfg, comfy, int8_convrot),
        )
        .unwrap();
        let mut pipe = Ideogram46Pipeline::new(tr, vae, te, tiny_tokenizer());
        pipe.min_image_side = 16;
        pipe
    }

    #[test]
    fn schedule_and_ndtri_match_reference() {
        assert!(ndtri(0.5).abs() < 1e-9);
        assert!((ndtri(0.8413447460685429) - 1.0).abs() < 1e-6);
        assert!((ndtri(0.15865525393145707) + 1.0).abs() < 1e-6);
        assert!((ndtri(0.001) + 3.090232306167813).abs() < 1e-5);
        assert!((ndtri(0.999) - 3.090232306167813).abs() < 1e-5);

        let mu_base = resolution_aware_mu(512, 512, DEFAULT_MU, DEFAULT_ALPHA);
        assert!((mu_base - DEFAULT_MU).abs() < 1e-12);
        let mu_hi = resolution_aware_mu(1024, 1024, DEFAULT_MU, DEFAULT_ALPHA);
        assert!(mu_hi > mu_base);

        let sigmas = logit_normal_sigmas(
            DEFAULT_STEPS,
            mu_base,
            DEFAULT_STD,
            DEFAULT_LOGSNR_MIN,
            DEFAULT_LOGSNR_MAX,
        );
        assert_eq!(sigmas.len(), DEFAULT_STEPS + 1);
        assert!(sigmas[0] > 0.99 && sigmas[0] <= 1.0);
        assert_eq!(*sigmas.last().unwrap(), 0.0);
        for w in sigmas.windows(2) {
            assert!(w[0] > w[1], "sigmas must strictly decrease: {sigmas:?}");
        }
    }

    #[test]
    fn mrope_handles_large_image_position_offset() {
        let pos = vec![vec![
            [0, 0, 0],
            [IMAGE_POSITION_OFFSET, 0, 0],
            [IMAGE_POSITION_OFFSET + 1, 0, 0],
            [IMAGE_POSITION_OFFSET, 1, 2],
        ]];
        let (cos, sin) =
            compute_mrope_cos_sin(&pos, 16, 5_000_000.0, [4, 2, 2], DType::F32, &Device::Cpu)
                .unwrap();
        assert_eq!(cos.dims(), &[1, 1, 4, 16]);
        assert_eq!(sin.dims(), &[1, 1, 4, 16]);
        let cos_v: Vec<f32> = cos.flatten_all().unwrap().to_vec1().unwrap();
        assert!(cos_v.iter().all(|v| v.is_finite()));
        // Positions 65536 and 65537 must produce distinct rotary embeddings.
        let p1 = &cos_v[16..32];
        let p2 = &cos_v[32..48];
        let max_diff = p1
            .iter()
            .zip(p2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "expected distinct MRoPE past 65536, diff={max_diff}"
        );
    }

    #[test]
    fn synthetic_diffusers_t2i_cfg_and_ref_edit() {
        let mut pipe = build_tiny_pipeline(false, false);

        // 1. Standard text-to-image (no CFG)
        let params = DiffusionGenerationParams {
            height: 16,
            width: 16,
            steps: Some(2),
            guidance_scale: Some(1.0),
            seed: Some(42),
            ..Default::default()
        };
        let out = pipe.forward(vec!["a red cat".to_string()], params).unwrap();
        assert_eq!(out.dims(), &[1, 3, 16, 16]);
        let vals: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            vals.iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v <= 255.0)
        );

        // 2. Text-to-image with CFG
        let cfg_params = DiffusionGenerationParams {
            height: 16,
            width: 16,
            steps: Some(2),
            guidance_scale: Some(2.5),
            seed: Some(42),
            ..Default::default()
        };
        let out_cfg = pipe
            .forward(vec!["a red cat".to_string()], cfg_params)
            .unwrap();
        assert_eq!(out_cfg.dims(), &[1, 3, 16, 16]);
        let vals_cfg: Vec<f32> = out_cfg.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            vals_cfg
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v <= 255.0)
        );

        // 3. Reference-image editing
        let ref_img = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            32,
            32,
            image::Rgb([128, 64, 192]),
        ));
        let edit_params = DiffusionGenerationParams {
            height: 16,
            width: 16,
            steps: Some(2),
            guidance_scale: Some(1.0),
            seed: Some(7),
            references: inference_nn::model::ReferenceImages(std::sync::Arc::new(vec![ref_img])),
            ..Default::default()
        };
        let out_edit = pipe
            .forward(vec!["a blue dog".to_string()], edit_params)
            .unwrap();
        assert_eq!(out_edit.dims(), &[1, 3, 16, 16]);
        let vals_edit: Vec<f32> = out_edit.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            vals_edit
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v <= 255.0)
        );
    }

    #[test]
    fn synthetic_comfy_bf16_and_int8_convrot() {
        for int8 in [false, true] {
            let mut pipe = build_tiny_pipeline(true, int8);
            let params = DiffusionGenerationParams {
                height: 16,
                width: 16,
                steps: Some(2),
                guidance_scale: Some(1.0),
                seed: Some(123),
                ..Default::default()
            };
            let out = pipe.forward(vec!["a red cat".to_string()], params).unwrap();
            assert_eq!(out.dims(), &[1, 3, 16, 16]);
            let vals: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
            assert!(
                vals.iter()
                    .all(|v| v.is_finite() && *v >= 0.0 && *v <= 255.0),
                "comfy int8={int8} produced non-finite or out-of-range pixels"
            );
        }
    }
}
