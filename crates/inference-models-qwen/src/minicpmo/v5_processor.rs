//! Multimodal inputs processor for MiniCPM-o 5.5: combines MiniCPM-V 4.7 image slicing & Canvas M-RoPE
//! with Whisper 80-bin log-mel audio extraction and `<|audio_start|><unk>...<|audio_end|>` expansion.

use std::any::Any;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use anyhow::Result;
use inference_audio::whisper::{LogMelMax, WhisperLogMel};
use inference_tensor::{Device, Tensor};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::media_inputs::{
    audio_prompt::{audio_step_output, mono_clip},
    image_prompt::{ImagePrompt, PromptImage, PromptPositions, PromptToken},
    preprocessor_config::PreProcessorConfig,
    processor::{
        InputProcessorOutput, InputsHost, MediaSequence, MultimodalInputsProcessor, TextInputs,
    },
};
use crate::minicpm_v::inputs_processor::MiniCpmVImagePrompt;
use crate::paged_attention::PagedAttentionMeta;
use crate::vision::mrope::PromptPlanes;

use super::config::MiniCpmO5Config;
use super::v5::{MiniCpmO5AudioClip, MiniCpmO5Markers, MiniCpmO5SpecificArgs};

pub const V5_IMAGE_PLACEHOLDER: &str = "(<image>./</image>)";
pub const V5_AUDIO_PLACEHOLDER: &str = "<audio>./</audio>";
pub const V5_IM_START: &str = "<image>";
pub const V5_IM_END: &str = "</image>";
pub const V5_SLICE_START: &str = "<slice>";
pub const V5_SLICE_END: &str = "</slice>";
pub const V5_AUDIO_START: &str = "<|audio_start|>";
pub const V5_AUDIO_END: &str = "<|audio_end|>";
pub const V5_UNK: &str = "<unk>";

pub const V5_SPECIAL_TOKENS: &[&str] = &[
    V5_IM_START,
    V5_IM_END,
    V5_SLICE_START,
    V5_SLICE_END,
    V5_AUDIO_START,
    V5_AUDIO_END,
    V5_UNK,
];

const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;

pub struct MiniCpmO5InputsProcessor {
    cfg: MiniCpmO5Config,
    preprocessor_config: PreProcessorConfig,
}

struct ExpandCtx<'a> {
    image_prompt: &'a MiniCpmVImagePrompt,
    tokenizer: &'a Tokenizer,
    markers: MiniCpmO5Markers,
    device: &'a Device,
}

struct ExpandedPrompt {
    ids: Vec<u32>,
    images: Vec<PromptImage>,
    audios: Vec<MiniCpmO5AudioClip>,
    positions: Option<PromptPositions>,
}

fn linear_planes(seq_len: usize) -> Result<Tensor> {
    let len = u32::try_from(seq_len)?;
    let arange: Vec<u32> = (0..len).collect();
    let flat: Vec<u32> = [arange.as_slice(); 3].concat();
    Ok(Tensor::from_vec(flat, (3, seq_len), &Device::Cpu)?)
}

impl MiniCpmO5InputsProcessor {
    pub fn new(cfg: MiniCpmO5Config, preprocessor_config: PreProcessorConfig) -> Self {
        Self {
            cfg,
            preprocessor_config,
        }
    }

    fn markers(&self, tokenizer: &Tokenizer) -> Result<MiniCpmO5Markers> {
        let id_of = |tok: &str| -> Result<u32> {
            tokenizer.token_to_id(tok).ok_or_else(|| {
                anyhow::anyhow!("MiniCPM-o 5.5 tokenizer missing special token `{tok}`")
            })
        };
        Ok(MiniCpmO5Markers {
            im_start: id_of(V5_IM_START)?,
            im_end: id_of(V5_IM_END)?,
            slice_start: id_of(V5_SLICE_START)?,
            slice_end: id_of(V5_SLICE_END)?,
            audio_start: id_of(V5_AUDIO_START)?,
            audio_end: id_of(V5_AUDIO_END)?,
            unk: id_of(V5_UNK)?,
        })
    }

    fn log_mel(&self) -> WhisperLogMel {
        let n_mels = self
            .cfg
            .audio_config
            .as_ref()
            .map_or(80, |a| a.num_mel_bins);
        WhisperLogMel {
            sample_rate: SAMPLE_RATE,
            n_fft: N_FFT,
            hop_length: HOP_LENGTH,
            n_mels,
        }
    }

    fn prepare_audio_clip(
        &self,
        samples: &[f32],
        device: &Device,
    ) -> Result<(MiniCpmO5AudioClip, usize)> {
        let mel_cfg = self.log_mel();
        let pool_step = self.cfg.audio_pool_step.max(1);
        let min_frames = 2 * pool_step;
        let max_frames = self
            .cfg
            .audio_config
            .as_ref()
            .map_or(3000, |a| a.max_source_positions * 2);

        let raw_frames = mel_cfg.frames(samples, LogMelMax::Clip);
        let used_frames = raw_frames.len().min(max_frames);
        let frames = used_frames.max(min_frames);
        let n_mels = mel_cfg.n_mels;
        let mut mel_data = vec![0.0f32; n_mels * frames];
        for (t, frame) in raw_frames.iter().enumerate().take(used_frames) {
            for (m, &val) in frame.iter().enumerate() {
                mel_data[m * frames + t] = val;
            }
        }

        let cnn_len = (frames - 1) / 2 + 1;
        let out_tokens = (cnn_len / pool_step).max(1);

        let mut hasher = DefaultHasher::new();
        frames.hash(&mut hasher);
        for &v in mel_data.iter().step_by((mel_data.len() / 256).max(1)) {
            v.to_bits().hash(&mut hasher);
        }
        let hash = hasher.finish();

        let mel = Tensor::from_vec(mel_data, (1, n_mels, frames), device)?;
        Ok((MiniCpmO5AudioClip { mel, hash }, out_tokens))
    }

    fn push_image(
        &self,
        ctx: &ExpandCtx<'_>,
        img: &image::DynamicImage,
        img_idx: usize,
        out_ids: &mut Vec<u32>,
        image_grids: &mut Vec<crate::media_inputs::image_prompt::ImageGrid>,
        prompt_images: &mut Vec<PromptImage>,
    ) -> Result<()> {
        let prepared = ctx.image_prompt.prepare(img, &self.preprocessor_config)?;
        let encode_text = |s: &str, dst: &mut Vec<u32>| -> Result<()> {
            if s.is_empty() {
                return Ok(());
            }
            let enc = ctx
                .tokenizer
                .encode_fast(s, false)
                .map_err(|e| anyhow::anyhow!("tokenizer error: {e}"))?;
            dst.extend_from_slice(enc.get_ids());
            Ok(())
        };
        for tok in ctx.image_prompt.label(img_idx, &self.preprocessor_config) {
            match tok {
                PromptToken::Text(t) => encode_text(t, out_ids)?,
                PromptToken::Id(id) => out_ids.push(id),
            }
        }
        for tok in &prepared.tokens {
            match tok {
                PromptToken::Text(t) => encode_text(t, out_ids)?,
                PromptToken::Id(id) => out_ids.push(*id),
            }
        }
        let mut hasher = DefaultHasher::new();
        img_idx.hash(&mut hasher);
        img.width().hash(&mut hasher);
        img.height().hash(&mut hasher);
        let raw = img.to_rgb8();
        let bytes = raw.as_raw();
        for &b in bytes.iter().step_by((bytes.len() / 256).max(1)) {
            b.hash(&mut hasher);
        }
        image_grids.push(prepared.grid);
        prompt_images.push(PromptImage {
            pixels: prepared.pixels.to_device(ctx.device)?,
            grid: prepared.grid,
            token: ctx.markers.unk,
            hash: hasher.finish(),
            frame: 0,
        });
        Ok(())
    }

    fn expand_prompt_tokens(
        &self,
        ctx: &ExpandCtx<'_>,
        prompt_text: &str,
        images: &[image::DynamicImage],
        audios: &[Vec<f32>],
    ) -> Result<ExpandedPrompt> {
        let mut out_ids = Vec::new();
        let mut prompt_images = Vec::new();
        let mut image_grids = Vec::new();
        let mut prompt_audios = Vec::new();
        let mut img_idx = 0usize;
        let mut aud_idx = 0usize;
        let mut rest = prompt_text;

        let encode_text = |s: &str, dst: &mut Vec<u32>| -> Result<()> {
            if s.is_empty() {
                return Ok(());
            }
            let enc = ctx
                .tokenizer
                .encode_fast(s, false)
                .map_err(|e| anyhow::anyhow!("tokenizer error: {e}"))?;
            dst.extend_from_slice(enc.get_ids());
            Ok(())
        };

        while !rest.is_empty() {
            let next_img = rest.find(V5_IMAGE_PLACEHOLDER);
            let next_aud = rest.find(V5_AUDIO_PLACEHOLDER);
            match (next_img, next_aud) {
                (Some(ip), Some(ap)) if ip <= ap => {
                    encode_text(&rest[..ip], &mut out_ids)?;
                    let img = images.get(img_idx).ok_or_else(|| {
                        anyhow::anyhow!(
                            "MiniCPM-o 5.5 prompt has more image placeholders than images"
                        )
                    })?;
                    self.push_image(
                        ctx,
                        img,
                        img_idx,
                        &mut out_ids,
                        &mut image_grids,
                        &mut prompt_images,
                    )?;
                    img_idx += 1;
                    rest = &rest[ip + V5_IMAGE_PLACEHOLDER.len()..];
                }
                (_, Some(ap)) => {
                    encode_text(&rest[..ap], &mut out_ids)?;
                    let samples = audios.get(aud_idx).ok_or_else(|| {
                        anyhow::anyhow!(
                            "MiniCPM-o 5.5 prompt has more audio placeholders than audios"
                        )
                    })?;
                    let (clip, n_tokens) = self.prepare_audio_clip(samples, ctx.device)?;
                    out_ids.push(ctx.markers.audio_start);
                    out_ids.extend(std::iter::repeat_n(ctx.markers.unk, n_tokens));
                    out_ids.push(ctx.markers.audio_end);
                    prompt_audios.push(clip);
                    aud_idx += 1;
                    rest = &rest[ap + V5_AUDIO_PLACEHOLDER.len()..];
                }
                (Some(ip), None) => {
                    encode_text(&rest[..ip], &mut out_ids)?;
                    let img = images.get(img_idx).ok_or_else(|| {
                        anyhow::anyhow!(
                            "MiniCPM-o 5.5 prompt has more image placeholders than images"
                        )
                    })?;
                    self.push_image(
                        ctx,
                        img,
                        img_idx,
                        &mut out_ids,
                        &mut image_grids,
                        &mut prompt_images,
                    )?;
                    img_idx += 1;
                    rest = &rest[ip + V5_IMAGE_PLACEHOLDER.len()..];
                }
                (None, None) => {
                    encode_text(rest, &mut out_ids)?;
                    break;
                }
            }
        }

        let positions = if !image_grids.is_empty() {
            let mut masked_ids = out_ids.clone();
            let mut in_audio = false;
            for id in &mut masked_ids {
                if *id == ctx.markers.audio_start {
                    in_audio = true;
                } else if *id == ctx.markers.audio_end {
                    in_audio = false;
                } else if in_audio && *id == ctx.markers.unk {
                    *id = ctx.markers.audio_start;
                }
            }
            ctx.image_prompt.positions(&masked_ids, &image_grids)
        } else {
            None
        };

        Ok(ExpandedPrompt {
            ids: out_ids,
            images: prompt_images,
            audios: prompt_audios,
            positions,
        })
    }
}

impl MultimodalInputsProcessor for MiniCpmO5InputsProcessor {
    fn process_inputs(
        &self,
        host: &dyn InputsHost,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        is_prompt: bool,
        device: &Device,
        no_kv_cache: bool,
        last_n_context_len: Option<(usize, usize)>,
        return_raw_logits: bool,
        sliding_window: Option<usize>,
        _other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> Result<InputProcessorOutput> {
        let tokenizer = tokenizer
            .ok_or_else(|| anyhow::anyhow!("MiniCPM-o 5.5 processor requires a tokenizer"))?;

        let mut all_images = Vec::new();
        let mut all_audios = Vec::new();
        let mut markers = MiniCpmO5Markers::default();
        let mut combined_positions = None;

        if is_prompt {
            let any_media = input_seqs.iter().any(|s| s.has_images() || s.has_audios());
            if any_media {
                markers = self.markers(&tokenizer)?;
                let v_cfg = self.cfg.as_vision_config(markers.unk);
                let image_prompt = MiniCpmVImagePrompt::new(&v_cfg);
                let ctx = ExpandCtx {
                    image_prompt: &image_prompt,
                    tokenizer: &tokenizer,
                    markers,
                    device,
                };
                let mut per_seq_positions = Vec::with_capacity(input_seqs.len());

                for seq in input_seqs.iter_mut() {
                    if !seq.has_images() && !seq.has_audios() {
                        per_seq_positions.push(linear_planes(seq.len())?);
                        continue;
                    }
                    let prompt_text = seq.get_initial_prompt().to_string();
                    let images = seq.take_images().unwrap_or_default();
                    let raw_audios = seq.take_audios().unwrap_or_default();
                    let resampled: Vec<Vec<f32>> = raw_audios
                        .iter()
                        .map(|a| mono_clip(a, SAMPLE_RATE))
                        .collect::<Result<Vec<_>>>()?;

                    let mut expanded =
                        self.expand_prompt_tokens(&ctx, &prompt_text, &images, &resampled)?;
                    if let Some(ref p) = expanded.positions {
                        seq.multimodal_mut().mrope_position_delta =
                            Some(p.next as i64 - expanded.ids.len() as i64);
                    }
                    let seq_len = expanded.ids.len();
                    seq.set_toks_and_reallocate(expanded.ids, paged_attn_metadata.as_mut());
                    all_images.append(&mut expanded.images);
                    all_audios.append(&mut expanded.audios);
                    let planes = match expanded.positions {
                        Some(p) => {
                            let n_planes = p.planes.len();
                            let flat: Vec<u32> = p.planes.into_iter().flatten().collect();
                            Tensor::from_vec(flat, (n_planes, seq_len), &Device::Cpu)?
                        }
                        None => linear_planes(seq_len)?,
                    };
                    per_seq_positions.push(planes);
                }

                if !all_images.is_empty() {
                    combined_positions = Some(PromptPlanes::new(&per_seq_positions, device)?);
                }
            }
        }

        let text = TextInputs {
            device,
            last_n_context_len,
            return_raw_logits,
            paged_attn_metadata: paged_attn_metadata.as_mut(),
            mapper,
            sliding_window,
        };
        audio_step_output(
            host,
            input_seqs,
            is_prompt,
            no_kv_cache,
            text,
            Box::new(MiniCpmO5SpecificArgs {
                images: all_images,
                audios: all_audios,
                markers,
                positions: combined_positions,
            }),
        )
    }
}
