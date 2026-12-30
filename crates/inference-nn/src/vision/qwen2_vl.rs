//! Qwen2-VL's tower and merger, and the size its processor gives an image.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::{ops::RangeInclusive, sync::Arc};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{D, Result, Tensor};

use crate::{
    layers::Activation,
    serde_default_fn,
    vision::qwen_vl::{
        MlpKind, NormKind, PatchEmbed, PatchMerger, TowerShape, VisionBlock, VisionRotaryEmbedding,
        block_diagonal_mask, item_cu_seqlens, tower_residual_tensors,
    },
};

/// The longest side ratio a published processor takes.
pub const MAX_ASPECT_RATIO: f64 = 200.0;

serde_default_fn!(usize, default_depth, 32);
serde_default_fn!(usize, default_embed_dim, 1280);
serde_default_fn!(usize, default_hidden_size, 3584);
serde_default_fn!(Activation, default_hidden_act, Activation::QuickGelu);
serde_default_fn!(f64, default_mlp_ratio, 4.0);
serde_default_fn!(usize, default_num_heads, 16);
serde_default_fn!(usize, default_in_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(usize, default_temporal_patch_size, 2);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct VisionConfig {
    #[serde(default = "default_depth")]
    pub depth: usize,
    #[serde(default = "default_embed_dim")]
    pub embed_dim: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_in_channels", alias = "in_chans")]
    pub in_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
}

impl VisionConfig {
    pub fn intermediate_size(&self) -> usize {
        (self.embed_dim as f64 * self.mlp_ratio).round() as usize
    }

    /// Weights of the tower and its merger.
    pub fn weight_elems(&self) -> usize {
        let (embed, ff) = (self.embed_dim, self.intermediate_size());
        let patch = self.in_channels * self.temporal_patch_size * self.patch_size.pow(2) * embed;
        let attention = 4 * (embed + 1) * embed;
        let mlp = (embed + 1) * ff + (ff + 1) * embed;
        let norms = 4 * embed;
        let merged = embed * self.spatial_merge_size.pow(2);
        let merger = 2 * embed + (merged + 1) * (merged + self.hidden_size);
        patch + self.depth * (attention + mlp + norms) + merger
    }
}

/// HF's Qwen-VL `smart_resize`: the closest multiple of `factor` on each side within the pixel budget. A side halfway
/// between two goes to the even one, as Python rounds.
pub fn smart_resize(
    (height, width): (usize, usize),
    factor: usize,
    pixels: RangeInclusive<usize>,
) -> Result<(usize, usize)> {
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > MAX_ASPECT_RATIO {
        inference_tensor::bail!(
            "absolute aspect ratio must be smaller than {MAX_ASPECT_RATIO}, got {ratio:.2}"
        );
    }
    let (min_pixels, max_pixels) = (*pixels.start(), *pixels.end());
    let sides = |scale: f64, round: fn(f64) -> f64| {
        let side = |side: usize| round(side as f64 * scale / factor as f64) as usize * factor;
        (side(height), side(width))
    };
    let (h, w) = sides(1.0, f64::round_ties_even);
    if h * w > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        let side = |side: usize| {
            ((side as f64 / beta / factor as f64).floor() as usize * factor).max(factor)
        };
        return Ok((side(height), side(width)));
    }
    if h * w < min_pixels {
        return Ok(sides(
            (min_pixels as f64 / (height * width) as f64).sqrt(),
            f64::ceil,
        ));
    }
    if h * w == 0 {
        inference_tensor::bail!("an image of {width}x{height} leaves no patches of {factor}");
    }
    Ok((h, w))
}

/// The frames of a video, and the pixels they may have together.
pub struct VideoSizing {
    pub num_frames: usize,
    pub temporal_patch: usize,
    pub pixels: RangeInclusive<usize>,
}

/// HF Qwen3-VL's `smart_resize` of a video's frames.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[allow(clippy::cast_precision_loss)]
pub fn smart_resize_video(
    (mut height, mut width): (usize, usize),
    factor: usize,
    sizing: &VideoSizing,
) -> Result<(usize, usize)> {
    if height < factor || width < factor {
        let scale = (factor as f64 / height as f64).max(factor as f64 / width as f64);
        height = (height as f64 * scale) as usize;
        width = (width as f64 * scale) as usize;
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio.is_nan() || ratio > MAX_ASPECT_RATIO {
        inference_tensor::bail!(
            "absolute aspect ratio must be smaller than {MAX_ASPECT_RATIO}, got {ratio:.2}"
        );
    }
    let nearest =
        |side: usize, step: usize| (side as f64 / step as f64).round_ties_even() as usize * step;
    let (h, w) = (nearest(height, factor), nearest(width, factor));
    let frames = nearest(sizing.num_frames, sizing.temporal_patch).max(sizing.temporal_patch);
    let volume = (sizing.num_frames * height * width) as f64;
    let (min_pixels, max_pixels) = (*sizing.pixels.start(), *sizing.pixels.end());
    if frames * h * w > max_pixels {
        let beta = (volume / max_pixels as f64).sqrt();
        let side = |side: usize| {
            ((side as f64 / beta / factor as f64).floor() as usize * factor).max(factor)
        };
        return Ok((side(height), side(width)));
    }
    if frames * h * w < min_pixels {
        let beta = (min_pixels as f64 / volume).sqrt();
        let side = |side: usize| (side as f64 * beta / factor as f64).ceil() as usize * factor;
        return Ok((side(height), side(width)));
    }
    Ok((h, w))
}

pub struct Qwen2VLVisionModel {
    blocks: Vec<VisionBlock>,
    patch_merger: PatchMerger,
    patch_embed: PatchEmbed,
    rotary_pos_emb: VisionRotaryEmbedding,
}

impl Qwen2VLVisionModel {
    pub fn new(
        cfg: &VisionConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let shape = TowerShape {
            in_channels: cfg.in_channels,
            hidden_size: cfg.embed_dim,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_heads,
            head_dim: cfg.embed_dim / cfg.num_heads,
            patch_size: cfg.patch_size,
            temporal_patch_size: cfg.temporal_patch_size,
            spatial_merge_size: cfg.spatial_merge_size,
        };
        let mlp = MlpKind::Plain {
            hidden_dim: cfg.intermediate_size(),
            act: cfg.hidden_act,
        };
        let blocks = (0..cfg.depth)
            .map(|i| {
                VisionBlock::new(
                    NormKind::Layer,
                    shape,
                    mlp,
                    vb.pp(format!("blocks.{i}")),
                    comm,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            blocks,
            patch_merger: PatchMerger::new(
                NormKind::Layer,
                cfg.hidden_size,
                cfg.embed_dim,
                cfg.spatial_merge_size,
                vb.pp("merger"),
            )?,
            patch_embed: PatchEmbed::new(shape, vb.pp("patch_embed"))?,
            rotary_pos_emb: VisionRotaryEmbedding::new(shape, vb.device())?,
        })
    }

    pub fn forward(&self, xs: &Tensor, grid_thw: &Tensor) -> Result<Tensor> {
        let mut xs = self
            .patch_embed
            .forward(&xs.to_dtype(self.patch_merger.dtype())?)?;
        let angles = self.rotary_pos_emb.angles(grid_thw, xs.device())?;
        let rotary_pos_emb = Tensor::cat(&[&angles; 2], D::Minus1)?;
        let attention_mask = block_diagonal_mask(
            &item_cu_seqlens(grid_thw)?,
            xs.dim(0)?,
            xs.dtype(),
            xs.device(),
        )?;
        for blk in &self.blocks {
            xs = blk.forward(&xs, attention_mask.as_ref(), &rotary_pos_emb)?;
        }
        self.patch_merger.forward(&xs)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        tower_residual_tensors(&self.patch_embed, &self.blocks, &self.patch_merger)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use inference_tensor::{DType, Device};

    use super::*;

    // of Transformers' `smart_resize`
    #[test]
    fn sides_come_out_as_in_transformers() -> Result<()> {
        // halfway between two multiples goes to the even one
        assert_eq!(smart_resize((70, 98), 28, 0..=1_000_000)?, (56, 112));
        // a side below one factor
        assert_eq!(smart_resize((20, 140), 28, 0..=1_000_000)?, (28, 140));
        assert_eq!(smart_resize((10, 50), 28, 3136..=1_000_000)?, (28, 140));
        // shrunk no further than one factor
        assert_eq!(smart_resize((30, 3000), 28, 0..=20_000)?, (28, 1400));
        assert!(smart_resize((28, 5601), 28, 0..=1_000_000).is_err());
        // rounds to nothing, and no lower bound enlarges it
        assert!(smart_resize((10, 10), 28, 0..=1_000_000).is_err());
        Ok(())
    }

    #[test]
    fn residual_tensors_cover_the_complete_vision_checkpoint() -> Result<()> {
        let cfg = VisionConfig {
            depth: 1,
            embed_dim: 4,
            hidden_size: 4,
            hidden_act: Activation::QuickGelu,
            mlp_ratio: 2.0,
            num_heads: 1,
            in_channels: 1,
            patch_size: 1,
            spatial_merge_size: 1,
            temporal_patch_size: 2,
        };
        let shapes = [
            ("patch_embed.proj.weight", vec![4, 1, 2, 1, 1]),
            ("blocks.0.norm1.weight", vec![4]),
            ("blocks.0.norm1.bias", vec![4]),
            ("blocks.0.norm2.weight", vec![4]),
            ("blocks.0.norm2.bias", vec![4]),
            ("blocks.0.mlp.fc1.weight", vec![8, 4]),
            ("blocks.0.mlp.fc2.weight", vec![4, 8]),
            ("blocks.0.attn.qkv.weight", vec![12, 4]),
            ("blocks.0.attn.qkv.bias", vec![12]),
            ("blocks.0.attn.proj.weight", vec![4, 4]),
            ("blocks.0.attn.proj.bias", vec![4]),
            ("merger.ln_q.weight", vec![4]),
            ("merger.ln_q.bias", vec![4]),
            ("merger.mlp.0.weight", vec![4, 4]),
            ("merger.mlp.0.bias", vec![4]),
            ("merger.mlp.2.weight", vec![4, 4]),
            ("merger.mlp.2.bias", vec![4]),
        ];
        let expected = shapes
            .iter()
            .map(|(name, _)| (*name).to_string())
            .collect::<HashSet<_>>();
        let tensors = shapes
            .into_iter()
            .map(|(name, shape)| {
                Ok((
                    name.to_string(),
                    Tensor::zeros(shape, DType::F32, &Device::Cpu)?,
                ))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, Device::Cpu);
        let comm = Arc::new(inference_quant::Comm::from_device(
            inference_quant::Id::new(),
            &Device::Cpu,
            0,
            1,
        )?);
        let model = Qwen2VLVisionModel::new(&cfg, vb, &comm)?;
        let actual = model
            .residual_tensors()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<HashSet<_>>();

        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn a_half_precision_tower_keeps_far_columns_apart() -> Result<()> {
        const FAR_COLUMNS: u32 = 1200;
        const WIDTH: usize = 16;
        let cfg = VisionConfig {
            depth: 1,
            embed_dim: WIDTH,
            hidden_size: 4,
            hidden_act: Activation::QuickGelu,
            mlp_ratio: 2.0,
            num_heads: 2,
            in_channels: 1,
            patch_size: 1,
            spatial_merge_size: 1,
            temporal_patch_size: 2,
        };
        let wave = |shape: &[usize], step: f64| {
            let values =
                (0..shape.iter().product::<usize>()).map(|i| (i as f64 * step).sin() as f32);
            Tensor::from_iter(values, &Device::Cpu)?.reshape(shape)
        };
        let shapes = [
            ("patch_embed.proj.weight", vec![WIDTH, 1, 2, 1, 1]),
            ("blocks.0.norm1.weight", vec![WIDTH]),
            ("blocks.0.norm1.bias", vec![WIDTH]),
            ("blocks.0.norm2.weight", vec![WIDTH]),
            ("blocks.0.norm2.bias", vec![WIDTH]),
            ("blocks.0.mlp.fc1.weight", vec![2 * WIDTH, WIDTH]),
            ("blocks.0.mlp.fc1.bias", vec![2 * WIDTH]),
            ("blocks.0.mlp.fc2.weight", vec![WIDTH, 2 * WIDTH]),
            ("blocks.0.mlp.fc2.bias", vec![WIDTH]),
            ("blocks.0.attn.qkv.weight", vec![3 * WIDTH, WIDTH]),
            ("blocks.0.attn.qkv.bias", vec![3 * WIDTH]),
            ("blocks.0.attn.proj.weight", vec![WIDTH, WIDTH]),
            ("blocks.0.attn.proj.bias", vec![WIDTH]),
            ("merger.ln_q.weight", vec![WIDTH]),
            ("merger.ln_q.bias", vec![WIDTH]),
            ("merger.mlp.0.weight", vec![WIDTH, WIDTH]),
            ("merger.mlp.0.bias", vec![WIDTH]),
            ("merger.mlp.2.weight", vec![4, WIDTH]),
            ("merger.mlp.2.bias", vec![4]),
        ];
        let encode = |dtype| -> Result<Vec<f32>> {
            let tensors = shapes
                .iter()
                .enumerate()
                .map(|(i, (name, shape))| Ok((name.to_string(), wave(shape, 1.7 + i as f64)?)))
                .collect::<Result<HashMap<_, _>>>()?;
            let vb = inference_quant::ShardedSafeTensors::wrap(tensors, dtype, Device::Cpu);
            let id = inference_quant::Id::new();
            let comm = Arc::new(inference_quant::Comm::from_device(id, &Device::Cpu, 0, 1)?);
            let pixels = wave(&[FAR_COLUMNS as usize, 2], 0.37)?;
            let grid = Tensor::new(&[[1, 1, FAR_COLUMNS]], &Device::Cpu)?;
            let features = Qwen2VLVisionModel::new(&cfg, vb, &comm)?.forward(&pixels, &grid)?;
            features.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
        };
        let (half, full) = (encode(DType::BF16)?, encode(DType::F32)?);
        let largest = full.iter().fold(0f32, |most, x| most.max(x.abs()));
        let worst = half
            .iter()
            .zip(&full)
            .fold(0f32, |most, (a, b)| most.max((a - b).abs()));
        assert!(worst < 0.03 * largest, "{worst} of {largest}");
        Ok(())
    }

    #[test]
    fn a_videos_pixels_are_budgeted_over_all_its_frames() -> Result<()> {
        let sizing = |num_frames| VideoSizing {
            num_frames,
            temporal_patch: 2,
            pixels: 4096..=25_165_824,
        };
        assert_eq!(smart_resize_video((640, 480), 32, &sizing(16))?, (640, 480));
        assert_eq!(
            smart_resize_video((704, 1280), 32, &sizing(64))?,
            (448, 832)
        );
        assert!(smart_resize_video((0, 640), 32, &sizing(4)).is_err());
        Ok(())
    }
}
