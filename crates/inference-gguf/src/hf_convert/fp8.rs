//! FP8 weights a checkpoint stores with their scales, read as the floats they stand for (`ModelBase.dequant_model`).

use std::collections::HashSet;

use anyhow::{Context, Result};
use float8::F8E4M3;
use serde_json::Value as Json;

use super::metadata::count;
use super::{Checkpoint, SourceDType};

// both spellings multiply the codes
const SCALE_SUFFIXES: [&str; 2] = ["_scale", "_scale_inv"];
const MODULE_SCALE: &str = ".qscale_weight";
const ACTIVATION_SCALES: [&str; 8] = [
    ".input_scale",
    ".output_scale",
    ".activation_scale",
    "_activation_scale",
    ".qscale_act",
    ".q_scale",
    ".k_scale",
    ".v_scale",
];
// MiMo V2 stacks its fused projection a training rank at a time
const RANKED_WEIGHT: &str = ".qkv_proj.weight";
const PUBLISHED_RANKS: [usize; 2] = [8, 4];

/// How the scales in tensor `scale` lie over a matrix of codes: one to a `block`, starting over in each of `ranks`
/// equal stretches of rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Codes {
    pub scale: String,
    pub block: [usize; 2],
    pub ranks: usize,
}

fn pair(value: &Json) -> Option<[usize; 2]> {
    match value {
        Json::Array(sides) => <[usize; 2]>::try_from(
            sides
                .iter()
                .map(count)
                .collect::<Option<Vec<_>>>()?
                .as_slice(),
        )
        .ok(),
        Json::String(text) => {
            let (rows, cols) = text.split_once('x')?;
            Some([rows.parse().ok()?, cols.parse().ok()?])
        }
        _ => None,
    }
}

fn stated_block(config: &Json) -> Option<[usize; 2]> {
    let native = |key: &str| config.get("quantization")?.get(key).and_then(count);
    if let (Some(rows), Some(cols)) = (native("block_size_out"), native("block_size_in")) {
        return Some([rows, cols]);
    }
    let quantization = config.get("quantization_config")?;
    let group_block = || {
        let groups = quantization.get("config_groups")?.as_object()?;
        groups
            .values()
            .find_map(|group| pair(group.get("weights")?.get("block_structure")?))
    };
    pair(quantization.get("weight_block_size")?).or_else(group_block)
}

fn side(len: usize, scales: usize, stated: Option<usize>) -> Option<usize> {
    stated
        .filter(|&block| block > 0 && len.div_ceil(block) == scales)
        .or_else(|| (scales > 0 && len.is_multiple_of(scales)).then(|| len / scales))
}

fn layout(
    shape: &[usize],
    scale: &[usize],
    stated: Option<[usize; 2]>,
    ranks: &[usize],
) -> Option<([usize; 2], usize)> {
    let cols = *shape.last()?;
    let rows = shape[..shape.len() - 1].iter().product::<usize>();
    let scales = scale.iter().product::<usize>();
    let scale_cols = match scale.len() == shape.len() {
        true => *scale.last()?,
        false => 1,
    };
    let scale_rows = scales / scale_cols.max(1);
    let block_cols = side(cols, scale_cols, stated.map(|[_, cols]| cols))?;
    if let Some([block_rows, _]) = stated
        && let Some(&ranks) = ranks.iter().find(|&&ranks| {
            rows.is_multiple_of(ranks) && scale_rows == ranks * (rows / ranks).div_ceil(block_rows)
        })
    {
        return Some(([block_rows, block_cols], ranks));
    }
    let block_rows = side(rows, scale_rows, stated.map(|[rows, _]| rows))?;
    Some(([block_rows, block_cols], 1))
}

impl Checkpoint {
    /// Reads FP8 weights that have scales as F32 from here on, and lists their scales no more.
    pub(super) fn resolve_fp8(&mut self) -> Result<()> {
        let stated = stated_block(&self.config);
        let kv_heads = self.config.get("num_key_value_heads").and_then(count);
        let ranks = kv_heads
            .into_iter()
            .chain(PUBLISHED_RANKS)
            .filter(|&ranks| ranks > 0)
            .collect::<Vec<_>>();
        let mut found = Vec::new();
        for name in &self.order {
            let weight = &self.tensors[name];
            if weight.dtype != SourceDType::F8E4M3 {
                continue;
            }
            let module = name.strip_suffix(".weight");
            let scale = SCALE_SUFFIXES
                .iter()
                .map(|suffix| format!("{name}{suffix}"))
                .chain(module.map(|module| format!("{module}{MODULE_SCALE}")))
                .find(|scale| self.tensors.contains_key(scale));
            let Some(scale) = scale else {
                continue;
            };
            let ranks = match name.ends_with(RANKED_WEIGHT) {
                true => ranks.as_slice(),
                false => &[],
            };
            let scale_shape = &self.tensors[&scale].shape;
            let (block, ranks) =
                layout(&weight.shape, scale_shape, stated, ranks).with_context(|| {
                    format!(
                        "{name}: scales of {scale_shape:?} do not divide a weight of {:?}",
                        weight.shape
                    )
                })?;
            found.push((
                name.clone(),
                Codes {
                    scale,
                    block,
                    ranks,
                },
            ));
        }
        if found.is_empty() {
            return Ok(());
        }
        let scales = found
            .iter()
            .map(|(_, codes)| codes.scale.clone())
            .collect::<HashSet<_>>();
        self.order.retain(|name| {
            !scales.contains(name)
                && !ACTIVATION_SCALES
                    .iter()
                    .any(|suffix| name.ends_with(suffix))
        });
        for (name, codes) in found {
            let weight = self.tensors.get_mut(&name).expect("listed above");
            weight.dtype = SourceDType::F32;
            weight.codes = Some(codes);
        }
        Ok(())
    }
}

pub(super) fn scale_fp8(
    raw: &[u8],
    shape: &[usize],
    scales: &[f32],
    [block_rows, block_cols]: [usize; 2],
    ranks: usize,
) -> Result<Vec<u8>> {
    let (&cols, rows) = shape.split_last().context("FP8 codes of no shape")?;
    let rank_rows = rows.iter().product::<usize>() / ranks;
    let scale_cols = cols.div_ceil(block_cols);
    let rank_scales = rank_rows.div_ceil(block_rows) * scale_cols;
    anyhow::ensure!(
        scales.len() == ranks * rank_scales,
        "{} scales for a weight of {shape:?} in blocks of {block_rows} x {block_cols}",
        scales.len()
    );
    let mut out = Vec::with_capacity(raw.len() * size_of::<f32>());
    for (r, row) in raw.chunks_exact(cols).enumerate() {
        let block = r % rank_rows / block_rows;
        let scales = &scales[r / rank_rows * rank_scales + block * scale_cols..];
        for (c, &code) in row.iter().enumerate() {
            let value = F8E4M3::from_bits(code).to_f32() * scales[c / block_cols];
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_lie_over_a_weight_as_published() {
        let deepseek = Some([128, 128]);
        assert_eq!(
            layout(&[300, 256], &[3, 2], deepseek, &[]),
            Some(([128, 128], 1))
        );
        assert_eq!(layout(&[64, 48], &[], None, &[]), Some(([64, 48], 1)));
        assert_eq!(layout(&[64, 48], &[1], None, &[]), Some(([64, 48], 1)));
        assert_eq!(layout(&[64, 48], &[64, 1], None, &[]), Some(([1, 48], 1)));
        assert_eq!(layout(&[64, 48], &[64], None, &[]), Some(([1, 48], 1)));
        assert_eq!(
            layout(&[6, 64, 32], &[6, 1, 1], None, &[]),
            Some(([64, 32], 1))
        );
        assert_eq!(
            layout(&[4352, 32], &[36, 1], deepseek, &[4, 8, 4]),
            Some(([128, 128], 4))
        );
        assert_eq!(layout(&[64, 48], &[7, 1], None, &[]), None);
    }

    #[test]
    fn scales_start_over_in_each_rank() -> Result<()> {
        let one = F8E4M3::from_f32(1.0).to_bits();
        let scales = [1.0, 2.0, 3.0, 4.0];
        let values = scale_fp8(&[one; 6], &[6, 1], &scales, [2, 1], 2)?;
        let values = values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect::<Vec<_>>();
        assert_eq!(values, [1.0, 1.0, 2.0, 3.0, 3.0, 4.0]);
        Ok(())
    }
}
