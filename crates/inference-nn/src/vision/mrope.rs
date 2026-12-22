use inference_tensor::{DType, Result, Tensor};

use crate::attention::AttentionMask;
use crate::gdn::RecurrentBatchKind;

/// Configuration for time-aligned 3D M-RoPE (TMRoPE) used by Qwen2.5-Omni and Qwen3-Omni.
#[derive(Debug, Clone, Copy)]
pub struct TmRopeConfig {
    pub spatial_merge_size: usize,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub audio_token_id: u32,
    pub position_id_per_seconds: f64,
    pub seconds_per_chunk: f64,
}

/// Computes 3D TMRoPE `(position_ids, deltas)` over text, image, video, and audio spans.
///
/// Audio tokens advance all three axes uniformly (matching 1-D temporal positioning), images use spatial offsets
/// with a constant temporal coordinate, and videos scale their temporal axis by `position_id_per_seconds` so
/// audio and video tokens align on the same timeline.
pub fn tmrope_position_ids(
    input_ids: &Tensor,
    image_grid_thw: Option<&Tensor>,
    video_grid_thw: Option<&Tensor>,
    attention_mask: &AttentionMask,
    cfg: &TmRopeConfig,
) -> Result<(Tensor, Tensor)> {
    let (batch, seq_len) = input_ids.dims2()?;
    let input_rows = input_ids.to_vec2::<u32>()?;
    let masks = match attention_mask {
        AttentionMask::Custom(mask) => mask.to_dtype(DType::F32)?.to_vec2::<f32>()?,
        _ => vec![vec![1.; seq_len]; batch],
    };
    let image_grids = image_grid_thw
        .map(Tensor::to_vec2::<u32>)
        .transpose()?
        .unwrap_or_default();
    let video_grids = video_grid_thw
        .map(Tensor::to_vec2::<u32>)
        .transpose()?
        .unwrap_or_default();
    let merge = cfg.spatial_merge_size.max(1);
    let mut image_index = 0usize;
    let mut video_index = 0usize;
    let mut data = vec![1i64; 3 * batch * seq_len];
    let mut deltas = Vec::with_capacity(batch);

    for batch_idx in 0..batch {
        let valid: Vec<(usize, u32)> = input_rows[batch_idx]
            .iter()
            .zip(&masks[batch_idx])
            .enumerate()
            .filter_map(|(idx, (&tok, &m))| (m != 0.).then_some((idx, tok)))
            .collect();
        let mut positions: Vec<[i64; 3]> = Vec::with_capacity(valid.len());
        let mut cursor = 0usize;
        let mut next_pos = 0i64;

        while cursor < valid.len() {
            let media_start = valid[cursor..]
                .iter()
                .position(|&(_, tok)| {
                    tok == cfg.image_token_id
                        || tok == cfg.video_token_id
                        || tok == cfg.audio_token_id
                })
                .map(|off| cursor + off);
            let Some(media_start) = media_start else {
                for off in 0..valid.len() - cursor {
                    let p = next_pos + off as i64;
                    positions.push([p, p, p]);
                }
                break;
            };
            for off in 0..media_start - cursor {
                let p = next_pos + off as i64;
                positions.push([p, p, p]);
            }
            next_pos += (media_start - cursor) as i64;

            let tok = valid[media_start].1;
            let media_end = valid[media_start..]
                .iter()
                .position(|&(_, t)| t != tok)
                .map_or(valid.len(), |off| media_start + off);
            let span_len = media_end - media_start;

            if tok == cfg.audio_token_id {
                for off in 0..span_len {
                    let p = next_pos + off as i64;
                    positions.push([p, p, p]);
                }
                next_pos += span_len as i64;
            } else if tok == cfg.image_token_id {
                let grid = image_grids.get(image_index).ok_or_else(|| {
                    inference_tensor::Error::msg("missing image grid for TMRoPE placeholder")
                })?;
                image_index += 1;
                if grid.len() != 3
                    || !(grid[1] as usize).is_multiple_of(merge)
                    || !(grid[2] as usize).is_multiple_of(merge)
                {
                    inference_tensor::bail!("invalid TMRoPE image grid");
                }
                let (gt, gh, gw) = (
                    grid[0] as usize,
                    grid[1] as usize / merge,
                    grid[2] as usize / merge,
                );
                if span_len != gt * gh * gw {
                    inference_tensor::bail!(
                        "TMRoPE image placeholder length {span_len} != grid output {}",
                        gt * gh * gw
                    );
                }
                for t in 0..gt {
                    for h in 0..gh {
                        for w in 0..gw {
                            positions.push([
                                next_pos + t as i64,
                                next_pos + h as i64,
                                next_pos + w as i64,
                            ]);
                        }
                    }
                }
                next_pos += gt.max(gh).max(gw) as i64;
            } else {
                let grid = video_grids.get(video_index).ok_or_else(|| {
                    inference_tensor::Error::msg("missing video grid for TMRoPE placeholder")
                })?;
                video_index += 1;
                if grid.len() != 3
                    || !(grid[1] as usize).is_multiple_of(merge)
                    || !(grid[2] as usize).is_multiple_of(merge)
                {
                    inference_tensor::bail!("invalid TMRoPE video grid");
                }
                let (gt, gh, gw) = (
                    grid[0] as usize,
                    grid[1] as usize / merge,
                    grid[2] as usize / merge,
                );
                if span_len != gt * gh * gw {
                    inference_tensor::bail!(
                        "TMRoPE video placeholder length {span_len} != grid output {}",
                        gt * gh * gw
                    );
                }
                let t_step = cfg.position_id_per_seconds.max(1.0);
                let mut max_t = 0i64;
                for t in 0..gt {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                    let t_off = (t as f64 * t_step).round() as i64;
                    max_t = max_t.max(t_off + 1);
                    for h in 0..gh {
                        for w in 0..gw {
                            positions.push([
                                next_pos + t_off,
                                next_pos + h as i64,
                                next_pos + w as i64,
                            ]);
                        }
                    }
                }
                next_pos += max_t.max(gh as i64).max(gw as i64);
            }
            cursor = media_end;
        }

        if positions.len() != valid.len() {
            inference_tensor::bail!("TMRoPE position count mismatch");
        }
        let max_pos = positions
            .iter()
            .flat_map(|p| p.iter())
            .copied()
            .max()
            .unwrap_or(-1);
        deltas.push(max_pos + 1 - valid.len() as i64);
        for ((orig_idx, _), pos) in valid.iter().zip(positions) {
            for axis in 0..3 {
                data[(axis * batch + batch_idx) * seq_len + orig_idx] = pos[axis];
            }
        }
    }
    if image_index != image_grids.len() || video_index != video_grids.len() {
        inference_tensor::bail!("TMRoPE grid count does not match placeholder count");
    }
    Ok((
        Tensor::from_vec(data, (3, batch, seq_len), input_ids.device())?,
        Tensor::from_vec(deltas, (batch, 1), input_ids.device())?,
    ))
}

fn mrope_position_deltas_for_broadcast(
    mrope_position_deltas: &Tensor,
    batch: usize,
) -> Result<Tensor> {
    match mrope_position_deltas.dims() {
        [b] if *b == batch => mrope_position_deltas.reshape((1, batch, 1)),
        [b, 1] if *b == batch => mrope_position_deltas.reshape((1, batch, 1)),
        [1, b, 1] if *b == batch => Ok(mrope_position_deltas.clone()),
        _ => inference_tensor::bail!(
            "MRoPE position deltas shape {:?} is incompatible with batch {batch}",
            mrope_position_deltas.shape()
        ),
    }
}

pub fn mrope_position_ids_for_input(
    position_ids: &Tensor,
    mrope_position_deltas: &Tensor,
    input_ids: &Tensor,
    seqlen_offsets: &[usize],
) -> Result<Tensor> {
    let (batch, seq_len) = input_ids.dims2()?;
    let (planes, pos_batch, full_len) = position_ids.dims3()?;
    if pos_batch != batch || seqlen_offsets.len() != batch {
        inference_tensor::bail!(
            "MRoPE position ids shape {:?} is incompatible with input shape {:?}",
            position_ids.shape(),
            input_ids.shape()
        );
    }

    if seqlen_offsets.iter().all(|offset| {
        offset
            .checked_add(seq_len)
            .is_some_and(|end| end <= full_len)
    }) {
        let mut indices = Vec::with_capacity(planes * batch * seq_len);
        for _ in 0..planes {
            for offset in seqlen_offsets {
                for pos in *offset..*offset + seq_len {
                    indices.push(u32::try_from(pos).map_err(inference_tensor::Error::wrap)?);
                }
            }
        }
        let indices = Tensor::from_vec(indices, (planes, batch, seq_len), position_ids.device())?;
        return position_ids.gather(&indices, 2);
    }

    let offsets = seqlen_offsets
        .iter()
        .map(|offset| i64::try_from(*offset).map_err(inference_tensor::Error::wrap))
        .collect::<Result<Vec<_>>>()?;
    let offsets = Tensor::from_vec(offsets, (1, batch, 1), input_ids.device())?;
    let seq_len_i64 = i64::try_from(seq_len).map_err(inference_tensor::Error::wrap)?;
    let relative =
        Tensor::arange(0i64, seq_len_i64, input_ids.device())?.reshape((1, 1, seq_len))?;
    let position_ids = offsets.broadcast_add(&relative)?.repeat((planes, 1, 1))?;
    let mrope_position_deltas = mrope_position_deltas_for_broadcast(mrope_position_deltas, batch)?;
    position_ids.broadcast_add(&mrope_position_deltas)
}

pub fn text_position_ids(input_ids: &Tensor, seqlen_offsets: &[usize]) -> Result<Tensor> {
    let (batch, seq_len) = input_ids.dims2()?;
    if seqlen_offsets.len() != batch {
        inference_tensor::bail!(
            "RoPE offsets ({}) do not match batch size {batch}",
            seqlen_offsets.len()
        );
    }
    crate::model::text_positions_tensor(seqlen_offsets, seq_len, input_ids.device())?
        .reshape((batch, seq_len))
}

pub fn text_decode_mrope_position_ids_from_context(
    input_ids: &Tensor,
    ctx: &crate::model::ModelForwardContext<'_>,
) -> Result<Option<Tensor>> {
    text_decode_position_ids_from_context(input_ids, ctx).and_then(|positions| {
        positions
            .map(|positions| {
                let (batch, seq_len) = positions.dims2()?;
                positions
                    .to_dtype(inference_tensor::DType::I64)?
                    .reshape((1, batch, seq_len))?
                    .repeat((3, 1, 1))
            })
            .transpose()
    })
}

pub fn text_decode_position_ids_from_context(
    input_ids: &Tensor,
    ctx: &crate::model::ModelForwardContext<'_>,
) -> Result<Option<Tensor>> {
    let (batch, seq_len) = input_ids.dims2()?;
    let rope_positions = match ctx.cache().rope_positions(input_ids.device()) {
        Some(rope_positions) => rope_positions.clone(),
        None if matches!(
            ctx.recurrent_batch_kind(),
            Some(RecurrentBatchKind::Decode | RecurrentBatchKind::SpeculativeDecode)
        ) =>
        {
            crate::model::decode_positions_tensor(ctx.position_ids(), seq_len, input_ids.device())?
        }
        None => return Ok(None),
    };
    if rope_positions.dim(0)? != batch * seq_len {
        inference_tensor::bail!(
            "rope positions shape {:?} is incompatible with input shape {:?}",
            rope_positions.shape(),
            input_ids.shape()
        );
    }
    Ok(Some(
        rope_positions
            .to_dtype(inference_tensor::DType::U32)?
            .reshape((batch, seq_len))?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::FlashParams;
    use crate::model::{ForwardCache, ModelForwardContext};
    use inference_tensor::IndexOp;

    #[test]
    fn mrope_position_ends_are_decode_only() -> Result<()> {
        let input_ids = Tensor::zeros(
            (2, 3),
            inference_tensor::DType::U32,
            &inference_tensor::Device::Cpu,
        )?;
        let offsets = [0, 0];
        let context_lens = [(0, 3), (0, 3)];
        let position_ids = [1, 10];
        let flash = FlashParams::empty(true);
        let prefill = ModelForwardContext::with_cache(
            ForwardCache::None,
            &offsets,
            &context_lens,
            &position_ids,
            &flash,
        )
        .with_recurrent_batch_kind(RecurrentBatchKind::Prefill);

        assert!(text_decode_mrope_position_ids_from_context(&input_ids, &prefill)?.is_none());

        let position_ids = [5, 10];
        let decode = ModelForwardContext::with_cache(
            ForwardCache::None,
            &offsets,
            &context_lens,
            &position_ids,
            &flash,
        )
        .with_recurrent_batch_kind(RecurrentBatchKind::SpeculativeDecode);
        let positions = text_decode_mrope_position_ids_from_context(&input_ids, &decode)?
            .expect("decode MRoPE positions missing");
        let text_positions = text_decode_position_ids_from_context(&input_ids, &decode)?
            .expect("decode text positions missing");

        assert_eq!(
            positions.i((0, .., ..))?.to_vec2::<i64>()?,
            vec![vec![2, 3, 4], vec![7, 8, 9]]
        );
        assert_eq!(text_positions.dims(), &[2, 3]);
        assert_eq!(
            text_positions.to_vec2::<u32>()?,
            vec![vec![2, 3, 4], vec![7, 8, 9]]
        );
        Ok(())
    }

    #[test]
    fn tmrope_aligns_audio_image_and_video_timelines() -> Result<()> {
        let cfg = TmRopeConfig {
            spatial_merge_size: 2,
            image_token_id: 100,
            video_token_id: 101,
            audio_token_id: 102,
            position_id_per_seconds: 25.0,
            seconds_per_chunk: 2.0,
        };
        // text(1) + audio(2) + image(2x2 merged = 4) + video(2x2x2 merged = 8) + text(1)
        let toks = vec![
            1u32, 102, 102, 100, 100, 100, 100, 101, 101, 101, 101, 101, 101, 101, 101, 2,
        ];
        let input_ids = Tensor::from_vec(toks, (1, 16), &inference_tensor::Device::Cpu)?;
        let image_grid =
            Tensor::from_vec(vec![1u32, 4, 4], (1, 3), &inference_tensor::Device::Cpu)?;
        let video_grid =
            Tensor::from_vec(vec![2u32, 4, 4], (1, 3), &inference_tensor::Device::Cpu)?;
        let (positions, deltas) = tmrope_position_ids(
            &input_ids,
            Some(&image_grid),
            Some(&video_grid),
            &AttentionMask::None,
            &cfg,
        )?;
        assert_eq!(positions.dims(), &[3, 1, 16]);
        let t_axis = positions.i((0, 0, ..))?.to_vec1::<i64>()?;
        let h_axis = positions.i((1, 0, ..))?.to_vec1::<i64>()?;
        let w_axis = positions.i((2, 0, ..))?.to_vec1::<i64>()?;
        // text 0; audio 1,2; image t=3..3, h=3,3,4,4, w=3,4,3,4 (next=5)
        // video frame 0 t=5, frame 1 t=5+25=30 (next=31); text 31
        assert_eq!(
            t_axis,
            vec![0, 1, 2, 3, 3, 3, 3, 5, 5, 5, 5, 30, 30, 30, 30, 31]
        );
        assert_eq!(
            h_axis,
            vec![0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 5, 5, 6, 6, 31]
        );
        assert_eq!(
            w_axis,
            vec![0, 1, 2, 3, 4, 3, 4, 5, 6, 5, 6, 5, 6, 5, 6, 31]
        );
        assert_eq!(deltas.to_vec2::<i64>()?, vec![vec![31 + 1 - 16]]);
        Ok(())
    }
}
