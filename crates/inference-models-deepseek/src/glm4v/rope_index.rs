//! 3D M-RoPE position ids matching transformers `Glm4vModel`, `Glm4vMoeModel`, and `GlmOcrModel`
//! `get_rope_index`: each image or video frame is a `(1, h, w)` clip that advances the cursor by
//! `max(h, w) / spatial_merge_size`.

use inference_tensor::{Device, Result, Tensor};

fn prompt_positions(
    input_ids: &[u32],
    clip_grids: &[(usize, usize, usize)],
    image_token_id: u32,
    merge: usize,
) -> ([Vec<i64>; 3], i64) {
    let seq = input_ids.len();
    let mut rows: [Vec<i64>; 3] = [
        Vec::with_capacity(seq),
        Vec::with_capacity(seq),
        Vec::with_capacity(seq),
    ];
    let mut current_pos: i64 = 0;
    let mut st = 0usize;

    let emit_text = |rows: &mut [Vec<i64>; 3], start: i64, len: usize| {
        for k in 0..len as i64 {
            for row in rows.iter_mut() {
                row.push(start + k);
            }
        }
    };

    for &(t, h, w) in clip_grids {
        for _ in 0..t {
            let ed = (st..seq)
                .find(|&i| input_ids[i] == image_token_id)
                .unwrap_or(seq);
            let text_len = ed - st;
            emit_text(&mut rows, current_pos, text_len);
            current_pos += text_len as i64;

            let (llm_h, llm_w) = (h / merge, w / merge);
            let base = current_pos;
            for hi in 0..llm_h as i64 {
                for wi in 0..llm_w as i64 {
                    rows[0].push(base);
                    rows[1].push(base + hi);
                    rows[2].push(base + wi);
                }
            }
            current_pos = base + llm_h.max(llm_w) as i64;
            st = ed + llm_h * llm_w;
        }
    }

    if st < seq {
        emit_text(&mut rows, current_pos, seq - st);
    }

    debug_assert_eq!(rows[0].len(), seq);
    let max_pos = rows.iter().flatten().copied().max().unwrap_or(-1);
    (rows, max_pos + 1 - seq as i64)
}

pub fn position_delta(
    prompt: &[u32],
    clip_grids: &[(usize, usize, usize)],
    image_token_id: u32,
    merge: usize,
) -> i64 {
    prompt_positions(prompt, clip_grids, image_token_id, merge).1
}

/// Builds `[3, batch, len]` M-RoPE position ids for each row's window starting at `offsets[b]`.
pub fn window_positions(
    prompts: &[Vec<u32>],
    grids: &[Vec<(usize, usize, usize)>],
    image_token_id: u32,
    merge: usize,
    offsets: &[usize],
    len: usize,
    dev: &Device,
) -> Result<Tensor> {
    let batch = prompts.len();
    let mut planes: [Vec<i64>; 3] = std::array::from_fn(|_| Vec::with_capacity(batch * len));
    for (b, prompt) in prompts.iter().enumerate() {
        let (rows, delta) = prompt_positions(prompt, &grids[b], image_token_id, merge);
        for (plane, row) in planes.iter_mut().zip(&rows) {
            plane.extend((offsets[b]..offsets[b] + len).map(|i| match row.get(i) {
                Some(&pos) => pos,
                None => i as i64 + delta,
            }));
        }
    }
    Tensor::from_vec(planes.concat(), (3, batch, len), dev)
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMG: u32 = 999;
    const BOS: u32 = 997;
    const EOS: u32 = 998;

    fn at(positions: &Tensor, row: usize, col: usize) -> Vec<i64> {
        positions
            .narrow(1, row, 1)
            .and_then(|t| t.narrow(2, col, 1))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<i64>())
            .unwrap()
    }

    #[test]
    fn single_non_square_image_and_decode_delta() {
        // 1x4x6 patches with merge=2 -> 2x3 = 6 image tokens, advances cursor by max(2, 3) = 3.
        let prompt = vec![10, BOS, IMG, IMG, IMG, IMG, IMG, IMG, EOS, 11];
        let (rows, delta) = prompt_positions(&prompt, &[(1, 4, 6)], IMG, 2);
        // text: [10, BOS] -> 0, 1
        // image (base=2): T=[2,2,2,2,2,2], H=[2,2,2,3,3,3], W=[2,3,4,2,3,4]
        // next cursor = 2 + max(2, 3) = 5 -> EOS=5, 11=6
        assert_eq!(rows[0], vec![0, 1, 2, 2, 2, 2, 2, 2, 5, 6]);
        assert_eq!(rows[1], vec![0, 1, 2, 2, 2, 3, 3, 3, 5, 6]);
        assert_eq!(rows[2], vec![0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);
        assert_eq!(delta, 7 - 10);

        let win = window_positions(
            std::slice::from_ref(&prompt),
            &[vec![(1, 4, 6)]],
            IMG,
            2,
            &[prompt.len()],
            2,
            &Device::Cpu,
        )
        .unwrap();
        assert_eq!(at(&win, 0, 0), vec![7, 7, 7]);
        assert_eq!(at(&win, 0, 1), vec![8, 8, 8]);
    }

    #[test]
    fn multiframe_video_with_timestamps_advances_per_frame() {
        let prompt = vec![
            1, BOS, IMG, IMG, IMG, IMG, EOS, 20, BOS, IMG, IMG, IMG, IMG, EOS, 21, 2,
        ];
        let (rows, delta) = prompt_positions(&prompt, &[(1, 4, 4), (1, 4, 4)], IMG, 2);
        // [1, BOS] -> 0, 1
        // frame 0 (base=2): T=2, H=[2,2,3,3], W=[2,3,2,3]; next=4
        // [EOS, 20, BOS] -> 4, 5, 6
        // frame 1 (base=7): T=7, H=[7,7,8,8], W=[7,8,7,8]; next=9
        // [EOS, 21, 2] -> 9, 10, 11
        assert_eq!(
            rows[0],
            vec![0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 7, 7, 7, 9, 10, 11]
        );
        assert_eq!(
            rows[1],
            vec![0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 8, 8, 9, 10, 11]
        );
        assert_eq!(
            rows[2],
            vec![0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 7, 8, 9, 10, 11]
        );
        assert_eq!(delta, 12 - 16);
    }

    #[test]
    fn window_slices_mixed_batch_accurately() {
        let row0 = vec![1, BOS, IMG, IMG, IMG, IMG, EOS, 2];
        let row1 = vec![5, 6, 7, 8, 9, 10, 11, 12];
        let grids = vec![vec![(1, 4, 4)], vec![]];
        let (full0, _) = prompt_positions(&row0, &grids[0], IMG, 2);
        let (full1, _) = prompt_positions(&row1, &grids[1], IMG, 2);
        let win =
            window_positions(&[row0, row1], &grids, IMG, 2, &[2, 2], 4, &Device::Cpu).unwrap();
        for col in 0..4 {
            assert_eq!(
                at(&win, 0, col),
                (0..3).map(|p| full0[p][2 + col]).collect::<Vec<_>>()
            );
            assert_eq!(
                at(&win, 1, col),
                (0..3).map(|p| full1[p][2 + col]).collect::<Vec<_>>()
            );
        }
    }
}
