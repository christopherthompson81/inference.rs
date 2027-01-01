use half::f16;
use rayon::prelude::*;

use super::codebook::{STEP_WEIGHTS, default_expanded_lut};
use super::rotation::{
    STEPS, TILE, choose_rotation_dims, generate_rotation, pad_in_features, rotate_row,
};

pub const MIN_RATE: u8 = 4;
pub const MAX_RATE: u8 = 8;
pub const DEFAULT_RATE: u8 = 6;
pub const DEFAULT_BEAM_WIDTH: usize = 8;

#[inline]
pub fn tile_bytes(rate: u8) -> usize {
    18 * usize::from(rate)
}

pub fn validate_rate(rate: u8) -> inference_tensor::Result<()> {
    if !(MIN_RATE..=MAX_RATE).contains(&rate) {
        inference_tensor::bail!("FV510 rate must be in {MIN_RATE}..={MAX_RATE}, got {rate}");
    }
    Ok(())
}

/// Packs 144 `rate`-bit symbols into a circular MSB-first bit string of `18 * rate` bytes.
pub fn pack_tile_symbols(symbols: &[u8; STEPS], rate: u8, out: &mut [u8]) {
    let r = usize::from(rate);
    debug_assert_eq!(out.len(), 18 * r);
    out.fill(0);
    let mut bit_pos = 0usize;
    for &sym in symbols {
        for shift in (0..r).rev() {
            if ((sym >> shift) & 1) != 0 {
                out[bit_pos >> 3] |= 1u8 << (7 - (bit_pos & 7));
            }
            bit_pos += 1;
        }
    }
}

/// Reads the 16-bit trellis state for step `t` (ending at bit `(t + 1) * rate`, wrapping around).
#[inline]
pub fn tile_step_state(tile: &[u8], rate: usize, t: usize) -> u16 {
    let nb = tile.len();
    let nbits = nb * 8;
    let off = (t * rate + rate + nbits - 16) % nbits;
    let b = off >> 3;
    let sh = off & 7;
    let b0 = u32::from(tile[b]);
    let b1 = u32::from(tile[(b + 1) % nb]);
    let b2 = u32::from(tile[(b + 2) % nb]);
    let word = (b0 << 16) | (b1 << 8) | b2;
    ((word >> (8 - sh)) & 0xFFFF) as u16
}

/// Decodes one `18 * rate`-byte tile into 576 rotated weights scaled by `alpha`.
pub fn decode_tile(
    tile: &[u8],
    rate: u8,
    expanded_lut: &[[f32; STEP_WEIGHTS]],
    alpha: f32,
    out: &mut [f32; TILE],
) {
    let r = usize::from(rate);
    debug_assert_eq!(tile.len(), 18 * r);
    for t in 0..STEPS {
        let state = tile_step_state(tile, r, t);
        let vals = expanded_lut[usize::from(state)];
        let base = t * STEP_WEIGHTS;
        out[base] = vals[0] * alpha;
        out[base + 1] = vals[1] * alpha;
        out[base + 2] = vals[2] * alpha;
        out[base + 3] = vals[3] * alpha;
    }
}

/// Computes the unscaled dot product of one decoded tile with a 576-element rotated input slice.
#[inline]
pub fn dot_tile(
    tile: &[u8],
    rate: u8,
    expanded_lut: &[[f32; STEP_WEIGHTS]],
    x_tile: &[f32],
) -> f32 {
    let r = usize::from(rate);
    debug_assert_eq!(tile.len(), 18 * r);
    debug_assert_eq!(x_tile.len(), TILE);
    let mut acc = 0.0f32;
    for t in 0..STEPS {
        let state = tile_step_state(tile, r, t);
        let vals = expanded_lut[usize::from(state)];
        let base = t * STEP_WEIGHTS;
        acc += vals[0] * x_tile[base]
            + vals[1] * x_tile[base + 1]
            + vals[2] * x_tile[base + 2]
            + vals[3] * x_tile[base + 3];
    }
    acc
}

#[derive(Clone, Copy)]
struct BeamNode {
    cost: f32,
    state: u16,
}

#[derive(Clone, Copy, Default)]
struct BackPtr {
    parent: u16,
    sym: u8,
}

#[inline]
fn sq_err_4(a: [f32; 4], b: &[f32]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let d3 = a[3] - b[3];
    d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
}

struct BeamScratch {
    beam: Vec<BeamNode>,
    back: Vec<BackPtr>,
    candidates: Vec<(f32, u16, u16, u8)>,
}

impl BeamScratch {
    fn new(beam_width: usize, n_sym: usize) -> Self {
        Self {
            beam: Vec::with_capacity(beam_width),
            back: vec![BackPtr::default(); STEPS * beam_width],
            candidates: Vec::with_capacity(beam_width * n_sym),
        }
    }
}

fn run_beam_pass(
    target: &[f32; TILE],
    rate: u8,
    expanded_lut: &[[f32; STEP_WEIGHTS]],
    beam_width: usize,
    init_state: u16,
    constrain_tail: bool,
    scratch: &mut BeamScratch,
) -> ([u8; STEPS], u16) {
    let k = usize::from(rate);
    let n_sym = 1usize << k;
    let sym_mask = (n_sym - 1) as u16;
    let beam = &mut scratch.beam;
    let back = &mut scratch.back;
    let candidates = &mut scratch.candidates;

    beam.clear();
    beam.push(BeamNode {
        cost: 0.0,
        state: init_state,
    });

    for t in 0..STEPS {
        candidates.clear();
        let target_slice = &target[t * STEP_WEIGHTS..(t + 1) * STEP_WEIGHTS];
        let bits_after = (STEPS - 1 - t) * k;
        let fixed_bits = if constrain_tail {
            16usize.saturating_sub(bits_after).min(k)
        } else {
            0
        };

        if fixed_bits == k {
            let forced_sym = ((init_state >> bits_after) & sym_mask) as u8;
            for (p_idx, node) in beam.iter().enumerate() {
                let next_state = (node.state << k) | u16::from(forced_sym);
                let err = sq_err_4(expanded_lut[usize::from(next_state)], target_slice);
                candidates.push((node.cost + err, next_state, p_idx as u16, forced_sym));
            }
        } else if fixed_bits > 0 {
            let fixed_mask = ((1usize << fixed_bits) - 1) as u16;
            let fixed_low = (init_state >> bits_after) & fixed_mask;
            let free_count = 1usize << (k - fixed_bits);
            for (p_idx, node) in beam.iter().enumerate() {
                for hi in 0..free_count {
                    let sym = (((hi as u16) << fixed_bits) | fixed_low) as u8;
                    let next_state = (node.state << k) | u16::from(sym);
                    let err = sq_err_4(expanded_lut[usize::from(next_state)], target_slice);
                    candidates.push((node.cost + err, next_state, p_idx as u16, sym));
                }
            }
        } else {
            for (p_idx, node) in beam.iter().enumerate() {
                for sym in 0..n_sym {
                    let next_state = (node.state << k) | (sym as u16);
                    let err = sq_err_4(expanded_lut[usize::from(next_state)], target_slice);
                    candidates.push((node.cost + err, next_state, p_idx as u16, sym as u8));
                }
            }
        }

        let keep = (beam_width * 2).min(candidates.len());
        if keep < candidates.len() {
            candidates.select_nth_unstable_by(keep, |a, b| a.0.total_cmp(&b.0));
            candidates.truncate(keep);
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        // keep best unique states up to beam_width
        beam.clear();
        let row_base = t * beam_width;
        for &(cost, state, parent, sym) in candidates.iter() {
            if beam.len() >= beam_width {
                break;
            }
            if beam.iter().any(|n| n.state == state) {
                continue;
            }
            let slot = beam.len();
            beam.push(BeamNode { cost, state });
            back[row_base + slot] = BackPtr { parent, sym };
        }
    }

    let best_end = 0usize;
    let end_state = beam[best_end].state;
    let mut symbols = [0u8; STEPS];
    let mut cur = best_end;
    for t in (0..STEPS).rev() {
        let bp = back[t * beam_width + cur];
        symbols[t] = bp.sym;
        cur = usize::from(bp.parent);
    }
    (symbols, end_state)
}

fn encode_tile_viterbi_with_scratch(
    target: &[f32; TILE],
    rate: u8,
    expanded_lut: &[[f32; STEP_WEIGHTS]],
    beam_width: usize,
    out_bytes: &mut [u8],
    scratch: &mut BeamScratch,
) {
    let (_pass1_syms, tail_state) =
        run_beam_pass(target, rate, expanded_lut, beam_width, 0, false, scratch);
    let (syms, end_state) = run_beam_pass(
        target,
        rate,
        expanded_lut,
        beam_width,
        tail_state,
        true,
        scratch,
    );
    debug_assert_eq!(end_state, tail_state);
    pack_tile_symbols(&syms, rate, out_bytes);
}

/// Two-pass exact tail-biting beam-Viterbi trellis encoder for one 576-weight normalized tile.
pub fn encode_tile_viterbi(
    target: &[f32; TILE],
    rate: u8,
    expanded_lut: &[[f32; STEP_WEIGHTS]],
    beam_width: usize,
    out_bytes: &mut [u8],
) {
    let mut scratch = BeamScratch::new(beam_width, 1usize << usize::from(rate));
    encode_tile_viterbi_with_scratch(
        target,
        rate,
        expanded_lut,
        beam_width,
        out_bytes,
        &mut scratch,
    );
}

pub struct EncodedMatrix {
    pub tiles: Vec<u8>,
    pub rates: Vec<u8>,
    pub expert_offsets: Vec<u32>,
    pub alpha: Vec<f16>,
    pub rot_sign: Vec<f32>,
    pub rot_q: Vec<f32>,
    pub had_size: usize,
    pub q_size: usize,
    pub in_padded: usize,
}

struct EncodeCtx<'a> {
    out_features: usize,
    in_features: usize,
    signs: &'a [f32],
    q: &'a [f32],
    had_size: usize,
    q_size: usize,
    expanded_lut: &'a [[f32; STEP_WEIGHTS]],
    beam_width: usize,
}

fn encode_single_2d_slice(rows_f32: &[f32], rate: u8, ctx: &EncodeCtx<'_>) -> (Vec<u8>, Vec<f16>) {
    let in_padded = ctx.had_size * ctx.q_size;
    let tiles_per_row = in_padded / TILE;
    let tbytes = tile_bytes(rate);
    let row_bytes = tiles_per_row * tbytes;

    let mut tiles = vec![0u8; ctx.out_features * row_bytes];
    let mut alphas = vec![f16::ZERO; ctx.out_features];

    tiles
        .par_chunks_exact_mut(row_bytes)
        .zip(alphas.par_iter_mut())
        .enumerate()
        .for_each(|(r, (row_tile_buf, alpha_slot))| {
            let src_row = &rows_f32[r * ctx.in_features..(r + 1) * ctx.in_features];
            let mut w_rot = vec![0.0f32; in_padded];
            rotate_row(
                src_row,
                &mut w_rot,
                ctx.signs,
                ctx.q,
                ctx.had_size,
                ctx.q_size,
            );

            let energy: f32 = w_rot.iter().map(|v| v * v).sum();
            let rms = (energy / (in_padded as f32)).sqrt();
            if rms < 1e-12 {
                *alpha_slot = f16::ZERO;
                return;
            }

            let inv_rms = 1.0 / rms;
            let mut norm_tile = [0.0f32; TILE];
            let mut decoded_tile = [0.0f32; TILE];
            let mut scratch = BeamScratch::new(ctx.beam_width, 1usize << usize::from(rate));
            let mut dot_wq = 0.0f64;
            let mut dot_qq = 0.0f64;

            for ti in 0..tiles_per_row {
                let w_slice = &w_rot[ti * TILE..(ti + 1) * TILE];
                for i in 0..TILE {
                    norm_tile[i] = w_slice[i] * inv_rms;
                }
                let out_slice = &mut row_tile_buf[ti * tbytes..(ti + 1) * tbytes];
                encode_tile_viterbi_with_scratch(
                    &norm_tile,
                    rate,
                    ctx.expanded_lut,
                    ctx.beam_width,
                    out_slice,
                    &mut scratch,
                );
                decode_tile(out_slice, rate, ctx.expanded_lut, 1.0, &mut decoded_tile);
                for i in 0..TILE {
                    dot_wq += f64::from(w_slice[i]) * f64::from(decoded_tile[i]);
                    dot_qq += f64::from(decoded_tile[i]) * f64::from(decoded_tile[i]);
                }
            }

            // closed-form least-squares alpha refit
            let best_alpha = if dot_qq > 1e-12 {
                (dot_wq / dot_qq) as f32
            } else {
                rms
            };
            *alpha_slot = f16::from_f32(best_alpha);
        });

    (tiles, alphas)
}

pub fn encode_matrix_2d(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    rate: u8,
    seed: u64,
    beam_width: usize,
) -> inference_tensor::Result<EncodedMatrix> {
    validate_rate(rate)?;
    let in_padded = pad_in_features(in_features);
    let (had_size, q_size) = choose_rotation_dims(in_padded);
    let (rot_sign, rot_q) = generate_rotation(in_padded, seed);
    let ctx = EncodeCtx {
        out_features,
        in_features,
        signs: &rot_sign,
        q: &rot_q,
        had_size,
        q_size,
        expanded_lut: default_expanded_lut(),
        beam_width,
    };

    let (tiles, alpha) = encode_single_2d_slice(weights, rate, &ctx);

    Ok(EncodedMatrix {
        tiles,
        rates: vec![rate],
        expert_offsets: vec![0],
        alpha,
        rot_sign,
        rot_q,
        had_size,
        q_size,
        in_padded,
    })
}

pub fn encode_experts_3d(
    weights: &[f32],
    num_experts: usize,
    out_features: usize,
    in_features: usize,
    rates: &[u8],
    seed: u64,
    beam_width: usize,
) -> inference_tensor::Result<EncodedMatrix> {
    if rates.len() != num_experts {
        inference_tensor::bail!(
            "FV510 rates len {} does not match num_experts {num_experts}",
            rates.len()
        );
    }
    for &r in rates {
        validate_rate(r)?;
    }

    let in_padded = pad_in_features(in_features);
    let (had_size, q_size) = choose_rotation_dims(in_padded);
    let (rot_sign, rot_q) = generate_rotation(in_padded, seed);
    let ctx = EncodeCtx {
        out_features,
        in_features,
        signs: &rot_sign,
        q: &rot_q,
        had_size,
        q_size,
        expanded_lut: default_expanded_lut(),
        beam_width,
    };
    let expert_elems = out_features * in_features;

    let mut all_tiles = Vec::new();
    let mut expert_offsets = Vec::with_capacity(num_experts);
    let mut all_alphas = Vec::with_capacity(num_experts * out_features);

    for (e, &rate) in rates.iter().enumerate() {
        let offset = u32::try_from(all_tiles.len())
            .map_err(|_| inference_tensor::Error::Msg("FV510 tile buffer exceeds u32".into()))?;
        expert_offsets.push(offset);
        let slice = &weights[e * expert_elems..(e + 1) * expert_elems];
        let (tiles, alphas) = encode_single_2d_slice(slice, rate, &ctx);
        all_tiles.extend_from_slice(&tiles);
        all_alphas.extend_from_slice(&alphas);
    }

    Ok(EncodedMatrix {
        tiles: all_tiles,
        rates: rates.to_vec(),
        expert_offsets,
        alpha: all_alphas,
        rot_sign,
        rot_q,
        had_size,
        q_size,
        in_padded,
    })
}
