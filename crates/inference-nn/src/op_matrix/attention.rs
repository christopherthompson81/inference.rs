//! Attention as models call it (`Sdpa::run_attention`), by head size, GQA grouping and mask, against softmax(QK^T)V
//! written out in F32.

use inference_tensor::op_matrix::{Case, Inputs};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::attention::{AttentionMask, FlashParams, Sdpa, SdpaParams};
use crate::layers::{CausalMaskConfig, CausalMasker};

pub(super) const HEADS: usize = 8;
// a prompt chunk, decode and verify against a long cache, and the cache's length
const PROMPT: usize = 70;
const VERIFY: usize = 4;
const CACHE: usize = 300;
// q and k scaled (exactly, a power of two) so scores reach a few units: a flat softmax would hide weight errors
pub(super) const SHARPEN: f64 = 2.0;
const WINDOW: usize = 32;
const SOFTCAP: f32 = 2.0;
// two bidirectional blocks, as a vision encoder's mask over two images; odd, so a 16-bit mask's word straddles an edge
const BLOCK: usize = 31;
const Q_SEED: u64 = 41;
const K_SEED: u64 = 42;
const V_SEED: u64 = 43;
const SINK_SEED: u64 = 44;
// every dtype: fused kernels sum P.V in f32 (<= 2.3e-3 a row in BF16); probabilities rounded to bf16 cost ~1e-2
const ATTENTION_TOLERANCE: f32 = 5e-3;

#[derive(Clone, Copy)]
pub(super) enum Mask {
    Causal,
    None,
    Bidirectional,
    Blocks,
}

#[derive(Clone, Copy)]
pub(super) struct Shape {
    head_dim: usize,
    groups: usize,
    q_len: usize,
    k_len: usize,
    mask: Mask,
    window: Option<usize>,
    softcap: Option<f32>,
    sinks: bool,
}

impl Shape {
    pub(super) fn kv_heads(&self) -> usize {
        HEADS / self.groups
    }

    pub(super) fn scale(&self) -> f32 {
        1.0 / f32::from(u16::try_from(self.head_dim).expect("a head size")).sqrt()
    }

    fn causal(&self) -> bool {
        matches!(self.mask, Mask::Causal)
    }

    // the eager kernels' mask: queries sit at the cache's end
    fn visible(&self, query: usize, key: usize) -> bool {
        let pos = self.k_len - self.q_len + query;
        let future = self.causal() && key > pos;
        let too_old = self.window.is_some_and(|w| pos >= w && key <= pos - w);
        let other_block = matches!(self.mask, Mask::Blocks) && key / BLOCK != pos / BLOCK;
        !(future || too_old || other_block)
    }

    fn additive_mask(&self) -> Vec<f32> {
        (0..self.q_len)
            .flat_map(|q| (0..self.k_len).map(move |k| (q, k)))
            .map(|(q, k)| {
                if self.visible(q, k) {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect()
    }
}

pub(super) fn reference(
    s: &Shape,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: Option<&Tensor>,
) -> Result<Tensor> {
    let repeat = |t: &Tensor| -> Result<Tensor> {
        let (b, h, n, d) = t.dims4()?;
        t.unsqueeze(2)?
            .expand((b, h, s.groups, n, d))?
            .reshape((b, h * s.groups, n, d))
    };
    let (k, v) = (repeat(k)?, repeat(v)?);
    let mut scores = (q.matmul(&k.t()?)? * f64::from(s.scale()))?;
    if let Some(cap) = s.softcap {
        scores = ((scores / f64::from(cap))?.tanh()? * f64::from(cap))?;
    }
    let mask = Tensor::from_vec(s.additive_mask(), (1, 1, s.q_len, s.k_len), &Device::Cpu)?;
    scores = scores.broadcast_add(&mask)?;
    let probs = match sinks {
        Some(sinks) => {
            let sink = sinks
                .reshape((1, HEADS, 1, 1))?
                .expand((1, HEADS, s.q_len, 1))?;
            let all = Tensor::cat(&[&scores, &sink.contiguous()?], D::Minus1)?;
            inference_tensor::nn::ops::softmax_last_dim(&all)?.narrow(D::Minus1, 0, s.k_len)?
        }
        None => inference_tensor::nn::ops::softmax_last_dim(&scores)?,
    };
    probs.matmul(&v)
}

fn run(s: &Shape, i: &Inputs) -> Result<Tensor> {
    let q = (i.x(&[1, HEADS, s.q_len, s.head_dim], Q_SEED)? * SHARPEN)?;
    let k = (i.x(&[1, s.kv_heads(), s.k_len, s.head_dim], K_SEED)? * SHARPEN)?;
    let v = i.x(&[1, s.kv_heads(), s.k_len, s.head_dim], V_SEED)?;
    let sinks = if s.sinks {
        Some(i.x(&[HEADS], SINK_SEED)?)
    } else {
        None
    };
    if i.is_reference() {
        return reference(s, &q, &k, &v, sinks.as_ref());
    }
    let mask = match s.mask {
        // the mask a decoder's masker gives this device: CausalFlash where the kernels apply it, else a tensor
        Mask::Causal => {
            let ids = Tensor::zeros((1, s.q_len), DType::U32, i.device())?;
            let config = CausalMaskConfig {
                sliding_window: s.window,
                force_custom: false,
            };
            let past = [s.k_len - s.q_len];
            CausalMasker.make_causal_mask(&ids, &&past[..], i.dtype(), &config)?
        }
        Mask::None | Mask::Bidirectional => AttentionMask::None,
        Mask::Blocks => {
            AttentionMask::Custom(i.tensor(s.additive_mask(), &[1, 1, s.q_len, s.k_len])?)
        }
    };
    let params = SdpaParams {
        n_kv_groups: s.groups,
        softcap: s.softcap,
        softmax_scale: s.scale(),
        sliding_window: s.window,
        sinks,
        chunk: None,
    };
    let flash = FlashParams::empty(!matches!(s.mask, Mask::Bidirectional | Mask::Blocks));
    Sdpa.run_attention(&q, &k, &v, &mask, Some(&flash), &params)
}

pub(super) fn shape(
    head_dim: usize,
    groups: usize,
    q_len: usize,
    k_len: usize,
    mask: Mask,
) -> Shape {
    Shape {
        head_dim,
        groups,
        q_len,
        k_len,
        mask,
        window: None,
        softcap: None,
        sinks: false,
    }
}

pub(super) fn attention_cases() -> Vec<Case> {
    let mut shapes = Vec::new();
    for head_dim in [64, 128, 256, 512] {
        let name = |kind: &str, groups: usize| format!("attn_{kind}_d{head_dim}_g{groups}");
        shapes.push((
            name("prompt", 4),
            shape(head_dim, 4, PROMPT, PROMPT, Mask::Causal),
        ));
        shapes.push((name("decode", 4), shape(head_dim, 4, 1, CACHE, Mask::None)));
        shapes.push((
            name("verify", 4),
            shape(head_dim, 4, VERIFY, CACHE, Mask::Causal),
        ));
        shapes.push((
            name("bidirectional", 4),
            shape(head_dim, 4, PROMPT, PROMPT, Mask::Bidirectional),
        ));
    }
    for groups in [1, 8] {
        let name = |kind: &str| format!("attn_{kind}_d128_g{groups}");
        shapes.push((
            name("prompt"),
            shape(128, groups, PROMPT, PROMPT, Mask::Causal),
        ));
        shapes.push((name("decode"), shape(128, groups, 1, CACHE, Mask::None)));
    }
    let windowed = |s: Shape| Shape {
        window: Some(WINDOW),
        ..s
    };
    let capped = |s: Shape| Shape {
        softcap: Some(SOFTCAP),
        ..s
    };
    let sunk = |s: Shape| Shape { sinks: true, ..s };
    shapes.extend([
        (
            "attn_window_prompt_d256_g4".into(),
            windowed(shape(256, 4, PROMPT, PROMPT, Mask::Causal)),
        ),
        (
            "attn_window_decode_d256_g4".into(),
            windowed(shape(256, 4, 1, CACHE, Mask::None)),
        ),
        (
            "attn_softcap_prompt_d256_g4".into(),
            capped(shape(256, 4, PROMPT, PROMPT, Mask::Causal)),
        ),
        (
            "attn_softcap_decode_d256_g4".into(),
            capped(shape(256, 4, 1, CACHE, Mask::None)),
        ),
        (
            "attn_sinks_prompt_d64_g8".into(),
            sunk(shape(64, 8, PROMPT, PROMPT, Mask::Causal)),
        ),
        (
            "attn_sinks_decode_d64_g8".into(),
            sunk(shape(64, 8, 1, CACHE, Mask::None)),
        ),
        (
            "attn_sinks_window_prompt_d64_g8".into(),
            windowed(sunk(shape(64, 8, PROMPT, PROMPT, Mask::Causal))),
        ),
        (
            "attn_blocks_d64_g1".into(),
            shape(64, 1, 2 * BLOCK, 2 * BLOCK, Mask::Blocks),
        ),
    ]);
    let mut out: Vec<Case> = shapes
        .into_iter()
        .map(|(name, s)| Case::new(name, move |i| run(&s, i)).with_tolerance(ATTENTION_TOLERANCE))
        .collect();
    out.push(f32_values_case());
    out.push(qsa_scores_case());
    out.push(qsa_select_cells_case());
    out.push(rel_pos_case());
    out
}

const F32_VALUES_HEAD_DIM: usize = 128;
const F32_VALUES_SEQ: usize = 64;
const F32_VALUES_SCALE_V: f64 = 64.0;

fn f32_values_case() -> Case {
    Case::new("attn_f32_values_d128_g1", |i| {
        let s = shape(
            F32_VALUES_HEAD_DIM,
            1,
            F32_VALUES_SEQ,
            F32_VALUES_SEQ,
            Mask::Bidirectional,
        );
        let q = (i.x(&[1, HEADS, F32_VALUES_SEQ, F32_VALUES_HEAD_DIM], Q_SEED)? * SHARPEN)?;
        let k = (i.x(&[1, HEADS, F32_VALUES_SEQ, F32_VALUES_HEAD_DIM], K_SEED)? * SHARPEN)?;
        let v =
            (i.x(&[1, HEADS, F32_VALUES_SEQ, F32_VALUES_HEAD_DIM], V_SEED)? * F32_VALUES_SCALE_V)?;
        if i.is_reference() {
            return reference(&s, &q, &k, &v, None);
        }
        #[cfg(feature = "cuda")]
        if q.device().is_cuda() && q.dtype() != DType::F32 {
            // inference_fattn expects (b, seq, heads, head_dim)
            let q_bshd = q.transpose(1, 2)?.contiguous()?;
            let k_bshd = k.transpose(1, 2)?.contiguous()?;
            let v_bshd = v.transpose(1, 2)?.contiguous()?;
            let opts = inference_fattn::FattnOptions {
                scale: s.scale(),
                f32_values: true,
                ..Default::default()
            };
            if inference_fattn::supported(&q_bshd, &k_bshd, &v_bshd, &opts)? {
                return inference_fattn::flash_attn(&q_bshd, &k_bshd, &v_bshd, &opts)?
                    .transpose(1, 2)?
                    .contiguous();
            }
        }
        // off CUDA 16-bit, callers promote inputs to F32 and run SDPA for exact value accumulation
        let params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: s.scale(),
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let flash = FlashParams::empty(false);
        let out = Sdpa.run_attention(
            &q.to_dtype(DType::F32)?,
            &k.to_dtype(DType::F32)?,
            &v.to_dtype(DType::F32)?,
            &AttentionMask::None,
            Some(&flash),
            &params,
        )?;
        out.to_dtype(q.dtype())
    })
    .with_tolerance(ATTENTION_TOLERANCE)
}

const QSA_SEQS: usize = 2;
const QSA_ROWS_PER_SEQ: usize = 4;
const QSA_HEADS: usize = 4;
const QSA_D: usize = 64;
const QSA_SPLIT: usize = 32;
const QSA_POOLS: usize = 64;
const QSA_CELLS: usize = 128;
const QSA_SELECT_ROWS: usize = 8;
const QSA_SELECT_K: usize = 8;
const QSA_SELECT_RATIO: usize = 4;

fn qsa_scores_case() -> Case {
    Case::new("attn_qsa_scores_d64", |i| {
        let rows = QSA_SEQS * QSA_ROWS_PER_SEQ;
        let q = i.x(&[rows, QSA_HEADS, QSA_D], Q_SEED)?;
        let keys_lo = i.x(&[QSA_CELLS, QSA_SPLIT], K_SEED)?;
        let keys_hi = i.x(&[QSA_CELLS, QSA_D - QSA_SPLIT], V_SEED)?;
        let cell_ids: Vec<u32> = (0..QSA_SEQS * QSA_POOLS)
            .map(|k| u32::try_from((k * 7 + 3) % QSA_CELLS).expect("cell index"))
            .collect();
        let cells = Tensor::from_vec(cell_ids, (QSA_SEQS, QSA_POOLS), i.device())?;
        let scale = 1.0 / f32::from(u16::try_from(QSA_D).expect("QSA head dim")).sqrt();
        crate::cuda::qsa::qsa_scores(
            &q,
            &keys_lo,
            Some(&keys_hi),
            &cells,
            QSA_ROWS_PER_SEQ,
            scale,
        )
    })
    .with_tolerance(1.5e-2)
}

fn qsa_select_cells_case() -> Case {
    Case::new("attn_qsa_select_cells", |i| {
        let scores = i
            .held_in(DType::F32)
            .distinct(&[QSA_SELECT_ROWS, QSA_POOLS], Q_SEED)?;
        let pos: Vec<u32> = (0..QSA_SELECT_ROWS)
            .map(|r| {
                u32::try_from((QSA_POOLS - 2) * QSA_SELECT_RATIO - r * 3).expect("pool position")
            })
            .collect();
        let positions = Tensor::from_vec(pos, QSA_SELECT_ROWS, i.device())?;
        crate::cuda::qsa::qsa_select_cells(&scores, &positions, QSA_SELECT_K, QSA_SELECT_RATIO)?
            .to_dtype(DType::F32)
    })
    .with_tolerance(1e-5)
}

const REL_POS_HEADS: usize = 4;
const REL_POS_HEAD_DIM: usize = 64;
const REL_POS_LEN: usize = 32;

fn rel_shift_composite(scores: &Tensor, keys: usize) -> Result<Tensor> {
    let (b, h, q, p) = scores.dims4()?;
    let padded = Tensor::cat(
        &[
            &Tensor::zeros((b, h, q, 1), scores.dtype(), scores.device())?,
            scores,
        ],
        3,
    )?
    .reshape((b, h, p + 1, q))?
    .narrow(2, 1, p)?
    .reshape((b, h, q, p))?;
    padded.narrow(3, 0, keys)
}

fn rel_pos_case() -> Case {
    Case::new("attn_rel_pos_d64", |i| {
        let scale =
            f64::from(u16::try_from(REL_POS_HEAD_DIM).expect("rel_pos head dim")).powf(-0.5);
        let q_content = (i.x(&[1, REL_POS_HEADS, REL_POS_LEN, REL_POS_HEAD_DIM], Q_SEED)? * scale)?;
        let q_position = (i.x(
            &[1, REL_POS_HEADS, REL_POS_LEN, REL_POS_HEAD_DIM],
            SINK_SEED,
        )? * scale)?;
        let k = i.x(&[1, REL_POS_HEADS, REL_POS_LEN, REL_POS_HEAD_DIM], K_SEED)?;
        let v = i.x(&[1, REL_POS_HEADS, REL_POS_LEN, REL_POS_HEAD_DIM], V_SEED)?;
        let positions = i.x(
            &[1, REL_POS_HEADS, 2 * REL_POS_LEN - 1, REL_POS_HEAD_DIM],
            Q_SEED + 10,
        )?;
        if !i.is_reference() && q_content.device().is_vulkan() {
            let wide = |t: &Tensor| t.to_dtype(DType::F32);
            if let Some(out) =
                inference_tensor::vulkan::rel_pos_attn(&inference_tensor::vulkan::RelPosAttn {
                    q_content: &wide(&q_content)?,
                    q_position: &wide(&q_position)?,
                    k: &wide(&k)?,
                    v: &wide(&v)?,
                    positions: &wide(&positions)?,
                    pos_base: 0,
                })?
            {
                return out.to_dtype(q_content.dtype());
            }
        }
        let content = q_content.matmul(&k.t()?)?;
        let position = q_position.matmul(&positions.t()?)?;
        let scores = (content + rel_shift_composite(&position, REL_POS_LEN)?)?;
        let probs = inference_tensor::nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?
            .to_dtype(q_content.dtype())?;
        probs.matmul(&v)
    })
    .with_tolerance(ATTENTION_TOLERANCE)
}
