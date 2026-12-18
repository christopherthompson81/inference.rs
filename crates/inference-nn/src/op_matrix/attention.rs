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
    shapes
        .into_iter()
        .map(|(name, s)| Case::new(name, move |i| run(&s, i)).with_tolerance(ATTENTION_TOLERANCE))
        .collect()
}
