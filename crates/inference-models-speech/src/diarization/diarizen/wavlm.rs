//! Pruned WavLM + Conformer segmentation model for DiariZen:
//! - Conv feature extractor producing 50 fps features from 16 kHz mono audio.
//! - Transformer encoder layers supporting uneven structured-pruning shapes
//!   (`q_dim`, `ffn_dim`, `num_heads` read per layer) with gated relative position bias.
//! - Learned weighted sum over all hidden states -> projection -> Conformer blocks
//!   -> linear powerset head (`1 + N + C(N,2)` classes).

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{
    D, DType, Device, Module, Result, Tensor,
    nn::{LayerNorm, ops},
};

use crate::diarization::diarizen::config::{WavLmConformerConfig, WavLmLayerShape};

struct WavLmLayer {
    norm1: LayerNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    gru_rel_pos_linear: Arc<dyn QuantMethod>,
    rel_pos_bias: Tensor,
    norm2: LayerNorm,
    fc1: Arc<dyn QuantMethod>,
    fc2: Arc<dyn QuantMethod>,
    num_heads: usize,
    head_dim: usize,
}

impl WavLmLayer {
    fn load(feat_dim: usize, shape: &WavLmLayerShape, vb: ShardedVarBuilder) -> Result<Self> {
        let head_dim = shape.q_dim / shape.num_heads.max(1);
        Ok(Self {
            norm1: LayerNorm::new(
                vb.pp("norm1").get(feat_dim, "weight")?,
                vb.pp("norm1").get(feat_dim, "bias")?,
                1e-5,
            ),
            q_proj: linear_no_bias(feat_dim, shape.q_dim, &None, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(feat_dim, shape.q_dim, &None, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(feat_dim, shape.q_dim, &None, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(shape.q_dim, feat_dim, &None, vb.pp("o_proj"))?,
            gru_rel_pos_linear: linear_no_bias(head_dim, 8, &None, vb.pp("gru_rel_pos_linear"))?,
            rel_pos_bias: vb.get((shape.num_heads,), "rel_pos_bias")?,
            norm2: LayerNorm::new(
                vb.pp("norm2").get(feat_dim, "weight")?,
                vb.pp("norm2").get(feat_dim, "bias")?,
                1e-5,
            ),
            fc1: linear_no_bias(feat_dim, shape.ffn_dim, &None, vb.pp("fc1"))?,
            fc2: linear_no_bias(shape.ffn_dim, feat_dim, &None, vb.pp("fc2"))?,
            num_heads: shape.num_heads,
            head_dim,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig = xs.dtype();
        let (bs, seq_len, _) = xs.dims3()?;
        let h = self.norm1.forward(xs)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;

        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k.to_dtype(DType::F32)?.transpose(2, 3)?)?
            * scale)?;

        // Gated relative position bias scalar gate per head/query.
        let gate = ops::sigmoid(
            &self
                .gru_rel_pos_linear
                .forward(&q)?
                .mean_keepdim(D::Minus1)?,
        )?;
        let base_bias =
            self.rel_pos_bias
                .to_dtype(DType::F32)?
                .reshape((1, self.num_heads, 1, 1))?;
        let gated_bias = gate.to_dtype(DType::F32)?.broadcast_mul(&base_bias)?;
        scores = scores.broadcast_add(&gated_bias)?;

        let probs = ops::softmax(&scores, D::Minus1)?;
        let attn = probs
            .matmul(&v.to_dtype(DType::F32)?)?
            .to_dtype(orig)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, seq_len, self.num_heads * self.head_dim))?;
        let xs = (xs + self.o_proj.forward(&attn)?)?;

        let h = self.norm2.forward(&xs)?;
        let ffn = self.fc2.forward(&self.fc1.forward(&h)?.gelu()?)?;
        xs + ffn
    }
}

struct ConformerBlock {
    norm_ff1: LayerNorm,
    ff1_up: Arc<dyn QuantMethod>,
    ff1_down: Arc<dyn QuantMethod>,
    norm_attn: LayerNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    norm_out: LayerNorm,
    num_heads: usize,
    head_dim: usize,
}

impl ConformerBlock {
    fn load(dim: usize, ffn_dim: usize, num_heads: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let head_dim = dim / num_heads.max(1);
        Ok(Self {
            norm_ff1: LayerNorm::new(
                vb.pp("norm_ff1").get(dim, "weight")?,
                vb.pp("norm_ff1").get(dim, "bias")?,
                1e-5,
            ),
            ff1_up: linear_no_bias(dim, ffn_dim, &None, vb.pp("ff1_up"))?,
            ff1_down: linear_no_bias(ffn_dim, dim, &None, vb.pp("ff1_down"))?,
            norm_attn: LayerNorm::new(
                vb.pp("norm_attn").get(dim, "weight")?,
                vb.pp("norm_attn").get(dim, "bias")?,
                1e-5,
            ),
            q_proj: linear_no_bias(dim, dim, &None, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(dim, dim, &None, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(dim, dim, &None, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(dim, dim, &None, vb.pp("o_proj"))?,
            norm_out: LayerNorm::new(
                vb.pp("norm_out").get(dim, "weight")?,
                vb.pp("norm_out").get(dim, "bias")?,
                1e-5,
            ),
            num_heads,
            head_dim,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig = xs.dtype();
        let (bs, seq_len, _) = xs.dims3()?;
        // Half-step FFN.
        let f1 = self.norm_ff1.forward(xs)?;
        let f1 = self.ff1_down.forward(&self.ff1_up.forward(&f1)?.silu()?)?;
        let xs = (xs + (f1 * 0.5)?)?;

        // Multi-head self-attention (use_posi = false).
        let h = self.norm_attn.forward(&xs)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k.to_dtype(DType::F32)?.transpose(2, 3)?)?
            * scale)?;
        let probs = ops::softmax(&scores, D::Minus1)?;
        let attn = probs
            .matmul(&v.to_dtype(DType::F32)?)?
            .to_dtype(orig)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, seq_len, self.num_heads * self.head_dim))?;
        let xs = (xs + self.o_proj.forward(&attn)?)?;
        self.norm_out.forward(&xs)
    }
}

/// Pruned WavLM + Conformer powerset segmentation network.
pub struct WavLmConformerModel {
    cfg: WavLmConformerConfig,
    feat_weight: Tensor,
    feat_bias: Tensor,
    wavlm_layers: Vec<WavLmLayer>,
    layer_weights: Tensor,
    proj: Arc<dyn QuantMethod>,
    conformers: Vec<ConformerBlock>,
    classifier: Arc<dyn QuantMethod>,
    device: Device,
}

impl WavLmConformerModel {
    pub fn load(
        cfg: &WavLmConformerConfig,
        vb: ShardedVarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let feat_weight = vb.get((cfg.feat_dim, 1, 320), "feat_extract.weight")?;
        let feat_bias = vb.get(cfg.feat_dim, "feat_extract.bias")?;
        let mut wavlm_layers = Vec::with_capacity(cfg.layer_shapes.len());
        for (i, shape) in cfg.layer_shapes.iter().enumerate() {
            wavlm_layers.push(WavLmLayer::load(
                cfg.feat_dim,
                shape,
                vb.pp("wavlm_layers").pp(i),
            )?);
        }
        let n_states = cfg.layer_shapes.len() + 1;
        let layer_weights = vb.get((n_states,), "layer_weights")?;
        let proj = linear_no_bias(cfg.feat_dim, cfg.conformer_dim, &None, vb.pp("proj"))?;
        let mut conformers = Vec::with_capacity(cfg.conformer_layers);
        for i in 0..cfg.conformer_layers {
            conformers.push(ConformerBlock::load(
                cfg.conformer_dim,
                cfg.conformer_ffn,
                cfg.conformer_heads,
                vb.pp("conformers").pp(i),
            )?);
        }
        let classifier = linear_no_bias(
            cfg.conformer_dim,
            cfg.powerset_classes(),
            &None,
            vb.pp("classifier"),
        )?;
        Ok(Self {
            cfg: cfg.clone(),
            feat_weight,
            feat_bias,
            wavlm_layers,
            layer_weights,
            proj,
            conformers,
            classifier,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &WavLmConformerConfig {
        &self.cfg
    }

    /// Runs segmentation on mono 16 kHz PCM samples, returning powerset softmax
    /// probabilities `[frames][powerset_classes]`.
    pub fn forward_pcm(&self, pcm: &[f32]) -> Result<Vec<Vec<f32>>> {
        let len = pcm.len().max(320);
        let mut buf = pcm.to_vec();
        buf.resize(len, 0.0);
        let x = Tensor::from_vec(buf, (1, 1, len), &self.device)?;
        // 20 ms stride at 16 kHz = 320 samples (50 fps).
        let mut h = x
            .conv1d(&self.feat_weight, 0, 320, 1, 1)?
            .broadcast_add(&self.feat_bias.reshape((1, self.cfg.feat_dim, 1))?)?
            .transpose(1, 2)?
            .contiguous()?;

        let w = ops::softmax(&self.layer_weights.to_dtype(DType::F32)?, 0)?.to_vec1::<f32>()?;
        let mut acc = (h.to_dtype(DType::F32)? * f64::from(w[0]))?;
        for (i, layer) in self.wavlm_layers.iter().enumerate() {
            h = layer.forward(&h)?;
            acc = (acc + (h.to_dtype(DType::F32)? * f64::from(w[i + 1]))?)?;
        }
        let mut z = self.proj.forward(&acc.to_dtype(h.dtype())?)?;
        for blk in &self.conformers {
            z = blk.forward(&z)?;
        }
        let logits = self
            .classifier
            .forward(&z)?
            .squeeze(0)?
            .to_dtype(DType::F32)?;
        ops::softmax(&logits, D::Minus1)?.to_vec2::<f32>()
    }
}
