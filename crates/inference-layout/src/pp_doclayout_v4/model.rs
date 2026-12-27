use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, VarBuilder};
use inference_tensor::vulkan::exact_f32_products;
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use super::config::{PPDocLayoutV4Config, QUAD_COORDS};
use crate::layers::{ConvNorm, ConvNormSpec, Linear, MlpHead, linear};
use crate::pp_doclayout_v3::backbone::HGNetV2Backbone;
use crate::pp_doclayout_v3::decoder::{DecodeCtx, DecoderLayer, LevelGeom, inverse_sigmoid};
use crate::pp_doclayout_v3::encoder::HybridEncoder;
use crate::pp_doclayout_v3::model::topk_rows;

const SEQ_CONV: (&str, &str) = ("0", "1");
const ANCHOR_EPS: f32 = 1e-2;
const ANCHOR_GRID: f32 = 0.05;
// the successor head's diagonal: a soft -inf that stays finite
const SELF_SUCCESSOR_FILL: f64 = -1e4;
// the deformation head: one attention channel, four quadrant logits, roll and shear residuals, then kx and ky bins
const QUADRANTS: usize = 4;
const QUADRANT_DEGREES: f32 = 90.;
const RESIDUAL_DEGREES: f32 = 45.;
const HALF_TURN_DEGREES: f32 = 180.;
// the deformation head's convs as the checkpoint numbers them (ReLUs between)
const DEFORM_CONVS: [(usize, usize, usize); 4] = [(0, 1, 3), (2, 2, 3), (4, 4, 3), (6, 1, 1)];

pub struct RawOutputs {
    /// `(b, q, num_labels)` class logits.
    pub logits: Tensor,
    /// `(b, q, 10)` quads in sigmoid space: centre, then each corner's offset shifted by 0.5.
    pub pred_quads: Tensor,
    /// `(b, q, q)`: `[i, j] > 0` reads query `i` before `j` (after the S2R fusion).
    pub relative_order: Tensor,
    /// `(b, q, q)`: `[i, j] > 0` puts query `j` directly after `i`.
    pub successor_order: Tensor,
    /// `(b, 5)` page geometry when the checkpoint has the head: roll and shear in degrees, quadrant confidence, kx, ky.
    pub page_geometry: Option<Tensor>,
}

pub struct Intermediates {
    pub backbone: Vec<Tensor>,
    pub pan: Vec<Tensor>,
    pub enc_score: Tensor,
    pub init_ref: Tensor,
    pub hidden: Vec<Tensor>,
    pub quads: Vec<Tensor>,
    /// `(b * q)` flat `(b * S)` encoder positions the queries were selected from, best first.
    pub query_sources: Tensor,
}

/// Scaled q.k over the queries (`global_pointer_head_size`-wide projections).
struct GlobalPointer {
    q: Linear,
    k: Linear,
    scale: f64,
}

impl GlobalPointer {
    fn new(d: usize, head: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q: linear(d, head, vb.pp("q_proj"))?,
            k: linear(d, head, vb.pp("k_proj"))?,
            scale: (head as f64).powf(-0.5),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let q = self.q.forward(xs)?.contiguous()?;
        let k = self.k.forward(xs)?.contiguous()?;
        q.matmul(&k.t()?)? * self.scale
    }
}

/// Page geometry from one encoder level: dilated convs over the feature and two coordinate channels, pooled by a
/// spatial softmax.
struct DeformHead {
    convs: Vec<Conv2d>,
    bins: Tensor,
    num_bins: usize,
}

impl DeformHead {
    fn new(cfg: &PPDocLayoutV4Config, vb: VarBuilder) -> Result<Self> {
        let width = cfg.extra.deform_conv_width;
        let num_bins = cfg.extra.deform_kbins;
        let out = 1 + QUADRANTS + 2 + 2 * num_bins;
        let vbb = vb.pp("body");
        let convs = DEFORM_CONVS
            .iter()
            .enumerate()
            .map(|(i, &(index, dilation, kernel))| {
                let in_c = if i == 0 {
                    cfg.base.encoder_hidden_dim + 2
                } else {
                    width
                };
                let out_c = if i + 1 == DEFORM_CONVS.len() {
                    out
                } else {
                    width
                };
                let config = Conv2dConfig {
                    padding: dilation * (kernel / 2),
                    dilation,
                    ..Default::default()
                };
                inference_tensor::nn::conv2d(in_c, out_c, kernel, config, vbb.pp(index))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            convs,
            bins: vb
                .get(num_bins, "bin_centers")?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?,
            num_bins,
        })
    }

    /// `(b, 5)` on the host: roll in degrees in [-180, 180), quadrant confidence, shear in degrees, kx, ky.
    fn forward(&self, feat: &Tensor) -> Result<Tensor> {
        let (b, _, h, w) = feat.dims4()?;
        let dev = feat.device();
        let ramp = |n: usize| -> Result<Tensor> {
            let step = if n > 1 { 2. / (n - 1) as f64 } else { 0. };
            Tensor::arange(0u32, n as u32, dev)?
                .to_dtype(DType::F32)?
                .affine(step, -1.)
        };
        let gx = ramp(w)?.reshape((1, 1, 1, w))?.broadcast_as((b, 1, h, w))?;
        let gy = ramp(h)?.reshape((1, 1, h, 1))?.broadcast_as((b, 1, h, w))?;
        let mut xs = Tensor::cat(&[feat, &gx, &gy], 1)?;
        for (i, conv) in self.convs.iter().enumerate() {
            xs = conv.forward(&xs)?;
            if i + 1 < self.convs.len() {
                xs = xs.relu()?;
            }
        }
        let xs = xs.flatten_from(2)?;
        let attention =
            inference_tensor::nn::ops::softmax_last_dim(&xs.narrow(1, 0, 1)?.contiguous()?)?;
        let channels = xs.dim(1)? - 1;
        let pooled = xs
            .narrow(1, 1, channels)?
            .broadcast_mul(&attention)?
            .sum(D::Minus1)?
            .to_device(&Device::Cpu)?
            .to_vec2::<f32>()?;
        let bins = self.bins.to_vec1::<f32>()?;
        let expectation = |logits: &[f32]| -> f32 {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
            let total: f32 = e.iter().sum();
            e.iter().zip(&bins).map(|(e, c)| e / total * c).sum()
        };
        let mut rows = Vec::with_capacity(b * 5);
        for row in pooled {
            let quadrant_logits = &row[..QUADRANTS];
            let max = quadrant_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = quadrant_logits.iter().map(|l| (l - max).exp()).collect();
            let total: f32 = e.iter().sum();
            let (quadrant, confidence) =
                e.iter()
                    .enumerate()
                    .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
                        if v / total > best.1 {
                            (i, v / total)
                        } else {
                            best
                        }
                    });
            let residuals = &row[QUADRANTS..QUADRANTS + 2];
            let roll = QUADRANT_DEGREES * quadrant as f32 + RESIDUAL_DEGREES * residuals[0];
            let roll =
                (roll + HALF_TURN_DEGREES).rem_euclid(2. * HALF_TURN_DEGREES) - HALF_TURN_DEGREES;
            let shear = RESIDUAL_DEGREES * residuals[1];
            let kx = &row[QUADRANTS + 2..QUADRANTS + 2 + self.num_bins];
            let ky = &row[QUADRANTS + 2 + self.num_bins..];
            rows.extend([roll, confidence, shear, expectation(kx), expectation(ky)]);
        }
        Tensor::from_vec(rows, (b, 5), &Device::Cpu)
    }
}

/// PP-DocLayoutV4: PP-DocLayoutV3's backbone, encoder and decoder layers, decoding quads, with a successor and a
/// relative reading-order head and an optional page-geometry head.
pub struct PPDocLayoutV4 {
    cfg: PPDocLayoutV4Config,
    backbone: HGNetV2Backbone,
    encoder_input_proj: Vec<ConvNorm>,
    encoder: HybridEncoder,
    decoder_input_proj: Vec<ConvNorm>,
    enc_output: (Linear, LayerNorm),
    enc_score_head: Linear,
    enc_bbox_head: MlpHead,
    layers: Vec<DecoderLayer>,
    query_pos_head: MlpHead,
    bbox_embed: Vec<MlpHead>,
    class_embed: Linear,
    relative_proj: Linear,
    relative_pointer: GlobalPointer,
    successor_proj: Linear,
    successor_pointer: GlobalPointer,
    closure_weight: f64,
    deform: Option<DeformHead>,
    geom: LevelGeom,
    input_hw: (usize, usize),
    /// `(1, S, 1)` 1.0 where the anchor lies strictly inside the image.
    anchor_valid: Tensor,
    /// `(1, S, 10)` quad anchors in inverse-sigmoid space (`f32::MAX` where invalid).
    anchors: Tensor,
    eye: Tensor,
}

// Each cell's quad anchor: its centre and the corners of a square of side ANCHOR_GRID * 2^level around 0.5 (TL, TR, BR,
// BL), all in inverse-sigmoid space; validity by every coordinate, which only the centres can fail
fn quad_anchors(geom: &LevelGeom, dev: &Device) -> Result<(Tensor, Tensor)> {
    let mut anchors = Vec::with_capacity(geom.total * QUAD_COORDS);
    let mut valid = Vec::with_capacity(geom.total);
    for (lvl, &(h, w)) in geom.shapes.iter().enumerate() {
        let half = ANCHOR_GRID * 2f32.powi(lvl as i32) / 2.;
        let (lo, hi) = (0.5 - half, 0.5 + half);
        let corners = [lo, lo, hi, lo, hi, hi, lo, hi];
        for y in 0..h {
            for x in 0..w {
                let mut quad = vec![(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32];
                quad.extend(corners);
                let ok = quad.iter().all(|&c| c > ANCHOR_EPS && c < 1. - ANCHOR_EPS);
                valid.push(if ok { 1f32 } else { 0. });
                anchors.extend(quad.iter().map(
                    |&c| {
                        if ok { (c / (1. - c)).ln() } else { f32::MAX }
                    },
                ));
            }
        }
    }
    Ok((
        Tensor::from_vec(anchors, (1, geom.total, QUAD_COORDS), dev)?,
        Tensor::from_vec(valid, (1, geom.total, 1), dev)?,
    ))
}

/// `(.., 10)` quads to `(.., 4)` rects: the predicted centre and the extent of the corner offsets, where deformable
/// attention samples.
fn quad_to_rect(quad: &Tensor) -> Result<Tensor> {
    let rank = quad.rank();
    let dims = quad.dims().to_vec();
    let center = quad.narrow(rank - 1, 0, 2)?;
    let mut lead = dims[..rank - 1].to_vec();
    lead.extend([4, 2]);
    let offsets = quad.narrow(rank - 1, 2, 8)?.reshape(lead)?;
    let extent = (offsets.max(rank - 1)? - offsets.min(rank - 1)?)?;
    Tensor::cat(&[&center, &extent], rank - 1)
}

impl PPDocLayoutV4 {
    /// Shape-specialized to `input_hw`, as V3: the anchors and position tensors are built once here.
    pub fn new(cfg: PPDocLayoutV4Config, input_hw: (usize, usize), vb: VarBuilder) -> Result<Self> {
        if vb.dtype() != DType::F32 {
            inference_tensor::bail!("PP-DocLayoutV4 runs in f32 only, got {:?}", vb.dtype());
        }
        let base = &cfg.base;
        if base.backbone_config.arch != crate::pp_doclayout_v3::config::HGNETV2_L {
            inference_tensor::bail!("unsupported HGNetV2 arch {}", base.backbone_config.arch);
        }
        if base.decoder_in_channels.len() != base.num_feature_levels
            || base.normalize_before
            || base.anchor_image_size.is_some()
            || base.eval_size.is_some()
        {
            inference_tensor::bail!(
                "only one decoder level per encoder level, normalize_before=false and \
                 anchor_image_size/eval_size=null are supported"
            );
        }
        let dev = vb.device().clone();
        let vbm = vb.pp("model");
        let d = base.d_model;
        let (ih, iw) = input_hw;

        // the encoder reads stages 2-4 (strides 8-32); V4 has no mask branch for the stride-4 stage
        let encoder_input_proj = HGNetV2Backbone::out_channels()[1..]
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                ConvNormSpec::new(c, base.encoder_hidden_dim, 1)
                    .names(SEQ_CONV)
                    .load(vbm.pp("encoder_input_proj").pp(i))
            })
            .collect::<Result<Vec<_>>>()?;
        let shapes: Vec<(usize, usize)> =
            base.feat_strides.iter().map(|s| (ih / s, iw / s)).collect();
        let aifi_hw: Vec<(usize, usize)> =
            base.encode_proj_layers.iter().map(|&l| shapes[l]).collect();
        let encoder = HybridEncoder::new(base, &aifi_hw, vbm.pp("encoder"))?;
        let decoder_input_proj = base
            .decoder_in_channels
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                ConvNormSpec::new(c, d, 1)
                    .names(SEQ_CONV)
                    .eps(base.batch_norm_eps)
                    .load(vbm.pp("decoder_input_proj").pp(i))
            })
            .collect::<Result<Vec<_>>>()?;

        let nl = base.num_labels();
        let last = base.decoder_layers - 1;
        let vbd = vbm.pp("decoder");
        let layers = (0..base.decoder_layers)
            .map(|i| DecoderLayer::new(base, vbd.pp("layers").pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let bbox_embed = (0..base.decoder_layers)
            .map(|i| MlpHead::new(d, d, QUAD_COORDS, 3, vbd.pp("bbox_embed").pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let geom = LevelGeom::new(shapes);
        if geom.total < base.num_queries {
            inference_tensor::bail!(
                "input {input_hw:?} gives {} memory tokens, fewer than {} queries",
                geom.total,
                base.num_queries
            );
        }
        let (anchors, anchor_valid) = quad_anchors(&geom, &dev)?;
        let head = base.global_pointer_head_size;
        let deform = cfg
            .extra
            .deform_pred
            .then(|| DeformHead::new(&cfg, vbm.pp("deform_head")))
            .transpose()?;
        let closure_weight = vbm
            .pp("s2r_fusion")
            .get(1, "a")?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?[0] as f64;
        Ok(Self {
            backbone: HGNetV2Backbone::new(vbm.pp("backbone").pp("model"))?,
            encoder_input_proj,
            encoder,
            decoder_input_proj,
            enc_output: (
                linear(d, d, vbm.pp("enc_output").pp(0))?,
                inference_tensor::nn::layer_norm(
                    d,
                    base.layer_norm_eps,
                    vbm.pp("enc_output").pp(1),
                )?,
            ),
            enc_score_head: linear(d, nl, vbm.pp("enc_score_head"))?,
            enc_bbox_head: MlpHead::new(d, d, QUAD_COORDS, 3, vbm.pp("enc_bbox_head"))?,
            layers,
            query_pos_head: MlpHead::new(QUAD_COORDS, 2 * d, d, 2, vbd.pp("query_pos_head"))?,
            bbox_embed,
            // only the last layer's class and order heads score; the rest trained auxiliary losses
            class_embed: linear(d, nl, vbd.pp("class_embed").pp(last))?,
            relative_proj: linear(d, d, vbm.pp("decoder_order_head").pp(last))?,
            relative_pointer: GlobalPointer::new(d, head, vbm.pp("decoder_global_pointer"))?,
            successor_proj: linear(d, d, vbm.pp("decoder_roor_order_head").pp(last))?,
            successor_pointer: GlobalPointer::new(d, head, vbm.pp("decoder_roor_global_pointer"))?,
            closure_weight,
            deform,
            geom,
            input_hw,
            anchor_valid,
            anchors,
            eye: Tensor::eye(base.num_queries, DType::F32, &dev)?,
            cfg,
        })
    }

    pub fn config(&self) -> &PPDocLayoutV4Config {
        &self.cfg
    }

    pub fn input_hw(&self) -> (usize, usize) {
        self.input_hw
    }

    pub fn forward(&self, pixel_values: &Tensor) -> Result<RawOutputs> {
        exact_f32_products(|| self.forward_inner(pixel_values, None))
    }

    pub fn forward_with_intermediates(
        &self,
        pixel_values: &Tensor,
    ) -> Result<(RawOutputs, Intermediates)> {
        let mut inter = None;
        let out = exact_f32_products(|| self.forward_inner(pixel_values, Some(&mut inter)))?;
        Ok((out, inter.expect("intermediates recorded")))
    }

    // S2R: the relative logits plus the closure weight times the antisymmetrized soft transitive closure of the
    // row-normalized successor graph, `sum_k damping^(k-1) * adjacency^k` over `s2r_steps` powers
    fn fuse_order(&self, relative: &Tensor, successor: &Tensor) -> Result<Tensor> {
        let adjacency = inference_tensor::nn::ops::sigmoid(successor)?
            .broadcast_mul(&self.eye.affine(-1., 1.)?)?;
        let rows = adjacency.sum_keepdim(D::Minus1)?.clamp(1f32, f32::MAX)?;
        let adjacency = adjacency.broadcast_div(&rows)?.contiguous()?;
        let mut closure = adjacency.clone();
        let mut power = adjacency.clone();
        for _ in 1..self.cfg.extra.s2r_steps {
            power = (adjacency.matmul(&power)? * self.cfg.extra.s2r_damping)?;
            closure = (closure + &power)?;
        }
        let antisym = (&closure - closure.t()?)?;
        (antisym * self.closure_weight)? + relative
    }

    // run under `exact_f32_products`: its queries are the top scores, and f16 inputs swap one for a near-equal other
    fn forward_inner(
        &self,
        pixel_values: &Tensor,
        inter: Option<&mut Option<Intermediates>>,
    ) -> Result<RawOutputs> {
        let (b, _, h, w) = pixel_values.dims4()?;
        if (h, w) != self.input_hw {
            inference_tensor::bail!("expected {:?} input, got {:?}", self.input_hw, (h, w));
        }
        let base = &self.cfg.base;
        let (d, q) = (base.d_model, base.num_queries);

        let feats = self.backbone.forward(pixel_values)?;
        let backbone_feats = inter.is_some().then(|| feats[1..].to_vec());
        let proj = feats[1..]
            .iter()
            .zip(&self.encoder_input_proj)
            .map(|(f, p)| p.forward(f))
            .collect::<Result<Vec<_>>>()?;
        let enc = self.encoder.forward(proj, None)?;
        let memory = enc
            .feats
            .iter()
            .zip(&self.decoder_input_proj)
            .map(|(f, p)| p.forward(f)?.flatten_from(2)?.transpose(1, 2))
            .collect::<Result<Vec<_>>>()?;
        let memory = Tensor::cat(&memory, 1)?.contiguous()?;
        let s = self.geom.total;

        let output_memory = self.enc_output.1.forward(
            &self
                .enc_output
                .0
                .forward(&memory.broadcast_mul(&self.anchor_valid)?)?,
        )?;
        let enc_score = self.enc_score_head.forward(&output_memory)?;
        let enc_coords = self
            .enc_bbox_head
            .forward(&output_memory)?
            .broadcast_add(&self.anchors)?;
        let topk = topk_rows(&enc_score.max(D::Minus1)?, q)?;
        let target = output_memory
            .reshape((b * s, d))?
            .index_select(&topk, 0)?
            .reshape((b, q, d))?;
        let init_ref = enc_coords
            .reshape((b * s, QUAD_COORDS))?
            .index_select(&topk, 0)?
            .reshape((b, q, QUAD_COORDS))?;

        let bh_offset = if crate::has_msda_kernel(pixel_values.device()) {
            None
        } else {
            let bh = b * base.decoder_attention_heads;
            Some(
                Tensor::arange(0u32, bh as u32, pixel_values.device())?
                    .affine(s as f64, 0.)?
                    .reshape((bh, 1))?,
            )
        };
        let ctx = DecodeCtx {
            memory: &memory,
            geom: &self.geom,
            bh_offset,
        };
        let mut hs = target;
        let mut quads = inference_tensor::nn::ops::sigmoid(&init_ref)?;
        let (mut hidden, mut steps) = (Vec::new(), Vec::new());
        for (layer, bbox) in self.layers.iter().zip(&self.bbox_embed) {
            let pos = self.query_pos_head.forward(&quads)?;
            hs = layer.forward(&hs, &pos, &quad_to_rect(&quads)?, &ctx)?;
            quads = inference_tensor::nn::ops::sigmoid(
                &(bbox.forward(&hs)? + inverse_sigmoid(&quads)?)?,
            )?;
            if inter.is_some() {
                hidden.push(hs.clone());
                steps.push(quads.clone());
            }
        }

        let logits = self.class_embed.forward(&hs)?;
        let successor = self
            .successor_pointer
            .forward(&self.successor_proj.forward(&hs)?)?
            .broadcast_sub(&(&self.eye * -SELF_SUCCESSOR_FILL)?)?;
        let relative = self
            .relative_pointer
            .forward(&self.relative_proj.forward(&hs)?)?;
        let relative = (&relative - relative.t()?)?;
        let relative_order = self.fuse_order(&relative, &successor)?;
        let page_geometry = self
            .deform
            .as_ref()
            .map(|head| head.forward(&enc.feats[self.cfg.extra.deform_level]))
            .transpose()?;

        if let Some(slot) = inter {
            *slot = Some(Intermediates {
                backbone: backbone_feats.unwrap_or_default(),
                pan: enc.feats.clone(),
                enc_score,
                init_ref,
                hidden,
                quads: steps,
                query_sources: topk,
            });
        }
        Ok(RawOutputs {
            logits,
            pred_quads: quads,
            relative_order,
            successor_order: successor,
            page_geometry,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::RandomWeights;

    const TEST_INPUT: usize = 160;

    fn test_config() -> PPDocLayoutV4Config {
        PPDocLayoutV4Config::from_json(
            &serde_json::json!({
                "model_type": "pp_doclayout_v4",
                "hidden_size": 256, "encoder_hidden_dim": 256, "encoder_in_channels": [512, 1024, 2048],
                "feat_strides": [8, 16, 32], "encoder_layers": 1, "encoder_ffn_dim": 1024,
                "encoder_attention_heads": 8, "encode_proj_layers": [2], "positional_encoding_temperature": 10000,
                "encoder_activation_function": "gelu", "activation_function": "silu", "hidden_expansion": 1.0,
                "decoder_layers": 2, "decoder_ffn_dim": 1024, "decoder_attention_heads": 8, "decoder_n_points": 4,
                "decoder_activation_function": "relu", "decoder_in_channels": [256, 256, 256],
                "num_feature_levels": 3, "num_queries": 300, "layer_norm_eps": 1e-5, "batch_norm_eps": 1e-5,
                "global_pointer_head_size": 64, "num_coords": 10, "deform_pred": true, "deform_kbins": 41,
                "id2label": { "0": "a", "1": "b", "2": "c" }
            })
            .to_string(),
        )
        .expect("test config")
    }

    // near-tied random scores can rank queries differently in a batch, so align them by the position they came from
    fn source_order(inter: &Intermediates, item: usize, q: usize) -> Result<Tensor> {
        let sources = inter
            .query_sources
            .narrow(0, item * q, q)?
            .to_vec1::<u32>()?;
        let mut order: Vec<u32> = (0..q as u32).collect();
        order.sort_by_key(|&i| sources[i as usize]);
        Tensor::new(order, inter.query_sources.device())
    }

    #[test]
    fn batched_forward_matches_single() -> Result<()> {
        for dev in crate::test_util::devices()? {
            let vb = VarBuilder::from_backend(Box::new(RandomWeights), DType::F32, dev.clone());
            let model = PPDocLayoutV4::new(test_config(), (TEST_INPUT, TEST_INPUT), vb)?;
            let px = Tensor::rand(0f32, 1., (2, 3, TEST_INPUT, TEST_INPUT), &dev)?;
            let (both, both_inter) = model.forward_with_intermediates(&px)?;
            let (second, second_inter) = model.forward_with_intermediates(&px.narrow(0, 1, 1)?)?;
            let q = both.logits.dim(1)?;
            let (perm_b, perm_s) = (
                source_order(&both_inter, 1, q)?,
                source_order(&second_inter, 0, q)?,
            );
            let rows = |t: &Tensor, perm: &Tensor| t.index_select(perm, 1);
            let pairs = |t: &Tensor, perm: &Tensor| t.index_select(perm, 1)?.index_select(perm, 2);
            let checks = [
                (
                    "logits",
                    rows(&both.logits.narrow(0, 1, 1)?, &perm_b)?,
                    rows(&second.logits, &perm_s)?,
                ),
                (
                    "quads",
                    rows(&both.pred_quads.narrow(0, 1, 1)?, &perm_b)?,
                    rows(&second.pred_quads, &perm_s)?,
                ),
                (
                    "successor",
                    pairs(&both.successor_order.narrow(0, 1, 1)?, &perm_b)?,
                    pairs(&second.successor_order, &perm_s)?,
                ),
                (
                    "relative",
                    pairs(&both.relative_order.narrow(0, 1, 1)?, &perm_b)?,
                    pairs(&second.relative_order, &perm_s)?,
                ),
            ];
            for (name, b, s) in checks {
                let err = crate::test_util::rel_err(&b, &s)?;
                assert!(
                    err < 1e-4,
                    "{dev:?} {name}: batch item 1 differs, rel err {err}"
                );
            }
            let (gb, gs) = (
                both.page_geometry.expect("a geometry head"),
                second.page_geometry.expect("one"),
            );
            let err = crate::test_util::rel_err(&gb.narrow(0, 1, 1)?, &gs)?;
            assert!(
                err < 1e-4,
                "{dev:?} geometry: batch item 1 differs, rel err {err}"
            );
            // the relative order is antisymmetric, the successor head never picks a query itself
            let rel = second.relative_order.squeeze(0)?;
            let asym = crate::test_util::rel_err(&rel, &rel.t()?.neg()?)?;
            assert!(
                asym < 1e-5,
                "{dev:?} relative order is not antisymmetric: {asym}"
            );
            let diagonal = (second.successor_order.squeeze(0)? * &model.eye)?
                .sum_all()?
                .to_scalar::<f32>()?;
            assert!(diagonal < -1e5, "{dev:?} successor diagonal sum {diagonal}");
        }
        Ok(())
    }

    #[test]
    fn a_quad_samples_on_its_enclosing_rect() -> Result<()> {
        // centre (0.4, 0.6); corners at offsets -0.1..0.2 in x and -0.05..0.15 in y (stored +0.5)
        let quad = Tensor::new(
            &[[0.4f32, 0.6, 0.4, 0.45, 0.7, 0.5, 0.6, 0.65, 0.45, 0.55]],
            &Device::Cpu,
        )?;
        let rect = quad_to_rect(&quad)?.to_vec2::<f32>()?[0].clone();
        let want = [0.4f32, 0.6, 0.3, 0.2];
        for (got, want) in rect.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{rect:?}");
        }
        Ok(())
    }
}
