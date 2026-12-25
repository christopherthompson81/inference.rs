//! The tower dots.ocr and dots3-note see with: RMS norms, gated feed-forwards and 2D rotary, then Qwen2-VL's merger. The
//! deeper blocks of dots3-note's route each patch to a few experts.

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::{
    D, DType, Device, Result, Tensor,
    nn::{Conv2d, Conv2dConfig, Linear, Module},
};

use super::qwen_vl::{
    NormKind, PatchMerger, TowerShape, VisionRotaryEmbedding, apply_rotary_pos_emb_vision,
};
use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    layers::{self, RmsNorm},
    moe::{GroupedRouter, GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring},
    ops, serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

const POST_NORM: &str = "post_trunk_norm";
const GATE_WEIGHT: &str = "gate_weight";
const ROUTER_BIAS: &str = "router_bias";

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(bool, default_post_norm, true);
serde_default_fn!(usize, default_experts_per_patch, 2);
serde_default_fn!(f64, default_router_scale, 1.0);

/// What a checkpoint calls the tower's parts.
#[derive(Clone, Copy, Debug)]
pub struct DotsTowerNames {
    pub patch_embed: &'static str,
    pub norms: [&'static str; 2],
    pub merger: &'static str,
    /// The norms of each head's queries and keys, in a tower that has them.
    pub qk_norms: Option<[&'static str; 2]>,
}

impl DotsTowerNames {
    pub const OCR: Self = Self {
        patch_embed: "patch_embed.patchifier",
        norms: ["norm1", "norm2"],
        merger: "merger",
        qk_norms: None,
    };
    pub const NOTE: Self = Self {
        patch_embed: "patch_embed",
        norms: ["norm_1", "norm_2"],
        merger: "adapter",
        qk_norms: Some(["q_norm", "k_norm"]),
    };
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct DotsVisionConfig {
    /// The tower's width; `hidden_size` is the merger's output.
    pub embed_dim: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_post_norm")]
    pub post_norm: bool,
    /// Each block's experts, negative for a dense one; every block is dense where the list ends.
    #[serde(default)]
    pub pyramid_num_routed: Vec<i64>,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    /// How many experts a patch goes to.
    #[serde(default = "default_experts_per_patch")]
    pub capacity_factor: usize,
    #[serde(default = "default_router_scale")]
    pub router_scale: f64,
}

impl DotsVisionConfig {
    fn experts(&self, block: usize) -> Option<usize> {
        let experts = *self.pyramid_num_routed.get(block)?;
        usize::try_from(experts).ok().filter(|&count| count > 0)
    }

    pub fn weight_elems(&self) -> usize {
        let width = self.embed_dim;
        let merged = width * self.spatial_merge_size.pow(2);
        let mlp = |block| match self.experts(block) {
            Some(experts) => experts * width * (3 * self.moe_intermediate_size + 1),
            None => 3 * width * self.intermediate_size,
        };
        let mlps = (0..self.num_hidden_layers).map(mlp).sum::<usize>();
        let layer = 4 * width * width + 2 * width;
        let patches = self.num_channels * self.patch_size.pow(2) * width;
        self.num_hidden_layers * layer + mlps + patches + merged * (merged + self.hidden_size)
    }
}

struct Attention {
    qkv: Linear,
    proj: Linear,
    qk_norms: Option<[RmsNorm; 2]>,
    num_heads: usize,
    params: SdpaParams,
}

impl Attention {
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn new(names: DotsTowerNames, cfg: &DotsVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let width = cfg.embed_dim;
        let head_dim = width / cfg.num_attention_heads;
        Ok(Self {
            qkv: layers::linear_no_bias(width, 3 * width, vb.pp("qkv"))?,
            proj: layers::linear_no_bias(width, width, vb.pp("proj"))?,
            qk_norms: match names.qk_norms {
                Some([q, k]) => Some([
                    RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp(q))?,
                    RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp(k))?,
                ]),
                None => None,
            },
            num_heads: cfg.num_attention_heads,
            params: SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(&self, xs: &Tensor, angles: &Tensor) -> Result<Tensor> {
        let (patches, width) = xs.dims2()?;
        let qkv = self
            .qkv
            .forward(xs)?
            .reshape((patches, 3, self.num_heads, ()))?;
        let part = |i| qkv.narrow(1, i, 1)?.squeeze(1)?.contiguous();
        let heads = |xs: Tensor| xs.unsqueeze(0)?.transpose(1, 2)?.contiguous();
        let turned = |i: usize| {
            let mut xs = part(i)?;
            if let Some(norms) = &self.qk_norms {
                xs = norms[i].forward(&xs)?;
            }
            apply_rotary_pos_emb_vision(&xs.to_dtype(DType::F32)?, angles)?.to_dtype(xs.dtype())
        };
        let (q, k, v) = (heads(turned(0)?)?, heads(turned(1)?)?, heads(part(2)?)?);
        let out = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::None,
            Some(&FlashParams::empty(false)),
            &self.params,
        )?;
        let out = out.transpose(1, 2)?.reshape((patches, width))?;
        self.proj.forward(&out)
    }
}

struct GatedMlp {
    gate: Linear,
    down: Linear,
    up: Linear,
}

impl GatedMlp {
    fn new(width: usize, inner: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            gate: layers::linear_no_bias(width, inner, vb.pp("fc1"))?,
            down: layers::linear_no_bias(inner, width, vb.pp("fc2"))?,
            up: layers::linear_no_bias(width, inner, vb.pp("fc3"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (gate, up) = (self.gate.forward(xs)?, self.up.forward(xs)?);
        let inner = ops::mul_and_act(&gate, &up, layers::Activation::Silu)?;
        self.down.forward(&inner)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("fc1").add(&self.gate);
        uvb.pp("fc2").add(&self.down);
        uvb.pp("fc3").add(&self.up);
    }
}

/// Experts each patch takes the best few of, by a sigmoid score and a bias that weighs in the choice alone.
struct RoutedMlp {
    gate: Tensor,
    router: GroupedRouter,
    experts: Vec<GatedMlp>,
}

impl RoutedMlp {
    fn new(cfg: &DotsVisionConfig, count: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let width = cfg.embed_dim;
        let scores = GroupedRouterConfig {
            scoring: RouterScoring::Sigmoid,
            method: RouterMethod::NoAuxTc,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor: cfg.router_scale,
            renorm: RouterRenorm::TopkProb {
                norm_topk_prob: true,
            },
        };
        let experts = vb.pp("experts");
        Ok(Self {
            gate: vb.get((count, width), GATE_WEIGHT)?,
            router: GroupedRouter::load(
                scores,
                cfg.capacity_factor.min(count),
                &vb,
                ROUTER_BIAS,
                count,
            )?,
            experts: (0..count)
                .map(|i| GatedMlp::new(width, cfg.moe_intermediate_size, experts.pp(i)))
                .collect::<Result<_>>()?,
        })
    }

    #[allow(clippy::cast_possible_truncation)]
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (patches, width) = xs.dims2()?;
        let gate = self.gate.to_dtype(DType::F32)?.t()?;
        let logits = xs.to_dtype(DType::F32)?.matmul(&gate)?;
        let (chosen, weights) = self.router.route(&logits)?;
        let choices = chosen.dim(1)?;
        let chosen = chosen
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;

        // each choice's row once the experts' rows are joined
        let mut joined = vec![0u32; chosen.len()];
        let mut outputs = Vec::with_capacity(self.experts.len());
        let mut rows = 0;
        for (of, expert) in self.experts.iter().enumerate() {
            let mut taken = Vec::new();
            for (choice, _) in chosen
                .iter()
                .enumerate()
                .filter(|(_, e)| **e as usize == of)
            {
                joined[choice] = rows;
                rows += 1;
                taken.push((choice / choices) as u32);
            }
            if taken.is_empty() {
                continue;
            }
            let taken = Tensor::new(taken, xs.device())?;
            outputs.push(expert.forward(&xs.index_select(&taken, 0)?)?);
        }
        Tensor::cat(&outputs, 0)?
            .index_select(&Tensor::new(joined, xs.device())?, 0)?
            .reshape((patches, choices, width))?
            .broadcast_mul(&weights.to_dtype(xs.dtype())?.unsqueeze(D::Minus1)?)?
            .sum(1)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.add_tensor(GATE_WEIGHT, self.gate.clone());
        if let Some(bias) = self.router.e_score_correction_bias() {
            uvb.add_tensor(ROUTER_BIAS, bias.clone());
        }
        for (i, expert) in self.experts.iter().enumerate() {
            expert.add_residual(&uvb.pp("experts").pp(i));
        }
    }
}

enum BlockMlp {
    Dense(GatedMlp),
    Routed(RoutedMlp),
}

struct Block {
    names: DotsTowerNames,
    norm1: RmsNorm,
    attn: Attention,
    norm2: RmsNorm,
    mlp: BlockMlp,
}

impl Block {
    fn new(
        names: DotsTowerNames,
        cfg: &DotsVisionConfig,
        block: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let width = cfg.embed_dim;
        let norm = |i: usize| RmsNorm::new(width, cfg.rms_norm_eps, vb.pp(names.norms[i]));
        Ok(Self {
            names,
            norm1: norm(0)?,
            attn: Attention::new(names, cfg, vb.pp("attn"))?,
            norm2: norm(1)?,
            mlp: match cfg.experts(block) {
                Some(count) => BlockMlp::Routed(RoutedMlp::new(cfg, count, vb.pp("mlp"))?),
                None => BlockMlp::Dense(GatedMlp::new(width, cfg.intermediate_size, vb.pp("mlp"))?),
            },
        })
    }

    fn forward(&self, xs: &Tensor, angles: &Tensor) -> Result<Tensor> {
        let xs = (xs + self.attn.forward(&self.norm1.forward(xs)?, angles)?)?;
        let normed = self.norm2.forward(&xs)?;
        xs + match &self.mlp {
            BlockMlp::Dense(mlp) => mlp.forward(&normed)?,
            BlockMlp::Routed(mlp) => mlp.forward(&normed)?,
        }
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp(self.names.norms[0]).add(&self.norm1);
        let attn = uvb.pp("attn");
        attn.pp("qkv").add(&self.attn.qkv);
        attn.pp("proj").add(&self.attn.proj);
        let qk_norms = self.names.qk_norms.iter().flatten();
        for (name, norm) in qk_norms.zip(self.attn.qk_norms.iter().flatten()) {
            attn.pp(name).add(norm);
        }
        uvb.pp(self.names.norms[1]).add(&self.norm2);
        match &self.mlp {
            BlockMlp::Dense(mlp) => mlp.add_residual(&uvb.pp("mlp")),
            BlockMlp::Routed(mlp) => mlp.add_residual(&uvb.pp("mlp")),
        }
    }
}

pub struct DotsTower {
    names: DotsTowerNames,
    patch_embed: Conv2d,
    patch_norm: RmsNorm,
    blocks: Vec<Block>,
    post_norm: Option<RmsNorm>,
    merger: PatchMerger,
    rotary: VisionRotaryEmbedding,
    /// channels, height and width of a patch
    patch: (usize, usize, usize),
    device: Device,
    dtype: DType,
}

impl DotsTower {
    pub fn new(
        names: DotsTowerNames,
        cfg: &DotsVisionConfig,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let (width, patch) = (cfg.embed_dim, cfg.patch_size);
        let shape = TowerShape {
            in_channels: cfg.num_channels,
            hidden_size: width,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_attention_heads,
            head_dim: width / cfg.num_attention_heads,
            patch_size: patch,
            temporal_patch_size: 1,
            spatial_merge_size: cfg.spatial_merge_size,
        };
        let stride = Conv2dConfig {
            stride: patch,
            ..Default::default()
        };
        let patchifier = vb.pp(names.patch_embed);
        Ok(Self {
            names,
            patch_embed: layers::conv2d(
                cfg.num_channels,
                width,
                patch,
                stride,
                patchifier.pp("proj"),
            )?,
            patch_norm: RmsNorm::new(width, cfg.rms_norm_eps, patchifier.pp("norm"))?,
            blocks: (0..cfg.num_hidden_layers)
                .map(|i| Block::new(names, cfg, i, vb.pp("blocks").pp(i)))
                .collect::<Result<_>>()?,
            post_norm: cfg
                .post_norm
                .then(|| RmsNorm::new(width, cfg.rms_norm_eps, vb.pp(POST_NORM)))
                .transpose()?,
            merger: PatchMerger::new(
                NormKind::Layer,
                cfg.hidden_size,
                width,
                cfg.spatial_merge_size,
                vb.pp(names.merger),
            )?,
            rotary: VisionRotaryEmbedding::new(shape, vb.device())?,
            patch: (cfg.num_channels, patch, patch),
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// An image's `(patches, values)`, the patches of each merged token kept together, as `(tokens, text width)`.
    pub fn forward(&self, patches: &Tensor, (rows, columns): (usize, usize)) -> Result<Tensor> {
        let (channels, height, width) = self.patch;
        let patches = patches
            .to_device(&self.device)?
            .to_dtype(self.dtype)?
            .reshape(((), channels, height, width))?;
        let xs = Convolution
            .forward_2d(&self.patch_embed, &patches)?
            .flatten_from(1)?;
        let mut xs = self.patch_norm.forward(&xs)?;
        let side = |side| u32::try_from(side).map_err(inference_tensor::Error::wrap);
        let grid = Tensor::new(&[[1, side(rows)?, side(columns)?]], &Device::Cpu)?;
        let angles = self.rotary.angles(&grid, &self.device)?;
        let angles = Tensor::cat(&[&angles; 2], D::Minus1)?;
        for block in &self.blocks {
            xs = block.forward(&xs, &angles)?;
        }
        if let Some(norm) = &self.post_norm {
            xs = norm.forward(&xs)?;
        }
        self.merger.forward(&xs)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let patch_embed = uvb.pp(self.names.patch_embed);
        patch_embed.pp("proj").add(&self.patch_embed);
        patch_embed.pp("norm").add(&self.patch_norm);
        for (i, block) in self.blocks.iter().enumerate() {
            block.add_residual(&uvb.pp("blocks").pp(i));
        }
        if let Some(norm) = &self.post_norm {
            uvb.pp(POST_NORM).add(norm);
        }
        uvb.pp(self.names.merger)
            .extend(self.merger.residual_tensors());
        uvb.to_safetensors()
    }
}
