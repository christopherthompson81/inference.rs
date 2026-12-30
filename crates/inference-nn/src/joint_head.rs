//! clef's joint decision head (`JointSchemaHead` of the checkpoint's `joint_schema_model.py`, llama.cpp's `clef`
//! architecture): over the normed hidden states of one prompt that lists every question, it scores each option of each
//! question at once. The options read the prompt (routing blocks), each question summarizes its options and reads the
//! other questions and the prompt (joint blocks), and an option's score adds a lexical prior to a gated joint score.
// question counts and the head's width stay far below what the casts lose
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::nn::ops::softmax_last_dim;
use inference_tensor::nn::{LayerNorm, Linear};
use inference_tensor::{DType, Module, Result, Tensor};
use serde::Serialize;

use crate::decision::{JointLayout, QuestionKind};
use crate::utils::unvarbuilder::UnVarBuilder;

// F.normalize's floor on a norm
const L2_EPS: f64 = 1e-12;
const N_QUESTION_TYPES: usize = 3;
// the learned scalars, stored as their inference values: exp of the prior and joint logit scales, sigmoid of the gate
const PRIOR_SCALE: usize = 0;
const JOINT_SCALE: usize = 1;
const RESIDUAL_GATE: usize = 2;
// the exponent the checkpoint's modeling code clamps both logit scales to
const MAX_LOGIT_SCALE: f32 = 100.0;
// a tensor only `joint_head.safetensors` names
const PUBLISHED_TENSOR: &str = "residual_scorer.0.weight";

/// The joint head's sizes, from the GGUF's `decision.*` keys and tensor shapes or from `joint_head_config.json`.
#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
pub struct JointHeadConfig {
    pub width: usize,
    pub feedforward: usize,
    pub heads: usize,
    pub routing_layers: usize,
    pub layers: usize,
    pub norm_eps: f64,
}

/// Where a module's tensors are: under llama.cpp's names, or under those of the checkpoint's `joint_head.safetensors`.
/// A layer goes by llama.cpp's name whatever file it came from, so a UQFF has one set of names to load.
struct Source {
    gguf: ShardedVarBuilder,
    published: Option<ShardedVarBuilder>,
}

impl Source {
    fn pp(&self, gguf: &str, published: &str) -> Self {
        Self {
            gguf: self.gguf.pp(gguf),
            published: self.published.as_ref().map(|vb| vb.pp(published)),
        }
    }

    fn stored(&self) -> ShardedVarBuilder {
        self.published.as_ref().unwrap_or(&self.gguf).clone()
    }

    /// The tensors as f32 whatever the model's dtype.
    fn dense(&self) -> ShardedVarBuilder {
        self.stored().set_dtype(DType::F32)
    }

    fn norm(&self, size: usize, eps: f64) -> Result<LayerNorm> {
        let vb = self.dense();
        Ok(LayerNorm::new(
            vb.get(size, "weight")?,
            vb.get(size, "bias")?,
            eps,
        ))
    }

    fn linear(&self, in_dim: usize, out_dim: usize, bias: bool) -> Result<Arc<dyn QuantMethod>> {
        let Some(vb) = &self.published else {
            return ReplicatedLayer::new(in_dim, out_dim, &None, bias, self.gguf.clone());
        };
        let weight = vb.get((out_dim, in_dim), "weight")?;
        let bias = bias.then(|| vb.get(out_dim, "bias")).transpose()?;
        ReplicatedLayer::from_linear(Linear::new(weight, bias), self.gguf.clone())
    }
}

struct Attention {
    q: Arc<dyn QuantMethod>,
    k: Arc<dyn QuantMethod>,
    v: Arc<dyn QuantMethod>,
    o: Arc<dyn QuantMethod>,
}

struct FeedForward {
    norm: LayerNorm,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

/// A routing block (options cross-attend to the normed prompt memory) or a joint block (questions self-attend,
/// then cross-attend to the raw memory), each then a feed-forward.
struct HeadBlock {
    self_attn: Option<(LayerNorm, Attention)>,
    cross_norm: LayerNorm,
    cross_norm_kv: Option<LayerNorm>,
    cross_attn: Attention,
    ffn: FeedForward,
}

pub struct JointHead {
    cfg: JointHeadConfig,
    hidden_norm: LayerNorm,
    proj_memory: Arc<dyn QuantMethod>,
    proj_question: Arc<dyn QuantMethod>,
    proj_option_question: Arc<dyn QuantMethod>,
    proj_global: Arc<dyn QuantMethod>,
    proj_option_context: Arc<dyn QuantMethod>,
    proj_option_lexical: Arc<dyn QuantMethod>,
    type_embd: Tensor,
    blocks: Vec<HeadBlock>,
    option_summary_norm: LayerNorm,
    field_norm: LayerNorm,
    option_norm: LayerNorm,
    scorer: Arc<dyn QuantMethod>,
    scorer_out: Tensor,
    scorer_out_b: Tensor,
    scales: Tensor,
}

/// The layer applied to an f32 input, in f32: a quantized layer sums in f32 from any input, a dense one takes its
/// own dtype.
fn apply(layer: &Arc<dyn QuantMethod>, xs: &Tensor) -> Result<Tensor> {
    let input = match layer.get_qtensor() {
        Some(_) => xs.clone(),
        None => xs.to_dtype(layer.dtype_and_device().0)?,
    };
    layer.forward(&input)?.to_dtype(DType::F32)
}

fn l2_normalize(xs: &Tensor) -> Result<Tensor> {
    let norm = xs.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(L2_EPS, f64::MAX)?;
    xs.broadcast_div(&norm)
}

/// The mean over each span's rows of `xs`.
fn span_means(xs: &Tensor, spans: impl Iterator<Item = std::ops::Range<usize>>) -> Result<Tensor> {
    let rows = spans
        .map(|span| xs.narrow(0, span.start, span.len())?.mean_keepdim(0))
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&rows, 0)
}

/// llama.cpp's type order for the type embedding: noul, choice, score.
fn type_row(kind: QuestionKind) -> u32 {
    match kind {
        QuestionKind::Noul => 0,
        QuestionKind::Choice => 1,
        QuestionKind::Score => 2,
    }
}

impl Attention {
    /// The module of `block` whose projections llama.cpp names `<gguf>_q` and so on, and the checkpoint keeps in a
    /// `torch.nn.MultiheadAttention`: one input projection, the queries' rows first.
    fn new(width: usize, gguf: &str, published: &str, block: &Source) -> Result<Self> {
        let source = |name: &str, theirs: &str| {
            block
                .pp(&format!("{gguf}_{name}"), published)
                .pp("", theirs)
        };
        let o = source("o", "out_proj").linear(width, width, true)?;
        let [q, k, v] = match &block.published {
            None => {
                let proj = |name| source(name, "").linear(width, width, true);
                [proj("q")?, proj("k")?, proj("v")?]
            }
            Some(vb) => {
                let vb = vb.pp(published);
                let weight = vb.get((3 * width, width), "in_proj_weight")?;
                let bias = vb.get(3 * width, "in_proj_bias")?;
                let proj = |i: usize, name| {
                    let rows = |xs: &Tensor| xs.narrow(0, i * width, width)?.contiguous();
                    ReplicatedLayer::from_linear(
                        Linear::new(rows(&weight)?, Some(rows(&bias)?)),
                        source(name, "").gguf,
                    )
                };
                [proj(0, "q")?, proj(1, "k")?, proj(2, "v")?]
            }
        };
        Ok(Self { q, k, v, o })
    }

    fn residual_tensors(&self, prefix: &str, uvb: &UnVarBuilder) {
        for (name, layer) in [
            ("q", &self.q),
            ("k", &self.k),
            ("v", &self.v),
            ("o", &self.o),
        ] {
            uvb.pp(format!("{prefix}_{name}")).add(layer);
        }
    }

    /// Multi-head attention of `queries` over `keys_values`, without a mask.
    fn forward(&self, queries: &Tensor, keys_values: &Tensor, heads: usize) -> Result<Tensor> {
        let (n_q, width) = queries.dims2()?;
        let n_kv = keys_values.dim(0)?;
        let head_dim = width / heads;
        let split = |xs: Tensor, n: usize| {
            xs.reshape((n, heads, head_dim))?
                .transpose(0, 1)?
                .contiguous()
        };
        let q = split(apply(&self.q, queries)?, n_q)?;
        let k = split(apply(&self.k, keys_values)?, n_kv)?;
        let v = split(apply(&self.v, keys_values)?, n_kv)?;
        let scores = (q.matmul(&k.t()?.contiguous()?)? / (head_dim as f64).sqrt())?;
        let out = softmax_last_dim(&scores)?
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n_q, width))?;
        apply(&self.o, &out)
    }
}

impl FeedForward {
    /// `published` names the norm and the two layers in the checkpoint.
    fn new(cfg: &JointHeadConfig, published: [&str; 3], block: &Source) -> Result<Self> {
        let (w, ff) = (cfg.width, cfg.feedforward);
        let [norm, up, down] = published;
        Ok(Self {
            norm: block.pp("ffn_norm", norm).norm(w, cfg.norm_eps)?,
            up: block.pp("ffn_up", up).linear(w, ff, true)?,
            down: block.pp("ffn_down", down).linear(ff, w, true)?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        apply(
            &self.down,
            &apply(&self.up, &self.norm.forward(xs)?)?.gelu_erf()?,
        )
    }
}

impl HeadBlock {
    fn routing(cfg: &JointHeadConfig, block: &Source) -> Result<Self> {
        let norm = |gguf, published| block.pp(gguf, published).norm(cfg.width, cfg.norm_eps);
        Ok(Self {
            self_attn: None,
            cross_norm: norm("cross_attn_norm", "query_norm")?,
            cross_norm_kv: Some(norm("cross_attn_norm_kv", "memory_norm")?),
            cross_attn: Attention::new(cfg.width, "cross_attn", "attention", block)?,
            ffn: FeedForward::new(
                cfg,
                ["feedforward_norm", "feedforward.0", "feedforward.3"],
                block,
            )?,
        })
    }

    fn joint(cfg: &JointHeadConfig, block: &Source) -> Result<Self> {
        let norm = |gguf, published| block.pp(gguf, published).norm(cfg.width, cfg.norm_eps);
        Ok(Self {
            self_attn: Some((
                norm("attn_norm", "norm1")?,
                Attention::new(cfg.width, "attn", "self_attn", block)?,
            )),
            cross_norm: norm("cross_attn_norm", "norm2")?,
            cross_norm_kv: None,
            cross_attn: Attention::new(cfg.width, "cross_attn", "multihead_attn", block)?,
            ffn: FeedForward::new(cfg, ["norm3", "linear1", "linear2"], block)?,
        })
    }

    fn residual_tensors(&self, uvb: &UnVarBuilder) {
        if let Some((norm, attention)) = &self.self_attn {
            uvb.pp("attn_norm").add(norm);
            attention.residual_tensors("attn", uvb);
        }
        uvb.pp("cross_attn_norm").add(&self.cross_norm);
        if let Some(norm) = &self.cross_norm_kv {
            uvb.pp("cross_attn_norm_kv").add(norm);
        }
        self.cross_attn.residual_tensors("cross_attn", uvb);
        uvb.pp("ffn_norm").add(&self.ffn.norm);
        uvb.pp("ffn_up").add(&self.ffn.up);
        uvb.pp("ffn_down").add(&self.ffn.down);
    }
}

/// The prior and joint logit scales and the residual gate as the forward applies them, from the checkpoint's parameters.
fn published_scales(vb: &ShardedVarBuilder) -> Result<Tensor> {
    let scalar = |name: &str| vb.get((), name)?.to_scalar::<f32>();
    let logit_scale = |name: &str| {
        Ok::<_, inference_tensor::Error>(scalar(name)?.min(MAX_LOGIT_SCALE.ln()).exp())
    };
    let mut scales = [0.0; 3];
    scales[PRIOR_SCALE] = logit_scale("prior_logit_scale")?;
    scales[JOINT_SCALE] = logit_scale("joint_logit_scale")?;
    scales[RESIDUAL_GATE] = 1.0 / (1.0 + (-scalar("residual_gate")?).exp());
    Tensor::new(&scales, vb.device())
}

impl JointHead {
    /// The head at the root of `vb`, under llama.cpp's names (`decision.*`, `dec.blk.N.*` with the routing blocks first,
    /// `token_types`), which a UQFF keeps too, or under the checkpoint's own.
    pub fn new(cfg: &JointHeadConfig, hidden_size: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let root = Source {
            published: vb.contains_tensor(PUBLISHED_TENSOR).then(|| vb.clone()),
            gguf: vb,
        };
        let (w, eps) = (cfg.width, cfg.norm_eps);
        let head = |gguf: &str, published| root.pp(&format!("decision.{gguf}"), published);
        let proj = |gguf, published| head(gguf, published).linear(hidden_size, w, false);
        let head_norm = |size, name| head(name, name).norm(size, eps);
        let blocks = (0..cfg.routing_layers + cfg.layers)
            .map(|i| {
                let block = |published| root.pp(&format!("dec.blk.{i}"), published);
                match i.checked_sub(cfg.routing_layers) {
                    None => HeadBlock::routing(cfg, &block(&format!("evidence_layers.{i}"))),
                    Some(i) => HeadBlock::joint(cfg, &block(&format!("layers.{i}"))),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let scorer_out = head("scorer_out", "residual_scorer.3").dense();
        Ok(Self {
            cfg: cfg.clone(),
            hidden_norm: head_norm(hidden_size, "hidden_norm")?,
            proj_memory: proj("proj_memory", "memory_projection")?,
            proj_question: proj("proj_question", "question_projection")?,
            proj_option_question: proj("proj_option_question", "option_question_projection")?,
            proj_global: proj("proj_global", "global_projection")?,
            proj_option_context: proj("proj_option_context", "option_context_projection")?,
            proj_option_lexical: proj("proj_option_lexical", "option_lexical_projection")?,
            type_embd: root
                .pp("token_types", "type_embedding")
                .dense()
                .get((N_QUESTION_TYPES, w), "weight")?,
            blocks,
            option_summary_norm: head_norm(w, "option_summary_norm")?,
            field_norm: head_norm(w, "field_norm")?,
            option_norm: head_norm(w, "option_norm")?,
            scorer: head("scorer", "residual_scorer.0").linear(4 * w, w, true)?,
            // a converter may keep the checkpoint's `(1, width)`
            scorer_out: scorer_out.get_unchecked("weight")?.reshape((w, 1))?,
            scorer_out_b: scorer_out.get(1, "bias")?,
            scales: match &root.published {
                None => root.pp("decision", "").dense().get(3, "scales")?,
                Some(_) => published_scales(&root.dense())?,
            },
        })
    }

    /// The head's tensors under llama.cpp's names, for a UQFF.
    pub fn residual_tensors(&self, uvb: &UnVarBuilder) {
        let decision = uvb.pp("decision");
        for (name, norm) in [
            ("hidden_norm", &self.hidden_norm),
            ("option_summary_norm", &self.option_summary_norm),
            ("field_norm", &self.field_norm),
            ("option_norm", &self.option_norm),
        ] {
            decision.pp(name).add(norm);
        }
        for (name, layer) in [
            ("proj_memory", &self.proj_memory),
            ("proj_question", &self.proj_question),
            ("proj_option_question", &self.proj_option_question),
            ("proj_global", &self.proj_global),
            ("proj_option_context", &self.proj_option_context),
            ("proj_option_lexical", &self.proj_option_lexical),
            ("scorer", &self.scorer),
        ] {
            decision.pp(name).add(layer);
        }
        decision.add_tensor("scorer_out.weight", self.scorer_out.clone());
        decision.add_tensor("scorer_out.bias", self.scorer_out_b.clone());
        decision.add_tensor("scales", self.scales.clone());
        uvb.add_tensor("token_types.weight", self.type_embd.clone());
        for (i, block) in self.blocks.iter().enumerate() {
            block.residual_tensors(&uvb.pp("dec").pp("blk").pp(i));
        }
    }

    /// One score per option of `layout` from the prompt's normed hidden states, with `lm_head`'s rows for the option
    /// tokens as the lexical input.
    pub fn decide(
        &self,
        hidden: &Tensor,
        lm_head: &dyn QuantMethod,
        layout: &JointLayout,
    ) -> Result<Vec<f32>> {
        let device = lm_head.dtype_and_device().1;
        let ids = layout
            .options
            .iter()
            .flat_map(|(_, span)| layout.tokens[span.clone()].iter().copied())
            .collect::<Vec<_>>();
        let ids = Tensor::new(ids, &device)?;
        let lexical = match lm_head.get_qtensor() {
            Some(qtensor) => qtensor.embedding(&ids)?,
            None => lm_head.dequantize_w()?.index_select(&ids, 0)?,
        };
        self.forward(&hidden.to_device(&device)?, &lexical, layout)
    }

    /// One score per option of `layout`, in its order, from the prompt's normed hidden states `[tokens, hidden]` and
    /// the output embeddings of each option's tokens `[option tokens, hidden]` (the option spans' tokens, in order).
    fn forward(
        &self,
        hidden: &Tensor,
        lexical_rows: &Tensor,
        layout: &JointLayout,
    ) -> Result<Vec<f32>> {
        let device = hidden.device();
        let heads = self.cfg.heads;
        let hidden = self.hidden_norm.forward(&hidden.to_dtype(DType::F32)?)?;
        let n_tokens = hidden.dim(0)?;
        let memory = apply(&self.proj_memory, &hidden)?;
        let global = hidden.narrow(0, n_tokens - 1, 1)?;
        let question = span_means(
            &hidden,
            layout.questions.iter().map(|(_, span)| span.clone()),
        )?;
        let option_context =
            span_means(&hidden, layout.options.iter().map(|(_, span)| span.clone()))?;
        let mut offset = 0;
        let lexical_spans = layout.options.iter().map(|(_, span)| {
            let range = offset..offset + span.len();
            offset = range.end;
            range
        });
        let lexical = span_means(&lexical_rows.to_dtype(DType::F32)?, lexical_spans)?;
        let owners = Tensor::new(
            layout
                .options
                .iter()
                .map(|(q, _)| *q as u32)
                .collect::<Vec<_>>(),
            device,
        )?;

        let mut options = (apply(&self.proj_option_context, &option_context)?
            + apply(&self.proj_option_lexical, &lexical)?)?
        .add(&apply(&self.proj_option_question, &question)?.index_select(&owners, 0)?)?;
        let (routing, joint) = self.blocks.split_at(self.cfg.routing_layers);
        for block in routing {
            let kv = block
                .cross_norm_kv
                .as_ref()
                .expect("a routing block normalizes the memory")
                .forward(&memory)?;
            options = (&options
                + block
                    .cross_attn
                    .forward(&block.cross_norm.forward(&options)?, &kv, heads)?)?;
            options = (&options + block.ffn.forward(&options)?)?;
        }

        // each question weights its own options
        let mut fields = apply(&self.proj_question, &question)?;
        let mut mask = vec![f32::NEG_INFINITY; layout.questions.len() * layout.options.len()];
        for (i, (q, _)) in layout.options.iter().enumerate() {
            mask[q * layout.options.len() + i] = 0.0;
        }
        let mask = Tensor::from_vec(mask, (layout.questions.len(), layout.options.len()), device)?;
        let weights = (fields.matmul(&options.t()?)? / (self.cfg.width as f64).sqrt())?;
        let weights = softmax_last_dim(&(weights + mask)?)?;
        let summary = weights.matmul(&options)?;
        let types = Tensor::new(
            layout
                .questions
                .iter()
                .map(|(kind, _)| type_row(*kind))
                .collect::<Vec<_>>(),
            device,
        )?;
        fields = (fields + self.option_summary_norm.forward(&summary)?)?
            .broadcast_add(&apply(&self.proj_global, &global)?)?
            .add(&self.type_embd.index_select(&types, 0)?)?;
        for block in joint {
            let (self_norm, self_attn) = block
                .self_attn
                .as_ref()
                .expect("a joint block self-attends");
            let normed = self_norm.forward(&fields)?;
            fields = (&fields + self_attn.forward(&normed, &normed, heads)?)?;
            let normed = block.cross_norm.forward(&fields)?;
            fields = (&fields + block.cross_attn.forward(&normed, &memory, heads)?)?;
            fields = (&fields + block.ffn.forward(&fields)?)?;
        }
        let fields = self.field_norm.forward(&fields)?;

        // the prior: the option's output embeddings against its question and the end of the prompt
        let anchor = l2_normalize(&question.broadcast_add(&global)?)?.index_select(&owners, 0)?;
        let prior = (l2_normalize(&lexical)? * anchor)?.sum(1)?;
        let options = self.option_norm.forward(&options)?;
        let field = fields.index_select(&owners, 0)?;
        let cosine = (l2_normalize(&field)? * l2_normalize(&options)?)?.sum(1)?;
        let features = Tensor::cat(
            &[
                &field,
                &options,
                &(&field * &options)?,
                &(&field - &options)?.abs()?,
            ],
            1,
        )?;
        let residual = apply(&self.scorer, &features)?
            .gelu_erf()?
            .matmul(&self.scorer_out)?
            .broadcast_add(&self.scorer_out_b)?
            .squeeze(1)?;
        let scales = self.scales.to_vec1::<f32>()?;
        let scale = |i: usize| f64::from(scales[i]);
        let joint = ((cosine * scale(JOINT_SCALE))? + residual)?;
        ((prior * scale(PRIOR_SCALE))? + (joint * scale(RESIDUAL_GATE))?)?.to_vec1::<f32>()
    }
}
