//! DeepSeek V4.1 (`DeepseekV41ForCausalLM`) where it differs from V4: its nested config, and the compressed keys and
//! block selection some layers make for those after them, after the published `inference/model.py`.

use std::sync::Arc;

use inference_nn::{
    kv_cache::{Dsv4CsaStream, Dsv4LayerKind},
    layers::RmsNorm,
    ops::TopKLastDimOp,
    utils::unvarbuilder::UnVarBuilder,
};
use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};
use serde_json::{Map, Value};

use crate::deepseek_v4::{
    DeepseekV4Config, Dsv4Rotary, add_layer, positions_tensor, softmax_dim1_f32,
};

const TEXT_CONFIG: &str = "text_config";
const VISION_CONFIG: &str = "vision_config";
const QUANTIZATION_CONFIG: &str = "quantization_config";
const V41_KEY: &str = "_v41";
// index scores held at once, over a chunk's rows, its heads and the compressed positions
const MAX_SCORES: usize = 1 << 28;
// the vision tower's settings under V4's names
const VISION_KEYS: [(&str, &str); 10] = [
    ("num_hidden_layers", "vision_n_layers"),
    ("hidden_size", "vision_dim"),
    ("num_attention_heads", "vision_n_heads"),
    ("intermediate_size", "vision_inter_dim"),
    ("patch_size", "vision_patch_size"),
    ("rope_theta", "vision_rope_theta"),
    ("downsample_ratio", "vision_downsample_ratio"),
    ("max_image_tokens", "vision_max_n_token"),
    ("min_pixels", "vision_min_pixels"),
    ("max_wh_ratio", "vision_max_wh_ratio"),
];

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct EngramConfig {
    #[serde(default, rename = "engram_layer_ids")]
    pub layer_ids: Vec<usize>,
    #[serde(default, rename = "engram_num_embeddings")]
    pub num_embeddings: Vec<usize>,
    #[serde(default, rename = "engram_max_ngram_size")]
    pub max_ngram_size: usize,
    #[serde(default, rename = "engram_vocab_size")]
    pub vocab_size: usize,
    #[serde(default, rename = "engram_n_heads")]
    pub n_heads: usize,
    #[serde(default, rename = "engram_head_dim")]
    pub head_dim: usize,
    #[serde(default, rename = "engram_pad_token_id")]
    pub pad_token_id: usize,
    #[serde(default, rename = "engram_compressed_vocab_size")]
    pub compressed_vocab_size: usize,
    /// Where the token map is given; else it comes from the tokenizer.
    #[serde(rename = "_engram_token_map")]
    pub token_map: Option<Vec<u32>>,
    pub image_token_id: Option<u32>,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct V41Config {
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub candidate_source_layer_id: Option<i64>,
    #[serde(default)]
    pub candidate_topk_blocks: usize,
    #[serde(default)]
    pub candidate_block_size: usize,
    pub dspark_n_routed_experts: Option<usize>,
    pub dspark_num_experts_per_tok: Option<usize>,
    #[serde(flatten)]
    pub engram: EngramConfig,
}

/// V4.1's config with its text and vision settings where V4's has them, and what only V4.1 has under a key of its own.
fn flattened(root: &Map<String, Value>, text: &Map<String, Value>) -> Value {
    let mut flat = text.clone();
    for (key, value) in root {
        if key != TEXT_CONFIG && key != VISION_CONFIG && !flat.contains_key(key) {
            flat.insert(key.clone(), value.clone());
        }
    }
    if let Some(experts) = root
        .get(QUANTIZATION_CONFIG)
        .and_then(|config| config.get("expert_dtype"))
    {
        flat.insert("expert_dtype".into(), experts.clone());
    }
    if let Some(vision) = root.get(VISION_CONFIG) {
        for (theirs, ours) in VISION_KEYS {
            // V4.1 has no limit where V4's config has a default one
            let value = match vision.get(theirs) {
                None | Some(Value::Null) if theirs == "max_wh_ratio" => 0.into(),
                Some(value) => value.clone(),
                None => continue,
            };
            flat.insert(ours.into(), value);
        }
    }
    // V4.1 has no layer routed by token ids
    flat.insert("num_hash_layers".into(), 0.into());
    flat.insert(V41_KEY.into(), Value::Object(flat.clone()));
    Value::Object(flat)
}

/// A V4 config as it is, or V4.1's with its `text_config` and `vision_config` in V4's form.
pub(crate) fn in_v4_form(json: &str) -> serde_json::Result<Value> {
    let root: Value = serde_json::from_str(json)?;
    let text = root.get(TEXT_CONFIG).and_then(Value::as_object);
    Ok(match root.as_object().zip(text) {
        Some((root, text)) => flattened(root, text),
        None => root,
    })
}

impl DeepseekV4Config {
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        inference_json::from_value(&in_v4_form(json)?).map_err(serde::de::Error::custom)
    }

    /// Whether this is V4.1's config with a layer that reads n-gram tables.
    pub fn has_engram(&self) -> bool {
        self.v41
            .as_ref()
            .is_some_and(|v41| !v41.engram.layer_ids.is_empty())
    }

    /// The layers of V4.1, `r` tokens to a compressed key where `compress_ratios` says so.
    pub(crate) fn v41_layer_kinds(&self) -> Result<Vec<Dsv4LayerKind>> {
        let ratios = self.compress_ratios.as_deref().unwrap_or(&[]);
        if ratios.len() < self.num_hidden_layers {
            inference_tensor::bail!("DeepSeek V4.1 needs a compress ratio for every layer");
        }
        Ok(ratios[..self.num_hidden_layers]
            .iter()
            .map(|&compress_rate| match compress_rate {
                0 => Dsv4LayerKind::Sliding,
                _ => Dsv4LayerKind::Csa { compress_rate },
            })
            .collect())
    }
}

/// Pools `ratio` tokens into one key, which is its value too, and makes the key the indexers score it by.
struct Compressor {
    ratio: usize,
    head_dim: usize,
    wkv: Arc<dyn QuantMethod>,
    wgate: Option<Arc<dyn QuantMethod>>,
    norm: RmsNorm,
    wk: Arc<dyn QuantMethod>,
    k_norm: RmsNorm,
}

impl Compressor {
    fn load(cfg: &DeepseekV4Config, ratio: usize, vb_attn: &ShardedVarBuilder) -> Result<Self> {
        let (vb, vb_index) = (vb_attn.pp("compressor"), vb_attn.pp("indexer"));
        let linear =
            |from, to, vb| inference_quant::linear_no_bias(from, to, &cfg.quantization_config, vb);
        Ok(Self {
            ratio,
            head_dim: cfg.head_dim,
            wkv: linear(cfg.hidden_size, cfg.head_dim, vb.pp("wkv"))?,
            wgate: (ratio > 1)
                .then(|| linear(cfg.hidden_size, cfg.head_dim, vb.pp("wgate")))
                .transpose()?,
            norm: RmsNorm::new(cfg.head_dim, cfg.rms_norm_eps, vb.pp("norm"))?,
            wk: linear(cfg.head_dim, cfg.index_head_dim, vb_index.pp("wk"))?,
            k_norm: RmsNorm::new(cfg.index_head_dim, cfg.rms_norm_eps, vb_index.pp("k_norm"))?,
        })
    }

    /// Takes the tokens `xs: [tokens, hidden]` into a sequence's compressed keys and index keys.
    fn extend(
        &self,
        xs: &Tensor,
        keys: &mut Dsv4CsaStream,
        index: &mut Dsv4CsaStream,
        rotary: &Dsv4Rotary,
    ) -> Result<()> {
        let kv = self.wkv.forward(xs)?;
        let (pooled, first) = match &self.wgate {
            None => (kv, keys.base.entry_count),
            Some(wgate) => {
                let gate = wgate.forward(xs)?;
                let (whole, first) = keys.store_compression_weights(&kv, &gate, self.ratio)?;
                let Some((kv, gate)) = whole else {
                    return Ok(());
                };
                let groups = (kv.dim(0)? / self.ratio, self.ratio, self.head_dim);
                let weights = softmax_dim1_f32(&gate.reshape(groups)?)?;
                let pooled = (kv.reshape(groups)?.to_dtype(DType::F32)? * weights)?.sum(1)?;
                (pooled.to_dtype(xs.dtype())?, first)
            }
        };
        let latent = self.norm.forward(&pooled)?;
        let positions = positions_tensor(first, self.ratio, latent.dim(0)?, latent.device())?;
        let index_keys = self.k_norm.forward(&self.wk.forward(&latent)?)?;
        index.append_compressed(Some(rotary.apply_2d(&index_keys, &positions)?))?;
        keys.append_compressed(Some(rotary.apply_2d(&latent, &positions)?))?;
        Ok(())
    }
}

/// Which compressed keys the rows of a chunk attend to.
#[derive(Clone)]
enum Selection {
    All,
    /// One row's, by their place.
    Places(Tensor),
    /// `[1, 1, rows, keys]` added to the scores.
    Bias(Tensor),
}

/// What a sequence's layers hand to those after them within a forward.
#[derive(Clone, Default)]
pub(crate) struct Handed {
    keys: Option<Tensor>,
    index_keys: Option<Tensor>,
    selection: Option<Selection>,
    /// `[rows, keys]` u8 of the keys the later indexers may pick; none where they may pick any.
    candidates: Option<Tensor>,
}

/// Scores the compressed keys and picks each row's.
struct Indexer {
    heads: usize,
    head_dim: usize,
    top_k: usize,
    wq_b: Arc<dyn QuantMethod>,
    weights_proj: Arc<dyn QuantMethod>,
    /// The blocks to keep and their size, for the layer whose scores say where the later ones may look.
    makes_candidates: Option<(usize, usize)>,
    takes_candidates: bool,
}

impl Indexer {
    fn load(
        cfg: &DeepseekV4Config,
        v41: &V41Config,
        layer: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let linear =
            |from, to, vb| inference_quant::linear_no_bias(from, to, &cfg.quantization_config, vb);
        let candidate_source = v41
            .candidate_source_layer_id
            .and_then(|source| usize::try_from(source).ok());
        Ok(Self {
            heads: cfg.index_n_heads,
            head_dim: cfg.index_head_dim,
            top_k: cfg.index_topk,
            wq_b: linear(
                cfg.q_lora_rank,
                cfg.index_n_heads * cfg.index_head_dim,
                vb.pp("wq_b"),
            )?,
            weights_proj: linear(cfg.hidden_size, cfg.index_n_heads, vb.pp("weights_proj"))?,
            makes_candidates: (candidate_source == Some(layer))
                .then_some((v41.candidate_topk_blocks, v41.candidate_block_size)),
            takes_candidates: candidate_source.is_some_and(|source| source < layer),
        })
    }

    /// `[rows, keys]` f32 scores of `xs: [rows, hidden]`, whose low-rank queries are `low_rank`.
    fn scores(&self, rows: &Rows<'_>, index_keys: &Tensor) -> Result<Tensor> {
        let count = rows.xs.dim(0)?;
        let queries = self
            .wq_b
            .forward(rows.low_rank)?
            .reshape((1, count, self.heads, self.head_dim))?
            .transpose(1, 2)?;
        let queries = rows
            .rotary
            .apply_4d(&queries, rows.cos, rows.sin, false)?
            .squeeze(0)?
            .transpose(0, 1)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        #[allow(clippy::cast_precision_loss)]
        let scale = (self.head_dim as f64 * self.heads as f64).powf(-0.5);
        let weights = (self
            .weights_proj
            .forward(rows.xs)?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?
            * scale)?;
        let index_keys = index_keys
            .to_device(rows.xs.device())?
            .to_dtype(DType::F32)?
            .t()?
            .contiguous()?;
        let step = (MAX_SCORES / (self.heads * index_keys.dim(1)?)).max(1);
        let parts = (0..count)
            .step_by(step)
            .map(|first| {
                let part = step.min(count - first);
                let queries = queries.narrow(0, first, part)?;
                let queries = queries.reshape((part * self.heads, self.head_dim))?;
                let scores = queries.matmul(&index_keys)?.relu()?;
                let scores = scores.reshape((part, self.heads, ()))?;
                let weights = weights.narrow(0, first, part)?.contiguous()?;
                weights.matmul(&scores)?.squeeze(1)
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&parts, 0)
    }

    fn select(&self, rows: &Rows<'_>, ratio: usize, handed: &mut Handed) -> Result<()> {
        let missing = || inference_tensor::Error::msg("an indexer runs before any index keys");
        let index_keys = handed.index_keys.as_ref().ok_or_else(missing)?;
        let (count, keys) = (rows.xs.dim(0)?, index_keys.dim(0)?);
        let device = rows.xs.device();
        // a row sees the groups that end by it
        let seen = (0..count)
            .map(|row| (rows.past + row + 1) / ratio)
            .collect::<Vec<_>>();
        let picks = keys > self.top_k;
        if !picks && self.makes_candidates.is_none() {
            handed.selection = Some(everything_seen(&seen, keys, device)?);
            return Ok(());
        }
        let mut scores = self.scores(rows, index_keys)?;
        if seen.iter().any(|&seen| seen < keys) {
            let seen = seen.iter().map(|&seen| u32::try_from(seen));
            let seen = seen
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(inference_tensor::Error::wrap)?;
            let places = Tensor::arange(0u32, u32::try_from(keys)?, device)?.unsqueeze(0)?;
            let unseen = places.broadcast_ge(&Tensor::from_vec(seen, (count, 1), device)?)?;
            scores = unseen.where_cond(&unreachable_scores(&scores)?, &scores)?;
        }
        if let Some((blocks, size)) = self.makes_candidates {
            handed.candidates = candidates(&scores, &seen, blocks, size)?;
        } else if let Some(allowed) = handed.candidates.as_ref().filter(|_| self.takes_candidates) {
            let allowed = allowed.to_device(device)?;
            scores = allowed.where_cond(&scores, &unreachable_scores(&scores)?)?;
        }
        handed.selection = Some(if picks {
            picked(&scores, self.top_k)?
        } else {
            everything_seen(&seen, keys, device)?
        });
        Ok(())
    }
}

fn unreachable_scores(like: &Tensor) -> Result<Tensor> {
    Tensor::new(f32::NEG_INFINITY, like.device())?.broadcast_as(like.shape())
}

fn everything_seen(seen: &[usize], keys: usize, device: &Device) -> Result<Selection> {
    if seen.iter().all(|&seen| seen >= keys) {
        return Ok(Selection::All);
    }
    let bias = seen
        .iter()
        .flat_map(|&seen| (0..keys).map(move |key| if key < seen { 0. } else { f32::NEG_INFINITY }))
        .collect::<Vec<_>>();
    let bias = Tensor::from_vec(bias, (1, 1, seen.len(), keys), device)?;
    Ok(Selection::Bias(bias))
}

/// Each row's `top_k` best of `scores: [rows, keys]`, fewer where it can reach fewer.
fn picked(scores: &Tensor, top_k: usize) -> Result<Selection> {
    let (rows, keys) = scores.dims2()?;
    let scores = scores.contiguous()?;
    let best = scores.topk(top_k)?.indices.to_dtype(DType::U32)?;
    // the scores themselves say what a row reaches: CUDA fills a short row up with key 0, scored 0
    let values = scores.gather(&best, 1)?.to_vec2::<f32>()?;
    let mut places = best.to_vec2::<u32>()?;
    for (places, values) in places.iter_mut().zip(&values) {
        let mut values = values.iter();
        places.retain(|_| {
            values
                .next()
                .is_some_and(|&value| value > f32::NEG_INFINITY)
        });
        places.sort_unstable();
        places.dedup();
    }
    if rows == 1 && places[0].len() == top_k {
        return Ok(Selection::Places(best.squeeze(0)?));
    }
    let mut bias = vec![f32::NEG_INFINITY; rows * keys];
    for (row, places) in places.iter().enumerate() {
        for &place in places {
            bias[row * keys + place as usize] = 0.;
        }
    }
    let bias = Tensor::from_vec(bias, (1, 1, rows, keys), scores.device())?;
    Ok(Selection::Bias(bias))
}

/// The keys of each row's `count` best blocks of `size`, a block being as good as its best key, with the row's newest
/// block always among them; none where every block fits.
fn candidates(
    scores: &Tensor,
    seen: &[usize],
    count: usize,
    size: usize,
) -> Result<Option<Tensor>> {
    let (rows, keys) = scores.dims2()?;
    let blocks = keys.div_ceil(size);
    if blocks <= count {
        return Ok(None);
    }
    let padding = blocks * size - keys;
    let padded = if padding > 0 {
        let unreachable = unreachable_scores(&scores.narrow(1, 0, 1)?)?;
        let unreachable = unreachable.broadcast_as((rows, padding))?;
        Tensor::cat(&[scores, &unreachable], 1)?
    } else {
        scores.clone()
    };
    let best = padded
        .reshape((rows, blocks, size))?
        .max(D::Minus1)?
        .to_device(&Device::Cpu)?
        .to_vec2::<f32>()?;
    let mut allowed = vec![0u8; rows * keys];
    for (row, (mut best, &seen)) in best.into_iter().zip(seen).enumerate() {
        if let Some(newest) = seen.checked_sub(1) {
            best[newest / size] = f32::INFINITY;
        }
        let mut order = (0..blocks).collect::<Vec<_>>();
        order.sort_by(|&a, &b| best[b].total_cmp(&best[a]));
        let kept = order.into_iter().take(count);
        for block in kept.filter(|&block| best[block] > f32::NEG_INFINITY) {
            let end = ((block + 1) * size).min(keys);
            allowed[row * keys + block * size..row * keys + end].fill(1);
        }
    }
    Tensor::from_vec(allowed, (rows, keys), scores.device()).map(Some)
}

/// A chunk of one sequence as its attention sees it.
pub(crate) struct Rows<'a> {
    /// `[rows, hidden]`
    pub(crate) xs: &'a Tensor,
    /// `[rows, rank]`: the queries before their last projection.
    pub(crate) low_rank: &'a Tensor,
    pub(crate) past: usize,
    pub(crate) rotary: &'a Dsv4Rotary,
    pub(crate) cos: &'a Tensor,
    pub(crate) sin: &'a Tensor,
}

/// A layer that attends to compressed keys, its own or an earlier layer's.
pub(crate) struct SharedCompressor {
    ratio: usize,
    source: Option<Compressor>,
    indexer: Option<Indexer>,
}

impl SharedCompressor {
    pub(crate) fn load(
        cfg: &DeepseekV4Config,
        v41: &V41Config,
        layer: usize,
        ratio: usize,
        vb_attn: &ShardedVarBuilder,
    ) -> Result<Self> {
        let source = v41.kv_source_layer_ids.contains(&layer);
        let indexes = v41.index_source_layer_ids.contains(&layer);
        Ok(Self {
            ratio,
            source: source
                .then(|| Compressor::load(cfg, ratio, vb_attn))
                .transpose()?,
            indexer: indexes
                .then(|| Indexer::load(cfg, v41, layer, vb_attn.pp("indexer")))
                .transpose()?,
        })
    }

    pub(crate) fn add_residual(&self, uvb_attn: &UnVarBuilder, with_projections: bool) {
        let (compressor, index) = (uvb_attn.pp("compressor"), uvb_attn.pp("indexer"));
        if let Some(source) = &self.source {
            compressor.pp("norm").add(&source.norm);
            index.pp("k_norm").add(&source.k_norm);
            // neither is among the layers ISQ takes
            add_layer(&index.pp("wk"), &source.wk);
            if with_projections {
                add_layer(&compressor.pp("wkv"), &source.wkv);
                if let Some(wgate) = &source.wgate {
                    add_layer(&compressor.pp("wgate"), wgate);
                }
            }
        }
        if let Some(indexer) = self.indexer.as_ref().filter(|_| with_projections) {
            add_layer(&index.pp("wq_b"), &indexer.wq_b);
            add_layer(&index.pp("weights_proj"), &indexer.weights_proj);
        }
    }

    /// Whether the layer keeps compressed keys of its own.
    pub(crate) fn is_source(&self) -> bool {
        self.source.is_some()
    }

    /// Takes tokens into the state of a layer that is a source.
    pub(crate) fn extend(
        &self,
        xs: &Tensor,
        keys: &mut Dsv4CsaStream,
        index: &mut Dsv4CsaStream,
        rotary: &Dsv4Rotary,
    ) -> Result<()> {
        match &self.source {
            Some(source) => source.extend(xs, keys, index, rotary),
            None => Ok(()),
        }
    }

    /// The compressed keys `rows` attend to and what is added to their scores.
    pub(crate) fn attend(
        &self,
        rows: &Rows<'_>,
        keys: &mut Dsv4CsaStream,
        index: &mut Dsv4CsaStream,
        handed: &mut Handed,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        if self.source.is_some() {
            self.extend(rows.xs, keys, index, rows.rotary)?;
            handed.keys = keys.base.compressed_kv.clone();
            handed.index_keys = index.base.compressed_kv.clone();
            handed.selection = None;
        }
        let Some(keys) = handed.keys.clone() else {
            return Ok(None);
        };
        if let Some(indexer) = &self.indexer {
            indexer.select(rows, self.ratio, handed)?;
        }
        let device = rows.xs.device();
        let keys = keys.to_device(device)?;
        match &handed.selection {
            None => inference_tensor::bail!("a layer has compressed keys and no selection of them"),
            Some(Selection::All) => Ok(Some((keys, None))),
            Some(Selection::Places(places)) => Ok(Some((
                keys.index_select(&places.to_device(device)?, 0)?,
                None,
            ))),
            Some(Selection::Bias(bias)) => Ok(Some((keys, Some(bias.to_device(device)?)))),
        }
    }
}
