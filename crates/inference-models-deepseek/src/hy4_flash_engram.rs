//! Hy4-flash Engram: n-gram hash tables gated into every iHC residual stream before attention.
//!
//! Supports both HuggingFace safetensors (`model.layers.{i}.engram_layer.*`, unfused projections)
//! and GGUF (`per_layer_tok_embd` + fused `engram_kv` / `engram_gate` / `engram_lookup_norm` /
//! `engram_pre_gamma` / `engram_hc_scale`).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::collections::HashMap;
use std::sync::Arc;

use inference_nn::{
    decoder::PreLayerHook,
    model::{ModelForwardContext, TokenWindow},
    utils::unvarbuilder::UnVarBuilder,
};
use inference_quant::{
    MappedBlocks, QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder,
};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::deepseek_v41_engram::Pcg64;

const SEED_STRIDE: u64 = 10_007;
// Reference Engram norms leave eps unset, using fp32 machine epsilon.
const ENGRAM_EPS: f64 = 1.192_092_9e-7;
const GATE_FLOOR: f64 = 1e-6;

/// Resolved Engram parameters for a Hy4-flash model.
#[derive(Clone, Debug)]
pub struct Hy4FlashEngramSpec {
    /// 0-based layer indices owning an Engram module, sorted ascending.
    pub layer_ids: Vec<usize>,
    pub max_ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub pad_id: usize,
    pub image_token_id: Option<u32>,
    pub seed: u64,
    pub vocab_size: usize,
    /// Per-module `[n_gram - 1][heads_per_ngram]` flattened prime bucket counts.
    pub layer_primes: Vec<Vec<u64>>,
    /// Pre-computed GGUF multipliers (`[n_modules * max_ngram_size]`), if loaded from GGUF.
    pub gguf_multipliers: Option<Vec<u64>>,
    /// Pre-computed GGUF global table offsets (`[n_modules * n_cols]`), if loaded from GGUF.
    pub gguf_offsets: Option<Vec<u64>>,
    /// Pre-computed GGUF token map (`vocab_size`), if loaded from GGUF.
    pub gguf_token_map: Option<Vec<i64>>,
}

impl Hy4FlashEngramSpec {
    pub fn n_cols(&self) -> usize {
        self.max_ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    pub fn preceding(&self) -> usize {
        self.max_ngram_size.saturating_sub(1)
    }

    pub fn module_index(&self, layer_idx: usize) -> Option<usize> {
        self.layer_ids.iter().position(|&id| id == layer_idx)
    }
}

struct ModuleHash {
    multipliers: Vec<u64>,
    primes: Vec<u64>,
    offsets: Vec<u64>,
}

/// Shared n-gram hasher across all Engram layers of one Hy4-flash model.
pub struct Hy4FlashEngramHash {
    modules: Vec<ModuleHash>,
    token_map: Vec<i64>,
    pad: i64,
    dead: Option<u32>,
    max_ngram_size: usize,
    heads_per_ngram: usize,
}

impl Hy4FlashEngramHash {
    pub fn new(spec: &Hy4FlashEngramSpec, lookup_table: Option<Vec<i64>>) -> Result<Self> {
        let n_gram = spec.max_ngram_size;
        let n_head = spec.heads_per_ngram;
        let n_cols = spec.n_cols();
        if n_gram < 2 || n_head == 0 || spec.head_dim == 0 {
            inference_tensor::bail!(
                "Hy4-flash Engram requires max_ngram_size >= 2, heads > 0, head_dim > 0"
            );
        }

        let (token_map, compressed) = if let Some(map) = &spec.gguf_token_map {
            let max_id = map.iter().copied().max().unwrap_or(0);
            (map.clone(), usize::try_from(max_id + 1).unwrap_or(1))
        } else if let Some(mut table) = lookup_table {
            let max_id = table.iter().copied().max().unwrap_or(0);
            let compressed = usize::try_from(max_id + 1)?;
            let start = table.len();
            for i in start..spec.vocab_size {
                table.push(i as i64);
            }
            (table, compressed)
        } else {
            inference_tensor::bail!(
                "Hy4-flash Engram requires a lookup_table tensor or GGUF engram.token_map"
            );
        };

        let Some(&pad) = token_map.get(spec.pad_id) else {
            inference_tensor::bail!(
                "Hy4-flash Engram pad_id {} is out of vocab range",
                spec.pad_id
            );
        };

        let bound = (i64::MAX as u64 / compressed.max(1) as u64 / 2).max(1);
        let mut modules = Vec::with_capacity(spec.layer_ids.len());
        for (e, &layer_0) in spec.layer_ids.iter().enumerate() {
            let primes = spec.layer_primes[e].clone();
            if primes.len() != n_cols {
                inference_tensor::bail!(
                    "Hy4-flash Engram layer {layer_0}: expected {n_cols} primes, got {}",
                    primes.len()
                );
            }
            let multipliers = if let Some(mult) = &spec.gguf_multipliers {
                mult[e * n_gram..(e + 1) * n_gram].to_vec()
            } else {
                // 1-based layer id in seed formula
                let layer_1 = (layer_0 + 1) as u64;
                let mut rng = Pcg64::new(spec.seed + SEED_STRIDE * layer_1);
                (0..n_gram).map(|_| 2 * rng.below(bound) + 1).collect()
            };
            let offsets = if let Some(offs) = &spec.gguf_offsets {
                offs[e * n_cols..(e + 1) * n_cols].to_vec()
            } else {
                let mut offs = Vec::with_capacity(n_cols);
                let mut acc = 0u64;
                for &p in &primes {
                    offs.push(acc);
                    acc += p;
                }
                offs
            };
            modules.push(ModuleHash {
                multipliers,
                primes,
                offsets,
            });
        }

        Ok(Self {
            modules,
            token_map,
            pad,
            dead: spec.image_token_id,
            max_ngram_size: n_gram,
            heads_per_ngram: n_head,
        })
    }

    pub fn preceding(&self) -> usize {
        self.max_ngram_size - 1
    }

    pub fn n_cols(&self) -> usize {
        (self.max_ngram_size - 1) * self.heads_per_ngram
    }

    /// Computes `(row_ids, valid_mask)` for Engram module `module_idx` over `window` with chunk length `width`.
    fn hash_window(
        &self,
        window: &TokenWindow,
        module_idx: usize,
        width: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let m = &self.modules[module_idx];
        let n_gram = self.max_ngram_size;
        let n_head = self.heads_per_ngram;
        let n_cols = self.n_cols();
        let pad = self.pad as u64;

        let cid = |tok: u32| -> Option<u64> {
            if Some(tok) == self.dead {
                return None;
            }
            let mapped = *self.token_map.get(tok as usize)?;
            (mapped >= 0).then_some(mapped as u64)
        };

        let mut ids = Vec::with_capacity(window.rows.len() * width * n_cols);
        let mut valid = Vec::with_capacity(window.rows.len() * width * n_cols);
        let mut toks = vec![0u64; n_gram];

        for row in &window.rows {
            let target_end = ids.len() + width * n_cols;
            for at in row.preceding..row.tokens.len() {
                let c0 = cid(row.tokens[at]);
                let dead = c0.is_none();
                toks[0] = c0.unwrap_or(pad);
                for (s, slot) in toks.iter_mut().enumerate().take(n_gram).skip(1) {
                    let cs = at.checked_sub(s).and_then(|idx| cid(row.tokens[idx]));
                    *slot = cs.unwrap_or(pad);
                }
                let mut rolling = toks[0].wrapping_mul(m.multipliers[0]);
                for o in 1..n_gram {
                    rolling ^= toks[o].wrapping_mul(m.multipliers[o]);
                    for h in 0..n_head {
                        let col = (o - 1) * n_head + h;
                        let id = (rolling % m.primes[col]) + m.offsets[col];
                        ids.push(u32::try_from(id)?);
                        valid.push(if dead { 0.0 } else { 1.0 });
                    }
                }
            }
            if ids.len() > target_end {
                inference_tensor::bail!("Engram token window exceeds chunk width {width}");
            }
            ids.resize(target_end, 0);
            valid.resize(target_end, 0.0);
        }

        Ok((ids, valid))
    }
}

enum EngramTable {
    /// GGUF shared table (`per_layer_tok_embd`), indexed with global offsets.
    Blocks(MappedBlocks),
    /// Safetensors per-layer table (`multi_head_embedding.embedding.weight`) kept on CPU.
    Host(Tensor),
}

impl EngramTable {
    fn gather(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        match self {
            Self::Blocks(blocks) => {
                let values = blocks.gather_rows(ids)?;
                let dim = values.len() / ids.len().max(1);
                Tensor::from_vec(values, (ids.len(), dim), &Device::Cpu)?.to_device(device)
            }
            Self::Host(weight) => {
                let idx = Tensor::from_vec(ids.to_vec(), (ids.len(),), &Device::Cpu)?;
                weight
                    .index_select(&idx, 0)?
                    .to_dtype(DType::F32)?
                    .to_device(device)
            }
        }
    }
}

enum KvProj {
    /// GGUF fused `[hidden * (hc + 1), width]` + bias `[hc + 1, hidden]`.
    Fused {
        wkv: Arc<dyn QuantMethod>,
        bias: Tensor,
    },
    /// Safetensors unfused `key_projs.{0..hc}` + `value_proj`.
    Split {
        keys: Vec<(Arc<dyn QuantMethod>, Tensor)>,
        value: (Arc<dyn QuantMethod>, Tensor),
    },
}

impl KvProj {
    fn forward(&self, r: &Tensor, hc: usize, hidden: usize) -> Result<(Tensor, Tensor)> {
        let (bs, seq_len, _) = r.dims3()?;
        match self {
            Self::Fused { wkv, bias } => {
                let kv = wkv
                    .forward(r)?
                    .to_dtype(DType::F32)?
                    .reshape((bs, seq_len, hc + 1, hidden))?
                    .broadcast_add(bias)?;
                let key = kv.narrow(2, 0, hc)?;
                let value = kv.narrow(2, hc, 1)?;
                Ok((key, value))
            }
            Self::Split { keys, value } => {
                let mut key_parts = Vec::with_capacity(hc);
                for (proj, bias) in keys {
                    let k = proj
                        .forward(r)?
                        .to_dtype(DType::F32)?
                        .broadcast_add(bias)?
                        .unsqueeze(2)?;
                    key_parts.push(k);
                }
                let key = Tensor::cat(&key_parts, 2)?;
                let val = value
                    .0
                    .forward(r)?
                    .to_dtype(DType::F32)?
                    .broadcast_add(&value.1)?
                    .unsqueeze(2)?;
                Ok((key, val))
            }
        }
    }
}

/// One Hy4-flash Engram layer, run as a [`PreLayerHook`] on the iHC streams before attention.
pub struct Hy4FlashEngramLayer {
    module_idx: usize,
    hash: Arc<Hy4FlashEngramHash>,
    table: EngramTable,
    kv: KvProj,
    /// `[hc, hidden]` F32 (folded `norm_key * norm_query`).
    gate: Tensor,
    /// `[n_cols, head_dim]` F32.
    lookup_norm: Tensor,
    /// `[hidden]` F32.
    pre_gamma: Tensor,
    /// `[hc, hidden]` F32.
    hc_scale: Tensor,
    hidden: usize,
    head_dim: usize,
}

impl Hy4FlashEngramLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        spec: &Hy4FlashEngramSpec,
        hash: Arc<Hy4FlashEngramHash>,
        layer_idx: usize,
        hc: usize,
        hidden: usize,
        quantization_config: &Option<QuantizedConfig>,
        vb_layer: &ShardedVarBuilder,
        vb_root: &ShardedVarBuilder,
        loading_isq: bool,
    ) -> Result<Option<Self>> {
        let Some(module_idx) = spec.module_index(layer_idx) else {
            return Ok(None);
        };
        let n_cols = spec.n_cols();
        let head_dim = spec.head_dim;
        let width = n_cols * head_dim;
        let vb_e = vb_layer.pp("engram_layer");

        // Table: GGUF MappedBlocks or safetensors CPU tensor
        let table = if let Some(blocks) = vb_root
            .weight_source()
            .and_then(|src| src.mapped_blocks("per_layer_tok_embd"))
        {
            EngramTable::Blocks(blocks)
        } else {
            let n_rows: usize = spec.layer_primes[module_idx]
                .iter()
                .map(|&p| p as usize)
                .sum();
            let emb = vb_e
                .pp("multi_head_embedding")
                .pp("embedding")
                .set_device(Device::Cpu)
                .get((n_rows, head_dim), "weight")?;
            EngramTable::Host(emb)
        };

        let is_fused_kv = vb_e.contains_tensor("engram_kv.weight")
            || vb_e
                .weight_source()
                .is_some_and(|src| src.contains(&format!("{}.engram_kv.weight", vb_e.prefix())));
        let is_fused_norms = vb_e.contains_tensor("engram_gate.weight")
            || vb_e
                .weight_source()
                .is_some_and(|src| src.contains(&format!("{}.engram_gate.weight", vb_e.prefix())));
        let _ = loading_isq;

        let kv = if is_fused_kv {
            let wkv = ReplicatedLayer::new(
                width,
                hidden * (hc + 1),
                quantization_config,
                false,
                vb_e.pp("engram_kv"),
            )?;
            let bias = vb_e.pp("engram_kv_b").get_with_hints_dtype(
                (hc + 1, hidden),
                "weight",
                Default::default(),
                DType::F32,
            )?;
            KvProj::Fused { wkv, bias }
        } else {
            let mut keys = Vec::with_capacity(hc);
            for c in 0..hc {
                let kp_vb = vb_e.pp("key_projs").pp(c);
                let proj =
                    ReplicatedLayer::new(width, hidden, quantization_config, false, kp_vb.clone())?;
                let bias =
                    kp_vb.get_with_hints_dtype(hidden, "bias", Default::default(), DType::F32)?;
                keys.push((proj, bias));
            }
            let vp_vb = vb_e.pp("value_proj");
            let v_proj =
                ReplicatedLayer::new(width, hidden, quantization_config, false, vp_vb.clone())?;
            let v_bias =
                vp_vb.get_with_hints_dtype(hidden, "bias", Default::default(), DType::F32)?;
            KvProj::Split {
                keys,
                value: (v_proj, v_bias),
            }
        };

        let (gate, lookup_norm, pre_gamma, hc_scale) = if is_fused_norms {
            let gate = vb_e.pp("engram_gate").get_with_hints_dtype(
                (hc, hidden),
                "weight",
                Default::default(),
                DType::F32,
            )?;
            let lookup_norm = vb_e.pp("engram_lookup_norm").get_with_hints_dtype(
                (n_cols, head_dim),
                "weight",
                Default::default(),
                DType::F32,
            )?;
            let pre_gamma = vb_e.pp("engram_pre_gamma").get_with_hints_dtype(
                hidden,
                "weight",
                Default::default(),
                DType::F32,
            )?;
            let hc_scale = vb_e.pp("engram_hc_scale").get_with_hints_dtype(
                (hc, hidden),
                "weight",
                Default::default(),
                DType::F32,
            )?;
            (gate, lookup_norm, pre_gamma, hc_scale)
        } else {
            let mut gate_rows = Vec::with_capacity(hc);
            let mut scale_rows = Vec::with_capacity(hc);
            for c in 0..hc {
                let nk = vb_e.pp("norm_key").pp(c).get_with_hints_dtype(
                    hidden,
                    "weight",
                    Default::default(),
                    DType::F32,
                )?;
                let nq = vb_e.pp("norm_query").pp(c).get_with_hints_dtype(
                    hidden,
                    "weight",
                    Default::default(),
                    DType::F32,
                )?;
                gate_rows.push((&nk * &nq)?);

                let sc = vb_e.pp("unified_per_hc_scales").get_with_hints_dtype(
                    hidden,
                    &c.to_string(),
                    Default::default(),
                    DType::F32,
                )?;
                scale_rows.push(sc);
            }
            let mut norm_rows = Vec::with_capacity(n_cols);
            for c in 0..n_cols {
                norm_rows.push(
                    vb_e.pp("lookup_per_head_norms")
                        .pp(c)
                        .get_with_hints_dtype(head_dim, "weight", Default::default(), DType::F32)?,
                );
            }
            let pre_gamma = vb_e.get_with_hints_dtype(
                hidden,
                "unified_pre_gamma",
                Default::default(),
                DType::F32,
            )?;
            (
                Tensor::stack(&gate_rows, 0)?,
                Tensor::stack(&norm_rows, 0)?,
                pre_gamma,
                Tensor::stack(&scale_rows, 0)?,
            )
        };

        Ok(Some(Self {
            module_idx,
            hash,
            table,
            kv,
            gate,
            lookup_norm,
            pre_gamma,
            hc_scale,
            hidden,
            head_dim,
        }))
    }
}

fn rms_norm_f32(x: &Tensor) -> Result<Tensor> {
    let inv = (x.sqr()?.mean_keepdim(D::Minus1)? + ENGRAM_EPS)?
        .sqrt()?
        .recip()?;
    x.broadcast_mul(&inv)
}

impl PreLayerHook for Hy4FlashEngramLayer {
    fn forward(
        &self,
        streams: &Tensor,
        ctx: &ModelForwardContext<'_>,
        _layer_idx: usize,
    ) -> Result<Tensor> {
        let Some(window) = ctx.token_window() else {
            return Ok(streams.clone());
        };
        let (bs, seq_len, count, hidden) = streams.dims4()?;
        let n_cols = self.hash.n_cols();
        let (ids, valid_vec) = self.hash.hash_window(window, self.module_idx, seq_len)?;
        if ids.len() != bs * seq_len * n_cols {
            inference_tensor::bail!(
                "Hy4-flash Engram token window size mismatch for {bs}x{seq_len} chunk"
            );
        }
        let dev = streams.device();
        let rows = self
            .table
            .gather(&ids, dev)?
            .reshape((bs, seq_len, n_cols, self.head_dim))?;
        let valid =
            Tensor::from_vec(valid_vec, (bs, seq_len, n_cols, 1), &Device::Cpu)?.to_device(dev)?;

        // Per-head RMSNorm + head weight + validity mask
        let r = rms_norm_f32(&rows)?
            .broadcast_mul(&self.lookup_norm)?
            .broadcast_mul(&valid)?
            .reshape((bs, seq_len, n_cols * self.head_dim))?
            .to_dtype(streams.dtype())?;

        let (key, value) = self.kv.forward(&r, count, hidden)?;
        let query = streams.to_dtype(DType::F32)?;

        let scale = (self.hidden as f64).powf(-0.5);
        let dot = (rms_norm_f32(&query)?
            .broadcast_mul(&rms_norm_f32(&key)?)?
            .broadcast_mul(&self.gate)?
            .sum_keepdim(D::Minus1)?
            * scale)?;
        let mag = dot.abs()?.clamp(GATE_FLOOR, f64::INFINITY)?.sqrt()?;
        let signed = dot.lt(0.0f64)?.where_cond(&mag.neg()?, &mag)?;
        let gate = inference_tensor::nn::ops::sigmoid(&signed)?;

        let signal = rms_norm_f32(&value)?.broadcast_mul(&self.pre_gamma)?;
        let combined_scale = gate.broadcast_add(&self.hc_scale)?;
        let mut delta = signal.broadcast_mul(&combined_scale)?;

        // Mask the whole delta when a token has no valid n-gram (e.g. image tokens), since KV bias reaches value.
        let any_valid = valid.squeeze(3)?.sum_keepdim(D::Minus1)?.gt(0.0f64)?;
        let any_valid = any_valid
            .to_dtype(DType::F32)?
            .reshape((bs, seq_len, 1, 1))?;
        delta = delta.broadcast_mul(&any_valid)?;

        (query + delta)?.to_dtype(streams.dtype())
    }

    fn add_residual(&self, uvb: &UnVarBuilder, _layer_idx: usize) {
        let uvb_e = uvb.pp("engram_layer");
        if self.module_idx == 0
            && let Ok(vals) = self
                .hash
                .token_map
                .iter()
                .map(|&v| i32::try_from(v))
                .collect::<std::result::Result<Vec<_>, _>>()
            && let Ok(table) = Tensor::from_vec(vals, (self.hash.token_map.len(),), &Device::Cpu)
        {
            uvb_e.add_tensor("lookup_table", table);
        }
        if let EngramTable::Host(weight) = &self.table {
            uvb_e
                .pp("multi_head_embedding")
                .pp("embedding")
                .add_tensor("weight", weight.clone());
        }
        match &self.kv {
            KvProj::Fused { wkv, bias } => {
                uvb_e.pp("engram_kv").add(wkv);
                uvb_e.add_tensor("engram_kv_b.weight", bias.clone());
            }
            KvProj::Split { keys, value } => {
                for (c, (proj, bias)) in keys.iter().enumerate() {
                    let kp = uvb_e.pp("key_projs").pp(c);
                    kp.add(proj);
                    kp.add_tensor("bias", bias.clone());
                }
                let vp = uvb_e.pp("value_proj");
                vp.add(&value.0);
                vp.add_tensor("bias", value.1.clone());
            }
        }
        uvb_e.add_tensor("engram_gate.weight", self.gate.clone());
        uvb_e.add_tensor("engram_lookup_norm.weight", self.lookup_norm.clone());
        uvb_e.add_tensor("engram_pre_gamma.weight", self.pre_gamma.clone());
        uvb_e.add_tensor("engram_hc_scale.weight", self.hc_scale.clone());
    }

    fn token_window_preceding(&self) -> usize {
        self.hash.preceding()
    }
}

/// Loads the shared `lookup_table` tensor from the first safetensors Engram layer, if not from GGUF.
pub fn load_engram_hash(
    spec: &Hy4FlashEngramSpec,
    vb_model: &ShardedVarBuilder,
) -> Result<Arc<Hy4FlashEngramHash>> {
    let lookup_table = if spec.gguf_token_map.is_some() {
        None
    } else if let Some(&first_layer) = spec.layer_ids.first() {
        let vb_e = vb_model
            .pp("layers")
            .pp(first_layer)
            .pp("engram_layer")
            .set_device(Device::Cpu);
        let t = vb_e.get_unchecked_dtype("lookup_table", DType::I32)?;
        let table = match t.dtype() {
            DType::I32 => t.to_vec1::<i32>()?.into_iter().map(i64::from).collect(),
            DType::I64 => t.to_vec1::<i64>()?,
            other => inference_tensor::bail!(
                "Hy4-flash Engram lookup_table has unsupported dtype {other:?}"
            ),
        };
        Some(table)
    } else {
        None
    };
    Ok(Arc::new(Hy4FlashEngramHash::new(spec, lookup_table)?))
}

/// Parses `engram_layer_head_vocab_sizes` (string keys of 1-based layer ids) into sorted per-module prime lists.
pub fn parse_layer_primes(
    layer_ids_1based: &[usize],
    raw: &HashMap<String, Vec<Vec<u64>>>,
    max_ngram_size: usize,
    heads_per_ngram: usize,
) -> Result<Vec<Vec<u64>>> {
    let expected_groups = max_ngram_size.saturating_sub(1);
    let mut out = Vec::with_capacity(layer_ids_1based.len());
    for &id in layer_ids_1based {
        let Some(groups) = raw.get(&id.to_string()) else {
            inference_tensor::bail!(
                "Hy4-flash engram_layer_head_vocab_sizes missing entry for layer {id}"
            );
        };
        if groups.len() != expected_groups || groups.iter().any(|g| g.len() != heads_per_ngram) {
            inference_tensor::bail!(
                "Hy4-flash engram layer {id}: expected {expected_groups} groups of {heads_per_ngram} primes"
            );
        }
        out.push(groups.iter().flat_map(|g| g.iter().copied()).collect());
    }
    Ok(out)
}
