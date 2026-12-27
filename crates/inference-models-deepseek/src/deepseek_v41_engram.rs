//! DeepSeek V4.1's Engram: tables of n-gram embeddings gated into every residual stream, after `inference/engram.py`
//! and the `Engram` of `inference/model.py`. The tables stay in host memory.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use float8::F8E4M3;
use inference_nn::{
    model::TokenWindow,
    utils::{tokenizer::tokenizer_from_file, unvarbuilder::UnVarBuilder},
};
use inference_quant::{
    MappedBlocks, QuantMethod, ShardedVarBuilder, safetensors::MmapedSafetensors,
};
use inference_tensor::{D, DType, Device, Result, Tensor};
use tokenizers::{
    NormalizedString, Normalizer, Tokenizer,
    normalizers::{Lowercase, NFD, NFKC, Replace, Strip, StripAccents, replace::ReplacePattern},
};

use crate::deepseek_v4::{DeepseekV4Config, add_layer};

// each layer's multipliers are drawn from a generator seeded with this times its index
const SEED_STRIDE: u64 = 10_007;
// keeps a token that is one space through the strip
const SPACE_SENTINEL: &str = "\u{e000}";
const GATE_FLOOR: f64 = 1e-6;
const FP8_BLOCK: usize = 32;
const E8M0_BIAS: i32 = 127;
const TOKENIZER_FILE: &str = "tokenizer.json";
const INDEX_FILE: &str = "model.safetensors.index.json";
// of a checkpoint in one file, and what a UQFF keeps as it was
const UNINDEXED_FILES: [&str; 2] = ["model.safetensors", "residual.safetensors"];

/// NumPy's `default_rng(seed)`: PCG64 seeded through `SeedSequence`.
pub(crate) struct Pcg64 {
    state: u128,
    increment: u128,
}

impl Pcg64 {
    const MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    pub(crate) fn new(seed: u64) -> Self {
        const POOL: usize = 4;
        const INIT_A: u32 = 0x43b0_d7e5;
        const MULT_A: u32 = 0x931e_8875;
        const INIT_B: u32 = 0x8b51_f9dd;
        const MULT_B: u32 = 0x58f3_8ded;
        const MIX_L: u32 = 0xca01_f9dd;
        const MIX_R: u32 = 0x4973_f715;
        fn hashed(value: u32, constant: &mut u32, multiplier: u32) -> u32 {
            let value = value ^ *constant;
            *constant = constant.wrapping_mul(multiplier);
            let value = value.wrapping_mul(*constant);
            value ^ (value >> 16)
        }
        #[allow(clippy::cast_possible_truncation)]
        let entropy = [seed as u32, (seed >> 32) as u32, 0, 0];
        let mut constant = INIT_A;
        let mut pool = entropy.map(|word| hashed(word, &mut constant, MULT_A));
        for from in 0..POOL {
            for to in (0..POOL).filter(|&to| to != from) {
                let word = hashed(pool[from], &mut constant, MULT_A);
                let mixed = MIX_L
                    .wrapping_mul(pool[to])
                    .wrapping_sub(MIX_R.wrapping_mul(word));
                pool[to] = mixed ^ (mixed >> 16);
            }
        }
        let mut constant = INIT_B;
        let words: [u32; 8] =
            std::array::from_fn(|i| hashed(pool[i % POOL], &mut constant, MULT_B));
        let word = |i: usize| u128::from(words[2 * i]) | u128::from(words[2 * i + 1]) << 32;
        let mut rng = Self {
            state: 0,
            increment: ((word(2) << 64 | word(3)) << 1) | 1,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(word(0) << 64 | word(1));
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(self.increment);
    }

    #[allow(clippy::cast_possible_truncation)]
    fn next(&mut self) -> u64 {
        self.step();
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }

    /// `integers(0, bound)` for a bound past 32 bits, which NumPy draws with Lemire's method.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn below(&mut self, bound: u64) -> u64 {
        let mut product = u128::from(self.next()) * u128::from(bound);
        if (product as u64) < bound {
            let threshold = bound.wrapping_neg() % bound;
            while (product as u64) < threshold {
                product = u128::from(self.next()) * u128::from(bound);
            }
        }
        (product >> 64) as u64
    }
}

fn is_prime(value: u64) -> bool {
    value == 2
        || (value > 2
            && !value.is_multiple_of(2)
            && (3..)
                .step_by(2)
                .take_while(|d| d * d <= value)
                .all(|d| !value.is_multiple_of(d)))
}

type NormalizeStep = Box<dyn Fn(&mut NormalizedString) -> tokenizers::Result<()>>;

/// A smaller id for every token, shared by those that normalize alike, and how many such ids there are.
pub fn compressed_tokens(tokenizer: &Tokenizer) -> Result<(Vec<u32>, usize)> {
    let failed = |e| inference_tensor::Error::msg(format!("the Engram token map: {e}"));
    let regex = |pattern: &str, with: &str| {
        Replace::new(ReplacePattern::Regex(pattern.into()), with).map_err(failed)
    };
    let steps: [NormalizeStep; 8] = {
        let (blank, only_space) = (regex(r"[ \t\r\n]+", " ")?, regex("^ $", SPACE_SENTINEL)?);
        let restored =
            Replace::new(ReplacePattern::String(SPACE_SENTINEL.into()), " ").map_err(failed)?;
        [
            Box::new(|text| NFKC.normalize(text)),
            Box::new(|text| NFD.normalize(text)),
            Box::new(|text| StripAccents.normalize(text)),
            Box::new(|text| Lowercase.normalize(text)),
            Box::new(move |text| blank.normalize(text)),
            Box::new(move |text| only_space.normalize(text)),
            Box::new(|text| Strip::new(true, true).normalize(text)),
            Box::new(move |text| restored.normalize(text)),
        ]
    };
    let count = u32::try_from(tokenizer.get_vocab_size(true))?;
    let mut ids = HashMap::new();
    let mut map = Vec::with_capacity(count as usize);
    for token in 0..count {
        let text = tokenizer.decode(&[token], false).map_err(failed)?;
        // part of a character: its own spelling in the vocabulary
        let key = if text.contains('\u{fffd}') {
            tokenizer.id_to_token(token).unwrap_or(text)
        } else {
            let mut normalized = NormalizedString::from(text.as_str());
            for step in &steps {
                step(&mut normalized).map_err(failed)?;
            }
            match normalized.get() {
                "" => text,
                normalized => normalized.to_string(),
            }
        };
        let next = u32::try_from(ids.len())?;
        map.push(*ids.entry(key).or_insert(next));
    }
    let compressed = ids.len();
    Ok((map, compressed))
}

/// One layer's constants.
#[derive(Clone, Debug)]
struct LayerHash {
    multipliers: Vec<u64>,
    /// Each head's first row and row count, by n-gram length and then head.
    heads: Vec<(u64, u64)>,
}

/// Which rows of its table each token of a sequence reads, for every Engram layer.
pub struct EngramHash {
    layers: Vec<LayerHash>,
    token_map: Arc<Vec<u32>>,
    pad: u32,
    /// Tokens no n-gram reaches across.
    dead: Option<u32>,
    heads_per_ngram: usize,
}

impl EngramHash {
    pub fn new(cfg: &DeepseekV4Config) -> Result<Self> {
        let Some(engram) = cfg.v41.as_ref().map(|v41| &v41.engram) else {
            inference_tensor::bail!("only DeepSeek V4.1 has Engram tables");
        };
        let map = match (&engram.token_map, &cfg.checkpoint_dir) {
            (Some(map), _) => map.clone(),
            (None, Some(dir)) => {
                let path = Path::new(dir).join(TOKENIZER_FILE);
                let tokenizer = tokenizer_from_file(&path).map_err(|e| {
                    inference_tensor::Error::msg(format!(
                        "the Engram token map comes from {}: {e}",
                        path.display()
                    ))
                })?;
                let (map, compressed) = compressed_tokens(&tokenizer)?;
                if compressed != engram.compressed_vocab_size {
                    inference_tensor::bail!(
                        "the tokenizer has {compressed} distinct normalized tokens and the Engram \
                         tables were trained with {}",
                        engram.compressed_vocab_size
                    );
                }
                map
            }
            (None, None) => {
                inference_tensor::bail!("the Engram token map needs the model's tokenizer")
            }
        };
        let bound = (i64::MAX as u64 / engram.compressed_vocab_size.max(1) as u64 / 2).max(1);
        let ngrams = engram.max_ngram_size - 1;
        let mut taken = HashSet::new();
        let mut layers = Vec::with_capacity(engram.layer_ids.len());
        for (index, &layer) in engram.layer_ids.iter().enumerate() {
            let mut rng = Pcg64::new(SEED_STRIDE * layer as u64);
            let multipliers = (0..engram.max_ngram_size)
                .map(|_| 2 * rng.below(bound) + 1)
                .collect();
            let (mut heads, mut first) = (Vec::with_capacity(ngrams * engram.n_heads), 0);
            for _ in 0..ngrams {
                let mut prime = engram.vocab_size as u64 - 1;
                for _ in 0..engram.n_heads {
                    prime += 1;
                    while !is_prime(prime) || taken.contains(&prime) {
                        prime += 1;
                    }
                    taken.insert(prime);
                    heads.push((first, prime));
                    first += prime;
                }
            }
            if engram.num_embeddings.get(index) != Some(&usize::try_from(first)?) {
                inference_tensor::bail!(
                    "layer {layer}'s Engram heads take {first} rows, its table has {:?}",
                    engram.num_embeddings.get(index)
                );
            }
            layers.push(LayerHash { multipliers, heads });
        }
        let Some(&pad) = map.get(engram.pad_token_id) else {
            inference_tensor::bail!("the Engram pad token is not in the vocabulary");
        };
        Ok(Self {
            layers,
            token_map: Arc::new(map),
            pad,
            dead: engram.image_token_id,
            heads_per_ngram: engram.n_heads,
        })
    }

    /// How many tokens before a chunk its n-grams reach.
    pub fn preceding(&self) -> usize {
        self.layers[0].multipliers.len() - 1
    }

    pub fn heads(&self) -> usize {
        self.layers[0].heads.len()
    }

    /// The rows of Engram layer `layer`'s table for each token of the chunk of `width` that `window` leads to, by row,
    /// token and head; a shorter row's padding reads row 0.
    pub fn rows(&self, window: &TokenWindow, layer: usize, width: usize) -> Result<Vec<u32>> {
        let hash = &self.layers[layer];
        let mut rows = Vec::new();
        for row in &window.rows {
            let end = rows.len() + width * self.heads();
            // none where an n-gram stops
            let tokens = row
                .tokens
                .iter()
                .map(|&token| {
                    let live = Some(token) != self.dead;
                    live.then(|| {
                        self.token_map
                            .get(token as usize)
                            .copied()
                            .unwrap_or(self.pad)
                    })
                })
                .collect::<Vec<_>>();
            for at in row.preceding..tokens.len() {
                let (mut mixed, mut stopped) = (0, false);
                for (back, multiplier) in hash.multipliers.iter().enumerate() {
                    let token = at.checked_sub(back).and_then(|at| tokens[at]);
                    stopped |= token.is_none();
                    let token = token.filter(|_| !stopped).unwrap_or(self.pad);
                    mixed ^= u64::from(token) * multiplier;
                    if back > 0 {
                        let first = (back - 1) * self.heads_per_ngram;
                        for &(start, count) in &hash.heads[first..first + self.heads_per_ngram] {
                            rows.push(u32::try_from(start + mixed % count)?);
                        }
                    }
                }
            }
            if rows.len() > end {
                inference_tensor::bail!("a token window has more tokens than its chunk of {width}");
            }
            rows.resize(end, 0);
        }
        Ok(rows)
    }

    /// 1 for the tokens of the chunk that take part, or none where all do.
    fn live(&self, window: &TokenWindow, width: usize) -> Option<Vec<f32>> {
        let dead = self.dead?;
        let live = window
            .rows
            .iter()
            .flat_map(|row| {
                let chunk = &row.tokens[row.preceding..];
                (0..width).map(|at| f32::from(u8::from(chunk.get(at) != Some(&dead))))
            })
            .collect::<Vec<_>>();
        live.contains(&0.).then_some(live)
    }
}

/// A table's rows, read where they are stored.
enum Table {
    /// The checkpoint's own file: E4M3 rows with an E8M0 scale for each 32 values.
    Mapped {
        weight: MmapedSafetensors,
        scale: MmapedSafetensors,
        prefix: String,
    },
    /// A GGUF's, all layers' tables in one from `first`.
    Blocks { blocks: MappedBlocks, first: u32 },
}

fn checkpoint_file(dir: &Path, tensor: &str) -> Option<PathBuf> {
    let Ok(index) = std::fs::read_to_string(dir.join(INDEX_FILE)) else {
        let mut files = UNINDEXED_FILES.iter().map(|file| dir.join(file));
        return files.find(|file| file.is_file());
    };
    let index = serde_json::from_str::<serde_json::Value>(&index).ok()?;
    Some(dir.join(index["weight_map"][tensor].as_str()?)).filter(|file| file.is_file())
}

impl Table {
    fn load(
        vb: &ShardedVarBuilder,
        dir: Option<&str>,
        rows: usize,
        dim: usize,
        first: usize,
    ) -> Result<Self> {
        if let Some(blocks) = vb
            .weight_source()
            .and_then(|source| source.mapped_blocks(&vb.prefix()))
        {
            if blocks.dims.len() != 2 || blocks.dims[0] < first + rows || blocks.dims[1] != dim {
                inference_tensor::bail!(
                    "an Engram table of {:?}, this layer reads {rows} rows of {dim} from {first}",
                    blocks.dims
                );
            }
            let first = u32::try_from(first)?;
            return Ok(Self::Blocks { blocks, first });
        }
        let prefix = vb.prefix();
        let Some(files) = dir.and_then(|dir| Self::files(Path::new(dir), &prefix)) else {
            inference_tensor::bail!("no file beside the model's config holds `{prefix}.weight`");
        };
        let [weight, scale] = files?;
        let shapes = [
            weight.get(&format!("{prefix}.weight"))?.shape().to_vec(),
            scale.get(&format!("{prefix}.scale"))?.shape().to_vec(),
        ];
        if shapes != [vec![rows, dim], vec![rows, dim / FP8_BLOCK]] {
            inference_tensor::bail!("an Engram table of {shapes:?}, not {rows} rows of {dim}");
        }
        Ok(Self::Mapped {
            weight,
            scale,
            prefix,
        })
    }

    // those of the weight and the scale
    fn files(dir: &Path, prefix: &str) -> Option<Result<[MmapedSafetensors; 2]>> {
        let open = |name: &str| {
            let name = format!("{prefix}.{name}");
            let file = checkpoint_file(dir, &name)?;
            let file = unsafe { MmapedSafetensors::new(file) };
            Some(file).filter(|file| file.as_ref().is_ok_and(|file| file.get(&name).is_ok()))
        };
        let (weight, scale) = (open("weight")?, open("scale")?);
        Some(weight.and_then(|weight| Ok([weight, scale?])))
    }

    /// `[ids, dim]` f32 on the host.
    fn gather(&self, ids: &[u32]) -> Result<Tensor> {
        let values = match self {
            Self::Blocks { blocks, first } => {
                let ids = ids.iter().map(|id| id + first).collect::<Vec<_>>();
                blocks.gather_rows(&ids)?
            }
            Self::Mapped {
                weight,
                scale,
                prefix,
            } => {
                let (weight, scale) = (
                    weight.get(&format!("{prefix}.weight"))?,
                    scale.get(&format!("{prefix}.scale"))?,
                );
                fp8_rows(ids, weight.data(), scale.data(), weight.shape()[1])
            }
        };
        let dim = values.len() / ids.len().max(1);
        Tensor::from_vec(values, (ids.len(), dim), &Device::Cpu)
    }

    fn tensors(&self) -> Result<[Tensor; 2]> {
        match self {
            Self::Mapped {
                weight,
                scale,
                prefix,
            } => Ok([
                weight.load(&format!("{prefix}.weight"), &Device::Cpu, None)?,
                scale.load(&format!("{prefix}.scale"), &Device::Cpu, None)?,
            ]),
            Self::Blocks { .. } => {
                inference_tensor::bail!("a GGUF's Engram tables are not written to a UQFF")
            }
        }
    }
}

fn fp8_rows(ids: &[u32], weight: &[u8], scale: &[u8], dim: usize) -> Vec<f32> {
    let scales = dim / FP8_BLOCK;
    let mut values = Vec::with_capacity(ids.len() * dim);
    for id in ids.iter().map(|&id| id as usize) {
        let row = &weight[id * dim..(id + 1) * dim];
        let scale = &scale[id * scales..(id + 1) * scales];
        for (block, &scale) in row.chunks(FP8_BLOCK).zip(scale) {
            let scale = 2f32.powi(i32::from(scale) - E8M0_BIAS);
            values.extend(block.iter().map(|&x| F8E4M3::from_bits(x).to_f32() * scale));
        }
    }
    values
}

/// What one layer adds to the streams before it runs.
pub(crate) struct Engram {
    index: usize,
    table: Table,
    wkv: Arc<dyn QuantMethod>,
    /// `[streams, hidden]`: the query's weight times the key's.
    gate: Tensor,
    stored_gate: Option<[Tensor; 2]>,
    eps: f64,
}

impl Engram {
    /// `vb` is the layer's `engram` prefix, and `vb_table` the same in host memory.
    pub(crate) fn load(
        cfg: &DeepseekV4Config,
        layer: usize,
        vb: &ShardedVarBuilder,
        vb_table: &ShardedVarBuilder,
    ) -> Result<Option<Self>> {
        let Some(engram) = cfg.v41.as_ref().map(|v41| &v41.engram) else {
            return Ok(None);
        };
        let Some(index) = engram.layer_ids.iter().position(|&id| id == layer) else {
            return Ok(None);
        };
        let first = engram.num_embeddings[..index].iter().sum();
        let table = Table::load(
            &vb_table.pp("embed"),
            cfg.checkpoint_dir.as_deref(),
            engram.num_embeddings[index],
            engram.head_dim,
            first,
        )?;
        let shape = (cfg.hc_mult, cfg.hidden_size);
        let get = |name: &str| vb.get_with_hints_dtype(shape, name, Default::default(), DType::F32);
        // a GGUF keeps the two weights' product
        let (gate, stored_gate) = if vb.contains_tensor("gate") {
            (get("gate")?, None)
        } else {
            let weights = [get("q_weight")?, get("k_weight")?];
            ((&weights[0] * &weights[1])?, Some(weights))
        };
        let width = (engram.max_ngram_size - 1) * engram.n_heads * engram.head_dim;
        Ok(Some(Self {
            index,
            table,
            wkv: inference_quant::linear_no_bias(
                width,
                cfg.hidden_size * (cfg.hc_mult + 1),
                &cfg.quantization_config,
                vb.pp("wkv"),
            )?,
            gate,
            stored_gate,
            eps: cfg.rms_norm_eps,
        }))
    }

    pub(crate) fn add_residual(&self, uvb: &UnVarBuilder, with_projections: bool) {
        if with_projections {
            add_layer(&uvb.pp("wkv"), &self.wkv);
        }
        if let Some([q, k]) = &self.stored_gate {
            uvb.add_tensor("q_weight", q.clone());
            uvb.add_tensor("k_weight", k.clone());
        } else {
            uvb.add_tensor("gate", self.gate.clone());
        }
        match self.table.tensors() {
            Ok([weight, scale]) => {
                uvb.pp("embed").add_tensor("weight", weight);
                uvb.pp("embed").add_tensor("scale", scale);
            }
            Err(error) => tracing::warn!("{error}"),
        }
    }

    /// `streams: [batch, tokens, streams, hidden]` with the chunk's n-grams written in.
    pub(crate) fn forward(
        &self,
        streams: &Tensor,
        hash: &EngramHash,
        window: &TokenWindow,
    ) -> Result<Tensor> {
        let (batch, tokens, count, hidden) = streams.dims4()?;
        let ids = hash.rows(window, self.index, tokens)?;
        if ids.len() != batch * tokens * hash.heads() {
            inference_tensor::bail!("Engram has no token window for a {batch} x {tokens} chunk");
        }
        let embedded = self
            .table
            .gather(&ids)?
            .reshape((batch, tokens, ()))?
            .to_device(streams.device())?
            .to_dtype(streams.dtype())?;
        let kv = self.wkv.forward(&embedded)?.to_dtype(DType::F32)?;
        let key = kv
            .narrow(D::Minus1, 0, count * hidden)?
            .reshape((batch, tokens, count, hidden))?;
        let value = kv.narrow(D::Minus1, count * hidden, hidden)?.unsqueeze(2)?;

        let query = streams.to_dtype(DType::F32)?;
        let inverse_norm = |x: &Tensor| {
            (x.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?
                .sqrt()?
                .recip()
        };
        #[allow(clippy::cast_precision_loss)]
        let scale = (hidden as f64).powf(-0.5);
        let dot = (query.broadcast_mul(&self.gate)? * &key)?.sum_keepdim(D::Minus1)?;
        let dot = ((dot * inverse_norm(&query)?)? * (inverse_norm(&key)? * scale)?)?;
        let root = dot.abs()?.clamp(GATE_FLOOR, f64::INFINITY)?.sqrt()?;
        // the reference's copysign: a zero is positive
        let signed = dot.lt(0f64)?.where_cond(&root.neg()?, &root)?;
        let mut gate = inference_tensor::nn::ops::sigmoid(&signed)?;
        if let Some(live) = hash.live(window, tokens) {
            let live = Tensor::from_vec(live, (batch, tokens, 1, 1), streams.device())?;
            gate = gate.broadcast_mul(&live)?;
        }
        (query + gate.broadcast_mul(&value)?)?.to_dtype(streams.dtype())
    }
}

#[cfg(test)]
mod tests {
    use super::Pcg64;

    // numpy.random.default_rng(seed).integers(0, bound, size=4)
    #[test]
    fn multipliers_are_numpys() {
        for (seed, bound, expected) in [
            (
                10_007,
                46_539_438_283_891,
                [
                    76_632_096_046_245,
                    4_839_876_093_313,
                    35_959_672_319_349,
                    73_987_337_458_391,
                ],
            ),
            (
                20_014,
                72_057_594_037_927_935,
                [
                    118_457_471_727_074_801,
                    57_438_995_613_704_923,
                    35_065_230_140_349_983,
                    110_587_526_576_600_489,
                ],
            ),
        ] {
            let mut rng = Pcg64::new(seed);
            let drawn: [u64; 4] = std::array::from_fn(|_| 2 * rng.below(bound) + 1);
            assert_eq!(drawn, expected);
        }
    }
}
