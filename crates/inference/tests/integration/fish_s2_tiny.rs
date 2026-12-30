//! A tiny Fish Audio S2 Pro in the published layout with the weights the script drew, and the GGUF pair llama.cpp's
//! converter makes of it, against llama.cpp: each part alone and whole utterances with its random numbers
//! (scripts/fish_s2_reference.py regenerates the fixture).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference::{
    AudioInput, AudioResponseFormat, SpeechGenerationRequest, SpeechLoaderType, SpeechModelBuilder,
};
use inference_models_speech::SpeechReference;
use inference_models_speech::fish_s2::{
    CODEC, CONFIG, Decoded, FishS2, FishS2Sampling, Frame, INDEX, Part, TOKENIZER,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::quantized::{
    GgmlDType, QTensor,
    gguf_file::{self, Value as GgufValue},
};
use inference_tensor::{D, DType, Result, Tensor, pickle, safetensors};
use serde_json::{Value, json};

use crate::{
    audio_clips::wav,
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Checks, Weight, clip, drawn, samples_off_by, values},
    speech_report::keeps_its_word,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fish_s2_tiny");
const SHARDS: [&str; 2] = [
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
];
const TEXT_GGUF: &str = "tiny-F32.gguf";
const MMPROJ_GGUF: &str = "mmproj-tiny-F32.gguf";
const SEMANTIC_TOKENS: usize = 4096;
const CODEC_HEAD: usize = 64;
// of the largest value
const CPU_TOL: f32 = 2e-5;
// llama.cpp rounds the decoder's convolutions and what goes into them to F16
const SPEECH_TOL: f32 = 3e-3;
const GPU_TOL: f32 = 1e-2;
// at frame 35 of the longest speech two codes are 2e-5 apart, and change places on CUDA
const GPU_FRAMES: usize = 24;
const CHECKSUM_TOL: f64 = 1e-6;

#[derive(serde::Deserialize)]
struct Clip {
    rate: u32,
    seed: u64,
    text: String,
    segments: Vec<(usize, f32)>,
    codes: Vec<u32>,
}

#[derive(serde::Deserialize)]
pub struct Strides {
    rows: usize,
    logits: usize,
    speech: usize,
}

/// A row for each frame llama.cpp drew and one more: what the backbone left, and the frame it would begin there with the
/// likeliest code.
#[derive(serde::Deserialize)]
pub struct Said {
    text: String,
    seed: u32,
    frames: usize,
    clip: bool,
    len: usize,
    states: Vec<f32>,
    logits: Vec<f32>,
    codes: Vec<u32>,
    rows: Vec<f32>,
    speech: Vec<f32>,
}

#[derive(serde::Deserialize)]
struct Gguf {
    metadata: BTreeMap<String, (String, Value)>,
    tensors: BTreeMap<String, (Vec<usize>, String, f64)>,
}

#[derive(serde::Deserialize)]
struct Golden {
    config: Value,
    weights: Vec<Weight>,
    /// Rows of the embedding and what they are multiplied by.
    loud: Vec<(usize, f32)>,
    codec_weights: Vec<Weight>,
    clip: Clip,
    strides: Strides,
    said: Vec<Said>,
    gguf: [Gguf; 2],
}

/// The 32-bit Mersenne Twister, as C++'s `uniform_real_distribution<double>` reads it.
struct Mersenne {
    state: [u32; Self::LEN],
    at: usize,
}

impl Mersenne {
    const LEN: usize = 624;

    fn new(seed: u32) -> Self {
        let mut state = [seed; Self::LEN];
        for i in 1..Self::LEN {
            let last = state[i - 1];
            state[i] = (last ^ (last >> 30))
                .wrapping_mul(1_812_433_253)
                .wrapping_add(i as u32);
        }
        Self {
            state,
            at: Self::LEN,
        }
    }

    fn next(&mut self) -> u32 {
        if self.at == Self::LEN {
            for i in 0..Self::LEN {
                let y =
                    (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % Self::LEN] & 0x7fff_ffff);
                let twist = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + 397) % Self::LEN] ^ (y >> 1) ^ twist;
            }
            self.at = 0;
        }
        let mut y = self.state[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    fn uniform(&mut self) -> f64 {
        let low = f64::from(self.next());
        (low + f64::from(self.next()) * 2f64.powi(32)) / 2f64.powi(64)
    }
}

fn golden() -> anyhow::Result<Golden> {
    let json = std::fs::read_to_string(Path::new(FIXTURES).join("golden.json"))?;
    Ok(serde_json::from_str(&json)?)
}

/// The fixture's tokenizer with the semantic tokens, which are as many as the published one's.
fn tokenizer() -> anyhow::Result<Value> {
    let json = std::fs::read_to_string(Path::new(FIXTURES).join(TOKENIZER))?;
    let mut tokenizer: Value = serde_json::from_str(&json)?;
    let vocab = tokenizer["model"]["vocab"].as_object();
    let first = vocab.map_or(0, serde_json::Map::len);
    if let Some(added) = tokenizer["added_tokens"].as_array_mut() {
        added.extend((0..SEMANTIC_TOKENS).map(|i| {
            json!({"id": first + i, "content": format!("<|semantic:{i}|>"), "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        }));
    }
    Ok(tokenizer)
}

struct Checkpoint {
    model: HashMap<String, Tensor>,
    codec: HashMap<String, Tensor>,
}

fn checkpoint(golden: &Golden) -> anyhow::Result<Checkpoint> {
    let mut model = drawn(&golden.weights)?;
    let table = "text_model.model.embeddings.weight";
    let rows = model[table].dim(0)?;
    let mut louder = vec![1f32; rows];
    for &(row, by) in &golden.loud {
        louder[row] = by;
    }
    let louder = Tensor::from_vec(louder, (rows, 1), model[table].device())?;
    let louder = model[table].broadcast_mul(&louder)?;
    model.insert(table.to_string(), louder);
    Ok(Checkpoint {
        model,
        codec: drawn(&golden.codec_weights)?,
    })
}

fn write(dir: &Path, golden: &Golden) -> anyhow::Result<()> {
    let Checkpoint { model, codec } = checkpoint(golden)?;
    std::fs::write(dir.join(CONFIG), golden.config.to_string())?;
    std::fs::write(dir.join(TOKENIZER), tokenizer()?.to_string())?;
    let mut map = serde_json::Map::new();
    let mut shards = SHARDS.map(|_| HashMap::new());
    for (name, tensor) in model {
        let shard = usize::from(name.starts_with("audio_decoder"));
        map.insert(name.clone(), SHARDS[shard].into());
        shards[shard].insert(name, tensor);
    }
    for (shard, tensors) in SHARDS.iter().zip(&shards) {
        safetensors::save(tensors, dir.join(shard))?;
    }
    std::fs::write(dir.join(INDEX), json!({"weight_map": map}).to_string())?;
    // what the published file holds beside its weights
    let flags = Tensor::zeros((4, 4), DType::F32, &inference_tensor::Device::Cpu)?;
    let mut entries = codec
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect::<Vec<(&str, &Tensor)>>();
    entries.push(("quantizer.pre_module.causal_mask", &flags));
    entries.push(("quantizer.pre_module.freqs_cis", &flags));
    pickle::write_pth(std::fs::File::create(dir.join(CODEC))?, None, &entries)?;
    Ok(())
}

/// What llama.cpp's converter makes of the checkpoint.
struct Converter {
    codec: HashMap<String, Tensor>,
    out: Vec<(String, Tensor)>,
}

impl Converter {
    fn put(&mut self, name: impl Into<String>, tensor: Tensor) {
        self.out.push((name.into(), tensor));
    }

    fn weight(&self, name: &str) -> Result<Tensor> {
        let folded = |g: &Tensor, v: &Tensor| {
            let norm = v.sqr()?.sum_keepdim((1, 2))?.sqrt()?;
            v.broadcast_mul(g)?.broadcast_div(&norm)
        };
        let form = |g: &str| self.codec.get(&format!("{name}{g}"));
        match (
            form(".weight_g"),
            form(".parametrizations.weight.original0"),
        ) {
            (Some(g), _) => folded(g, &self.codec[&format!("{name}.weight_v")]),
            (_, Some(g)) => folded(
                g,
                &self.codec[&format!("{name}.parametrizations.weight.original1")],
            ),
            _ => Ok(self.codec[&format!("{name}.weight")].clone()),
        }
    }

    fn module(&mut self, gguf: &str, native: &str) -> Result<()> {
        self.put(format!("{gguf}.weight"), self.weight(native)?);
        self.bias(gguf, native);
        Ok(())
    }

    fn bias(&mut self, gguf: &str, native: &str) {
        let bias = self.codec[&format!("{native}.bias")].clone();
        self.put(format!("{gguf}.bias"), bias);
    }

    fn tapped(&mut self, gguf: &str, native: &str, stride: usize) -> Result<()> {
        let native = format!("{native}.conv");
        let weight = self.weight(&native)?;
        let (out, into, kernel) = weight.dims3()?;
        let weight = weight
            .reshape((out, into, kernel / stride, stride))?
            .permute((2, 0, 3, 1))?
            .contiguous()?
            .reshape((kernel / stride, out, stride * into))?;
        self.put(format!("{gguf}.weight"), weight);
        self.bias(gguf, &native);
        Ok(())
    }

    fn snake(&mut self, gguf: &str, native: &str) -> Result<()> {
        let alpha = self.codec[&format!("{native}.alpha")].flatten_all()?;
        self.put(format!("{gguf}.beta"), (&alpha + 1e-9)?.recip()?);
        self.put(format!("{gguf}.alpha"), alpha);
        Ok(())
    }

    fn transformer(&mut self, gguf: &str, first: usize, native: &str, layers: usize) -> Result<()> {
        for i in 0..layers {
            let (gguf, native) = (
                format!("{gguf}{}", first + i),
                format!("{native}.layers.{i}"),
            );
            let parts = self.codec[&format!("{native}.attention.wqkv.weight")].chunk(3, 0)?;
            for (part, rows) in ["q", "k", "v"].iter().zip(parts) {
                let rows = if *part == "v" {
                    rows
                } else {
                    halved(&rows, CODEC_HEAD)?
                };
                self.put(format!("{gguf}.attn_{part}.weight"), rows);
            }
            for (part, name) in [
                ("attn_out", "attention.wo.weight"),
                ("ln1", "attention_norm.weight"),
                ("ls1", "attention_layer_scale.gamma"),
                ("ln2", "ffn_norm.weight"),
                ("ls2", "ffn_layer_scale.gamma"),
                ("ffn_gate", "feed_forward.w1.weight"),
                ("ffn_up", "feed_forward.w3.weight"),
                ("ffn_down", "feed_forward.w2.weight"),
            ] {
                let tensor = self.codec[&format!("{native}.{name}")].clone();
                self.put(format!("{gguf}.{part}.weight"), tensor);
            }
        }
        Ok(())
    }

    fn convnext(&mut self, gguf: &str, native: &str, by_taps: bool) -> Result<()> {
        for (part, name) in [("norm", "norm"), ("pw1", "pwconv1"), ("pw2", "pwconv2")] {
            self.module(&format!("{gguf}.{part}"), &format!("{native}.{name}"))?;
        }
        let gamma = self.codec[&format!("{native}.gamma")].clone();
        self.put(format!("{gguf}.gamma"), gamma);
        let (gguf, native) = (format!("{gguf}.dwconv"), format!("{native}.dwconv.conv"));
        if by_taps {
            let taps = self.weight(&native)?.squeeze(1)?.t()?.contiguous()?;
            self.put(format!("{gguf}.weight"), taps);
            self.bias(&gguf, &native);
            Ok(())
        } else {
            self.module(&gguf, &native)
        }
    }

    fn quantizers(&mut self) -> Result<()> {
        let unit = |rows: &Tensor| rows.broadcast_div(&rows.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?);
        let one = |name: &str| -> Result<[Tensor; 4]> {
            let codes = &self.codec[&format!("{name}.codebook.weight")];
            let out = self.weight(&format!("{name}.out_proj"))?.squeeze(2)?;
            let table = codes
                .matmul(&out.t()?)?
                .broadcast_add(&self.codec[&format!("{name}.out_proj.bias")])?;
            Ok([
                table,
                self.weight(&format!("{name}.in_proj"))?.squeeze(2)?,
                self.codec[&format!("{name}.in_proj.bias")].clone(),
                unit(codes)?,
            ])
        };
        let first = one("quantizer.semantic_quantizer.quantizers.0")?;
        let rest = (0..9)
            .map(|i| one(&format!("quantizer.quantizer.quantizers.{i}")))
            .collect::<Result<Vec<_>>>()?;
        for (part, name) in [
            "a.gen.wav.quant.?.codebook.weight",
            "a.codec.vq.?.in_proj.weight",
            "a.codec.vq.?.in_proj.bias",
            "a.codec.vq.?.codebook.weight",
        ]
        .iter()
        .enumerate()
        {
            let pages = rest.iter().map(|parts| &parts[part]).collect::<Vec<_>>();
            self.put(name.replace('?', "first"), first[part].clone());
            self.put(name.replace('?', "rest"), Tensor::stack(&pages, 0)?);
        }
        Ok(())
    }

    fn codec(&mut self) -> Result<()> {
        self.quantizers()?;
        self.transformer("a.gen.wav.tfm.blk.", 0, "quantizer.post_module", 8)?;
        for i in 0..2 {
            let (gguf, native) = (
                format!("a.gen.wav.up.blk.{i}"),
                format!("quantizer.upsample.{i}"),
            );
            self.module(&format!("{gguf}.conv"), &format!("{native}.0.conv"))?;
            self.convnext(&gguf, &format!("{native}.1"), false)?;
            let (gguf, native) = (
                format!("a.codec.down.blk.{i}"),
                format!("quantizer.downsample.{i}"),
            );
            self.tapped(&format!("{gguf}.conv"), &format!("{native}.0"), 2)?;
            self.convnext(&gguf, &format!("{native}.1"), true)?;
        }
        self.module("a.gen.wav.dac.entry", "decoder.model.0.conv")?;
        self.tapped("a.codec.enc.entry", "encoder.block.0", 1)?;
        for (i, stride) in [2, 4, 8, 8].into_iter().enumerate() {
            let (gguf, native) = (
                format!("a.gen.wav.dac.blk.{i}"),
                format!("decoder.model.{}.block", i + 1),
            );
            self.snake(&format!("{gguf}.snake"), &format!("{native}.0"))?;
            self.module(&format!("{gguf}.conv"), &format!("{native}.1.conv"))?;
            for unit in 0..3 {
                let (gguf, native) = (
                    format!("{gguf}.res.{unit}"),
                    format!("{native}.{}.block", unit + 2),
                );
                self.snake(&format!("{gguf}.act1"), &format!("{native}.0"))?;
                self.module(&format!("{gguf}.conv1"), &format!("{native}.1.conv"))?;
                self.snake(&format!("{gguf}.act2"), &format!("{native}.2"))?;
                self.module(&format!("{gguf}.conv2"), &format!("{native}.3.conv"))?;
            }
            let (gguf, native) = (
                format!("a.codec.enc.blk.{i}"),
                format!("encoder.block.{}.block", i + 1),
            );
            for unit in 0..3 {
                let (gguf, native) = (
                    format!("{gguf}.res.{unit}"),
                    format!("{native}.{unit}.block"),
                );
                self.snake(&format!("{gguf}.act1"), &format!("{native}.0"))?;
                self.tapped(&format!("{gguf}.conv1"), &format!("{native}.1"), 1)?;
                self.snake(&format!("{gguf}.act2"), &format!("{native}.2"))?;
                self.tapped(&format!("{gguf}.conv2"), &format!("{native}.3"), 1)?;
            }
            self.snake(&format!("{gguf}.snake"), &format!("{native}.3"))?;
            self.tapped(&format!("{gguf}.conv"), &format!("{native}.4"), stride)?;
        }
        self.snake("a.gen.wav.dac.post_snake", "decoder.model.5")?;
        self.module("a.gen.wav.dac.post_conv", "decoder.model.6.conv")?;
        self.snake("a.codec.enc.post_snake", "encoder.block.5")?;
        self.tapped("a.codec.enc.post_conv", "encoder.block.6", 1)?;
        self.transformer("a.blk.", 0, "encoder.block.4.block.5", 4)?;
        self.transformer("a.blk.", 4, "quantizer.pre_module", 8)?;
        for (gguf, native) in [
            ("a.gen.wav.tfm.output_norm", "quantizer.post_module.norm"),
            ("a.post_ln", "encoder.block.4.block.5.norm"),
            ("a.codec.pre_norm", "quantizer.pre_module.norm"),
        ] {
            let norm = self.codec[&format!("{native}.weight")].clone();
            self.put(format!("{gguf}.weight"), norm);
        }
        Ok(())
    }
}

/// Rows whose features turn in adjacent pairs, for a rotation in halves.
fn halved(rows: &Tensor, head: usize) -> Result<Tensor> {
    let dims = rows.dims().to_vec();
    rows.reshape((dims[0] / head, head / 2, 2, ()))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape(dims)
}

fn language_model(
    golden: &Golden,
    model: &HashMap<String, Tensor>,
    part: usize,
) -> Result<Vec<(String, Tensor)>> {
    let (config, native, gguf, [attention_norm, output, ffn_norm]) = [
        (
            &golden.config["text_config"],
            "text_model.model",
            "blk",
            ["attn_norm", "attn_output", "ffn_norm"],
        ),
        (
            &golden.config["audio_decoder_config"],
            "audio_decoder",
            "a.gen.code.blk",
            ["ln1", "attn_out", "ln2"],
        ),
    ][part];
    let of = |name: &str| config[name].as_u64().unwrap_or_default() as usize;
    let (head, kv) = (of("head_dim"), of("n_local_heads"));
    let mut out = Vec::new();
    for i in 0..of("n_layer") {
        let get = |name: &str| model.get(&format!("{native}.layers.{i}.{name}.weight"));
        let mut put = |name: &str, tensor| out.push((format!("{gguf}.{i}.{name}.weight"), tensor));
        let fused = &model[&format!("{native}.layers.{i}.attention.wqkv.weight")];
        let q = of("n_head") * head;
        put("attn_q", halved(&fused.narrow(0, 0, q)?, head)?);
        put("attn_k", halved(&fused.narrow(0, q, kv * head)?, head)?);
        put("attn_v", fused.narrow(0, q + kv * head, kv * head)?);
        for (stored, name) in [("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm")] {
            if let Some(norm) = get(&format!("attention.{name}")) {
                put(stored, halved(norm, head)?);
            }
        }
        for (stored, name) in [
            (output, "attention.wo"),
            (attention_norm, "attention_norm"),
            (ffn_norm, "ffn_norm"),
            ("ffn_gate", "feed_forward.w1"),
            ("ffn_up", "feed_forward.w3"),
            ("ffn_down", "feed_forward.w2"),
        ] {
            put(
                stored,
                model[&format!("{native}.layers.{i}.{name}.weight")].clone(),
            );
        }
    }
    Ok(out)
}

fn metadata(gguf: &Gguf) -> anyhow::Result<Vec<(String, GgufValue)>> {
    let mut out = Vec::new();
    for (name, (kind, value)) in &gguf.metadata {
        let value = match kind.as_str() {
            "STRING" => GgufValue::String(value.as_str().unwrap_or_default().to_string()),
            "UINT32" => GgufValue::U32(u32::try_from(value.as_u64().unwrap_or_default())?),
            "FLOAT32" => GgufValue::F32(value.as_f64().unwrap_or_default() as f32),
            "BOOL" => GgufValue::Bool(value.as_bool().unwrap_or_default()),
            _ => anyhow::bail!("`{name}` is of type {kind}"),
        };
        out.push((name.clone(), value));
    }
    Ok(out)
}

/// The tokenizer's arrays, with the names llama.cpp gives the rows past it.
fn tokens(golden: &Golden) -> anyhow::Result<Vec<(String, GgufValue)>> {
    const NORMAL: i32 = 1;
    const CONTROL: i32 = 3;
    const UNUSED: i32 = 5;
    let tokenizer = tokenizer()?;
    let len = golden.gguf[0].tensors["token_embd.weight"].0[0];
    let mut tokens = (0..len)
        .map(|i| (format!("[PAD{i}]"), UNUSED))
        .collect::<Vec<_>>();
    for (token, id) in tokenizer["model"]["vocab"]
        .as_object()
        .into_iter()
        .flatten()
    {
        tokens[id.as_u64().unwrap_or_default() as usize] = (token.clone(), NORMAL);
    }
    for token in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        let content = token["content"].as_str().unwrap_or_default().to_string();
        tokens[token["id"].as_u64().unwrap_or_default() as usize] = (content, CONTROL);
    }
    let merges = tokenizer["model"]["merges"]
        .as_array()
        .into_iter()
        .flatten();
    let strings =
        |all: Vec<String>| GgufValue::Array(all.into_iter().map(GgufValue::String).collect());
    let types = tokens
        .iter()
        .map(|(_, kind)| GgufValue::I32(*kind))
        .collect();
    Ok(vec![
        ("tokenizer.ggml.token_type".into(), GgufValue::Array(types)),
        (
            "tokenizer.ggml.tokens".into(),
            strings(tokens.into_iter().map(|(token, _)| token).collect()),
        ),
        (
            "tokenizer.ggml.merges".into(),
            strings(
                merges
                    .map(|m| m.as_str().unwrap_or_default().to_string())
                    .collect(),
            ),
        ),
    ])
}

fn checksum(tensor: &Tensor) -> anyhow::Result<(f64, f64)> {
    let values = values(tensor)?;
    let places = values.iter().zip(0u32..);
    let terms = places.map(|(&x, i)| f64::from(x) * f64::from(1 + i % 251));
    Ok(terms.fold((0.0, 0.0), |(sum, size), x| (sum + x, size + x.abs())))
}

/// Writes the pair, each tensor held to the shape and checksum of llama.cpp's.
fn write_ggufs(dir: &Path, golden: &Golden) -> anyhow::Result<[PathBuf; 2]> {
    let Checkpoint { model, codec } = checkpoint(golden)?;
    let mut text = language_model(golden, &model, 0)?;
    let embeddings = &model["text_model.model.embeddings.weight"];
    text.push(("token_embd.weight".into(), embeddings.clone()));
    text.push((
        "output_norm.weight".into(),
        model["text_model.model.norm.weight"].clone(),
    ));

    let mut converter = Converter {
        codec,
        out: language_model(golden, &model, 1)?,
    };
    converter.codec()?;
    let first = golden.config["semantic_start_token_id"]
        .as_u64()
        .unwrap_or_default() as usize;
    let audio = |name: &str| model[&format!("audio_decoder.{name}.weight")].clone();
    let width = embeddings.dim(1)?;
    for (name, tensor) in [
        ("out_embd", embeddings.narrow(0, first, SEMANTIC_TOKENS)?),
        (
            "embd",
            audio("codebook_embeddings").reshape((10, SEMANTIC_TOKENS, width))?,
        ),
        ("tok_embd", audio("embeddings")),
        ("head", audio("output").narrow(0, 0, 1024)?),
        ("output_norm", audio("norm")),
    ] {
        converter.put(format!("a.gen.code.{name}.weight"), tensor);
    }

    let paths = [dir.join(TEXT_GGUF), dir.join(MMPROJ_GGUF)];
    for ((path, tensors), theirs) in paths.iter().zip([text, converter.out]).zip(&golden.gguf) {
        assert_eq!(tensors.len(), theirs.tensors.len());
        let mut stored = Vec::new();
        for (name, tensor) in tensors {
            let (shape, kind, sum) = &theirs.tensors[&name];
            assert_eq!(tensor.dims(), shape, "{name}");
            let kind = match kind.as_str() {
                "F16" => GgmlDType::F16,
                _ => GgmlDType::F32,
            };
            let tensor = QTensor::quantize(&tensor, kind)?;
            let (ours, size) = checksum(&tensor.dequantize(&inference_tensor::Device::Cpu)?)?;
            assert!(
                (ours - sum).abs() <= size * CHECKSUM_TOL + 1e-3,
                "{name}: {ours} for {sum}"
            );
            stored.push((name, tensor));
        }
        let mut metadata = metadata(theirs)?;
        if path.ends_with(TEXT_GGUF) {
            metadata.extend(tokens(golden)?);
        }
        gguf_file::write(
            &mut std::fs::File::create(path)?,
            &metadata
                .iter()
                .map(|(name, value)| (name.as_str(), value))
                .collect::<Vec<_>>(),
            &stored
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor))
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(paths)
}

fn heard(golden: &Clip) -> Arc<SpeechReference> {
    Arc::new(SpeechReference {
        pcm: clip(&golden.segments, golden.seed),
        sample_rate: golden.rate,
        text: Some(golden.text.clone()),
    })
}

/// What every text llama.cpp spoke shares.
pub struct Setting<'a> {
    pub clip: Arc<SpeechReference>,
    pub codes: &'a [u32],
    pub strides: &'a Strides,
}

/// Speaks as llama.cpp did with its random numbers, then compares what each frame was drawn from; returns the frames.
/// A GPU is given the CPU's `frames` to follow, since its rounding ends up choosing another code in a long speech.
pub fn say(
    model: &FishS2,
    said: &Said,
    setting: &Setting,
    frames: Option<&[Frame]>,
    checks: &mut Checks,
) -> anyhow::Result<Vec<Frame>> {
    let strides = setting.strides;
    let part = |name: &str| format!("{:.20} {name}", said.text);
    let codes = said.clip.then(|| model.heard(&setting.clip)).transpose()?;
    if let Some(codes) = &codes {
        checks.off(
            "codes of the clip",
            unlike(&codes.concat(), setting.codes),
            0.0,
        );
    }
    let clip = codes.map(|codes| (setting.clip.text.as_deref().unwrap_or_default(), codes));
    let parts = model.prompt(&said.text, clip)?;
    let mut twister = Mersenne::new(said.seed);
    let sampling = FishS2Sampling::default();
    let drawn = model.spoken(&parts, said.frames, &sampling, &mut || twister.uniform())?;
    if let Some(frames) = frames {
        let begun = |frames: &[Frame]| frames[..frames.len().min(GPU_FRAMES)].concat();
        let off = unlike(&begun(&drawn), &begun(frames));
        checks.off(&part("own frames"), off, 0.0);
    }
    let frames = frames.map_or(drawn, <[Frame]>::to_vec);
    let samples = model.decoder().decode(&frames)?;
    let off = if samples.len() == said.len {
        samples_off_by(&samples, strides.speech, &said.speech)?
    } else {
        f32::INFINITY
    };
    checks.off(&part("speech"), off, checks.tol.max(SPEECH_TOL));

    let speaker = model.speaker();
    let mut cache = speaker.cache();
    let mut thought = speaker.read(&parts, &mut cache)?;
    let (mut states, mut logits, mut rows, mut rest) = (vec![], vec![], vec![], vec![]);
    let codebooks = frames[0].len();
    let theirs = said.codes.chunks(codebooks).map(<[u32]>::to_vec);
    let theirs = theirs.collect::<Vec<Frame>>();
    for (i, theirs) in theirs.iter().enumerate() {
        states.extend(values(&thought.hidden)?);
        logits.extend_from_slice(&thought.logits);
        let drawn = speaker.draw(&thought.hidden, theirs[0])?;
        rest.push(theirs[0]);
        rest.extend(drawn.rest.to_vec1::<u32>()?);
        rows.extend(values(&drawn.row)?);
        if let Some(frame) = frames.get(i) {
            let spoken = Part::Speech(vec![frame.clone()]);
            thought = speaker.read(&[spoken], &mut cache)?;
        }
    }
    checks.off(&part("frames"), unlike(&rest, &said.codes), 0.0);
    checks.values(&part("states"), &states, strides.rows, &said.states)?;
    checks.values(&part("logits"), &logits, strides.logits, &said.logits)?;
    checks.values(&part("rows"), &rows, strides.rows, &said.rows)?;
    Ok(frames)
}

fn unlike(ours: &[u32], theirs: &[u32]) -> f32 {
    let pairs = ours.iter().zip(theirs);
    (pairs.filter(|(a, b)| a != b).count() + ours.len().abs_diff(theirs.len())) as f32
}

#[test]
fn each_part_and_the_whole_match_llama_cpp() -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    let dir = tempfile::tempdir()?;
    write(dir.path(), &golden)?;
    let [text, mmproj] = write_ggufs(dir.path(), &golden)?;
    let shards = SHARDS.map(|shard| dir.path().join(shard));
    let setting = Setting {
        clip: heard(&golden.clip),
        codes: &golden.clip.codes,
        strides: &golden.strides,
    };
    let mut failures = Vec::new();
    let mut spoken: Vec<Vec<Frame>> = Vec::new();
    for device in devices() {
        let published = FishS2::load(dir.path(), &shards, DType::F32, &device)?;
        let converted = FishS2::load_gguf(&text, &mmproj, DType::F32, &device)?;
        for (form, model) in [("published", published), ("GGUF", converted)] {
            let mut checks = Checks {
                device: format!("{device:?} {form}"),
                tol: if device.is_cpu() { CPU_TOL } else { GPU_TOL },
                failures: Vec::new(),
            };
            for (i, said) in golden.said.iter().enumerate() {
                let followed = (!device.is_cpu()).then(|| &*spoken[i]);
                let frames = say(&model, said, &setting, followed, &mut checks)?;
                if spoken.len() == i {
                    spoken.push(frames);
                }
            }
            failures.extend(checks.failures);

            // pieces carry on where the ones before them stopped
            let codes = (0..70u32).map(|i| (0..10).map(|g| (i * 37 + g * 101) % 1024).collect());
            let codes = codes.collect::<Vec<Frame>>();
            let whole = model.decoder().step(&codes, &mut Decoded::default())?;
            let mut past = Decoded::default();
            let mut pieces = Vec::new();
            for some in [&codes[..1], &codes[1..4], &codes[4..]] {
                pieces.extend(model.decoder().step(some, &mut past)?);
            }
            let off = samples_off_by(&pieces, 1, &whole)?;
            assert!(off < GPU_TOL, "{device:?} {form}: pieces off by {off}");
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

fn encoded(clip: &SpeechReference) -> String {
    let clip = AudioInput {
        samples: clip.pcm.clone(),
        sample_rate: clip.sample_rate,
        channels: 1,
    };
    BASE64_STANDARD.encode(wav(&clip))
}

#[tokio::test]
async fn it_is_detected_and_speaks_through_the_engine() -> anyhow::Result<()> {
    let golden = golden()?;
    let (dir, ggufs) = (tempfile::tempdir()?, tempfile::tempdir()?);
    write(dir.path(), &golden)?;
    write_ggufs(ggufs.path(), &golden)?;
    let detected = SpeechLoaderType::auto_detect_from_config(&golden.config.to_string());
    assert_eq!(detected, Some(SpeechLoaderType::FishS2));
    let request = || SpeechGenerationRequest {
        seed: Some(1),
        ..SpeechGenerationRequest::new("The tide.", AudioResponseFormat::Pcm)
    };
    let clip = heard(&golden.clip);
    let (audio, text) = (Some(encoded(&clip)), Some(golden.clip.text.clone()));
    let mut spoken = Vec::new();
    for dir in [dir.path(), ggufs.path()] {
        let model = SpeechModelBuilder::new(dir.to_string_lossy(), SpeechLoaderType::FishS2)
            .with_force_cpu()
            .build()
            .await?;
        let plain = model.generate_speech(request()).await?;
        assert_eq!(plain.bytes, model.generate_speech(request()).await?.bytes);
        keeps_its_word(&model, request()).await?;
        let cloned = SpeechGenerationRequest {
            reference_audio: audio.clone(),
            ..request()
        };
        let told = SpeechGenerationRequest {
            reference_text: text.clone(),
            ..cloned.clone()
        };
        let cloned = model.generate_speech(cloned).await?;
        let told = model.generate_speech(told).await?;
        assert_ne!(plain.bytes, cloned.bytes);
        assert_ne!(cloned.bytes, told.bytes);
        spoken.push([plain.bytes.len(), cloned.bytes.len(), told.bytes.len()]);
        for (request, message) in [
            (
                SpeechGenerationRequest {
                    language: Some("en".into()),
                    ..request()
                },
                "`language`",
            ),
            (
                SpeechGenerationRequest {
                    speed: Some(2.0),
                    ..request()
                },
                "`speed`",
            ),
            (
                SpeechGenerationRequest {
                    instructions: Some("slowly".into()),
                    ..request()
                },
                "takes no `instructions`",
            ),
        ] {
            let refused = model.generate_speech(request).await;
            let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
            assert!(refused.contains(message), "{refused}");
        }
    }
    assert_eq!(spoken[0], spoken[1]);
    Ok(())
}
