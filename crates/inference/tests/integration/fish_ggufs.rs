//! What the tests of Fish Audio's speech models share: the codec as llama.cpp's converter stores it, the GGUFs held to the
//! converter's, and its random numbers.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference::AudioInput;
use inference_models_speech::SpeechReference;
use inference_models_speech::fish_s2::TOKENIZER;
use inference_tensor::quantized::{
    GgmlDType, QTensor,
    gguf_file::{self, Value as GgufValue},
};
use inference_tensor::{D, Device, Result, Tensor};
use serde_json::{Value, json};

use crate::{
    audio_clips::wav,
    speech_drawn::{clip, values},
};

pub const SEMANTIC_TOKENS: usize = 4096;
const CODEC_HEAD: usize = 64;
const CHECKSUM_TOL: f64 = 1e-6;

#[derive(serde::Deserialize)]
pub struct Clip {
    pub rate: u32,
    pub seed: u64,
    pub text: String,
    pub segments: Vec<(usize, f32)>,
    pub codes: Vec<u32>,
}

#[derive(serde::Deserialize)]
pub struct Gguf {
    pub metadata: BTreeMap<String, (String, Value)>,
    pub tensors: BTreeMap<String, (Vec<usize>, String, f64)>,
}

/// The 32-bit Mersenne Twister, as C++'s `uniform_real_distribution` reads it.
pub struct Mersenne {
    state: [u32; Self::LEN],
    at: usize,
}

impl Mersenne {
    const LEN: usize = 624;

    pub fn new(seed: u32) -> Self {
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

    pub fn uniform(&mut self) -> f64 {
        let low = f64::from(self.next());
        (low + f64::from(self.next()) * 2f64.powi(32)) / 2f64.powi(64)
    }

    /// The distribution of a `float`.
    pub fn uniform_f32(&mut self) -> f64 {
        let low = self.next() as f32 / 2f32.powi(32);
        f64::from(low.min(1f32.next_down()))
    }
}

/// A fixture's tokenizer with the semantic tokens, which are as many as the published one's.
pub fn tokenizer(fixtures: &str) -> anyhow::Result<Value> {
    let json = std::fs::read_to_string(Path::new(fixtures).join(TOKENIZER))?;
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

/// What llama.cpp's converter makes of the codec.
pub struct Converter {
    codec: HashMap<String, Tensor>,
    pub out: Vec<(String, Tensor)>,
}

impl Converter {
    /// `out` are the tensors it has besides the codec's.
    pub fn new(codec: HashMap<String, Tensor>, out: Vec<(String, Tensor)>) -> Self {
        Self { codec, out }
    }

    pub fn put(&mut self, name: impl Into<String>, tensor: Tensor) {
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

    pub fn codec(&mut self) -> Result<()> {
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
pub fn halved(rows: &Tensor, head: usize) -> Result<Tensor> {
    let dims = rows.dims().to_vec();
    rows.reshape((dims[0] / head, head / 2, 2, ()))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape(dims)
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

fn checksum(tensor: &Tensor) -> anyhow::Result<(f64, f64)> {
    let values = values(tensor)?;
    let places = values.iter().zip(0u32..);
    let terms = places.map(|(&x, i)| f64::from(x) * f64::from(1 + i % 251));
    Ok(terms.fold((0.0, 0.0), |(sum, size), x| (sum + x, size + x.abs())))
}

/// Writes `tensors` with the metadata of `theirs`, each held to the shape and checksum of llama.cpp's.
pub fn write_gguf(
    path: &Path,
    theirs: &Gguf,
    tensors: Vec<(String, Tensor)>,
    more: Vec<(String, GgufValue)>,
) -> anyhow::Result<()> {
    assert_eq!(tensors.len(), theirs.tensors.len());
    let mut stored = Vec::new();
    for (name, tensor) in tensors {
        let kind = match theirs.tensors[&name].1.as_str() {
            "F16" => GgmlDType::F16,
            _ => GgmlDType::F32,
        };
        let tensor = QTensor::quantize(&tensor, kind)?;
        theirs.check(&name, &tensor.dequantize(&Device::Cpu)?)?;
        stored.push((name, tensor));
    }
    let mut metadata = metadata(theirs)?;
    metadata.extend(more);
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
    Ok(())
}

impl Gguf {
    /// Holds a tensor to llama.cpp's.
    pub fn check(&self, name: &str, tensor: &Tensor) -> anyhow::Result<()> {
        let (shape, _, sum) = &self.tensors[name];
        assert_eq!(tensor.dims(), shape, "{name}");
        let (ours, size) = checksum(tensor)?;
        assert!(
            (ours - sum).abs() <= size * CHECKSUM_TOL + 1e-3,
            "{name}: {ours} for {sum}"
        );
        Ok(())
    }
}

pub fn heard(golden: &Clip) -> Arc<SpeechReference> {
    Arc::new(SpeechReference {
        pcm: clip(&golden.segments, golden.seed),
        sample_rate: golden.rate,
        text: Some(golden.text.clone()),
    })
}

pub fn unlike(ours: &[u32], theirs: &[u32]) -> f32 {
    let pairs = ours.iter().zip(theirs);
    (pairs.filter(|(a, b)| a != b).count() + ours.len().abs_diff(theirs.len())) as f32
}

pub fn encoded(clip: &SpeechReference) -> String {
    let clip = AudioInput {
        samples: clip.pcm.clone(),
        sample_rate: clip.sample_rate,
        channels: 1,
    };
    BASE64_STANDARD.encode(wav(&clip))
}
