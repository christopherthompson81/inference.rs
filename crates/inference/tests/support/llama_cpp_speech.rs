//! Lays tiny speech checkpoints out as llama.cpp's converters do: a language model's GGUF and an mmproj.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file, gguf_file::Value};
use inference_tensor::{DType, Device, Tensor, safetensors};

pub type Tensors = BTreeMap<String, Tensor>;
pub type Metadata = Vec<(String, Value)>;

pub const NORMAL: i32 = 1;
pub const CONTROL: i32 = 3;
pub const USER_DEFINED: i32 = 4;
pub const UNUSED: i32 = 5;

pub fn read(path: &Path) -> anyhow::Result<Tensors> {
    let tensors = safetensors::load(path, &Device::Cpu)?.into_iter();
    tensors
        .map(|(name, tensor)| Ok((name, tensor.to_dtype(DType::F32)?)))
        .collect()
}

pub fn write(path: &Path, metadata: &Metadata, tensors: &Tensors) -> anyhow::Result<PathBuf> {
    let stored = tensors
        .iter()
        .map(|(name, tensor)| {
            let tensor = tensor.contiguous()?;
            Ok((name.as_str(), QTensor::quantize(&tensor, GgmlDType::F32)?))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let stored = stored.iter().map(|(n, t)| (*n, t)).collect::<Vec<_>>();
    let metadata = metadata.iter().map(|(k, v)| (k.as_str(), v));
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    gguf_file::write(&mut out, &metadata.collect::<Vec<_>>(), &stored)?;
    Ok(path.to_path_buf())
}

pub fn texts(texts: impl IntoIterator<Item = String>) -> Value {
    Value::Array(texts.into_iter().map(Value::String).collect())
}

pub fn text(key: &str, value: &str) -> (String, Value) {
    (key.to_string(), Value::String(value.to_string()))
}

pub fn number(key: &str, value: usize) -> (String, Value) {
    let value = u32::try_from(value).expect("a small number");
    (key.to_string(), Value::U32(value))
}

pub fn vocabulary(tokens: Vec<(String, i32)>, merges: Vec<String>) -> Metadata {
    let (tokens, types): (Vec<_>, Vec<_>) = tokens.into_iter().unzip();
    let types = types.into_iter().map(Value::I32).collect();
    vec![
        text("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.tokens".into(), texts(tokens)),
        ("tokenizer.ggml.token_type".into(), Value::Array(types)),
        ("tokenizer.ggml.merges".into(), texts(merges)),
    ]
}

/// The weights with their norms folded in, under either of torch's names for them.
pub fn folded(tensors: Tensors) -> anyhow::Result<Tensors> {
    const NAMES: [(&str, &str); 2] = [
        ("weight_g", "weight_v"),
        (
            "parametrizations.weight.original0",
            "parametrizations.weight.original1",
        ),
    ];
    let mut out = Tensors::new();
    'next: for (name, tensor) in &tensors {
        for (size, direction) in NAMES {
            if name.ends_with(direction) {
                continue 'next;
            }
            if let Some(module) = name.strip_suffix(size) {
                let v = &tensors[&format!("{module}{direction}")];
                let norm = v.sqr()?.sum_keepdim((1, 2))?.sqrt()?;
                let weight = v.broadcast_mul(tensor)?.broadcast_div(&norm)?;
                out.insert(format!("{module}weight"), weight);
                continue 'next;
            }
        }
        out.insert(name.clone(), tensor.clone());
    }
    Ok(out)
}

/// `name` with the first of `prefixes` it starts with replaced.
pub fn renamed(name: &str, prefixes: &[(&str, &str)]) -> Option<String> {
    let mut prefixes = prefixes.iter();
    prefixes.find_map(|(from, to)| Some(format!("{to}{}", name.strip_prefix(from)?)))
}

/// The letters GPT-2 writes the bytes of `text` in.
pub fn byte_letters(text: &str) -> String {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    let letter = |byte: u8| {
        if printable(byte) {
            return char::from(byte);
        }
        let before = (0..byte).filter(|b| !printable(*b)).count();
        char::from_u32(0x100 + u32::try_from(before).unwrap()).unwrap()
    };
    text.bytes().map(letter).collect()
}
