//! Unified TinyASR weight and config loader for both `.tzf` / `.tzf.gz` runtime bundles
//! and float32 safetensors checkpoints (`config.json` + `tokens.json` + `model[.dequantized].safetensors`).

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};

use flate2::read::GzDecoder;
use inference_tensor::{DType, Device, Error, Result, Tensor, safetensors};

pub const TZF_EXT: &str = "tzf";

/// Files of a float32 TinyASR checkpoint directory.
#[derive(Clone, Debug)]
pub struct TinyAsrFiles {
    pub config: PathBuf,
    pub tokens: PathBuf,
    pub weights: PathBuf,
}

/// Returns `true` when `config` is a TinyASR `config.json`.
pub fn is_tinyasr_config(config: &str) -> bool {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(config) else {
        return false;
    };
    let Some(format) = v.get("format").and_then(|f| f.as_str()) else {
        return false;
    };
    let Some(arch) = v.get("architecture").and_then(|a| a.as_str()) else {
        return false;
    };
    matches!(
        format,
        "TZF1" | "TZF2" | "TZF3" | "TZF4" | "TZF5" | "TZF6" | "TZF7"
    ) && matches!(arch, "zipformer" | "zapformer")
}

/// Returns `true` when `path` has a `.tzf` or `.tzf.gz` filename.
pub fn is_tinyasr_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    name.ends_with(".tzf") || name.ends_with(".tzf.gz")
}

/// How a word is cut into timed units for a language.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Units {
    Word,
    Char,
    Khmer,
}

/// Per-language metadata from the model's config/header.
#[derive(Clone, Debug)]
pub struct LangInfo {
    pub code: String,
    pub full_stop: char,
    pub quotes: Option<(char, char)>,
    pub own: String,
    pub units: Units,
    pub ends: String,
    pub trim: String,
}

impl LangInfo {
    pub fn new(code: &str) -> Self {
        Self {
            code: code.to_string(),
            full_stop: '.',
            quotes: None,
            own: String::new(),
            units: Units::Word,
            ends: String::new(),
            trim: String::new(),
        }
    }
}

/// Loaded TinyASR bundle (config maps, vocab pieces, and flat F32 tensors).
pub struct WeightSource {
    pub cfg: BTreeMap<String, i32>,
    pub text: BTreeMap<String, String>,
    pub pieces: Vec<String>,
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl WeightSource {
    /// Parses a `.tzf` or `.tzf.gz` file.
    pub fn from_tzf_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).map_err(Error::wrap)?;
        if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
            let mut dec = GzDecoder::new(&raw[..]);
            let mut plain = Vec::new();
            dec.read_to_end(&mut plain).map_err(Error::wrap)?;
            Self::from_tzf_bytes(&plain)
        } else {
            Self::from_tzf_bytes(&raw)
        }
    }

    /// Parses uncompressed `.tzf` bytes (`TZF1`..`TZF7`).
    pub fn from_tzf_bytes(b: &[u8]) -> Result<Self> {
        let mut r = SliceReader::new(b);
        let magic = r.bytes(4)?;
        let (v2, v3) = match magic {
            b"TZF1" => (false, false),
            b"TZF2" => (true, false),
            b"TZF3" | b"TZF4" | b"TZF5" | b"TZF6" | b"TZF7" => (true, true),
            _ => {
                return Err(Error::Msg(
                    "not a TinyASR model file (expected TZF1..TZF7)".into(),
                ));
            }
        };

        let mut cfg = BTreeMap::new();
        for _ in 0..r.u32()? {
            let k = r.str()?;
            let v = r.i32()?;
            cfg.insert(k, v);
        }
        let mut text = BTreeMap::new();
        if v3 {
            for _ in 0..r.u32()? {
                let k = r.str()?;
                let v = r.str()?;
                text.insert(k, v);
            }
        }

        let mut tensors = HashMap::new();
        for _ in 0..r.u32()? {
            let k = r.str()?;
            let integer = v2 && r.u8()? == 1;
            let nd = r.u8()? as usize;
            let dims = (0..nd).map(|_| r.u32()).collect::<Result<Vec<usize>>>()?;
            let n = dims
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| Error::Msg("TinyASR tensor shape overflow".into()))?;
            if !integer {
                r.align4()?;
                let raw = r.bytes(
                    n.checked_mul(4)
                        .ok_or_else(|| Error::Msg("TinyASR tensor byte size overflow".into()))?,
                )?;
                let vals: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                tensors.insert(k, (dims, vals));
                continue;
            }
            let bits = r.u8()?;
            let group = r.u32()?;
            let st = r.u8()?;
            if dims.is_empty() || n == 0 || group == 0 {
                return Err(Error::Msg(
                    "TinyASR corrupted quantized tensor header".into(),
                ));
            }
            r.align4()?;
            let rows = dims[0];
            let cols = n / rows;
            let row = cols
                .div_ceil(group)
                .checked_mul(group)
                .ok_or_else(|| Error::Msg("TinyASR quantized row overflow".into()))?;
            let total = rows
                .checked_mul(row)
                .ok_or_else(|| Error::Msg("TinyASR quantized total overflow".into()))?;
            let raw_len = match bits {
                8 => total,
                4 => total.div_ceil(2),
                _ => {
                    return Err(Error::Msg(format!(
                        "TinyASR unsupported integer width: {bits}"
                    )));
                }
            };
            let raw = r.bytes(raw_len)?;
            r.align4()?;
            let ns = total / group;
            let scale_len = ns
                .checked_mul(if st == 1 { 2 } else { 4 })
                .ok_or_else(|| Error::Msg("TinyASR scale size overflow".into()))?;
            let sraw = r.bytes(scale_len)?;
            let scale: Vec<f32> = if st == 1 {
                sraw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                    .collect()
            } else {
                sraw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
            let groups_per_row = row / group;
            let mut vals = Vec::with_capacity(rows * cols);
            for ri in 0..rows {
                for ci in 0..cols {
                    let idx = ri * row + ci;
                    let code = if bits == 8 {
                        raw[idx] as i8
                    } else {
                        let byte = raw[idx / 2];
                        (if idx % 2 == 0 { byte & 15 } else { byte >> 4 }) as i8 - 8
                    };
                    let sc = scale[ri * groups_per_row + ci / group];
                    vals.push(code as f32 * sc);
                }
            }
            tensors.insert(k, (dims, vals));
        }

        let pieces = (0..r.u32()?)
            .map(|_| r.str())
            .collect::<Result<Vec<String>>>()?;

        Ok(Self {
            cfg,
            text,
            pieces,
            tensors,
        })
    }

    /// Loads a float32 safetensors TinyASR checkpoint directory.
    pub fn from_safetensors(files: &TinyAsrFiles) -> Result<Self> {
        let cfg_str = std::fs::read_to_string(&files.config).map_err(Error::wrap)?;
        let cfg_json: serde_json::Value = serde_json::from_str(&cfg_str).map_err(Error::wrap)?;
        let mut cfg = BTreeMap::new();
        if let Some(obj) = cfg_json.get("runtime_config").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(n) = v.as_i64() {
                    cfg.insert(k.clone(), n as i32);
                }
            }
        }
        let mut text = BTreeMap::new();
        if let Some(obj) = cfg_json.get("text_config").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    text.insert(k.clone(), s.to_string());
                }
            }
        }
        if let Some(arch) = cfg_json.get("architecture").and_then(|v| v.as_str()) {
            text.entry("arch".to_string())
                .or_insert_with(|| arch.to_string());
        }

        let tok_str = std::fs::read_to_string(&files.tokens).map_err(Error::wrap)?;
        let pieces: Vec<String> = serde_json::from_str(&tok_str).map_err(Error::wrap)?;

        let loaded = safetensors::load(&files.weights, &Device::Cpu)?;
        let mut tensors = HashMap::with_capacity(loaded.len());
        for (name, tensor) in loaded {
            let dims = tensor.dims().to_vec();
            let flat = tensor
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            tensors.insert(name, (dims, flat));
        }

        Ok(Self {
            cfg,
            text,
            pieces,
            tensors,
        })
    }

    pub fn is_zapformer(&self) -> bool {
        self.text.get("arch").map(String::as_str) == Some("zapformer")
            || self.cfg.get("arch") == Some(&1)
    }

    pub fn c(&self, k: &str, lo: usize, hi: usize) -> Result<usize> {
        let v = *self
            .cfg
            .get(k)
            .ok_or_else(|| Error::Msg(format!("TinyASR missing setting `{k}`")))?;
        usize::try_from(v)
            .ok()
            .filter(|v| (lo..=hi).contains(v))
            .ok_or_else(|| Error::Msg(format!("TinyASR setting `{k}`={v} out of {lo}..={hi}")))
    }

    pub fn has(&self, k: &str) -> bool {
        self.tensors.contains_key(k)
    }

    pub fn take_raw(&mut self, k: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.tensors
            .remove(k)
            .ok_or_else(|| Error::Msg(format!("TinyASR missing tensor `{k}`")))
    }

    pub fn take_vec(&mut self, k: &str, expected: usize) -> Result<Vec<f32>> {
        let (_, v) = self.take_raw(k)?;
        if v.len() != expected {
            return Err(Error::Msg(format!(
                "TinyASR tensor `{k}` has {} elements, expected {expected}",
                v.len()
            )));
        }
        Ok(v)
    }

    pub fn take_scalar(&mut self, k: &str) -> Result<f32> {
        Ok(self.take_vec(k, 1)?[0])
    }

    pub fn take_tensor(&mut self, k: &str, device: &Device) -> Result<Tensor> {
        let (dims, v) = self.take_raw(k)?;
        if dims.is_empty() {
            Tensor::new(v[0], device)
        } else {
            Tensor::from_vec(v, dims, device)
        }
    }

    pub fn take_tensor_shaped(
        &mut self,
        k: &str,
        expected: &[usize],
        device: &Device,
    ) -> Result<Tensor> {
        let (dims, v) = self.take_raw(k)?;
        let n: usize = expected.iter().product();
        if v.len() != n {
            return Err(Error::Msg(format!(
                "TinyASR tensor `{k}` shape {dims:?} ({} elems) does not match {expected:?}",
                v.len()
            )));
        }
        Tensor::from_vec(v, expected, device)
    }

    pub fn parse_langs(&self) -> Result<Vec<LangInfo>> {
        let n = self.c("n_langs", 1, 256)?;
        if self.text.is_empty() || !self.text.contains_key("lang.0") {
            return legacy_langs(self, n);
        }
        let one = |k: usize, key: &str| {
            self.text
                .get(&format!("lang.{k}.{key}"))
                .and_then(|s| s.chars().next())
        };
        (0..n)
            .map(|k| {
                let code = self
                    .text
                    .get(&format!("lang.{k}"))
                    .filter(|c| !c.is_empty())
                    .ok_or_else(|| Error::Msg(format!("TinyASR missing lang.{k}")))?;
                let mut l = LangInfo::new(code);
                l.full_stop = one(k, "full_stop").unwrap_or('.');
                l.quotes = self.text.get(&format!("lang.{k}.quotes")).and_then(|q| {
                    let mut c = q.chars();
                    Some((c.next()?, c.next()?))
                });
                l.own = self
                    .text
                    .get(&format!("lang.{k}.own"))
                    .cloned()
                    .unwrap_or_default();
                if self
                    .cfg
                    .get(&format!("lang.{k}.syllables"))
                    .is_some_and(|&v| v != 0)
                {
                    l.units = Units::Khmer;
                }
                match self
                    .text
                    .get(&format!("lang.{k}.units"))
                    .map(String::as_str)
                {
                    Some("char") => l.units = Units::Char,
                    Some("khmer") => l.units = Units::Khmer,
                    Some("word") | None => {}
                    Some(other) => {
                        return Err(Error::Msg(format!(
                            "TinyASR unknown lang.{k}.units: {other}"
                        )));
                    }
                }
                l.ends = self
                    .text
                    .get(&format!("lang.{k}.ends"))
                    .cloned()
                    .unwrap_or_default();
                l.trim = self
                    .text
                    .get(&format!("lang.{k}.trim"))
                    .cloned()
                    .unwrap_or_default();
                Ok(l)
            })
            .collect()
    }
}

fn legacy_langs(w: &WeightSource, n: usize) -> Result<Vec<LangInfo>> {
    const V2: [&str; 9] = ["en", "ru", "uk", "es", "it", "pt", "uz", "fa", "km"];
    let codes: Vec<&str> = if w.cfg.contains_key("lang.0") {
        (0..n)
            .map(|k| w.c(&format!("lang.{k}"), 0, V2.len() - 1).map(|i| V2[i]))
            .collect::<Result<_>>()?
    } else {
        match n {
            3 => vec!["en", "ru", "uk"],
            4 => vec!["en", "es", "it", "pt"],
            _ => return Err(Error::Msg("TinyASR unknown legacy language set".into())),
        }
    };
    Ok(codes
        .into_iter()
        .map(|c| {
            let mut l = LangInfo::new(c);
            match c {
                "uk" => l.own = "ґҐ".into(),
                "km" => {
                    l.full_stop = '។';
                    l.quotes = Some(('“', '”'));
                    l.units = Units::Khmer;
                }
                _ => {}
            }
            l
        })
        .collect())
}

fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = (
        (h >> 15) as u32,
        ((h >> 10) & 0x1f) as u32,
        (h & 0x3ff) as u32,
    );
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (s << 31) | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

struct SliceReader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> SliceReader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .p
            .checked_add(n)
            .ok_or_else(|| Error::Msg("TinyASR file truncated".into()))?;
        let s = self
            .b
            .get(self.p..end)
            .ok_or_else(|| Error::Msg("TinyASR file truncated".into()))?;
        self.p = end;
        Ok(s)
    }

    fn align4(&mut self) -> Result<()> {
        let pad = (4 - (self.p % 4)) % 4;
        if pad != 0 {
            let _ = self.bytes(pad)?;
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    fn u16(&mut self) -> Result<usize> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]) as usize)
    }

    fn u32(&mut self) -> Result<usize> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }

    fn i32(&mut self) -> Result<i32> {
        let b = self.bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn str(&mut self) -> Result<String> {
        let n = self.u16()?;
        let s = self.bytes(n)?;
        String::from_utf8(s.to_vec())
            .map_err(|_| Error::Msg("TinyASR invalid UTF-8 in model file".into()))
    }
}
