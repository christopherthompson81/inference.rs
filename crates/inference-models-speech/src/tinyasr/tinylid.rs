//! TinyLID (`TelegramMessenger/TinyASR` `models/tinylid.bin.gz`): 78-language spoken language
//! identification using a 4-bit Whisper-tiny encoder + attention pooling + linear head,
//! running on `inference_tensor::Tensor` (CPU, CUDA, Metal, Vulkan).

use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;
use inference_tensor::{DType, Device, Error, Result, Tensor, nn::ops};

use crate::voxlingua::{Language, LanguageIdentification, LanguageProbability};

pub const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const N_BINS: usize = N_FFT / 2 + 1;
const MAX_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
const MAX_POS: usize = MAX_SAMPLES / HOP / 2;

/// How the clip is fed to the TinyLID encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LidMode {
    /// Only the real audio (rounded up to 20 ms). Much faster on short clips.
    Fast,
    /// Zero-pad to 30 s exactly as in training.
    Exact,
}

/// Returns `true` when `path` is a `.bin` / `.bin.gz` TinyLID file (`TLID` v1 magic).
pub fn is_tinylid_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if !(name.ends_with(".bin") || name.ends_with(".bin.gz")) {
        return false;
    }
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = [0u8; 8];
    let Ok(n) = f.read(&mut head) else {
        return false;
    };
    if n >= 4 && &head[..4] == b"TLID" {
        return true;
    }
    if n >= 2 && head[0] == 0x1f && head[1] == 0x8b {
        let Ok(f) = std::fs::File::open(path) else {
            return false;
        };
        let mut dec = GzDecoder::new(f);
        let mut magic = [0u8; 4];
        return dec.read_exact(&mut magic).is_ok() && &magic == b"TLID";
    }
    false
}

struct Dense {
    w_t: Tensor,
    b: Option<Tensor>,
}

impl Dense {
    fn from_row_major(
        vals: Vec<f32>,
        rows: usize,
        cols: usize,
        bias: Option<Vec<f32>>,
        device: &Device,
    ) -> Result<Self> {
        let w_t = Tensor::from_vec(vals, (rows, cols), device)?
            .t()?
            .contiguous()?;
        let b = match bias {
            Some(bv) => Some(Tensor::from_vec(bv, (rows,), device)?),
            None => None,
        };
        Ok(Self { w_t, b })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.matmul(&self.w_t)?;
        match &self.b {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

struct Ln {
    w: Tensor,
    b: Tensor,
}

impl Ln {
    fn new(w: Vec<f32>, b: Vec<f32>, device: &Device) -> Result<Self> {
        let d = w.len();
        Ok(Self {
            w: Tensor::from_vec(w, (d,), device)?,
            b: Tensor::from_vec(b, (d,), device)?,
        })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        ops::layer_norm(x, &self.w, &self.b, 1e-5)
    }
}

struct Layer {
    ln1: Ln,
    qkv: Dense, // (3d, d) with 1/sqrt(dh) baked into Q
    o: Dense,
    ln2: Ln,
    fc1: Dense,
    fc2: Dense,
}

/// Loaded TinyLID spoken language identifier.
pub struct TinyLid {
    n_mels: usize,
    d: usize,
    heads: usize,
    langs: Vec<String>,
    sisters: Vec<Vec<usize>>,
    mel_filters_t: Tensor, // (N_BINS, n_mels)
    fft: Fft400,
    pos: Tensor, // (MAX_POS, d)
    conv1_w: Tensor,
    conv1_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    layers: Vec<Layer>,
    ln_out: Ln,
    pool_w: Tensor, // (d, 1)
    pool_b: f64,
    norm: Ln,
    head: Dense,
    device: Device,
}

impl TinyLid {
    /// Loads a `.bin` or `.bin.gz` TinyLID model onto `device`.
    pub fn load_file(path: &Path, device: &Device) -> Result<Self> {
        let raw = std::fs::read(path).map_err(Error::wrap)?;
        if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
            let mut dec = GzDecoder::new(&raw[..]);
            let mut plain = Vec::new();
            dec.read_to_end(&mut plain).map_err(Error::wrap)?;
            Self::from_bytes(&plain, device)
        } else {
            Self::from_bytes(&raw, device)
        }
    }

    /// Parses uncompressed `TLID` v1 model bytes onto `device`.
    pub fn from_bytes(buf: &[u8], device: &Device) -> Result<Self> {
        let mut r = Reader { buf, pos: 0 };
        if r.take(4)? != b"TLID" || r.u32()? != 1 {
            return Err(Error::Msg("not a TinyLID v1 model file".into()));
        }
        let (n_mels, d, heads, n_layers, n_langs) =
            (r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        if heads == 0
            || !d.is_multiple_of(heads)
            || !d.is_multiple_of(2)
            || n_layers > 64
            || !(1..=1024).contains(&n_mels)
            || d > 8192
            || n_langs > 4096
        {
            return Err(Error::Msg("invalid TinyLID header".into()));
        }
        let ffn: Vec<usize> = (0..n_layers).map(|_| r.u32()).collect::<Result<_>>()?;
        if ffn.iter().any(|&f| f > 65536) {
            return Err(Error::Msg("invalid TinyLID FFN size".into()));
        }

        let mut langs = Vec::with_capacity(n_langs);
        let mut sister_names = Vec::with_capacity(n_langs);
        for _ in 0..n_langs {
            let len = r.u8()? as usize;
            let raw = String::from_utf8(r.take(len)?.to_vec())
                .map_err(|_| Error::Msg("TinyLID invalid language code".into()))?;
            let (code, rest) = raw.split_once('\0').unwrap_or((&raw, ""));
            langs.push(renamed(code).to_string());
            sister_names.push(
                rest.split(',')
                    .filter(|c| !c.is_empty())
                    .map(|c| renamed(c).to_string())
                    .collect::<Vec<_>>(),
            );
        }
        let sisters = resolve_sisters(&langs, &sister_names);

        let mel_filters_t = Tensor::from_vec(r.f32s(n_mels * N_BINS)?, (n_mels, N_BINS), device)?
            .t()?
            .contiguous()?;

        let conv1_w = Tensor::from_vec(r.mat(d, n_mels * 3)?, (d, n_mels, 3), device)?;
        let conv1_b = Tensor::from_vec(r.vec(d)?, (1, d, 1), device)?;
        let conv2_w = Tensor::from_vec(r.mat(d, d * 3)?, (d, d, 3), device)?;
        let conv2_b = Tensor::from_vec(r.vec(d)?, (1, d, 1), device)?;

        let q_scale = 1.0 / ((d / heads) as f32).sqrt();
        let mut layers = Vec::with_capacity(n_layers);
        for &f in &ffn {
            let ln1 = Ln::new(r.vec(d)?, r.vec(d)?, device)?;
            let mut qw = r.mat(d, d)?;
            let qb = r.vec(d)?;
            let kw = r.mat(d, d)?;
            let vw = r.mat(d, d)?;
            let vb = r.vec(d)?;
            for v in &mut qw {
                *v *= q_scale;
            }
            let mut qkv_w = Vec::with_capacity(3 * d * d);
            qkv_w.extend_from_slice(&qw);
            qkv_w.extend_from_slice(&kw);
            qkv_w.extend_from_slice(&vw);
            let mut qkv_b = vec![0.0f32; 3 * d];
            for i in 0..d {
                qkv_b[i] = qb[i] * q_scale;
            }
            qkv_b[2 * d..].copy_from_slice(&vb);
            let qkv = Dense::from_row_major(qkv_w, 3 * d, d, Some(qkv_b), device)?;
            let o = Dense::from_row_major(r.mat(d, d)?, d, d, Some(r.vec(d)?), device)?;
            let ln2 = Ln::new(r.vec(d)?, r.vec(d)?, device)?;
            let fc1 = Dense::from_row_major(r.mat(f, d)?, f, d, Some(r.vec(f)?), device)?;
            let fc2 = Dense::from_row_major(r.mat(d, f)?, d, f, Some(r.vec(d)?), device)?;
            layers.push(Layer {
                ln1,
                qkv,
                o,
                ln2,
                fc1,
                fc2,
            });
        }

        let ln_out = Ln::new(r.vec(d)?, r.vec(d)?, device)?;
        let pool_w = Tensor::from_vec(r.mat(1, d)?, (d, 1), device)?;
        let pool_b = r.vec(1)?[0] as f64;
        let norm = Ln::new(r.vec(d)?, r.vec(d)?, device)?;
        let head = Dense::from_row_major(
            r.mat(n_langs, d)?,
            n_langs,
            d,
            Some(r.vec(n_langs)?),
            device,
        )?;
        if r.pos != buf.len() {
            return Err(Error::Msg("TinyLID trailing bytes in model file".into()));
        }

        let pos = Tensor::from_vec(sinusoids(MAX_POS, d), (MAX_POS, d), device)?;
        Ok(Self {
            n_mels,
            d,
            heads,
            langs,
            sisters,
            mel_filters_t,
            fft: Fft400::new(),
            pos,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            layers,
            ln_out,
            pool_w,
            pool_b,
            norm,
            head,
            device: device.clone(),
        })
    }

    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn languages(&self) -> &[String] {
        &self.langs
    }

    /// Predicts language probabilities for mono PCM (resampled to 16 kHz if needed).
    pub fn predict(&self, pcm: &[f32], sample_rate: u32, mode: LidMode) -> Result<Vec<f32>> {
        let (probs, _, _) = self.predict_with_embedding(pcm, sample_rate, mode)?;
        Ok(probs)
    }

    /// Identifies the spoken language in mono PCM, returning [`LanguageIdentification`].
    pub fn identify(&self, pcm: &[f32], sample_rate: u32) -> Result<LanguageIdentification> {
        let (probs, embedding, duration) =
            self.predict_with_embedding(pcm, sample_rate, LidMode::Fast)?;
        let mut pairs: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let languages = pairs
            .into_iter()
            .filter_map(|(i, p)| {
                let code = self.langs.get(i)?;
                Some(LanguageProbability {
                    language: Language {
                        code: code.clone(),
                        name: code.clone(),
                    },
                    probability: p,
                })
            })
            .collect();
        Ok(LanguageIdentification {
            languages,
            embedding,
            duration,
        })
    }

    /// Restricts `probs` to `allowed` languages, transferring sister-language probability mass.
    pub fn restrict(&self, probs: &[f32], allowed: &[&str]) -> Vec<f32> {
        restrict_probs(&self.langs, &self.sisters, probs, allowed)
    }

    /// Picks the likeliest language among `candidates` (empty = all languages except `other`/`nospeech`).
    pub fn detect(
        &self,
        pcm: &[f32],
        sample_rate: u32,
        candidates: &[&str],
    ) -> Result<Option<(String, f32)>> {
        if pcm.is_empty() {
            return Ok(None);
        }
        let probs = self.predict(pcm, sample_rate, LidMode::Fast)?;
        Ok(pick(&self.langs, &self.sisters, &probs, candidates))
    }

    fn predict_with_embedding(
        &self,
        pcm: &[f32],
        sample_rate: u32,
        mode: LidMode,
    ) -> Result<(Vec<f32>, Vec<f32>, f64)> {
        let resampled;
        let audio = if sample_rate != SAMPLE_RATE {
            let max_in =
                (MAX_SAMPLES as u64 * sample_rate as u64 / SAMPLE_RATE as u64 + 1024) as usize;
            let trimmed = &pcm[..pcm.len().min(max_in)];
            resampled = inference_audio::mel::resample(trimmed, sample_rate, SAMPLE_RATE)
                .map_err(|e| Error::Msg(e.to_string()))?;
            &resampled[..]
        } else {
            pcm
        };
        let n = audio.len().min(MAX_SAMPLES);
        let duration = n as f64 / SAMPLE_RATE as f64;
        let padded = match mode {
            LidMode::Exact => MAX_SAMPLES,
            LidMode::Fast => n.div_ceil(2 * HOP).max(1) * 2 * HOP,
        };
        let mut x = vec![0.0f32; padded];
        x[..n].copy_from_slice(&audio[..n]);
        let frames = padded / HOP;
        let valid = (n / (2 * HOP)).clamp(1, padded / (2 * HOP));

        let mel = self.log_mel(&x)?;
        // mel: (frames, n_mels) -> (1, n_mels, frames)
        let mel_ct = mel.t()?.contiguous()?.unsqueeze(0)?;
        let h = mel_ct
            .conv1d(&self.conv1_w, 1, 1, 1, 1)?
            .broadcast_add(&self.conv1_b)?
            .gelu()?;
        let x2 = h
            .conv1d(&self.conv2_w, 1, 2, 1, 1)?
            .broadcast_add(&self.conv2_b)?
            .gelu()?;
        // (1, d, t) -> (t, d)
        let t = frames / 2;
        let mut hidden = x2.squeeze(0)?.t()?.contiguous()?;
        hidden = hidden.add(&self.pos.narrow(0, 0, t)?)?;

        let (d, heads) = (self.d, self.heads);
        let dh = d / heads;
        for (li, layer) in self.layers.iter().enumerate() {
            let rows = if li + 1 == self.layers.len() {
                valid
            } else {
                t
            };
            let normed = layer.ln1.apply(&hidden)?;
            let qkv = layer.qkv.apply(&normed)?;
            let q = qkv
                .narrow(0, 0, rows)?
                .narrow(1, 0, d)?
                .reshape((rows, heads, dh))?
                .transpose(0, 1)?
                .contiguous()?;
            let k = qkv
                .narrow(1, d, d)?
                .reshape((t, heads, dh))?
                .transpose(0, 1)?
                .transpose(1, 2)?
                .contiguous()?;
            let v = qkv
                .narrow(1, 2 * d, d)?
                .reshape((t, heads, dh))?
                .transpose(0, 1)?
                .contiguous()?;
            let attn = ops::softmax_last_dim(&q.matmul(&k)?)?;
            let ctx = attn
                .matmul(&v)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((rows, d))?;
            let residual = hidden.narrow(0, 0, rows)?;
            let x_attn = residual.add(&layer.o.apply(&ctx)?)?;
            let h2 = layer.ln2.apply(&x_attn)?;
            let ff = layer.fc2.apply(&layer.fc1.apply(&h2)?.gelu()?)?;
            hidden = x_attn.add(&ff)?;
        }

        let out = self.ln_out.apply(&hidden)?;
        let out_valid = out.narrow(0, 0, valid)?;
        // Attention pooling: (valid, d) @ (d, 1) + pool_b -> softmax over dim 0
        let scores = out_valid
            .matmul(&self.pool_w)?
            .affine(1.0, self.pool_b)?
            .squeeze(1)?;
        let weights = ops::softmax_last_dim(&scores)?.unsqueeze(0)?; // (1, valid)
        let pooled = weights.matmul(&out_valid)?; // (1, d)
        let normed = self.norm.apply(&pooled)?;
        let embedding = normed
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let logits = self.head.apply(&normed)?.squeeze(0)?;
        let probs = ops::softmax_last_dim(&logits)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        Ok((probs, embedding, duration))
    }

    fn log_mel(&self, audio: &[f32]) -> Result<Tensor> {
        let frames = audio.len() / HOP;
        let last = audio.len() as isize - 1;
        let mut power = vec![0.0f32; frames * N_BINS];
        let mut win = [0.0f32; N_FFT];
        for t in 0..frames {
            let start = (t * HOP) as isize - (N_FFT / 2) as isize;
            if start >= 0 && (start as usize + N_FFT) <= audio.len() {
                let s0 = start as usize;
                win.copy_from_slice(&audio[s0..s0 + N_FFT]);
            } else {
                for (k, v) in win.iter_mut().enumerate() {
                    let mut i = start + k as isize;
                    if i < 0 {
                        i = -i;
                    }
                    if i > last {
                        i = 2 * last - i;
                    }
                    *v = audio[i.clamp(0, last) as usize];
                }
            }
            self.fft
                .power(&win, &mut power[t * N_BINS..(t + 1) * N_BINS]);
        }
        let power_t = Tensor::from_vec(power, (frames, N_BINS), &self.device)?;
        let mel_t = power_t.matmul(&self.mel_filters_t)?;
        let mut mel = mel_t.flatten_all()?.to_vec1::<f32>()?;
        let mut max = f32::NEG_INFINITY;
        let log10_e = std::f32::consts::LOG10_E;
        for v in &mut mel {
            *v = v.max(1e-10).ln() * log10_e;
            if *v > max {
                max = *v;
            }
        }
        for v in &mut mel {
            *v = (v.max(max - 8.0) + 4.0) / 4.0;
        }
        Tensor::from_vec(mel, (frames, self.n_mels), &self.device)
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| Error::Msg("TinyLID file truncated".into()))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<usize> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        let raw = self.take(
            n.checked_mul(4)
                .ok_or_else(|| Error::Msg("TinyLID size overflow".into()))?,
        )?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    fn mat(&mut self, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let kind = self.u8()?;
        let (r, c) = (self.u32()?, self.u32()?);
        if r != rows || c != cols {
            return Err(Error::Msg(format!(
                "TinyLID unexpected tensor shape ({r}, {c}), expected ({rows}, {cols})"
            )));
        }
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Msg("TinyLID shape overflow".into()))?;
        match kind {
            0 => self.f32s(n),
            1 => {
                let group = self.u32()?;
                if group == 0 || !n.is_multiple_of(group) || !n.is_multiple_of(2) {
                    return Err(Error::Msg("TinyLID bad quantization group".into()));
                }
                let scales: Vec<f32> = self
                    .take(n / group * 2)?
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                    .collect();
                let packed = self.take(n / 2)?;
                Ok((0..n)
                    .map(|i| {
                        (((packed[i / 2] >> (4 * (i % 2))) & 15) as f32 - 8.0) * scales[i / group]
                    })
                    .collect())
            }
            _ => Err(Error::Msg(format!("TinyLID unknown tensor kind {kind}"))),
        }
    }

    fn vec(&mut self, n: usize) -> Result<Vec<f32>> {
        self.mat(n, 1)
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            let (mut e, mut m) = (127 - 15 + 1, man);
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

fn sinusoids(len: usize, d: usize) -> Vec<f32> {
    let half = d / 2;
    let inc = (10000f64).ln() / (half - 1) as f64;
    let mut p = vec![0.0f32; len * d];
    for t in 0..len {
        for i in 0..half {
            let a = t as f64 * (-inc * i as f64).exp();
            p[t * d + i] = a.sin() as f32;
            p[t * d + half + i] = a.cos() as f32;
        }
    }
    p
}

const DEFAULT_GROUPS: &[&[&str]] = &[
    &["uk", "ru", "be"],
    &["id", "ms"],
    &["bs", "hr", "sr"],
    &["cs", "sk"],
    &["da", "no", "nb", "nn"],
    &["hi", "ur", "mr"],
    &["bg", "mk"],
    &["zh", "yue"],
    &["th", "lo"],
];

fn resolve_sisters(langs: &[String], names: &[Vec<String>]) -> Vec<Vec<usize>> {
    let index = |c: &str| langs.iter().position(|l| l.eq_ignore_ascii_case(c));
    if names.iter().any(|n| !n.is_empty()) {
        return names
            .iter()
            .enumerate()
            .map(|(i, n)| {
                n.iter()
                    .filter_map(|c| index(c))
                    .filter(|&j| j != i)
                    .collect()
            })
            .collect();
    }
    let mut out = vec![Vec::new(); langs.len()];
    for g in DEFAULT_GROUPS {
        let members: Vec<usize> = g.iter().filter_map(|c| index(c)).collect();
        for &i in &members {
            out[i].extend(members.iter().copied().filter(|&j| j != i));
        }
    }
    out
}

fn base(code: &str) -> &str {
    code.split(['-', '_']).next().unwrap_or(code)
}

fn renamed(code: &str) -> &str {
    match code {
        "ckb" => "ku-Sorani",
        "kmr" => "ku-Kurmanji",
        c => c,
    }
}

fn allows(allowed: &str, lang: &str) -> bool {
    allowed.eq_ignore_ascii_case(lang)
        || base(allowed).eq_ignore_ascii_case(lang)
        || (base(allowed).len() == allowed.len() && allowed.eq_ignore_ascii_case(base(lang)))
}

fn restrict_probs(
    langs: &[String],
    sisters: &[Vec<usize>],
    probs: &[f32],
    allowed: &[&str],
) -> Vec<f32> {
    let n = probs.len().min(langs.len());
    let ok: Vec<bool> = (0..n)
        .map(|i| allowed.iter().any(|a| allows(a, &langs[i])))
        .collect();
    if !ok.iter().any(|&b| b) {
        return probs.to_vec();
    }
    let other = langs.iter().position(|l| l == "other").filter(|&o| o < n);
    let mut out = vec![0.0f32; probs.len()];
    for i in 0..n {
        if ok[i] || Some(i) == other {
            out[i] += probs[i];
            continue;
        }
        let best = sisters
            .get(i)
            .into_iter()
            .flatten()
            .copied()
            .filter(|&j| j < n && ok[j])
            .max_by(|&a, &b| probs[a].total_cmp(&probs[b]));
        if let Some(j) = best.or(other) {
            out[j] += probs[i];
        }
    }
    let sum: f32 = out.iter().sum();
    if sum > 0.0 {
        for v in &mut out {
            *v /= sum;
        }
    }
    out
}

fn pick(
    langs: &[String],
    sisters: &[Vec<usize>],
    probs: &[f32],
    candidates: &[&str],
) -> Option<(String, f32)> {
    let probs = restrict_probs(langs, sisters, probs, candidates);
    let listed = |l: &str| candidates.iter().copied().find(|c| allows(c, l));
    let best = (0..probs.len().min(langs.len()))
        .filter(|&i| {
            if candidates.is_empty() {
                langs[i] != "other" && langs[i] != "nospeech"
            } else {
                listed(&langs[i]).is_some()
            }
        })
        .max_by(|&a, &b| probs[a].total_cmp(&probs[b]))?;
    let lang = langs[best].as_str();
    let code = listed(lang)
        .filter(|c| c.len() >= lang.len())
        .unwrap_or(lang);
    Some((code.to_string(), probs[best]))
}

/// 400-point Hann-windowed FFT via 16 x 25 Cooley-Tukey (matches upstream `Fft400` exactly).
struct Fft400 {
    hann: [f32; N_FFT],
    tw16: [(f32, f32); 8],
    tw25: [(f32, f32); 25],
    tw400: [(f32, f32); N_FFT],
}

impl Fft400 {
    fn new() -> Self {
        use std::f64::consts::PI;
        let mut hann = [0.0f32; N_FFT];
        for (n, h) in hann.iter_mut().enumerate() {
            *h = (0.5 - 0.5 * (2.0 * PI * n as f64 / N_FFT as f64).cos()) as f32;
        }
        let mut tw16 = [(0.0f32, 0.0f32); 8];
        for (k, tw) in tw16.iter_mut().enumerate() {
            let a = -2.0 * PI * k as f64 / 16.0;
            *tw = (a.cos() as f32, a.sin() as f32);
        }
        let mut tw25 = [(0.0f32, 0.0f32); 25];
        for (k, tw) in tw25.iter_mut().enumerate() {
            let a = -2.0 * PI * k as f64 / 25.0;
            *tw = (a.cos() as f32, a.sin() as f32);
        }
        let mut tw400 = [(0.0f32, 0.0f32); N_FFT];
        for (k, tw) in tw400.iter_mut().enumerate() {
            let a = -2.0 * PI * k as f64 / N_FFT as f64;
            *tw = (a.cos() as f32, a.sin() as f32);
        }
        Self {
            hann,
            tw16,
            tw25,
            tw400,
        }
    }

    #[inline(always)]
    fn fft5(r: &mut [f32; 5], i: &mut [f32; 5]) {
        const C1: f32 = 0.309_017;
        const S1: f32 = 0.951_056_5;
        const C2: f32 = -0.809_017;
        const S2: f32 = 0.587_785_24;
        let (t1r, t1i) = (r[1] + r[4], i[1] + i[4]);
        let (t2r, t2i) = (r[2] + r[3], i[2] + i[3]);
        let (t3r, t3i) = (r[1] - r[4], i[1] - i[4]);
        let (t4r, t4i) = (r[2] - r[3], i[2] - i[3]);
        let (r0, i0) = (r[0], i[0]);
        r[0] = r0 + t1r + t2r;
        i[0] = i0 + t1i + t2i;
        let (m1r, m1i) = (r0 + C1 * t1r + C2 * t2r, i0 + C1 * t1i + C2 * t2i);
        let (m2r, m2i) = (r0 + C2 * t1r + C1 * t2r, i0 + C2 * t1i + C1 * t2i);
        let (s1r, s1i) = (S1 * t3i + S2 * t4i, -(S1 * t3r + S2 * t4r));
        let (s2r, s2i) = (S2 * t3i - S1 * t4i, -(S2 * t3r - S1 * t4r));
        r[1] = m1r + s1r;
        i[1] = m1i + s1i;
        r[4] = m1r - s1r;
        i[4] = m1i - s1i;
        r[2] = m2r + s2r;
        i[2] = m2i + s2i;
        r[3] = m2r - s2r;
        i[3] = m2i - s2i;
    }

    fn power(&self, x: &[f32; N_FFT], out: &mut [f32]) {
        const BITREV16: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
        let mut gr = [[0.0f32; 25]; 16];
        let mut gi = [[0.0f32; 25]; 16];
        for n2 in 0..25 {
            let mut rr = [0.0f32; 16];
            let mut ii = [0.0f32; 16];
            for n1 in 0..16 {
                let idx = 25 * n1 + n2;
                rr[BITREV16[n1]] = x[idx] * self.hann[idx];
            }
            for s in (0..16).step_by(2) {
                let (a, b) = (rr[s], rr[s + 1]);
                rr[s] = a + b;
                rr[s + 1] = a - b;
            }
            let mut len = 4;
            while len <= 16 {
                let half = len / 2;
                let step = 16 / len;
                for s in (0..16).step_by(len) {
                    for k in 0..half {
                        let (c, d) = self.tw16[k * step];
                        let (a, b) = (s + k, s + k + half);
                        let (xr, xi) = (rr[b] * c - ii[b] * d, rr[b] * d + ii[b] * c);
                        rr[b] = rr[a] - xr;
                        ii[b] = ii[a] - xi;
                        rr[a] += xr;
                        ii[a] += xi;
                    }
                }
                len <<= 1;
            }
            for k1 in 0..16 {
                let (c, d) = self.tw400[(k1 * n2) % N_FFT];
                gr[k1][n2] = rr[k1] * c - ii[k1] * d;
                gi[k1][n2] = rr[k1] * d + ii[k1] * c;
            }
        }
        for k1 in 0..16 {
            let (ar, ai) = (&gr[k1], &gi[k1]);
            let mut tr = [[0.0f32; 5]; 5];
            let mut ti = [[0.0f32; 5]; 5];
            for m2 in 0..5 {
                let mut r = [ar[m2], ar[5 + m2], ar[10 + m2], ar[15 + m2], ar[20 + m2]];
                let mut i = [ai[m2], ai[5 + m2], ai[10 + m2], ai[15 + m2], ai[20 + m2]];
                Self::fft5(&mut r, &mut i);
                for q1 in 0..5 {
                    let (c, d) = self.tw25[(q1 * m2) % 25];
                    tr[q1][m2] = r[q1] * c - i[q1] * d;
                    ti[q1][m2] = r[q1] * d + i[q1] * c;
                }
            }
            for q1 in 0..5 {
                Self::fft5(&mut tr[q1], &mut ti[q1]);
                for q2 in 0..5 {
                    let k2 = 5 * q2 + q1;
                    let k = 16 * k2 + k1;
                    if k < N_BINS {
                        out[k] = tr[q1][q2] * tr[q1][q2] + ti[q1][q2] * ti[q1][q2];
                    }
                }
            }
        }
    }
}
