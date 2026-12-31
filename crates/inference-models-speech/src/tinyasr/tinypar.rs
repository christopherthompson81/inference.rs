//! TinyPar (`TelegramMessenger/TinyASR` `models/tinypar.tpar.gz`): ~700 KB multilingual
//! paragraph & line-break segmentation model (`TPAR4`, 0 = space, 1 = `\n`, 2 = `\n\n`).

use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;
use inference_tensor::{Device, Error, Result, Tensor, nn::ops};

use crate::transcript::TimedText;

const NUM_BUCKETS: usize = 8192;
const EMB_DIM: usize = 64;
const LANG_EMB_DIM: usize = 16;
const N_SCALARS: usize = 15;
const IN_DIM: usize = EMB_DIM * 3 + N_SCALARS + LANG_EMB_DIM; // 223
const D_MODEL: usize = 160;
const N_HEADS: usize = 4;
const HEAD_DIM: usize = D_MODEL / N_HEADS; // 40
const FFN_DIM: usize = 320;
const N_LAYERS: usize = 4;
const MAX_POS: usize = 64;

/// Minimum total transcript length (Unicode chars) before inserting breaks.
pub const MIN_PARA_CHARS: usize = 300;
const MIN_BLOCK_SENTS: usize = 2;
const MIN_BLOCK_CHARS: usize = 180;
const BALANCED_TAU_PP: f32 = 0.50;

/// Returns `true` when `path` is a `.tpar` or `.tpar.gz` TinyPar model file.
pub fn is_tinypar_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    name.ends_with(".tpar") || name.ends_with(".tpar.gz")
}

struct Dense {
    w_t: Tensor,
    b: Tensor,
}

impl Dense {
    fn new(w: Vec<f32>, rows: usize, cols: usize, b: Vec<f32>) -> Result<Self> {
        let w_t = Tensor::from_vec(w, (rows, cols), &Device::Cpu)?
            .t()?
            .contiguous()?;
        let b = Tensor::from_vec(b, (rows,), &Device::Cpu)?;
        Ok(Self { w_t, b })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        x.matmul(&self.w_t)?.broadcast_add(&self.b)
    }
}

struct Ln {
    w: Tensor,
    b: Tensor,
}

impl Ln {
    fn new(w: Vec<f32>, b: Vec<f32>) -> Result<Self> {
        let d = w.len();
        Ok(Self {
            w: Tensor::from_vec(w, (d,), &Device::Cpu)?,
            b: Tensor::from_vec(b, (d,), &Device::Cpu)?,
        })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        ops::layer_norm(x, &self.w, &self.b, 1e-5)
    }
}

struct Layer {
    qkv: Dense,
    out: Dense,
    ff1: Dense,
    ff2: Dense,
    n1: Ln,
    n2: Ln,
}

/// Loaded TinyPar paragraph segmentation model.
pub struct TinyPar {
    lang_list: Vec<String>,
    pub tau_pp: f32,
    pub tau_nl: f32,
    emb_q4: Vec<u8>,
    emb_sc: Vec<f32>,
    lang_emb: Vec<f32>,
    in_proj: Dense,
    in_norm: Ln,
    pos_emb: Tensor, // (MAX_POS, D_MODEL)
    layers: Vec<Layer>,
    h_norm: Ln,
    h1: Dense,
    h3: Dense,
}

impl TinyPar {
    /// Loads a `.tpar` or `.tpar.gz` TinyPar model file.
    pub fn load_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).map_err(Error::wrap)?;
        if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
            let mut dec = GzDecoder::new(&raw[..]);
            let mut plain = Vec::new();
            dec.read_to_end(&mut plain).map_err(Error::wrap)?;
            Self::from_bytes(&plain)
        } else {
            Self::from_bytes(&raw)
        }
    }

    /// Parses uncompressed `TPAR4` model bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 12 || &data[0..8] != b"TPAR4\0\0\0" {
            return Err(Error::Msg("not a TPAR4 paragraph model".into()));
        }
        let hlen = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        if hlen > data.len() - 12 || hlen > 1024 * 1024 {
            return Err(Error::Msg("truncated or oversized TPAR4 header".into()));
        }
        let hdr_str = std::str::from_utf8(&data[12..12 + hlen])
            .map_err(|_| Error::Msg("invalid TPAR4 header UTF-8".into()))?;
        let hdr: serde_json::Value = serde_json::from_str(hdr_str).map_err(Error::wrap)?;

        let meta = hdr.get("meta").unwrap_or(&hdr);
        let lang_list: Vec<String> = meta
            .get("lang_list")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Msg("TPAR4 missing lang_list".into()))?
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        if lang_list.is_empty() || lang_list.len() > 512 {
            return Err(Error::Msg("invalid TPAR4 lang_list".into()));
        }
        let tau_pp = meta.get("tau_pp").and_then(|v| v.as_f64()).unwrap_or(0.34) as f32;
        let tau_nl = meta.get("tau_nl").and_then(|v| v.as_f64()).unwrap_or(0.45) as f32;
        let tau_pp = tau_pp.clamp(0.05, 0.95);
        let tau_nl = tau_nl.clamp(0.05, 0.95);

        let tensor_specs = hdr
            .get("tensors")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Msg("TPAR4 missing tensors header".into()))?;

        let mut off = 12 + hlen;
        let mut emb_q4: Option<Vec<u8>> = None;
        let mut emb_sc: Option<Vec<f32>> = None;
        let mut map: HashMap<String, Vec<f32>> = HashMap::with_capacity(tensor_specs.len());

        for spec in tensor_specs {
            let name = spec
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| Error::Msg("TPAR4 tensor missing name".into()))?;
            let dtype = spec
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| Error::Msg("TPAR4 tensor missing dtype".into()))?;
            let numel: usize = spec
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error::Msg("TPAR4 tensor missing shape".into()))?
                .iter()
                .try_fold(1usize, |acc, v| acc.checked_mul(v.as_u64()? as usize))
                .ok_or_else(|| Error::Msg("TPAR4 shape overflow".into()))?;
            let is_q4 = dtype == "q4g64";

            if name == "emb.weight" && is_q4 && numel == NUM_BUCKETS * EMB_DIM {
                let n_packed = spec["n_packed"].as_u64().unwrap_or(0) as usize;
                let n_scales = spec["n_scales"].as_u64().unwrap_or(0) as usize;
                let end = off
                    .checked_add(n_packed)
                    .and_then(|x| x.checked_add(n_scales))
                    .ok_or_else(|| Error::Msg("TPAR4 offset overflow".into()))?;
                if end > data.len() || n_packed != NUM_BUCKETS * 32 || n_scales != NUM_BUCKETS * 2 {
                    return Err(Error::Msg("truncated TPAR4 emb tensor".into()));
                }
                emb_q4 = Some(data[off..off + n_packed].to_vec());
                let sc: Vec<f32> = data[off + n_packed..end]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                    .collect();
                emb_sc = Some(sc);
                off = end;
                continue;
            }

            let mut vals = Vec::with_capacity(numel);
            if is_q4 {
                let n_packed = spec["n_packed"].as_u64().unwrap_or(0) as usize;
                let n_scales = spec["n_scales"].as_u64().unwrap_or(0) as usize;
                let end = off
                    .checked_add(n_packed)
                    .and_then(|x| x.checked_add(n_scales))
                    .ok_or_else(|| Error::Msg("TPAR4 offset overflow".into()))?;
                if end > data.len() {
                    return Err(Error::Msg("truncated TPAR4 q4 tensor".into()));
                }
                let packed = &data[off..off + n_packed];
                let scales: Vec<f32> = data[off + n_packed..end]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                    .collect();
                off = end;
                let mut idx = 0usize;
                for &byte in packed {
                    if idx >= numel {
                        break;
                    }
                    vals.push(((byte & 0x0f) as i32 - 8) as f32 * scales[idx / 64]);
                    idx += 1;
                    if idx >= numel {
                        break;
                    }
                    vals.push(((byte >> 4) as i32 - 8) as f32 * scales[idx / 64]);
                    idx += 1;
                }
            } else {
                let n_bytes = spec["n_bytes"].as_u64().unwrap_or(0) as usize;
                let end = off
                    .checked_add(n_bytes)
                    .ok_or_else(|| Error::Msg("TPAR4 offset overflow".into()))?;
                if end > data.len() || n_bytes != numel * 2 {
                    return Err(Error::Msg("truncated TPAR4 f16 tensor".into()));
                }
                for c in data[off..end].as_chunks::<2>().0 {
                    vals.push(f16_to_f32(u16::from_le_bytes(*c)));
                }
                off = end;
            }
            map.insert(name.to_string(), vals);
        }

        let mut take = |name: &str, expect: usize| -> Result<Vec<f32>> {
            let v = map
                .remove(name)
                .ok_or_else(|| Error::Msg(format!("missing TPAR4 tensor `{name}`")))?;
            if v.len() != expect {
                return Err(Error::Msg(format!(
                    "TPAR4 tensor `{name}` len {}, expected {expect}",
                    v.len()
                )));
            }
            Ok(v)
        };

        let emb_q4 = emb_q4.ok_or_else(|| Error::Msg("missing TPAR4 emb.weight".into()))?;
        let emb_sc = emb_sc.ok_or_else(|| Error::Msg("missing TPAR4 emb.weight scales".into()))?;
        let lang_emb = take("lang_emb.weight", lang_list.len() * LANG_EMB_DIM)?;
        let in_proj = Dense::new(
            take("in_proj.0.weight", D_MODEL * IN_DIM)?,
            D_MODEL,
            IN_DIM,
            take("in_proj.0.bias", D_MODEL)?,
        )?;
        let in_norm = Ln::new(
            take("in_proj.1.weight", D_MODEL)?,
            take("in_proj.1.bias", D_MODEL)?,
        )?;
        let pos_emb = Tensor::from_vec(
            take("pos_emb.weight", MAX_POS * D_MODEL)?,
            (MAX_POS, D_MODEL),
            &Device::Cpu,
        )?;

        let mut layers = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let p = format!("encoder.layers.{l}");
            layers.push(Layer {
                qkv: Dense::new(
                    take(
                        &format!("{p}.self_attn.in_proj_weight"),
                        3 * D_MODEL * D_MODEL,
                    )?,
                    3 * D_MODEL,
                    D_MODEL,
                    take(&format!("{p}.self_attn.in_proj_bias"), 3 * D_MODEL)?,
                )?,
                out: Dense::new(
                    take(&format!("{p}.self_attn.out_proj.weight"), D_MODEL * D_MODEL)?,
                    D_MODEL,
                    D_MODEL,
                    take(&format!("{p}.self_attn.out_proj.bias"), D_MODEL)?,
                )?,
                ff1: Dense::new(
                    take(&format!("{p}.linear1.weight"), FFN_DIM * D_MODEL)?,
                    FFN_DIM,
                    D_MODEL,
                    take(&format!("{p}.linear1.bias"), FFN_DIM)?,
                )?,
                ff2: Dense::new(
                    take(&format!("{p}.linear2.weight"), D_MODEL * FFN_DIM)?,
                    D_MODEL,
                    FFN_DIM,
                    take(&format!("{p}.linear2.bias"), D_MODEL)?,
                )?,
                n1: Ln::new(
                    take(&format!("{p}.norm1.weight"), D_MODEL)?,
                    take(&format!("{p}.norm1.bias"), D_MODEL)?,
                )?,
                n2: Ln::new(
                    take(&format!("{p}.norm2.weight"), D_MODEL)?,
                    take(&format!("{p}.norm2.bias"), D_MODEL)?,
                )?,
            });
        }

        let h_norm = Ln::new(
            take("head.0.weight", 2 * D_MODEL)?,
            take("head.0.bias", 2 * D_MODEL)?,
        )?;
        let h1 = Dense::new(
            take("head.1.weight", D_MODEL * 2 * D_MODEL)?,
            D_MODEL,
            2 * D_MODEL,
            take("head.1.bias", D_MODEL)?,
        )?;
        let h3 = Dense::new(
            take("head.3.weight", 3 * D_MODEL)?,
            3,
            D_MODEL,
            take("head.3.bias", 3)?,
        )?;

        Ok(Self {
            lang_list,
            tau_pp,
            tau_nl,
            emb_q4,
            emb_sc,
            lang_emb,
            in_proj,
            in_norm,
            pos_emb,
            layers,
            h_norm,
            h1,
            h3,
        })
    }

    pub fn lang_id(&self, code: &str) -> usize {
        let base = code.split(['-', '_']).next().unwrap_or("");
        self.lang_list
            .iter()
            .position(|c| c.eq_ignore_ascii_case(base))
            .unwrap_or(0)
    }

    /// Predicts `[p_space, p_newline, p_paragraph]` before each sentence `0..sents.len()`.
    pub fn predict_probs(
        &self,
        sents: &[&str],
        pauses: &[Option<f32>],
        lang_code: &str,
    ) -> Result<Vec<[f32; 3]>> {
        let n = sents.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let lid = self.lang_id(lang_code);
        let l_emb = &self.lang_emb[lid * LANG_EMB_DIM..(lid + 1) * LANG_EMB_DIM];
        let c_sets: Vec<BTreeSet<String>> = sents.iter().map(|s| lexical_set(s)).collect();
        let w_sets: Vec<BTreeSet<String>> = sents.iter().map(|s| word_set(s)).collect();

        let mut feats = vec![0.0f32; n * IN_DIM];
        for i in 0..n {
            let s = sents[i];
            let chars: Vec<char> = s.chars().collect();
            let head_s: String = chars.iter().take(24).collect();
            let body_s: String = chars.iter().take(220).collect();
            let tail_s: String = if chars.len() > 20 {
                chars[chars.len() - 20..].iter().collect()
            } else {
                s.to_string()
            };

            let feat = &mut feats[i * IN_DIM..(i + 1) * IN_DIM];
            self.embed_bag(&head_s, &mut feat[0..EMB_DIM]);
            self.embed_bag(&body_s, &mut feat[EMB_DIM..2 * EMB_DIM]);
            self.embed_bag(&tail_s, &mut feat[2 * EMB_DIM..3 * EMB_DIM]);

            let char_len = chars.len() as f32;
            let wlen = s.split_whitespace().count() as f32;
            let last_ch = chars.last().copied().unwrap_or(' ');
            let first_ch = chars.first().copied().unwrap_or(' ');
            let sim_prev1 = if i > 0 {
                jaccard(&c_sets[i - 1], &c_sets[i])
            } else {
                0.0
            };
            let sim_prev2 = if i >= 2 {
                let mut u = c_sets[i - 1].clone();
                u.extend(c_sets[i - 2].iter().cloned());
                jaccard(&u, &c_sets[i])
            } else if i == 1 {
                sim_prev1
            } else {
                0.0
            };
            let sim_prev3 = if i > 0 {
                let mut u = BTreeSet::new();
                for set in &c_sets[i.saturating_sub(3)..i] {
                    u.extend(set.iter().cloned());
                }
                jaccard(&u, &c_sets[i])
            } else {
                0.0
            };
            let sim_next1 = if i + 1 < n {
                jaccard(&c_sets[i], &c_sets[i + 1])
            } else {
                0.0
            };
            let wsim_prev = if i > 0 {
                jaccard(&w_sets[i - 1], &w_sets[i])
            } else {
                0.0
            };
            let (pause_val, has_pause) = match pauses.get(i).copied().flatten() {
                Some(sec) if i > 0 => (sec.clamp(0.0, 4.0) / 4.0, 1.0),
                _ => (0.0, 0.0),
            };

            let sc = &mut feat[3 * EMB_DIM..3 * EMB_DIM + N_SCALARS];
            sc[0] = (1.0 + char_len).ln() / 5.0;
            sc[1] = (1.0 + wlen).ln() / 4.0;
            sc[2] = if matches!(last_ch, '?' | '؟' | '？') {
                1.0
            } else {
                0.0
            };
            sc[3] = if matches!(last_ch, '!' | '！') {
                1.0
            } else {
                0.0
            };
            sc[4] = if last_ch == ':' { 1.0 } else { 0.0 };
            sc[5] = if s.ends_with("...") || s.ends_with('…') {
                1.0
            } else {
                0.0
            };
            sc[6] = if chars.iter().any(|c| c.is_ascii_digit()) {
                1.0
            } else {
                0.0
            };
            sc[7] = if matches!(first_ch, '"' | '\'' | '«' | '“' | '—' | '-') {
                1.0
            } else {
                0.0
            };
            sc[8] = sim_prev1;
            sc[9] = sim_prev2;
            sc[10] = sim_prev3;
            sc[11] = sim_next1;
            sc[12] = wsim_prev;
            sc[13] = pause_val;
            sc[14] = has_pause;
            feat[3 * EMB_DIM + N_SCALARS..IN_DIM].copy_from_slice(l_emb);
        }

        let feats_t = Tensor::from_vec(feats, (n, IN_DIM), &Device::Cpu)?;
        let pos_idx: Vec<u32> = (0..n).map(|i| i.min(MAX_POS - 1) as u32).collect();
        let pos_idx = Tensor::from_vec(pos_idx, (n,), &Device::Cpu)?;
        let pe = self.pos_emb.index_select(&pos_idx, 0)?;
        let mut h = self
            .in_norm
            .apply(&self.in_proj.apply(&feats_t)?)?
            .gelu()?
            .add(&pe)?;

        let inv_sqrt_hd = 1.0 / (HEAD_DIM as f64).sqrt();
        for layer in &self.layers {
            let n1 = layer.n1.apply(&h)?;
            let qkv = layer.qkv.apply(&n1)?;
            let q = qkv
                .narrow(1, 0, D_MODEL)?
                .affine(inv_sqrt_hd, 0.0)?
                .reshape((n, N_HEADS, HEAD_DIM))?
                .transpose(0, 1)?
                .contiguous()?;
            let k = qkv
                .narrow(1, D_MODEL, D_MODEL)?
                .reshape((n, N_HEADS, HEAD_DIM))?
                .transpose(0, 1)?
                .transpose(1, 2)?
                .contiguous()?;
            let v = qkv
                .narrow(1, 2 * D_MODEL, D_MODEL)?
                .reshape((n, N_HEADS, HEAD_DIM))?
                .transpose(0, 1)?
                .contiguous()?;
            let attn = ops::softmax_last_dim(&q.matmul(&k)?)?;
            let ctx = attn
                .matmul(&v)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((n, D_MODEL))?;
            h = h.add(&layer.out.apply(&ctx)?)?;
            let n2 = layer.n2.apply(&h)?;
            let ff = layer.ff2.apply(&layer.ff1.apply(&n2)?.gelu()?)?;
            h = h.add(&ff)?;
        }

        let prev_idx: Vec<u32> = (0..n).map(|i| i.saturating_sub(1) as u32).collect();
        let prev_idx = Tensor::from_vec(prev_idx, (n,), &Device::Cpu)?;
        let h_prev = h.index_select(&prev_idx, 0)?;
        let pairs = Tensor::cat(&[&h_prev, &h], 1)?;
        let h1 = self.h1.apply(&self.h_norm.apply(&pairs)?)?.gelu()?;
        let probs_t = ops::softmax_last_dim(&self.h3.apply(&h1)?)?;
        let flat = probs_t.flatten_all()?.to_vec1::<f32>()?;
        Ok(flat.as_chunks::<3>().0.to_vec())
    }

    /// Formats timed words with `\n` and `\n\n` breaks when the transcript exceeds [`MIN_PARA_CHARS`].
    pub fn format_words(
        &self,
        words: Vec<TimedText>,
        lang_code: &str,
    ) -> Result<(String, Vec<TimedText>)> {
        let sent_pieces = split_words_into_sentences(&words);
        let total_chars: usize = sent_pieces
            .iter()
            .map(|s| s.iter().map(|w| w.text.chars().count() + 1).sum::<usize>())
            .sum();
        if sent_pieces.len() < 2 || total_chars < MIN_PARA_CHARS {
            let text = words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            return Ok((text, words));
        }

        let sent_texts: Vec<String> = sent_pieces
            .iter()
            .map(|sp| {
                sp.iter()
                    .map(|w| w.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let pauses: Vec<Option<f32>> = (0..sent_pieces.len())
            .map(|i| {
                if i == 0 {
                    None
                } else {
                    let prev_end = sent_pieces[i - 1].last()?.end;
                    let cur_start = sent_pieces[i].first()?.start;
                    Some((cur_start - prev_end).max(0.0) as f32)
                }
            })
            .collect();

        let s_refs: Vec<&str> = sent_texts.iter().map(String::as_str).collect();
        let probs = self.predict_probs(&s_refs, &pauses, lang_code)?;
        let tau_pp = self.tau_pp.max(BALANCED_TAU_PP);

        let mut text = String::new();
        let mut out_words = Vec::with_capacity(words.len() + sent_pieces.len());
        let mut para_sents = 0usize;
        let mut para_chars = 0usize;

        for (i, sp) in sent_pieces.into_iter().enumerate() {
            let sent_chars = sent_texts[i].chars().count();
            if i == 0 {
                text.push_str(&sent_texts[i]);
                out_words.extend(sp);
                para_sents = 1;
                para_chars = sent_chars;
                continue;
            }
            let [_, p1, p2] = probs[i];
            let mut brk = if p1 >= self.tau_nl && p1 >= p2 {
                1u8
            } else if p2 >= tau_pp {
                2u8
            } else {
                0u8
            };
            if brk == 2 && (para_sents < MIN_BLOCK_SENTS || para_chars < MIN_BLOCK_CHARS) {
                brk = 0;
            }
            if brk == 0 && para_sents >= 8 && p2 >= 0.22 {
                brk = 2;
            }
            match brk {
                2 => {
                    text.push_str("\n\n");
                    let t = sp[0].start;
                    out_words.push(TimedText {
                        text: "\n\n".to_string(),
                        start: t,
                        end: t,
                    });
                    para_sents = 1;
                    para_chars = sent_chars;
                }
                1 => {
                    text.push('\n');
                    let t = sp[0].start;
                    out_words.push(TimedText {
                        text: "\n".to_string(),
                        start: t,
                        end: t,
                    });
                    para_sents = 1;
                    para_chars = sent_chars;
                }
                _ => {
                    text.push(' ');
                    para_sents += 1;
                    para_chars += sent_chars;
                }
            }
            text.push_str(&sent_texts[i]);
            out_words.extend(sp);
        }
        Ok((text, out_words))
    }

    /// Formats plain text into paragraphs/lines using TinyPar.
    pub fn format_text(&self, text: &str, lang_code: &str) -> Result<String> {
        let words: Vec<TimedText> = text
            .split_whitespace()
            .map(|w| TimedText {
                text: w.to_string(),
                start: 0.0,
                end: 0.0,
            })
            .collect();
        Ok(self.format_words(words, lang_code)?.0)
    }

    #[inline]
    fn accum_emb_row(&self, bucket: usize, out: &mut [f32]) {
        let sc = self.emb_sc[bucket];
        let row = &self.emb_q4[bucket * 32..(bucket + 1) * 32];
        for (j, &byte) in row.iter().enumerate() {
            out[2 * j] += ((byte & 0x0f) as i32 - 8) as f32 * sc;
            out[2 * j + 1] += ((byte >> 4) as i32 - 8) as f32 * sc;
        }
    }

    fn embed_bag(&self, s: &str, out: &mut [f32]) {
        out.fill(0.0);
        let lower = s.trim().to_lowercase();
        let mut padded = String::with_capacity(lower.len() + 2);
        padded.push(' ');
        padded.push_str(&lower);
        padded.push(' ');
        let chars: Vec<char> = padded.chars().collect();
        let n = if chars.iter().any(|&c| is_cjk(c)) {
            2
        } else {
            3
        };
        if chars.len() < n {
            let b = fnv1a_32(padded.as_bytes()) as usize % NUM_BUCKETS;
            self.accum_emb_row(b, out);
            return;
        }
        let mut count = 0usize;
        let mut buf = String::with_capacity(16);
        for i in 0..=chars.len() - n {
            buf.clear();
            for &ch in &chars[i..i + n] {
                buf.push(ch);
            }
            let b = fnv1a_32(buf.as_bytes()) as usize % NUM_BUCKETS;
            self.accum_emb_row(b, out);
            count += 1;
        }
        if count > 0 {
            let inv = 1.0 / count as f32;
            for v in out.iter_mut() {
                *v *= inv;
            }
        }
    }
}

#[inline]
fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

#[inline]
fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF
    )
}

fn lexical_set(s: &str) -> BTreeSet<String> {
    let lower = s.trim().to_lowercase();
    let chars: Vec<char> = lower.chars().take(220).collect();
    let n = if chars.iter().any(|&c| is_cjk(c)) {
        2
    } else {
        4
    };
    let mut set = BTreeSet::new();
    if chars.len() < n {
        if !lower.is_empty() {
            set.insert(lower);
        }
        return set;
    }
    for i in 0..=chars.len() - n {
        let gram: String = chars[i..i + n].iter().collect();
        set.insert(gram);
    }
    set
}

fn word_set(s: &str) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    let mut cur = String::new();
    for c in s.to_lowercase().chars() {
        if c.is_alphanumeric() || c == '_' {
            cur.push(c);
        } else if !cur.is_empty() {
            if cur.chars().count() >= 3 {
                set.insert(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.chars().count() >= 3 {
        set.insert(cur);
    }
    set
}

fn jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    inter as f32 / (a.len() + b.len() - inter) as f32
}

fn split_words_into_sentences(ws: &[TimedText]) -> Vec<Vec<TimedText>> {
    let words: Vec<&TimedText> = ws
        .iter()
        .filter(|w| w.text != "\n" && w.text != "\n\n")
        .collect();
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for i in 0..words.len() {
        let ends = is_sent_end(&words[i].text);
        let next_lower = words
            .get(i + 1)
            .is_some_and(|nw| starts_lowercase(&nw.text));
        cur.push(words[i].clone());
        if ends && !next_lower {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[inline]
fn starts_lowercase(s: &str) -> bool {
    s.chars()
        .find(|c| c.is_alphabetic())
        .is_some_and(char::is_lowercase)
}

#[inline]
fn is_sent_end(s: &str) -> bool {
    let t = s.trim_end_matches(['"', '\'', '»', '”', ')', ']']);
    if t.ends_with("...") || t.ends_with('…') {
        return false;
    }
    let Some(c) = t.chars().last() else {
        return false;
    };
    matches!(
        c,
        '.' | '!'
            | '?'
            | '。'
            | '？'
            | '！'
            | '؟'
            | '।'
            | '॥'
            | '។'
            | '៕'
            | '။'
            | '።'
            | '։'
            | '۔'
            | '།'
    )
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}
