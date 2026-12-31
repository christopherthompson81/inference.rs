//! TinyASR stateless / hybrid LSTM / Conv2 decoder, joiner, and TDT + RNN-T greedy/beam search.

use std::collections::BTreeSet;

use inference_tensor::{Error, Result};

use super::source::{LangInfo, WeightSource};

const TDT_MAX_SYM: usize = 5;
const RNNT_MAX_SYM: usize = 3;
pub const EOU_TOKEN: u32 = 12;

/// A recognized token: vocabulary id, output frame (40 ms), and log-probability.
#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub id: u32,
    pub frame: u32,
    pub logp: f32,
}

struct CpuLinear {
    w: Vec<f32>, // row-major (out_dim, in_dim)
    b: Option<Vec<f32>>,
    out_dim: usize,
    in_dim: usize,
}

impl CpuLinear {
    fn load(
        w: &mut WeightSource,
        prefix: &str,
        bias: bool,
        expected_out: Option<usize>,
        expected_in: usize,
    ) -> Result<Self> {
        let b_name = bias.then(|| format!("{prefix}.bias"));
        Self::load_named(
            w,
            &format!("{prefix}.weight"),
            b_name.as_deref(),
            expected_out,
            expected_in,
        )
    }

    fn load_named(
        w: &mut WeightSource,
        weight_name: &str,
        bias_name: Option<&str>,
        expected_out: Option<usize>,
        expected_in: usize,
    ) -> Result<Self> {
        let (dims, vals) = w.take_raw(weight_name)?;
        let rows = *dims
            .first()
            .ok_or_else(|| Error::Msg(format!("TinyASR `{weight_name}` empty shape")))?;
        let cols: usize = dims[1..].iter().product();
        if rows == 0 || expected_out.is_some_and(|e| e != rows) || cols != expected_in {
            return Err(Error::Msg(format!(
                "TinyASR `{weight_name}` shape {dims:?} does not match ({expected_out:?}, {expected_in})"
            )));
        }
        let b = match bias_name {
            Some(bn) => Some(w.take_vec(bn, rows)?),
            None => None,
        };
        Ok(Self {
            w: vals,
            b,
            out_dim: rows,
            in_dim: cols,
        })
    }

    fn apply_one(&self, x: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.out_dim);
        for r in 0..self.out_dim {
            let row = &self.w[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = self.b.as_ref().map_or(0.0, |b| b[r]);
            for (&a, &b) in row.iter().zip(x) {
                acc += a * b;
            }
            out.push(acc);
        }
        out
    }

    fn apply_rows(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(t * self.out_dim);
        for i in 0..t {
            let xr = &x[i * self.in_dim..(i + 1) * self.in_dim];
            for r in 0..self.out_dim {
                let row = &self.w[r * self.in_dim..(r + 1) * self.in_dim];
                let mut acc = self.b.as_ref().map_or(0.0, |b| b[r]);
                for (&a, &b) in row.iter().zip(xr) {
                    acc += a * b;
                }
                out.push(acc);
            }
        }
        out
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn log_sum_exp(v: &[f32], max: f32) -> f32 {
    let sum: f32 = v.iter().map(|&x| (x - max).exp()).sum();
    max + sum.ln()
}

struct Lstm {
    ih: CpuLinear, // 4H x D (bias = b_ih + b_hh)
    hh: CpuLinear, // 4H x H
    proj: CpuLinear,
    gate: f32,
    hidden: usize,
}

impl Lstm {
    fn step(&self, x: &[f32], h: &mut [f32], c: &mut [f32]) {
        let n = self.hidden;
        let mut g = self.ih.apply_one(x);
        let r = self.hh.apply_one(h);
        for (a, b) in g.iter_mut().zip(&r) {
            *a += *b;
        }
        for j in 0..n {
            let i = sigmoid(g[j]);
            let f = sigmoid(g[n + j]);
            let gg = g[2 * n + j].tanh();
            let o = sigmoid(g[3 * n + j]);
            c[j] = f * c[j] + i * gg;
            h[j] = o * c[j].tanh();
        }
    }
}

struct DecConv2 {
    k2: usize,
    dw_w: Vec<f32>, // dec_dim x k2
    dw_b: Vec<f32>, // dec_dim
    lin_in: CpuLinear,
    lin_out: CpuLinear,
    gate: f32,
}

struct Joiner {
    enc: CpuLinear,
    dec: CpuLinear,
    out: Vec<(CpuLinear, Vec<u32>)>,
}

/// Decoder state carried across frames and streaming chunks.
#[derive(Clone)]
pub struct DecodingState {
    ctx: Vec<u32>,
    out: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
    lang: usize,
    skip: usize,
    run: usize,
}

#[derive(Clone)]
struct Hyp {
    dec: DecodingState,
    logp: f32,
    toks: Vec<Token>,
    pending: bool,
}

pub struct DecoderJoiner {
    dec_emb: Vec<f32>,
    dec_conv: Vec<f32>, // (dec_dim, 4, k1)
    dec_conv2: Option<DecConv2>,
    dec_dim: usize,
    context: usize,
    lang_dec: Vec<Vec<f32>>,
    lstm: Option<Lstm>,
    joiner: Joiner,
    dur: Option<CpuLinear>,
}

impl DecoderJoiner {
    pub fn load(
        w: &mut WeightSource,
        enc_dim: usize,
        langs: &[LangInfo],
        pieces: &[String],
    ) -> Result<Self> {
        let context = w.c("context", 1, 16)?;
        let n_langs = langs.len();
        let (dd, dec_emb) = w.take_raw("decoder.embedding.weight")?;
        let dec_dim: usize = dd.get(1..).map_or(0, |r| r.iter().product());
        if dd.len() < 2 || dec_dim == 0 || !dec_dim.is_multiple_of(4) || dd[0] == 0 {
            return Err(Error::Msg(format!(
                "TinyASR invalid decoder.embedding.weight shape {dd:?}"
            )));
        }

        let dec_conv2_k = if w.cfg.contains_key("dec_conv2_k") {
            w.c("dec_conv2_k", 0, 16)?
        } else {
            0
        };
        let k1 = if dec_conv2_k > 1 {
            let k = context
                .checked_sub(dec_conv2_k - 1)
                .ok_or_else(|| Error::Msg("TinyASR invalid context / dec_conv2_k".into()))?;
            if k == 0 || !dec_dim.is_multiple_of(2) {
                return Err(Error::Msg("TinyASR invalid dec_conv2_k".into()));
            }
            k
        } else {
            context
        };
        let dec_conv = w.take_vec("decoder.conv.weight", dec_dim * 4 * k1)?;
        let dec_conv2 = if dec_conv2_k > 1 {
            let dw_w = w.take_vec("decoder.conv2_dw.weight", dec_dim * dec_conv2_k)?;
            let dw_b = w.take_vec("decoder.conv2_dw.bias", dec_dim)?;
            let lin_in = CpuLinear::load(w, "decoder.conv2_in", true, Some(dec_dim), dec_dim)?;
            let lin_out =
                CpuLinear::load(w, "decoder.conv2_out", false, Some(dec_dim), dec_dim / 2)?;
            let gate = w.take_scalar("decoder.conv2_gate.g")?;
            Some(DecConv2 {
                k2: dec_conv2_k,
                dw_w,
                dw_b,
                lin_in,
                lin_out,
                gate,
            })
        } else {
            None
        };

        let lang_dec = if w.has("lang_dec.weight") {
            let (_, ld) = w.take_raw("lang_dec.weight")?;
            if ld.len() < n_langs * dec_dim {
                return Err(Error::Msg("TinyASR lang_dec.weight too small".into()));
            }
            (0..n_langs)
                .map(|k| ld[k * dec_dim..(k + 1) * dec_dim].to_vec())
                .collect()
        } else {
            Vec::new()
        };

        let shared = w.c("shared", 0, 1 << 16)?;
        let size = w.c("lang_size", 0, 1 << 16)?;
        let enc = CpuLinear::load(w, "joiner.encoder_proj", true, None, enc_dim)?;
        let jdim = enc.out_dim;
        let (jd, jw) = w.take_raw("joiner.output_linear.weight")?;
        let vocab = jd.first().copied().unwrap_or(0);
        if vocab == 0
            || jd[1..].iter().product::<usize>() != jdim
            || shared + size == 0
            || shared + n_langs * size > vocab
            || vocab > dd[0]
        {
            return Err(Error::Msg(format!(
                "TinyASR invalid joiner.output_linear.weight shape {jd:?}"
            )));
        }
        let jb = w.take_vec("joiner.output_linear.bias", vocab)?;
        let (shared_u32, size_u32) = (shared as u32, size as u32);
        let first_all = w.cfg.get("first_block_all").is_none_or(|&v| v != 0);

        let mut out = Vec::with_capacity(n_langs);
        for k in 0..n_langs as u32 {
            let mine: BTreeSet<char> = langs[k as usize].own.chars().collect();
            let theirs: BTreeSet<char> = langs
                .iter()
                .flat_map(|l| l.own.chars())
                .filter(|c| !mine.contains(c))
                .collect();
            let first = if first_all || k == 0 {
                shared_u32 + size_u32
            } else {
                shared_u32
            };
            let mut ids: Vec<u32> = (0..first).collect();
            if k != 0 {
                ids.extend(shared_u32 + k * size_u32..shared_u32 + (k + 1) * size_u32);
            }
            if !theirs.is_empty() {
                ids.retain(|&i| {
                    !pieces
                        .get(i as usize)
                        .is_some_and(|p| p.chars().any(|c| theirs.contains(&c)))
                });
            }
            if ids.first() != Some(&0) {
                return Err(Error::Msg(
                    "TinyASR blank token (0) missing from language vocab".into(),
                ));
            }
            let mut rows = Vec::with_capacity(ids.len() * jdim);
            let mut bias = Vec::with_capacity(ids.len());
            for &id in &ids {
                rows.extend_from_slice(&jw[id as usize * jdim..(id as usize + 1) * jdim]);
                bias.push(jb[id as usize]);
            }
            out.push((
                CpuLinear {
                    w: rows,
                    b: Some(bias),
                    out_dim: ids.len(),
                    in_dim: jdim,
                },
                ids,
            ));
        }

        let joiner = Joiner {
            enc,
            dec: CpuLinear::load(w, "joiner.decoder_proj", true, Some(jdim), dec_dim)?,
            out,
        };
        let dur = if w.has("joiner.duration_linear.weight") {
            let d = CpuLinear::load(w, "joiner.duration_linear", true, None, jdim)?;
            if d.out_dim < 2 {
                return Err(Error::Msg(
                    "TinyASR duration_linear must have at least 2 outputs".into(),
                ));
            }
            Some(d)
        } else {
            None
        };

        let lstm = if w.has("decoder.lstm.weight_ih_l0") {
            let (_, b2) = w.take_raw("decoder.lstm.bias_hh_l0")?;
            if b2.len() < 4 || !b2.len().is_multiple_of(4) {
                return Err(Error::Msg("TinyASR invalid LSTM bias_hh_l0".into()));
            }
            let hidden = b2.len() / 4;
            let b1 = w.take_vec("decoder.lstm.bias_ih_l0", 4 * hidden)?;
            let mut ih = CpuLinear::load_named(
                w,
                "decoder.lstm.weight_ih_l0",
                None,
                Some(4 * hidden),
                dec_dim,
            )?;
            ih.b = Some(b1.iter().zip(&b2).map(|(a, b)| a + b).collect());
            let hh = CpuLinear::load_named(
                w,
                "decoder.lstm.weight_hh_l0",
                None,
                Some(4 * hidden),
                hidden,
            )?;
            let proj =
                CpuLinear::load_named(w, "decoder.lstm_proj.weight", None, Some(dec_dim), hidden)?;
            let gate = w.take_scalar("decoder.lstm_gate_m.g")?;
            Some(Lstm {
                ih,
                hh,
                proj,
                gate,
                hidden,
            })
        } else {
            None
        };

        Ok(Self {
            dec_emb,
            dec_conv,
            dec_conv2,
            dec_dim,
            context,
            lang_dec,
            lstm,
            joiner,
            dur,
        })
    }

    pub fn new_state(&self, lang: usize) -> DecodingState {
        let ctx = vec![0u32; self.context];
        let n = self.lstm.as_ref().map_or(0, |l| l.hidden);
        let (mut h, mut c) = (vec![0.0f32; n], vec![0.0f32; n]);
        if let Some(l) = &self.lstm {
            l.step(self.emb_row(0), &mut h, &mut c);
        }
        let out = self.decoder_out(&ctx, &h, lang);
        DecodingState {
            ctx,
            out,
            h,
            c,
            lang,
            skip: 0,
            run: 0,
        }
    }

    fn emb_row(&self, id: u32) -> &[f32] {
        let i = id as usize;
        &self.dec_emb[i * self.dec_dim..(i + 1) * self.dec_dim]
    }

    fn decoder_y(&self, ctx: &[u32]) -> Vec<f32> {
        let d = self.dec_dim;
        let c = self.context;
        let slice = &ctx[ctx.len() - c..];
        if let Some(c2) = &self.dec_conv2 {
            let k2 = c2.k2;
            let k1 = c + 1 - k2;
            let mut h1 = vec![0.0f32; k2 * d];
            for t in 0..k2 {
                let h1_t = &mut h1[t * d..(t + 1) * d];
                for o in 0..d {
                    let g = o / 4;
                    let mut a = 0.0f32;
                    for i in 0..4 {
                        for k in 0..k1 {
                            a += self.dec_conv[(o * 4 + i) * k1 + k]
                                * self.emb_row(slice[t + k])[g * 4 + i];
                        }
                    }
                    h1_t[o] = a.max(0.0);
                }
            }
            let mut dw = vec![0.0f32; d];
            for o in 0..d {
                let mut a = c2.dw_b[o];
                for t in 0..k2 {
                    a += c2.dw_w[o * k2 + t] * h1[t * d + o];
                }
                dw[o] = a;
            }
            let vg = c2.lin_in.apply_one(&dw);
            let half = d / 2;
            let mut mid = vec![0.0f32; half];
            for j in 0..half {
                let g = vg[half + j];
                mid[j] = vg[j] * (g * sigmoid(g));
            }
            let res = c2.lin_out.apply_one(&mid);
            let mut y = h1[(k2 - 1) * d..k2 * d].to_vec();
            for o in 0..d {
                y[o] += c2.gate * res[o];
            }
            return y;
        }
        let mut y = vec![0.0f32; d];
        for o in 0..d {
            let g = o / 4;
            let mut a = 0.0f32;
            for i in 0..4 {
                for k in 0..c {
                    a += self.dec_conv[(o * 4 + i) * c + k] * self.emb_row(slice[k])[g * 4 + i];
                }
            }
            y[o] = a.max(0.0);
        }
        y
    }

    fn decoder_out(&self, ctx: &[u32], h: &[f32], lang: usize) -> Vec<f32> {
        let mut y = self.decoder_y(ctx);
        if let Some(l) = &self.lstm {
            let p = l.proj.apply_one(h);
            for (a, b) in y.iter_mut().zip(&p) {
                *a += l.gate * *b;
            }
        }
        if let Some(v) = self.lang_dec.get(lang) {
            for (a, b) in y.iter_mut().zip(v) {
                *a += *b;
            }
        }
        self.joiner.dec.apply_one(&y)
    }

    fn advance(&self, dec: &mut DecodingState, id: u32) {
        dec.ctx.push(id);
        if let Some(l) = &self.lstm {
            l.step(self.emb_row(id), &mut dec.h, &mut dec.c);
        }
        dec.out = self.decoder_out(&dec.ctx, &dec.h, dec.lang);
    }

    pub fn greedy(
        &self,
        enc: &[f32],
        t: usize,
        lang: usize,
        dec: &mut DecodingState,
        frame0: u32,
    ) -> Vec<Token> {
        if dec.lang != lang {
            dec.lang = lang;
            dec.out = self.decoder_out(&dec.ctx, &dec.h, lang);
        }
        if let Some(dur) = &self.dur {
            return self.greedy_tdt(dur, enc, t, lang, dec, frame0);
        }
        let ep = self.joiner.enc.apply_rows(enc, t);
        let jd = self.joiner.enc.out_dim;
        let (out, ids) = &self.joiner.out[lang];
        let mut toks = Vec::new();
        let mut h = vec![0.0f32; jd];
        for i in 0..t {
            for _ in 0..RNNT_MAX_SYM {
                let e = &ep[i * jd..(i + 1) * jd];
                for ((v, &e), &o) in h.iter_mut().zip(e).zip(&dec.out) {
                    *v = (e + o).tanh();
                }
                let logit = out.apply_one(&h);
                let (best, &m) = logit
                    .iter()
                    .enumerate()
                    .fold(
                        (0, &f32::NEG_INFINITY),
                        |a, b| if b.1 > a.1 { b } else { a },
                    );
                let id = ids[best];
                if id == 0 {
                    break;
                }
                let lse = log_sum_exp(&logit, m);
                toks.push(Token {
                    id,
                    frame: frame0 + i as u32,
                    logp: m - lse,
                });
                self.advance(dec, id);
            }
        }
        toks
    }

    fn greedy_tdt(
        &self,
        dur: &CpuLinear,
        enc: &[f32],
        t: usize,
        lang: usize,
        dec: &mut DecodingState,
        frame0: u32,
    ) -> Vec<Token> {
        let ep = self.joiner.enc.apply_rows(enc, t);
        let jd = self.joiner.enc.out_dim;
        let (out, ids) = &self.joiner.out[lang];
        let mut toks = Vec::new();
        let mut h = vec![0.0f32; jd];
        let argmax = |v: &[f32], from: usize| {
            (from..v.len()).fold(from, |a, j| if v[j] > v[a] { j } else { a })
        };
        let mut i = dec.skip;
        while i < t {
            let e = &ep[i * jd..(i + 1) * jd];
            for ((v, &e), &o) in h.iter_mut().zip(e).zip(&dec.out) {
                *v = (e + o).tanh();
            }
            let logit = out.apply_one(&h);
            let dl = dur.apply_one(&h);
            let best = argmax(&logit, 0);
            let id = ids[best];
            let mut d;
            if id == 0 {
                d = argmax(&dl, 1);
                dec.run = 0;
            } else {
                d = argmax(&dl, 0);
                let m = logit[best];
                let lse = log_sum_exp(&logit, m);
                toks.push(Token {
                    id,
                    frame: frame0 + i as u32,
                    logp: m - lse,
                });
                self.advance(dec, id);
                dec.run = if d == 0 { dec.run + 1 } else { 0 };
                if dec.run >= TDT_MAX_SYM {
                    d = 1;
                    dec.run = 0;
                }
            }
            i += d;
        }
        dec.skip = i - t;
        toks
    }

    pub fn search(&self, enc: &[f32], t: usize, lang: usize, beam: usize) -> Vec<Token> {
        if beam <= 1 {
            let mut dec = self.new_state(lang);
            return self.greedy(enc, t, lang, &mut dec, 0);
        }
        if let Some(dur) = &self.dur {
            self.beam_tdt(dur, enc, t, lang, beam)
        } else {
            self.beam_rnnt(enc, t, lang, beam)
        }
    }

    fn beam_rnnt(&self, enc: &[f32], t: usize, lang: usize, beam: usize) -> Vec<Token> {
        let ep = self.joiner.enc.apply_rows(enc, t);
        let jd = self.joiner.enc.out_dim;
        let (out, ids) = &self.joiner.out[lang];
        let mut hyps = vec![Hyp {
            dec: self.new_state(lang),
            logp: 0.0,
            toks: Vec::new(),
            pending: false,
        }];
        let mut h = vec![0.0f32; jd];
        for i in 0..t {
            let mut cand: Vec<(f32, usize, usize, f32)> = Vec::with_capacity(beam + 1);
            let e = &ep[i * jd..(i + 1) * jd];
            for (hi, hy) in hyps.iter().enumerate() {
                for ((v, &ev), &ov) in h.iter_mut().zip(e).zip(&hy.dec.out) {
                    *v = (ev + ov).tanh();
                }
                let logit = out.apply_one(&h);
                let m = logit.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = log_sum_exp(&logit, m);
                for (k, &v) in logit.iter().enumerate() {
                    let score = hy.logp + v - lse;
                    if cand.len() < beam || score.total_cmp(&cand.last().unwrap().0).is_gt() {
                        let pos = cand
                            .iter()
                            .position(|c| score.total_cmp(&c.0).is_gt())
                            .unwrap_or(cand.len());
                        cand.insert(pos, (score, hi, k, v - lse));
                        if cand.len() > beam {
                            cand.pop();
                        }
                    }
                }
            }
            let mut next: Vec<Hyp> = Vec::with_capacity(cand.len());
            for &(score, hi, k, lp) in &cand {
                let id = ids[k];
                let mut hy = hyps[hi].clone();
                hy.logp = score;
                if id != 0 {
                    hy.toks.push(Token {
                        id,
                        frame: i as u32,
                        logp: lp,
                    });
                    hy.pending = true;
                }
                if let Some(o) = next.iter_mut().find(|o| {
                    o.toks.len() == hy.toks.len()
                        && o.toks.iter().zip(&hy.toks).all(|(a, b)| a.id == b.id)
                }) {
                    let (a, b) = (o.logp.max(hy.logp), o.logp.min(hy.logp));
                    o.logp = a + (1.0 + (b - a).exp()).ln();
                } else {
                    next.push(hy);
                }
            }
            for hy in &mut next {
                if hy.pending {
                    let id = hy.toks.last().expect("pending has token").id;
                    self.advance(&mut hy.dec, id);
                    hy.pending = false;
                }
            }
            hyps = next;
        }
        hyps.into_iter()
            .max_by(|a, b| a.logp.total_cmp(&b.logp))
            .map(|h| h.toks)
            .unwrap_or_default()
    }

    fn beam_tdt(
        &self,
        dur: &CpuLinear,
        enc: &[f32],
        t: usize,
        lang: usize,
        beam: usize,
    ) -> Vec<Token> {
        if t == 0 {
            return Vec::new();
        }
        let ep = self.joiner.enc.apply_rows(enc, t);
        let jd = self.joiner.enc.out_dim;
        let (out, ids) = &self.joiner.out[lang];
        let same = |a: &Hyp, b: &Hyp| {
            a.toks.len() == b.toks.len() && a.toks.iter().zip(&b.toks).all(|(x, y)| x.id == y.id)
        };
        let push = |list: &mut Vec<Hyp>, hy: Hyp| {
            if let Some(o) = list.iter_mut().find(|o| same(o, &hy)) {
                let (a, b) = (o.logp.max(hy.logp), o.logp.min(hy.logp));
                o.logp = a + (1.0 + (b - a).exp()).ln();
            } else {
                list.push(hy);
            }
        };

        let mut buckets: Vec<Vec<Hyp>> = (0..t).map(|_| Vec::new()).collect();
        let mut done: Vec<Hyp> = Vec::new();
        buckets[0] = vec![Hyp {
            dec: self.new_state(lang),
            logp: 0.0,
            toks: Vec::new(),
            pending: false,
        }];
        let mut h = vec![0.0f32; jd];

        for i in 0..t {
            let mut cur = std::mem::take(&mut buckets[i]);
            let e = &ep[i * jd..(i + 1) * jd];
            for _round in 0..=TDT_MAX_SYM {
                if cur.is_empty() {
                    break;
                }
                cur.sort_by(|a, b| b.logp.total_cmp(&a.logp));
                cur.truncate(beam);
                for hy in &mut cur {
                    if hy.pending {
                        let id = hy.toks.last().expect("pending has token").id;
                        self.advance(&mut hy.dec, id);
                        hy.pending = false;
                    }
                }
                let mut stay: Vec<Hyp> = Vec::new();
                for hy in &cur {
                    for ((v, &ev), &ov) in h.iter_mut().zip(e).zip(&hy.dec.out) {
                        *v = (ev + ov).tanh();
                    }
                    let logit = out.apply_one(&h);
                    let dl = dur.apply_one(&h);
                    let mt = logit.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let lset = log_sum_exp(&logit, mt);
                    let md = dl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let lsed = log_sum_exp(&dl, md);

                    let kk = beam.min(logit.len());
                    let mut top: Vec<(f32, usize)> = Vec::with_capacity(kk + 1);
                    for (idx, &v) in logit.iter().enumerate() {
                        let lp = v - lset;
                        if top.len() < kk || lp > top.last().unwrap().0 {
                            let pos = top.iter().position(|&(x, _)| lp > x).unwrap_or(top.len());
                            top.insert(pos, (lp, idx));
                            if top.len() > kk {
                                top.pop();
                            }
                        }
                    }

                    let mut cand: Vec<(f32, usize, usize, f32)> = Vec::with_capacity(beam + 1);
                    for &(lp, k) in &top {
                        for (d, &dv) in dl.iter().enumerate() {
                            if ids[k] == 0 && d == 0 {
                                continue;
                            }
                            let score = hy.logp + lp + (dv - lsed);
                            if cand.len() < beam || score.total_cmp(&cand.last().unwrap().0).is_gt()
                            {
                                let pos = cand
                                    .iter()
                                    .position(|c| score.total_cmp(&c.0).is_gt())
                                    .unwrap_or(cand.len());
                                cand.insert(pos, (score, k, d, lp));
                                if cand.len() > beam {
                                    cand.pop();
                                }
                            }
                        }
                    }

                    for &(score, k, d, lp) in &cand {
                        let id = ids[k];
                        let mut nh = hy.clone();
                        nh.logp = score;
                        if id != 0 {
                            nh.toks.push(Token {
                                id,
                                frame: i as u32,
                                logp: lp,
                            });
                            nh.pending = true;
                        }
                        if d == 0 {
                            push(&mut stay, nh);
                        } else if i + d >= t {
                            push(&mut done, nh);
                        } else {
                            push(&mut buckets[i + d], nh);
                        }
                    }
                }
                cur = stay;
            }
            for mut hy in cur {
                if hy.pending {
                    let id = hy.toks.last().map_or(0, |x| x.id);
                    self.advance(&mut hy.dec, id);
                    hy.pending = false;
                }
                if i + 1 >= t {
                    push(&mut done, hy);
                } else {
                    push(&mut buckets[i + 1], hy);
                }
            }
        }
        done.into_iter()
            .max_by(|a, b| a.logp.total_cmp(&b.logp))
            .map(|h| h.toks)
            .unwrap_or_default()
    }
}
