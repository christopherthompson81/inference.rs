//! TinyASR (`TelegramMessenger/TinyASR`): causal Zipformer2 (`TZF3`) and Zapformer (`TZF7`)
//! ASR models with TDT / RNN-T decoding, supporting both `.tzf` / `.tzf.gz` runtime bundles
//! and float32 safetensors checkpoints on CPU and GPU.

pub mod decode;
pub mod fbank;
pub mod source;
pub mod tinylid;
pub mod tinypar;
pub mod zapformer;
pub mod zipformer;

use std::path::Path;

use inference_tensor::{Device, Error, Result, Tensor};

use crate::silero::SileroVad;
use crate::transcript::{
    ProgressFn, TimedText, Transcription, TranscriptionOptions, TranscriptionProgress,
};

use decode::{DecoderJoiner, DecodingState, EOU_TOKEN, Token};
use fbank::{BINS, Fbank, SAMPLE_RATE};
use source::WeightSource;
pub use source::{LangInfo, TZF_EXT, TinyAsrFiles, Units, is_tinyasr_config, is_tinyasr_file};
pub use tinylid::{LidMode, TinyLid, is_tinylid_file};
pub use tinypar::{TinyPar, is_tinypar_file};
use zapformer::ZapEncoder;
use zipformer::{ZipEncoder, ZipLayerState};

const FRAME_SECS: f64 = 0.04;
// Maximum segment length for a single full-context pass (30 s at 16 kHz).
const MAX_SEGMENT_SAMPLES: usize = 30 * SAMPLE_RATE as usize;

enum Encoder {
    Zipformer(ZipEncoder),
    Zapformer(ZapEncoder),
}

impl Encoder {
    fn d0(&self) -> usize {
        match self {
            Self::Zipformer(e) => e.d0,
            Self::Zapformer(e) => e.d0,
        }
    }

    fn enc_dim(&self) -> usize {
        match self {
            Self::Zipformer(e) => e.enc_dim,
            Self::Zapformer(e) => e.enc_dim,
        }
    }
}

/// Loaded TinyASR recognizer (Zipformer2 or Zapformer).
pub struct TinyAsr {
    encoder: Encoder,
    decoder: DecoderJoiner,
    lang_vecs: Vec<Tensor>,
    langs: Vec<LangInfo>,
    pieces: Vec<String>,
    left: usize,
    chunk: usize,
    fbank: Fbank,
    tinypar: Option<TinyPar>,
    device: Device,
}

impl TinyAsr {
    /// Loads a `.tzf` or `.tzf.gz` TinyASR runtime file onto `device`.
    pub fn load_tzf(path: &Path, device: &Device) -> Result<Self> {
        let src = WeightSource::from_tzf_file(path)?;
        Self::from_source(src, device)
    }

    /// Loads uncompressed `.tzf` bytes onto `device`.
    pub fn load_tzf_bytes(bytes: &[u8], device: &Device) -> Result<Self> {
        let src = WeightSource::from_tzf_bytes(bytes)?;
        Self::from_source(src, device)
    }

    /// Loads a float32 safetensors TinyASR checkpoint directory onto `device`.
    pub fn load_safetensors(files: &TinyAsrFiles, device: &Device) -> Result<Self> {
        let src = WeightSource::from_safetensors(files)?;
        Self::from_source(src, device)
    }

    fn from_source(mut w: WeightSource, device: &Device) -> Result<Self> {
        let left = w.c("left_context", 0, 1024)?;
        let chunk = w.c("chunk", 1, 512)?;
        let encoder = if w.is_zapformer() {
            Encoder::Zapformer(ZapEncoder::load(&mut w, device)?)
        } else {
            Encoder::Zipformer(ZipEncoder::load(&mut w, device)?)
        };
        let d0 = encoder.d0();
        let enc_dim = encoder.enc_dim();

        let langs = w.parse_langs()?;
        let n_langs = langs.len();
        let (_, le) = w.take_raw("lang_embed.weight")?;
        if le.len() < n_langs * d0 {
            return Err(Error::Msg("TinyASR lang_embed.weight too small".into()));
        }
        let mut lang_vecs = Vec::with_capacity(n_langs);
        for k in 0..n_langs {
            lang_vecs.push(Tensor::from_vec(
                le[k * d0..(k + 1) * d0].to_vec(),
                (1, d0),
                device,
            )?);
        }

        let pieces = std::mem::take(&mut w.pieces);
        let decoder = DecoderJoiner::load(&mut w, enc_dim, &langs, &pieces)?;

        Ok(Self {
            encoder,
            decoder,
            lang_vecs,
            langs,
            pieces,
            left,
            chunk,
            fbank: Fbank::new(),
            tinypar: None,
            device: device.clone(),
        })
    }

    /// Attaches a [`TinyPar`] model for automatic paragraph/line segmentation on long transcripts.
    pub fn with_tinypar(mut self, par: TinyPar) -> Self {
        self.tinypar = Some(par);
        self
    }

    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn languages(&self) -> Vec<String> {
        self.langs.iter().map(|l| l.code.clone()).collect()
    }

    pub fn can_stream(&self) -> bool {
        true
    }

    pub fn is_zapformer(&self) -> bool {
        matches!(self.encoder, Encoder::Zapformer(_))
    }

    /// Resolves a requested language code (e.g. `"en"`, `"ru-RU"`, `"uk"`) to its index.
    pub fn resolve_lang(&self, language: Option<&str>, identified: bool) -> Result<usize> {
        let Some(req) = language.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(0);
        };
        let norm = req.to_ascii_lowercase().replace('-', "_");
        if let Some(i) = self
            .langs
            .iter()
            .position(|l| l.code.eq_ignore_ascii_case(&norm))
        {
            return Ok(i);
        }
        let base = norm.split('_').next().unwrap_or(&norm);
        if let Some(i) = self
            .langs
            .iter()
            .position(|l| l.code.eq_ignore_ascii_case(base))
        {
            return Ok(i);
        }
        if identified {
            return Ok(0);
        }
        let supported = self.languages().join(", ");
        Err(Error::Msg(format!(
            "TinyASR model does not support language `{req}` (supported: {supported})"
        )))
    }

    /// Runs the full-context encoder on 16 kHz mono PCM, returning `(t_out, enc_dim)` on `self.device`.
    pub fn encode_full(&self, pcm: &[f32], language: Option<&str>) -> Result<Tensor> {
        let lang = self.resolve_lang(language, false)?;
        let t = Fbank::num_frames(pcm.len());
        if t < 16 {
            return Tensor::zeros(
                (0, self.encoder.enc_dim()),
                inference_tensor::DType::F32,
                &self.device,
            );
        }
        let feats = self.fbank.frames(pcm, 0, t);
        let feats_t = Tensor::from_vec(feats, (t, BINS), &self.device)?;
        match &self.encoder {
            Encoder::Zipformer(e) => e.encode_full(&feats_t, &self.lang_vecs[lang]),
            Encoder::Zapformer(e) => e.encode(&feats_t, &self.lang_vecs[lang], 0, 0),
        }
    }

    /// Transcribes mono PCM (resampled to 16 kHz if needed) with optional Silero VAD and progress callback.
    pub fn transcribe_reporting(
        &self,
        pcm: &[f32],
        sample_rate: u32,
        options: &TranscriptionOptions,
        vad: Option<&SileroVad>,
        progress: Option<&ProgressFn>,
    ) -> Result<Transcription> {
        let resampled;
        let pcm = if sample_rate != SAMPLE_RATE {
            resampled = inference_audio::mel::resample(pcm, sample_rate, SAMPLE_RATE)
                .map_err(|e| Error::Msg(e.to_string()))?;
            &resampled[..]
        } else {
            pcm
        };
        let lang_idx =
            self.resolve_lang(options.language.as_deref(), options.language_identified)?;
        let lang_code = self.langs[lang_idx].code.clone();
        let beam = options.beam_size.unwrap_or(1);
        let duration = pcm.len() as f64 / SAMPLE_RATE as f64;

        let windows: Vec<(usize, usize)> = if let Some(spans) = &options.spans {
            spans
                .iter()
                .map(|&(s, e)| {
                    let a = ((s * SAMPLE_RATE as f64).round() as usize).min(pcm.len());
                    let b = ((e * SAMPLE_RATE as f64).round() as usize).min(pcm.len());
                    (a, b.max(a))
                })
                .collect()
        } else if pcm.len() <= MAX_SEGMENT_SAMPLES && options.max_window_seconds.is_none() {
            vec![(0, pcm.len())]
        } else {
            let max_s = options
                .max_window_seconds
                .map(|s| ((s * SAMPLE_RATE as f64).round() as usize).max(SAMPLE_RATE as usize))
                .unwrap_or(MAX_SEGMENT_SAMPLES);
            plan_windows(pcm, max_s, vad)
        };

        let window_secs: Vec<(f64, f64)> = windows
            .iter()
            .map(|&(a, b)| (a as f64 / SAMPLE_RATE as f64, b as f64 / SAMPLE_RATE as f64))
            .collect();
        if let Some(cb) = progress
            && !cb(TranscriptionProgress::Started {
                duration,
                windows: &window_secs,
            })
        {
            return Err(Error::Msg(crate::transcript::TRANSCRIPTION_STOPPED.into()));
        }

        let mut all_tokens = Vec::new();
        let mut all_words = Vec::new();
        let mut texts = Vec::new();

        for (index, (&(a, b), &(start_s, end_s))) in windows.iter().zip(&window_secs).enumerate() {
            if let Some(resume) = options.resume_at
                && end_s <= resume
            {
                continue;
            }
            let seg = &pcm[a..b];
            let seg_tr = self.transcribe_segment(seg, lang_idx, beam, start_s)?;
            if let Some(cb) = progress
                && !cb(TranscriptionProgress::Window {
                    index,
                    start: start_s,
                    end: end_s,
                    transcript: &seg_tr,
                })
            {
                return Err(Error::Msg(crate::transcript::TRANSCRIPTION_STOPPED.into()));
            }
            if !seg_tr.text.is_empty() {
                texts.push(seg_tr.text);
            }
            all_tokens.extend(seg_tr.tokens);
            all_words.extend(seg_tr.words);
        }

        let (text, words) = if let Some(par) = &self.tinypar {
            par.format_words(all_words, &lang_code)?
        } else {
            (texts.join(" "), all_words)
        };
        Ok(Transcription {
            text,
            tokens: all_tokens,
            words,
            duration,
            language: Some(lang_code),
            segments: Vec::new(),
            spoken: None,
        })
    }

    pub fn transcribe(
        &self,
        pcm: &[f32],
        sample_rate: u32,
        options: &TranscriptionOptions,
    ) -> Result<Transcription> {
        self.transcribe_reporting(pcm, sample_rate, options, None, None)
    }

    fn transcribe_segment(
        &self,
        pcm: &[f32],
        lang_idx: usize,
        beam: usize,
        t0: f64,
    ) -> Result<Transcription> {
        let t = Fbank::num_frames(pcm.len());
        let duration = pcm.len() as f64 / SAMPLE_RATE as f64;
        if t < 16 {
            return Ok(Transcription {
                duration,
                language: Some(self.langs[lang_idx].code.clone()),
                ..Default::default()
            });
        }
        let feats = self.fbank.frames(pcm, 0, t);
        let feats_t = Tensor::from_vec(feats, (t, BINS), &self.device)?;
        let enc_t = match &self.encoder {
            Encoder::Zipformer(e) => e.encode_full(&feats_t, &self.lang_vecs[lang_idx])?,
            Encoder::Zapformer(e) => e.encode(&feats_t, &self.lang_vecs[lang_idx], 0, 0)?,
        };
        let te = enc_t.dim(0)?;
        let enc = enc_t.flatten_all()?.to_vec1::<f32>()?;
        let toks = self.decoder.search(&enc, te, lang_idx, beam);
        Ok(self.tokens_to_transcription(&toks, lang_idx, t0, duration))
    }

    fn tokens_to_transcription(
        &self,
        toks: &[Token],
        lang_idx: usize,
        t0: f64,
        duration: f64,
    ) -> Transcription {
        let lang = &self.langs[lang_idx];
        let mut timed_tokens = Vec::new();
        let mut timed_words: Vec<TimedText> = Vec::new();
        for tok in toks.iter().filter(|k| k.id != EOU_TOKEN) {
            let piece = self.pieces.get(tok.id as usize).map_or("", String::as_str);
            let ts = t0 + tok.frame as f64 * FRAME_SECS;
            let te = ts + FRAME_SECS;
            timed_tokens.push(TimedText {
                text: piece.to_string(),
                start: ts,
                end: te,
            });
            match timed_words.last_mut() {
                Some(last) if !piece.starts_with('▁') => {
                    last.text.push_str(piece);
                    last.end = te;
                }
                _ => {
                    let clean = piece.replace('▁', "");
                    if !clean.is_empty() {
                        timed_words.push(TimedText {
                            text: clean,
                            start: ts,
                            end: te,
                        });
                    }
                }
            }
        }
        if let Some((open_q, close_q)) = lang.quotes {
            let mut o_buf = [0u8; 4];
            let mut c_buf = [0u8; 4];
            let o_str = open_q.encode_utf8(&mut o_buf);
            let c_str = close_q.encode_utf8(&mut c_buf);
            for w in &mut timed_words {
                if w.text.contains(['«', '»']) {
                    w.text = w.text.replace('«', o_str).replace('»', c_str);
                }
            }
        }
        let text = timed_words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Transcription {
            text,
            tokens: timed_tokens,
            words: timed_words,
            duration,
            language: Some(lang.code.clone()),
            segments: Vec::new(),
            spoken: None,
        }
    }

    /// Starts a live streaming session.
    pub fn stream(&self, options: &TranscriptionOptions) -> Result<TinyAsrStream> {
        let lang = self.resolve_lang(options.language.as_deref(), options.language_identified)?;
        let zip_state = match &self.encoder {
            Encoder::Zipformer(e) => Some(e.new_stream_state(self.left)?),
            Encoder::Zapformer(_) => None,
        };
        Ok(TinyAsrStream {
            lang,
            audio: Vec::new(),
            audio0: 0,
            total_samples: 0,
            feats: Vec::new(),
            feat0: 0,
            nfeat: 0,
            chunks: 0,
            zip_state,
            processed: 0,
            zap_feats: Vec::new(),
            dec: self.decoder.new_state(lang),
            all_tokens: Vec::new(),
            emitted_text: String::new(),
            finished: false,
        })
    }

    /// Feeds 16 kHz mono audio into a streaming session, returning any newly decoded text delta.
    pub fn stream_push(&self, st: &mut TinyAsrStream, pcm: &[f32]) -> Result<String> {
        st.audio.extend_from_slice(pcm);
        st.total_samples += pcm.len();
        self.drain_stream(st)
    }

    /// Flushes remaining audio with tail silence padding and returns `(final_delta, full_transcription)`.
    pub fn stream_finish(&self, mut st: TinyAsrStream) -> Result<(String, Transcription)> {
        let win = 2 * self.chunk + 13;
        let pad_len = (win * 160).max(SAMPLE_RATE as usize);
        let pad = vec![0.0f32; pad_len];
        st.audio.extend_from_slice(&pad);
        let mut delta = self.drain_stream(&mut st)?;
        st.finished = true;
        delta.push_str(&self.drain_stream(&mut st)?);
        let duration = st.total_samples as f64 / SAMPLE_RATE as f64;
        let tr = self.tokens_to_transcription(&st.all_tokens, st.lang, 0.0, duration);
        Ok((delta, tr))
    }

    fn drain_stream(&self, st: &mut TinyAsrStream) -> Result<String> {
        let n = st.audio0 + st.audio.len();
        let ready = if st.finished {
            Fbank::num_frames(n)
        } else {
            Fbank::num_ready(n)
        };
        if ready > st.nfeat {
            let f = self.fbank.frames_at(&st.audio, st.audio0, st.nfeat, ready);
            st.feats.extend_from_slice(&f);
            st.nfeat = ready;
        }
        let win = 2 * self.chunk + 13;
        let step = 2 * self.chunk;
        let mut new_tokens = Vec::new();
        while st.chunks * step + win <= st.nfeat {
            let s = st.chunks * step - st.feat0;
            let chunk_feats = st.feats[s * BINS..(s + win) * BINS].to_vec();
            let toks = self.run_stream_chunk(st, &chunk_feats, win, step)?;
            new_tokens.extend(toks);
            st.chunks += 1;
        }
        let f0 = st.chunks * step;
        if f0 > st.feat0 {
            st.feats.drain(..(f0 - st.feat0) * BINS);
            st.feat0 = f0;
        }
        let a0 = (st.nfeat * 160).saturating_sub(120).max(st.audio0);
        if st.nfeat > 0 && a0 > st.audio0 {
            st.audio.drain(..a0 - st.audio0);
            st.audio0 = a0;
        }
        if new_tokens.is_empty() {
            return Ok(String::new());
        }
        st.all_tokens.extend_from_slice(&new_tokens);
        let full = self
            .tokens_to_transcription(&st.all_tokens, st.lang, 0.0, 0.0)
            .text;
        let delta = if let Some(rest) = full.strip_prefix(&st.emitted_text) {
            rest.to_string()
        } else {
            full.clone()
        };
        st.emitted_text = full;
        Ok(delta)
    }

    fn run_stream_chunk(
        &self,
        st: &mut TinyAsrStream,
        feats: &[f32],
        win: usize,
        step: usize,
    ) -> Result<Vec<Token>> {
        match &self.encoder {
            Encoder::Zipformer(e) => {
                let (embed_cache, states) = st
                    .zip_state
                    .as_mut()
                    .expect("zipformer stream has zip_state");
                let feats_t = Tensor::from_vec(feats.to_vec(), (win, BINS), &self.device)?;
                let masked: Vec<bool> = (0..self.left)
                    .map(|j| j + st.processed < self.left)
                    .collect();
                let t_chunk = self.chunk;
                st.processed += t_chunk;
                let enc_t = e.encode_chunk(
                    &feats_t,
                    &self.lang_vecs[st.lang],
                    embed_cache,
                    states,
                    self.left,
                    &masked,
                )?;
                let te = enc_t.dim(0)?;
                let enc = enc_t.flatten_all()?.to_vec1::<f32>()?;
                let frame0 = (st.chunks * t_chunk / 2) as u32;
                Ok(self.decoder.greedy(&enc, te, st.lang, &mut st.dec, frame0))
            }
            Encoder::Zapformer(z) => {
                let max_f = 2 * (self.left + self.chunk) + 13;
                if st.zap_feats.is_empty() {
                    st.zap_feats.extend_from_slice(&feats[..win * BINS]);
                } else {
                    let tail_start = (win - step) * BINS;
                    st.zap_feats
                        .extend_from_slice(&feats[tail_start..win * BINS]);
                    let cur_f = st.zap_feats.len() / BINS;
                    if cur_f > max_f {
                        st.zap_feats.drain(..(cur_f - max_f) * BINS);
                    }
                }
                let nf = st.zap_feats.len() / BINS;
                let feats_t = Tensor::from_vec(st.zap_feats.clone(), (nf, BINS), &self.device)?;
                let enc_t = z.encode(&feats_t, &self.lang_vecs[st.lang], self.chunk, self.left)?;
                let te = enc_t.dim(0)?;
                let out_step = (self.chunk / 2).max(1);
                let take = out_step.min(te);
                if take == 0 {
                    return Ok(Vec::new());
                }
                let end = te.saturating_sub(2).max(take);
                let start = end - take;
                let slice = enc_t
                    .narrow(0, start, take)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let frame0 = (st.chunks * out_step) as u32;
                Ok(self
                    .decoder
                    .greedy(&slice, take, st.lang, &mut st.dec, frame0))
            }
        }
    }
}

/// Live streaming state for [`TinyAsr`].
pub struct TinyAsrStream {
    lang: usize,
    audio: Vec<f32>,
    audio0: usize,
    total_samples: usize,
    feats: Vec<f32>,
    feat0: usize,
    nfeat: usize,
    chunks: usize,
    zip_state: Option<(Tensor, Vec<Vec<ZipLayerState>>)>,
    processed: usize,
    zap_feats: Vec<f32>,
    dec: DecodingState,
    all_tokens: Vec<Token>,
    emitted_text: String,
    finished: bool,
}

fn plan_windows(pcm: &[f32], max_samples: usize, vad: Option<&SileroVad>) -> Vec<(usize, usize)> {
    if let Some(vad) = vad
        && let Ok(va) = vad.detect(pcm, SAMPLE_RATE, &Default::default())
        && !va.segments.is_empty()
    {
        let mut windows = Vec::new();
        let mut cur: Option<(usize, usize)> = None;
        for span in va.segments {
            let s = ((span.start * SAMPLE_RATE as f64).round() as usize).min(pcm.len());
            let e = ((span.end * SAMPLE_RATE as f64).round() as usize).min(pcm.len());
            match cur {
                Some((a, b)) if e - a <= max_samples => cur = Some((a, e.max(b))),
                Some((a, b)) => {
                    windows.push((a, b));
                    cur = Some((s, e));
                }
                None => cur = Some((s, e)),
            }
        }
        if let Some((a, b)) = cur {
            windows.push((a, b));
        }
        if !windows.is_empty() {
            return windows;
        }
    }
    let mut windows = Vec::new();
    let mut pos = 0;
    while pos < pcm.len() {
        let end = (pos + max_samples).min(pcm.len());
        windows.push((pos, end));
        pos = end;
    }
    windows
}
