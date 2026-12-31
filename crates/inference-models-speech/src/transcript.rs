/// A span of the transcript with its time in seconds.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TimedText {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// Speech a model made, one channel.
#[derive(Debug, Clone, PartialEq)]
pub struct Spoken {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct Transcription {
    pub text: String,
    /// The tokenizer's pieces, each at the frames that emitted it.
    pub tokens: Vec<TimedText>,
    /// Whitespace-separated words, punctuation attached.
    pub words: Vec<TimedText>,
    /// Seconds of audio transcribed.
    pub duration: f64,
    /// The language the model was told, or identified (Nemotron-3.5's tag, as `de-DE`).
    pub language: Option<String>,
    /// Spans a model times itself, with their speakers (VibeVoice-ASR Streaming's turns); none for a model whose
    /// words are timed.
    pub segments: Vec<inference_nn::loaders::TimedSegment>,
    /// The translation spoken, by a model that does when asked to (Hibiki).
    #[serde(skip)]
    pub spoken: Option<Spoken>,
}

/// What a windowed transcription reports as it goes.
pub enum TranscriptionProgress<'a> {
    /// The audio's length and the windows it is cut into, `(start, end)` seconds, before the first runs.
    Started {
        duration: f64,
        windows: &'a [(f64, f64)],
    },
    /// Window `index`'s transcript, its times where it sits in the whole audio.
    Window {
        index: usize,
        start: f64,
        end: f64,
        transcript: &'a Transcription,
    },
}

/// Told of a transcription's progress; `false` stops it before its next window, with [`TRANSCRIPTION_STOPPED`].
pub type ProgressFn = dyn Fn(TranscriptionProgress<'_>) -> bool + Send + Sync;

/// The error a transcription its progress stopped ends with.
pub const TRANSCRIPTION_STOPPED: &str = "the transcription was stopped";

/// What one transcription request asks for beyond its audio.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, inference_json::FromJson)]
pub struct TranscriptionOptions {
    /// The audio's language, for a model that takes one; others identify it themselves.
    pub language: Option<String>,
    /// `language` came from a language identifier rather than the request: one this model does not take transcribes
    /// as if unset.
    #[serde(default)]
    pub language_identified: bool,
    /// Beam search over this many hypotheses (Whisper, and a transducer: RNN-T, TDT); unset or 1 decodes greedily.
    pub beam_size: Option<usize>,
    /// Whisper's beam patience: finished hypotheses wait for `beam_size * patience` of them (1 when unset).
    #[serde(default)]
    pub patience: Option<f32>,
    /// Whisper's sampling temperature: unset or 0 decodes at 0 and falls back to 0.2, 0.4, ... 1.0 on a repetitive
    /// or improbable window, as OpenAI's `transcribe`; above 0, every window at that temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Text Whisper takes as what came before the audio (OpenAI's `initial_prompt`); VibeVoice-ASR's context (hotwords).
    #[serde(default)]
    pub prompt: Option<String>,
    /// Whisper conditions each window on the previous one's text (on unless `false`).
    #[serde(default)]
    pub condition_on_previous_text: Option<bool>,
    /// Write an English translation instead of a transcript, for a model that can.
    #[serde(default)]
    pub translate: bool,
    /// Speak the translation as well, for a model that can.
    #[serde(default)]
    pub speak: bool,
    /// Resume at this second: windows planned over the whole audio, those ending at or before it skipped, so the
    /// rest come out as in an uninterrupted run.
    #[serde(default)]
    pub resume_at: Option<f64>,
    /// Windows of at most this many seconds at any length of audio (cut at the VAD's silences, else the quietest
    /// moments); unset keeps the model's own plan.
    #[serde(default)]
    pub max_window_seconds: Option<f64>,
    /// These `(start, end)` seconds as the windows, each transcribed alone in place of the model's plan (overlaps
    /// allowed, starts in order).
    #[serde(default)]
    pub spans: Option<Vec<(f64, f64)>>,
    /// How Cohere Transcribe 2 writes speech down: `verbatim` (when unset) keeps fillers and repetitions, `clean`
    /// leaves them out.
    #[serde(default)]
    pub transcript_mode: Option<String>,
}
