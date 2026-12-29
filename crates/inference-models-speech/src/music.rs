//! What a song is asked for by and comes out as, whatever model writes it.

use std::sync::Arc;

/// The error a song ends with when it is stopped.
pub const MUSIC_STOPPED: &str = "the song was stopped";

/// Whether to give a song up, asked before each part of the work.
pub type Stopped<'a> = &'a dyn Fn() -> bool;

/// The score a model writes before it sings.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, inference_json::FromJson,
)]
#[serde(rename_all = "snake_case")]
pub enum ScoreMode {
    /// The melody and its chords.
    #[default]
    Full,
    Melody,
    Off,
}

/// What one song is asked for beyond its style; a model refuses the fields it has no use for.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, inference_json::FromJson)]
pub struct MusicOptions {
    pub lyrics: Option<String>,
    /// Seconds to stop at if the song has not ended.
    pub max_duration: Option<f64>,
    pub seed: Option<u64>,
    pub guidance_scale: Option<f32>,
    pub steps: Option<usize>,
    pub score_mode: Option<ScoreMode>,
    /// ABC notation to sing in place of a score of the model's own.
    pub score: Option<String>,
}

#[derive(Clone, Debug)]
pub struct GeneratedMusic {
    /// Each channel's samples in turn.
    pub pcm: Arc<Vec<f32>>,
    pub rate: usize,
    pub channels: usize,
    /// The ABC notation it was sung from.
    pub score: Option<String>,
    /// Whether it ran to its limit before its end.
    pub cut: bool,
}
