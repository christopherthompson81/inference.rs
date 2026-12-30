//! What a song is asked for by and comes out as, whatever model writes it.

use std::sync::Arc;

use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use rand_isaac::Isaac64Rng;

/// The error a song ends with when it is stopped.
pub const MUSIC_STOPPED: &str = "the song was stopped";

/// Whether to give a song up, asked before each part of the work.
pub type Stopped<'a> = &'a dyn Fn() -> bool;

/// Fills latents with standard normal draws.
pub type Noise<'a> = &'a mut dyn FnMut(&mut [f32]);

const MAX_GUIDANCE: f32 = 20.0;

pub(crate) fn unless(stopped: Stopped) -> anyhow::Result<()> {
    anyhow::ensure!(!stopped(), MUSIC_STOPPED);
    Ok(())
}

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

impl MusicOptions {
    /// `max_duration` in a model's codes, `per_second` of them, or none when it is unset; `longest` is the most.
    pub(crate) fn most_codes(
        &self,
        per_second: usize,
        longest: usize,
    ) -> anyhow::Result<Option<usize>> {
        let Some(seconds) = self.max_duration else {
            return Ok(None);
        };
        #[allow(clippy::cast_precision_loss)]
        let (rate, longest) = (per_second as f64, longest as f64 / per_second as f64);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let codes = (seconds * rate) as usize;
        anyhow::ensure!(
            codes > 0 && seconds <= longest,
            "`max_duration` must be from {} to {longest} seconds",
            1.0 / rate
        );
        Ok(Some(codes))
    }

    pub(crate) fn guidance(&self) -> anyhow::Result<Option<f32>> {
        anyhow::ensure!(
            self.guidance_scale
                .is_none_or(|guidance| (0.0..=MAX_GUIDANCE).contains(&guidance)),
            "`guidance_scale` must be from 0 to {MAX_GUIDANCE}"
        );
        Ok(self.guidance_scale)
    }

    pub(crate) fn steps(&self) -> anyhow::Result<Option<usize>> {
        anyhow::ensure!(self.steps != Some(0), "`steps` must be at least 1");
        Ok(self.steps)
    }

    /// What a song's codes are drawn by, and its noise: a stream of its own, the same whatever was written.
    pub(crate) fn streams(&self) -> (Isaac64Rng, impl FnMut(&mut [f32]) + use<>) {
        let seed = self.seed.unwrap_or_else(rand::random);
        let mut noise = Isaac64Rng::seed_from_u64(!seed);
        (
            Isaac64Rng::seed_from_u64(seed),
            move |draws: &mut [f32]| {
                draws.fill_with(|| StandardNormal.sample(&mut noise));
            },
        )
    }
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
