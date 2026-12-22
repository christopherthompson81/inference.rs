//! Rule-based duration estimator (`RuleDurationEstimator`): predicts the number of
//! 25 fps codec frames for target text, optionally scaled by a reference clip's speaking rate.

/// Estimates target audio length in codec frames before masked-diffusion sampling.
#[derive(Debug, Clone, Copy)]
pub struct RuleDurationEstimator {
    /// Codec frames per second (25.0 for Higgs Audio v2: 24 kHz / hop 960).
    pub frame_rate: f32,
    /// Fallback speaking rate in weighted character units per second when no reference is given.
    pub default_units_per_sec: f32,
    /// Lower and upper bounds on generated frame count.
    pub min_frames: usize,
    pub max_frames: usize,
}

impl Default for RuleDurationEstimator {
    fn default() -> Self {
        Self {
            frame_rate: 25.0,
            default_units_per_sec: 12.0,
            min_frames: 12,
            max_frames: 1500,
        }
    }
}

impl RuleDurationEstimator {
    /// Computes weighted speaking length for a string, counting CJK/syllabic scripts higher
    /// than ASCII letters and punctuation pauses.
    pub fn weighted_units(text: &str) -> f32 {
        let mut units = 0.0_f32;
        for ch in text.chars() {
            if ch.is_whitespace() {
                units += 0.2;
            } else if matches!(ch, '.' | '!' | '?' | ';' | '。' | '！' | '？') {
                units += 1.5;
            } else if matches!(ch, ',' | ':' | '，' | '、' | '；') {
                units += 0.8;
            } else if is_cjk(ch) {
                units += 1.8;
            } else if ch.is_alphanumeric() {
                units += 1.0;
            } else {
                units += 0.4;
            }
        }
        units.max(1.0)
    }

    /// Estimates the frame count for `target_text`.
    /// When `ref_text` and `ref_frames` are both provided, the speaking rate measured from
    /// the reference clip drives the target duration.
    pub fn estimate(
        &self,
        target_text: &str,
        ref_text: Option<&str>,
        ref_frames: Option<usize>,
    ) -> usize {
        let target_units = Self::weighted_units(target_text);
        let rate_frames_per_unit = match (ref_text, ref_frames) {
            (Some(rt), Some(rf)) if rf > 0 => {
                let ref_units = Self::weighted_units(rt);
                #[allow(clippy::cast_precision_loss)]
                let rf_f = rf as f32;
                (rf_f / ref_units).clamp(0.4, 8.0)
            }
            _ => self.frame_rate / self.default_units_per_sec.max(1.0),
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let est = (target_units * rate_frames_per_unit).ceil() as usize;
        est.clamp(self.min_frames, self.max_frames)
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF // Hiragana & Katakana
            | 0x3400..=0x4DBF // CJK Unified Ext A
            | 0x4E00..=0x9FFF // CJK Unified
            | 0xAC00..=0xD7AF // Hangul Syllables
    )
}
