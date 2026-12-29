//! Clips a causal model hears while they are recorded: their embeddings, kept until a request brings the clip.

use std::collections::HashMap;

use inference_nn::model::{CausalAudio, HearingState};
use inference_tensor::Tensor;

use crate::{
    pipeline::Pipeline,
    request::{HearAudioOp, HeardAudio},
};

/// The clips requests brought whose embeddings were ready.
pub(super) const HEARD_CLIPS_METRIC: &str = "inference_heard_audio_clips_total";

struct HeardClip {
    samples: usize,
    embeddings: Vec<Tensor>,
    progress: Progress,
}

enum Progress {
    Hearing(HearingState),
    /// the whole clip's `audio_hash`
    Ended(u64),
}

/// The clips one engine's model has heard, by the numbers their callers gave them.
#[derive(Default)]
pub(super) struct HeardClips(HashMap<u64, HeardClip>);

impl HeardClips {
    pub(super) fn step(
        &mut self,
        pipeline: &dyn Pipeline,
        clip: u64,
        op: &HearAudioOp,
    ) -> anyhow::Result<HeardAudio> {
        let (start, samples, end) = match op {
            HearAudioOp::Hear {
                start,
                samples,
                end,
            } => (*start, samples, *end),
            HearAudioOp::Forget => {
                self.0.remove(&clip);
                return Ok(HeardAudio::Forgotten);
            }
        };
        let Some(model) = pipeline.causal_audio() else {
            return Ok(HeardAudio::Refused(format!(
                "`{}` does not hear audio as it is recorded: its audio encoder, if it has one, takes a whole clip. Send \
                 the clip with the request",
                pipeline.name()
            )));
        };
        let sample_rate = model.sample_rate();
        // out of the map while it hears, so an error or a panic leaves no half-heard clip behind
        let mut heard = match self.0.remove(&clip) {
            Some(heard) => heard,
            None => HeardClip {
                samples: 0,
                embeddings: Vec::new(),
                progress: Progress::Hearing(model.start_hearing()?),
            },
        };
        // samples that do not follow the ones held are left unheard, and the caller learns where to go on from
        if heard.samples == start {
            heard.hear(model, samples, end)?;
        }
        let samples = heard.samples;
        let ended = matches!(heard.progress, Progress::Ended(_));
        self.0.insert(clip, heard);
        Ok(HeardAudio::Heard {
            sample_rate,
            samples,
            ended,
        })
    }

    /// The embeddings of those of `hashes` whose clips have been heard to their end.
    pub(super) fn of(&self, hashes: &[u64]) -> HashMap<u64, Tensor> {
        self.0
            .values()
            .filter_map(|heard| match heard.progress {
                Progress::Ended(hash) if hashes.contains(&hash) => {
                    Some((hash, heard.embeddings.first()?.clone()))
                }
                _ => None,
            })
            .collect()
    }
}

impl HeardClip {
    fn hear(
        &mut self,
        model: &dyn CausalAudio,
        samples: &[f32],
        end: Option<u64>,
    ) -> anyhow::Result<()> {
        let Progress::Hearing(state) = &mut self.progress else {
            return Ok(());
        };
        self.embeddings
            .extend(model.hear(state, samples, end.is_some())?);
        self.samples += samples.len();
        if let Some(hash) = end {
            if !self.embeddings.is_empty() {
                self.embeddings = vec![Tensor::cat(&self.embeddings, 0)?];
            }
            self.progress = Progress::Ended(hash);
        }
        Ok(())
    }
}
