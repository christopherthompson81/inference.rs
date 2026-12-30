//! Hearing a clip of a voice: the codec's half that turns samples into frames.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use inference_audio::mel::resample;
use inference_quant::GgufArchive;
use inference_tensor::{Device, Result};

use super::codec::{CodecWeights, Encoder, Frame, SAMPLE_RATE};
use super::gguf;
use crate::SpeechReference;

const LONGEST_CLIP_SECONDS: usize = 30;

type HeardClip = (Arc<SpeechReference>, Vec<Frame>);

enum Source {
    File(PathBuf),
    Gguf(Box<GgufArchive>),
}

pub(crate) struct Ear {
    source: Source,
    // the clip heard last, with its codes: a request often comes again with the same one
    heard: Mutex<Option<HeardClip>>,
    device: Device,
}

impl Ear {
    fn new(source: Source, device: &Device) -> Self {
        Self {
            source,
            heard: Mutex::new(None),
            device: device.clone(),
        }
    }

    pub fn of_file(codec: PathBuf, device: &Device) -> Self {
        Self::new(Source::File(codec), device)
    }

    pub fn of_gguf(mmproj: GgufArchive, device: &Device) -> Self {
        Self::new(Source::Gguf(Box::new(mmproj)), device)
    }

    pub fn hears(&self) -> bool {
        match &self.source {
            Source::File(_) => true,
            Source::Gguf(mmproj) => gguf::hears(mmproj),
        }
    }

    pub fn check(&self, clip: &SpeechReference) -> anyhow::Result<()> {
        anyhow::ensure!(!clip.pcm.is_empty(), "the reference clip is empty");
        anyhow::ensure!(
            self.hears(),
            "this mmproj was made without the codec's encoder and cannot clone a voice; convert it again"
        );
        Ok(())
    }

    /// Four times the size of the decoder and only for clips, so it is loaded when one is heard.
    pub fn encoder(&self) -> Result<Encoder> {
        let weights = match &self.source {
            Source::File(path) => CodecWeights::open(path, Encoder::reads, &self.device)?,
            Source::Gguf(mmproj) => gguf::encoder(mmproj, &self.device)?,
        };
        Encoder::new(&weights)
    }

    /// The frames of a clip's first half minute.
    pub fn heard(&self, clip: &Arc<SpeechReference>) -> anyhow::Result<Vec<Frame>> {
        let mut heard = self.heard.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((last, codes)) = heard.as_ref()
            && last == clip
        {
            return Ok(codes.clone());
        }
        let rate = u32::try_from(SAMPLE_RATE)?;
        let mut samples = resample(&clip.pcm, clip.sample_rate, rate)?.into_owned();
        if samples.len() > LONGEST_CLIP_SECONDS * SAMPLE_RATE {
            tracing::warn!(
                "Fish Audio's codec hears the first {LONGEST_CLIP_SECONDS} s of the clip"
            );
            samples.truncate(LONGEST_CLIP_SECONDS * SAMPLE_RATE);
        }
        let codes = self.encoder()?.encode(&samples)?;
        *heard = Some((clip.clone(), codes.clone()));
        Ok(codes)
    }
}
