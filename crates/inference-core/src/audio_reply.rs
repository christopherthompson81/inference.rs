//! A chat reply that is spoken: what is refused beside it, and the model's samples as the response's `audio`.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use inference_models_speech::utils::{pcm16_bytes, write_pcm_as_wav};
use inference_nn::{
    media_inputs::audio_reply::{AudioReplyHandle, AudioReplyOptions},
    paged_attention::block_hash::ExtraHashKey,
};
use inference_protocol::{
    request::AudioReplyFormat,
    response::{ReplyAudio, ReplyAudioDelta},
};
use inference_tensor::{Error, Result};

use crate::{NormalRequest, request::Constraint, sequence::Sequence};

/// A request's spoken reply.
#[derive(Clone, Debug, serde::Serialize, inference_json::FromJson)]
pub struct AudioReplyRequest {
    pub options: AudioReplyOptions,
    pub format: AudioReplyFormat,
}

/// A sequence's spoken reply as its response names it.
pub(crate) struct SpokenReply {
    id: String,
    format: AudioReplyFormat,
    announced: bool,
}

impl SpokenReply {
    pub fn new(format: AudioReplyFormat) -> Self {
        Self {
            id: format!("audio_{:032x}", rand::random::<u128>()),
            format,
            announced: false,
        }
    }

    /// Frames share a placeholder token, so blocks that hold them match this reply's own tokens alone.
    pub fn block_hash_key(&self) -> ExtraHashKey {
        ExtraHashKey::CacheSalt(self.id.clone())
    }
}

/// Why `request` cannot be spoken, where something it asks for only works on text.
pub(crate) fn unspeakable(request: &NormalRequest) -> Option<String> {
    let has_processors = request
        .logits_processors
        .as_ref()
        .is_some_and(|processors| !processors.is_empty())
        || request.sampling_params.no_repeat_ngram_size.is_some();
    let tools = request
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty())
        || request.tool_choice.is_some()
        || !request.host_tools.is_empty()
        || request.enable_code_execution
        || request.enable_shell;
    let refused = [
        (tools, "tools"),
        (request.web_search_options.is_some(), "web search"),
        (request.files.is_some(), "output files"),
        (
            !matches!(request.constraint, Constraint::None),
            "a grammar or response format",
        ),
        (request.return_logprobs, "logprobs"),
        (request.sampling_params.n_choices > 1, "n above 1"),
        (has_processors, "logits processors"),
        (
            request.is_streaming
                && request
                    .audio_reply
                    .as_ref()
                    .is_some_and(|reply| reply.format != AudioReplyFormat::Pcm16),
            "a streamed format other than pcm16",
        ),
    ];
    refused
        .into_iter()
        .find_map(|(asked, name)| asked.then(|| format!("a reply with audio does not take {name}")))
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since: Duration| since.as_secs())
}

fn encode(format: AudioReplyFormat, samples: &[f32], rate: usize) -> Result<String> {
    Ok(STANDARD.encode(match format {
        AudioReplyFormat::Pcm16 => pcm16_bytes(samples),
        AudioReplyFormat::Wav => {
            let mut wav = Vec::new();
            let rate = u32::try_from(rate).map_err(Error::wrap)?;
            write_pcm_as_wav(&mut wav, samples, rate, 1)?;
            wav
        }
    }))
}

/// The samples `reply` has ready and their rate.
fn take_samples(reply: &AudioReplyHandle, last: bool) -> Result<(Vec<f32>, usize)> {
    let mut reply = reply.lock();
    Ok((reply.take_samples(last)?, reply.sample_rate()))
}

/// The whole reply, with its text as the transcript; `None` for one that is not spoken.
pub(crate) fn finished_audio(seq: &Sequence, transcript: &str) -> Result<Option<ReplyAudio>> {
    let (Some(spoken), Some(reply)) = (&seq.spoken, &seq.multimodal.audio_reply) else {
        return Ok(None);
    };
    let (samples, rate) = take_samples(reply, true)?;
    Ok(Some(ReplyAudio {
        id: spoken.id.clone(),
        data: encode(spoken.format, &samples, rate)?,
        transcript: transcript.to_string(),
        // replies are not kept to be named by a later request
        expires_at: now(),
    }))
}

/// What a step adds to a streamed spoken reply, a delta each; the last one of a reply holds when it expires.
pub(crate) fn audio_deltas(
    seq: &mut Sequence,
    transcript: &str,
    last: bool,
) -> Result<Vec<ReplyAudioDelta>> {
    let (Some(spoken), Some(reply)) = (&mut seq.spoken, &seq.multimodal.audio_reply) else {
        return Ok(Vec::new());
    };
    let (samples, rate) = take_samples(reply, last)?;
    let mut deltas = Vec::new();
    if !transcript.is_empty() {
        deltas.push(ReplyAudioDelta {
            transcript: Some(transcript.to_string()),
            ..Default::default()
        });
    }
    if !samples.is_empty() {
        deltas.push(ReplyAudioDelta {
            data: Some(encode(spoken.format, &samples, rate)?),
            ..Default::default()
        });
    }
    if last {
        deltas.push(ReplyAudioDelta {
            expires_at: Some(now()),
            ..Default::default()
        });
    }
    if let Some(first) = deltas.first_mut().filter(|_| !spoken.announced) {
        first.id = Some(spoken.id.clone());
        spoken.announced = true;
    }
    Ok(deltas)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replies_share_no_cached_blocks() {
        let key = || SpokenReply::new(AudioReplyFormat::Wav).block_hash_key();
        assert_ne!(key(), key());
    }
}
