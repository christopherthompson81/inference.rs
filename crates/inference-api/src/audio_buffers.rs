//! Audio buffers: a clip pushed while it is recorded, encoded by the model as it arrives, which a chat request then names
//! (`buffer://<id>`) in place of a clip.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use inference_core::{
    AudioInput, HearAudioOp, HearAudioRequest, HeardAudio, InferenceRs, Request, audio_hash,
};
use serde::Serialize;
use utoipa::ToSchema;

use crate::{
    api_error::{ApiError, ApiErrorKind},
    dispatch::send_request_with_model,
    lora_routing::DEFAULT_MODEL_ID,
    openai::AudioBufferRequest,
    types::SharedInferenceRsState,
};

/// A request names a buffer as `buffer://<id>` where it would name a clip's URL.
pub const BUFFER_PREFIX: &str = "buffer://";
/// The longest clip a buffer takes.
pub const MAX_BUFFER_SECONDS: usize = 10 * 60;
/// The buffers one owner may have at once; the callers of an unscoped engine are one owner.
pub const MAX_BUFFERS_PER_OWNER: usize = 16;
/// The buffers an engine holds at once.
pub const MAX_BUFFERS: usize = 64;
const DEFAULT_EXPIRY: Duration = Duration::from_secs(10 * 60);
const MAX_EXPIRY: Duration = Duration::from_secs(60 * 60);
const BUFFER_OBJECT: &str = "audio_buffer";
const DELETED_OBJECT: &str = "audio_buffer.deleted";
// a push, the engine's own count, and the samples again from there
const HEAR_ATTEMPTS: usize = 3;

static NEXT_CLIP: AtomicU64 = AtomicU64::new(1);

/// A buffer as its client sees it.
#[derive(Clone, Debug, Serialize, ToSchema)]
pub struct AudioBufferObject {
    pub id: String,
    pub object: &'static str,
    /// What a chat request's `audio_url` part gives as its `url` to use the buffer.
    pub url: String,
    pub model: String,
    /// The rate of the mono audio pushed, which is the model's own.
    pub sample_rate: u32,
    /// The seconds pushed so far.
    pub duration: f64,
    /// A request has used the buffer, so it takes no more audio.
    pub ended: bool,
    pub created_at: u64,
    /// When it goes away unless it is used before.
    pub expires_at: u64,
}

#[derive(Clone, Debug, Serialize, ToSchema)]
pub struct AudioBufferDeleted {
    pub id: String,
    pub object: &'static str,
    pub deleted: bool,
}

struct Recording {
    samples: Vec<f32>,
    /// how many of them the model has encoded, as far as its engine last said
    heard: usize,
    ended: bool,
    /// deleted or expired while a push or a request waited for it, which must not have the model hear it again
    closed: bool,
}

struct Buffer {
    id: String,
    owner: Option<String>,
    /// the model it opened on, not an alias or the default, which could later name another
    model: String,
    /// the engine's name for it
    clip: u64,
    sample_rate: u32,
    created_at: SystemTime,
    expiry: Duration,
    last_used: Mutex<Instant>,
    /// held through each push, so a request that names the buffer hears every push before it
    recording: tokio::sync::Mutex<Recording>,
}

/// An engine's open buffers, each seen by its owner alone.
#[derive(Default)]
pub(crate) struct AudioBuffers(Mutex<HashMap<String, Arc<Buffer>>>);

/// The buffers a request's sources may name.
#[derive(Clone)]
pub(crate) struct OwnedBuffers {
    pub buffers: Arc<AudioBuffers>,
    pub state: SharedInferenceRsState,
    pub owner: Option<String>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn invalid(message: String, code: &str, param: &str) -> ApiError {
    ApiError::new(
        ApiErrorKind::InvalidRequest,
        message,
        Some(code),
        Some(param),
    )
}

async fn hear(
    state: &SharedInferenceRsState,
    model: &str,
    clip: u64,
    op: HearAudioOp,
) -> Result<HeardAudio, ApiError> {
    let failed = |error: inference_core::InferenceRsError| {
        InferenceRs::maybe_log_error(state.clone(), &error);
        ApiError::from_error(&error, ApiErrorKind::Internal)
    };
    state.make_resident(Some(model)).await.map_err(failed)?;
    let (response, mut heard) = tokio::sync::mpsc::channel(1);
    let request = Request::HearAudio(HearAudioRequest { clip, op, response });
    send_request_with_model(state, request, Some(model))
        .await
        .map_err(failed)?;
    match heard.recv().await {
        Some(Ok(HeardAudio::Refused(why))) => {
            Err(invalid(why, "audio_buffers_unsupported", "model"))
        }
        Some(Ok(heard)) => Ok(heard),
        Some(Err(error)) => {
            tracing::error!("encoding buffered audio: {error:#}");
            Err(ApiError::model_failure(&format!("{error:#}")))
        }
        None => Err(ApiError::internal()),
    }
}

// drops what the model's engine keeps of `clip`; an unloaded model keeps nothing, and is not loaded for it
async fn forget(state: &SharedInferenceRsState, model: &str, clip: u64) {
    if state.is_model_loaded(model).unwrap_or(false) {
        let _ = hear(state, model, clip, HearAudioOp::Forget).await;
    }
}

fn not_found(id: &str) -> ApiError {
    ApiError::new(
        ApiErrorKind::NotFound,
        format!("Audio buffer '{id}' not found or expired."),
        Some("audio_buffer_not_found"),
        Some("audio_buffer_id"),
    )
}

impl Buffer {
    /// The recording once the pushes before are through, unless the buffer has gone meanwhile.
    async fn open(&self) -> Result<tokio::sync::MutexGuard<'_, Recording>, ApiError> {
        let recording = self.recording.lock().await;
        match recording.closed {
            true => Err(not_found(&self.id)),
            false => Ok(recording),
        }
    }

    // behind the push or request that has the recording, so the model hears nothing of the clip after it forgets it
    async fn close(&self, state: &SharedInferenceRsState) {
        let mut recording = self.recording.lock().await;
        recording.closed = true;
        forget(state, &self.model, self.clip).await;
    }

    fn expires_in(&self) -> Duration {
        self.expiry.saturating_sub(lock(&self.last_used).elapsed())
    }

    fn touch(&self) {
        *lock(&self.last_used) = Instant::now();
    }

    fn describe(&self, recording: &Recording) -> AudioBufferObject {
        let unix = |time: SystemTime| {
            time.duration_since(UNIX_EPOCH)
                .map_or(0, |since| since.as_secs())
        };
        AudioBufferObject {
            id: self.id.clone(),
            object: BUFFER_OBJECT,
            url: format!("{BUFFER_PREFIX}{}", self.id),
            model: self.model.clone(),
            sample_rate: self.sample_rate,
            duration: recording.samples.len() as f64 / f64::from(self.sample_rate),
            ended: recording.ended,
            created_at: unix(self.created_at),
            expires_at: unix(SystemTime::now() + self.expires_in()),
        }
    }

    /// Has the model encode what it has not: the samples since the last push, or all of them if its engine started anew.
    async fn catch_up(
        &self,
        state: &SharedInferenceRsState,
        recording: &mut Recording,
    ) -> Result<(), ApiError> {
        let end = recording
            .ended
            .then(|| audio_hash(&recording.samples, self.sample_rate));
        let total = recording.samples.len();
        for _ in 0..HEAR_ATTEMPTS {
            let op = HearAudioOp::Hear {
                start: recording.heard,
                samples: recording.samples[recording.heard..].to_vec(),
                end,
            };
            let HeardAudio::Heard { samples, ended, .. } =
                hear(state, &self.model, self.clip, op).await?
            else {
                return Err(ApiError::internal());
            };
            recording.heard = samples;
            if samples == total && ended == recording.ended {
                return Ok(());
            }
        }
        Err(ApiError::internal())
    }
}

impl AudioBuffers {
    fn admit(&self, buffer: Arc<Buffer>) -> Result<(), ApiError> {
        let mut buffers = lock(&self.0);
        let owned = buffers
            .values()
            .filter(|other| other.owner == buffer.owner)
            .count();
        if owned >= MAX_BUFFERS_PER_OWNER || buffers.len() >= MAX_BUFFERS {
            return Err(ApiError::new(
                ApiErrorKind::RateLimited,
                format!(
                    "{owned} audio buffers are open of the {MAX_BUFFERS_PER_OWNER} a client may have, and {} of the \
                     server's {MAX_BUFFERS}; delete one, or wait for one to expire",
                    buffers.len()
                ),
                Some("too_many_audio_buffers"),
                None,
            ));
        }
        buffers.insert(buffer.id.clone(), buffer);
        Ok(())
    }

    fn find(&self, id: &str, owner: Option<&str>) -> Result<Arc<Buffer>, ApiError> {
        lock(&self.0)
            .get(id)
            .filter(|buffer| buffer.owner.as_deref() == owner && !buffer.expires_in().is_zero())
            .cloned()
            .ok_or_else(|| not_found(id))
    }

    // removes the buffer once it has gone unused for its expiry, without keeping the engine alive for it
    fn watch(self: &Arc<Self>, state: &SharedInferenceRsState, buffer: &Arc<Buffer>) {
        let (buffers, state) = (Arc::downgrade(self), Arc::downgrade(state));
        let buffer: Weak<Buffer> = Arc::downgrade(buffer);
        tokio::spawn(async move {
            while let Some(open) = buffer.upgrade() {
                let left = open.expires_in();
                if left.is_zero() {
                    if let Some(buffers) = buffers.upgrade() {
                        lock(&buffers.0).remove(&open.id);
                    }
                    if let Some(state) = state.upgrade() {
                        open.close(&state).await;
                    }
                    return;
                }
                drop(open);
                tokio::time::sleep(left).await;
            }
        });
    }
}

impl OwnedBuffers {
    fn find(&self, id: &str) -> Result<Arc<Buffer>, ApiError> {
        self.buffers.find(id, self.owner.as_deref())
    }

    pub(crate) async fn open(
        &self,
        request: AudioBufferRequest,
    ) -> Result<AudioBufferObject, ApiError> {
        let expiry = request
            .expires_after_seconds
            .map_or(DEFAULT_EXPIRY, Duration::from_secs);
        if expiry.is_zero() || expiry > MAX_EXPIRY {
            return Err(invalid(
                format!(
                    "`expires_after_seconds` must be 1 to {}",
                    MAX_EXPIRY.as_secs()
                ),
                "invalid_expiry",
                "expires_after_seconds",
            ));
        }
        let named = (request.model != DEFAULT_MODEL_ID).then_some(request.model.as_str());
        let model = self
            .state
            .resolve_alias_or_default(named)
            .map_err(|error| ApiError::from_error(&error, ApiErrorKind::NotFound))?;
        InferenceRs::maybe_log_request(
            self.state.clone(),
            serde_json::to_string(&request).unwrap_or_default(),
        );
        let clip = NEXT_CLIP.fetch_add(1, Ordering::Relaxed);
        let begin = HearAudioOp::Hear {
            start: 0,
            samples: Vec::new(),
            end: None,
        };
        let HeardAudio::Heard { sample_rate, .. } = hear(&self.state, &model, clip, begin).await?
        else {
            return Err(ApiError::internal());
        };
        let buffer = Arc::new(Buffer {
            id: format!("audiobuf-{}", uuid::Uuid::new_v4().simple()),
            owner: self.owner.clone(),
            model,
            clip,
            sample_rate,
            created_at: SystemTime::now(),
            expiry,
            last_used: Mutex::new(Instant::now()),
            recording: tokio::sync::Mutex::new(Recording {
                samples: Vec::new(),
                heard: 0,
                ended: false,
                closed: false,
            }),
        });
        let admitted = match request.sample_rate {
            // resampled in pieces, a clip is not sample for sample what it is resampled whole
            Some(rate) if rate != sample_rate => Err(invalid(
                format!(
                    "`{}` hears audio at {sample_rate} Hz; resample to it, or leave `sample_rate` out",
                    buffer.model
                ),
                "invalid_sample_rate",
                "sample_rate",
            )),
            _ => self.buffers.admit(buffer.clone()),
        };
        if let Err(refused) = admitted {
            forget(&self.state, &buffer.model, clip).await;
            return Err(refused);
        }
        self.buffers.watch(&self.state, &buffer);
        let recording = buffer.recording.lock().await;
        Ok(buffer.describe(&recording))
    }

    pub(crate) async fn describe(&self, id: &str) -> Result<AudioBufferObject, ApiError> {
        let buffer = self.find(id)?;
        let recording = buffer.open().await?;
        Ok(buffer.describe(&recording))
    }

    pub(crate) async fn push(&self, id: &str, pcm: &[f32]) -> Result<AudioBufferObject, ApiError> {
        let buffer = self.find(id)?;
        let mut recording = buffer.open().await?;
        if recording.ended {
            return Err(ApiError::new(
                ApiErrorKind::Conflict,
                format!(
                    "A request has used audio buffer '{id}', which ended it. Open another for more audio."
                ),
                Some("audio_buffer_ended"),
                Some("audio_buffer_id"),
            ));
        }
        let before = recording.samples.len();
        if before + pcm.len() > MAX_BUFFER_SECONDS * buffer.sample_rate as usize {
            return Err(ApiError::new(
                ApiErrorKind::PayloadTooLarge,
                format!("An audio buffer holds at most {MAX_BUFFER_SECONDS} seconds."),
                Some("audio_buffer_full"),
                Some("audio"),
            ));
        }
        buffer.touch();
        recording.samples.extend_from_slice(pcm);
        let heard = buffer.catch_up(&self.state, &mut recording).await;
        buffer.touch();
        if let Err(error) = heard {
            // a client that pushes the same audio again must not find it there twice
            recording.samples.truncate(before);
            recording.heard = 0;
            forget(&self.state, &buffer.model, buffer.clip).await;
            return Err(error);
        }
        Ok(buffer.describe(&recording))
    }

    pub(crate) async fn delete(&self, id: &str) -> Result<AudioBufferDeleted, ApiError> {
        let buffer = self.find(id)?;
        lock(&self.buffers.0).remove(id);
        // finishes even when its caller goes away
        let state = self.state.clone();
        let closed = tokio::spawn(async move { buffer.close(&state).await });
        closed.await.map_err(|_| ApiError::internal())?;
        Ok(AudioBufferDeleted {
            id: id.to_string(),
            object: DELETED_OBJECT,
            deleted: true,
        })
    }

    /// The buffer as a request's clip, which ends it.
    pub(crate) async fn clip(&self, id: &str) -> Result<AudioInput, ApiError> {
        let buffer = self.find(id)?;
        let mut recording = buffer.open().await?;
        if recording.samples.is_empty() {
            return Err(invalid(
                format!("Audio buffer '{id}' holds no audio yet."),
                "audio_buffer_empty",
                "audio_buffer_id",
            ));
        }
        recording.ended = true;
        buffer.touch();
        // without its embeddings the clip is encoded with the prompt, so neither a failure nor an unloaded model matters
        if self.state.is_model_loaded(&buffer.model).unwrap_or(false)
            && let Err(error) = buffer.catch_up(&self.state, &mut recording).await
        {
            tracing::warn!(
                "audio buffer {id} goes to its request unencoded: {}",
                error.message
            );
        }
        Ok(AudioInput {
            samples: recording.samples.clone(),
            sample_rate: buffer.sample_rate,
            channels: 1,
        })
    }
}
