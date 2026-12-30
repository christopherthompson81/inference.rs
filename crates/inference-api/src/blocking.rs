//! A synchronous face of [`Engine`] for callers without an async runtime, such as the C ABI.

use std::{any::Any, future::Future, pin::Pin, sync::OnceLock, time::Duration};

use futures::{Stream, StreamExt, stream::BoxStream};
use inference_core::RequestCancellation;
use tokio::runtime::Runtime;

use crate::{
    api_error::ApiError,
    engine::{Engine, EngineCallbacks, EngineLoadError},
    generation::{MusicAudio, SpeechAudio},
    media_source::MediaAttachments,
    openai::{DiarizationOutput, TranscriptionOutput},
    transcription_session::TranscriptionSession,
};

static RUNTIME: OnceLock<Runtime> = OnceLock::new();

// Multi-threaded because engine start-up uses `block_in_place`, which a current-thread runtime does not allow.
fn runtime() -> &'static Runtime {
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("inference-api")
            .build()
            .expect("failed to start the inference-api runtime")
    })
}

// Work runs on a runtime worker, never on the caller's thread, so `block_in_place` inside the engine is allowed.
fn run<T: Send + 'static>(work: impl Future<Output = T> + Send + 'static) -> T {
    let output = run_job(Box::pin(async move {
        Box::new(work.await) as Box<dyn Any + Send>
    }));
    *output
        .downcast::<T>()
        .expect("a job returns its own output type")
}

// Every call spawns this one future type, so tokio's task harness is instantiated once, not once per method.
fn run_job(job: Pin<Box<dyn Future<Output = Box<dyn Any + Send>> + Send>>) -> Box<dyn Any + Send> {
    let rt = runtime();
    rt.block_on(rt.spawn(job))
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic.into_panic()))
}

/// A loaded engine behind blocking calls. Calling from inside a tokio runtime panics, as `Runtime::block_on` does.
#[derive(Clone)]
pub struct BlockingEngine {
    engine: Engine,
}

impl BlockingEngine {
    pub fn load_json(spec: &[u8], callbacks: EngineCallbacks) -> Result<Self, EngineLoadError> {
        let spec = spec.to_vec();
        run(async move { Engine::load_json(&spec, callbacks).await }).map(|engine| Self { engine })
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// The same engine acting for `owner`; see [`Engine::for_owner`].
    pub fn for_owner(&self, owner: &str) -> Self {
        Self {
            engine: self.engine.for_owner(owner),
        }
    }

    // Runs `op` on a runtime worker with owned copies of the engine and the request.
    fn call<T, Fut>(&self, request: &[u8], op: impl FnOnce(Engine, Vec<u8>) -> Fut) -> T
    where
        T: Send + 'static,
        Fut: Future<Output = T> + Send + 'static,
    {
        run(op(self.engine.clone(), request.to_vec()))
    }

    fn stream<S, Fut>(
        &self,
        request: &[u8],
        op: impl FnOnce(Engine, Vec<u8>) -> Fut,
    ) -> Result<BlockingStream, ApiError>
    where
        S: Stream<Item = String> + Send + 'static,
        Fut: Future<Output = Result<(S, RequestCancellation), ApiError>> + Send + 'static,
    {
        self.call(request, op)
            .map(|(stream, cancellation)| BlockingStream::new(stream, cancellation))
    }

    /// Leases a device ([`Engine::lease_device_json`]), waiting while its models drain.
    pub fn lease_device_json(
        &self,
        request: &[u8],
    ) -> Result<crate::devices::DeviceLease, ApiError> {
        self.call(request, |engine, request| async move {
            engine.lease_device_json(&request).await
        })
    }

    pub fn chat_json(&self, request: &[u8], media: MediaAttachments) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.chat_json(&request, media).await
        })
    }

    pub fn chat_stream_json(
        &self,
        request: &[u8],
        media: MediaAttachments,
    ) -> Result<BlockingStream, ApiError> {
        self.stream(request, |engine, request| async move {
            engine
                .chat_stream_json(&request, media)
                .await
                .map(|stream| {
                    let cancellation = stream
                        .cancellation()
                        .expect("engine streams carry their cancellation");
                    (stream.map(|item| item.to_json()), cancellation)
                })
        })
    }

    /// [`Engine::transcription_stream_json`]: a whole recording's transcription as a stream of events.
    pub fn transcription_stream_json(
        &self,
        request: &[u8],
        audio: Option<Vec<u8>>,
    ) -> Result<BlockingStream, ApiError> {
        self.stream(request, |engine, request| async move {
            engine
                .transcription_stream_json(&request, audio)
                .await
                .map(|stream| (stream.events, stream.cancellation))
        })
    }

    /// [`Engine::diarization_stream_json`]: a whole recording's diarization as a stream of events.
    pub fn diarization_stream_json(
        &self,
        request: &[u8],
        audio: Option<Vec<u8>>,
    ) -> Result<BlockingStream, ApiError> {
        self.stream(request, |engine, request| async move {
            engine
                .diarization_stream_json(&request, audio)
                .await
                .map(|stream| (stream.events, stream.cancellation))
        })
    }

    pub fn completion_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.completion_json(&request).await
        })
    }

    pub fn completion_stream_json(&self, request: &[u8]) -> Result<BlockingStream, ApiError> {
        self.stream(request, |engine, request| async move {
            engine.completion_stream_json(&request).await.map(|stream| {
                let cancellation = stream
                    .cancellation()
                    .expect("engine streams carry their cancellation");
                (stream.map(|item| item.to_json()), cancellation)
            })
        })
    }

    pub fn embeddings_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.embeddings_json(&request).await
        })
    }

    pub fn rerank_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.rerank_json(&request).await
        })
    }

    pub fn decide_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.decide_json(&request).await
        })
    }

    pub fn image_generation_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.image_generation_json(&request).await
        })
    }

    pub fn image_edit_json(
        &self,
        request: &[u8],
        media: MediaAttachments,
    ) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.image_edit_json(&request, media).await
        })
    }

    pub fn music_generation_json(&self, request: &[u8]) -> Result<MusicAudio, ApiError> {
        self.call(request, |engine, request| async move {
            engine.music_generation_json(&request).await
        })
    }

    /// [`Engine::music_generation_stream_json`]: a song that can be canceled.
    pub fn music_generation_stream_json(&self, request: &[u8]) -> Result<BlockingStream, ApiError> {
        self.stream(request, |engine, request| async move {
            engine
                .music_generation_stream_json(&request)
                .await
                .map(|stream| (stream.events, stream.cancellation))
        })
    }

    pub fn speech_generation_json(&self, request: &[u8]) -> Result<SpeechAudio, ApiError> {
        self.call(request, |engine, request| async move {
            engine.speech_generation_json(&request).await
        })
    }

    pub fn voice_activity_json(&self, request: &[u8], audio: &[u8]) -> Result<String, ApiError> {
        let audio = audio.to_vec();
        self.call(request, |engine, request| async move {
            engine.voice_activity_json(&request, &audio).await
        })
    }

    pub fn language_id_json(&self, request: &[u8], audio: &[u8]) -> Result<String, ApiError> {
        let audio = audio.to_vec();
        self.call(request, |engine, request| async move {
            engine.language_id_json(&request, &audio).await
        })
    }

    pub fn diarization_json(
        &self,
        request: &[u8],
        audio: &[u8],
    ) -> Result<DiarizationOutput, ApiError> {
        let audio = audio.to_vec();
        self.call(request, |engine, request| async move {
            engine.diarization_json(&request, &audio).await
        })
    }

    pub fn transcription_json(
        &self,
        request: &[u8],
        audio: &[u8],
    ) -> Result<TranscriptionOutput, ApiError> {
        let audio = audio.to_vec();
        self.call(request, |engine, request| async move {
            engine.transcription_json(&request, &audio).await
        })
    }

    pub fn transcription_session_json(
        &self,
        request: &[u8],
    ) -> Result<BlockingTranscriptionSession, ApiError> {
        self.call(request, |engine, request| async move {
            engine.transcription_session_json(&request).await
        })
        .map(|session| BlockingTranscriptionSession {
            session: Some(session),
        })
    }

    pub fn open_audio_buffer_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.open_audio_buffer_json(&request).await
        })
    }

    pub fn push_audio_buffer_pcm16_json(&self, id: &str, audio: &[u8]) -> Result<String, ApiError> {
        let id = id.to_string();
        self.call(audio, |engine, audio| async move {
            engine.push_audio_buffer_pcm16_json(&id, &audio).await
        })
    }

    pub fn audio_buffer_json(&self, id: &str) -> Result<String, ApiError> {
        let (engine, id) = (self.engine.clone(), id.to_string());
        run(async move { engine.audio_buffer_json(&id).await })
    }

    pub fn delete_audio_buffer_json(&self, id: &str) -> Result<String, ApiError> {
        let (engine, id) = (self.engine.clone(), id.to_string());
        run(async move { engine.delete_audio_buffer_json(&id).await })
    }

    pub fn reload_model_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.reload_model_json(&request).await
        })
    }

    pub fn lora_adapters_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.lora_adapters_json(&request).await
        })
    }

    pub fn load_lora_adapter_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.load_lora_adapter_json(&request).await
        })
    }

    pub fn unload_lora_adapter_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.unload_lora_adapter_json(&request).await
        })
    }

    pub fn control_vectors_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.control_vectors_json(&request).await
        })
    }

    pub fn set_control_vectors_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.set_control_vectors_json(&request).await
        })
    }

    pub fn add_model_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.add_model_json(&request).await
        })
    }

    pub fn remove_model_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.remove_model_json(&request).await
        })
    }

    pub fn prompt_logits_json(
        &self,
        request: &[u8],
    ) -> Result<(String, Option<Vec<f32>>), ApiError> {
        self.call(request, |engine, request| async move {
            engine.prompt_logits_json(&request).await
        })
    }

    pub fn re_isq_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.re_isq_json(&request).await
        })
    }

    pub fn calibration_start_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.calibration_start_json(&request).await
        })
    }

    pub fn cache_stats_json(&self) -> Result<String, ApiError> {
        self.call(&[], |engine, _| async move { engine.cache_stats_json() })
    }

    pub fn speculative_stats_json(&self) -> Result<String, ApiError> {
        self.call(
            &[],
            |engine, _| async move { engine.speculative_stats_json() },
        )
    }

    pub fn calibration_status_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.calibration_status_json(&request).await
        })
    }

    pub fn calibration_apply_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.calibration_apply_json(&request).await
        })
    }

    pub fn tokenize_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.tokenize_json(&request).await
        })
    }

    pub fn tokenize_chat_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.tokenize_chat_json(&request).await
        })
    }

    pub fn detokenize_json(&self, request: &[u8]) -> Result<String, ApiError> {
        self.call(request, |engine, request| async move {
            engine.detokenize_json(&request).await
        })
    }
}

/// What one poll of a stream produced.
pub enum StreamPoll {
    /// One event, serialized as its JSON envelope.
    Event(String),
    /// Nothing arrived within the timeout; the stream is still live.
    Timeout,
    /// The stream has finished.
    Done,
}

/// A streaming request behind blocking polls; each event is its JSON envelope. Dropping it abandons the request.
pub struct BlockingStream {
    stream: BoxStream<'static, String>,
    cancellation: RequestCancellation,
}

impl BlockingStream {
    fn new(
        stream: impl Stream<Item = String> + Send + 'static,
        cancellation: RequestCancellation,
    ) -> Self {
        Self {
            stream: stream.boxed(),
            cancellation,
        }
    }

    /// Ends the request on its next sampled token; polling still yields its final event, with usage.
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    /// The request's cancellation, for a caller that cancels while another thread polls.
    pub fn cancellation(&self) -> RequestCancellation {
        self.cancellation.clone()
    }

    /// Waits up to `timeout` (forever when `None`) for the next event.
    pub fn next(&mut self, timeout: Option<Duration>) -> StreamPoll {
        let event = runtime().block_on(async {
            match timeout {
                Some(timeout) => tokio::time::timeout(timeout, self.stream.next()).await,
                None => Ok(self.stream.next().await),
            }
        });
        match event {
            Ok(Some(event)) => StreamPoll::Event(event),
            Ok(None) => StreamPoll::Done,
            Err(_) => StreamPoll::Timeout,
        }
    }
}

/// Starts a model download into the Hugging Face cache as a stream of `files`, `progress` and a last `done`,
/// `canceled` or `error` event. Canceling or dropping the stream stops it.
pub fn model_download_stream(request: &[u8]) -> Result<BlockingStream, ApiError> {
    let download = crate::model_inventory::model_download(request)?;
    crate::model_inventory::start_download(download.work)?;
    Ok(BlockingStream::new(download.events, download.cancellation))
}

/// A [`TranscriptionSession`] behind blocking calls; dropped unfinished, it still closes its session.
pub struct BlockingTranscriptionSession {
    // out only while a call runs on the runtime, which owns it then
    session: Option<TranscriptionSession>,
}

impl BlockingTranscriptionSession {
    fn with<T: Send + 'static, Fut>(
        &mut self,
        op: impl FnOnce(TranscriptionSession) -> Fut,
    ) -> Result<T, ApiError>
    where
        Fut: Future<Output = (TranscriptionSession, Result<T, ApiError>)> + Send + 'static,
    {
        let session = self.session.take().ok_or_else(finished)?;
        let (session, result) = run(op(session));
        self.session = Some(session);
        result
    }

    /// Feeds little-endian 16-bit mono PCM; returns the text it adds.
    pub fn push_pcm16(&mut self, audio: &[u8]) -> Result<String, ApiError> {
        let audio = audio.to_vec();
        self.with(|mut session| async move {
            let delta = session.push_pcm16(&audio).await;
            (session, delta)
        })
    }

    /// Feeds mono samples in [-1, 1]; returns the text they add.
    pub fn push(&mut self, pcm: &[f32]) -> Result<String, ApiError> {
        let pcm = pcm.to_vec();
        self.with(|mut session| async move {
            let delta = session.push(&pcm).await;
            (session, delta)
        })
    }

    /// Ends the session: the text its last audio adds, and the whole transcript.
    pub fn finish(&mut self) -> Result<(String, TranscriptionOutput), ApiError> {
        let session = self.session.take().ok_or_else(finished)?;
        run(session.finish())
    }
}

fn finished() -> ApiError {
    ApiError::new(
        crate::api_error::ApiErrorKind::InvalidRequest,
        "the transcription session has finished".to_string(),
        Some("session_finished"),
        None,
    )
}

impl Drop for BlockingTranscriptionSession {
    fn drop(&mut self) {
        // its close is spawned on the runtime the session opened on
        let _runtime = runtime().enter();
        self.session.take();
    }
}
