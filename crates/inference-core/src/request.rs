use either::Either;
use image::DynamicImage;
use indexmap::IndexMap;
use inference_audio::AudioInput;
pub use inference_nn::embedding::media::EmbeddingPart;
use inference_quant::IsqType;
use serde::Serialize;

use crate::VideoInput;

use crate::{
    AdapterSelection, AgentPermission, AgentToolApprovalHandler, CodeExecutionPermission,
    CustomLogitsProcessor, DiffusionGenerationParams, SpeechOptions, Tool, ToolCallbackWithTool,
    response::Response, sampler::SamplingParams, tools::ToolChoice,
};
use std::{
    fmt::Debug,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering as AtomicOrdering},
    },
    time::Instant,
};
use tokio::sync::mpsc::Sender;

pub use inference_protocol::request::*;

/// A step of the streamed transcription `session`, which its `Open` starts and its `Finish` or `Close` ends.
#[derive(Clone, Debug, Default)]
pub struct TranscriptionStreamRequest {
    pub session: u64,
    pub op: TranscriptionStreamOp,
}

#[derive(Clone, Debug, Default)]
pub enum TranscriptionStreamOp {
    /// Starts the session, for mono audio at `sample_rate`.
    Open {
        options: inference_models_speech::TranscriptionOptions,
        sample_rate: u32,
    },
    /// Mono samples at the session's rate.
    Push(Arc<Vec<f32>>),
    /// Ends the session with its whole transcription.
    Finish,
    /// Drops the session without a transcription, as a client gone away does.
    #[default]
    Close,
}

/// A session step's result: the text it adds, and the whole transcription once the session finishes.
#[derive(Clone, Debug)]
pub struct TranscriptionStreamUpdate {
    pub delta: String,
    pub transcription: Option<inference_models_speech::Transcription>,
}

#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
/// Message or messages for a [`Request`].
pub enum RequestMessage {
    Chat {
        messages: Vec<IndexMap<String, MessageContent>>,
        enable_thinking: Option<bool>,
        /// Reasoning effort level for templates with configurable reasoning
        reasoning_effort: Option<ReasoningEffort>,
    },
    Completion {
        text: String,
        echo_prompt: bool,
        best_of: Option<usize>,
    },
    CompletionTokens(Vec<u32>),
    /// A prompt the caller rendered itself (a decision template), with the model's image placeholders where its
    /// images go, expanded as a chat's are.
    MultimodalTokens {
        tokens: Vec<u32>,
        #[serde(skip)]
        images: Vec<image::DynamicImage>,
        #[serde(skip)]
        audios: Vec<AudioInput>,
    },
    MultimodalChat {
        #[serde(skip)]
        images: Vec<image::DynamicImage>,
        #[serde(skip)]
        audios: Vec<AudioInput>,
        #[serde(skip)]
        videos: Vec<VideoInput>,
        messages: Vec<IndexMap<String, MessageContent>>,
        enable_thinking: Option<bool>,
        /// Reasoning effort level for templates with configurable reasoning
        reasoning_effort: Option<ReasoningEffort>,
    },
    ImageGeneration {
        prompt: String,
        generation_params: DiffusionGenerationParams,
    },
    SpeechGeneration {
        prompt: String,
        options: SpeechOptions,
    },
    MusicGeneration {
        style: String,
        options: inference_models_speech::MusicOptions,
        /// Told how far the song is while it is written and rendered.
        #[serde(skip)]
        progress: Option<MusicProgressHook>,
    },
    Transcription {
        #[serde(skip)]
        audio: AudioInput,
        options: inference_models_speech::TranscriptionOptions,
        /// Told of a windowed transcription's windows as they finish, and able to stop it between them.
        #[serde(skip)]
        progress: Option<TranscriptionProgressHook>,
    },
    VoiceActivity {
        #[serde(skip)]
        audio: AudioInput,
        options: inference_models_speech::silero::SegmentOptions,
    },
    LanguageId {
        #[serde(skip)]
        audio: AudioInput,
    },
    Diarization {
        #[serde(skip)]
        audio: AudioInput,
        options: inference_models_speech::diarization::DiarizationOptions,
        /// Told the seconds done after each chunk, and able to stop it between them.
        #[serde(skip)]
        progress: Option<DiarizationProgressHook>,
    },
    /// One step of a streamed transcription the transcription pipeline keeps between requests.
    TranscriptionStream {
        #[serde(skip)]
        request: TranscriptionStreamRequest,
    },
    /// `task` names one of the model's task adapters, whose instruction is prepended to the prompt.
    Embedding {
        prompt: String,
        task: Option<String>,
    },
    EmbeddingTokens {
        prompt: Vec<u32>,
        task: Option<String>,
    },
    /// An item that holds images or audio beside its text, for a model with towers for them.
    EmbeddingParts {
        #[serde(skip)]
        parts: Vec<EmbeddingPart>,
        task: Option<String>,
    },
    /// A text pair encoded as one input with its segment ids, as a cross-encoder scores it.
    EmbeddingPair {
        first: String,
        second: String,
    },
    /// A query or a document for a late-interaction model, answered with its scored tokens' vectors in one run.
    LateInteraction {
        text: String,
        is_query: bool,
    },
    /// One typed question about a state, for a decision model, which scores each of its options.
    Decision {
        state: String,
        question: inference_nn::decision::DecisionQuestion,
    },
    /// A decision prompt built by the caller (d1-omni's template): its tokens and option markers.
    DecisionTokens {
        prompt: inference_nn::decision::DecisionPrompt,
    },
}

/// Tokens a request generates in place of sampling (teacher forcing), each decode step's logits row going to `scorer`
/// first (rows from the prompt's length on): the decode path's own logits over given tokens.
#[derive(Clone)]
pub struct TeacherForcing {
    pub tokens: Vec<u32>,
    pub scorer: inference_nn::logits_reference::RowScorerHandle,
}

impl std::fmt::Debug for TeacherForcing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TeacherForcing({} tokens)", self.tokens.len())
    }
}

fn default_responder<T>() -> Sender<T> {
    let (sender, _) = tokio::sync::mpsc::channel(1);
    sender
}
#[derive(Clone, Serialize, inference_json::FromJson)]
/// A normal request request to the `InferenceRs`.
/// - `messages`: Messages for the request
/// - `sampling_params`: Sampling parameters for generation
/// - `response`: Object to send the result through
/// - `return_logprobs`: Whether to return logprobs
/// - `is_streaming`: Control whether the request is streaming, if so chunk responses will be sent
/// - `id`: Request ID
/// - `constraint`: Constraint to use during generation
/// - `suffix`: Suffix to add
/// - `tools`: Tools available in this request
/// - `tool_choice`: Choice of tools
/// - `logits_processors`: Custom logits processors. Order of application:
///     1) Apply penalties from `sampling_params`
///     2) Apply these custom logits processors sequentially
///     3) Apply temperature and softmax
///     4) Sample the next token (topk, topp, minp, etc)
/// - `return_raw_logits`: Return raw logits.
/// - `truncate_sequence`: Whether to truncate the prompt if it exceeds the model's maximum context length.
pub struct NormalRequest {
    pub messages: RequestMessage,
    pub sampling_params: SamplingParams,
    /// Initializes an independent sampling stream for every generated choice.
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default = "default_responder")]
    #[serde(skip)]
    pub response: Sender<Response>,
    pub return_logprobs: bool,
    pub is_streaming: bool,
    /// Streamed chunks carry the usage so far, and held-back output sends usage-only chunks.
    pub continuous_usage: bool,
    pub id: usize,
    #[doc(hidden)]
    #[serde(skip)]
    pub queued_at: Option<Instant>,
    pub constraint: Constraint,
    pub suffix: Option<String>,
    pub tools: Option<Vec<Tool>>,
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip)]
    pub logits_processors: Option<Vec<Arc<dyn CustomLogitsProcessor>>>,
    /// Host tools this request offers on top of the engine's, answered by their callbacks.
    #[serde(skip)]
    pub host_tools: Vec<ToolCallbackWithTool>,
    /// Runs a round's tool calls one at a time, in the model's order.
    #[serde(default)]
    pub sequential_tool_calls: bool,
    pub return_raw_logits: bool,
    /// Raw logits stay on the device that computed them (for a caller reducing them there) instead of moving to
    /// the host per forward.
    #[serde(skip)]
    pub raw_logits_on_device: bool,
    /// With `return_raw_logits`, takes the logits as the final head computes them, a slice at a time on the device,
    /// in place of returning them.
    #[serde(skip)]
    pub row_scorer: Option<inference_nn::logits_reference::RowScorerHandle>,
    /// With `return_raw_logits`, the prompt's layer outputs (unsteered) in place of its logits, a tensor a layer.
    #[serde(skip)]
    pub capture_layer_outputs: bool,
    /// Generates these tokens in place of sampling, scoring each decode step's logits.
    #[serde(skip)]
    pub teacher: Option<TeacherForcing>,
    pub web_search_options: Option<WebSearchOptions>,
    /// When true, registered code-execution tools are injected and the agentic loop runs.
    #[serde(default)]
    pub enable_code_execution: bool,
    /// When true, registered shell tools are injected and the agentic loop runs.
    #[serde(default)]
    pub enable_shell: bool,
    #[serde(default)]
    pub shell_options: Option<inference_mcp::ShellOptions>,
    #[serde(default)]
    pub code_execution_permission: Option<CodeExecutionPermission>,
    #[serde(skip)]
    pub code_execution_approval_notifier: Option<Arc<inference_mcp::CodeExecutionApprovalNotifier>>,
    #[serde(default)]
    pub agent_permission: Option<AgentPermission>,
    #[serde(skip)]
    pub agent_approval_handler: Option<AgentToolApprovalHandler>,
    #[serde(skip)]
    pub agent_approval_notifier: Option<Arc<inference_mcp::AgentToolApprovalNotifier>>,
    pub max_tool_rounds: Option<usize>,
    /// URL to POST `{"name": ..., "arguments": ...}` to when no server-side callback is registered. Expects `{"content": "..."}` back.
    pub tool_dispatch_url: Option<String>,
    pub model_id: Option<String>,
    #[serde(default)]
    pub adapter: Option<AdapterSelection>,
    #[serde(default)]
    pub truncate_sequence: bool,
    /// Persistent agentic state. If `None`, a new session is created and the ID is returned in the response.
    #[serde(default)]
    pub session_id: Option<String>,
    /// Who the request acts for: its sessions and files are that owner's, and it sees no one else's.
    #[serde(default)]
    pub owner: Option<String>,
    /// Required output files. The runtime asks the model to produce them and surfaces a `File` (or error placeholder) for each.
    #[serde(default)]
    pub files: Option<Vec<crate::files::RequestedFile>>,
    /// User-provided input files attached to this request.
    #[serde(default)]
    pub input_files: Vec<crate::files::File>,
    /// Ends the request's sequences as `canceled` on their next sampled token, with their final response and usage.
    #[serde(skip)]
    // Like a closed response channel, it isn't sent to ring or NCCL workers, whose copies keep stepping.
    pub cancellation: Option<RequestCancellation>,
    /// An engine-issued prefill of a finished reply, so the next turn resumes after it; its reply is discarded.
    pub prefix_warmup: bool,
    /// How long the prompt's prefix outlives its last use in the disk prefix store; `None` takes the store's default.
    #[serde(default)]
    pub prefix_cache_ttl: Option<std::time::Duration>,
    /// The reply is spoken as well as written.
    #[serde(default)]
    pub audio_reply: Option<crate::AudioReplyRequest>,
}

/// The `finish_reason` of a sequence its request canceled.
pub const FINISH_REASON_CANCELED: &str = "canceled";
/// The finish reason of a sequence stopped by its token cap (the request's or the model's).
pub const FINISH_REASON_LENGTH: &str = "length";

/// A flag the requester sets to cancel its request; cloning shares it.
#[derive(Clone, Debug, Default)]
pub struct RequestCancellation(Arc<AtomicBool>);

/// A transcription's progress callback ([`inference_models_speech::ProgressFn`]), shared with the request.
#[derive(Clone)]
pub struct TranscriptionProgressHook(pub Arc<inference_models_speech::ProgressFn>);

/// A song's progress callback, called on the engine's thread.
#[derive(Clone)]
pub struct MusicProgressHook(pub Arc<dyn Fn(inference_models_speech::MusicProgress) + Send + Sync>);

impl std::fmt::Debug for MusicProgressHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MusicProgressHook")
    }
}

/// A diarization's progress callback ([`inference_models_speech::diarization::DiarizationProgressFn`]).
#[derive(Clone)]
pub struct DiarizationProgressHook(
    pub Arc<inference_models_speech::diarization::DiarizationProgressFn>,
);

impl std::fmt::Debug for DiarizationProgressHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DiarizationProgressHook")
    }
}

impl std::fmt::Debug for TranscriptionProgressHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TranscriptionProgressHook")
    }
}

impl RequestCancellation {
    pub fn cancel(&self) {
        self.0.store(true, AtomicOrdering::Relaxed);
    }

    pub fn is_canceled(&self) -> bool {
        self.0.load(AtomicOrdering::Relaxed)
    }
}

impl NormalRequest {
    pub(crate) fn response_is_closed(&self) -> bool {
        self.response.is_closed()
    }

    pub(crate) fn mark_enqueued(&mut self) {
        self.mark_enqueued_at(Instant::now());
    }

    fn mark_enqueued_at(&mut self, now: Instant) {
        self.queued_at.get_or_insert(now);
    }

    pub(crate) fn take_queue_duration(&mut self) -> Option<std::time::Duration> {
        self.take_queue_duration_at(Instant::now())
    }

    fn take_queue_duration_at(&mut self, now: Instant) -> Option<std::time::Duration> {
        self.queued_at.take().map(|queued_at| now - queued_at)
    }

    /// The chat messages. Panics on a non-chat request, which the agentic path never sees.
    pub fn chat_messages(&self) -> &Vec<IndexMap<String, MessageContent>> {
        match &self.messages {
            RequestMessage::Chat { messages, .. }
            | RequestMessage::MultimodalChat { messages, .. } => messages,
            _ => unreachable!(),
        }
    }

    pub fn chat_messages_mut(&mut self) -> &mut Vec<IndexMap<String, MessageContent>> {
        match &mut self.messages {
            RequestMessage::Chat { messages, .. }
            | RequestMessage::MultimodalChat { messages, .. } => messages,
            _ => unreachable!(),
        }
    }

    /// Upgrade `Chat` to `MultimodalChat` in place. No-op if already multimodal.
    pub fn upgrade_to_multimodal(&mut self) {
        let dummy = RequestMessage::Chat {
            messages: vec![],
            enable_thinking: None,
            reasoning_effort: None,
        };
        let old = std::mem::replace(&mut self.messages, dummy);
        self.messages = match old {
            RequestMessage::Chat {
                messages,
                enable_thinking,
                reasoning_effort,
            } => RequestMessage::MultimodalChat {
                images: Vec::new(),
                audios: Vec::new(),
                videos: Vec::new(),
                messages,
                enable_thinking,
                reasoning_effort,
            },
            other @ RequestMessage::MultimodalChat { .. } => other,
            _ => unreachable!(),
        };
    }

    pub fn images_mut(&mut self) -> &mut Vec<DynamicImage> {
        match &mut self.messages {
            RequestMessage::MultimodalChat { images, .. } => images,
            _ => unreachable!("must call upgrade_to_multimodal first"),
        }
    }

    pub fn videos_mut(&mut self) -> &mut Vec<VideoInput> {
        match &mut self.messages {
            RequestMessage::MultimodalChat { videos, .. } => videos,
            _ => unreachable!("must call upgrade_to_multimodal first"),
        }
    }

    /// Prepends the system message that lists the request's input files, if it has any.
    pub fn inject_input_files_message(&mut self) {
        let Some(content) = crate::files::input_files_message(&self.input_files) else {
            return;
        };
        let mut message: IndexMap<String, MessageContent> = IndexMap::new();
        message.insert("role".to_string(), Either::Left("system".to_string()));
        message.insert("content".to_string(), Either::Left(content));
        self.chat_messages_mut().insert(0, message);
    }

    pub fn new_simple(
        messages: RequestMessage,
        sampling_params: SamplingParams,
        response: Sender<Response>,
        id: usize,
        tools: Option<Vec<Tool>>,
        tool_choice: Option<ToolChoice>,
    ) -> Self {
        Self {
            messages,
            sampling_params,
            seed: None,
            response,
            id,
            queued_at: None,
            tools,
            tool_choice,
            return_logprobs: false,
            is_streaming: false,
            continuous_usage: false,
            constraint: Constraint::None,
            suffix: None,
            logits_processors: None,
            host_tools: Vec::new(),
            sequential_tool_calls: false,
            return_raw_logits: false,
            raw_logits_on_device: false,
            row_scorer: None,
            capture_layer_outputs: false,
            teacher: None,
            web_search_options: None,
            enable_code_execution: false,
            enable_shell: false,
            shell_options: None,
            code_execution_permission: None,
            code_execution_approval_notifier: None,
            agent_permission: None,
            agent_approval_handler: None,
            agent_approval_notifier: None,
            max_tool_rounds: None,
            tool_dispatch_url: None,
            model_id: None,
            adapter: None,
            truncate_sequence: false,
            session_id: None,
            owner: None,
            files: None,
            input_files: Vec::new(),
            cancellation: None,
            prefix_warmup: false,
            prefix_cache_ttl: None,
            audio_reply: None,
        }
    }
}

#[derive(Clone, Serialize, inference_json::FromJson)]
/// Request to tokenize some messages or some text.
/// - `add_generation_prompt` is only applicable if chat messages are provided and not a raw string.
pub struct TokenizationRequest {
    pub text: Either<Vec<IndexMap<String, MessageContent>>, String>,
    pub tools: Option<Vec<Tool>>,
    pub add_generation_prompt: bool,
    pub add_special_tokens: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Where each token is in a raw string.
    #[serde(default)]
    pub with_offsets: bool,
    #[serde(default = "default_responder")]
    #[serde(skip)]
    pub response: Sender<anyhow::Result<TokenizedText>>,
}

/// The answer to a [`TokenizationRequest`].
#[derive(Clone, Debug)]
pub struct TokenizedText {
    pub tokens: Vec<u32>,
    /// The bytes of the text each token stands for; empty unless asked for.
    pub offsets: Vec<std::ops::Range<usize>>,
}

#[derive(Clone, Serialize, inference_json::FromJson)]
/// Request to detokenize some text.
pub struct DetokenizationRequest {
    pub tokens: Vec<u32>,
    pub skip_special_tokens: bool,
    #[serde(default = "default_responder")]
    #[serde(skip)]
    pub response: Sender<anyhow::Result<String>>,
}

/// A transcript's words timed on its audio by the model's alignment head (Nemotron 3.5 Transcribe's CTC head); `None`
/// from a model without one.
#[derive(Clone)]
pub struct WordTimestampsRequest {
    pub audio: inference_audio::AudioInput,
    pub transcript: String,
    pub language: Option<String>,
    pub response: Sender<anyhow::Result<Option<Vec<inference_nn::loaders::AlignedWord>>>>,
}

/// A step in a causal model's hearing of `clip`, a number the caller chose, whose audio it encodes as it comes. The
/// prompt of a request that brings the ended clip takes its embeddings from here.
#[derive(Clone)]
pub struct HearAudioRequest {
    pub clip: u64,
    pub op: HearAudioOp,
    pub response: Sender<anyhow::Result<HeardAudio>>,
}

#[derive(Clone)]
pub enum HearAudioOp {
    /// Mono samples at the model's rate, `start` of the clip's before them; the first begin the clip.
    Hear {
        start: usize,
        samples: Vec<f32>,
        /// The clip ends with these: the `audio_hash` of all of it.
        end: Option<u64>,
    },
    Forget,
}

/// What a [`HearAudioRequest`] came to.
#[derive(Clone, Debug)]
pub enum HeardAudio {
    /// `samples` of the clip are encoded; where that is not the caller's count, it goes on from there.
    Heard {
        sample_rate: u32,
        samples: usize,
        ended: bool,
    },
    Forgotten,
    /// Why this model hears no clip before it is whole.
    Refused(String),
}

/// Sets (`Some`) or reads (`None`) the control vectors a model is steered by, between engine steps; answered with
/// the set in effect after.
#[derive(Clone)]
pub struct ControlVectorRequest {
    pub set: Option<inference_nn::control_vectors::ControlVectorSet>,
    pub response: Sender<anyhow::Result<ControlVectorState>>,
}

/// Stores a model's paged K/V by other per-layer types over the base type it was loaded with (`Some`), its weights and
/// blocks kept and its prefix cache emptied, or reads them (`None`); answered with the types in effect after.
#[derive(Clone)]
pub struct PagedCacheLayersRequest {
    pub layers: Option<crate::paged_attention::PagedCacheLayers>,
    pub response: Sender<anyhow::Result<PagedCacheLayersState>>,
}

/// What a loaded model's own layers store their paged K/V as.
#[derive(Clone, Debug)]
pub struct PagedCacheLayersState {
    pub fingerprint: crate::paged_attention::KvFingerprint,
    /// The layers with a paged K/V cache, by index.
    pub layers: std::collections::BTreeMap<usize, crate::paged_attention::PagedCacheType>,
}

/// A model's control vectors, and the key a vector derived on it is kept under (its name and config overrides).
#[derive(Clone, Debug)]
pub struct ControlVectorState {
    pub set: inference_nn::control_vectors::ControlVectorSet,
    pub derive_key: String,
}

/// A prompt's normed hidden states (from a raw-logits pass of a joint decision model) and the spans its joint head
/// reads; answered with one score per option.
#[derive(Clone)]
pub struct JointDecisionRequest {
    pub hidden: inference_tensor::Tensor,
    pub layout: inference_nn::decision::JointLayout,
    pub response: Sender<anyhow::Result<Vec<f32>>>,
}

#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
/// Online calibration lifecycle action.
pub enum CalibrationAction {
    /// Begin collecting activation statistics from live traffic.
    Start,
    /// Report per-layer collection progress.
    Status,
    /// Requantize with the collected statistics and hot-swap the layers.
    Apply {
        save_cimatrix: Option<std::path::PathBuf>,
    },
}

#[derive(Clone, Serialize, inference_json::FromJson)]
pub struct CalibrationRequest {
    pub action: CalibrationAction,
    #[serde(default = "default_responder")]
    #[serde(skip)]
    pub response: Sender<anyhow::Result<crate::CalibrationStatus>>,
}

#[derive(Clone, Serialize, inference_json::FromJson)]
pub struct RequantizeRequest {
    pub isq: IsqType,
    #[serde(default = "default_responder")]
    #[serde(skip)]
    pub response: Sender<anyhow::Result<()>>,
}

#[derive(Clone, Serialize, inference_json::FromJson)]
/// A request to the Engine, encapsulating the various parameters as well as
/// the `mpsc` response `Sender` used to return the [`Response`].
pub enum Request {
    Normal(Box<NormalRequest>),
    ReIsq(RequantizeRequest),
    Calibration(CalibrationRequest),
    Tokenize(TokenizationRequest),
    Detokenize(DetokenizationRequest),
    #[serde(skip)]
    JointDecision(JointDecisionRequest),
    #[serde(skip)]
    ControlVectors(ControlVectorRequest),
    #[serde(skip)]
    PagedCacheLayers(Box<PagedCacheLayersRequest>),
    #[serde(skip)]
    WordTimestamps(WordTimestampsRequest),
    #[serde(skip)]
    HearAudio(HearAudioRequest),
    // Sending a terminate request causes the `run` function to return to the thread created in `InferenceRs::new`,
    // and then Engine will be dropped.
    Terminate,
    TerminateAllSeqsNextStep,
}

impl Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Request::Normal(boxed_req) => {
                let NormalRequest {
                    messages,
                    sampling_params,
                    is_streaming,
                    id,
                    ..
                } = &**boxed_req;
                write!(
                    f,
                    "Request {id} {{ messages: `{messages:?}`, sampling_params: {sampling_params:?}, is_streaming: {is_streaming}}}",
                )
            }
            Request::ReIsq(req) => {
                write!(f, "Re ISQ Request {:?}", req.isq)
            }
            Request::Calibration(req) => {
                write!(f, "Calibration Request {:?}", req.action)
            }
            Request::Tokenize(req) => {
                write!(f, "Tokenization Request {:?}", req.text)
            }
            Request::Detokenize(req) => {
                write!(f, "Tokenization Request {:?}", req.tokens)
            }
            Request::PagedCacheLayers(req) => {
                write!(f, "Paged Cache Layers Request {:?}", req.layers)
            }
            Request::ControlVectors(req) => {
                write!(f, "Control Vectors Request {:?}", req.set)
            }
            Request::JointDecision(req) => {
                write!(f, "Joint Decision Request {:?}", req.hidden.shape())
            }
            Request::WordTimestamps(req) => {
                write!(f, "Word Timestamps Request {:?}", req.transcript)
            }
            Request::HearAudio(req) => write!(f, "Hear Audio Request {}", req.clip),
            Request::Terminate => write!(f, "Termination Request"),
            Request::TerminateAllSeqsNextStep => write!(f, "Terminate All Seqs Next Step"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_replication_keeps_an_exact_generation() {
        let (response, _) = tokio::sync::mpsc::channel(1);
        let mut request = NormalRequest::new_simple(
            RequestMessage::Completion {
                text: "hello".to_string(),
                echo_prompt: false,
                best_of: None,
            },
            SamplingParams::neutral(),
            response,
            0,
            None,
            None,
        );
        let generation = crate::AdapterGenerationId::from_bytes([7; 32]);
        request.adapter = Some(AdapterSelection::generation(generation));
        request.mark_enqueued();

        let serialized = serde_json::to_string(&Request::Normal(Box::new(request))).unwrap();
        let Request::Normal(request) = serde_json::from_str::<Request>(&serialized).unwrap() else {
            panic!("expected a normal request");
        };
        assert_eq!(
            request
                .adapter
                .as_ref()
                .and_then(AdapterSelection::resolved_generation),
            Some(generation)
        );
        assert!(request.queued_at.is_none());
    }

    #[test]
    fn queue_duration_preserves_ingress_time_and_is_consumed_once() {
        let (response, _) = tokio::sync::mpsc::channel(1);
        let mut request = NormalRequest::new_simple(
            RequestMessage::Completion {
                text: "hello".to_string(),
                echo_prompt: false,
                best_of: None,
            },
            SamplingParams::neutral(),
            response,
            0,
            None,
            None,
        );
        let ingress = Instant::now();
        request.mark_enqueued_at(ingress);
        request.mark_enqueued_at(ingress + std::time::Duration::from_secs(1));

        assert_eq!(
            request.take_queue_duration_at(ingress + std::time::Duration::from_secs(2)),
            Some(std::time::Duration::from_secs(2))
        );
        assert_eq!(
            request.take_queue_duration_at(ingress + std::time::Duration::from_secs(3)),
            None
        );
    }
}
