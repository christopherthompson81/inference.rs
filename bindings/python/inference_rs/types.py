"""Typed request and response classes, generated from docs/openapi.json by scripts/generate_types.py; do not edit."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Union

class AgentPermission(str, Enum):
    AUTO = "auto"
    ASK = "ask"
    DENY = "deny"


class AllowedToolsMode(str, Enum):
    AUTO = "auto"
    REQUIRED = "required"


class AllowedToolsToolChoiceType(str, Enum):
    ALLOWED_TOOLS = "allowed_tools"


class ApprovalDecision(str, Enum):
    APPROVE = "approve"
    DENY = "deny"


class AudioReplyFormat(str, Enum):
    """How a spoken chat reply's audio is encoded; `pcm16` is headerless 16-bit little-endian samples."""

    WAV = "wav"
    PCM16 = "pcm16"


class AudioResponseFormat(str, Enum):
    """Audio format options for speech generation responses."""

    MP3 = "mp3"
    OPUS = "opus"
    AAC = "aac"
    FLAC = "flac"
    WAV = "wav"
    PCM = "pcm"


class BuiltinToolChoiceType(str, Enum):
    WEB_SEARCH_PREVIEW = "web_search_preview"
    CODE_INTERPRETER = "code_interpreter"
    SHELL = "shell"


class CodeExecutionPermission(str, Enum):
    AUTO = "auto"
    ASK = "ask"
    DENY = "deny"


class DecisionQuestionType(str, Enum):
    """The kind of a decision question, which sets the shape of its criteria and of its answer."""

    CHOICE = "choice"
    SCORE = "score"
    NOUL = "noul"
    NUMBER = "number"
    TEXT = "text"
    DATE = "date"
    BOX = "box"
    BOXES = "boxes"


class DecisionScoreReadout(str, Enum):
    """How a `score` is read from the probabilities of its levels."""

    MEDIAN = "median"
    MEAN = "mean"
    ARGMAX = "argmax"


class DiarizationResponseFormat(str, Enum):
    """What a diarization answers with."""

    JSON = "json"
    RTTM = "rttm"


class DiffusionLoaderType(str, Enum):
    """The architecture to load the diffusion model as."""

    FLUX = "flux"
    FLUX_OFFLOADED = "flux-offloaded"
    HIDREAM_O1 = "hidream-o1"
    HIDREAM_O1_DEV = "hidream-o1-dev"
    IDEOGRAM_4_6 = "ideogram-4.6"
    IDEOGRAM_4_6_INT8 = "ideogram-4.6-int8"


class EmbeddingEncodingFormat(str, Enum):
    FLOAT = "float"
    BASE64 = "base64"


class EmbeddingLoaderType(str, Enum):
    """The architecture to load the embedding model as."""

    EMBEDDINGGEMMA = "embeddinggemma"
    EMBEDDINGGEMMA2 = "embeddinggemma2"
    QWEN3EMBEDDING = "qwen3embedding"
    BERT = "bert"
    NOMICBERT = "nomicbert"
    MODERNBERT = "modernbert"
    NEOBERT = "neobert"
    LLAMAEMBEDDING = "llamaembedding"
    MODERNBERTDECISION = "modernbertdecision"
    LFM2DECISION = "lfm2decision"
    LFM2BIDIRECTIONAL = "lfm2bidirectional"
    T5ENCODER = "t5encoder"


class ImageGenerationResponseFormat(str, Enum):
    """Image generation response format"""

    URL = "url"
    B64_JSON = "b64_json"


class IncludeOption(str, Enum):
    """Include options for response content."""

    FILE_SEARCH_CALL_RESULTS = "file_search_call.results"
    MESSAGE_INPUT_IMAGE_IMAGE_URL = "message.input_image.image_url"
    COMPUTER_CALL_OUTPUT_OUTPUT_IMAGE_URL = "computer_call_output.output.image_url"
    REASONING_ENCRYPTED_CONTENT = "reasoning.encrypted_content"


class IncompleteReason(str, Enum):
    """Reason for incomplete response"""

    MAX_OUTPUT_TOKENS = "max_output_tokens"
    CONTENT_FILTER = "content_filter"
    INTERRUPTED = "interrupted"


class IsqOrganization(str, Enum):
    DEFAULT = "default"
    MOQE = "moqe"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class LogitsOutput(str, Enum):
    """What a scored prompt carries besides the token log-probabilities."""

    LOGPROBS = "logprobs"
    LOGITS = "logits"


class ManagedKind(str, Enum):
    """How a managed model serves requests."""

    TEXT = "text"
    MULTIMODAL = "multimodal"
    EMBEDDING = "embedding"
    IMAGE_GENERATION = "image_generation"
    SPEECH = "speech"
    TRANSCRIPTION = "transcription"
    VOICE_ACTIVITY = "voice_activity"
    DIARIZATION = "diarization"
    LANGUAGE_ID = "language_id"
    MUSIC = "music"
    LAYOUT = "layout"


class MmprojSelection(str, Enum):
    """How a GGUF spec without `mmproj_filename` gets its multimodal projector."""

    GIVEN = "given"
    ARTIFACT_REPO = "artifact_repo"
    ANY = "any"
    REQUIRED = "required"


class Modality(str, Enum):
    TEXT = "text"
    AUDIO = "audio"
    VISION = "vision"
    VIDEO = "video"
    EMBEDDING = "embedding"


class ModelCategory(str, Enum):
    TEXT = "text"
    MULTIMODAL = "multimodal"
    DIFFUSION = "diffusion"
    TRANSCRIPTION = "transcription"
    VOICE_ACTIVITY = "voice_activity"
    DIARIZATION = "diarization"
    LANGUAGE_ID = "language_id"
    SPEECH = "speech"
    MUSIC = "music"
    EMBEDDING = "embedding"


class ModelDType(str, Enum):
    """DType for the model."""

    AUTO = "auto"
    BF16 = "bf16"
    F16 = "f16"
    F32 = "f32"


class ModelStatus(str, Enum):
    LOADED = "loaded"
    UNLOADED = "unloaded"
    RELOADING = "reloading"


class MtpDraftSampling(str, Enum):
    AUTO = "auto"
    GREEDY = "greedy"
    PROBABILISTIC = "probabilistic"


class MultimodalLoaderType(str, Enum):
    """The architecture to load the multimodal model as."""

    PHI3V = "phi3v"
    IDEFICS2 = "idefics2"
    INTERNVL = "internvl"
    LLAVA_NEXT = "llava_next"
    LLAVA = "llava"
    BAILING_MOE_V3_VL = "bailing_moe_v3_vl"
    DEEPSEEK_OCR = "deepseek_ocr"
    GRANITE4_VISION = "granite4_vision"
    NEMOTRON_TRANSCRIBE = "nemotron_transcribe"
    NEMOTRON_OMNI = "nemotron_omni"
    GRANITE_SPEECH = "granite_speech"
    LFM2VL = "lfm2vl"
    LFM3_VL = "lfm3_vl"
    LFM3_AUDIO = "lfm3_audio"
    LFM3_OMNI = "lfm3_omni"
    LFM2_AUDIO = "lfm2_audio"
    DEEPSEEK_V4_VL = "deepseek_v4_vl"
    KIMI_K3_VL = "kimi_k3_vl"
    INKLING2_VL = "inkling2_vl"
    VLLAMA = "vllama"
    DOTS_OCR = "dots_ocr"
    QWEN2VL = "qwen2vl"
    IDEFICS3 = "idefics3"
    MINICPMO = "minicpmo"
    MINICPM_V = "minicpm_v"
    LIGHTON_OCR = "lighton_ocr"
    MAGE_VL = "mage_vl"
    JANUS_PRO = "janus_pro"
    SARASHINA2_VISION = "sarashina2_vision"
    YOUTU_VL = "youtu_vl"
    COGVLM = "cogvlm"
    SENSENOVA_U1 = "sensenova_u1"
    PHI4MM = "phi4mm"
    PHI4_VISION = "phi4_vision"
    QWEN2_5VL = "qwen2_5vl"
    QWEN2_5_OMNI = "qwen2_5_omni"
    EXAONE4_5 = "exaone4_5"
    GEMMA3 = "gemma3"
    MISTRAL3 = "mistral3"
    MISTRAL4_VL = "mistral4_vl"
    NEMOCHONK_VL = "nemochonk_vl"
    LLAMA4 = "llama4"
    GEMMA3N = "gemma3n"
    QWEN3VL = "qwen3vl"
    QWEN3VLMOE = "qwen3vlmoe"
    QWEN3_OMNI_MOE = "qwen3_omni_moe"
    QWEN3_ASR = "qwen3_asr"
    QWEN2_AUDIO = "qwen2_audio"
    AUDIOFLAMINGO3 = "audioflamingo3"
    HIGGS_AUDIO = "higgs_audio"
    FISH_REALTIME = "fish_realtime"
    VIBEVOICE_ASR = "vibevoice_asr"
    QWEN3_5 = "qwen3_5"
    QWEN3_5MOE = "qwen3_5moe"
    QWEN4EXP = "qwen4exp"
    VOXTRAL = "voxtral"
    VOXTRAL_CHAT = "voxtral-chat"
    MERALION2 = "meralion2"
    ULTRAVOX = "ultravox"
    GLM_ASR = "glm_asr"
    GEMMA4 = "gemma4"
    MUSE_GLIMMER = "muse_glimmer"
    MUSE_SPARK = "muse_spark"
    DIFFUSIONGEMMA = "diffusiongemma"
    PADDLEOCR_VL = "paddleocr_vl"
    KIMI_VL = "kimi_vl"
    KIMI_K25 = "kimi_k25"
    GLM4V = "glm4v"
    GLM4V_MOE = "glm4v_moe"
    GLM5V = "glm5v"
    GLM5_NEXT_VL = "glm5_next_vl"
    COHERE2_VISION = "cohere2_vision"
    STEP3P7 = "step3p7"
    STEP3VL = "step3vl"
    DOTS3_NOTE_MM = "dots3_note_mm"
    MIMO_V2_MM = "mimo_v2_mm"
    HUNYUAN_VL = "hunyuan_vl"
    HY_V4_FLASH_VL = "hy_v4_flash_vl"
    MINIMAX_M3_VL = "minimax_m3_vl"


class MusicFinishReason(str, Enum):
    """Why a song ended."""

    STOP = "stop"
    LENGTH = "length"


class MusicScoreMode(str, Enum):
    """The score a music model writes before it sings, in ABC notation."""

    FULL = "full"
    MELODY = "melody"
    OFF = "off"


class NetworkMode(str, Enum):
    """Network access permitted to sandboxed processes."""

    NONE = "none"
    LOOPBACK = "loopback"
    FULL = "full"


class NormalLoaderType(str, Enum):
    """The architecture to load the normal model as."""

    MISTRAL = "mistral"
    GEMMA = "gemma"
    MIXTRAL = "mixtral"
    LLAMA = "llama"
    PHI2 = "phi2"
    PHI3 = "phi3"
    QWEN = "qwen"
    QWEN2 = "qwen2"
    QWEN2MOE = "qwen2moe"
    GEMMA2 = "gemma2"
    STARCODER2 = "starcoder2"
    PHI3_5MOE = "phi3.5moe"
    BAILING_MOE_V3 = "bailing_moe_v3"
    DOTS3_NOTE = "dots3_note"
    DEEPSEEKV2 = "deepseekv2"
    MISTRAL4 = "mistral4"
    MISTRAL_LARGE4 = "mistral_large4"
    NEMOCHONK = "nemochonk"
    DEEPSEEKV3 = "deepseekv3"
    DEEPSEEKV32 = "deepseekv32"
    DEEPSEEKV4 = "deepseekv4"
    QWEN3 = "qwen3"
    GLM4 = "glm4"
    GLM4MOELITE = "glm4moelite"
    GLM4MOE = "glm4moe"
    GLM_MOE_DSA = "glm_moe_dsa"
    GLM_LOOP = "glm_loop"
    GLM5_NEXT = "glm5_next"
    DOTS1 = "dots1"
    QWEN3MOE = "qwen3moe"
    SMOLLM3 = "smollm3"
    GRANITEMOEHYBRID = "granitemoehybrid"
    GRANITE = "granite"
    GRANITEMOE = "granitemoe"
    GRANITEMOESHARED = "granitemoeshared"
    GRANITE_SWA = "granite_swa"
    GRANITEMOE_SWA = "granitemoe_swa"
    GPT_OSS = "gpt_oss"
    FALCON_H1 = "falcon_h1"
    JAMBA = "jamba"
    RWKV6 = "rwkv6"
    RWKV7 = "rwkv7"
    ARWKV = "arwkv"
    KIMI_LINEAR = "kimi_linear"
    KIMI_K3 = "kimi_k3"
    QRWKV6 = "qrwkv6"
    MAMBA = "mamba"
    FALCON_MAMBA = "falcon_mamba"
    MAMBA2 = "mamba2"
    NEMOTRON_H = "nemotron_h"
    NEMOTRON_H_PUZZLE = "nemotron_h_puzzle"
    HUNYUANV1DENSE = "hunyuanv1dense"
    HUNYUANV1MOE = "hunyuanv1moe"
    HY_V3 = "hy_v3"
    HY_V4 = "hy_v4"
    HY_V4_FLASH = "hy_v4_flash"
    XING4_0 = "xing4_0"
    RAON1 = "raon1"
    QWEN3NEXT = "qwen3next"
    QWEN3_5 = "qwen3_5"
    QWEN3_5MOE = "qwen3_5moe"
    QWEN4EXP = "qwen4exp"
    CLOVER_MOE = "clover_moe"
    OLMO = "olmo"
    OLMO2 = "olmo2"
    OLMO3 = "olmo3"
    ERGO = "ergo"
    ERNIE4_5 = "ernie4.5"
    ERNIE4_5MOE = "ernie4.5moe"
    OLMOE = "olmoe"
    LFM2 = "lfm2"
    LFM3 = "lfm3"
    LFM2_MOE = "lfm2_moe"
    INKLING2_LOOP = "inkling2_loop"
    EXAONE = "exaone"
    EXAONE_MOE = "exaone_moe"
    EXAONE4 = "exaone4"
    MINIMAX_01 = "minimax_01"
    MINIMAX_M2 = "minimax_m2"
    MINIMAX_M3 = "minimax_m3"
    COHERE = "cohere"
    COHERE2 = "cohere2"
    COHERE2_MOE = "cohere2_moe"
    SEED_OSS = "seed_oss"
    BAILING_MOE = "bailing_moe"
    BAILING_MOE_V2 = "bailing_moe_v2"
    SARVAM_MOE = "sarvam_moe"
    SARVAM_MLA = "sarvam_mla"
    STEP3P5 = "step3p5"
    MIMO_V2 = "mimo_v2"
    INTERNLM2 = "internlm2"
    INTERNLM3 = "internlm3"
    LLADA = "llada"
    CHAMELEON = "chameleon"
    ARCEE = "arcee"
    APERTUS = "apertus"
    NANBEIGE = "nanbeige"
    JAIS2 = "jais2"
    AFMOE = "afmoe"
    SPARK2_5 = "spark2_5"
    SMALLTHINKER = "smallthinker"
    GROVEMOE = "grovemoe"
    GPT2 = "gpt2"
    BLOOM = "bloom"
    MPT = "mpt"
    REFACT = "refact"
    FALCON = "falcon"
    GPT_BIGCODE = "gpt_bigcode"
    STABLELM = "stablelm"
    XVERSE = "xverse"
    ORION = "orion"
    GROK = "grok"
    NEMOTRON = "nemotron"
    DBRX = "dbrx"
    ARCTIC = "arctic"
    TALKIE = "talkie"
    OPENELM = "openelm"
    DECI = "deci"
    PLM = "plm"
    HRM_TEXT = "hrm-text"
    MAINCODER = "maincoder"
    MAION_CODER = "maion_coder"
    CHATGLM = "chatglm"
    BAICHUAN = "baichuan"
    GPT_NEOX = "gpt_neox"
    FLINT = "flint"
    MELLUM = "mellum"
    AION = "aion"
    DOMYN_EDGE = "domyn_edge"
    MINICPM5_MOE = "minicpm5_moe"
    RICURSIVE = "ricursive"
    METIS16 = "metis16"
    LIMITE = "limite"
    QUARK = "quark"
    ZAYA1 = "zaya1"
    K2_HORIZON = "k2_horizon"
    PLAMO = "plamo"
    PLAMO2 = "plamo2"
    PLAMO3 = "plamo3"
    JAIS = "jais"
    BEAM = "beam"
    MAPLE = "maple"
    BITNET = "bitnet"
    DREAM = "dream"
    LLADA_MOE = "llada_moe"
    RND1 = "rnd1"
    MINICPM = "minicpm"
    MINICPM3 = "minicpm3"
    T5 = "t5"


class OpenAiCodeInterpreterContainerType(str, Enum):
    AUTO = "auto"


class OpenAiCodeInterpreterToolType(str, Enum):
    CODE_INTERPRETER = "code_interpreter"


class OpenAiFunctionToolType(str, Enum):
    FUNCTION = "function"


class OpenAiNamespaceToolType(str, Enum):
    NAMESPACE = "namespace"


class OpenAiShellToolType(str, Enum):
    SHELL = "shell"


class OpenAiWebSearchToolType(str, Enum):
    WEB_SEARCH = "web_search"
    WEB_SEARCH_PREVIEW = "web_search_preview"


class Placement(str, Enum):
    """How much a job may displace to run."""

    FASTEST = "fastest"
    WHEN_QUIET = "when_quiet"
    NO_EVICTION = "no_eviction"


class ReasoningEffort(str, Enum):
    """Reasoning effort. `none` aliases `off`. A chat template gets the nearest effort it knows."""

    OFF = "off"
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class ReasoningSummary(str, Enum):
    """Reasoning summary configuration"""

    CONCISE = "concise"
    DETAILED = "detailed"
    AUTO = "auto"


class ReplyAudioOrder(str, Enum):
    """How a spoken reply orders its text and its audio."""

    INTERLEAVED = "interleaved"
    SEQUENTIAL = "sequential"


class ReplyModality(str, Enum):
    """What a chat reply is made of."""

    TEXT = "text"
    AUDIO = "audio"


class ResponseStatus(str, Enum):
    """Status of a response in the OpenResponses API"""

    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    CANCELLED = "cancelled"


class SandboxMode(str, Enum):
    """Whether tools that run model-written code are sandboxed."""

    AUTO = "auto"
    ON = "on"
    OFF = "off"


class SandboxProfile(str, Enum):
    """The starting policy for sandboxed tools: `restricted` or `developer` (toolchain paths, full network by default)."""

    RESTRICTED = "restricted"
    DEVELOPER = "developer"


class SceneKind(str, Enum):
    """Indoor scenes keep far distances; outdoor ones compress them."""

    INDOOR = "indoor"
    OUTDOOR = "outdoor"


class SearchContextSize(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SearchEmbeddingModel(str, Enum):
    """Embedding model used for ranking web search results internally."""

    EMBEDDING_GEMMA = "embedding_gemma"


class SpeechLoaderType(str, Enum):
    DIA = "dia"
    KOKORO = "kokoro"
    QWEN3_TTS = "qwen3_tts"
    POCKET_TTS = "pocket_tts"
    OMNIVOICE = "omnivoice"
    CHATTERBOX = "chatterbox"
    OUTETTS = "outetts"
    VOXCPM2 = "voxcpm2"
    ZONOS3 = "zonos3"
    FISH_S2 = "fish_s2"
    DRAMA3 = "drama3"
    YUE2 = "yue2"
    MINIMAX_MUSIC3 = "minimax_music3"
    LFM2_AUDIO = "lfm2_audio"


class SpeechOptionUse(str, Enum):
    """What a model makes of one option of a request."""

    UNUSED = "unused"
    OPTIONAL = "optional"
    REQUIRED = "required"


class SplatImageMode(str, Enum):
    """How an image-to-splat job crops its image around the object."""

    SYNTHETIC = "synthetic"
    REAL = "real"


class TimestampGranularity(str, Enum):
    WORD = "word"
    SEGMENT = "segment"


class ToolType(str, Enum):
    """Type of tool"""

    FUNCTION = "function"


class TranscriptionLoaderType(str, Enum):
    PARAKEET = "parakeet"
    WHISPER = "whisper"
    COHERE_ASR = "cohere_asr"
    COHERE_ASR_V2 = "cohere_asr_v2"
    VIBEVOICE_STREAMING = "vibevoice_streaming"
    HIBIKI = "hibiki"
    TINYASR = "tinyasr"


class TranscriptionResponseFormat(str, Enum):
    """What a transcription answers with: OpenAI's formats."""

    JSON = "json"
    TEXT = "text"
    SRT = "srt"
    VERBOSE_JSON = "verbose_json"
    VTT = "vtt"
    WAV = "wav"
    PCM = "pcm"


class TranscriptionTask(str, Enum):
    """What a recognizer writes: the speech in its own language, or an English translation of it (Whisper only)."""

    TRANSCRIBE = "transcribe"
    TRANSLATE = "translate"


class Trellis2Variant(str, Enum):
    """Which resolutions an image-to-3D job runs TRELLIS.2 at."""

    _1024_CASCADE = "1024_cascade"
    _512 = "512"
    _1024 = "1024"
    _1536_CASCADE = "1536_cascade"


class TruncationStrategy(str, Enum):
    """Truncation strategy for input"""

    AUTO = "auto"
    DISABLED = "disabled"


class TuneProfileRequest(str, Enum):
    QUALITY = "quality"
    BALANCED = "balanced"
    FAST = "fast"


class WebSearchContentType(str, Enum):
    TEXT = "text"
    IMAGE = "image"


class WebSearchReturnTokenBudget(str, Enum):
    DEFAULT = "default"
    UNLIMITED = "unlimited"


@dataclass(kw_only=True)
class AdapterGenerationSelection:
    """An exact immutable LoRA adapter generation."""

    generation: str


@dataclass(kw_only=True)
class AdapterSpec:
    """Runtime LoRA adapter management; listing adapters is always allowed."""

    root: str | None = None
    runtime_updates: bool | None = None


@dataclass(kw_only=True)
class AgenticSpec:
    agent_permission: AgentPermission | None = None
    code_execution: CodeExecutionConfig | None = None
    max_tool_rounds: int | None = None
    mcp: McpClientConfig | None = None
    sandbox: SandboxMode | None = None
    sandbox_limits: SandboxLimits | None = None
    sandbox_profile: SandboxProfile | None = None
    search: SearchSpec | None = None
    shell: ShellConfig | None = None
    tool_dispatch_url: str | None = None


@dataclass(kw_only=True)
class AllowedToolChoiceFunction:
    name: str
    type: Literal["function"] = "function"


@dataclass(kw_only=True)
class AllowedToolChoiceWebSearchPreview:
    type: Literal["web_search_preview"] = "web_search_preview"


@dataclass(kw_only=True)
class AllowedToolChoiceCodeInterpreter:
    type: Literal["code_interpreter"] = "code_interpreter"


@dataclass(kw_only=True)
class AllowedToolChoiceShell:
    type: Literal["shell"] = "shell"


@dataclass(kw_only=True)
class AllowedToolsToolChoice:
    mode: AllowedToolsMode
    tools: list[AllowedToolChoice]
    type: AllowedToolsToolChoiceType = "allowed_tools"


@dataclass(kw_only=True)
class AnthropicContainer:
    skills: list[AnthropicSkillReference] | None = None


@dataclass(kw_only=True)
class AnthropicContentBlock:
    cache_control: dict[str, Any] | None = None
    citations: dict[str, Any] | None = None
    content: dict[str, Any] | None = None
    id: str | None = None
    input: dict[str, Any] | None = None
    is_error: bool | None = None
    name: str | None = None
    signature: str | None = None
    source: AnthropicImageSource | None = None
    text: str | None = None
    thinking: str | None = None
    tool_use_id: str | None = None
    type: str


@dataclass(kw_only=True)
class AnthropicCountTokensResponse:
    input_tokens: int


@dataclass(kw_only=True)
class AnthropicError:
    error: AnthropicErrorBody
    type: str | None = None


@dataclass(kw_only=True)
class AnthropicErrorBody:
    message: str
    type: str


@dataclass(kw_only=True)
class AnthropicImageSource:
    data: str | None = None
    media_type: str | None = None
    type: str
    url: str | None = None


@dataclass(kw_only=True)
class AnthropicJsonOutputFormat:
    schema: dict[str, Any]
    type: str


@dataclass(kw_only=True)
class AnthropicMessage:
    content: AnthropicMessageContent
    role: str


@dataclass(kw_only=True)
class AnthropicMessageResponse:
    content: list[AnthropicResponseContentBlock]
    files: list[Any] | None = None
    id: str
    model: str
    role: str | None = None
    session_id: str | None = None
    stop_reason: str
    stop_sequence: str | None = None
    type: str | None = None
    usage: AnthropicUsage


@dataclass(kw_only=True)
class AnthropicMessagesRequest:
    agent_permission: str | None = None
    code_execution_permission: str | None = None
    container: AnthropicContainer | None = None
    dry_allowed_length: int | None = None
    dry_base: float | None = None
    dry_multiplier: float | None = None
    dry_sequence_breakers: list[str] | None = None
    enable_code_execution: bool | None = None
    enable_thinking: bool | None = None
    files: list[Any] | None = None
    frequency_penalty: float | None = None
    grammar: Grammar | None = None
    host_tools: list[str] | None = None
    logit_bias: dict[str, float] | None = None
    logits_processors: list[str] | None = None
    logprobs: bool | None = None
    max_tokens: int | None = None
    max_tool_rounds: int | None = None
    messages: list[AnthropicMessage]
    metadata: dict[str, Any] | None = None
    min_p: float | None = None
    model: str | None = None
    output_config: AnthropicOutputConfig | None = None
    presence_penalty: float | None = None
    reasoning_effort: ReasoningEffort | None = None
    repetition_penalty: float | None = None
    response_format: ResponseFormat | None = None
    session_id: str | None = None
    stop_sequences: list[str] | None = None
    stream: bool | None = None
    system: AnthropicSystem | None = None
    temperature: float | None = None
    thinking: AnthropicThinking | None = None
    tool_choice: AnthropicToolChoice | None = None
    tools: list[AnthropicTool] | None = None
    top_k: int | None = None
    top_logprobs: int | None = None
    top_p: float | None = None
    truncate_sequence: bool | None = None
    web_search_options: WebSearchOptions | None = None


@dataclass(kw_only=True)
class AnthropicOutputConfig:
    effort: str | None = None
    format: AnthropicJsonOutputFormat | None = None


@dataclass(kw_only=True)
class AnthropicResponseContentBlock:
    id: str | None = None
    input: dict[str, Any] | None = None
    name: str | None = None
    signature: str | None = None
    text: str | None = None
    thinking: str | None = None
    type: str


@dataclass(kw_only=True)
class AnthropicSkillListObject:
    data: list[AnthropicSkillObject]
    has_more: bool
    next_page: str | None = None


@dataclass(kw_only=True)
class AnthropicSkillObject:
    created_at: str
    display_title: str
    id: str
    latest_version: str
    source: str
    type: str
    updated_at: str


@dataclass(kw_only=True)
class AnthropicSkillReference:
    skill_id: str
    type: str
    version: Any = None


@dataclass(kw_only=True)
class AnthropicSkillVersionListObject:
    data: list[AnthropicSkillVersionObject]
    has_more: bool
    next_page: str | None = None


@dataclass(kw_only=True)
class AnthropicSkillVersionObject:
    created_at: str
    description: str
    directory: str
    id: str
    name: str
    skill_id: str
    type: str
    version: str


@dataclass(kw_only=True)
class AnthropicThinking:
    budget_tokens: int | None = None
    display: str | None = None
    type: str


@dataclass(kw_only=True)
class AnthropicTool:
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None
    cache_control: dict[str, Any] | None = None
    description: str | None = None
    input_schema: dict[str, Any] | None = None
    max_uses: int | None = None
    name: str | None = None
    strict: bool | None = None
    type: str | None = None
    user_location: AnthropicWebSearchUserLocation | None = None


@dataclass(kw_only=True)
class AnthropicToolChoice:
    name: str | None = None
    type: str


@dataclass(kw_only=True)
class AnthropicUsage:
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    input_tokens: int
    output_tokens: int


@dataclass(kw_only=True)
class AnthropicWebSearchUserLocation:
    city: str | None = None
    country: str | None = None
    region: str | None = None
    timezone: str | None = None
    type: str


@dataclass(kw_only=True)
class AnyMoeConfig:
    batch_size: int | None = None
    epochs: int | None = None
    expert_type: AnyMoeExpertType
    gate_model_id: str | None = None
    hidden_size: int
    loss_csv_path: str | None = None
    lr: float | None = None
    training: bool | None = None


@dataclass(kw_only=True)
class AnyMoeExpertTypeLoraAdapter:
    alpha: float
    rank: int
    target_modules: list[str]
    _external = 'lora_adapter'


@dataclass(kw_only=True)
class AnyMoeSpec:
    """The AnyMoE layer to build on top of the loaded model."""

    config: AnyMoeConfig
    layers: list[int] | None = None
    mlp: str
    model_ids: list[str]
    path: str
    prefix: str


@dataclass(kw_only=True)
class ApprovalDecisionRequest:
    """Decision payload for a pending agentic tool approval."""

    decision: ApprovalDecision
    message: str | None = None
    remember_for_session: bool | None = None


@dataclass(kw_only=True)
class ApprovalDecisionResponse:
    status: str


@dataclass(kw_only=True)
class ApproximateUserLocation:
    city: str | None = None
    country: str | None = None
    region: str | None = None
    timezone: str | None = None


@dataclass(kw_only=True)
class AudioBufferDeleted:
    deleted: bool
    id: str
    object: str


@dataclass(kw_only=True)
class AudioBufferObject:
    """A buffer as its client sees it."""

    created_at: int
    duration: float
    ended: bool
    expires_at: int
    id: str
    model: str
    object: str
    sample_rate: int
    url: str


@dataclass(kw_only=True)
class AudioBufferRequest:
    """Opens an audio buffer on a model that hears audio as it is recorded (Fish Realtime): mono audio at the model's rate is pushed as it arrives and encoded there and then, and a chat request names the buffer in place of the clip; an inference.rs extension."""

    expires_after_seconds: int | None = None
    model: str | None = None
    sample_rate: int | None = None


@dataclass(kw_only=True)
class BuiltinToolChoice:
    type: BuiltinToolChoiceType


@dataclass(kw_only=True)
class CacheStats:
    """Cache counters for each loaded model, counted since it loaded (the prefix ones since its engine last started); a caller diffs two readings to see what the requests between them used."""

    data: list[ModelCacheStats]
    object: str


@dataclass(kw_only=True)
class CalibrationApplyRequest:
    model: str | None = None
    save_cimatrix: str | None = None


@dataclass(kw_only=True)
class CalibrationStatus:
    collecting: bool
    layers: int
    layers_tracking: int
    max_rows: int
    min_rows: int
    total_rows: int


@dataclass(kw_only=True)
class ChatAudioParams:
    """How a chat reply with `modalities: [\"text\", \"audio\"]` is spoken."""

    format: AudioReplyFormat | None = None
    order: ReplyAudioOrder | None = None
    temperature: float | None = None
    top_k: int | None = None
    voice: str | None = None


@dataclass(kw_only=True)
class ChatCompletionChunkChoice:
    delta: ChatCompletionChunkDelta
    finish_reason: str | None = None
    index: int
    logprobs: Any = None


@dataclass(kw_only=True)
class ChatCompletionChunkDelta:
    content: str | None = None
    reasoning_content: str | None = None
    role: str
    tool_calls: list[Any] | None = None


@dataclass(kw_only=True)
class ChatCompletionChunkResponse:
    adapter_generation: str | None = None
    choices: list[ChatCompletionChunkChoice]
    created: int
    id: str
    model: str
    object: str
    session_id: str | None = None
    system_fingerprint: str
    usage: CompletionUsageResponse | None = None


@dataclass(kw_only=True)
class ChatCompletionRequest:
    """Chat completion request following OpenAI's specification"""

    adapter: AdapterSelection | None = None
    agent_permission: str | None = None
    audio: ChatAudioParams | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    code_execution_permission: str | None = None
    dry_allowed_length: int | None = None
    dry_base: float | None = None
    dry_multiplier: float | None = None
    dry_sequence_breakers: list[str] | None = None
    enable_shell: bool | None = None
    enable_thinking: bool | None = None
    files: list[Any] | None = None
    frequency_penalty: float | None = None
    grammar: Grammar | None = None
    host_tools: list[str] | None = None
    ignore_eos: bool | None = None
    logit_bias: dict[str, float] | None = None
    logits_processors: list[str] | None = None
    logprobs: bool | None = None
    max_tokens: int | None = None
    max_tool_rounds: int | None = None
    messages: Union[list[Message], str]
    min_p: float | None = None
    mm_processor_kwargs: dict[str, Any] | None = None
    modalities: list[ReplyModality] | None = None
    model: str | None = None
    n: int | None = None
    parallel_tool_calls: bool | None = None
    prefix_cache_ttl_secs: int | None = None
    presence_penalty: float | None = None
    reasoning_effort: ReasoningEffort | None = None
    repetition_penalty: float | None = None
    response_format: ResponseFormat | None = None
    seed: int | None = None
    session_id: str | None = None
    shell_skill_references: list[OpenAiShellSkillReference] | None = None
    stop: StopTokens | None = None
    stop_token_ids: list[int] | None = None
    stream: bool | None = None
    stream_options: ChatStreamOptions | None = None
    temperature: float | None = None
    thinking_budget: int | None = None
    tool_choice: ToolChoice | None = None
    tools: list[OpenAiTool] | None = None
    top_k: int | None = None
    top_logprobs: int | None = None
    top_p: float | None = None
    truncate_sequence: bool | None = None
    web_search_options: WebSearchOptions | None = None


@dataclass(kw_only=True)
class ChatCompletionResponse:
    adapter_generation: str | None = None
    agentic_tool_calls: list[Any] | None = None
    choices: list[ChatCompletionResponseChoice]
    created: int
    files: list[Any] | None = None
    id: str
    model: str
    object: str
    session_id: str | None = None
    system_fingerprint: str
    usage: CompletionUsageResponse


@dataclass(kw_only=True)
class ChatCompletionResponseChoice:
    finish_reason: str
    index: int
    logprobs: Any = None
    message: ChatCompletionResponseMessage


@dataclass(kw_only=True)
class ChatCompletionResponseMessage:
    content: str | None = None
    reasoning_content: str | None = None
    role: str
    tool_calls: list[Any] | None = None


@dataclass(kw_only=True)
class ChatStreamOptions:
    """What a streamed chat reply reports besides its deltas."""

    continuous_usage_stats: bool | None = None
    include_usage: bool | None = None


@dataclass(kw_only=True)
class CodeExecutionConfig:
    """Python code execution config."""

    permission: CodeExecutionPermission | None = None
    python_path: str | None = None
    sandbox_policy: SandboxPolicy | None = None
    timeout_secs: int | None = None
    working_directory: str | None = None


@dataclass(kw_only=True)
class CompletionChunkChoice:
    finish_reason: str | None = None
    index: int
    logprobs: Any = None
    text: str


@dataclass(kw_only=True)
class CompletionChunkResponse:
    adapter_generation: str | None = None
    choices: list[CompletionChunkChoice]
    created: int
    id: str
    model: str
    object: str
    system_fingerprint: str


@dataclass(kw_only=True)
class CompletionRequest:
    """Legacy OpenAI compatible text completion request"""

    adapter: AdapterSelection | None = None
    best_of: int | None = None
    dry_allowed_length: int | None = None
    dry_base: float | None = None
    dry_multiplier: float | None = None
    dry_sequence_breakers: list[str] | None = None
    echo: bool | None = None
    frequency_penalty: float | None = None
    grammar: Grammar | None = None
    ignore_eos: bool | None = None
    logit_bias: dict[str, float] | None = None
    logits_processors: list[str] | None = None
    logprobs: int | None = None
    max_tokens: int | None = None
    min_p: float | None = None
    model: str | None = None
    n: int | None = None
    presence_penalty: float | None = None
    prompt: CompletionPrompt
    repetition_penalty: float | None = None
    seed: int | None = None
    stop: StopTokens | None = None
    stop_token_ids: list[int] | None = None
    stream: bool | None = None
    suffix: str | None = None
    temperature: float | None = None
    tool_choice: ToolChoice | None = None
    tools: list[Tool] | None = None
    top_k: int | None = None
    top_p: float | None = None
    truncate_sequence: bool | None = None
    user: str | None = None


@dataclass(kw_only=True)
class CompletionResponse:
    adapter_generation: str | None = None
    choices: list[CompletionResponseChoice]
    created: int
    id: str
    model: str
    object: str
    system_fingerprint: str
    usage: CompletionUsageResponse


@dataclass(kw_only=True)
class CompletionResponseChoice:
    finish_reason: str
    index: int
    logprobs: Any = None
    text: str


@dataclass(kw_only=True)
class CompletionUsageResponse:
    avg_compl_tok_per_sec: float
    avg_prompt_tok_per_sec: float
    avg_tok_per_sec: float
    completion_tokens: int
    prompt_tokens: int
    prompt_tokens_details: PromptTokensDetailsResponse | None = None
    speculative: SpeculativeUsageResponse | None = None
    total_completion_time_sec: float
    total_prompt_time_sec: float
    total_time_sec: float
    total_tokens: int


@dataclass(kw_only=True)
class ContainerFileListObject:
    data: list[ContainerFileMetadata]
    object: str


@dataclass(kw_only=True)
class ContainerFileMetadata:
    """OpenAI-compatible container file metadata backed by the same in-process file store."""

    bytes: int
    container_id: str
    created_at: int
    filename: str
    format: str | None = None
    id: str
    mime_type: str
    object: str
    source: SourceMeta


@dataclass(kw_only=True)
class ControlVectorFile:
    """A control vector file (llama.cpp's GGUF, `direction.<layer>`, or a safetensors file with those names) and the scale its directions are added at."""

    path: str
    scale: float | None = None


@dataclass(kw_only=True)
class ControlVectors:
    """The control vectors a model is steered by: each layer's output gains the files' (and derived vectors') directions for it, summed at their scales, within `layer_range` when one is given. A looped model's repeated layers add theirs on every pass. A derived vector is reported back as its cached file."""

    derived: list[DerivedControlVector] | None = None
    files: list[ControlVectorFile] | None = None
    layer_range: list[int] | None = None
    loop_guidance: float | None = None


@dataclass(kw_only=True)
class ControlVectorsResponse:
    """The control vectors a model is steered by after the request."""

    vectors: ControlVectors


@dataclass(kw_only=True)
class DecisionAnswerChoice:
    choice: str
    confidence: float
    probabilities: dict[str, Any]
    type: Literal["choice"] = "choice"


@dataclass(kw_only=True)
class DecisionAnswerChoices:
    """To a `choice` with `multiple`."""

    choices: list[str]
    probabilities: dict[str, Any]
    type: Literal["choice"] = "choice"


@dataclass(kw_only=True)
class DecisionAnswerScore:
    confidence: float
    legend: dict[str, Any]
    probabilities: dict[str, Any]
    score: float
    type: Literal["score"] = "score"


@dataclass(kw_only=True)
class DecisionAnswerNoul:
    noul: float
    type: Literal["noul"] = "noul"


@dataclass(kw_only=True)
class DecisionAnswerEstimate:
    """To a `number` with a `range`."""

    interval: list[float]
    number: float
    type: Literal["number"] = "number"
    unit: str | None = None


@dataclass(kw_only=True)
class DecisionAnswerNumber:
    """To a `number` without a `range`."""

    found: float
    number: float | None = None
    path: str | None = None
    span: list[int] | None = None
    text: str | None = None
    type: Literal["number"] = "number"
    unit: str | None = None


@dataclass(kw_only=True)
class DecisionAnswerText:
    found: float
    path: str | None = None
    span: list[int] | None = None
    text: str | None = None
    type: Literal["text"] = "text"


@dataclass(kw_only=True)
class DecisionAnswerDate:
    date: str | None = None
    found: float
    path: str | None = None
    span: list[int] | None = None
    text: str | None = None
    type: Literal["date"] = "date"


@dataclass(kw_only=True)
class DecisionAnswerBox:
    box: DecisionBox | None = None
    confidence: float
    found: float
    type: Literal["box"] = "box"


@dataclass(kw_only=True)
class DecisionAnswerBoxes:
    at_least: bool
    boxes: list[DecisionFoundBox]
    count: int
    presence: list[float]
    type: Literal["boxes"] = "boxes"


@dataclass(kw_only=True)
class DecisionBox:
    """The edges of a box, as fractions of the picture's height and width from its top left corner."""

    bottom: float
    left: float
    right: float
    top: float


@dataclass(kw_only=True)
class DecisionCapabilities:
    """What a loaded model takes in a decision request, each option named for the request's."""

    abstain_below: bool
    audio: bool
    images: bool
    multiple: bool
    score_readout: bool
    set_size: bool
    types: list[DecisionQuestionType]


@dataclass(kw_only=True)
class DecisionFoundBox:
    """One of the instances a `boxes` question found."""

    box: DecisionBox
    confidence: float
    found: float


@dataclass(kw_only=True)
class DecisionRequest:
    """Decision request: typed questions about a state, each answered by a decision model in one pass. It takes the shape of TypeSafe's System One API, which `/v1/systemone` also serves."""

    abstain_below: float | None = None
    assets: dict[str, Any] | None = None
    files: list[str] | None = None
    images: list[str] | None = None
    model: str | None = None
    questions: dict[str, Any]
    score_readout: DecisionScoreReadout | None = None
    set_size: int | None = None
    state: dict[str, Any]


@dataclass(kw_only=True)
class DecisionRequestQuestion:
    """One typed question about the request's state."""

    criteria: dict[str, Any] | None = None
    instructions: dict[str, Any] | None = None
    max: int | None = None
    multiple: bool | None = None
    range: list[float] | None = None
    step: float | None = None
    type: DecisionQuestionType | None = None
    unit: str | None = None


@dataclass(kw_only=True)
class DecisionResponse:
    answers: dict[str, Any]
    model: str
    usage: DecisionUsage


@dataclass(kw_only=True)
class DecisionUsage:
    input_tokens: int
    output_tokens: int


@dataclass(kw_only=True)
class DefaultModel:
    """The model a request without `model`, or naming `default`, goes to."""

    model_id: str


@dataclass(kw_only=True)
class DerivedControlVector:
    """A control vector derived on the loaded model from contrasting texts (llama.cpp's `cvector-generator` `mean` method): each positive text pairs with the negative one at its index, and the vector is their layer outputs' mean difference, normalized per layer. Derived once and cached, keyed on the model and the texts."""

    method: str | None = None
    negative: list[str]
    positive: list[str]
    scale: float | None = None


@dataclass(kw_only=True)
class DetokenizeRequest:
    model: str | None = None
    skip_special_tokens: bool | None = True
    tokens: list[int]


@dataclass(kw_only=True)
class DetokenizeResponse:
    text: str


@dataclass(kw_only=True)
class DiarizationRequest:
    """Speaker diarization request; the audio travels beside it (a multipart `file` over HTTP)."""

    model: str | None = None
    response_format: DiarizationResponseFormat | None = None
    return_probabilities: bool | None = None
    threshold: float | None = None


@dataclass(kw_only=True)
class DiarizationResponse:
    duration: float
    frame_seconds: float
    num_speakers: int
    probabilities: list[list[float]] | None = None
    segments: list[DiarizationSegment]


@dataclass(kw_only=True)
class DiarizationSegment:
    """One speaker's turn, in seconds from the start of the audio; speakers are the model's output slots."""

    end: float
    speaker: int
    start: float


@dataclass(kw_only=True)
class EmbeddingCapabilities:
    """What a loaded embedding model or reranker does with a text."""

    dimensions: EmbeddingDimensions | None = None
    prompts: dict[str, str]
    reranks: bool
    tasks: list[str]


@dataclass(kw_only=True)
class EmbeddingData:
    embedding: EmbeddingVector
    index: int
    object: str


@dataclass(kw_only=True)
class EmbeddingDimensionsList:
    """Only the sizes listed"""

    sizes: list[int]
    type: Literal["list"] = "list"


@dataclass(kw_only=True)
class EmbeddingDimensionsRange:
    """Any whole number from `min` to `max`"""

    max: int
    min: int
    type: Literal["range"] = "range"


@dataclass(kw_only=True)
class EmbeddingRequest:
    dimensions: int | None = None
    encoding_format: EmbeddingEncodingFormat | None = None
    input: EmbeddingInput
    model: str | None = None
    task: str | None = None
    truncate_sequence: bool | None = None
    user: str | None = None


@dataclass(kw_only=True)
class EmbeddingResponse:
    data: list[EmbeddingData]
    model: str
    object: str
    usage: EmbeddingUsage


@dataclass(kw_only=True)
class EmbeddingUsage:
    prompt_tokens: int
    total_tokens: int


@dataclass(kw_only=True)
class EncoderCacheStats:
    hits: int
    misses: int


@dataclass(kw_only=True)
class EngineSpec:
    """What to load and how to run it: the JSON form of the options `inference serve` takes. With neither `model` nor `models` the engine starts empty, and `add_model` loads what it serves."""

    adapters: AdapterSpec | None = None
    agentic: AgenticSpec | None = None
    anymoe: AnyMoeSpec | None = None
    default_model_id: str | None = None
    model: ModelSelected | None = None
    model_id: str | None = None
    models: list[ModelSpec] | None = None
    runtime: RuntimeSpec | None = None
    skills: SkillsSpec | None = None


@dataclass(kw_only=True)
class Exl3WriteConfig:
    """An EXL3 model to write from a calibration file, laid out as exllamav3's converter writes one: each linear encoded at `bits` (the output head at `head_bits`, default 6) on `codebook` (`3inst`, `mcg` or `mul1`, the default), the other tensors copied."""

    bits: float
    codebook: str | None = None
    head_bits: float | None = None
    output: str
    resident: bool | None = None


@dataclass(kw_only=True)
class FileCitation:
    """File citation details"""

    file_id: str
    quote: str | None = None


@dataclass(kw_only=True)
class FileDeleted:
    deleted: bool
    id: str
    object: str


@dataclass(kw_only=True)
class FileListObject:
    data: list[FileMetadata]
    object: str


@dataclass(kw_only=True)
class FileMetadata:
    """OpenAI file metadata + inference.rs extensions (`format`, `mime_type`, `source`, `truncated`)."""

    bytes: int
    created_at: int
    filename: str
    format: str | None = None
    id: str
    mime_type: str
    object: str
    purpose: str
    source: SourceMeta
    truncated: bool | None = None


@dataclass(kw_only=True)
class FilePathInfo:
    """File path information"""

    file_id: str


@dataclass(kw_only=True)
class Function:
    """Function definition for a tool. The model's chat template gets every field as the client wrote it."""

    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


@dataclass(kw_only=True)
class FunctionCalled:
    """Represents a function call made by the assistant"""

    arguments: str
    name: str


@dataclass(kw_only=True)
class GenerationDefaults:
    do_sample: bool | None = None
    max_length: int | None = None
    max_new_tokens: int | None = None
    min_p: float | None = None
    no_repeat_ngram_size: int | None = None
    repetition_penalty: float | None = None
    suppress_tokens: list[int] | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None


@dataclass(kw_only=True)
class GrammarRegex:
    type: Literal["regex"] = "regex"
    value: str


@dataclass(kw_only=True)
class GrammarJsonSchema:
    type: Literal["json_schema"] = "json_schema"
    value: dict[str, Any]


@dataclass(kw_only=True)
class GrammarLlguidanceValueGrammars:
    """Grammar configuration with lexer settings"""

    json_schema: dict[str, Any] | None = None
    lark_grammar: str | None = None
    name: str | None = None


@dataclass(kw_only=True)
class GrammarLlguidanceValue:
    """Top-level grammar configuration for LLGuidance"""

    grammars: list[GrammarLlguidanceValueGrammars]
    max_tokens: int | None = None


@dataclass(kw_only=True)
class GrammarLlguidance:
    type: Literal["llguidance"] = "llguidance"
    value: GrammarLlguidanceValue


@dataclass(kw_only=True)
class GrammarLark:
    type: Literal["lark"] = "lark"
    value: str


@dataclass(kw_only=True)
class HessiansConfig:
    """Each linear's input Hessian over a calibration text, `<key>.safetensors` each in exllamav3's `--hessians` layout."""

    calibration_file: str
    chunk_size: int | None = 1024
    output: str
    per_expert: bool | None = None
    resident: bool | None = None
    twin: str | None = None
    twin_free_routes: bool | None = None


@dataclass(kw_only=True)
class ImageChoice:
    b64_json: str | None = None
    url: str | None = None


@dataclass(kw_only=True)
class ImageEditRequest:
    """Image edit request: one image to edit, or several subject references for a new scene."""

    guidance_scale: float | None = None
    height: int | None = None
    images: list[ImageReference]
    model: str | None = None
    n: int | None = None
    prompt: str
    response_format: ImageGenerationResponseFormat | None = None
    seed: int | None = None
    steps: int | None = None
    width: int | None = None


@dataclass(kw_only=True)
class ImageGenerationRequest:
    """Image generation request"""

    guidance_scale: float | None = None
    height: int | None = None
    model: str | None = None
    n: int | None = None
    prompt: str
    response_format: ImageGenerationResponseFormat | None = None
    seed: int | None = None
    steps: int | None = None
    width: int | None = None


@dataclass(kw_only=True)
class ImageGenerationResponse:
    created: int
    data: list[ImageChoice]


@dataclass(kw_only=True)
class ImageReference:
    """One image an edit request conditions on."""

    image_url: str


@dataclass(kw_only=True)
class ImageTo3dJob:
    """TRELLIS.2's textured mesh of the object in the job's one image."""

    faces: int | None = None
    placement: Placement | None = None
    print_size_mm: float | None = None
    remesh: bool | None = None
    remove_background: bool | None = None
    samples: int | None = None
    seed: int | None = None
    shape_sampler: Trellis2Sampler | None = None
    structure_sampler: Trellis2Sampler | None = None
    texture_sampler: Trellis2Sampler | None = None
    texture_size: int | None = None
    variant: Trellis2Variant | None = None
    vertex_colors: bool | None = None


@dataclass(kw_only=True)
class ImageToMeshJob:
    """LATO.2's mesh (artist-like topology, untextured) of the object in the job's one image."""

    close_loops: int | None = None
    placement: Placement | None = None
    remove_background: bool | None = None
    seed: int | None = None
    topology_steps: int | None = None
    vertex_steps: int | None = None
    vertices: int | None = None


@dataclass(kw_only=True)
class ImageToSplatJob:
    """Idol's Gaussian splats of the object in the job's one image."""

    gaussians: int | None = None
    guidance: float | None = None
    mode: SplatImageMode | None = None
    placement: Placement | None = None
    print_size_mm: float | None = None
    rescale_t: float | None = None
    seed: int | None = None
    steps: int | None = None
    texture_size: int | None = None


@dataclass(kw_only=True)
class InOrderQuantizeConfig:
    """A dense float GGUF quantized with GPTAQ in the order the model runs its linears: each group of them (q/k/v, output, gate/up, down) is fit to the full-precision model's outputs on the inputs the groups quantized before it give it."""

    calibration_file: str
    chunk_size: int | None = 1024
    gptq_damp: float | None = 0.1
    imatrix: str | None = None
    llama_cpp: bool | None = None
    output: str
    tensor_types: list[str]


@dataclass(kw_only=True)
class IncompleteDetails:
    """Details about incomplete responses"""

    reason: IncompleteReason


@dataclass(kw_only=True)
class InputTokensDetails:
    """Detailed input token breakdown"""

    audio_tokens: int | None = None
    cached_tokens: int | None = None
    image_tokens: int | None = None
    text_tokens: int | None = None


@dataclass(kw_only=True)
class JobDeleted:
    """A job removed with its folder."""

    deleted: bool
    id: str


@dataclass(kw_only=True)
class JobEventStatus:
    status: JobStatus
    type: Literal["status"] = "status"


@dataclass(kw_only=True)
class JobEventWaiting:
    """A queued job can't start yet, and why."""

    reason: str
    type: Literal["waiting"] = "waiting"


@dataclass(kw_only=True)
class JobEventStage:
    name: str
    total: int
    type: Literal["stage"] = "stage"


@dataclass(kw_only=True)
class JobEventProgress:
    done: int
    total: int
    type: Literal["progress"] = "progress"


@dataclass(kw_only=True)
class JobEventFinished:
    error: str | None = None
    status: JobStatus
    type: Literal["finished"] = "finished"


@dataclass(kw_only=True)
class JobFilePath:
    """Where a job's file is on this machine."""

    path: str


@dataclass(kw_only=True)
class JobFileRequest:
    """A file in a job's folder, given relative to it."""

    file: str
    id: str


@dataclass(kw_only=True)
class JobList:
    """This owner's jobs, newest first."""

    data: list[JobRecord]


@dataclass(kw_only=True)
class JobOutput:
    """A file a job made."""

    file: str
    name: str


@dataclass(kw_only=True)
class JobPreview:
    """An image that shows how the job is going."""

    caption: str
    file: str
    stage: str


@dataclass(kw_only=True)
class JobRecord:
    """A job's record: what it was asked, how far it got, and what it made."""

    created_at: float
    device: int | None = None
    error: str | None = None
    finished_at: float | None = None
    id: str
    inputs: list[str] | None = None
    kind: str
    outputs: list[JobOutput] | None = None
    owner: str | None = None
    previews: list[JobPreview] | None = None
    report: dict[str, Any] | None = None
    request: dict[str, Any]
    stages: list[JobStage] | None = None
    started_at: float | None = None
    status: JobStatus
    waiting: str | None = None


@dataclass(kw_only=True)
class JobStage:
    done: int
    finished_at: float | None = None
    name: str
    started_at: float
    total: int


@dataclass(kw_only=True)
class JobSubmission:
    """A job and the files it takes, by their paths on this machine."""

    inputs: list[str] | None = None
    request: JobRequest


@dataclass(kw_only=True)
class JobsConfig:
    """Where jobs keep their folders and which weights they run."""

    birefnet: str | None = None
    clip_large: str | None = None
    devices: list[int] | None = None
    dinov2_large: str | None = None
    dinov2_reg: str | None = None
    dinov3: str | None = None
    dinov3_hplus: str | None = None
    dir: str | None = None
    drain_timeout_secs: int | None = 120
    flux2_vae: str | None = None
    hi3d: str | None = None
    idol: str | None = None
    jovox: str | None = None
    lato2: str | None = None
    lpips: str | None = None
    ltx2: str | None = None
    models_repo: str | None = None
    moge: str | None = None
    placement: Placement | None = Placement.FASTEST
    trellis2: str | None = None
    trellis_large: str | None = None
    wan: str | None = None
    worldmirror: str | None = None
    worldmirror_repo: str | None = "tencent/HY-World-2.0"
    worldstereo: str | None = None


@dataclass(kw_only=True)
class JsonSchemaResponseFormat:
    """JSON Schema for structured responses"""

    name: str
    schema: Any


@dataclass(kw_only=True)
class KldBaseJob:
    """A KL-divergence base to write: the text, the tokens a chunk, the most chunks and the file."""

    chunks: int
    n_ctx: int
    output: str
    text: str


@dataclass(kw_only=True)
class KldScoreConfig:
    bases: list[str]
    candidates: list[str] | None = None
    scores_out: str | None = None


@dataclass(kw_only=True)
class LanguageIdRequest:
    """Spoken language identification request; the audio travels beside it (a multipart `file` over HTTP). A clip past a minute is read for its first minute."""

    model: str | None = None
    return_embedding: bool | None = None
    top_k: int | None = None


@dataclass(kw_only=True)
class LanguageIdResponse:
    ambiguous: bool
    duration: float
    embedding: list[float] | None = None
    language: str
    languages: list[LanguageScore]
    probability: float


@dataclass(kw_only=True)
class LanguageScore:
    """A language and how likely the audio is in it."""

    language: str
    name: str
    probability: float


@dataclass(kw_only=True)
class LayoutCorrection0:
    """Turned this many quarter turns counter-clockwise, exactly."""

    quarter_turns: int


@dataclass(kw_only=True)
class LayoutCorrection1:
    """Resampled through this 3x3 page homography (row-major, page pixels to corrected pixels)."""

    homography: list[list[float]]


@dataclass(kw_only=True)
class LayoutDetectRequest:
    """A page to find the layout regions of."""

    crops: bool | None = None
    image: str
    model: str
    straighten: bool | None = None
    threshold: float | None = None


@dataclass(kw_only=True)
class LayoutDetectResponse:
    correction: LayoutCorrection | None = None
    geometry: LayoutGeometry | None = None
    height: int
    regions: list[LayoutRegion]
    width: int


@dataclass(kw_only=True)
class LayoutGeometry:
    """A page's geometry as PP-DocLayoutV4's deformation head estimates it."""

    kx: float
    ky: float
    roll: float
    roll_confidence: float
    shear: float


@dataclass(kw_only=True)
class LayoutRegion:
    """One region of a page, in reading order (predicted by PP-DocLayoutV3 or V4, from the boxes' layout for DocLayout-YOLO)."""

    bbox: list[float]
    crop: str | None = None
    label: str
    polygon: list[list[float]]
    score: float


@dataclass(kw_only=True)
class LoadLoraAdapterRequest:
    expected_generation: str | None = None
    load_inplace: bool | None = False
    lora_name: str
    lora_path: str
    model: str | None = None


@dataclass(kw_only=True)
class LoraAdapterListResponse:
    data: list[LoraAdapterObject]
    generations: list[LoraResidentGenerationObject]
    max_adapters: int
    max_bytes: int
    max_rank: int
    object: str
    resident_bytes: int
    resident_generations: int
    retired_generations: int


@dataclass(kw_only=True)
class LoraAdapterObject:
    bytes: int
    generation: str
    id: str
    object: str
    rank: int
    revision: str | None = None
    source: str | None = None


@dataclass(kw_only=True)
class LoraAdapterSpec:
    """Alias and source used to preload a LoRA adapter."""

    alias: str
    base_model_name: str | None = None
    revision: str | None = None
    source: str


@dataclass(kw_only=True)
class LoraResidentGenerationObject:
    active_leases: int
    aliases: list[str]
    bytes: int
    generation: str
    rank: int
    retired: bool


@dataclass(kw_only=True)
class LoraRuntimeConfig:
    """Admission limits for a dynamic LoRA runtime."""

    max_adapters: int | None = 16
    max_bytes: int | None = 8589934592
    max_rank: int | None = 256


@dataclass(kw_only=True)
class ManagedDeleteRequest:
    """What to delete: a repository from the Hugging Face cache, or a GGUF in a model folder."""

    path: str | None = None
    repo_id: str | None = None


@dataclass(kw_only=True)
class ManagedDeletion:
    deleted: str
    freed_bytes: int


@dataclass(kw_only=True)
class ManagedDownloadRequest:
    """A download into the server's Hugging Face cache."""

    files: list[str] | None = None
    quant: str | None = None
    repo_id: str
    revision: str | None = None


@dataclass(kw_only=True)
class ManagedLoadRequest:
    """A load: what to load, the id requests will name it by, and how to run it."""

    control_vectors: ControlVectors | None = None
    device: str | None = None
    loop_guidance_logits: bool | None = None
    loop_passes: int | None = None
    max_seqs: int | None = None
    mmproj: str | None = None
    model_id: str
    mtp: MtpSpec | None = None
    paged_cache_layers: PagedCacheLayers | None = None
    paged_cache_type: PagedCacheType | None = None
    paged_context_len: int | None = None
    paged_kv_on_host: bool | None = None
    source: str
    tok_model_id: str | None = None
    vad: str | None = None
    vision: bool | None = None


@dataclass(kw_only=True)
class ManagedModel:
    """A served model and where it came from."""

    kind: ManagedKind
    model_id: str
    projector: str | None = None
    source: str | None = None
    status: ModelStatus
    vad: str | None = None


@dataclass(kw_only=True)
class ManagedModels:
    data: list[ManagedModel]


@dataclass(kw_only=True)
class McpClientConfig:
    """Configuration for MCP client integration"""

    auto_register_tools: bool | None = True
    max_concurrent_calls: int | None = None
    servers: list[McpServerConfig] | None = None
    tool_timeout_secs: int | None = None


@dataclass(kw_only=True)
class McpServerConfig:
    """Configuration for an individual MCP server"""

    bearer_token: str | None = None
    enabled: bool | None = None
    id: str | None = None
    name: str
    resources: list[str] | None = None
    source: McpServerSource
    tool_prefix: str | None = None


@dataclass(kw_only=True)
class McpServerSourceHttp:
    """HTTP-based MCP server using JSON-RPC over HTTP"""

    headers: dict[str, str] | None = None
    timeout_secs: int | None = None
    type: Literal["Http"] = "Http"
    url: str


@dataclass(kw_only=True)
class McpServerSourceProcess:
    """Local process-based MCP server using stdin/stdout communication"""

    args: list[str]
    command: str
    env: dict[str, str] | None = None
    type: Literal["Process"] = "Process"
    work_dir: str | None = None


@dataclass(kw_only=True)
class McpServerSourceWebSocket:
    """WebSocket-based MCP server for real-time bidirectional communication"""

    headers: dict[str, str] | None = None
    timeout_secs: int | None = None
    type: Literal["WebSocket"] = "WebSocket"
    url: str


@dataclass(kw_only=True)
class McpToolList:
    """The tools the engine's MCP servers provide to the default model; built-in tools aren't listed."""

    data: list[McpToolObject]
    object: str


@dataclass(kw_only=True)
class McpToolObject:
    description: str | None = None
    name: str


@dataclass(kw_only=True)
class MeasureConfig0:
    hessians: HessiansConfig


@dataclass(kw_only=True)
class MeasureConfig1:
    """The model streamed a layer at a time through the load's device and scored against KL-divergence bases."""

    score: KldScoreConfig


@dataclass(kw_only=True)
class MeasureConfig2:
    """The model streamed as for `score`, its logits recorded as a new base."""

    write_base: KldBaseJob


@dataclass(kw_only=True)
class MeasureConfig3:
    """A dense float GGUF quantized a group of linears at a time, each on the inputs the groups before it give it."""

    quantize: InOrderQuantizeConfig


@dataclass(kw_only=True)
class Message:
    """Represents a single message in a conversation"""

    audio: MessageAudio | None = None
    content: MessageContent | None = None
    name: str | None = None
    reasoning_content: str | None = None
    role: str
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None


@dataclass(kw_only=True)
class MessageAudio:
    """An earlier spoken reply, named by the `id` of its `message.audio`."""

    id: str


@dataclass(kw_only=True)
class ModelAlias:
    """Another id requests can name a served model by."""

    alias: str
    model_id: str


@dataclass(kw_only=True)
class ModelCacheStats:
    encoder_cache: EncoderCacheStats | None = None
    model_id: str
    prefix_cache_hits: int
    prefix_cache_sequences: int


@dataclass(kw_only=True)
class ModelMemory:
    """What one model's load took on its device: the device's used memory before and after it, with cached pool blocks returned first."""

    bytes: int
    device: int


@dataclass(kw_only=True)
class ModelModalities:
    input: list[Modality]
    output: list[Modality]


@dataclass(kw_only=True)
class ModelObject:
    """Model information metadata about an available mode"""

    adapter_generation: str | None = None
    category: ModelCategory | None = None
    created: int
    decision: DecisionCapabilities | None = None
    default: bool | None = None
    embedding: EmbeddingCapabilities | None = None
    generation_defaults: GenerationDefaults | None = None
    id: str
    max_model_len: int | None = None
    mcp_servers_connected: int | None = None
    mcp_tools_count: int | None = None
    memory_bytes: int | None = None
    memory_device: int | None = None
    modalities: ModelModalities | None = None
    music: MusicCapabilities | None = None
    object: str
    owned_by: str
    parent: str | None = None
    root: str | None = None
    speech: SpeechCapabilities | None = None
    status: str | None = None
    tools_available: bool | None = None
    transcription: TranscriptionCapabilities | None = None


@dataclass(kw_only=True)
class ModelObjects:
    """Collection of available models"""

    data: list[ModelObject]
    object: str


@dataclass(kw_only=True)
class ModelOperationRequest:
    """The body of an unload, reload or status request."""

    model_id: str


@dataclass(kw_only=True)
class ModelRemoved:
    model_id: str


@dataclass(kw_only=True)
class ModelSelectedRun:
    """Select a model for running via auto loader"""

    calibration_file: str | None = None
    dtype: ModelDType | None = ModelDType.AUTO
    exl3_out: Exl3WriteConfig | None = None
    from_uqff: str | None = None
    hf_cache_path: str | None = None
    imatrix: str | None = None
    matformer_config_path: str | None = None
    matformer_slice_name: str | None = None
    max_batch_size: int | None = 1
    max_edge: int | None = None
    max_image_length: int | None = None
    max_num_images: int | None = None
    max_seq_len: int | None = 4096
    measure: MeasureConfig | None = None
    model_id: str
    organization: IsqOrganization | None = None
    quant: str | None = None
    tokenizer_json: str | None = None
    topology: str | None = None
    write_uqff: UqffWriteSpec | None = None
    _external = 'Run'


@dataclass(kw_only=True)
class ModelSelectedPlain:
    """Select a plain model, without quantization or adapters"""

    arch: NormalLoaderType | None = None
    calibration_file: str | None = None
    dtype: ModelDType | None = ModelDType.AUTO
    exl3_out: Exl3WriteConfig | None = None
    from_uqff: str | None = None
    hf_cache_path: str | None = None
    imatrix: str | None = None
    matformer_config_path: str | None = None
    matformer_slice_name: str | None = None
    max_batch_size: int | None = 1
    max_seq_len: int | None = 4096
    measure: MeasureConfig | None = None
    model_id: str
    organization: IsqOrganization | None = None
    quant: str | None = None
    tokenizer_json: str | None = None
    topology: str | None = None
    write_uqff: UqffWriteSpec | None = None
    _external = 'Plain'


@dataclass(kw_only=True)
class ModelSelectedLora:
    """Select a LoRA architecture"""

    adapters: list[LoraAdapterSpec] | None = None
    arch: NormalLoaderType | None = None
    calibration_file: str | None = None
    dtype: ModelDType | None = ModelDType.AUTO
    from_uqff: str | None = None
    hf_cache_path: str | None = None
    imatrix: str | None = None
    matformer_config_path: str | None = None
    matformer_slice_name: str | None = None
    max_batch_size: int | None = 1
    max_edge: int | None = None
    max_image_length: int | None = None
    max_num_images: int | None = None
    max_seq_len: int | None = 4096
    mmproj_selection: MmprojSelection | None = None
    model_id: str
    organization: IsqOrganization | None = None
    quant: str | None = None
    runtime_config: LoraRuntimeConfig | None = None
    tokenizer_json: str | None = None
    topology: str | None = None
    write_uqff: UqffWriteSpec | None = None
    _external = 'Lora'


@dataclass(kw_only=True)
class ModelSelectedGGUF:
    """Select a GGUF model."""

    calibration_file: str | None = None
    dtype: ModelDType | None = ModelDType.AUTO
    hf_cache_path: str | None = None
    imatrix: str | None = None
    lora_adapters: list[LoraAdapterSpec] | None = None
    lora_runtime_config: LoraRuntimeConfig | None = None
    matformer_config_path: str | None = None
    matformer_slice_name: str | None = None
    max_batch_size: int | None = 1
    max_edge: int | None = None
    max_image_length: int | None = None
    max_num_images: int | None = None
    max_seq_len: int | None = 4096
    measure: MeasureConfig | None = None
    mmproj_filename: str | None = None
    mmproj_selection: MmprojSelection | None = None
    organization: IsqOrganization | None = None
    quant: str | None = None
    quantized_filename: str | None = None
    quantized_model_id: str
    tok_model_id: str | None = None
    tokenizer_json: str | None = None
    topology: str | None = None
    write_uqff: UqffWriteSpec | None = None
    _external = 'GGUF'


@dataclass(kw_only=True)
class ModelSelectedGGML:
    """Select a GGML model."""

    dtype: ModelDType | None = ModelDType.AUTO
    gqa: int
    max_batch_size: int | None = 1
    max_seq_len: int | None = 4096
    quantized_filename: str
    quantized_model_id: str
    tok_model_id: str
    tokenizer_json: str | None = None
    topology: str | None = None
    _external = 'GGML'


@dataclass(kw_only=True)
class ModelSelectedMultimodalPlain:
    """Select a multimodal plain model, without quantization or adapters"""

    arch: MultimodalLoaderType | None = None
    calibration_file: str | None = None
    dtype: ModelDType | None = ModelDType.AUTO
    from_uqff: str | None = None
    hf_cache_path: str | None = None
    imatrix: str | None = None
    matformer_config_path: str | None = None
    matformer_slice_name: str | None = None
    max_batch_size: int | None = 1
    max_edge: int | None = None
    max_image_length: int | None = 1024
    max_num_images: int | None = 1
    max_seq_len: int | None = 4096
    model_id: str
    organization: IsqOrganization | None = None
    quant: str | None = None
    tokenizer_json: str | None = None
    topology: str | None = None
    write_uqff: UqffWriteSpec | None = None
    _external = 'MultimodalPlain'


@dataclass(kw_only=True)
class ModelSelectedDiffusionPlain:
    """Select a diffusion model, without quantization or adapters"""

    arch: DiffusionLoaderType
    dtype: ModelDType | None = ModelDType.AUTO
    model_id: str
    _external = 'DiffusionPlain'


@dataclass(kw_only=True)
class ModelSelectedSpeech:
    arch: SpeechLoaderType | None = None
    dac_model_id: str | None = None
    dtype: ModelDType | None = ModelDType.AUTO
    generation: SpeechGenerationSpec | None = None
    model_id: str
    _external = 'Speech'


@dataclass(kw_only=True)
class ModelSelectedTranscription:
    """Select a speech recognition model"""

    arch: TranscriptionLoaderType | None = None
    dtype: ModelDType | None = ModelDType.AUTO
    model_id: str
    vad_model_id: str | None = None
    _external = 'Transcription'


@dataclass(kw_only=True)
class ModelSelectedDiarization:
    """Select a speaker diarization model (Nemotron-3 Diarization, or a Streaming Sortformer `.nemo`)"""

    dtype: ModelDType | None = ModelDType.AUTO
    model_id: str
    _external = 'Diarization'


@dataclass(kw_only=True)
class ModelSelectedVoiceActivity:
    """Select a voice activity detection model: a Silero VAD GGUF file, a directory or HF repo holding one"""

    model_id: str
    _external = 'VoiceActivity'


@dataclass(kw_only=True)
class ModelSelectedLanguageId:
    """Select a spoken language identifier: a SpeechBrain ECAPA-TDNN classifier (VoxLingua107), a directory or HF repo"""

    model_id: str
    _external = 'LanguageId'


@dataclass(kw_only=True)
class ModelSelectedEmbedding:
    """Select an embedding model, without quantization or adapters"""

    arch: EmbeddingLoaderType | None = None
    calibration_file: str | None = None
    dtype: ModelDType | None = ModelDType.AUTO
    from_uqff: str | None = None
    hf_cache_path: str | None = None
    imatrix: str | None = None
    model_id: str
    quant: str | None = None
    tokenizer_json: str | None = None
    topology: str | None = None
    write_uqff: UqffWriteSpec | None = None
    _external = 'Embedding'


@dataclass(kw_only=True)
class ModelServed:
    """Whether a request naming `model_id` would be routed: a served model, the `default` alias, or a LoRA adapter."""

    model_id: str
    served: bool


@dataclass(kw_only=True)
class ModelSpec:
    """One of several models an engine serves; unset settings fall back to `runtime`'s."""

    chat_template: str | None = None
    control_vectors: ControlVectors | None = None
    device_layers: list[str] | None = None
    encoder_cache_memory_bytes: int | None = None
    hf_config_overrides: dict[str, Any] | None = None
    hf_revision: str | None = None
    isq: str | None = None
    jinja_explicit: str | None = None
    lazy: bool | None = None
    max_model_len: int | None = None
    max_seqs: int | None = None
    model: ModelSelected
    model_id: str | None = None
    mtp: MtpSpec | None = None
    paged_cache_layers: PagedCacheLayers | None = None
    paged_cache_type: PagedCacheType | None = None
    paged_context_len: int | None = None
    paged_kv_on_host: bool | None = None
    pinned: bool | None = None
    recipe_vision: bool | None = None
    residual_activations: bool | None = None


@dataclass(kw_only=True)
class ModelSpeculativeStats:
    accepted_per_position: list[int]
    draft_tokens_accepted: int
    draft_tokens_proposed: int
    drafts: int
    drafts_per_width: list[int]
    model_id: str


@dataclass(kw_only=True)
class ModelStatusResponse:
    memory: ModelMemory | None = None
    model_id: str
    status: ModelStatus


@dataclass(kw_only=True)
class MtpSpec:
    """MTP speculative decoding, drafting with an assistant model or the head built into the checkpoint."""

    auto_depth: bool | None = None
    checkpoint: str | None = None
    draft_head_probes: int | None = None
    draft_isq: str | None = None
    draft_sampling: MtpDraftSampling | None = None
    draft_tree: bool | None = None
    greedy_tolerance: float | None = None
    model: str | None = None
    n_predict: int | None = None


@dataclass(kw_only=True)
class MusicCapabilities:
    """What a loaded music model takes in a music request. Every one takes `seed`, `guidance_scale` from 0 to 20 and `steps` from 1 to 1000."""

    empty_lyrics: bool
    guidance_scale: float
    max_duration: float
    name: str
    score_modes: list[MusicScoreMode]
    steps: int


@dataclass(kw_only=True)
class MusicGenerationRequest:
    """Music generation request. A field the loaded model has no use for is an error."""

    details: bool | None = None
    guidance_scale: float | None = None
    lyrics: str | None = None
    max_duration: float | None = None
    model: str | None = None
    prompt: str
    response_format: AudioResponseFormat | None = None
    score: str | None = None
    score_mode: MusicScoreMode | None = None
    seed: int | None = None
    steps: int | None = None


@dataclass(kw_only=True)
class MusicWithDetails:
    """The answer to a music request with `details`."""

    audio: str
    content_type: str
    duration: float
    finish_reason: MusicFinishReason
    score: str | None = None


@dataclass(kw_only=True)
class NamedFunctionToolChoice:
    name: str
    type: ToolType = "function"


@dataclass(kw_only=True)
class OpenAiCodeInterpreterAutoContainer:
    file_ids: list[str] | None = None
    memory_limit: str | None = None
    type: OpenAiCodeInterpreterContainerType = "auto"


@dataclass(kw_only=True)
class OpenAiCodeInterpreterTool:
    container: OpenAiCodeInterpreterContainer
    type: OpenAiCodeInterpreterToolType = "code_interpreter"


@dataclass(kw_only=True)
class OpenAiNamespaceTool:
    """A grouping of client-executed tools; the model sees each inner tool as `<namespace>.<name>`."""

    description: str | None = None
    name: str
    tools: list[OpenAiNamespaceEntry] | None = None
    type: OpenAiNamespaceToolType = "namespace"


@dataclass(kw_only=True)
class OpenAiResponsesFunctionTool:
    type: OpenAiFunctionToolType = "function"
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


@dataclass(kw_only=True)
class OpenAiShellEnvironmentContainerAuto:
    skills: list[OpenAiShellSkill] | None = None
    type: Literal["container_auto"] = "container_auto"


@dataclass(kw_only=True)
class OpenAiShellEnvironmentLocal:
    path: str
    type: Literal["local"] = "local"


@dataclass(kw_only=True)
class OpenAiShellEnvironmentContainerReference:
    container_id: str
    type: Literal["container_reference"] = "container_reference"


@dataclass(kw_only=True)
class OpenAiShellSkillSkillReference:
    skill_id: str
    type: Literal["skill_reference"] = "skill_reference"
    version: Any = None


@dataclass(kw_only=True)
class OpenAiShellSkillLocal:
    path: str
    type: Literal["local"] = "local"


@dataclass(kw_only=True)
class OpenAiShellSkillReference:
    """A stored skill the shell tool copies into the session's working directory, under `skills/<name>/`."""

    skill_id: str
    version: Any = None


@dataclass(kw_only=True)
class OpenAiShellTool:
    environment: OpenAiShellEnvironment
    type: OpenAiShellToolType = "shell"


@dataclass(kw_only=True)
class OpenAiWebSearchTool:
    external_web_access: bool | None = None
    filters: WebSearchFilters | None = None
    image_settings: WebSearchImageSettings | None = None
    return_token_budget: WebSearchReturnTokenBudget | None = None
    search_content_types: list[WebSearchContentType] | None = None
    search_context_size: SearchContextSize | None = None
    type: OpenAiWebSearchToolType
    user_location: OpenAiWebSearchUserLocation | None = None


@dataclass(kw_only=True)
class OpenAiWebSearchUserLocationApproximate:
    city: str | None = None
    country: str | None = None
    region: str | None = None
    timezone: str | None = None
    type: Literal["approximate"] = "approximate"


@dataclass(kw_only=True)
class OpenResponsesCreateRequest:
    """OpenResponses API create request"""

    adapter: AdapterSelection | None = None
    background: bool | None = None
    dry_allowed_length: int | None = None
    dry_base: float | None = None
    dry_multiplier: float | None = None
    dry_sequence_breakers: list[str] | None = None
    files: list[Any] | None = None
    frequency_penalty: float | None = None
    grammar: Grammar | None = None
    host_tools: list[str] | None = None
    ignore_eos: bool | None = None
    include: list[IncludeOption] | None = None
    input: OpenResponsesInput
    instructions: str | None = None
    logit_bias: dict[str, float] | None = None
    logits_processors: list[str] | None = None
    logprobs: bool | None = None
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    max_tool_rounds: int | None = None
    metadata: Any = None
    min_p: float | None = None
    model: str | None = None
    n: int | None = None
    parallel_tool_calls: bool | None = None
    presence_penalty: float | None = None
    previous_response_id: str | None = None
    reasoning: ReasoningConfig | None = None
    repetition_penalty: float | None = None
    response_format: ResponseFormat | None = None
    seed: int | None = None
    stop: StopTokens | None = None
    store: bool | None = None
    stream: bool | None = None
    stream_options: StreamOptions | None = None
    temperature: float | None = None
    text: TextConfig | None = None
    tool_choice: ToolChoice | None = None
    tools: list[OpenAiTool] | None = None
    top_k: int | None = None
    top_logprobs: int | None = None
    top_p: float | None = None
    truncation: TruncationStrategy | None = None


@dataclass(kw_only=True)
class OpenResponsesInputMessageInputTextFileCitation:
    """File citation annotation"""

    end_index: int
    file_citation: FileCitation
    start_index: int
    text: str
    type: Literal["file_citation"] = "file_citation"


@dataclass(kw_only=True)
class OpenResponsesInputMessageInputTextUrlCitation:
    """URL citation annotation"""

    end_index: int
    start_index: int
    text: str
    type: Literal["url_citation"] = "url_citation"
    url_citation: UrlCitation


@dataclass(kw_only=True)
class OpenResponsesInputMessageInputTextFilePath:
    """File path annotation"""

    end_index: int
    file_path: FilePathInfo
    start_index: int
    text: str
    type: Literal["file_path"] = "file_path"


@dataclass(kw_only=True)
class OpenResponsesInputMessageInputTextContainerFileCitation:
    """Container file citation annotation"""

    container_id: str
    end_index: int
    file_id: str
    filename: str
    index: int | None = None
    start_index: int
    type: Literal["container_file_citation"] = "container_file_citation"


@dataclass(kw_only=True)
class OpenResponsesInputMessageInputText:
    annotations: list[Union[OpenResponsesInputMessageInputTextFileCitation, OpenResponsesInputMessageInputTextUrlCitation, OpenResponsesInputMessageInputTextFilePath, OpenResponsesInputMessageInputTextContainerFileCitation]] | None = None
    text: str
    type: Literal["input_text"] = "input_text"


@dataclass(kw_only=True)
class OpenResponsesInputMessageInputImage:
    image_url: str | None = None
    type: Literal["input_image"] = "input_image"


@dataclass(kw_only=True)
class OpenResponsesInputMessageInputAudio:
    data: str
    format: str
    type: Literal["input_audio"] = "input_audio"


@dataclass(kw_only=True)
class OpenResponsesInputMessageInputFile:
    file_data: str | None = None
    file_id: str | None = None
    file_url: str | None = None
    filename: str | None = None
    type: Literal["input_file"] = "input_file"


@dataclass(kw_only=True)
class OpenResponsesInputMessage:
    content: Union[str, list[Union[OpenResponsesInputMessageInputText, OpenResponsesInputMessageInputImage, OpenResponsesInputMessageInputAudio, OpenResponsesInputMessageInputFile]]]
    role: str
    type: Literal["message"] = "message"


@dataclass(kw_only=True)
class OpenResponsesInputItemReference:
    id: str
    type: Literal["item_reference"] = "item_reference"


@dataclass(kw_only=True)
class OpenResponsesInputFunctionCall:
    arguments: str
    call_id: str
    name: str
    namespace: str | None = None
    type: Literal["function_call"] = "function_call"


@dataclass(kw_only=True)
class OpenResponsesInputFunctionCallOutput:
    call_id: str
    output: str
    type: Literal["function_call_output"] = "function_call_output"


@dataclass(kw_only=True)
class OpenResponsesInputReasoningReasoningText:
    text: str
    type: Literal["reasoning_text"] = "reasoning_text"


@dataclass(kw_only=True)
class OpenResponsesInputReasoningSummaryText:
    text: str
    type: Literal["summary_text"] = "summary_text"


@dataclass(kw_only=True)
class OpenResponsesInputReasoning:
    content: list[OpenResponsesInputReasoningReasoningText] | None = None
    id: str | None = None
    summary: list[OpenResponsesInputReasoningSummaryText] | None = None
    type: Literal["reasoning"] = "reasoning"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseCreated:
    """Response created event"""

    response: ResponseResource
    sequence_number: int
    type: Literal["response.created"] = "response.created"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseInProgress:
    """Response in progress event"""

    response: ResponseResource
    sequence_number: int
    type: Literal["response.in_progress"] = "response.in_progress"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseOutputItemAdded:
    """Output item added event"""

    item: OutputItem
    output_index: int
    sequence_number: int
    type: Literal["response.output_item.added"] = "response.output_item.added"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseContentPartAdded:
    """Content part added event"""

    content_index: int
    output_index: int
    part: OutputContent
    sequence_number: int
    type: Literal["response.content_part.added"] = "response.content_part.added"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseOutputTextDelta:
    """Text delta event"""

    content_index: int
    delta: str
    output_index: int
    sequence_number: int
    type: Literal["response.output_text.delta"] = "response.output_text.delta"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseContentPartDone:
    """Content part done event"""

    content_index: int
    output_index: int
    part: OutputContent
    sequence_number: int
    type: Literal["response.content_part.done"] = "response.content_part.done"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseOutputItemDone:
    """Output item done event"""

    item: OutputItem
    output_index: int
    sequence_number: int
    type: Literal["response.output_item.done"] = "response.output_item.done"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseFunctionCallArgumentsDelta:
    """Function call arguments delta"""

    call_id: str
    delta: str
    output_index: int
    sequence_number: int
    type: Literal["response.function_call_arguments.delta"] = "response.function_call_arguments.delta"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseFunctionCallArgumentsDone:
    """Function call arguments done"""

    arguments: str
    call_id: str
    output_index: int
    sequence_number: int
    type: Literal["response.function_call_arguments.done"] = "response.function_call_arguments.done"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseReasoningTextDelta:
    """Reasoning text delta"""

    content_index: int
    delta: str
    item_id: str
    output_index: int
    sequence_number: int
    type: Literal["response.reasoning_text.delta"] = "response.reasoning_text.delta"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseReasoningTextDone:
    """Reasoning text done"""

    content_index: int
    item_id: str
    output_index: int
    sequence_number: int
    text: str
    type: Literal["response.reasoning_text.done"] = "response.reasoning_text.done"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseCompleted:
    """Response completed event"""

    response: ResponseResource
    sequence_number: int
    type: Literal["response.completed"] = "response.completed"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseFailed:
    """Response failed event"""

    response: ResponseResource
    sequence_number: int
    type: Literal["response.failed"] = "response.failed"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseIncomplete:
    """Response incomplete event"""

    response: ResponseResource
    sequence_number: int
    type: Literal["response.incomplete"] = "response.incomplete"


@dataclass(kw_only=True)
class OpenResponsesStreamEventResponseCancelled:
    """The response stopped because its caller cancelled it; carries what was generated, with usage"""

    response: ResponseResource
    sequence_number: int
    type: Literal["response.cancelled"] = "response.cancelled"


@dataclass(kw_only=True)
class OpenResponsesStreamEventError:
    """Error event"""

    code: str
    message: str
    param: str | None = None
    sequence_number: int
    type: Literal["error"] = "error"


@dataclass(kw_only=True)
class OutputContentOutputText:
    text: str
    type: Literal["output_text"] = "output_text"


@dataclass(kw_only=True)
class OutputContentRefusal:
    refusal: str
    type: Literal["refusal"] = "refusal"


@dataclass(kw_only=True)
class OutputItemMessageOutputText:
    text: str
    type: Literal["output_text"] = "output_text"


@dataclass(kw_only=True)
class OutputItemMessageRefusal:
    refusal: str
    type: Literal["refusal"] = "refusal"


@dataclass(kw_only=True)
class OutputItemMessage:
    content: list[Union[OutputItemMessageOutputText, OutputItemMessageRefusal]]
    id: str
    role: str
    status: str
    type: Literal["message"] = "message"


@dataclass(kw_only=True)
class OutputItemFunctionCall:
    arguments: str
    call_id: str
    id: str
    name: str
    namespace: str | None = None
    status: str
    type: Literal["function_call"] = "function_call"


@dataclass(kw_only=True)
class OutputItemShellCall:
    action: dict[str, Any]
    call_id: str
    id: str
    status: str
    type: Literal["shell_call"] = "shell_call"


@dataclass(kw_only=True)
class OutputItemShellCallOutput:
    call_id: str
    id: str
    output: list[dict[str, Any]]
    status: str
    type: Literal["shell_call_output"] = "shell_call_output"


@dataclass(kw_only=True)
class OutputItemReasoningReasoningText:
    text: str
    type: Literal["reasoning_text"] = "reasoning_text"


@dataclass(kw_only=True)
class OutputItemReasoningSummaryText:
    text: str
    type: Literal["summary_text"] = "summary_text"


@dataclass(kw_only=True)
class OutputItemReasoning:
    content: list[OutputItemReasoningReasoningText]
    id: str
    status: str
    summary: list[OutputItemReasoningSummaryText]
    type: Literal["reasoning"] = "reasoning"


@dataclass(kw_only=True)
class OutputTokensDetails:
    """Detailed output token breakdown"""

    audio_tokens: int | None = None
    reasoning_tokens: int | None = None
    text_tokens: int | None = None


@dataclass(kw_only=True)
class PagedCacheSpec:
    """How much the paged-attention KV cache holds; at most one of `context_len`, `memory_mb` and `memory_fraction`."""

    block_size: int | None = None
    cache_layers: PagedCacheLayers | None = None
    cache_type: PagedCacheType | None = None
    context_len: int | None = None
    kv_on_host: bool | None = None
    memory_fraction: float | None = None
    memory_mb: int | None = None


@dataclass(kw_only=True)
class PromptLogits:
    token_logprobs: list[float | None]
    tokens: list[int]
    vocab_size: int


@dataclass(kw_only=True)
class PromptLogitsRequest:
    audio: list[str] | None = None
    model: str | None = None
    output: LogitsOutput | None = None
    prompt: PromptInput


@dataclass(kw_only=True)
class PromptTokensDetailsResponse:
    cached_tokens: int


@dataclass(kw_only=True)
class ReIsqRequest:
    ggml_type: str
    model: str | None = None


@dataclass(kw_only=True)
class ReIsqResponse:
    """Answered once the model is requantized; a model not loaded with ISQ is a `requantize_failed` error."""

    ggml_type: str


@dataclass(kw_only=True)
class ReasoningConfig:
    """Reasoning configuration for models that support extended thinking"""

    effort: ReasoningEffort | None = None
    summary: ReasoningSummary | None = None


@dataclass(kw_only=True)
class ReconstructJob:
    """WorldMirror 2.0 on the job's inputs: images, or one video."""

    fps: float | None = None
    max_frames: int | None = None
    placement: Placement | None = None
    target_size: int | None = None


@dataclass(kw_only=True)
class RefineMeshJob:
    """A mesh refined under an image with Hi3D v1.0; the job takes the image and, optionally, the coarse mesh (glb, obj or ply). Without one, TRELLIS.2 makes it from the image first."""

    placement: Placement | None = None
    remove_background: bool | None = None
    resolution: int | None = None
    seed: int | None = None
    steps: int | None = None
    texture: bool | None = None
    up_axis: str | None = None


@dataclass(kw_only=True)
class RerankDocument:
    text: str


@dataclass(kw_only=True)
class RerankRequest:
    """Rerank request: score each document against the query with a cross-encoder or a ColBERT model (Cohere / Jina shape)."""

    documents: list[str]
    model: str | None = None
    query: str
    raw_scores: bool | None = None
    return_documents: bool | None = None
    top_n: int | None = None
    truncate_sequence: bool | None = None


@dataclass(kw_only=True)
class RerankResponse:
    """Results ordered from the most to the least relevant."""

    model: str
    object: str
    results: list[RerankResult]
    usage: EmbeddingUsage


@dataclass(kw_only=True)
class RerankResult:
    document: RerankDocument | None = None
    index: int
    relevance_score: float


@dataclass(kw_only=True)
class ResponseDeleted:
    """What deleting a response returns."""

    deleted: bool
    id: str
    object: str


@dataclass(kw_only=True)
class ResponseError:
    """Error information for a response"""

    code: str
    message: str


@dataclass(kw_only=True)
class ResponseFormatText:
    """Free-form text response"""

    type: Literal["text"] = "text"


@dataclass(kw_only=True)
class ResponseFormatJsonObject:
    """Structured response as any JSON object"""

    type: Literal["json_object"] = "json_object"


@dataclass(kw_only=True)
class ResponseFormatJsonSchema:
    """Structured response following a JSON schema"""

    json_schema: JsonSchemaResponseFormat
    type: Literal["json_schema"] = "json_schema"


@dataclass(kw_only=True)
class ResponseResource:
    """The main response resource returned by the OpenResponses API"""

    adapter_generation: str | None = None
    background: bool | None = None
    completed_at: int | None = None
    created_at: int
    error: ResponseError | None = None
    frequency_penalty: float | None = None
    id: str
    incomplete_details: IncompleteDetails | None = None
    instructions: str | None = None
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    metadata: Any = None
    model: str
    object: str
    output: list[OutputItem]
    output_text: str | None = None
    parallel_tool_calls: bool | None = None
    presence_penalty: float | None = None
    previous_response_id: str | None = None
    reasoning: str | None = None
    status: ResponseStatus
    store: bool | None = None
    temperature: float | None = None
    text: TextConfig | None = None
    tool_choice: ToolChoice | None = None
    tools: list[OpenAiTool] | None = None
    top_logprobs: int | None = None
    top_p: float | None = None
    truncation: TruncationStrategy | None = None
    usage: ResponseUsage | None = None


@dataclass(kw_only=True)
class ResponseUsage:
    """Usage information for a response"""

    input_tokens: int
    input_tokens_details: InputTokensDetails | None = None
    output_tokens: int
    output_tokens_details: OutputTokensDetails | None = None
    total_tokens: int


@dataclass(kw_only=True)
class ResponsesAnnotation:
    """Response annotation"""

    end_index: int
    start_index: int
    text: str
    type: str


@dataclass(kw_only=True)
class ResponsesChunk:
    """Response streaming chunk"""

    chunk_type: str
    created_at: float
    delta: ResponsesDelta | None = None
    id: str
    metadata: Any = None
    model: str
    object: str
    usage: ResponsesUsage | None = None


@dataclass(kw_only=True)
class ResponsesContent:
    """Response content item"""

    annotations: list[ResponsesAnnotation] | None = None
    text: str | None = None
    type: str


@dataclass(kw_only=True)
class ResponsesCreateRequest:
    """Response creation request"""

    adapter: AdapterSelection | None = None
    dry_allowed_length: int | None = None
    dry_base: float | None = None
    dry_multiplier: float | None = None
    dry_sequence_breakers: list[str] | None = None
    enable_thinking: bool | None = None
    frequency_penalty: float | None = None
    grammar: Grammar | None = None
    ignore_eos: bool | None = None
    input: ResponsesMessages
    instructions: str | None = None
    logit_bias: dict[str, float] | None = None
    logprobs: bool | None = None
    max_tokens: int | None = None
    max_tool_calls: int | None = None
    metadata: Any = None
    min_p: float | None = None
    modalities: list[str] | None = None
    model: str | None = None
    n: int | None = None
    output_token_details: bool | None = None
    parallel_tool_calls: bool | None = None
    presence_penalty: float | None = None
    previous_response_id: str | None = None
    reasoning_effort: str | None = None
    reasoning_enabled: bool | None = None
    reasoning_max_tokens: int | None = None
    reasoning_top_logprobs: int | None = None
    repetition_penalty: float | None = None
    response_format: ResponseFormat | None = None
    seed: int | None = None
    stop: StopTokens | None = None
    store: bool | None = None
    stream: bool | None = None
    temperature: float | None = None
    tool_choice: ToolChoice | None = None
    tools: list[OpenAiTool] | None = None
    top_k: int | None = None
    top_logprobs: int | None = None
    top_p: float | None = None
    truncate_sequence: bool | None = None
    truncation: dict[str, Any] | None = None


@dataclass(kw_only=True)
class ResponsesDelta:
    """Response delta for streaming"""

    output: list[ResponsesDeltaOutput] | None = None
    status: str | None = None


@dataclass(kw_only=True)
class ResponsesDeltaContent:
    """Response delta content item"""

    text: str | None = None
    type: str


@dataclass(kw_only=True)
class ResponsesDeltaOutput:
    """Response delta output item"""

    content: list[ResponsesDeltaContent] | None = None
    id: str
    type: str


@dataclass(kw_only=True)
class ResponsesError:
    """Response error"""

    message: str
    type: str


@dataclass(kw_only=True)
class ResponsesIncompleteDetails:
    """Incomplete details for incomplete responses"""

    reason: str


@dataclass(kw_only=True)
class ResponsesInputTokensDetails:
    """Input tokens details"""

    audio_tokens: int | None = None
    cached_tokens: int | None = None
    image_tokens: int | None = None
    text_tokens: int | None = None


@dataclass(kw_only=True)
class ResponsesObject:
    """Response object"""

    created_at: float
    error: ResponsesError | None = None
    id: str
    incomplete_details: ResponsesIncompleteDetails | None = None
    instructions: str | None = None
    metadata: Any = None
    model: str
    object: str
    output: list[ResponsesOutput]
    output_text: str | None = None
    status: str
    usage: ResponsesUsage | None = None


@dataclass(kw_only=True)
class ResponsesOutput:
    """Response output item"""

    content: list[ResponsesContent]
    id: str
    role: str
    status: str | None = None
    type: str


@dataclass(kw_only=True)
class ResponsesOutputTokensDetails:
    """Output tokens details"""

    audio_tokens: int | None = None
    reasoning_tokens: int | None = None
    text_tokens: int | None = None


@dataclass(kw_only=True)
class ResponsesUsage:
    """Response usage information"""

    input_tokens: int
    input_tokens_details: ResponsesInputTokensDetails | None = None
    output_tokens: int
    output_tokens_details: ResponsesOutputTokensDetails | None = None
    total_tokens: int


@dataclass(kw_only=True)
class RuntimeSpec:
    chat_template: str | None = None
    control_vectors: ControlVectors | None = None
    decode_latency_target_ms: int | None = None
    device: str | None = None
    device_layers: list[str] | None = None
    disable_eos_stop: bool | None = None
    embeddings_on_host: bool | None = None
    encoder_cache_memory_bytes: int | None = None
    hf_config_overrides: dict[str, Any] | None = None
    hf_revision: str | None = None
    isq: str | None = None
    jinja_explicit: str | None = None
    load_recipes: bool | None = None
    log: str | None = None
    max_decode_steps_before_prefill: int | None = None
    max_model_len: int | None = None
    max_num_batched_tokens: int | None = None
    max_prefill_chunk_tokens: int | None = None
    max_seqs: int | None = None
    moe_expert_cache: int | None = None
    mtp: MtpSpec | None = None
    no_kv_cache: bool | None = None
    paged_attn: bool | None = None
    paged_cache: PagedCacheSpec | None = None
    prefix_cache_checkpoint_tokens: int | None = None
    prefix_cache_dir: str | None = None
    prefix_cache_disk_gib: int | None = None
    prefix_cache_disk_ttl_mins: int | None = None
    prefix_cache_n: int | None = None
    prefix_cache_ram_gib: int | None = None
    recipe_dir: str | None = None
    recipe_vision: bool | None = None
    residual_activations: bool | None = None
    seed: int | None = None
    throughput_logging: bool | None = None
    token_source: str | None = None


@dataclass(kw_only=True)
class SandboxLimits:
    """Limits that replace a sandbox profile's; unset ones keep the profile's."""

    max_cpu_secs: int | None = None
    max_memory_mb: int | None = None
    max_procs: int | None = None
    network: NetworkMode | None = None


@dataclass(kw_only=True)
class SandboxPolicy:
    """Policy applied to a sandboxed process."""

    extra_env: list[str] | None = None
    extra_fs_read: list[str] | None = None
    extra_fs_write: list[str] | None = None
    max_cpu_secs: int | None = 600
    max_file_sz_mb: int | None = 256
    max_memory_mb: int | None = 2048
    max_open_fds: int | None = 1024
    max_procs: int | None = 64
    network: NetworkMode | None = NetworkMode.LOOPBACK
    strict: bool | None = False


@dataclass(kw_only=True)
class SavedModel:
    """A load the manager keeps under its model id: the request its last successful load used, and whether the server loads it again when it starts."""

    load_at_start: bool | None = None
    request: ManagedLoadRequest


@dataclass(kw_only=True)
class SavedModels:
    """The loads the manager keeps, by model id."""

    saved: dict[str, SavedModel]


@dataclass(kw_only=True)
class SearchSpec:
    embedding_model: SearchEmbeddingModel | None = None


@dataclass(kw_only=True)
class SerializedSession:
    """Wire format. Images and video frames are base64 PNGs, a video's sound a base64 WAV of 32-bit floats."""

    files: list[Any] | None = None
    images: list[str] | None = None
    messages: list[Any]
    videos: list[SerializedVideo] | None = None


@dataclass(kw_only=True)
class SerializedVideo:
    audio: str | None = None
    fps: float
    frames: list[str]
    sampled_indices: list[int]
    total_num_frames: int


@dataclass(kw_only=True)
class SessionDeleted:
    deleted: bool
    id: str


@dataclass(kw_only=True)
class SessionForkRequest:
    """Branches a session into a new one, named by the engine, with the source's first `num_turns` turns (0 copies all)."""

    num_turns: int


@dataclass(kw_only=True)
class SessionList:
    data: list[str]


@dataclass(kw_only=True)
class SessionStored:
    id: str


@dataclass(kw_only=True)
class SetControlVectorsRequest:
    """Steers a model (the default one unless `model` names another) by `vectors` from its next step; empty `files` stops. Changing the files or their scales on a steered model rewrites its vectors in place, keeping its CUDA graphs."""

    model: str | None = None
    vectors: ControlVectors


@dataclass(kw_only=True)
class ShellConfig:
    """Shell execution config."""

    permission: AgentPermission | None = None
    sandbox_policy: SandboxPolicy | None = None
    shell_path: str | None = None
    timeout_secs: int | None = None
    working_directory: str | None = None


@dataclass(kw_only=True)
class SignInRequest:
    """`{\"key\"}` to sign a browser in."""

    key: str


@dataclass(kw_only=True)
class SkillListObject:
    data: list[SkillObject]
    object: str


@dataclass(kw_only=True)
class SkillListQuery:
    limit: int | None = None
    page: str | None = None
    source: str | None = None


@dataclass(kw_only=True)
class SkillObject:
    created_at: int
    description: str
    id: str
    latest_version: int
    name: str
    object: str


@dataclass(kw_only=True)
class SkillVersionObject:
    created_at: int
    description: str
    id: str
    name: str
    object: str
    skill_id: str
    version: int


@dataclass(kw_only=True)
class SkillsSpec:
    """Where uploaded skills are kept; requests reference them from the shell tool."""

    root: str | None = None


@dataclass(kw_only=True)
class SourceMeta:
    """Which agentic tool produced the file, and when in the session."""

    round: int
    tool: str
    tool_call_id: str | None = None
    turn: int


@dataclass(kw_only=True)
class SpeculativeStats:
    """Speculative decoding counters for each loaded model, counted since it loaded; all zero without a proposer."""

    data: list[ModelSpeculativeStats]
    object: str


@dataclass(kw_only=True)
class SpeculativeUsageResponse:
    """Speculative decoding's drafts over one request."""

    accepted_tokens: int
    proposed_tokens: int
    steps: int


@dataclass(kw_only=True)
class SpeechCapabilities:
    """What a loaded speech model takes beyond a speech request's `input`, each field named for the request's."""

    blends_voices: bool
    default_voice: str | None = None
    instruction_tags: list[str]
    instructions: SpeechOptionUse
    invents_voice: bool
    languages: list[str]
    reference_audio: SpeechOptionUse
    reference_text: SpeechOptionUse
    seed: bool
    speed: bool
    voice: SpeechOptionUse
    voices: list[str]


@dataclass(kw_only=True)
class SpeechGenerationRequest:
    """Speech generation request"""

    input: str
    instructions: str | None = None
    language: str | None = None
    model: str | None = None
    phonemes: str | None = None
    reference_audio: str | None = None
    reference_text: str | None = None
    response_format: AudioResponseFormat | None = None
    seed: int | None = None
    speed: float | None = None
    timestamps: bool | None = None
    voice: str | None = None


@dataclass(kw_only=True)
class SpeechGenerationSpec:
    """Speech sampling for every generation of the loaded model; an unset field keeps the architecture's default."""

    cfg_scale: float | None = None
    exaggeration: float | None = None
    max_tokens: int | None = None
    speed: float | None = None
    steps: int | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None


@dataclass(kw_only=True)
class SpeechSegment:
    """A span of speech, in seconds from the start of the audio."""

    end: float
    start: float


@dataclass(kw_only=True)
class SpeechWithTimestamps:
    """The answer to a speech request with `timestamps`."""

    audio: str
    content_type: str
    duration: float
    words: list[SpeechWord]


@dataclass(kw_only=True)
class SpeechWord:
    """A word of a speech request's `input` and when it is spoken, in seconds from the start of the audio."""

    end: float
    ipa: str
    start: float
    word: str


@dataclass(kw_only=True)
class StreamOptions:
    """Stream options configuration"""

    include_usage: bool | None = None


@dataclass(kw_only=True)
class TextConfig:
    """Text output configuration"""

    format: TextFormat | None = None


@dataclass(kw_only=True)
class TextFormatText:
    """Plain text output"""

    type: Literal["text"] = "text"


@dataclass(kw_only=True)
class TextFormatJsonSchema:
    """JSON output with optional schema"""

    name: str
    schema: Any = None
    strict: bool | None = None
    type: Literal["json_schema"] = "json_schema"


@dataclass(kw_only=True)
class TextFormatJsonObject:
    """JSON object output"""

    type: Literal["json_object"] = "json_object"


@dataclass(kw_only=True)
class TextureMeshJob:
    """A mesh painted from an image with TRELLIS.2's texturing pipeline; the job takes the mesh (glb, obj or ply) and the image."""

    placement: Placement | None = None
    remove_background: bool | None = None
    resolution: int | None = None
    seed: int | None = None
    texture_sampler: Trellis2Sampler | None = None
    texture_size: int | None = None
    unwrap: bool | None = None
    up_axis: str | None = None


@dataclass(kw_only=True)
class TokenizeRequest:
    add_special_tokens: bool | None = True
    model: str | None = None
    text: str


@dataclass(kw_only=True)
class TokenizeResponse:
    tokens: list[int]


@dataclass(kw_only=True)
class Tool:
    """Tool definition"""

    type: ToolType = "function"
    function: Function


@dataclass(kw_only=True)
class ToolCall:
    """Represents a tool call made by the assistant"""

    function: FunctionCalled
    id: str | None = None
    namespace: str | None = None
    type: ToolType = "function"


@dataclass(kw_only=True)
class TranscriptionCapabilities:
    """What a loaded speech recognition model does with audio."""

    streams: bool


@dataclass(kw_only=True)
class TranscriptionDelta:
    """The text one push to a streamed transcription adds."""

    delta: str


@dataclass(kw_only=True)
class TranscriptionRequest:
    """Speech recognition request; the audio itself travels beside it (a multipart `file` over HTTP)."""

    alignment_model: str | None = None
    beam_size: int | None = None
    condition_on_previous_text: bool | None = None
    diarization_model: str | None = None
    language: str | None = None
    language_model: str | None = None
    model: str | None = None
    overlap_pass: bool | None = None
    patience: float | None = None
    prompt: str | None = None
    response_format: TranscriptionResponseFormat | None = None
    task: TranscriptionTask | None = None
    temperature: float | None = None
    timestamp_granularities: list[TimestampGranularity] | None = None
    transcript_mode: str | None = None


@dataclass(kw_only=True)
class TranscriptionResponse:
    text: str


@dataclass(kw_only=True)
class TranscriptionSegment:
    """A timed span of a transcript, about a sentence."""

    end: float
    id: int
    speaker: int | None = None
    start: float
    text: str


@dataclass(kw_only=True)
class TranscriptionSessionRequest:
    """Opens a streamed transcription on a streaming model (Nemotron streaming ASR, VibeVoice-ASR Streaming): mono audio is pushed as it arrives and each push returns the text it adds; an inference.rs extension."""

    language: str | None = None
    model: str | None = None
    prompt: str | None = None
    response_format: TranscriptionResponseFormat | None = None
    sample_rate: int | None = None
    timestamp_granularities: list[TimestampGranularity] | None = None


@dataclass(kw_only=True)
class TranscriptionWord:
    """A timed word of a transcript, in seconds from the start of the audio."""

    end: float
    speaker: int | None = None
    start: float
    word: str


@dataclass(kw_only=True)
class Trellis2Sampler:
    """Changes to one TRELLIS.2 flow's sampler; unset fields keep the checkpoint's `pipeline.json` values."""

    guidance_rescale: float | None = None
    guidance_strength: float | None = None
    rescale_t: float | None = None
    steps: int | None = None


@dataclass(kw_only=True)
class TuneModelRequest:
    cpu: bool | None = None
    dtype: str | None = None
    hf_revision: str | None = None
    max_batch_size: int | None = None
    max_image_length: int | None = None
    max_num_images: int | None = None
    max_seq_len: int | None = None
    model_id: str
    profile: TuneProfileRequest | None = None
    requested_isq: str | None = None
    token_source: str | None = None


@dataclass(kw_only=True)
class UnloadLoraAdapterRequest:
    expected_generation: str | None = None
    lora_int_id: int | None = None
    lora_name: str
    model: str | None = None


@dataclass(kw_only=True)
class UqffWriteSpecConfig:
    base_model: str | None = None
    output: str
    repo_id: str | None = None
    types: list[str] | None = None


@dataclass(kw_only=True)
class UrlCitation:
    """URL citation details"""

    title: str | None = None
    url: str


@dataclass(kw_only=True)
class VerboseTranscriptionResponse:
    duration: float
    language: str | None = None
    segments: list[TranscriptionSegment]
    task: str
    text: str
    words: list[TranscriptionWord] | None = None


@dataclass(kw_only=True)
class VideoJob:
    """Audio-video generation with Lightricks LTX-2.5 (distilled 2-stage T2V, or I2V with one image input)."""

    fps: float | None = None
    generate_audio: bool | None = None
    height: int | None = None
    int8: bool | None = None
    isq: str | None = None
    num_frames: int | None = None
    placement: Placement | None = None
    prompt: str | None = None
    seed: int | None = None
    two_stage: bool | None = None
    width: int | None = None


@dataclass(kw_only=True)
class VoiceActivityRequest:
    """Voice activity request; the audio travels beside it (a multipart `file` over HTTP). An unset field keeps the reference `get_speech_timestamps` default."""

    max_speech_duration_s: float | None = None
    min_silence_duration_ms: float | None = None
    min_speech_duration_ms: float | None = None
    model: str | None = None
    neg_threshold: float | None = None
    return_probabilities: bool | None = None
    speech_pad_ms: float | None = None
    threshold: float | None = None


@dataclass(kw_only=True)
class VoiceActivityResponse:
    chunk_seconds: float
    duration: float
    probabilities: list[float] | None = None
    segments: list[SpeechSegment]


@dataclass(kw_only=True)
class VoxelsJob:
    """JoVox's 64^3 voxel structure of the object in the job's one image."""

    cfg_strength: float | None = None
    fill: float | None = None
    mesh: bool | None = None
    placement: Placement | None = None
    remove_background: bool | None = None
    seed: int | None = None
    steps: int | None = None
    temperature: float | None = None


@dataclass(kw_only=True)
class WebSearchFilters:
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None


@dataclass(kw_only=True)
class WebSearchImageSettings:
    caption: bool | None = None
    max_results: int | None = None


@dataclass(kw_only=True)
class WebSearchOptions:
    external_web_access: bool | None = None
    extract_description: str | None = None
    filters: WebSearchFilters | None = None
    image_settings: WebSearchImageSettings | None = None
    return_token_budget: WebSearchReturnTokenBudget | None = None
    search_content_types: list[WebSearchContentType] | None = None
    search_context_size: SearchContextSize | None = None
    search_description: str | None = None
    user_location: WebSearchUserLocation | None = None


@dataclass(kw_only=True)
class WebSearchUserLocationApproximate:
    approximate: ApproximateUserLocation
    type: Literal["approximate"] = "approximate"


@dataclass(kw_only=True)
class WorldJob:
    """A world from a panorama, the job's one input."""

    placement: Placement | None = None
    prompt: str | None = None
    scene: SceneKind | None = None
    seed: int | None = None
    splats: bool | None = None
    steps: int | None = None


AdapterSelection = Union[str, AdapterGenerationSelection]
AllowedToolChoice = Union[AllowedToolChoiceFunction, AllowedToolChoiceWebSearchPreview, AllowedToolChoiceCodeInterpreter, AllowedToolChoiceShell]
AnthropicMessageContent = Union[str, list[AnthropicContentBlock]]
AnthropicSystem = Union[str, list[AnthropicContentBlock]]
AnyMoeExpertType = Union[Literal["fine_tuned"], AnyMoeExpertTypeLoraAdapter]
CompletionPrompt = Union[str, list[int]]
DecisionAnswer = Union[DecisionAnswerChoice, DecisionAnswerChoices, DecisionAnswerScore, DecisionAnswerNoul, DecisionAnswerEstimate, DecisionAnswerNumber, DecisionAnswerText, DecisionAnswerDate, DecisionAnswerBox, DecisionAnswerBoxes]
EmbeddingDimensions = Union[EmbeddingDimensionsList, EmbeddingDimensionsRange]
MessageInnerContent = Union[str, dict[str, str]]
EmbeddingInput = Union[str, list[str], list[int], list[list[int]], list[Union[str, list[dict[str, MessageInnerContent]]]]]
EmbeddingVector = Union[list[float], str]
Grammar = Union[GrammarRegex, GrammarJsonSchema, GrammarLlguidance, GrammarLark]
JobEvent = Union[JobEventStatus, JobEventWaiting, JobEventStage, JobEventProgress, Any, JobEventFinished]
JobRequest = Any
LayoutCorrection = Union[LayoutCorrection0, LayoutCorrection1]
McpServerSource = Union[McpServerSourceHttp, McpServerSourceProcess, McpServerSourceWebSocket]
MeasureConfig = Union[MeasureConfig0, MeasureConfig1, MeasureConfig2, MeasureConfig3]
MessageContent = Union[str, list[dict[str, MessageInnerContent]]]
ModelSelected = Union[ModelSelectedRun, ModelSelectedPlain, ModelSelectedLora, ModelSelectedGGUF, ModelSelectedGGML, ModelSelectedMultimodalPlain, ModelSelectedDiffusionPlain, ModelSelectedSpeech, ModelSelectedTranscription, ModelSelectedDiarization, ModelSelectedVoiceActivity, ModelSelectedLanguageId, ModelSelectedEmbedding]
OpenAiCodeInterpreterContainer = Union[str, OpenAiCodeInterpreterAutoContainer]
OpenAiNamespaceEntry = Union[OpenAiResponsesFunctionTool, Any]
OpenAiShellEnvironment = Union[OpenAiShellEnvironmentContainerAuto, OpenAiShellEnvironmentLocal, OpenAiShellEnvironmentContainerReference]
OpenAiShellSkill = Union[OpenAiShellSkillSkillReference, OpenAiShellSkillLocal]
OpenAiTool = Union[Tool, OpenAiResponsesFunctionTool, OpenAiWebSearchTool, OpenAiCodeInterpreterTool, OpenAiShellTool, OpenAiNamespaceTool]
OpenAiWebSearchUserLocation = OpenAiWebSearchUserLocationApproximate
OpenResponsesInput = Union[str, list[Union[OpenResponsesInputMessage, OpenResponsesInputItemReference, OpenResponsesInputFunctionCall, OpenResponsesInputFunctionCallOutput, OpenResponsesInputReasoning]]]
OpenResponsesStreamEvent = Union[OpenResponsesStreamEventResponseCreated, OpenResponsesStreamEventResponseInProgress, OpenResponsesStreamEventResponseOutputItemAdded, OpenResponsesStreamEventResponseContentPartAdded, OpenResponsesStreamEventResponseOutputTextDelta, OpenResponsesStreamEventResponseContentPartDone, OpenResponsesStreamEventResponseOutputItemDone, OpenResponsesStreamEventResponseFunctionCallArgumentsDelta, OpenResponsesStreamEventResponseFunctionCallArgumentsDone, OpenResponsesStreamEventResponseReasoningTextDelta, OpenResponsesStreamEventResponseReasoningTextDone, OpenResponsesStreamEventResponseCompleted, OpenResponsesStreamEventResponseFailed, OpenResponsesStreamEventResponseIncomplete, OpenResponsesStreamEventResponseCancelled, OpenResponsesStreamEventError]
OutputContent = Union[OutputContentOutputText, OutputContentRefusal]
OutputItem = Union[OutputItemMessage, OutputItemFunctionCall, OutputItemShellCall, OutputItemShellCallOutput, OutputItemReasoning]
PagedCacheLayers = str
PagedCacheType = str
PromptInput = Union[str, list[int]]
ResponseFormat = Union[ResponseFormatText, ResponseFormatJsonObject, ResponseFormatJsonSchema]
ResponsesMessages = Union[list[Message], str]
StopTokens = Union[list[str], str]
TextFormat = Union[TextFormatText, TextFormatJsonSchema, TextFormatJsonObject]
ToolChoice = Union[Literal["none"], Literal["auto"], Literal["required"], AllowedToolsToolChoice, BuiltinToolChoice, Tool, NamedFunctionToolChoice]
UqffWriteSpec = Union[str, UqffWriteSpecConfig]
WebSearchUserLocation = WebSearchUserLocationApproximate
