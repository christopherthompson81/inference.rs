//! The integration tests, one binary so the stack is monomorphized and linked once.

// The tiny random-weight checkpoint the CPU tests load.
#[path = "../../../inference/tests/support/paddleocr_vl_tiny.rs"]
mod support;

// The tiny random-weight Parakeet the transcription route loads.
#[path = "../../../inference/tests/support/parakeet_tiny.rs"]
// each support file includes the recorder it needs, so both bring a copy
#[allow(clippy::duplicate_mod)]
mod parakeet_support;

// The tiny random-weight Silero VAD the voice activity route loads.
#[path = "../../../inference/tests/support/silero_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod silero_support;

// The tiny random-weight Whisper the translations route loads.
#[path = "../../../inference/tests/support/whisper_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod whisper_support;

// The tiny Cohere Transcribe 2 the transcript modes are asked of.
#[path = "../../../inference/tests/support/cohere_asr_v2_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod cohere_asr_v2_support;

// The tiny random-weight Nemotron-3 Diarization the diarization route loads.
#[path = "../../../inference/tests/support/nemotron3_diarization_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod diarization_support;

// The tiny random-weight HiDream-O1 the image edit route loads.
#[path = "../../../inference/tests/support/hidream_o1_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod hidream_support;

// The tiny random-weight Fish Audio Realtime the audio buffers are pushed to.
#[path = "../../../inference/tests/support/fish_realtime_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod fish_support;

// The tiny random-weight Qwen3-TTS the speech route loads.
#[path = "../../../inference/tests/support/qwen3_tts_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod qwen3_tts_support;
// The tiny YuE2 the music routes load, and what draws its weights.
#[path = "../../../inference/tests/integration/speech_drawn.rs"]
#[allow(dead_code)]
mod speech_drawn;
#[path = "../../../inference/tests/support/yue2_tiny.rs"]
mod yue2_support;

mod audio_buffers;
mod cancel;
mod chat_route;
mod embeddings_route;
mod flux;
mod image_edit_route;
mod jobs_route;
mod keyed;
mod mcp;
mod model_manager;
mod music_route;
mod realtime_route;
mod speech_route;
mod tool_definitions;
mod transcription_route;
