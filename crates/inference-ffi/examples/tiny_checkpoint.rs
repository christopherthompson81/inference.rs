//! Writes the tiny random-weight PaddleOCR-VL checkpoint the ABI tests use, and tiny speech models beside it
//! (`parakeet/`, the streaming `parakeet_streaming/`, `silero/`, `diarization/`, `language_id/`) and the audio chat model
//! `fish_realtime/`, for binding tests in other languages.
//! Usage: cargo run -p inference-ffi --example tiny_checkpoint -- <directory>

use std::path::Path;

#[path = "../../inference/tests/support/paddleocr_vl_tiny.rs"]
mod support;

#[path = "../../inference/tests/support/nemotron3_diarization_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod diarization_support;

#[path = "../../inference/tests/support/silero_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod silero_support;

#[path = "../../inference/tests/support/voxlingua_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod language_id_support;

#[path = "../../inference/tests/support/fish_realtime_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod fish_realtime_support;

#[path = "../../inference/tests/support/parakeet_tiny.rs"]
// each support file includes the recorder it needs, so both bring a copy
#[allow(clippy::duplicate_mod)]
mod parakeet_support;

const PARAKEET_DIR: &str = "parakeet";
const STREAMING_DIR: &str = "parakeet_streaming";
const STREAMING_HEAD: &str = "nemotron_asr_streaming";
const SILERO_DIR: &str = "silero";
const DIARIZATION_DIR: &str = "diarization";
const FISH_REALTIME_DIR: &str = "fish_realtime";
const LANGUAGE_ID_DIR: &str = "language_id";
// the fixture's winning language, then the rest
const LANGUAGES: [(&str, &str); 2] = [("de", "German"), ("en", "English")];

fn copy_files(from: &Path, to: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let path = entry?.path();
        std::fs::copy(&path, to.join(path.file_name().unwrap()))?;
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let target = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("usage: tiny_checkpoint <directory>"))?;
    let checkpoint = support::tiny_checkpoint()?;
    copy_files(checkpoint.path(), Path::new(&target))?;
    let parakeet = parakeet_support::tiny_parakeet_checkpoint(parakeet_support::HEADS[0])?;
    copy_files(parakeet.path(), &Path::new(&target).join(PARAKEET_DIR))?;
    let streaming = parakeet_support::tiny_parakeet_checkpoint(STREAMING_HEAD)?;
    copy_files(streaming.path(), &Path::new(&target).join(STREAMING_DIR))?;
    let silero = silero_support::tiny_silero_gguf(false)?;
    copy_files(silero.path(), &Path::new(&target).join(SILERO_DIR))?;
    let diarization = diarization_support::tiny_nemotron3_diarization()?;
    copy_files(
        diarization.path(),
        &Path::new(&target).join(DIARIZATION_DIR),
    )?;
    let language_id = language_id_support::tiny_language_id(&LANGUAGES)?;
    copy_files(
        language_id.path(),
        &Path::new(&target).join(LANGUAGE_ID_DIR),
    )?;
    let fish_realtime = fish_realtime_support::tiny_checkpoint()?;
    copy_files(
        fish_realtime.path(),
        &Path::new(&target).join(FISH_REALTIME_DIR),
    )?;
    println!("{target}");
    Ok(())
}
