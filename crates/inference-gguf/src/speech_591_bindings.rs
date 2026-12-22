//! GGUF architecture constants and passthrough bindings for #591 speech models:
//! Pocket TTS (`pockettts`) and WavTokenizer decoder (`wavtokenizer-dec`).

use anyhow::Result;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};

pub const POCKET_TTS_GGUF_ARCH: &str = "pockettts";
pub const WAVTOKENIZER_DEC_GGUF_ARCH: &str = "wavtokenizer-dec";

pub fn is_pocket_tts_gguf_arch(arch: &str) -> bool {
    arch.eq_ignore_ascii_case(POCKET_TTS_GGUF_ARCH)
}

pub fn is_wavtokenizer_dec_gguf_arch(arch: &str) -> bool {
    arch.eq_ignore_ascii_case(WAVTOKENIZER_DEC_GGUF_ARCH)
}

pub fn build_passthrough_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut map = GgufBindingMap::new();
    for name in archive.tensors().keys() {
        map.insert(name.clone(), GgufTensorBinding::Tensor(name.clone()));
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_speech_591_gguf_architectures() {
        assert!(is_pocket_tts_gguf_arch("pockettts"));
        assert!(is_pocket_tts_gguf_arch("PocketTTS"));
        assert!(!is_pocket_tts_gguf_arch("llama"));
        assert!(is_wavtokenizer_dec_gguf_arch("wavtokenizer-dec"));
        assert!(!is_wavtokenizer_dec_gguf_arch("wavtokenizer"));
    }
}
