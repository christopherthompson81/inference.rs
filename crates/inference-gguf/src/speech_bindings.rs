//! The GGUF architecture and passthrough bindings of the WavTokenizer decoder (`wavtokenizer-dec`).

use anyhow::Result;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};

pub const WAVTOKENIZER_DEC_GGUF_ARCH: &str = "wavtokenizer-dec";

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
    fn the_wavtokenizer_decoder_is_told_by_its_architecture() {
        assert!(is_wavtokenizer_dec_gguf_arch("wavtokenizer-dec"));
        assert!(!is_wavtokenizer_dec_gguf_arch("wavtokenizer"));
    }
}
