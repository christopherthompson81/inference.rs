//! What llama.cpp's speech GGUFs share: a language model and an mmproj beside it, their metadata, and the names of their
//! layers.

use std::path::{Path, PathBuf};

use inference_quant::GgufArchive;
use inference_tensor::quantized::gguf_file::{Value, peek_architecture};

use crate::bpe::BpeFiles;

const GGUF_EXTENSION: &str = "gguf";
const MMPROJ_PREFIX: &str = "mmproj-";
const TOKENS: &str = "tokenizer.ggml.tokens";
const TOKEN_TYPES: &str = "tokenizer.ggml.token_type";
const MERGES: &str = "tokenizer.ggml.merges";
// llama.cpp's control and user-defined token types: added tokens, matched whole before BPE (special or not)
const CONTROL: u32 = 3;
const USER_DEFINED: u32 = 4;

/// Whether `path` is a GGUF of llama.cpp's `architecture`.
pub fn has_architecture(path: &Path, architecture: &str) -> bool {
    let read = || -> inference_tensor::Result<bool> {
        let mut file = std::io::BufReader::new(std::fs::File::open(path)?);
        Ok(peek_architecture(&mut file)?.is_some_and(|a| a == architecture))
    };
    path.extension().is_some_and(|e| e == GGUF_EXTENSION)
        && path.is_file()
        && read().unwrap_or(false)
}

/// The GGUF `model_id` names (the file, or a directory holding one) that `is_talker` takes, and the mmproj beside it: the
/// one llama.cpp names after it (`mmproj-<file>`), else the directory's only mmproj.
pub fn pair(model_id: &Path, is_talker: fn(&Path) -> bool) -> Option<(PathBuf, PathBuf)> {
    let ggufs = |dir: &Path| -> Vec<PathBuf> {
        let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == GGUF_EXTENSION))
            .collect();
        found.sort();
        found
    };
    let is_mmproj = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with(MMPROJ_PREFIX))
    };
    let talker = if model_id.is_dir() {
        let mut talkers = ggufs(model_id)
            .into_iter()
            .filter(|p| !is_mmproj(p) && is_talker(p));
        match (talkers.next(), talkers.next()) {
            (Some(only), None) => only,
            _ => return None,
        }
    } else if is_talker(model_id) {
        model_id.to_path_buf()
    } else {
        return None;
    };
    let dir = talker.parent()?;
    let named = dir.join(format!("{MMPROJ_PREFIX}{}", talker.file_name()?.to_str()?));
    if named.is_file() {
        return Some((talker, named));
    }
    let mut mmprojs = ggufs(dir).into_iter().filter(|p| is_mmproj(p));
    match (mmprojs.next(), mmprojs.next()) {
        (Some(only), None) => Some((talker, only)),
        _ => None,
    }
}

pub fn value<'a>(archive: &'a GgufArchive, key: &str) -> anyhow::Result<&'a Value> {
    archive
        .metadata_value(key)
        .ok_or_else(|| anyhow::anyhow!("the GGUF has no `{key}`"))
}

pub fn usize_of(archive: &GgufArchive, key: &str) -> anyhow::Result<usize> {
    Ok(usize::try_from(value(archive, key)?.to_u32()?)?)
}

pub fn f64_of(archive: &GgufArchive, key: &str) -> anyhow::Result<f64> {
    Ok(f64::from(value(archive, key)?.to_f32()?))
}

/// A tensor's shape, outermost first as PyTorch has it
pub fn shape(archive: &GgufArchive, name: &str) -> anyhow::Result<Vec<usize>> {
    Ok(archive.tensor_info(name)?.shape().to_vec())
}

pub fn count(archive: &GgufArchive, prefix: &str, suffix: &str) -> usize {
    (0..)
        .take_while(|i| archive.contains_tensor(&format!("{prefix}{i}{suffix}")))
        .count()
}

pub const LAYER_NAMES: [(&str, &str); 11] = [
    ("attn_norm", "input_layernorm"),
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("ffn_norm", "post_attention_layernorm"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
];
/// The layers of an mmproj, which name their norms and output otherwise
pub const GEN_LAYER_NAMES: [(&str, &str); 11] = [
    ("ln1", "input_layernorm"),
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_out", "self_attn.o_proj"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("ln2", "post_attention_layernorm"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
];

/// The tokens of a GGUF.
pub struct Vocabulary {
    pub tokens: Vec<String>,
    types: Vec<u32>,
}

impl Vocabulary {
    pub fn read(archive: &GgufArchive) -> anyhow::Result<Self> {
        Ok(Self {
            tokens: value(archive, TOKENS)?
                .to_vec()?
                .iter()
                .map(|t| t.to_string().cloned())
                .collect::<inference_tensor::Result<_>>()?,
            types: value(archive, TOKEN_TYPES)?
                .to_vec()?
                .iter()
                .map(|t| t.to_i32().map(|t| u32::try_from(t).unwrap_or(0)))
                .collect::<inference_tensor::Result<_>>()?,
        })
    }

    pub fn id(&self, name: &str) -> anyhow::Result<usize> {
        let mut tokens = self.tokens.iter();
        tokens
            .position(|token| token == name)
            .ok_or_else(|| anyhow::anyhow!("the GGUF has no `{name}` token"))
    }

    pub fn pieces(self) -> Vec<String> {
        self.tokens
    }

    /// The first `len` tokens as a byte-level BPE's.
    pub fn files(&self, archive: &GgufArchive, len: usize) -> anyhow::Result<BpeFiles> {
        // a vocabulary of bytes alone has no merges, and llama.cpp then writes none
        let no_merges = Vec::new();
        let merges = match archive.metadata_value(MERGES) {
            Some(merges) => merges.to_vec()?,
            None => &no_merges,
        };
        let merges = merges
            .iter()
            .map(|m| {
                let m = m.to_string()?;
                m.split_once(' ')
                    .map(|(l, r)| (l.to_string(), r.to_string()))
                    .ok_or_else(|| inference_tensor::Error::Msg(format!("bad merge `{m}`")))
            })
            .collect::<inference_tensor::Result<_>>()?;
        let tokens = &self.tokens[..len];
        Ok(BpeFiles {
            vocab: tokens
                .iter()
                .enumerate()
                .map(|(i, t)| Ok((t.clone(), u32::try_from(i)?)))
                .collect::<anyhow::Result<_>>()?,
            merges,
            added: tokens
                .iter()
                .zip(&self.types)
                .enumerate()
                .filter(|(_, (_, ty))| **ty == CONTROL || **ty == USER_DEFINED)
                .map(|(i, (t, ty))| Ok((u32::try_from(i)?, t.clone(), *ty == CONTROL)))
                .collect::<anyhow::Result<_>>()?,
        })
    }
}
