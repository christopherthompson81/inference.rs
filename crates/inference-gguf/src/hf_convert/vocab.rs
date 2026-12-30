//! The tokenizer half of a converted GGUF: a BPE vocabulary as llama.cpp's converter lists it, and gguf-py's
//! `SpecialVocab` (merges, special token ids, the add-token flags, the chat template and normalizer flags).

use inference_nn::utils::tokenizer::tokenizer_from_file;
use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value as Json;
use sha2::{Digest, Sha256};

use super::metadata::MetadataWriter;
use super::pre_hashes::{PRE_TOKENIZERS, PROBE};
use crate::tekken::{TEKKEN_FILE, Tekken};

pub(crate) const TOKEN_NORMAL: i32 = 1;
pub(crate) const TOKEN_UNKNOWN: i32 = 2;
pub(crate) const TOKEN_CONTROL: i32 = 3;
pub(crate) const TOKEN_USER_DEFINED: i32 = 4;
pub(super) const TOKEN_UNUSED: i32 = 5;
pub(crate) const TOKEN_BYTE: i32 = 6;
// SentencePiece's word marker, which llama.cpp turns into a space in user-defined tokens
const WORD_MARKER: &str = "\u{2581}";
// gguf-py encodes a space inside a merge's half as this (U+0120) so the halves stay splittable on spaces
const MERGE_SPACE: char = '\u{120}';
const SPECIAL_TOKEN_TYPES: [&str; 7] = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"];
// the part of a `tekken.json` pattern that groups digits by three from the right
const TEKKEN_THREE_DIGITS: &str = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))";
const CHAT_TEMPLATE_FILE: &str = "chat_template.jinja";
// the encoder version NemoChonk's `tekken.json` names
const NEMOCHONK_VERSION: &str = "v15";
const NEMOCHONK_TEMPLATE: &str =
    include_str!("../../../inference-models-deepseek/src/nemochonk/chat_template.jinja");
const SPM_PAD_SCORE: f32 = -10_000.0;
const SPM_ADDED_SCORE: f32 = -1_000.0;

fn read_json(dir: &Path, file: &str) -> Result<Option<Json>> {
    let path = dir.join(file);
    if !path.is_file() {
        return Ok(None);
    }
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let text = inference_nn::loaders::encode_non_finite_floats(&text);
    Ok(Some(serde_json::from_str(&text)?))
}

// a token entry of `tokenizer_config.json`: its text, or an object holding it
fn token_text(entry: &Json) -> Option<&str> {
    match entry {
        Json::String(text) => Some(text),
        Json::Object(map) => map.get("content").and_then(Json::as_str),
        _ => None,
    }
}

/// `TextModel.does_token_look_special`: added tokens some checkpoints leave unmarked though they are control tokens.
fn looks_special(token: &str) -> bool {
    matches!(token, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (token.starts_with("<|") && token.ends_with("|>"))
        || (token.starts_with("<\u{ff5c}") && token.ends_with("\u{ff5c}>"))
        || (token.starts_with("<unused") && token.ends_with('>'))
}

/// The pre-tokenizer llama.cpp names for `tokenizer`, `None` when its probe hash is unknown.
pub(super) fn pre_tokenizer(
    tokenizer: &tokenizers::Tokenizer,
) -> Result<(String, Option<&'static str>)> {
    let ids = tokenizer
        .encode(PROBE, true)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>();
    // Python's `str(list)`
    let text = format!("[{}]", ids.join(", "));
    let hash = Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let name = PRE_TOKENIZERS
        .iter()
        .rev()
        .find(|(h, _)| *h == hash)
        .map(|(_, name)| *name);
    Ok((hash, name))
}

/// Writes `tokenizer.ggml.add_space_prefix` when `tokenizer_config.json` sets `add_prefix_space`,
/// as `LlamaModel.set_vocab` does before writing the vocabulary.
pub(super) fn write_add_prefix_space(dir: &Path, out: &mut MetadataWriter) -> Result<()> {
    if let Some(config) = read_json(dir, "tokenizer_config.json")?
        && let Some(flag) = config.get("add_prefix_space").and_then(Json::as_bool)
    {
        out.bool("tokenizer.ggml.add_space_prefix", flag);
    }
    Ok(())
}

/// SentencePiece (`tokenizer.model`) if present, otherwise GPT-2 BPE (`tokenizer.json`).
pub(super) fn write_auto_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    write_auto_vocab_padded(dir, vocab_size, 1, pre_override, out)
}

/// As `write_auto_vocab`, rounding the vocabulary up to a multiple of `pad_multiple`.
pub(super) fn write_auto_vocab_padded(
    dir: &Path,
    vocab_size: Option<usize>,
    pad_multiple: usize,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let padded = vocab_size.map(|v| v.div_ceil(pad_multiple) * pad_multiple);
    if dir.join("tokenizer.model").is_file() {
        write_sentencepiece_vocab(dir, padded, out)
    } else {
        write_bpe_vocab_opt(dir, padded, 1, pre_override, out)
    }
}

/// Mistral's own vocabulary (`_set_vocab_mistral`), or the Hugging Face files where there is no `tekken.json`.
pub(super) fn write_mistral_vocab(
    dir: &Path,
    arch: &str,
    vocab_size: Option<usize>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    use inference_tensor::quantized::gguf_file::Value;

    let path = dir.join(TEKKEN_FILE);
    if !path.is_file() {
        return write_auto_vocab(dir, vocab_size, pre_override, out);
    }
    let tekken = Tekken::read(&path)?;
    let byte_encoder = gpt2_bytes_to_unicode();
    let encode = |bytes: &[u8]| -> String {
        let chars = bytes.iter().map(|&b| byte_encoder[usize::from(b)]);
        chars.collect()
    };
    let mut ordered = tekken.tokens.iter().collect::<Vec<_>>();
    ordered.sort_by_key(|(_, rank)| *rank);
    let ranks: HashMap<&[u8], usize> = ordered.iter().map(|(t, rank)| (&t[..], *rank)).collect();
    let mut tokens = tekken.specials.clone();
    let mut merges = Vec::new();
    for (index, (token, rank)) in ordered.iter().enumerate() {
        anyhow::ensure!(index == *rank, "tekken.json has no token of rank {index}");
        tokens.push(encode(token));
        if *rank <= usize::from(u8::MAX) {
            continue;
        }
        let splits = (1..token.len()).map(|at| token.split_at(at));
        let mut splits = splits
            .filter_map(|(l, r)| Some(((*ranks.get(l)?, *ranks.get(r)?), l, r)))
            .collect::<Vec<_>>();
        anyhow::ensure!(
            !splits.is_empty(),
            "no merge makes the token of rank {rank}"
        );
        splits.sort_by_key(|(ranks, ..)| *ranks);
        let pairs = splits.into_iter();
        merges.extend(pairs.map(|(_, l, r)| format!("{} {}", encode(l), encode(r))));
    }
    let pre = match tekken.pattern.contains(TEKKEN_THREE_DIGITS) {
        true => "tekken-num3",
        false => "tekken",
    };
    out.string("tokenizer.ggml.model", "gpt2");
    out.string("tokenizer.ggml.pre", pre_override.unwrap_or(pre));
    out.string_array("tokenizer.ggml.merges", &merges);
    for (key, token) in [
        ("bos", "<s>"),
        ("eos", "</s>"),
        ("unknown", "<unk>"),
        ("padding", "<pad>"),
    ] {
        let id = tekken.special(token);
        let id = id.with_context(|| format!("tekken.json lists no `{token}`"))?;
        out.u32(format!("tokenizer.ggml.{key}_token_id"), id)?;
    }
    let count = tokens.len();
    let types = (0..count).map(|id| match id < tekken.specials.len() {
        true => Value::I32(TOKEN_CONTROL),
        false => Value::I32(TOKEN_NORMAL),
    });
    out.string_array("tokenizer.ggml.tokens", &tokens);
    // llama.cpp's converter writes them as integers
    out.i32_array("tokenizer.ggml.scores", &vec![0; count])?;
    out.set("tokenizer.ggml.token_type", Value::Array(types.collect()));
    out.u32(format!("{arch}.vocab_size"), count)?;
    out.bool("tokenizer.ggml.add_bos_token", true);
    out.bool("tokenizer.ggml.add_eos_token", false);
    let local = dir.join(CHAT_TEMPLATE_FILE);
    if local.is_file() {
        out.string("tokenizer.chat_template", std::fs::read_to_string(local)?);
    } else if tekken.version.as_deref() == Some(NEMOCHONK_VERSION) {
        out.string("tokenizer.chat_template", NEMOCHONK_TEMPLATE);
    }
    Ok(())
}

/// Phi-3 / Phi-4 / PhiMoE vocabulary: GPT-2 BPE when `tokenizer_class == "GPT2Tokenizer"`,
/// otherwise SentencePiece with `tokenizer.json`'s `added_tokens` overlaid on top.
pub(super) fn write_phi3_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    if let Some(cfg) = read_json(dir, "tokenizer_config.json")?
        && cfg.get("tokenizer_class").and_then(Json::as_str) == Some("GPT2Tokenizer")
    {
        return write_bpe_vocab_opt(dir, vocab_size, 1, pre_override, out);
    }
    write_sentencepiece_vocab_ext(dir, vocab_size, true, out)
}

/// Qwen4Exp vocabulary: falls back to `tokenizer-compat/` when root has no `tokenizer.json`,
/// and maps `qwen35` -> `qwen4` when `model.ignore_merges` is set.
pub(super) fn write_qwen4_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let compat = dir.join("tokenizer-compat");
    let vocab_dir =
        if !dir.join("tokenizer.json").is_file() && compat.join("tokenizer.json").is_file() {
            compat.as_path()
        } else {
            dir
        };
    let resolved_pre = if pre_override.is_none() && vocab_dir.join("tokenizer.json").is_file() {
        let json = read_json(vocab_dir, "tokenizer.json")?;
        let ignore_merges = json
            .as_ref()
            .and_then(|j| j.get("model"))
            .and_then(|m| m.get("ignore_merges"))
            .and_then(Json::as_bool)
            .unwrap_or(false);
        if ignore_merges {
            let tokenizer = tokenizer_from_file(&vocab_dir.join("tokenizer.json"))?;
            match pre_tokenizer(&tokenizer)? {
                (_, Some("qwen35")) => Some("qwen4"),
                _ => None,
            }
        } else {
            None
        }
    } else {
        None
    };
    write_auto_vocab(vocab_dir, vocab_size, pre_override.or(resolved_pre), out)
}

const QWEN1_EXTRA_COUNT: usize = 205;

fn gpt2_bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut assigned = [false; 256];
    for b in (b'!'..=b'~').chain(0xa1..=0xac).chain(0xae..=0xff) {
        table[usize::from(b)] = char::from(b);
        assigned[usize::from(b)] = true;
    }
    let mut extra = 0u32;
    for b in 0..256usize {
        if !assigned[b] {
            table[b] = char::from_u32(256 + extra).expect("valid unicode scalar");
            extra += 1;
        }
    }
    table
}

pub(crate) fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        if b == b'=' || b.is_ascii_whitespace() {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            other => anyhow::bail!("invalid base64 byte {other:#x} in tiktoken file"),
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

fn bpe_split_once(ranks: &HashMap<Vec<u8>, usize>, token: &[u8], max_rank: usize) -> Vec<Vec<u8>> {
    let mut parts: Vec<Vec<u8>> = token.iter().map(|&b| vec![b]).collect();
    loop {
        let mut best: Option<(usize, usize)> = None;
        for i in 0..parts.len().saturating_sub(1) {
            let mut merged = Vec::with_capacity(parts[i].len() + parts[i + 1].len());
            merged.extend_from_slice(&parts[i]);
            merged.extend_from_slice(&parts[i + 1]);
            if let Some(&rank) = ranks.get(&merged)
                && rank < max_rank
                && best.is_none_or(|(_, best_rank)| rank < best_rank)
            {
                best = Some((i, rank));
            }
        }
        let Some((idx, _)) = best else {
            break;
        };
        let next = parts.remove(idx + 1);
        parts[idx].extend_from_slice(&next);
    }
    parts
}

/// Qwen v1 vocabulary: parses `qwen.tiktoken` and reconstructs BPE merges, falling back to `tokenizer.json`.
pub(super) fn write_qwen1_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let tiktoken_path = dir.join("qwen.tiktoken");
    if !tiktoken_path.is_file() {
        return write_auto_vocab(dir, vocab_size, pre_override, out);
    }
    let text = std::fs::read_to_string(&tiktoken_path).context("reading qwen.tiktoken")?;
    let mut ordered: Vec<(Vec<u8>, usize)> = Vec::new();
    let mut ranks: HashMap<Vec<u8>, usize> = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let b64 = parts.next().context("missing token in qwen.tiktoken")?;
        let rank: usize = parts
            .next()
            .context("missing rank in qwen.tiktoken")?
            .parse()?;
        let raw = decode_base64(b64)?;
        ranks.insert(raw.clone(), rank);
        ordered.push((raw, rank));
    }
    let byte_encoder = gpt2_bytes_to_unicode();
    let encode_bytes = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .map(|&b| byte_encoder[usize::from(b)])
            .collect()
    };

    let base_count = ordered.len();
    let mut special_tokens: Vec<(String, usize)> = vec![
        ("<|endoftext|>".to_string(), base_count),
        ("<|im_start|>".to_string(), base_count + 1),
        ("<|im_end|>".to_string(), base_count + 2),
    ];
    for i in 0..QWEN1_EXTRA_COUNT {
        special_tokens.push((format!("<|extra_{i}|>"), base_count + 3 + i));
    }
    let eod_id = u32::try_from(base_count)?;
    let vocab_size = vocab_size.unwrap_or(base_count + special_tokens.len());

    let mut tokens = (0..vocab_size)
        .map(|i| format!("[PAD{i}]"))
        .collect::<Vec<_>>();
    let mut types = vec![TOKEN_UNUSED; vocab_size];
    let mut merges = Vec::new();
    for (raw, rank) in &ordered {
        anyhow::ensure!(
            *rank < vocab_size,
            "qwen.tiktoken rank {rank} exceeds vocab_size {vocab_size}"
        );
        tokens[*rank] = encode_bytes(raw);
        types[*rank] = TOKEN_NORMAL;
        if raw.len() > 1 {
            let split = bpe_split_once(&ranks, raw, *rank);
            anyhow::ensure!(
                split.len() == 2,
                "expected 2 BPE halves for qwen.tiktoken rank {rank}, got {}",
                split.len()
            );
            merges.push(format!(
                "{} {}",
                encode_bytes(&split[0]),
                encode_bytes(&split[1])
            ));
        }
    }
    for (name, id) in special_tokens {
        if id < vocab_size {
            tokens[id] = name;
            types[id] = TOKEN_CONTROL;
        }
    }

    out.string("tokenizer.ggml.model", "gpt2");
    out.string("tokenizer.ggml.pre", pre_override.unwrap_or("qwen2"));
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    let tokenizer_json = read_json(dir, "tokenizer.json")?;
    let mut special_vocab = SpecialVocab::load(dir, tokenizer_json.as_ref(), false, None)?;
    special_vocab.merges = merges;
    if special_vocab.ids.is_empty() {
        special_vocab.ids.push(("bos".to_string(), eod_id));
        special_vocab.ids.push(("eos".to_string(), eod_id));
    }
    if !special_vocab.ids.iter().any(|(t, _)| t == "unk") {
        special_vocab.ids.push(("unk".to_string(), eod_id));
    }
    special_vocab.write(out)
}

/// CodeLlama's extra special tokens (`LlamaModel.set_vocab` when `vocab_size == 32016`; GGUFWriter only writes eot).
pub(super) fn write_codellama_fim_tokens(out: &mut MetadataWriter) {
    out.set(
        "tokenizer.ggml.eot_token_id",
        inference_tensor::quantized::gguf_file::Value::U32(32_010),
    );
}

/// Gemma 1 / Gemma 2 vocabulary: SentencePiece, CodeGemma's `eot_token_id = 107` on Gemma 1, then `add_space_prefix = false`.
pub(super) fn write_gemma_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    is_gemma1: bool,
    out: &mut MetadataWriter,
) -> Result<()> {
    write_sentencepiece_vocab(dir, vocab_size, out)?;
    if is_gemma1 {
        out.set(
            "tokenizer.ggml.eot_token_id",
            inference_tensor::quantized::gguf_file::Value::U32(107),
        );
    }
    out.bool("tokenizer.ggml.add_space_prefix", false);
    Ok(())
}

/// Real vocabulary size for Gemma 3's OOV row trimming (`Gemma3Model.modify_tensors`).
pub(super) fn gemma3_real_vocab_size(dir: &Path) -> Result<usize> {
    if dir.join("tokenizer.model").is_file() {
        let model_bytes =
            std::fs::read(dir.join("tokenizer.model")).context("reading tokenizer.model")?;
        let pieces = parse_sentencepiece_pieces(&model_bytes)?;
        let mut count = pieces.len();
        if let Some(added) = read_json(dir, "added_tokens.json")?
            && let Some(obj) = added.as_object()
        {
            for v in obj.values() {
                if let Some(id) = v.as_u64() {
                    count = count.max(id as usize + 1);
                }
            }
        }
        return Ok(count);
    }
    let tok = read_json(dir, "tokenizer.json")?
        .context("Gemma 3 requires `tokenizer.model` or `tokenizer.json`")?;
    let base = tok
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Json::as_object)
        .map_or(0, serde_json::Map::len);
    let added = tok
        .get("added_tokens")
        .and_then(Json::as_array)
        .map_or(0, Vec::len);
    Ok(base + added)
}

/// Gemma 4 vocabulary (`Gemma4Model.set_vocab` + `LlamaHfVocab`): reads `tokenizer.json`, marks chat/tool markers as
/// `USER_DEFINED`, byte fallbacks `<0x..>` as `BYTE`, and special tokens as `CONTROL`.
pub(super) fn write_gemma4_vocab(dir: &Path, out: &mut MetadataWriter) -> Result<()> {
    const VISIBLE_TOKENS: &[&str] = &[
        "<|channel>",
        "<channel|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|tool_response>",
        "<tool_response|>",
        "<|\"|>",
    ];
    let tok = read_json(dir, "tokenizer.json")?
        .context("Gemma 4 vocabulary requires `tokenizer.json`")?;
    let vocab_obj = tok
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Json::as_object)
        .context("`tokenizer.json` has no `model.vocab` object")?;

    let mut added_by_id: std::collections::BTreeMap<usize, String> =
        std::collections::BTreeMap::new();
    let mut name_to_id: HashMap<String, usize> = vocab_obj
        .iter()
        .filter_map(|(k, v)| Some((k.clone(), usize::try_from(v.as_u64()?).ok()?)))
        .collect();
    if let Some(added) = tok.get("added_tokens").and_then(Json::as_array) {
        for entry in added {
            let Some(id) = entry.get("id").and_then(Json::as_u64).map(|x| x as usize) else {
                continue;
            };
            let Some(content) = entry.get("content").and_then(Json::as_str) else {
                continue;
            };
            name_to_id.insert(content.to_string(), id);
            added_by_id.insert(id, content.to_string());
        }
    }
    // `LlamaHfVocab` derives `special_ids` from `tokenizer.all_special_ids`, which transformers
    // populates from named special-token entries in `tokenizer_config.json` / `special_tokens_map.json`.
    let mut special_ids = std::collections::HashSet::new();
    let collect_special_val = |v: &Json, ids: &mut std::collections::HashSet<usize>| {
        if let Some(s) = v.as_str() {
            if let Some(&id) = name_to_id.get(s) {
                ids.insert(id);
            }
        } else if let Some(s) = v.get("content").and_then(Json::as_str) {
            if let Some(&id) = name_to_id.get(s) {
                ids.insert(id);
            }
        } else if let Some(arr) = v.as_array() {
            for item in arr {
                let s = item
                    .as_str()
                    .or_else(|| item.get("content").and_then(Json::as_str));
                if let Some(s) = s
                    && let Some(&id) = name_to_id.get(s)
                {
                    ids.insert(id);
                }
            }
        }
    };
    const SPECIAL_KEYS: &[&str] = &[
        "bos_token",
        "eos_token",
        "unk_token",
        "pad_token",
        "sep_token",
        "cls_token",
        "mask_token",
        "additional_special_tokens",
        "extra_special_tokens",
    ];
    for file in ["special_tokens_map.json", "tokenizer_config.json"] {
        if let Some(cfg) = read_json(dir, file)? {
            for k in SPECIAL_KEYS {
                if let Some(v) = cfg.get(*k) {
                    collect_special_val(v, &mut special_ids);
                }
            }
            if matches!(
                cfg.get("tokenizer_class").and_then(Json::as_str),
                Some("GemmaTokenizer" | "GemmaTokenizerFast")
            ) && cfg.get("mask_token").is_none()
                && let Some(&id) = name_to_id.get("<mask>")
            {
                special_ids.insert(id);
            }
        }
    }

    let base_size = vocab_obj.len();
    let mut base_by_id: Vec<Option<String>> = vec![None; base_size];
    for (text, id_val) in vocab_obj {
        let Some(id) = id_val.as_u64().map(|x| x as usize) else {
            continue;
        };
        if id < base_size {
            base_by_id[id] = Some(text.clone());
        }
    }

    let extra_added: Vec<(usize, String)> = added_by_id
        .into_iter()
        .filter(|(id, _)| *id >= base_size)
        .collect();

    let total = base_size + extra_added.len();
    let mut tokens = Vec::with_capacity(total);
    let mut scores = Vec::with_capacity(total);
    let mut types = Vec::with_capacity(total);

    let is_byte = |s: &str| {
        s.len() == 6
            && s.starts_with("<0x")
            && s.ends_with('>')
            && s.as_bytes()[3..5].iter().all(u8::is_ascii_hexdigit)
    };

    for (id, entry) in base_by_id.into_iter().enumerate() {
        let text = entry.with_context(|| format!("missing base vocab token id {id}"))?;
        let toktype = if VISIBLE_TOKENS.contains(&text.as_str()) {
            TOKEN_USER_DEFINED
        } else if is_byte(&text) {
            TOKEN_BYTE
        } else if special_ids.contains(&id) {
            TOKEN_CONTROL
        } else {
            TOKEN_NORMAL
        };
        tokens.push(text);
        scores.push(-1000.0f32);
        types.push(toktype);
    }
    for (id, text) in extra_added {
        let toktype = if VISIBLE_TOKENS.contains(&text.as_str()) {
            TOKEN_USER_DEFINED
        } else if special_ids.contains(&id) {
            TOKEN_CONTROL
        } else {
            TOKEN_USER_DEFINED
        };
        tokens.push(text);
        scores.push(-1000.0f32);
        types.push(toktype);
    }

    out.string("tokenizer.ggml.model", "gemma4");
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.f32_array("tokenizer.ggml.scores", &scores);
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    SpecialVocab::load(dir, Some(&tok), true, Some(total))?.write(out)?;
    out.bool("tokenizer.ggml.add_space_prefix", false);
    out.bool("tokenizer.ggml.add_bos_token", true);
    Ok(())
}

/// The SentencePiece vocabulary as `TextModel._set_vocab_sentencepiece` writes it from `tokenizer.model`
/// plus optional `added_tokens.json` and `tokenizer_config.json` overlays.
pub(super) fn write_sentencepiece_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    out: &mut MetadataWriter,
) -> Result<()> {
    write_sentencepiece_vocab_ext(dir, vocab_size, false, out)
}

fn write_sentencepiece_vocab_ext(
    dir: &Path,
    vocab_size: Option<usize>,
    overlay_tokenizer_json: bool,
    out: &mut MetadataWriter,
) -> Result<()> {
    let model_bytes =
        std::fs::read(dir.join("tokenizer.model")).context("reading tokenizer.model")?;
    let pieces = parse_sentencepiece_pieces(&model_bytes)?;
    let vocab_size = vocab_size.unwrap_or(pieces.len());
    let mut tokens = (0..vocab_size)
        .map(|i| format!("[PAD{i}]"))
        .collect::<Vec<_>>();
    let mut scores = vec![SPM_PAD_SCORE; vocab_size];
    let mut types = vec![TOKEN_UNUSED; vocab_size];

    for (id, piece) in pieces.into_iter().take(vocab_size).enumerate() {
        // TextModel._create_vocab_sentencepiece maps UNKNOWN/CONTROL/UNUSED/BYTE and leaves USER_DEFINED as NORMAL.
        let toktype = match piece.kind {
            TOKEN_UNKNOWN => TOKEN_UNKNOWN,
            TOKEN_CONTROL => TOKEN_CONTROL,
            TOKEN_UNUSED => TOKEN_UNUSED,
            TOKEN_BYTE => TOKEN_BYTE,
            _ => TOKEN_NORMAL,
        };
        tokens[id] = piece.text;
        scores[id] = piece.score;
        types[id] = toktype;
    }

    if let Some(Json::Object(added)) = read_json(dir, "added_tokens.json")? {
        for (text, id) in added {
            let Some(id) = id.as_u64().and_then(|v| usize::try_from(v).ok()) else {
                continue;
            };
            if id >= vocab_size {
                continue;
            }
            tokens[id] = text;
            scores[id] = SPM_ADDED_SCORE;
            types[id] = TOKEN_USER_DEFINED;
        }
    }

    if let Some(config) = read_json(dir, "tokenizer_config.json")?
        && let Some(Json::Object(decoder)) = config.get("added_tokens_decoder")
    {
        for (id_str, data) in decoder {
            let Ok(id) = id_str.parse::<usize>() else {
                continue;
            };
            if id >= vocab_size {
                continue;
            }
            let Some(raw) = data.get("content").and_then(Json::as_str) else {
                continue;
            };
            let special = data.get("special").and_then(Json::as_bool).unwrap_or(false);
            let (text, toktype) = if special || looks_special(raw) {
                (raw.to_string(), TOKEN_CONTROL)
            } else {
                (raw.replace(WORD_MARKER, " "), TOKEN_USER_DEFINED)
            };
            tokens[id] = text;
            scores[id] = SPM_ADDED_SCORE;
            types[id] = toktype;
        }
    }

    if overlay_tokenizer_json
        && let Some(json) = read_json(dir, "tokenizer.json")?
        && let Some(Json::Array(added)) = json.get("added_tokens")
    {
        for data in added {
            let Some(id) = data
                .get("id")
                .and_then(Json::as_u64)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            if id >= vocab_size {
                continue;
            }
            let Some(raw) = data.get("content").and_then(Json::as_str) else {
                continue;
            };
            let special = data.get("special").and_then(Json::as_bool).unwrap_or(false);
            tokens[id] = raw.to_string();
            scores[id] = SPM_ADDED_SCORE;
            types[id] = if special {
                TOKEN_CONTROL
            } else {
                TOKEN_USER_DEFINED
            };
        }
    }

    let n_vocab = tokens.len();
    out.string("tokenizer.ggml.model", "llama");
    out.string("tokenizer.ggml.pre", "default");
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.f32_array("tokenizer.ggml.scores", &scores);
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    let tokenizer_json = read_json(dir, "tokenizer.json")?;
    SpecialVocab::load(dir, tokenizer_json.as_ref(), false, Some(n_vocab))?.write(out)
}

pub(crate) struct SpmPiece {
    pub text: String,
    pub score: f32,
    pub kind: i32,
}

pub(crate) struct SpmModel {
    pub pieces: Vec<SpmPiece>,
    pub model_type: u64,
    pub precompiled_charsmap: Vec<u8>,
    pub add_dummy_prefix: bool,
    pub remove_extra_whitespaces: bool,
}

fn parse_sentencepiece_pieces(bytes: &[u8]) -> Result<Vec<SpmPiece>> {
    Ok(parse_sentencepiece_model(bytes)?.pieces)
}

// SentencePiece ModelProto:
// - field 1: repeated SentencePiece { 1: string piece, 2: float score, 3: varint type }
// - field 2: TrainerSpec { 3: varint model_type (default 1 = UNIGRAM) }
// - field 3: NormalizerSpec { 2: bytes precompiled_charsmap, 3: bool add_dummy_prefix (true), 4: bool remove_extra_whitespaces (true) }
pub(crate) fn parse_sentencepiece_model(bytes: &[u8]) -> Result<SpmModel> {
    fn read_varint(input: &[u8], pos: &mut usize) -> Result<u64> {
        let mut value = 0u64;
        let mut shift = 0u32;
        loop {
            let byte = *input
                .get(*pos)
                .context("truncated varint in tokenizer.model")?;
            *pos += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
            anyhow::ensure!(shift < 64, "varint overflow in tokenizer.model");
        }
    }

    fn skip_field(input: &[u8], pos: &mut usize, wire: u64) -> Result<()> {
        match wire {
            0 => {
                let _ = read_varint(input, pos)?;
            }
            1 => {
                *pos = pos
                    .checked_add(8)
                    .filter(|&end| end <= input.len())
                    .context("truncated fixed64 in tokenizer.model")?;
            }
            2 => {
                let len = usize::try_from(read_varint(input, pos)?)?;
                *pos = pos
                    .checked_add(len)
                    .filter(|&end| end <= input.len())
                    .context("truncated bytes in tokenizer.model")?;
            }
            5 => {
                *pos = pos
                    .checked_add(4)
                    .filter(|&end| end <= input.len())
                    .context("truncated fixed32 in tokenizer.model")?;
            }
            other => anyhow::bail!("unsupported protobuf wire type {other} in tokenizer.model"),
        }
        Ok(())
    }

    fn parse_piece(msg: &[u8]) -> Result<SpmPiece> {
        let mut pos = 0;
        let mut text = String::new();
        let mut score = 0.0f32;
        let mut kind = TOKEN_NORMAL;
        while pos < msg.len() {
            let tag = read_varint(msg, &mut pos)?;
            let field = tag >> 3;
            let wire = tag & 7;
            match (field, wire) {
                (1, 2) => {
                    let len = usize::try_from(read_varint(msg, &mut pos)?)?;
                    let slice = msg
                        .get(pos..pos + len)
                        .context("truncated piece text in tokenizer.model")?;
                    pos += len;
                    text = String::from_utf8_lossy(slice).into_owned();
                }
                (2, 5) => {
                    let slice = msg
                        .get(pos..pos + 4)
                        .context("truncated piece score in tokenizer.model")?;
                    pos += 4;
                    score = f32::from_le_bytes(slice.try_into()?);
                }
                (3, 0) => {
                    kind = i32::try_from(read_varint(msg, &mut pos)?)?;
                }
                _ => skip_field(msg, &mut pos, wire)?,
            }
        }
        Ok(SpmPiece { text, score, kind })
    }

    let mut pos = 0;
    let mut pieces = Vec::new();
    let mut model_type = 1u64;
    let mut precompiled_charsmap = Vec::new();
    let mut add_dummy_prefix = true;
    let mut remove_extra_whitespaces = true;

    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos)?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (1, 2) => {
                let len = usize::try_from(read_varint(bytes, &mut pos)?)?;
                let slice = bytes
                    .get(pos..pos + len)
                    .context("truncated piece message in tokenizer.model")?;
                pos += len;
                pieces.push(parse_piece(slice)?);
            }
            (2, 2) => {
                let len = usize::try_from(read_varint(bytes, &mut pos)?)?;
                let slice = bytes
                    .get(pos..pos + len)
                    .context("truncated trainer_spec in tokenizer.model")?;
                pos += len;
                let mut trainer_pos = 0;
                while trainer_pos < slice.len() {
                    let ttag = read_varint(slice, &mut trainer_pos)?;
                    let tfield = ttag >> 3;
                    let twire = ttag & 7;
                    if tfield == 3 && twire == 0 {
                        model_type = read_varint(slice, &mut trainer_pos)?;
                    } else {
                        skip_field(slice, &mut trainer_pos, twire)?;
                    }
                }
            }
            (3, 2) => {
                let len = usize::try_from(read_varint(bytes, &mut pos)?)?;
                let slice = bytes
                    .get(pos..pos + len)
                    .context("truncated normalizer_spec in tokenizer.model")?;
                pos += len;
                let mut norm_pos = 0;
                while norm_pos < slice.len() {
                    let ntag = read_varint(slice, &mut norm_pos)?;
                    let nfield = ntag >> 3;
                    let nwire = ntag & 7;
                    match (nfield, nwire) {
                        (2, 2) => {
                            let map_len = usize::try_from(read_varint(slice, &mut norm_pos)?)?;
                            let map_slice = slice
                                .get(norm_pos..norm_pos + map_len)
                                .context("truncated precompiled_charsmap in tokenizer.model")?;
                            norm_pos += map_len;
                            precompiled_charsmap = map_slice.to_vec();
                        }
                        (3, 0) => add_dummy_prefix = read_varint(slice, &mut norm_pos)? != 0,
                        (4, 0) => {
                            remove_extra_whitespaces = read_varint(slice, &mut norm_pos)? != 0
                        }
                        _ => skip_field(slice, &mut norm_pos, nwire)?,
                    }
                }
            }
            _ => skip_field(bytes, &mut pos, wire)?,
        }
    }
    Ok(SpmModel {
        pieces,
        model_type,
        precompiled_charsmap,
        add_dummy_prefix,
        remove_extra_whitespaces,
    })
}

/// The BPE vocabulary as `NemotronHModel.set_vocab` lists it: `vocab_size` padded up to `pad_multiple`, ids the
/// tokenizer lacks as `[PAD<i>]`, added tokens as control or user-defined ones.
pub(super) fn write_bpe_vocab(
    dir: &Path,
    vocab_size: usize,
    pad_multiple: usize,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    write_bpe_vocab_opt(dir, Some(vocab_size), pad_multiple, pre_override, out)
}

/// The tokens llama.cpp's converters name for each family, whatever its tokenizer_config.json says.
pub(super) const GLM_SPECIALS: &[(&str, &str)] = &[
    ("eos", "<|endoftext|>"),
    ("eot", "<|user|>"),
    ("unk", "<|endoftext|>"),
    ("bos", "<|endoftext|>"),
];
pub(super) const GLM_MOE_SPECIALS: &[(&str, &str)] = &[
    ("bos", "[gMASK]"),
    ("eot", "<|user|>"),
    ("unk", "<|endoftext|>"),
    ("eom", "<|observation|>"),
];
pub(super) const SOLAR_OPEN_SPECIALS: &[(&str, &str)] = &[
    ("eos", "<|endoftext|>"),
    ("eot", "<|endoftext|>"),
    ("unk", "<unk>"),
    ("bos", "<|startoftext|>"),
];

/// The BPE vocabulary of GLM-4 (`_set_vocab_glmedge`), GLM-4 MoE (`_set_vocab_glm`) and Solar Open, by its `specials`.
pub(super) fn write_glm_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    specials: &[(&str, &str)],
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let json = read_json(dir, "tokenizer.json")?.context("no tokenizer.json")?;
    let mut added_ids: HashMap<String, u32> = HashMap::new();
    if let Some(arr) = json.get("added_tokens").and_then(Json::as_array) {
        for entry in arr {
            if let (Some(content), Some(id)) = (
                entry.get("content").and_then(Json::as_str),
                entry
                    .get("id")
                    .and_then(Json::as_u64)
                    .and_then(|v| u32::try_from(v).ok()),
            ) {
                added_ids.insert(content.to_string(), id);
            }
        }
    }
    if let Some(cfg) = read_json(dir, "tokenizer_config.json")?
        && let Some(Json::Object(decoder)) = cfg.get("added_tokens_decoder")
    {
        for (id_str, entry) in decoder {
            if let (Ok(id), Some(content)) = (
                id_str.parse::<u32>(),
                entry.get("content").and_then(Json::as_str),
            ) {
                added_ids.insert(content.to_string(), id);
            }
        }
    }
    let extra_specials: Vec<(&str, u32)> = specials
        .iter()
        .filter_map(|&(kind, token)| added_ids.get(token).map(|&id| (kind, id)))
        .collect();
    write_bpe_vocab_with_extra_specials(dir, vocab_size, 1, pre_override, &extra_specials, out)
}

/// HunYuan Dense vocabulary: GPT-2 BPE from `tokenizer.json` with `eod_token_id` -> EOS
/// and `generation_config.json`'s list `eos_token_id[0]` -> EOT overrides.
pub(super) fn write_hunyuan_dense_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    eod_token_id: Option<u32>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    write_bpe_vocab_opt(dir, vocab_size, 1, pre_override, out)?;
    if let Some(eod) = eod_token_id {
        out.u32("tokenizer.ggml.eos_token_id", eod as usize)?;
    }
    if let Some(gen_cfg) = read_json(dir, "generation_config.json")?
        && let Some(eos) = gen_cfg.get("eos_token_id").and_then(Json::as_array)
        && eos.len() >= 2
        && let Some(first) = eos[0].as_u64()
    {
        out.u32("tokenizer.ggml.eot_token_id", usize::try_from(first)?)?;
    }
    Ok(())
}

/// Generic tiktoken vocabulary (HunYuan MoE `hy.tiktoken` / Kimi `tiktoken.model`), falling back to `tokenizer.json`.
pub(super) fn write_tiktoken_or_bpe_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    tiktoken_files: &[&str],
    default_pre: &str,
    bos_override: Option<usize>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let tiktoken_path = tiktoken_files
        .iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file());
    let Some(tiktoken_path) = tiktoken_path else {
        write_bpe_vocab_opt(dir, vocab_size, 1, pre_override, out)?;
        if let Some(bos) = bos_override {
            out.u32("tokenizer.ggml.bos_token_id", bos)?;
        }
        return Ok(());
    };
    let text = std::fs::read_to_string(&tiktoken_path)
        .with_context(|| format!("reading {}", tiktoken_path.display()))?;
    let mut ordered: Vec<(Vec<u8>, usize)> = Vec::new();
    let mut ranks: HashMap<Vec<u8>, usize> = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let b64 = parts.next().context("missing token in tiktoken file")?;
        let rank: usize = parts
            .next()
            .context("missing rank in tiktoken file")?
            .parse()?;
        let raw = decode_base64(b64)?;
        ranks.insert(raw.clone(), rank);
        ordered.push((raw, rank));
    }
    let byte_encoder = gpt2_bytes_to_unicode();
    let encode_bytes = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .map(|&b| byte_encoder[usize::from(b)])
            .collect()
    };
    let mut special_tokens: Vec<(String, usize)> = Vec::new();
    if let Some(cfg) = read_json(dir, "tokenizer_config.json")?
        && let Some(Json::Object(decoder)) = cfg.get("added_tokens_decoder")
    {
        for (id_str, entry) in decoder {
            if let (Ok(id), Some(content)) = (
                id_str.parse::<usize>(),
                entry.get("content").and_then(Json::as_str),
            ) {
                special_tokens.push((content.to_string(), id));
            }
        }
    }
    let max_id = ordered
        .iter()
        .map(|(_, r)| *r)
        .chain(special_tokens.iter().map(|(_, id)| *id))
        .max()
        .map_or(0, |m| m + 1);
    let vocab_size = vocab_size.unwrap_or(max_id);
    let mut tokens = (0..vocab_size)
        .map(|i| format!("[PAD{i}]"))
        .collect::<Vec<_>>();
    let mut types = vec![TOKEN_UNUSED; vocab_size];
    let mut merges = Vec::new();
    for (raw, rank) in &ordered {
        if *rank >= vocab_size {
            continue;
        }
        tokens[*rank] = encode_bytes(raw);
        types[*rank] = TOKEN_NORMAL;
        if raw.len() > 1 {
            let split = bpe_split_once(&ranks, raw, *rank);
            if split.len() == 2 {
                merges.push(format!(
                    "{} {}",
                    encode_bytes(&split[0]),
                    encode_bytes(&split[1])
                ));
            }
        }
    }
    for (name, id) in special_tokens {
        if id < vocab_size {
            tokens[id] = name;
            types[id] = TOKEN_CONTROL;
        }
    }
    out.string("tokenizer.ggml.model", "gpt2");
    out.string("tokenizer.ggml.pre", pre_override.unwrap_or(default_pre));
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    out.set(
        "tokenizer.ggml.merges",
        inference_tensor::quantized::gguf_file::Value::Array(
            merges
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    let tokenizer_json = read_json(dir, "tokenizer.json")?;
    SpecialVocab::load(dir, tokenizer_json.as_ref(), false, None)?.write(out)?;
    if let Some(bos) = bos_override {
        out.u32("tokenizer.ggml.bos_token_id", bos)?;
    }
    Ok(())
}

/// Mamba vocabulary: prefers `tokenizer.json` (GPT-2 BPE) before `tokenizer.model` (SentencePiece),
/// rounding vocabulary size up to a multiple of `pad_multiple`.
pub(super) fn write_mamba_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    pad_multiple: usize,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let padded = vocab_size.map(|v| v.div_ceil(pad_multiple) * pad_multiple);
    if dir.join("tokenizer.json").is_file() {
        write_bpe_vocab_opt(dir, padded, 1, pre_override, out)
    } else {
        write_sentencepiece_vocab(dir, padded, out)
    }
}

/// Jamba vocabulary: SentencePiece (`tokenizer.model`) if present, otherwise HuggingFace BPE
/// formatted as `llama` with `add_space_prefix = false`.
pub(super) fn write_jamba_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    if dir.join("tokenizer.model").is_file() {
        return write_sentencepiece_vocab(dir, vocab_size, out);
    }
    write_bpe_vocab_opt(dir, vocab_size, 1, pre_override, out)?;
    out.bool("tokenizer.ggml.add_space_prefix", false);
    Ok(())
}

const RWKV_VOCAB_FILE: &str = "rwkv_vocab_v20230424.txt";
const RWKV_EOT_ID: u32 = 261;
const RWKV_WORLD_DEFAULT_TEMPLATE: &str = concat!(
    "{%- if not add_generation_prompt is defined -%}\n",
    "    {%- set add_generation_prompt = true -%}\n",
    "{%- endif -%}\n",
    "{%- set ns = namespace(system_prompt='') -%}\n",
    "{%- for message in messages -%}\n",
    "    {%- if message['role'] == 'system' -%}\n",
    "        {%- set ns.system_prompt = message['content'] -%}\n",
    "    {%- endif -%}\n",
    "{%- endfor -%}\n",
    "{{bos_token}}\n",
    "{%- if ns.system_prompt != '' -%}\n",
    "{{- 'System: ' + ns.system_prompt + '\\n\\n' -}}\n",
    "{%- endif -%}\n",
    "{%- for message in messages -%}\n",
    "    {%- if message['role'] == 'user' -%}\n",
    "        {{- 'User: ' + message['content']|trim + '\\n\\n' -}}\n",
    "    {%- endif -%}\n",
    "    {%- if message['role'] == 'assistant' and message['content'] is  not none -%}\n",
    "        {%- set content = message['content'] -%}\n",
    "        {%- if '</think>' in content -%}\n",
    "            {%- set content = content.split('</think>')[-1] -%}\n",
    "        {%- endif -%}\n",
    "        {{- 'Assistant: ' + content|trim + '\\n\\n' -}}\n",
    "    {%- endif -%}\n",
    "{%- endfor -%}\n",
    "{%- if add_generation_prompt -%}\n",
    "    {{- 'Assistant:' -}}\n",
    "    {%- if enable_thinking is defined and enable_thinking is false %}\n",
    "        {{- ' <think>\\n</think>' }}\n",
    "    {%- endif %}\n",
    "    {%- if enable_thinking is defined and enable_thinking is true %}\n",
    "        {{- ' <think>' }}\n",
    "    {%- endif %}\n",
    "{%- endif -%}",
);

/// RWKV World vocabulary matching llama.cpp's `_set_vocab_rwkv_world`: parses `rwkv_vocab_v20230424.txt`
/// (with `<s>` at index 0 and Python `repr(bytes)[2:-1]` escaping) and sets RWKV special tokens + template.
pub(super) fn write_rwkv_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let vocab_path = dir.join(RWKV_VOCAB_FILE);
    let text = std::fs::read_to_string(&vocab_path)
        .with_context(|| format!("reading {}", vocab_path.display()))?;
    let vocab_size = vocab_size.unwrap_or(65_536);

    let mut tokens = vec!["<s>".to_string()];
    let mut types = vec![TOKEN_CONTROL];
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let first_space = line
            .find(' ')
            .with_context(|| format!("malformed RWKV vocab line `{line}`"))?;
        let last_space = line
            .rfind(' ')
            .filter(|&pos| pos > first_space)
            .with_context(|| format!("malformed RWKV vocab line `{line}`"))?;
        let literal = &line[first_space + 1..last_space];
        let expected_len: usize = line[last_space + 1..].trim().parse()?;
        let bytes = parse_python_token_literal(literal)?;
        anyhow::ensure!(
            bytes.len() == expected_len,
            "RWKV vocab token `{literal}` decoded to {} bytes, expected {expected_len}",
            bytes.len()
        );
        tokens.push(python_bytes_repr_inner(&bytes));
        types.push(TOKEN_NORMAL);
    }
    anyhow::ensure!(
        tokens.len() <= vocab_size,
        "RWKV vocab has {} tokens, exceeding vocab_size {vocab_size}",
        tokens.len()
    );
    for i in tokens.len()..vocab_size {
        tokens.push(format!("[PAD{i}]"));
        types.push(TOKEN_UNUSED);
    }

    out.string("tokenizer.ggml.model", "rwkv");
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    let tokenizer_json = read_json(dir, "tokenizer.json")?;
    let mut special = SpecialVocab::load(dir, tokenizer_json.as_ref(), false, None)?;
    if special.chat_template.is_none() {
        special.chat_template = Some(ChatTemplate::One(RWKV_WORLD_DEFAULT_TEMPLATE.to_string()));
    }
    special.force_id("eot", RWKV_EOT_ID);
    special.force_id("bos", 0);
    special.force_id("eos", 0);
    special.write(out)
}

fn parse_python_token_literal(lit: &str) -> Result<Vec<u8>> {
    let (is_bytes, rest) = if let Some(r) = lit.strip_prefix('b') {
        (true, r)
    } else {
        (false, lit)
    };
    let quote = rest
        .chars()
        .next()
        .filter(|&c| c == '\'' || c == '"')
        .with_context(|| format!("expected quoted Python literal, got `{lit}`"))?;
    let inner = rest
        .strip_prefix(quote)
        .and_then(|s| s.strip_suffix(quote))
        .with_context(|| format!("unterminated Python literal `{lit}`"))?;
    let mut out = Vec::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            if is_bytes {
                out.push(u8::try_from(u32::from(c)).context("non-ASCII char in bytes literal")?);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
            continue;
        }
        let esc = chars
            .next()
            .context("dangling backslash in Python literal")?;
        match esc {
            '\\' => out.push(b'\\'),
            '\'' => out.push(b'\''),
            '"' => out.push(b'"'),
            'a' => out.push(0x07),
            'b' => out.push(0x08),
            'f' => out.push(0x0c),
            'n' => out.push(b'\n'),
            'r' => out.push(b'\r'),
            't' => out.push(b'\t'),
            'v' => out.push(0x0b),
            'x' => {
                let h1 = chars.next().context("truncated \\x escape")?;
                let h2 = chars.next().context("truncated \\x escape")?;
                let byte = u8::from_str_radix(&format!("{h1}{h2}"), 16)?;
                if is_bytes {
                    out.push(byte);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(char::from(byte).encode_utf8(&mut buf).as_bytes());
                }
            }
            'u' | 'U' => {
                let digits = if esc == 'u' { 4 } else { 8 };
                let mut hex = String::with_capacity(digits);
                for _ in 0..digits {
                    hex.push(chars.next().context("truncated unicode escape")?);
                }
                let cp = u32::from_str_radix(&hex, 16)?;
                let ch = char::from_u32(cp).context("invalid unicode codepoint")?;
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
            '0'..='7' => {
                let mut oct = String::new();
                oct.push(esc);
                let mut peek = chars.clone();
                for _ in 0..2 {
                    if let Some(d @ '0'..='7') = peek.next() {
                        oct.push(d);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let byte = u8::from_str_radix(&oct, 8)?;
                if is_bytes {
                    out.push(byte);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(char::from(byte).encode_utf8(&mut buf).as_bytes());
                }
            }
            other => {
                out.push(b'\\');
                let mut buf = [0u8; 4];
                out.extend_from_slice(other.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    Ok(out)
}

// Formats `bytes` identically to Python's `repr(bytes)[2:-1]`.
fn python_bytes_repr_inner(bytes: &[u8]) -> String {
    let use_double_quote = bytes.contains(&b'\'') && !bytes.contains(&b'"');
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\'' if !use_double_quote => out.push_str("\\'"),
            0x20..=0x7e => out.push(char::from(b)),
            _ => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\x{b:02x}");
            }
        }
    }
    out
}

/// Inkling 2 vocabulary: GPT-2 BPE truncated to `unpadded_vocab_size`, with `eos`/`eot` set
/// from `eos_token_id` and `add_bos_token = false`.
pub(super) fn write_inkling2_vocab(
    dir: &Path,
    unpadded_vocab_size: usize,
    eos_token_id: u32,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let tokenizer =
        tokenizer_from_file(&dir.join("tokenizer.json")).context("reading tokenizer.json")?;
    let mut reverse = tokenizer
        .get_vocab(true)
        .into_iter()
        .map(|(token, id)| (id as usize, token))
        .collect::<HashMap<_, _>>();
    let json = read_json(dir, "tokenizer.json")?.context("no tokenizer.json")?;
    let mut added_by_id: HashMap<usize, Json> = json
        .get("added_tokens")
        .and_then(Json::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|t| Some((usize::try_from(t.get("id")?.as_u64()?).ok()?, t)))
        .collect();
    if let Some(cfg) = read_json(dir, "tokenizer_config.json")?
        && let Some(Json::Object(decoder)) = cfg.get("added_tokens_decoder")
    {
        for (id_str, entry) in decoder {
            let Ok(id) = id_str.parse::<usize>() else {
                continue;
            };
            if let Some(content) = entry.get("content").and_then(Json::as_str) {
                reverse.entry(id).or_insert_with(|| content.to_string());
            }
            added_by_id.insert(id, entry.clone());
        }
    }
    let mut tokens = Vec::with_capacity(unpadded_vocab_size);
    let mut types = Vec::with_capacity(unpadded_vocab_size);
    for id in 0..unpadded_vocab_size {
        let Some(token) = reverse.get(&id) else {
            tokens.push(format!("[PAD{id}]"));
            types.push(TOKEN_UNUSED);
            continue;
        };
        let Some(entry) = added_by_id.get(&id) else {
            tokens.push(token.clone());
            types.push(TOKEN_NORMAL);
            continue;
        };
        let special = entry
            .get("special")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let token_type = if special || looks_special(token) {
            TOKEN_CONTROL
        } else {
            TOKEN_USER_DEFINED
        };
        tokens.push(token.clone());
        types.push(token_type);
    }
    let pre = match pre_override {
        Some(name) => name.to_string(),
        None => pre_tokenizer(&tokenizer)?
            .1
            .unwrap_or("inkling2")
            .to_string(),
    };
    out.string("tokenizer.ggml.model", "gpt2");
    out.string("tokenizer.ggml.pre", pre);
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    let mut special = SpecialVocab::load(dir, Some(&json), true, None)?;
    if special.merges.is_empty() {
        out.set(
            "tokenizer.ggml.merges",
            inference_tensor::quantized::gguf_file::Value::Array(Vec::new()),
        );
    }
    special.force_id("eos", eos_token_id);
    special.force_id("eot", eos_token_id);
    special.set_add("bos", false);
    special.write(out)
}

pub(super) fn write_bpe_vocab_opt(
    dir: &Path,
    vocab_size: Option<usize>,
    pad_multiple: usize,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    write_bpe_vocab_with_extra_specials(dir, vocab_size, pad_multiple, pre_override, &[], out)
}

struct BaseVocab {
    tokens: Vec<String>,
    types: Vec<i32>,
    pre: String,
    json: Option<Json>,
}

fn collect_hf_vocab_base(
    dir: &Path,
    vocab_size: Option<usize>,
    pad_multiple: usize,
    pre_override: Option<&str>,
) -> Result<BaseVocab> {
    let json_path = dir.join("tokenizer.json");
    if !json_path.is_file() {
        return collect_vocab_txt_base(dir, vocab_size, pad_multiple, pre_override);
    }
    let tokenizer = tokenizer_from_file(&json_path).context("reading tokenizer.json")?;
    let mut reverse = tokenizer
        .get_vocab(true)
        .into_iter()
        .map(|(token, id)| (id as usize, token))
        .collect::<HashMap<_, _>>();
    let json = read_json(dir, "tokenizer.json")?.context("no tokenizer.json")?;
    let added = json
        .get("added_tokens")
        .and_then(Json::as_array)
        .cloned()
        .unwrap_or_default();
    let mut added_by_id: HashMap<usize, Json> = added
        .into_iter()
        .filter_map(|t| Some((usize::try_from(t.get("id")?.as_u64()?).ok()?, t)))
        .collect();
    // transformers' AutoTokenizer overlays tokenizer_config.json's added_tokens_decoder on top of tokenizer.json.
    if let Some(cfg) = read_json(dir, "tokenizer_config.json")?
        && let Some(Json::Object(decoder)) = cfg.get("added_tokens_decoder")
    {
        for (id_str, entry) in decoder {
            let Ok(id) = id_str.parse::<usize>() else {
                continue;
            };
            if let Some(content) = entry.get("content").and_then(Json::as_str) {
                reverse.entry(id).or_insert_with(|| content.to_string());
            }
            added_by_id.insert(id, entry.clone());
        }
    }
    let vocab_size = vocab_size.unwrap_or(reverse.len());
    let vocab_size = vocab_size.div_ceil(pad_multiple) * pad_multiple;
    let largest = reverse.keys().copied().max().unwrap_or(0);
    anyhow::ensure!(
        largest < vocab_size,
        "the tokenizer's token {largest} lies past the vocabulary of {vocab_size}"
    );
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut types = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size {
        let Some(token) = reverse.get(&id) else {
            tokens.push(format!("[PAD{id}]"));
            types.push(TOKEN_UNUSED);
            continue;
        };
        let mut token = token.clone();
        let Some(entry) = added_by_id.get(&id) else {
            tokens.push(token);
            types.push(TOKEN_NORMAL);
            continue;
        };
        let flag = |key: &str| entry.get(key).and_then(Json::as_bool).unwrap_or(false);
        if !flag("normalized") && tokenizer.token_to_id(&token).is_some() {
            let ids = tokenizer
                .encode(token.as_str(), false)
                .map_err(anyhow::Error::msg)?
                .get_ids()
                .to_vec();
            token = tokenizer.decode(&ids, false).map_err(anyhow::Error::msg)?;
        }
        if flag("special") || looks_special(&token) {
            types.push(TOKEN_CONTROL);
        } else {
            token = token.replace(WORD_MARKER, " ");
            types.push(TOKEN_USER_DEFINED);
        }
        tokens.push(token);
    }
    let pre = match pre_override {
        Some(pre) => pre.to_string(),
        None => match pre_tokenizer(&tokenizer)? {
            (_, Some(name)) => name.to_string(),
            (hash, None) => anyhow::bail!(
                "llama.cpp knows no pre-tokenizer for this tokenizer (probe hash {hash}); name one with \
                 `--tokenizer-pre`"
            ),
        },
    };
    Ok(BaseVocab {
        tokens,
        types,
        pre,
        json: Some(json),
    })
}

fn collect_vocab_txt_base(
    dir: &Path,
    vocab_size: Option<usize>,
    pad_multiple: usize,
    pre_override: Option<&str>,
) -> Result<BaseVocab> {
    let vocab_path = dir.join("vocab.txt");
    let text = std::fs::read_to_string(&vocab_path)
        .with_context(|| format!("reading {}", vocab_path.display()))?;
    let mut reverse: HashMap<usize, String> = HashMap::new();
    let mut name_to_id: HashMap<String, usize> = HashMap::new();
    for (id, line) in text.lines().enumerate() {
        let tok = line.trim_end_matches('\r').to_string();
        name_to_id.insert(tok.clone(), id);
        reverse.insert(id, tok);
    }
    let mut special_ids: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut added_by_id: HashMap<usize, Json> = HashMap::new();
    for file in ["special_tokens_map.json", "tokenizer_config.json"] {
        if let Some(cfg) = read_json(dir, file)? {
            if let Some(Json::Object(decoder)) = cfg.get("added_tokens_decoder") {
                for (id_str, entry) in decoder {
                    let Ok(id) = id_str.parse::<usize>() else {
                        continue;
                    };
                    if let Some(content) = entry.get("content").and_then(Json::as_str) {
                        reverse.entry(id).or_insert_with(|| content.to_string());
                        name_to_id.entry(content.to_string()).or_insert(id);
                    }
                    added_by_id.insert(id, entry.clone());
                }
            }
            for key in [
                "bos_token",
                "eos_token",
                "unk_token",
                "sep_token",
                "pad_token",
                "cls_token",
                "mask_token",
            ] {
                if let Some(tok) = cfg.get(key).and_then(token_text)
                    && let Some(&id) = name_to_id.get(tok)
                {
                    special_ids.insert(id);
                }
            }
        }
    }
    let vocab_size = vocab_size.unwrap_or(reverse.len());
    let vocab_size = vocab_size.div_ceil(pad_multiple) * pad_multiple;
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut types = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size {
        let Some(token) = reverse.get(&id) else {
            tokens.push(format!("[PAD{id}]"));
            types.push(TOKEN_UNUSED);
            continue;
        };
        let toktype = if let Some(entry) = added_by_id.get(&id) {
            if entry
                .get("special")
                .and_then(Json::as_bool)
                .unwrap_or(false)
                || looks_special(token)
            {
                TOKEN_CONTROL
            } else {
                TOKEN_USER_DEFINED
            }
        } else if special_ids.contains(&id) {
            TOKEN_CONTROL
        } else {
            TOKEN_NORMAL
        };
        tokens.push(token.clone());
        types.push(toktype);
    }
    Ok(BaseVocab {
        tokens,
        types,
        pre: pre_override.unwrap_or("default").to_string(),
        json: None,
    })
}

fn write_bpe_vocab_with_extra_specials(
    dir: &Path,
    vocab_size: Option<usize>,
    pad_multiple: usize,
    pre_override: Option<&str>,
    extra_specials: &[(&str, u32)],
    out: &mut MetadataWriter,
) -> Result<()> {
    let base = collect_hf_vocab_base(dir, vocab_size, pad_multiple, pre_override)?;
    out.string("tokenizer.ggml.model", "gpt2");
    out.string("tokenizer.ggml.pre", base.pre);
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            base.tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            base.types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    let mut special_vocab = SpecialVocab::load(dir, base.json.as_ref(), true, None)?;
    for &(typ, id) in extra_specials {
        if !special_vocab.ids.iter().any(|(t, _)| t == typ) {
            special_vocab.ids.push((typ.to_string(), id));
        }
    }
    special_vocab.write(out)
}

/// GLM-4's vocabulary, under the names ChatGLM's converter gives its special tokens.
pub(super) fn write_chatglm_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    anyhow::ensure!(
        dir.join("tokenizer.json").is_file(),
        "ChatGLM converts with a `tokenizer.json`, which its repository does not have"
    );
    let named = |token| find_added_token(dir, token);
    let end = named("<|endoftext|>")?;
    let specials = [("eos", end), ("eot", named("<|user|>")?), ("unk", end)];
    write_bpe_vocab_with_extra_specials(dir, vocab_size, 1, pre_override, &specials, out)
}

fn find_added_token(dir: &Path, token: &str) -> Result<u32> {
    let json = read_json(dir, "tokenizer.json")?.context("no tokenizer.json")?;
    let added = json.get("added_tokens").and_then(Json::as_array);
    let mut added = added.into_iter().flatten();
    let entry = added.find(|entry| entry.get("content").and_then(Json::as_str) == Some(token));
    let id = entry.and_then(|entry| entry.get("id")?.as_u64());
    let id = id.with_context(|| format!("the tokenizer has no `{token}`"))?;
    Ok(u32::try_from(id)?)
}

/// XVERSE's vocabulary: SentencePiece's kind, with neither its scores nor the merges of `tokenizer.json`.
pub(super) fn write_xverse_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    out: &mut MetadataWriter,
) -> Result<()> {
    use inference_tensor::quantized::gguf_file::Value;

    let base = collect_hf_vocab_base(dir, vocab_size, 1, Some("default"))?;
    let named = base.tokens.into_iter().zip(base.types);
    let (tokens, types): (Vec<_>, Vec<_>) = named
        .map(|(token, kind)| match &*token {
            // as Python writes the byte
            "\0" => (r"<b'\x00'>".to_string(), TOKEN_BYTE),
            byte if byte.len() == 6 && byte.starts_with("<0x") && byte.ends_with('>') => {
                (token, TOKEN_BYTE)
            }
            _ => (token, kind),
        })
        .unzip();
    let count = tokens.len();
    out.string("tokenizer.ggml.model", "llama");
    out.string("tokenizer.ggml.pre", base.pre);
    out.string_array("tokenizer.ggml.tokens", &tokens);
    let types = types.into_iter().map(Value::I32).collect();
    out.set("tokenizer.ggml.token_type", Value::Array(types));
    SpecialVocab::load(dir, base.json.as_ref(), false, Some(count))?.write(out)
}

/// WordPiece (`bert`) vocabulary as `BertModel.set_vocab` writes it: `token_type_count`, phantom-space
/// transformation on non-control tokens, `model = "bert"`, and `SpecialVocab` without merges.
pub(super) fn write_wordpiece_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    type_vocab_size: usize,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let base = collect_hf_vocab_base(dir, vocab_size, 1, pre_override)?;
    let n_vocab = base.tokens.len();
    out.u32("tokenizer.ggml.token_type_count", type_vocab_size)?;
    let tokens = base
        .tokens
        .into_iter()
        .zip(base.types.iter().copied())
        .map(|(tok, toktype)| {
            if toktype == TOKEN_CONTROL {
                tok
            } else if let Some(rest) = tok.strip_prefix("##") {
                rest.to_string()
            } else {
                format!("{WORD_MARKER}{tok}")
            }
        })
        .collect::<Vec<_>>();
    out.string("tokenizer.ggml.model", "bert");
    out.string("tokenizer.ggml.pre", base.pre);
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            base.types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    SpecialVocab::load(dir, base.json.as_ref(), false, Some(n_vocab))?.write(out)
}

/// Whitespace (`whitespace`) vocabulary as `TextModel._set_vocab_whitespace` writes it (used by Jina v2
/// checkpoints whose `RobertaTokenizer` uses a `Whitespace` pre-tokenizer).
pub(super) fn write_whitespace_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    out: &mut MetadataWriter,
) -> Result<()> {
    // Pinned to "whitespace" rather than hash-detected because its probe hash collides with jina-v1-en.
    let base = collect_hf_vocab_base(dir, vocab_size, 1, Some("whitespace"))?;
    out.string("tokenizer.ggml.model", "whitespace");
    out.string("tokenizer.ggml.pre", "whitespace");
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            base.tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            base.types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    SpecialVocab::load(dir, base.json.as_ref(), true, None)?.write(out)
}

/// ModernBERT / mmBERT vocabulary (`ModernBertModel.set_vocab` + `get_vocab_base`): sets `add_bos/eos/sep = true`,
/// normalizes pure-space `USER_DEFINED` tokens to `WORD_MARKER` runs on `mmbert`, then writes GPT-2 BPE.
pub(super) fn write_modernbert_vocab(
    dir: &Path,
    vocab_size: Option<usize>,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    out.bool("tokenizer.ggml.add_bos_token", true);
    out.bool("tokenizer.ggml.add_eos_token", true);
    out.bool("tokenizer.ggml.add_sep_token", true);
    let mut base = collect_hf_vocab_base(dir, vocab_size, 1, pre_override)?;
    if base.pre == "mmbert" {
        for (tok, toktype) in base.tokens.iter_mut().zip(base.types.iter_mut()) {
            if *toktype == TOKEN_USER_DEFINED && !tok.is_empty() && tok.bytes().all(|b| b == b' ') {
                *tok = WORD_MARKER.repeat(tok.len());
                *toktype = TOKEN_NORMAL;
            }
        }
    }
    out.string("tokenizer.ggml.model", "gpt2");
    out.string("tokenizer.ggml.pre", base.pre);
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            base.tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            base.types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    SpecialVocab::load(dir, base.json.as_ref(), true, None)?.write(out)
}

const NOMIC_MOE_MASK_ID: usize = 250_001;

/// XLM-RoBERTa / Jina v3 / Nomic MoE SentencePiece Unigram (`t5`) vocabulary (`BertModel._xlmroberta_set_vocab`):
/// parses `sentencepiece.bpe.model` (with XLM-R realignment and `NormalizerSpec`) or falls back to a Unigram
/// `tokenizer.json` with base64-encoded `precompiled_charsmap`.
pub(super) fn write_xlmroberta_vocab(
    dir: &Path,
    hparams_vocab_size: Option<usize>,
    type_vocab_size: usize,
    is_nomic_moe: bool,
    out: &mut MetadataWriter,
) -> Result<()> {
    let spm_path = dir.join("sentencepiece.bpe.model");
    let (tokens, scores, types, add_prefix, remove_whitespaces, precompiled_charsmap, tok_json) =
        if spm_path.is_file() {
            let model_bytes = std::fs::read(&spm_path)
                .with_context(|| format!("reading {}", spm_path.display()))?;
            let spm = parse_sentencepiece_model(&model_bytes)?;
            anyhow::ensure!(
                spm.model_type == 1,
                "expected SentencePiece UNIGRAM model (type 1), got {}",
                spm.model_type
            );
            let vocab_size = hparams_vocab_size.unwrap_or(0).max(spm.pieces.len());
            let mut tokens: Vec<String> = (0..vocab_size).map(|i| format!("[PAD{i}]")).collect();
            let mut scores = vec![SPM_PAD_SCORE; vocab_size];
            let mut types = vec![TOKEN_UNUSED; vocab_size];
            for (id, piece) in spm.pieces.into_iter().take(vocab_size).enumerate() {
                let toktype = match piece.kind {
                    TOKEN_UNKNOWN => TOKEN_UNKNOWN,
                    TOKEN_CONTROL => TOKEN_CONTROL,
                    TOKEN_UNUSED => TOKEN_UNUSED,
                    TOKEN_BYTE => TOKEN_BYTE,
                    _ => TOKEN_NORMAL,
                };
                tokens[id] = piece.text;
                scores[id] = piece.score;
                types[id] = toktype;
            }
            // XLM-R fairseq realignment: `["<s>", "<pad>", "</s>", "<unk>"] + pieces[3..-1]`.
            let tail_end = vocab_size.saturating_sub(1);
            let tail_start = 3.min(tail_end);
            let mut realigned_tokens = Vec::with_capacity(vocab_size);
            realigned_tokens.extend(["<s>", "<pad>", "</s>", "<unk>"].map(str::to_string));
            realigned_tokens.extend_from_slice(&tokens[tail_start..tail_end]);
            let mut realigned_scores = Vec::with_capacity(vocab_size);
            realigned_scores.extend([0.0f32, 0.0, 0.0, 0.0]);
            realigned_scores.extend_from_slice(&scores[tail_start..tail_end]);
            let mut realigned_types = Vec::with_capacity(vocab_size);
            realigned_types.extend([TOKEN_CONTROL, TOKEN_CONTROL, TOKEN_CONTROL, TOKEN_UNKNOWN]);
            realigned_types.extend_from_slice(&types[tail_start..tail_end]);

            if is_nomic_moe && realigned_tokens.len() > NOMIC_MOE_MASK_ID {
                realigned_tokens[NOMIC_MOE_MASK_ID] = "<mask>".to_string();
                realigned_scores[NOMIC_MOE_MASK_ID] = 0.0;
                realigned_types[NOMIC_MOE_MASK_ID] = TOKEN_CONTROL;
            }
            let tok_json = read_json(dir, "tokenizer.json")?;
            (
                realigned_tokens,
                realigned_scores,
                realigned_types,
                spm.add_dummy_prefix,
                spm.remove_extra_whitespaces,
                spm.precompiled_charsmap,
                tok_json,
            )
        } else {
            let json = read_json(dir, "tokenizer.json")?.context(
                "XLM-R vocabulary requires `sentencepiece.bpe.model` or `tokenizer.json`",
            )?;
            let cfg = read_json(dir, "tokenizer_config.json")?;
            let special_map = read_json(dir, "special_tokens_map.json")?;
            let vocab_arr = json
                .get("model")
                .and_then(|m| m.get("vocab"))
                .and_then(Json::as_array)
                .context("Unigram `tokenizer.json` has no `model.vocab` array")?;
            let base_size = vocab_arr.len();
            let vocab_size = hparams_vocab_size.unwrap_or(0).max(base_size);

            let mut added_by_text: HashMap<String, usize> = HashMap::new();
            let mut added_ids: std::collections::HashSet<usize> = std::collections::HashSet::new();
            let mut special_ids: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            if let Some(arr) = json.get("added_tokens").and_then(Json::as_array) {
                for entry in arr {
                    if let (Some(content), Some(id)) = (
                        entry.get("content").and_then(Json::as_str),
                        entry
                            .get("id")
                            .and_then(Json::as_u64)
                            .and_then(|v| usize::try_from(v).ok()),
                    ) {
                        added_by_text.insert(content.to_string(), id);
                        added_ids.insert(id);
                        if entry
                            .get("special")
                            .and_then(Json::as_bool)
                            .unwrap_or(false)
                        {
                            special_ids.insert(id);
                        }
                    }
                }
            }
            let mut name_to_id: HashMap<String, usize> = vocab_arr
                .iter()
                .enumerate()
                .filter_map(|(i, item)| Some((item.get(0)?.as_str()?.to_string(), i)))
                .collect();
            for (k, &v) in &added_by_text {
                name_to_id.insert(k.clone(), v);
            }
            for src in [special_map.as_ref(), cfg.as_ref()].into_iter().flatten() {
                for key in [
                    "bos_token",
                    "eos_token",
                    "unk_token",
                    "sep_token",
                    "pad_token",
                    "cls_token",
                    "mask_token",
                ] {
                    if let Some(tok) = src.get(key).and_then(token_text)
                        && let Some(&id) = name_to_id.get(tok)
                    {
                        special_ids.insert(id);
                    }
                }
                if let Some(arr) = src
                    .get("additional_special_tokens")
                    .and_then(Json::as_array)
                {
                    for item in arr {
                        if let Some(tok) = token_text(item)
                            && let Some(&id) = name_to_id.get(tok)
                        {
                            special_ids.insert(id);
                        }
                    }
                }
            }

            let unk_default = json
                .get("model")
                .and_then(|m| m.get("unk_id"))
                .and_then(Json::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(3);
            let unk_id = cfg
                .as_ref()
                .and_then(|c| c.get("unk_token"))
                .and_then(token_text)
                .and_then(|t| added_by_text.get(t).copied())
                .unwrap_or(unk_default);

            let mut tokens: Vec<String> = (0..vocab_size).map(|i| format!("[PAD{i}]")).collect();
            let mut scores = vec![SPM_PAD_SCORE; vocab_size];
            let mut types = vec![TOKEN_UNUSED; vocab_size];
            for (id, entry) in vocab_arr.iter().enumerate() {
                let Some(piece) = entry.get(0).and_then(Json::as_str) else {
                    continue;
                };
                #[allow(clippy::cast_possible_truncation)]
                let score = entry.get(1).and_then(Json::as_f64).unwrap_or(0.0) as f32;
                let toktype = if id == unk_id {
                    TOKEN_UNKNOWN
                } else if special_ids.contains(&id) {
                    TOKEN_CONTROL
                } else if added_ids.contains(&id) {
                    TOKEN_USER_DEFINED
                } else {
                    TOKEN_NORMAL
                };
                tokens[id] = piece.to_string();
                scores[id] = score;
                types[id] = toktype;
            }

            let add_prefix = cfg
                .as_ref()
                .and_then(|c| c.get("add_prefix_space"))
                .and_then(Json::as_bool)
                .unwrap_or(true);
            let remove_whitespaces = cfg
                .as_ref()
                .and_then(|c| c.get("clean_up_tokenization_spaces"))
                .and_then(Json::as_bool)
                .unwrap_or(true);
            let precompiled_b64 = json
                .get("normalizer")
                .and_then(|n| {
                    n.get("precompiled_charsmap")
                        .and_then(Json::as_str)
                        .or_else(|| {
                            n.get("normalizers")
                                .and_then(Json::as_array)?
                                .iter()
                                .find_map(|sub| {
                                    sub.get("precompiled_charsmap").and_then(Json::as_str)
                                })
                        })
                })
                .unwrap_or("");
            let precompiled_charsmap = if precompiled_b64.is_empty() {
                Vec::new()
            } else {
                decode_base64(precompiled_b64)?
            };
            (
                tokens,
                scores,
                types,
                add_prefix,
                remove_whitespaces,
                precompiled_charsmap,
                Some(json),
            )
        };

    let n_vocab = tokens.len();
    out.string("tokenizer.ggml.model", "t5");
    out.string("tokenizer.ggml.pre", "default");
    out.set(
        "tokenizer.ggml.tokens",
        inference_tensor::quantized::gguf_file::Value::Array(
            tokens
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::String)
                .collect(),
        ),
    );
    out.f32_array("tokenizer.ggml.scores", &scores);
    out.set(
        "tokenizer.ggml.token_type",
        inference_tensor::quantized::gguf_file::Value::Array(
            types
                .into_iter()
                .map(inference_tensor::quantized::gguf_file::Value::I32)
                .collect(),
        ),
    );
    out.bool("tokenizer.ggml.add_space_prefix", add_prefix);
    out.u32("tokenizer.ggml.token_type_count", type_vocab_size)?;
    out.bool(
        "tokenizer.ggml.remove_extra_whitespaces",
        remove_whitespaces,
    );
    if !precompiled_charsmap.is_empty() {
        out.u8_array("tokenizer.ggml.precompiled_charsmap", &precompiled_charsmap);
    }
    SpecialVocab::load(dir, tok_json.as_ref(), false, Some(n_vocab))?.write(out)
}

/// gguf-py's `SpecialVocab` with optional merges and vocab size bound.
#[derive(Default)]
struct SpecialVocab {
    load_merges: bool,
    n_vocab: Option<usize>,
    merges: Vec<String>,
    // insertion-ordered, as the Python dicts are
    ids: Vec<(String, u32)>,
    add: Vec<(String, bool)>,
    chat_template: Option<ChatTemplate>,
    normalizer_nfc: Option<bool>,
    normalizer_lowercase: Option<bool>,
    normalizer_strip_accents: Option<bool>,
    clean_spaces: Option<bool>,
    metaspace_prepend_scheme: Option<String>,
    types: Vec<String>,
}

enum ChatTemplate {
    One(String),
    Named(Vec<(String, String)>),
}

impl SpecialVocab {
    fn load(
        dir: &Path,
        tokenizer: Option<&Json>,
        load_merges: bool,
        n_vocab: Option<usize>,
    ) -> Result<Self> {
        let mut vocab = Self {
            load_merges,
            n_vocab,
            types: SPECIAL_TOKEN_TYPES.iter().map(|t| t.to_string()).collect(),
            ..Self::default()
        };
        vocab.load_tokenizer(dir, tokenizer)?;
        vocab.load_config(dir)?;
        if vocab.load_merges && vocab.merges.is_empty() {
            vocab.load_merges_txt(dir)?;
        }
        Ok(vocab)
    }

    fn load_merges_txt(&mut self, dir: &Path) -> Result<()> {
        let path = dir.join("merges.txt");
        if !path.is_file() {
            return Ok(());
        }
        let text = std::fs::read_to_string(&path)?;
        let mut lines = text.lines();
        if let Some(first) = lines.next()
            && !first.trim().starts_with('#')
        {
            let parts = first.split_whitespace().collect::<Vec<_>>();
            if parts.len() == 2 {
                self.merges.push(format!("{} {}", parts[0], parts[1]));
            }
        }
        for line in lines {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let parts = line.split_whitespace().collect::<Vec<_>>();
            if parts.len() == 2 {
                self.merges.push(format!("{} {}", parts[0], parts[1]));
            }
        }
        Ok(())
    }

    fn set_add(&mut self, typ: &str, value: bool) {
        match self.add.iter_mut().find(|(t, _)| t == typ) {
            Some((_, held)) => *held = value,
            None => self.add.push((typ.to_string(), value)),
        }
    }

    fn add_default(&mut self, typ: &str, value: bool) {
        if !self.add.iter().any(|(t, _)| t == typ) {
            self.add.push((typ.to_string(), value));
        }
    }

    fn force_id(&mut self, typ: &str, id: u32) {
        match self.ids.iter_mut().find(|(t, _)| t == typ) {
            Some((_, held)) => *held = id,
            None => self.ids.push((typ.to_string(), id)),
        }
    }

    fn set_id(&mut self, typ: &str, id: Option<&Json>) -> Result<()> {
        let Some(id) = id.and_then(Json::as_i64) else {
            return Ok(());
        };
        anyhow::ensure!(id >= 0, "invalid value for special token type {typ}: {id}");
        let id = u32::try_from(id)?;
        if let Some(limit) = self.n_vocab
            && (id as usize) >= limit
        {
            return Ok(());
        }
        if !self.ids.iter().any(|(t, _)| t == typ) {
            self.ids.push((typ.to_string(), id));
        }
        Ok(())
    }

    fn parse_normalizer(&mut self, normalizer: &Json) {
        match normalizer.get("type").and_then(Json::as_str) {
            Some("Lowercase") => self.normalizer_lowercase = Some(true),
            Some("NFC") => self.normalizer_nfc = Some(true),
            Some("StripAccents") => self.normalizer_strip_accents = Some(true),
            Some("BertNormalizer") => {
                if let Some(v) = normalizer.get("lowercase").and_then(Json::as_bool) {
                    self.normalizer_lowercase = Some(v);
                }
                if let Some(v) = normalizer.get("strip_accents").and_then(Json::as_bool) {
                    self.normalizer_strip_accents = Some(v);
                }
            }
            Some("Sequence") => {
                for inner in normalizer
                    .get("normalizers")
                    .and_then(Json::as_array)
                    .into_iter()
                    .flatten()
                {
                    self.parse_normalizer(inner);
                }
            }
            _ => {}
        }
    }

    fn parse_pre_tokenizer(&mut self, pre: &Json) {
        match pre.get("type").and_then(Json::as_str) {
            Some("Metaspace") => {
                if let Some(scheme) = pre.get("prepend_scheme").and_then(Json::as_str) {
                    self.metaspace_prepend_scheme = Some(scheme.to_string());
                }
            }
            Some("Sequence") => {
                for inner in pre
                    .get("pretokenizers")
                    .and_then(Json::as_array)
                    .into_iter()
                    .flatten()
                {
                    self.parse_pre_tokenizer(inner);
                }
            }
            _ => {}
        }
    }

    fn load_merges(&mut self, tokenizer: &Json) -> Result<()> {
        let Some(merges) = tokenizer
            .get("model")
            .and_then(|m| m.get("merges"))
            .and_then(Json::as_array)
            .filter(|m| !m.is_empty())
        else {
            return Ok(());
        };
        self.merges = merges
            .iter()
            .map(|merge| match merge {
                Json::String(pair) => Ok(pair.clone()),
                Json::Array(pair) if pair.len() == 2 => Ok(pair
                    .iter()
                    .map(|half| {
                        half.as_str()
                            .map(|s| s.replace(' ', &MERGE_SPACE.to_string()))
                            .context("a merge half that is not text")
                    })
                    .collect::<Result<Vec<_>>>()?
                    .join(" ")),
                other => anyhow::bail!("unknown tokenizer merges format: {other}"),
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    // `_try_load_from_tokenizer_json`, then `tokenizer_config.json`'s half of it
    #[allow(clippy::too_many_lines)]
    fn load_tokenizer(&mut self, dir: &Path, tokenizer: Option<&Json>) -> Result<()> {
        let added = if let Some(tokenizer) = tokenizer {
            if self.load_merges {
                self.load_merges(tokenizer)?;
            }
            if let Some(normalizer) = tokenizer.get("normalizer").filter(|n| !n.is_null()) {
                self.parse_normalizer(normalizer);
            }
            if let Some(pre) = tokenizer.get("pre_tokenizer").filter(|p| !p.is_null()) {
                self.parse_pre_tokenizer(pre);
            }
            tokenizer
                .get("added_tokens")
                .and_then(Json::as_array)
                .cloned()
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut config = read_json(dir, "tokenizer_config.json")?;
        // the config's token entries as the Python compares them: JSON values, a missing one None
        let entry = |config: &Option<Json>, key: &str| -> Option<Json> {
            config
                .as_ref()
                .and_then(|c| c.get(key))
                .filter(|v| !v.is_null())
                .cloned()
        };
        let has_config = config
            .as_ref()
            .is_some_and(|c| c.as_object().is_some_and(|m| !m.is_empty()));
        if let Some(tokenizer) = tokenizer {
            let mut bos = entry(&config, "bos_token");
            let mut cls = entry(&config, "cls_token");
            let mut eos = entry(&config, "eos_token");
            let mut sep = entry(&config, "sep_token");
            if !truthy(&bos) && truthy(&cls) && has_config {
                bos.clone_from(&cls);
                set_entry(&mut config, "bos_token", bos.clone());
            }
            if !truthy(&eos) && truthy(&sep) && has_config {
                eos.clone_from(&sep);
                set_entry(&mut config, "eos_token", eos.clone());
            }
            if let Some(post) = tokenizer.get("post_processor").filter(|p| !p.is_null()) {
                let processors = post
                    .get("processors")
                    .and_then(Json::as_array)
                    .cloned()
                    .unwrap_or_else(|| vec![post.clone()]);
                for processor in processors {
                    match processor.get("type").and_then(Json::as_str) {
                        Some("ByteLevel") => {
                            self.add_default("bos", false);
                            self.add_default("eos", false);
                        }
                        Some("RobertaProcessing") => {
                            self.set_add("bos", true);
                            self.set_add("eos", true);
                            self.set_add("sep", true);
                            if !truthy(&cls) && has_config {
                                cls = processor
                                    .get("cls")
                                    .and_then(|c| c.get(0))
                                    .cloned()
                                    .or_else(|| bos.clone());
                                set_entry(&mut config, "cls_token", cls.clone());
                            }
                            if !truthy(&sep) && has_config {
                                sep = processor
                                    .get("sep")
                                    .and_then(|c| c.get(0))
                                    .cloned()
                                    .or_else(|| eos.clone());
                                set_entry(&mut config, "sep_token", sep.clone());
                            }
                        }
                        Some("TemplateProcessing") => self.template_processing(
                            &processor,
                            &mut config,
                            has_config,
                            (&mut bos, &mut cls, &mut eos, &sep),
                        ),
                        _ => {}
                    }
                }
            }
        }
        let Some(config) = config.filter(|_| has_config) else {
            return Ok(());
        };
        self.chat_template = chat_template(dir, &config)?;
        if let Some(clean) = config
            .get("clean_up_tokenization_spaces")
            .and_then(Json::as_bool)
        {
            self.clean_spaces = Some(clean);
        }
        for typ in self.types.clone() {
            if let Some(add) = config
                .get(format!("add_{typ}_token"))
                .and_then(Json::as_bool)
            {
                self.add_default(&typ, add);
            }
            let Some(content) = config.get(format!("{typ}_token")).and_then(token_text) else {
                continue;
            };
            let id = added
                .iter()
                .find(|t| t.get("content").and_then(Json::as_str) == Some(content))
                .and_then(|t| t.get("id"));
            self.set_id(&typ, id)?;
        }
        Ok(())
    }

    // gguf-py's "crude parsing" of a TemplateProcessing post-processor
    fn template_processing(
        &mut self,
        processor: &Json,
        config: &mut Option<Json>,
        has_config: bool,
        (bos, cls, eos, sep): (
            &mut Option<Json>,
            &mut Option<Json>,
            &mut Option<Json>,
            &Option<Json>,
        ),
    ) {
        let special = |item: &Json| -> Option<Json> {
            item.get("SpecialToken")
                .and_then(|s| s.get("id"))
                .filter(|id| id.as_str().is_none_or(|s| !s.is_empty()))
                .cloned()
        };
        let single = processor
            .get("single")
            .and_then(Json::as_array)
            .cloned()
            .unwrap_or_default();
        let pair = processor
            .get("pair")
            .and_then(Json::as_array)
            .cloned()
            .unwrap_or_default();
        let mut first = None;
        let mut last = None;
        if single.len() > 1 {
            first = special(&single[0]);
            if let Some(f) = &first {
                if !has_config {
                    *bos = Some(f.clone());
                } else if Some(f) != bos.as_ref() && Some(f) != cls.as_ref() {
                    if !truthy(bos) {
                        *bos = Some(f.clone());
                        set_entry(config, "bos_token", bos.clone());
                    }
                    if !truthy(cls) {
                        *cls = Some(f.clone());
                        set_entry(config, "cls_token", cls.clone());
                    }
                }
                let leads = Some(f) == bos.as_ref() || Some(f) == cls.as_ref();
                self.set_add("bos", leads);
            }
            last = special(&single[single.len() - 1]);
            if let Some(l) = &last {
                if !has_config {
                    *eos = Some(l.clone());
                } else if Some(l) != eos.as_ref() {
                    for fallback in ["eot", "eom"] {
                        if !self.types.iter().any(|t| t == fallback) {
                            self.types.push(fallback.to_string());
                            set_entry(config, &format!("{fallback}_token"), eos.clone());
                            break;
                        }
                    }
                    *eos = Some(l.clone());
                    set_entry(config, "eos_token", eos.clone());
                }
                self.set_add("eos", Some(l) == eos.as_ref());
            }
        }
        if pair.is_empty() {
            return;
        }
        let start = usize::from(first.is_some() && special(&pair[0]) == first);
        let stop = if last.is_some() && special(&pair[pair.len() - 1]) == last {
            pair.len() - 1
        } else {
            pair.len()
        };
        let Some(inner) = pair.get(start..stop).filter(|p| !p.is_empty()) else {
            return;
        };
        let sequence = |item: &Json| {
            item.get("Sequence")
                .and_then(|s| s.get("id"))
                .and_then(Json::as_str)
                .map(str::to_string)
        };
        if sequence(&inner[0]).as_deref() != Some("A")
            || sequence(&inner[inner.len() - 1]).as_deref() != Some("B")
            || inner.len() < 3
        {
            return;
        }
        let middle = &inner[1..inner.len() - 1];
        let separates = |item: &Json| {
            special(item).is_some_and(|s| Some(&s) == sep.as_ref() || Some(&s) == eos.as_ref())
        };
        let mut add_sep = separates(&middle[0]) && last.is_none();
        if middle.len() == 2 && separates(&middle[1]) {
            add_sep = true;
        }
        self.set_add("sep", add_sep);
        if add_sep && !truthy(sep) && has_config {
            set_entry(config, "sep_token", eos.clone());
        }
    }

    // `_try_load_from_config_json`
    fn load_config(&mut self, dir: &Path) -> Result<()> {
        let Some(config) = read_json(dir, "config.json")? else {
            return Ok(());
        };
        for typ in self.types.clone() {
            let key = format!("{typ}_token_id");
            let id = config
                .get(&key)
                .filter(|v| !v.is_null())
                .or_else(|| config.get("text_config").and_then(|t| t.get(&key)));
            self.set_id(&typ, id)?;
        }
        Ok(())
    }

    fn write(self, out: &mut MetadataWriter) -> Result<()> {
        use inference_tensor::quantized::gguf_file::Value;
        if !self.merges.is_empty() {
            out.set(
                "tokenizer.ggml.merges",
                Value::Array(self.merges.into_iter().map(Value::String).collect()),
            );
        }
        for (typ, id) in &self.ids {
            let key = match typ.as_str() {
                "bos" => "tokenizer.ggml.bos_token_id",
                "eos" => "tokenizer.ggml.eos_token_id",
                "unk" => "tokenizer.ggml.unknown_token_id",
                "sep" => "tokenizer.ggml.seperator_token_id",
                "pad" => "tokenizer.ggml.padding_token_id",
                "mask" => "tokenizer.ggml.mask_token_id",
                "eot" => "tokenizer.ggml.eot_token_id",
                "eom" => "tokenizer.ggml.eom_token_id",
                // gguf-py has no handler for the others (`cls`)
                _ => continue,
            };
            out.set(key, Value::U32(*id));
        }
        for (typ, add) in &self.add {
            if matches!(typ.as_str(), "bos" | "eos" | "sep") {
                out.bool(format!("tokenizer.ggml.add_{typ}_token"), *add);
            }
        }
        match self.chat_template {
            Some(ChatTemplate::One(template)) => out.string("tokenizer.chat_template", template),
            Some(ChatTemplate::Named(templates)) => {
                let mut names = Vec::new();
                let mut default = None;
                for (name, template) in templates {
                    let name = name
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                        .collect::<String>();
                    if name == "default" {
                        default = Some(template);
                    } else if !name.is_empty() {
                        out.string(format!("tokenizer.chat_template.{name}"), template);
                        names.push(name);
                    }
                }
                // a Python set in gguf-py, whose order varies run to run
                names.sort();
                names.dedup();
                if !names.is_empty() {
                    out.set(
                        "tokenizer.chat_templates",
                        Value::Array(names.into_iter().map(Value::String).collect()),
                    );
                }
                if let Some(default) = default {
                    out.string("tokenizer.chat_template", default);
                }
            }
            None => {}
        }
        if let Some(v) = self.normalizer_nfc {
            out.bool("tokenizer.ggml.normalizer.nfc", v);
        }
        if let Some(v) = self.normalizer_lowercase {
            out.bool("tokenizer.ggml.normalizer.lowercase", v);
        }
        if let Some(v) = self.normalizer_strip_accents {
            out.bool("tokenizer.ggml.normalizer.strip_accents", v);
        }
        if let Some(v) = self.clean_spaces {
            out.bool("tokenizer.ggml.clean_spaces", v);
        }
        if let Some(v) = self.metaspace_prepend_scheme {
            out.string("tokenizer.ggml.metaspace.prepend_scheme", v);
        }
        Ok(())
    }
}

// Python truthiness of a config entry
fn truthy(v: &Option<Json>) -> bool {
    v.as_ref().is_some_and(|v| match v {
        Json::String(s) => !s.is_empty(),
        Json::Object(m) => !m.is_empty(),
        Json::Null | Json::Bool(false) => false,
        _ => true,
    })
}

fn set_entry(config: &mut Option<Json>, key: &str, value: Option<Json>) {
    if let Some(Json::Object(map)) = config {
        map.insert(key.to_string(), value.unwrap_or(Json::Null));
    }
}

fn chat_template(dir: &Path, config: &Json) -> Result<Option<ChatTemplate>> {
    let jinja = dir.join(CHAT_TEMPLATE_FILE);
    if jinja.is_file() {
        let default = std::fs::read_to_string(&jinja)?;
        let mut extra = std::fs::read_dir(dir.join("additional_chat_templates"))
            .map(|entries| {
                entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|x| x == "jinja"))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if extra.is_empty() {
            return Ok(Some(ChatTemplate::One(default)));
        }
        extra.sort();
        let mut templates = vec![("default".to_string(), default)];
        for path in extra {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string();
            templates.push((name, std::fs::read_to_string(&path)?));
        }
        return Ok(Some(ChatTemplate::Named(templates)));
    }
    let template = match read_json(dir, "chat_template.json")? {
        Some(file) => file.get("chat_template").cloned(),
        None => config.get("chat_template").cloned(),
    };
    Ok(match template {
        Some(Json::String(template)) => Some(ChatTemplate::One(template)),
        Some(Json::Array(list)) => Some(ChatTemplate::Named(
            list.iter()
                .filter_map(|choice| {
                    Some((
                        choice
                            .get("name")
                            .and_then(Json::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        choice.get("template")?.as_str()?.to_string(),
                    ))
                })
                .collect(),
        )),
        _ => None,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use inference_tensor::quantized::gguf_file::Value;

    use super::*;

    fn encode_varint(mut n: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (n & 0x7f) as u8;
            n >>= 7;
            if n != 0 {
                b |= 0x80;
            }
            out.push(b);
            if n == 0 {
                break;
            }
        }
    }

    pub(crate) fn encode_spm_model(pieces: &[(&str, f32, i32)]) -> Vec<u8> {
        let mut model = Vec::new();
        for &(text, score, kind) in pieces {
            let mut msg = Vec::new();
            // field 1: piece (wire 2)
            msg.push((1 << 3) | 2);
            encode_varint(text.len() as u64, &mut msg);
            msg.extend_from_slice(text.as_bytes());
            // field 2: score (wire 5, f32)
            msg.push((2 << 3) | 5);
            msg.extend_from_slice(&score.to_le_bytes());
            // field 3: type (wire 0, varint)
            if kind != TOKEN_NORMAL {
                msg.push(3 << 3);
                encode_varint(kind as u64, &mut msg);
            }
            model.push((1 << 3) | 2);
            encode_varint(msg.len() as u64, &mut model);
            model.extend_from_slice(&msg);
        }
        model
    }

    #[test]
    fn sentencepiece_parser_and_writer_handle_pieces_and_overlays() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = encode_spm_model(&[
            ("<unk>", 0.0, TOKEN_UNKNOWN),
            ("<s>", 0.0, TOKEN_CONTROL),
            ("</s>", 0.0, TOKEN_CONTROL),
            ("<0x0A>", 0.0, TOKEN_BYTE),
            ("\u{2581}hello", -1.5, TOKEN_NORMAL),
            ("custom", -0.5, TOKEN_USER_DEFINED),
        ]);
        std::fs::write(dir.path().join("tokenizer.model"), &bytes).unwrap();
        std::fs::write(
            dir.path().join("added_tokens.json"),
            serde_json::json!({"<added>": 6}).to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "bos_token_id": 1,
                "eos_token_id": 2,
                "unk_token_id": 0,
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::json!({
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "added_tokens_decoder": {
                    "7": {"content": "<|im_end|>", "special": true}
                }
            })
            .to_string(),
        )
        .unwrap();

        let mut w = MetadataWriter::default();
        write_sentencepiece_vocab(dir.path(), Some(9), &mut w).unwrap();
        let map: HashMap<String, Value> = w.into_entries().into_iter().collect();

        assert!(matches!(
            map.get("tokenizer.ggml.model"),
            Some(Value::String(s)) if s == "llama"
        ));
        assert!(matches!(
            map.get("tokenizer.ggml.bos_token_id"),
            Some(Value::U32(1))
        ));
        assert!(matches!(
            map.get("tokenizer.ggml.eos_token_id"),
            Some(Value::U32(2))
        ));
        assert!(matches!(
            map.get("tokenizer.ggml.unknown_token_id"),
            Some(Value::U32(0))
        ));
        let Some(Value::Array(types)) = map.get("tokenizer.ggml.token_type") else {
            panic!("missing token_type array");
        };
        let types: Vec<i32> = types
            .iter()
            .map(|v| match v {
                Value::I32(n) => *n,
                other => panic!("unexpected token_type value: {other:?}"),
            })
            .collect();
        // USER_DEFINED in tokenizer.model becomes NORMAL; added_tokens becomes USER_DEFINED; padded slot is UNUSED
        assert_eq!(
            types,
            vec![
                TOKEN_UNKNOWN,
                TOKEN_CONTROL,
                TOKEN_CONTROL,
                TOKEN_BYTE,
                TOKEN_NORMAL,
                TOKEN_NORMAL,
                TOKEN_USER_DEFINED,
                TOKEN_CONTROL,
                TOKEN_UNUSED,
            ]
        );
        let Some(Value::Array(tokens)) = map.get("tokenizer.ggml.tokens") else {
            panic!("missing tokens array");
        };
        assert_eq!(tokens.len(), 9);
        assert!(matches!(&tokens[8], Value::String(s) if s == "[PAD8]"));
    }

    #[test]
    fn qwen1_tiktoken_reconstructs_bpe_merges_and_specials() {
        let dir = tempfile::tempdir().unwrap();
        // 'a' (0), 'b' (1), 'c' (2), "ab" (3), "abc" (4)
        std::fs::write(
            dir.path().join("qwen.tiktoken"),
            "YQ== 0\nYg== 1\nYw== 2\nYWI= 3\nYWJj 4\n",
        )
        .unwrap();
        let mut w = MetadataWriter::default();
        write_qwen1_vocab(dir.path(), Some(10), None, &mut w).unwrap();
        let map: HashMap<String, Value> = w.into_entries().into_iter().collect();
        assert!(matches!(
            map.get("tokenizer.ggml.pre"),
            Some(Value::String(s)) if s == "qwen2"
        ));
        assert!(matches!(
            map.get("tokenizer.ggml.bos_token_id"),
            Some(Value::U32(5))
        ));
        let Some(Value::Array(merges)) = map.get("tokenizer.ggml.merges") else {
            panic!("missing merges");
        };
        let merges: Vec<&str> = merges
            .iter()
            .map(|v| match v {
                Value::String(s) => s.as_str(),
                other => panic!("unexpected merge: {other:?}"),
            })
            .collect();
        assert_eq!(merges, vec!["a b", "ab c"]);
        let Some(Value::Array(tokens)) = map.get("tokenizer.ggml.tokens") else {
            panic!("missing tokens");
        };
        assert!(matches!(&tokens[5], Value::String(s) if s == "<|endoftext|>"));
        assert!(matches!(&tokens[6], Value::String(s) if s == "<|im_start|>"));
        assert!(matches!(&tokens[7], Value::String(s) if s == "<|im_end|>"));
        assert!(matches!(&tokens[8], Value::String(s) if s == "<|extra_0|>"));
    }

    #[test]
    fn bpe_vocab_overlays_added_tokens_decoder_from_tokenizer_config() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::json!({
                "model": { "type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": [] },
                "added_tokens": [],
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::json!({
                "added_tokens_decoder": {
                    "2": {"content": "<|audio_start|>", "special": true}
                }
            })
            .to_string(),
        )
        .unwrap();
        let mut w = MetadataWriter::default();
        write_bpe_vocab_opt(dir.path(), Some(4), 1, Some("default"), &mut w).unwrap();
        let map: HashMap<String, Value> = w.into_entries().into_iter().collect();
        let Some(Value::Array(tokens)) = map.get("tokenizer.ggml.tokens") else {
            panic!("missing tokens");
        };
        assert!(matches!(&tokens[2], Value::String(s) if s == "<|audio_start|>"));
        assert!(matches!(&tokens[3], Value::String(s) if s == "[PAD3]"));
        let Some(Value::Array(types)) = map.get("tokenizer.ggml.token_type") else {
            panic!("missing token_type");
        };
        assert!(matches!(types[2], Value::I32(TOKEN_CONTROL)));
        assert!(matches!(types[3], Value::I32(TOKEN_UNUSED)));
    }

    #[test]
    fn rwkv_literal_parser_and_repr_match_python() {
        assert_eq!(parse_python_token_literal("b'\\x01'").unwrap(), vec![1]);
        assert_eq!(parse_python_token_literal("'\\n\\n'").unwrap(), b"\n\n");
        assert_eq!(
            parse_python_token_literal("'\\u4e2d'").unwrap(),
            "\u{4e2d}".as_bytes()
        );
        assert_eq!(python_bytes_repr_inner(&[0x01]), "\\x01");
        assert_eq!(python_bytes_repr_inner(b"\n\n"), "\\n\\n");
        // Single quote without double quote uses double quotes in Python repr (no backslash).
        assert_eq!(python_bytes_repr_inner(b"'"), "'");
        // Both quotes: uses single quotes and escapes '.
        assert_eq!(python_bytes_repr_inner(b"'\""), "\\'\"");
    }

    #[test]
    fn wordpiece_vocab_applies_phantom_space_and_supports_vocab_txt_fallback() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("vocab.txt"),
            "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\n##world\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::json!({
                "pad_token": "[PAD]",
                "unk_token": "[UNK]",
                "cls_token": "[CLS]",
                "sep_token": "[SEP]",
            })
            .to_string(),
        )
        .unwrap();
        let mut w = MetadataWriter::default();
        write_wordpiece_vocab(dir.path(), Some(6), 2, Some("bert-bge"), &mut w).unwrap();
        let map: HashMap<String, Value> = w.into_entries().into_iter().collect();
        assert!(matches!(
            map.get("tokenizer.ggml.model"),
            Some(Value::String(s)) if s == "bert"
        ));
        assert!(matches!(
            map.get("tokenizer.ggml.token_type_count"),
            Some(Value::U32(2))
        ));
        let Some(Value::Array(tokens)) = map.get("tokenizer.ggml.tokens") else {
            panic!("missing tokens");
        };
        let toks: Vec<&str> = tokens
            .iter()
            .map(|v| match v {
                Value::String(s) => s.as_str(),
                other => panic!("unexpected token: {other:?}"),
            })
            .collect();
        assert_eq!(
            toks,
            vec!["[PAD]", "[UNK]", "[CLS]", "[SEP]", "\u{2581}hello", "world"]
        );
    }

    #[test]
    fn xlmroberta_spm_realigns_and_emits_normalizer_spec() {
        let dir = tempfile::tempdir().unwrap();
        let mut bytes = encode_spm_model(&[
            ("<unk>", 0.0, TOKEN_UNKNOWN),
            ("<s>", 0.0, TOKEN_CONTROL),
            ("</s>", 0.0, TOKEN_CONTROL),
            ("\u{2581}a", -1.0, TOKEN_NORMAL),
            ("\u{2581}b", -2.0, TOKEN_NORMAL),
        ]);
        // Append field 3 (NormalizerSpec): field 2 bytes = [0xaa, 0xbb], field 3 = false, field 4 = false.
        let mut norm = Vec::new();
        norm.push((2 << 3) | 2);
        encode_varint(2, &mut norm);
        norm.extend_from_slice(&[0xaa, 0xbb]);
        norm.push(3 << 3);
        norm.push(0);
        norm.push(4 << 3);
        norm.push(0);
        bytes.push((3 << 3) | 2);
        encode_varint(norm.len() as u64, &mut bytes);
        bytes.extend_from_slice(&norm);

        std::fs::write(dir.path().join("sentencepiece.bpe.model"), &bytes).unwrap();
        let mut w = MetadataWriter::default();
        write_xlmroberta_vocab(dir.path(), Some(6), 1, false, &mut w).unwrap();
        let map: HashMap<String, Value> = w.into_entries().into_iter().collect();
        assert!(matches!(
            map.get("tokenizer.ggml.model"),
            Some(Value::String(s)) if s == "t5"
        ));
        assert!(matches!(
            map.get("tokenizer.ggml.add_space_prefix"),
            Some(Value::Bool(false))
        ));
        assert!(matches!(
            map.get("tokenizer.ggml.remove_extra_whitespaces"),
            Some(Value::Bool(false))
        ));
        let Some(Value::Array(charsmap)) = map.get("tokenizer.ggml.precompiled_charsmap") else {
            panic!("missing precompiled_charsmap");
        };
        assert_eq!(charsmap.len(), 2);
        let Some(Value::Array(tokens)) = map.get("tokenizer.ggml.tokens") else {
            panic!("missing tokens");
        };
        let toks: Vec<&str> = tokens
            .iter()
            .map(|v| match v {
                Value::String(s) => s.as_str(),
                other => panic!("unexpected token: {other:?}"),
            })
            .collect();
        assert_eq!(
            toks,
            vec!["<s>", "<pad>", "</s>", "<unk>", "\u{2581}a", "\u{2581}b"]
        );
    }

    #[test]
    fn xlmroberta_json_decodes_base64_charsmap_and_scores() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "normalizer": {"type": "Precompiled", "precompiled_charsmap": "qrs="},
                "model": {
                    "type": "Unigram",
                    "unk_id": 3,
                    "vocab": [
                        ["<s>", 0.0],
                        ["<pad>", 0.0],
                        ["</s>", 0.0],
                        ["<unk>", 0.0],
                        ["\u{2581}hi", -1.25]
                    ]
                },
                "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                ]
            })
            .to_string(),
        )
        .unwrap();
        let mut w = MetadataWriter::default();
        write_xlmroberta_vocab(dir.path(), Some(5), 1, false, &mut w).unwrap();
        let map: HashMap<String, Value> = w.into_entries().into_iter().collect();
        let Some(Value::Array(charsmap)) = map.get("tokenizer.ggml.precompiled_charsmap") else {
            panic!("missing precompiled_charsmap");
        };
        assert!(matches!(
            charsmap.as_slice(),
            [Value::U8(0xaa), Value::U8(0xbb)]
        ));
        let Some(Value::Array(types)) = map.get("tokenizer.ggml.token_type") else {
            panic!("missing token_type");
        };
        assert!(matches!(types[3], Value::I32(TOKEN_UNKNOWN)));
        assert!(matches!(types[4], Value::I32(TOKEN_NORMAL)));
    }

    #[test]
    fn modernbert_mmbert_normalizes_space_runs_and_sets_special_add_flags() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1},
                    "merges": []
                },
                "added_tokens": [
                    {
                        "id": 2,
                        "content": "   ",
                        "single_word": false,
                        "lstrip": false,
                        "rstrip": false,
                        "normalized": true,
                        "special": false
                    }
                ]
            })
            .to_string(),
        )
        .unwrap();
        let mut w = MetadataWriter::default();
        write_modernbert_vocab(dir.path(), Some(3), Some("mmbert"), &mut w).unwrap();
        let map: HashMap<String, Value> = w.into_entries().into_iter().collect();
        assert!(matches!(
            map.get("tokenizer.ggml.add_sep_token"),
            Some(Value::Bool(true))
        ));
        let Some(Value::Array(tokens)) = map.get("tokenizer.ggml.tokens") else {
            panic!("missing tokens");
        };
        assert!(matches!(&tokens[2], Value::String(s) if s == "\u{2581}\u{2581}\u{2581}"));
        let Some(Value::Array(types)) = map.get("tokenizer.ggml.token_type") else {
            panic!("missing token_type");
        };
        assert!(matches!(types[2], Value::I32(TOKEN_NORMAL)));
    }
}
