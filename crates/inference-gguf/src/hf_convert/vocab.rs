//! The tokenizer half of a converted GGUF: a BPE vocabulary as llama.cpp's converter lists it, and gguf-py's
//! `SpecialVocab` (merges, special token ids, the add-token flags, the chat template and normalizer flags).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value as Json;
use sha2::{Digest, Sha256};

use super::metadata::MetadataWriter;
use super::pre_hashes::{PRE_TOKENIZERS, PROBE};

const TOKEN_NORMAL: i32 = 1;
const TOKEN_CONTROL: i32 = 3;
const TOKEN_USER_DEFINED: i32 = 4;
const TOKEN_UNUSED: i32 = 5;
// SentencePiece's word marker, which llama.cpp turns into a space in user-defined tokens
const WORD_MARKER: &str = "\u{2581}";
// gguf-py encodes a space inside a merge's half as this (U+0120) so the halves stay splittable on spaces
const MERGE_SPACE: char = '\u{120}';
const SPECIAL_TOKEN_TYPES: [&str; 7] = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"];

fn read_json(dir: &Path, file: &str) -> Result<Option<Json>> {
    let path = dir.join(file);
    if !path.is_file() {
        return Ok(None);
    }
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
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

/// The BPE vocabulary as `NemotronHModel.set_vocab` lists it: `vocab_size` padded up to `pad_multiple`, ids the
/// tokenizer lacks as `[PAD<i>]`, added tokens as control or user-defined ones.
pub(super) fn write_bpe_vocab(
    dir: &Path,
    vocab_size: usize,
    pad_multiple: usize,
    pre_override: Option<&str>,
    out: &mut MetadataWriter,
) -> Result<()> {
    let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(anyhow::Error::msg)
        .context("reading tokenizer.json")?;
    let vocab_size = vocab_size.div_ceil(pad_multiple) * pad_multiple;
    let json = read_json(dir, "tokenizer.json")?.context("no tokenizer.json")?;
    let added = json
        .get("added_tokens")
        .and_then(Json::as_array)
        .cloned()
        .unwrap_or_default();
    let added_by_id = added
        .iter()
        .filter_map(|t| Some((usize::try_from(t.get("id")?.as_u64()?).ok()?, t)))
        .collect::<HashMap<_, _>>();
    let reverse = tokenizer
        .get_vocab(true)
        .into_iter()
        .map(|(token, id)| (id as usize, token))
        .collect::<HashMap<_, _>>();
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
        if !flag("normalized") {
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
    SpecialVocab::load(dir, &json)?.write(out)
}

/// gguf-py's `SpecialVocab` with merges loaded.
#[derive(Default)]
struct SpecialVocab {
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
    fn load(dir: &Path, tokenizer: &Json) -> Result<Self> {
        let mut vocab = Self {
            types: SPECIAL_TOKEN_TYPES.iter().map(|t| t.to_string()).collect(),
            ..Self::default()
        };
        vocab.load_tokenizer(dir, tokenizer)?;
        vocab.load_config(dir)?;
        Ok(vocab)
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

    fn set_id(&mut self, typ: &str, id: Option<&Json>) -> Result<()> {
        let Some(id) = id.and_then(Json::as_i64) else {
            return Ok(());
        };
        anyhow::ensure!(id >= 0, "invalid value for special token type {typ}: {id}");
        if !self.ids.iter().any(|(t, _)| t == typ) {
            self.ids.push((typ.to_string(), u32::try_from(id)?));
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
    fn load_tokenizer(&mut self, dir: &Path, tokenizer: &Json) -> Result<()> {
        self.load_merges(tokenizer)?;
        if let Some(normalizer) = tokenizer.get("normalizer").filter(|n| !n.is_null()) {
            self.parse_normalizer(normalizer);
        }
        if let Some(pre) = tokenizer.get("pre_tokenizer").filter(|p| !p.is_null()) {
            self.parse_pre_tokenizer(pre);
        }
        let added = tokenizer
            .get("added_tokens")
            .and_then(Json::as_array)
            .cloned()
            .unwrap_or_default();
        let mut config = read_json(dir, "tokenizer_config.json")?;
        // the config's token entries as the Python compares them: JSON values, a missing one None
        let entry = |config: &Option<Json>, key: &str| -> Option<Json> {
            config
                .as_ref()
                .and_then(|c| c.get(key))
                .filter(|v| !v.is_null())
                .cloned()
        };
        let mut bos = entry(&config, "bos_token");
        let mut cls = entry(&config, "cls_token");
        let mut eos = entry(&config, "eos_token");
        let mut sep = entry(&config, "sep_token");
        let has_config = config
            .as_ref()
            .is_some_and(|c| c.as_object().is_some_and(|m| !m.is_empty()));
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
    let jinja = dir.join("chat_template.jinja");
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
