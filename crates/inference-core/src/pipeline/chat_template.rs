//! What core needs beside the templates themselves: the model's `generation_config.json` and its EOS tokens.

use anyhow::Result;
use either::Either;
use inference_protocol::chat_template::ChatTemplate;
use itertools::Itertools;
use tokenizers::Tokenizer;
use tracing::{trace, warn};

use crate::ModelGenerationDefaults;

const GGUF_SAMPLING_TEMP: &str = "general.sampling.temp";
const GGUF_SAMPLING_TOP_K: &str = "general.sampling.top_k";
const GGUF_SAMPLING_TOP_P: &str = "general.sampling.top_p";
const GGUF_SAMPLING_MIN_P: &str = "general.sampling.min_p";
const GGUF_SAMPLING_PENALTY_REPEAT: &str = "general.sampling.penalty_repeat";
// what llama.cpp ends a generation on besides EOS: end of turn, end of message
const GGUF_END_TOKENS: &[&str] = &[
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
];

const GGUF_PRE_TOKENIZER: &str = "tokenizer.ggml.pre";
const GGUF_TOKENS: &str = "tokenizer.ggml.tokens";
// what ends a reply beside the EOS these GGUFs list, by the split's name; Flint's stops at the next turn's role
const GGUF_TURN_ENDS: [(&str, &[&str]); 2] = [
    ("flint", &["<|user|>", "<|observation|>"]),
    ("solar-open", SOLAR_OPEN_EOS),
];

const SUPPORTED_ALTERNATE_EOS: &[&str] = &[
    "<|im_end|>",       // Handle ChatML case
    "<end_of_turn>",    // Handle Gemma2 chat case
    "<turn|>",          // Handle Gemma4 turn close
    "<|tool_response>", // Handle Gemma4 tool response
    "<|end_of_text|>",  // Hermes
    "<|end|>",          // Phi-3, Phi-3.5
    "<|eot_id|>",       // Llama 3
    "<|ifm|im_end|>",   // K2 Horizon
];

// a Harmony turn ends on its return or a tool call, as llama.cpp's and the checkpoints' generation configs end it;
// its other markers, `<|end|>` (a message's end) among them, come mid-reply
const HARMONY_EOS: &[&str] = &["<|return|>", "<|call|>"];
// Solar Open's likewise
const SOLAR_OPEN_EOS: &[&str] = &["<|flush|>", "<|calls|>"];
const MESSAGE_END: &str = "<|end|>";

pub fn calculate_eos_tokens(
    chat_template: &ChatTemplate,
    gen_conf: Option<&GenerationConfig>,
    tokenizer: &Tokenizer,
) -> anyhow::Result<Vec<u32>> {
    let mut eos_tok_ids = chat_template.eos_tok().map(|x| vec![x]).unwrap_or_default();
    let mut bos_tok_ids = chat_template.bos_tok().map(|b| vec![b]).unwrap_or_default();

    let templates = chat_template.get_template_contents();

    for alternate in SUPPORTED_ALTERNATE_EOS {
        if tokenizer.get_vocab(true).contains_key(*alternate)
            && templates.iter().any(|t| t.contains(*alternate))
        {
            eos_tok_ids.push(alternate.to_string())
        }
    }
    if chat_template.is_harmony_format() {
        for alternate in HARMONY_EOS {
            if tokenizer.get_vocab(true).contains_key(*alternate)
                && templates
                    .iter()
                    .any(|template| template.contains(*alternate))
            {
                eos_tok_ids.push(alternate.to_string());
            }
        }
    }

    if let Some(gen_conf) = gen_conf {
        if let Some(eos_field) = gen_conf.eos_token_id.as_ref() {
            let ids = match eos_field {
                Either::Left(id) => vec![*id],
                Either::Right(ids) => ids.clone(),
            };
            // the vocabulary's key, which a byte-level token's decoded text is not (`ĊĊ`, not two newlines)
            for id in ids {
                let Some(s) = tokenizer.id_to_token(id) else {
                    warn!(
                        "Ignoring generation config EOS token id {id}: not in the tokenizer vocabulary"
                    );
                    continue;
                };
                if !eos_tok_ids.contains(&s) {
                    eos_tok_ids.push(s);
                }
            }
        }

        if let Some(bos_field) = gen_conf.bos_token_id.as_ref() {
            let ids = match bos_field {
                Either::Left(id) => vec![*id],
                Either::Right(ids) => ids.clone(),
            };
            for id in ids {
                let s = tokenizer
                    .id_to_token(id)
                    .unwrap_or_else(|| panic!("Token id {id} is not in the tokenizer vocabulary"));
                if !bos_tok_ids.contains(&s) {
                    bos_tok_ids.push(s);
                }
            }
        }
    }

    let solar_open = SOLAR_OPEN_EOS
        .iter()
        .all(|end| tokenizer.token_to_id(end).is_some());
    if chat_template.is_harmony_format() || solar_open {
        eos_tok_ids.retain(|tok| tok != MESSAGE_END);
    }
    eos_tok_ids = eos_tok_ids.into_iter().dedup().collect::<Vec<_>>();
    bos_tok_ids = bos_tok_ids.into_iter().dedup().collect::<Vec<_>>();

    let bos_render = bos_tok_ids
        .iter()
        .map(|val| format!("{val:?}"))
        .collect::<Vec<String>>()
        .join(", ");
    let eos_render = eos_tok_ids
        .iter()
        .map(|val| format!("{val:?}"))
        .collect::<Vec<String>>()
        .join(", ");

    trace!(
        "bos_toks = {bos_render}, eos_toks = {eos_render}, unk_tok = {}",
        chat_template.unk_tok().unwrap_or("`None`".to_string()),
    );

    let mut eos_toks = Vec::new();
    for eos_tok in eos_tok_ids {
        // a vocabulary key, or text that is one token (RWKV's "\n\n", which its byte-level vocabulary keys otherwise)
        let id = tokenizer
            .get_vocab(true)
            .get(&eos_tok)
            .copied()
            .or_else(|| {
                let encoding = tokenizer.encode_fast(eos_tok.as_str(), false).ok()?;
                match encoding.get_ids() {
                    [id] => Some(*id),
                    _ => None,
                }
            });
        match id {
            Some(id) => eos_toks.push(id),
            None => warn!("Ignoring end-of-sequence token `{eos_tok}`: not in the tokenizer"),
        }
    }
    anyhow::ensure!(
        !eos_toks.is_empty() || eos_render.is_empty(),
        "none of the end-of-sequence tokens [{eos_render}] is in the tokenizer"
    );
    Ok(eos_toks)
}

#[derive(Debug, Clone, Default, inference_json::FromJson)]
pub struct GenerationConfig {
    #[serde(default)]
    #[serde(with = "either::serde_untagged_optional")]
    bos_token_id: Option<Either<u32, Vec<u32>>>,
    #[serde(default)]
    #[serde(with = "either::serde_untagged_optional")]
    eos_token_id: Option<Either<u32, Vec<u32>>>,
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    max_new_tokens: Option<usize>,
    #[serde(default)]
    max_length: Option<usize>,
    #[serde(default)]
    suppress_tokens: Option<Vec<u32>>,
    #[serde(default)]
    no_repeat_ngram_size: Option<usize>,
}

impl GenerationConfig {
    /// HF `GenerationConfig.from_model_config`: without a generation_config.json the model config's own
    /// generation fields apply, with a nested `text_config` filling anything the top level leaves unset.
    pub fn from_model_config(config_json: &str) -> Option<Self> {
        let raw: serde_json::Value = serde_json::from_str(config_json).ok()?;
        let mut conf: GenerationConfig = serde_json::from_value(raw.clone()).ok()?;
        if let Some(nested) = raw.get("text_config").cloned()
            && let Ok(nested) = serde_json::from_value::<GenerationConfig>(nested)
        {
            conf.bos_token_id = conf.bos_token_id.or(nested.bos_token_id);
            conf.eos_token_id = conf.eos_token_id.or(nested.eos_token_id);
            conf.do_sample = conf.do_sample.or(nested.do_sample);
            conf.temperature = conf.temperature.or(nested.temperature);
            conf.top_k = conf.top_k.or(nested.top_k);
            conf.top_p = conf.top_p.or(nested.top_p);
            conf.min_p = conf.min_p.or(nested.min_p);
            conf.repetition_penalty = conf.repetition_penalty.or(nested.repetition_penalty);
        }
        conf.max_new_tokens = None;
        conf.max_length = None;
        Some(conf)
    }

    /// The sampling defaults a GGUF's own metadata records (`general.sampling.*`, as llama.cpp's converter writes
    /// them) and the tokens it ends a generation on, for a file shipped without its generation_config.json.
    pub fn from_gguf_metadata(
        metadata: &std::collections::HashMap<String, inference_tensor::quantized::gguf_file::Value>,
    ) -> Option<Self> {
        // llama.cpp writes these as f32 and i32; take any width
        let f64_key = |key: &str| {
            let value = metadata.get(key)?;
            value
                .to_f32()
                .map(f64::from)
                .or_else(|_| value.to_f64())
                .ok()
        };
        let int_key = |key: &str| {
            let value = metadata.get(key)?;
            value
                .to_i32()
                .map(i64::from)
                .or_else(|_| value.to_u32().map(i64::from))
                .or_else(|_| value.to_i64())
                .ok()
        };
        let conf = GenerationConfig {
            temperature: f64_key(GGUF_SAMPLING_TEMP),
            top_k: int_key(GGUF_SAMPLING_TOP_K)
                .and_then(|top_k| usize::try_from(top_k).ok())
                .filter(|top_k| *top_k > 0),
            top_p: f64_key(GGUF_SAMPLING_TOP_P),
            min_p: f64_key(GGUF_SAMPLING_MIN_P),
            repetition_penalty: metadata
                .get(GGUF_SAMPLING_PENALTY_REPEAT)
                .and_then(|value| value.to_f32().ok()),
            ..Default::default()
        };
        let mut ends = Vec::new();
        for id in GGUF_END_TOKENS
            .iter()
            .filter_map(|key| int_key(key).and_then(|id| u32::try_from(id).ok()))
        {
            if !ends.contains(&id) {
                ends.push(id);
            }
        }
        let text_key = |key: &str| metadata.get(key).and_then(|value| value.to_string().ok());
        let pre = text_key(GGUF_PRE_TOKENIZER);
        if let Some((_, turn_ends)) = GGUF_TURN_ENDS
            .iter()
            .find(|(name, _)| pre.is_some_and(|pre| pre == name))
            && let Some(Ok(tokens)) = metadata.get(GGUF_TOKENS).map(|tokens| tokens.to_vec())
        {
            let turn_end = |token: &inference_tensor::quantized::gguf_file::Value| {
                let token = token.to_string();
                token.is_ok_and(|token| turn_ends.contains(&token.as_str()))
            };
            let ids = (0u32..).zip(tokens).filter(|(_, token)| turn_end(token));
            ends.extend(ids.map(|(id, _)| id));
        }
        let conf = GenerationConfig {
            eos_token_id: (!ends.is_empty()).then_some(Either::Right(ends)),
            ..conf
        };
        (conf.generation_defaults().is_some() || conf.eos_token_id.is_some()).then_some(conf)
    }

    pub(crate) fn validate_token_ids(&self, vocab_size: usize) -> Result<()> {
        for (field, value) in [
            ("bos_token_id", self.bos_token_id.as_ref()),
            ("eos_token_id", self.eos_token_id.as_ref()),
        ] {
            let Some(value) = value else {
                continue;
            };
            let ids = match value {
                Either::Left(id) => std::slice::from_ref(id),
                Either::Right(ids) => ids.as_slice(),
            };
            for id in ids {
                anyhow::ensure!(
                    usize::try_from(*id).is_ok_and(|id| id < vocab_size),
                    "generation config `{field}` contains token ID {id}, but the tokenizer vocabulary has {vocab_size} entries"
                );
            }
        }
        if let Some(ids) = self.suppress_tokens.as_ref() {
            for id in ids {
                anyhow::ensure!(
                    usize::try_from(*id).is_ok_and(|id| id < vocab_size),
                    "generation config `suppress_tokens` contains token ID {id}, but the tokenizer vocabulary has {vocab_size} entries"
                );
            }
        }
        Ok(())
    }

    pub fn generation_defaults(&self) -> Option<ModelGenerationDefaults> {
        let defaults = ModelGenerationDefaults {
            do_sample: self.do_sample,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            max_new_tokens: self.max_new_tokens,
            max_length: self.max_length,
            suppress_tokens: self.suppress_tokens.clone(),
            no_repeat_ngram_size: self.no_repeat_ngram_size,
        };

        if defaults.is_empty() {
            None
        } else {
            Some(defaults)
        }
    }
}

#[cfg(test)]
mod tests {
    use inference_protocol::chat_template::ChatTemplate;
    use tokenizers::Tokenizer;

    use super::{GenerationConfig, calculate_eos_tokens};

    // As llama.cpp's converter writes them: f32 values and an i32 top_k
    #[test]
    fn gguf_sampling_metadata_gives_generation_defaults() {
        use inference_tensor::quantized::gguf_file::Value;
        let metadata = std::collections::HashMap::from([
            ("general.sampling.temp".to_string(), Value::F32(0.6)),
            ("general.sampling.top_k".to_string(), Value::I32(20)),
            ("general.sampling.top_p".to_string(), Value::F32(0.95)),
            (
                "general.name".to_string(),
                Value::String("model".to_string()),
            ),
        ]);
        let defaults = GenerationConfig::from_gguf_metadata(&metadata)
            .and_then(|conf| conf.generation_defaults())
            .unwrap();
        assert!((defaults.temperature.unwrap() - 0.6).abs() < 1e-6);
        assert_eq!(defaults.top_k, Some(20));
        assert!((defaults.top_p.unwrap() - 0.95).abs() < 1e-6);
        assert_eq!(defaults.repetition_penalty, None);

        // eos, end of turn and end of message all end a generation, as llama.cpp's end-of-generation set has them
        let ends = std::collections::HashMap::from([
            ("tokenizer.ggml.eos_token_id".to_string(), Value::U32(7)),
            ("tokenizer.ggml.eot_token_id".to_string(), Value::U32(9)),
            ("tokenizer.ggml.eom_token_id".to_string(), Value::U32(7)),
        ]);
        let conf = GenerationConfig::from_gguf_metadata(&ends).unwrap();
        assert_eq!(conf.eos_token_id, Some(either::Either::Right(vec![7, 9])));
        assert!(conf.generation_defaults().is_none());

        let texts = |texts: &[&str]| {
            Value::Array(
                texts
                    .iter()
                    .map(|text| Value::String((*text).into()))
                    .collect(),
            )
        };
        let mut flint = std::collections::HashMap::from([
            ("tokenizer.ggml.eos_token_id".to_string(), Value::U32(0)),
            (
                "tokenizer.ggml.pre".to_string(),
                Value::String("flint".into()),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                texts(&[
                    "<|end_of_text|>",
                    "<|user|>",
                    "<|assistant|>",
                    "<|observation|>",
                ]),
            ),
        ]);
        let ends = |metadata: &_| {
            GenerationConfig::from_gguf_metadata(metadata)
                .unwrap()
                .eos_token_id
        };
        assert_eq!(ends(&flint), Some(either::Either::Right(vec![0, 1, 3])));
        flint.insert(
            "tokenizer.ggml.pre".to_string(),
            Value::String("glm4".into()),
        );
        assert_eq!(ends(&flint), Some(either::Either::Right(vec![0])));

        let solar = std::collections::HashMap::from([
            ("tokenizer.ggml.eos_token_id".to_string(), Value::U32(0)),
            (
                "tokenizer.ggml.pre".to_string(),
                Value::String("solar-open".into()),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                texts(&["<|endoftext|>", "<|end|>", "<|flush|>", "<|calls|>"]),
            ),
        ]);
        assert_eq!(ends(&solar), Some(either::Either::Right(vec![0, 2, 3])));

        let none = std::collections::HashMap::from([(
            "general.name".to_string(),
            Value::String("model".to_string()),
        )]);
        assert!(GenerationConfig::from_gguf_metadata(&none).is_none());
    }

    #[test]
    fn generation_config_token_ids_must_fit_the_tokenizer_vocabulary() {
        let valid: GenerationConfig = serde_json::from_value(serde_json::json!({
            "bos_token_id": 0,
            "eos_token_id": [1, 2],
            "suppress_tokens": [3]
        }))
        .unwrap();
        assert!(valid.validate_token_ids(4).is_ok());

        let invalid: GenerationConfig = serde_json::from_value(serde_json::json!({
            "eos_token_id": [1, 4]
        }))
        .unwrap();
        assert!(invalid.validate_token_ids(4).is_err());
    }

    #[test]
    fn muse_channel_tokens_are_not_alternate_eos() {
        use ahash::AHashMap;
        use tokenizers::models::wordlevel::WordLevel;

        let vocab = [
            ("<unk>".to_string(), 0),
            ("<|eot|>".to_string(), 1),
            ("<|start|>".to_string(), 2),
            ("<|message|>".to_string(), 3),
        ]
        .into_iter()
        .collect::<AHashMap<_, _>>();
        let tokenizer = Tokenizer::new(
            WordLevel::builder()
                .vocab(vocab)
                .unk_token("<unk>".to_string())
                .build()
                .unwrap(),
        );
        let template: ChatTemplate = serde_json::from_value(serde_json::json!({
            "eos_token": "<|eot|>",
            "chat_template": "<|start|>assistant to=user<|message|>"
        }))
        .unwrap();

        assert_eq!(
            calculate_eos_tokens(&template, None, &tokenizer).unwrap(),
            vec![1]
        );
    }

    // gemma4 closes a turn with `<turn|>` and opens tool responses with `<|tool_response>`; both
    // end a generation, as llama.cpp's gemma4 end-of-generation set has them, or the model rambles
    // `<turn|><turn|>...` past its answer
    #[test]
    fn a_gemma4_generation_ends_on_turn_or_tool_response() {
        use ahash::AHashMap;
        use tokenizers::models::wordlevel::WordLevel;

        let markers = [
            "<unk>",
            "<eos>",
            "<bos>",
            "<|turn>",
            "<turn|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|channel>",
            "<channel|>",
        ];
        let vocab = markers
            .iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), u32::try_from(id).unwrap()))
            .collect::<AHashMap<_, _>>();
        let tokenizer = Tokenizer::new(
            WordLevel::builder()
                .vocab(vocab)
                .unk_token("<unk>".to_string())
                .build()
                .unwrap(),
        );
        let template: ChatTemplate = serde_json::from_value(serde_json::json!({
            "eos_token": "<eos>",
            "chat_template": "<|turn>system\n<turn|>\n<|turn>model\n<|tool_response>{{ x }}<tool_response|>"
        }))
        .unwrap();

        // `<eos>` 1, the turn-closing `<turn|>` 4, and `<|tool_response>` 5 all end a generation
        assert_eq!(
            calculate_eos_tokens(&template, None, &tokenizer).unwrap(),
            vec![1, 4, 5]
        );
    }

    // a Harmony reply runs analysis, `<|end|>`, then its final message: only its return or a tool call ends it, even
    // where the generation config (a GGUF's end-of-turn id) names `<|end|>`
    #[test]
    fn a_harmony_turn_ends_on_return_or_call_only() {
        use ahash::AHashMap;
        use tokenizers::models::wordlevel::WordLevel;

        let markers = [
            "<unk>",
            "<|start|>",
            "<|channel|>",
            "<|message|>",
            "<|end|>",
            "<|return|>",
            "<|call|>",
        ];
        let vocab = markers
            .iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), u32::try_from(id).unwrap()))
            .collect::<AHashMap<_, _>>();
        let tokenizer = Tokenizer::new(
            WordLevel::builder()
                .vocab(vocab)
                .unk_token("<unk>".to_string())
                .build()
                .unwrap(),
        );
        let template: ChatTemplate = serde_json::from_value(serde_json::json!({
            "eos_token": "<|return|>",
            "chat_template": "<|start|>assistant<|channel|>final<|message|>{{ x }}<|end|><|return|><|call|>"
        }))
        .unwrap();
        let gen_conf: GenerationConfig =
            serde_json::from_value(serde_json::json!({ "eos_token_id": [5, 4] })).unwrap();
        assert!(template.is_harmony_format());
        assert_eq!(
            calculate_eos_tokens(&template, Some(&gen_conf), &tokenizer).unwrap(),
            vec![5, 6]
        );
    }

    // a Solar Open reply runs its thinking, `<|end|>`, then its content
    #[test]
    fn a_solar_open_turn_ends_on_flush_or_calls_only() {
        use ahash::AHashMap;
        use tokenizers::models::wordlevel::WordLevel;

        let markers = ["<|endoftext|>", "<|end|>", "<|flush|>", "<|calls|>"];
        let vocab = (0u32..).zip(markers).map(|(id, token)| (token.into(), id));
        let words = WordLevel::builder()
            .vocab(vocab.collect::<AHashMap<_, _>>())
            .unk_token("<|endoftext|>".to_string());
        let template: ChatTemplate = serde_json::from_value(serde_json::json!({
            "eos_token": "<|endoftext|>",
            "chat_template": "<|begin|>assistant<|think|>{{ x }}<|end|><|calls|>"
        }))
        .unwrap();
        let gen_conf: GenerationConfig =
            serde_json::from_value(serde_json::json!({ "eos_token_id": [0, 2, 3] })).unwrap();
        let tokenizer = Tokenizer::new(words.build().unwrap());
        assert_eq!(
            calculate_eos_tokens(&template, Some(&gen_conf), &tokenizer).unwrap(),
            vec![0, 2, 3]
        );
    }

    // K2 Horizon's GGUFs name only `<|endoftext|>`
    #[test]
    fn a_k2_horizon_turn_ends_where_its_template_ends_one() {
        use ahash::AHashMap;
        use tokenizers::models::wordlevel::WordLevel;

        const TURN_END: &str = "<|ifm|im_end|>";
        let vocab = AHashMap::from([
            ("<unk>".to_string(), 0),
            ("<|endoftext|>".to_string(), 1),
            (TURN_END.to_string(), 2),
        ]);
        let words = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_string());
        let template: ChatTemplate = serde_json::from_value(serde_json::json!({
            "eos_token": "<|endoftext|>",
            "chat_template": format!("{{{{ x }}}}{TURN_END}")
        }))
        .unwrap();
        assert_eq!(
            calculate_eos_tokens(&template, None, &Tokenizer::new(words.build().unwrap())).unwrap(),
            vec![1, 2]
        );
    }

    // a byte-level vocabulary keys "\n\n" as "ĊĊ": the generation config's end token is found by its key
    #[test]
    fn a_byte_level_end_token_is_found_by_its_vocabulary_key() {
        let tokens = ["<s>", "a", "\n", "\n\n"].map(|t| t.as_bytes().to_vec());
        let tokenizer = inference_gguf::rwkv_tokenizer::rwkv_world_tokenizer(&tokens).unwrap();
        let template: ChatTemplate =
            serde_json::from_value(serde_json::json!({ "chat_template": "{{ x }}" })).unwrap();
        let gen_conf: GenerationConfig =
            serde_json::from_value(serde_json::json!({ "eos_token_id": 3 })).unwrap();
        assert_eq!(
            calculate_eos_tokens(&template, Some(&gen_conf), &tokenizer).unwrap(),
            vec![3]
        );
    }

    #[test]
    fn generation_config_exposes_sampling_defaults() {
        let config: GenerationConfig = serde_json::from_str(
            r#"{
                "do_sample": true,
                "temperature": 1.0,
                "top_k": 32,
                "top_p": 0.9,
                "min_p": 0.05,
                "repetition_penalty": 1.1,
                "max_new_tokens": 512,
                "suppress_tokens": [258882, 258883]
            }"#,
        )
        .unwrap();

        let defaults = config.generation_defaults().unwrap();
        assert_eq!(defaults.do_sample, Some(true));
        assert_eq!(defaults.temperature, Some(1.0));
        assert_eq!(defaults.top_k, Some(32));
        assert_eq!(defaults.top_p, Some(0.9));
        assert_eq!(defaults.min_p, Some(0.05));
        assert_eq!(defaults.repetition_penalty, Some(1.1));
        assert_eq!(defaults.max_new_tokens, Some(512));
        assert_eq!(defaults.suppress_tokens, Some(vec![258882, 258883]));
    }

    #[test]
    fn generation_config_keeps_omitted_sampling_fields_unset() {
        let config: GenerationConfig = serde_json::from_str(
            r#"{
                "do_sample": true,
                "temperature": 1.0
            }"#,
        )
        .unwrap();

        let defaults = config.generation_defaults().unwrap();
        assert_eq!(defaults.do_sample, Some(true));
        assert_eq!(defaults.temperature, Some(1.0));
        assert_eq!(defaults.top_k, None);
        assert_eq!(defaults.top_p, None);
        assert_eq!(defaults.repetition_penalty, None);
        assert_eq!(defaults.max_new_tokens, None);
        assert_eq!(defaults.max_length, None);
        assert_eq!(defaults.suppress_tokens, None);
    }
}
