use std::sync::Arc;

use anyhow::Result;
use llguidance::{ParserFactory, api::TopLevelGrammar};
use tokenizers::{Tokenizer, decoders::DecoderWrapper};

use crate::Constraint;

mod byte_tokenizer;
use byte_tokenizer::{ByteTokenizer, ByteTokenizerEnv};

// an ended grammar allows only its EOS tokens; a name-guessed one the model never stops on (a pad) is sampled as text
pub fn build_llg_factory(mut tokenizer: Tokenizer, eos: &[u32]) -> Result<Arc<ParserFactory>> {
    let decoder = match tokenizer.get_decoder() {
        Some(DecoderWrapper::Sequence(sequence)) if sequence.get_decoders().len() == 1 => {
            match &sequence.get_decoders()[0] {
                DecoderWrapper::ByteLevel(decoder) => Some(DecoderWrapper::ByteLevel(*decoder)),
                _ => None,
            }
        }
        _ => None,
    };
    if let Some(decoder) = decoder {
        tokenizer.with_decoder(Some(decoder));
    }

    // Collect special token info before from_tokenizer() consumes the tokenizer.
    let added_special: Vec<(u32, String)> = tokenizer
        .get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, at)| at.special)
        .map(|(id, at)| (id, at.content))
        .collect();

    // toktrie marks every added token special; unmark non-special ones (e.g. OTSL <fcel>) like transformers does.
    let added_nonspecial: Vec<u32> = tokenizer
        .get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, at)| !at.special)
        .map(|(id, _)| id)
        .collect();

    let bt = ByteTokenizer::from_tokenizer(tokenizer)?;
    let info = bt.tokrx_info();
    let mut token_bytes = bt.token_bytes();

    // Fix up special tokens that from_tokenizer() may have missed.
    // Tekken tokenizers add special tokens to the BPE base vocab first, which can
    // prevent the toktrie builder from applying the SPECIAL_TOKEN_MARKER prefix.
    for (id, content) in &added_special {
        let idx = *id as usize;
        if idx < token_bytes.len()
            && (token_bytes[idx].is_empty()
                || token_bytes[idx][0] != toktrie::TokTrie::SPECIAL_TOKEN_MARKER)
        {
            let mut bytes = content.as_bytes().to_vec();
            bytes.insert(0, toktrie::TokTrie::SPECIAL_TOKEN_MARKER);
            token_bytes[idx] = bytes;
        }
    }

    for id in &added_nonspecial {
        let idx = *id as usize;
        if idx < token_bytes.len()
            && token_bytes[idx].first() == Some(&toktrie::TokTrie::SPECIAL_TOKEN_MARKER)
        {
            token_bytes[idx].remove(0);
        }
    }

    let mut tok_trie = toktrie::TokTrie::from(&info, &token_bytes);
    let eos: Vec<u32> = eos
        .iter()
        .copied()
        .filter(|&id| (id as usize) < token_bytes.len())
        .collect();
    if !eos.is_empty() {
        tok_trie = tok_trie.with_eos_tokens(&eos);
    }
    let env = ByteTokenizerEnv {
        tokenizer: bt,
        tok_trie,
    }
    .into_env();
    let factory = ParserFactory::new_simple(&env)?;
    Ok(Arc::new(factory))
}

pub fn llg_grammar_from_constraint(constraint: &Constraint) -> Result<Option<TopLevelGrammar>> {
    let grm = match constraint {
        Constraint::Regex(regex) => TopLevelGrammar::from_regex(regex),
        Constraint::Lark(lark) => TopLevelGrammar::from_lark(lark.clone()),
        Constraint::JsonSchema(value) => TopLevelGrammar::from_json_schema(value.clone()),
        Constraint::Llguidance(value) => value.clone(),
        Constraint::None => return Ok(None),
    };
    Ok(Some(grm))
}

pub fn constraint_from_llg_grammar(
    factory: &ParserFactory,
    grm: TopLevelGrammar,
) -> Result<llguidance::Matcher> {
    let parser = factory.create_parser(grm)?;
    Ok(llguidance::Matcher::new(Ok(parser)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_nn::utils::tokenizer::tokenizer_from_file;

    // Mirrors build_llg_factory; `apply_fix=false` leaves every added token special-marked, as toktrie does.
    fn build_trie(mut tokenizer: Tokenizer, apply_fix: bool) -> toktrie::TokTrie {
        let decoder = match tokenizer.get_decoder() {
            Some(DecoderWrapper::Sequence(sequence)) if sequence.get_decoders().len() == 1 => {
                match &sequence.get_decoders()[0] {
                    DecoderWrapper::ByteLevel(decoder) => Some(DecoderWrapper::ByteLevel(*decoder)),
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some(decoder) = decoder {
            tokenizer.with_decoder(Some(decoder));
        }
        let added_special: Vec<(u32, String)> = tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .filter(|(_, at)| at.special)
            .map(|(id, at)| (id, at.content))
            .collect();
        let added_nonspecial: Vec<u32> = tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .filter(|(_, at)| !at.special)
            .map(|(id, _)| id)
            .collect();
        let bt = ByteTokenizer::from_tokenizer(tokenizer).unwrap();
        let info = bt.tokrx_info();
        let mut token_bytes = bt.token_bytes();
        for (id, content) in &added_special {
            let idx = *id as usize;
            if idx < token_bytes.len()
                && (token_bytes[idx].is_empty()
                    || token_bytes[idx][0] != toktrie::TokTrie::SPECIAL_TOKEN_MARKER)
            {
                let mut bytes = content.as_bytes().to_vec();
                bytes.insert(0, toktrie::TokTrie::SPECIAL_TOKEN_MARKER);
                token_bytes[idx] = bytes;
            }
        }
        if apply_fix {
            for id in &added_nonspecial {
                let idx = *id as usize;
                if idx < token_bytes.len()
                    && token_bytes[idx].first() == Some(&toktrie::TokTrie::SPECIAL_TOKEN_MARKER)
                {
                    token_bytes[idx].remove(0);
                }
            }
        }
        toktrie::TokTrie::from(&info, &token_bytes)
    }

    fn dec(trie: &toktrie::TokTrie, id: u32) -> String {
        String::from_utf8_lossy(&trie.decode_ext(&[id], false)).into_owned()
    }

    // Env-gated on local tokenizer files, so it skips in CI.
    #[test]
    fn honors_tokenizer_special_flag() {
        if let Ok(p) = std::env::var("REGRESSION_PADDLE_TOK") {
            let tok = tokenizer_from_file(p.as_ref()).unwrap();
            let fcel = tok.token_to_id("<fcel>").unwrap();
            let eos = tok.token_to_id("</s>").unwrap();
            let imend = tok.token_to_id("<|IMAGE_END|>").unwrap();
            let (before, after) = (build_trie(tok.clone(), false), build_trie(tok, true));
            println!(
                "paddle <fcel>  before={:?} after={:?}",
                dec(&before, fcel),
                dec(&after, fcel)
            );
            println!(
                "paddle </s>    before={:?} after={:?}",
                dec(&before, eos),
                dec(&after, eos)
            );
            println!(
                "paddle IMG_END before={:?} after={:?}",
                dec(&before, imend),
                dec(&after, imend)
            );
            assert!(
                dec(&before, fcel).is_empty(),
                "pre-fix drops the non-special OTSL token"
            );
            assert_eq!(
                dec(&after, fcel),
                "<fcel>",
                "fix keeps non-special content token"
            );
            assert!(
                dec(&after, eos).is_empty(),
                "special=true </s> still dropped"
            );
            assert!(
                dec(&after, imend).is_empty(),
                "special=true image token still dropped"
            );
        }
        if let Ok(p) = std::env::var("REGRESSION_QWEN_TOK") {
            let tok = tokenizer_from_file(p.as_ref()).unwrap();
            let im_start = tok.token_to_id("<|im_start|>").unwrap();
            let im_end = tok.token_to_id("<|im_end|>").unwrap();
            let tool = tok.token_to_id("<tool_call>").unwrap();
            let (before, after) = (build_trie(tok.clone(), false), build_trie(tok, true));
            println!(
                "qwen im_start  before={:?} after={:?}",
                dec(&before, im_start),
                dec(&after, im_start)
            );
            println!(
                "qwen tool_call before={:?} after={:?}",
                dec(&before, tool),
                dec(&after, tool)
            );
            assert!(
                dec(&before, im_start).is_empty() && dec(&after, im_start).is_empty(),
                "chat delimiter <|im_start|> (special=true) stays dropped before AND after"
            );
            assert!(
                dec(&after, im_end).is_empty(),
                "chat delimiter <|im_end|> stays dropped"
            );
        }
    }

    // Both <x> (special=false) and <s> (special=true) are <...>-shaped, so from_tokenizer marks both.
    #[test]
    fn honors_special_flag_inline_fixture() {
        use tokenizers::{
            AddedToken, decoders::byte_level::ByteLevel as ByteLevelDecoder,
            models::bpe::BpeBuilder,
        };
        let vocab = ahash::AHashMap::from([("a".to_string(), 0u32)]);
        let bpe = BpeBuilder::new()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(bpe);
        tok.with_decoder(Some(ByteLevelDecoder::new(true, false, false)));
        tok.add_tokens([
            AddedToken::from("<x>", false),
            AddedToken::from("<s>", true),
        ])
        .unwrap();
        let x = tok.token_to_id("<x>").unwrap();
        let s = tok.token_to_id("<s>").unwrap();
        let before = build_trie(tok.clone(), false);
        let after = build_trie(tok, true);
        assert!(
            dec(&before, x).is_empty(),
            "pre-fix: <...> heuristic drops the special=false token"
        );
        assert_eq!(
            dec(&after, x),
            "<x>",
            "fix keeps the special=false content token"
        );
        assert!(
            dec(&after, s).is_empty(),
            "special=true token stays dropped"
        );
    }

    // a grammar that has ended must end on the model's stop token, not the tokenizer's name-guessed `<|endoftext|>`
    #[test]
    fn an_ended_grammar_allows_each_model_eos_not_a_pad() {
        use tokenizers::{
            AddedToken, decoders::byte_level::ByteLevel as ByteLevelDecoder,
            models::bpe::BpeBuilder,
        };
        let vocab = ahash::AHashMap::from([("a".to_string(), 0u32)]);
        let bpe = BpeBuilder::new()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(bpe);
        tok.with_decoder(Some(ByteLevelDecoder::new(true, false, false)));
        tok.add_tokens([
            AddedToken::from("<|endoftext|>", true),
            AddedToken::from("<|stop_here|>", true),
            AddedToken::from("<|turn_over|>", true),
        ])
        .unwrap();
        let pad = tok.token_to_id("<|endoftext|>").unwrap();
        let stop = tok.token_to_id("<|stop_here|>").unwrap();
        let turn_over = tok.token_to_id("<|turn_over|>").unwrap();
        let factory = build_llg_factory(tok, &[stop, turn_over]).unwrap();
        let mut matcher =
            constraint_from_llg_grammar(&factory, TopLevelGrammar::from_regex("a")).unwrap();
        matcher.consume_token(0).unwrap();
        let mask = matcher.compute_mask_or_eos().unwrap();
        for eos in [stop, turn_over] {
            assert!(
                mask.is_allowed(eos),
                "each EOS of the model's ends the grammar"
            );
        }
        assert!(!mask.is_allowed(pad), "the pad is never sampled");
    }
}
