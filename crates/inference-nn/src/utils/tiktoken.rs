//! Byte-level BPE tokenizers over tiktoken's ranks.

use std::collections::HashMap;
use std::path::Path;

use ahash::AHashMap;
use anyhow::{Result, anyhow};
use base64::Engine;
use tokenizers::{
    AddedToken, SplitDelimiterBehavior, Tokenizer,
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::BpeBuilder,
    normalizers::NFC,
    pre_tokenizers::{
        PreTokenizerWrapper,
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

// tokenization_qwen.py: the specials follow the ranks
pub const QWEN_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN_SPECIALS: [&str; 3] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"];
const QWEN_EXTRA_SPECIALS: usize = 205;

fn bytes_to_unicode() -> AHashMap<u8, char> {
    // Create the mapping from bytes to unicode characters.
    // Matches Python's openai/tiktoken bytes_to_unicode().
    let mut bs: Vec<u8> = vec![];

    // Add printable ASCII range
    bs.extend((b'!'..=b'~').collect::<Vec<_>>());
    // Add extended Latin range 1
    bs.extend((0xA1u8..=0xACu8).collect::<Vec<_>>());
    // Add extended Latin range 2
    bs.extend((0xAEu8..=0xFFu8).collect::<Vec<_>>());

    // cs stores the unicode codepoints (may be > 255 for non-printable bytes)
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n: u32 = 0;

    // Add remaining bytes not in the initial ranges, mapping them to 256+
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    // Create the mapping
    let mut byte_encoder = AHashMap::new();
    for (b, c) in bs.iter().zip(cs.iter()) {
        byte_encoder.insert(*b, char::from_u32(*c).unwrap());
    }

    byte_encoder
}

fn token_bytes_to_string(bytes: &[u8], byte_encoder: &AHashMap<u8, char>) -> String {
    bytes.iter().map(|b| byte_encoder[b]).collect()
}

/// Lines of `<base64 token> <rank>`.
pub fn tiktoken_ranks(path: &Path) -> Result<HashMap<Vec<u8>, u32>> {
    let raw = std::fs::read_to_string(path)?;
    let mut bpe_ranks: HashMap<Vec<u8>, u32> = HashMap::new();
    for line in raw.lines().filter(|line| !line.is_empty()) {
        let (token, rank) = line
            .split_once(' ')
            .ok_or_else(|| anyhow!("tiktoken line without a rank: {line:?}"))?;
        let token = base64::engine::general_purpose::STANDARD.decode(token)?;
        bpe_ranks.insert(token, rank.parse()?);
    }
    Ok(bpe_ranks)
}

/// `qwen.tiktoken`, as Qwen 1 and YuE2 read it.
pub fn load_qwen_tiktoken(path: &Path) -> Result<Tokenizer> {
    let bpe_ranks = tiktoken_ranks(path)?;
    #[allow(clippy::cast_possible_truncation)]
    let first_special = bpe_ranks.len() as u32;
    let names = QWEN_SPECIALS
        .iter()
        .map(|name| name.to_string())
        .chain((0..QWEN_EXTRA_SPECIALS).map(|i| format!("<|extra_{i}|>")));
    let specials = names.zip(first_special..).collect();
    let mut tokenizer = bpe_from_ranks(&bpe_ranks, 0, specials, QWEN_PATTERN.to_string())?;
    tokenizer
        .with_normalizer(Some(NFC))
        .map_err(anyhow::Error::msg)?;
    Ok(tokenizer)
}

/// A byte-level BPE over tiktoken's ranks: ids are the ranks plus `offset`, merges come from each multi-byte token's
/// splits into two ranked pieces (as tiktoken.rs builds them), and `specials` are added under their own ids.
pub fn bpe_from_ranks(
    bpe_ranks: &HashMap<Vec<u8>, u32>,
    offset: u32,
    specials: Vec<(String, u32)>,
    pattern: String,
) -> Result<Tokenizer> {
    let byte_encoder = bytes_to_unicode();
    let named = |bytes: &[u8]| token_bytes_to_string(bytes, &byte_encoder);
    let mut vocab = AHashMap::new();
    for (token_bytes, rank) in bpe_ranks {
        vocab.insert(named(token_bytes), *rank + offset);
    }

    let mut merges = Vec::new();
    for (token, rank) in bpe_ranks {
        if token.len() == 1 {
            continue;
        }
        let mut local = Vec::new();
        for index in 1..token.len() {
            let piece_l = &token[..index];
            let piece_r = &token[index..];
            if let (Some(&rank_l), Some(&rank_r)) = (bpe_ranks.get(piece_l), bpe_ranks.get(piece_r))
            {
                local.push((piece_l.to_vec(), piece_r.to_vec(), *rank, rank_l, rank_r));
            }
        }
        local.sort_by_key(|(_, _, _, rank_l, rank_r)| (*rank_l, *rank_r));
        for (piece_l, piece_r, rank, _, _) in local {
            merges.push((piece_l, piece_r, rank));
        }
    }
    merges.sort_by_key(|(_, _, rank)| *rank);
    let merges: Vec<(String, String)> = merges
        .into_iter()
        .map(|(l, r, _)| (named(&l), named(&r)))
        .collect();

    for (name, id) in &specials {
        vocab.insert(name.clone(), *id);
    }
    let bpe_model = BpeBuilder::new()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(|e| anyhow!("Failed to build BPE model: {}", e))?;

    let mut tokenizer = Tokenizer::new(bpe_model);
    let split = Split::new(
        SplitPattern::Regex(pattern),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow!("Failed to create split pre-tokenizer: {}", e))?;
    // the split above is the whole pre-tokenization; ByteLevel only maps bytes, its GPT-2 regex would split again
    let byte_level = ByteLevel::new(false, true, false);
    let pre_tokenizer = Sequence::new(vec![
        PreTokenizerWrapper::Split(split),
        PreTokenizerWrapper::ByteLevel(byte_level),
    ]);
    tokenizer.with_pre_tokenizer(Some(pre_tokenizer));
    tokenizer.with_decoder(Some(ByteLevelDecoder::new(true, false, false)));
    tokenizer
        .add_special_tokens(
            specials
                .into_iter()
                .map(|(name, _)| AddedToken::from(name, true)),
        )
        .map_err(anyhow::Error::msg)?;

    Ok(tokenizer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bytes_to_unicode() {
        let byte_encoder = bytes_to_unicode();

        // Test that we have mappings for all 256 bytes
        assert_eq!(byte_encoder.len(), 256);

        // Test specific mappings
        assert_eq!(byte_encoder[&b'h'], 'h');
        assert_eq!(byte_encoder[&b'e'], 'e');
        assert_eq!(byte_encoder[&b'l'], 'l');
        assert_eq!(byte_encoder[&b'o'], 'o');

        // Test that all bytes map to valid chars
        for b in 0u8..=255 {
            assert!(byte_encoder.contains_key(&b));
        }
    }

    #[test]
    fn test_token_bytes_to_string() {
        let test_bytes = b"hello";
        let result = token_bytes_to_string(test_bytes, &bytes_to_unicode());
        assert_eq!(result, "hello");
    }

    // every byte, then `<a`: the pattern keeps `<a` one piece, which GPT-2's regex would split into `<` and `a`
    const MERGED: &[u8] = b"<a";
    const MERGED_RANK: u32 = 256;

    #[test]
    fn a_qwen_tiktoken_file_merges_by_rank_and_ids_its_specials_after_the_ranks()
    -> anyhow::Result<()> {
        let encode = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
        let mut ranks = (0..=u8::MAX)
            .map(|byte| format!("{} {byte}", encode(&[byte])))
            .collect::<Vec<_>>();
        ranks.push(format!("{} {MERGED_RANK}", encode(MERGED)));
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("qwen.tiktoken");
        std::fs::write(&path, ranks.join("\n"))?;
        let tokenizer = load_qwen_tiktoken(&path)?;
        let im_start = MERGED_RANK + 2;
        let encoding = tokenizer
            .encode("<|im_start|><a b", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(
            encoding.get_ids(),
            [im_start, MERGED_RANK, u32::from(b' '), u32::from(b'b')]
        );
        assert_eq!(
            tokenizer.token_to_id("<|extra_204|>"),
            Some(MERGED_RANK + 1 + 3 + 204)
        );
        Ok(())
    }
}
