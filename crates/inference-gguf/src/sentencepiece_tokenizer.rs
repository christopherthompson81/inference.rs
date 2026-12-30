//! The tokenizer of a checkpoint that ships SentencePiece's model file alone: a unigram one (PLaMo 1, T5, mT5) or
//! InternLM's BPE one.

use std::collections::BTreeMap;

use ahash::AHashMap;
use anyhow::{Context, Result};
use tokenizers::decoders::{
    byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as Decoders,
};
use tokenizers::models::{bpe::BpeBuilder, unigram::Unigram};
use tokenizers::normalizers::{Sequence, precompiled::Precompiled, replace::Replace};
use tokenizers::pre_tokenizers::{
    metaspace::{Metaspace, PrependScheme},
    sequence::Sequence as PreTokenizers,
    whitespace::WhitespaceSplit,
};
use tokenizers::processors::template::TemplateProcessing;
use tokenizers::{
    AddedToken, DecoderWrapper, ModelWrapper, NormalizerWrapper, PreTokenizerWrapper, Tokenizer,
};

use crate::gguf_tokenizer::{leading_bos, merges_by_score, spell_merged_bytes};
use crate::hf_convert::vocab::{
    SpmPiece, TOKEN_BYTE, TOKEN_CONTROL, TOKEN_NORMAL, TOKEN_UNKNOWN, TOKEN_USER_DEFINED,
    parse_sentencepiece_model,
};

pub const SENTENCEPIECE_FILE: &str = "tokenizer.model";
/// The name T5's checkpoints give it.
pub const SPIECE_FILE: &str = "spiece.model";
const UNIGRAM: u64 = 1;
const BPE: u64 = 2;
const SPACE_MARK: char = '\u{2581}';
// what SentencePiece scores a user-defined piece for each byte past its first, whatever the file has
const USER_DEFINED_BYTE_SCORE: f64 = 0.1;
// the unigram model matches every piece it holds, SentencePiece none of the special and byte ones
const UNMATCHABLE_SCORE: f64 = -1000.0;

#[allow(clippy::cast_precision_loss)]
fn score(piece: &SpmPiece) -> f64 {
    match piece.kind {
        TOKEN_USER_DEFINED => piece.text.len().saturating_sub(1) as f64 * USER_DEFINED_BYTE_SCORE,
        TOKEN_UNKNOWN | TOKEN_CONTROL | TOKEN_BYTE => UNMATCHABLE_SCORE,
        _ => f64::from(piece.score),
    }
}

fn replace(pattern: &str, content: &str) -> Result<Replace> {
    Replace::new(pattern, content).map_err(anyhow::Error::msg)
}

fn charsmap(bytes: &[u8]) -> Result<Option<NormalizerWrapper>> {
    if bytes.is_empty() {
        return Ok(None);
    }
    let charsmap = Precompiled::from(bytes).map_err(anyhow::Error::msg)?;
    Ok(Some(NormalizerWrapper::Precompiled(charsmap)))
}

/// Makes `tokenizer` read text as SentencePiece does when it drops extra spaces: words, each after one space mark.
pub(crate) fn read_as_words(tokenizer: &mut Tokenizer, charsmap_bytes: &[u8]) -> Result<()> {
    let mark = Metaspace::new(SPACE_MARK, PrependScheme::Always, true);
    tokenizer
        .with_normalizer(charsmap(charsmap_bytes)?)
        .map_err(anyhow::Error::msg)?;
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(PreTokenizers::new(
        vec![WhitespaceSplit.into(), mark.clone().into()],
    ))));
    tokenizer.with_decoder(Some(DecoderWrapper::Metaspace(mark)));
    Ok(())
}

fn unigram_model(pieces: &[SpmPiece]) -> Result<ModelWrapper> {
    let unknown = pieces.iter().position(|piece| piece.kind == TOKEN_UNKNOWN);
    let vocab = pieces
        .iter()
        .map(|piece| (piece.text.clone(), score(piece)))
        .collect();
    let model = Unigram::from(vocab, unknown, has_bytes(pieces)).map_err(anyhow::Error::msg)?;
    Ok(ModelWrapper::Unigram(model))
}

fn bpe_model(pieces: &[SpmPiece]) -> Result<ModelWrapper> {
    let mut vocab = pieces
        .iter()
        .map(|piece| piece.text.clone())
        .zip(0..)
        .collect::<AHashMap<String, u32>>();
    // text spelling a user-defined piece is taken before any merge
    let merged = pieces
        .iter()
        .filter(|piece| piece.kind == TOKEN_NORMAL)
        .map(|piece| (piece.text.as_str(), piece.score))
        .collect::<Vec<_>>();
    spell_merged_bytes(merged.iter().map(|(piece, _)| *piece), &mut vocab);
    let merges = merges_by_score(&merged, &vocab);
    let mut model = BpeBuilder::new()
        .vocab_and_merges(vocab, merges)
        .fuse_unk(true)
        .byte_fallback(has_bytes(pieces));
    if let Some(unknown) = pieces.iter().find(|piece| piece.kind == TOKEN_UNKNOWN) {
        model = model.unk_token(unknown.text.clone());
    }
    Ok(ModelWrapper::BPE(
        model.build().map_err(anyhow::Error::msg)?,
    ))
}

fn has_bytes(pieces: &[SpmPiece]) -> bool {
    pieces.iter().any(|piece| piece.kind == TOKEN_BYTE)
}

/// What a checkpoint's `tokenizer_config.json` adds around its SentencePiece vocabulary.
#[derive(Clone, Debug, Default)]
pub struct SentencePieceExtras<'a> {
    /// The piece starting each text.
    pub bos: Option<&'a str>,
    /// The piece ending each text.
    pub eos: Option<&'a str>,
    /// T5's `<extra_id_N>`, numbered down from the end of the vocabulary.
    pub extra_ids: usize,
    /// The special tokens by id, which rename the file's pieces and follow them.
    pub special: BTreeMap<u32, String>,
}

/// The tokenizer in the SentencePiece model file `bytes`.
pub fn sentencepiece_tokenizer(bytes: &[u8], extras: SentencePieceExtras<'_>) -> Result<Tokenizer> {
    let mut spm = parse_sentencepiece_model(bytes)?;
    let as_words = spm.remove_extra_whitespaces;
    if spm.add_dummy_prefix != as_words || (as_words && spm.model_type != UNIGRAM) {
        anyhow::bail!(
            "the SentencePiece file is neither a model over text as it is nor a unigram one over words; this model \
             needs a tokenizer.json"
        );
    }
    for (&id, name) in &extras.special {
        if let Some(piece) = spm.pieces.get_mut(id as usize) {
            piece.text.clone_from(name);
            if piece.kind != TOKEN_UNKNOWN {
                piece.kind = TOKEN_CONTROL;
            }
        }
    }
    let position = |found: &dyn Fn(&SpmPiece) -> bool| spm.pieces.iter().position(found);
    let bpe = spm.model_type == BPE;
    let model = match spm.model_type {
        UNIGRAM => unigram_model(&spm.pieces)?,
        BPE => bpe_model(&spm.pieces)?,
        other => anyhow::bail!("a SentencePiece file of model type {other} is not supported"),
    };
    let mut tokenizer = Tokenizer::new(model);

    if as_words {
        read_as_words(&mut tokenizer, &spm.precompiled_charsmap)?;
    } else {
        let mut normalizers = Vec::from_iter(charsmap(&spm.precompiled_charsmap)?);
        normalizers.push(replace(" ", &SPACE_MARK.to_string())?.into());
        tokenizer
            .with_normalizer(Some(NormalizerWrapper::Sequence(Sequence::new(
                normalizers,
            ))))
            .map_err(anyhow::Error::msg)?;
        tokenizer.with_decoder(Some(DecoderWrapper::Sequence(Decoders::new(vec![
            replace(&SPACE_MARK.to_string(), " ")?.into(),
            ByteFallback::default().into(),
            Fuse::default().into(),
        ]))));
    }
    let id_of = |name: &str| -> Result<u32> {
        let id = position(&|piece| piece.text == name)
            .with_context(|| format!("{name} is not a piece"))?;
        Ok(u32::try_from(id)?)
    };
    if let Some(name) = extras.bos {
        tokenizer.with_post_processor(Some(leading_bos(id_of(name)?, name)?));
    } else if let Some(name) = extras.eos {
        let ends = TemplateProcessing::builder()
            .try_single(format!("$A:0 {name}:0"))
            .map_err(anyhow::Error::msg)?
            .try_pair(format!("$A:0 {name}:0 $B:0 {name}:0"))
            .map_err(anyhow::Error::msg)?
            .special_tokens(vec![(name.to_string(), id_of(name)?)])
            .build()
            .map_err(anyhow::Error::msg)?;
        tokenizer.with_post_processor(Some(ends));
    }

    // a line break is a piece of its own, which the charsmap would make a space; the unigram scores place marked ones
    let literal = |piece: &&SpmPiece| {
        piece.kind == TOKEN_USER_DEFINED && (bpe || !piece.text.contains(SPACE_MARK))
    };
    let literals = spm.pieces.iter().filter(literal);
    tokenizer
        .add_tokens(
            literals.map(|piece| AddedToken::from(piece.text.clone(), false).normalized(bpe)),
        )
        .map_err(anyhow::Error::msg)?;
    let controls = spm
        .pieces
        .iter()
        .filter(|piece| matches!(piece.kind, TOKEN_UNKNOWN | TOKEN_CONTROL))
        .map(|piece| &piece.text);
    let first_new = u32::try_from(spm.pieces.len())?;
    let following = extras.special.range(first_new..).map(|(_, name)| name);
    tokenizer
        .add_special_tokens(
            controls
                .chain(following)
                .map(|name| AddedToken::from(name.clone(), true).normalized(false)),
        )
        .map_err(anyhow::Error::msg)?;
    let extra_ids = (0..extras.extra_ids)
        .rev()
        .map(|n| AddedToken::from(format!("<extra_id_{n}>"), true).normalized(false));
    tokenizer
        .add_special_tokens(extra_ids)
        .map_err(anyhow::Error::msg)?;
    Ok(tokenizer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf_convert::vocab::tests::encode_spm_model;

    // trainer_spec { model_type: UNIGRAM }, normalizer_spec { add_dummy_prefix, remove_extra_whitespaces: false }
    const SPECS: [u8; 10] = [0x12, 2, 0x18, 1, 0x1a, 4, 0x18, 0, 0x20, 0];

    #[test]
    fn a_unigram_file_encodes_as_sentencepiece_does() -> Result<()> {
        let bytes: Vec<String> = (0..=u8::MAX)
            .map(|byte| format!("<0x{byte:02X}>"))
            .collect();
        let mut pieces = vec![
            ("<unk>", 0.0, TOKEN_UNKNOWN),
            ("<s>", 0.0, TOKEN_CONTROL),
            ("\u{2581}\u{2581}", 0.0, TOKEN_USER_DEFINED),
            ("\n", 0.0, TOKEN_USER_DEFINED),
            ("\u{2581}", -2.0, TOKEN_NORMAL),
            ("a", -3.0, TOKEN_NORMAL),
            ("b", -3.0, TOKEN_NORMAL),
            ("ab", -7.0, TOKEN_NORMAL),
            ("\u{2581}b", -4.5, TOKEN_NORMAL),
            ("\u{2581}\u{2581}b", -2.55, TOKEN_NORMAL),
        ];
        pieces.extend(bytes.iter().map(|byte| (byte.as_str(), 0.0, TOKEN_BYTE)));
        let mut file = encode_spm_model(&pieces);
        file.extend(SPECS);
        let tokenizer = sentencepiece_tokenizer(
            &file,
            SentencePieceExtras {
                bos: Some("<s>"),
                ..Default::default()
            },
        )?;
        // the ids are sentencepiece 0.2's for the same file
        for (text, expected) in [
            ("ab", vec![5, 6]),
            ("a b", vec![5, 8]),
            ("a  b", vec![5, 2, 6]),
            (" a\n b", vec![4, 5, 3, 8]),
            ("a   a", vec![5, 4, 2, 5]),
            ("\u{e9}a", vec![205, 179, 5]),
        ] {
            let encoding = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
            assert_eq!(encoding.get_ids(), expected, "{text:?}");
            let decoded = tokenizer
                .decode(&expected, false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(decoded, text);
        }
        let started = tokenizer.encode("a", true).map_err(anyhow::Error::msg)?;
        assert_eq!(started.get_ids(), [1, 5]);
        Ok(())
    }

    // trainer_spec { model_type: BPE }, normalizer_spec as above
    const BPE_SPECS: [u8; 10] = [0x12, 2, 0x18, 2, 0x1a, 4, 0x18, 0, 0x20, 0];

    #[test]
    fn a_bpe_file_encodes_as_sentencepiece_does() -> Result<()> {
        let bytes: Vec<String> = (0..=u8::MAX)
            .map(|byte| format!("<0x{byte:02X}>"))
            .collect();
        let mut pieces = vec![
            ("<unk>", 0.0, TOKEN_UNKNOWN),
            ("<s>", 0.0, TOKEN_CONTROL),
            ("[SPARE_0]", 0.0, TOKEN_USER_DEFINED),
            ("\u{2581}\u{2581}a", 0.0, TOKEN_USER_DEFINED),
            ("\n", 0.0, TOKEN_USER_DEFINED),
            ("bc", 0.0, TOKEN_USER_DEFINED),
            ("ab", -1.0, TOKEN_NORMAL),
            ("\u{2581}a", -2.0, TOKEN_NORMAL),
            ("abb", -3.0, TOKEN_NORMAL),
            ("\u{2581}b", -4.0, TOKEN_NORMAL),
            ("cd", -0.5, TOKEN_NORMAL),
            ("bcd", -0.6, TOKEN_NORMAL),
            ("\u{2581}", -10.0, TOKEN_NORMAL),
            ("a", -11.0, TOKEN_NORMAL),
            ("b", -12.0, TOKEN_NORMAL),
            ("c", -13.0, TOKEN_NORMAL),
            ("d", -14.0, TOKEN_NORMAL),
        ];
        pieces.extend(bytes.iter().map(|byte| (byte.as_str(), 0.0, TOKEN_BYTE)));
        let mut file = encode_spm_model(&pieces);
        file.extend(BPE_SPECS);
        let special = [(2, "<img>"), (273, "<box>")]
            .map(|(id, name)| (id, name.to_string()))
            .into();
        let tokenizer = sentencepiece_tokenizer(
            &file,
            SentencePieceExtras {
                bos: Some("<s>"),
                special,
                ..Default::default()
            },
        )?;
        // the ids are sentencepiece 0.2.3's for the same file, the last one's specials its config's
        for (text, expected) in [
            ("ab", vec![6]),
            (" ab b", vec![12, 6, 9]),
            ("abb  ab", vec![8, 3, 14]),
            ("bcd cd", vec![5, 16, 12, 10]),
            ("a\n b", vec![13, 4, 9]),
            ("\u{e9}a", vec![212, 186, 13]),
            ("ab<img> b<box>", vec![6, 2, 9, 273]),
        ] {
            let encoding = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
            assert_eq!(encoding.get_ids(), expected, "{text:?}");
            let decoded = tokenizer
                .decode(&expected, false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(decoded, text);
        }
        let started = tokenizer.encode("a", true).map_err(anyhow::Error::msg)?;
        assert_eq!(started.get_ids(), [1, 13]);
        Ok(())
    }

    #[test]
    fn a_bpe_file_merges_the_characters_it_has_as_bytes_alone() -> Result<()> {
        let bytes: Vec<String> = (0..=u8::MAX)
            .map(|byte| format!("<0x{byte:02X}>"))
            .collect();
        let mut pieces = vec![
            ("<unk>", 0.0, TOKEN_UNKNOWN),
            ("<s>", 0.0, TOKEN_CONTROL),
            ("ab", -1.0, TOKEN_NORMAL),
            ("\u{2581}a", -2.0, TOKEN_NORMAL),
            ("abc", -3.0, TOKEN_NORMAL),
            ("\u{2581}", -4.0, TOKEN_NORMAL),
        ];
        pieces.extend(bytes.iter().map(|byte| (byte.as_str(), 0.0, TOKEN_BYTE)));
        let mut file = encode_spm_model(&pieces);
        file.extend(BPE_SPECS);
        let tokenizer = sentencepiece_tokenizer(&file, SentencePieceExtras::default())?;
        // the ids are sentencepiece 0.2.2's for the same file
        for (text, expected) in [
            ("abc", vec![4]),
            (" a b", vec![3, 5, 104]),
            ("bab d", vec![104, 2, 5, 106]),
            ("ca\n", vec![105, 103, 16]),
        ] {
            let encoding = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
            assert_eq!(encoding.get_ids(), expected, "{text:?}");
            let decoded = tokenizer
                .decode(&expected, false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(decoded, text);
        }
        Ok(())
    }

    // trainer_spec { model_type: UNIGRAM }, normalizer_spec { add_dummy_prefix, remove_extra_whitespaces }
    const WORD_SPECS: [u8; 10] = [0x12, 2, 0x18, 1, 0x1a, 4, 0x18, 1, 0x20, 1];

    fn word_file() -> Vec<u8> {
        let mut file = encode_spm_model(&[
            ("<pad>", 0.0, TOKEN_CONTROL),
            ("</s>", 0.0, TOKEN_CONTROL),
            ("<unk>", 0.0, TOKEN_UNKNOWN),
            ("\u{2581}", -2.0, TOKEN_NORMAL),
            ("\u{2581}a", -3.0, TOKEN_NORMAL),
            ("b", -3.0, TOKEN_NORMAL),
            ("a", -4.0, TOKEN_NORMAL),
        ]);
        file.extend(WORD_SPECS);
        file
    }

    #[test]
    fn a_t5_file_reads_words_and_numbers_its_extra_ids_down() -> Result<()> {
        let extras = SentencePieceExtras {
            eos: Some("</s>"),
            extra_ids: 3,
            ..Default::default()
        };
        let tokenizer = sentencepiece_tokenizer(&word_file(), extras)?;
        // the ids are transformers' T5Tokenizer's for the same file
        for (text, expected) in [
            ("a  b", vec![4, 3, 5, 1]),
            (" ab  ", vec![4, 5, 1]),
            ("", vec![1]),
            ("a<extra_id_0> b<extra_id_2>", vec![4, 9, 3, 5, 7, 1]),
            ("a</s>\nb", vec![4, 1, 3, 5, 1]),
        ] {
            let encoding = tokenizer.encode(text, true).map_err(anyhow::Error::msg)?;
            assert_eq!(encoding.get_ids(), expected, "{text:?}");
        }
        assert_eq!(
            tokenizer
                .decode(&[4, 5, 4, 1], true)
                .map_err(anyhow::Error::msg)?,
            "ab a"
        );
        Ok(())
    }

    #[test]
    fn a_file_that_only_trims_spaces_is_refused() {
        let mut file = word_file();
        let prefix = file.len() - 3;
        file[prefix] = 0;
        assert!(sentencepiece_tokenizer(&file, SentencePieceExtras::default()).is_err());
    }
}
