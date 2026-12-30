//! llama.cpp's Chatterbox and Turbo: T3 as a language model of the text's tokens and the speech's, and the rest as its
//! mmproj, with the built-in voice as the embeddings T3 makes of it.

use std::collections::HashMap;
use std::path::PathBuf;

use inference_quant::GgufArchive;
use inference_tensor::{DType, Device, Tensor};
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::{AddedToken, Tokenizer};

use super::{CANGJIE_TABLE, EarWeights, Edition, Heard, Parts, Voice, text::SPACE};
use crate::gguf_layout::{
    Family, FileLayout, Found, GgufLayout, Opened, Rule, Step, Told, made, named,
};
use crate::llama_cpp::{Vocabulary, shape};

// both name their first speech token so, and the text's come before it
const FIRST_SPEECH: &str = "<|speech_0|>";
// the rows of the text's tokens, then of the speech's
const EMBEDDINGS: &str = "token_embd.";
const HEADS: &str = "output.";
const HEAD: Step = Step::HeadHalvesInterleaved(super::t3::HEAD_DIM);

const VOICE: &str = "voice.default";
const VOICE_TOKENS: &str = "voice.default.ref_tokens";
const VOICE_MEL: &str = "voice.default.ref_feat";
const VOICE_XVECTOR: &str = "voice.default.ref_spk";

const UNKNOWN: &str = "[UNK]";
// the converter keeps the space as itself
const BYTE_SPACE: &str = " ";
// the characters of the published tokenizer that the older copy the converter reads has no names for, and a text can hold
const LATER: [(usize, &str); 3] = [(2065, "\u{20b9}"), (2352, "\u{20ac}"), (2430, "\u{266d}")];

const MMPROJ: FileLayout = FileLayout {
    architecture: "clip",
    told: Told::Key("clip.gen.audio.projector_type", "chatterbox"),
    rules: &MMPROJ_RULES,
    // a copy of the text model's
    aside: &[VOICE, "a.gen.code.out_embd."],
};

pub static MULTILINGUAL: GgufLayout = GgufLayout {
    name: "llama.cpp's Chatterbox",
    family: Family::Chatterbox,
    files: &[
        FileLayout {
            architecture: "llama",
            told: Told::Token(FIRST_SPEECH),
            rules: &MULTILINGUAL_T3,
            // the scaling's factors, which T3 knows
            aside: &["rope_freqs.", EMBEDDINGS, HEADS],
        },
        MMPROJ,
    ],
};

pub static TURBO: GgufLayout = GgufLayout {
    name: "llama.cpp's Chatterbox Turbo",
    family: Family::Chatterbox,
    files: &[
        FileLayout {
            architecture: "gpt2",
            told: Told::Token(FIRST_SPEECH),
            rules: &TURBO_T3,
            aside: &[EMBEDDINGS, HEADS],
        },
        MMPROJ,
    ],
};

const MULTILINGUAL_T3: [Rule; 10] = [
    named("output_norm.", "tfmr.norm."),
    named("blk.*.attn_norm.", "tfmr.layers.*.input_layernorm."),
    made("blk.*.attn_q.", "tfmr.layers.*.self_attn.q_proj.", &[HEAD]),
    made("blk.*.attn_k.", "tfmr.layers.*.self_attn.k_proj.", &[HEAD]),
    named("blk.*.attn_v.", "tfmr.layers.*.self_attn.v_proj."),
    named("blk.*.attn_output.", "tfmr.layers.*.self_attn.o_proj."),
    named("blk.*.ffn_norm.", "tfmr.layers.*.post_attention_layernorm."),
    named("blk.*.ffn_gate.", "tfmr.layers.*.mlp.gate_proj."),
    named("blk.*.ffn_up.", "tfmr.layers.*.mlp.up_proj."),
    named("blk.*.ffn_down.", "tfmr.layers.*.mlp.down_proj."),
];

// the matrices stay `[out, in]`, not as a `Conv1D`'s: T3 only turns those of the published files
const TURBO_T3: [Rule; 8] = [
    named("output_norm.", "tfmr.ln_f."),
    named("position_embd.", "tfmr.wpe."),
    named("blk.*.attn_norm.", "tfmr.h.*.ln_1."),
    named("blk.*.attn_qkv.", "tfmr.h.*.attn.c_attn."),
    named("blk.*.attn_output.", "tfmr.h.*.attn.c_proj."),
    named("blk.*.ffn_norm.", "tfmr.h.*.ln_2."),
    named("blk.*.ffn_up.", "tfmr.h.*.mlp.c_fc."),
    named("blk.*.ffn_down.", "tfmr.h.*.mlp.c_proj."),
];

const MMPROJ_RULES: [Rule; 11] = [
    named("a.gen.fenc.", "flow.encoder."),
    named("a.gen.est.", "flow.decoder.estimator."),
    named("a.gen.flow.", "flow."),
    named("a.gen.hift.", "mel2wav."),
    named("a.gen.t3.text_pos_emb", "text_pos_emb.emb.weight"),
    named("a.gen.t3.speech_pos_emb", "speech_pos_emb.emb.weight"),
    named("a.spk.", "speaker_encoder."),
    named("a.s3tok.", "tokenizer."),
    named("a.ve.lstm.", "lstm."),
    named("a.ve.proj.", "proj."),
    named("a.cenc.", "cond_enc."),
];

/// The edition a file is of, and the tokenizer it was converted from.
pub fn tokenizer(
    layout: &GgufLayout,
    archive: &GgufArchive,
) -> anyhow::Result<(Edition, Tokenizer)> {
    let vocabulary = Vocabulary::read(archive)?;
    let text = vocabulary.id(FIRST_SPEECH)?;
    if std::ptr::eq(layout, &TURBO) {
        let bpe = vocabulary.files(archive, text)?;
        return Ok((Edition::Turbo, bpe.tokenizer()?));
    }
    let tokenizer = multilingual_tokenizer(&vocabulary, archive, text)?;
    Ok((Edition::Multilingual, tokenizer))
}

/// What a Chatterbox is built from, out of its two files.
pub fn parts(
    found: &Found,
    watermark: PathBuf,
    dtype: DType,
    device: &Device,
) -> anyhow::Result<Parts> {
    let mut files = found.open()?;
    let vocabulary = Vocabulary::read(&files.archive)?;
    let text = vocabulary.id(FIRST_SPEECH)?;
    let speech = [Step::LastRows(vocabulary.tokens.len() - text)];
    for (stored, published, rows) in [
        (
            "token_embd.weight",
            "text_emb.weight",
            [Step::First { dim: 0, len: text }],
        ),
        ("token_embd.weight", "speech_emb.weight", speech),
        ("output.weight", "speech_head.weight", speech),
        ("output.bias", "speech_head.bias", speech),
    ] {
        if files.archive.contains_tensor(stored) {
            files.also(stored, published.to_string(), &rows)?;
        }
    }
    let (edition, tokenizer) = tokenizer(found.layout, &files.archive)?;
    let s3gen = files.dense(DType::F32, device)?;
    Ok(Parts {
        edition,
        t3: files.sharded(dtype, device)?,
        s3gen: s3gen.clone(),
        ears: Some(EarWeights {
            voice_encoder: files.dense(DType::F32, &Device::Cpu)?,
            s3gen,
            sharded_s3gen: files.sharded(DType::F32, device)?,
        }),
        tokenizer,
        built_in: Some(voice(&files, device)?),
        cangjie_table: found.paths[0].with_file_name(CANGJIE_TABLE),
        watermark,
    })
}

fn voice(files: &Opened, device: &Device) -> anyhow::Result<Voice> {
    let floats = |name: &str| -> anyhow::Result<Tensor> {
        let shape = shape(&files.archive, name)?;
        Ok(Tensor::from_vec(files.values(name)?, shape, device)?)
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let tokens = files.values(VOICE_TOKENS)?.into_iter().map(|id| id as u32);
    Ok(Voice {
        heard: Heard::Rows(floats(VOICE)?),
        tokens: tokens.collect(),
        mel: floats(VOICE_MEL)?,
        xvector: floats(VOICE_XVECTOR)?.unsqueeze(0)?,
    })
}

/// The published tokenizer, whose pieces are characters, from the bytes the converter spells them in.
fn multilingual_tokenizer(
    vocabulary: &Vocabulary,
    archive: &GgufArchive,
    len: usize,
) -> anyhow::Result<Tokenizer> {
    let files = vocabulary.files(archive, len)?;
    let bytes: HashMap<char, u8> = byte_letters();
    let spelled = |piece: &str| -> Option<String> {
        let bytes = piece.chars().map(|c| bytes.get(&c).copied());
        String::from_utf8(bytes.collect::<Option<_>>()?).ok()
    };
    let added: HashMap<u32, &String> = files.added.iter().map(|(id, t, _)| (*id, t)).collect();
    let mut vocab = Vocab::default();
    let mut named = files
        .added
        .iter()
        .map(|(id, t, _)| (*id, t.clone()))
        .collect::<Vec<_>>();
    for (piece, id) in &files.vocab {
        let later = LATER.iter().find(|(later, _)| *later == *id as usize);
        let piece = match (later, added.get(id), spelled(piece)) {
            (Some((_, later)), ..) => (*later).to_string(),
            (_, Some(token), _) => (*token).clone(),
            (.., Some(space)) if space == BYTE_SPACE => {
                named.push((*id, SPACE.to_string()));
                SPACE.to_string()
            }
            (.., Some(piece)) => piece,
            (.., None) => anyhow::bail!("`{piece}` is not a piece of Chatterbox's tokenizer"),
        };
        vocab.insert(piece, *id);
    }
    // the first merges only build characters out of their bytes
    let whole = |(left, right): &(String, String)| Some((spelled(left)?, spelled(right)?));
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, files.merges.iter().filter_map(whole).collect())
        .unk_token(UNKNOWN.to_string())
        .build()
        .map_err(anyhow::Error::msg)?;
    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    named.retain(|(id, _)| !LATER.iter().any(|(later, _)| *later == *id as usize));
    named.sort();
    let named = named
        .into_iter()
        .map(|(_, token)| AddedToken::from(token, true));
    tokenizer
        .add_special_tokens(named.collect::<Vec<_>>())
        .map_err(anyhow::Error::msg)?;
    Ok(tokenizer)
}

// the letters GPT-2 writes bytes as: printable ones as themselves, the rest from U+0100 on
fn byte_letters() -> HashMap<char, u8> {
    const FIRST: u32 = 0x100;
    let printable = |byte: u8| matches!(byte, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    let mut next = (FIRST..).filter_map(char::from_u32);
    (0..=u8::MAX)
        .map(|byte| match printable(byte) {
            true => (char::from(byte), byte),
            false => (next.next().expect("a letter for each byte"), byte),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    use super::*;

    #[test]
    fn the_letters_of_bytes_are_gpt2s() {
        let letters = byte_letters();
        assert_eq!(letters.len(), 256);
        assert!(
            ByteLevel::alphabet()
                .iter()
                .all(|c| letters.contains_key(c))
        );
        assert_eq!(letters[&'\u{120}'], b' ');
    }
}
