//! Higgs Audio v3 STT's prompt and the cleaning of its answer, as the release's `transcribe.py` has them.

use inference_nn::loaders::{AudioTranscriber, TranscriptText};

use super::inputs_processor::{AUDIO_BOS, AUDIO_EOS, AUDIO_TOKEN};

const INSTRUCTION: &str =
    "Transcribe the speech. Output only the spoken words in lowercase with no punctuation.";
// the release is trained and measured on English alone
const LANGUAGES: [&str; 2] = ["en", "english"];
const THINK: &str = "<think>";
const END_THINK: &str = "</think>";
// how often a word, and a phrase of up to `MAX_PHRASE` words, may follow itself
const WORD_REPEATS: usize = 3;
const PHRASE_REPEATS: usize = 2;
const MAX_PHRASE: usize = 16;

fn prompt(language: Option<&str>, _context: Option<&str>) -> anyhow::Result<String> {
    if let Some(language) = language {
        anyhow::ensure!(
            LANGUAGES
                .iter()
                .any(|known| language.eq_ignore_ascii_case(known)),
            "Higgs Audio v3 STT transcribes English, not `{language}`"
        );
    }
    Ok(format!(
        "<|im_start|>user\n{INSTRUCTION}{AUDIO_BOS}{AUDIO_TOKEN}{AUDIO_EOS}<|im_end|>\n<|im_start|>assistant\n"
    ))
}

// the answer without its closed thinking; a block left open holds the transcript
fn spoken(answer: &str) -> String {
    let mut text = String::new();
    let mut rest = answer;
    while let Some((before, block)) = rest.split_once(THINK) {
        let Some((_, after)) = block.split_once(END_THINK) else {
            rest = block;
            text.clear();
            break;
        };
        text.push_str(before);
        rest = after;
    }
    text.push_str(rest);
    text
}

// drops a phrase of `len` words that has already followed itself `repeats` times
fn collapse<'a>(words: &[&'a str], len: usize, repeats: usize) -> Vec<&'a str> {
    let mut out: Vec<&str> = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        let said = out
            .rchunks_exact(len)
            .take_while(|phrase| words[i..].starts_with(phrase))
            .count();
        if said >= repeats {
            i += len;
        } else {
            out.push(words[i]);
            i += 1;
        }
    }
    out
}

fn parse(answer: &str) -> TranscriptText {
    let text = spoken(answer);
    let mut words = collapse(
        &text.split_whitespace().collect::<Vec<_>>(),
        1,
        WORD_REPEATS,
    );
    for len in (2..=MAX_PHRASE).rev() {
        words = collapse(&words, len, PHRASE_REPEATS);
    }
    TranscriptText {
        segments: Vec::new(),
        language: None,
        text: collapse(&words, 1, WORD_REPEATS).join(" "),
    }
}

pub const TRANSCRIBER: AudioTranscriber = AudioTranscriber {
    prompt,
    parse,
    speakers: None,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_is_the_releases() -> anyhow::Result<()> {
        assert_eq!(
            prompt(Some("en"), None)?,
            "<|im_start|>user\nTranscribe the speech. Output only the spoken words in lowercase with no punctuation.\
             <|audio_bos|><|AUDIO|><|audio_eos|><|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(prompt(Some("fr"), None).is_err());
        Ok(())
    }

    // the cases of the release's `ngram_loop_fix.py`, and its rule for thinking
    #[test]
    fn answers_lose_their_thinking_and_their_loops() {
        let text = |answer: &str| parse(answer).text;
        assert_eq!(
            text("<think>\nshort\n</think>\n\nhello there"),
            "hello there"
        );
        assert_eq!(text("<think>\nhello there"), "hello there");
        assert_eq!(text(&("in the ".repeat(190) + "end")), "in the in the end");
        assert_eq!(text("he he he he he"), "he he he");
        assert_eq!(text("thank you thank you"), "thank you thank you");
        assert_eq!(text("a b c a b c a b c a b c"), "a b c a b c");
        let phrase = "and where the principles of the rule of law are respected ";
        assert_eq!(
            text(&format!("intro words here {}", phrase.repeat(90))),
            format!("intro words here {}", phrase.repeat(2)).trim_end()
        );
    }
}
