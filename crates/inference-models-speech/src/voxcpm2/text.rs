//! Text as VoxCPM2 was trained to read it: on one line, each Chinese character a token of its own.

use std::collections::HashMap;

use inference_nn::prompt_text::{PromptPiece, encode_prompt_pieces};
use tokenizers::Tokenizer;

const WORD_START: char = '\u{2581}';

fn is_chinese(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

pub struct TextReader {
    tokenizer: Tokenizer,
    // the tokens of several Chinese characters, as those characters' own
    split: HashMap<u32, Vec<u32>>,
}

impl TextReader {
    pub fn new(tokenizer: Tokenizer) -> Self {
        let split = tokenizer
            .get_vocab(true)
            .into_iter()
            .filter_map(|(token, id)| {
                let chars = token.replace(WORD_START, "");
                if chars.chars().count() < 2 || !chars.chars().all(is_chinese) {
                    return None;
                }
                let own = |c: char| tokenizer.token_to_id(c.encode_utf8(&mut [0; 4]));
                Some((id, chars.chars().map(own).collect::<Option<Vec<_>>>()?))
            })
            .collect();
        Self { tokenizer, split }
    }

    pub fn ids(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let ids = encode_prompt_pieces(&self.tokenizer, &[PromptPiece::Text(text)])?;
        Ok(ids
            .into_iter()
            .flat_map(|id| self.split.get(&id).cloned().unwrap_or_else(|| vec![id]))
            .collect())
    }
}

pub fn on_one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `text` on one line, after how to speak it when that is asked for.
pub fn prepared(text: &str, instructions: Option<&str>) -> anyhow::Result<String> {
    let text = on_one_line(text);
    anyhow::ensure!(!text.is_empty(), "there is no text to speak");
    let brackets = ['(', ')', '\u{FF08}', '\u{FF09}'];
    let voice = on_one_line(&instructions.unwrap_or_default().replace(brackets, ""));
    Ok(if voice.is_empty() {
        text
    } else {
        format!("({voice}){text}")
    })
}
