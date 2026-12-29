//! What YuE2 reads before it writes: the tokens of a style, of lyrics and of a score.

use inference_nn::prompt_text::{PromptPiece, encode_prompt_pieces};
use inference_nn::utils::tiktoken::load_qwen_tiktoken;
use tokenizers::Tokenizer;

use crate::ScoreMode;

const TEXT_END: u32 = 151_643;
const SCORE_START: u32 = 151_847;
pub const SCORE_END: u32 = 151_848;
const SONG_START: u32 = 151_851;
pub const SONG_END: u32 = 151_852;
/// The song's codes follow its end.
pub const FIRST_CODE: u32 = SONG_END + 1;
pub const CODES: u32 = 32_768;
/// Ids below this are text, a score among it.
pub const TEXT_IDS: u32 = TEXT_END;

// what the publisher asks for each score with
fn instruction(mode: ScoreMode) -> &'static str {
    match mode {
        ScoreMode::Full => {
            "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions."
        }
        ScoreMode::Melody => {
            "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the \
             given conditions."
        }
        ScoreMode::Off => "Generate music with codec tokens from the given conditions.",
    }
}

/// The guidance the publisher gives each.
pub fn default_guidance(mode: ScoreMode) -> f32 {
    match mode {
        ScoreMode::Off => 1.01,
        ScoreMode::Full | ScoreMode::Melody => 1.0,
    }
}

/// What a song is asked for by.
#[derive(Clone, Copy, Debug)]
pub struct Song<'a> {
    pub style: &'a str,
    pub lyrics: &'a str,
    pub mode: ScoreMode,
}

pub struct TextReader(Tokenizer);

impl TextReader {
    pub fn load(ranks: &std::path::Path) -> anyhow::Result<Self> {
        Ok(Self(load_qwen_tiktoken(ranks)?))
    }

    pub fn ids(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        encode_prompt_pieces(&self.0, &[PromptPiece::Text(text)])
    }

    pub fn text(&self, ids: &[u32]) -> anyhow::Result<String> {
        self.0.decode(ids, false).map_err(anyhow::Error::msg)
    }

    fn after_text(&self, text: &str, rest: &[u32]) -> anyhow::Result<Vec<u32>> {
        Ok([&[TEXT_END], &self.ids(text)?[..], rest].concat())
    }

    fn asked(&self, song: &Song, rest: &[u32]) -> anyhow::Result<Vec<u32>> {
        let (instruction, style, lyrics) = (instruction(song.mode), song.style, song.lyrics);
        self.after_text(
            &format!("{instruction}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n"),
            rest,
        )
    }

    /// What the score is written after.
    pub fn before_score(&self, song: &Song) -> anyhow::Result<Vec<u32>> {
        self.asked(song, &[SCORE_START])
    }

    /// What the codes are written after, given the score's tokens.
    pub fn before_codes(&self, song: &Song, score: &[u32]) -> anyhow::Result<Vec<u32>> {
        self.asked(
            song,
            &[&[SCORE_START], score, &[SCORE_END, SONG_START]].concat(),
        )
    }

    /// The same without the style and the lyrics, which guidance leads away from.
    pub fn unasked(&self, mode: ScoreMode, score: &[u32]) -> anyhow::Result<Vec<u32>> {
        let scored = [&[SCORE_START], score, &[SCORE_END, SONG_START]].concat();
        let rest = match mode {
            ScoreMode::Off => &[SONG_START],
            ScoreMode::Full | ScoreMode::Melody => &scored[..],
        };
        self.after_text(instruction(mode), rest)
    }
}
