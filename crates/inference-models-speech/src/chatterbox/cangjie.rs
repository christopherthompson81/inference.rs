//! Chinese as Chatterbox reads it: each character as the letters that type it in Cangjie.

use std::collections::HashMap;
use std::path::Path;

use fancy_regex::{Captures, Regex};

/// The authors' table, in their repository beside the weights: a character and its letters on each line.
pub const CANGJIE_TABLE: &str = "Cangjie5_TC.json";
// a letter of any script without cases
const CHARACTER: &str = r"\p{Lo}";

/// Each character's letters, and a number where others before it have the same.
pub struct Cangjie(HashMap<char, String>);

impl Cangjie {
    pub fn read(path: &Path) -> anyhow::Result<Self> {
        let table = std::fs::read(path).map_err(|err| {
            anyhow::anyhow!(
                "Chatterbox reads Chinese through `{CANGJIE_TABLE}` of `ResembleAI/chatterbox`, which belongs beside \
                 the checkpoint's other files; `{}`: {err}",
                path.display()
            )
        })?;
        let lines: Vec<String> = serde_json::from_slice(&table)
            .map_err(|err| anyhow::anyhow!("`{}` is no Cangjie table: {err}", path.display()))?;
        let mut typed = HashMap::<&str, usize>::new();
        let mut codes = HashMap::with_capacity(lines.len());
        for line in &lines {
            let mut columns = line.split('\t');
            let (Some(written), Some(letters)) = (columns.next(), columns.next()) else {
                anyhow::bail!("`{}` has no letters in `{line}`", path.display())
            };
            let same = typed.entry(letters).or_default();
            if let Ok(character) = written.parse::<char>() {
                let number = Some(*same).filter(|same| *same > 0);
                let number = number.map(|same| same.to_string()).unwrap_or_default();
                codes.insert(character, format!("{letters}{number}"));
            }
            *same += 1;
        }
        Ok(Self(codes))
    }

    /// `text` with the tokens of its characters' codes; what the table lacks stays as it is.
    pub fn encoded(&self, text: &str) -> anyhow::Result<String> {
        let characters = Regex::new(CHARACTER)?;
        let encoded = characters.replace_all(text, |found: &Captures| {
            let found = &found[0];
            let code = found
                .parse()
                .ok()
                .and_then(|found: char| self.0.get(&found));
            code.map_or_else(
                || found.to_string(),
                |code| {
                    let ended = code.chars().chain(['.']);
                    ended.map(|letter| format!("[cj_{letter}]")).collect()
                },
            )
        });
        Ok(encoded.into_owned())
    }
}
