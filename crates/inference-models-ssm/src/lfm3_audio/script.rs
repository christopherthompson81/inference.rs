//! What LFM3 is asked when it reads text aloud.

use inference_models_speech::SpeechOptions;

pub const VOICES: [&str; 2] = ["female", "male"];
const ENGLISH: &str = "American English";
/// The languages it speaks, by the names its prompt takes, each with the codes a request may give instead.
const LANGUAGES: &[(&str, &[&str])] = &[
    (ENGLISH, &["en", "en-us", "english"]),
    ("British English", &["en-gb"]),
    ("Arabic", &["ar"]),
    ("Danish", &["da"]),
    ("German", &["de"]),
    ("Greek", &["el"]),
    ("Finnish", &["fi"]),
    ("French", &["fr"]),
    ("Hebrew", &["he"]),
    ("Italian", &["it"]),
    ("Japanese", &["ja"]),
    ("Korean", &["ko"]),
    ("Dutch", &["nl"]),
    ("Polish", &["pl"]),
    ("Portuguese", &["pt"]),
    ("Spanish", &["es"]),
    ("Swedish", &["sv"]),
    ("Turkish", &["tr"]),
    ("Chinese", &["zh"]),
];

/// The names `language` takes.
pub fn languages() -> impl Iterator<Item = &'static str> {
    LANGUAGES.iter().map(|(name, _)| *name)
}

/// The system prompt for the voice and language `options` ask for.
pub fn system(options: &SpeechOptions) -> anyhow::Result<String> {
    let same = |a: &str, b: &str| a.eq_ignore_ascii_case(b.trim());
    let voice = match &options.voice {
        None => VOICES[0],
        Some(asked) => VOICES
            .into_iter()
            .find(|voice| same(voice, asked))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown voice `{asked}`; this model speaks as {}",
                    VOICES.join(", ")
                )
            })?,
    };
    let language = match &options.language {
        None => ENGLISH,
        Some(asked) => {
            let plain = asked.replace('_', "-");
            LANGUAGES
                .iter()
                .find(|(name, codes)| {
                    same(name, asked) || codes.iter().any(|code| same(code, &plain))
                })
                .map(|(name, _)| *name)
                .ok_or_else(|| {
                    let names = languages();
                    anyhow::anyhow!(
                        "unknown language `{asked}`; this model speaks {}",
                        names.collect::<Vec<_>>().join(", ")
                    )
                })?
        }
    };
    Ok(format!("Perform TTS in {language} using a {voice} voice."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_voice_and_a_language_are_named_as_the_model_card_has_them() {
        let system = |voice: Option<&str>, language: Option<&str>| {
            system(&SpeechOptions {
                voice: voice.map(String::from),
                language: language.map(String::from),
                ..SpeechOptions::default()
            })
        };
        assert_eq!(
            system(None, None).unwrap(),
            "Perform TTS in American English using a female voice."
        );
        assert_eq!(
            system(Some("Male"), Some("en_GB")).unwrap(),
            "Perform TTS in British English using a male voice."
        );
        assert_eq!(
            system(None, Some("french")).unwrap(),
            "Perform TTS in French using a female voice."
        );
        assert!(system(Some("robot"), None).is_err());
        assert!(system(None, Some("Klingon")).is_err());
    }
}
