//! What Pocket TTS's package keeps beside its checkpoints rather than in them, by the names of their folders.

/// Which way the flow head turns noise into a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    /// The head maps a start and a target time's step (Lagrangian self-distillation).
    TwoTimes,
    /// The head is the velocity at one time.
    OneTime,
    /// The head's output is the frame.
    Direct,
    /// The head's output is added to the noise.
    Residual,
}

/// A Phonon repo's `config.json`: the languages, the end of speech and the conditions every audio frame is given.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct PhononConfig {
    pub languages: Vec<String>,
    pub eos_threshold: f32,
    pub num_speakers: usize,
    pub duration_delta: f32,
    pub duration_delta_scale: f32,
    pub duration_delta_max_period: f32,
}

/// Whose recipe a checkpoint was trained with, where the two differ and the tensors do not tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// Kyutai's, a folder a language.
    PocketTts,
    /// Gradium's, a repo a model, whose tokenizer cleans the text up itself.
    Phonon,
}

impl Family {
    pub fn name(self) -> &'static str {
        match self {
            Self::PocketTts => "Pocket TTS",
            Self::Phonon => "Phonon",
        }
    }
}

/// How one checkpoint is run.
#[derive(Clone, Debug)]
pub struct Release {
    pub family: Family,
    /// The languages it speaks, as a request names them.
    pub languages: Vec<String>,
    /// The voice for a request that names none.
    pub voice: &'static str,
    /// Characters spoken as others, or left out.
    pub replace: &'static [(char, Option<char>)],
    pub remove_semicolons: bool,
    /// Text of a few words is led by spaces.
    pub pad_short: bool,
    /// The one-step head adds its output to the noise.
    pub residual_flow: bool,
    /// A frame whose end logit is above this ends the speech.
    pub end_threshold: f32,
    /// Frames before this one do not end the speech.
    pub min_frames: usize,
}

const ENGLISH: &str = "english";
const MIN_FRAMES: usize = 6;
/// The name of the voice in a Phonon repo itself.
pub const PHONON_VOICE: &str = "default";
const END_THRESHOLD: f32 = -4.0;
const COMPACT_END_THRESHOLD: f32 = -1.0;

const APOSTROPHES: &[(char, Option<char>)] = &[('\u{2019}', Some('\'')), ('\u{2018}', Some('\''))];
const APOSTROPHES_AND_QUOTES: &[(char, Option<char>)] = &[
    ('\u{2019}', Some('\'')),
    ('\u{2018}', Some('\'')),
    ('\u{201c}', Some('"')),
    ('\u{201d}', Some('"')),
];
const APOSTROPHES_AND_DASHES: &[(char, Option<char>)] = &[
    ('\u{2013}', Some(',')),
    ('\u{2014}', Some(',')),
    ('\u{2019}', Some('\'')),
    ('\u{2018}', Some('\'')),
];

macro_rules! no_quotes {
    ($($more:expr),*) => {
        &[
            ('"', None),
            ('\u{201c}', None),
            ('\u{201d}', None),
            ('\u{201e}', None),
            ('\u{ab}', None),
            ('\u{bb}', None),
            ('\u{2019}', Some('\'')),
            ('\u{2018}', Some('\'')),
            ('(', None),
            (')', None),
            ('[', None),
            (']', None),
            ('\u{2013}', Some(',')),
            $($more),*
        ]
    };
}

// (language, its default voice, the characters replaced, whether semicolons are commas)
type Language = (
    &'static str,
    &'static str,
    &'static [(char, Option<char>)],
    bool,
);
const LANGUAGES: [Language; 6] = [
    ("french", "estelle", no_quotes![(':', Some(','))], true),
    (
        "german",
        "juergen",
        no_quotes![('\u{2014}', Some(','))],
        true,
    ),
    ("italian", "giovanni", no_quotes![], false),
    ("portuguese", "rafael", no_quotes![], false),
    ("dutch", "daan", no_quotes![], false),
    (
        "spanish",
        "lola",
        no_quotes![('\u{a1}', None), ('\u{bf}', None)],
        false,
    ),
];

impl Release {
    /// The release in the folder `name`; a name the package does not have is run as English.
    pub fn named(name: &str) -> Self {
        if let Some(&(language, voice, replace, remove_semicolons)) = LANGUAGES
            .iter()
            .find(|(language, ..)| name.starts_with(language))
        {
            return Self {
                family: Family::PocketTts,
                languages: vec![language.to_string()],
                voice,
                replace,
                remove_semicolons,
                pad_short: false,
                residual_flow: false,
                end_threshold: END_THRESHOLD,
                min_frames: MIN_FRAMES,
            };
        }
        let sized = |size: &str| {
            name.strip_prefix("english_")
                .is_some_and(|rest| rest.starts_with(size))
        };
        let compact = ["2m", "7m", "18m"].into_iter().any(sized);
        Self {
            family: Family::PocketTts,
            languages: vec![ENGLISH.to_string()],
            voice: "alba",
            replace: match name {
                _ if compact => APOSTROPHES_AND_DASHES,
                "english_2026-01"
                | "english_2026-04"
                | "english_2026-04_24l"
                | "english_2026-09"
                | "english_2026-09_2"
                | "english_2026-09_24l"
                | "english_2026-10_wer_rl"
                | "english_drifting_26-09" => APOSTROPHES,
                _ => APOSTROPHES_AND_QUOTES,
            },
            remove_semicolons: false,
            pad_short: name == "english_2026-01",
            residual_flow: sized("2m"),
            end_threshold: if compact {
                COMPACT_END_THRESHOLD
            } else {
                END_THRESHOLD
            },
            min_frames: MIN_FRAMES,
        }
    }

    pub fn phonon(config: &PhononConfig) -> Self {
        Self {
            family: Family::Phonon,
            languages: config.languages.clone(),
            voice: PHONON_VOICE,
            replace: &[],
            remove_semicolons: false,
            pad_short: false,
            residual_flow: false,
            end_threshold: config.eos_threshold,
            min_frames: 0,
        }
    }
}
