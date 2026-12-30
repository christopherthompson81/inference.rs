//! What a loaded speech model takes in a request, which each model declares beside its options' checks.

/// What a model makes of one option of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionUse {
    /// Refused, or ignored.
    Unused,
    Optional,
    Required,
}

impl OptionUse {
    pub fn optional_if(taken: bool) -> Self {
        if taken { Self::Optional } else { Self::Unused }
    }
}

/// What a loaded speech model takes beyond the text. It has no default, so a new model answers for every option.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechCapabilities {
    /// `Required` holds for a request without a clip.
    pub voice: OptionUse,
    /// The model's own voices, by the names a request gives.
    pub voices: Vec<String>,
    /// The one of `voices` that speaks when a request names no voice and no language.
    pub default_voice: Option<String>,
    /// Several voices separated by commas are blended.
    pub blends_voices: bool,
    /// Given neither a voice nor a clip, the model makes a voice up, another one for each request.
    pub invents_voice: bool,
    /// The languages a request may name; empty when the model takes none.
    pub languages: Vec<String>,
    pub reference_audio: OptionUse,
    /// `Required` holds for a request with a clip.
    pub reference_text: OptionUse,
    pub instructions: OptionUse,
    /// The only words `instructions` may hold, separated by commas; empty when it is free text.
    pub instruction_tags: Vec<String>,
    pub speed: bool,
    pub seed: bool,
}

pub(crate) fn names<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    names.into_iter().map(String::from).collect()
}
