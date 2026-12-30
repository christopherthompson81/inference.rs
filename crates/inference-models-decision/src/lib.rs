//! Decision models' formats: how each family reads a typed question about a state, and how its scores become an
//! answer. The engine runs the passes; this crate knows what goes in and what comes out.

use inference_nn::decision::QuestionKind;
use inference_protocol::openai::{DecisionQuestionType, DecisionRequest, DecisionRequestQuestion};
use serde_json::Value;

mod boxes;
mod capabilities;
mod date;
mod estimate;
pub mod head;
pub mod labels;
mod number;
mod python_json;
mod value;
mod words;
mod writing;

pub use boxes::MAX_BOXES;
pub use capabilities::{head_capabilities, label_capabilities};
pub use python_json::{PythonJson, as_text, python_json};
pub use value::{Place, StateText, ValueQuestion};

/// Why a request's questions cannot be read: the caller's input at `param`, or a prompt the template laid out wrong.
#[derive(Debug)]
pub enum FormatError {
    Invalid { message: String, param: String },
    Layout,
}

impl FormatError {
    pub fn invalid(message: impl Into<String>, param: impl Into<String>) -> Self {
        Self::Invalid {
            message: message.into(),
            param: param.into(),
        }
    }
}

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid { message, .. } => f.write_str(message),
            Self::Layout => f.write_str("unexpected layout of the decision prompt"),
        }
    }
}

impl std::error::Error for FormatError {}

/// The question's type, which a model without a default needs.
pub fn required_kind(
    id: &str,
    kind: Option<DecisionQuestionType>,
) -> Result<DecisionQuestionType, FormatError> {
    kind.ok_or_else(|| {
        FormatError::invalid(
            "`type` must be one of: choice, score, noul",
            format!("questions.{id}.type"),
        )
    })
}

/// The question's instructions, which a model without a default question needs.
pub fn required_instructions(id: &str, instructions: &Value) -> Result<(), FormatError> {
    match instructions {
        Value::Null => Err(FormatError::invalid(
            "`instructions` must be provided",
            format!("questions.{id}.instructions"),
        )),
        _ => Ok(()),
    }
}

/// The refusal of a `multiple` choice by a model that picks one option.
pub(crate) fn no_multiple(id: &str) -> FormatError {
    FormatError::invalid(
        "`multiple` is for a choice question of lfm3-d1 or lfm3-d1-omni",
        format!("questions.{id}.multiple"),
    )
}

/// The refusal of a question type by a model that chooses among options.
fn only_d1(id: &str, kind: &str) -> FormatError {
    FormatError::invalid(
        format!(
            "this model answers choice, score and noul questions; `{kind}` is for lfm3-d1 or lfm3-d1-omni"
        ),
        format!("questions.{id}.type"),
    )
}

/// The question's options are of this kind, unless its answer is a value.
pub fn kind_of(id: &str, kind: DecisionQuestionType) -> Result<QuestionKind, FormatError> {
    match kind {
        DecisionQuestionType::Choice => Ok(QuestionKind::Choice),
        DecisionQuestionType::Score => Ok(QuestionKind::Score),
        DecisionQuestionType::Noul => Ok(QuestionKind::Noul),
        DecisionQuestionType::Number => Err(only_d1(id, "number")),
        DecisionQuestionType::Box => Err(only_d1(id, "box")),
        DecisionQuestionType::Boxes => Err(only_d1(id, "boxes")),
        DecisionQuestionType::Text => Err(only_d1(id, "text")),
        DecisionQuestionType::Date => Err(only_d1(id, "date")),
    }
}

/// Refuses the fields that belong to a `number` or to `boxes` on any other question.
fn check_fields(
    id: &str,
    kind: DecisionQuestionType,
    question: &DecisionRequestQuestion,
) -> Result<(), FormatError> {
    use DecisionQuestionType::{Boxes, Number};
    let given = [
        ("range", question.range.is_some(), Number, "number"),
        ("step", question.step.is_some(), Number, "number"),
        ("unit", question.unit.is_some(), Number, "number"),
        ("max", question.max.is_some(), Boxes, "boxes"),
    ];
    match given.iter().find(|(_, given, of, _)| *given && *of != kind) {
        Some((field, _, _, of)) => Err(FormatError::invalid(
            format!("`{field}` is for a {of} question"),
            format!("questions.{id}.{field}"),
        )),
        None => Ok(()),
    }
}

/// Checks the options of a request, which only a model that takes `typed` questions has.
pub fn check_options(request: &DecisionRequest, typed: bool) -> Result<(), FormatError> {
    let given = [
        ("score_readout", request.score_readout.is_some()),
        ("abstain_below", request.abstain_below.is_some()),
        ("set_size", request.set_size.is_some()),
    ];
    if let Some((option, _)) = given.iter().find(|(_, given)| *given && !typed) {
        return Err(FormatError::invalid(
            format!("`{option}` is for lfm3-d1 or lfm3-d1-omni"),
            *option,
        ));
    }
    if request
        .abstain_below
        .is_some_and(|share| !(share > 0.0 && share <= 1.0))
    {
        return Err(FormatError::invalid(
            "`abstain_below` must be over 0 and at most 1",
            "abstain_below",
        ));
    }
    if request.set_size == Some(0) {
        return Err(FormatError::invalid(
            "`set_size` must be at least 1",
            "set_size",
        ));
    }
    Ok(())
}

/// The index of the largest probability, the first among equals as numpy's and C++'s argmax take it.
pub fn first_max(p: &[f64]) -> usize {
    (1..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best })
}
