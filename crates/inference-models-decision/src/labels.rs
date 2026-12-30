//! Decisions on a chat model with a GGUF decision profile: its `systemone` template renders each question, and the
//! next-token logits of one label token per option score it, as llama.cpp's label-coded decision types do; kev's
//! pointer head scores it from the hidden states of the option end tokens and the last token instead.

use indexmap::IndexMap;
use inference_nn::decision::{JointLayout, LabelDecision, NEMOTRON_MAX_QUESTIONS, QuestionKind};
use inference_nn::prompt_text::{guard_spellings, isolate_spellings};
use inference_protocol::openai::{
    DecisionAnswer, DecisionQuestionType, DecisionRequest, DecisionRequestQuestion,
    DecisionScoreReadout,
};
use serde_json::{Map, Value, json};

use crate::{
    FormatError, MAX_BOXES, PythonJson,
    boxes::{self, Boxes, check_picture},
    check_fields, check_options,
    estimate::{Estimate, quantiles},
    first_max, kind_of, no_multiple, required_instructions, required_kind,
    value::{SLOTS, StateText, ValueKind, ValueQuestion},
};

const TEMPLATE: &str = "systemone";
const SCORE_LEVELS: std::ops::RangeInclusive<usize> = 2..=10;
const NOUL_KEYS: [&str; 2] = ["false", "true"];
const NOUL_TRUE: &str = "true";
const NOUL_YES: &str = "yes";
const NOUL_NO: &str = "no";
// MiniCPM-OCR-Jev's classes: inconsistent, consistent
const CLASS_KEYS: [&str; 2] = ["0", "1"];
// h2o-lightning's state budget, past which its head and tail are kept around an ellipsis line
pub const H2O_MAX_STATE_TOKENS: usize = 32_000;
const H2O_CUT: &str = "\n...\n";
// the whitespace llama.cpp's jinja `trim` strips (C `isspace`)
const TRIM_CHARS: [char; 6] = [' ', '\t', '\n', '\u{b}', '\u{c}', '\r'];
const H2O_INSTRUCTIONS: PythonJson = PythonJson {
    indent: Some(1),
    item_sep: ",",
    key_sep: ": ",
    ensure_ascii: true,
    python_floats: true,
};
const H2O_DESCRIPTION: PythonJson = PythonJson {
    indent: None,
    item_sep: ", ",
    key_sep: ": ",
    ensure_ascii: false,
    python_floats: true,
};
const H2O_STATE: PythonJson = PythonJson {
    indent: None,
    item_sep: ",",
    key_sep: ":",
    ensure_ascii: false,
    python_floats: true,
};
// llama.cpp's media marker, which its server makes plain text in a request's own values
pub const MEDIA_MARKER: &str = "<__media__>";
const NO_PROJECTOR: &str = "this server does not take images for decisions; load the model with its projector (`--mmproj`)";
const MEDIA_TEMPERATURE: &str = "image";
const KEV_INDENT: &str = "  ";
// clef's template splits its prompt into pieces at `sep` and marks the start of a question or option span
const CLEF_MARKER: &str = "<<clef:";
const CLEF_MARKER_ESCAPED: &str = "<<clef ";
const CLEF_SEP: &str = "<<clef:sep>>";
const CLEF_MARK_QUESTION: &str = "<<clef:question>>";
const CLEF_MARK_OPTION: &str = "<<clef:option>>";
// d1-omni's template marks its pieces so they are cut to token budgets; the input's own markers are escaped
const D1OMNI_MARKER: &str = "<<d1omni:";
const D1OMNI_MARKER_ESCAPED: &str = "<<d1omni ";
const D1OMNI_SEP: &str = "<<d1omni:sep>>";
const D1OMNI_MARK_STATE: &str = "<<d1omni:state>>";
const D1OMNI_MARK_QUESTION: &str = "<<d1omni:question>>";
const D1OMNI_MARK_OPTION: &str = "<<d1omni:option>>";
// the model's max_length; the options share up to half, at least `D1OMNI_MIN_OPTION_BUDGET`
pub const D1OMNI_MAX_TOKENS: usize = 16384;
// its image_text_length and audio_text_length: the text's room beside images or an audio clip
const D1OMNI_MAX_IMAGE_TOKENS: usize = 896;
const D1OMNI_MAX_AUDIO_TOKENS: usize = 15360;
const D1OMNI_MIN_OPTION_BUDGET: usize = 96;
const D1OMNI_OPTION_TOKENS: usize = 24;
const D1OMNI_OPTION_BASE: usize = 32;
const D1OMNI_OPTION_OVERHEAD: usize = 3;
const D1OMNI_MIN_OPTION_TOKENS: usize = 2;
const D1OMNI_MIN_QUESTION_TOKENS: usize = 16;
const NEMOTRON_FEWEST_OPTIONS: usize = 2;
// lfm3-d1: the user turn opens, and ends before the answer
const D1_HEAD: &str = "<|im_start|>user\n";
const D1_ASSISTANT: &str = "<|im_end|>\n<|im_start|>assistant\n";
// what comes before each question where there is a state
const D1_HEADER: &str = "QUESTION:\n";
const D1_MULTIPLE_CALIBRATION: &str = "multiple";
const D1_ESTIMATE_CALIBRATION: &str = "estimate";
const ESTIMATE_PERCENTILES: [f64; 3] = [0.1, 0.5, 0.9];
const CHOSEN: f64 = 0.5;
// the option that says the answer is not known, in lower case, and what may follow it
const NOT_KNOWN: [&str; 2] = ["i don't know", "i do not know"];
const THE_ANSWER: &str = " the answer";
const D1_YES_NO: [&str; 2] = [NOUL_TRUE, "false"];
// what Transformers marks control tokens with, and drops from a request's own text
const TRANSFORMERS_MARKS: [char; 2] = ['\u{f0000}', '\u{f0001}'];
// the template's `tojson(indent=2)`
const D1_STATE: PythonJson = PythonJson {
    indent: Some(2),
    item_sep: ",",
    key_sep: ": ",
    ensure_ascii: false,
    python_floats: true,
};
// Python's `json.dumps(value, ensure_ascii=False)`
const PYTHON_DUMPS: PythonJson = PythonJson {
    indent: None,
    item_sep: ", ",
    key_sep: ": ",
    ensure_ascii: false,
    python_floats: true,
};

/// A question as the template reads it: its id, type and instructions, and each option's key and description.
pub struct LabelQuestion {
    pub id: String,
    pub kind: QuestionKind,
    pub instructions: Value,
    pub options: Vec<(String, Value)>,
    /// the text the template shows for each option's label, and the tokens whose best logit scores each output
    pub label_texts: Vec<String>,
    pub label_groups: Vec<Vec<u32>>,
    pub reading: Reading,
    /// the family's own way when absent
    pub score_readout: Option<DecisionScoreReadout>,
    pub abstain: Option<Abstain>,
}

/// A choice picks its option `to`, which says the answer is not known, when no other has `below` of what the others hold.
#[derive(Clone, Copy)]
pub struct Abstain {
    to: usize,
    below: f64,
}

/// How a question's answer is read.
pub enum Reading {
    /// one of its options, as the template asks for it
    One,
    /// a choice whose options each hold or not: the label groups are yes and no, read once per option
    Multiple,
    /// a number whose values are the label groups; `kind` and `options` are of no use to it
    Estimate(Estimate),
    /// one box or several in the picture: the label groups are yes and no, read before each box's edges
    Boxes(Boxes),
    /// a value read from the state, which two slots point at the ends of; it has no labels
    Value(ValueQuestion),
}

impl LabelQuestion {
    /// The tokens whose best logit scores each output of the answer's `slot`.
    pub fn slot_groups(&self, slot: usize) -> &[Vec<u32>] {
        match &self.reading {
            Reading::Boxes(boxes) if !slot.is_multiple_of(boxes::SLOTS) => &boxes.groups,
            _ => &self.label_groups,
        }
    }
}

/// A prompt the template has no form of: its text up to the answer, the answer that stands open, and the end of each
/// line of it that a slot is read at. The model was trained with `more` lines after the last where the answer is cut.
pub struct TypedPrompt {
    pub text: String,
    pub answer: String,
    pub ends: Vec<usize>,
    pub more: bool,
}

/// The prompt of questions that are read together: each one's part of it, the first with the state ahead of it.
pub struct SetPrompt {
    pub parts: Vec<TypedPrompt>,
    /// where the first question starts in its part's text, after what all of them see
    pub own: usize,
    /// the state in the first part, for a value read from it
    pub state: Option<StateText>,
}

/// Each group's best logit among `logits`, the score of the output it labels.
pub fn label_scores(logits: &[f32], groups: &[Vec<u32>]) -> Vec<f32> {
    groups
        .iter()
        .map(|group| {
            group
                .iter()
                .map(|&label| {
                    logits
                        .get(label as usize)
                        .copied()
                        .unwrap_or(f32::NEG_INFINITY)
                })
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect()
}

/// The questions of a request, each read as the request's options ask.
pub fn parse_request(
    profile: &LabelDecision,
    request: &DecisionRequest,
) -> Result<Vec<LabelQuestion>, FormatError> {
    check_options(request, profile.family.takes_typed())?;
    let questions = request.questions.iter().map(|(id, question)| {
        let mut question = parse(profile, id, question)?;
        question.score_readout = request.score_readout;
        question.abstain = request
            .abstain_below
            .filter(|_| question.kind == QuestionKind::Choice)
            .and_then(|below| {
                let to = question.options.iter().position(says_not_known)?;
                Some(Abstain { to, below })
            });
        Ok(question)
    });
    questions.collect()
}

/// Whether an option means that the answer is not known, by its description or else its key.
fn says_not_known((key, description): &(String, Value)) -> bool {
    let text = match description {
        Value::Null => key,
        Value::String(text) if text.is_empty() => key,
        Value::String(text) => text,
        _ => return false,
    };
    let text = text.trim().to_ascii_lowercase().replace('\u{2019}', "'");
    let text = text.trim_end_matches(['.', '!']);
    NOT_KNOWN.contains(&text.strip_suffix(THE_ANSWER).unwrap_or(text))
}

pub fn parse(
    profile: &LabelDecision,
    id: &str,
    question: &DecisionRequestQuestion,
) -> Result<LabelQuestion, FormatError> {
    let param = format!("questions.{id}.criteria");
    let relaxed = profile.family.prepares_texts();
    if profile.family.scores_classes() {
        fixed_question(id, question)?;
    }
    let asked = match question.kind {
        None if relaxed => DecisionQuestionType::Choice,
        kind => required_kind(id, kind)?,
    };
    check_fields(id, asked, question)?;
    if question.multiple && !(asked == DecisionQuestionType::Choice && profile.family.takes_typed())
    {
        return Err(no_multiple(id));
    }
    if profile.family.takes_typed() {
        use DecisionQuestionType::{Box, Boxes, Choice, Date, Noul, Number, Score, Text};
        match asked {
            Text => return value_question(id, question, ValueKind::Text),
            Date => return value_question(id, question, ValueKind::Date),
            Number if question.range.is_none() => {
                return value_question(id, question, ValueKind::Number);
            }
            Number => return number_question(profile, id, question),
            Box => return boxes_question(profile, id, question, None),
            Boxes => {
                let most = question.max.unwrap_or(MAX_BOXES);
                return boxes_question(profile, id, question, Some(most));
            }
            Choice | Score | Noul => {}
        }
    }
    let kind = kind_of(id, asked)?;
    let instructions = match &question.instructions {
        Value::Null if relaxed => json!(""),
        instructions if profile.family.default_question() || profile.family.closed_requests() => {
            instructions.clone()
        }
        instructions => {
            required_instructions(id, instructions)?;
            instructions.clone()
        }
    };
    let levels = match relaxed {
        true => 1..=profile.max_options(),
        false if profile.family.closed_requests() => {
            NEMOTRON_FEWEST_OPTIONS..=profile.max_options()
        }
        false => SCORE_LEVELS,
    };
    if profile.family.closed_requests() {
        closed_question(id, kind, question)?;
    }
    let mut options = match (kind, question.criteria.as_ref()) {
        (QuestionKind::Choice, Some(Value::Object(criteria))) if !criteria.is_empty() => criteria
            .iter()
            .map(|(key, description)| (key.clone(), description.clone()))
            .collect(),
        (QuestionKind::Choice, _) => {
            return Err(FormatError::invalid(
                "a choice question's criteria map each option to its description",
                param,
            ));
        }
        (QuestionKind::Score, Some(Value::Array(given))) if levels.contains(&given.len()) => given
            .iter()
            .enumerate()
            .map(|(level, description)| (level.to_string(), description.clone()))
            .collect(),
        (QuestionKind::Score, _) => {
            return Err(FormatError::invalid(
                format!(
                    "a score question's criteria list {} to {} levels, lowest first",
                    levels.start(),
                    levels.end()
                ),
                param,
            ));
        }
        (QuestionKind::Noul, None | Some(Value::Null)) => NOUL_KEYS
            .iter()
            .map(|key| (key.to_string(), noul_meaning(profile, key)))
            .collect::<Vec<_>>(),
        (QuestionKind::Noul, Some(Value::Object(criteria))) => NOUL_KEYS
            .iter()
            .map(|key| {
                // h2o-lightning also reads the descriptions under `yes` and `no`
                let alias = if *key == NOUL_TRUE { NOUL_YES } else { NOUL_NO };
                let description = criteria.get(*key).or_else(|| {
                    profile
                        .family
                        .noul_aliases()
                        .then(|| criteria.get(alias))
                        .flatten()
                });
                let description = description.cloned();
                (
                    key.to_string(),
                    description.unwrap_or_else(|| noul_meaning(profile, key)),
                )
            })
            .collect(),
        (QuestionKind::Noul, Some(_)) => {
            return Err(FormatError::invalid(
                "a noul question's criteria describe `true` and `false`",
                param,
            ));
        }
    };
    if profile.family.strict_payloads() {
        strict_question(
            id,
            kind,
            &instructions,
            question.criteria.as_ref(),
            &options,
        )?;
    }
    if kind == QuestionKind::Choice && profile.family.sorts_choices() {
        options.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let criteria_true_first = matches!(
        question.criteria.as_ref(),
        Some(Value::Object(criteria)) if criteria.len() == 2 && criteria.keys().next().map(String::as_str) == Some(NOUL_TRUE)
    );
    if kind == QuestionKind::Noul
        && (profile.family.noul_true_first()
            || (profile.family.noul_criteria_order() && criteria_true_first))
    {
        options.swap(0, 1);
    }
    if options.len() > profile.max_options() {
        return Err(FormatError::invalid(
            format!(
                "too many options ({}), this model reads at most {}",
                options.len(),
                profile.max_options()
            ),
            param,
        ));
    }
    let (label_texts, label_groups) = match profile.family.labels_per_question() {
        true if question.multiple => profile
            .question_labels(QuestionKind::Noul, &D1_YES_NO)
            .map_err(|message| FormatError::invalid(message, param))?,
        true => {
            let keys = options
                .iter()
                .map(|(key, _)| key.as_str())
                .collect::<Vec<_>>();
            profile
                .question_labels(kind, &keys)
                .map_err(|message| FormatError::invalid(message, param))?
        }
        false => {
            let n = profile.family.outputs(kind, options.len());
            (
                profile
                    .label_texts
                    .iter()
                    .take(options.len())
                    .cloned()
                    .collect(),
                profile
                    .labels
                    .iter()
                    .take(n)
                    .map(|&label| vec![label])
                    .collect(),
            )
        }
    };
    Ok(LabelQuestion {
        id: id.to_string(),
        kind,
        instructions,
        options,
        label_texts,
        label_groups,
        reading: match question.multiple {
            true => Reading::Multiple,
            false => Reading::One,
        },
        score_readout: None,
        abstain: None,
    })
}

/// A `number` of lfm3-d1: its values are read as the tokenizer's numbers, or as a score's or a choice's codes.
fn number_question(
    profile: &LabelDecision,
    id: &str,
    question: &DecisionRequestQuestion,
) -> Result<LabelQuestion, FormatError> {
    check_value_question(id, question)?;
    let estimate = Estimate::new(id, question)?;
    let (label_texts, label_groups) = match profile.number_labels(&estimate.values) {
        Some(groups) => (Vec::new(), groups),
        None => {
            let kind = match SCORE_LEVELS.contains(&estimate.values.len()) {
                true => QuestionKind::Score,
                false => QuestionKind::Choice,
            };
            let keys = (0..estimate.values.len()).map(|i| i.to_string());
            let keys = keys.collect::<Vec<_>>();
            let keys = keys.iter().map(String::as_str).collect::<Vec<_>>();
            profile
                .question_labels(kind, &keys)
                .map_err(|message| FormatError::invalid(message, format!("questions.{id}.range")))?
        }
    };
    Ok(LabelQuestion {
        id: id.to_string(),
        kind: QuestionKind::Noul,
        instructions: question.instructions.clone(),
        options: Vec::new(),
        label_texts,
        label_groups,
        reading: Reading::Estimate(estimate),
        score_readout: None,
        abstain: None,
    })
}

/// A `text`, a `date` or a `number` without a range, which lfm3-d1 reads from the state.
fn value_question(
    id: &str,
    question: &DecisionRequestQuestion,
    kind: ValueKind,
) -> Result<LabelQuestion, FormatError> {
    check_value_question(id, question)?;
    if question.step.is_some() {
        return Err(FormatError::invalid(
            "`step` needs a `range`",
            format!("questions.{id}.range"),
        ));
    }
    Ok(LabelQuestion {
        id: id.to_string(),
        kind: QuestionKind::Noul,
        instructions: question.instructions.clone(),
        options: Vec::new(),
        label_texts: Vec::new(),
        label_groups: Vec::new(),
        reading: Reading::Value(ValueQuestion {
            kind,
            unit: question.unit.clone(),
        }),
        score_readout: None,
        abstain: None,
    })
}

/// A `box` of lfm3-d1, or its `boxes` with the `most` that are read.
fn boxes_question(
    profile: &LabelDecision,
    id: &str,
    question: &DecisionRequestQuestion,
    most: Option<usize>,
) -> Result<LabelQuestion, FormatError> {
    check_value_question(id, question)?;
    if most.is_some_and(|most| !(1..=MAX_BOXES).contains(&most)) {
        return Err(FormatError::invalid(
            format!("`max` must be from 1 to {MAX_BOXES}"),
            format!("questions.{id}.max"),
        ));
    }
    let unlabelled = |message| FormatError::invalid(message, format!("questions.{id}.type"));
    let (label_texts, label_groups) = profile
        .question_labels(QuestionKind::Noul, &D1_YES_NO)
        .map_err(unlabelled)?;
    Ok(LabelQuestion {
        id: id.to_string(),
        kind: QuestionKind::Noul,
        instructions: question.instructions.clone(),
        options: Vec::new(),
        label_texts,
        label_groups,
        reading: Reading::Boxes(Boxes::new(profile, most).map_err(unlabelled)?),
        score_readout: None,
        abstain: None,
    })
}

/// A question whose answer is a value needs its instructions, and has no options to describe.
fn check_value_question(id: &str, question: &DecisionRequestQuestion) -> Result<(), FormatError> {
    required_instructions(id, &question.instructions)?;
    match question.criteria.as_ref().is_some_and(|c| !c.is_null()) {
        true => Err(FormatError::invalid(
            "a question for a value takes no criteria",
            format!("questions.{id}.criteria"),
        )),
        false => Ok(()),
    }
}

/// MiniCPM-OCR-Jev's one question, whose task is in the prompt: a noul, or a choice between its classes.
fn fixed_question(id: &str, question: &DecisionRequestQuestion) -> Result<(), FormatError> {
    let fail = |message: &str, field: &str| {
        Err(FormatError::invalid(
            message,
            format!("questions.{id}.{field}"),
        ))
    };
    if !question.instructions.is_null() {
        return fail(
            "`instructions` are not used by this model, the task is part of its prompt",
            "instructions",
        );
    }
    let criteria = question.criteria.as_ref().filter(|c| !c.is_null());
    match question.kind {
        Some(DecisionQuestionType::Score) => {
            fail("this model answers choice and noul questions only", "type")
        }
        Some(DecisionQuestionType::Choice)
            if criteria != Some(&json!({CLASS_KEYS[0]: null, CLASS_KEYS[1]: null})) =>
        {
            fail(
                r#"a choice question's criteria must be {"0": null, "1": null}"#,
                "criteria",
            )
        }
        Some(DecisionQuestionType::Noul) if criteria.is_some() => fail(
            "a noul question takes no criteria, the task is part of the prompt",
            "criteria",
        ),
        _ => Ok(()),
    }
}

fn noul_meaning(profile: &LabelDecision, key: &str) -> Value {
    profile
        .family
        .noul_meaning(key)
        .map_or(Value::Null, Value::from)
}

/// The checks `_questions` in NVIDIA's `decision_utils.py` makes on a question, beside the ones on every model's.
fn closed_question(
    id: &str,
    kind: QuestionKind,
    question: &DecisionRequestQuestion,
) -> Result<(), FormatError> {
    let fail = |message: String| Err(FormatError::invalid(message, format!("questions.{id}")));
    if id.is_empty() {
        return fail("a question needs a name".to_string());
    }
    if question.instructions_absent.0 {
        return fail("`instructions` must be given, if only as null".to_string());
    }
    match (kind, question.criteria.as_ref()) {
        (QuestionKind::Choice, Some(Value::Object(criteria)))
            if criteria.len() < NEMOTRON_FEWEST_OPTIONS || criteria.contains_key("") =>
        {
            fail("`criteria` must have at least 2 options, each with a name".to_string())
        }
        (QuestionKind::Noul, Some(Value::Object(criteria)))
            if criteria
                .keys()
                .any(|key| !NOUL_KEYS.contains(&key.as_str())) =>
        {
            fail("`criteria` may only describe `false` and `true`".to_string())
        }
        _ => Ok(()),
    }
}

/// What a model with one fixed task takes beside its question: a text state, and no second question.
pub fn check_request(
    profile: &LabelDecision,
    state: &Value,
    questions: usize,
) -> Result<(), FormatError> {
    if !profile.family.scores_classes() {
        return Ok(());
    }
    if questions != 1 {
        return Err(FormatError::invalid(
            "this model answers exactly one question",
            "questions",
        ));
    }
    if !state.is_string() {
        return Err(FormatError::invalid(
            "`state` must be the OCR text",
            "state",
        ));
    }
    Ok(())
}

/// The checks `_questions` in NVIDIA's `decision_utils.py` makes on the request around its questions.
pub fn check_closed_request(
    profile: &LabelDecision,
    request: &DecisionRequest,
) -> Result<(), FormatError> {
    if !profile.family.closed_requests() {
        return Ok(());
    }
    if request.questions.len() > NEMOTRON_MAX_QUESTIONS {
        return Err(FormatError::invalid(
            format!("this model answers at most {NEMOTRON_MAX_QUESTIONS} questions a request"),
            "questions",
        ));
    }
    let no_assets = match &request.assets {
        None => true,
        Some(assets) => assets.as_object().is_some_and(Map::is_empty),
    };
    if !no_assets {
        return Err(FormatError::invalid(
            "`assets` must be an empty object: this model reads text",
            "assets",
        ));
    }
    Ok(())
}

/// Text, an object or an array: what vllm-decision2's reference takes as a state, instructions or description.
pub fn is_payload(value: &Value) -> bool {
    matches!(value, Value::String(_) | Value::Object(_) | Value::Array(_))
}

/// vllm-decision2's checks on a question, as its reference makes them.
fn strict_question(
    id: &str,
    kind: QuestionKind,
    instructions: &Value,
    criteria: Option<&Value>,
    options: &[(String, Value)],
) -> Result<(), FormatError> {
    let fail = |message: &str| Err(FormatError::invalid(message, format!("questions.{id}")));
    if !is_payload(instructions) || instructions.as_str() == Some("") {
        return fail("`instructions` must be non-empty text, an object or an array");
    }
    match kind {
        QuestionKind::Choice => {
            if options.iter().any(|(key, description)| {
                key.is_empty() || !(description.is_null() || is_payload(description))
            }) {
                return fail(
                    "option keys must be non-empty, descriptions must be null, text, an object or an array",
                );
            }
            if options.len() < 2 {
                return fail("`criteria` must have at least 2 options");
            }
        }
        QuestionKind::Score => {
            if options
                .iter()
                .any(|(_, description)| !is_payload(description))
            {
                return fail("level descriptions must be text, an object or an array");
            }
        }
        QuestionKind::Noul => {
            if let Some(Value::Object(criteria)) = criteria
                && criteria.iter().any(|(key, description)| {
                    !NOUL_KEYS.contains(&key.as_str()) || !is_payload(description)
                })
            {
                return fail(
                    "`criteria` may only describe `false` and `true` with text, an object or an array",
                );
            }
        }
    }
    Ok(())
}

fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        Value::Object(map) => {
            let mut keys = map.keys().collect::<Vec<_>>();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|key| (key.clone(), sort_keys(&map[key])))
                    .collect::<Map<_, _>>(),
            )
        }
        other => other.clone(),
    }
}

/// Python's `str.isspace`.
fn python_space(c: char) -> bool {
    matches!(c, '\u{9}'..='\u{d}' | '\u{1c}'..='\u{20}' | '\u{85}' | '\u{a0}' | '\u{1680}')
        || matches!(
            c,
            '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}'
        )
        || c == '\u{3000}'
}

/// The tokenizer's special spellings in `text` with their angle brackets as JSON escapes, so they stay text.
pub fn h2o_quote(profile: &LabelDecision, text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    'scan: while let Some(c) = rest.chars().next() {
        for spelling in &profile.quoted_spellings {
            if rest.starts_with(spelling.as_str()) {
                out.push_str(&spelling.replace('<', "\\u003c").replace('>', "\\u003e"));
                rest = &rest[spelling.len()..];
                continue 'scan;
            }
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

/// A string as it is, any other value as `layout` writes it.
fn h2o_text(value: &Value, layout: &PythonJson) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => layout.dumps(other),
    }
}

/// The state as h2o-lightning reads it before its token budget: compact JSON.
pub fn h2o_state_text(value: &Value) -> String {
    h2o_text(value, &H2O_STATE)
}

/// A state past h2o-lightning's budget: its head and tail around an ellipsis line.
pub fn h2o_cut(head: &str, tail: &str) -> String {
    format!("{head}{H2O_CUT}{tail}")
}

/// h2o-lightning's template input: texts its shim writes, which the template only lays out.
fn h2o_input(profile: &LabelDecision, state: &Value, question: &LabelQuestion) -> Value {
    let instructions = h2o_text(&question.instructions, &H2O_INSTRUCTIONS);
    let n = question.options.len();
    let options = question
        .options
        .iter()
        .enumerate()
        .map(|(i, (key, description))| {
            let mut description = match description {
                // the template has a default, except for a score level, which reads as JSON null
                Value::Null if question.kind == QuestionKind::Score => json!("null"),
                Value::Null => Value::Null,
                other => json!(h2o_quote(profile, &h2o_text(other, &H2O_DESCRIPTION))),
            };
            let key = h2o_quote(profile, key);
            // the reference strips the user turn like `str.strip`, so the text that ends it loses its trailing space
            if i + 1 == n {
                let shown = match (&description, question.kind) {
                    (Value::Null, QuestionKind::Choice) => Some(key.clone()),
                    (Value::String(text), _) => Some(text.clone()),
                    _ => None,
                };
                if let Some(text) = shown {
                    let stripped = text.trim_end_matches(python_space);
                    if stripped != text {
                        description = json!(if stripped.is_empty() { " " } else { stripped });
                    }
                }
            }
            json!({"label": question.label_texts[i], "key": key, "description": description})
        })
        .collect::<Vec<_>>();
    json!({
        "type": question.kind.name(),
        "state": state,
        "instructions": h2o_quote(profile, instructions.trim_start_matches(python_space)),
        "options": options,
    })
}

/// kev's `render`: a JSON value flattened to text, an object's keys kept as labels and a list's items as `- ` lines.
fn kev_render(value: &Value, indent: usize, out: &mut String) {
    let pad = KEV_INDENT.repeat(indent);
    match value {
        Value::Null => {}
        Value::String(text) => out.push_str(text),
        Value::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                let mut text = String::new();
                kev_render(item, indent + 1, &mut text);
                if i > 0 {
                    out.push('\n');
                }
                out.push_str(&pad);
                out.push_str("- ");
                out.push_str(text.trim_start_matches([' ', '\t', '\n', '\r']));
            }
        }
        Value::Object(map) => {
            for (i, (key, item)) in map.iter().enumerate() {
                let nested = item.is_object() || item.is_array();
                if i > 0 {
                    out.push('\n');
                }
                out.push_str(&pad);
                out.push_str(key);
                out.push_str(if nested { ":\n" } else { ": " });
                kev_render(item, if nested { indent + 1 } else { 0 }, out);
            }
        }
    }
}

/// kev's text input, with `<|name|>` spellings broken (`<\u{a6}name\u{a6}>`) so they stay text.
fn kev_text(value: &Value) -> String {
    let mut text = String::new();
    kev_render(value, 0, &mut text);
    escape_special_tokens(&text)
}

/// `value` with every control token spelled in its strings and object keys kept as text.
fn guarded(profile: &LabelDecision, value: &Value) -> Value {
    if profile.control_spellings.is_empty() {
        return value.clone();
    }
    map_text(value, &|text| {
        guard_spellings(text, &profile.control_spellings)
    })
}

fn escape_special_tokens(text: &str) -> String {
    let is_name = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<|") {
        let after = &rest[start + 2..];
        let name_len = after.find(|c: char| !is_name(c)).unwrap_or(after.len());
        if name_len > 0 && after[name_len..].starts_with("|>") {
            out.push_str(&rest[..start]);
            out.push_str("<\u{a6}");
            out.push_str(&after[..name_len]);
            out.push_str("\u{a6}>");
            rest = &after[name_len + 2..];
        } else {
            out.push_str(&rest[..start + 1]);
            rest = &rest[start + 1..];
        }
    }
    out.push_str(rest);
    out
}

/// The options in the order a variant shows them (the second reversed), each with its label's text.
fn render_options(profile: &LabelDecision, question: &LabelQuestion, variant: usize) -> Value {
    let n = question.options.len();
    Value::Array(
        (0..n)
            .map(|i| {
                let (key, description) =
                    &question.options[if variant == 0 { i } else { n - 1 - i }];
                let mut option = match profile.family.renders_text() {
                    true => json!({
                        "key": kev_text(&json!(key)),
                        "description": match description {
                            Value::Null => Value::Null,
                            _ => json!(kev_text(description)),
                        },
                    }),
                    false => guarded(profile, &json!({"key": key, "description": description})),
                };
                if let Some(label) = question.label_texts.get(i) {
                    option["label"] = json!(label);
                }
                option
            })
            .collect(),
    )
}

/// What every question's prompt of a request shares: the state, the questions, and the placeholder of each image.
pub struct Prompt<'a> {
    pub state: &'a Value,
    pub questions: &'a [LabelQuestion],
    pub images: Value,
}

pub fn render(
    profile: &LabelDecision,
    prompt: &Prompt<'_>,
    question: &LabelQuestion,
    variant: usize,
) -> Result<String, FormatError> {
    let (state, questions) = (prompt.state, prompt.questions);
    let mut input = match profile.family.prepares_texts() {
        true => h2o_input(profile, state, question),
        false => json!({
            "id": guarded(profile, &json!(question.id)),
            "type": question.kind.name(),
            "instructions": guarded(profile, &question.instructions),
            "state": guarded(profile, state),
            "options": render_options(profile, question, variant),
        }),
    };
    if profile.family.lists_questions() {
        input["questions"] = questions
            .iter()
            .map(|q| {
                json!({
                    "id": guarded(profile, &json!(q.id)),
                    "type": q.kind.name(),
                    "instructions": guarded(profile, &q.instructions),
                    "options": render_options(profile, q, 0),
                })
            })
            .collect();
    }
    if profile.family.sorts_keys() {
        input = sort_keys(&input);
    }
    if profile.family.renders_text() {
        input["state"] = json!(kev_text(state));
        input["instructions"] = json!(kev_text(&question.instructions));
    }
    input["images"] = prompt.images.clone();
    render_template(profile, &input).map_err(render_failed)
}

/// The prompt of `questions` read together. After the first, each comes without the state, as the model was trained.
pub fn render_set(
    profile: &LabelDecision,
    prompt: &Prompt<'_>,
    questions: &[LabelQuestion],
) -> Result<SetPrompt, FormatError> {
    let lone = Prompt {
        state: &Value::Null,
        questions: &[],
        images: json!([]),
    };
    let has_state = !prompt.state.is_null();
    let header = if has_state { D1_HEADER } else { "" };
    let mut parts = Vec::with_capacity(questions.len());
    let mut own = 0;
    for question in questions {
        let part = |prompt: &Prompt<'_>| match question.reading {
            Reading::One => render_open(profile, prompt, question),
            _ => render_typed(profile, prompt, question),
        };
        // a question alone needs no place where it starts
        let mut alone = match questions.len() {
            1 => part(prompt)?,
            _ => part(&lone)?,
        };
        if questions.len() > 1 {
            let (_, asked) = alone.text.split_once(D1_HEAD).ok_or(FormatError::Layout)?;
            if parts.is_empty() {
                let first = part(prompt)?;
                let shared = first.text.strip_suffix(asked).ok_or(FormatError::Layout)?;
                if !shared.ends_with(header) {
                    return Err(FormatError::Layout);
                }
                own = shared.len();
                alone = first;
            } else {
                alone.text = format!("{header}{asked}");
            }
        }
        parts.push(alone);
    }
    let reads_state = |question: &LabelQuestion| matches!(question.reading, Reading::Value(_));
    let state = match parts.first() {
        Some(first) if has_state && questions.iter().any(reads_state) => {
            Some(state_text(profile, prompt, &first.text)?)
        }
        _ => None,
    };
    Ok(SetPrompt { parts, own, state })
}

/// The template's own prompt of a question, which one slot reads at its end.
fn render_open(
    profile: &LabelDecision,
    prompt: &Prompt<'_>,
    question: &LabelQuestion,
) -> Result<TypedPrompt, FormatError> {
    let mut text = render(profile, prompt, question, 0)?;
    let answer = text.split_off(text.rfind(D1_ASSISTANT).ok_or(FormatError::Layout)?);
    Ok(TypedPrompt {
        text,
        ends: vec![answer.len()],
        answer,
        more: false,
    })
}

/// The prompt of a question read in a way of its own (a `multiple` choice, a number, a box). The template has no such question,
/// so its text takes the place of a noul's ending, as in llama.cpp's server.
pub fn render_typed(
    profile: &LabelDecision,
    prompt: &Prompt<'_>,
    question: &LabelQuestion,
) -> Result<TypedPrompt, FormatError> {
    let noul = |instructions: Value, prompt: &Prompt<'_>| {
        let noul = LabelQuestion {
            id: question.id.clone(),
            kind: QuestionKind::Noul,
            instructions,
            options: D1_YES_NO.map(|key| (key.to_string(), Value::Null)).into(),
            label_texts: question.label_texts.clone(),
            label_groups: Vec::new(),
            reading: Reading::One,
            score_readout: None,
            abstain: None,
        };
        render(profile, prompt, &noul, 0)
    };
    let lone = noul(
        json!(""),
        &Prompt {
            state: &Value::Null,
            questions: &[],
            images: json!([]),
        },
    )?;
    let (_, ending) = lone.rsplit_once(D1_HEAD).ok_or(FormatError::Layout)?;
    let (_, lead) = ending
        .rsplit_once(D1_ASSISTANT)
        .ok_or(FormatError::Layout)?;
    let asked = noul(question.instructions.clone(), prompt)?;
    let mut text = asked
        .strip_suffix(ending)
        .ok_or(FormatError::Layout)?
        .to_string();
    let guard = |text: &str| guard_spellings(text, &profile.control_spellings);
    let mut answer = format!("{D1_ASSISTANT}{lead}");
    let mut ends = Vec::new();
    if let Reading::Estimate(estimate) = &question.reading {
        text.push_str(&estimate.ask(&question.label_texts, guard));
        return Ok(TypedPrompt {
            text,
            ends: vec![answer.len()],
            answer,
            more: false,
        });
    }
    let mut slot = |name: &str| {
        let line_end = if ends.is_empty() { "" } else { "\n" };
        answer.push_str(&format!("{line_end}{name}:"));
        ends.push(answer.len());
    };
    if let Reading::Boxes(boxes) = &question.reading {
        text.push_str(&boxes.ask());
        boxes.slots().iter().for_each(|name| slot(name));
        return Ok(TypedPrompt {
            text,
            answer,
            ends,
            more: boxes.most.is_some_and(|most| most < MAX_BOXES),
        });
    }
    if let Reading::Value(value) = &question.reading {
        text.push_str(&value.ask(guard));
        SLOTS.iter().for_each(|name| slot(name));
        return Ok(TypedPrompt {
            text,
            answer,
            ends,
            more: false,
        });
    }
    text.push_str("\n\nOptions:\n");
    for (i, (key, description)) in question.options.iter().enumerate() {
        let name = guard(&PYTHON_DUMPS.dumps(&json!(key)));
        let meaning = match description {
            Value::Null => key.clone(),
            Value::String(meaning) if meaning.is_empty() => key.clone(),
            Value::String(meaning) => meaning.clone(),
            meaning => PYTHON_DUMPS.dumps(meaning),
        };
        let line_end = if i > 0 { "\n" } else { "" };
        text.push_str(&format!("{line_end}{name}: {}", guard(&meaning)));
        slot(&name);
    }
    text.push_str("\n\nReply with yes or no for each option.");
    Ok(TypedPrompt {
        text,
        answer,
        ends,
        more: false,
    })
}

/// The state in the prompt's `text`, where it comes after the media.
fn state_text(
    profile: &LabelDecision,
    prompt: &Prompt<'_>,
    text: &str,
) -> Result<StateText, FormatError> {
    let media = prompt.images.as_array().into_iter().flatten();
    let media = media.filter_map(Value::as_str).map(str::len).sum::<usize>();
    let start = text.find(D1_HEAD).ok_or(FormatError::Layout)? + D1_HEAD.len() + media;
    let state = StateText::new(&guarded(profile, prompt.state), &D1_STATE, start);
    match text
        .get(start..)
        .is_some_and(|text| text.starts_with(state.text()))
    {
        true => Ok(state),
        false => Err(FormatError::Layout),
    }
}

/// The profile's `systemone` template rendered over `input`, with llama.cpp's filters.
fn render_template(profile: &LabelDecision, input: &Value) -> Result<String, minijinja::Error> {
    let mut env = minijinja::Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    // llama.cpp's tojson, which these templates were converted for: json.dumps's layout and float repr, no ASCII
    // escaping unless asked
    env.add_filter(
        "tojson",
        |value: minijinja::Value, kwargs: minijinja::value::Kwargs| {
            let value = serde_json::to_value(&value).map_err(|e| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
            })?;
            let indent = kwargs.get::<Option<usize>>("indent")?;
            let separators = kwargs
                .get::<Option<Vec<String>>>("separators")?
                .unwrap_or_default();
            let layout = PythonJson {
                indent,
                item_sep: separators
                    .first()
                    .map_or(if indent.is_some() { "," } else { ", " }, String::as_str),
                key_sep: separators.get(1).map_or(": ", String::as_str),
                ensure_ascii: kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false),
                python_floats: true,
            };
            kwargs.assert_all_used()?;
            Ok(minijinja::Value::from_safe_string(layout.dumps(&value)))
        },
    );
    env.add_filter("trim", |text: String| {
        text.trim_matches(TRIM_CHARS).to_string()
    });
    env.add_template(TEMPLATE, &profile.template)?;
    env.get_template(TEMPLATE)?
        .render(minijinja::Value::from_serialize(input))
}

/// `value` with `change` made to every string and object key.
fn map_text(value: &Value, change: &dyn Fn(&str) -> String) -> Value {
    match value {
        Value::String(text) => Value::String(change(text)),
        Value::Array(items) => Value::Array(items.iter().map(|v| map_text(v, change)).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (change(k), map_text(v, change)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// `value` with `from` replaced by `to` in every string and object key.
fn replace_text(value: &Value, from: &str, to: &str) -> Value {
    map_text(value, &|text| text.replace(from, to))
}

/// What a piece of clef's prompt is: text between spans, a question's span, or an option's span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Piece {
    Text,
    Question(QuestionKind),
    Option,
}

/// clef's one prompt for every question, split at its piece markers into each piece's text and role.
pub fn joint_pieces(
    profile: &LabelDecision,
    state: &Value,
    questions: &[LabelQuestion],
    images: &Value,
) -> Result<Vec<(String, Piece)>, FormatError> {
    let input = json!({
        "state": state,
        "questions": questions
            .iter()
            .map(|q| json!({
                "id": q.id,
                "type": q.kind.name(),
                "instructions": q.instructions,
                "options": q.options
                    .iter()
                    .map(|(key, description)| json!({"key": key, "description": description}))
                    .collect::<Vec<_>>(),
            }))
            .collect::<Vec<_>>(),
    });
    // the template is given sorted keys, and no marker of its own or control token in the input
    let input = replace_text(&sort_keys(&input), CLEF_MARKER, CLEF_MARKER_ESCAPED);
    let mut input = guarded(profile, &input);
    input["images"] = images.clone();
    input["sep"] = json!(CLEF_SEP);
    input["mark_question"] = json!(CLEF_MARK_QUESTION);
    input["mark_option"] = json!(CLEF_MARK_OPTION);
    let prompt = render_template(profile, &input).map_err(render_failed)?;
    let mut kinds = questions.iter().map(|q| q.kind);
    let mut pieces = Vec::new();
    let mut split = prompt.split(CLEF_SEP).peekable();
    // the text before the images is tokenized with them, as llama.cpp's server does
    if let Some(placeholder) = images.get(0).and_then(Value::as_str) {
        let mut head = String::new();
        while !head.contains(placeholder) {
            head.push_str(split.next().ok_or(FormatError::Layout)?);
        }
        if head.contains(CLEF_MARKER) {
            return Err(FormatError::Layout);
        }
        pieces.push((head, Piece::Text));
    }
    for piece in split {
        let (text, role) = if let Some(text) = piece.strip_prefix(CLEF_MARK_QUESTION) {
            let kind = kinds.next().ok_or(FormatError::Layout)?;
            (text, Piece::Question(kind))
        } else if let Some(text) = piece.strip_prefix(CLEF_MARK_OPTION) {
            (text, Piece::Option)
        } else {
            (piece, Piece::Text)
        };
        pieces.push((text.to_string(), role));
    }
    Ok(pieces)
}

/// Nemotron 3.5 Decision's prompt as the texts tokenized one by one: the state in an object left open, then, past the
/// separator, the question that closes it (`prepare_decisions` in NVIDIA's code); one text without a separator.
pub fn nemotron_pieces(
    profile: &LabelDecision,
    state: &Value,
    question: &LabelQuestion,
) -> Result<Vec<String>, FormatError> {
    let options = question
        .options
        .iter()
        .zip(&question.label_texts)
        .map(|((key, meaning), code)| json!({"code": code, "label": key, "meaning": meaning}))
        .collect::<Vec<_>>();
    let opened = PYTHON_DUMPS.dumps(&json!({ "state": state }));
    let asked = PYTHON_DUMPS.dumps(&json!({
        "question": question.instructions,
        "options": options,
    }));
    let opened = &opened[..opened.len() - 1];
    let asked = format!(", {}", &asked[1..]);
    let part = |name: &str, content: &str| {
        let content = isolate_spellings(
            &content.replace(TRANSFORMERS_MARKS, ""),
            &profile.control_spellings,
        );
        let input = json!({"decision_part": name, "decision_content": content});
        render_template(profile, &input).map_err(render_failed)
    };
    match profile.state_end {
        Some(_) => Ok(vec![part("state", opened)?, part("question", &asked)?]),
        None => Ok(vec![part("full", &format!("{opened}{asked}"))?]),
    }
}

/// The prompt's tokens from its tokenized pieces: one separator between them, and one mask token, at the end.
pub fn nemotron_ids(
    profile: &LabelDecision,
    pieces: Vec<Vec<u32>>,
) -> Result<Vec<u32>, FormatError> {
    let mut ids = Vec::new();
    for (i, piece) in pieces.into_iter().enumerate() {
        ids.extend((i > 0).then_some(profile.state_end).flatten());
        ids.extend(piece);
    }
    let count = |token: Option<u32>| ids.iter().filter(|&&id| Some(id) == token).count();
    let separated = profile.state_end.is_none() || count(profile.state_end) == 1;
    match separated && count(profile.marker) == 1 && ids.last().copied() == profile.marker {
        true => Ok(ids),
        false => Err(FormatError::Layout),
    }
}

/// `value` with special token spellings broken in every string and object key, as in llama.cpp's server.
fn escape_values(value: &Value) -> Value {
    map_text(value, &escape_special_tokens)
}

/// The most tokens an option and the question may keep: the options share `max(96, min(24 n + 32, 16384 / 2))`, less
/// three tokens of framing each.
fn d1omni_budgets(n_options: usize, max_tokens: usize) -> (usize, usize) {
    let budget = D1OMNI_MIN_OPTION_BUDGET
        .max((D1OMNI_OPTION_TOKENS * n_options + D1OMNI_OPTION_BASE).min(max_tokens / 2));
    let option_max = D1OMNI_MIN_OPTION_TOKENS
        .max(budget.saturating_sub(D1OMNI_OPTION_OVERHEAD * n_options) / n_options.max(1));
    (option_max, D1OMNI_MIN_QUESTION_TOKENS.max(budget))
}

/// What a piece of d1-omni's prompt is: the state, cut to the room the rest leaves; text cut to `limit` tokens; or
/// text kept whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum D1omniPiece {
    State,
    Limited(usize),
    Whole,
}

/// d1-omni's prompt for one question, as llama.cpp's server builds it: the template's pieces, to be tokenized one by
/// one, and the most tokens the prompt may take.
pub fn d1omni_pieces(
    profile: &LabelDecision,
    request_state: &Value,
    question: &LabelQuestion,
    n_media: usize,
    is_audio: bool,
) -> Result<(Vec<(String, D1omniPiece)>, usize), FormatError> {
    let input = json!({
        "id": question.id,
        "type": question.kind.name(),
        "instructions": question.instructions,
        "state": request_state,
        "options": render_options(profile, question, 0),
    });
    let mut input = replace_text(&escape_values(&input), D1OMNI_MARKER, D1OMNI_MARKER_ESCAPED);
    // one marker a file; the media themselves go ahead of the text
    let media_markers = MEDIA_MARKER.repeat(n_media);
    input["audio"] = json!(is_audio);
    input["images"] = json!(vec![MEDIA_MARKER; n_media]);
    input["sep"] = json!(D1OMNI_SEP);
    input["mark_state"] = json!(D1OMNI_MARK_STATE);
    input["mark_question"] = json!(D1OMNI_MARK_QUESTION);
    input["mark_option"] = json!(D1OMNI_MARK_OPTION);
    let prompt = render_template(profile, &input).map_err(render_failed)?;
    // beside media the text gets the model's image or audio text length
    let max_tokens = match (n_media, is_audio) {
        (0, _) => D1OMNI_MAX_TOKENS,
        (_, true) => D1OMNI_MAX_AUDIO_TOKENS,
        (_, false) => D1OMNI_MAX_IMAGE_TOKENS,
    };
    let (option_max, question_max) = d1omni_budgets(question.options.len(), max_tokens);
    let mut split = prompt.split(D1OMNI_SEP);
    if split.next() != Some(media_markers.as_str()) {
        return Err(FormatError::Layout);
    }
    let pieces = split
        .map(|piece| {
            let (text, role) = if let Some(text) = piece.strip_prefix(D1OMNI_MARK_STATE) {
                (text, D1omniPiece::State)
            } else if let Some(text) = piece.strip_prefix(D1OMNI_MARK_QUESTION) {
                (text, D1omniPiece::Limited(question_max))
            } else if let Some(text) = piece.strip_prefix(D1OMNI_MARK_OPTION) {
                (text, D1omniPiece::Limited(option_max))
            } else {
                (piece, D1omniPiece::Whole)
            };
            (text.to_string(), role)
        })
        .collect();
    Ok((pieces, max_tokens))
}

/// d1-omni's prompt tokens from its tokenized pieces, with the position of each option's marker.
pub fn d1omni_ids(
    profile: &LabelDecision,
    pieces: Vec<(Vec<u32>, D1omniPiece)>,
    max_tokens: usize,
    n_options: usize,
) -> Result<(Vec<u32>, Vec<u32>), FormatError> {
    let (mut head, mut body, mut tail) = (Vec::new(), None, Vec::new());
    for (mut tokens, role) in pieces {
        if let D1omniPiece::Limited(limit) = role {
            tokens.truncate(limit);
        }
        match (role == D1omniPiece::State, &body) {
            (true, None) => body = Some(tokens),
            (true, Some(_)) => return Err(FormatError::Layout),
            (false, None) => head.extend(tokens),
            (false, Some(_)) => tail.extend(tokens),
        }
    }
    let mut body = body.ok_or(FormatError::Layout)?;
    body.truncate(max_tokens.saturating_sub(head.len() + tail.len()));
    let mut ids = head;
    ids.extend(body);
    ids.extend(tail);
    ids.truncate(max_tokens);
    let marker = profile.marker.ok_or(FormatError::Layout)?;
    let markers = ids
        .iter()
        .enumerate()
        .filter(|(_, token)| **token == marker)
        .map(|(i, _)| i as u32)
        .collect::<Vec<_>>();
    if markers.len() != n_options {
        return Err(FormatError::invalid(
            "the options do not fit in the context",
            "questions",
        ));
    }
    Ok((ids, markers))
}

/// clef's layout from its tokenized pieces: the prompt tokens, each question's span and each option's span.
pub fn joint_layout(
    pieces: Vec<(Vec<u32>, Piece)>,
    questions: &[LabelQuestion],
) -> Result<JointLayout, FormatError> {
    let mut layout = JointLayout::default();
    for (tokens, role) in pieces {
        let span = layout.tokens.len()..layout.tokens.len() + tokens.len();
        if role != Piece::Text && span.is_empty() {
            return Err(FormatError::invalid(
                "the instructions and the options of a question must not be empty",
                "questions",
            ));
        }
        match role {
            Piece::Question(kind) => layout.questions.push((kind, span)),
            // an option belongs to the question before it; a prompt of one question may list them first
            Piece::Option => {
                let question = match questions.len() {
                    1 => 0,
                    _ => layout
                        .questions
                        .len()
                        .checked_sub(1)
                        .ok_or(FormatError::Layout)?,
                };
                layout.options.push((question, span));
            }
            Piece::Text => {}
        }
        layout.tokens.extend(tokens);
    }
    let n_options = questions.iter().map(|q| q.options.len()).sum::<usize>();
    if layout.questions.len() != questions.len() || layout.options.len() != n_options {
        return Err(FormatError::Layout);
    }
    Ok(layout)
}

/// The layout over the tokens the model read: the images sit before every span, so their expansion moves each span by
/// the same count.
pub fn shift_layout(mut layout: JointLayout, tokens: Vec<u32>) -> Result<JointLayout, FormatError> {
    let shift = tokens
        .len()
        .checked_sub(layout.tokens.len())
        .ok_or(FormatError::Layout)?;
    if shift > 0 {
        let moved = |span: &std::ops::Range<usize>| span.start + shift..span.end + shift;
        layout.questions = layout
            .questions
            .iter()
            .map(|(kind, span)| (*kind, moved(span)))
            .collect();
        layout.options = layout
            .options
            .iter()
            .map(|(q, span)| (*q, moved(span)))
            .collect();
        layout.tokens = tokens;
    }
    Ok(layout)
}

/// The joint head's option scores, split per question.
pub fn split_scores(scores: &[f32], questions: &[LabelQuestion]) -> Vec<Vec<f32>> {
    let mut rest = scores;
    let mut per_question = Vec::with_capacity(questions.len());
    for question in questions {
        let (own, tail) = rest.split_at(question.options.len());
        per_question.push(own.to_vec());
        rest = tail;
    }
    per_question
}

/// The answer from each variant's label logits: a softmax at the calibrated temperature, averaged over the variants.
pub fn answer(
    profile: &LabelDecision,
    question: &LabelQuestion,
    scores: &[Vec<f32>],
    with_media: bool,
) -> DecisionAnswer {
    let own = scores.first().map_or(&[][..], Vec::as_slice);
    match &question.reading {
        Reading::One => {}
        Reading::Multiple => return multiple_answer(profile, question, own),
        Reading::Estimate(estimate) => return estimate_answer(profile, estimate, own),
        Reading::Boxes(boxes) => return boxes.answer(profile, own),
        // no scores are no answer
        Reading::Value(value) => return value.answer(profile, None, &[], &Default::default()),
    }
    let n = profile
        .family
        .outputs(question.kind, question.options.len());
    // a model may have its own temperature for requests with media
    let temperature = match profile.temperatures.get(MEDIA_TEMPERATURE) {
        // d1-omni has no calibration for media
        _ if with_media && profile.family.scores_markers() => 1.0,
        Some(&media) if with_media => f64::from(media),
        _ => f64::from(profile.temperature(question.kind, question.options.len())),
    };
    let bias = (question.kind == QuestionKind::Score)
        .then(|| profile.score_bias.get(&n))
        .flatten();
    let mut p = vec![0.0f64; n];
    for (variant, logits) in scores.iter().enumerate() {
        let logits = logits
            .iter()
            .enumerate()
            .map(|(i, &z)| f64::from(z) + bias.map_or(0.0, |bias| f64::from(bias[i])))
            .collect::<Vec<_>>();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp = logits
            .iter()
            .map(|z| ((z - max) / temperature).exp())
            .collect::<Vec<_>>();
        let total = exp.iter().sum::<f64>();
        for (i, e) in exp.iter().enumerate() {
            // the second variant is in the reverse order
            let at = if variant == 0 { i } else { n - 1 - i };
            p[at] += e / total / scores.len() as f64;
        }
    }

    let keys = || question.options.iter().map(|(key, _)| key.clone());
    let default_readout = match profile.family.median_score() {
        true => DecisionScoreReadout::Median,
        false => DecisionScoreReadout::Mean,
    };
    match question.kind {
        QuestionKind::Noul if n != question.options.len() => DecisionAnswer::Noul {
            // lev's ratings run from false to true
            noul: p
                .iter()
                .enumerate()
                .map(|(i, p)| p * i as f64 / (n - 1) as f64)
                .sum(),
        },
        QuestionKind::Noul => DecisionAnswer::Noul {
            noul: keys()
                .zip(&p)
                .find(|(key, _)| key == NOUL_TRUE)
                .map_or(0.0, |(_, &p)| p),
        },
        QuestionKind::Choice => {
            let abstained = question.abstain.filter(|abstain| abstain.applies(&p));
            let best = abstained.map_or_else(|| first_max(&p), |abstain| abstain.to);
            DecisionAnswer::Choice {
                choice: question.options[best].0.clone(),
                confidence: match abstained {
                    Some(_) => p[best],
                    None => confidence(profile, question.kind, &p),
                },
                probabilities: keys().zip(p).collect(),
            }
        }
        QuestionKind::Score => DecisionAnswer::Score {
            score: match question.score_readout.unwrap_or(default_readout) {
                DecisionScoreReadout::Median => median_level(&p) as f64,
                DecisionScoreReadout::Mean => p.iter().enumerate().map(|(i, p)| i as f64 * p).sum(),
                DecisionScoreReadout::Argmax => first_max(&p) as f64,
            },
            legend: question
                .options
                .iter()
                .map(|(key, description)| {
                    let description = match description {
                        Value::String(_) => description.clone(),
                        _ if profile.family.canonical_legend() => {
                            Value::String(sort_keys(description).to_string())
                        }
                        _ => description.clone(),
                    };
                    (key.clone(), description)
                })
                .collect(),
            confidence: confidence(profile, question.kind, &p),
            probabilities: keys().zip(p).collect(),
        },
    }
}

/// A `multiple` choice's answer from each option's yes and no scores, which have no temperature.
fn multiple_answer(
    profile: &LabelDecision,
    question: &LabelQuestion,
    scores: &[f32],
) -> DecisionAnswer {
    let probabilities = question
        .options
        .iter()
        .zip(scores.as_chunks::<{ D1_YES_NO.len() }>().0)
        .map(|((key, _), &[yes, no])| {
            let holds = 1.0 / (1.0 + (f64::from(no) - f64::from(yes)).exp());
            (
                key.clone(),
                profile.calibrated(D1_MULTIPLE_CALIBRATION, holds),
            )
        })
        .collect::<IndexMap<_, _>>();
    DecisionAnswer::Choices {
        choices: probabilities
            .iter()
            .filter(|(_, p)| **p >= CHOSEN)
            .map(|(key, _)| key.clone())
            .collect(),
        probabilities,
    }
}

/// A number's answer from the score of each of its values, which have no temperature: the calibration says which quantile
/// of the model's the 10th, the 50th and the 90th percentile are.
fn estimate_answer(profile: &LabelDecision, estimate: &Estimate, scores: &[f32]) -> DecisionAnswer {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mass = scores.iter().map(|z| f64::from(z - max).exp());
    let levels = ESTIMATE_PERCENTILES.map(|p| profile.uncalibrated(D1_ESTIMATE_CALIBRATION, p));
    let [low, number, high] = quantiles(&mass.collect::<Vec<_>>(), &estimate.values, levels);
    DecisionAnswer::Estimate {
        number,
        interval: [low, high],
        unit: estimate.unit.clone(),
    }
}

/// How far from the last of an answer's tokens `lines` the one is that ends `line`, the start of the same text: its
/// colon, which may share its token with the line break after it.
pub fn line_end(lines: &[u32], line: &[u32]) -> Result<usize, FormatError> {
    let before = line.len().checked_sub(1).ok_or(FormatError::Layout)?;
    match lines.len() > before && lines[..before] == line[..before] {
        true => Ok(lines.len() - line.len()),
        false => Err(FormatError::Layout),
    }
}

impl Abstain {
    fn applies(self, p: &[f64]) -> bool {
        let others = p.iter().enumerate().filter(|(i, _)| *i != self.to);
        let (most, total) = others.fold((0.0, 0.0), |(most, total), (_, &p)| {
            (f64::max(most, p), total + p)
        });
        total <= 0.0 || most < self.below * total
    }
}

/// The first level by which half of the probability is reached.
fn median_level(p: &[f64]) -> usize {
    let mut mass = 0.0;
    p.iter()
        .position(|p| {
            mass += p;
            mass >= 0.5
        })
        .unwrap_or(p.len() - 1)
}

/// TypeSafe's published confidences, or one minus the normalized entropy for the families that report that.
fn confidence(profile: &LabelDecision, kind: QuestionKind, p: &[f64]) -> f64 {
    let n = p.len();
    if n < 2 {
        return 1.0;
    }
    if profile.family.entropy_confidence() {
        let entropy = -p
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|p| p * p.ln())
            .sum::<f64>();
        return (1.0 - entropy / (n as f64).ln()).clamp(0.0, 1.0);
    }
    let mode = first_max(p);
    if profile.family.plain_confidence() {
        return p[mode];
    }
    match kind {
        QuestionKind::Score => {
            let center = (n - 1) as f64 / 2.0;
            let dist = p
                .iter()
                .enumerate()
                .map(|(i, p)| p * (i as f64 - mode as f64).abs())
                .sum::<f64>();
            let uniform = (0..n)
                .map(|i| (i as f64 - center).abs() / n as f64)
                .sum::<f64>();
            (1.0 - dist / uniform).max(0.0)
        }
        _ => {
            let uniform = 1.0 / n as f64;
            ((p[mode] - uniform) / (1.0 - uniform)).max(0.0)
        }
    }
}

/// The position of each option's end token, where a pointer head reads its key.
pub fn pointer_markers(
    tokens: &[u32],
    option_end: u32,
    n_options: usize,
) -> Result<Vec<usize>, FormatError> {
    let markers = tokens
        .iter()
        .enumerate()
        .filter(|(_, token)| **token == option_end)
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    if markers.len() != n_options {
        return Err(FormatError::invalid(
            "unexpected layout of the decision prompt",
            "questions",
        ));
    }
    Ok(markers)
}

/// The last row's query (its first `half` columns) against each marker row's key (the rest), over the key width's
/// square root.
pub fn pointer_scores(rows: &[Vec<f32>], half: usize, markers: &[usize]) -> Vec<f32> {
    let Some(last) = rows.last() else {
        return Vec::new();
    };
    let query = &last[..half];
    let scale = (half as f32).sqrt();
    markers
        .iter()
        .map(|&marker| {
            let key = &rows[marker][half..];
            query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() / scale
        })
        .collect()
}

/// Media the model can read: a type whose prompt has a place for images, loaded with its projector.
pub fn check_media(
    profile: &LabelDecision,
    images: usize,
    audios: usize,
) -> Result<(), FormatError> {
    let fail = |message: &str| Err(FormatError::invalid(message, "files"));
    if !profile.family.takes_images() {
        return fail("this decision model's prompt has no place for images");
    }
    // d1-omni reads images or one audio clip ahead of its prompt
    if profile.family.scores_markers() {
        if audios > 0 && (audios > 1 || images > 0) {
            return fail("a request takes images or one audio clip, not both");
        }
        let placeholder = match audios {
            0 => &profile.image_placeholder,
            _ => &profile.audio_placeholder,
        };
        return match placeholder {
            Some(_) => Ok(()),
            None => fail(NO_PROJECTOR),
        };
    }
    if audios > 0 && profile.audio_placeholder.is_none() {
        return fail("this decision model does not take audio");
    }
    if images > 0 && profile.image_placeholder.is_none() {
        return fail(NO_PROJECTOR);
    }
    match profile.family.images_required() {
        Some(required) if images != required => fail(&format!(
            "this model needs exactly {required} images (the original, then the rendered one), got {images}"
        )),
        _ => Ok(()),
    }
}

/// The picture a box is in, which a request with such a question has one of.
pub fn check_pictures(questions: &[LabelQuestion], images: usize) -> Result<(), FormatError> {
    let boxes = |q: &&LabelQuestion| matches!(q.reading, Reading::Boxes(_));
    match questions.iter().find(boxes) {
        Some(question) => check_picture(&question.id, images),
        None => Ok(()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Audio,
}

/// The text each of a request's media takes in the prompt, in the request's order, or for Clef all images first.
pub fn media_placeholders(profile: &LabelDecision, order: &[MediaKind]) -> Value {
    let placeholder = |kind: &MediaKind| match kind {
        MediaKind::Image => profile.image_placeholder.as_deref().unwrap_or_default(),
        MediaKind::Audio => profile.audio_placeholder.as_deref().unwrap_or_default(),
    };
    let mut order = order.to_vec();
    if profile.family.joint() && !profile.family.joint_per_question() {
        order.sort_by_key(|kind| *kind == MediaKind::Audio);
    }
    json!(order.iter().map(placeholder).collect::<Vec<_>>())
}

/// The request's own media markers made plain text, as llama.cpp's server makes them, in the state and questions.
pub fn strip_media_markers(
    state: &Value,
    questions: Vec<LabelQuestion>,
) -> (Value, Vec<LabelQuestion>) {
    let state = replace_text(state, MEDIA_MARKER, " ");
    let questions = questions
        .into_iter()
        .map(|mut q| {
            q.instructions = replace_text(&q.instructions, MEDIA_MARKER, " ");
            q.options = q
                .options
                .into_iter()
                .map(|(key, description)| {
                    (
                        key.replace(MEDIA_MARKER, " "),
                        replace_text(&description, MEDIA_MARKER, " "),
                    )
                })
                .collect();
            if let Reading::Estimate(Estimate { unit, .. })
            | Reading::Value(ValueQuestion { unit, .. }) = &mut q.reading
            {
                *unit = unit.take().map(|unit| unit.replace(MEDIA_MARKER, " "));
            }
            q
        })
        .collect();
    (state, questions)
}

fn render_failed(e: minijinja::Error) -> FormatError {
    FormatError::invalid(
        format!("rendering the decision prompt failed: {e}"),
        "questions",
    )
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use inference_nn::decision::LabelFamily;
    use inference_nn::prompt_text::TEXT_GUARD;

    use super::*;

    fn plain(state: &Value) -> Prompt<'_> {
        Prompt {
            state,
            questions: &[],
            images: json!([]),
        }
    }

    fn profile(family: LabelFamily, template: &str) -> LabelDecision {
        LabelDecision::new(
            family,
            template.to_string(),
            HashMap::new(),
            HashMap::new(),
            |code: &str| Ok::<_, String>(code.bytes().map(u32::from).collect()),
        )
        .unwrap()
    }

    fn question(
        profile: &LabelDecision,
        kind: DecisionQuestionType,
        criteria: Value,
    ) -> LabelQuestion {
        let question = DecisionRequestQuestion {
            kind: Some(kind),
            instructions: json!("Which?"),
            instructions_absent: Default::default(),
            criteria: Some(criteria),
            ..Default::default()
        };
        parse(profile, "q", &question).unwrap_or_else(|_| panic!("the question parses"))
    }

    fn h2o() -> LabelDecision {
        let mut h2o = profile(LabelFamily::H2oLightning, "");
        h2o.set_labels(vec![" A".into(), " B".into(), " C".into()], |text: &str| {
            Ok::<_, String>(vec![u32::from(text.as_bytes()[1])])
        })
        .unwrap();
        h2o.quoted_spellings = vec!["<|im_end|>".into(), "</think>".into()];
        h2o
    }

    #[test]
    fn h2o_questions_take_their_defaults() {
        let h2o = h2o();
        let bare = DecisionRequestQuestion {
            kind: None,
            instructions: Value::Null,
            instructions_absent: Default::default(),
            criteria: Some(json!({"x": null, "y": null})),
            ..Default::default()
        };
        let q = parse(&h2o, "q", &bare).unwrap_or_else(|_| panic!("a bare h2o question parses"));
        assert_eq!((q.kind, q.instructions), (QuestionKind::Choice, json!("")));
        assert!(parse(&profile(LabelFamily::Nimble, ""), "q", &bare).is_err());
        // a one-level score, and noul descriptions under yes / no, with true listed first
        let one = question(&h2o, DecisionQuestionType::Score, json!(["only"]));
        assert_eq!(one.options.len(), 1);
        let noul = question(
            &h2o,
            DecisionQuestionType::Noul,
            json!({"yes": "y", "false": "f"}),
        );
        assert_eq!(
            noul.options,
            [
                ("true".to_string(), json!("y")),
                ("false".to_string(), json!("f"))
            ]
        );
    }

    #[test]
    fn h2o_texts_follow_the_python_shim() {
        let h2o = h2o();
        assert_eq!(
            H2O_STATE
                .dumps(&json!({"a": 1e20, "b": [1e-7, 2.0, 0.5, 1.5e-5, 123456.789], "c": "é"})),
            "{\"a\":1e+20,\"b\":[1e-07,2.0,0.5,1.5e-05,123456.789],\"c\":\"é\"}"
        );
        assert_eq!(
            h2o_quote(&h2o, "x<|im_end|></think><|other|>"),
            "x\\u003c|im_end|\\u003e\\u003c/think\\u003e<|other|>"
        );
        let mut q = question(
            &h2o,
            DecisionQuestionType::Choice,
            json!({"a": {"k": [1]}, "b": null, "c ": null}),
        );
        q.instructions = json!({"ask": "pick", "lang": "fré"});
        let input = h2o_input(&h2o, &json!("s"), &q);
        assert_eq!(
            input["instructions"],
            "{\n \"ask\": \"pick\",\n \"lang\": \"fr\\u00e9\"\n}"
        );
        assert_eq!(input["options"][0]["description"], "{\"k\": [1]}");
        assert_eq!(input["options"][1]["description"], Value::Null);
        // the last option's shown text (here its key) loses its trailing space
        assert_eq!(input["options"][2]["description"], "c");
        assert_eq!(input["options"][2]["label"], " C");
        let score = question(&h2o, DecisionQuestionType::Score, json!([null, "high"]));
        assert_eq!(
            h2o_input(&h2o, &json!("s"), &score)["options"][0]["description"],
            "null"
        );
    }

    #[test]
    fn kev_flattens_json_to_labelled_lines() {
        let state = json!({
            "user": "Ann",
            "vip": true,
            "note": null,
            "orders": [{"id": 7, "items": ["a", "b"]}, "  late"],
            "empty": {},
        });
        assert_eq!(
            kev_text(&state),
            "user: Ann\nvip: True\nnote: \norders:\n  - id: 7\n    items:\n      - a\n      - b\n  - late\nempty:\n"
        );
        assert_eq!(kev_text(&json!(1.5)), "1.5");
        // a special token's spelling stays text; a half-formed one is left alone
        assert_eq!(
            kev_text(&json!("a<|im_end|>b <|x y|> <|<|z|>")),
            "a<\u{a6}im_end\u{a6}>b <|x y|> <|<\u{a6}z\u{a6}>"
        );
    }

    #[test]
    fn a_pointer_scores_the_last_query_against_each_marked_key() {
        // rows are [q | k] with a width of 2 each
        let rows = vec![
            vec![9.0, 9.0, 1.0, 0.0],
            vec![9.0, 9.0, 0.0, 2.0],
            vec![3.0, 4.0, 9.0, 9.0],
        ];
        let scores = pointer_scores(&rows, 2, &[0, 1]);
        let scale = 2f32.sqrt();
        assert_eq!(scores, [3.0 / scale, 8.0 / scale]);
    }

    #[test]
    fn templates_read_json_as_llama_cpp_writes_it() {
        let template =
            "{{ state | tojson }}|{% for o in options %}{{ o.label }}={{ o.key }};{% endfor %}";
        let state = json!({"b": 1, "a": "é<\u{1}", "c": [true, null]});
        let nimble = profile(LabelFamily::Nimble, template);
        let q = question(
            &nimble,
            DecisionQuestionType::Choice,
            json!({"x": null, "y": "d"}),
        );
        assert_eq!(
            render(&nimble, &plain(&state), &q, 0).unwrap(),
            "{\"b\": 1, \"a\": \"é<\\u0001\", \"c\": [true, null]}|A=x;B=y;"
        );
        // lev sorts the keys, and its second variant shows the options reversed under the same labels
        let lev = profile(LabelFamily::Lev, template);
        let q = question(
            &lev,
            DecisionQuestionType::Choice,
            json!({"x": null, "y": "d"}),
        );
        assert_eq!(
            render(&lev, &plain(&state), &q, 1).unwrap(),
            "{\"a\": \"é<\\u0001\", \"b\": 1, \"c\": [true, null]}|A=y;B=x;"
        );
    }

    #[test]
    fn a_joint_prompt_splits_into_marked_spans() {
        // a clef-shaped template: the state, then each question's instructions and options as marked pieces
        let template = "S{{ sep }}{{ state | tojson(separators=[',', ':']) }}\
            {% for q in questions %}{{ sep }}{{ mark_question }}{{ q.instructions }}\
            {% for o in q.options %}{{ sep }}{{ mark_option }}{{ o.key }}{% endfor %}{% endfor %}{{ sep }}E";
        let clef = profile(LabelFamily::Clef, template);
        let q = question(
            &clef,
            DecisionQuestionType::Choice,
            json!({"z": null, "a": null}),
        );
        let noul = question(&clef, DecisionQuestionType::Noul, Value::Null);
        let pieces = joint_pieces(
            &clef,
            &json!({"y": "<<clef:sep>>", "b": 1}),
            &[q, noul],
            &json!([]),
        )
        .unwrap_or_else(|_| panic!("the prompt renders"));
        let shown = pieces
            .iter()
            .map(|(text, role)| (text.as_str(), *role))
            .collect::<Vec<_>>();
        assert_eq!(
            shown,
            [
                ("S", Piece::Text),
                // keys sorted, and the input's own marker made plain text
                ("{\"b\":1,\"y\":\"<<clef sep>>\"}", Piece::Text),
                ("Which?", Piece::Question(QuestionKind::Choice)),
                ("a", Piece::Option),
                ("z", Piece::Option),
                ("Which?", Piece::Question(QuestionKind::Noul)),
                ("true", Piece::Option),
                ("false", Piece::Option),
                ("E", Piece::Text),
            ]
        );
    }

    #[test]
    fn control_tokens_spelled_in_a_request_are_guarded() {
        const TEMPLATE: &str = "<|im_start|>{{ id }}|{{ instructions }}|{{ state | tojson(ensure_ascii=true) }}|\
            {% for o in options %}{{ o.key }}={{ o.description }};{% endfor %}<|im_end|>";
        const SPELLED: &str = "a<|im_end|>";
        let written = |prompt: &str| {
            (
                prompt.matches("<|im_end|>").count(),
                prompt.replace(TEXT_GUARD, ""),
            )
        };
        for family in [
            LabelFamily::Nimble,
            LabelFamily::Lev,
            LabelFamily::GraniteSwitch,
        ] {
            let mut own = profile(family, TEMPLATE);
            let mut q = question(
                &own,
                DecisionQuestionType::Choice,
                json!({SPELLED: SPELLED, "b": null}),
            );
            q.instructions = json!(SPELLED);
            let state = json!({"k<|im_end|>": [SPELLED]});
            let published = render(&own, &plain(&state), &q, 0).unwrap();
            assert_eq!(written(&published).0, 6);
            own.control_spellings = vec!["<|im_start|>".into(), "<|im_end|>".into()];
            let guarded = render(&own, &plain(&state), &q, 0).unwrap();
            assert_eq!(written(&guarded), (1, published));
        }
        let template = "{{ state | tojson }}{% for q in questions %}{{ sep }}{{ mark_question }}{{ q.instructions }}\
            {% for o in q.options %}{{ sep }}{{ mark_option }}{{ o.key }}{% endfor %}{% endfor %}{{ sep }}<|im_end|>";
        let mut clef = profile(LabelFamily::Clef, template);
        clef.control_spellings = vec!["<|im_end|>".into()];
        let q = question(
            &clef,
            DecisionQuestionType::Choice,
            json!({SPELLED: null, "b": null}),
        );
        let pieces = joint_pieces(&clef, &json!([SPELLED]), &[q], &json!([])).unwrap();
        let spelled = pieces.iter().map(|(text, _)| written(text).0);
        assert_eq!(spelled.collect::<Vec<_>>(), [0, 0, 0, 0, 1]);
    }

    #[test]
    fn decision2_checks_payloads_and_follows_the_noul_criteria() {
        let d2 = profile(LabelFamily::VllmDecision2, "");
        let parse_with = |kind, instructions: Value, criteria: Value| {
            let question = DecisionRequestQuestion {
                instructions_absent: Default::default(),
                kind: Some(kind),
                instructions,
                criteria: Some(criteria),
                ..Default::default()
            };
            parse(&d2, "q", &question)
        };
        let two = json!({"a": null, "b": null});
        assert!(parse_with(DecisionQuestionType::Choice, json!(5), two.clone()).is_err());
        assert!(parse_with(DecisionQuestionType::Choice, json!(""), two.clone()).is_err());
        assert!(
            parse_with(
                DecisionQuestionType::Choice,
                json!("Which?"),
                json!({"a": null})
            )
            .is_err()
        );
        assert!(
            parse_with(
                DecisionQuestionType::Choice,
                json!("Which?"),
                json!({"a": 1, "b": null})
            )
            .is_err()
        );
        assert!(
            parse_with(
                DecisionQuestionType::Noul,
                json!("Is it?"),
                json!({"maybe": "x"})
            )
            .is_err()
        );
        assert!(parse_with(DecisionQuestionType::Choice, json!({"ask": "x"}), two).is_ok());
        // true first only when the criteria name it first
        let first =
            |criteria| match parse_with(DecisionQuestionType::Noul, json!("Is it?"), criteria) {
                Ok(q) => q.options[0].0.clone(),
                Err(_) => panic!("the noul parses"),
            };
        assert_eq!(first(json!({"true": "yes", "false": "no"})), "true");
        assert_eq!(first(json!({"false": "no", "true": "yes"})), "false");
    }

    #[test]
    fn d1omni_budgets_follow_llama_cpp() {
        // 3 options: max(96, 104) = 104 shared, (104 - 9) / 3 = 31 an option
        assert_eq!(d1omni_budgets(3, D1OMNI_MAX_TOKENS), (31, 104));
        // 1 option: the 96 floor, (96 - 3) / 1
        assert_eq!(d1omni_budgets(1, D1OMNI_MAX_TOKENS), (93, 96));
        // 40 options: 992 shared, (992 - 120) / 40 = 21
        assert_eq!(d1omni_budgets(40, D1OMNI_MAX_TOKENS), (21, 992));
        // 400 options: capped at half the context, (8192 - 1200) / 400 = 17
        assert_eq!(d1omni_budgets(400, D1OMNI_MAX_TOKENS), (17, 8192));
        // beside images the text has 896 tokens, the options at most half of it: (448 - 120) / 40 = 8
        assert_eq!(d1omni_budgets(40, D1OMNI_MAX_IMAGE_TOKENS), (8, 448));
    }

    #[test]
    fn media_need_a_family_with_a_place_for_them_and_a_projector() {
        assert!(check_media(&profile(LabelFamily::Nimble, ""), 1, 0).is_err());
        let mut d3 = profile(LabelFamily::VllmD3, "");
        assert!(check_media(&d3, 1, 0).is_err());
        d3.image_placeholder = Some("<img>".into());
        assert!(check_media(&d3, 1, 0).is_ok());
        assert!(check_media(&d3, 0, 1).is_err());
        d3.audio_placeholder = Some("<sound>".into());
        assert!(check_media(&d3, 2, 1).is_ok());
        let order = [MediaKind::Image, MediaKind::Audio, MediaKind::Image];
        let placed = media_placeholders(&d3, &order);
        assert_eq!(placed, json!(["<img>", "<sound>", "<img>"]));
    }

    #[test]
    fn d1_omni_takes_the_media_its_projector_reads() {
        let mut omni = profile(LabelFamily::Lfm2D1Omni, "");
        assert!(check_media(&omni, 1, 0).is_err() && check_media(&omni, 0, 1).is_err());
        omni.audio_placeholder = Some("<media>".into());
        assert!(check_media(&omni, 0, 1).is_ok() && check_media(&omni, 1, 0).is_err());
        omni.image_placeholder = omni.audio_placeholder.take();
        assert!(check_media(&omni, 2, 0).is_ok() && check_media(&omni, 0, 1).is_err());
        omni.audio_placeholder = omni.image_placeholder.clone();
        assert!(check_media(&omni, 1, 1).is_err() && check_media(&omni, 0, 2).is_err());
    }

    // the text of `build_prompt` in MiniCPM-OCR's `infer_vllm.py`, which scores are only comparable with
    #[test]
    fn minicpm_ocr_jev_renders_its_training_prompt() {
        let jev = ocr_jev();
        let q = parse(
            &jev,
            "q",
            &fixed(Some(DecisionQuestionType::Noul), Value::Null),
        )
        .unwrap_or_else(|_| panic!("a bare noul parses"));
        assert_eq!(q.label_groups, [[0], [1]]);
        let prompt = Prompt {
            state: &json!(" a < b\n"),
            questions: &[],
            images: json!(["<1>", "<2>"]),
        };
        assert_eq!(
            render(&jev, &prompt, &q, 0).unwrap(),
            "<|im_start|>user\n<1>\nOCR文本：\n a < b\n\n<2>\n\
             第一张图是原图，第二张图是上述 OCR 文本渲染得到的图片。\n\
             请判断该 OCR 文本及其对应渲染图是否与原图内容一致。\n\
             这是一个二分类任务：一致标为 1，不一致标为 0。\
             <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn minicpm_ocr_jev_answers_one_fixed_question() {
        use DecisionQuestionType::{Choice, Noul, Score};
        let jev = ocr_jev();
        let ok = |kind, criteria| parse(&jev, "q", &fixed(Some(kind), criteria)).is_ok();
        assert!(ok(Noul, Value::Null) && ok(Choice, json!({"1": null, "0": null})));
        assert!(!ok(Noul, json!({"true": "same"})));
        assert!(!ok(Choice, Value::Null) && !ok(Choice, json!({"0": null})));
        assert!(!ok(Choice, json!({"0": "differs", "1": null})));
        assert!(!ok(Score, json!(["a", "b"])));
        assert!(parse(&jev, "q", &fixed(None, Value::Null)).is_err());
        let mut told = fixed(Some(Noul), Value::Null);
        told.instructions = json!("Same?");
        assert!(parse(&jev, "q", &told).is_err());

        assert!(check_request(&jev, &json!("text"), 1).is_ok());
        assert!(check_request(&jev, &json!("text"), 2).is_err());
        assert!(check_request(&jev, &json!({"text": "t"}), 1).is_err());
        assert!([0, 1, 3].iter().all(|&n| check_media(&jev, n, 0).is_err()));
        assert!(check_media(&jev, 2, 0).is_ok() && check_media(&jev, 2, 1).is_err());
    }

    // class 1 is "consistent", whichever way it is asked
    #[test]
    fn minicpm_ocr_jev_reads_its_second_class_as_true() {
        let jev = ocr_jev();
        let scores = [vec![0.5, 2.0]];
        let want = 1.0 / (1.0 + (-1.5f64).exp());
        for (kind, criteria) in [
            (DecisionQuestionType::Noul, Value::Null),
            (DecisionQuestionType::Choice, json!({"1": null, "0": null})),
        ] {
            let q = parse(&jev, "q", &fixed(Some(kind), criteria))
                .unwrap_or_else(|_| panic!("the question parses"));
            let p = match answer(&jev, &q, &scores, true) {
                DecisionAnswer::Noul { noul } => noul,
                DecisionAnswer::Choice {
                    choice,
                    probabilities,
                    ..
                } => {
                    assert_eq!(choice, "1");
                    probabilities["1"]
                }
                other => panic!("{other:?}"),
            };
            assert!((p - want).abs() < 1e-12);
        }
    }

    fn ocr_jev() -> LabelDecision {
        let mut jev = profile(
            LabelFamily::MiniCpmOcrJev,
            inference_nn::decision::MINICPM_OCR_JEV_TEMPLATE,
        );
        jev.image_placeholder = Some("<img>".into());
        jev
    }

    fn fixed(kind: Option<DecisionQuestionType>, criteria: Value) -> DecisionRequestQuestion {
        DecisionRequestQuestion {
            kind,
            instructions: Value::Null,
            instructions_absent: Default::default(),
            criteria: Some(criteria),
            ..Default::default()
        }
    }

    #[test]
    fn each_image_takes_the_model_placeholder() {
        let d3 = profile(
            LabelFamily::VllmD3,
            "{% for image in images %}{{ image }}{% endfor %}|{{ state }}",
        );
        let q = question(&d3, DecisionQuestionType::Noul, Value::Null);
        let prompt = Prompt {
            state: &json!("s"),
            questions: &[],
            images: json!(["<img>", "<img>"]),
        };
        assert_eq!(render(&d3, &prompt, &q, 0).unwrap(), "<img><img>|s");
    }

    // the text up to the images is one piece with them, tokenized together as llama.cpp's server does
    #[test]
    fn a_joint_prompt_keeps_its_images_with_the_text_before_them() {
        let template = "S{{ sep }}{% for image in images %}{{ image }}{% endfor %}\
            |{{ sep }}{{ state }}{% for q in questions %}{{ sep }}{{ mark_question }}{{ q.instructions }}\
            {% for o in q.options %}{{ sep }}{{ mark_option }}{{ o.key }}{% endfor %}{% endfor %}";
        let clef = profile(LabelFamily::Clef, template);
        let q = question(
            &clef,
            DecisionQuestionType::Choice,
            json!({"a": null, "b": null}),
        );
        let pieces = joint_pieces(&clef, &json!("s"), &[q], &json!(["<img>"]))
            .unwrap_or_else(|_| panic!("the prompt renders"));
        assert_eq!(pieces[0], ("S<img>|".to_string(), Piece::Text));
        assert_eq!(pieces[1], ("s".to_string(), Piece::Text));
        assert_eq!(pieces.len(), 5);
    }

    #[test]
    fn tojson_takes_python_layouts() {
        let nimble = profile(
            LabelFamily::Nimble,
            "{{ state | tojson(indent=2) }}|{{ state | tojson(separators=[',', ':'], ensure_ascii=true) }}",
        );
        let q = question(&nimble, DecisionQuestionType::Choice, json!({"x": null}));
        assert_eq!(
            render(
                &nimble,
                &plain(&json!({"a": [1, 2.0], "b": {}, "c": "é"})),
                &q,
                0
            )
            .unwrap(),
            "{\n  \"a\": [\n    1,\n    2.0\n  ],\n  \"b\": {},\n  \"c\": \"é\"\n}|{\"a\":[1,2.0],\"b\":{},\"c\":\"\\u00e9\"}"
        );
    }

    #[test]
    fn noul_lists_true_first_where_the_family_reads_it_so() {
        let criteria = json!({"true": "holds"});
        let jev = profile(LabelFamily::OpenJev, "");
        let q = question(&jev, DecisionQuestionType::Noul, criteria.clone());
        assert_eq!(q.options[0], ("true".to_string(), json!("holds")));
        let answer = answer(&jev, &q, &[vec![2.0, 0.0]], false);
        let DecisionAnswer::Noul { noul } = answer else {
            panic!()
        };
        assert!((noul - 1.0 / (1.0 + (-2.0f64).exp())).abs() < 1e-12);
        let nimble = profile(LabelFamily::Nimble, "");
        let q = question(&nimble, DecisionQuestionType::Noul, criteria);
        assert_eq!(q.options[1].0, "true");
    }

    #[test]
    fn lev_averages_the_reversed_variant_back_and_rates_noul() {
        let lev = profile(LabelFamily::Lev, "");
        let q = question(
            &lev,
            DecisionQuestionType::Choice,
            json!({"x": null, "y": null, "z": null}),
        );
        // the second variant shows z, y, x: its first label scores z
        let DecisionAnswer::Choice {
            probabilities,
            choice,
            ..
        } = answer(&lev, &q, &[vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0]], false)
        else {
            panic!()
        };
        assert!((probabilities["x"] - probabilities["z"]).abs() < 1e-12);
        assert!(probabilities["x"] > probabilities["y"]);
        assert_eq!(choice, "x");
        let q = question(&lev, DecisionQuestionType::Noul, Value::Null);
        let mut ratings = vec![f32::NEG_INFINITY; 9];
        ratings[6] = 0.0;
        let DecisionAnswer::Noul { noul } = answer(&lev, &q, &[ratings], false) else {
            panic!()
        };
        assert!((noul - 0.75).abs() < 1e-12);
    }

    #[test]
    fn a_d1_score_is_its_median_level() {
        let levels = json!(["low", "middle", "high"]);
        let logits = [0.3, 0.3, 0.4].map(f32::ln).to_vec();
        for (family, expected) in [(LabelFamily::Lfm2D1, 1.1), (LabelFamily::Lfm3D1, 1.0)] {
            let mut profile = profile(family, "");
            let digits = (0..3).map(|digit| (digit.to_string(), digit));
            profile.single_tokens.extend(digits);
            let q = question(&profile, DecisionQuestionType::Score, levels.clone());
            let DecisionAnswer::Score { score, .. } =
                answer(&profile, &q, std::slice::from_ref(&logits), false)
            else {
                panic!()
            };
            assert!((score - expected).abs() < 1e-6, "{family:?}: {score}");
        }
    }

    #[test]
    fn legend_and_confidence_follow_the_family() {
        let levels = json!(["low", {"b": 1, "a": 2}]);
        let d3 = profile(LabelFamily::VllmD3, "");
        let q = question(&d3, DecisionQuestionType::Score, levels.clone());
        let DecisionAnswer::Score {
            legend,
            confidence: even,
            ..
        } = answer(&d3, &q, &[vec![0.0, 0.0]], false)
        else {
            panic!()
        };
        assert_eq!(legend["1"], json!("{\"a\":2,\"b\":1}"));
        assert!(even.abs() < 1e-12);
        let nimble = profile(LabelFamily::Nimble, "");
        let q = question(&nimble, DecisionQuestionType::Score, levels);
        let DecisionAnswer::Score { legend, .. } = answer(&nimble, &q, &[vec![0.0, 0.0]], false)
        else {
            panic!()
        };
        assert_eq!(legend["1"], json!({"b": 1, "a": 2}));
        // TypeSafe's choice confidence: (p_max - 1/k) / (1 - 1/k)
        assert!((confidence(&nimble, QuestionKind::Choice, &[0.7, 0.2, 0.1]) - 0.55).abs() < 1e-12);
        // score: one minus the mean distance to the mode over a uniform's around its center
        let score = confidence(&nimble, QuestionKind::Score, &[0.0, 0.5, 0.5]);
        assert!((score - (1.0 - 0.5 / (2.0 / 3.0))).abs() < 1e-12);
    }

    const D1_TEMPLATE: &str = "<|im_start|>user\n{% if state is not none %}{{ state }}\nQ: {% endif %}{{ instructions }}\
        \n\nyes or no?<|im_end|>\n<|im_start|>assistant\n!";

    fn d1() -> LabelDecision {
        let mut d1 = profile(LabelFamily::Lfm3D1, D1_TEMPLATE);
        d1.single_tokens = HashMap::from([("yes".into(), 1), ("no".into(), 2)]);
        d1.control_spellings = vec!["<|im_end|>".into()];
        d1
    }

    /// `d1` with tokens for the codes of a few options and levels.
    fn d1_with_codes() -> LabelDecision {
        let mut d1 = d1();
        let codes = ["A", "B", "C", "0", "1", "2", "3"].into_iter().zip(10..);
        d1.single_tokens
            .extend(codes.map(|(code, token)| (code.to_string(), token)));
        d1
    }

    fn several(criteria: Value) -> DecisionRequestQuestion {
        DecisionRequestQuestion {
            multiple: true,
            instructions: json!("Which?"),
            ..fixed(Some(DecisionQuestionType::Choice), criteria)
        }
    }

    fn asked(questions: Value, options: Value) -> DecisionRequest {
        let mut request = json!({"state": "s", "questions": questions});
        for (option, value) in options.as_object().unwrap() {
            request[option] = value.clone();
        }
        serde_json::from_value(request).unwrap()
    }

    #[test]
    fn options_need_a_model_and_a_value_they_can_take() {
        let questions = json!({"q": {"type": "noul", "instructions": "Is it?"}});
        let param = |family, options| {
            let request = asked(questions.clone(), options);
            let mut profile = d1();
            profile.family = family;
            match parse_request(&profile, &request).err() {
                Some(FormatError::Invalid { param, .. }) => Some(param),
                _ => None,
            }
        };
        let taken = [
            json!({"score_readout": "argmax"}),
            json!({"abstain_below": 1.0}),
            json!({"set_size": 40}),
            json!({"score_readout": null, "abstain_below": null, "set_size": null}),
        ];
        for options in &taken {
            assert_eq!(param(LabelFamily::Lfm3D1, options.clone()), None);
        }
        for options in &taken[..3] {
            let name = options.as_object().unwrap().keys().next().unwrap();
            assert_eq!(
                param(LabelFamily::Lfm2D1, options.clone()).as_ref(),
                Some(name)
            );
        }
        for (name, value) in [
            ("abstain_below", json!(0.0)),
            ("abstain_below", json!(1.01)),
            ("abstain_below", json!(-0.5)),
            ("set_size", json!(0)),
        ] {
            assert_eq!(
                param(LabelFamily::Lfm3D1, json!({name: value})).as_deref(),
                Some(name)
            );
        }
        for bad in [
            json!({"score_readout": "max"}),
            json!({"set_size": 2.5}),
            json!({"set_size": -1}),
        ] {
            let mut request = json!({"state": "s", "questions": questions});
            request
                .as_object_mut()
                .unwrap()
                .extend(bad.as_object().unwrap().clone());
            assert!(
                serde_json::from_value::<DecisionRequest>(request).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn a_score_is_read_as_the_request_asks() {
        let d1 = d1_with_codes();
        let questions = json!({"q": {"type": "score", "instructions": "How?", "criteria": ["a", "b", "c", "d"]}});
        // probabilities of 0.4, 0.15, 0.25 and 0.2
        let scores = [0.4f32, 0.15, 0.25, 0.2].map(f32::ln).to_vec();
        for (options, want) in [
            (json!({}), 1.0),
            (json!({"score_readout": "median"}), 1.0),
            (json!({"score_readout": "mean"}), 1.25),
            (json!({"score_readout": "argmax"}), 0.0),
        ] {
            let parsed = parse_request(&d1, &asked(questions.clone(), options.clone()));
            let parsed = parsed.ok().unwrap();
            let DecisionAnswer::Score {
                score, confidence, ..
            } = answer(&d1, &parsed[0], std::slice::from_ref(&scores), false)
            else {
                panic!("a score");
            };
            assert!((score - want).abs() < 1e-6, "{options}: {score}");
            assert!((confidence - 0.4).abs() < 1e-6, "{confidence}");
        }
    }

    #[test]
    fn a_choice_abstains_below_a_share_of_the_other_options() {
        let d1 = d1_with_codes();
        let chosen = |criteria: Value, below: Value| {
            let questions =
                json!({"q": {"type": "choice", "instructions": "Which?", "criteria": criteria}});
            let parsed = parse_request(&d1, &asked(questions, json!({"abstain_below": below})));
            // the first two options share 0.9 of the probability as 2 to 1
            let scores = [0.6f32, 0.3, 0.1].map(f32::ln).to_vec();
            match answer(&d1, &parsed.ok().unwrap()[0], &[scores], false) {
                DecisionAnswer::Choice {
                    choice, confidence, ..
                } => (choice, (confidence * 1000.0).round() / 1000.0),
                _ => panic!("a choice"),
            }
        };
        let not_known = |text: &str| json!({"a": null, "b": "B", "c": text});
        let (first, last) = (("a".to_string(), 0.6), ("c".to_string(), 0.1));
        assert_eq!(chosen(not_known("I don't know"), json!(null)), first);
        assert_eq!(chosen(not_known("I don't know"), json!(0.66)), first);
        assert_eq!(chosen(not_known("I don't know"), json!(0.67)), last);
        for text in [
            " i DON\u{2019}T know!. ",
            "I do not know the answer.",
            "I don't know the answer",
        ] {
            assert_eq!(chosen(not_known(text), json!(1)), last, "{text}");
        }
        for text in ["Unknown", "I don't know why", "None"] {
            assert_eq!(chosen(not_known(text), json!(1)), first, "{text}");
        }
        // a key speaks for an option without a description only
        let last = ("I don't know".to_string(), 0.1);
        for (meaning, want) in [
            (json!(null), &last),
            (json!(""), &last),
            (json!("else"), &first),
        ] {
            let criteria = json!({"a": null, "b": null, "I don't know": meaning});
            assert_eq!(chosen(criteria, json!(1)), *want);
        }
    }

    #[test]
    fn questions_of_a_set_share_the_state() {
        const TEMPLATE: &str = "<s><|im_start|>user\n{% for image in images %}{{ image }}{% endfor %}\
            {% if state is not none %}{{ state }}\n\nQUESTION:\n{% endif %}{{ instructions }}\n\n{{ type }}?\
            <|im_end|>\n<|im_start|>assistant\n!";
        let mut d1 = d1_with_codes();
        d1.template = TEMPLATE.into();
        let questions = json!({
            "a": {"type": "noul", "instructions": "Is it?"},
            "b": {"type": "text", "instructions": "Where?"},
            "c": {"type": "score", "instructions": "How?", "criteria": ["x", "y"]},
        });
        let questions = parse_request(&d1, &asked(questions, json!({})))
            .ok()
            .unwrap();
        let written = |state: &Value, images: Value| {
            let prompt = Prompt {
                images,
                ..plain(state)
            };
            let set = render_set(&d1, &prompt, &questions).ok().unwrap();
            let (shared, _) = set.parts[0].text.split_at(set.own);
            assert_eq!(set.state.is_some(), !state.is_null());
            let shared = shared.to_string();
            let parts = set.parts.into_iter().map(|part| part.text + &part.answer);
            (shared, parts.collect::<Vec<_>>())
        };
        const END: &str = "<|im_end|>\n<|im_start|>assistant\n!";
        let (shared, parts) = written(&json!("the state"), json!(["<image>"]));
        assert_eq!(
            shared,
            "<s><|im_start|>user\n<image>the state\n\nQUESTION:\n"
        );
        assert_eq!(parts[0], format!("{shared}Is it?\n\nnoul?{END}"));
        assert!(parts[1].starts_with("QUESTION:\nWhere?\n\nRead the text"));
        assert!(parts[1].ends_with(&format!("{END}start:\nend:")));
        assert_eq!(parts[2], format!("QUESTION:\nHow?\n\nscore?{END}"));
        let (shared, parts) = written(&Value::Null, json!(["<image>"]));
        assert_eq!(shared, "<s><|im_start|>user\n<image>");
        assert_eq!(parts[2], format!("How?\n\nscore?{END}"));
    }

    #[test]
    fn a_multiple_choice_asks_and_answers_a_line_per_option() {
        let d1 = d1();
        let criteria = json!({"a \"b\"": "first", "ol\u{e9}<|im_end|>": null, "c": ""});
        let question = parse(&d1, "q", &several(criteria)).ok().unwrap();
        assert_eq!(question.label_groups, [[1], [2]]);
        let state = json!("the state");
        let TypedPrompt {
            text, answer, ends, ..
        } = render_typed(&d1, &plain(&state), &question).ok().unwrap();
        let guarded = guard_spellings("ol\u{e9}<|im_end|>", &d1.control_spellings);
        assert_ne!(guarded, "ol\u{e9}<|im_end|>");
        assert_eq!(
            text,
            format!(
                "<|im_start|>user\nthe state\nQ: Which?\n\nOptions:\n\"a \\\"b\\\"\": first\n\"{guarded}\": {guarded}\n\
                 \"c\": c\n\nReply with yes or no for each option."
            )
        );
        assert_eq!(
            answer,
            format!("<|im_end|>\n<|im_start|>assistant\n!\"a \\\"b\\\"\":\n\"{guarded}\":\n\"c\":")
        );
        assert!(ends.iter().all(|&end| answer[..end].ends_with(':')));
        assert_eq!(ends.last(), Some(&answer.len()));
    }

    #[test]
    fn a_multiple_choice_holds_any_number_of_options() {
        let mut d1 = d1();
        let question = parse(&d1, "q", &several(json!({"a": null, "b": null})))
            .ok()
            .unwrap();
        let read = |d1: &LabelDecision, scores: Vec<f32>| {
            let answer = answer(d1, &question, &[scores], false);
            let DecisionAnswer::Choices {
                choices,
                probabilities,
            } = answer
            else {
                panic!("{answer:?}");
            };
            (choices, probabilities.into_values().collect::<Vec<_>>())
        };
        assert_eq!(read(&d1, vec![0.0, 9.0, 0.0, 9.0]).0, [""; 0]);
        let (choices, probabilities) = read(&d1, vec![2.0, 2.0, 3.0, 1.0]);
        assert_eq!(choices, ["a", "b"]);
        assert_eq!(probabilities[0], 0.5);
        assert!((probabilities[1] - 1.0 / (1.0 + (-2.0f64).exp())).abs() < 1e-12);
        d1.calibration = HashMap::from([("multiple".into(), vec![(0.0, 0.0), (1.0, 0.8)])]);
        let (choices, probabilities) = read(&d1, vec![2.0, 2.0, 3.0, 1.0]);
        assert_eq!((choices, probabilities[0]), (vec!["b".to_string()], 0.4));
    }

    fn number(range: [f64; 2], step: Option<f64>) -> DecisionRequestQuestion {
        DecisionRequestQuestion {
            kind: Some(DecisionQuestionType::Number),
            instructions: json!("How many?"),
            range: Some(range),
            step,
            ..Default::default()
        }
    }

    #[test]
    fn a_number_reads_its_values_as_numbers_or_as_codes() {
        let mut d1 = d1();
        for (i, form) in ["0", " 0", "1", "2", "10", "A", "B", "AA", "AB"]
            .iter()
            .enumerate()
        {
            d1.single_tokens.insert(form.to_string(), 10 + i as u32);
        }
        let read = |range, step| parse(&d1, "q", &number(range, step)).ok();
        let whole = read([0.0, 2.0], Some(1.0)).unwrap();
        assert_eq!(whole.label_groups, [vec![10, 11], vec![12], vec![13]]);
        assert!(whole.label_texts.is_empty());
        // 0.5 is no whole number, and 11 no token here
        let halves = read([0.0, 1.0], Some(0.5)).unwrap();
        assert_eq!(halves.label_texts, ["0", "1", "2"]);
        assert!(read([1.0, 11.0], Some(10.0)).unwrap().label_texts == ["0", "1"]);
        let asked = render_typed(&d1, &plain(&json!("s")), &whole).ok().unwrap();
        assert_eq!(asked.ends, [asked.answer.len()]);
        assert_eq!(
            asked.text + &asked.answer,
            "<|im_start|>user\ns\nQ: How many?\n\nEstimate from 0 to 2, in steps of 1. Reply with the number only.\
             <|im_end|>\n<|im_start|>assistant\n!"
        );
    }

    #[test]
    fn a_number_is_the_median_under_its_calibration() {
        let mut d1 = d1();
        for i in 0..=4 {
            d1.single_tokens.insert(i.to_string(), 10 + i);
        }
        let question = parse(&d1, "q", &number([0.0, 4.0], Some(1.0)))
            .ok()
            .unwrap();
        let scores = [0.05f32, 0.2, 0.4, 0.2, 0.15].map(f32::ln).to_vec();
        let read = |d1: &LabelDecision| match answer(
            d1,
            &question,
            std::slice::from_ref(&scores),
            false,
        ) {
            DecisionAnswer::Estimate {
                number, interval, ..
            } => (number, interval),
            other => panic!("{other:?}"),
        };
        assert_eq!(read(&d1), (2.0, [1.0, 4.0]));
        // half of the answers are under the model's 0.2 quantile here, and none under its 0.02
        let knots = vec![(0.02, 0.0), (0.2, 0.5), (0.7, 1.0)];
        d1.calibration = HashMap::from([("estimate".into(), knots)]);
        assert_eq!(read(&d1), (1.0, [1.0, 2.0]));
    }

    #[test]
    fn a_number_and_its_fields_are_refused_elsewhere() {
        let refused = |profile: &LabelDecision, question| {
            let error = parse(profile, "q", &question).err();
            let Some(FormatError::Invalid { param, .. }) = error else {
                panic!("the question is refused");
            };
            param
        };
        let nimble = profile(LabelFamily::Nimble, "");
        let whole = || number([0.0, 1.0], Some(1.0));
        assert_eq!(refused(&nimble, whole()), "questions.q.type");
        let bare = DecisionRequestQuestion {
            range: None,
            ..whole()
        };
        assert_eq!(refused(&d1(), bare), "questions.q.range");
        let options = DecisionRequestQuestion {
            criteria: Some(json!({"a": null})),
            ..whole()
        };
        assert_eq!(refused(&d1(), options), "questions.q.criteria");
        let choice = DecisionRequestQuestion {
            multiple: false,
            unit: Some("min".into()),
            ..several(json!({"a": null, "b": null}))
        };
        assert_eq!(refused(&d1(), choice), "questions.q.unit");
    }

    fn boxed(kind: DecisionQuestionType, max: Option<usize>) -> DecisionRequestQuestion {
        DecisionRequestQuestion {
            kind: Some(kind),
            instructions: json!("Where?"),
            max,
            ..Default::default()
        }
    }

    #[test]
    fn a_box_asks_for_its_edges_as_numbers_or_as_codes() {
        use DecisionQuestionType::{Box, Boxes};
        let numbers = |d1: &mut LabelDecision| {
            let forms = (0..1000).map(|i| (i.to_string(), 100 + i));
            d1.single_tokens.extend(forms);
        };
        let codes = |d1: &mut LabelDecision| {
            let column = |i: u32| match i.checked_sub(26) {
                None => char::from(b'A' + i as u8).to_string(),
                Some(i) => {
                    ["A", "B", "C", "D"][i as usize / 26].to_string()
                        + &char::from(b'A' + (i % 26) as u8).to_string()
                }
            };
            d1.single_tokens
                .extend((0..128).map(|i| (column(i), 100 + i)));
        };
        let ask = |label: &dyn Fn(&mut LabelDecision), question| {
            let mut d1 = d1();
            label(&mut d1);
            let question = parse(&d1, "q", &question).ok().unwrap();
            let asked = render_typed(&d1, &plain(&json!("s")), &question)
                .ok()
                .unwrap();
            assert_eq!(asked.ends.len() % 5, 0);
            assert_eq!(question.slot_groups(5), [[1], [2]]);
            let edges = [question.slot_groups(1), question.slot_groups(4)];
            (asked, edges.map(|groups| (groups.len(), groups[0][0])))
        };
        let (asked, edges) = ask(&numbers, boxed(Box, None));
        assert_eq!(edges, [(1000, 100); 2]);
        assert_eq!(
            asked.text,
            "<|im_start|>user\ns\nQ: Where?\n\nPresence is yes or no. Each edge is a number from 0 to 999, in thousandths \
             of the picture: top and bottom from its top edge, left and right from its left edge. Reply with yes or no at \
             present, then one number at top, bottom, left and right."
        );
        let head = "<|im_end|>\n<|im_start|>assistant\n!";
        assert_eq!(
            asked.answer,
            format!("{head}present:\ntop:\nbottom:\nleft:\nright:")
        );
        assert!(!asked.more);
        let (asked, edges) = ask(&codes, boxed(Boxes, Some(2)));
        assert_eq!(edges, [(128, 100); 2]);
        assert_eq!(
            asked.text,
            "<|im_start|>user\ns\nQ: Where?\n\nEvery one of them, 16 at most, in reading order (left edge, then top). \
             Present k is yes when there are at least k. Each edge is a code on a 128-value scale: A is 0 (top or left), DX \
             is 1 (bottom or right). Values are equally spaced. Reply with yes or no at each present, then its top, bottom, \
             left and right."
        );
        assert_eq!(
            asked.answer,
            format!(
                "{head}present 1:\ntop 1:\nbottom 1:\nleft 1:\nright 1:\npresent 2:\ntop 2:\nbottom 2:\nleft 2:\nright 2:"
            )
        );
        assert!(asked.more);
        let (asked, _) = ask(&numbers, boxed(Boxes, None));
        assert_eq!((asked.ends.len(), asked.more), (80, false));
    }

    #[test]
    fn a_box_needs_a_d1_model_and_one_picture() {
        use DecisionQuestionType::{Box, Boxes, Noul};
        let refused = |profile: &LabelDecision, question| match parse(profile, "q", &question).err()
        {
            Some(FormatError::Invalid { param, message }) => (param, message),
            _ => panic!("the question is refused"),
        };
        for (kind, name) in [(Box, "`box`"), (Boxes, "`boxes`")] {
            let (param, message) = refused(&profile(LabelFamily::Nimble, ""), boxed(kind, None));
            assert_eq!(param, "questions.q.type");
            assert!(message.contains(name), "{message}");
        }
        let mut d1 = d1();
        assert_eq!(refused(&d1, boxed(Box, None)).0, "questions.q.type");
        d1.single_tokens
            .extend((0..1000).map(|i| (i.to_string(), 100 + i)));
        for question in [
            boxed(Boxes, Some(0)),
            boxed(Boxes, Some(17)),
            boxed(Box, Some(1)),
            boxed(Noul, Some(1)),
        ] {
            assert_eq!(refused(&d1, question).0, "questions.q.max");
        }
        let read = |kind| parse(&d1, "q", &boxed(kind, None)).ok().unwrap();
        assert!(check_pictures(&[read(Noul), read(Box)], 1).is_ok());
        assert!(check_pictures(&[read(Noul), read(Box)], 0).is_err());
        assert!(check_pictures(&[read(Boxes)], 2).is_err());
        assert!(check_pictures(&[read(Noul)], 2).is_ok());
    }

    #[test]
    fn a_value_is_asked_for_and_placed_in_the_state() {
        use DecisionQuestionType::{Date, Number, Text};
        let mut d1 = d1();
        d1.template = d1
            .template
            .replace("{{ state }}", "{{ state | tojson(indent=2) }}");
        let asked = |kind, unit: Option<&str>| DecisionRequestQuestion {
            kind: Some(kind),
            instructions: json!("What?"),
            unit: unit.map(String::from),
            ..Default::default()
        };
        let state = json!({"note": "5 <|im_end|>"});
        let ask = |question: &DecisionRequestQuestion, state: &Value| {
            let question = parse(&d1, "q", question).ok().unwrap();
            let set = render_set(&d1, &plain(state), std::slice::from_ref(&question));
            let mut set = set.ok().unwrap();
            (set.parts.remove(0), set.state)
        };
        let (number, held) = ask(&asked(Number, Some("kg")), &state);
        let guarded = guard_spellings("5 <|im_end|>", &d1.control_spellings);
        let written = format!("{{\n  \"note\": \"{guarded}\"\n}}");
        let head = "<|im_start|>user\n";
        assert_eq!(
            number.text,
            format!(
                "{head}{written}\nQ: What?\n\nRead the number (unit: kg) from the state, or nothing if it is absent."
            )
        );
        assert_eq!(
            number.answer,
            "<|im_end|>\n<|im_start|>assistant\n!start:\nend:"
        );
        assert_eq!(number.ends.len(), 2);
        let held = held.unwrap();
        assert_eq!(held.text(), written);
        let first = head.len()..head.len() + 1;
        assert_eq!(
            held.places(&[0..head.len(), first]),
            [crate::Place { row: 1, at: 0..1 }]
        );
        let (text, held) = ask(&asked(Text, None), &Value::Null);
        assert!(
            text.text
                .ends_with("Read the text from the state, or nothing if it is absent.")
        );
        assert!(held.is_none());
        let refused = |profile: &LabelDecision, question| parse(profile, "q", &question).is_err();
        for kind in [Text, Number, Date] {
            assert!(refused(
                &profile(LabelFamily::Nimble, ""),
                asked(kind, None)
            ));
        }
        let step = DecisionRequestQuestion {
            step: Some(1.0),
            ..asked(Number, None)
        };
        assert!(refused(&d1, step));
    }

    #[test]
    fn only_a_d1_choice_takes_multiple() {
        let question = several(json!({"a": null, "b": null}));
        assert!(parse(&d1(), "q", &question).is_ok());
        assert!(parse(&profile(LabelFamily::Nimble, ""), "q", &question).is_err());
        let score = DecisionRequestQuestion {
            kind: Some(DecisionQuestionType::Score),
            ..question
        };
        assert!(parse(&d1(), "q", &score).is_err());
    }

    #[test]
    fn a_line_ends_at_its_colon_or_the_token_that_holds_it() {
        assert_eq!(line_end(&[1, 2, 3, 4], &[1, 2]).ok(), Some(2));
        assert_eq!(line_end(&[1, 9, 3, 4], &[1, 2]).ok(), Some(2));
        assert_eq!(line_end(&[1, 2], &[1, 2]).ok(), Some(0));
        assert!(line_end(&[7, 9, 3], &[1, 2]).is_err());
        assert!(line_end(&[1], &[1, 2]).is_err());
    }
}
