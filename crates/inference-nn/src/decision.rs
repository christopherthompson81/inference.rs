//! Decision models: a typed question about a state, answered by scoring one `[MASK]` marker per option in a
//! `[CLS] question [SEP] [MASK] option ... [SEP] state [SEP]` sequence (laya, Julia-1), or by a chat model's
//! next-token logits of one label per option (`LabelDecision`), or by a pointer head over a chat model's hidden states
//! (kev).
// positions within a prompt the model's budget keeps far below u32::MAX
#![allow(clippy::cast_possible_truncation)]

use std::collections::HashMap;

use serde::Serialize;

// both reference implementations cut an option's text to this many tokens
const MAX_OPTION_TOKENS: usize = 48;
// the fewest question tokens the head budget keeps, and the option budget it leaves them
const MIN_QUESTION_TOKENS: usize = 8;
const MIN_HEAD_ROOM: usize = 16;
const MIN_OPTION_TOKENS: usize = 4;
const NOUL_FALSE: &str = "false";
const NOUL_TRUE: &str = "true";
// laya's noul options when the question names no criteria
const LAYA_NOUL_FALSE: &str = "no, the statement does not hold";
const LAYA_NOUL_TRUE: &str = "yes, the statement holds";
// llama.cpp reads at most this many label codes, the largest option count its requests allow
const MAX_LABELS: usize = 255;
/// kev reads an option's hidden state at the token that closes it
pub const KEV_OPTION_END: &str = "<|box_end|>";
// how far from a whole number a number's value may be and still be read as one
const D1_WHOLE: f64 = 1e-6;
const D1_WHOLE_RELATIVE: f64 = 1e-9;
// d1 reads a noul's answer as any of these spellings
const D1_YES: [&str; 3] = ["yes", "Yes", "YES"];
const D1_NO: [&str; 3] = ["no", "No", "NO"];
// what Nemotron 3.5 Decision's noul options mean when the question names no criteria (`_questions` in NVIDIA's code)
const NEMOTRON_NOUL_FALSE: &str = "No, the condition does not hold.";
const NEMOTRON_NOUL_TRUE: &str = "Yes, the condition holds.";
/// The `<arch>.decision.type` of Nemotron 3.5 Decision, whose safetensors name a class instead.
pub const NEMOTRON_DECISION: &str = "nvidia-nemotron-decision";
/// The questions one request of it may ask.
pub const NEMOTRON_MAX_QUESTIONS: usize = 512;
// the values an lfm3-d1 number is read as, each one token of its tokenizer
const D1_NUMBERS: usize = 1000;
/// lev answers a noul by rating it on this many levels
pub const LEV_NOUL_RATINGS: usize = 9;
/// Where a decoder's decision head sits in the native weights, beside `lm_head`, whose place it takes.
pub const DECISION_HEAD: &str = "decision_head";
/// Transformers' name of a sequence classifier's head, which takes the same place.
pub const CLASS_HEAD: &str = "score";
/// The `<arch>.decision.type` of MiniCPM-OCR-Jev, whose safetensors name no decision type.
pub const MINICPM_OCR_JEV: &str = "openbmb-minicpm-ocr-jev";
/// Its classes: the OCR text is inconsistent with the image, or consistent.
pub const MINICPM_OCR_JEV_CLASSES: usize = 2;
/// Its training prompt (`build_prompt` in OpenBMB's `infer_vllm.py`), as llama.cpp's converter writes the template.
pub const MINICPM_OCR_JEV_TEMPLATE: &str = concat!(
    "<|im_start|>user\n{{ images[0] }}\nOCR文本：\n{{ state }}\n{{ images[1] }}\n",
    "第一张图是原图，第二张图是上述 OCR 文本渲染得到的图片。\n",
    "请判断该 OCR 文本及其对应渲染图是否与原图内容一致。\n",
    "这是一个二分类任务：一致标为 1，不一致标为 0。",
    "{{ '<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
);

/// LiquidAI's d1 prompt over LFM3, as llama.cpp's converter writes the template (MIT; `third_party/README.md`).
pub const D1_LFM3_TEMPLATE: &str = concat!(
    "<|startoftext|><|im_start|>user\n",
    "{% for image in images %}{{ image }}{% endfor %}",
    "{% if state is not none %}",
    "{% if state is string %}{{ state }}{% else %}{{ state | tojson(indent=2) }}{% endif %}",
    "{{ '\\n\\n\\nQUESTION:\\n' }}{% endif %}",
    "{{ instructions if instructions is string else instructions | tojson }}",
    "{% if type == 'choice' %}{{ '\\n\\nOptions:\\n' }}",
    "{% for o in options %}{{ o.label }} ",
    "{% if o.description %}{{ o.description if o.description is string else o.description | tojson }}",
    "{% else %}{{ o.key | replace('_', ' ') }}{% endif %}",
    "{% if not loop.last %}{{ '\\n' }}{% endif %}{% endfor %}",
    "{{ '\\n\\nReply with the option code only.' }}",
    "{% elif type == 'noul' %}{% set ns = namespace(criteria=false) %}",
    "{% for o in options %}{% if o.description is not none %}{% set ns.criteria = true %}{% endif %}{% endfor %}",
    "{% if ns.criteria %}{% for o in options %}{{ '\\nYes: ' if o.key == 'true' else '\\nNo: ' }}",
    "{% if o.description is none %}None{% else %}",
    "{{ o.description if o.description is string else o.description | tojson }}{% endif %}{% endfor %}{% endif %}",
    "{{ '\\n\\nReply with yes or no only.' }}",
    "{% else %}{{ '\\n\\n' }}{% for o in options %}{{ o.key }} ",
    "{{ o.description if o.description is string else o.description | tojson }}{{ '\\n' }}{% endfor %}",
    "{{ '\\nReply with a single digit 0-' }}{{ options | length - 1 }}{{ ' only.' }}{% endif %}",
    "{{ '<|im_end|>\\n<|im_start|>assistant\\n' }}<think></think>"
);

// Clef's prompt (`joint_schema_model.py`), as llama.cpp's converter writes the template (MIT; `third_party/README.md`)
macro_rules! clef_template {
    ($media:literal) => {
        concat!(
            "{{ \"<|im_start|>system\\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.<|im_end|>\\n<|im_start|>user\\nSTATE:\\n\" }}",
            "{% if images %}{{ sep }}",
            $media,
            "{% endif %}",
            "{{ sep }}{{ state if state is string else state | tojson(separators=[',', ':']) }}",
            "{{ sep }}{{ \"\\n\\nSCHEMA FIELDS:\\n\" }}",
            "{% for q in questions %}",
            "{{ sep }}{{ \"\\nFIELD \" }}{{ loop.index }}{{ \"\\nID: \" }}{{ q.id }}",
            "{{ \"\\nTYPE: \" }}{{ q.type }}{{ \"\\nINSTRUCTION: \" }}",
            "{{ sep }}{{ mark_question }}{{ q.instructions if q.instructions is string else q.instructions | tojson(separators=[',', ':']) }}",
            "{{ sep }}{{ \"\\nALLOWED OPTIONS:\\n\" }}",
            "{% for o in q.options %}",
            "{{ sep }}{{ \"OPTION \" }}{{ loop.index }}{{ \": \" }}",
            "{{ sep }}{{ mark_option }}{% set d = o.description %}",
            "{% if q.type == 'noul' and d is none %}",
            "{% set d = 'The proposition is true or the answer is yes.' if o.key == 'true' ",
            "else 'The proposition is false or the answer is no.' %}{% endif %}",
            "{{ ({'option_id': o.key} if d is none else {'description': d, 'option_id': o.key}) ",
            "| tojson(separators=[',', ':']) }}",
            "{{ sep }}{{ \"\\n\" }}",
            "{% endfor %}",
            "{{ sep }}{{ \"END FIELD\\n\" }}",
            "{% endfor %}",
            "{{ sep }}{{ \"\\n<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\nJOINT SCHEMA DECISIONS:\" }}",
        )
    };
}

/// Clef's and Clef 2's prompt: one line break after all the images.
pub const CLEF_TEMPLATE: &str =
    clef_template!("{% for image in images %}{{ image }}{% endfor %}{{ \"\\n\" }}");

/// Clef Omni's: a line break after each image or clip.
pub const CLEF_OMNI_TEMPLATE: &str =
    clef_template!("{% for image in images %}{{ image }}{{ \"\\n\" }}{% endfor %}");

/// The `<arch>.decision.type` of Clef and Clef 2.
pub const CLEF: &str = "clef";
/// The `<arch>.decision.type` of Clef Omni.
pub const CLEF_OMNI: &str = "cloudflare-clef-omni";

/// The spans a joint decision head reads, as prompt token positions: each question's type and span, each option's
/// question and span, in prompt order; with the prompt's tokens, whose output embeddings the option spans also read.
#[derive(Clone, Debug, Default)]
pub struct JointLayout {
    pub tokens: Vec<u32>,
    pub questions: Vec<(QuestionKind, std::ops::Range<usize>)>,
    pub options: Vec<(usize, std::ops::Range<usize>)>,
}

/// How a checkpoint renders its options; the model and its budgets are otherwise the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum DecisionFamily {
    /// `key: description`, `level i: description`, `false: ...` / `true: ...`
    Laya,
    /// the description alone (the key without one)
    Julia,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum QuestionKind {
    Choice,
    Score,
    Noul,
}

impl QuestionKind {
    /// The row of the model's type embedding.
    pub fn index(self) -> u32 {
        match self {
            Self::Choice => 0,
            Self::Score => 1,
            Self::Noul => 2,
        }
    }

    pub fn from_index(index: u32) -> Option<Self> {
        [Self::Choice, Self::Score, Self::Noul]
            .into_iter()
            .find(|kind| kind.index() == index)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }
}

#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
pub struct DecisionOption {
    pub key: String,
    pub description: Option<String>,
}

/// A question as the model reads it: noul's options are `[false, true]`, so the second probability is the answer.
#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
pub struct DecisionQuestion {
    pub kind: QuestionKind,
    pub instructions: String,
    pub options: Vec<DecisionOption>,
}

/// The tokenizer's specials the sequence is built from, with the marker's text, which request text must not carry.
#[derive(Clone, Debug)]
pub struct DecisionTokens {
    pub cls: u32,
    pub sep: u32,
    pub mask: u32,
    pub mask_text: String,
}

/// One question's model input: its tokens, where each option's marker sits, and its type embedding row; with the
/// media a d1-omni prompt reads before its text.
#[derive(Clone, Debug, PartialEq, Serialize, inference_json::FromJson)]
pub struct DecisionPrompt {
    pub ids: Vec<u32>,
    pub markers: Vec<u32>,
    pub kind: QuestionKind,
    #[serde(skip)]
    pub media: Option<std::sync::Arc<DecisionMedia>>,
}

/// A request's images, or its one audio clip, for a decision model that reads them ahead of its prompt; with their
/// embeddings (on the host) once a question has projected them, which the request's other questions reuse.
#[derive(Clone, Debug, Default)]
pub struct DecisionMedia {
    pub images: Vec<image::DynamicImage>,
    pub audios: Vec<inference_audio::AudioInput>,
    pub embeds: std::sync::OnceLock<inference_tensor::Tensor>,
}

impl DecisionMedia {
    pub fn new(images: Vec<image::DynamicImage>, audios: Vec<inference_audio::AudioInput>) -> Self {
        Self {
            images,
            audios,
            embeds: std::sync::OnceLock::new(),
        }
    }

    /// The prompt rows the media took, once projected.
    pub fn rows(&self) -> usize {
        self.embeds
            .get()
            .and_then(|embeds| embeds.dims().first().copied())
            .unwrap_or_default()
    }
}

impl PartialEq for DecisionMedia {
    fn eq(&self, other: &Self) -> bool {
        self.images == other.images && self.audios == other.audios
    }
}

/// A decision checkpoint's budgets and calibration, from the `decision` section of its merged config.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct DecisionSpec {
    pub family: DecisionFamily,
    /// the tokenizer's texts of the specials the sequence is built from
    pub cls_token: String,
    pub sep_token: String,
    pub mask_token: String,
    pub head_layers: usize,
    pub max_len: usize,
    pub head_max_len: usize,
    /// per question type (choice, score, noul); empty for an uncalibrated model
    #[serde(default)]
    pub temperature: Vec<f32>,
    /// `<type>:<2|3-5|6-10|11+>`, which take precedence over the per-type ones
    #[serde(default)]
    pub temperature_by_options: HashMap<String, f32>,
}

#[derive(inference_json::FromJson)]
struct WithDecision {
    #[serde(default)]
    decision: Option<DecisionSpec>,
}

/// Each row's question type and option markers for a decision forward.
#[derive(Clone, Debug)]
pub struct DecisionRows {
    pub kinds: Vec<u32>,
    pub markers: Vec<Vec<u32>>,
    /// each row's media, read before its tokens; the markers count from the first token
    pub media: Vec<Option<std::sync::Arc<DecisionMedia>>>,
}

impl DecisionSpec {
    pub fn from_config(config: &str) -> serde_json::Result<Option<Self>> {
        Ok(serde_json::from_str::<WithDecision>(config)?.decision)
    }

    /// The text after each option's marker, in the order the answer's probabilities take.
    pub fn option_texts(&self, question: &DecisionQuestion) -> Vec<String> {
        match (self.family, question.kind) {
            (DecisionFamily::Laya, QuestionKind::Choice) => question
                .options
                .iter()
                .map(|option| match described(option) {
                    Some(description) => format!("{}: {description}", option.key),
                    None => option.key.clone(),
                })
                .collect(),
            (DecisionFamily::Laya, QuestionKind::Score) => question
                .options
                .iter()
                .enumerate()
                .map(|(level, option)| {
                    format!(
                        "level {level}: {}",
                        option.description.as_deref().unwrap_or_default()
                    )
                })
                .collect(),
            (DecisionFamily::Laya, QuestionKind::Noul) => {
                let side = |key, default| match noul_description(question, key) {
                    Some(description) => format!("{key}: {description}"),
                    None => format!("{key}: {default}"),
                };
                vec![
                    side(NOUL_FALSE, LAYA_NOUL_FALSE),
                    side(NOUL_TRUE, LAYA_NOUL_TRUE),
                ]
            }
            (DecisionFamily::Julia, QuestionKind::Noul) => [NOUL_FALSE, NOUL_TRUE]
                .map(|key| noul_description(question, key).unwrap_or(key).to_string())
                .to_vec(),
            (DecisionFamily::Julia, _) => question
                .options
                .iter()
                .map(|option| described(option).unwrap_or(&option.key).to_string())
                .collect(),
        }
    }

    /// laya's calibration: by question type and option count, then by type alone; 1 without either.
    pub fn temperature(&self, kind: QuestionKind, n_options: usize) -> f32 {
        let bucket = match n_options {
            0..=2 => "2",
            3..=5 => "3-5",
            6..=10 => "6-10",
            _ => "11+",
        };
        self.temperature_by_options
            .get(&format!("{}:{bucket}", kind.name()))
            .or_else(|| self.temperature.get(kind.index() as usize))
            .copied()
            .unwrap_or(1.0)
    }

    /// The question's sequence within the head and total budgets, as laya's `build_sequence` and Julia-1's
    /// `sequence` build it; `None` when an option's marker falls past the total budget.
    pub fn prompt<E>(
        &self,
        question: &DecisionQuestion,
        state: &str,
        tokens: &DecisionTokens,
        mut encode: impl FnMut(&str) -> Result<Vec<u32>, E>,
    ) -> Result<Option<DecisionPrompt>, E> {
        // an empty pattern would match between every character
        let clean = |text: &str| match tokens.mask_text.is_empty() {
            true => text.to_string(),
            false => text.replace(&tokens.mask_text, " "),
        };
        let head = encode(&format!(
            "{} question: {}",
            question.kind.name(),
            clean(&question.instructions)
        ))?;
        let mut options = self
            .option_texts(question)
            .iter()
            .map(|text| {
                let mut ids = vec![tokens.mask];
                ids.extend(
                    encode(&format!(" {}", clean(text)))?
                        .into_iter()
                        .take(MAX_OPTION_TOKENS),
                );
                Ok(ids)
            })
            .collect::<Result<Vec<_>, E>>()?;
        let used = |options: &[Vec<u32>]| options.iter().map(Vec::len).sum::<usize>();
        // too many or too long options: every option text shrinks alike
        if used(&options) + MIN_HEAD_ROOM > self.head_max_len {
            let per = MIN_OPTION_TOKENS
                .max(self.head_max_len.saturating_sub(MIN_HEAD_ROOM) / options.len().max(1));
            for option in &mut options {
                option.truncate(per);
            }
        }
        let question_tokens =
            MIN_QUESTION_TOKENS.max(self.head_max_len.saturating_sub(used(&options)));
        let mut ids = vec![tokens.cls];
        ids.extend(head.into_iter().take(question_tokens));
        ids.push(tokens.sep);
        let mut markers = Vec::with_capacity(options.len());
        for option in options {
            markers.push(ids.len() as u32);
            ids.extend(option);
        }
        ids.push(tokens.sep);
        let room = self.max_len.saturating_sub(ids.len() + 1);
        ids.extend(encode(&clean(state))?.into_iter().take(room));
        ids.push(tokens.sep);
        ids.truncate(self.max_len);
        if markers
            .last()
            .is_some_and(|&marker| marker as usize >= self.max_len)
        {
            return Ok(None);
        }
        Ok(Some(DecisionPrompt {
            media: None,
            ids,
            markers,
            kind: question.kind,
        }))
    }
}

/// How a chat model reads a decision from its next-token logits, one label token per option (llama.cpp's
/// label-coded decision types).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelFamily {
    OpenJev,
    Lev,
    Nimble,
    PplxDecider,
    VllmD3,
    /// a pointer head: the last token's query against each option's end-token key
    Kev,
    /// labels from the GGUF (`<arch>.decision.labels`), read after an answer prefill
    H2oLightning,
    /// labels chosen per question (codes by question type), each scored by its best spelling
    Lfm2D1,
    /// as `Lfm2D1`, with an empty thought before the answer and full attention that reads the prompt both ways
    Lfm3D1,
    /// one prompt for every question, scored together by a joint head over the question and option spans
    Clef,
    /// one prompt per question, scored by an option head at the end of each option span and of the question span
    VllmDecision2,
    /// laya's head over an LFM2 encoder, its prompt cut into pieces to token budgets, one `[MASK]` per option
    Lfm2D1Omni,
    /// Granite with embedded per-token adapters, its decision adapter switched on by a control token in the prompt
    GraniteSwitch,
    /// one fixed task, whether an OCR text and its render match a page image: class scores read at the last token
    MiniCpmOcrJev,
    /// a bidirectional model that reads its label at a mask token ending the prompt, the state closed by a token of its own
    NemotronDecision,
}

impl LabelFamily {
    /// The `<arch>.decision.type` a GGUF names the family by.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "openjev" => Self::OpenJev,
            "lev" => Self::Lev,
            "nimble" => Self::Nimble,
            "pplx-decider" => Self::PplxDecider,
            "vllm-d3" => Self::VllmD3,
            "kev" => Self::Kev,
            "h2o-lightning" => Self::H2oLightning,
            "lfm2-d1" => Self::Lfm2D1,
            "lfm3-d1" | "lfm3-d1-omni" => Self::Lfm3D1,
            CLEF | CLEF_OMNI => Self::Clef,
            "vllm-decision2" => Self::VllmDecision2,
            "lfm2-d1-omni" => Self::Lfm2D1Omni,
            "granite-switch" => Self::GraniteSwitch,
            MINICPM_OCR_JEV => Self::MiniCpmOcrJev,
            NEMOTRON_DECISION => Self::NemotronDecision,
            _ => return None,
        })
    }

    /// The family's label texts in option order; openjev's letters must all be single tokens, the others keep the
    /// codes that are.
    fn label_codes(self) -> (Vec<String>, bool) {
        match self {
            Self::OpenJev => (
                ('A'..='Z')
                    .chain('a'..='z')
                    .map(|c| c.to_string())
                    .collect(),
                true,
            ),
            Self::Kev
            | Self::H2oLightning
            | Self::Lfm2D1
            | Self::Lfm3D1
            | Self::Clef
            | Self::VllmDecision2
            | Self::Lfm2D1Omni
            | Self::MiniCpmOcrJev
            | Self::NemotronDecision => (Vec::new(), false),
            _ => {
                let letters = || 'A'..='Z';
                let codes = letters()
                    .map(|a| a.to_string())
                    .chain(letters().flat_map(move |a| letters().map(move |b| format!("{a}{b}"))));
                (codes.collect(), false)
            }
        }
    }

    /// noul's options as the template lists them: `[true, false]` for openjev, `[false, true]` otherwise.
    pub fn noul_true_first(self) -> bool {
        matches!(
            self,
            Self::OpenJev
                | Self::H2oLightning
                | Self::Lfm2D1
                | Self::Lfm3D1
                | Self::Clef
                | Self::GraniteSwitch
        )
    }

    /// All the questions share one prompt, which a joint head scores at once (clef).
    pub fn joint(self) -> bool {
        matches!(self, Self::Clef | Self::VllmDecision2)
    }

    /// A joint head that reads one question a prompt, so each question has its own prompt (vllm-decision2).
    pub fn joint_per_question(self) -> bool {
        self == Self::VllmDecision2
    }

    /// The request is checked as the reference checks it: a state, instructions and descriptions that are text, an
    /// object or an array, non-empty instructions and option keys, at least two choice options.
    pub fn strict_payloads(self) -> bool {
        self == Self::VllmDecision2
    }

    /// A noul's options follow its criteria: true first when the criteria name `true` then `false`.
    pub fn noul_criteria_order(self) -> bool {
        self == Self::VllmDecision2
    }

    /// A choice's options are read sorted by key.
    pub fn sorts_choices(self) -> bool {
        matches!(self, Self::Clef | Self::MiniCpmOcrJev)
    }

    /// The model's output is a decision head, so it answers decisions only.
    pub fn decision_only(self) -> bool {
        matches!(
            self,
            Self::Kev | Self::Clef | Self::VllmDecision2 | Self::MiniCpmOcrJev
        )
    }

    /// The model's output rows are class scores, read at the last token: one option a class.
    pub fn scores_classes(self) -> bool {
        self == Self::MiniCpmOcrJev
    }

    /// The images the prompt places, when it takes neither fewer nor more.
    pub fn images_required(self) -> Option<usize> {
        (self == Self::MiniCpmOcrJev).then_some(2)
    }

    /// The label is read where the prompt ends in a mask token, which the model was trained to fill and not to write
    /// past, so it answers decisions only; and its prompt is put together from two token runs around a separator.
    pub fn fills_mask(self) -> bool {
        self == Self::NemotronDecision
    }

    /// The request is checked as NVIDIA's code checks it: instructions and a state may be null, at least two options,
    /// a score of as many levels as there are labels, nothing but text.
    pub fn closed_requests(self) -> bool {
        self == Self::NemotronDecision
    }

    /// What a noul's option means when its criteria do not say.
    pub fn noul_meaning(self, key: &str) -> Option<&'static str> {
        (self == Self::NemotronDecision).then_some(match key == NOUL_TRUE {
            true => NEMOTRON_NOUL_TRUE,
            false => NEMOTRON_NOUL_FALSE,
        })
    }

    /// The labels follow each question's type and keys, so they are chosen per question.
    pub fn labels_per_question(self) -> bool {
        matches!(self, Self::Lfm2D1 | Self::Lfm3D1)
    }

    /// The questions with an answer of their own shape: a `multiple` choice, a `number`, a `box`.
    pub fn takes_typed(self) -> bool {
        self == Self::Lfm3D1
    }

    /// A score question answers with its median level rather than the expected one.
    pub fn median_score(self) -> bool {
        self == Self::Lfm3D1
    }

    /// The confidence of a choice or a score is the probability of its answer, not TypeSafe's per-type formulas.
    pub fn plain_confidence(self) -> bool {
        self == Self::Lfm3D1
    }

    /// The prompt reads without a state, for example to ask about images only.
    pub fn accepts_null_state(self) -> bool {
        matches!(
            self,
            Self::VllmD3 | Self::Lfm2D1 | Self::Lfm3D1 | Self::Lfm2D1Omni | Self::NemotronDecision
        )
    }

    /// The prompt's pieces are cut to token budgets and each option's `[MASK]` marker scored by the model (d1-omni).
    pub fn scores_markers(self) -> bool {
        self == Self::Lfm2D1Omni
    }

    /// The prompt has a place for images (llama.cpp's `can_use_images`).
    pub fn takes_images(self) -> bool {
        matches!(
            self,
            Self::OpenJev
                | Self::Clef
                | Self::PplxDecider
                | Self::VllmD3
                | Self::Lfm2D1
                | Self::Lfm3D1
                | Self::Lfm2D1Omni
                | Self::H2oLightning
                | Self::MiniCpmOcrJev
        )
    }

    /// A noul's descriptions may also sit under `yes` and `no`.
    pub fn noul_aliases(self) -> bool {
        matches!(self, Self::H2oLightning | Self::Lfm2D1Omni)
    }

    /// A score's legend reports a non-text description as its key-sorted JSON.
    pub fn canonical_legend(self) -> bool {
        matches!(self, Self::VllmD3 | Self::VllmDecision2)
    }

    /// The template reads each option's label text (openjev's letters are implied by position).
    pub fn shows_labels(self) -> bool {
        self != Self::OpenJev
    }

    /// The template lists every question of the request, not only the asked one.
    pub fn lists_questions(self) -> bool {
        self == Self::Nimble
    }

    /// The template input's object keys are sorted, as the model was trained.
    pub fn sorts_keys(self) -> bool {
        self == Self::Lev
    }

    /// A choice runs once per option order (lev: as given and reversed), to cancel the preference for the first label.
    pub fn variants(self, kind: QuestionKind, n_options: usize) -> usize {
        match (self, kind) {
            (Self::Lev, QuestionKind::Choice) if n_options > 1 => 2,
            _ => 1,
        }
    }

    /// The labels read for a question: lev rates a noul on a scale at its first labels.
    pub fn outputs(self, kind: QuestionKind, n_options: usize) -> usize {
        match (self, kind) {
            (Self::Lev, QuestionKind::Noul) => LEV_NOUL_RATINGS,
            _ => n_options,
        }
    }

    /// The checkpoint reads its prompt with non-causal full attention (`noncausal_full_attention` in its decision
    /// config), whether or not its GGUF says so.
    pub fn non_causal(self) -> bool {
        matches!(
            self,
            Self::PplxDecider | Self::VllmD3 | Self::Lfm3D1 | Self::NemotronDecision
        )
    }

    /// The model's output rows are a decision head's `[q | k]`, read at the option end tokens and the last token, not
    /// label logits.
    pub fn reads_pointer(self) -> bool {
        self == Self::Kev
    }

    /// The labels are the GGUF's `<arch>.decision.labels`, each one distinct token.
    pub fn labels_from_metadata(self) -> bool {
        matches!(self, Self::H2oLightning | Self::NemotronDecision)
    }

    /// The template takes texts as h2o-lightning's shim writes them: the state as compact JSON cut to a token budget,
    /// the other values as `json.dumps` writes them, special token spellings quoted. Its questions may leave out the
    /// type (a choice) and the instructions, a score may have one level, and a noul's descriptions may sit under
    /// `yes` and `no`.
    pub fn prepares_texts(self) -> bool {
        self == Self::H2oLightning
    }

    /// The prompt has a default question, so the instructions may be left out.
    pub fn default_question(self) -> bool {
        matches!(
            self,
            Self::VllmD3 | Self::H2oLightning | Self::MiniCpmOcrJev
        )
    }

    /// The published code keeps control tokens spelled in a request's texts from being read as such.
    pub fn escapes_texts(self) -> bool {
        self.prepares_texts() || self.renders_text() || self.scores_markers()
    }

    /// The template takes the state, instructions and option texts flattened to text (kev's `render`).
    pub fn renders_text(self) -> bool {
        self == Self::Kev
    }

    /// The confidence is one minus the normalized entropy, not TypeSafe's per-type formulas.
    pub fn entropy_confidence(self) -> bool {
        matches!(self, Self::VllmD3 | Self::VllmDecision2)
    }
}

/// A label-coded decision model's prompt template and calibration, from its GGUF metadata.
#[derive(Clone, Debug)]
pub struct LabelDecision {
    pub family: LabelFamily,
    /// the `systemone` chat template, rendered with the question, its options and the state
    pub template: String,
    /// by `<type>.<bucket>` or `<type>`
    pub temperatures: HashMap<String, f32>,
    /// by level count, added to a score's logits
    pub score_bias: HashMap<usize, Vec<f32>>,
    /// by name, the (raw, calibrated) knots of a map over an answer's probability
    pub calibration: HashMap<String, Vec<(f64, f64)>>,
    /// the token (or class row) read for each option, in order, and the text the template shows for it
    pub labels: Vec<u32>,
    pub label_texts: Vec<String>,
    /// the token that ends each option, where a pointer head reads it
    pub option_end: Option<u32>,
    /// the texts of the tokenizer's added tokens, longest first, which h2o-lightning quotes in its input
    pub quoted_spellings: Vec<String>,
    /// the spellings of the control tokens, which the texts of a request are guarded against; empty for the families
    /// whose published code has an escape of its own
    pub control_spellings: Vec<String>,
    /// the mask token an answer is read at: one per option (d1-omni) or the prompt's last (Nemotron 3.5 Decision)
    pub marker: Option<u32>,
    /// the token between the state and the question (Nemotron 3.5 Decision)
    pub state_end: Option<u32>,
    /// the text one image takes in the rendered prompt, when the model loaded with its projector
    pub image_placeholder: Option<String>,
    /// as `image_placeholder`, for one audio clip
    pub audio_placeholder: Option<String>,
    /// the codes a per-question family may label with (`d1_codes`) that are one token, with and without a leading
    /// space
    pub single_tokens: HashMap<String, u32>,
}

impl LabelDecision {
    /// The labels from the family's codes; `encode` tokenizes a code without specials.
    pub fn new<E: std::fmt::Display>(
        family: LabelFamily,
        template: String,
        temperatures: HashMap<String, f32>,
        score_bias: HashMap<usize, Vec<f32>>,
        mut encode: impl FnMut(&str) -> Result<Vec<u32>, E>,
    ) -> Result<Self, String> {
        let (codes, all_single) = family.label_codes();
        let mut labels = Vec::new();
        let mut label_texts = Vec::new();
        for code in codes {
            match encode(&code).map_err(|e| e.to_string())?.as_slice() {
                [token] if labels.len() < MAX_LABELS => {
                    labels.push(*token);
                    label_texts.push(code);
                }
                _ if all_single => {
                    return Err(format!("decision label `{code}` is not a single token"));
                }
                _ => {}
            }
        }
        if !family.shows_labels() {
            label_texts.clear();
        }
        if family.scores_classes() {
            labels.extend(0..MINICPM_OCR_JEV_CLASSES as u32);
        }
        Ok(Self {
            family,
            template,
            temperatures,
            score_bias,
            calibration: HashMap::new(),
            labels,
            label_texts,
            option_end: None,
            quoted_spellings: Vec::new(),
            control_spellings: Vec::new(),
            single_tokens: HashMap::new(),
            marker: None,
            state_end: None,
            image_placeholder: None,
            audio_placeholder: None,
        })
    }

    /// d1's question labels: each label's text and the tokens that spell it, whose best logit scores it. A score
    /// reads its level digits, a noul `yes` / `no` in three cases; a choice its single-letter keys, else `A`, `B`, ...
    /// (past 26 `00`, `01`, ..., or `AA`, `AB`, ... for lfm3-d1), each falling back to the first unused code of the pool
    /// when it is not one token.
    pub fn question_labels(
        &self,
        kind: QuestionKind,
        keys: &[&str],
    ) -> Result<(Vec<String>, Vec<Vec<u32>>), String> {
        let single = |forms: &[String]| {
            let mut out = Vec::new();
            for form in forms {
                if let Some(&token) = self.single_tokens.get(form)
                    && !out.contains(&token)
                {
                    out.push(token);
                }
            }
            out
        };
        if kind != QuestionKind::Choice {
            let mut texts = Vec::with_capacity(keys.len());
            let mut groups = Vec::with_capacity(keys.len());
            for &key in keys {
                let forms = match kind {
                    QuestionKind::Score => vec![key.to_string()],
                    _ if key == NOUL_TRUE => D1_YES.map(String::from).to_vec(),
                    _ => D1_NO.map(String::from).to_vec(),
                };
                let group = single(&forms);
                if group.is_empty() {
                    return Err(format!("decision label is not a single token: {key}"));
                }
                texts.push(key.to_string());
                groups.push(group);
            }
            return Ok((texts, groups));
        }
        let letters = keys
            .iter()
            .all(|key| key.len() == 1 && key.as_bytes()[0].is_ascii_alphabetic());
        let pool = d1_codes();
        let mut used = Vec::new();
        let mut texts = Vec::with_capacity(keys.len());
        let mut groups = Vec::with_capacity(keys.len());
        for (i, key) in keys.iter().enumerate() {
            let code = match (letters, keys.len()) {
                (true, _) => key.to_string(),
                (false, 0..=26) => char::from(b'A' + i as u8).to_string(),
                _ if self.family == LabelFamily::Lfm3D1 => column_name(i),
                _ => format!("{i:02}"),
            };
            let taken = std::iter::once(&code).chain(&pool).find_map(|code| {
                let &token = self.single_tokens.get(code)?;
                if used.contains(&token) {
                    return None;
                }
                let mut group = vec![token];
                group.extend(
                    single(&[format!(" {code}")])
                        .into_iter()
                        .filter(|&t| t != token),
                );
                Some((code.clone(), token, group))
            });
            let Some((code, token, group)) = taken else {
                return Err(format!(
                    "no single-token label left for {} options",
                    keys.len()
                ));
            };
            used.push(token);
            texts.push(code);
            groups.push(group);
        }
        Ok((texts, groups))
    }

    /// The tokens a number is read as at each of `values`, plain and after a space; `None` unless every value is a whole
    /// number the tokenizer writes as one token.
    pub fn number_labels(&self, values: &[f64]) -> Option<Vec<Vec<u32>>> {
        let labels = values.iter().map(|&value| {
            let whole = value.round_ties_even();
            let off = (whole - value).abs();
            if off > D1_WHOLE.max(D1_WHOLE_RELATIVE * value.abs()) {
                return None;
            }
            let form = format!("{}", whole as i64);
            let &token = self.single_tokens.get(&form)?;
            let spaced = self.single_tokens.get(&format!(" {form}")).copied();
            Some(
                [token]
                    .into_iter()
                    .chain(spaced.filter(|&t| t != token))
                    .collect(),
            )
        });
        labels.collect()
    }

    /// The GGUF's own labels in option order, each of which must be one distinct token.
    pub fn set_labels<E: std::fmt::Display>(
        &mut self,
        texts: Vec<String>,
        mut encode: impl FnMut(&str) -> Result<Vec<u32>, E>,
    ) -> Result<(), String> {
        let mut labels = Vec::with_capacity(texts.len());
        for text in &texts {
            match encode(text).map_err(|e| e.to_string())?.as_slice() {
                [token] if !labels.contains(token) => labels.push(*token),
                _ => {
                    return Err(format!(
                        "decision label `{text}` is not a single distinct token"
                    ));
                }
            }
        }
        if labels.is_empty() {
            return Err("decision model has no labels".to_string());
        }
        self.labels = labels;
        self.label_texts = texts;
        Ok(())
    }

    /// `value` through the knots of the map `name`: linear between them, flat past the ends, unchanged without one.
    pub fn calibrated(&self, name: &str, value: f64) -> f64 {
        through(
            self.calibration.get(name).map_or(&[][..], Vec::as_slice),
            value,
        )
    }

    /// The raw value that the map `name` takes to `value`: its knots read backwards.
    pub fn uncalibrated(&self, name: &str, value: f64) -> f64 {
        let knots = self.calibration.get(name).into_iter().flatten();
        let back = knots.map(|&(raw, own)| (own, raw)).collect::<Vec<_>>();
        through(&back, value)
    }

    /// The most options a question can have: one per label, or llama.cpp's request limit for a pointer head.
    pub fn max_options(&self) -> usize {
        match self.family.reads_pointer()
            || self.family.labels_per_question()
            || self.family.joint()
            || self.family.scores_markers()
        {
            true => MAX_LABELS,
            false => self.labels.len(),
        }
    }

    /// The temperature for a question type and option count, in the buckets it was fit over; 1 without one.
    pub fn temperature(&self, kind: QuestionKind, n_options: usize) -> f32 {
        let bucket = match (self.family, n_options) {
            (LabelFamily::Lev, 0..=8) => "small",
            (LabelFamily::Lev, 9..=26) => "mid",
            (LabelFamily::Lev, _) => "large",
            (_, 0..=2) => "2",
            (_, 3..=5) => "3_5",
            (_, 6..=10) => "6_10",
            _ => "11",
        };
        self.temperatures
            .get(&format!("{}.{bucket}", kind.name()))
            .or_else(|| self.temperatures.get(kind.name()))
            .copied()
            .unwrap_or(1.0)
    }
}

/// The name of a spreadsheet's column: `A`..`Z`, `AA`, `AB`..
fn column_name(i: usize) -> String {
    let letter = |i: usize| char::from(b'A' + (i % 26) as u8);
    match i.checked_sub(26) {
        None => letter(i).to_string(),
        Some(i) => format!("{}{}", letter(i / 26), letter(i)),
    }
}

/// `value` through increasing knots: linear between them, flat past the ends, unchanged without any.
fn through(knots: &[(f64, f64)], value: f64) -> f64 {
    let (Some(first), Some(last)) = (knots.first(), knots.last()) else {
        return value;
    };
    if value <= first.0 {
        return first.1;
    }
    let segment = knots.windows(2).find(|pair| value <= pair[1].0);
    segment.map_or(last.1, |pair| {
        let [(x0, y0), (x1, y1)] = [pair[0], pair[1]];
        y0 + (y1 - y0) * (value - x0) / (x1 - x0)
    })
}

/// d1's label pool in the order it is tried: `A`..`Z`, `00`..`99`, `a`..`z`, `#0`..`#199`, `AA`..`ZZ`.
fn d1_codes() -> Vec<String> {
    let upper = || ('A'..='Z').map(String::from);
    upper()
        .chain((0..100).map(|i| format!("{i:02}")))
        .chain(('a'..='z').map(String::from))
        .chain((0..200).map(|i| format!("#{i}")))
        .chain(('A'..='Z').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}"))))
        .collect()
}

/// Every text d1's labels may be read as: the pool, the numbers (a score's levels too) and the noul words, each also
/// after a space.
pub fn d1_label_forms() -> Vec<String> {
    let bare = d1_codes()
        .into_iter()
        .chain((0..D1_NUMBERS).map(|i| i.to_string()))
        .chain(D1_YES.iter().chain(&D1_NO).map(|word| word.to_string()))
        .collect::<Vec<_>>();
    let spaced = bare
        .iter()
        .map(|text| format!(" {text}"))
        .collect::<Vec<_>>();
    bare.into_iter().chain(spaced).collect()
}

fn described(option: &DecisionOption) -> Option<&str> {
    option
        .description
        .as_deref()
        .filter(|description| !description.is_empty())
}

fn noul_description<'a>(question: &'a DecisionQuestion, key: &str) -> Option<&'a str> {
    question
        .options
        .iter()
        .find(|option| option.key == key)
        .and_then(|option| option.description.as_deref())
        .filter(|description| !description.is_empty())
}

// torch's MultiheadAttention in decision heads splits the width into heads of 64
const DECISION_HEAD_DIM: usize = 64;
// torch's LayerNorm default
const DECISION_NORM_EPS: f64 = 1e-5;

/// torch's pre-norm `TransformerEncoderLayer`: `x + attn(norm1(x))`, then `x + linear2(relu(linear1(norm2(x))))`.
pub struct DecisionBlock {
    pub norm1: inference_tensor::nn::LayerNorm,
    in_proj: std::sync::Arc<dyn inference_quant::QuantMethod>,
    out_proj: std::sync::Arc<dyn inference_quant::QuantMethod>,
    pub norm2: inference_tensor::nn::LayerNorm,
    linear1: std::sync::Arc<dyn inference_quant::QuantMethod>,
    linear2: std::sync::Arc<dyn inference_quant::QuantMethod>,
    heads: usize,
}

impl DecisionBlock {
    pub fn new(
        width: usize,
        vb: inference_quant::ShardedVarBuilder,
    ) -> inference_tensor::Result<Self> {
        use inference_quant::QuantMethod;
        let norm = |size: usize, vb: inference_quant::ShardedVarBuilder| {
            crate::layers::layer_norm(
                size,
                inference_tensor::nn::LayerNormConfig {
                    eps: DECISION_NORM_EPS,
                    remove_mean: true,
                    affine: true,
                },
                vb,
            )
        };
        let linear = |i: usize, o: usize, vb: inference_quant::ShardedVarBuilder| {
            inference_quant::linear(i, o, &None, vb)
        };
        let attn = vb.pp("self_attn");
        Ok(Self {
            norm1: norm(width, vb.pp("norm1"))?,
            // torch keeps q, k and v as one `in_proj_weight` / `in_proj_bias`, outside ISQ's names
            in_proj: std::sync::Arc::new(inference_quant::UnquantLinear::new(
                inference_quant::QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(
                    attn.get((3 * width, width), "in_proj_weight")?,
                    Some(attn.get(3 * width, "in_proj_bias")?),
                )),
            )?),
            out_proj: linear(width, width, attn.pp("out_proj"))?,
            norm2: norm(width, vb.pp("norm2"))?,
            linear1: linear(width, 4 * width, vb.pp("linear1"))?,
            linear2: linear(4 * width, width, vb.pp("linear2"))?,
            heads: (width / DECISION_HEAD_DIM).max(1),
        })
    }

    /// A block from its parts, under whatever names a checkpoint gives them.
    pub fn from_parts(
        norms: (
            inference_tensor::nn::LayerNorm,
            inference_tensor::nn::LayerNorm,
        ),
        attention: (
            std::sync::Arc<dyn inference_quant::QuantMethod>,
            std::sync::Arc<dyn inference_quant::QuantMethod>,
        ),
        mlp: (
            std::sync::Arc<dyn inference_quant::QuantMethod>,
            std::sync::Arc<dyn inference_quant::QuantMethod>,
        ),
        width: usize,
    ) -> Self {
        Self {
            norm1: norms.0,
            in_proj: attention.0,
            out_proj: attention.1,
            norm2: norms.1,
            linear1: mlp.0,
            linear2: mlp.1,
            heads: (width / DECISION_HEAD_DIM).max(1),
        }
    }

    pub fn forward(
        &self,
        xs: &inference_tensor::Tensor,
    ) -> inference_tensor::Result<inference_tensor::Tensor> {
        self.forward_masked(xs, &crate::attention::AttentionMask::None)
    }

    /// As `forward`, under an attention mask (d1-omni's media and text read only their own kind).
    #[allow(clippy::cast_precision_loss)]
    pub fn forward_masked(
        &self,
        xs: &inference_tensor::Tensor,
        mask: &crate::attention::AttentionMask,
    ) -> inference_tensor::Result<inference_tensor::Tensor> {
        use inference_tensor::nn::Module;
        let (b_sz, seq_len, width) = xs.dims3()?;
        let head_dim = width / self.heads;
        let qkv = self.in_proj.forward(&self.norm1.forward(xs)?)?;
        let heads = |i: usize| {
            qkv.narrow(inference_tensor::D::Minus1, i * width, width)?
                .reshape((b_sz, seq_len, self.heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let params = crate::attention::SdpaParams {
            n_kv_groups: 1,
            sliding_window: None,
            softcap: None,
            softmax_scale: 1.0 / (head_dim as f32).sqrt(),
            sinks: None,
            chunk: None,
        };
        // batches hold equal-length prompts, so no padding is masked
        let attn = crate::layers::Sdpa.run_attention(
            &heads(0)?,
            &heads(1)?,
            &heads(2)?,
            mask,
            Some(&crate::attention::FlashParams::empty(false)),
            &params,
        )?;
        let attn = attn.transpose(1, 2)?.reshape((b_sz, seq_len, width))?;
        let xs = (xs + self.out_proj.forward(&attn)?)?;
        let ff = self
            .linear2
            .forward(&self.linear1.forward(&self.norm2.forward(&xs)?)?.relu()?)?;
        xs + ff
    }
}

/// Gathers each row's option marker states and zero-pads shorter rows to the batch's max option count.
pub fn select_markers(
    xs: &inference_tensor::Tensor,
    rows: &DecisionRows,
) -> inference_tensor::Result<inference_tensor::Tensor> {
    let width = xs.dim(inference_tensor::D::Minus1)?;
    let most = rows.markers.iter().map(Vec::len).max().unwrap_or(0);
    let picked = rows
        .markers
        .iter()
        .enumerate()
        .map(|(row, markers)| {
            let index = inference_tensor::Tensor::new(markers.as_slice(), xs.device())?;
            let states = xs.get(row)?.index_select(&index, 0)?;
            // rows with fewer options pad to the batch's most; the caller reads only its own
            match most - markers.len() {
                0 => Ok(states),
                pad => inference_tensor::Tensor::cat(
                    &[
                        states,
                        inference_tensor::Tensor::zeros((pad, width), xs.dtype(), xs.device())?,
                    ],
                    0,
                ),
            }
        })
        .collect::<inference_tensor::Result<Vec<_>>>()?;
    inference_tensor::Tensor::stack(&picked, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASK: &str = "[MASK]";

    fn tokens() -> DecisionTokens {
        DecisionTokens {
            cls: 1,
            sep: 2,
            mask: 3,
            mask_text: MASK.into(),
        }
    }

    fn spec(family: DecisionFamily, head_max_len: usize, max_len: usize) -> DecisionSpec {
        DecisionSpec {
            family,
            cls_token: "[CLS]".into(),
            sep_token: "[SEP]".into(),
            mask_token: MASK.into(),
            head_layers: 2,
            max_len,
            head_max_len,
            temperature: vec![2.0, 3.0, 4.0],
            temperature_by_options: HashMap::from([("choice:3-5".to_string(), 1.5)]),
        }
    }

    fn option(key: &str, description: Option<&str>) -> DecisionOption {
        DecisionOption {
            key: key.into(),
            description: description.map(Into::into),
        }
    }

    // one token per character, ids from 10, so lengths are easy to follow
    fn encode(text: &str) -> Result<Vec<u32>, ()> {
        Ok(text.chars().map(|c| 10 + c as u32).collect())
    }

    #[test]
    fn each_family_renders_its_options() {
        let choice = DecisionQuestion {
            kind: QuestionKind::Choice,
            instructions: "Which team?".into(),
            options: vec![option("billing", None), option("shipping", Some("parcels"))],
        };
        let noul = DecisionQuestion {
            kind: QuestionKind::Noul,
            instructions: "Angry?".into(),
            options: vec![option("true", Some("yes, clearly"))],
        };
        let laya = spec(DecisionFamily::Laya, 192, 512);
        let julia = spec(DecisionFamily::Julia, 256, 8192);
        assert_eq!(laya.option_texts(&choice), ["billing", "shipping: parcels"]);
        assert_eq!(julia.option_texts(&choice), ["billing", "parcels"]);
        assert_eq!(
            laya.option_texts(&noul),
            [
                "false: no, the statement does not hold",
                "true: yes, clearly"
            ]
        );
        assert_eq!(julia.option_texts(&noul), ["false", "yes, clearly"]);
    }

    #[test]
    fn a_prompt_places_one_marker_per_option_before_the_state() {
        let question = DecisionQuestion {
            kind: QuestionKind::Score,
            instructions: "x".into(),
            options: vec![option("0", Some("lo")), option("1", Some("hi"))],
        };
        let prompt = spec(DecisionFamily::Julia, 64, 128)
            .prompt(&question, "st", &tokens(), encode)
            .unwrap()
            .unwrap();
        let head = encode("score question: x").unwrap();
        let mut expected = vec![tokens().cls];
        expected.extend(&head);
        expected.push(tokens().sep);
        let first = expected.len() as u32;
        expected.push(tokens().mask);
        expected.extend(encode(" lo").unwrap());
        let second = expected.len() as u32;
        expected.push(tokens().mask);
        expected.extend(encode(" hi").unwrap());
        expected.push(tokens().sep);
        expected.extend(encode("st").unwrap());
        expected.push(tokens().sep);
        assert_eq!(prompt.ids, expected);
        assert_eq!(prompt.markers, [first, second]);

        // request text cannot place a marker of its own
        let marked = spec(DecisionFamily::Julia, 64, 128)
            .prompt(&question, &format!("a{MASK}b"), &tokens(), encode)
            .unwrap()
            .unwrap();
        assert!(
            marked
                .ids
                .ends_with(&[encode("a b").unwrap(), vec![tokens().sep]].concat())
        );
    }

    // laya's budgets: the options share what the head leaves after 16 tokens, the question keeps at least 8, and
    // the state fills what the total leaves
    #[test]
    fn long_options_shrink_alike_and_the_state_takes_the_rest() {
        let long = "y".repeat(100);
        let question = DecisionQuestion {
            kind: QuestionKind::Choice,
            instructions: "z".repeat(50),
            options: (0..4)
                .map(|i| option(&format!("{i}{long}"), None))
                .collect(),
        };
        let spec = spec(DecisionFamily::Laya, 96, 160);
        let prompt = spec
            .prompt(&question, &"s".repeat(500), &tokens(), encode)
            .unwrap()
            .unwrap();
        // (96 - 16) / 4 = 20 tokens an option, then 96 - 80 = 16 for the question
        let gaps = prompt
            .markers
            .windows(2)
            .map(|w| w[1] - w[0])
            .collect::<Vec<_>>();
        assert_eq!(gaps, [20, 20, 20]);
        assert_eq!(prompt.markers[0], 1 + 16 + 1);
        assert_eq!(prompt.ids.len(), 160);
        assert_eq!(prompt.ids.last(), Some(&tokens().sep));
    }

    #[test]
    fn calibration_takes_the_option_bucket_then_the_type() {
        let spec = spec(DecisionFamily::Laya, 192, 512);
        assert_eq!(spec.temperature(QuestionKind::Choice, 4), 1.5);
        assert_eq!(spec.temperature(QuestionKind::Choice, 2), 2.0);
        assert_eq!(spec.temperature(QuestionKind::Noul, 2), 4.0);
        let uncalibrated = DecisionSpec {
            temperature: Vec::new(),
            temperature_by_options: HashMap::new(),
            ..spec
        };
        assert_eq!(uncalibrated.temperature(QuestionKind::Score, 5), 1.0);
    }

    // a vocabulary whose single letters are single tokens and whose two-letter codes are not, except "AB"
    fn encode_codes(code: &str) -> Result<Vec<u32>, String> {
        Ok(match code {
            "AB" => vec![1000],
            _ => code.bytes().map(u32::from).collect(),
        })
    }

    fn decision(family: LabelFamily, temperatures: &[(&str, f32)]) -> LabelDecision {
        let temperatures = temperatures
            .iter()
            .map(|(name, t)| (name.to_string(), *t))
            .collect();
        LabelDecision::new(
            family,
            String::new(),
            temperatures,
            HashMap::new(),
            encode_codes,
        )
        .unwrap()
    }

    #[test]
    fn lfm3_d1_asks_as_lfm2_d1_does_and_reads_both_ways() {
        let before = LabelFamily::from_name("lfm2-d1").unwrap();
        for kind in ["lfm3-d1", "lfm3-d1-omni"] {
            let family = LabelFamily::from_name(kind).unwrap();
            for asks in [
                LabelFamily::labels_per_question,
                LabelFamily::noul_true_first,
                LabelFamily::accepts_null_state,
            ] {
                assert!(asks(family) && asks(before), "{kind}");
            }
            assert!(family.non_causal() && !before.non_causal(), "{kind}");
        }
    }

    #[test]
    fn coded_labels_keep_the_single_token_codes_in_order() {
        let nimble = decision(LabelFamily::Nimble, &[]);
        assert_eq!(nimble.labels.len(), 27);
        assert_eq!(nimble.label_texts[..2], ["A", "B"]);
        assert_eq!(nimble.label_texts[26], "AB");
        assert_eq!(nimble.labels[26], 1000);
        let openjev = decision(LabelFamily::OpenJev, &[]);
        assert_eq!(openjev.labels.len(), 52);
        assert_eq!(openjev.labels[26], u32::from(b'a'));
        assert!(openjev.label_texts.is_empty());
    }

    #[test]
    fn openjev_needs_every_letter_as_one_token() {
        let split = |code: &str| -> Result<Vec<u32>, String> {
            Ok(match code {
                "q" => vec![1, 2],
                _ => vec![3],
            })
        };
        let err = LabelDecision::new(
            LabelFamily::OpenJev,
            String::new(),
            HashMap::new(),
            HashMap::new(),
            split,
        )
        .unwrap_err();
        assert!(err.contains("`q`"), "{err}");
    }

    #[test]
    fn metadata_labels_must_be_distinct_tokens() {
        let mut h2o = decision(LabelFamily::H2oLightning, &[]);
        assert!(h2o.labels.is_empty());
        h2o.set_labels(vec!["A".into(), "AB".into()], encode_codes)
            .unwrap();
        assert_eq!(h2o.labels, [u32::from(b'A'), 1000]);
        assert_eq!(h2o.label_texts, ["A", "AB"]);
        let err = h2o
            .set_labels(vec!["A".into(), "A".into()], encode_codes)
            .unwrap_err();
        assert!(err.contains("`A`"), "{err}");
        assert!(h2o.set_labels(vec!["BC".into()], encode_codes).is_err());
    }

    #[test]
    fn d1_labels_follow_the_question_and_fall_back_to_the_pool() {
        let mut d1 = decision(LabelFamily::Lfm2D1, &[]);
        // single letters and digits are one token each, "A" also with a space, "B" is not one token
        let mut id = 0;
        for form in d1_label_forms() {
            let single = match form.as_str() {
                " A" | "yes" | "Yes" | "no" => true,
                "B" => false,
                text => text.len() == 1,
            };
            if single {
                id += 1;
                d1.single_tokens.insert(form, id);
            }
        }
        let (texts, groups) = d1
            .question_labels(QuestionKind::Choice, &["billing", "shipping", "x"])
            .unwrap();
        // B is not one token, so the second option takes the pool's next unused code
        assert_eq!(texts, ["A", "C", "D"]);
        assert_eq!(groups[0].len(), 2);
        let (texts, _) = d1
            .question_labels(QuestionKind::Choice, &["x", "y"])
            .unwrap();
        assert_eq!(texts, ["x", "y"]);
        let (texts, groups) = d1
            .question_labels(QuestionKind::Noul, &["true", "false"])
            .unwrap();
        assert_eq!(texts, ["true", "false"]);
        assert_eq!((groups[0].len(), groups[1].len()), (2, 1));
        assert!(d1.question_labels(QuestionKind::Score, &["0", "1"]).is_ok());
        // past 26 options lfm3-d1 counts on in letters, lfm2-d1 in digits
        let keys = (0..60).map(|i| format!("option {i}")).collect::<Vec<_>>();
        let keys = keys.iter().map(String::as_str).collect::<Vec<_>>();
        d1.single_tokens
            .extend((0..60).map(|i| (format!("{i:02}"), 10_000 + i)));
        let columns = ["AA", "AB", "AZ", "BA"];
        d1.single_tokens
            .extend(columns.iter().map(|c| c.to_string()).zip(20_000..));
        let texts = |d1: &LabelDecision| d1.question_labels(QuestionKind::Choice, &keys).unwrap().0;
        assert_eq!(texts(&d1)[26..28], ["26", "27"]);
        d1.family = LabelFamily::Lfm3D1;
        let lettered = texts(&d1);
        assert_eq!([26, 27, 51, 52].map(|i| lettered[i].as_str()), columns);
    }

    #[test]
    fn temperature_takes_the_bucket_then_the_type() {
        let nimble = decision(LabelFamily::Nimble, &[("choice.3_5", 2.0), ("choice", 3.0)]);
        assert_eq!(nimble.temperature(QuestionKind::Choice, 4), 2.0);
        assert_eq!(nimble.temperature(QuestionKind::Choice, 6), 3.0);
        assert_eq!(nimble.temperature(QuestionKind::Score, 4), 1.0);
        let lev = decision(LabelFamily::Lev, &[("choice.mid", 5.0)]);
        assert_eq!(lev.temperature(QuestionKind::Choice, 9), 5.0);
        assert_eq!(lev.temperature(QuestionKind::Choice, 8), 1.0);
    }

    #[test]
    fn calibration_is_linear_between_its_knots_and_flat_past_them() {
        let mut spec = LabelDecision::new(
            LabelFamily::Lfm3D1,
            String::new(),
            HashMap::new(),
            HashMap::new(),
            |_: &str| Ok::<_, String>(vec![1]),
        )
        .unwrap();
        assert_eq!(spec.calibrated("multiple", 0.3), 0.3);
        let knots = vec![(0.25, 0.0), (0.5, 0.5), (0.75, 0.625)];
        spec.calibration.insert("multiple".into(), knots);
        for (raw, want) in [
            (0.1, 0.0),
            (0.25, 0.0),
            (0.375, 0.25),
            (0.5, 0.5),
            (0.625, 0.5625),
            (0.9, 0.625),
        ] {
            assert_eq!(spec.calibrated("multiple", raw), want, "{raw}");
        }
    }
}
