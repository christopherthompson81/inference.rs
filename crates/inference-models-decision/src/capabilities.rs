//! What a decision model takes in a request, by the rules its questions are checked against.

use inference_nn::decision::LabelDecision;
use inference_protocol::openai::{DecisionCapabilities, DecisionQuestionType};

/// An encoder with a decision head (laya, Julia-1).
pub fn head_capabilities() -> DecisionCapabilities {
    use DecisionQuestionType::{Choice, Noul, Score};
    untyped(vec![Choice, Score, Noul], false, false)
}

/// A model with a decision profile.
pub fn label_capabilities(profile: &LabelDecision) -> DecisionCapabilities {
    use DecisionQuestionType::{Box, Boxes, Choice, Date, Noul, Number, Score, Text};
    let family = profile.family;
    let images = family.takes_images() && profile.image_placeholder.is_some();
    let audio = family.takes_images() && profile.audio_placeholder.is_some();
    if !family.takes_typed() {
        let types = match family.scores_classes() {
            true => vec![Choice, Noul],
            false => vec![Choice, Score, Noul],
        };
        return untyped(types, images, audio);
    }
    let mut types = vec![Choice, Score, Noul, Number, Text, Date];
    if images {
        types.extend([Box, Boxes]);
    }
    DecisionCapabilities {
        types,
        multiple: true,
        score_readout: true,
        abstain_below: true,
        set_size: true,
        images,
        audio,
    }
}

fn untyped(types: Vec<DecisionQuestionType>, images: bool, audio: bool) -> DecisionCapabilities {
    DecisionCapabilities {
        types,
        multiple: false,
        score_readout: false,
        abstain_below: false,
        set_size: false,
        images,
        audio,
    }
}

#[cfg(test)]
mod tests {
    use inference_nn::decision::LabelFamily;
    use serde_json::{Value, json};

    use super::*;
    use crate::{boxes::PARTS, check_options, labels};

    const NAMES: [&str; 16] = [
        "openjev",
        "lev",
        "nimble",
        "pplx-decider",
        "vllm-d3",
        "kev",
        "h2o-lightning",
        "lfm2-d1",
        "lfm3-d1",
        "clef",
        "cloudflare-clef-omni",
        "vllm-decision2",
        "lfm2-d1-omni",
        "granite-switch",
        "openbmb-minicpm-ocr-jev",
        "nvidia-nemotron-decision",
    ];

    // every text a token of its own, as a tokenizer has the labels
    fn one_token(text: &str) -> Result<Vec<u32>, String> {
        Ok(vec![text.bytes().fold(1, |id, byte| {
            id * 257 % 1_000_003 + u32::from(byte)
        })])
    }

    fn tokenized(family: LabelFamily) -> LabelDecision {
        let (temperatures, bias) = Default::default();
        let mut profile =
            LabelDecision::new(family, String::new(), temperatures, bias, one_token).unwrap();
        // how d1 spells the labels of the questions below, a box's edges among them
        let words = ["a", "b", "yes", "no"].map(String::from);
        for label in (0..PARTS).map(|i| i.to_string()).chain(words) {
            let token = one_token(&label).unwrap()[0];
            profile.single_tokens.insert(label, token);
        }
        profile
    }

    fn question(kind: DecisionQuestionType, jev: bool) -> Value {
        use DecisionQuestionType::{Box, Boxes, Choice, Date, Noul, Number, Score, Text};
        match kind {
            Choice if jev => json!({"type": "choice", "criteria": {"0": null, "1": null}}),
            Noul if jev => json!({"type": "noul"}),
            Choice => {
                json!({"type": "choice", "instructions": "Which?", "criteria": {"a": "x", "b": "y"}})
            }
            Score => json!({"type": "score", "instructions": "How?", "criteria": ["low", "high"]}),
            Noul => json!({"type": "noul", "instructions": "Is it?"}),
            Number => json!({"type": "number", "instructions": "How many?"}),
            Text => json!({"type": "text", "instructions": "What?"}),
            Date => json!({"type": "date", "instructions": "When?"}),
            Box => json!({"type": "box", "instructions": "The door."}),
            Boxes => json!({"type": "boxes", "instructions": "Every door."}),
        }
    }

    // the report and the checks name the same types and options, for every family
    #[test]
    fn what_is_reported_is_what_a_request_is_checked_for() {
        use DecisionQuestionType::{Box, Boxes, Choice, Date, Noul, Number, Score, Text};
        for name in NAMES {
            let family = LabelFamily::from_name(name).unwrap();
            let mut profile = tokenized(family);
            // the families whose GGUF lists its labels
            if profile.max_options() == 0 {
                let labels = ["A", "B"].map(String::from).to_vec();
                profile.set_labels(labels, one_token).unwrap();
            }
            profile.image_placeholder = Some("<img>".into());
            profile.audio_placeholder = Some("<sound>".into());
            let takes = label_capabilities(&profile);
            let parse = |questions: Value, option: Option<(&str, Value)>| {
                let mut request = json!({"state": "s", "questions": questions});
                if let Some((option, value)) = option {
                    request[option] = value;
                }
                let request = serde_json::from_value(request).unwrap();
                labels::parse_request(&profile, &request).is_ok()
            };
            for kind in [Choice, Score, Noul, Number, Text, Date, Box, Boxes] {
                let asked = json!({"q": question(kind, family.scores_classes())});
                assert_eq!(
                    parse(asked, None),
                    takes.types.contains(&kind),
                    "{name} {kind:?}"
                );
            }
            let choice = question(Choice, family.scores_classes());
            let mut multiple = choice.clone();
            multiple["multiple"] = true.into();
            assert_eq!(
                parse(json!({"q": multiple}), None),
                takes.multiple,
                "{name}"
            );
            for (option, value, taken) in [
                ("score_readout", json!("mean"), takes.score_readout),
                ("abstain_below", json!(0.5), takes.abstain_below),
                ("set_size", json!(2), takes.set_size),
            ] {
                let accepted = parse(json!({"q": choice.clone()}), Some((option, value)));
                assert_eq!(accepted, taken, "{name} {option}");
            }
            let pictures = family.images_required().unwrap_or(1);
            let shown = labels::check_media(&profile, pictures, 0).is_ok();
            assert_eq!(shown, takes.images, "{name}");
        }
    }

    #[test]
    fn a_model_without_its_projector_takes_no_media_and_finds_no_boxes() {
        use DecisionQuestionType::{Box, Boxes};
        let mut d1 = tokenized(LabelFamily::Lfm3D1);
        let takes = label_capabilities(&d1);
        assert!(!takes.images && !takes.audio && takes.multiple);
        assert!(!takes.types.contains(&Box) && !takes.types.contains(&Boxes));
        d1.audio_placeholder = Some("<sound>".into());
        let takes = label_capabilities(&d1);
        assert!(!takes.images && takes.audio && !takes.types.contains(&Box));
    }

    #[test]
    fn a_head_takes_none_of_the_options() {
        let takes = head_capabilities();
        assert_eq!(takes.types.len(), 3);
        let request = json!({"state": "s", "questions": {}, "set_size": 2});
        let request = serde_json::from_value(request).unwrap();
        assert!(check_options(&request, false).is_err() && !takes.set_size);
    }
}
