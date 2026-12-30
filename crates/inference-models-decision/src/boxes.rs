//! Where something is in a picture: whether it is there, then a distribution over the picture's height or width for
//! each edge of the box around it. After `server-decision.cpp` in llama.cpp's server (MIT).

use inference_nn::decision::{LabelDecision, QuestionKind};
use inference_protocol::openai::{DecisionAnswer, DecisionBox, DecisionFoundBox};

use crate::{
    FormatError,
    estimate::{cumulative, first_reaching},
};

/// The most instances a `boxes` question reads.
pub const MAX_BOXES: usize = 16;
/// A box is read at this many slots: its presence, then its edges.
pub(crate) const SLOTS: usize = 1 + EDGES.len();
const EDGES: [&str; 4] = ["top", "bottom", "left", "right"];
const PRESENT: &str = "present";
// an edge is a whole number of these parts of the picture, where the tokenizer has each as one token
pub(crate) const PARTS: usize = 1000;
// else one of this many codes
const CODES: usize = 128;
const FOUND: f64 = 0.5;
const MEDIAN: f64 = 0.5;
// the confidence is the share of this many drawn boxes that overlap the answer by at least `OVERLAP`
const DRAWS: usize = 512;
const OVERLAP: f64 = 0.5;
// a Halton sequence's bases, one per edge
const BASES: [usize; EDGES.len()] = [2, 3, 5, 7];

/// The calibration maps of a question's presence and of its confidence.
struct Maps {
    found: &'static str,
    confidence: &'static str,
}

const ONE: Maps = Maps {
    found: "found:box",
    confidence: "box",
};
const EACH: Maps = Maps {
    found: "found:boxes",
    confidence: "boxes",
};

/// The values an edge can take, and what each is read as.
pub struct Boxes {
    /// how many instances are read, unless the question is for one box
    pub most: Option<usize>,
    pub groups: Vec<Vec<u32>>,
    codes: Vec<String>,
    values: Vec<f64>,
}

impl Boxes {
    pub(crate) fn new(profile: &LabelDecision, most: Option<usize>) -> Result<Self, String> {
        let parts = (0..PARTS).map(|i| i as f64).collect::<Vec<_>>();
        if let Some(groups) = profile.number_labels(&parts) {
            return Ok(Self {
                most,
                groups,
                codes: Vec::new(),
                values: parts.iter().map(|part| part / PARTS as f64).collect(),
            });
        }
        let keys = (0..CODES).map(|i| i.to_string()).collect::<Vec<_>>();
        let keys = keys.iter().map(String::as_str).collect::<Vec<_>>();
        let (codes, groups) = profile.question_labels(QuestionKind::Choice, &keys)?;
        Ok(Self {
            most,
            groups,
            codes,
            values: (0..CODES).map(|i| i as f64 / (CODES - 1) as f64).collect(),
        })
    }

    /// What the prompt asks for after the question.
    pub(crate) fn ask(&self) -> String {
        let scale = match self.codes.as_slice() {
            [first, .., last] => format!(
                "Each edge is a code on a {CODES}-value scale: {first} is 0 (top or left), {last} is 1 (bottom or \
                 right). Values are equally spaced."
            ),
            _ => format!(
                "Each edge is a number from 0 to {}, in thousandths of the picture: top and bottom from its top edge, \
                 left and right from its left edge.",
                PARTS - 1
            ),
        };
        let edge = if self.codes.is_empty() {
            "number"
        } else {
            "code"
        };
        match self.most {
            None => format!(
                "\n\nPresence is yes or no. {scale} Reply with yes or no at present, then one {edge} at top, bottom, \
                 left and right."
            ),
            // the prompt names the most it was trained with, however many are read
            Some(_) => format!(
                "\n\nEvery one of them, {MAX_BOXES} at most, in reading order (left edge, then top). Present k is yes \
                 when there are at least k. {scale} Reply with yes or no at each present, then its top, bottom, left \
                 and right."
            ),
        }
    }

    /// The name of each slot of the answer.
    pub(crate) fn slots(&self) -> Vec<String> {
        let names = || std::iter::once(PRESENT).chain(EDGES);
        match self.most {
            None => names().map(String::from).collect(),
            Some(most) => (1..=most)
                .flat_map(|k| names().map(move |name| format!("{name} {k}")))
                .collect(),
        }
    }

    /// The answer from each slot's scores: yes and no, then a score per value for each edge.
    pub(crate) fn answer(&self, profile: &LabelDecision, scores: &[f32]) -> DecisionAnswer {
        let blocks = scores.chunks_exact(2 + EDGES.len() * self.values.len());
        let read = |maps: &Maps, block: &[f32]| {
            let present = 1.0 / (1.0 + (f64::from(block[1]) - f64::from(block[0])).exp());
            profile.calibrated(maps.found, present)
        };
        if self.most.is_none() {
            let block = blocks.last().unwrap_or_default();
            let found = read(&ONE, block);
            let placed = (found >= FOUND).then(|| self.place(profile, &ONE, block));
            let (area, confidence) = placed.unzip();
            return DecisionAnswer::Box {
                area,
                found,
                confidence: confidence.unwrap_or_default(),
            };
        }
        // a k-th one is no likelier than the one before it
        let mut presence = Vec::new();
        let mut boxes = Vec::new();
        let mut found = 1.0f64;
        for block in blocks {
            found = found.min(read(&EACH, block));
            presence.push(found);
            if found >= FOUND {
                let (area, confidence) = self.place(profile, &EACH, block);
                boxes.push(DecisionFoundBox {
                    area,
                    found,
                    confidence,
                });
            }
        }
        let corner = |found: &DecisionFoundBox| (found.area.left, found.area.top);
        boxes.sort_by(|a, b| {
            corner(a)
                .partial_cmp(&corner(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        DecisionAnswer::Boxes {
            count: boxes.len(),
            at_least: boxes.len() == presence.len(),
            boxes,
            presence,
        }
    }

    /// The box between the edges' medians, and how sure the model is of it.
    fn place(&self, profile: &LabelDecision, maps: &Maps, block: &[f32]) -> (DecisionBox, f64) {
        let mut reached = block[2..].chunks_exact(self.values.len()).map(|scores| {
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mass = scores.iter().map(|z| f64::from(z - max).exp());
            cumulative(&mass.collect::<Vec<_>>())
        });
        let reached: [Vec<f64>; EDGES.len()] =
            std::array::from_fn(|_| reached.next().unwrap_or_default());
        let at = |edge: usize, share: f64| self.values[first_reaching(&reached[edge], share)];
        let area = self.rectangle(std::array::from_fn(|edge| at(edge, MEDIAN)));
        let near = (1..=DRAWS)
            .map(|i| self.rectangle(std::array::from_fn(|edge| at(edge, halton(i, BASES[edge])))))
            .filter(|drawn| overlap(drawn, &area) >= OVERLAP)
            .count();
        let share = near as f64 / DRAWS as f64;
        (area, profile.calibrated(maps.confidence, share))
    }

    fn rectangle(&self, [top, bottom, left, right]: [f64; EDGES.len()]) -> DecisionBox {
        let step = self.values[1] - self.values[0];
        let (top, bottom) = ordered(top, bottom, step);
        let (left, right) = ordered(left, right, step);
        DecisionBox {
            top,
            bottom,
            left,
            right,
        }
    }
}

/// Two edges of one axis; those that meet or cross are one value wide, about their middle.
fn ordered(low: f64, high: f64, step: f64) -> (f64, f64) {
    if low < high {
        return (low, high);
    }
    let start = ((low + high - step) / 2.0).clamp(0.0, 1.0 - step);
    (start, start + step)
}

/// The intersection of two boxes over their union.
fn overlap(a: &DecisionBox, b: &DecisionBox) -> f64 {
    let area = |b: &DecisionBox| (b.bottom - b.top) * (b.right - b.left);
    let height = a.bottom.min(b.bottom) - a.top.max(b.top);
    let width = a.right.min(b.right) - a.left.max(b.left);
    let shared = height.max(0.0) * width.max(0.0);
    shared / (area(a) + area(b) - shared)
}

/// The `i`th number of the Halton sequence in `base`: its digits mirrored about the point.
fn halton(mut i: usize, base: usize) -> f64 {
    let mut place = 1.0;
    let mut sum = 0.0;
    while i > 0 {
        place /= base as f64;
        sum += (i % base) as f64 * place;
        i /= base;
    }
    sum
}

/// Refuses a question about a box unless the request has the one picture it is in.
pub fn check_picture(id: &str, pictures: usize) -> Result<(), FormatError> {
    match pictures {
        1 => Ok(()),
        _ => Err(FormatError::invalid(
            format!(
                "question `{id}` is about a box in exactly one picture, this request has {pictures}"
            ),
            "files",
        )),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const VALUES: usize = 11;

    fn tenths(most: Option<usize>) -> Boxes {
        Boxes {
            most,
            groups: Vec::new(),
            codes: Vec::new(),
            values: (0..VALUES).map(|i| i as f64 / 10.0).collect(),
        }
    }

    /// A box's scores: its presence, and the values each edge is one of, all as likely.
    fn block(present: f64, edges: [&[usize]; 4]) -> Vec<f32> {
        let mut scores = vec![present.ln() as f32, (1.0 - present).ln() as f32];
        for at in edges {
            scores.extend((0..VALUES).map(|i| match at.contains(&i) {
                true => 0.0,
                false => f32::NEG_INFINITY,
            }));
        }
        scores
    }

    pub(crate) fn uncalibrated() -> LabelDecision {
        use inference_nn::decision::LabelFamily;
        let encode = |_: &str| Ok::<_, String>(vec![0]);
        let (temperatures, bias) = Default::default();
        LabelDecision::new(
            LabelFamily::Lfm3D1,
            String::new(),
            temperatures,
            bias,
            encode,
        )
        .unwrap()
    }

    #[test]
    fn a_box_is_its_medians_and_the_share_of_drawn_boxes_near_it() {
        let read = |scores: Vec<f32>| match tenths(None).answer(&uncalibrated(), &scores) {
            DecisionAnswer::Box {
                area,
                found,
                confidence,
            } => (area, found, confidence),
            other => panic!("{other:?}"),
        };
        let sure = block(0.75, [&[2], &[6], &[1], &[9]]);
        let (area, found, confidence) = read(sure);
        let area = area.unwrap();
        assert_eq!(
            [area.top, area.bottom, area.left, area.right],
            [0.2, 0.6, 0.1, 0.9]
        );
        assert!((found - 0.75).abs() < 1e-6);
        assert_eq!(confidence, 1.0);
        // the bottom at 1.0 leaves too little overlap, the right edge at 0.9 enough: 257 of the draws have the bottom at 0.6
        let (area, _, confidence) = read(block(0.75, [&[3], &[6, 10], &[1], &[6, 9]]));
        let area = area.unwrap();
        assert_eq!([area.bottom, area.right], [0.6, 0.6]);
        assert_eq!(confidence, 257.0 / 512.0);
        assert!(matches!(
            read(block(0.25, [&[2], &[6], &[1], &[9]])),
            (None, _, 0.0)
        ));
    }

    #[test]
    fn edges_that_cross_leave_one_value_about_their_middle() {
        let close = |(a, b): (f64, f64), (c, d): (f64, f64)| (a - c).abs() + (b - d).abs() < 1e-12;
        assert!(close(ordered(0.2, 0.3, 0.1), (0.2, 0.3)));
        assert!(close(ordered(0.8, 0.4, 0.1), (0.55, 0.65)));
        assert!(close(ordered(0.0, 0.0, 0.1), (0.0, 0.1)));
        assert!(close(ordered(1.0, 1.0, 0.1), (0.9, 1.0)));
    }

    #[test]
    fn halton_numbers_mirror_their_digits() {
        assert_eq!([1, 2, 3, 6].map(|i| halton(i, 2)), [0.5, 0.25, 0.75, 0.375]);
        assert!((halton(5, 3) - 7.0 / 9.0).abs() < 1e-12);
    }

    #[test]
    fn boxes_end_at_the_first_that_is_not_there_and_read_left_to_right() {
        let boxes = |scores: &[Vec<f32>]| match tenths(Some(scores.len()))
            .answer(&uncalibrated(), &scores.concat())
        {
            DecisionAnswer::Boxes {
                boxes,
                count,
                at_least,
                presence,
            } => {
                assert_eq!(count, boxes.len());
                let corners = boxes.iter().map(|b| (b.area.left, b.area.top));
                (corners.collect::<Vec<_>>(), at_least, presence)
            }
            other => panic!("{other:?}"),
        };
        let at = |present, left, top| block(present, [&[top], &[9], &[left], &[9]]);
        let (corners, at_least, presence) = boxes(&[
            at(0.75, 5, 1),
            at(0.875, 2, 3),
            at(0.625, 2, 1),
            at(0.25, 1, 1),
            at(0.875, 0, 0),
        ]);
        assert_eq!(corners, [(0.2, 0.1), (0.2, 0.3), (0.5, 0.1)]);
        assert!(!at_least);
        for (got, want) in presence.iter().zip([0.75, 0.75, 0.625, 0.25, 0.25]) {
            assert!((got - want).abs() < 1e-6, "{presence:?}");
        }
        assert!(boxes(&[at(0.75, 5, 1), at(0.75, 2, 3)]).1);
        let (corners, at_least, _) = boxes(&[at(0.25, 5, 1)]);
        assert!(corners.is_empty() && !at_least);
    }
}
