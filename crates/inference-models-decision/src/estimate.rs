//! A number within a range, read as a distribution over evenly spaced values, as in llama.cpp's server.

use inference_protocol::openai::DecisionRequestQuestion;

use crate::{FormatError, python_json::general};

// a finer step, or none, spreads this many values over the range
const MAX_VALUES: usize = 128;
// Python's `math.isclose`
const CLOSE: f64 = 1e-9;

/// The values a number can take, and the unit it is in.
pub struct Estimate {
    pub values: Vec<f64>,
    pub unit: Option<String>,
}

impl Estimate {
    pub(crate) fn new(id: &str, question: &DecisionRequestQuestion) -> Result<Self, FormatError> {
        let fail = |field: &str, message: &str| {
            Err(FormatError::invalid(
                message,
                format!("questions.{id}.{field}"),
            ))
        };
        let Some([low, high]) = question.range else {
            return fail(
                "range",
                "a number question needs a `range`, its lowest and highest value",
            );
        };
        let width = high - low;
        if !width.is_finite() || width <= 0.0 {
            return fail("range", "`range` runs from a low value to a higher one");
        }
        let steps = match question.step {
            None => MAX_VALUES,
            Some(step) => {
                let steps = width / step;
                let whole = steps.round();
                if step <= 0.0 || !steps.is_finite() || (steps - whole).abs() > CLOSE * steps {
                    return fail("step", "`step` must be above 0 and divide the range");
                }
                whole as usize
            }
        };
        let last = steps.min(MAX_VALUES - 1);
        let step = width / last as f64;
        Ok(Self {
            values: (0..last)
                .map(|i| low + i as f64 * step)
                .chain([high])
                .collect(),
            unit: question.unit.clone(),
        })
    }

    /// What the prompt asks for after the question: the number itself, or the code its value has.
    pub(crate) fn ask(&self, codes: &[String], guard: impl Fn(&str) -> String) -> String {
        let last = self.values.len() - 1;
        let step = general((self.values[last] - self.values[0]) / last as f64);
        let (low, high) = (general(self.values[0]), general(self.values[last]));
        let unit = self.unit.as_ref();
        let unit = unit.map_or(String::new(), |unit| format!(" {}", guard(unit)));
        let range = format!("\n\nEstimate from {low} to {high}{unit}");
        match codes {
            [first, .., last] => format!(
                "{range} on {} equally spaced values, step {step}: {first} is {low}, {last} is {high}. \
                 Reply with the code only.",
                self.values.len()
            ),
            _ => format!("{range}, in steps of {step}. Reply with the number only."),
        }
    }
}

/// The first value by which each share of the `mass` is reached.
pub(crate) fn quantiles<const N: usize>(
    mass: &[f64],
    values: &[f64],
    shares: [f64; N],
) -> [f64; N] {
    let reached = cumulative(mass);
    shares.map(|share| values[first_reaching(&reached, share)])
}

/// The share of the `mass` up to and with each item.
pub(crate) fn cumulative(mass: &[f64]) -> Vec<f64> {
    let total = mass.iter().sum::<f64>();
    let reached = mass.iter().scan(0.0, |sum, p| {
        *sum += p / total;
        Some(*sum)
    });
    reached.collect()
}

/// Where `share` is reached, the last item where rounding leaves the sum short.
pub(crate) fn first_reaching(reached: &[f64], share: f64) -> usize {
    let at = reached.partition_point(|&sum| sum < share);
    at.min(reached.len() - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate(range: [f64; 2], step: Option<f64>) -> Result<Estimate, FormatError> {
        let question = DecisionRequestQuestion {
            range: Some(range),
            step,
            unit: Some("min".into()),
            ..Default::default()
        };
        Estimate::new("q", &question)
    }

    #[test]
    fn a_step_divides_its_range_into_at_most_128_values() {
        let values = |range, step| estimate(range, step).ok().map(|e| e.values);
        assert_eq!(values([0.0, 1.0], Some(0.25)).unwrap().len(), 5);
        assert_eq!(values([0.0, 0.3], Some(0.1)).unwrap().len(), 4);
        assert_eq!(values([-1.0, 1.0], Some(2.0)).unwrap(), [-1.0, 1.0]);
        for step in [None, Some(1.0), Some(1000.0 / 128.0)] {
            let values = values([0.0, 1000.0], step).unwrap();
            assert_eq!((values.len(), values[127]), (128, 1000.0), "{step:?}");
        }
        assert_eq!(values([0.0, 127.0], Some(1.0)).unwrap()[126], 126.0);
        let refused = [
            ([0.0, 1.0], Some(0.3)),
            ([0.0, 1.0], Some(0.0)),
            ([0.0, 1.0], Some(-0.5)),
            ([0.0, 1.0], Some(2.0)),
            ([0.0, 1.0], Some(1e300)),
            ([1.0, 1.0], None),
            ([2.0, 1.0], None),
            ([-1e308, 1e308], None),
        ];
        for (range, step) in refused {
            assert!(values(range, step).is_none(), "{range:?} by {step:?}");
        }
        let bare = DecisionRequestQuestion::default();
        assert!(Estimate::new("q", &bare).is_err());
    }

    #[test]
    fn the_prompt_names_the_range_and_how_to_answer() {
        let estimate = estimate([0.0, 1.0], Some(0.25)).ok().unwrap();
        let guard = |text: &str| text.to_uppercase();
        assert_eq!(
            estimate.ask(&[], guard),
            "\n\nEstimate from 0 to 1 MIN, in steps of 0.25. Reply with the number only."
        );
        let codes = ["0", "1", "2", "3", "4"].map(String::from);
        assert_eq!(
            estimate.ask(&codes, guard),
            "\n\nEstimate from 0 to 1 MIN on 5 equally spaced values, step 0.25: 0 is 0, 4 is 1. Reply with the code only."
        );
    }

    #[test]
    fn a_quantile_is_the_first_value_that_reaches_its_share() {
        let values = [10.0, 20.0, 30.0];
        assert_eq!(
            quantiles(&[1.0, 2.0, 1.0], &values, [0.1, 0.25, 0.26, 0.75, 0.9]),
            [10.0, 10.0, 20.0, 20.0, 30.0]
        );
        assert_eq!(quantiles(&[1.0, 0.0, 0.0], &values, [1.1]), [30.0]);
    }
}
