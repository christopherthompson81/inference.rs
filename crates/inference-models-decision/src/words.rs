//! The table of words and signs that numbers and dates are written with (`data/words.txt`).

use std::{collections::HashMap, sync::LazyLock};

use crate::writing::folded;

const TABLE: &str = include_str!("../data/words.txt");

/// How amounts in a currency are written.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Currency {
    pub code: &'static str,
    /// the separator before its decimals, where all who use it agree
    pub decimal: Option<char>,
    /// it has no smaller part, so a separator can only group
    pub whole: bool,
}

/// A word's forms are looked up without case and accents.
#[derive(Default)]
pub(crate) struct Words {
    pub scales: HashMap<String, i32>,
    /// scales whose case and accents tell them from others
    pub cased_scales: HashMap<&'static str, i32>,
    pub vague: Vec<String>,
    pub about: Vec<String>,
    pub counted: Vec<String>,
    /// each code and sign, longest first
    pub currencies: Vec<(&'static str, Currency)>,
    pub months: HashMap<String, u32>,
    /// from 1, a Monday
    pub weekdays: HashMap<String, u32>,
    pub fillers: Vec<String>,
    pub ordinals: Vec<String>,
}

pub(crate) static WORDS: LazyLock<Words> = LazyLock::new(|| {
    let mut words = Words::default();
    for line in TABLE.lines().filter(|line| !line.starts_with('#')) {
        let mut fields = line.split(' ');
        let (Some(kind), Some(key)) = (fields.next(), fields.next()) else {
            continue;
        };
        let forms = || fields.clone().map(|form| folded(&form.replace('_', " ")));
        let number = || key.parse().unwrap_or_default();
        match kind {
            "scale" => words.scales.extend(forms().map(|form| (form, number()))),
            "cased" => words
                .cased_scales
                .extend(fields.map(|form| (form, number()))),
            "vague" => words.vague.extend(forms()),
            "about" => words.about.extend(forms()),
            "counted" => words.counted.extend(forms()),
            "currency" => {
                let rule = fields.next().unwrap_or_default();
                words
                    .currencies
                    .extend(std::iter::once(key).chain(fields).map(|form| {
                        let currency = Currency {
                            code: key,
                            decimal: rule.chars().find(|c| matches!(c, '.' | ',')),
                            whole: rule.starts_with('='),
                        };
                        (form, currency)
                    }));
            }
            "month" => words
                .months
                .extend(forms().map(|form| (form, number().unsigned_abs()))),
            "weekday" => words
                .weekdays
                .extend(forms().map(|form| (form, number().unsigned_abs()))),
            "filler" => words.fillers.extend(forms()),
            "ordinal" => words.ordinals.extend(forms()),
            _ => {}
        }
    }
    words
        .currencies
        .sort_by_key(|(form, _)| std::cmp::Reverse(form.len()));
    words
});
