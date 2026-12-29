//! What number a passage writes. A writing that could mean two values is none, unless the state settles which.

use crate::{
    value::Excerpt,
    words::{Currency, WORDS},
    writing::{agreed, folded, locales, simplified, word_end},
};

const GROUP: usize = 3;
// all groups but the last of a number in lakhs and crores
const LAKH_GROUP: usize = 2;
const LAKH_CURRENCIES: [&str; 4] = ["INR", "PKR", "LKR", "NPR"];
const ARABIC_DECIMAL: char = '\u{66b}';
const ARABIC_GROUP: char = '\u{66c}';
const PERCENT: [char; 2] = ['%', '\u{66a}'];
/// What a letter attached to an amount stands for.
const LETTERS: [(&str, i32); 4] = [("k", 3), ("m", 6), ("b", 9), ("bn", 9)];
// the scales that are followed by the rest of the number, as in 3 man 5 sen
const SUMMED: [char; 9] = [
    '\u{5343}', '\u{cc9c}', '\u{4e07}', '\u{842c}', '\u{b9cc}', '\u{4ebf}', '\u{5104}', '\u{c5b5}',
    '\u{c870}',
];
// before a figure that is no decimal number, and after one that is a time of day
const NAMES_FIGURE: [&str; 15] = [
    "version", "v", "section", "chapter", "article", "figure", "fig", "table", "no", "nr", "time",
    "at", "um", "phone", "tel",
];
const NAMES_TIME: [&str; 4] = ["uhr", "h", "am", "pm"];

/// The number the passage writes, and the unit beside it, which `asked` takes the place of.
pub(crate) fn read(excerpt: &Excerpt, asked: Option<&str>) -> (Option<f64>, Option<String>) {
    let text = simplified(&excerpt.text);
    let own_unit = |unit: Option<String>| asked.map(String::from).or(unit);
    if excerpt.is_json {
        let bare = text.trim_matches(|c: char| c.is_whitespace() || c == ',');
        let number = serde_json::from_str::<f64>(bare).ok();
        return (number.filter(|n| n.is_finite()), own_unit(None));
    }
    let around = [&excerpt.before, &excerpt.after].map(|text| simplified(text));
    let written = Written::new(&text, asked).and_then(|w| w.with_neighbours(&around));
    let Some(written) = written else {
        return (None, own_unit(None));
    };
    let unit = written.unit();
    let number = written.value(excerpt, &around);
    (number, own_unit(unit))
}

/// A run of digits and the separators in it.
#[derive(Clone, Debug)]
struct Figure {
    groups: Vec<String>,
    separators: Vec<char>,
}

/// How a figure reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Whole {
        grouped_by: Option<char>,
    },
    Decimal {
        point: char,
    },
    /// its one separator could group its digits or lead its decimals
    Open(char),
    Malformed,
}

impl Figure {
    /// The figure `text` starts with, and where it ends.
    fn scan(text: &str) -> Option<(Self, usize)> {
        let is_separator =
            |c: char| matches!(c, '.' | ',' | ' ' | '\'' | ARABIC_DECIMAL | ARABIC_GROUP);
        let digits = |text: &str| {
            text.find(|c: char| !c.is_ascii_digit())
                .unwrap_or(text.len())
        };
        let mut end = digits(text);
        let mut figure = Self {
            groups: vec![text[..end].into()],
            separators: Vec::new(),
        };
        while let Some(c) = text[end..].chars().next().filter(|&c| is_separator(c)) {
            let from = end + c.len_utf8();
            let len = digits(&text[from..]);
            // a space may also set one number off from the next
            let apart = c == ' ' && (len != GROUP || figure.separators.iter().any(|&c| c != ' '));
            if len == 0 || apart {
                break;
            }
            figure.separators.push(c);
            figure.groups.push(text[from..from + len].into());
            end = from + len;
        }
        let empty = figure.groups.iter().all(String::is_empty);
        (!empty).then_some((figure, end))
    }

    fn is_grouped(groups: &[String], lakhs: bool) -> bool {
        let [first, middle @ .., last] = groups else {
            return true;
        };
        let by = |len: usize| {
            (1..=len).contains(&first.len()) && middle.iter().all(|group| group.len() == len)
        };
        last.len() == GROUP && !first.starts_with('0') && (by(GROUP) || lakhs && by(LAKH_GROUP))
    }

    fn shape(&self, lakhs: bool) -> Shape {
        let Some((&last, before)) = self.separators.split_last() else {
            return Shape::Whole { grouped_by: None };
        };
        let grouped = |groups: &[String]| Self::is_grouped(groups, lakhs);
        let whole = &self.groups[..self.groups.len() - 1];
        if before.iter().all(|&c| c == last) {
            let can_lead = matches!(last, '.' | ',' | ARABIC_DECIMAL) && before.is_empty();
            let can_group = last != ARABIC_DECIMAL && grouped(&self.groups);
            return match (can_group, can_lead) {
                (true, true) => Shape::Open(last),
                (true, false) => Shape::Whole {
                    grouped_by: Some(last),
                },
                (false, true) => Shape::Decimal { point: last },
                (false, false) => Shape::Malformed,
            };
        }
        let one_kind = before
            .iter()
            .all(|&c| c == before[0] && c != ARABIC_DECIMAL);
        match matches!(last, '.' | ',' | ARABIC_DECIMAL) && one_kind && grouped(whole) {
            true => Shape::Decimal { point: last },
            false => Shape::Malformed,
        }
    }

    /// Its value times ten to the `scale`, with `decimals` after the last separator or none.
    fn value(&self, decimals: bool, scale: i32) -> Option<f64> {
        let (whole, rest) = match self.groups.split_last() {
            Some((last, whole)) if decimals => (whole, last.as_str()),
            _ => (&self.groups[..], ""),
        };
        format!("0{}.{rest}0e{scale}", whole.concat()).parse().ok()
    }
}

/// A currency as it is written.
#[derive(Clone, Debug)]
struct Money {
    form: String,
    currency: &'static Currency,
}

/// A number as a passage writes it.
#[derive(Default)]
struct Written {
    /// each figure with its power of ten, which add up
    terms: Vec<(Figure, i32)>,
    scaled: bool,
    minus: bool,
    opens: bool,
    closes: bool,
    percent: bool,
    money: Vec<Money>,
    /// a letter attached to the number, which only counts beside money or what is counted
    letter: Option<i32>,
    /// what is counted stands after it, which lets a letter count too
    counted: bool,
}

impl Written {
    fn new(text: &str, asked: Option<&str>) -> Option<Self> {
        let mut written = Self::default();
        let digit = text.find(|c: char| c.is_ascii_digit())?;
        // ".5" has no digit before its point; "Rs.5" has none either
        let is_point = |c: char| matches!(c, '.' | ',');
        let bare = text[..digit].strip_suffix(is_point);
        let start = match bare.filter(|head| !head.ends_with(char::is_alphanumeric)) {
            Some(head) => head.len(),
            None => digit,
        };
        written.take_head(&text[..start])?;
        let (figure, len) = Figure::scan(&text[start..])?;
        written.terms.push((figure, 0));
        written.take_tail(&text[start + len..], asked)?;
        // money of two kinds is no amount
        if !written.money.is_empty() && written.currency().is_none() {
            return None;
        }
        Some(written)
    }

    /// Takes what stands before the figure; `None` for anything that is not known to leave its value as it is.
    fn take_head(&mut self, head: &str) -> Option<()> {
        let mut head = head.trim();
        while let Some(c) = head.chars().next() {
            let mut skip = c.len_utf8();
            if let Some((money, len)) = money_at(head) {
                self.money.push(money);
                skip = len;
            } else if c == '-' && !self.minus {
                self.minus = true;
            } else if c == '(' && !self.opens {
                self.opens = true;
            } else if PERCENT.contains(&c) && !self.percent {
                self.percent = true;
            } else if c != '+' {
                skip = WORDS
                    .about
                    .iter()
                    .find_map(|word| starts_with_word(head, word))?;
            }
            head = head[skip..].trim_start();
        }
        Some(())
    }

    /// Takes what stands after the figure, as [`Self::take_head`].
    fn take_tail(&mut self, tail: &str, asked: Option<&str>) -> Option<()> {
        let letters = self.take_letter(tail);
        let tail = &tail[letters..];
        let mut tail = tail.trim();
        while let Some(c) = tail.chars().next() {
            let mut skip = c.len_utf8();
            if let Some((scale, len)) = scale_at(tail).filter(|_| self.letter.is_none()) {
                self.scale(scale)?;
                skip = len;
                let rest = tail[len..].trim_start();
                if SUMMED.contains(&c) && rest.starts_with(|c: char| c.is_ascii_digit()) {
                    let (figure, len) = Figure::scan(rest)?;
                    self.terms.push((figure, 0));
                    self.scaled = false;
                    skip = tail.len() - rest.len() + len;
                }
            } else if let Some((money, len)) = money_at(tail) {
                self.money.push(money);
                skip = len;
            } else if c == ')' && !self.closes {
                self.closes = true;
            } else if PERCENT.contains(&c) && !self.percent {
                self.percent = true;
            } else if let Some(len) = asked.and_then(|unit| starts_with_word(tail, &folded(unit))) {
                self.counted = true;
                skip = len;
            } else if !matches!(tail, "." | "," | ";" | ":" | "!") {
                return None;
            }
            tail = tail[skip..].trim_start();
        }
        Some(())
    }

    /// Takes the letter that `tail` starts with, if it is one that scales; the bytes it has.
    fn take_letter(&mut self, tail: &str) -> usize {
        let word = &tail[..word_end(tail)];
        let mut known = LETTERS.iter();
        match known.find(|(letters, _)| word.eq_ignore_ascii_case(letters)) {
            Some(&(letters, scale)) => {
                self.letter = Some(scale);
                letters.len()
            }
            None => 0,
        }
    }

    /// Scales the last figure, whose size has to go down from term to term.
    fn scale(&mut self, scale: i32) -> Option<()> {
        let smaller = match self.terms.as_slice() {
            [.., (_, before), _] => scale < *before,
            _ => true,
        };
        if self.scaled || !smaller {
            return None;
        }
        self.scaled = true;
        self.terms.last_mut()?.1 = scale;
        Some(())
    }

    /// Takes in what belongs to the number but stands just outside of the passage.
    fn with_neighbours(mut self, [before, after]: &[String; 2]) -> Option<Self> {
        let is_figure = |c: char| c.is_ascii_digit();
        // a part of a longer figure
        let cut = |c: Option<char>, next: Option<char>| {
            c.is_some_and(is_figure)
                || c.is_some_and(|c| matches!(c, '.' | ',')) && next.is_some_and(is_figure)
        };
        let (mut back, mut on) = (before.chars().rev(), after.chars());
        if cut(back.next(), back.next()) || cut(on.next(), on.next()) {
            return None;
        }
        // a part of a range, a time or a fraction
        let joins = |c: char| matches!(c, '-' | ':' | '/');
        let is_whole = |(figure, _): &(Figure, i32)| figure.separators.is_empty();
        let next = after.trim_start_matches(' ').strip_prefix(joins);
        let next = next.is_some_and(|rest| rest.trim_start_matches(' ').starts_with(is_figure));
        let last = before.strip_suffix([':', '/']);
        let last = last.is_some_and(|rest| rest.ends_with(is_figure));
        if next && self.terms.iter().all(is_whole) || last {
            return None;
        }
        let first = self
            .terms
            .first()
            .and_then(|(figure, _)| figure.groups.first());
        let is_group = first.is_some_and(|group| group.len() == GROUP);
        let goes_on = after
            .strip_prefix(' ')
            .is_some_and(|rest| rest.find(|c| !is_figure(c)).unwrap_or(rest.len()) == GROUP);
        if is_group && before.ends_with(' ') && before.trim_end().ends_with(is_figure) || goes_on {
            return None;
        }
        let mut ahead = after.trim_start_matches(' ');
        if self.is_bare() {
            ahead = after[self.take_letter(after)..].trim_start_matches(' ');
        }
        if self.is_bare()
            && let Some((scale, len)) = scale_at(ahead)
        {
            self.scale(scale)?;
            ahead = ahead[len..].trim_start_matches(' ');
        } else if self.is_bare() && is_vague(&ahead[..word_end(ahead)]) {
            return None;
        }
        if self.money.is_empty() && !self.percent {
            let after = money_at(ahead)
                .filter(|(_, len)| !ahead[*len..].trim_start_matches(' ').starts_with(is_figure));
            self.percent = ahead.starts_with(PERCENT);
            self.money.extend(after.map(|(money, _)| money));
        }
        let mut behind = before.as_str();
        if self.money.is_empty()
            && !self.percent
            && let Some(money) = money_before(behind.trim_end_matches(' '))
        {
            behind = behind.trim_end_matches(' ');
            behind = &behind[..behind.len() - money.form.len()];
            self.money.push(money);
        }
        let sign = behind.trim_end_matches(' ');
        if let Some(head) = sign.strip_suffix('-').filter(|_| !self.minus) {
            let apart = sign.len() < behind.len();
            let head = head.trim_end_matches(' ');
            match head.chars().next_back() {
                // a range, or a sign that may be a dash
                Some(c) if is_figure(c) || apart && matches!(c, ':' | '=') => return None,
                Some(c) if apart || c == '-' => {}
                Some(c) if c.is_alphanumeric() && sign.len() == head.len() + 1 => {}
                None if apart => {}
                _ => self.minus = true,
            }
        }
        // an amount in brackets may be a negative one, or be given in passing
        let lone = |text: &str| {
            let text = text.trim_matches([' ', '-']);
            text.is_empty() || money_at(text).is_some_and(|(_, len)| len == text.len())
        };
        let opened = before.rfind('(').is_some_and(|at| lone(&before[at + 1..]));
        let closed = after.find(')').is_some_and(|at| lone(&after[..at]));
        let in_passing = opened && closed && self.is_amount();
        if self.opens != self.closes || self.opens && self.minus || in_passing {
            return None;
        }
        self.minus |= self.opens;
        // set apart, a letter is a unit as well as a scale
        let word = &ahead[..word_end(ahead)];
        let is_letter = LETTERS
            .iter()
            .any(|(own, _)| word.eq_ignore_ascii_case(own));
        if !self.scaled
            && self.letter.is_none()
            && is_letter
            && (word != "m" || !self.money.is_empty())
        {
            return None;
        }
        self.counted |= WORDS
            .counted
            .iter()
            .any(|word| starts_with_word(ahead, word).is_some());
        (self.letter.is_none() || self.counted || !self.money.is_empty()).then_some(self)
    }

    /// Nothing that scales is known to follow the figure, or could not.
    fn is_bare(&self) -> bool {
        !self.scaled && self.letter.is_none() && !self.percent && self.closes == self.opens
    }

    /// It has a currency or cents.
    fn is_amount(&self) -> bool {
        const CENTS: usize = 2;
        let cents = |(figure, _): &(Figure, i32)| {
            matches!(figure.shape(true), Shape::Decimal { .. })
                && figure.groups.last().is_some_and(|last| last.len() == CENTS)
        };
        !self.money.is_empty() || self.terms.iter().any(cents)
    }

    fn currency(&self) -> Option<&Money> {
        let (first, rest) = self.money.split_first()?;
        let same = |other: &Money| other.currency.code == first.currency.code;
        rest.iter().all(same).then_some(first)
    }

    fn unit(&self) -> Option<String> {
        match (self.percent, self.currency()) {
            (true, None) => Some(PERCENT[0].to_string()),
            (false, Some(money)) => Some(money.form.clone()),
            _ => None,
        }
    }

    fn value(&self, excerpt: &Excerpt, around: &[String; 2]) -> Option<f64> {
        let mut evidence = None;
        let mut total = 0.0;
        let own = self.currency().map(|money| money.currency);
        for (figure, scale) in &self.terms {
            let scale = scale + self.letter.unwrap_or_default();
            let mut lakhs = own.is_some_and(|own| LAKH_CURRENCIES.contains(&own.code));
            if figure.shape(lakhs) == Shape::Malformed && own.is_none() {
                let evidence = evidence.get_or_insert_with(|| Evidence::new(excerpt, around));
                lakhs = evidence.in_lakhs();
            }
            let decimals = match figure.shape(lakhs) {
                Shape::Malformed => return None,
                Shape::Whole { .. } => false,
                Shape::Decimal { .. } => true,
                Shape::Open(separator) => {
                    let evidence = evidence.get_or_insert_with(|| Evidence::new(excerpt, around));
                    evidence.leads_decimals(separator, own, scale != 0)?
                }
            };
            total += figure.value(decimals, scale)?;
        }
        let total = if self.minus { -total } else { total };
        total.is_finite().then_some(total)
    }
}

/// `word`, which is folded, where `text` starts with it; the bytes it takes.
fn starts_with_word(text: &str, word: &str) -> Option<usize> {
    let mut len = 0;
    for part in word.split(' ') {
        let rest = &text[len..];
        let blank = rest.len() - rest.trim_start_matches(' ').len();
        let rest = &rest[blank..];
        let mut end = word_end(rest);
        if end == 0 || part.ends_with('.') && rest[end..].starts_with('.') {
            end += rest[end..].chars().next().map_or(0, char::len_utf8);
        }
        if folded(&rest[..end]) != part {
            return None;
        }
        len += blank + end;
    }
    (len > 0).then_some(len)
}

/// The power of ten that `text` starts with as a word, and the bytes it takes, a full stop with it.
fn scale_at(text: &str) -> Option<(i32, usize)> {
    let mut end = word_end(text);
    let mut scale = scale_of(&text[..end]);
    if let Some(next) = text[end..].strip_prefix(' ') {
        let both = end + 1 + word_end(next);
        if let Some(&two) = WORDS.scales.get(&folded(&text[..both])) {
            (scale, end) = (Some(two), both);
        }
    }
    let c = text.chars().next()?;
    // these are not set off from what follows them
    if scale.is_none() && SUMMED.contains(&c) {
        end = c.len_utf8();
        scale = scale_of(&text[..end]);
    }
    let stop = usize::from(text[end..].starts_with('.'));
    scale.map(|scale| (scale, end + stop))
}

/// Whether `word` changes the number before it in a way that is not sure.
fn is_vague(word: &str) -> bool {
    let lower = word.to_lowercase();
    WORDS.vague.contains(&folded(word))
        || lower != word && WORDS.cased_scales.contains_key(lower.as_str())
}

fn scale_of(word: &str) -> Option<i32> {
    let cased = WORDS.cased_scales.get(word);
    cased.or_else(|| WORDS.scales.get(&folded(word))).copied()
}

/// The currency `text` starts with, and the bytes it takes.
fn money_at(text: &str) -> Option<(Money, usize)> {
    let is_set_off = |form: &str| {
        !form.ends_with(char::is_alphabetic)
            || !form.is_ascii() && form.chars().count() == 1
            || !text[form.len()..].starts_with(char::is_alphabetic)
    };
    let mut forms = WORDS.currencies.iter();
    let (form, currency) = forms.find(|(form, _)| text.starts_with(form) && is_set_off(form))?;
    let money = Money {
        form: form.to_string(),
        currency,
    };
    Some((money, form.len()))
}

/// The currency `text` ends with, unless a figure stands before it that it could belong to.
fn money_before(text: &str) -> Option<Money> {
    let mut forms = WORDS.currencies.iter();
    let (form, currency) = forms.find(|(form, _)| {
        text.strip_suffix(form).is_some_and(|rest| {
            let set_off =
                !form.starts_with(char::is_alphabetic) || !rest.ends_with(char::is_alphanumeric);
            set_off
                && !rest
                    .trim_end_matches(' ')
                    .ends_with(|c: char| c.is_ascii_digit())
        })
    })?;
    Some(Money {
        form: form.to_string(),
        currency,
    })
}

/// What the state shows of how it writes numbers.
struct Evidence {
    texts: Vec<String>,
}

impl Evidence {
    fn new(excerpt: &Excerpt, around: &[String; 2]) -> Self {
        let others = excerpt.others.iter().map(|text| simplified(text));
        Self {
            texts: around.iter().cloned().chain(others).collect(),
        }
    }

    /// Whether three digits after `separator` are decimals, rather than a group: by the currency written with the number,
    /// else the state's other numbers, else its currencies, else a locale it names. Signs of both settle nothing.
    fn leads_decimals(
        &self,
        separator: char,
        own: Option<&Currency>,
        scaled: bool,
    ) -> Option<bool> {
        let shown = || agreed(self.texts.iter().flat_map(|text| shown_points(text)));
        let named = || {
            let locales = self.texts.iter().flat_map(|text| locales(text));
            agreed(locales.filter_map(|locale| locale.decimal))
        };
        if own.is_some_and(|own| own.whole && !scaled) {
            return Some(false);
        }
        if let Some(point) = own.and_then(|own| own.decimal) {
            if point != separator || scaled {
                return Some(point == separator);
            }
            // an amount has no third decimal, so its currency speaks for neither
            let point = shown().ok()?.or(named().ok()?)?;
            return (point == separator).then_some(true);
        }
        if let Some(point) = shown().ok()? {
            return Some(point == separator);
        }
        if own.is_none() {
            let currencies = self.texts.iter().flat_map(|text| currencies(text));
            let currencies = currencies.collect::<Vec<_>>();
            if !scaled && !currencies.is_empty() && currencies.iter().all(|own| own.whole) {
                return Some(false);
            }
            let points = currencies.iter().filter_map(|currency| currency.decimal);
            if let Some(point) = agreed(points).ok()? {
                return Some(point == separator);
            }
        }
        Some(named().ok()?? == separator)
    }

    fn in_lakhs(&self) -> bool {
        let mut currencies = self.texts.iter().flat_map(|text| currencies(text));
        currencies.any(|currency| LAKH_CURRENCIES.contains(&currency.code))
    }
}

/// The currencies in `text`.
fn currencies(text: &str) -> impl Iterator<Item = &'static Currency> {
    let starts = text
        .char_indices()
        .filter(move |&(at, c)| !c.is_alphabetic() || !text[..at].ends_with(char::is_alphabetic));
    starts.filter_map(move |(at, _)| money_at(&text[at..]).map(|(money, _)| money.currency))
}

/// The decimal separator of each number in `text` that can be read in one way only.
fn shown_points(text: &str) -> Vec<char> {
    let mut shown = Vec::new();
    let mut from = 0;
    while let Some(start) = text[from..].find(|c: char| c.is_ascii_digit()) {
        let start = from + start;
        let Some((figure, len)) = Figure::scan(&text[start..]) else {
            break;
        };
        let (before, after) = (&text[..start], &text[start + len..]);
        from = start + len;
        if stands_alone(before, &figure, after) {
            shown.extend(match figure.shape(true) {
                Shape::Decimal {
                    point: ARABIC_DECIMAL,
                } => None,
                Shape::Decimal { point } => Some(point),
                Shape::Whole {
                    grouped_by: Some('.'),
                } => Some(','),
                Shape::Whole {
                    grouped_by: Some(','),
                } => Some('.'),
                _ => None,
            });
        }
    }
    shown
}

/// The figure is a number, not a part of a date, a time, a version or a name.
fn stands_alone(before: &str, figure: &Figure, after: &str) -> bool {
    const DAYS: std::ops::RangeInclusive<u32> = 1..=31;
    const MONTHS: std::ops::RangeInclusive<u32> = 1..=12;
    let mut back = before.chars().rev();
    let joined = match back.next() {
        Some('-') => back.next().is_some_and(char::is_alphanumeric),
        Some(c) => c.is_alphanumeric() || matches!(c, '/' | ':' | '.' | ',' | '_' | '#'),
        None => false,
    };
    let mut on = after.chars();
    let goes_on = on
        .next()
        .is_some_and(|c| matches!(c, '/' | ':' | '-' | '_'))
        && on.next().is_some_and(char::is_alphanumeric);
    let number = |group: &String| group.parse::<u32>().ok();
    let is_day = match figure.groups.as_slice() {
        [day, month] => {
            (day.starts_with('0') && day.len() > 1 || month.len() == 2 && after.starts_with('.'))
                && number(day).is_some_and(|day| DAYS.contains(&day))
                && number(month).is_some_and(|month| MONTHS.contains(&month))
        }
        _ => false,
    };
    let word_before = before.trim_end_matches([' ', '.']);
    let last_word = word_before.rsplit(|c: char| !c.is_alphabetic()).next();
    let next = after.trim_start_matches(' ');
    let next_word = folded(&next[..word_end(next)]);
    let named = last_word.is_some_and(|word| NAMES_FIGURE.contains(&folded(word).as_str()));
    !(joined || goes_on || is_day || named || NAMES_TIME.contains(&next_word.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::tests::marked;

    fn number(state: &str) -> Option<f64> {
        read(&marked(state), None).0
    }

    /// Lines of `writing => value`, `none` for no value.
    fn check(cases: &str) {
        let cases = cases.lines().map(str::trim).filter(|line| !line.is_empty());
        let wrong = cases.filter_map(|case| {
            let (state, value) = case.split_once(" => ").expect("a case");
            let state = match state.contains("[[") {
                true => state.to_string(),
                false => format!("Amount: [[{state}]]"),
            };
            let read = number(&state);
            (read != value.parse().ok()).then(|| format!("{state}: {read:?}, not {value}"))
        });
        let wrong = wrong.collect::<Vec<_>>();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn reads_digits_signs_and_separators() {
        check(
            "12 => 12
            007 => 7
            0.125 => 0.125
            .5 => 0.5
            -5 => -5
            \u{2212}5 => -5
            (5) => -5
            (5 => none
            12% => 12
            \u{967}\u{968} => 12
            \u{661}\u{662}\u{66b}\u{665} => 12.5
            1 250 => 1250
            1'250 => 1250
            1,250.50 => 1250.5
            1.250,50 => 1250.5
            1.234.567 => 1234567
            12,5 => 12.5
            1,2345 => 1.2345
            1,250 => none
            1.250 => none
            1,23,456 => none
            12 34 => none
            1.2.3 => none
            10-12 => none
            12:30 => none
            3/4 => none
            1e5 => none
            12 kg => none
            about 12 => 12",
        );
    }

    #[test]
    fn reads_scales_and_money() {
        check(
            "1.5 million => 1500000
            1,5 Mio. => 1500000
            2 billion => 2000000000
            2 Billion => none
            2 milliards => 2000000000
            3\u{4e07} => 30000
            3\u{4e07}5\u{5343} => 35000
            2 dozen => none
            [[2]] dozen => none
            [[2]] Billion => none
            [[2]] billion => 2000000000
            1 [[250.5]] => none
            [[1]] 250 => none
            -$[[5]] => -5
            Change: - [[5.5]] => none
            Change: - EUR [[5.5]] => none
            [[$5]] million => 5000000
            [[$5]]k => 5000
            Change: -[[5.5]] => -5.5
            Lamps - [[5]] => 5
            10-[[12]] => none
            [[10]] - 12 => none
            [[10]]:30 => none
            [[3]]/4 => none
            Score [[3.25]]/5 => 3.25
            Loss (EUR [[5.50]]) => none
            $[[62]] m => none
            [[62]] bn => none
            [[62]] m => 62
            2bn => none
            $2bn => 2000000000
            5k EUR => 5000
            $1,250 => 1250
            \u{20ac}1,250 => none
            1,250 CHF => none
            \u{a5}1.250 => 1250
            Reach: [[3.5M]] views => 3500000
            Reach: [[3.5M]] => none
            1.250 PLN => 1250
            $1.250 => none
            $1.250 million => 1250000
            1.250 million => none
            [[1.250]]\u{4e07}\u{5186} => 12500
            Rp 12.500 => 12500
            Rs. 1,23,456 => 123456
            $5 EUR => none",
        );
    }

    #[test]
    fn the_state_settles_a_separator() {
        check(
            "Total [[1,250]], tax 12.50 => 1250
            Total [[1,250]], tax 12,50 => 1.25
            Total [[1,250]], tax 12,50 and 13.50 => none
            Total [[1.250]], fee 3 EUR => none
            Total [[1.250]], fee 3 PLN => 1250
            Total [[1,250]], fee 300 JPY => 1250
            Total [[$1.250]], tax 12.50 => 1.25
            Total [[$1.250]], tax 12,50 => none
            Total [[1.250]] (locale de-DE) => 1250
            Total [[1.250]] (locale en_US) => 1.25
            Total [[1.250]] (lang: de) => 1250
            Total [[1.250]] (locale de-CH) => none
            Total [[1.250]] on 03.04.2026 at 10.30 Uhr => none",
        );
    }

    #[test]
    fn the_unit_is_the_questions_or_beside_the_number() {
        let unit = |state: &str, asked| read(&marked(state), asked).1;
        assert_eq!(unit("Paid [[$12]]", None).as_deref(), Some("$"));
        assert_eq!(unit("Paid [[12]] EUR", None).as_deref(), Some("EUR"));
        assert_eq!(unit("Grew [[12%]]", None).as_deref(), Some("%"));
        assert_eq!(unit("Paid [[12]] in all", None), None);
        assert_eq!(unit("Weighs [[12 kg]]", Some("kg")).as_deref(), Some("kg"));
        assert_eq!(read(&marked("Weighs [[12 kg]]"), Some("kg")).0, Some(12.0));
        assert_eq!(read(&marked("Sold [[2m tins]]"), Some("tins")).0, Some(2e6));
    }
}
