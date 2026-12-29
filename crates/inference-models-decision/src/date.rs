//! What date a passage writes, as ISO 8601 has it. A writing that could mean two dates is none, unless the state settles
//! which.

use std::ops::RangeInclusive;

use crate::{
    value::Excerpt,
    words::WORDS,
    writing::{agreed, folded, locales, simplified, word_end},
};

const YEAR_DIGITS: usize = 4;
const SHORT_DIGITS: RangeInclusive<usize> = 1..=2;
const COMPACT_DIGITS: usize = 8;
const CENTURY: u32 = 100;
const MONTHS: RangeInclusive<u32> = 1..=12;
// Thailand's calendar counts from this many years before, so its years are past any that is meant otherwise
const BUDDHIST_YEARS: u32 = 543;
const FIRST_BUDDHIST_YEAR: u32 = 2400;
const THAI: RangeInclusive<char> = '\u{e01}'..='\u{e5b}';
const BUDDHIST_ERA: &str = "\u{e1e}.\u{e28}.";
/// What follows a number to say which part of the date it is.
const MARKS: [(char, Part); 8] = [
    ('\u{5e74}', Part::Year),
    ('\u{b144}', Part::Year),
    ('\u{6708}', Part::Month),
    ('\u{c6d4}', Part::Month),
    ('\u{65e5}', Part::Day),
    ('\u{53f7}', Part::Day),
    ('\u{865f}', Part::Day),
    ('\u{c77c}', Part::Day),
];
/// Vietnamese says it ahead of the number.
const LEADS: [(&str, Part); 4] = [
    ("ngay", Part::Day),
    ("thang", Part::Month),
    ("thg", Part::Month),
    ("nam", Part::Year),
];
// the most words a date is looked for in as evidence
const MOST_WORDS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Year,
    Month,
    Day,
}

/// The date the passage writes.
pub(crate) fn read(excerpt: &Excerpt) -> Option<String> {
    let text = simplified(&excerpt.text);
    let around = [&excerpt.before, &excerpt.after].map(|text| simplified(text));
    let is_figure = |c: char| c.is_ascii_digit();
    // a part of a longer figure
    if around[0].ends_with(is_figure) || around[1].starts_with(is_figure) {
        return None;
    }
    let evidence = || {
        let others = excerpt.others.iter().map(|text| simplified(text));
        around.iter().cloned().chain(others).collect::<Vec<_>>()
    };
    Written::new(&text)?.settled(&evidence)?.iso()
}

/// A year as written; one of two digits leaves its century out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Year {
    Full(u32),
    Short(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Written {
    Date {
        year: Year,
        month: u32,
        day: u32,
    },
    /// two numbers and a year, with nothing to tell the day from the month
    Figures {
        year: Year,
        first: u32,
        second: u32,
        /// or the first is a year of two digits, the second the month and `year` the day
        reversible: bool,
    },
}

/// What a date is made of.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Token {
    Number { digits: String, part: Option<Part> },
    Month(u32),
    Separator(char),
}

impl Written {
    fn new(text: &str) -> Option<Self> {
        let has_era = text.contains(BUDDHIST_ERA);
        let is_thai = text.contains(|c| THAI.contains(&c));
        let tokens = tokens(without_time(text)?.trim())?;
        let mut numbers = Vec::new();
        let mut months = Vec::new();
        let mut separators = Vec::new();
        for token in &tokens {
            match token {
                Token::Number { digits, part } => numbers.push((digits.as_str(), *part)),
                Token::Month(month) => months.push((numbers.len(), *month)),
                Token::Separator(c) => separators.push(*c),
            }
        }
        let value = |digits: &str| digits.parse::<u32>().ok();
        let short = |digits: &str| {
            let fits = SHORT_DIGITS.contains(&digits.len());
            fits.then(|| value(digits)).flatten()
        };
        let year = |digits: &str| match digits.len() {
            YEAR_DIGITS => {
                let year = value(digits)?;
                let is_buddhist = has_era || is_thai && year >= FIRST_BUDDHIST_YEAR;
                let years = if is_buddhist { BUDDHIST_YEARS } else { 0 };
                year.checked_sub(years).map(Year::Full)
            }
            2 => value(digits).map(Year::Short),
            _ => None,
        };
        if numbers.iter().any(|(_, part)| part.is_some()) {
            let marked = |wanted: Part| {
                let mut of = numbers.iter().filter(|(_, part)| *part == Some(wanted));
                of.next()
                    .map(|(digits, _)| *digits)
                    .filter(|_| of.next().is_none())
            };
            // "3 thang 4 2026" leaves two of them out
            let bare = numbers
                .iter()
                .filter(|(_, part)| part.is_none())
                .map(|(digits, _)| *digits);
            let (years, days): (Vec<_>, Vec<_>) =
                bare.partition(|digits| digits.len() == YEAR_DIGITS);
            let or_bare = |marked: Option<&'_ str>, bare: &[&str]| match (marked, bare) {
                (Some(marked), []) => Some(marked.to_string()),
                (None, [bare]) => Some(bare.to_string()),
                _ => None,
            };
            if !months.is_empty() {
                return None;
            }
            return Some(Self::Date {
                year: year(&or_bare(marked(Part::Year), &years)?)?,
                month: short(marked(Part::Month)?)?,
                day: short(&or_bare(marked(Part::Day), &days)?)?,
            });
        }
        let numbers = numbers
            .iter()
            .map(|(digits, _)| *digits)
            .collect::<Vec<_>>();
        match (months.as_slice(), numbers.as_slice()) {
            (&[(before, month)], &[first, second]) => {
                let (year, day) = match (first.len(), second.len()) {
                    (YEAR_DIGITS, _) => (year(first)?, short(second)?),
                    // the year is last, and a day between two years of two digits is anyone's guess
                    _ if before < 2 => (year(second)?, short(first)?),
                    _ => return None,
                };
                Some(Self::Date { year, month, day })
            }
            ([], &[digits]) if digits.len() == COMPACT_DIGITS && separators.is_empty() => {
                Some(Self::Date {
                    year: Year::Full(value(&digits[..YEAR_DIGITS])?),
                    month: value(&digits[YEAR_DIGITS..YEAR_DIGITS + 2])?,
                    day: value(&digits[YEAR_DIGITS + 2..])?,
                })
            }
            ([], &[first, second, third]) => {
                let alike = separators.windows(2).all(|pair| pair[0] == pair[1]);
                if !alike || separators.len() < 2 || separators[0] == ',' {
                    return None;
                }
                match first.len() {
                    YEAR_DIGITS => Some(Self::Date {
                        year: year(first)?,
                        month: short(second)?,
                        day: short(third)?,
                    }),
                    _ => {
                        let days = 1..=31;
                        Some(Self::Figures {
                            year: year(third)?,
                            first: short(first)?,
                            second: short(second)?,
                            reversible: separators[0] == '-'
                                && first.len() == third.len()
                                && MONTHS.contains(&short(second)?)
                                && days.contains(&value(third)?),
                        })
                    }
                }
            }
            _ => None,
        }
    }

    /// Whether the day comes first in these figures, where only one way makes a date or both make the same.
    fn day_first(&self) -> Option<bool> {
        let Self::Figures { first, second, .. } = *self else {
            return None;
        };
        match (MONTHS.contains(&first), MONTHS.contains(&second)) {
            (false, true) => Some(true),
            (true, false) => Some(false),
            _ => None,
        }
    }

    /// The date with what the `evidence` settles filled in.
    fn settled(self, evidence: &dyn Fn() -> Vec<String>) -> Option<Date> {
        let order = |first: u32, second: u32, day_first: bool| match day_first {
            true => (second, first),
            false => (first, second),
        };
        let (year, (month, day)) = match self {
            Self::Date { year, month, day } => (year, (month, day)),
            Self::Figures {
                year,
                first,
                second,
                reversible,
            } => {
                let texts = evidence();
                let evidence = Evidence::new(&texts);
                let is_short = matches!(year, Year::Short(_));
                let day_first = match (self.day_first(), evidence.stated()) {
                    (_, Ok(None)) if reversible => evidence.shown()?,
                    _ if first == second => true,
                    // it is not written the way the state says it is
                    (Some(only), Ok(Some(stated))) if only != stated => return None,
                    (Some(only), _) if is_short && evidence.shown() == Some(!only) => return None,
                    (Some(only), _) => only,
                    (None, Ok(Some(stated))) => stated,
                    (None, Ok(None)) => evidence.shown()?,
                    (None, Err(())) => return None,
                };
                (year, order(first, second, day_first))
            }
        };
        let year = match year {
            Year::Full(year) => year,
            Year::Short(year) => Evidence::new(&evidence()).century()? * CENTURY + year,
        };
        Some(Date { year, month, day })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Date {
    year: u32,
    month: u32,
    day: u32,
}

impl Date {
    fn is_real(&self) -> bool {
        let leap = self.year.is_multiple_of(4)
            && (!self.year.is_multiple_of(100) || self.year.is_multiple_of(400));
        let days = match self.month {
            2 if leap => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        self.year > 0 && MONTHS.contains(&self.month) && (1..=days).contains(&self.day)
    }

    fn iso(&self) -> Option<String> {
        let Self { year, month, day } = self;
        self.is_real()
            .then(|| format!("{year:04}-{month:02}-{day:02}"))
    }
}

/// The parts of `text`; `None` when it holds anything else.
fn tokens(text: &str) -> Option<Vec<Token>> {
    let mut tokens: Vec<Token> = Vec::new();
    let mut lead = None;
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let mut skip = c.len_utf8();
        if c.is_ascii_digit() {
            skip = rest
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(rest.len());
            tokens.push(Token::Number {
                digits: rest[..skip].to_string(),
                part: lead.take(),
            });
        } else if let Some(&(_, mark)) = MARKS.iter().find(|(own, _)| *own == c)
            && let Some(Token::Number { part, .. }) = tokens.last_mut()
            && part.is_none()
        {
            *part = Some(mark);
        } else if c == ' ' || c == '\n' {
        } else if let Some((word, len)) = known_word(rest) {
            skip = len;
            match word {
                Word::Month(month) => tokens.push(Token::Month(month)),
                Word::Lead(part) => lead = Some(part),
                // only right after its number
                Word::Ordinal if !matches!(tokens.last(), Some(Token::Number { .. })) => {
                    return None;
                }
                Word::Ordinal | Word::Filler => {}
            }
        } else if matches!(c, '/' | '-' | '.' | ',') {
            tokens.push(Token::Separator(c));
        } else if !matches!(c, '\'' | '(' | ')') {
            return None;
        }
        rest = &rest[skip..];
    }
    // a full stop or a comma that ends the passage
    while let Some(Token::Separator('.' | ',')) = tokens.last() {
        tokens.pop();
    }
    Some(tokens)
}

enum Word {
    Month(u32),
    Lead(Part),
    Ordinal,
    Filler,
}

/// The word of a date `text` starts with, and the bytes it takes, with a full stop that shortens it.
fn known_word(text: &str) -> Option<(Word, usize)> {
    // Thai's short months have a full stop inside, and some names have two words
    let one = word_end(text);
    let more = text[one..]
        .find([' ', ','])
        .map_or(text.len(), |at| one + at);
    let two = text[one..]
        .strip_prefix([' ', '-'])
        .map(|next| one + 1 + word_end(next));
    let ends = two.into_iter().chain([more, one]).filter(|&end| end > 0);
    for end in ends {
        let word = folded(&text[..end]);
        let stop = usize::from(text[end..].starts_with('.'));
        let found = if let Some(&month) = WORDS.months.get(&word) {
            Word::Month(month)
        } else if let Some((_, part)) = LEADS.iter().find(|(lead, _)| *lead == word) {
            Word::Lead(*part)
        } else if WORDS.ordinals.contains(&word) {
            Word::Ordinal
        } else if WORDS.weekdays.contains_key(&word) || WORDS.fillers.contains(&word) {
            Word::Filler
        } else {
            continue;
        };
        return Some((found, end + stop));
    }
    None
}

/// `text` with a time of day taken out, its fraction and its UTC offset with it; `None` when it is no time.
fn without_time(text: &str) -> Option<String> {
    let Some(colon) = text.find(':') else {
        return Some(text.to_string());
    };
    let is_digit = |c: char| c.is_ascii_digit();
    let head = text[..colon].trim_end_matches(is_digit);
    let hour = &text[head.len()..colon];
    let number = |digits: &str| digits.parse::<u32>().ok();
    let field = |text: &str| {
        let len = text.find(|c| !is_digit(c)).unwrap_or(text.len());
        (len == 2).then(|| number(&text[..len])).flatten()
    };
    let mut rest = &text[colon + 1..];
    let mut is_time = SHORT_DIGITS.contains(&hour.len())
        && number(hour).is_some_and(|hour| hour < 24)
        && field(rest).is_some_and(|minute| minute < 60);
    if !is_time {
        return None;
    }
    rest = &rest[2..];
    if let Some(seconds) = rest.strip_prefix(':') {
        is_time = field(seconds).is_some_and(|second| second <= 60);
        if !is_time {
            return None;
        }
        rest = &seconds[2..];
        let fraction = rest
            .strip_prefix(['.', ','])
            .filter(|rest| rest.starts_with(is_digit));
        rest = fraction.map_or(rest, |fraction| fraction.trim_start_matches(is_digit));
    }
    let tail = rest.trim_start();
    // a half of the day, then a zone, as letters or as an offset
    let half = tail
        .get(..2)
        .filter(|half| ["am", "pm"].contains(&folded(half).as_str()));
    let mut tail = tail[half.map_or(0, str::len)..].trim_start();
    let zone = word_end(tail);
    if (1..=5).contains(&zone) && tail[..zone].chars().all(|c| c.is_ascii_uppercase()) {
        tail = &tail[zone..];
    }
    if let Some(offset) = tail.strip_prefix(['+', '-']) {
        tail = offset.trim_start_matches(|c: char| is_digit(c) || c == ':');
    }
    let head = head.strip_suffix('T').unwrap_or(head);
    let head = head.trim_end().trim_end_matches(',');
    Some(format!("{head} {}", tail.trim_start_matches([',', ' '])))
}

/// What the state shows of how it writes dates.
struct Evidence<'a> {
    texts: &'a [String],
}

impl<'a> Evidence<'a> {
    fn new(texts: &'a [String]) -> Self {
        Self { texts }
    }

    /// Whether the state says that the day comes before the month: by a format it spells out, else a locale it names.
    fn stated(&self) -> Result<Option<bool>, ()> {
        let formats = self.texts.iter().flat_map(|text| formats(text));
        if let Some(day_first) = agreed(formats)? {
            return Ok(Some(day_first));
        }
        let locales = self.texts.iter().flat_map(|text| locales(text));
        agreed(locales.filter_map(|locale| locale.day_first))
    }

    /// Whether the state's other dates have the day before the month.
    fn shown(&self) -> Option<bool> {
        agreed(self.dates().iter().filter_map(Written::day_first)).ok()?
    }

    /// The century of the state's full dates.
    fn century(&self) -> Option<u32> {
        let dates = self.dates();
        let years = dates.iter().filter_map(|date| match date {
            Written::Date { year, .. } | Written::Figures { year, .. } => match year {
                Year::Full(year) => Some(year / CENTURY),
                Year::Short(_) => None,
            },
        });
        agreed(years).ok()?
    }

    /// The dates in the state, each the longest one that starts at its word.
    fn dates(&self) -> Vec<Written> {
        let mut dates = Vec::new();
        let is_edge = |c: char| !c.is_alphanumeric();
        for line in self.texts.iter().flat_map(|text| text.lines()) {
            let words = line
                .split(' ')
                .filter(|word| !word.is_empty())
                .collect::<Vec<_>>();
            let mut at = 0;
            while at < words.len() {
                let most = MOST_WORDS.min(words.len() - at);
                let found = (1..=most).rev().find_map(|len| {
                    let text = words[at..at + len].join(" ");
                    Some((Written::new(text.trim_matches(is_edge))?, len))
                });
                at += found.map_or(1, |(_, len)| len);
                dates.extend(found.map(|(date, _)| date));
            }
        }
        dates
    }
}

/// The orders of day and month that formats such as `dd/mm/yyyy` or `month/day/year` in `text` say.
fn formats(text: &str) -> Vec<bool> {
    // French days and German years start with the same letter
    const FRENCH_YEAR: &str = "aa";
    let part = |piece: &str, is_french: bool| {
        let piece = folded(piece);
        let first = piece.chars().next()?;
        let is_letter =
            piece.len() <= YEAR_DIGITS * first.len_utf8() && piece.chars().all(|c| c == first);
        match piece.as_str() {
            "day" => Some(Part::Day),
            "month" => Some(Part::Month),
            "year" => Some(Part::Year),
            _ if !is_letter => None,
            "jj" if is_french => Some(Part::Day),
            // the month is an m wherever Latin or Cyrillic letters are used
            _ if matches!(first, 'm' | '\u{43c}') => Some(Part::Month),
            _ if matches!(first, 'd' | 't' | 'g' | '\u{434}') && piece.chars().count() <= 2 => {
                Some(Part::Day)
            }
            _ if piece.chars().count() >= 2 => Some(Part::Year),
            _ => None,
        }
    };
    let is_part = |c: char| c.is_alphabetic() || matches!(c, '/' | '-' | '.');
    let orders = text.split(|c| !is_part(c)).filter_map(|word| {
        let word = word.trim_matches(|c: char| !c.is_alphabetic());
        let separator = word.find(|c: char| !c.is_alphabetic())?;
        let separator = word[separator..].chars().next()?;
        let is_french = folded(word).contains(FRENCH_YEAR);
        let parts = word
            .split(separator)
            .map(|piece| part(piece, is_french))
            .collect::<Option<Vec<_>>>()?;
        match parts.as_slice() {
            [Part::Day, Part::Month, Part::Year] | [Part::Year, Part::Day, Part::Month] => {
                Some(true)
            }
            [Part::Month, Part::Day, Part::Year] => Some(false),
            _ => None,
        }
    });
    orders.collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::tests::marked;

    /// Lines of `writing => date`, `none` for no date.
    fn check(cases: &str) {
        let cases = cases.lines().map(str::trim).filter(|line| !line.is_empty());
        let wrong = cases.filter_map(|case| {
            let (state, date) = case.split_once(" => ").expect("a case");
            let state = match state.contains("[[") {
                true => state.to_string(),
                false => format!("Due: [[{state}]]"),
            };
            let read = read(&marked(&state));
            let read = read.as_deref().unwrap_or("none");
            (read != date).then(|| format!("{state}: {read}, not {date}"))
        });
        let wrong = wrong.collect::<Vec<_>>();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn reads_dates_that_mean_one_day() {
        check(
            "2026-04-03 => 2026-04-03
            2026/4/3 => 2026-04-03
            20260403 => 2026-04-03
            2026-04-03T12:30:00.123+02:00 => 2026-04-03
            2026-04-03 9:30 pm => 2026-04-03
            13/04/2026 => 2026-04-13
            04/13/2026 => 2026-04-13
            04.04.2026 => 2026-04-04
            3 April 2026 => 2026-04-03
            April 3rd, 2026 => 2026-04-03
            Friday, 3 Apr. 2026 => 2026-04-03
            3 de abril de 2026 => 2026-04-03
            1er avril 2026 => 2026-04-01
            3. M\u{e4}rz 2026 => 2026-03-03
            2026\u{5e74}4\u{6708}3\u{65e5} => 2026-04-03
            ng\u{e0}y 3 th\u{e1}ng 4 n\u{103}m 2026 => 2026-04-03
            29/02/2028 => 2028-02-29
            29/02/2027 => none
            31 April 2026 => none
            03/04/2026 => none
            13/04/26 => none
            April 2026 => none
            3 April => none
            1/2/3/2026 => none",
        );
    }

    #[test]
    fn the_state_settles_the_order_and_the_century() {
        check(
            "[[03/04/2026]] (dd/mm/yyyy) => 2026-04-03
            [[03/04/2026]] (MM/DD/YYYY) => 2026-03-04
            [[03/04/2026]] (JJ/MM/AAAA) => 2026-04-03
            [[03.04.2026]] (TT.MM.JJJJ) => 2026-04-03
            [[03/04/2026]], seen 25/04/2026 => 2026-04-03
            [[03/04/2026]], seen 04/25/2026 => 2026-03-04
            [[03/04/2026]], seen 04/25/2026 and 25/04/2026 => none
            [[03/04/2026]] (locale en-US) => 2026-03-04
            [[03/04/2026]] (locale en-GB), seen 04/25/2026 => 2026-04-03
            [[13/04/2026]] (mm/dd/yyyy) => none
            [[13/04/26]], seen 2026-05-01 => 2026-04-13
            [[13-04-26]], seen 2026-05-01 => none
            [[13-04-26]], seen 25/12/2026 => 2026-04-13
            [[13/04/26]], seen 2026-05-01 and 1998-05-01 => none",
        );
    }
}
