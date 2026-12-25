//! Numbers, times, units and abbreviations spelled out, as the text Flash was trained on had them (`en_us_cleaner` of the
//! authors' package, whose slips are kept: the model learned them too).

use std::collections::BTreeSet;
use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};
use unicode_normalization::UnicodeNormalization;

const ABBREVIATIONS: [(&str, &str); 59] = [
    ("mrs", "misess"),
    ("mr", "mister"),
    ("dr", "doctor"),
    ("st", "saint"),
    ("jr", "junior"),
    ("maj", "major"),
    ("gen", "general"),
    ("drs", "doctors"),
    ("rev", "reverend"),
    ("lt", "lieutenant"),
    ("hon", "honorable"),
    ("sgt", "sergeant"),
    ("capt", "captain"),
    ("esq", "esquire"),
    ("ltd", "limited"),
    ("col", "colonel"),
    ("ft", "feet"),
    ("abbrev", "abbreviation"),
    ("ave", "avenue"),
    ("abstr", "abstract"),
    ("addr", "address"),
    ("jan", "january"),
    ("feb", "february"),
    ("mar", "march"),
    ("apr", "april"),
    ("jul", "july"),
    ("aug", "august"),
    ("sep", "september"),
    ("sept", "september"),
    ("oct", "october"),
    ("nov", "november"),
    ("dec", "december"),
    ("mon", "monday"),
    ("tue", "tuesday"),
    ("wed", "wednesday"),
    ("thur", "thursday"),
    ("fri", "friday"),
    ("sec", "second"),
    ("min", "minute"),
    ("mo", "month"),
    ("yr", "year"),
    ("cal", "calorie"),
    ("dept", "department"),
    ("gal", "gallon"),
    ("kg", "kilogram"),
    ("km", "kilometer"),
    ("mt", "mount"),
    ("oz", "ounce"),
    ("vol", "volume"),
    ("vs", "versus"),
    ("yd", "yard"),
    (r"e\.g", "eg"),
    (r"i\.e", "ie"),
    ("etc", "etc"),
    ("ai", "a i"),
    ("cms", "c m s"),
    ("cdn", "c d n"),
    ("ceo", "c e o"),
    ("tts", "t t s"),
];
const SIGNS: [(&str, &str); 10] = [
    ("\u{2013}", "-"),
    ("\u{2014}", "-"),
    (r"(?<=\d\s)>(?=\s\d)", "is greater than"),
    (r"(?<=\d\s)<(?=\s\d)", "is less than"),
    (r"(?<=\D)\s*-\s+(?=\D)", ", "),
    (r"(?<=\D)\s+-\s*(?=\D)", ", "),
    (r"(?i)(?<=[a-z])-(?=[a-z])", " "),
    (r"(?i)(?<=[a-z])-(?=\d)", " "),
    (r"(?i)(?<=\d)-(?=[a-z])", " "),
    (r"(?<=\d)-(?=\d)", " - "),
];
const UNITS: [(&str, &str, &str); 14] = [
    (
        r"([0-9\.]*[0-9]+)(ml)(\.|,|\?|!)?",
        "milliliter",
        "milliliters",
    ),
    (
        r"([0-9\.]*[0-9]+)(cl)(\.|,|\?|!)?",
        "centiliter",
        "centiliters",
    ),
    (r"([0-9\.]*[0-9]+)(g)(\.|,|\?|!)?", "gram", "grams"),
    (r"([0-9\.]*[0-9]+)(kg)(\.|,|\?|!)?", "kilogram", "kilograms"),
    (
        r"([0-9\.]*[0-9]+)(mm)(\.|,|\?|!)?",
        "millimeter",
        "millimeters",
    ),
    (
        r"([0-9\.]*[0-9]+)(cm)(\.|,|\?|!)?",
        "centimeter",
        "centimeters",
    ),
    (
        r"([0-9\.]*[0-9]+)(km)(\.|,|\?|!)?",
        "kilometer",
        "kilometers",
    ),
    (r"([0-9\.]*[0-9]+)(in)(\.|,|\?|!)?", "inch", "inches"),
    (r"([0-9\.]*[0-9]+)(ft)(\.|,|\?|!)?", "foot", "feet"),
    (r"([0-9\.]*[0-9]+)(l)(\.|,|\?|!)?", "liter", "liters"),
    (r"([0-9\.]*[0-9]+)(m)(\.|,|\?|!)?", "meter", "meters"),
    (r"([0-9\.]*[0-9]+)(yd[s]?)(\.|,|\?|!)?", "yard", "yards"),
    (
        r"([0-9\.]*[0-9]+)(s[ecs]*)(\.|,|\?|!)?",
        "second",
        "seconds",
    ),
    (
        r"([0-9]{1,3}(?:,[0-9]{3})*(\.[0-9]+)?)(%)([.,?!])?",
        "%",
        "percent",
    ),
];
const CURRENCIES: [(&str, &str, &str); 3] = [
    (r"(\(?£)([0-9\.]*[0-9]+)(\.|,|\?|\!)?", "pound", "pounds"),
    (r"(\(?¥)([0-9]+)(\.|,|\?|\!)?", "yen", "yen"),
    (r"(\(?€)([0-9\.]*[0-9]+)(\.|,|\?|\!)?", "euro", "euros"),
];
const ONES: [&str; 20] = [
    "",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const THOUSANDS: [&str; 6] = [
    "",
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
];
const DIGITS: [&str; 10] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];
const ORDINALS: [(&str, &str); 8] = [
    ("one", "first"),
    ("two", "second"),
    ("three", "third"),
    ("five", "fifth"),
    ("eight", "eighth"),
    ("nine", "ninth"),
    ("twelve", "twelfth"),
    ("ty", "tieth"),
];
// longer numbers stay in digits
const MOST_DIGITS: usize = 18;
// how many digits a phone number has, and how many of them are said without a pause
const PHONE_DIGITS: std::ops::Range<usize> = 6..14;
const PHONE_GROUP: usize = 4;
const PUNCTUATION: [char; 5] = ['.', '!', '?', ',', ';'];

struct Rules {
    replaced: Vec<(Regex, &'static str)>,
    time: Regex,
    not_letters: Regex,
    commas: Regex,
    year: Regex,
    large_sum: Regex,
    currencies: Vec<(Regex, &'static str, &'static str)>,
    units: Vec<(Regex, &'static str, &'static str)>,
    dollars: Regex,
    hash: Regex,
    decimal: Regex,
    ordinal: Regex,
    number: Regex,
}

static RULES: LazyLock<Rules> = LazyLock::new(|| {
    let regex = |rule: &str| Regex::new(rule).expect("a valid rule");
    let counted = |rules: &[(&str, &'static str, &'static str)]| {
        rules
            .iter()
            .map(|&(rule, one, many)| (regex(rule), one, many))
            .collect()
    };
    let abbreviations = ABBREVIATIONS
        .iter()
        .map(|&(short, long)| (regex(&format!(r"(?i)\b{short}\b\.?")), long));
    Rules {
        replaced: abbreviations
            .chain(SIGNS.iter().map(|&(rule, to)| (regex(rule), to)))
            .collect(),
        time: regex(r"(\d{1,2})([\.\:])?\s*(\d{2})?\s*([AaPp]\.?[Mm]\.?)?"),
        not_letters: regex(r"\s?[^a-zA-Z]+\s?"),
        commas: regex(r"(\(?[A-Z]{2,3})?([\$|£|¥|€|#|\(]*[0-9][0-9\,\.]+[0-9])([^\s]+)?"),
        year: regex(
            r"(?i)(to|years|year|from|after|before|by|until|in|since|around|circa|during)(\s)?(?<!\$|£|¥|€|₩|₹|₽|฿|₫|₦|₪|₱|₴)(1[1-9]|20)([0-9]{2})($|\-|\s\-|\D)",
        ),
        large_sum: regex(
            r"(\(?[$£¥€])([0-9]*\.?[0-9]+)(?:([BKMT])|(?:\s([BMbmTtr]+illion)))([.,?!)]+)?",
        ),
        currencies: counted(&CURRENCIES),
        units: counted(&UNITS),
        dollars: regex(r"(\(?\$)([0-9,]*\.?[0-9]+)([\.|,|\?|\!|\)]+)?"),
        hash: regex(r"(#)([0-9]+(?:\.[0-9]+)?)(\.|,|\?|!)?"),
        decimal: regex(r"(number\s)?([0-9]+\.[0-9]+)(\.|,|\?|!)?"),
        ordinal: regex(r"([0-9]+)(st|nd|rd|th)"),
        number: regex(r"([0-9]+)(\.|,|\?|!)?"),
    }
});

fn group<'a>(found: &Captures<'a>, i: usize) -> &'a str {
    found.get(i).map_or("", |group| group.as_str())
}

/// Every group of every match of `rule`, one that matched nothing being empty.
fn all(rule: &Regex, text: &str) -> Vec<Vec<String>> {
    rule.captures_iter(text)
        .flatten()
        .map(|found| {
            (1..found.len())
                .map(|i| group(&found, i).to_string())
                .collect()
        })
        .collect()
}

fn words(mut n: u64, thousands: usize) -> String {
    let mut parts = Vec::new();
    if n >= 1000 {
        parts.push(words(n / 1000, thousands + 1));
        n %= 1000;
    }
    let digit = |n: u64| usize::try_from(n).expect("under a thousand");
    if n >= 100 {
        parts.push(format!("{} hundred", ONES[digit(n / 100)]));
    }
    let rest = digit(n % 100);
    if rest >= ONES.len() {
        parts.push(TENS[rest / 10].to_string());
        parts.push(ONES[rest % 10].to_string());
    } else {
        parts.push(ONES[rest].to_string());
    }
    if n > 0 {
        parts.push(THOUSANDS[thousands].to_string());
    }
    parts.retain(|part| !part.is_empty());
    parts.join(" ")
}

fn number(digits: &str) -> String {
    let digits = digits.trim_start_matches('0');
    if digits.len() > MOST_DIGITS {
        return digits.to_string();
    }
    match digits.parse::<u64>() {
        Err(_) => "zero".to_string(),
        Ok(n) if n % 100 == 0 && n % 1000 != 0 && n < 3000 => {
            format!("{} hundred", words(n / 100, 0))
        }
        Ok(n) => words(n, 0),
    }
}

fn time(found: &Captures) -> String {
    let (hours, delimiter, minutes, half) = (
        group(found, 1),
        group(found, 2),
        group(found, 3),
        group(found, 4),
    );
    if half.is_empty() && (delimiter != ":" || minutes.is_empty()) {
        return group(found, 0).to_string();
    }
    let hours = words(hours.parse().unwrap_or(0), 0);
    let minutes = match minutes.parse().unwrap_or(0) {
        0 => String::new(),
        n @ 1..10 => format!(" oh {}", words(n, 0)),
        n => format!(" {}", words(n, 0)),
    };
    let half = half.replace('.', "").to_uppercase();
    let half = if half.is_empty() {
        half
    } else {
        format!(" {half}")
    };
    format!("{hours}{minutes}{half}")
}

fn is_phone_number(text: &str) -> bool {
    let text = text.trim_end_matches(PUNCTUATION);
    let count = |sign: char| text.chars().filter(|&c| c == sign).count();
    let digits = |text: &str| {
        text.chars()
            .filter(char::is_ascii_digit)
            .collect::<String>()
    };
    let known = |c: char| c.is_ascii_digit() || ".+-()[] ".contains(c);
    if count('.') == 1 || !text.chars().all(known) || !PHONE_DIGITS.contains(&digits(text).len()) {
        return false;
    }
    // two years
    let spans = count('+') == 0
        && count('.') == 0
        && count('-') == 1
        && text.split('-').map(digits).all(|part| {
            part.len() == PHONE_GROUP && (part.starts_with('1') || part.starts_with('2'))
        });
    !spans
}

fn pauses<'a>(digits: &'a [&'a str], most: usize) -> Vec<&'a [&'a str]> {
    match digits.len() {
        0 => Vec::new(),
        n if n <= most => vec![digits],
        5 => vec![&digits[..2], &digits[2..]],
        8 => vec![&digits[..2], &digits[2..5], &digits[5..]],
        n => {
            let mut groups = pauses(&digits[..n - most], PHONE_GROUP - 1);
            groups.push(&digits[n - most..]);
            groups
        }
    }
}

fn phone_number(found: &Captures) -> String {
    let whole = group(found, 0);
    if !is_phone_number(whole) {
        return whole.to_string();
    }
    let text = whole.trim_end_matches(PUNCTUATION);
    let mut said = Vec::new();
    for digits in text.split(|c: char| !c.is_ascii_digit()) {
        let digits = digits
            .bytes()
            .map(|digit| DIGITS[usize::from(digit - b'0')])
            .collect::<Vec<_>>();
        said.extend(
            pauses(&digits, PHONE_GROUP)
                .iter()
                .map(|group| group.join(" ")),
        );
    }
    let space = |there: bool| if there { " " } else { "" };
    format!(
        "{}{}{}{}",
        space(text.starts_with(char::is_whitespace)),
        said.join(", "),
        space(text.ends_with(char::is_whitespace)),
        &whole[text.len()..]
    )
}

fn year(found: &Captures) -> String {
    let (before, century, year, after) = (
        group(found, 1),
        group(found, 3),
        group(found, 4),
        group(found, 5),
    );
    let said = match (century, year.strip_prefix('0')) {
        ("20", Some(_)) => format!("{century}{year}"),
        (_, Some(year)) => format!("{century} oh {year}"),
        _ => format!("{} {}", number(century), number(year)),
    };
    let after = if after.contains('-') { " to" } else { after };
    format!("{before} {said}{after}")
}

/// Words and the spaces between them: most rules only replace a whole word.
struct Words(Vec<String>);

impl Words {
    fn split(text: &str) -> Self {
        let mut words = vec![String::new()];
        let mut space = false;
        for c in text.chars() {
            if c.is_whitespace() != space {
                space = !space;
                words.push(String::new());
            }
            words.last_mut().expect("one at least").push(c);
        }
        Self(words)
    }

    fn replace(&mut self, word: &str, by: &str) {
        for given in self.0.iter_mut().filter(|given| *given == word) {
            *given = by.to_string();
        }
    }

    /// Replaces each match that is a whole word by what `spelled` makes of its groups.
    fn spell(&mut self, rule: &Regex, spelled: impl Fn(&[String]) -> String) {
        for found in all(rule, &self.0.concat()) {
            self.replace(&found.concat(), &spelled(&found));
        }
    }

    fn large_sums(&mut self) {
        let mut merged = BTreeSet::new();
        for found in all(&RULES.large_sum, &self.0.concat()) {
            let [sign, value, letter, unit, after] = found.as_slice() else {
                unreachable!("the rule has five groups")
            };
            let currency = match sign.trim_matches('(') {
                "$" => "dollars",
                "£" => "pounds",
                "¥" => "yen",
                _ => "euros",
            };
            let value_said = match value.split_once('.') {
                Some((whole, part)) => format!("{whole} point {}", spaced(part)),
                None => value.clone(),
            };
            let (raw, unit) = match letter.as_str() {
                "" => (format!("{sign}{value} {unit}{after}"), unit.as_str()),
                "B" => (found.concat(), "billion"),
                "K" => (found.concat(), "thousand"),
                "M" => (found.concat(), "million"),
                _ => (found.concat(), "trillion"),
            };
            let said = format!("{value_said} {unit} {currency}{after}");
            for i in 0..self.0.len() {
                if self.0[i] == raw {
                    self.0[i].clone_from(&said);
                }
                if self
                    .0
                    .get(i..i + 3)
                    .is_some_and(|three| three.concat() == raw)
                {
                    self.0[i].clone_from(&said);
                    merged.extend([i + 1, i + 2]);
                }
            }
        }
        let mut i = 0;
        self.0.retain(|_| {
            i += 1;
            !merged.contains(&(i - 1))
        });
    }

    fn numbers(&mut self) {
        for found in all(&RULES.number, &self.0.concat()) {
            let said = format!("{}{}", number(&found[0]), found[1]);
            for word in &mut self.0 {
                let first = word
                    .split(|c: char| !c.is_numeric())
                    .find(|digits| !digits.is_empty());
                if first == Some(found[0].as_str()) {
                    *word = word.replace(&found.concat(), &said);
                }
            }
        }
    }
}

fn spaced(digits: &str) -> String {
    digits
        .chars()
        .map(String::from)
        .collect::<Vec<_>>()
        .join(" ")
}

fn currency(found: &[String], one: &str, many: &str) -> String {
    let mut parts = found[1].split('.');
    let whole = parts.next().unwrap_or_default();
    let unit = if whole.trim_start_matches('0') == "1" {
        one
    } else {
        many
    };
    match parts.next() {
        Some(part) => format!("{whole} {unit} {part}"),
        None => format!("{whole} {unit}"),
    }
}

fn unit(found: &[String], one: &str, many: &str) -> String {
    let mut parts = found[0].split('.');
    let whole = parts.next().unwrap_or_default();
    let after = found.last().expect("the rule has groups");
    match parts.next() {
        Some("") => format!("{whole} point {many}{after}"),
        Some(part) => format!("{whole} point {} {many}{after}", spaced(part)),
        None if whole == "1" => format!("{whole} {one}{after}"),
        None => format!("{whole} {many}{after}"),
    }
}

fn dollars(found: &[String]) -> String {
    let mut parts = found[1].split('.');
    let mut amount = |one: &str, many: &str| {
        let amount = parts.next().unwrap_or_default().parse::<u64>().unwrap_or(0);
        let unit = if amount == 1 { one } else { many };
        (amount > 0).then(|| format!("{amount} {unit}"))
    };
    let said = match (amount("dollar", "dollars"), amount("cent", "cents")) {
        (Some(dollars), Some(cents)) => format!("{dollars}, {cents}"),
        (Some(amount), None) | (None, Some(amount)) => amount,
        (None, None) => "zero dollars".to_string(),
    };
    said + &found[2]
}

fn decimal(found: &[String]) -> String {
    let (whole, part) = found[1].split_once('.').expect("the rule has a point");
    let rest = part.trim_start_matches('0');
    let mut said = vec!["zero".to_string(); part.len() - rest.len()];
    said.extend(rest.chars().map(String::from));
    format!("{}{whole} point {}{}", found[0], said.join(" "), found[2])
}

fn ordinal(found: &[String]) -> String {
    let said = number(&found[0]);
    ORDINALS
        .iter()
        .find_map(|(end, by)| said.strip_suffix(end).map(|start| format!("{start}{by}")))
        .unwrap_or_else(|| format!("{said}th"))
}

/// `text` as it is said.
pub fn spelled(text: &str) -> String {
    let rules = &*RULES;
    let mut spaced = String::new();
    for c in text.nfkc() {
        if !c.is_whitespace() {
            spaced.push(c);
        } else if !spaced.ends_with(' ') {
            spaced.push(' ');
        }
    }
    let mut text = spaced;
    for (rule, to) in &rules.replaced {
        text = rule.replace_all(&text, *to).into_owned();
    }
    text = rules.time.replace_all(&text, time).into_owned();
    text = rules
        .not_letters
        .replace_all(&text, phone_number)
        .into_owned();
    let without = |found: &Captures| group(found, 2).replace(',', "") + group(found, 3);
    text = rules.commas.replace_all(&text, without).into_owned();
    // a year that ends one match may start the next
    for _ in 0..2 {
        text = rules.year.replace_all(&text, year).into_owned();
    }
    let mut words = Words::split(&text);
    words.large_sums();
    for (rule, one, many) in &rules.currencies {
        words.spell(rule, |found| currency(found, one, many));
    }
    for (rule, one, many) in &rules.units {
        words.spell(rule, |found| unit(found, one, many));
    }
    words.spell(&rules.dollars, dollars);
    words.spell(&rules.hash, |found| {
        format!("number {}{}", found[1], found[2])
    });
    words.spell(&rules.decimal, decimal);
    words.spell(&rules.ordinal, ordinal);
    words.numbers();
    words.0.concat()
}
