//! Numbers of Chinese and Japanese texts in words: the model often says them wrong when they are written in digits.

use std::sync::OnceLock;

use fancy_regex::{Captures, Regex};
use vernacula_phonemizer::core::js_string::{JsString, js, js_number};
use vernacula_phonemizer::core::normalize_symbols::{
    SymbolData, SymbolNormalizer, make_symbol_normalizer,
};
use vernacula_phonemizer::languages::japanese::counters::read_counter;
use vernacula_phonemizer::languages::japanese::kanji::heads_compound;
use vernacula_phonemizer::languages::japanese::manifest as ja;
use vernacula_phonemizer::languages::japanese::normalize::normalize_japanese;
use vernacula_phonemizer::languages::japanese::numbers::number_to_kana;
use vernacula_phonemizer::languages::mandarin::manifest as cmn;
use vernacula_phonemizer::languages::mandarin::normalize::normalize_mandarin;
use vernacula_phonemizer::languages::mandarin::numbers::{digits_to_chinese, integer_to_chinese};

use super::kana::{LIKE_PARTICLES, no_data};

const WIDE_ZERO: u32 = '０' as u32;
// telephone numbers and codes, which are no quantities: groups after one that starts with a zero, or long
const CODE: &str = r"(?<![\d.,/:-])(?:0\d+(?:-\d+)+|0\d{2,}|\d{11,})(?!\d|[.,/:-]\d)";
// what a number that is spelled goes by, short as it may be
const NAMED_CODE: &str = r"((?:电话|電話|号码|號碼|番号|密码|密碼|验证码|驗證碼)(?:是|为|為|は|：|:|\s)*)(\d{3,}(?:-\d+)*)";
const CLOCK: &str = r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])";
const YEAR: &str = r"(?<!\d)\d{4}(?=\s*年)";
const NUMBER: &str = r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?";
const COUNTED: &str = r"(\d+)(\p{Han}|つ)";
// a counter after a decimal, whose digits are kana by then
const DECIMAL_COUNTED: &str = r"(?<=\d点)([ァ-ヶー]+)(\p{Han})";
// what the phonemizer sets between a number and its sign or unit
const SIGN_SPACE: &str = r"(?<=之) (?=\d)|(?<=\d) (?=[\p{Han}\p{Katakana}])";
// a number after which counters keep their plain readings, and how it is read
const PLAIN: (f64, &str) = (15.0, "じゅうご");

/// Chinese `text` with its digits read out.
pub fn chinese(text: &str) -> anyhow::Result<String> {
    if !has_digits(text) {
        return Ok(text.to_string());
    }
    let manifest = cmn::try_manifest().map_err(|why| no_data("numbers in Chinese", why))?;
    let words = &manifest.numbers;
    let one_by_one = |digits: &str| {
        let read = digits_to_chinese(&js(digits)).to_string();
        // the round zero is rare in the text the model learnt
        read.replace(&words.zero_digit, &words.digits[0])
    };
    let quantity = |digits: &str| integer_to_chinese(js_number(&js(digits))).to_string();

    let text = codes_read(text, "，", one_by_one)?;
    let text = replaced(CLOCK, &text, |found| {
        let hour = match quantity(&found[1]) {
            two if two == words.digits[2] => words.two.clone(),
            hour => hour,
        };
        let minutes = match found[2].strip_prefix('0') {
            Some("0") => return format!("{hour}点"),
            Some(_) => one_by_one(&found[2]),
            None => quantity(&found[2]),
        };
        format!("{hour}点{minutes}分")
    })?;
    let text = chinese_symbols()?
        .apply(&normalize_mandarin(&js(&text)))
        .to_string();
    let text = replaced(SIGN_SPACE, &text, |_| String::new())?;
    let text = replaced(YEAR, &text, |found| one_by_one(&found[0]))?;
    replaced(NUMBER, &text, |found| {
        let whole = found[1].replace(',', "");
        let after = &text[found.get(0).unwrap().end()..];
        if let Some(part) = found.get(2) {
            let part = one_by_one(part.as_str());
            return format!("{}{}{part}", quantity(&whole), words.decimal_point);
        }
        let counted = after.trim_start().chars().next();
        if whole == "2" && counted.is_some_and(|c| manifest.measure_words.contains(c)) {
            return words.two.clone();
        }
        quantity(&whole)
    })
}

/// Japanese `text` with its digits read out in kana, and with them the counters whose reading they change.
pub fn japanese(text: &str) -> anyhow::Result<String> {
    if !has_digits(text) {
        return Ok(text.to_string());
    }
    let one_by_one = |digits: &str| set_off(&number_to_kana(f64::NAN, Some(&js(digits))));
    let text = codes_read(text, "、", one_by_one)?;
    let text = normalize_japanese(&japanese_symbols()?.apply(&js(&text))).to_string();
    let text = replaced(SIGN_SPACE, &text, |_| String::new())?;
    let text = replaced(DECIMAL_COUNTED, &text, |found| {
        let counter = plain_counter(&js(&found[2])).unwrap_or_else(|| found[2].to_string());
        format!("{}{counter}", &found[1])
    })?;
    let text = replaced(COUNTED, &text, |found| {
        let after = &text[found.get(2).unwrap().start()..];
        let read = (!heads_compound(&js(after)))
            .then(|| read_counter(js_number(&js(&found[1])), &js(&found[2])))
            .flatten();
        read.map_or_else(|| found[0].to_string(), |read| set_off(&read))
    })?;
    replaced(r"\d+", &text, |found| {
        let digits = js(&found[0]);
        set_off(&number_to_kana(js_number(&digits), Some(&digits)))
    })
}

/// `text` with its codes read digit by digit, `pause` between their groups.
fn codes_read(
    text: &str,
    pause: &str,
    one_by_one: impl Fn(&str) -> String,
) -> anyhow::Result<String> {
    let read = |code: &str| {
        let groups = code.split('-').map(&one_by_one);
        groups.collect::<Vec<_>>().join(pause)
    };
    let text = replaced(NAMED_CODE, &narrow(text), |found| {
        format!("{}{}", &found[1], read(&found[2]))
    })?;
    replaced(CODE, &text, |found| read(&found[0]))
}

/// How a counter is read where the number before it does not change it.
pub(super) fn plain_counter(counter: &JsString) -> Option<String> {
    let read = read_counter(PLAIN.0, counter)?.to_string();
    Some(read.strip_prefix(PLAIN.1)?.to_string())
}

fn has_digits(text: &str) -> bool {
    narrow(text).contains(|c: char| c.is_ascii_digit())
}

/// `text` with its full-width digits and the signs among them as ASCII.
fn narrow(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '０'..='９' => char::from(b'0' + (c as u32 - WIDE_ZERO) as u8),
            '％' => '%',
            _ => c,
        })
        .collect()
}

fn set_off(reading: &JsString) -> String {
    let reading = reading.to_string();
    if reading.starts_with(LIKE_PARTICLES) {
        format!(" {reading}")
    } else {
        reading
    }
}

fn replaced(
    pattern: &str,
    text: &str,
    with: impl Fn(&Captures) -> String,
) -> anyhow::Result<String> {
    Ok(Regex::new(pattern)?
        .try_replacen(text, 0, |found: &Captures| with(found))?
        .into_owned())
}

// the signs and units the phonemizer reads in each language, as it sets them up for itself
fn chinese_symbols() -> anyhow::Result<&'static SymbolNormalizer> {
    static SYMBOLS: OnceLock<SymbolNormalizer> = OnceLock::new();
    loaded(&SYMBOLS, "numbers in Chinese", || {
        let t = &cmn::try_manifest()?.symbol_tier;
        Ok(SymbolData {
            percent: Some(t.percent.clone()),
            currency: Some(t.currency.clone()),
            units: Some(t.units.clone()),
            exponent_words: Some(t.exponent_words.to_shared()),
            bare_exponent: Some(t.bare_exponent.to_shared()),
            magnitudes: Some(t.magnitudes.clone()),
            unspaced_script: Some(t.unspaced_script),
            multiply: Some(t.multiply.clone()),
            percent_prefix: Some(t.percent_prefix),
            ..Default::default()
        })
    })
}

fn japanese_symbols() -> anyhow::Result<&'static SymbolNormalizer> {
    static SYMBOLS: OnceLock<SymbolNormalizer> = OnceLock::new();
    loaded(&SYMBOLS, "Japanese", || {
        let t = &ja::try_manifest()?.symbol_tier;
        Ok(SymbolData {
            percent: Some(t.percent.clone()),
            currency: Some(t.currency.clone()),
            units: Some(t.units.clone()),
            exponent_words: Some(t.exponent_words.to_shared()),
            bare_exponent: Some(t.bare_exponent.to_shared()),
            unspaced_script: Some(t.unspaced_script),
            ampersand: Some(t.ampersand.clone()),
            multiply: Some(t.multiply.clone()),
            ..Default::default()
        })
    })
}

// a failure is tried again the next time, as the data may have come
fn loaded(
    symbols: &'static OnceLock<SymbolNormalizer>,
    what: &str,
    data: impl FnOnce() -> Result<SymbolData, String>,
) -> anyhow::Result<&'static SymbolNormalizer> {
    if let Some(symbols) = symbols.get() {
        return Ok(symbols);
    }
    let read = data()
        .and_then(|data| make_symbol_normalizer(&data))
        .map_err(|why| no_data(what, why))?;
    Ok(symbols.get_or_init(|| read))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digits_are_read_out() -> anyhow::Result<()> {
        if let Err(why) = chinese("1") {
            eprintln!("skipping: {why}");
            return Ok(());
        }
        for (text, read) in [
            ("没有数字 AI。", "没有数字 AI。"),
            ("我有25本书。", "我有二十五本书。"),
            ("2个人，第3名", "两个人，第三名"),
            ("2009年5月3日", "二零零九年五月三日"),
            (
                "9:05开始，14:30结束，2:00休息",
                "九点零五分开始，十四点三十分结束，两点休息",
            ),
            ("电话是13812345678。", "电话是一三八一二三四五六七八。"),
            ("010-8765-4321", "零一零，八七六五，四三二一"),
            ("房间号是007", "房间号是零零七"),
            (
                "电话是12345，电话费120元",
                "电话是一二三四五，电话费一百二十元",
            ),
            ("价格是1,250.5元。", "价格是一千二百五十点五元。"),
            ("12.5%，２５％", "百分之十二点五，百分之二十五"),
            ("体重60kg，气温-5度", "体重六十千克，气温零下五度"),
            ("1/2", "二分之一"),
        ] {
            assert_eq!(chinese(text)?, read);
        }
        for (text, read) in [
            ("数字なしAI", "数字なしAI"),
            ("9:20に始まる", "くじにじゅっぷんに始まる"),
            (
                "3個、3杯、3つ、１０本",
                "さんこ、さんばい、みっつ、じゅっぽん",
            ),
            ("2024年4月1日", "にせんにじゅうよねんしがつついたち"),
            // set off as every word with a particle's letter is
            ("8人で", " はちにんで"),
            ("第2章", "第に章"),
            ("03-1234-5678", "れいさん、いちにさんよん、ごろくななはち"),
            (
                "番号は110、暗証番号は25",
                "番号はいちいちれい、暗証番号はにじゅうご",
            ),
            ("1,980円", "せんきゅうひゃくはちじゅうえん"),
            ("25.5度、1.8倍", "にじゅうご点ゴど、いち点ハチ倍"),
            ("100%、5kg", "ひゃくパーセント、ごキログラム"),
        ] {
            assert_eq!(japanese(text)?, read);
        }
        Ok(())
    }
}
