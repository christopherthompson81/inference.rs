//! Values as Python writes them, which is how the prompts that models were trained on hold them: `json.dumps` for `tojson`
//! and `str` for a value printed as it is.

use std::{
    borrow::Cow,
    fmt::{self, Write},
    ops::Range,
};

use minijinja::{
    Error, ErrorKind, Output, State, Value, escape_formatter,
    value::{Kwargs, ValueKind},
};

use crate::text_origin::unmark_char;

/// `str(value)`, but for lists and maps other than a tool's, which keep minijinja's form.
pub(crate) fn python_text(value: &Value) -> Cow<'_, str> {
    match (value.as_str(), value.kind()) {
        (Some(text), _) => text.into(),
        (None, ValueKind::None | ValueKind::Bool | ValueKind::Number) => {
            PythonRepr(value).to_string().into()
        }
        _ => value.to_string().into(),
    }
}

pub(crate) fn python_string(value: Value) -> Value {
    if value.as_str().is_some() {
        value
    } else {
        python_text(&value).into()
    }
}

/// Prints what a template writes with `{{ }}`.
pub(crate) fn python_formatter(
    out: &mut Output,
    state: &State,
    value: &Value,
) -> Result<(), Error> {
    if value.as_str().is_some() {
        return escape_formatter(out, state, value);
    }
    escape_formatter(out, state, &Value::from(python_text(value)))
}

struct PythonRepr<'a>(&'a Value);

impl fmt::Display for PythonRepr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = self.0;
        match value.kind() {
            ValueKind::None => f.write_str("None"),
            ValueKind::Bool => f.write_str(if value.is_true() { "True" } else { "False" }),
            ValueKind::Number if !value.is_integer() => match f64::try_from(value.clone()) {
                Ok(number) => f.write_str(&python_float(number)),
                Err(_) => write!(f, "{value}"),
            },
            ValueKind::String => write_quoted(f, value.as_str().unwrap_or_default()),
            _ => write!(f, "{value}"),
        }
    }
}

pub(crate) fn write_python_list(f: &mut fmt::Formatter<'_>, items: &[Value]) -> fmt::Result {
    f.write_str("[")?;
    for (at, item) in items.iter().enumerate() {
        let separator = if at > 0 { ", " } else { "" };
        write!(f, "{separator}{}", PythonRepr(item))?;
    }
    f.write_str("]")
}

pub(crate) fn write_python_map<'a>(
    f: &mut fmt::Formatter<'_>,
    entries: impl Iterator<Item = (Value, &'a Value)>,
) -> fmt::Result {
    f.write_str("{")?;
    for (at, (key, value)) in entries.enumerate() {
        let separator = if at > 0 { ", " } else { "" };
        write!(f, "{separator}{}: {}", PythonRepr(&key), PythonRepr(value))?;
    }
    f.write_str("}")
}

fn write_quoted(f: &mut fmt::Formatter<'_>, value: &str) -> fmt::Result {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    f.write_char(quote)?;
    for c in value.chars() {
        match c {
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            '\t' => f.write_str("\\t")?,
            '\\' => f.write_str("\\\\")?,
            c if c == quote => write!(f, "\\{c}")?,
            c if c.is_control() => write!(f, "\\x{:02x}", c as u32)?,
            c => f.write_char(c)?,
        }
    }
    f.write_char(quote)
}

// Cap the indent: it is repeated for every line, so an attacker-controlled template could request a huge allocation.
const MAX_INDENT: usize = 256;
/// The decimal exponents between which Python writes a float without one.
const PYTHON_PLAIN_EXPONENTS: Range<i32> = -4..16;

/// `value` as Python's `repr` and `json.dumps` write it. Both languages take the shortest digits that read back.
fn python_float(value: f64) -> String {
    let scientific = format!("{value:e}");
    let Some((digits, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let exponent = exponent.parse::<i32>().unwrap_or_default();
    if PYTHON_PLAIN_EXPONENTS.contains(&exponent) {
        return format!("{value:?}");
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", exponent.unsigned_abs())
}

/// Python's `json.dumps` with the arguments that transformers' `tojson` takes.
pub(crate) struct PythonFormatter {
    item: String,
    key: String,
    indent: Option<usize>,
    ensure_ascii: bool,
    depth: usize,
    /// Whether the innermost open array or object has a member, so its end goes on a line of its own.
    has_members: bool,
}

impl PythonFormatter {
    pub(crate) fn from_kwargs(kwargs: &Kwargs) -> Result<Self, Error> {
        let indent = kwargs.get::<Option<usize>>("indent")?;
        if let Some(indent) = indent.filter(|&indent| indent > MAX_INDENT) {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("tojson `indent` of {indent} exceeds the maximum of {MAX_INDENT}"),
            ));
        }
        let (item, key) = match kwargs.get::<Option<Vec<String>>>("separators")?.as_deref() {
            None if indent.is_some() => (",".to_string(), ": ".to_string()),
            None => (", ".to_string(), ": ".to_string()),
            Some([item, key]) => (item.clone(), key.clone()),
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "tojson `separators` takes an item and a key separator",
                ));
            }
        };
        Ok(Self {
            item,
            key,
            indent,
            ensure_ascii: kwargs.get::<Option<bool>>("ensure_ascii")? == Some(true),
            depth: 0,
            has_members: false,
        })
    }

    fn new_line<W: std::io::Write + ?Sized>(&self, writer: &mut W) -> std::io::Result<()> {
        let Some(indent) = self.indent else {
            return Ok(());
        };
        write!(writer, "\n{:1$}", "", indent * self.depth)
    }

    fn open<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        bracket: &[u8],
    ) -> std::io::Result<()> {
        self.depth += 1;
        self.has_members = false;
        writer.write_all(bracket)
    }

    fn member<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if !first {
            writer.write_all(self.item.as_bytes())?;
        }
        self.new_line(writer)
    }

    fn close<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        bracket: &[u8],
    ) -> std::io::Result<()> {
        self.depth -= 1;
        if self.has_members {
            self.new_line(writer)?;
        }
        self.has_members = true;
        writer.write_all(bracket)
    }
}

impl serde_json::ser::Formatter for PythonFormatter {
    fn write_f64<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        value: f64,
    ) -> std::io::Result<()> {
        writer.write_all(python_float(value).as_bytes())
    }

    fn write_string_fragment<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        fragment: &str,
    ) -> std::io::Result<()> {
        if !self.ensure_ascii {
            return writer.write_all(fragment.as_bytes());
        }
        for c in fragment.chars() {
            let original = unmark_char(c);
            if matches!(original, ' '..='~') {
                write!(writer, "{c}")?;
            } else {
                for unit in original.encode_utf16(&mut [0; 2]) {
                    write!(writer, "\\u{unit:04x}")?;
                }
            }
        }
        Ok(())
    }

    fn begin_array<W: std::io::Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        self.open(writer, b"[")
    }

    fn end_array<W: std::io::Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        self.close(writer, b"]")
    }

    fn begin_array_value<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        self.member(writer, first)
    }

    fn end_array_value<W: std::io::Write + ?Sized>(&mut self, _: &mut W) -> std::io::Result<()> {
        self.has_members = true;
        Ok(())
    }

    fn begin_object<W: std::io::Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        self.open(writer, b"{")
    }

    fn end_object<W: std::io::Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        self.close(writer, b"}")
    }

    fn begin_object_key<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        self.member(writer, first)
    }

    fn begin_object_value<W: std::io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(self.key.as_bytes())
    }

    fn end_object_value<W: std::io::Write + ?Sized>(&mut self, _: &mut W) -> std::io::Result<()> {
        self.has_members = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use minijinja::{Environment, context};

    use super::*;

    fn printed(json: &str) -> String {
        let value = serde_json::from_str::<serde_json::Value>(json).unwrap();
        python_text(&crate::text_origin::plain_tool(&value)).into_owned()
    }

    #[test]
    fn values_print_as_python_prints_them() {
        for (json, python) in [
            ("null", "None"),
            ("true", "True"),
            ("1e3", "1000.0"),
            ("1e-5", "1e-05"),
            ("0.0001", "0.0001"),
            ("1e16", "1e+16"),
            ("123456789012345680", "123456789012345680"),
            (r#""it's""#, "it's"),
            (
                r#"["it's", "a\"b'c", "\n\\"]"#,
                r#"["it's", 'a"b\'c', '\n\\']"#,
            ),
            (
                r#"{"b": [1.0, false], "a": {}}"#,
                "{'b': [1.0, False], 'a': {}}",
            ),
        ] {
            assert_eq!(printed(json), python);
        }
    }

    // each expectation is what `json.dumps` writes for the same arguments
    #[test]
    fn json_takes_the_arguments_of_json_dumps() {
        let mut env = Environment::new();
        env.add_filter("tojson", crate::chat_template::tojson);
        let value =
            serde_json::json!({"b": [1.5, []], "a": {"z": "\u{e9}\u{1f600}\u{7f}"}, "c": {}});
        for (args, written) in [
            (
                "ensure_ascii=true",
                r#"{"b": [1.5, []], "a": {"z": "\u00e9\ud83d\ude00\u007f"}, "c": {}}"#,
            ),
            (
                "indent=1, sort_keys=true, ensure_ascii=true",
                "{\n \"a\": {\n  \"z\": \"\\u00e9\\ud83d\\ude00\\u007f\"\n },\n \"b\": [\n  1.5,\n  []\n ],\n \"c\": {}\n}",
            ),
            (
                "indent=0, separators=('; ', '='), ensure_ascii=true",
                "{\n\"b\"=[\n1.5; \n[]\n]; \n\"a\"={\n\"z\"=\"\\u00e9\\ud83d\\ude00\\u007f\"\n}; \n\"c\"={}\n}",
            ),
        ] {
            let template = format!("{{{{ value | tojson({args}) }}}}");
            assert_eq!(
                env.render_str(&template, context! { value }).unwrap(),
                written
            );
        }
    }
}
