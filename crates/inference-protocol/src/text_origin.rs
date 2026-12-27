//! Which characters of a rendered prompt came from the conversation and which its chat template wrote.
//!
//! The template is rendered a second time with every character of the conversation's text moved to a private plane of
//! Unicode, one character for one. The second prompt, moved back, has to be the first one; the characters that were
//! moved are then the conversation's. Whatever a template inspects (`'</think>' in content`, `split`, `role == ...`)
//! sees the original characters, so both renders take the same path.

use std::{
    borrow::Cow,
    fmt,
    ops::Range,
    sync::{Arc, LazyLock},
};

use either::Either;
use indexmap::IndexMap;
use minijinja::{
    Environment, Error, ErrorKind, State, Value, filters, tests,
    value::{Enumerator, Kwargs, Object, ObjectRepr, Rest, ValueKind},
};
use regex::Regex;

use crate::{
    chat_template::{capitalize_filter, python_method},
    python_format::{python_text, write_python_list, write_python_map},
    request::MessageContent,
    template_source::{IN_FILTER, ITEM_FILTER, MAP_FILTER, PLAIN_FILTER},
};

/// Where a template asks for the text on both sides to be tokenized apart; it writes this as `token_break`.
pub(crate) const TOKEN_BREAK: char = '\u{fdd1}';
/// The message field with the parts of its text that the engine wrote, such as an image's placeholder.
const ENGINE_TEXT: &str = "engine_text";
const CHAT_ROLES: &[&str] = &[
    "system",
    "user",
    "assistant",
    "tool",
    "developer",
    "function",
    "model",
    "ipython",
    "observation",
];
const START: &str = "start";
const END: &str = "end";

/// The last plane, for private use; the characters of the first plane move there.
const MARK_PLANE: u32 = 0x10_0000;
const FIRST_PLANE_END: u32 = 0xFFFE;

/// Whether `c` is moved. Whitespace, quotes and what Rust escapes in `{:?}`, which minijinja prints lists with, stay as
/// they are because templates and JSON treat them by their value; no control token consists of them alone.
fn is_marked_kind(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_graphic() && c != '"' && c != '\\';
    }
    (c as u32) < FIRST_PLANE_END && !c.is_whitespace() && c.escape_debug().len() == 1
}

fn mark_char(c: char) -> char {
    if is_marked_kind(c) {
        char::from_u32(MARK_PLANE + c as u32).unwrap_or(c)
    } else {
        c
    }
}

pub(crate) fn unmark_char(c: char) -> char {
    (c as u32)
        .checked_sub(MARK_PLANE)
        .and_then(char::from_u32)
        .unwrap_or(c)
}

fn mark(text: &str) -> String {
    text.chars().map(mark_char).collect()
}

fn is_marked(text: &str) -> bool {
    text.chars().any(|c| c as u32 >= MARK_PLANE)
}

pub(crate) fn unmark(text: &str) -> Cow<'_, str> {
    if is_marked(text) {
        Cow::Owned(text.chars().map(unmark_char).collect())
    } else {
        Cow::Borrowed(text)
    }
}

/// Notes in `message` which bytes of its text, that of all its parts together, the engine wrote.
pub fn set_engine_text(message: &mut IndexMap<String, MessageContent>, ranges: &[Range<usize>]) {
    let rows = ranges
        .iter()
        .map(|range| {
            IndexMap::from([
                (START.to_string(), range.start.into()),
                (END.to_string(), range.end.into()),
            ])
        })
        .collect::<Vec<_>>();
    if !rows.is_empty() {
        message.insert(ENGINE_TEXT.to_string(), Either::Right(rows));
    }
}

/// Whether nobody but the template decides on `role`, so that `'<|' ~ role ~ '|>'` is its own token.
pub(crate) fn is_template_role(role: &str, source: &str) -> bool {
    CHAT_ROLES.contains(&role)
        || ['\'', '"']
            .iter()
            .any(|quote| source.contains(&format!("{quote}{role}{quote}")))
}

/// Replaces the characters that stand for [`TOKEN_BREAK`] in the strings and keys of `value`.
pub(crate) fn remove_breaks(value: &mut serde_json::Value) {
    let clean = |text: &str| text.replace(TOKEN_BREAK, "\u{fffd}");
    match value {
        serde_json::Value::String(text) if text.contains(TOKEN_BREAK) => *text = clean(text),
        serde_json::Value::Array(items) => items.iter_mut().for_each(remove_breaks),
        serde_json::Value::Object(object) => {
            if object.keys().any(|key| key.contains(TOKEN_BREAK)) {
                *object = std::mem::take(object)
                    .into_iter()
                    .map(|(key, value)| (clean(&key), value))
                    .collect();
            }
            object.values_mut().for_each(remove_breaks);
        }
        _ => {}
    }
}

/// Every string and key of `value`.
pub(crate) fn collect_strings(value: &serde_json::Value, found: &mut Vec<String>) {
    match value {
        serde_json::Value::String(text) => found.push(text.clone()),
        serde_json::Value::Array(items) => {
            items.iter().for_each(|item| collect_strings(item, found));
        }
        serde_json::Value::Object(object) => {
            for (key, value) in object {
                found.push(key.clone());
                collect_strings(value, found);
            }
        }
        _ => {}
    }
}

/// Takes what [`set_engine_text`] noted out of `message`.
pub(crate) fn take_engine_text(
    message: &mut IndexMap<String, MessageContent>,
) -> Vec<Range<usize>> {
    let Some(Either::Right(rows)) = message.shift_remove(ENGINE_TEXT) else {
        return Vec::new();
    };
    rows.iter()
        .filter_map(|row| {
            let at = |key: &str| usize::try_from(row.get(key)?.as_u64()?).ok();
            Some(at(START)?..at(END)?)
        })
        .collect()
}

/// `{:?}` prints a moved character as its escape.
fn restore_escaped_marks(marked: &str) -> Cow<'_, str> {
    static ESCAPED: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\u\{(10[0-9a-f]{4})\}").unwrap());
    ESCAPED.replace_all(marked, |found: &regex::Captures| {
        u32::from_str_radix(&found[1], 16)
            .ok()
            .and_then(char::from_u32)
            .unwrap_or(char::REPLACEMENT_CHARACTER)
            .to_string()
    })
}

/// The byte ranges of `prompt` that are marked in `marked`, or `None` when the two are not the same text. Ranges join
/// over characters that are never marked, which no control token consists of.
pub(crate) fn text_ranges(prompt: &str, marked: &str) -> Option<Vec<Range<usize>>> {
    let marked = restore_escaped_marks(marked);
    let mut ranges: Vec<Range<usize>> = Vec::new();
    let mut open = false;
    let mut others = marked.chars();
    for (at, c) in prompt.char_indices() {
        let other = others.next()?;
        if other == c {
            open &= !is_marked_kind(c);
        } else if other == mark_char(c) {
            let end = at + c.len_utf8();
            match ranges.last_mut() {
                Some(last) if open => last.end = end,
                _ => ranges.push(at..end),
            }
            open = true;
        } else {
            return None;
        }
    }
    others.next().is_none().then_some(ranges)
}

/// A JSON object of the conversation: its keys come out as `written` spells them and are found by their original
/// spelling.
#[derive(Debug)]
struct TextMap {
    entries: IndexMap<String, Value>,
    written: fn(&str) -> String,
    /// Whether it prints as Python prints it, which the tools do; the messages keep minijinja's form.
    as_python: bool,
}

impl Object for TextMap {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let key = key.as_str()?;
        self.entries
            .get(key)
            .or_else(|| self.entries.get(unmark(key).as_ref()))
            .cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        let keys = self.entries.keys();
        Enumerator::Values(keys.map(|key| Value::from((self.written)(key))).collect())
    }

    // an entry named `items` is not the method, which Jinja2 looks for first
    fn call_method(self: &Arc<Self>, _: &State, _: &str, _: &[Value]) -> Result<Value, Error> {
        Err(Error::from(ErrorKind::UnknownMethod))
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entries = self
            .entries
            .iter()
            .map(|(key, value)| (Value::from((self.written)(key)), value));
        if self.as_python {
            write_python_map(f, entries)
        } else {
            f.debug_map().entries(entries).finish()
        }
    }
}

/// A JSON array of a tool, which prints as Python prints it.
#[derive(Debug)]
struct ToolList(Vec<Value>);

impl Object for ToolList {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, index: &Value) -> Option<Value> {
        self.0.get(index.as_usize()?).cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.0.len())
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_python_list(f, &self.0)
    }
}

fn text_map_of(
    entries: impl IntoIterator<Item = (String, Value)>,
    written: fn(&str) -> String,
) -> Value {
    Value::from_object(TextMap {
        entries: entries.into_iter().collect(),
        written,
        as_python: false,
    })
}

fn json_value(value: &serde_json::Value, written: fn(&str) -> String) -> Value {
    match value {
        serde_json::Value::String(text) => Value::from(written(text)),
        serde_json::Value::Array(items) => {
            Value::from_iter(items.iter().map(|item| json_value(item, written)))
        }
        serde_json::Value::Object(object) => text_map_of(
            object
                .iter()
                .map(|(key, value)| (key.clone(), json_value(value, written))),
            written,
        ),
        other => Value::from_serialize(other),
    }
}

/// A message for the plain render.
pub(crate) fn plain_message(message: &IndexMap<String, MessageContent>) -> Value {
    let fields = message.iter().map(|(key, value)| {
        let value = match value {
            Either::Left(text) => Value::from(text.as_str()),
            Either::Right(rows) => Value::from_iter(rows.iter().map(|row| {
                let entries = row
                    .iter()
                    .map(|(key, value)| (key.clone(), json_value(value, str::to_string)));
                text_map_of(entries, str::to_string)
            })),
        };
        (key.clone(), value)
    });
    text_map_of(fields, str::to_string)
}

pub(crate) fn plain_tool(value: &serde_json::Value) -> Value {
    tool_value(value, str::to_string)
}

pub(crate) fn marked_tool(value: &serde_json::Value) -> Value {
    tool_value(value, mark)
}

fn tool_value(value: &serde_json::Value, written: fn(&str) -> String) -> Value {
    match value {
        serde_json::Value::String(text) => Value::from(written(text)),
        serde_json::Value::Array(items) => Value::from_object(ToolList(
            items.iter().map(|item| tool_value(item, written)).collect(),
        )),
        serde_json::Value::Object(object) => Value::from_object(TextMap {
            entries: object
                .iter()
                .map(|(key, value)| (key.clone(), tool_value(value, written)))
                .collect(),
            written,
            as_python: true,
        }),
        other => Value::from_serialize(other),
    }
}

/// `text` marked but for the `engine` parts.
fn marked_text(text: &str, engine: &[Range<usize>]) -> Value {
    let marked = text
        .char_indices()
        .map(|(at, c)| {
            if engine.iter().any(|range| range.contains(&at)) {
                c
            } else {
                mark_char(c)
            }
        })
        .collect::<String>();
    Value::from(marked)
}

/// A message for the marked render. `is_template_role` says which roles are not the conversation's to choose.
pub(crate) fn marked_message(
    message: &IndexMap<String, MessageContent>,
    engine: &[Range<usize>],
    is_template_role: impl Fn(&str) -> bool,
) -> Value {
    let marked = message.iter().map(|(key, value)| {
        let value = match value {
            Either::Left(role) if key == "role" && is_template_role(role) => {
                Value::from(role.as_str())
            }
            Either::Left(text) if key == "content" => marked_text(text, engine),
            Either::Left(text) => Value::from(mark(text)),
            Either::Right(rows) => {
                let engine = if key == "content" { engine } else { &[] };
                let mut start = 0;
                Value::from_iter(rows.iter().map(|row| {
                    let entries = row.iter().map(|(key, value)| {
                        let value = match value.as_str().filter(|_| key == "text") {
                            Some(text) => {
                                let end = start + text.len();
                                let engine = engine
                                    .iter()
                                    .filter(|range| start <= range.start && range.end <= end)
                                    .map(|range| range.start - start..range.end - start)
                                    .collect::<Vec<_>>();
                                start = end;
                                marked_text(text, &engine)
                            }
                            None => json_value(value, mark),
                        };
                        (key.clone(), value)
                    });
                    text_map_of(entries, mark)
                }))
            }
        };
        (key.clone(), value)
    });
    text_map_of(marked, mark)
}

/// `value` as the template's own strings compare with it.
fn plain(value: Value) -> Value {
    if let Some(text) = value.as_str() {
        return match unmark(text) {
            Cow::Borrowed(_) => value,
            Cow::Owned(text) => Value::from(text),
        };
    }
    match value.kind() {
        ValueKind::Seq | ValueKind::Iterable => match value.try_iter() {
            Ok(items) => Value::from_iter(items.map(plain)),
            Err(_) => value,
        },
        _ => value,
    }
}

/// Where in `text`, whose original is `original`, the pieces of the original at `ranges` are, which are in order.
fn pieces_of<'a>(text: &'a str, original: &str, ranges: &[Range<usize>]) -> Vec<&'a str> {
    let mut chars = original.chars().zip(text.char_indices());
    let (mut at_original, mut at_text) = (0, 0);
    let mut advance = |to: usize| {
        while at_original < to {
            let Some((c, (at, moved))) = chars.next() else {
                break;
            };
            at_original += c.len_utf8();
            at_text = at + moved.len_utf8();
        }
        at_text
    };
    ranges
        .iter()
        .map(|range| {
            let start = advance(range.start);
            &text[start..advance(range.end)]
        })
        .collect()
}

/// `changed`, a string made from `text` by a change of each character, with the marks of `text`.
fn marked_like(text: &str, changed: &str) -> String {
    if text.chars().count() == changed.chars().count() {
        text.chars()
            .zip(changed.chars())
            .map(|(from, to)| {
                if (from as u32) < MARK_PLANE {
                    to
                } else {
                    mark_char(to)
                }
            })
            .collect()
    } else {
        changed.chars().map(mark_char).collect()
    }
}

/// How a string method or filter relates to the characters of its string.
enum Effect {
    /// It gives a part of the string.
    Part,
    /// It cuts the string at a separator, or at whitespace.
    Split,
    Replace,
    /// It changes characters.
    Change,
    /// It says something about the string.
    Inspect,
    /// It only moves the characters.
    Move,
}

fn effect(method: &str) -> Effect {
    match method {
        "strip" | "lstrip" | "rstrip" | "removeprefix" | "removesuffix" | "trim" => Effect::Part,
        "split" | "rsplit" => Effect::Split,
        "replace" => Effect::Replace,
        "upper" | "lower" | "title" | "capitalize" | "escape" | "e" | "urlencode" => Effect::Change,
        "join" | "splitlines" | "format" => Effect::Move,
        _ => Effect::Inspect,
    }
}

/// `call`, a method or filter on `text`, as it is on the original of `text`, giving marked text where it gives text.
fn on_text(
    text: &str,
    method: &str,
    args: &[Value],
    call: impl Fn(&str, &[Value]) -> Result<Value, Error>,
) -> Result<Value, Error> {
    let effect = effect(method);
    if matches!(effect, Effect::Move) || !(is_marked(text) || args.iter().any(has_marks)) {
        return call(text, args);
    }
    let original = unmark(text);
    let plain_args = args.iter().cloned().map(plain).collect::<Vec<_>>();
    if matches!(effect, Effect::Replace) {
        let (Some(from), Some(to)) = (
            plain_args.first().and_then(Value::as_str),
            args.get(1).and_then(Value::as_str),
        ) else {
            return call(&original, &plain_args);
        };
        let limit = plain_args
            .get(2)
            .and_then(Value::as_i64)
            .and_then(|count| usize::try_from(count).ok())
            .unwrap_or(usize::MAX);
        let mut kept = Vec::new();
        let mut last = 0;
        for (at, matched) in original.match_indices(from).take(limit) {
            kept.push(last..at);
            last = at + matched.len();
        }
        kept.push(last..original.len());
        return Ok(Value::from(pieces_of(text, &original, &kept).join(to)));
    }
    let result = call(&original, &plain_args)?;
    match effect {
        Effect::Part => {
            let Some(part) = result.as_str() else {
                return Ok(result);
            };
            let start = if matches!(method, "lstrip" | "removeprefix") {
                original.len() - part.len()
            } else {
                original.find(part).unwrap_or_default()
            };
            let range = start..start + part.len();
            Ok(Value::from(
                pieces_of(text, &original, std::slice::from_ref(&range))[0],
            ))
        }
        Effect::Split => {
            let separator = plain_args.first().and_then(Value::as_str);
            let mut ranges: Vec<Range<usize>> = Vec::new();
            for piece in result.try_iter()? {
                let piece = piece.as_str().unwrap_or_default();
                let from = ranges
                    .last()
                    .map_or(0, |last| last.end + separator.map_or(0, str::len));
                let start = original
                    .get(from..)
                    .and_then(|rest| rest.find(piece))
                    .map_or(from, |at| from + at);
                ranges.push(start..start + piece.len());
            }
            let pieces = pieces_of(text, &original, &ranges);
            Ok(Value::from_iter(pieces.into_iter().map(Value::from)))
        }
        Effect::Change => Ok(match result.as_str() {
            Some(changed) => Value::from(marked_like(text, changed)),
            None => result,
        }),
        Effect::Inspect | Effect::Move | Effect::Replace => Ok(result),
    }
}

fn has_marks(value: &Value) -> bool {
    match value.as_str() {
        Some(text) => is_marked(text),
        None => {
            matches!(value.kind(), ValueKind::Seq | ValueKind::Iterable)
                && value
                    .try_iter()
                    .is_ok_and(|mut items| items.any(|item| has_marks(&item)))
        }
    }
}

/// `items` in the order `sort` gives their originals.
fn in_original_order(
    items: Vec<Value>,
    sort: impl Fn(Value) -> Result<Value, Error>,
) -> Result<Value, Error> {
    // each original stands for its position, by which its item is found again
    let mut left = items
        .into_iter()
        .map(|item| Some((plain(item.clone()), item)))
        .collect::<Vec<_>>();
    let originals = Value::from_iter(left.iter().flatten().map(|(original, _)| original.clone()));
    let mut sorted = Vec::with_capacity(left.len());
    for original in sort(originals)?.try_iter()? {
        let found = left
            .iter_mut()
            .find(|item| item.as_ref().is_some_and(|(plain, _)| *plain == original));
        sorted.extend(found.and_then(Option::take).map(|(_, item)| item));
    }
    Ok(Value::from(sorted))
}

fn dictsort(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let keys = value.try_iter()?.collect::<Vec<_>>();
    let by_original = keys
        .iter()
        .map(|key| {
            (
                plain(key.clone()),
                plain(value.get_item(key).unwrap_or_default()),
            )
        })
        .collect::<Value>();
    let sorted = filters::dictsort(&by_original, kwargs)?;
    let mut pairs = Vec::with_capacity(keys.len());
    for pair in sorted.try_iter()? {
        let original = pair.get_item_by_index(0)?;
        if let Some(key) = keys.iter().find(|key| plain((*key).clone()) == original) {
            pairs.push(Value::from(vec![key.clone(), value.get_item(key)?]));
        }
    }
    Ok(Value::from(pairs))
}

/// `value[key]` for a key that may be marked where the map's are not, or the other way around.
fn item(value: &Value, key: &Value) -> Result<Value, Error> {
    let found = value.get_item(key)?;
    if !found.is_undefined() || key.as_str().is_none() {
        return Ok(found);
    }
    let key = plain(key.clone());
    let found = value.get_item(&key)?;
    if !found.is_undefined() || value.kind() != ValueKind::Map {
        return Ok(found);
    }
    let same = value.try_iter()?.find(|other| plain(other.clone()) == key);
    same.map_or(Ok(Value::UNDEFINED), |other| value.get_item(&other))
}

/// A map whose keys may be marked as one that has them by their original spelling.
fn text_map(map: &Value) -> Result<Value, Error> {
    let keys = map.try_iter()?.collect::<Vec<_>>();
    if !keys.iter().any(has_marks) {
        return Ok(map.clone());
    }
    let entries = keys
        .iter()
        .map(|key| Ok((unmark(&key.to_string()).into_owned(), map.get_item(key)?)))
        .collect::<Result<Vec<_>, Error>>()?;
    Ok(text_map_of(entries, mark))
}

fn is_in(state: &State, value: &Value, container: &Value) -> Result<bool, Error> {
    let value = plain(value.clone());
    if container.kind() == ValueKind::Map {
        return Ok(container.try_iter()?.any(|key| plain(key) == value));
    }
    tests::is_in(state, &value, &plain(container.clone()))
}

fn string_filter(state: &State, name: &str, text: &str, args: &[Value]) -> Result<Value, Error> {
    let string = |at: usize| args.get(at).map(Value::to_string);
    Ok(match name {
        "upper" => filters::upper(text.into()).into(),
        "lower" => filters::lower(text.into()).into(),
        "title" => filters::title(text.into()).into(),
        "capitalize" => capitalize_filter(text.to_string()).into(),
        "trim" => filters::trim(text.into(), string(0).map(Cow::Owned)).into(),
        "replace" => {
            let (Some(from), Some(to)) = (string(0), string(1)) else {
                return Err(Error::from(ErrorKind::MissingArgument));
            };
            filters::replace(state, text.into(), from.into(), to.into()).into()
        }
        "split" => filters::split(
            text.into(),
            args.first().and_then(Value::as_str).map(Arc::from),
            args.get(1).and_then(Value::as_i64),
        ),
        _ => return Err(Error::from(ErrorKind::UnknownFilter)),
    })
}

fn marked_python_method(
    state: &State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, Error> {
    match value.as_str() {
        Some(text) => on_text(text, method, args, |text, args| {
            python_method(state, &Value::from(text), method, args)
        }),
        None => python_method(state, value, method, args),
    }
}

/// Makes the filters, tests and methods of `env`, which has the filters of a plain render, see the original characters
/// of marked text. Its template has to come from [`crate::template_source::for_marked_text`].
pub(crate) fn read_marked_text(env: &mut Environment<'_>) {
    env.set_unknown_method_callback(marked_python_method);
    env.add_filter(PLAIN_FILTER, plain);
    env.add_filter(ITEM_FILTER, |value: Value, key: Value| item(&value, &key));
    env.add_filter(MAP_FILTER, |map: Value| text_map(&map));
    env.add_function("dict", |value: Option<Value>, more: Kwargs| {
        text_map(&minijinja::functions::dict(value, more)?)
    });
    env.add_filter(
        IN_FILTER,
        |state: &State, value: Value, container: Value| is_in(state, &value, &container),
    );
    for name in [
        "upper",
        "lower",
        "title",
        "capitalize",
        "trim",
        "replace",
        "split",
    ] {
        env.add_filter(
            name,
            move |state: &State, value: Value, args: Rest<Value>| {
                let printed = if name == "trim" {
                    python_text(&value)
                } else {
                    value.to_string().into()
                };
                let text = match value.as_str() {
                    Some(text) => text.into(),
                    None => restore_escaped_marks(&printed),
                };
                on_text(&text, name, &args, |text, args| {
                    string_filter(state, name, text, args)
                })
            },
        );
    }
    for name in ["escape", "e"] {
        env.add_filter(name, move |state: &State, value: Value| {
            match value.as_str().filter(|_| !value.is_safe()) {
                Some(text) => on_text(text, name, &[], |text, _| {
                    filters::escape(state, &Value::from(text))
                }),
                None => filters::escape(state, &value),
            }
        });
    }
    env.add_filter("int", |value: Value| filters::int(&plain(value)));
    env.add_filter("float", |value: Value| filters::float(&plain(value)));
    env.add_filter("dictsort", dictsort);
    env.add_filter("sort", |state: &State, value: Value, kwargs: Kwargs| {
        if kwargs.has("attribute") {
            return filters::sort(state, value, kwargs);
        }
        in_original_order(value.try_iter()?.collect(), |originals| {
            filters::sort(state, originals, kwargs.clone())
        })
    });
    for name in ["eq", "equalto", "=="] {
        env.add_test(name, |a: Value, b: Value| plain(a) == plain(b));
    }
    env.add_test("sameas", |a: Value, b: Value| {
        // lists and maps are the same only as the same object
        let text = |value: Value| {
            if value.as_str().is_some() {
                plain(value)
            } else {
                value
            }
        };
        tests::is_sameas(&text(a), &text(b))
    });
    for name in ["ne", "!="] {
        env.add_test(name, |a: Value, b: Value| plain(a) != plain(b));
    }
    env.add_test("startingwith", |a: Value, b: Value| {
        unmark(&a.to_string()).starts_with(unmark(&b.to_string()).as_ref())
    });
    env.add_test("endingwith", |a: Value, b: Value| {
        unmark(&a.to_string()).ends_with(unmark(&b.to_string()).as_ref())
    });
    env.add_test("in", |state: &State, a: Value, b: Value| {
        is_in(state, &a, &b)
    });
}
