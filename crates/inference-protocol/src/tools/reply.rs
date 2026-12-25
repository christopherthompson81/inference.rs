//! Replies whose format marks up reasoning, text and tool calls together, read as they arrive.

use inference_mcp::CalledFunction;
use llguidance::api::TopLevelGrammar;
use serde::de::IgnoredAny;
use serde_json::{Map, Value};
use uuid::Uuid;

use super::{
    ToolCallResponse, ToolCallType,
    grammar::{ReplyGrammar, lark_string},
    parsers::CitationFilter,
    strategy::{ToolCallBoundary, ToolCallStrategy},
};
use crate::Tool;

/// The part of a reply that the text being read belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Section {
    /// Nothing opened yet; text without a marker starts the content.
    Start,
    Reasoning,
    Content,
    Calls,
    /// A calls section that stopped making sense, up to its end.
    Unreadable,
    /// After the content or the calls; like the start, but their part of the reply is written.
    Between,
    End,
}

/// A marker, the sections it is read in, and the section it opens.
pub(crate) struct Mark {
    pub from: &'static [Section],
    pub text: &'static str,
    pub to: Section,
}

pub(crate) struct ReplyFormat {
    pub marks: &'static [Mark],
    /// What only markup starts with: a reply cut off inside such a marker drops it instead of showing it.
    pub markup: &'static [&'static str],
    pub calls_open: &'static str,
    pub calls_close: &'static str,
    /// What the model writes between the opener and the first call.
    pub before_calls: &'static str,
    /// Newlines ahead of the opener that belong to it.
    pub calls_gap: usize,
    /// Whether newlines around the reasoning belong to its tags.
    pub framed_reasoning: bool,
    pub reasoning_tags: Option<(&'static str, &'static str)>,
    /// Whether the reasoning and the content may hold citation tags, which a client gets without.
    pub cites: bool,
    /// What the model opens its answer with, where a response grammar takes over ahead of it: from the reasoning's end.
    pub answer_open: Option<&'static str>,
    /// Ends the open section as the model does when it goes on to call a tool.
    pub leave: fn(Section) -> &'static str,
    /// Reads the calls that `text`, inside a calls section, starts with, and how much of it they took.
    pub read_calls: fn(&str, &[Tool]) -> ReadCalls,
    /// The grammar expression of one call.
    pub call_rule: CallRule,
}

pub(crate) type CallRule = fn(&[Tool], &mut ReplyGrammar) -> String;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ReplyCall {
    pub name: String,
    /// JSON, spelled as the model did where it wrote JSON.
    pub arguments: String,
}

pub(crate) type ReadCalls = Result<(Vec<ReplyCall>, usize), Unread>;

/// Why no call was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unread {
    Incomplete,
    Malformed,
}

pub(crate) const THINK_TAGS: (&str, &str) = ("<think>", "</think>");
pub(crate) const THINK: Mark = Mark {
    from: &[Section::Start],
    text: THINK_TAGS.0,
    to: Section::Reasoning,
};
pub(crate) const THINK_CLOSE: Mark = Mark {
    from: &[Section::Start, Section::Reasoning],
    text: THINK_TAGS.1,
    to: Section::Content,
};

/// Call arguments in the order the model gave them; a repeated name keeps its place and takes the last value.
#[derive(Default)]
pub(crate) struct Arguments(Vec<(String, String)>);

impl Arguments {
    pub(crate) fn insert(&mut self, name: String, json: String) {
        match self.0.iter_mut().find(|(known, _)| *known == name) {
            Some((_, value)) => *value = json,
            None => self.0.push((name, json)),
        }
    }

    pub(crate) fn insert_string(&mut self, name: String, value: &str) {
        self.insert(name, json_string(value));
    }

    /// Takes `raw` as the JSON it should be, or as text when it is not.
    pub(crate) fn insert_json(&mut self, name: String, raw: &str) {
        self.insert(name, json_or_string(raw));
    }

    pub(crate) fn into_json(self) -> String {
        let members = self
            .0
            .iter()
            .map(|(name, value)| format!("{}: {value}", json_string(name)))
            .collect::<Vec<_>>();
        format!("{{{}}}", members.join(", "))
    }
}

pub(crate) fn json_string(text: &str) -> String {
    Value::from(text).to_string()
}

pub(crate) fn json_or_string(raw: &str) -> String {
    if serde_json::from_str::<Value>(raw).is_ok() {
        raw.trim().to_string()
    } else {
        json_string(raw)
    }
}

/// Reads markup front to back. A verdict never depends on text that has yet to arrive.
pub(crate) struct Cursor<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(text: &'a str) -> Self {
        Self { text, at: 0 }
    }

    pub(crate) fn position(&self) -> usize {
        self.at
    }

    fn rest(&self) -> &'a str {
        &self.text[self.at..]
    }

    pub(crate) fn skip_whitespace(&mut self) {
        self.at = self.text.len() - self.rest().trim_start().len();
    }

    /// Whether `literal` comes next, which is then read.
    pub(crate) fn take(&mut self, literal: &str) -> Result<bool, Unread> {
        if self.rest().starts_with(literal) {
            self.at += literal.len();
            Ok(true)
        } else if literal.starts_with(self.rest()) {
            Err(Unread::Incomplete)
        } else {
            Ok(false)
        }
    }

    pub(crate) fn expect(&mut self, literal: &str) -> Result<(), Unread> {
        self.take(literal)?.then_some(()).ok_or(Unread::Malformed)
    }

    /// Like [`Self::until`], for the first `literal` that one of `next` follows after any whitespace.
    pub(crate) fn until_before(&mut self, literal: &str, next: &[&str]) -> Result<&'a str, Unread> {
        let rest = self.rest();
        for (end, _) in rest.match_indices(literal) {
            let after = rest[end + literal.len()..].trim_start();
            if next.iter().any(|next| after.starts_with(next)) {
                self.at += end + literal.len();
                return Ok(&rest[..end]);
            }
            if next.iter().any(|next| next.starts_with(after)) {
                break;
            }
        }
        Err(Unread::Incomplete)
    }

    /// The JSON value that comes next, as written.
    pub(crate) fn json(&mut self) -> Result<&'a str, Unread> {
        let rest = self.rest();
        let mut values = serde_json::Deserializer::from_str(rest).into_iter::<IgnoredAny>();
        match values.next() {
            Some(Ok(_)) => {
                let end = values.byte_offset();
                self.at += end;
                Ok(rest[..end].trim_start())
            }
            // serde_json calls a number without its digits malformed, not cut off
            Some(Err(error)) if !error.is_eof() && !rest.ends_with(['-', '+', '.', 'e', 'E']) => {
                Err(Unread::Malformed)
            }
            _ => Err(Unread::Incomplete),
        }
    }

    /// The text up to `literal`, which is read too.
    pub(crate) fn until(&mut self, literal: &str) -> Result<&'a str, Unread> {
        let rest = self.rest();
        let end = rest.find(literal).ok_or(Unread::Incomplete)?;
        self.at += end + literal.len();
        Ok(&rest[..end])
    }
}

/// The parts of a reply read so far. They only grow: text that may still turn out to be markup is held back.
pub(crate) struct ReplyReader {
    format: &'static ReplyFormat,
    tools: Vec<Tool>,
    section: Section,
    undecoded: Vec<u8>,
    held: String,
    reasoning: String,
    content: String,
    calls: Vec<ReplyCall>,
    // no call of the open calls section is read yet
    calls_fresh: bool,
    drop_newlines: bool,
    citations: CitationFilter,
}

impl ReplyReader {
    pub(crate) fn new(format: &'static ReplyFormat, tools: &[Tool]) -> Self {
        Self {
            format,
            tools: tools.to_vec(),
            section: Section::Start,
            undecoded: Vec::new(),
            held: String::new(),
            reasoning: String::new(),
            content: String::new(),
            calls: Vec::new(),
            calls_fresh: false,
            drop_newlines: false,
            citations: CitationFilter::default(),
        }
    }

    pub(crate) fn seed_from_prompt(&mut self, prompt: &str) {
        let prompt = prompt.trim_end();
        let opened = self.format.marks.iter().find(|mark| {
            matches!(mark.to, Section::Reasoning | Section::Content) && prompt.ends_with(mark.text)
        });
        if let Some(mark) = opened {
            self.enter(mark.to);
        }
    }

    pub(crate) fn leaves_opening_to_model(mut self, prompt: &str) -> bool {
        self.seed_from_prompt(prompt);
        self.section == Section::Start
    }

    pub(crate) fn read(&mut self, bytes: &[u8]) {
        self.undecoded.extend_from_slice(bytes);
        let bytes = std::mem::take(&mut self.undecoded);
        let mut rest = bytes.as_slice();
        for chunk in bytes.utf8_chunks() {
            self.held.push_str(chunk.valid());
            rest = &rest[chunk.valid().len() + chunk.invalid().len()..];
            let is_cut = rest.is_empty()
                && std::str::from_utf8(chunk.invalid())
                    .is_err_and(|error| error.error_len().is_none());
            if is_cut {
                self.undecoded = chunk.invalid().to_vec();
            } else if !chunk.invalid().is_empty() {
                self.held.push(char::REPLACEMENT_CHARACTER);
            }
        }
        self.advance(false);
    }

    /// Settles what was held back: the reply has ended.
    pub(crate) fn finish(&mut self) {
        if !self.undecoded.is_empty() {
            self.undecoded.clear();
            self.held.push(char::REPLACEMENT_CHARACTER);
        }
        self.advance(true);
        self.settle_citations();
        self.held.clear();
        self.section = Section::End;
    }

    fn advance(&mut self, ended: bool) {
        loop {
            let before = (self.section, self.held.len());
            match self.section {
                Section::Start | Section::Between => self.read_opening(ended),
                Section::Calls => self.read_calls(),
                Section::Reasoning | Section::Content | Section::Unreadable => {
                    self.read_text(ended);
                }
                Section::End => self.held.clear(),
            }
            if (self.section, self.held.len()) == before {
                return;
            }
        }
    }

    fn enter(&mut self, section: Section) {
        self.settle_citations();
        self.drop_newlines = self.format.framed_reasoning
            && (section == Section::Reasoning || self.section == Section::Reasoning);
        self.calls_fresh = section == Section::Calls;
        self.section = section;
    }

    fn marks(&self) -> impl Iterator<Item = &'static Mark> + use<> {
        let section = self.section;
        self.format
            .marks
            .iter()
            .filter(move |mark| mark.from.contains(&section))
    }

    /// The marker that `text` starts with, or whether it may still become one.
    fn mark_at_start(&self, text: &str) -> Result<Option<&'static Mark>, Unread> {
        if let Some(mark) = self.marks().find(|mark| text.starts_with(mark.text)) {
            Ok(Some(mark))
        } else if self.marks().any(|mark| mark.text.starts_with(text)) {
            Err(Unread::Incomplete)
        } else {
            Ok(None)
        }
    }

    fn read_opening(&mut self, ended: bool) {
        let text = self.held.trim_start();
        match self.mark_at_start(text) {
            Ok(Some(mark)) => {
                self.held = text[mark.text.len()..].to_string();
                self.enter(mark.to);
            }
            Ok(None) => self.enter(Section::Content),
            // after a part of the reply it can only be a marker cut short
            Err(_) if ended && self.is_unwritten() && !text.is_empty() && !self.is_markup(text) => {
                self.enter(Section::Content);
            }
            Err(_) => {}
        }
    }

    fn is_unwritten(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.calls.is_empty()
    }

    fn is_markup(&self, text: &str) -> bool {
        self.format
            .markup
            .iter()
            .any(|markup| text.trim_start_matches('\n').starts_with(markup))
    }

    fn read_text(&mut self, ended: bool) {
        let found = self
            .marks()
            .filter_map(|mark| self.held.find(mark.text).map(|at| (at, mark)))
            .min_by_key(|(at, mark)| (*at, std::cmp::Reverse(mark.text.len())));
        if let Some((at, mark)) = found {
            let end = at - self.gap_before(at, mark);
            self.place(end);
            self.held.drain(..at - end + mark.text.len());
            self.enter(mark.to);
            return;
        }
        let kept = self
            .marks()
            .map(|mark| {
                let partial = partial_suffix(&self.held, mark.text);
                let at = self.held.len() - partial;
                partial + self.gap_before(at, mark)
            })
            .max()
            .unwrap_or(0);
        if !ended {
            self.place(self.held.len() - kept);
            return;
        }
        let tail = &self.held[self.held.len() - kept..];
        let dropped = if self.is_markup(tail) { kept } else { 0 };
        self.place(self.held.len() - dropped);
    }

    /// The bytes ahead of `at` that belong to `mark` there.
    fn gap_before(&self, at: usize, mark: &Mark) -> usize {
        let newlines = at - self.held[..at].trim_end_matches('\n').len();
        if self.section == Section::Reasoning && self.format.framed_reasoning {
            newlines
        } else if mark.to == Section::Calls {
            newlines.min(self.format.calls_gap)
        } else {
            0
        }
    }

    /// Moves the first `len` held bytes to the open section.
    fn place(&mut self, len: usize) {
        let text = &self.held[..len];
        let text = if self.drop_newlines {
            text.trim_start_matches('\n')
        } else {
            text
        };
        self.drop_newlines &= text.is_empty();
        let part = match self.section {
            Section::Reasoning => Some(&mut self.reasoning),
            Section::Content => Some(&mut self.content),
            _ => None,
        };
        if let Some(part) = part {
            if self.format.cites {
                self.citations.read(text, part);
            } else {
                part.push_str(text);
            }
        }
        self.held.drain(..len);
    }

    /// Ends the open section's citations with it.
    fn settle_citations(&mut self) {
        let part = match self.section {
            Section::Reasoning => &mut self.reasoning,
            Section::Content => &mut self.content,
            _ => return,
        };
        self.citations.finish(part);
    }

    fn read_calls(&mut self) {
        let start = self.held.len() - self.held.trim_start().len();
        let text = &self.held[start..];
        match self.mark_at_start(text) {
            Ok(Some(mark)) => {
                self.held.drain(..start + mark.text.len());
                self.enter(mark.to);
                return;
            }
            Ok(None) => {}
            Err(_) => return,
        }
        match (self.format.read_calls)(text, &self.tools) {
            Ok((calls, used)) => {
                self.calls.extend(calls);
                self.held.drain(..start + used);
                self.calls_fresh = false;
            }
            Err(Unread::Incomplete) => {}
            Err(Unread::Malformed) => {
                tracing::warn!("Dropping a tool call that does not follow the model's format");
                self.section = Section::Unreadable;
            }
        }
    }
}

/// The length of the longest end of `text` that `marker` starts with, short of all of it.
fn partial_suffix(text: &str, marker: &str) -> usize {
    (1..marker.len().min(text.len() + 1))
        .rev()
        .find(|&len| text.as_bytes().ends_with(&marker.as_bytes()[..len]))
        .unwrap_or(0)
}

/// Reads whole replies through a [`ReplyReader`], with or without tools in the request.
pub(crate) struct ReplyToolCallStrategy {
    reader: ReplyReader,
    // bytes the model wrote, and those of them that no stop string holds back
    written: usize,
    visible: usize,
    sent_reasoning: usize,
    sent_content: usize,
}

/// Stands between a tool's namespace and its name where a model writes both.
const NAMESPACE_SEPARATOR: &str = "::";

fn tool_namespace(tool: &Tool) -> Option<&str> {
    given_namespace([&tool.extra, &tool.function.extra])
}

/// The `namespace` that a client gave beside a tool's function or in it, as a name or an object with one.
pub(crate) fn given_namespace<'a>(
    extras: impl IntoIterator<Item = &'a Map<String, Value>>,
) -> Option<&'a str> {
    let namespace = extras
        .into_iter()
        .find_map(|fields| fields.get("namespace").filter(|value| !value.is_null()))?;
    namespace.get("name").unwrap_or(namespace).as_str()
}

/// A tool's name with its namespace, as models that know namespaces are shown it.
pub(crate) fn qualified_name(tool: &Tool) -> String {
    let name = &tool.function.name;
    match tool_namespace(tool) {
        Some(namespace) if !name.contains(NAMESPACE_SEPARATOR) => {
            format!("{namespace}{NAMESPACE_SEPARATOR}{name}")
        }
        _ => name.clone(),
    }
}

impl ReplyToolCallStrategy {
    /// `tools` are the ones that may be called.
    pub(crate) fn new(format: &'static ReplyFormat, tools: &[Tool]) -> Self {
        Self {
            reader: ReplyReader::new(format, tools),
            written: 0,
            visible: 0,
            sent_reasoning: 0,
            sent_content: 0,
        }
    }

    /// The tool's own name and the namespace that `called` gives with it; `None` where it is no tool here.
    fn resolve<'a>(&self, called: &'a str) -> Option<(&'a str, Option<&'a str>)> {
        let mut tools = self.reader.tools.iter();
        if tools.any(|tool| tool.function.name == called) {
            return Some((called, None));
        }
        let (namespace, name) = called.split_once(NAMESPACE_SEPARATOR)?;
        let mut tools = self.reader.tools.iter();
        tools
            .any(|tool| tool.function.name == name && tool_namespace(tool) == Some(namespace))
            .then_some((name, Some(namespace)))
    }

    /// Calls and the end of their section, after `opening`.
    fn calls_grammar(&self, opening: &str, tools: &[Tool]) -> TopLevelGrammar {
        let format = self.reader.format;
        let mut grammar = ReplyGrammar::default();
        let call = (format.call_rule)(tools, &mut grammar);
        let opening = if opening.is_empty() {
            String::new()
        } else {
            lark_string(opening)
        };
        let close = lark_string(format.calls_close);
        grammar.build(&format!("{opening} ({call})+ {close}"))
    }
}

fn delta(text: &str, sent: &mut usize) -> Option<String> {
    let delta = text[*sent..].to_string();
    *sent = text.len();
    (!delta.is_empty()).then_some(delta)
}

fn non_empty(text: &str) -> Option<String> {
    (!text.is_empty()).then(|| text.to_string())
}

impl ToolCallStrategy for ReplyToolCallStrategy {
    fn observe_token(&mut self, _token: u32, bytes: &[u8]) {
        self.written += bytes.len();
    }

    fn observe_visible(&mut self, bytes: &[u8]) {
        self.visible += bytes.len();
        self.reader.read(bytes);
    }

    fn reads_whole_reply(&self) -> bool {
        true
    }

    fn seed_from_prompt(&mut self, prompt: &str) {
        self.reader.seed_from_prompt(prompt);
    }

    fn continuation_grammar(
        &mut self,
        _text: Option<&str>,
        tools: &[Tool],
    ) -> Option<TopLevelGrammar> {
        let reader = &self.reader;
        let is_opened = reader.section == Section::Calls && reader.calls_fresh;
        if tools.is_empty() || !is_opened || self.written != self.visible {
            return None;
        }
        let opening = reader.format.before_calls.strip_prefix(&reader.held)?;
        Some(self.calls_grammar(opening, tools))
    }

    fn required_grammar(&self, tools: &[Tool], _boundary: ToolCallBoundary) -> TopLevelGrammar {
        let reader = &self.reader;
        let format = reader.format;
        let opening = format!(
            "{}{}{}",
            (format.leave)(reader.section),
            format.calls_open,
            format.before_calls
        );
        // the model may have begun to write it
        let opening = opening.strip_prefix(&reader.held).unwrap_or(&opening);
        self.calls_grammar(opening, tools)
    }

    fn required_is_due(&self) -> bool {
        self.reader.section == Section::Between
    }

    fn has_reasoning(&self) -> bool {
        true
    }

    fn reasoning_tags(&self) -> Option<(&'static str, &'static str)> {
        self.reader.format.reasoning_tags
    }

    fn is_reasoning(&self) -> bool {
        self.reader.section == Section::Reasoning
    }

    fn is_answering(&self) -> bool {
        match self.reader.section {
            Section::Content => true,
            Section::Start => self.reader.format.answer_open.is_some(),
            _ => false,
        }
    }

    fn finalize(&mut self) {
        self.reader.finish();
    }

    fn content_delta(&mut self) -> Option<String> {
        delta(&self.reader.content, &mut self.sent_content)
    }

    fn reasoning_delta(&mut self) -> Option<String> {
        delta(&self.reader.reasoning, &mut self.sent_reasoning)
    }

    fn content(&self) -> Option<String> {
        non_empty(&self.reader.content)
    }

    fn reasoning_content(&self) -> Option<String> {
        non_empty(&self.reader.reasoning)
    }

    fn has_tool_calls(&self) -> bool {
        self.reader
            .calls
            .iter()
            .any(|call| self.resolve(&call.name).is_some())
    }

    fn stops_after_complete_tool_call(&self) -> bool {
        false
    }

    fn finalize_tool_calls(&mut self) -> Vec<ToolCallResponse> {
        std::mem::take(&mut self.reader.calls)
            .into_iter()
            .filter_map(|call| {
                let resolved = self.resolve(&call.name);
                if resolved.is_none() {
                    tracing::warn!("Dropping a call of `{}`, which is no tool here", call.name);
                }
                let (name, namespace) = resolved?;
                let function = CalledFunction {
                    name: name.to_string(),
                    arguments: call.arguments,
                };
                Some((function, namespace.map(str::to_string)))
            })
            .enumerate()
            .map(|(index, (function, namespace))| ToolCallResponse {
                index,
                id: format!("call-{}", Uuid::new_v4()),
                tp: ToolCallType::Function,
                function,
                namespace,
            })
            .collect()
    }
}
