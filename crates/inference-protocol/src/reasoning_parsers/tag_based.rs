//! Parser for tag-delimited reasoning blocks in model output.
//!
//! Models like DeepSeek R1, QwQ, SmolLM3, and Gemma 4 use tag pairs to wrap
//! chain-of-thought reasoning content. This module provides a single parameterized
//! parser (`TagReasoningContext`) that handles different tag formats:
//!
//! - **Think tags**: `<think>...</think>` (DeepSeek R1, QwQ, SmolLM3)
//! - **Channel tags**: `<|channel>thought\n...<channel|>` (Gemma 4)
//!
//! ## Behavior
//! - Content before the open tag goes to `content`
//! - Content inside the tag pair goes to `reasoning_content`
//! - Content after the close tag goes to `content`
//! - Multiple blocks are concatenated
//! - At EOS, treat unclosed blocks as reasoning

pub const THINK_OPEN_TAG: &str = "<think>";
pub const THINK_CLOSE_TAG: &str = "</think>";

// Granite 3.3's tags around the answer, plain text of several tokens each, which its thinking prompt asks for
const RESPONSE_OPEN_TAG: &str = "<response>";
const RESPONSE_CLOSE_TAG: &str = "</response>";
const RESPONSE_TAGS: &str = "<response></response>";

/// Seed-OSS; `<seed:cot_budget_reflect>` markers inside stay reasoning text.
pub const SEED_THINK_OPEN_TAG: &str = "<seed:think>";
pub const SEED_THINK_CLOSE_TAG: &str = "</seed:think>";

/// Apertus 1.5 inner reasoning markers.
pub const APERTUS_INNER_OPEN_TAG: &str = "<|inner_prefix|>";
pub const APERTUS_INNER_CLOSE_TAG: &str = "<|inner_suffix|>";

/// Mistral's control tokens around its reasoning.
pub const MISTRAL_THINK_OPEN_TAG: &str = "[THINK]";
pub const MISTRAL_THINK_CLOSE_TAG: &str = "[/THINK]";

/// K2 Horizon's reasoning tags at high, medium and low effort.
pub const IFM_THINK_TAGS: [(&str, &str); 3] = [
    ("<ifm|think>", "</ifm|think>"),
    ("<ifm|think_fast>", "</ifm|think_fast>"),
    ("<ifm|think_faster>", "</ifm|think_faster>"),
];

/// The bare channel token (used for template detection).
pub const CHANNEL_OPEN_TOKEN: &str = "<|channel>";
pub const CHANNEL_CLOSE_TOKEN: &str = "<channel|>";

/// Channel open delimiter - just the bare token, since `thought\n` is optional
/// per the model's `x-regex`: `<\|channel\>(?:thought\n)?(.+?)<channel\|>`.
pub const CHANNEL_OPEN_TAG: &str = "<|channel>";
/// Channel close delimiter (same as `CHANNEL_CLOSE_TOKEN`).
pub const CHANNEL_CLOSE_TAG: &str = "<channel|>";

// Gemma-family thinking convention (MedGemma 1.5 etc): reasoning is wrapped in
// repurposed unused tokens with a literal "thought\n" header, documented only in
// the model card, never in the template or tokenizer metadata.
pub const GEMMA_THOUGHT_OPEN_TAG: &str = "<unused94>";
pub const GEMMA_THOUGHT_CLOSE_TAG: &str = "<unused95>";

/// Kimi-VL-Thinking's tags: plain text of several tokens each, named only in the model card.
pub const KIMI_VL_THINK_OPEN_TAG: &str = "\u{25c1}think\u{25b7}";
pub const KIMI_VL_THINK_CLOSE_TAG: &str = "\u{25c1}/think\u{25b7}";

/// In the templates of Kimi K2, which has Kimi-VL's turns and media markers but not its tags.
const KIMI_K2_TOOL_CALLS: &str = "<|tool_calls_section_begin|>";

/// Inkling's thinking block: `<|message_model|><|content_thinking|>...<|end_message|>`, then the answer's blocks.
pub const INKLING_THINKING_TAG: &str = "<|content_thinking|>";
pub const INKLING_END_TAG: &str = "<|end_message|>";
/// Where a text block's content begins, the answer's included.
pub const INKLING_TEXT_TAG: &str = "<|content_text|>";
// a block's header tokens, which carry no text of the answer
const INKLING_BLOCK_MARKERS: &[&str] = &["<|message_model|>", INKLING_TEXT_TAG];
const INKLING_MESSAGE_MODEL: &str = "<|message_model|>";
// a block header ends at its content marker; a tool call's header is the tool's name, which its JSON repeats
const INKLING_HEADER_ENDS: &[&str] = &[
    INKLING_TEXT_TAG,
    INKLING_THINKING_TAG,
    "<|content_invoke_tool_json|>",
];

/// Takes the response tags off an answer they enclose: elsewhere they are the answer's own text.
#[derive(Default)]
struct ResponseTags {
    // text that may still turn out to be such a tag
    held: String,
    state: ResponseState,
}

#[derive(Default, PartialEq)]
enum ResponseState {
    #[default]
    Ahead,
    Enclosed,
    Bare,
}

impl ResponseTags {
    /// The part of the answer that `text` settles.
    fn read(&mut self, text: &str) -> String {
        self.held.push_str(text);
        if self.state == ResponseState::Ahead {
            let answer = self.held.trim_start();
            if let Some(enclosed) = answer.strip_prefix(RESPONSE_OPEN_TAG) {
                self.held = enclosed.to_string();
                self.state = ResponseState::Enclosed;
            } else if RESPONSE_OPEN_TAG.starts_with(answer) {
                return String::new();
            } else {
                self.state = ResponseState::Bare;
            }
        }
        let settled = match self.state {
            ResponseState::Enclosed => self.held.len() - self.closing_len(),
            _ => self.held.len(),
        };
        let held = self.held.split_off(settled);
        std::mem::replace(&mut self.held, held)
    }

    /// The length of the closing tag that the held text ends with, or of what may become one.
    fn closing_len(&self) -> usize {
        if let Some(answer) = self.held.trim_end().strip_suffix(RESPONSE_CLOSE_TAG) {
            return self.held.len() - answer.len();
        }
        (1..RESPONSE_CLOSE_TAG.len())
            .rev()
            .find(|&len| self.held.ends_with(&RESPONSE_CLOSE_TAG[..len]))
            .unwrap_or(0)
    }

    /// What is left once the reply has ended: a tag, or the start of one it was cut off in, is dropped.
    fn finish(&mut self) -> String {
        let held = std::mem::take(&mut self.held);
        if held.trim().len() > 1 {
            String::new()
        } else {
            held
        }
    }
}

/// Context for tracking tag-delimited reasoning parsing state within a sequence.
///
/// This provides incremental parsing of token streams containing reasoning tags,
/// with delta extraction for streaming responses. The open/close tag pair is
/// configurable, enabling reuse for both `<think>` tags and Gemma 4 channel tags.
pub struct TagReasoningContext {
    open_tag: String,
    close_tag: String,
    implicit_leading_reasoning_prefix: Option<String>,
    allow_implicit_leading_reasoning_prefix: bool,
    /// Optional prefix to strip from the start of each reasoning block
    /// (e.g., `"thought\n"` for Gemma 4 where it's optional per x-regex).
    reasoning_strip_prefix: Option<String>,
    /// Whether we still need to strip the reasoning prefix for the current block.
    pending_strip: bool,
    /// Accumulated final content (outside reasoning blocks)
    accumulated_content: String,
    /// Accumulated reasoning content (inside reasoning blocks)
    accumulated_reasoning: String,
    /// Whether we're currently inside a reasoning block
    in_think_block: bool,
    /// Buffer for handling partial tags split across token boundaries
    buffer: String,
    /// Length of content that has been sent (for delta tracking)
    sent_content_len: usize,
    /// Length of reasoning that has been sent (for delta tracking)
    sent_reasoning_len: usize,
    /// Buffer for handling incomplete UTF-8 byte sequences across token boundaries
    utf8_buffer: Vec<u8>,
    /// Special tokens dropped wherever they appear (each arrives whole, as one token's text)
    dropped_markers: &'static [&'static str],
    // text from this marker to the first of `header_ends` is dropped (Inkling's tool name before its JSON)
    header_open: Option<&'static str>,
    header_ends: &'static [&'static str],
    in_header: bool,
    /// Drops the start of a tag that the reply was cut off in; tags of one token are never cut.
    drops_cut_tags: bool,
    response_tags: Option<ResponseTags>,
}

impl TagReasoningContext {
    /// Create a new TagReasoningContext with default think tags.
    pub fn new() -> Self {
        Self::new_think_tags()
    }

    /// Create a TagReasoningContext for `<think>...</think>` tags.
    pub fn new_think_tags() -> Self {
        Self::with_tags(THINK_OPEN_TAG, THINK_CLOSE_TAG)
    }

    /// Starts inside the block when the prompt leaves one open, as the budget-0 generation prompt of some
    /// Seed-OSS templates (`<seed:think><seed:cot_budget_reflect>`) does.
    pub fn new_seed_think_tags(prompt: &str) -> Self {
        let mut ctx = Self::with_tags(SEED_THINK_OPEN_TAG, SEED_THINK_CLOSE_TAG);
        ctx.in_think_block = prompt.rfind(SEED_THINK_OPEN_TAG) > prompt.rfind(SEED_THINK_CLOSE_TAG);
        ctx
    }

    /// Apertus 1.5 `<|inner_prefix|>...<|inner_suffix|>` reasoning tags.
    pub fn new_apertus_inner_tags(prompt: &str) -> Self {
        let mut ctx = Self::with_tags(APERTUS_INNER_OPEN_TAG, APERTUS_INNER_CLOSE_TAG);
        ctx.in_think_block =
            prompt.rfind(APERTUS_INNER_OPEN_TAG) > prompt.rfind(APERTUS_INNER_CLOSE_TAG);
        ctx
    }

    /// Starts inside the block when the prompt leaves one open, as a prefilled reply may.
    pub fn new_mistral_think_tags(prompt: &str) -> Self {
        let mut ctx = Self::with_tags(MISTRAL_THINK_OPEN_TAG, MISTRAL_THINK_CLOSE_TAG);
        ctx.in_think_block = prompt.trim_end().ends_with(MISTRAL_THINK_OPEN_TAG);
        ctx
    }

    /// K2 Horizon's tags, named after its effort: the prompt opens the block.
    pub fn new_ifm_think_tags(prompt: &str) -> Self {
        let prompt = prompt.trim_end();
        let opened = IFM_THINK_TAGS
            .iter()
            .find(|(open, _)| prompt.ends_with(open));
        let (open, close) = opened.unwrap_or(&IFM_THINK_TAGS[0]);
        let mut ctx = Self::with_tags(open, close);
        ctx.in_think_block = opened.is_some();
        ctx
    }

    /// Create a TagReasoningContext for Gemma 4 channel tags.
    ///
    /// The open tag is `<|channel>` (bare token). The optional `thought\n`
    /// prefix that may follow is stripped from reasoning content, matching
    /// the model's `x-regex`: `<\|channel\>(?:thought\n)?(.+?)<channel\|>`.
    pub fn new_gemma_channel() -> Self {
        let mut ctx = Self::with_tags(CHANNEL_OPEN_TAG, CHANNEL_CLOSE_TAG);
        ctx.reasoning_strip_prefix = Some("thought\n".to_string());
        ctx
    }

    /// Create a Gemma 4 channel parser that also accepts a leading bare
    /// `thought\n` prefix before the first `<channel|>`.
    pub fn new_gemma_channel_with_implicit_thinking() -> Self {
        let mut ctx = Self::new_gemma_channel();
        ctx.implicit_leading_reasoning_prefix = Some("thought\n".to_string());
        ctx.allow_implicit_leading_reasoning_prefix = true;
        ctx
    }

    /// Create a parser for the Gemma thinking convention: `<unused94>thought\n...<unused95>`.
    /// Pass-through for models that never emit the tokens, so it is safe to attach family-wide.
    pub fn new_gemma_thought() -> Self {
        let mut ctx = Self::with_tags(GEMMA_THOUGHT_OPEN_TAG, GEMMA_THOUGHT_CLOSE_TAG);
        ctx.reasoning_strip_prefix = Some("thought\n".to_string());
        ctx
    }

    /// Create a parser for Kimi-VL's tags. Pass-through for its Instruct models, which never write them.
    pub fn new_kimi_vl() -> Self {
        let mut ctx = Self::with_tags(KIMI_VL_THINK_OPEN_TAG, KIMI_VL_THINK_CLOSE_TAG);
        ctx.drops_cut_tags = true;
        ctx
    }

    /// Create a parser for Inkling's blocks: the thinking block is the reasoning, the text blocks the content.
    pub fn new_inkling() -> Self {
        let mut ctx = Self::with_tags(INKLING_THINKING_TAG, INKLING_END_TAG);
        ctx.dropped_markers = INKLING_BLOCK_MARKERS;
        ctx.header_open = Some(INKLING_MESSAGE_MODEL);
        ctx.header_ends = INKLING_HEADER_ENDS;
        ctx
    }

    /// Create a TagReasoningContext that starts inside a think block.
    ///
    /// Use this when the chat template hardcodes `<think>` in the generation prompt,
    /// so the model's output starts inside the think block without an opening tag.
    pub fn new_in_think_block() -> Self {
        let mut ctx = Self::new_think_tags();
        ctx.in_think_block = true;
        ctx
    }

    /// Also takes off the tags around the answer, if `template` asks for them in `prompt`.
    pub fn with_response_tags(mut self, template: &str, prompt: &str) -> Self {
        let is_asked = template.contains(RESPONSE_TAGS) && prompt.contains(RESPONSE_TAGS);
        self.response_tags = is_asked.then(ResponseTags::default);
        self
    }

    fn push_content(&mut self, text: &str) {
        match &mut self.response_tags {
            Some(tags) => self.accumulated_content.push_str(&tags.read(text)),
            None => self.accumulated_content.push_str(text),
        }
    }

    /// The markers that open and close a reasoning block.
    pub fn tags(&self) -> (&str, &str) {
        (&self.open_tag, &self.close_tag)
    }

    fn with_tags(open: &str, close: &str) -> Self {
        Self {
            open_tag: open.to_string(),
            close_tag: close.to_string(),
            implicit_leading_reasoning_prefix: None,
            allow_implicit_leading_reasoning_prefix: false,
            reasoning_strip_prefix: None,
            pending_strip: false,
            accumulated_content: String::new(),
            accumulated_reasoning: String::new(),
            in_think_block: false,
            buffer: String::new(),
            sent_content_len: 0,
            sent_reasoning_len: 0,
            utf8_buffer: Vec::new(),
            dropped_markers: &[],
            header_open: None,
            header_ends: &[],
            in_header: false,
            drops_cut_tags: false,
            response_tags: None,
        }
    }

    /// Process incremental bytes from the model output.
    ///
    /// This method handles bytes that may contain incomplete UTF-8 sequences
    /// (e.g., multi-byte characters like emojis split across token boundaries).
    pub fn process_bytes(&mut self, bytes: &[u8]) {
        self.utf8_buffer.extend_from_slice(bytes);
        let buffer = std::mem::take(&mut self.utf8_buffer);
        let mut rest = buffer.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    self.process_text(text);
                    return;
                }
                Err(e) => {
                    let (valid, tail) = rest.split_at(e.valid_up_to());
                    if !valid.is_empty() {
                        // SAFETY: from_utf8 validated this prefix
                        self.process_text(unsafe { std::str::from_utf8_unchecked(valid) });
                    }
                    // an incomplete character waits for its next bytes; an invalid one reads as U+FFFD
                    let Some(invalid) = e.error_len() else {
                        self.utf8_buffer = tail.to_vec();
                        return;
                    };
                    self.process_text(char::REPLACEMENT_CHARACTER.encode_utf8(&mut [0; 4]));
                    rest = &tail[invalid..];
                }
            }
        }
    }

    fn drop_headers(&mut self, text: &str) -> String {
        let Some(open) = self.header_open else {
            return text.to_string();
        };
        let mut out = String::new();
        let mut rest = text;
        loop {
            if self.in_header {
                let end = self
                    .header_ends
                    .iter()
                    .filter_map(|marker| rest.find(marker))
                    .min();
                let Some(end) = end else {
                    return out;
                };
                self.in_header = false;
                rest = &rest[end..];
            } else {
                let Some(start) = rest.find(open) else {
                    out.push_str(rest);
                    return out;
                };
                out.push_str(&rest[..start + open.len()]);
                self.in_header = true;
                rest = &rest[start + open.len()..];
            }
        }
    }

    /// Process incremental text from the model output.
    ///
    /// This method handles text that may contain partial tags split across
    /// token boundaries by buffering potentially incomplete tags.
    pub fn process_text(&mut self, text: &str) {
        let text = self.drop_headers(text);
        let mut text = std::borrow::Cow::Borrowed(text.as_str());
        for marker in self.dropped_markers {
            if text.contains(marker) {
                text = std::borrow::Cow::Owned(text.replace(marker, ""));
            }
        }
        self.buffer.push_str(&text);

        // Process the buffer, looking for complete tags
        loop {
            if self.in_think_block {
                // Strip optional prefix (e.g., "thought\n") at the start of a
                // reasoning block. Handles the case where the prefix arrives
                // across multiple process_text() calls.
                if self.pending_strip
                    && let Some(ref prefix) = self.reasoning_strip_prefix
                {
                    if self.buffer.starts_with(prefix.as_str()) {
                        self.buffer = self.buffer[prefix.len()..].to_string();
                        self.pending_strip = false;
                    } else if prefix.starts_with(&self.buffer) {
                        // Buffer is a prefix of the strip-prefix - wait for more
                        break;
                    } else {
                        // Buffer doesn't match - no prefix to strip
                        self.pending_strip = false;
                    }
                }

                // Looking for close tag
                if let Some(end_pos) = self.buffer.find(&*self.close_tag) {
                    // Found closing tag - extract reasoning content before it
                    let reasoning = self.buffer[..end_pos].to_string();
                    self.accumulated_reasoning.push_str(&reasoning);
                    self.in_think_block = false;
                    // Remove processed part including the tag
                    let new_start = end_pos + self.close_tag.len();
                    self.buffer = self.buffer[new_start..].to_string();
                } else {
                    // No complete closing tag found
                    // Check if buffer might contain a partial closing tag at the end
                    let partial_len = self.potential_partial_tag_len_for(&self.close_tag);
                    if partial_len > 0 {
                        // Keep the potential partial tag in buffer, process the rest
                        let safe_len = self.buffer.len() - partial_len;
                        if safe_len > 0 {
                            let reasoning = self.buffer[..safe_len].to_string();
                            self.accumulated_reasoning.push_str(&reasoning);
                            self.buffer = self.buffer[safe_len..].to_string();
                        }
                    } else {
                        // No partial tag, process all content
                        let buf = std::mem::take(&mut self.buffer);
                        self.accumulated_reasoning.push_str(&buf);
                    }
                    break;
                }
            } else {
                if self.allow_implicit_leading_reasoning_prefix
                    && self.accumulated_content.is_empty()
                    && let Some(prefix) = &self.implicit_leading_reasoning_prefix
                {
                    if self.buffer.starts_with(prefix) {
                        self.in_think_block = true;
                        self.allow_implicit_leading_reasoning_prefix = false;
                        self.buffer = self.buffer[prefix.len()..].to_string();
                        continue;
                    }

                    if prefix.starts_with(&self.buffer) {
                        break;
                    }

                    self.allow_implicit_leading_reasoning_prefix = false;
                }

                let open_pos = self.buffer.find(&*self.open_tag);
                let close_pos = self.buffer.find(&*self.close_tag);
                // A bare close tag outside any reasoning block is a special-token artifact
                // (e.g. a dangling `<channel|>` right before EOS) - swallow it.
                if let Some(close_pos) = close_pos.filter(|&c| open_pos.is_none_or(|o| c < o)) {
                    let content = self.buffer[..close_pos].to_string();
                    self.push_content(&content);
                    self.buffer = self.buffer[close_pos + self.close_tag.len()..].to_string();
                    continue;
                }
                // Looking for open tag
                if let Some(start_pos) = open_pos {
                    // Found opening tag - extract content before it
                    let content = self.buffer[..start_pos].to_string();
                    self.push_content(&content);
                    self.in_think_block = true;
                    // Remove processed part including the tag
                    let new_start = start_pos + self.open_tag.len();
                    self.buffer = self.buffer[new_start..].to_string();
                    // Mark that we need to strip the optional prefix (e.g., "thought\n")
                    if self.reasoning_strip_prefix.is_some() {
                        self.pending_strip = true;
                    }
                } else {
                    // No complete opening tag found; hold back anything that could be the
                    // start of an opening OR closing tag split across token boundaries.
                    let partial_len = self
                        .potential_partial_tag_len_for(&self.open_tag)
                        .max(self.potential_partial_tag_len_for(&self.close_tag));
                    if partial_len > 0 {
                        // Keep the potential partial tag in buffer, process the rest
                        let safe_len = self.buffer.len() - partial_len;
                        if safe_len > 0 {
                            let content = self.buffer[..safe_len].to_string();
                            self.push_content(&content);
                            self.buffer = self.buffer[safe_len..].to_string();
                        }
                    } else {
                        // No partial tag, process all content
                        let buf = std::mem::take(&mut self.buffer);
                        self.push_content(&buf);
                    }
                    break;
                }
            }
        }
    }

    /// Check how many characters at the end of the buffer could be the start of a tag.
    ///
    /// Returns the length of the potential partial tag, or 0 if none.
    fn potential_partial_tag_len_for(&self, tag: &str) -> usize {
        let buffer_bytes = self.buffer.as_bytes();
        let tag_bytes = tag.as_bytes();

        // Check each possible suffix of the buffer
        for suffix_len in 1..=tag.len().min(self.buffer.len()) {
            let suffix_start = self.buffer.len() - suffix_len;
            let suffix = &buffer_bytes[suffix_start..];
            let tag_prefix = &tag_bytes[..suffix_len];

            if suffix == tag_prefix {
                return suffix_len;
            }
        }
        0
    }

    /// Get the content delta since the last call.
    ///
    /// Returns new content that hasn't been sent yet, or None if no new content.
    pub fn get_content_delta(&mut self) -> Option<String> {
        if self.accumulated_content.len() > self.sent_content_len {
            let delta = self.accumulated_content[self.sent_content_len..].to_string();
            self.sent_content_len = self.accumulated_content.len();
            if delta.is_empty() { None } else { Some(delta) }
        } else {
            None
        }
    }

    /// Get the reasoning delta since the last call.
    ///
    /// Returns new reasoning content that hasn't been sent yet, or None if no new content.
    pub fn get_reasoning_delta(&mut self) -> Option<String> {
        if self.accumulated_reasoning.len() > self.sent_reasoning_len {
            let delta = self.accumulated_reasoning[self.sent_reasoning_len..].to_string();
            self.sent_reasoning_len = self.accumulated_reasoning.len();
            if delta.is_empty() { None } else { Some(delta) }
        } else {
            None
        }
    }

    /// Get the accumulated content (outside reasoning blocks).
    ///
    /// Returns None if no content has been accumulated.
    pub fn content(&self) -> Option<String> {
        if self.accumulated_content.is_empty() {
            None
        } else {
            Some(self.accumulated_content.clone())
        }
    }

    /// Get the accumulated reasoning content (inside reasoning blocks).
    ///
    /// Returns None if no reasoning content has been accumulated.
    pub fn reasoning_content(&self) -> Option<String> {
        if self.accumulated_reasoning.is_empty() {
            None
        } else {
            Some(self.accumulated_reasoning.clone())
        }
    }

    /// Finalize parsing at end of stream.
    ///
    /// If there's an unclosed reasoning block, treat any remaining buffer
    /// content as reasoning. Otherwise, treat it as content.
    pub fn finalize(&mut self) {
        if self.drops_cut_tags && self.ends_in_tag() {
            self.buffer.clear();
            self.utf8_buffer.clear();
        }

        // First, flush any remaining UTF-8 bytes with replacement characters
        if !self.utf8_buffer.is_empty() {
            let text = String::from_utf8_lossy(&self.utf8_buffer);
            self.buffer.push_str(&text);
            self.utf8_buffer.clear();
        }

        if !self.buffer.is_empty() {
            if self.in_think_block {
                // Unclosed reasoning block - remaining buffer is reasoning
                self.accumulated_reasoning.push_str(&self.buffer);
            } else {
                // Not in reasoning block - remaining buffer is content
                let rest = std::mem::take(&mut self.buffer);
                self.push_content(&rest);
            }
            self.buffer.clear();
        }
        if let Some(tags) = &mut self.response_tags {
            self.accumulated_content.push_str(&tags.finish());
        }
    }

    /// Whether all that is held back is the start of a tag that may come next.
    fn ends_in_tag(&self) -> bool {
        let held = [self.buffer.as_bytes(), &self.utf8_buffer].concat();
        self.close_tag.as_bytes().starts_with(&held)
            || !self.in_think_block && self.open_tag.as_bytes().starts_with(&held)
    }

    /// Check if currently inside a reasoning block
    pub fn is_in_think_block(&self) -> bool {
        self.in_think_block
    }
}

impl Default for TagReasoningContext {
    fn default() -> Self {
        Self::new_think_tags()
    }
}

impl super::ReasoningParser for TagReasoningContext {
    fn process_bytes(&mut self, bytes: &[u8]) {
        Self::process_bytes(self, bytes);
    }

    fn finalize(&mut self) {
        Self::finalize(self);
    }

    fn get_content_delta(&mut self) -> Option<String> {
        Self::get_content_delta(self)
    }

    fn get_reasoning_delta(&mut self) -> Option<String> {
        Self::get_reasoning_delta(self)
    }

    fn content(&self) -> Option<String> {
        Self::content(self)
    }

    fn reasoning_content(&self) -> Option<String> {
        Self::reasoning_content(self)
    }

    fn open_block_end(&self) -> Option<&str> {
        self.in_think_block.then_some(self.close_tag.as_str())
    }
}

/// Gemma-family turn marker; the thinking convention is keyed to the family since the
/// templates carry no reasoning signal at all.
pub fn is_gemma_turn_template(template: &str) -> bool {
    template.contains("<start_of_turn>")
}

/// Kimi-VL's turns and media markers; its Thinking and Instruct models share a template that names no reasoning tags.
pub fn is_kimi_vl_template(template: &str) -> bool {
    template.contains("<|im_middle|>")
        && template.contains("<|media_start|>")
        && !template.contains(KIMI_K2_TOOL_CALLS)
}

/// Whether a template writes `<think>`: some only open the block, in the generation prompt.
pub fn is_think_tag_template(template: &str) -> bool {
    template.contains(THINK_OPEN_TAG)
}

pub fn is_inkling_template(template: &str) -> bool {
    template.contains("<|message_user|>") && template.contains(INKLING_THINKING_TAG)
}

pub fn is_mistral_think_template(template: &str) -> bool {
    template.contains(MISTRAL_THINK_OPEN_TAG) && template.contains(MISTRAL_THINK_CLOSE_TAG)
}

pub fn is_ifm_think_template(template: &str) -> bool {
    template.contains("ifm|think")
}

pub fn is_seed_think_template(template: &str) -> bool {
    template.contains(SEED_THINK_OPEN_TAG) && template.contains(SEED_THINK_CLOSE_TAG)
}

pub fn is_apertus_inner_template(template: &str) -> bool {
    template.contains(APERTUS_INNER_OPEN_TAG) && template.contains(APERTUS_INNER_CLOSE_TAG)
}

/// Check if a chat template uses Gemma 4 channel tags.
///
/// Returns true if the template contains both `<|channel>` and `<channel|>` markers.
pub fn is_channel_tag_template(template: &str) -> bool {
    template.contains(CHANNEL_OPEN_TOKEN) && template.contains(CHANNEL_CLOSE_TOKEN)
}

#[cfg(test)]
mod tests {
    #[test]
    fn mistral_control_tokens_split_the_reply() {
        let mut ctx = super::TagReasoningContext::new_mistral_think_tags("[INST]2+2?[/INST]");
        for chunk in ["[THINK]", "Add them.", "[/THINK]", "4"] {
            ctx.process_bytes(chunk.as_bytes());
        }
        assert_eq!(ctx.reasoning_content().as_deref(), Some("Add them."));
        assert_eq!(ctx.content().as_deref(), Some("4"));
    }

    #[test]
    fn response_tags_come_off_the_answer_they_enclose() {
        let asked = "Write your response between <response></response>.";
        let read = |template: &str, prompt: &str, reply: &str, size: usize| {
            let mut ctx =
                TagReasoningContext::new_think_tags().with_response_tags(template, prompt);
            let mut streamed = String::new();
            for chunk in reply.as_bytes().chunks(size) {
                ctx.process_bytes(chunk);
                streamed.extend(ctx.get_content_delta());
            }
            ctx.finalize();
            streamed.extend(ctx.get_content_delta());
            assert_eq!(ctx.content().unwrap_or_default(), streamed);
            (ctx.reasoning_content().unwrap_or_default(), streamed)
        };
        for (reply, reasoning, content) in [
            ("<think>Hm.</think><response>Hi.</response>", "Hm.", "Hi."),
            (
                "<think>Hm.</think>\n\n<response>\nHi.\n</response>\n",
                "Hm.",
                "\nHi.\n",
            ),
            ("<think>Hm.</think>\nHi.", "Hm.", "\nHi."),
            ("<response>Hi.</response>", "", "Hi."),
            ("<think>Hm.</think><response>Hi.", "Hm.", "Hi."),
            ("<think>Hm.</think><response>Hi.</resp", "Hm.", "Hi."),
            ("<think>Hm.</think><respo", "Hm.", ""),
            ("<think>Hm.</think><response>1 <", "Hm.", "1 <"),
            (
                "<think>Hm.</think><response>Put <response>x</response> there, </b>.</response>",
                "Hm.",
                "Put <response>x</response> there, </b>.",
            ),
            (
                "Send `<response>x</response>`: <response></response>",
                "",
                "Send `<response>x</response>`: <response></response>",
            ),
        ] {
            for size in 1..=reply.len() {
                let read = read(asked, asked, reply, size);
                assert_eq!(
                    read,
                    (reasoning.to_string(), content.to_string()),
                    "{reply}, {size}"
                );
            }
        }
        let reply = "<think>Hm.</think><response>Hi.</response>";
        for (template, prompt) in [("", asked), (asked, "")] {
            let kept = "<response>Hi.</response>".to_string();
            assert_eq!(read(template, prompt, reply, 3), ("Hm.".to_string(), kept));
        }
    }

    #[test]
    fn inkling_blocks_split_thinking_from_the_text_blocks() {
        let mut ctx = TagReasoningContext::new_inkling();
        for chunk in [
            "<|content_thinking|>",
            "Need one",
            " sentence.",
            "<|end_message|>",
            "<|message_model|>",
            "<|content_text|>",
            "Rayleigh",
            " scattering.",
            "<|end_message|>",
        ] {
            ctx.process_bytes(chunk.as_bytes());
        }
        ctx.finalize();
        assert_eq!(
            ctx.reasoning_content().as_deref(),
            Some("Need one sentence.")
        );
        assert_eq!(ctx.content().as_deref(), Some("Rayleigh scattering."));
    }

    #[test]
    fn inkling_tool_headers_leave_the_text() {
        let mut ctx = TagReasoningContext::new_inkling();
        for chunk in [
            "<|message_model|>",
            "<|content_text|>",
            "Checking.",
            "<|end_message|>",
            "<|message_model|>",
            "ba",
            "sh",
            "<|content_invoke_tool_json|>",
            r#"{"name":"bash","args":{}}"#,
            "<|end_message|>",
        ] {
            ctx.process_bytes(chunk.as_bytes());
        }
        ctx.finalize();
        assert_eq!(
            ctx.content().as_deref(),
            Some(r#"Checking.<|content_invoke_tool_json|>{"name":"bash","args":{}}"#)
        );
    }

    #[test]
    fn gemma_thought_convention_splits_and_strips() {
        let mut ctx = TagReasoningContext::new_gemma_thought();
        for chunk in [
            "<unused94>thought\n",
            "The user greeted me.",
            " Respond warmly.",
            "<unused95>",
            "Hello there!",
        ] {
            ctx.process_bytes(chunk.as_bytes());
        }
        ctx.finalize();
        assert_eq!(
            ctx.reasoning_content().as_deref(),
            Some("The user greeted me. Respond warmly.")
        );
        assert_eq!(ctx.content().as_deref(), Some("Hello there!"));
    }

    fn read(chunks: &[&[u8]]) -> (String, String) {
        let mut ctx = TagReasoningContext::new_kimi_vl();
        let (mut reasoning, mut content) = (String::new(), String::new());
        for chunk in chunks {
            ctx.process_bytes(chunk);
            reasoning.extend(ctx.get_reasoning_delta());
            content.extend(ctx.get_content_delta());
        }
        ctx.finalize();
        reasoning.extend(ctx.get_reasoning_delta());
        content.extend(ctx.get_content_delta());
        assert_eq!(ctx.reasoning_content().unwrap_or_default(), reasoning);
        assert_eq!(ctx.content().unwrap_or_default(), content);
        (reasoning, content)
    }

    #[test]
    fn kimi_vl_turns_are_told_from_those_of_kimi_k2() {
        let turns =
            "<|im_user|>user<|im_middle|><|media_start|>image<|media_content|><|media_end|>";
        assert!(is_kimi_vl_template(turns));
        assert!(!is_kimi_vl_template(&format!(
            "{turns}{KIMI_K2_TOOL_CALLS}"
        )));
        assert!(!is_kimi_vl_template("<|im_user|>user<|im_middle|>"));
    }

    // reply, reasoning, content
    const KIMI_VL_REPLIES: [(&str, &str, &str); 5] = [
        (
            "\u{25c1}think\u{25b7}Is 3 < 4? \u{2713} \u{25c1} \u{65e5}\u{25c1}/think\u{25b7}Yes \u{25b7} \u{1f600}.",
            "Is 3 < 4? \u{2713} \u{25c1} \u{65e5}",
            "Yes \u{25b7} \u{1f600}.",
        ),
        (
            "\u{25c1}think\u{25b7}\u{25c1}/think\u{25b7}Yes.",
            "",
            "Yes.",
        ),
        ("\u{25c1}think\u{25b7}Hm, \u{65e5}", "Hm, \u{65e5}", ""),
        ("Yes \u{25c1}thin\u{25b7}.", "", "Yes \u{25c1}thin\u{25b7}."),
        ("<think>Yes.</think>", "", "<think>Yes.</think>"),
    ];

    #[test]
    fn kimi_vl_replies_split_the_same_however_they_arrive() {
        for (reply, reasoning, content) in KIMI_VL_REPLIES {
            let expected = (reasoning.to_string(), content.to_string());
            let bytes = reply.as_bytes();
            for size in 1..=bytes.len() {
                let chunks = bytes.chunks(size).collect::<Vec<_>>();
                assert_eq!(read(&chunks), expected, "{size} bytes at a time");
                let (first, second) = bytes.split_at(size);
                assert_eq!(read(&[first, second]), expected, "split at {size}");
            }
        }
    }

    #[test]
    fn a_kimi_vl_reply_cut_off_anywhere_shows_no_tag() {
        for (reply, reasoning, content) in KIMI_VL_REPLIES {
            for end in 0..reply.len() {
                // a character cut in half reads as U+FFFD, unless a tag may start with it
                let (cut_reasoning, cut_content) = read(&[&reply.as_bytes()[..end]]);
                let begins = |cut: &str, whole: &str| {
                    whole.starts_with(cut.trim_end_matches(char::REPLACEMENT_CHARACTER))
                };
                assert!(begins(&cut_reasoning, reasoning), "{end}: {cut_reasoning}");
                assert!(begins(&cut_content, content), "{end}: {cut_content}");
            }
        }
    }

    #[test]
    fn seed_budget_reflections_stay_in_reasoning() {
        let mut ctx = TagReasoningContext::new_seed_think_tags("<seed:bos>assistant\n");
        for chunk in [
            "<seed:think>",
            "Add the numbers.",
            "<seed:cot_budget_reflect>I have used 129 tokens, and there are 383 tokens remaining.</seed:cot_budget_reflect>",
            " Done.</seed:",
            "think>",
            "The sum is 4.",
        ] {
            ctx.process_bytes(chunk.as_bytes());
        }
        ctx.finalize();
        assert_eq!(
            ctx.reasoning_content().as_deref(),
            Some(
                "Add the numbers.<seed:cot_budget_reflect>I have used 129 tokens, and there are 383 tokens remaining.</seed:cot_budget_reflect> Done."
            )
        );
        assert_eq!(ctx.content().as_deref(), Some("The sum is 4."));
    }

    #[test]
    fn k2_horizon_reasons_in_the_block_its_prompt_opens() {
        for (open, close) in super::IFM_THINK_TAGS {
            let prompt = format!("<|ifm|im_start|>assistant\n{open}\n");
            let mut ctx = TagReasoningContext::new_ifm_think_tags(&prompt);
            assert_eq!(ctx.tags(), (open, close));
            ctx.process_text(&format!("Hm.{close}Yes."));
            ctx.finalize();
            assert_eq!(ctx.reasoning_content().as_deref(), Some("Hm."));
            assert_eq!(ctx.content().as_deref(), Some("Yes."));
        }
    }

    #[test]
    fn a_prompt_left_inside_a_seed_think_block_starts_in_reasoning() {
        let open = "<seed:bos>assistant\n<seed:think><seed:cot_budget_reflect>";
        let closed = "<seed:bos>assistant\n<seed:think>budget 0</seed:think>";
        for (prompt, reasoning, content) in [
            (open, Some("Budget 0.</seed:cot_budget_reflect>\n"), "Blue."),
            (closed, None, "Budget 0.</seed:cot_budget_reflect>\nBlue."),
        ] {
            let mut ctx = TagReasoningContext::new_seed_think_tags(prompt);
            ctx.process_bytes(b"Budget 0.</seed:cot_budget_reflect>\n");
            ctx.process_bytes(if reasoning.is_some() {
                b"</seed:think>Blue."
            } else {
                b"Blue."
            });
            ctx.finalize();
            assert_eq!(ctx.reasoning_content().as_deref(), reasoning, "{prompt}");
            assert_eq!(ctx.content().as_deref(), Some(content), "{prompt}");
        }
    }

    #[test]
    fn gemma_thought_passthrough_for_plain_models() {
        let mut ctx = TagReasoningContext::new_gemma_thought();
        ctx.process_bytes(b"Hello there! How can I help?");
        ctx.finalize();
        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(
            ctx.content().as_deref(),
            Some("Hello there! How can I help?")
        );
    }

    use super::*;

    // Think Tag Tests

    #[test]
    fn test_simple_think_block() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>reasoning here</think>final content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning here".to_string()));
        assert_eq!(ctx.content(), Some("final content".to_string()));
    }

    #[test]
    fn test_content_before_think() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("prefix content<think>reasoning</think>suffix");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("prefix contentsuffix".to_string()));
    }

    #[test]
    fn test_multiple_think_blocks() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>first</think>content<think>second</think>more");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("firstsecond".to_string()));
        assert_eq!(ctx.content(), Some("contentmore".to_string()));
    }

    #[test]
    fn test_incremental_parsing() {
        let mut ctx = TagReasoningContext::new();

        // Simulate tokens arriving one at a time
        ctx.process_text("<th");
        ctx.process_text("ink>");
        ctx.process_text("reas");
        ctx.process_text("oning");
        ctx.process_text("</th");
        ctx.process_text("ink>");
        ctx.process_text("final");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("final".to_string()));
    }

    #[test]
    fn test_unclosed_think_block() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>reasoning without closing tag");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("reasoning without closing tag".to_string())
        );
        assert_eq!(ctx.content(), None);
    }

    #[test]
    fn test_no_think_blocks() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("just regular content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), Some("just regular content".to_string()));
    }

    #[test]
    fn test_delta_tracking() {
        let mut ctx = TagReasoningContext::new();

        ctx.process_text("content1");
        assert_eq!(ctx.get_content_delta(), Some("content1".to_string()));
        assert_eq!(ctx.get_content_delta(), None); // Already sent

        ctx.process_text("content2");
        assert_eq!(ctx.get_content_delta(), Some("content2".to_string()));

        ctx.process_text("<think>reasoning");
        assert_eq!(ctx.get_reasoning_delta(), Some("reasoning".to_string()));
    }

    #[test]
    fn test_partial_tag_at_boundary() {
        let mut ctx = TagReasoningContext::new();

        // Tag split across multiple tokens
        ctx.process_text("content<");
        // The '<' should be buffered, not yet added to content
        ctx.process_text("think>reasoning</think>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("contentdone".to_string()));
    }

    #[test]
    fn test_is_think_tag_template() {
        assert!(is_think_tag_template(
            "template with <think>content</think>"
        ));
        assert!(!is_think_tag_template("template without tags"));
        assert!(is_think_tag_template(
            "{% if add_generation_prompt %}{{ '<role>ASSISTANT</role><think>\n' }}{% endif %}"
        ));
        assert!(!is_think_tag_template("template with only </think>"));
    }

    #[test]
    fn test_empty_think_block() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think></think>content");
        ctx.finalize();

        // Empty reasoning block results in empty string, which returns None
        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), Some("content".to_string()));
    }

    #[test]
    fn test_nested_angle_brackets() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>some <xml> tags inside</think>final");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("some <xml> tags inside".to_string())
        );
        assert_eq!(ctx.content(), Some("final".to_string()));
    }

    #[test]
    fn test_emoji_in_content() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("Hello \u{1f600} world");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("Hello \u{1f600} world".to_string()));
    }

    #[test]
    fn test_emoji_split_across_bytes() {
        let mut ctx = TagReasoningContext::new();
        // Emoji is encoded as bytes: [0xF0, 0x9F, 0x98, 0x80]
        // Simulate it being split across multiple token boundaries
        ctx.process_bytes(b"Hi ");
        ctx.process_bytes(&[0xF0, 0x9F]); // First half of emoji
        ctx.process_bytes(&[0x98, 0x80]); // Second half of emoji
        ctx.process_bytes(b" there");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("Hi \u{1f600} there".to_string()));
    }

    #[test]
    fn test_emoji_in_think_block() {
        let mut ctx = TagReasoningContext::new();
        ctx.process_text("<think>thinking \u{1f914} hard</think>result \u{2728}");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("thinking \u{1f914} hard".to_string())
        );
        assert_eq!(ctx.content(), Some("result \u{2728}".to_string()));
    }

    #[test]
    fn test_emoji_split_across_think_boundary() {
        let mut ctx = TagReasoningContext::new();
        // Emoji at the boundary of think tag
        ctx.process_bytes(b"<think>reason");
        ctx.process_bytes(&[0xF0, 0x9F]); // First half
        ctx.process_bytes(&[0x98, 0x80]); // Second half
        ctx.process_bytes(b"</think>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reason\u{1f600}".to_string()));
        assert_eq!(ctx.content(), Some("done".to_string()));
    }

    #[test]
    fn test_multibyte_characters_incremental() {
        let mut ctx = TagReasoningContext::new();
        // Test with various multi-byte characters
        // is 3 bytes: [0xE4, 0xB8, 0xAD]
        ctx.process_bytes(&[0xE4]);
        ctx.process_bytes(&[0xB8]);
        ctx.process_bytes(&[0xAD]);
        ctx.process_bytes(b" text");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("\u{4e2d} text".to_string()));
    }

    #[test]
    fn test_new_in_think_block() {
        // Simulate when chat template hardcodes <think> in generation prompt
        // Model output starts inside think block without opening tag
        let mut ctx = TagReasoningContext::new_in_think_block();
        ctx.process_text("reasoning here</think>final content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning here".to_string()));
        assert_eq!(ctx.content(), Some("final content".to_string()));
    }

    #[test]
    fn test_new_in_think_block_unclosed() {
        // Model output inside think block that never closes
        let mut ctx = TagReasoningContext::new_in_think_block();
        ctx.process_text("reasoning without closing tag");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("reasoning without closing tag".to_string())
        );
        assert_eq!(ctx.content(), None);
    }

    // Gemma Channel Tag Tests

    #[test]
    fn test_simple_channel_block() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nreasoning here<channel|>final content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning here".to_string()));
        assert_eq!(ctx.content(), Some("final content".to_string()));
    }

    #[test]
    fn test_no_channel_blocks() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("just regular content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), Some("just regular content".to_string()));
    }

    #[test]
    fn test_multiple_channel_blocks() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text(
            "<|channel>thought\nfirst<channel|>content<|channel>thought\nsecond<channel|>more",
        );
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("firstsecond".to_string()));
        assert_eq!(ctx.content(), Some("contentmore".to_string()));
    }

    #[test]
    fn test_channel_incremental_parsing() {
        let mut ctx = TagReasoningContext::new_gemma_channel();

        // Simulate tokens arriving one at a time
        ctx.process_text("<|chan");
        ctx.process_text("nel>thought\n");
        ctx.process_text("reas");
        ctx.process_text("oning");
        ctx.process_text("<chan");
        ctx.process_text("nel|>");
        ctx.process_text("final");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("final".to_string()));
    }

    #[test]
    fn test_unclosed_channel_block() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nreasoning without closing tag");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("reasoning without closing tag".to_string())
        );
        assert_eq!(ctx.content(), None);
    }

    #[test]
    fn test_empty_channel_block() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\n<channel|>content");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), Some("content".to_string()));
    }

    #[test]
    fn test_content_before_channel() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("prefix<|channel>thought\nreasoning<channel|>suffix");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("prefixsuffix".to_string()));
    }

    #[test]
    fn test_channel_delta_tracking() {
        let mut ctx = TagReasoningContext::new_gemma_channel();

        ctx.process_text("content1");
        assert_eq!(ctx.get_content_delta(), Some("content1".to_string()));
        assert_eq!(ctx.get_content_delta(), None); // Already sent

        ctx.process_text("content2");
        assert_eq!(ctx.get_content_delta(), Some("content2".to_string()));

        ctx.process_text("<|channel>thought\nreasoning");
        assert_eq!(ctx.get_reasoning_delta(), Some("reasoning".to_string()));
        assert_eq!(ctx.get_reasoning_delta(), None); // Already sent

        ctx.process_text(" more reasoning");
        assert_eq!(
            ctx.get_reasoning_delta(),
            Some(" more reasoning".to_string())
        );
    }

    #[test]
    fn test_partial_open_tag_at_boundary() {
        let mut ctx = TagReasoningContext::new_gemma_channel();

        // Tag split across multiple tokens
        ctx.process_text("content<|");
        // The '<|' should be buffered, not yet added to content
        ctx.process_text("channel>thought\nreasoning<channel|>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("contentdone".to_string()));
    }

    #[test]
    fn test_partial_close_tag_at_boundary() {
        let mut ctx = TagReasoningContext::new_gemma_channel();

        ctx.process_text("<|channel>thought\nreasoning<chan");
        ctx.process_text("nel|>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("done".to_string()));
    }

    #[test]
    fn test_channel_emoji_in_content() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("Hello \u{1f600} world");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("Hello \u{1f600} world".to_string()));
    }

    #[test]
    fn test_channel_emoji_split_across_bytes() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        // Emoji is encoded as bytes: [0xF0, 0x9F, 0x98, 0x80]
        ctx.process_bytes(b"Hi ");
        ctx.process_bytes(&[0xF0, 0x9F]); // First half of emoji
        ctx.process_bytes(&[0x98, 0x80]); // Second half of emoji
        ctx.process_bytes(b" there");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("Hi \u{1f600} there".to_string()));
    }

    #[test]
    fn test_emoji_in_channel_block() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nthinking \u{1f914} hard<channel|>result \u{2728}");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("thinking \u{1f914} hard".to_string())
        );
        assert_eq!(ctx.content(), Some("result \u{2728}".to_string()));
    }

    #[test]
    fn test_emoji_split_across_channel_boundary() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_bytes(b"<|channel>thought\nreason");
        ctx.process_bytes(&[0xF0, 0x9F]); // First half
        ctx.process_bytes(&[0x98, 0x80]); // Second half
        ctx.process_bytes(b"<channel|>done");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reason\u{1f600}".to_string()));
        assert_eq!(ctx.content(), Some("done".to_string()));
    }

    #[test]
    fn test_channel_multibyte_characters_incremental() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        // is 3 bytes: [0xE4, 0xB8, 0xAD]
        ctx.process_bytes(&[0xE4]);
        ctx.process_bytes(&[0xB8]);
        ctx.process_bytes(&[0xAD]);
        ctx.process_bytes(b" text");
        ctx.finalize();

        assert_eq!(ctx.content(), Some("\u{4e2d} text".to_string()));
    }

    #[test]
    fn test_is_channel_tag_template() {
        assert!(is_channel_tag_template(
            "template with <|channel>thought\ncontent<channel|>"
        ));
        assert!(!is_channel_tag_template("template without tags"));
        assert!(!is_channel_tag_template("template with only <|channel>"));
        assert!(!is_channel_tag_template("template with only <channel|>"));
    }

    #[test]
    fn test_is_in_channel() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        assert!(!ctx.is_in_think_block());

        ctx.process_text("<|channel>thought\n");
        assert!(ctx.is_in_think_block());

        ctx.process_text("reasoning<channel|>");
        assert!(!ctx.is_in_think_block());
    }

    #[test]
    fn test_nested_angle_brackets_in_reasoning() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nsome <xml> tags inside<channel|>final");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("some <xml> tags inside".to_string())
        );
        assert_eq!(ctx.content(), Some("final".to_string()));
    }

    #[test]
    fn an_invalid_byte_in_reasoning_does_not_hide_the_close_tag() {
        let mut ctx = TagReasoningContext::new_in_think_block();
        ctx.process_bytes(b"a\xffb</think>{}");
        ctx.finalize();
        assert_eq!(ctx.reasoning_content().as_deref(), Some("a\u{fffd}b"));
        assert_eq!(ctx.content().as_deref(), Some("{}"));
    }

    #[test]
    fn test_newlines_in_reasoning() {
        let mut ctx = TagReasoningContext::new_gemma_channel();
        ctx.process_text("<|channel>thought\nline1\nline2\nline3<channel|>answer");
        ctx.finalize();

        assert_eq!(
            ctx.reasoning_content(),
            Some("line1\nline2\nline3".to_string())
        );
        assert_eq!(ctx.content(), Some("answer".to_string()));
    }

    #[test]
    fn test_gemma_implicit_leading_thought_prefix() {
        let mut ctx = TagReasoningContext::new_gemma_channel_with_implicit_thinking();
        ctx.process_text("thought\nreasoning here<channel|>final answer");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning here".to_string()));
        assert_eq!(ctx.content(), Some("final answer".to_string()));
    }

    #[test]
    fn test_gemma_implicit_leading_thought_prefix_incremental() {
        let mut ctx = TagReasoningContext::new_gemma_channel_with_implicit_thinking();
        ctx.process_text("tho");
        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(ctx.content(), None);

        ctx.process_text("ught\nreason");
        ctx.process_text("ing<channel|>answer");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), Some("reasoning".to_string()));
        assert_eq!(ctx.content(), Some("answer".to_string()));
    }

    #[test]
    fn test_gemma_implicit_leading_thought_prefix_falls_back_to_content() {
        let mut ctx = TagReasoningContext::new_gemma_channel_with_implicit_thinking();
        ctx.process_text("The answer starts immediately.");
        ctx.finalize();

        assert_eq!(ctx.reasoning_content(), None);
        assert_eq!(
            ctx.content(),
            Some("The answer starts immediately.".to_string())
        );
    }
}
