//! Encoding a rendered prompt in which only the chat template may write control tokens.
//!
//! The prompt is encoded joined, as reference implementations do. Where a control token is spelled by the
//! conversation's text, or partly by it, the prompt carries a character inside the spelling that nothing matches and
//! that is dropped before the text is tokenized, so whoever searches or encodes the prompt again sees text there too.

use std::{borrow::Cow, ops::Range};

use anyhow::Result;
use tokenizers::{
    AddedToken, Encoding, Model, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer,
    SplitDelimiterBehavior, Tokenizer, pattern::Pattern,
};

use crate::media_inputs::processor::MediaSequence;

/// Inside a control token's spelling that is text. Unicode reserves U+FDD0 to U+FDEF for a program's own use.
pub const TEXT_GUARD: char = '\u{fdd0}';
/// Where the text on both sides is tokenized apart.
const TOKEN_BREAK: char = '\u{fdd1}';
/// Each round guards every spelling it finds, and more only appear when spellings overlap.
const MAX_GUARD_ROUNDS: usize = 32;
/// The part of a spelling two texts can share without the prompt being refused when nothing says who wrote it.
const LEAST_PART: usize = 2;

/// What follows the bracket of a control token, besides letters and digits.
const OPENED_BY: [char; 4] = ['|', '/', '_', '\u{ff5c}'];

/// Placeholders that inputs processors search the prompt for and that are not added tokens of every tokenizer.
const PLACEHOLDERS: &[&str] = &[
    "<image>",
    "</image>",
    "<video>",
    "<|image_",
    "<|audio_",
    "<SpeechHere>",
    "]<]image[>[",
    "]<]video[>[",
    "<|kimi_image_placeholder|>",
    "<|kimi_k25_video_placeholder|>",
    "<|glm5v_video_placeholder|>",
];

/// HTML tags that tokenizers (Gemma 3's) have as tokens for text.
#[rustfmt::skip]
const HTML_TAGS: &[&str] = &[
    "a", "b", "blockquote", "body", "br", "button", "caption", "code", "col", "colgroup", "dd", "div", "dl", "dt", "em",
    "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "head", "header", "hr", "html", "i", "img", "input", "label",
    "li", "link", "main", "meta", "nav", "ol", "option", "p", "pre", "s", "script", "section", "select", "small", "span",
    "strong", "style", "sub", "sup", "table", "tbody", "td", "textarea", "tfoot", "th", "thead", "title", "tr", "u", "ul",
];

/// Text a tokenizer has no token for becomes one of these, sometimes by its normalizer; they structure nothing.
const UNKNOWN_TOKENS: &[&str] = &["<unk>", "[UNK]"];

type AddedTokens = ahash::AHashMap<u32, AddedToken>;

/// Who wrote a rendered prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextOrigin {
    /// The byte ranges that are the conversation's text; the template wrote the rest.
    Ranges(Vec<Range<usize>>),
    /// Only the conversation's texts are known, not where they went.
    Texts(Vec<String>),
}

/// Whether `token` structures a prompt, as opposed to an added token for text: digits, runs of whitespace, HTML tags
/// or words, which tokenizers also list among their added tokens and which match in text as they always did.
pub fn is_control(token: &AddedToken) -> bool {
    let content = token.content.trim();
    if token.special {
        return content.contains(|c: char| !c.is_alphanumeric() && c != '\u{2581}');
    }
    let tag = content
        .strip_prefix('<')
        .and_then(|tag| tag.strip_suffix('>'))
        .map(|tag| tag.strip_prefix('/').unwrap_or(tag));
    content.contains(['<', '>', '[', ']', '|', '\u{ff5c}'])
        && content.contains(char::is_alphanumeric)
        && !tag.is_some_and(|tag| HTML_TAGS.contains(&tag))
}

fn is_allowed(allowed: &[&str], content: &str) -> bool {
    allowed
        .iter()
        .any(|token| *token == content || token.ends_with('_') && content.starts_with(token))
}

fn overlaps(ranges: &[Range<usize>], range: &Range<usize>) -> bool {
    let next = ranges.partition_point(|text| text.end <= range.start);
    ranges.get(next).is_some_and(|text| text.start < range.end)
}

fn without_whitespace(prompt: &str, range: Range<usize>) -> Range<usize> {
    let matched = &prompt[range.clone()];
    let start = range.start + (matched.len() - matched.trim_start().len());
    start..start + matched.trim().len()
}

/// `prompt` with `mark` at each of `positions`, which are in order, and `texts` moved along.
fn insert(prompt: &str, mark: char, positions: &[usize], texts: &mut [Range<usize>]) -> String {
    let mut marked = String::with_capacity(prompt.len() + positions.len() * mark.len_utf8());
    let mut last = 0;
    for &at in positions {
        marked.push_str(&prompt[last..at]);
        marked.push(mark);
        last = at;
    }
    marked.push_str(&prompt[last..]);
    let moved = |at: usize, before: bool| {
        let passed = positions.partition_point(|&position| {
            if before {
                position < at
            } else {
                position <= at
            }
        });
        at + passed * mark.len_utf8()
    };
    for text in texts {
        *text = moved(text.start, false)..moved(text.end, true);
    }
    marked
}

/// The rendered `prompt` as everything past the template gets it. Encode it with [`encode_prompt`]. `breaks` are the
/// positions the template asked to be tokenized apart, and `allowed` the control tokens this model's users may write, a trailing
/// underscore standing for all that start so.
pub fn guard_prompt(
    tokenizer: &Tokenizer,
    prompt: &str,
    origin: &TextOrigin,
    breaks: &[usize],
    allowed: &[&str],
) -> Result<String> {
    let mut prompt = without_marks(prompt, '\u{fffd}');
    let texts = match origin {
        TextOrigin::Ranges(texts) => texts,
        TextOrigin::Texts(texts) => {
            refuse_spelled(tokenizer, texts, allowed)?;
            &Vec::new()
        }
    };
    let mut texts = texts.clone();
    if !breaks.is_empty() {
        prompt = insert(&prompt, TOKEN_BREAK, breaks, &mut texts).into();
    }
    if texts.is_empty() {
        return Ok(prompt.into_owned());
    }
    for _ in 0..MAX_GUARD_ROUNDS {
        let spelled = spelled_in_text(tokenizer, &prompt, &texts, allowed);
        if spelled.is_empty() {
            return Ok(prompt.into_owned());
        }
        prompt = insert(&prompt, TEXT_GUARD, &spelled, &mut texts).into();
    }
    anyhow::bail!("a message spells control tokens that this model's tokenizer cannot take as text")
}

/// Where to guard `prompt`: after the first character of each control token or placeholder that touches the text.
fn spelled_in_text(
    tokenizer: &Tokenizer,
    prompt: &str,
    texts: &[Range<usize>],
    allowed: &[&str],
) -> Vec<usize> {
    let vocabulary = tokenizer.get_added_vocabulary();
    let tokens = vocabulary.get_added_tokens_decoder();
    let normalizer = tokenizer.get_normalizer();
    let found = vocabulary.extract_and_normalize(normalizer, prompt);
    let after_first = |at: usize| at + prompt[at..].chars().next().map_or(0, char::len_utf8);
    let mut positions = Vec::new();
    for (piece, (start, end), matched) in
        found.get_splits(OffsetReferential::Original, OffsetType::Byte)
    {
        let token = matched
            .as_ref()
            .and_then(|matched| tokens.get(&matched.first()?.id));
        if let Some(token) = token {
            let range = without_whitespace(prompt, start..end);
            if is_control(token) && !is_allowed(allowed, &token.content) && overlaps(texts, &range)
            {
                positions.push(after_first(range.start));
            }
        } else if normalizer.is_some()
            && piece != &prompt[start..end]
            && spells_control(tokenizer, piece, allowed)
        {
            // only the normalized text spells it, so which characters do is not known
            positions.extend(
                prompt[start..end]
                    .char_indices()
                    .map(|(at, c)| start + at..start + at + c.len_utf8())
                    .filter(|c| overlaps(texts, c) && !prompt[c.start..].starts_with(TEXT_GUARD))
                    .filter(|c| !prompt[c.end..].starts_with(TEXT_GUARD))
                    .map(|c| c.end),
            );
        }
    }
    for placeholder in PLACEHOLDERS {
        positions.extend(
            prompt
                .match_indices(placeholder)
                .filter(|(at, _)| overlaps(texts, &(*at..at + placeholder.len())))
                .map(|(at, _)| after_first(at)),
        );
    }
    positions.sort_unstable();
    positions.dedup();
    positions
}

/// Whether `normalized`, which is past the normalizer, has a control token's spelling without a guard in it.
fn spells_control(tokenizer: &Tokenizer, normalized: &str, allowed: &[&str]) -> bool {
    let vocabulary = tokenizer.get_added_vocabulary();
    let tokens = vocabulary.get_added_tokens_decoder();
    vocabulary
        .extract_and_normalize(None::<&tokenizers::NormalizerWrapper>, normalized)
        .get_splits(OffsetReferential::Original, OffsetType::None)
        .iter()
        .filter_map(|(_, _, matched)| tokens.get(&matched.as_ref()?.first()?.id))
        .any(|token| {
            let content = token.content.as_str();
            is_control(token) && !is_allowed(allowed, content) && !UNKNOWN_TOKENS.contains(&content)
        })
}

/// The spellings of the tokenizer's control tokens, longest first.
pub fn control_spellings(tokenizer: &Tokenizer) -> Vec<String> {
    let tokens = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    let mut spellings = tokens
        .values()
        .filter(|token| is_control(token) && token.content.trim().chars().count() > 1)
        .map(|token| token.content.trim().to_string())
        .collect::<Vec<_>>();
    spellings.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    spellings
}

/// `text` with a guard in each of `spellings` it has, for a prompt laid out where the tokenizer is not at hand.
pub fn guard_spellings(text: &str, spellings: &[String]) -> String {
    let mut text = without_marks(text, '\u{fffd}').into_owned();
    for spelling in spellings {
        let mut guarded = spelling.clone();
        guarded.insert(
            spelling.chars().next().map_or(0, char::len_utf8),
            TEXT_GUARD,
        );
        // one that overlaps another is left for the next pass
        while text.contains(spelling.as_str()) {
            text = text.replace(spelling.as_str(), &guarded);
        }
    }
    text
}

/// As [`guard_spellings`], with each spelling also tokenized apart from the text around it, as Transformers encodes a
/// chat with `sanitize_control_tokens`. `spellings` are longest first.
pub fn isolate_spellings(text: &str, spellings: &[String]) -> String {
    let text = without_marks(text, '\u{fffd}');
    let opens = spellings
        .iter()
        .filter_map(|spelling| spelling.chars().next())
        .collect::<ahash::AHashSet<_>>();
    let mut isolated = String::with_capacity(text.len());
    let mut rest = &*text;
    while let Some(c) = rest.chars().next() {
        let (body, after) = rest.split_at(c.len_utf8());
        let spelling = opens
            .contains(&c)
            .then(|| spellings.iter().find(|s| rest.starts_with(s.as_str())))
            .flatten();
        let Some(spelling) = spelling else {
            isolated.push(c);
            rest = after;
            continue;
        };
        let (tail, after) = rest[body.len()..].split_at(spelling.len() - body.len());
        isolated.push(TOKEN_BREAK);
        isolated.push_str(body);
        isolated.push(TEXT_GUARD);
        isolated.push_str(tail);
        isolated.push(TOKEN_BREAK);
        rest = after;
    }
    isolated
}

/// `text` with a guard wherever a control token's spelling could open, for a prompt laid out with no tokenizer at hand.
pub fn guard_openings(text: &str) -> String {
    let text = without_marks(text, '\u{fffd}');
    let mut guarded = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        guarded.push(c);
        let opens = |next: &char| next.is_alphanumeric() || OPENED_BY.contains(next);
        if matches!(c, '<' | '[') && chars.peek().is_some_and(opens) {
            guarded.push(TEXT_GUARD);
        }
    }
    guarded
}

/// A piece of a prompt put together without a chat template.
#[derive(Debug, Clone, Copy)]
pub enum PromptPiece<'a> {
    /// What the engine writes, control tokens included
    Engine(&'a str),
    /// What a user wrote, in which nothing is a control token
    Text(&'a str),
}

/// The token ids of `pieces` joined, without the tokenizer's own tokens around them.
pub fn encode_prompt_pieces(tokenizer: &Tokenizer, pieces: &[PromptPiece<'_>]) -> Result<Vec<u32>> {
    let mut prompt = String::new();
    let mut texts = Vec::new();
    for piece in pieces {
        let start = prompt.len();
        match piece {
            PromptPiece::Engine(text) => prompt.push_str(text),
            PromptPiece::Text(text) => {
                // marks a user wrote are replaced here, so that the ranges hold
                prompt.push_str(&without_marks(text, '\u{fffd}'));
                texts.push(start..prompt.len());
            }
        }
    }
    let prompt = guard_prompt(tokenizer, &prompt, &TextOrigin::Ranges(texts), &[], &[])?;
    encode_prompt(tokenizer, &prompt, false)
}

/// Fails when one of `texts` spells a control token or enough of one that the prompt could complete it.
fn refuse_spelled(tokenizer: &Tokenizer, texts: &[String], allowed: &[&str]) -> Result<()> {
    let tokens = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    for token in tokens.values().filter(|token| is_control(token)) {
        let content = token.content.trim();
        if is_allowed(allowed, content) {
            continue;
        }
        let parts = || {
            content
                .char_indices()
                .map(|(at, _)| at)
                .filter(|&at| at >= LEAST_PART && content.len() - at >= LEAST_PART)
        };
        let spelled = texts.iter().any(|text| {
            text.contains(content)
                || parts()
                    .any(|at| text.ends_with(&content[..at]) || text.starts_with(&content[at..]))
        });
        anyhow::ensure!(
            !spelled,
            "a message spells `{content}`, which this chat template could turn into a control token"
        );
    }
    Ok(())
}

fn without_marks(prompt: &str, replacement: char) -> Cow<'_, str> {
    if prompt.contains([TEXT_GUARD, TOKEN_BREAK]) {
        Cow::Owned(prompt.replace(
            [TEXT_GUARD, TOKEN_BREAK],
            replacement.encode_utf8(&mut [0; 4]),
        ))
    } else {
        Cow::Borrowed(prompt)
    }
}

/// The prompt as text, for people and logs.
pub fn readable_prompt(prompt: &str) -> Cow<'_, str> {
    if prompt.contains([TEXT_GUARD, TOKEN_BREAK]) {
        Cow::Owned(prompt.replace([TEXT_GUARD, TOKEN_BREAK], ""))
    } else {
        Cow::Borrowed(prompt)
    }
}

/// The token ids of a prompt from [`guard_prompt`], or of any text, where they are `Tokenizer::encode_fast`'s.
pub fn encode_prompt(
    tokenizer: &Tokenizer,
    prompt: &str,
    add_special_tokens: bool,
) -> Result<Vec<u32>> {
    let encoding = encode_prompt_as(tokenizer, prompt, add_special_tokens, OffsetType::None)?;
    Ok(encoding.get_ids().to_vec())
}

/// As [`encode_prompt`], with the bytes of `prompt` each token stands for: whole characters, which the tokens that share
/// one repeat.
pub fn encode_prompt_offsets(
    tokenizer: &Tokenizer,
    prompt: &str,
    add_special_tokens: bool,
) -> Result<(Vec<u32>, Vec<Range<usize>>)> {
    let encoding = encode_prompt_as(tokenizer, prompt, add_special_tokens, OffsetType::Byte)?;
    let offsets = encoding.get_offsets().iter();
    Ok((
        encoding.get_ids().to_vec(),
        offsets.map(|&(start, end)| start..end).collect(),
    ))
}

fn encode_prompt_as(
    tokenizer: &Tokenizer,
    prompt: &str,
    add_special_tokens: bool,
    offsets: OffsetType,
) -> Result<Encoding> {
    let encode = |apart: bool| encode_pieces(tokenizer, prompt, add_special_tokens, apart, offsets);
    let encoded = match encode(false).map_err(anyhow::Error::msg)? {
        Some(encoding) => Some(encoding),
        None => encode(true).map_err(anyhow::Error::msg)?,
    };
    encoded.ok_or_else(|| anyhow::anyhow!("text of the prompt became a control token"))
}

/// `None` when the model made a control token out of plain text, which `apart` prevents.
fn encode_pieces(
    tokenizer: &Tokenizer,
    prompt: &str,
    add_special_tokens: bool,
    apart: bool,
    offsets: OffsetType,
) -> tokenizers::Result<Option<Encoding>> {
    let vocabulary = tokenizer.get_added_vocabulary();
    let tokens = vocabulary.get_added_tokens_decoder();
    let spelled = readable_prompt(prompt);
    let mut pieces = vocabulary.extract_and_normalize(tokenizer.get_normalizer(), prompt);
    if prompt.contains(TOKEN_BREAK) {
        pieces.split(|_, piece| piece.split(TOKEN_BREAK, SplitDelimiterBehavior::Removed))?;
    }
    if prompt.contains(TEXT_GUARD) {
        pieces.normalize(|piece| {
            piece.filter(|c| c != TEXT_GUARD);
            Ok(())
        })?;
    }
    if apart {
        let control = tokens
            .values()
            .filter(|token| is_control(token))
            .map(|token| token.content.as_str())
            .collect::<Vec<_>>();
        pieces
            .split(|_, piece| piece.split(Spellings(&control), SplitDelimiterBehavior::Isolated))?;
    }
    let written = control_count(&pieces, tokens, &spelled);
    if let Some(pre_tokenizer) = tokenizer.get_pre_tokenizer() {
        pre_tokenizer.pre_tokenize(&mut pieces)?;
    }
    tokenizer
        .get_model()
        .tokenize_in_pretokenized(&mut pieces, None)?;
    if control_count(&pieces, tokens, &spelled) != written {
        return Ok(None);
    }
    let encoding = pieces.into_encoding(None, 0, offsets)?;
    let encoding = tokenizer.post_process(encoding, None, add_special_tokens)?;
    Ok(Some(encoding))
}

/// How many control tokens stand for their own spelling. `spelled` is the prompt as text.
fn control_count(pieces: &PreTokenizedString, tokens: &AddedTokens, spelled: &str) -> usize {
    pieces
        .get_splits(OffsetReferential::Original, OffsetType::None)
        .iter()
        .filter_map(|(text, _, made)| Some((text, made.as_ref()?)))
        .flat_map(|(text, made)| made.iter().map(move |piece| (text, piece)))
        .filter_map(|(text, piece)| Some((text, tokens.get(&piece.id)?)))
        .filter(|(text, token)| is_control(token) && text.contains(token.content.trim()))
        .filter(|(_, token)| {
            let content = token.content.as_str();
            !UNKNOWN_TOKENS.contains(&content) || spelled.contains(content)
        })
        .count()
}

/// Cuts text after the first character of every spelling of these tokens.
struct Spellings<'a>(&'a [&'a str]);

impl Pattern for Spellings<'_> {
    fn find_matches(&self, inside: &str) -> tokenizers::Result<Vec<((usize, usize), bool)>> {
        let mut cuts = vec![0, inside.len()];
        for spelling in self.0 {
            let first = spelling.chars().next().map_or(0, char::len_utf8);
            cuts.extend(inside.match_indices(spelling).map(|(at, _)| at + first));
        }
        cuts.sort_unstable();
        cuts.dedup();
        Ok(cuts
            .windows(2)
            .map(|cut| ((cut[0], cut[1]), false))
            .collect())
    }
}

/// The prompt of `seq` with its placeholders in place, for processors that expand them and encode it again: the text of
/// its tokens, or the rendered prompt where that text would lose what is a control token and what only spells one.
pub fn sequence_prompt(tokenizer: &Tokenizer, seq: &dyn MediaSequence) -> Result<String> {
    let decode = |ids: &[u32]| tokenizer.decode(ids, false).map_err(anyhow::Error::msg);
    let prompt = seq.get_initial_prompt();
    if !prompt.contains(TEXT_GUARD) {
        return decode(seq.get_toks());
    }
    let without = encode_prompt(tokenizer, prompt, false)?;
    let ids = seq.get_toks();
    // what the tokenizer put around the prompt, such as a BOS
    let around = ids
        .windows(without.len())
        .position(|window| window == without)
        .map(|start| (&ids[..start], &ids[start + without.len()..]));
    let Some((before, after)) = around else {
        anyhow::bail!("the tokens of a prompt are not those of its text")
    };
    Ok(format!("{}{prompt}{}", decode(before)?, decode(after)?))
}

/// [`sequence_prompt`] of each sequence. One without placeholders left to expand gives its text only.
pub fn sequence_prompts(
    tokenizer: &Tokenizer,
    seqs: &[&mut dyn MediaSequence],
) -> Result<Vec<String>> {
    seqs.iter()
        .map(|seq| {
            if seq.multimodal().has_changed_prompt || !(seq.has_images() || seq.has_videos()) {
                tokenizer
                    .decode(seq.get_toks(), false)
                    .map_err(anyhow::Error::msg)
            } else {
                sequence_prompt(tokenizer, &**seq)
            }
        })
        .collect()
}
