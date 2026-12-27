use std::sync::Arc;

use anyhow::{Context, Result};
use either::Either;
use indexmap::IndexMap;

use crate::{MessageContent, Pipeline, Tool, request::ReasoningEffort};

use inference_nn::prompt_text::{TextOrigin, encode_prompt, guard_prompt};
use inference_protocol::chat_template::{
    BeginEndUnkPadTok, ChatTemplateRequestError, PromptOrigin, render_chat_template,
};

use super::{InputsProcessor, text_models_inputs_processor};

#[derive(Clone, Copy)]
pub enum MessagesAction {
    // For idefics2, others which use the "new" openai format
    Keep,
    // Gemma 4 is trained with audio after the instruction.
    KeepWithAudioAfterText,
    // For everything else
    FlattenOnlyText,
    // A template that writes this placeholder itself renders media from the content parts; others see text only.
    KeepIfTemplateWrites(&'static str),
}

/// Processor for messages.
/// Also includes method to retrieve the input processor for processing inputs for the
/// model.
pub trait Processor {
    /// Get the tokens and the untokenized prompt, which is for [`encode_prompt`] to encode again.
    /// `add_special_tokens` should usually be true.
    #[allow(clippy::too_many_arguments)]
    fn process(
        &self,
        pipeline: &dyn Pipeline,
        messages: Vec<IndexMap<String, MessageContent>>,
        add_generation_prompt: bool,
        add_special_tokens: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<ReasoningEffort>,
        tools: Vec<Tool>,
    ) -> Result<(Vec<u32>, String)> {
        // for message in messages.iter_mut() {
        //     if message["role"].as_ref().left().is_some_and(|x| x == "tool") {
        //         message["role"] = Either::Left("ipython".to_string());
        //         message["content"] = Either::Left(format!(
        //             "{{\"output\": \"{}\"}}",
        //             message["content"].as_ref().unwrap_left()
        //         ));
        //     }
        // }

        default_process(
            pipeline,
            messages,
            add_generation_prompt,
            add_special_tokens,
            enable_thinking,
            reasoning_effort,
            self,
            tools,
        )
    }
    fn inputs_processor(&self) -> Arc<dyn InputsProcessor>;
    /// The text that stands for one image in a prompt the caller renders itself (a decision template), which the
    /// inputs processor expands as it does a chat template's.
    fn image_placeholder(&self) -> Option<String> {
        None
    }
    /// As `image_placeholder`, for one audio clip.
    fn audio_placeholder(&self) -> Option<String> {
        None
    }
    fn retain_prefix_cached_images(&self) -> bool {
        false
    }
    fn get_special_tokens(&self) -> &[&'static str];
    fn template_action(&self) -> MessagesAction;
    /// The control tokens that a message may spell because this model's own prompts are written with them.
    fn user_control_tokens(&self) -> &[&'static str] {
        &[]
    }
    /// What the model's own processor writes ahead of every rendered prompt.
    fn prompt_prefix(&self) -> &'static str {
        ""
    }
}

/// Helper function to extract token string from BeginEndUnkPadTok
fn extract_token_string(token: &BeginEndUnkPadTok) -> String {
    match &token.0 {
        Either::Left(lit) => lit.clone(),
        Either::Right(added) => added.content.clone(),
    }
}

/// Flatten a content field to extract only text from structured content
fn flatten_content(content: MessageContent) -> MessageContent {
    match content {
        Either::Left(_) => content,
        Either::Right(content_rows) => {
            // Find the first "text" field in the content rows
            content_rows
                .into_iter()
                .find_map(|content_row| {
                    content_row
                        .get("text")
                        .and_then(|v| v.as_str())
                        .map(|s| Either::Left(s.to_string()))
                })
                .unwrap_or(Either::Right(Vec::new()))
        }
    }
}

fn move_audio_after_text(content: MessageContent) -> MessageContent {
    let Either::Right(content_rows) = content else {
        return content;
    };
    let (mut non_audio, audio): (Vec<_>, Vec<_>) = content_rows
        .into_iter()
        .partition(|row| row.get("type").and_then(|value| value.as_str()) != Some("audio"));
    non_audio.extend(audio);
    Either::Right(non_audio)
}

/// Body of the default [`Processor::process`], split out so a processor that only needs to massage
/// the messages first can reuse the rest instead of restating the tokenizer handling.
#[allow(clippy::too_many_arguments)]
pub(crate) fn default_process(
    pipeline: &dyn Pipeline,
    messages: Vec<IndexMap<String, MessageContent>>,
    add_generation_prompt: bool,
    add_special_tokens: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
    processor: &(impl Processor + ?Sized),
    tools: Vec<Tool>,
) -> Result<(Vec<u32>, String)> {
    let prompt = apply_chat_template(
        pipeline,
        messages,
        add_generation_prompt,
        enable_thinking,
        reasoning_effort,
        processor,
        tools,
    )?;
    // Templates own their special tokens (HF apply_chat_template convention): when
    // the rendered prompt already starts with bos, letting the tokenizer add it
    // again doubles it (gemma-family tokenizers add bos in their post-processor).
    let add_special_tokens = add_special_tokens
        && !pipeline
            .get_chat_template()
            .and_then(|t| t.bos_tok())
            .is_some_and(|bos| prompt.starts_with(&bos));
    let tokenizer = prompt_tokenizer(pipeline)?;
    Ok((
        encode_prompt(&tokenizer, &prompt, add_special_tokens)?,
        prompt,
    ))
}

fn prompt_tokenizer(pipeline: &dyn Pipeline) -> Result<Arc<tokenizers::Tokenizer>> {
    pipeline
        .tokenizer()
        .with_context(|| "A chat prompt requires the model to have a tokenizer.")
}

/// The prompt of a conversation, in which the text of its messages and tools cannot become a control token.
pub(crate) fn apply_chat_template(
    pipeline: &dyn Pipeline,
    messages: Vec<IndexMap<String, MessageContent>>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
    processor: &(impl Processor + ?Sized),
    tools: Vec<Tool>,
) -> Result<String> {
    let chat_template = pipeline
        .get_chat_template()
        .with_context(|| "`apply_chat_template` expects the pipeline to have a chat template.")?;
    let template = chat_template
        .chat_template
        .as_ref()
        .with_context(|| "The selected model does not define a chat template.")?;
    let action = match processor.template_action() {
        MessagesAction::KeepIfTemplateWrites(placeholder) => {
            let writes = match &template.0 {
                Either::Left(text) => text.contains(placeholder),
                Either::Right(named) => named
                    .iter()
                    .flat_map(|t| t.values())
                    .any(|t| t.contains(placeholder)),
            };
            if writes {
                MessagesAction::Keep
            } else {
                MessagesAction::FlattenOnlyText
            }
        }
        action => action,
    };
    let messages = match action {
        MessagesAction::Keep | MessagesAction::KeepIfTemplateWrites(_) => messages,
        MessagesAction::KeepWithAudioAfterText => messages
            .into_iter()
            .map(|message| {
                message
                    .into_iter()
                    .map(|(key, value)| {
                        let value = if key == "content" {
                            move_audio_after_text(value)
                        } else {
                            value
                        };
                        (key, value)
                    })
                    .collect()
            })
            .collect(),
        MessagesAction::FlattenOnlyText => {
            // This is really only for image models. If they need to flatten it s.t. they only see
            // the text, do that.
            messages
                .into_iter()
                .map(|message| {
                    message
                        .into_iter()
                        .map(|(key, value)| {
                            let new_value = if key == "content" {
                                flatten_content(value)
                            } else {
                                value
                            };
                            (key, new_value)
                        })
                        .collect()
                })
                .collect()
        }
    };

    let bos_tok = chat_template.bos_token.as_ref().map(extract_token_string);
    let eos_tok = chat_template.eos_token.as_ref().map(extract_token_string);
    let unk_tok = chat_template.unk_token.as_ref().map(extract_token_string);

    let rendered = render_chat_template(
        messages,
        add_generation_prompt,
        enable_thinking,
        reasoning_effort,
        template,
        bos_tok,
        eos_tok,
        unk_tok,
        tools,
    )?;
    let origin = match rendered.origin {
        PromptOrigin::Ranges(ranges) => TextOrigin::Ranges(ranges),
        PromptOrigin::Texts(texts) => TextOrigin::Texts(texts),
    };
    let prompt = guard_prompt(
        &*prompt_tokenizer(pipeline)?,
        &rendered.text,
        &origin,
        &rendered.breaks,
        processor.user_control_tokens(),
    )
    .map_err(|error| ChatTemplateRequestError(error.to_string()))?;
    Ok(format!("{}{prompt}", processor.prompt_prefix()))
}

pub struct BasicProcessor;

impl Processor for BasicProcessor {
    fn inputs_processor(&self) -> Arc<dyn InputsProcessor> {
        Arc::new(text_models_inputs_processor::TextInputsProcessor)
    }
    fn get_special_tokens(&self) -> &[&'static str] {
        &[]
    }
    fn template_action(&self) -> MessagesAction {
        MessagesAction::Keep
    }
}

#[cfg(test)]
mod tests {
    use either::Either;
    use indexmap::IndexMap;
    use serde_json::Value;

    use super::move_audio_after_text;

    #[test]
    fn moves_audio_after_text_without_reordering_other_parts() {
        let content = Either::Right(vec![
            IndexMap::from([("type".to_string(), Value::String("image".to_string()))]),
            IndexMap::from([
                ("type".to_string(), Value::String("audio".to_string())),
                ("id".to_string(), Value::String("first".to_string())),
            ]),
            IndexMap::from([("type".to_string(), Value::String("video".to_string()))]),
            IndexMap::from([
                ("type".to_string(), Value::String("text".to_string())),
                ("text".to_string(), Value::String("transcribe".to_string())),
            ]),
            IndexMap::from([
                ("type".to_string(), Value::String("audio".to_string())),
                ("id".to_string(), Value::String("second".to_string())),
            ]),
        ]);

        let Either::Right(parts) = move_audio_after_text(content) else {
            panic!("expected multimodal content");
        };
        let types = parts
            .iter()
            .map(|part| part.get("type").and_then(Value::as_str).unwrap())
            .collect::<Vec<_>>();
        let audio_ids = parts
            .iter()
            .filter_map(|part| part.get("id").and_then(Value::as_str))
            .collect::<Vec<_>>();

        assert_eq!(types, ["image", "video", "text", "audio", "audio"]);
        assert_eq!(audio_ids, ["first", "second"]);
    }

    #[test]
    fn leaves_string_content_unchanged() {
        let content = Either::Left("hello".to_string());
        assert_eq!(move_audio_after_text(content.clone()), content);
    }
}
