//! ## OpenAI compatible functionality.

use std::{
    collections::{BTreeMap, HashMap},
    ops::Deref,
};

use crate::{
    AgentPermission, CodeExecutionPermission, Tool, ToolType,
    request::{
        ApproximateUserLocation, AudioReplyFormat, ImageGenerationResponseFormat,
        LlguidanceGrammar, ReasoningEffort, SearchContextSize, WebSearchContentType,
        WebSearchFilters, WebSearchImageSettings, WebSearchOptions, WebSearchReturnTokenBudget,
        WebSearchUserLocation,
    },
    tools::{AllowedToolChoice, ToolChoice, reply::given_namespace},
};
use anyhow::{Result, bail};
use either::Either;
use indexmap::IndexMap;
use inference_json::{FromJson, JsonError, from_value};
use serde::Serialize;
use serde_json::Value;
use utoipa::{
    PartialSchema, ToSchema,
    openapi::{ArrayBuilder, ObjectBuilder, OneOfBuilder, RefOr, Schema, Type, schema::SchemaType},
};

/// Inner content structure for messages that can be either a string or key-value pairs
#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct MessageInnerContent(
    #[serde(with = "either::serde_untagged")] pub Either<String, HashMap<String, String>>,
);

// The impl Deref was preventing the Derive ToSchema and #[schema] macros from
// properly working, so manually impl ToSchema
impl PartialSchema for MessageInnerContent {
    fn schema() -> RefOr<Schema> {
        RefOr::T(message_inner_content_schema())
    }
}

impl ToSchema for MessageInnerContent {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((
            MessageInnerContent::name().into(),
            MessageInnerContent::schema(),
        ));
    }
}

impl Deref for MessageInnerContent {
    type Target = Either<String, HashMap<String, String>>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Function for MessageInnerContent Schema generation to handle `Either`
fn message_inner_content_schema() -> Schema {
    Schema::OneOf(
        OneOfBuilder::new()
            // Either::Left - simple string
            .item(Schema::Object(
                ObjectBuilder::new()
                    .schema_type(SchemaType::Type(Type::String))
                    .build(),
            ))
            // Either::Right - object with string values
            .item(Schema::Object(
                ObjectBuilder::new()
                    .schema_type(SchemaType::Type(Type::Object))
                    .additional_properties(Some(RefOr::T(Schema::Object(
                        ObjectBuilder::new()
                            .schema_type(SchemaType::Type(Type::String))
                            .build(),
                    ))))
                    .build(),
            ))
            .build(),
    )
}

/// Message content that can be either simple text or complex structured content
#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct MessageContent(
    #[serde(with = "either::serde_untagged")]
    Either<String, Vec<HashMap<String, MessageInnerContent>>>,
);

// The impl Deref was preventing the Derive ToSchema and #[schema] macros from
// properly working, so manually impl ToSchema
impl PartialSchema for MessageContent {
    fn schema() -> RefOr<Schema> {
        RefOr::T(message_content_schema())
    }
}

impl ToSchema for MessageContent {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((MessageContent::name().into(), MessageContent::schema()));
    }
}

impl MessageContent {
    /// Create a new MessageContent from a string
    pub fn from_text(text: String) -> Self {
        MessageContent(Either::Left(text))
    }

    /// Create a new MessageContent from multimodal parts
    pub fn from_parts(parts: Vec<HashMap<String, MessageInnerContent>>) -> Self {
        MessageContent(Either::Right(parts))
    }

    /// Plain text content, if this is not multimodal parts
    pub fn as_text(&self) -> Option<String> {
        match &self.0 {
            Either::Left(text) => Some(text.clone()),
            Either::Right(_) => None,
        }
    }

    /// Create a text content part for multimodal messages
    pub fn text_part(text: String) -> HashMap<String, MessageInnerContent> {
        let mut part = HashMap::new();
        part.insert(
            "type".to_string(),
            MessageInnerContent(Either::Left("text".to_string())),
        );
        part.insert("text".to_string(), MessageInnerContent(Either::Left(text)));
        part
    }

    /// Create an image URL content part for multimodal messages
    pub fn image_url_part(url: String) -> HashMap<String, MessageInnerContent> {
        let mut part = HashMap::new();
        part.insert(
            "type".to_string(),
            MessageInnerContent(Either::Left("image_url".to_string())),
        );
        let mut image_url_obj = HashMap::new();
        image_url_obj.insert("url".to_string(), url);
        part.insert(
            "image_url".to_string(),
            MessageInnerContent(Either::Right(image_url_obj)),
        );
        part
    }

    /// Create an image URL content part with detail level
    pub fn image_url_part_with_detail(
        url: String,
        detail: String,
    ) -> HashMap<String, MessageInnerContent> {
        let mut part = HashMap::new();
        part.insert(
            "type".to_string(),
            MessageInnerContent(Either::Left("image_url".to_string())),
        );
        let mut image_url_obj = HashMap::new();
        image_url_obj.insert("url".to_string(), url);
        image_url_obj.insert("detail".to_string(), detail);
        part.insert(
            "image_url".to_string(),
            MessageInnerContent(Either::Right(image_url_obj)),
        );
        part
    }

    pub fn audio_url_part(url: String) -> HashMap<String, MessageInnerContent> {
        HashMap::from([
            (
                "type".to_string(),
                MessageInnerContent(Either::Left("audio_url".to_string())),
            ),
            (
                "audio_url".to_string(),
                MessageInnerContent(Either::Right(HashMap::from([("url".to_string(), url)]))),
            ),
        ])
    }

    pub fn file_part(
        file_id: Option<String>,
        file_data: Option<String>,
        file_url: Option<String>,
        filename: Option<String>,
    ) -> HashMap<String, MessageInnerContent> {
        let mut part = HashMap::new();
        part.insert(
            "type".to_string(),
            MessageInnerContent(Either::Left("file".to_string())),
        );
        let mut file_obj = HashMap::new();
        if let Some(file_id) = file_id {
            file_obj.insert("file_id".to_string(), file_id);
        }
        if let Some(file_data) = file_data {
            file_obj.insert("file_data".to_string(), file_data);
        }
        if let Some(file_url) = file_url {
            file_obj.insert("file_url".to_string(), file_url);
        }
        if let Some(filename) = filename {
            file_obj.insert("filename".to_string(), filename);
        }
        part.insert(
            "file".to_string(),
            MessageInnerContent(Either::Right(file_obj)),
        );
        part
    }

    /// Extract text from MessageContent
    pub fn to_text(&self) -> Option<String> {
        match &self.0 {
            Either::Left(text) => Some(text.clone()),
            Either::Right(parts) => {
                // For complex content, try to extract text from parts
                let mut text_parts = Vec::new();
                for part in parts {
                    for (key, value) in part {
                        if key == "text"
                            && let Either::Left(text) = &**value
                        {
                            text_parts.push(text.clone());
                        }
                    }
                }
                if text_parts.is_empty() {
                    None
                } else {
                    Some(text_parts.join(" "))
                }
            }
        }
    }
}

impl Deref for MessageContent {
    type Target = Either<String, Vec<HashMap<String, MessageInnerContent>>>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Function for MessageContent Schema generation to handle `Either`
fn message_content_schema() -> Schema {
    Schema::OneOf(
        OneOfBuilder::new()
            .item(Schema::Object(
                ObjectBuilder::new()
                    .schema_type(SchemaType::Type(Type::String))
                    .build(),
            ))
            .item(Schema::Array(
                ArrayBuilder::new()
                    .items(RefOr::T(Schema::Object(
                        ObjectBuilder::new()
                            .schema_type(SchemaType::Type(Type::Object))
                            .additional_properties(Some(RefOr::Ref(
                                utoipa::openapi::Ref::from_schema_name("MessageInnerContent"),
                            )))
                            .build(),
                    )))
                    .build(),
            ))
            .build(),
    )
}

/// Represents a function call made by the assistant
///
/// When using tool calling, this structure contains the details of a function
/// that the model has decided to call, including the function name and its parameters.
#[derive(Clone, Debug, inference_json::FromJson, serde::Serialize, ToSchema)]
pub struct FunctionCalled {
    /// The name of the function to call
    pub name: String,
    /// The function arguments (JSON string)
    #[serde(alias = "parameters")]
    pub arguments: String,
}

/// Represents a tool call made by the assistant
///
/// This structure wraps a function call with its type information.
#[derive(Clone, Debug, inference_json::FromJson, serde::Serialize, ToSchema)]
pub struct ToolCall {
    /// Unique identifier for this tool call
    #[serde(default)]
    pub id: Option<String>,
    /// The type of tool being called
    #[serde(rename = "type")]
    pub tp: ToolType,
    ///  The function call details
    pub function: FunctionCalled,
    /// The namespace of the called tool, as the reply that called it gave it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
}

/// Represents a single message in a conversation
///
/// ### Examples
///
/// ```ignore
/// use either::Either;
/// use inference_api::openai::{Message, MessageContent};
///
/// // User message
/// let user_msg = Message {
///     content: Some(MessageContent(Either::Left("What's 2+2?".to_string()))),
///     role: "user".to_string(),
///     name: None,
///     tool_calls: None,
///     tool_call_id: None,
///     reasoning_content: None,
/// };
///
/// // System message
/// let system_msg = Message {
///     content: Some(MessageContent(Either::Left("You are a helpful assistant.".to_string()))),
///     role: "system".to_string(),
///     name: None,
///     tool_calls: None,
///     tool_call_id: None,
///     reasoning_content: None,
/// };
/// ```
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct Message {
    /// The message content
    pub content: Option<MessageContent>,
    /// The role of the message sender ("user", "assistant", "system", "tool", etc.)
    pub role: String,
    /// Optional participant name for this message
    pub name: Option<String>,
    /// Optional list of tool calls (for assistant messages)
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Tool call ID this message is responding to (for tool messages)
    pub tool_call_id: Option<String>,
    /// Reasoning emitted with an assistant message (`reasoning` is the OpenAI-compatible alias).
    #[serde(default, alias = "reasoning", skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// An earlier spoken reply, by its id. Replies are not kept, so this is refused; send the transcript as `content`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<MessageAudio>,
}

/// An earlier spoken reply, named by the `id` of its `message.audio`.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct MessageAudio {
    pub id: String,
}

/// What a chat reply is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ReplyModality {
    Text,
    Audio,
}

/// How a spoken reply orders its text and its audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ReplyAudioOrder {
    /// A few tokens of text, then a few frames of audio, in turn.
    Interleaved,
    /// Text until the model starts to speak.
    Sequential,
}

/// How a chat reply with `modalities: ["text", "audio"]` is spoken.
#[derive(Debug, Clone, Default, inference_json::FromJson, Serialize, ToSchema)]
pub struct ChatAudioParams {
    /// Only `default`, or nothing: the models that speak their replies have one voice.
    #[schema(example = "default")]
    pub voice: Option<String>,
    /// `wav` unless given, or `pcm16` when streaming, which takes nothing else.
    pub format: Option<AudioReplyFormat>,
    /// inference.rs additional: `interleaved` unless given.
    pub order: Option<ReplyAudioOrder>,
    /// inference.rs additional: the temperature of the audio, apart from the text's; 0 takes the likeliest codes.
    pub temperature: Option<f32>,
    /// inference.rs additional: the likeliest codes the audio is sampled from.
    pub top_k: Option<usize>,
}

/// Stop token configuration for generation
///
/// Defines when the model should stop generating text, either with a single
/// stop token or multiple possible stop sequences.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
#[serde(untagged)]
pub enum StopTokens {
    ///  Multiple possible stop sequences
    Multi(Vec<String>),
    /// Single stop sequence
    Single(String),
}

/// An exact immutable LoRA adapter generation.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct AdapterGenerationSelection {
    /// The 64-character hexadecimal generation ID returned by the adapter management API.
    #[schema(
        value_type = String,
        example = "5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
    )]
    pub generation: String,
}

/// A request-scoped LoRA adapter alias or exact immutable generation.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
#[serde(untagged)]
pub enum AdapterSelection {
    /// Resolve this alias when the request is admitted.
    Alias(String),
    /// Pin this exact resident generation.
    Generation(AdapterGenerationSelection),
}

impl From<&str> for AdapterSelection {
    fn from(alias: &str) -> Self {
        Self::Alias(alias.to_string())
    }
}

impl From<String> for AdapterSelection {
    fn from(alias: String) -> Self {
        Self::Alias(alias)
    }
}

/// Default value helper
fn default_false() -> bool {
    false
}

/// Default value helper
fn default_1usize() -> usize {
    1
}

/// Default value helper
fn default_720usize() -> usize {
    720
}

/// Default value helper
fn default_1280usize() -> usize {
    1280
}

/// Default value helper
fn default_model() -> String {
    "default".to_string()
}

/// Default value helper
fn default_response_format() -> ImageGenerationResponseFormat {
    ImageGenerationResponseFormat::Url
}

const MAX_WEB_SEARCH_FILTER_DOMAINS: usize = 100;

/// Grammar specification for structured generation
///
/// Defines different types of grammars that can be used to constrain model output,
/// ensuring it follows specific formats or structures.
///
/// ### Examples
///
/// ```ignore
/// use inference_api::openai::Grammar;
///
/// // Regex grammar for phone numbers
/// let phone_regex = Grammar::Regex(r"\d{3}-\d{3}-\d{4}".to_string());
///
/// // JSON schema for structured data
/// let json_schema = Grammar::JsonSchema(serde_json::json!({
///     "type": "object",
///     "properties": {
///         "name": {"type": "string"},
///         "age": {"type": "integer"}
///     },
///     "required": ["name", "age"]
/// }));
///
/// // Lark grammar for arithmetic expressions
/// let lark_grammar = Grammar::Lark(r#"
///     ?start: expr
///     expr: term ("+" term | "-" term)*
///     term: factor ("*" factor | "/" factor)*
///     factor: NUMBER | "(" expr ")"
///     %import common.NUMBER
/// "#.to_string());
/// ```
#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
#[serde(tag = "type", content = "value")]
pub enum Grammar {
    /// Regular expression grammar
    #[serde(rename = "regex")]
    Regex(String),
    /// JSON schema grammar
    #[serde(rename = "json_schema")]
    JsonSchema(serde_json::Value),
    /// LLGuidance grammar
    #[serde(rename = "llguidance")]
    Llguidance(#[json(serde)] LlguidanceGrammar),
    /// Lark parser grammar
    #[serde(rename = "lark")]
    Lark(String),
}

// Implement ToSchema manually to handle `LlguidanceGrammar`
impl PartialSchema for Grammar {
    fn schema() -> RefOr<Schema> {
        RefOr::T(Schema::OneOf(
            OneOfBuilder::new()
                .item(create_grammar_variant_schema(
                    "regex",
                    Schema::Object(
                        ObjectBuilder::new()
                            .schema_type(SchemaType::Type(Type::String))
                            .build(),
                    ),
                ))
                .item(create_grammar_variant_schema(
                    "json_schema",
                    Schema::Object(
                        ObjectBuilder::new()
                            .schema_type(SchemaType::Type(Type::Object))
                            .build(),
                    ),
                ))
                .item(create_grammar_variant_schema(
                    "llguidance",
                    llguidance_schema(),
                ))
                .item(create_grammar_variant_schema(
                    "lark",
                    Schema::Object(
                        ObjectBuilder::new()
                            .schema_type(SchemaType::Type(Type::String))
                            .build(),
                    ),
                ))
                .build(),
        ))
    }
}

impl ToSchema for Grammar {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((Grammar::name().into(), Grammar::schema()));
    }
}

/// Helper function to create a grammar variant schema
fn create_grammar_variant_schema(type_value: &str, value_schema: Schema) -> Schema {
    Schema::Object(
        ObjectBuilder::new()
            .schema_type(SchemaType::Type(Type::Object))
            .property(
                "type",
                RefOr::T(Schema::Object(
                    ObjectBuilder::new()
                        .schema_type(SchemaType::Type(Type::String))
                        .enum_values(Some(vec![serde_json::Value::String(
                            type_value.to_string(),
                        )]))
                        .build(),
                )),
            )
            .property("value", RefOr::T(value_schema))
            .required("type")
            .required("value")
            .build(),
    )
}

/// Helper function to generate LLGuidance schema
fn llguidance_schema() -> Schema {
    let grammar_with_lexer_schema = Schema::Object(
        ObjectBuilder::new()
            .schema_type(SchemaType::Type(Type::Object))
            .property(
                "name",
                RefOr::T(Schema::Object(
                    ObjectBuilder::new()
                        .schema_type(SchemaType::from_iter([Type::String, Type::Null]))
                        .description(Some(
                            "The name of this grammar, can be used in GenGrammar nodes",
                        ))
                        .build(),
                )),
            )
            .property(
                "json_schema",
                RefOr::T(Schema::Object(
                    ObjectBuilder::new()
                        .schema_type(SchemaType::from_iter([Type::Object, Type::Null]))
                        .description(Some("The JSON schema that the grammar should generate"))
                        .build(),
                )),
            )
            .property(
                "lark_grammar",
                RefOr::T(Schema::Object(
                    ObjectBuilder::new()
                        .schema_type(SchemaType::from_iter([Type::String, Type::Null]))
                        .description(Some("The Lark grammar that the grammar should generate"))
                        .build(),
                )),
            )
            .description(Some("Grammar configuration with lexer settings"))
            .build(),
    );

    Schema::Object(
        ObjectBuilder::new()
            .schema_type(SchemaType::Type(Type::Object))
            .property(
                "grammars",
                RefOr::T(Schema::Array(
                    ArrayBuilder::new()
                        .items(RefOr::T(grammar_with_lexer_schema))
                        .description(Some("List of grammar configurations"))
                        .build(),
                )),
            )
            .property(
                "max_tokens",
                RefOr::T(Schema::Object(
                    ObjectBuilder::new()
                        .schema_type(SchemaType::from_iter([Type::Integer, Type::Null]))
                        .description(Some("Maximum number of tokens to generate"))
                        .build(),
                )),
            )
            .required("grammars")
            .description(Some("Top-level grammar configuration for LLGuidance"))
            .build(),
    )
}

/// JSON Schema for structured responses
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct JsonSchemaResponseFormat {
    pub name: String,
    pub schema: serde_json::Value,
}

/// Response format for model output
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
#[serde(tag = "type")]
pub enum ResponseFormat {
    /// Free-form text response
    #[serde(rename = "text")]
    Text,
    /// Structured response as any JSON object
    #[serde(rename = "json_object")]
    JsonObject,
    /// Structured response following a JSON schema
    #[serde(rename = "json_schema")]
    JsonSchema {
        json_schema: JsonSchemaResponseFormat,
    },
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema, PartialEq, Eq)]
pub enum OpenAiFunctionToolType {
    #[serde(rename = "function")]
    Function,
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema, PartialEq, Eq)]
pub enum OpenAiWebSearchToolType {
    #[serde(rename = "web_search")]
    WebSearch,
    #[serde(rename = "web_search_preview")]
    WebSearchPreview,
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema, PartialEq, Eq)]
pub enum OpenAiCodeInterpreterToolType {
    #[serde(rename = "code_interpreter")]
    CodeInterpreter,
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema, PartialEq, Eq)]
pub enum OpenAiShellToolType {
    #[serde(rename = "shell")]
    Shell,
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema, PartialEq, Eq)]
pub enum OpenAiNamespaceToolType {
    #[serde(rename = "namespace")]
    Namespace,
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
#[serde(untagged)]
pub enum OpenAiTool {
    Function(Tool),
    ResponsesFunction(OpenAiResponsesFunctionTool),
    WebSearch(OpenAiWebSearchTool),
    CodeInterpreter(OpenAiCodeInterpreterTool),
    Shell(OpenAiShellTool),
    Namespace(OpenAiNamespaceTool),
}

impl OpenAiTool {
    /// Whether this is a function called `name` whose own `namespace` field says `namespace`.
    pub fn is_function_in(&self, namespace: &str, name: &str) -> bool {
        let (own_name, given) = match self {
            OpenAiTool::Function(tool) => (
                &tool.function.name,
                given_namespace([&tool.extra, &tool.function.extra]),
            ),
            OpenAiTool::ResponsesFunction(tool) => (&tool.name, given_namespace([&tool.extra])),
            _ => return false,
        };
        own_name == name && given == Some(namespace)
    }
}

/// A grouping of client-executed tools; the model sees each inner tool as `<namespace>.<name>`.
#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
pub struct OpenAiNamespaceTool {
    #[serde(rename = "type")]
    pub tp: OpenAiNamespaceToolType,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub tools: Vec<OpenAiNamespaceEntry>,
}

impl OpenAiNamespaceTool {
    pub fn qualified_name(&self, tool_name: &str) -> String {
        format!("{}.{}", self.name, tool_name)
    }
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
#[serde(untagged)]
pub enum OpenAiNamespaceEntry {
    Function(OpenAiResponsesFunctionTool),
    Unsupported(Value),
}

#[derive(Clone, Debug, inference_json::FromJson, ToSchema)]
pub struct OpenAiResponsesFunctionTool {
    #[serde(rename = "type")]
    pub tp: OpenAiFunctionToolType,
    pub name: String,
    pub description: Option<String>,
    #[schema(value_type = Option<HashMap<String, Value>>)]
    pub parameters: Option<serde_json::Map<String, Value>>,
    pub strict: Option<bool>,
    /// Other fields, and the place of the ones above, as in [`crate::Function::extra`].
    #[json(layout)]
    #[schema(ignore)]
    pub extra: serde_json::Map<String, Value>,
}

impl Serialize for OpenAiResponsesFunctionTool {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let tp = serde_json::to_value(&self.tp).map_err(serde::ser::Error::custom)?;
        inference_json::in_layout(
            &self.extra,
            vec![
                ("type", Some(tp)),
                ("name", Some(self.name.as_str().into())),
                ("description", self.description.as_deref().map(Value::from)),
                ("parameters", self.parameters.clone().map(Value::from)),
                ("strict", self.strict.map(Value::from)),
            ],
        )
        .serialize(serializer)
    }
}

impl OpenAiResponsesFunctionTool {
    fn into_core_tool(mut self) -> Tool {
        self.extra.shift_remove("type");
        Tool::from(crate::Function {
            description: self.description,
            name: self.name,
            parameters: self.parameters,
            strict: self.strict,
            extra: self.extra,
            ..Default::default()
        })
    }
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
pub struct OpenAiWebSearchTool {
    #[serde(rename = "type")]
    pub tp: OpenAiWebSearchToolType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_context_size: Option<SearchContextSize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_location: Option<OpenAiWebSearchUserLocation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filters: Option<WebSearchFilters>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_web_access: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_token_budget: Option<WebSearchReturnTokenBudget>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_content_types: Option<Vec<WebSearchContentType>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_settings: Option<WebSearchImageSettings>,
}

impl OpenAiWebSearchTool {
    fn into_web_search_options(self) -> Result<WebSearchOptions> {
        let is_preview = matches!(&self.tp, OpenAiWebSearchToolType::WebSearchPreview);
        if is_preview && self.filters.is_some() {
            bail!("tools[].type=\"web_search_preview\" filters are not supported.");
        }
        if is_preview && self.return_token_budget.is_some() {
            bail!("tools[].type=\"web_search_preview\" return_token_budget is not supported.");
        }
        if self.image_settings.is_some()
            || self.search_content_types.as_ref().is_some_and(|types| {
                types
                    .iter()
                    .any(|tp| matches!(tp, WebSearchContentType::Image))
            })
        {
            bail!("tools[].type=\"web_search\" image search is not supported.");
        }
        if let Some(filters) = &self.filters {
            validate_web_search_filter_domains("allowed_domains", &filters.allowed_domains)?;
            validate_web_search_filter_domains("blocked_domains", &filters.blocked_domains)?;
        }

        Ok(WebSearchOptions {
            search_context_size: self.search_context_size,
            user_location: self.user_location.map(Into::into),
            filters: self.filters,
            external_web_access: (!is_preview).then_some(self.external_web_access).flatten(),
            return_token_budget: self.return_token_budget,
            search_content_types: self.search_content_types,
            image_settings: self.image_settings,
            search_description: None,
            extract_description: None,
        })
    }
}

fn validate_web_search_filter_domains(label: &str, domains: &Option<Vec<String>>) -> Result<()> {
    if domains
        .as_ref()
        .is_some_and(|domains| domains.len() > MAX_WEB_SEARCH_FILTER_DOMAINS)
    {
        bail!(
            "tools[].type=\"web_search\" filters.{label} may contain at most {MAX_WEB_SEARCH_FILTER_DOMAINS} domains."
        );
    }
    Ok(())
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
#[serde(tag = "type")]
pub enum OpenAiWebSearchUserLocation {
    #[serde(rename = "approximate")]
    Approximate {
        #[serde(skip_serializing_if = "Option::is_none")]
        city: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        country: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        region: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        timezone: Option<String>,
    },
}

impl From<OpenAiWebSearchUserLocation> for WebSearchUserLocation {
    fn from(location: OpenAiWebSearchUserLocation) -> Self {
        match location {
            OpenAiWebSearchUserLocation::Approximate {
                city,
                country,
                region,
                timezone,
            } => Self::Approximate {
                approximate: ApproximateUserLocation {
                    city,
                    country,
                    region,
                    timezone,
                },
            },
        }
    }
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
pub struct OpenAiCodeInterpreterTool {
    #[serde(rename = "type")]
    pub tp: OpenAiCodeInterpreterToolType,
    pub container: OpenAiCodeInterpreterContainer,
}

impl OpenAiCodeInterpreterTool {
    fn validate_supported(&self) -> Result<()> {
        match &self.container {
            OpenAiCodeInterpreterContainer::Id(_) => {
                bail!("tools[].type=\"code_interpreter\" container IDs are not supported.")
            }
            OpenAiCodeInterpreterContainer::Auto(container) => {
                if container.memory_limit.is_some() {
                    bail!(
                        "tools[].type=\"code_interpreter\" container.memory_limit is not supported."
                    );
                }
                if container
                    .file_ids
                    .as_ref()
                    .is_some_and(|file_ids| !file_ids.is_empty())
                {
                    bail!("tools[].type=\"code_interpreter\" container.file_ids is not supported.");
                }
                Ok(())
            }
        }
    }
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
#[serde(untagged)]
pub enum OpenAiCodeInterpreterContainer {
    Id(String),
    Auto(OpenAiCodeInterpreterAutoContainer),
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
pub struct OpenAiCodeInterpreterAutoContainer {
    #[serde(rename = "type")]
    pub tp: OpenAiCodeInterpreterContainerType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_limit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_ids: Option<Vec<String>>,
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema, PartialEq, Eq)]
pub enum OpenAiCodeInterpreterContainerType {
    #[serde(rename = "auto")]
    Auto,
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
pub struct OpenAiShellTool {
    #[serde(rename = "type")]
    pub tp: OpenAiShellToolType,
    pub environment: OpenAiShellEnvironment,
}

impl OpenAiShellTool {
    fn into_skill_references(self) -> Result<Vec<OpenAiShellSkillReference>> {
        match self.environment {
            OpenAiShellEnvironment::ContainerAuto { skills } => {
                let mut refs = Vec::new();
                for skill in skills {
                    match skill {
                        OpenAiShellSkill::SkillReference { skill_id, version } => {
                            refs.push(OpenAiShellSkillReference { skill_id, version });
                        }
                        OpenAiShellSkill::Local { .. } => {
                            bail!("tools[].type=\"shell\" local skills are not supported.");
                        }
                    }
                }
                Ok(refs)
            }
            OpenAiShellEnvironment::Local { .. } => {
                bail!("tools[].type=\"shell\" local environments are not supported.")
            }
            OpenAiShellEnvironment::ContainerReference { .. } => {
                bail!("tools[].type=\"shell\" container references are not supported.")
            }
        }
    }
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
#[serde(tag = "type")]
pub enum OpenAiShellEnvironment {
    #[serde(rename = "container_auto")]
    ContainerAuto {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        skills: Vec<OpenAiShellSkill>,
    },
    #[serde(rename = "local")]
    Local { path: String },
    #[serde(rename = "container_reference")]
    ContainerReference { container_id: String },
}

#[derive(Clone, Debug, inference_json::FromJson, Serialize, ToSchema)]
#[serde(tag = "type")]
pub enum OpenAiShellSkill {
    #[serde(rename = "skill_reference")]
    SkillReference {
        skill_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        version: Option<Value>,
    },
    #[serde(rename = "local")]
    Local { path: String },
}

/// A stored skill the shell tool copies into the session's working directory, under `skills/<name>/`.
#[derive(Clone, Debug, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct OpenAiShellSkillReference {
    pub skill_id: String,
    /// A version number, or "latest" (the default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<Value>,
}

#[derive(Clone, Debug, Default)]
pub struct OpenAiToolNormalization {
    pub tools: Option<Vec<Tool>>,
    pub web_search_options: Option<WebSearchOptions>,
    pub enable_code_execution: bool,
    pub enable_shell: bool,
    pub shell_skill_references: Vec<OpenAiShellSkillReference>,
}

impl OpenAiToolNormalization {
    fn has_available_tools(&self) -> bool {
        self.tools.as_ref().is_some_and(|tools| !tools.is_empty())
            || self.web_search_options.is_some()
            || self.enable_code_execution
            || self.enable_shell
    }

    fn has_function_tool(&self, name: &str) -> bool {
        self.tools
            .as_ref()
            .is_some_and(|tools| tools.iter().any(|tool| tool.function.name == name))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum OpenAiToolSurface {
    ChatCompletions,
    Responses,
}

pub fn normalize_chat_completion_tools(
    tools: Option<Vec<OpenAiTool>>,
    web_search_options: Option<WebSearchOptions>,
) -> Result<OpenAiToolNormalization> {
    normalize_openai_tools(
        tools,
        web_search_options,
        OpenAiToolSurface::ChatCompletions,
    )
}

pub fn normalize_responses_tools(
    tools: Option<Vec<OpenAiTool>>,
) -> Result<OpenAiToolNormalization> {
    normalize_openai_tools(tools, None, OpenAiToolSurface::Responses)
}

pub fn validate_openai_tool_choice(
    tool_choice: Option<&ToolChoice>,
    normalized_tools: &OpenAiToolNormalization,
) -> Result<()> {
    match tool_choice {
        Some(ToolChoice::Required) if !normalized_tools.has_available_tools() => {
            bail!("tool_choice=\"required\" requires at least one tool.")
        }
        Some(ToolChoice::Tool(tool))
            if !normalized_tools.has_function_tool(&tool.function.name) =>
        {
            bail!(
                "tool_choice references unknown function tool `{}`.",
                tool.function.name
            )
        }
        Some(ToolChoice::NamedFunction(choice))
            if !normalized_tools.has_function_tool(&choice.name) =>
        {
            bail!(
                "tool_choice references unknown function tool `{}`.",
                choice.name
            )
        }
        Some(ToolChoice::AllowedTools(choice)) => {
            if choice.tools.is_empty() {
                bail!("tool_choice.allowed_tools requires at least one tool.");
            }
            for tool in &choice.tools {
                match tool {
                    AllowedToolChoice::Function { name } => {
                        if !normalized_tools.has_function_tool(name) {
                            bail!("tool_choice references unknown function tool `{name}`.");
                        }
                    }
                    tool => {
                        bail!(
                            "tool_choice.allowed_tools contains hosted tool `{}`; hosted tool forcing/filtering is not supported.",
                            tool.kind()
                        );
                    }
                }
            }
            Ok(())
        }
        Some(ToolChoice::Builtin(choice)) => {
            bail!(
                "tool_choice forcing hosted tool `{}` is not supported.",
                choice.tp.kind()
            )
        }
        Some(ToolChoice::None | ToolChoice::Auto | ToolChoice::Required)
        | Some(ToolChoice::Tool(_))
        | Some(ToolChoice::NamedFunction(_))
        | None => Ok(()),
    }
}

fn normalize_openai_tools(
    tools: Option<Vec<OpenAiTool>>,
    web_search_options: Option<WebSearchOptions>,
    surface: OpenAiToolSurface,
) -> Result<OpenAiToolNormalization> {
    let mut function_tools = Vec::new();
    let mut normalized_web_search_options = web_search_options;
    let mut enable_code_execution = false;
    let mut enable_shell = false;
    let mut shell_skill_references = Vec::new();

    for tool in tools.unwrap_or_default() {
        match tool {
            OpenAiTool::Function(tool) => function_tools.push(tool),
            OpenAiTool::ResponsesFunction(tool) => function_tools.push(tool.into_core_tool()),
            OpenAiTool::WebSearch(tool) => {
                if matches!(surface, OpenAiToolSurface::ChatCompletions) {
                    bail!(
                        "tools[].type=\"web_search\" is only supported by the Responses API; \
                         use web_search_options with Chat Completions"
                    );
                }
                // external_web_access=false means the client disabled search; drop the tool
                if !matches!(tool.tp, OpenAiWebSearchToolType::WebSearchPreview)
                    && tool.external_web_access == Some(false)
                {
                    continue;
                }
                if normalized_web_search_options.is_some() {
                    bail!("Only one web search configuration may be provided.");
                }
                normalized_web_search_options = Some(tool.into_web_search_options()?);
            }
            OpenAiTool::CodeInterpreter(tool) => {
                tool.validate_supported()?;
                enable_code_execution = true;
            }
            OpenAiTool::Shell(tool) => {
                if matches!(surface, OpenAiToolSurface::ChatCompletions) {
                    bail!("tools[].type=\"shell\" is only supported by the Responses API.");
                }
                enable_shell = true;
                shell_skill_references.extend(tool.into_skill_references()?);
            }
            OpenAiTool::Namespace(namespace) => {
                if matches!(surface, OpenAiToolSurface::ChatCompletions) {
                    bail!("tools[].type=\"namespace\" is only supported by the Responses API.");
                }
                for entry in &namespace.tools {
                    match entry {
                        OpenAiNamespaceEntry::Function(tool) => {
                            let mut tool = tool.clone().into_core_tool();
                            tool.function.name = namespace.qualified_name(&tool.function.name);
                            function_tools.push(tool);
                        }
                        OpenAiNamespaceEntry::Unsupported(_) => {
                            tracing::warn!(
                                "Skipping unsupported non-function tool in namespace `{}`.",
                                namespace.name
                            );
                        }
                    }
                }
            }
        }
    }

    Ok(OpenAiToolNormalization {
        tools: if function_tools.is_empty() {
            None
        } else {
            Some(function_tools)
        },
        web_search_options: normalized_web_search_options,
        enable_code_execution,
        enable_shell,
        shell_skill_references,
    })
}

/// What a streamed chat reply reports besides its deltas.
#[derive(Debug, Clone, Default, inference_json::FromJson, Serialize, ToSchema)]
pub struct ChatStreamOptions {
    /// Accepted for OpenAI compatibility: the last chunk always carries the reply's usage.
    #[serde(default)]
    pub include_usage: Option<bool>,
    /// Every chunk carries the usage so far (vLLM's extension), and a chunk with no choices reports progress while
    /// output is held back (a tool call being written streams whole once it is complete).
    #[serde(default)]
    pub continuous_usage_stats: Option<bool>,
}

/// Chat completion request following OpenAI's specification
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct ChatCompletionRequest {
    /// The conversation so far, or a single raw prompt string.
    #[schema(
        schema_with = messages_schema,
        example = json!(vec![Message{content:Some(MessageContent{0: either::Left(("Why did the crab cross the road?".to_string()))}), role:"user".to_string(), name: None, tool_calls: None}])
    )]
    #[serde(with = "either::serde_untagged")]
    pub messages: Either<Vec<Message>, String>,
    /// Model ID; "default" targets the only loaded model.
    #[schema(example = "mistral")]
    #[serde(default = "default_model")]
    pub model: String,
    /// Adapter alias or exact generation to activate for this request.
    #[schema(example = json!("production"))]
    pub adapter: Option<AdapterSelection>,
    /// Bias added to the logits of these token IDs before sampling.
    #[schema(example = json!(Option::None::<HashMap<u32, f32>>))]
    pub logit_bias: Option<HashMap<u32, f32>>,
    /// Return log probabilities of the output tokens.
    #[serde(default = "default_false")]
    #[schema(example = false)]
    pub logprobs: bool,
    /// Number of most likely tokens to return per position; requires `logprobs`.
    #[schema(example = json!(Option::None::<usize>))]
    pub top_logprobs: Option<usize>,
    /// Maximum number of tokens to generate.
    #[schema(example = 256)]
    #[serde(alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    /// How many choices to generate.
    #[serde(rename = "n")]
    #[serde(default = "default_1usize")]
    #[schema(example = 1)]
    pub n_choices: usize,
    /// Penalize tokens that have already appeared; positive values push toward new topics.
    #[schema(example = json!(Option::None::<f32>))]
    pub presence_penalty: Option<f32>,
    /// Penalize tokens by how often they have appeared so far; positive values reduce repetition.
    #[schema(example = json!(Option::None::<f32>))]
    pub frequency_penalty: Option<f32>,
    /// Multiplicative repetition penalty; 1.0 disables it.
    #[schema(example = json!(Option::None::<f32>))]
    pub repetition_penalty: Option<f32>,
    /// Sequences where generation stops.
    #[serde(rename = "stop")]
    #[schema(example = json!(Option::None::<StopTokens>))]
    pub stop_seqs: Option<StopTokens>,
    /// Ignore model EOS tokens while still honoring explicit stops and the token limit.
    #[serde(default)]
    #[schema(example = false)]
    pub ignore_eos: bool,
    /// Seed for deterministic request-scoped sampling.
    #[schema(example = json!(Option::None::<u64>))]
    pub seed: Option<u64>,
    /// Sampling temperature; higher values increase randomness.
    #[schema(example = 0.7)]
    pub temperature: Option<f64>,
    /// Nucleus sampling: only tokens within the top cumulative probability mass are considered.
    #[schema(example = json!(Option::None::<f64>))]
    pub top_p: Option<f64>,
    /// Stream the response as server-sent events.
    #[schema(example = true)]
    pub stream: Option<bool>,
    /// What a streamed reply reports besides its deltas.
    #[serde(default)]
    #[schema(example = json!(Option::None::<ChatStreamOptions>))]
    pub stream_options: Option<ChatStreamOptions>,
    /// Tools the model may call.
    #[schema(example = json!(Option::None::<Vec<OpenAiTool>>))]
    pub tools: Option<Vec<OpenAiTool>>,
    /// Controls which (if any) tool the model must call.
    #[schema(example = json!(Option::None::<ToolChoice>))]
    pub tool_choice: Option<ToolChoice>,
    /// Force plain text or JSON-schema constrained output.
    #[schema(example = json!(Option::None::<ResponseFormat>))]
    pub response_format: Option<ResponseFormat>,
    /// Enable the built-in web search tool.
    #[schema(example = json!(Option::None::<WebSearchOptions>))]
    pub web_search_options: Option<WebSearchOptions>,
    /// Permission policy for agentic tools.
    #[schema(value_type = Option<String>, example = json!(Option::None::<String>))]
    pub agent_permission: Option<AgentPermission>,
    /// Permission policy for code execution.
    #[schema(value_type = Option<String>, example = json!(Option::None::<String>))]
    pub code_execution_permission: Option<CodeExecutionPermission>,
    /// Enable the built-in shell execution tool.
    #[serde(default)]
    #[schema(example = false)]
    pub enable_shell: bool,
    /// Stored skills the shell tool copies into the session's working directory (needs `enable_shell`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shell_skill_references: Vec<OpenAiShellSkillReference>,
    /// Persistent agentic state. If `None`, a new session is created and the ID is returned in the response.
    #[serde(default)]
    pub session_id: Option<String>,
    /// Required output files. The runtime asks the model to produce them and surfaces a `File` (or error placeholder) for each.
    #[serde(default)]
    #[schema(value_type = Option<Vec<serde_json::Value>>)]
    pub files: Option<Vec<crate::files::RequestedFile>>,

    // inference.rs additional
    /// Sample only from the k most likely tokens.
    #[schema(example = json!(Option::None::<usize>))]
    pub top_k: Option<usize>,
    /// Constrain output with a regex, JSON schema, Lark, or LLGuidance grammar.
    #[schema(example = json!(Option::None::<Grammar>))]
    pub grammar: Option<Grammar>,
    /// Drop tokens below this fraction of the top token's probability.
    #[schema(example = json!(Option::None::<f64>))]
    pub min_p: Option<f64>,
    /// DRY repetition penalty multiplier; 0 disables DRY.
    #[schema(example = json!(Option::None::<f32>))]
    pub dry_multiplier: Option<f32>,
    /// Base for DRY's exponential penalty growth.
    #[schema(example = json!(Option::None::<f32>))]
    pub dry_base: Option<f32>,
    /// Longest repeated sequence DRY leaves unpenalized.
    #[schema(example = json!(Option::None::<usize>))]
    pub dry_allowed_length: Option<usize>,
    /// Sequences that reset DRY repetition matching.
    #[schema(example = json!(Option::None::<String>))]
    pub dry_sequence_breakers: Option<Vec<String>>,
    /// Toggle thinking output for models that support it.
    #[schema(example = json!(Option::None::<bool>))]
    pub enable_thinking: Option<bool>,
    /// Reasoning effort level for models and templates that support it.
    /// Valid values are "off", "low", "medium", "high", "xhigh", and "max".
    /// "none" is accepted as an alias for "off".
    #[schema(value_type = Option<ReasoningEffort>)]
    #[schema(example = json!(Option::None::<String>))]
    pub reasoning_effort: Option<String>,
    /// Reasoning tokens a reply thinks for before the model's end-of-thinking token is pushed up, more with each token
    /// past, so a reply that keeps reasoning ends its thinking and answers.
    #[schema(example = json!(Option::None::<usize>))]
    #[serde(default)]
    pub thinking_budget: Option<usize>,
    /// vLLM-style template variables; `enable_thinking` and `reasoning_effort` map onto the fields above.
    #[schema(example = json!(Option::None::<HashMap<String, Value>>))]
    pub chat_template_kwargs: Option<HashMap<String, Value>>,
    /// vLLM-style media options: `use_audio_in_video` lets a model that hears take each video's own sound with its frames.
    #[schema(example = json!(Option::None::<HashMap<String, Value>>))]
    #[serde(default)]
    pub mm_processor_kwargs: Option<HashMap<String, Value>>,
    /// Maximum number of tool-call rounds the server will auto-execute.
    #[schema(example = json!(Option::None::<usize>))]
    pub max_tool_rounds: Option<usize>,
    /// Truncate inputs that exceed the model's context length instead of erroring.
    #[schema(example = json!(Option::None::<bool>))]
    #[serde(default)]
    pub truncate_sequence: Option<bool>,
    /// Seconds this prompt's prefix outlives its last use in the server's prefix cache directory; unset, the server's
    /// default. On `/v1/messages`, Anthropic `cache_control` breakpoints set it.
    #[schema(example = json!(Option::None::<u64>))]
    #[serde(default)]
    pub prefix_cache_ttl_secs: Option<u64>,
    /// Token ids that end generation, alongside `stop`.
    #[schema(example = json!(Option::None::<Vec<u32>>))]
    #[serde(default)]
    pub stop_token_ids: Option<Vec<u32>>,
    /// Logits processors the engine's host registered, applied by name in this order after the penalties.
    #[schema(example = json!(Option::None::<Vec<String>>))]
    #[serde(default)]
    pub logits_processors: Option<Vec<String>>,
    /// `false` runs a round's tool calls one at a time, in the model's order, rather than all at once.
    #[schema(example = json!(Option::None::<bool>))]
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    /// Tools the engine's host registered after load, offered to the model by name and answered by the host.
    #[schema(example = json!(Option::None::<Vec<String>>))]
    #[serde(default)]
    pub host_tools: Option<Vec<String>>,
    /// `["text"]`, as when left out, or `["text", "audio"]` for a reply that is spoken too, from a model that can.
    #[schema(example = json!(Option::None::<Vec<ReplyModality>>))]
    #[serde(default)]
    pub modalities: Option<Vec<ReplyModality>>,
    /// How a spoken reply sounds and is encoded.
    #[schema(example = json!(Option::None::<ChatAudioParams>))]
    #[serde(default)]
    pub audio: Option<ChatAudioParams>,
}

/// Function for ChatCompletionRequest.messages Schema generation to handle `Either`
fn messages_schema() -> Schema {
    Schema::OneOf(
        OneOfBuilder::new()
            .item(Schema::Array(
                ArrayBuilder::new()
                    .items(RefOr::Ref(utoipa::openapi::Ref::from_schema_name(
                        "Message",
                    )))
                    .build(),
            ))
            .item(Schema::Object(
                ObjectBuilder::new()
                    .schema_type(SchemaType::Type(Type::String))
                    .build(),
            ))
            .build(),
    )
}

/// Model information metadata about an available mode
#[derive(Debug, Serialize, ToSchema)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
    /// Public source identifier for this model card.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    /// Base model that owns this adapter, when the card represents a LoRA adapter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// Current immutable LoRA generation for adapter model cards.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_generation: Option<String>,
    /// Model status: "loaded", "unloaded", or "reloading"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Device memory the model holds while resident, or held when last resident (measured on CUDA devices)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_bytes: Option<u64>,
    /// The CUDA device `memory_bytes` is on
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_device: Option<usize>,
    /// Whether tools are available through MCP or tool callbacks
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools_available: Option<bool>,
    /// Number of tools available from MCP servers
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_tools_count: Option<usize>,
    /// Number of connected MCP servers
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_servers_connected: Option<usize>,
    /// Longest sequence, prompt plus completion, a loaded model accepts
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<usize>,
    /// What a loaded model does, which decides the requests it serves
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category: Option<ModelCategory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<ModelModalities>,
    /// What a loaded music model takes in a music request
    #[serde(skip_serializing_if = "Option::is_none")]
    pub music: Option<MusicCapabilities>,
    /// From the model's `generation_config.json`; its temperature, top-k/p, min-p and repetition penalty fill unset fields
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_defaults: Option<GenerationDefaults>,
    /// What a loaded speech synthesis model takes in a speech request
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech: Option<SpeechCapabilities>,
    /// What a loaded embedding model or reranker does with a text
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingCapabilities>,
    /// What a loaded speech recognition model does with audio
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcription: Option<TranscriptionCapabilities>,
    /// What a loaded model that answers decisions takes in a decision request
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionCapabilities>,
    /// True on the model a request without `model`, or naming `default`, goes to
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelCategory {
    Text,
    /// Text generation over images, audio or video as well as text
    Multimodal,
    /// Image generation
    Diffusion,
    /// Speech recognition
    Transcription,
    /// Voice activity detection
    VoiceActivity,
    /// Speaker diarization
    Diarization,
    /// Spoken language identification
    LanguageId,
    /// Speech synthesis
    Speech,
    /// Songs from a style and lyrics
    Music,
    Embedding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Audio,
    Vision,
    Video,
    Embedding,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ModelModalities {
    pub input: Vec<Modality>,
    pub output: Vec<Modality>,
}

/// What a model makes of one option of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpeechOptionUse {
    /// Refused, or ignored
    Unused,
    Optional,
    Required,
}

/// What a loaded speech model takes beyond a speech request's `input`, each field named for the request's.
#[derive(Debug, Clone, PartialEq, Serialize, inference_json::FromJson, ToSchema)]
pub struct SpeechCapabilities {
    /// `required` holds for a request without `reference_audio`
    pub voice: SpeechOptionUse,
    /// The model's own voices, by the names `voice` takes
    pub voices: Vec<String>,
    /// The one of `voices` that speaks when a request names no `voice` and no `language`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_voice: Option<String>,
    /// Several of `voices` separated by commas are blended
    pub blends_voices: bool,
    /// Given neither `voice` nor `reference_audio`, the model makes a voice up, another one for each request
    pub invents_voice: bool,
    /// The names `language` takes; empty when the model takes none
    pub languages: Vec<String>,
    pub reference_audio: SpeechOptionUse,
    /// `required` holds for a request with `reference_audio`
    pub reference_text: SpeechOptionUse,
    pub instructions: SpeechOptionUse,
    /// The only words `instructions` may hold, separated by commas; empty when it is free text
    pub instruction_tags: Vec<String>,
    pub speed: bool,
    /// False when a request repeats exactly whatever it gives
    pub seed: bool,
}

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson, ToSchema)]
pub struct GenerationDefaults {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub do_sample: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_length: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suppress_tokens: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_repeat_ngram_size: Option<usize>,
}

/// Collection of available models
#[derive(Debug, Serialize, ToSchema)]
pub struct ModelObjects {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, ToSchema)]
pub struct PromptTokensDetailsResponse {
    /// Prompt tokens served from the prefix cache, not recomputed.
    pub cached_tokens: usize,
}

#[derive(Debug, ToSchema)]
pub struct CompletionUsageResponse {
    pub completion_tokens: usize,
    pub prompt_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: Option<PromptTokensDetailsResponse>,
    pub avg_tok_per_sec: f32,
    pub avg_prompt_tok_per_sec: f32,
    pub avg_compl_tok_per_sec: f32,
    pub total_time_sec: f32,
    pub total_prompt_time_sec: f32,
    pub total_completion_time_sec: f32,
    /// Present when the request decoded with a drafter.
    pub speculative: Option<SpeculativeUsageResponse>,
}

/// Speculative decoding's drafts over one request.
#[derive(Debug, ToSchema)]
pub struct SpeculativeUsageResponse {
    /// Verify steps the drafter proposed for.
    pub steps: usize,
    /// Draft tokens proposed over those steps.
    pub proposed_tokens: usize,
    /// Draft tokens the model accepted; `accepted_tokens / steps` is the extra tokens a step yields.
    pub accepted_tokens: usize,
}

#[derive(Debug, ToSchema)]
pub struct ChatCompletionResponseMessage {
    pub content: Option<String>,
    pub role: String,
    pub tool_calls: Option<Vec<Value>>,
    pub reasoning_content: Option<String>,
}

#[derive(Debug, ToSchema)]
pub struct ChatCompletionResponseChoice {
    pub finish_reason: String,
    pub index: usize,
    pub message: ChatCompletionResponseMessage,
    pub logprobs: Option<Value>,
}

#[derive(Debug, ToSchema)]
#[schema(as = ChatCompletionResponse)]
pub struct ChatCompletionResponseBody {
    pub id: String,
    pub choices: Vec<ChatCompletionResponseChoice>,
    pub created: u64,
    pub model: String,
    pub system_fingerprint: String,
    pub object: String,
    pub usage: CompletionUsageResponse,
    pub adapter_generation: Option<String>,
    pub agentic_tool_calls: Option<Vec<Value>>,
    pub files: Option<Vec<Value>>,
    pub session_id: Option<String>,
}

#[derive(Debug, ToSchema)]
pub struct ChatCompletionChunkDelta {
    pub content: Option<String>,
    pub role: String,
    pub tool_calls: Option<Vec<Value>>,
    pub reasoning_content: Option<String>,
}

#[derive(Debug, ToSchema)]
pub struct ChatCompletionChunkChoice {
    pub finish_reason: Option<String>,
    pub index: usize,
    pub delta: ChatCompletionChunkDelta,
    pub logprobs: Option<Value>,
}

#[derive(Debug, ToSchema)]
#[schema(as = ChatCompletionChunkResponse)]
pub struct ChatCompletionChunkResponseBody {
    pub id: String,
    pub choices: Vec<ChatCompletionChunkChoice>,
    pub created: u128,
    pub model: String,
    pub system_fingerprint: String,
    pub object: String,
    pub usage: Option<CompletionUsageResponse>,
    pub adapter_generation: Option<String>,
    pub session_id: Option<String>,
}

#[derive(Debug, ToSchema)]
pub struct CompletionResponseChoice {
    pub finish_reason: String,
    pub index: usize,
    pub text: String,
    pub logprobs: Option<Value>,
}

#[derive(Debug, ToSchema)]
#[schema(as = CompletionResponse)]
pub struct CompletionResponseBody {
    pub id: String,
    pub choices: Vec<CompletionResponseChoice>,
    pub created: u64,
    pub model: String,
    pub system_fingerprint: String,
    pub object: String,
    pub usage: CompletionUsageResponse,
    pub adapter_generation: Option<String>,
}

#[derive(Debug, ToSchema)]
pub struct CompletionChunkChoice {
    pub text: String,
    pub index: usize,
    pub logprobs: Option<Value>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, ToSchema)]
#[schema(as = CompletionChunkResponse)]
pub struct CompletionChunkResponseBody {
    pub id: String,
    pub choices: Vec<CompletionChunkChoice>,
    pub created: u128,
    pub model: String,
    pub system_fingerprint: String,
    pub object: String,
    pub adapter_generation: Option<String>,
}

/// A completion prompt: text, or token ids the model reads as they are.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
#[serde(untagged, expecting = "a string or an array of token ids")]
#[schema(example = "Say this is a test.")]
pub enum CompletionPrompt {
    Text(String),
    Tokens(Vec<u32>),
}

/// Legacy OpenAI compatible text completion request
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct CompletionRequest {
    /// Model ID; "default" targets the only loaded model.
    #[schema(example = "mistral")]
    #[serde(default = "default_model")]
    pub model: String,
    /// Adapter alias or exact generation to activate for this request.
    #[schema(example = json!("production"))]
    pub adapter: Option<AdapterSelection>,
    pub prompt: CompletionPrompt,
    #[schema(example = 1)]
    pub best_of: Option<usize>,
    /// Echo the prompt back alongside the completion.
    #[serde(rename = "echo")]
    #[serde(default = "default_false")]
    #[schema(example = false)]
    pub echo_prompt: bool,
    /// Penalize tokens that have already appeared; positive values push toward new topics.
    #[schema(example = json!(Option::None::<f32>))]
    pub presence_penalty: Option<f32>,
    /// Penalize tokens by how often they have appeared so far; positive values reduce repetition.
    #[schema(example = json!(Option::None::<f32>))]
    pub frequency_penalty: Option<f32>,
    /// Bias added to the logits of these token IDs before sampling.
    #[schema(example = json!(Option::None::<HashMap<u32, f32>>))]
    pub logit_bias: Option<HashMap<u32, f32>>,
    /// Include log probabilities of this many most likely tokens.
    #[schema(example = json!(Option::None::<usize>))]
    pub logprobs: Option<usize>,
    /// Maximum number of tokens to generate.
    #[schema(example = 16)]
    #[serde(alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    /// How many choices to generate.
    #[serde(rename = "n")]
    #[serde(default = "default_1usize")]
    #[schema(example = 1)]
    pub n_choices: usize,
    /// Sequences where generation stops.
    #[serde(rename = "stop")]
    #[schema(example = json!(Option::None::<StopTokens>))]
    pub stop_seqs: Option<StopTokens>,
    /// Ignore model EOS tokens while still honoring explicit stops and the token limit.
    #[serde(default)]
    #[schema(example = false)]
    pub ignore_eos: bool,
    /// Seed for deterministic request-scoped sampling.
    #[schema(example = json!(Option::None::<u64>))]
    pub seed: Option<u64>,
    /// Stream the response as server-sent events.
    pub stream: Option<bool>,
    /// Sampling temperature; higher values increase randomness.
    #[schema(example = 0.7)]
    pub temperature: Option<f64>,
    /// Nucleus sampling: only tokens within the top cumulative probability mass are considered.
    #[schema(example = json!(Option::None::<f64>))]
    pub top_p: Option<f64>,
    /// Text appended after the completion.
    #[schema(example = json!(Option::None::<String>))]
    pub suffix: Option<String>,
    #[serde(rename = "user")]
    pub _user: Option<String>,
    /// Tools the model may call.
    #[schema(example = json!(Option::None::<Vec<Tool>>))]
    pub tools: Option<Vec<Tool>>,
    /// Controls which (if any) tool the model must call.
    #[schema(example = json!(Option::None::<ToolChoice>))]
    pub tool_choice: Option<ToolChoice>,

    // inference.rs additional
    /// Sample only from the k most likely tokens.
    #[schema(example = json!(Option::None::<usize>))]
    pub top_k: Option<usize>,
    /// Constrain output with a regex, JSON schema, Lark, or LLGuidance grammar.
    #[schema(example = json!(Option::None::<Grammar>))]
    pub grammar: Option<Grammar>,
    /// Drop tokens below this fraction of the top token's probability.
    #[schema(example = json!(Option::None::<f64>))]
    pub min_p: Option<f64>,
    /// Multiplicative repetition penalty; 1.0 disables it.
    #[schema(example = json!(Option::None::<f32>))]
    pub repetition_penalty: Option<f32>,
    /// DRY repetition penalty multiplier; 0 disables DRY.
    #[schema(example = json!(Option::None::<f32>))]
    pub dry_multiplier: Option<f32>,
    /// Base for DRY's exponential penalty growth.
    #[schema(example = json!(Option::None::<f32>))]
    pub dry_base: Option<f32>,
    /// Longest repeated sequence DRY leaves unpenalized.
    #[schema(example = json!(Option::None::<usize>))]
    pub dry_allowed_length: Option<usize>,
    /// Sequences that reset DRY repetition matching.
    #[schema(example = json!(Option::None::<String>))]
    pub dry_sequence_breakers: Option<Vec<String>>,
    /// Truncate inputs that exceed the model's context length instead of erroring.
    #[schema(example = json!(Option::None::<bool>))]
    #[serde(default)]
    pub truncate_sequence: Option<bool>,
    /// Token ids that end generation, alongside `stop`.
    #[schema(example = json!(Option::None::<Vec<u32>>))]
    #[serde(default)]
    pub stop_token_ids: Option<Vec<u32>>,
    /// Logits processors the engine's host registered, applied by name in this order after the penalties.
    #[schema(example = json!(Option::None::<Vec<String>>))]
    #[serde(default)]
    pub logits_processors: Option<Vec<String>>,
}

/// What an embeddings request embeds: one item, or a list with an embedding for each item.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Multiple(Vec<String>),
    Tokens(Vec<u32>),
    TokensBatch(Vec<Vec<u32>>),
    Items(Vec<EmbeddingItem>),
}

/// A text, or parts as a chat message's content has them, embedded as one.
#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
#[serde(untagged)]
pub enum EmbeddingItem {
    Text(String),
    Parts(Vec<HashMap<String, MessageInnerContent>>),
}

const EMBEDDING_INPUT_FORMS: &str =
    "expected a string, a list of strings or of content part arrays, or token ids";
const BARE_EMBEDDING_PART: &str = "a content part is not an item: `input` is a list of items, and an item with parts is an \
     array of them, as in [[{\"type\": \"text\", ...}, {\"type\": \"image_url\", ...}]]";

// by hand for the errors: a derived one could only say that no form matched
impl FromJson for EmbeddingInput {
    fn from_json(input: &Value) -> Result<Self, JsonError> {
        let items = match input {
            Value::String(text) => return Ok(Self::Single(text.clone())),
            Value::Object(_) => return Err(JsonError::new(BARE_EMBEDDING_PART)),
            Value::Array(items) => items,
            _ => return Err(JsonError::invalid_type(input, EMBEDDING_INPUT_FORMS)),
        };
        if let Some(index) = items.iter().position(Value::is_object) {
            return Err(JsonError::new(BARE_EMBEDDING_PART).at_index(index));
        }
        if let Ok(texts) = from_value(input) {
            return Ok(Self::Multiple(texts));
        }
        if let Ok(tokens) = from_value(input) {
            return Ok(Self::Tokens(tokens));
        }
        if let Ok(batch) = from_value(input) {
            return Ok(Self::TokensBatch(batch));
        }
        match from_value(input) {
            Ok(items) => Ok(Self::Items(items)),
            Err(_) => Err(JsonError::new(EMBEDDING_INPUT_FORMS)),
        }
    }
}

impl PartialSchema for EmbeddingInput {
    fn schema() -> RefOr<Schema> {
        RefOr::T(embedding_input_schema())
    }
}

impl ToSchema for EmbeddingInput {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((EmbeddingInput::name().into(), EmbeddingInput::schema()));
    }
}

fn embedding_input_schema() -> Schema {
    Schema::OneOf(
        OneOfBuilder::new()
            .item(Schema::Object(
                ObjectBuilder::new()
                    .schema_type(SchemaType::Type(Type::String))
                    .description(Some("Single input string"))
                    .build(),
            ))
            .item(Schema::Array(
                ArrayBuilder::new()
                    .items(RefOr::T(Schema::Object(
                        ObjectBuilder::new()
                            .schema_type(SchemaType::Type(Type::String))
                            .build(),
                    )))
                    .description(Some("Multiple input strings"))
                    .build(),
            ))
            .item(Schema::Array(
                ArrayBuilder::new()
                    .items(RefOr::T(Schema::Object(
                        ObjectBuilder::new()
                            .schema_type(SchemaType::Type(Type::Integer))
                            .build(),
                    )))
                    .description(Some("Single token array"))
                    .build(),
            ))
            .item(Schema::Array(
                ArrayBuilder::new()
                    .items(RefOr::T(Schema::Array(
                        ArrayBuilder::new()
                            .items(RefOr::T(Schema::Object(
                                ObjectBuilder::new()
                                    .schema_type(SchemaType::Type(Type::Integer))
                                    .build(),
                            )))
                            .build(),
                    )))
                    .description(Some("Multiple token arrays"))
                    .build(),
            ))
            .item(Schema::Array(
                ArrayBuilder::new()
                    .items(RefOr::T(message_content_schema()))
                    .description(Some(
                        "Items that are each a string or an array of a chat message's text, image and audio parts",
                    ))
                    .build(),
            ))
            .build(),
    )
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingEncodingFormat {
    #[default]
    Float,
    Base64,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct EmbeddingRequest {
    /// Model ID; "default" targets the only loaded model.
    #[schema(example = "default")]
    #[serde(default = "default_model")]
    pub model: String,
    /// What to embed: a string, or a list with an embedding for each item. An item is a string, or an array of the text,
    /// `image_url`, `audio_url` and `input_audio` parts of a chat message, for models that read them. Token ids work too.
    pub input: EmbeddingInput,
    /// Return embeddings as float arrays or base64-encoded strings.
    #[schema(example = "float")]
    #[serde(default)]
    pub encoding_format: Option<EmbeddingEncodingFormat>,
    /// Keep this many leading values of each embedding, scaled to length 1. Only for a model trained for shorter
    /// embeddings, in the lengths it was trained for or its full one; anything else is an error that names them.
    #[schema(example = json!(Option::None::<usize>))]
    pub dimensions: Option<usize>,
    #[schema(example = json!(Option::None::<String>))]
    #[serde(rename = "user")]
    pub _user: Option<String>,

    // inference.rs additional
    /// Truncate inputs that exceed the model's context length instead of erroring.
    #[schema(example = json!(Option::None::<bool>))]
    #[serde(default)]
    pub truncate_sequence: Option<bool>,
    /// The task adapter to embed with, for models that carry several (as Jina's `task`); its instruction is
    /// prepended to text inputs. Without one, the base weights embed.
    #[schema(example = json!(Option::None::<String>))]
    #[serde(default)]
    pub task: Option<String>,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EmbeddingUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum EmbeddingVector {
    Float(Vec<f32>),
    Base64(String),
}

impl PartialSchema for EmbeddingVector {
    fn schema() -> RefOr<Schema> {
        RefOr::T(embedding_vector_schema())
    }
}

impl ToSchema for EmbeddingVector {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((EmbeddingVector::name().into(), EmbeddingVector::schema()));
    }
}

fn embedding_vector_schema() -> Schema {
    Schema::OneOf(
        OneOfBuilder::new()
            .item(Schema::Array(
                ArrayBuilder::new()
                    .items(RefOr::T(Schema::Object(
                        ObjectBuilder::new()
                            .schema_type(SchemaType::Type(Type::Number))
                            .build(),
                    )))
                    .description(Some("Embedding returned as an array of floats"))
                    .build(),
            ))
            .item(Schema::Object(
                ObjectBuilder::new()
                    .schema_type(SchemaType::Type(Type::String))
                    .description(Some("Embedding returned as a base64-encoded string"))
                    .build(),
            ))
            .build(),
    )
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EmbeddingData {
    pub object: &'static str,
    pub embedding: EmbeddingVector,
    pub index: usize,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EmbeddingResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

/// Rerank request: score each document against the query with a cross-encoder or a ColBERT model (Cohere / Jina shape).
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct RerankRequest {
    /// Model ID; "default" targets the only loaded model.
    #[schema(example = "default")]
    #[serde(default = "default_model")]
    pub model: String,
    /// The query every document is scored against.
    #[schema(example = "how do I reset my password?")]
    pub query: String,
    /// The documents to score.
    #[schema(example = json!(["Open Settings and choose Reset password.", "The office opens at nine."]))]
    pub documents: Vec<String>,
    /// Return only the best `top_n` results.
    #[schema(example = json!(Option::None::<usize>))]
    #[serde(default)]
    pub top_n: Option<usize>,
    /// Include each document's text in its result.
    #[schema(example = false)]
    #[serde(default)]
    pub return_documents: bool,
    /// Return a cross-encoder's logit instead of its sigmoid, or a ColBERT model's MaxSim sum instead of its mean.
    #[schema(example = false)]
    #[serde(default)]
    pub raw_scores: bool,
    /// Truncate query and document pairs that exceed the model's context length instead of erroring. A ColBERT model
    /// always cuts its query to the length it was trained with.
    #[schema(example = json!(Option::None::<bool>))]
    #[serde(default)]
    pub truncate_sequence: Option<bool>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct RerankDocument {
    pub text: String,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct RerankResult {
    /// The document's position in the request.
    pub index: usize,
    /// The sigmoid of the cross-encoder's logit, or a ColBERT model's MaxSim averaged over the query's tokens; the logit
    /// or the sum with `raw_scores`.
    pub relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocument>,
}

/// Results ordered from the most to the least relevant.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct RerankResponse {
    pub object: &'static str,
    pub model: String,
    pub results: Vec<RerankResult>,
    pub usage: EmbeddingUsage,
}

/// The kind of a decision question, which sets the shape of its criteria and of its answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum DecisionQuestionType {
    /// One of several named options.
    Choice,
    /// A level on an ordered scale.
    Score,
    /// Whether a statement holds.
    Noul,
    /// A number read from the state, or estimated within a `range`. Only lfm3-d1 and lfm3-d1-omni answer it.
    Number,
    /// A passage of the state. Only lfm3-d1 and lfm3-d1-omni answer it.
    Text,
    /// A date read from the state. Only lfm3-d1 and lfm3-d1-omni answer it.
    Date,
    /// Where something is in the request's one picture. Only lfm3-d1 and lfm3-d1-omni answer it.
    Box,
    /// As `box`, for every instance of something.
    Boxes,
}

/// What a loaded embedding model or reranker does with a text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, inference_json::FromJson, ToSchema)]
pub struct EmbeddingCapabilities {
    /// It ranks documents (`/v1/rerank`): a cross-encoder, or a late-interaction (ColBERT) model
    pub reranks: bool,
    /// The texts the model expects before an input, by the names its `config_sentence_transformers.json` gives them;
    /// empty when it has none, as in a GGUF. The server adds none of them itself
    #[schema(example = json!({"query": "query: ", "passage": "passage: "}))]
    pub prompts: BTreeMap<String, String>,
    /// The tasks an embeddings request may name in `task`; the server adds a task's own prompt
    pub tasks: Vec<String>,
    /// What an embeddings request may ask for in `dimensions`; absent when the model takes none
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<EmbeddingDimensions>,
}

/// The lengths a model's vectors come in. The greatest is the full one, which a request without `dimensions` gets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, inference_json::FromJson, ToSchema)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum EmbeddingDimensions {
    /// Only the sizes listed
    List {
        /// From the least to the full one
        #[schema(example = json!([128, 256, 512, 768]))]
        sizes: Vec<usize>,
    },
    /// Any whole number from `min` to `max`
    Range {
        #[schema(example = 32)]
        min: usize,
        /// The full one
        #[schema(example = 1024)]
        max: usize,
    },
}

/// What a loaded speech recognition model does with audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson, ToSchema)]
pub struct TranscriptionCapabilities {
    /// It transcribes audio as it arrives, over `/v1/realtime`; otherwise only whole recordings
    pub streams: bool,
}

/// What a loaded model takes in a decision request, each option named for the request's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, inference_json::FromJson, ToSchema)]
pub struct DecisionCapabilities {
    /// The types of question it answers
    pub types: Vec<DecisionQuestionType>,
    /// A `choice` may set `multiple`
    pub multiple: bool,
    pub score_readout: bool,
    pub abstain_below: bool,
    pub set_size: bool,
    /// The state may come with pictures; false when the model loaded without the projector that reads them
    pub images: bool,
    /// The state may come with audio clips; false as for `images`
    pub audio: bool,
}

/// Whether a JSON object lacks the field's key, for a model that reads a null there and refuses an absent one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyAbsent(pub bool);

impl inference_json::FromJson for KeyAbsent {
    fn from_json(_: &Value) -> Result<Self, inference_json::JsonError> {
        Ok(Self(false))
    }

    fn absent() -> Option<Self> {
        Some(Self(true))
    }
}

/// One typed question about the request's state.
#[derive(Debug, Clone, Default, inference_json::FromJson, Serialize, ToSchema)]
pub struct DecisionRequestQuestion {
    /// Required, except by h2o-lightning, which then asks a `choice`.
    #[serde(rename = "type", default)]
    pub kind: Option<DecisionQuestionType>,
    /// The question: text, or any JSON value, which the model reads as JSON text. Required, except by vllm-d3 and
    /// h2o-lightning, whose prompts have a default question, and Nemotron 3.5 Decision, which reads null.
    #[serde(default)]
    #[schema(value_type = Object, example = "Which team should handle this?")]
    pub instructions: Value,
    #[serde(rename = "instructions", skip_serializing)]
    #[schema(ignore)]
    pub instructions_absent: KeyAbsent,
    /// `choice`: option to its description (or null); `score`: 2 to 10 level descriptions (Nemotron 3.5 Decision: 256),
    /// lowest first; `noul`: optional descriptions of `true` and `false`.
    #[serde(default)]
    #[schema(value_type = Option<Object>, example = json!({"billing": null, "shipping": null}))]
    pub criteria: Option<Value>,
    /// For a `choice`: any number of the options may hold, each with a probability of its own. Only lfm3-d1 and
    /// lfm3-d1-omni answer it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub multiple: bool,
    /// For a `number`: the lowest and the highest value it can be, among which the model estimates it. Without it, the
    /// number is read from the state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(example = json!([0, 10]))]
    pub range: Option<[f64; 2]>,
    /// For a `number` with a `range`: how far apart the values are, which has to divide the range. The model reads at
    /// most 128 values, so a finer step, or none, spreads that many over the range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// For a `number`: what it counts or is measured in, such as `minutes`, which the model reads and the answer repeats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// For `boxes`: the most instances to read, 1 to 16; 16 by default. Fewer take a shorter prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<usize>,
}

/// How a `score` is read from the probabilities of its levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum DecisionScoreReadout {
    /// The first level by which half of the probability is reached.
    Median,
    /// The expected level, which can fall between two.
    Mean,
    /// The most probable level.
    Argmax,
}

/// Decision request: typed questions about a state, each answered by a decision model in one pass. It takes the shape
/// of TypeSafe's System One API, which `/v1/systemone` also serves.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct DecisionRequest {
    /// Model ID; "default" targets the only loaded model.
    #[schema(example = "default")]
    #[serde(default = "default_model")]
    pub model: String,
    /// The content to evaluate: text, or any JSON value, which the model reads as JSON text.
    #[schema(value_type = Object, example = "Customer message: I was charged twice for my order.")]
    pub state: Value,
    /// Question id to question; each is answered on its own.
    #[schema(value_type = Object)]
    pub questions: IndexMap<String, DecisionRequestQuestion>,
    /// Images as data URLs, for the decision types whose prompt has a place for them; `images` names the same.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    /// As `files`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// System One requests may carry an empty object here; Nemotron 3.5 Decision refuses anything in it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<Object>)]
    pub assets: Option<Value>,
    /// How every `score` of the request is read, its median by default. Only lfm3-d1 and lfm3-d1-omni take it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_readout: Option<DecisionScoreReadout>,
    /// Over 0 and at most 1: a `choice` with an "I don't know" option picks it when no other option has at least this
    /// share of the probability of the others together. Only lfm3-d1 and lfm3-d1-omni take it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(example = 0.6)]
    pub abstain_below: Option<f64>,
    /// How many questions share one prompt, 1 by default. More read the state fewer times, but then an answer depends
    /// a little on the questions beside it. Only lfm3-d1 and lfm3-d1-omni take it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(minimum = 1)]
    pub set_size: Option<usize>,
}

/// The edges of a box, as fractions of the picture's height and width from its top left corner.
#[derive(Debug, Clone, Copy, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct DecisionBox {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
}

/// One of the instances a `boxes` question found.
#[derive(Debug, Clone, Copy, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct DecisionFoundBox {
    #[serde(rename = "box")]
    pub area: DecisionBox,
    /// The probability that the picture has at least this many instances, in the order the model found them.
    pub found: f64,
    /// The probability that the box is right.
    pub confidence: f64,
}

/// A question's answer, shaped by its type.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum DecisionAnswer {
    Choice {
        /// The most probable option.
        choice: String,
        /// Each option's probability; they sum to 1.
        #[schema(value_type = Object)]
        probabilities: IndexMap<String, f64>,
        /// From 0 (all options equally likely) to 1 (certain).
        confidence: f64,
    },
    /// To a `choice` with `multiple`.
    #[serde(rename = "choice")]
    #[schema(title = "Choices")]
    Choices {
        /// The options that hold, those with a probability of at least 0.5; it can be empty.
        choices: Vec<String>,
        /// Each option's probability of holding, independent of the others'.
        #[schema(value_type = Object)]
        probabilities: IndexMap<String, f64>,
    },
    Score {
        /// The expected level index, weighted by probability; it can fall between two levels.
        score: f64,
        /// Each level index's description, as the request gave it.
        #[schema(value_type = Object)]
        legend: IndexMap<String, Value>,
        /// Each level index's probability; they sum to 1.
        #[schema(value_type = Object)]
        probabilities: IndexMap<String, f64>,
        confidence: f64,
    },
    Noul {
        /// The probability that the statement holds.
        noul: f64,
    },
    /// To a `number` with a `range`.
    #[serde(rename = "number")]
    #[schema(title = "Estimate")]
    Estimate {
        /// The median estimate, one of the values the range and the step give.
        number: f64,
        /// The values that hold the middle 80% of the probability, from the 10th to the 90th percentile.
        interval: [f64; 2],
        /// The question's `unit`.
        unit: Option<String>,
    },
    /// To a `number` without a `range`.
    Number {
        /// The number written there; null when there is none, or when the state leaves open which one it is.
        number: Option<f64>,
        /// The question's `unit`, else the percent sign or the currency written beside the number.
        unit: Option<String>,
        /// The passage it is read from; null when the model finds no answer.
        text: Option<String>,
        /// Where `text` starts and ends in the state, in characters; a state that is not text is JSON indented by two
        /// spaces.
        span: Option<[usize; 2]>,
        /// The probability that the state has an answer.
        found: f64,
        /// The JSON pointer of the string that holds it, if one string of a JSON state does.
        #[serde(skip_serializing_if = "Option::is_none")]
        path: Option<String>,
    },
    Text {
        /// The passage of the state; null when the model finds no answer.
        text: Option<String>,
        /// As a `number`'s.
        span: Option<[usize; 2]>,
        found: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        path: Option<String>,
    },
    Date {
        /// The date written there, as ISO 8601 has it (`2026-04-30`); null when there is none, or when the state leaves
        /// open which one it is.
        date: Option<String>,
        /// As a `number`'s.
        text: Option<String>,
        span: Option<[usize; 2]>,
        found: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        path: Option<String>,
    },
    Box {
        /// Where it is; null when `found` is below 0.5.
        #[serde(rename = "box")]
        area: Option<DecisionBox>,
        /// The probability that it is in the picture.
        found: f64,
        /// The probability that the box is right; 0 without one.
        confidence: f64,
    },
    Boxes {
        /// The instances found, by their left edge, then their top.
        boxes: Vec<DecisionFoundBox>,
        /// How many they are.
        count: usize,
        /// Whether as many were found as the question reads, so there may be more.
        at_least: bool,
        /// For each k up to the question's `max`, the probability that there are at least k.
        presence: Vec<f64>,
    },
}

impl<'de> serde::Deserialize<'de> for DecisionAnswer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::from_json(&Value::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

// by hand, since two shapes share the tag `choice`, and two `number`
impl FromJson for DecisionAnswer {
    fn from_json(answer: &Value) -> Result<Self, JsonError> {
        #[derive(inference_json::FromJson)]
        struct Choices {
            choices: Vec<String>,
            probabilities: IndexMap<String, f64>,
        }
        #[derive(inference_json::FromJson)]
        struct Estimate {
            number: f64,
            interval: [f64; 2],
            unit: Option<String>,
        }
        #[derive(inference_json::FromJson)]
        #[serde(tag = "type", rename_all = "lowercase")]
        enum Single {
            Choice {
                choice: String,
                probabilities: IndexMap<String, f64>,
                confidence: f64,
            },
            Score {
                score: f64,
                legend: IndexMap<String, Value>,
                probabilities: IndexMap<String, f64>,
                confidence: f64,
            },
            Noul {
                noul: f64,
            },
            Number {
                number: Option<f64>,
                unit: Option<String>,
                text: Option<String>,
                span: Option<[usize; 2]>,
                found: f64,
                path: Option<String>,
            },
            Text {
                text: Option<String>,
                span: Option<[usize; 2]>,
                found: f64,
                path: Option<String>,
            },
            Date {
                date: Option<String>,
                text: Option<String>,
                span: Option<[usize; 2]>,
                found: f64,
                path: Option<String>,
            },
            Box {
                #[serde(rename = "box")]
                area: Option<DecisionBox>,
                found: f64,
                confidence: f64,
            },
            Boxes {
                boxes: Vec<DecisionFoundBox>,
                count: usize,
                at_least: bool,
                presence: Vec<f64>,
            },
        }
        if answer.get("type").and_then(Value::as_str) == Some("choice")
            && answer.get("choices").is_some()
        {
            let Choices {
                choices,
                probabilities,
            } = from_value(answer)?;
            return Ok(Self::Choices {
                choices,
                probabilities,
            });
        }
        if answer.get("type").and_then(Value::as_str) == Some("number")
            && answer.get("interval").is_some()
        {
            let Estimate {
                number,
                interval,
                unit,
            } = from_value(answer)?;
            return Ok(Self::Estimate {
                number,
                interval,
                unit,
            });
        }
        Ok(match from_value(answer)? {
            Single::Choice {
                choice,
                probabilities,
                confidence,
            } => Self::Choice {
                choice,
                probabilities,
                confidence,
            },
            Single::Score {
                score,
                legend,
                probabilities,
                confidence,
            } => Self::Score {
                score,
                legend,
                probabilities,
                confidence,
            },
            Single::Noul { noul } => Self::Noul { noul },
            Single::Number {
                number,
                unit,
                text,
                span,
                found,
                path,
            } => Self::Number {
                number,
                unit,
                text,
                span,
                found,
                path,
            },
            Single::Text {
                text,
                span,
                found,
                path,
            } => Self::Text {
                text,
                span,
                found,
                path,
            },
            Single::Date {
                date,
                text,
                span,
                found,
                path,
            } => Self::Date {
                date,
                text,
                span,
                found,
                path,
            },
            Single::Box {
                area,
                found,
                confidence,
            } => Self::Box {
                area,
                found,
                confidence,
            },
            Single::Boxes {
                boxes,
                count,
                at_least,
                presence,
            } => Self::Boxes {
                boxes,
                count,
                at_least,
                presence,
            },
        })
    }
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct DecisionUsage {
    /// The prompt tokens of every question.
    pub input_tokens: u32,
    /// Always 0: a decision generates no tokens.
    pub output_tokens: u32,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct DecisionResponse {
    pub model: String,
    /// Question id to its answer, in the request's order.
    #[schema(value_type = Object)]
    pub answers: IndexMap<String, DecisionAnswer>,
    pub usage: DecisionUsage,
}

/// Image generation request
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct ImageGenerationRequest {
    /// Model ID; "default" targets the only loaded model.
    #[schema(example = "mistral")]
    #[serde(default = "default_model")]
    pub model: String,
    #[schema(example = "Draw a picture of a majestic, snow-covered mountain.")]
    pub prompt: String,
    /// How many choices to generate.
    #[serde(rename = "n")]
    #[serde(default = "default_1usize")]
    #[schema(example = 1)]
    pub n_choices: usize,
    /// Return generated images as URLs or base64 data.
    #[serde(default = "default_response_format")]
    pub response_format: ImageGenerationResponseFormat,
    /// Image height in pixels
    #[serde(default = "default_720usize")]
    #[schema(example = 720)]
    pub height: usize,
    /// Image width in pixels
    #[serde(default = "default_1280usize")]
    #[schema(example = 1280)]
    pub width: usize,
    /// Denoising steps (1 to 1000) when not the model's own; an inference.rs extension.
    #[serde(default)]
    pub steps: Option<usize>,
    /// Classifier-free guidance scale when not the model's own; an inference.rs extension.
    #[serde(default)]
    pub guidance_scale: Option<f64>,
    /// Seeds the noise, so a request repeats its image; an inference.rs extension.
    #[serde(default)]
    pub seed: Option<u64>,
}

impl ImageGenerationRequest {
    /// A request for one image of `prompt`, every other field at its default.
    pub fn new(prompt: impl Into<String>) -> Self {
        serde_json::from_value(serde_json::json!({"prompt": prompt.into()}))
            .expect("an image request needs only its prompt")
    }
}

/// One image an edit request conditions on.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct ImageReference {
    /// An `http(s)` or `data:` URL, or `media://N` for the request's Nth attached buffer.
    #[schema(example = "data:image/png;base64,...")]
    pub image_url: String,
}

/// Image edit request: one image to edit, or several subject references for a new scene.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct ImageEditRequest {
    /// Model ID; "default" targets the only loaded model.
    #[schema(example = "default")]
    #[serde(default = "default_model")]
    pub model: String,
    /// The edit instruction, or the scene the subjects are placed in.
    #[schema(example = "Make the sky stormy.")]
    pub prompt: String,
    /// The image to edit, or the subject references.
    pub images: Vec<ImageReference>,
    /// How many choices to generate.
    #[serde(rename = "n")]
    #[serde(default = "default_1usize")]
    #[schema(example = 1)]
    pub n_choices: usize,
    /// Return the images as URLs or base64 data.
    #[serde(default = "default_response_format")]
    pub response_format: ImageGenerationResponseFormat,
    /// Image width in pixels; with neither size, one image keeps its aspect and several take the first's.
    #[serde(default)]
    pub width: Option<usize>,
    /// Image height in pixels.
    #[serde(default)]
    pub height: Option<usize>,
    /// Denoising steps (1 to 1000) when not the model's own; an inference.rs extension.
    #[serde(default)]
    pub steps: Option<usize>,
    /// Classifier-free guidance scale when not the model's own; an inference.rs extension.
    #[serde(default)]
    pub guidance_scale: Option<f64>,
    /// Seeds the noise, so a request repeats its image; an inference.rs extension.
    #[serde(default)]
    pub seed: Option<u64>,
}

impl ImageEditRequest {
    /// A request editing `images` by `prompt`, every other field at its default.
    pub fn new(prompt: impl Into<String>, images: impl IntoIterator<Item = String>) -> Self {
        let images: Vec<_> = images
            .into_iter()
            .map(|image_url| ImageReference { image_url })
            .collect();
        serde_json::from_value(serde_json::json!({"prompt": prompt.into(), "images": images}))
            .expect("an edit request needs only its prompt and images")
    }
}

/// Audio format options for speech generation responses.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson, Default, ToSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum AudioResponseFormat {
    /// Widely compatible, lossy compression, good for web streaming
    Mp3,
    /// Good compression efficiency, ideal for real-time communication
    Opus,
    /// High-quality lossy compression, commonly used in mobile applications
    Aac,
    /// Lossless compression, larger file sizes but good audio quality
    Flac,
    /// Uncompressed, largest file sizes but maximum compatibility
    #[default]
    Wav,
    ///  Raw audio data, requires additional format specification
    Pcm,
}

impl AudioResponseFormat {
    /// Generate the appropriate MIME content type string for this audio format.
    pub fn audio_content_type(
        &self,
        pcm_rate: usize,
        pcm_channels: usize,
        pcm_format: &'static str,
    ) -> String {
        let content_type = match &self {
            AudioResponseFormat::Mp3 => "audio/mpeg".to_string(),
            AudioResponseFormat::Opus => "audio/ogg; codecs=opus".to_string(),
            AudioResponseFormat::Aac => "audio/aac".to_string(),
            AudioResponseFormat::Flac => "audio/flac".to_string(),
            AudioResponseFormat::Wav => "audio/wav".to_string(),
            AudioResponseFormat::Pcm => format!("audio/pcm; codecs=1; format={pcm_format}"),
        };

        format!("{content_type}; rate={pcm_rate}; channels={pcm_channels}")
    }
}

/// Speech generation request
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct SpeechGenerationRequest {
    /// The TTS model to use for audio generation.
    #[schema(example = "nari-labs/Dia-1.6B")]
    #[serde(default = "default_model")]
    pub model: String,
    /// The text content to convert to speech.
    #[schema(
        example = "[S1] Dia is an open weights text to dialogue model. [S2] You get full control over scripts and voices. [S1] Wow. Amazing. (laughs) [S2] Try it now on Git hub or Hugging Face."
    )]
    pub input: String,
    /// A voice the model ships (Kokoro: e.g. `af_heart`, several comma-separated are blended; Qwen3-TTS CustomVoice:
    /// e.g. `ryan`). A loaded model's card lists its voices, and what else it takes, under `speech`.
    #[serde(default)]
    #[schema(example = "af_heart")]
    pub voice: Option<String>,
    /// How to speak: tone, emotion, pace (Qwen3-TTS 1.7B); a VoiceDesign model reads the voice itself from it, and
    /// OmniVoice reads it as tags (`female, low pitch, british accent`), VoxCPM2 as a description of either.
    /// Other models ignore it.
    #[serde(default)]
    pub instructions: Option<String>,
    /// The language to speak, by name (`english`, `chinese`, ...; Qwen3-TTS, OmniVoice, multilingual Chatterbox, OuteTTS,
    /// LFM3). Unset, the model picks it.
    #[serde(default)]
    pub language: Option<String>,
    /// A clip of the voice to clone, as a base64-encoded audio file (WAV, FLAC, MP3, OGG; Qwen3-TTS Base,
    /// OmniVoice, Chatterbox, Pocket TTS, VoxCPM2, ZONOS3, Fish Audio S2 and Drama 3).
    #[serde(default)]
    pub reference_audio: Option<String>,
    /// What `reference_audio` says. With it the model continues the clip, which copies the voice most closely
    /// (Qwen3-TTS Base, VoxCPM2, Fish Audio S2 and Drama 3); without it the model takes the voice alone. OmniVoice needs
    /// it, and others ignore it.
    #[serde(default)]
    pub reference_text: Option<String>,
    /// Speaking rate, 1.0 being the model's own (Kokoro, OmniVoice, ZONOS3).
    #[serde(default)]
    pub speed: Option<f32>,
    /// The model's own phoneme string, spoken in place of `input` (Kokoro; without it, `input` is phonemized).
    #[serde(default)]
    pub phonemes: Option<String>,
    /// Seeds the model's sampling noise, so a request repeats exactly.
    #[serde(default)]
    pub seed: Option<u64>,
    /// The desired audio format for the generated speech: `wav` or `pcm`, `wav` when unset (OpenAI's default, `mp3`,
    /// is not encoded).
    #[schema(example = "wav")]
    #[serde(default)]
    pub response_format: AudioResponseFormat,
    /// Answers with JSON (`SpeechWithTimestamps`): the audio in `response_format`, base64-encoded, and when each word
    /// of `input` is spoken, with its IPA. Kokoro times words; another model answers with no words.
    #[serde(default)]
    pub timestamps: bool,
}

/// A word of a speech request's `input` and when it is spoken, in seconds from the start of the audio.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct SpeechWord {
    pub word: String,
    /// The word's canonical IPA, as the phonemizer read it; empty when it couldn't be placed on the word.
    pub ipa: String,
    pub start: f64,
    pub end: f64,
}

/// The answer to a speech request with `timestamps`.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct SpeechWithTimestamps {
    /// The audio in the request's `response_format`, base64-encoded.
    pub audio: String,
    /// The audio's media type.
    pub content_type: String,
    /// Seconds of audio.
    pub duration: f64,
    /// The input's words in order; empty for a model that can't time them.
    pub words: Vec<SpeechWord>,
}

impl SpeechGenerationRequest {
    /// A request to speak `input` into `response_format` audio with the default model.
    pub fn new(input: impl Into<String>, response_format: AudioResponseFormat) -> Self {
        Self {
            model: default_model(),
            input: input.into(),
            voice: None,
            speed: None,
            phonemes: None,
            seed: None,
            instructions: None,
            language: None,
            reference_audio: None,
            reference_text: None,
            response_format,
            timestamps: false,
        }
    }
}

/// The score a music model writes before it sings, in ABC notation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum MusicScoreMode {
    /// The melody and its chords.
    Full,
    Melody,
    /// None: the song is sung from its style and lyrics alone.
    Off,
}

/// What a loaded music model takes in a music request. Every one takes `seed`, `guidance_scale` from 0 to 20 and `steps`
/// from 1 to 1000.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct MusicCapabilities {
    /// What its publisher calls it, to show beside its songs: MiniMax-Music3's license asks for that in a product
    #[schema(example = "YuE2")]
    pub name: String,
    /// `lyrics`, which every one needs, may be an empty text
    pub empty_lyrics: bool,
    /// The longest song in seconds; a long prompt can leave room for less
    pub max_duration: f64,
    /// The `guidance_scale` of a request without one, in the first of `score_modes`
    pub guidance_scale: f32,
    /// The `steps` of a request without them
    pub steps: usize,
    /// The `score_mode`s it takes, the first standing for none given; empty when it writes no score, and then a request's
    /// `score` is an error too
    pub score_modes: Vec<MusicScoreMode>,
}

/// Music generation request. A field the loaded model has no use for is an error.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct MusicGenerationRequest {
    /// The music model to use.
    #[schema(example = "m-a-p/YuE2-3B")]
    #[serde(default = "default_model")]
    pub model: String,
    /// The style: genre, mood, instruments, voice, tempo.
    #[schema(example = "indie folk, warm female voice, acoustic guitar, 92 bpm")]
    pub prompt: String,
    /// What to sing, with its sections marked (`[Verse]`, `[Chorus]`). YuE2 and MiniMax-Music3 need it.
    #[serde(default)]
    #[schema(example = "[Verse]\nThe tide turns at noon\nThe boats turn with it\n")]
    pub lyrics: Option<String>,
    /// The most seconds of audio, up to the model's limit, which it is when unset (YuE2: 360; MiniMax-Music3: 360, or
    /// less after a long prompt). The model ends a song itself; one that reaches this first is cut there, and its finish reason is `length`.
    #[serde(default)]
    pub max_duration: Option<f64>,
    /// Seeds the model's sampling, so a request repeats exactly.
    #[serde(default)]
    pub seed: Option<u64>,
    /// `wav` or `pcm` (16-bit little-endian), `wav` when unset.
    #[schema(example = "wav")]
    #[serde(default)]
    pub response_format: AudioResponseFormat,
    /// Classifier-free guidance strength from 0 to 20, 1 having none (MiniMax-Music3: 1.7 when unset). Any but 1 takes
    /// twice the work.
    #[serde(default)]
    pub guidance_scale: Option<f32>,
    /// The steps from noise to sound (YuE2: 32 when unset; MiniMax-Music3: 30).
    #[serde(default)]
    pub steps: Option<usize>,
    /// The score the model writes first, `full` when unset. MiniMax-Music3 writes none.
    #[serde(default)]
    pub score_mode: Option<MusicScoreMode>,
    /// A score to sing in ABC notation, in place of one of the model's own.
    #[serde(default)]
    pub score: Option<String>,
    /// Answers with JSON (`MusicWithDetails`): the audio in `response_format`, base64-encoded, its length, why it
    /// ended and its score.
    #[serde(default)]
    pub details: bool,
}

impl MusicGenerationRequest {
    /// A request for a song in the style of `prompt` with the default model.
    pub fn new(prompt: impl Into<String>, response_format: AudioResponseFormat) -> Self {
        Self {
            model: default_model(),
            prompt: prompt.into(),
            lyrics: None,
            max_duration: None,
            seed: None,
            response_format,
            guidance_scale: None,
            steps: None,
            score_mode: None,
            score: None,
            details: false,
        }
    }
}

/// Why a song ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum MusicFinishReason {
    /// The model ended it.
    Stop,
    /// It, or its score, reached its limit and was cut.
    Length,
}

impl MusicFinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

/// The answer to a music request with `details`.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct MusicWithDetails {
    /// The audio in the request's `response_format`, base64-encoded.
    pub audio: String,
    /// The audio's media type.
    pub content_type: String,
    /// Seconds of audio.
    pub duration: f64,
    pub finish_reason: MusicFinishReason,
    /// The score it was sung from, in ABC notation; null without one.
    pub score: Option<String>,
}

/// What a transcription answers with: OpenAI's formats.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptionResponseFormat {
    /// `{"text": ...}`
    #[default]
    Json,
    /// The transcript alone, as plain text.
    Text,
    Srt,
    /// The transcript with its duration, segments and (when asked) words, each timed.
    VerboseJson,
    Vtt,
    /// An English translation spoken, by a model that speaks it (Hibiki). An inference.rs extension.
    Wav,
    /// As `wav`, the samples alone: 16-bit little-endian, one channel.
    Pcm,
}

impl TranscriptionResponseFormat {
    pub fn content_type(self) -> &'static str {
        match self {
            Self::Json | Self::VerboseJson => "application/json",
            Self::Text => "text/plain; charset=utf-8",
            Self::Srt => "application/x-subrip; charset=utf-8",
            Self::Vtt => "text/vtt; charset=utf-8",
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
        }
    }

    /// The format of its speech, for one that is spoken.
    pub fn speech(self) -> Option<AudioResponseFormat> {
        match self {
            Self::Wav => Some(AudioResponseFormat::Wav),
            Self::Pcm => Some(AudioResponseFormat::Pcm),
            _ => None,
        }
    }
}

/// What a recognizer writes: the speech in its own language, or an English translation of it (Whisper only).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptionTask {
    #[default]
    Transcribe,
    Translate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum TimestampGranularity {
    Word,
    Segment,
}

/// Opens a streamed transcription on a streaming model (Nemotron streaming ASR, VibeVoice-ASR Streaming): mono audio
/// is pushed as it arrives and each push returns the text it adds; an inference.rs extension.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct TranscriptionSessionRequest {
    #[schema(example = "nvidia/nemotron-speech-streaming-en-0.6b")]
    #[serde(default = "default_model")]
    pub model: String,
    /// As for [`TranscriptionRequest`]: a Nemotron-3.5 language, unset to identify it.
    #[serde(default)]
    pub language: Option<String>,
    /// As for [`TranscriptionRequest`]: context the model takes with the audio (VibeVoice-ASR Streaming's hotwords).
    #[serde(default)]
    pub prompt: Option<String>,
    /// The sample rate of the mono audio pushed; it is resampled to the model's.
    #[serde(default = "default_session_sample_rate")]
    #[schema(example = 24000)]
    pub sample_rate: u32,
    /// How the finished session's whole transcript is rendered.
    #[serde(default)]
    pub response_format: TranscriptionResponseFormat,
    #[serde(default)]
    pub timestamp_granularities: Vec<TimestampGranularity>,
}

fn default_session_sample_rate() -> u32 {
    16_000
}

impl TranscriptionSessionRequest {
    /// A session for the default model with audio at `sample_rate`.
    pub fn new(sample_rate: u32) -> Self {
        Self {
            model: default_model(),
            language: None,
            prompt: None,
            sample_rate,
            response_format: TranscriptionResponseFormat::default(),
            timestamp_granularities: Vec::new(),
        }
    }

    /// The upload request a finished session renders its transcript as.
    pub fn as_transcription_request(&self) -> TranscriptionRequest {
        TranscriptionRequest {
            model: self.model.clone(),
            language: self.language.clone(),
            prompt: self.prompt.clone(),
            timestamp_granularities: self.timestamp_granularities.clone(),
            ..TranscriptionRequest::new(self.response_format)
        }
    }
}

/// Opens an audio buffer on a model that hears audio as it is recorded (Fish Realtime): mono audio at the model's rate is
/// pushed as it arrives and encoded there and then, and a chat request names the buffer in place of the clip; an
/// inference.rs extension.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct AudioBufferRequest {
    #[schema(example = "ggml-org/Realtime1-Mini-Thinker-GGUF")]
    #[serde(default = "default_model")]
    pub model: String,
    /// The rate of the audio to be pushed, to have a rate the model does not hear at refused; the opened buffer states
    /// the model's.
    #[serde(default)]
    #[schema(example = 16000)]
    pub sample_rate: Option<u32>,
    /// The seconds without a push or a request after which the buffer goes away: 600 by default, 3600 at most.
    #[serde(default)]
    #[schema(example = 600)]
    pub expires_after_seconds: Option<u64>,
}

impl Default for AudioBufferRequest {
    fn default() -> Self {
        Self {
            model: default_model(),
            sample_rate: None,
            expires_after_seconds: None,
        }
    }
}

/// The text one push to a streamed transcription adds.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct TranscriptionDelta {
    pub delta: String,
}

/// Speech recognition request; the audio itself travels beside it (a multipart `file` over HTTP).
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct TranscriptionRequest {
    /// The speech recognition model to use.
    #[schema(example = "nvidia/parakeet-tdt-0.6b-v3")]
    #[serde(default = "default_model")]
    pub model: String,
    /// The audio's language (`de-DE`, `de`), for Nemotron-3.5 and Cohere Transcribe 2; unset lets them identify it.
    /// Parakeet ignores it.
    #[serde(default)]
    pub language: Option<String>,
    /// Text to steer the transcript: what came before the audio (Whisper), or context such as hotwords (VibeVoice-ASR);
    /// other models ignore it.
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub response_format: TranscriptionResponseFormat,
    /// 0 to 1. Whisper: unset or 0 decodes at 0 and raises the temperature on a window whose text repeats itself or
    /// is improbable; above 0, every window at it. Parakeet decodes greedily and ignores it.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Timestamps `verbose_json` carries; segments are always given, words only when asked for.
    #[serde(default)]
    pub timestamp_granularities: Vec<TimestampGranularity>,
    /// Beam search over this many hypotheses (1 to 16) for Whisper or an RNN-T or TDT model; unset decodes greedily.
    #[serde(default)]
    pub beam_size: Option<usize>,
    /// Whisper's beam patience (above 0, 1 when unset): the search ends once `beam_size * patience` hypotheses
    /// have finished. An inference.rs extension.
    #[serde(default)]
    pub patience: Option<f32>,
    /// Whisper takes each window's predecessor's text as context (on unless `false`); off keeps a window's
    /// failure from carrying into the next. An inference.rs extension.
    #[serde(default)]
    pub condition_on_previous_text: Option<bool>,
    /// A diarization model to run over the same audio: segments then break where the speaker changes, and segments
    /// and words carry the speaker. Naming the transcription model itself has a model that tags speakers (Nemotron
    /// 3.5 Transcribe) attribute them.
    #[serde(default)]
    #[schema(example = "diarization")]
    pub diarization_model: Option<String>,
    /// With `diarization_model`, a second pass over the long turns another speaker cuts into, where the first pass
    /// drops words; on unless `false`. An inference.rs extension.
    #[serde(default)]
    pub overlap_pass: Option<bool>,
    /// A forced aligner (Qwen3-ForcedAligner, Cohere Transcribe 2) that times the transcript's words, for a model that writes none itself
    /// (Qwen3-ASR): words, segments, subtitles and `diarization_model` then work as with a model that times its own.
    /// An inference.rs extension.
    #[serde(default)]
    #[schema(example = "aligner")]
    pub alignment_model: Option<String>,
    /// A language identification model (VoxLingua107) that names the language when `language` is unset; the
    /// recognizer is told it, and the response's `language` gives it. A language the recognizer does not take
    /// transcribes as if unset. An inference.rs extension.
    #[serde(default)]
    #[schema(example = "language-id")]
    pub language_model: Option<String>,
    /// How Cohere Transcribe 2 writes speech down: `verbatim` (when unset) keeps fillers and repetitions, `clean` leaves
    /// them out. Other models ignore it. An inference.rs extension.
    #[serde(default)]
    #[schema(example = "clean")]
    pub transcript_mode: Option<String>,
    /// `translate` writes an English translation (Whisper); `/v1/audio/translations` sets it. An inference.rs
    /// extension.
    #[serde(default)]
    pub task: TranscriptionTask,
}

impl TranscriptionRequest {
    /// A request for the default model's transcript in `response_format`.
    pub fn new(response_format: TranscriptionResponseFormat) -> Self {
        Self {
            model: default_model(),
            language: None,
            prompt: None,
            response_format,
            temperature: None,
            timestamp_granularities: Vec::new(),
            beam_size: None,
            patience: None,
            condition_on_previous_text: None,
            diarization_model: None,
            overlap_pass: None,
            alignment_model: None,
            language_model: None,
            transcript_mode: None,
            task: TranscriptionTask::Transcribe,
        }
    }
}

#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct TranscriptionResponse {
    pub text: String,
}

/// A timed word of a transcript, in seconds from the start of the audio.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct TranscriptionWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
    /// The diarizer's index of who says it, when the request named a `diarization_model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<usize>,
}

/// A timed span of a transcript, about a sentence.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct TranscriptionSegment {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// The diarizer's index of who speaks it, when the request named a `diarization_model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct VerboseTranscriptionResponse {
    /// Always `transcribe`.
    pub task: String,
    /// The language the model was told or identified (Nemotron-3.5, as `de-DE`); otherwise the request's, echoed.
    pub language: Option<String>,
    /// Seconds of audio.
    pub duration: f64,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<TranscriptionWord>>,
    pub segments: Vec<TranscriptionSegment>,
}

/// A transcript rendered in its requested format.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionOutput {
    /// The transcript; in an audio format, its text.
    pub body: String,
    /// The spoken translation, in an audio format.
    pub audio: Option<Vec<u8>>,
    pub content_type: String,
}

impl TranscriptionOutput {
    /// What the request's format asked for, as `content_type` names it.
    pub fn into_bytes(self) -> Vec<u8> {
        self.audio.unwrap_or_else(|| self.body.into_bytes())
    }
}

// SubRip's `HH:MM:SS,mmm`, or WebVTT's with a full stop
fn subtitle_time(seconds: f64, separator: char) -> String {
    let millis = (seconds.max(0.0) * 1000.0).round() as u64;
    let (h, m, s, ms) = (
        millis / 3_600_000,
        millis / 60_000 % 60,
        millis / 1000 % 60,
        millis % 1000,
    );
    format!("{h:02}:{m:02}:{s:02}{separator}{ms:03}")
}

/// Segments as SubRip subtitles.
pub fn transcript_srt(segments: &[TranscriptionSegment]) -> String {
    segments
        .iter()
        .enumerate()
        .map(|(i, s)| {
            format!(
                "{}\n{} --> {}\n{}{}\n",
                i + 1,
                subtitle_time(s.start, ','),
                subtitle_time(s.end, ','),
                s.speaker
                    .map(|n| format!("Speaker {n}: "))
                    .unwrap_or_default(),
                s.text
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Segments as WebVTT subtitles.
pub fn transcript_vtt(segments: &[TranscriptionSegment]) -> String {
    let cues = segments
        .iter()
        .map(|s| {
            // a WebVTT voice span names the speaker
            format!(
                "{} --> {}\n{}{}\n",
                subtitle_time(s.start, '.'),
                subtitle_time(s.end, '.'),
                s.speaker
                    .map(|n| format!("<v Speaker {n}>"))
                    .unwrap_or_default(),
                s.text
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("WEBVTT\n\n{cues}")
}

/// Voice activity request; the audio travels beside it (a multipart `file` over HTTP). An unset field keeps the
/// reference `get_speech_timestamps` default.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct VoiceActivityRequest {
    /// The voice activity model to use.
    #[serde(default = "default_model")]
    #[schema(example = "default")]
    pub model: String,
    /// Probability at which speech starts (0.5).
    #[serde(default)]
    pub threshold: Option<f32>,
    /// Probability under which speech may end (`threshold - 0.15`, at least 0.01).
    #[serde(default)]
    pub neg_threshold: Option<f32>,
    /// Shorter speech is dropped (250).
    #[serde(default)]
    pub min_speech_duration_ms: Option<f64>,
    /// Longer speech is split at its longest silence (unbounded).
    #[serde(default)]
    pub max_speech_duration_s: Option<f64>,
    /// Silence shorter than this does not end speech (100).
    #[serde(default)]
    pub min_silence_duration_ms: Option<f64>,
    /// Padding on each side of a segment (30).
    #[serde(default)]
    pub speech_pad_ms: Option<f64>,
    /// Also return the speech probability of every chunk.
    #[serde(default)]
    pub return_probabilities: bool,
}

impl VoiceActivityRequest {
    /// A request for the default model's segments, with the reference defaults.
    pub fn new() -> Self {
        Self {
            model: default_model(),
            threshold: None,
            neg_threshold: None,
            min_speech_duration_ms: None,
            max_speech_duration_s: None,
            min_silence_duration_ms: None,
            speech_pad_ms: None,
            return_probabilities: false,
        }
    }
}

impl Default for VoiceActivityRequest {
    fn default() -> Self {
        Self::new()
    }
}

/// A span of speech, in seconds from the start of the audio.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct SpeechSegment {
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct VoiceActivityResponse {
    /// Seconds of audio.
    pub duration: f64,
    pub segments: Vec<SpeechSegment>,
    /// Seconds each probability covers.
    pub chunk_seconds: f64,
    /// Speech probability per chunk, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<Vec<f32>>,
}

/// Spoken language identification request; the audio travels beside it (a multipart `file` over HTTP). A clip past
/// a minute is read for its first minute.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct LanguageIdRequest {
    /// The language identification model to use.
    #[serde(default = "default_model")]
    #[schema(example = "default")]
    pub model: String,
    /// How many of the likeliest languages to list (5); 0 lists every language the model knows.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Also return the pooled utterance embedding the classifier reads (256 values for VoxLingua107).
    #[serde(default)]
    pub return_embedding: bool,
}

impl LanguageIdRequest {
    /// A request for the default model's five likeliest languages.
    pub fn new() -> Self {
        Self {
            model: default_model(),
            top_k: None,
            return_embedding: false,
        }
    }
}

impl Default for LanguageIdRequest {
    fn default() -> Self {
        Self::new()
    }
}

/// A language and how likely the audio is in it.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct LanguageScore {
    /// ISO 639-1 code (639-3 where a language has no two-letter code).
    #[schema(example = "en")]
    pub language: String,
    #[schema(example = "English")]
    pub name: String,
    pub probability: f32,
}

#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct LanguageIdResponse {
    /// The likeliest language's code.
    #[schema(example = "en")]
    pub language: String,
    /// Its probability.
    pub probability: f32,
    /// The likeliest language is under even odds: the clip may be another language, mixed, or not speech.
    pub ambiguous: bool,
    /// Seconds of audio read.
    pub duration: f64,
    /// The likeliest languages, likeliest first.
    pub languages: Vec<LanguageScore>,
    /// The pooled utterance embedding, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

/// What a diarization answers with.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, inference_json::FromJson, Serialize, ToSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum DiarizationResponseFormat {
    /// The segments (and, when asked, the probabilities) as JSON.
    #[default]
    Json,
    /// NIST RTTM, one `SPEAKER` line per segment, as scoring tools read.
    Rttm,
}

impl DiarizationResponseFormat {
    pub fn content_type(self) -> &'static str {
        match self {
            Self::Json => "application/json",
            Self::Rttm => "text/plain; charset=utf-8",
        }
    }
}

/// Speaker diarization request; the audio travels beside it (a multipart `file` over HTTP).
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct DiarizationRequest {
    /// The diarization model to use.
    #[serde(default = "default_model")]
    #[schema(example = "default")]
    pub model: String,
    /// Probability at which a speaker counts as speaking, from 0 to 1 (0.5).
    #[serde(default)]
    pub threshold: Option<f32>,
    #[serde(default)]
    pub response_format: DiarizationResponseFormat,
    /// Also return every speaker's probability for every frame (JSON only).
    #[serde(default)]
    pub return_probabilities: bool,
}

impl DiarizationRequest {
    /// A request for the default model's segments as JSON.
    pub fn new() -> Self {
        Self {
            model: default_model(),
            threshold: None,
            response_format: DiarizationResponseFormat::Json,
            return_probabilities: false,
        }
    }
}

impl Default for DiarizationRequest {
    fn default() -> Self {
        Self::new()
    }
}

/// One speaker's turn, in seconds from the start of the audio; speakers are the model's output slots.
#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct DiarizationSegment {
    pub speaker: usize,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, PartialEq, inference_json::FromJson, Serialize, ToSchema)]
pub struct DiarizationResponse {
    /// Seconds of audio.
    pub duration: f64,
    /// The speakers the model tracks; segments name them by index.
    pub num_speakers: usize,
    /// Ordered by start, then speaker.
    pub segments: Vec<DiarizationSegment>,
    /// Seconds each row of probabilities covers.
    pub frame_seconds: f64,
    /// Per frame, every speaker's speech probability, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<Vec<Vec<f32>>>,
}

/// A diarization rendered in its requested format.
#[derive(Debug, Clone, PartialEq)]
pub struct DiarizationOutput {
    pub body: String,
    pub content_type: &'static str,
}

const RTTM_FILE_ID: &str = "audio";

/// Segments as NIST RTTM `SPEAKER` lines, the file named `audio` and speakers `speaker_<n>`.
pub fn diarization_rttm(segments: &[DiarizationSegment]) -> String {
    segments
        .iter()
        .map(|s| {
            format!(
                "SPEAKER {RTTM_FILE_ID} 1 {:.3} {:.3} <NA> <NA> speaker_{} <NA> <NA>\n",
                s.start,
                s.end - s.start,
                s.speaker
            )
        })
        .collect()
}

/// Helper type for messages field in ResponsesCreateRequest
#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
#[serde(untagged)]
pub enum ResponsesMessages {
    Messages(Vec<Message>),
    String(String),
}

impl ResponsesMessages {
    pub fn into_either(self) -> Either<Vec<Message>, String> {
        match self {
            ResponsesMessages::Messages(msgs) => Either::Left(msgs),
            ResponsesMessages::String(s) => Either::Right(s),
        }
    }
}

impl PartialSchema for ResponsesMessages {
    fn schema() -> RefOr<Schema> {
        RefOr::T(messages_schema())
    }
}

impl ToSchema for ResponsesMessages {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((
            ResponsesMessages::name().into(),
            ResponsesMessages::schema(),
        ));
    }
}

/// Response creation request
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct ResponsesCreateRequest {
    /// Model ID; "default" targets the only loaded model.
    #[schema(example = "mistral")]
    #[serde(default = "default_model")]
    pub model: String,
    /// Adapter alias or exact generation to activate for this request.
    #[schema(example = json!("production"))]
    pub adapter: Option<AdapterSelection>,
    /// Input messages or a single raw prompt string.
    pub input: ResponsesMessages,
    /// System instructions prepended to the conversation.
    #[schema(example = json!(Option::None::<String>))]
    pub instructions: Option<String>,
    /// Requested output modalities.
    #[schema(example = json!(Option::None::<Vec<String>>))]
    pub modalities: Option<Vec<String>>,
    /// Continue the conversation from a stored previous response.
    #[schema(example = json!(Option::None::<String>))]
    pub previous_response_id: Option<String>,
    /// Bias added to the logits of these token IDs before sampling.
    #[schema(example = json!(Option::None::<HashMap<u32, f32>>))]
    pub logit_bias: Option<HashMap<u32, f32>>,
    /// Return log probabilities of the output tokens.
    #[serde(default = "default_false")]
    #[schema(example = false)]
    pub logprobs: bool,
    /// Number of most likely tokens to return per position; requires `logprobs`.
    #[schema(example = json!(Option::None::<usize>))]
    pub top_logprobs: Option<usize>,
    /// Maximum number of tokens to generate.
    #[schema(example = 256)]
    #[serde(alias = "max_completion_tokens", alias = "max_output_tokens")]
    pub max_tokens: Option<usize>,
    /// How many choices to generate.
    #[serde(rename = "n")]
    #[serde(default = "default_1usize")]
    #[schema(example = 1)]
    pub n_choices: usize,
    /// Penalize tokens that have already appeared; positive values push toward new topics.
    #[schema(example = json!(Option::None::<f32>))]
    pub presence_penalty: Option<f32>,
    /// Penalize tokens by how often they have appeared so far; positive values reduce repetition.
    #[schema(example = json!(Option::None::<f32>))]
    pub frequency_penalty: Option<f32>,
    /// Sequences where generation stops.
    #[serde(rename = "stop")]
    #[schema(example = json!(Option::None::<StopTokens>))]
    pub stop_seqs: Option<StopTokens>,
    /// Continue generation past EOS until another stop condition is met.
    #[serde(default = "default_false")]
    #[schema(example = false)]
    pub ignore_eos: bool,
    /// Seed for deterministic request-scoped sampling.
    #[schema(example = json!(Option::None::<u64>))]
    pub seed: Option<u64>,
    /// Sampling temperature; higher values increase randomness.
    #[schema(example = 0.7)]
    pub temperature: Option<f64>,
    /// Nucleus sampling: only tokens within the top cumulative probability mass are considered.
    #[schema(example = json!(Option::None::<f64>))]
    pub top_p: Option<f64>,
    /// Stream the response as server-sent events.
    #[schema(example = false)]
    pub stream: Option<bool>,
    /// Tools the model may call.
    #[schema(example = json!(Option::None::<Vec<OpenAiTool>>))]
    pub tools: Option<Vec<OpenAiTool>>,
    /// Controls which (if any) tool the model must call.
    #[schema(example = json!(Option::None::<ToolChoice>))]
    pub tool_choice: Option<ToolChoice>,
    /// Force plain text or JSON-schema constrained output.
    #[schema(example = json!(Option::None::<ResponseFormat>))]
    pub response_format: Option<ResponseFormat>,
    /// Arbitrary metadata stored with the response.
    #[schema(example = json!(Option::None::<Value>))]
    pub metadata: Option<Value>,
    /// Include a detailed token breakdown in usage.
    #[schema(example = json!(Option::None::<bool>))]
    pub output_token_details: Option<bool>,
    /// Whether tool calls may run in parallel.
    #[schema(example = json!(Option::None::<bool>))]
    pub parallel_tool_calls: Option<bool>,
    /// Persist the response so it can be fetched later by ID.
    #[schema(example = json!(Option::None::<bool>))]
    pub store: Option<bool>,
    /// Maximum number of tool calls the model may make.
    #[schema(example = json!(Option::None::<usize>))]
    pub max_tool_calls: Option<usize>,
    /// Toggle reasoning output for models that support it.
    #[schema(example = json!(Option::None::<bool>))]
    pub reasoning_enabled: Option<bool>,
    /// Token budget for reasoning.
    #[schema(example = json!(Option::None::<usize>))]
    pub reasoning_max_tokens: Option<usize>,
    /// Number of top logprobs to return for reasoning tokens.
    #[schema(example = json!(Option::None::<usize>))]
    pub reasoning_top_logprobs: Option<usize>,
    /// OpenAI-style truncation strategy object.
    #[schema(example = json!(Option::None::<Vec<String>>))]
    pub truncation: Option<HashMap<String, Value>>,

    // inference.rs additional
    /// Sample only from the k most likely tokens.
    #[schema(example = json!(Option::None::<usize>))]
    pub top_k: Option<usize>,
    /// Constrain output with a regex, JSON schema, Lark, or LLGuidance grammar.
    #[schema(example = json!(Option::None::<Grammar>))]
    pub grammar: Option<Grammar>,
    /// Drop tokens below this fraction of the top token's probability.
    #[schema(example = json!(Option::None::<f64>))]
    pub min_p: Option<f64>,
    /// Multiplicative repetition penalty; 1.0 disables it.
    #[schema(example = json!(Option::None::<f32>))]
    pub repetition_penalty: Option<f32>,
    /// DRY repetition penalty multiplier; 0 disables DRY.
    #[schema(example = json!(Option::None::<f32>))]
    pub dry_multiplier: Option<f32>,
    /// Base for DRY's exponential penalty growth.
    #[schema(example = json!(Option::None::<f32>))]
    pub dry_base: Option<f32>,
    /// Longest repeated sequence DRY leaves unpenalized.
    #[schema(example = json!(Option::None::<usize>))]
    pub dry_allowed_length: Option<usize>,
    /// Sequences that reset DRY repetition matching.
    #[schema(example = json!(Option::None::<String>))]
    pub dry_sequence_breakers: Option<Vec<String>>,
    /// Legacy schema field. The active Responses endpoint ignores this top-level control.
    #[schema(example = json!(Option::None::<bool>))]
    pub enable_thinking: Option<bool>,
    /// Truncate inputs that exceed the model's context length instead of erroring.
    #[schema(example = json!(Option::None::<bool>))]
    #[serde(default)]
    pub truncate_sequence: Option<bool>,
    /// Legacy schema field. Use `reasoning.effort` with the active Responses endpoint.
    #[schema(example = json!(Option::None::<String>))]
    pub reasoning_effort: Option<String>,
}

/// Response object
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ResponsesObject {
    pub id: String,
    pub object: &'static str,
    pub created_at: f64,
    pub model: String,
    pub status: String,
    pub output: Vec<ResponsesOutput>,
    pub output_text: Option<String>,
    pub usage: Option<ResponsesUsage>,
    pub error: Option<ResponsesError>,
    pub metadata: Option<Value>,
    pub instructions: Option<String>,
    pub incomplete_details: Option<ResponsesIncompleteDetails>,
}

/// Response usage information
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub total_tokens: usize,
    pub input_tokens_details: Option<ResponsesInputTokensDetails>,
    pub output_tokens_details: Option<ResponsesOutputTokensDetails>,
}

/// Input tokens details
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesInputTokensDetails {
    pub audio_tokens: Option<usize>,
    pub cached_tokens: Option<usize>,
    pub image_tokens: Option<usize>,
    pub text_tokens: Option<usize>,
}

/// Output tokens details
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesOutputTokensDetails {
    pub audio_tokens: Option<usize>,
    pub text_tokens: Option<usize>,
    pub reasoning_tokens: Option<usize>,
}

/// Response error
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesError {
    #[serde(rename = "type")]
    pub error_type: String,
    pub message: String,
}

/// Incomplete details for incomplete responses
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesIncompleteDetails {
    pub reason: String,
}

/// Response output item
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesOutput {
    pub id: String,
    #[serde(rename = "type")]
    pub output_type: String,
    pub role: String,
    pub status: Option<String>,
    pub content: Vec<ResponsesContent>,
}

/// Response content item
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesContent {
    #[serde(rename = "type")]
    pub content_type: String,
    pub text: Option<String>,
    pub annotations: Option<Vec<ResponsesAnnotation>>,
}

/// Response annotation
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesAnnotation {
    #[serde(rename = "type")]
    pub annotation_type: String,
    pub text: String,
    pub start_index: usize,
    pub end_index: usize,
}

/// Response streaming chunk
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ResponsesChunk {
    pub id: String,
    pub object: &'static str,
    pub created_at: f64,
    pub model: String,
    pub chunk_type: String,
    pub delta: Option<ResponsesDelta>,
    pub usage: Option<ResponsesUsage>,
    pub metadata: Option<Value>,
}

/// Response delta for streaming
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesDelta {
    pub output: Option<Vec<ResponsesDeltaOutput>>,
    pub status: Option<String>,
}

/// Response delta output item
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesDeltaOutput {
    pub id: String,
    #[serde(rename = "type")]
    pub output_type: String,
    pub content: Option<Vec<ResponsesDeltaContent>>,
}

/// Response delta content item
#[derive(Debug, Clone, Serialize, inference_json::FromJson, ToSchema)]
pub struct ResponsesDeltaContent {
    #[serde(rename = "type")]
    pub content_type: String,
    pub text: Option<String>,
}

#[cfg(test)]
mod tests {
    // OpenAI's speech request needs only model, input and voice
    #[test]
    fn a_speech_request_without_a_format_answers_in_wav() {
        let request: super::SpeechGenerationRequest = serde_json::from_value(
            serde_json::json!({"model": "default", "input": "Hello world.", "voice": "af_heart"}),
        )
        .unwrap();
        assert_eq!(request.response_format, super::AudioResponseFormat::Wav);
    }

    #[test]
    fn a_completion_prompt_is_text_or_token_ids() {
        let parse =
            |prompt: serde_json::Value| serde_json::from_value::<super::CompletionPrompt>(prompt);
        assert_eq!(
            parse(serde_json::json!("hi")).unwrap(),
            super::CompletionPrompt::Text("hi".to_string())
        );
        assert_eq!(
            parse(serde_json::json!([1, 2])).unwrap(),
            super::CompletionPrompt::Tokens(vec![1, 2])
        );
        for unsupported in [
            serde_json::json!(["a", "b"]),
            serde_json::json!([[1]]),
            serde_json::json!([-1]),
        ] {
            let error = parse(unsupported).unwrap_err().to_string();
            assert!(
                error.contains("a string or an array of token ids"),
                "{error}"
            );
        }
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn ignore_eos_defaults_false_and_accepts_true() {
        let chat: ChatCompletionRequest =
            serde_json::from_value(json!({"messages": "hello"})).unwrap();
        let completion: CompletionRequest =
            serde_json::from_value(json!({"prompt": "hello"})).unwrap();
        let responses: ResponsesCreateRequest =
            serde_json::from_value(json!({"input": "hello"})).unwrap();
        assert!(!chat.ignore_eos);
        assert!(!completion.ignore_eos);
        assert!(!responses.ignore_eos);

        let chat: ChatCompletionRequest =
            serde_json::from_value(json!({"messages": "hello", "ignore_eos": true})).unwrap();
        let completion: CompletionRequest =
            serde_json::from_value(json!({"prompt": "hello", "ignore_eos": true})).unwrap();
        let responses: ResponsesCreateRequest =
            serde_json::from_value(json!({"input": "hello", "ignore_eos": true})).unwrap();
        assert!(chat.ignore_eos);
        assert!(completion.ignore_eos);
        assert!(responses.ignore_eos);
    }

    #[test]
    fn generation_requests_accept_sampling_seed() {
        let chat: ChatCompletionRequest =
            serde_json::from_value(json!({"messages": "hello", "seed": 42})).unwrap();
        let completion: CompletionRequest =
            serde_json::from_value(json!({"prompt": "hello", "seed": 43})).unwrap();
        let responses: ResponsesCreateRequest =
            serde_json::from_value(json!({"input": "hello", "seed": 44})).unwrap();

        assert_eq!(chat.seed, Some(42));
        assert_eq!(completion.seed, Some(43));
        assert_eq!(responses.seed, Some(44));
    }

    fn assert_tool_roundtrips(value: serde_json::Value) -> OpenAiTool {
        let tool: OpenAiTool = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&tool).unwrap(), value);
        tool
    }

    #[test]
    fn chat_response_format_accepts_json_object() {
        let format: ResponseFormat = serde_json::from_value(json!({
            "type": "json_object"
        }))
        .unwrap();

        assert!(matches!(format, ResponseFormat::JsonObject));
    }

    #[test]
    fn openai_tool_deserializes_chat_function_tool() {
        let tool = assert_tool_roundtrips(json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" }
                    }
                },
                "strict": true
            }
        }));

        let OpenAiTool::Function(tool) = tool else {
            panic!("expected nested chat function tool");
        };
        assert_eq!(tool.function.name, "get_weather");
        assert_eq!(tool.function.strict, Some(true));
    }

    #[test]
    fn openai_tool_deserializes_minimal_chat_function_tool() {
        let tool = assert_tool_roundtrips(json!({
            "type": "function",
            "function": {
                "name": "get_weather"
            }
        }));

        let OpenAiTool::Function(tool) = tool else {
            panic!("expected nested chat function tool");
        };
        assert_eq!(tool.function.name, "get_weather");
    }

    #[test]
    fn openai_tool_deserializes_responses_function_tool() {
        let tool = assert_tool_roundtrips(json!({
            "type": "function",
            "name": "get_customer",
            "description": "Look up a customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": { "type": "string" }
                },
                "required": ["customer_id"]
            },
            "strict": true
        }));

        let OpenAiTool::ResponsesFunction(tool) = tool else {
            panic!("expected flat responses function tool");
        };
        assert_eq!(tool.name, "get_customer");
        assert_eq!(tool.strict, Some(true));
    }

    #[test]
    fn openai_tool_deserializes_web_search_tool() {
        let tool = assert_tool_roundtrips(json!({
            "type": "web_search",
            "search_context_size": "low",
            "filters": {
                "allowed_domains": ["openai.com"]
            },
            "return_token_budget": "default",
            "search_content_types": ["text"]
        }));

        let OpenAiTool::WebSearch(tool) = tool else {
            panic!("expected web search tool");
        };
        assert_eq!(tool.tp, OpenAiWebSearchToolType::WebSearch);
        assert_eq!(
            tool.return_token_budget,
            Some(WebSearchReturnTokenBudget::Default)
        );
    }

    #[test]
    fn openai_tool_deserializes_code_interpreter_tool() {
        let tool = assert_tool_roundtrips(json!({
            "type": "code_interpreter",
            "container": { "type": "auto" }
        }));

        let OpenAiTool::CodeInterpreter(tool) = tool else {
            panic!("expected code interpreter tool");
        };
        assert_eq!(tool.tp, OpenAiCodeInterpreterToolType::CodeInterpreter);
    }

    #[test]
    fn openai_tool_deserializes_shell_tool() {
        let tool = assert_tool_roundtrips(json!({
            "type": "shell",
            "environment": {
                "type": "container_auto",
                "skills": [{
                    "type": "skill_reference",
                    "skill_id": "skill_abc",
                    "version": "latest"
                }]
            }
        }));

        let OpenAiTool::Shell(tool) = tool else {
            panic!("expected shell tool");
        };
        assert_eq!(tool.tp, OpenAiShellToolType::Shell);
    }

    #[test]
    fn normalizes_responses_function_tool() {
        let tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "function",
            "name": "get_customer",
            "description": "Look up a customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": { "type": "string" }
                },
                "required": ["customer_id"]
            },
            "strict": true
        }]))
        .unwrap();

        let normalized = normalize_responses_tools(Some(tools)).unwrap();
        let tools = normalized.tools.unwrap();
        assert_eq!(tools[0].function.name, "get_customer");
        assert_eq!(tools[0].function.strict, Some(true));
        assert!(!normalized.enable_code_execution);
    }

    #[test]
    fn flattens_namespace_tools() {
        let tools: Vec<OpenAiTool> = serde_json::from_value(json!([
            { "type": "function", "name": "exec_command" },
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "description": "Tools for spawning and managing sub-agents.",
                "tools": [
                    { "type": "function", "name": "spawn_agent", "parameters": { "type": "object" } },
                    { "type": "custom", "name": "grammar_tool", "format": { "type": "grammar", "syntax": "lark", "definition": "start: x" } }
                ]
            }
        ]))
        .unwrap();

        let normalized = normalize_responses_tools(Some(tools)).unwrap();
        let tools = normalized.tools.unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].function.name, "exec_command");
        assert_eq!(tools[1].function.name, "multi_agent_v1.spawn_agent");

        let chat_tools: Vec<OpenAiTool> = serde_json::from_value(json!([
            { "type": "namespace", "name": "ns", "tools": [] }
        ]))
        .unwrap();
        assert!(normalize_chat_completion_tools(Some(chat_tools), None).is_err());
    }

    #[test]
    fn normalizes_code_interpreter_tool() {
        let tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "code_interpreter",
            "container": { "type": "auto" }
        }]))
        .unwrap();

        let normalized = normalize_chat_completion_tools(Some(tools), None).unwrap();
        assert!(normalized.enable_code_execution);
        assert!(normalized.tools.is_none());
    }

    #[test]
    fn validates_required_tool_choice_has_tools() {
        let normalized = normalize_responses_tools(None).unwrap();
        assert!(validate_openai_tool_choice(Some(&ToolChoice::Required), &normalized).is_err());

        let function_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "function",
            "name": "get_customer"
        }]))
        .unwrap();
        let normalized = normalize_responses_tools(Some(function_tools)).unwrap();
        assert!(validate_openai_tool_choice(Some(&ToolChoice::Required), &normalized).is_ok());

        let normalized =
            normalize_chat_completion_tools(None, Some(WebSearchOptions::default())).unwrap();
        assert!(validate_openai_tool_choice(Some(&ToolChoice::Required), &normalized).is_ok());

        let code_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "code_interpreter",
            "container": { "type": "auto" }
        }]))
        .unwrap();
        let normalized = normalize_responses_tools(Some(code_tools)).unwrap();
        assert!(validate_openai_tool_choice(Some(&ToolChoice::Required), &normalized).is_ok());

        let shell_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "shell",
            "environment": { "type": "container_auto" }
        }]))
        .unwrap();
        let normalized = normalize_responses_tools(Some(shell_tools)).unwrap();
        assert!(validate_openai_tool_choice(Some(&ToolChoice::Required), &normalized).is_ok());
    }

    #[test]
    fn validates_specific_function_tool_choice_references_declared_tool() {
        let tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "function",
            "name": "get_customer"
        }]))
        .unwrap();
        let normalized = normalize_responses_tools(Some(tools)).unwrap();

        let valid_choice: ToolChoice =
            serde_json::from_value(json!({ "type": "function", "name": "get_customer" })).unwrap();
        assert!(validate_openai_tool_choice(Some(&valid_choice), &normalized).is_ok());

        let invalid_choice: ToolChoice =
            serde_json::from_value(json!({ "type": "function", "name": "missing" })).unwrap();
        assert!(validate_openai_tool_choice(Some(&invalid_choice), &normalized).is_err());

        let chat_choice: ToolChoice = serde_json::from_value(json!({
            "type": "function",
            "function": { "name": "get_customer" }
        }))
        .unwrap();
        assert!(validate_openai_tool_choice(Some(&chat_choice), &normalized).is_ok());
    }

    #[test]
    fn validates_allowed_tools_function_subset() {
        let tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "function",
            "name": "get_customer"
        }]))
        .unwrap();
        let normalized = normalize_responses_tools(Some(tools)).unwrap();

        let valid_choice: ToolChoice = serde_json::from_value(json!({
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{ "type": "function", "name": "get_customer" }]
        }))
        .unwrap();
        assert!(validate_openai_tool_choice(Some(&valid_choice), &normalized).is_ok());

        let invalid_choice: ToolChoice = serde_json::from_value(json!({
            "type": "allowed_tools",
            "mode": "auto",
            "tools": [{ "type": "function", "name": "missing" }]
        }))
        .unwrap();
        assert!(validate_openai_tool_choice(Some(&invalid_choice), &normalized).is_err());
    }

    #[test]
    fn rejects_forced_hosted_tool_choice() {
        let code_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "code_interpreter",
            "container": { "type": "auto" }
        }]))
        .unwrap();
        let normalized = normalize_responses_tools(Some(code_tools)).unwrap();

        let forced_code: ToolChoice =
            serde_json::from_value(json!({ "type": "code_interpreter" })).unwrap();
        assert!(validate_openai_tool_choice(Some(&forced_code), &normalized).is_err());

        let allowed_shell: ToolChoice = serde_json::from_value(json!({
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{ "type": "shell" }]
        }))
        .unwrap();
        assert!(validate_openai_tool_choice(Some(&allowed_shell), &normalized).is_err());
    }

    #[test]
    fn rejects_unsupported_code_interpreter_options() {
        let file_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "code_interpreter",
            "container": {
                "type": "auto",
                "file_ids": ["file-abc"]
            }
        }]))
        .unwrap();
        assert!(normalize_chat_completion_tools(Some(file_tools), None).is_err());

        let memory_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "code_interpreter",
            "container": {
                "type": "auto",
                "memory_limit": "4g"
            }
        }]))
        .unwrap();
        assert!(normalize_chat_completion_tools(Some(memory_tools), None).is_err());

        let id_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "code_interpreter",
            "container": "cntr_123"
        }]))
        .unwrap();
        assert!(normalize_chat_completion_tools(Some(id_tools), None).is_err());
    }

    #[test]
    fn normalizes_responses_shell_tool() {
        let tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "shell",
            "environment": {
                "type": "container_auto",
                "skills": [{
                    "type": "skill_reference",
                    "skill_id": "skill_abc",
                    "version": 2
                }]
            }
        }]))
        .unwrap();

        let normalized = normalize_responses_tools(Some(tools)).unwrap();
        assert!(normalized.enable_shell);
        assert_eq!(normalized.shell_skill_references.len(), 1);
        assert_eq!(normalized.shell_skill_references[0].skill_id, "skill_abc");
        assert_eq!(normalized.shell_skill_references[0].version, Some(json!(2)));
    }

    #[test]
    fn rejects_unsupported_shell_tool_forms() {
        let local_env_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "shell",
            "environment": { "type": "local", "path": "./skill" }
        }]))
        .unwrap();
        assert!(normalize_responses_tools(Some(local_env_tools)).is_err());

        let container_ref_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "shell",
            "environment": { "type": "container_reference", "container_id": "cntr_123" }
        }]))
        .unwrap();
        assert!(normalize_responses_tools(Some(container_ref_tools)).is_err());

        let local_skill_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "shell",
            "environment": {
                "type": "container_auto",
                "skills": [{ "type": "local", "path": "./skill" }]
            }
        }]))
        .unwrap();
        assert!(normalize_responses_tools(Some(local_skill_tools)).is_err());

        let chat_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "shell",
            "environment": { "type": "container_auto" }
        }]))
        .unwrap();
        assert!(normalize_chat_completion_tools(Some(chat_tools), None).is_err());
    }

    #[test]
    fn normalizes_responses_web_search_tool() {
        let tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "web_search",
            "search_context_size": "low",
            "user_location": {
                "type": "approximate",
                "country": "GB",
                "city": "London",
                "region": "London"
            },
            "filters": {
                "allowed_domains": ["openai.com"],
                "blocked_domains": ["example.com"]
            },
            "return_token_budget": "unlimited",
            "search_content_types": ["text"]
        }]))
        .unwrap();

        let normalized = normalize_responses_tools(Some(tools)).unwrap();
        assert_eq!(
            normalized
                .web_search_options
                .as_ref()
                .and_then(|opts| opts.search_context_size),
            Some(SearchContextSize::Low)
        );

        let opts = normalized.web_search_options.unwrap();
        assert_eq!(
            opts.return_token_budget,
            Some(WebSearchReturnTokenBudget::Unlimited)
        );
        assert_eq!(opts.external_web_access, None);
        assert_eq!(
            opts.filters
                .as_ref()
                .and_then(|filters| filters.allowed_domains.as_deref()),
            Some(&["openai.com".to_string()][..])
        );
        assert_eq!(
            opts.search_content_types.as_deref(),
            Some(&[WebSearchContentType::Text][..])
        );

        let approximate = match opts.user_location.unwrap() {
            WebSearchUserLocation::Approximate { approximate } => approximate,
        };
        assert_eq!(approximate.country.as_deref(), Some("GB"));
        assert_eq!(approximate.timezone, None);

        let preview_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "web_search_preview",
            "external_web_access": false
        }]))
        .unwrap();
        let preview_opts = normalize_responses_tools(Some(preview_tools))
            .unwrap()
            .web_search_options
            .unwrap();
        assert_eq!(preview_opts.external_web_access, None);
    }

    #[test]
    fn rejects_unsupported_responses_web_search_options() {
        let image_tools: Vec<OpenAiTool> = serde_json::from_value(
            json!([{ "type": "web_search", "search_content_types": ["image"] }]),
        )
        .unwrap();
        assert!(normalize_responses_tools(Some(image_tools)).is_err());

        let external_access_tools: Vec<OpenAiTool> =
            serde_json::from_value(json!([{ "type": "web_search", "external_web_access": false }]))
                .unwrap();
        let normalized = normalize_responses_tools(Some(external_access_tools)).unwrap();
        assert!(normalized.web_search_options.is_none());

        let preview_filters_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "web_search_preview",
            "filters": { "allowed_domains": ["openai.com"] }
        }]))
        .unwrap();
        assert!(normalize_responses_tools(Some(preview_filters_tools)).is_err());

        let preview_budget_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "web_search_preview",
            "return_token_budget": "default"
        }]))
        .unwrap();
        assert!(normalize_responses_tools(Some(preview_budget_tools)).is_err());

        let too_many_domains = (0..=MAX_WEB_SEARCH_FILTER_DOMAINS)
            .map(|idx| format!("example{idx}.com"))
            .collect::<Vec<_>>();
        let domain_filter_tools: Vec<OpenAiTool> = serde_json::from_value(json!([{
            "type": "web_search",
            "filters": { "allowed_domains": too_many_domains }
        }]))
        .unwrap();
        assert!(normalize_responses_tools(Some(domain_filter_tools)).is_err());
    }

    #[test]
    fn rejects_web_search_tool_for_chat_completions() {
        let tools: Vec<OpenAiTool> =
            serde_json::from_value(json!([{ "type": "web_search" }])).unwrap();

        assert!(normalize_chat_completion_tools(Some(tools), None).is_err());
    }

    #[test]
    fn subtitles_time_their_segments_in_each_format() {
        let segments = [
            super::TranscriptionSegment {
                id: 0,
                start: 0.32,
                end: 3_725.5,
                text: "Well, I don't.".into(),
                speaker: None,
            },
            super::TranscriptionSegment {
                id: 1,
                start: 3_726.0,
                end: 3_727.04,
                text: "It is.".into(),
                speaker: None,
            },
        ];
        assert_eq!(
            super::transcript_srt(&segments),
            "1\n00:00:00,320 --> 01:02:05,500\nWell, I don't.\n\n2\n01:02:06,000 --> 01:02:07,040\nIt is.\n"
        );
        assert_eq!(
            super::transcript_vtt(&segments),
            "WEBVTT\n\n00:00:00.320 --> 01:02:05.500\nWell, I don't.\n\n01:02:06.000 --> 01:02:07.040\nIt is.\n"
        );
    }

    #[test]
    fn decision_answers_read_back_as_written() {
        for answer in [
            json!({"type": "choice", "choices": [], "probabilities": {"a": 0.25}}),
            json!({"type": "choice", "choice": "a", "probabilities": {"a": 1.0}, "confidence": 1.0}),
            json!({"type": "noul", "noul": 0.5}),
            json!({"type": "number", "number": 2.0, "interval": [1.0, 4.5], "unit": null}),
            json!({"type": "box", "box": null, "found": 0.25, "confidence": 0.0}),
            json!({"type": "boxes", "count": 1, "at_least": false, "presence": [0.75, 0.25], "boxes": [
                {"box": {"top": 0.0, "bottom": 0.5, "left": 0.25, "right": 1.0}, "found": 0.75, "confidence": 0.5},
            ]}),
        ] {
            let read: DecisionAnswer = serde_json::from_value(answer.clone()).unwrap();
            assert_eq!(serde_json::to_value(read).unwrap(), answer);
        }
        let bare: DecisionRequestQuestion = serde_json::from_value(
            json!({"type": "choice", "instructions": "", "criteria": ["a"]}),
        )
        .unwrap();
        assert!(!bare.multiple && bare.range.is_none());
    }
}
