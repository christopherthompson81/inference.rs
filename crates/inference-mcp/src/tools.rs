use image::DynamicImage;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

const SANDBOX_KEY_BYTES: usize = 16;

#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum AgentToolSource {
    BuiltIn,
    User,
    Mcp,
    External,
}

#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum AgentToolKind {
    CodeExecution,
    WebSearch,
    Shell,
    File,
    Custom,
    External,
}

#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
pub struct AgentToolMetadata {
    pub source: AgentToolSource,
    pub kind: AgentToolKind,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct AgentToolApprovalRequest {
    pub approval_id: String,
    pub session_id: String,
    pub round: usize,
    pub tool: AgentToolMetadata,
    pub arguments: Value,
}

pub type AgentToolApprovalNotifier = dyn Fn(AgentToolApprovalRequest) + Send + Sync + 'static;

#[derive(Clone, Debug)]
pub struct CodeExecutionApprovalRequest {
    pub approval_id: String,
    pub session_id: String,
    pub round: usize,
    pub tool_name: String,
    pub code: String,
    pub outputs: Vec<String>,
    pub working_directory: Option<PathBuf>,
}

pub type CodeExecutionApprovalNotifier =
    dyn Fn(CodeExecutionApprovalRequest) + Send + Sync + 'static;

#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "kebab-case")]
pub enum AgentPermission {
    #[default]
    Auto,
    Ask,
    Deny,
}

impl AgentPermission {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ask => "ask",
            Self::Deny => "deny",
        }
    }

    pub fn strictest(self, other: Self) -> Self {
        match (self, other) {
            (Self::Deny, _) | (_, Self::Deny) => Self::Deny,
            (Self::Ask, _) | (_, Self::Ask) => Self::Ask,
            (Self::Auto, Self::Auto) => Self::Auto,
        }
    }
}

#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "kebab-case")]
pub enum CodeExecutionPermission {
    #[default]
    Auto,
    Ask,
    Deny,
}

impl CodeExecutionPermission {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ask => "ask",
            Self::Deny => "deny",
        }
    }

    pub fn strictest(self, other: Self) -> Self {
        match (self, other) {
            (Self::Deny, _) | (_, Self::Deny) => Self::Deny,
            (Self::Ask, _) | (_, Self::Ask) => Self::Ask,
            (Self::Auto, Self::Auto) => Self::Auto,
        }
    }
}

impl From<CodeExecutionPermission> for AgentPermission {
    fn from(value: CodeExecutionPermission) -> Self {
        match value {
            CodeExecutionPermission::Auto => Self::Auto,
            CodeExecutionPermission::Ask => Self::Ask,
            CodeExecutionPermission::Deny => Self::Deny,
        }
    }
}

impl From<AgentPermission> for CodeExecutionPermission {
    fn from(value: AgentPermission) -> Self {
        match value {
            AgentPermission::Auto => Self::Auto,
            AgentPermission::Ask => Self::Ask,
            AgentPermission::Deny => Self::Deny,
        }
    }
}

/// Context provided to tool callbacks by the agentic loop.
#[derive(Clone, Default)]
pub struct ToolCallContext {
    /// Use to key per-session state across invocations; see [`ToolCallContext::sandbox_key`].
    pub session_id: Option<String>,
    /// Who the request acts for; two owners' sessions of the same id must not share state.
    pub owner: Option<String>,
    pub round: Option<usize>,
    pub tool_name: Option<String>,
    pub agent_permission: Option<AgentPermission>,
    pub agent_approval_notifier: Option<Arc<AgentToolApprovalNotifier>>,
    pub code_execution_permission: Option<CodeExecutionPermission>,
    pub code_execution_approval_notifier: Option<Arc<CodeExecutionApprovalNotifier>>,
    pub shell_options: Option<ShellOptions>,
    pub input_files: Vec<ToolInputFile>,
}

impl ToolCallContext {
    /// See [`sandbox_key`].
    pub fn sandbox_key(&self, session_id: &str) -> String {
        sandbox_key(self.owner.as_deref(), session_id)
    }
}

/// A file-name-safe key for state an owner's session keeps (an interpreter, a work dir, approvals), distinct per owner.
pub fn sandbox_key(owner: Option<&str>, session_id: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    if let Some(owner) = owner {
        hasher.update((owner.len() as u64).to_le_bytes());
        hasher.update(owner.as_bytes());
    }
    hasher.update(session_id.as_bytes());
    let digest = hasher.finalize();
    digest[..SANDBOX_KEY_BYTES]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

impl fmt::Debug for ToolCallContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolCallContext")
            .field("session_id", &self.session_id)
            .field("owner", &self.owner)
            .field("round", &self.round)
            .field("tool_name", &self.tool_name)
            .field("agent_permission", &self.agent_permission)
            .field(
                "agent_approval_notifier",
                &self.agent_approval_notifier.is_some(),
            )
            .field("code_execution_permission", &self.code_execution_permission)
            .field(
                "code_execution_approval_notifier",
                &self.code_execution_approval_notifier.is_some(),
            )
            .field("shell_options", &self.shell_options)
            .field("input_files", &self.input_files.len())
            .finish()
    }
}

#[derive(Clone, Debug, Default, Serialize, inference_json::FromJson)]
pub struct ShellOptions {
    #[serde(default)]
    pub skills: Vec<ShellSkillMount>,
}

#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
pub struct ShellSkillMount {
    pub name: String,
    pub description: String,
    pub source_path: PathBuf,
}

#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
pub struct ToolInputFile {
    pub id: String,
    pub name: String,
    pub mime_type: Option<String>,
    pub text: Option<String>,
    pub data_base64: Option<String>,
    pub size_bytes: u64,
}

/// Custom tool callback. Receives the called function and returns the tool output as a string.
pub type ToolCallback =
    dyn Fn(&CalledFunction, &ToolCallContext) -> anyhow::Result<String> + Send + Sync;

/// Callback that can return multimodal output (text + images).
pub type MultimodalToolCallback =
    dyn Fn(&CalledFunction, &ToolCallContext) -> anyhow::Result<ToolOutput> + Send + Sync;

/// A file produced by a tool, carried out of band from the text response. The engine converts it to a typed `File`.
#[derive(Debug, Clone)]
pub struct ToolFile {
    pub name: String,
    pub format: String,
    pub mime_type: Option<String>,
    /// Set for utf-8 readable files.
    pub text: Option<String>,
    /// Set for binary files.
    pub data_base64: Option<String>,
    pub size_bytes: u64,
    /// Set when the file was requested but not produced or failed to read.
    pub error: Option<String>,
}

impl ToolFile {
    pub fn is_text(&self) -> bool {
        self.text.is_some()
    }
    pub fn is_error(&self) -> bool {
        self.error.is_some()
    }
}

/// Tool output: text-only or multimodal.
pub enum ToolOutput {
    Text(String),
    Multimodal {
        text: String,
        images: Vec<DynamicImage>,
        /// Ordered. The caller assembles these (e.g. into a `VideoInput`).
        video_frames: Vec<DynamicImage>,
        /// Surfaced as typed `File`s in the chat response.
        files: Vec<ToolFile>,
    },
}

impl From<String> for ToolOutput {
    fn from(s: String) -> Self {
        ToolOutput::Text(s)
    }
}

impl ToolOutput {
    pub fn text(&self) -> &str {
        match self {
            ToolOutput::Text(s) => s,
            ToolOutput::Multimodal { text, .. } => text,
        }
    }

    pub fn images(&self) -> &[DynamicImage] {
        match self {
            ToolOutput::Text(_) => &[],
            ToolOutput::Multimodal { images, .. } => images,
        }
    }

    pub fn video_frames(&self) -> &[DynamicImage] {
        match self {
            ToolOutput::Text(_) => &[],
            ToolOutput::Multimodal { video_frames, .. } => video_frames,
        }
    }

    pub fn files(&self) -> &[ToolFile] {
        match self {
            ToolOutput::Text(_) => &[],
            ToolOutput::Multimodal { files, .. } => files,
        }
    }

    pub fn has_multimodal(&self) -> bool {
        match self {
            ToolOutput::Text(_) => false,
            ToolOutput::Multimodal {
                images,
                video_frames,
                ..
            } => !images.is_empty() || !video_frames.is_empty(),
        }
    }
}

/// Wraps either a text-only or multimodal tool callback.
pub enum ToolCallbackKind {
    /// Legacy text-only callback returning a String.
    Text(Arc<ToolCallback>),
    /// Multimodal callback that may return images alongside text.
    Multimodal(Arc<MultimodalToolCallback>),
}

impl Clone for ToolCallbackKind {
    fn clone(&self) -> Self {
        match self {
            ToolCallbackKind::Text(cb) => ToolCallbackKind::Text(Arc::clone(cb)),
            ToolCallbackKind::Multimodal(cb) => ToolCallbackKind::Multimodal(Arc::clone(cb)),
        }
    }
}

/// A tool callback with its associated Tool definition.
#[derive(Clone)]
pub struct ToolCallbackWithTool {
    pub callback: ToolCallbackKind,
    pub tool: Tool,
}

/// Collection of callbacks keyed by tool name.
pub type ToolCallbacks = HashMap<String, Arc<ToolCallback>>;

/// Collection of callbacks with their tool definitions keyed by tool name.
pub type ToolCallbacksWithTools = HashMap<String, ToolCallbackWithTool>;

/// Type of tool
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Debug, Default, inference_json::FromJson, Serialize)]
pub enum ToolType {
    #[default]
    #[serde(rename = "function")]
    Function,
}

/// Function definition for a tool. The model's chat template gets every field as the client wrote it.
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Debug, Default, inference_json::FromJson)]
pub struct Function {
    pub name: String,
    pub description: Option<String>,
    #[serde(alias = "arguments")]
    #[cfg_attr(feature = "utoipa", schema(value_type = Option<HashMap<String, Value>>))]
    pub parameters: Option<Map<String, Value>>,
    /// When `true`, the tool's `parameters` JSON schema is enforced on the
    /// generated arguments via constrained decoding (llguidance).
    pub strict: Option<bool>,
    /// Enforces `parameters` as `strict` does, for tools whose author did not ask for it: the prompt does not show it.
    #[serde(skip)]
    #[cfg_attr(feature = "utoipa", schema(ignore))]
    pub enforce_parameters: bool,
    /// Fields besides `name`, `description`, `parameters` and `strict`, such as `returns`. In a definition read from
    /// JSON those four are here too, without their value, to keep the order of all.
    #[json(layout)]
    #[cfg_attr(feature = "utoipa", schema(ignore))]
    pub extra: Map<String, Value>,
}

impl Serialize for Function {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        inference_json::in_layout(
            &self.extra,
            vec![
                ("name", Some(self.name.as_str().into())),
                ("description", self.description.as_deref().map(Value::from)),
                ("parameters", self.parameters.clone().map(Value::from)),
                ("strict", self.strict.map(Value::from)),
            ],
        )
        .serialize(serializer)
    }
}

impl Function {
    /// Whether generated arguments have to follow `parameters`.
    pub fn is_strict(&self) -> bool {
        self.enforce_parameters || self.strict == Some(true)
    }

    /// Returns the parameters as a JSON Schema [`Value`] when they are enforced.
    pub fn strict_parameters_schema(&self) -> Option<Value> {
        if !self.is_strict() {
            return None;
        }
        match &self.parameters {
            Some(parameters) => Some(Value::Object(parameters.clone())),
            None => {
                tracing::warn!(
                    "Tool `{}` has strict: true but no parameters schema defined. \
                     Cannot enforce strict mode; falling back to generic object schema.",
                    self.name,
                );
                Some(json!({"type": "object"}))
            }
        }
    }
}

/// Tool definition
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Debug, Default, inference_json::FromJson)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tp: ToolType,
    pub function: Function,
    /// Fields beside `type` and `function`, which have their place here as in [`Function::extra`].
    #[json(layout)]
    #[cfg_attr(feature = "utoipa", schema(ignore))]
    pub extra: Map<String, Value>,
}

impl From<Function> for Tool {
    fn from(function: Function) -> Self {
        Self {
            function,
            ..Default::default()
        }
    }
}

impl Serialize for Tool {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let to_json = |value: serde_json::Result<Value>| value.map_err(serde::ser::Error::custom);
        inference_json::in_layout(
            &self.extra,
            vec![
                ("type", Some(to_json(serde_json::to_value(&self.tp))?)),
                (
                    "function",
                    Some(to_json(serde_json::to_value(&self.function))?),
                ),
            ],
        )
        .serialize(serializer)
    }
}

/// Called function with name and arguments
#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
pub struct CalledFunction {
    pub name: String,
    pub arguments: String,
}

#[cfg(test)]
mod tests {
    use super::{Function, Tool, sandbox_key};

    const DEFINITION: &str = concat!(
        r#"{"cache_control":{"type":"ephemeral"},"function":{"strict":false,"parameters":{"required":["zone"],"#,
        r#""properties":{"zone":{"type":"string"},"area":{"examples":[1.0,31.245270191439438],"type":"number"}},"type":"object"},"#,
        r#""returns":{"type":"string"},"name":"find_place","description":null},"type":"function"}"#
    );

    #[test]
    fn a_definition_is_written_as_the_client_sent_it() {
        let tool: Tool = inference_json::from_str(DEFINITION).unwrap();
        assert_eq!(serde_json::to_string(&tool).unwrap(), DEFINITION);
        assert_eq!(tool.function.name, "find_place");
        assert_eq!(tool.function.strict, Some(false));
        assert!(!tool.function.is_strict());
    }

    #[test]
    fn strict_is_written_only_where_the_client_sent_it() {
        for (strict, enforced) in [
            ("", false),
            (r#""strict":null,"#, false),
            (r#""strict":false,"#, false),
            (r#""strict":true,"#, true),
        ] {
            let text = format!(
                r#"{{"type":"function","function":{{"name":"f",{strict}"parameters":{{"type":"object"}}}}}}"#
            );
            let tool: Tool = inference_json::from_str(&text).unwrap();
            assert_eq!(serde_json::to_string(&tool).unwrap(), text);
            assert_eq!(tool.function.is_strict(), enforced, "{text}");
        }
    }

    #[test]
    fn a_built_definition_is_written_in_the_usual_order_without_what_the_engine_enforces() {
        let tool = Tool::from(Function {
            name: "f".to_string(),
            description: Some("Finds".to_string()),
            parameters: serde_json::json!({"type": "object"}).as_object().cloned(),
            enforce_parameters: true,
            ..Default::default()
        });
        assert!(tool.function.strict_parameters_schema().is_some());
        assert_eq!(
            serde_json::to_string(&tool).unwrap(),
            concat!(
                r#"{"type":"function","function":{"name":"f","description":"Finds","#,
                r#""parameters":{"type":"object"}}}"#
            )
        );
    }

    #[test]
    fn a_sandbox_key_differs_per_owner_and_is_a_safe_file_name() {
        let keys = [
            sandbox_key(None, "chat-1"),
            sandbox_key(Some("team-a"), "chat-1"),
            sandbox_key(Some("team-b"), "chat-1"),
            sandbox_key(Some("team-a"), "chat-2"),
        ];
        for (index, key) in keys.iter().enumerate() {
            assert!(key.bytes().all(|b| b.is_ascii_hexdigit()), "{key}");
            assert!(!keys[index + 1..].contains(key), "{key}");
        }
        assert_eq!(sandbox_key(Some("team-a"), "chat-1"), keys[1]);
        let traversal = sandbox_key(None, "../../outside");
        assert!(
            !traversal.contains('/') && !traversal.contains('.'),
            "{traversal}"
        );
    }
}
