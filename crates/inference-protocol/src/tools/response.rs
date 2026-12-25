/// The type of a tool call (currently only function calls).
#[derive(Clone, Debug, serde::Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallType {
    Function,
}

impl std::fmt::Display for ToolCallType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolCallType::Function => write!(f, "function"),
        }
    }
}

use inference_mcp::CalledFunction;

#[derive(Clone, Debug, serde::Serialize)]
pub struct ToolCallResponse {
    pub index: usize,
    pub id: String,
    #[serde(rename = "type")]
    pub tp: ToolCallType,
    pub function: CalledFunction,
    /// The `namespace` of the tool's definition, where the model called the tool by it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_index_field() {
        let resp = ToolCallResponse {
            index: 0,
            id: "call-1".to_string(),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: "foo".to_string(),
                arguments: "{}".to_string(),
            },
            namespace: None,
        };

        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json.get("index").and_then(|v| v.as_u64()), Some(0));
    }
}
