//! Chat templates of the models that ship a Python prompt encoder and no template, written to match those encoders.

pub const KIMI_K3: &str = include_str!("kimi_k3.jinja");
pub const DEEPSEEK_V32: &str = include_str!("deepseek_v32.jinja");

const KIMI_K3_MESSAGE_END: &str = "<|end_of_msg|>";
const DSML: &str = "DSML";
const DEEPSEEK_V32_CALLS: &str = "function_calls>";

/// Kimi K3's template when `source` writes K3's messages, as the published GGUFs' templates do, less exactly.
pub fn kimi_k3_for(source: &str) -> Option<String> {
    source
        .contains(KIMI_K3_MESSAGE_END)
        .then(|| KIMI_K3.to_string())
}

/// DeepSeek-V3.2's template when `source` writes its tool calls; V3.2-Exp has V3.1's format and a template of its own.
pub fn deepseek_v32_for(source: &str) -> Option<String> {
    (source.contains(DSML) && source.contains(DEEPSEEK_V32_CALLS)).then(|| DEEPSEEK_V32.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_of_other_formats_are_kept() {
        assert!(deepseek_v32_for("<{{ dsml }}DSML|function_calls>").is_some());
        // V3.1's and V3.2-Exp's calls
        assert_eq!(
            deepseek_v32_for("<|tool_calls_begin|>function_calls>"),
            None
        );
        assert!(kimi_k3_for("{{ '<|end_of_msg|>' }}").is_some());
        // K2's messages
        assert_eq!(kimi_k3_for("<|im_middle|>{{ content }}<|im_end|>"), None);
    }
}
