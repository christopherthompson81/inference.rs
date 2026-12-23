//! Chat templates of the models that ship a Python prompt encoder and no template, written to match those encoders.

pub const KIMI_K3: &str = include_str!("kimi_k3.jinja");
pub const DEEPSEEK_V32: &str = include_str!("deepseek_v32.jinja");
const DEEPSEEK_V4: &str = include_str!("deepseek_v4.jinja");

const KIMI_K3_MESSAGE_END: &str = "<|end_of_msg|>";
const DSML: &str = "DSML";
const DEEPSEEK_V32_CALLS: &str = "function_calls>";
const ABSOLUTE_MAXIMUM: &str = "Reasoning Effort: Absolute maximum";
const BEYOND_MAXIMUM: &str = "Reasoning Effort: Beyond maximum";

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

/// How a DeepSeek-V4 release reads the reasoning effort. Their configs do not tell: V4-Flash-DSpark has the first form,
/// V4-Flash-0731 the later one, and their configs are the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepSeekV4Efforts {
    /// `max` alone changes the prompt (V4-Flash, V4-Pro and their DSpark repositories).
    MaxOnly,
    /// `high` has the first releases' `max` prompt and `max` a stronger one (V4-Flash-0731, V4-Pro-0813, Vision-Exp).
    LowHighMax,
    /// An explicit effort is refused; every other prompt is the same in all releases.
    Unknown,
}

impl DeepSeekV4Efforts {
    /// The form `source`, a release's encoder or a GGUF's template, writes: only the later one has a second prompt.
    pub fn of(source: &str) -> Self {
        if source.contains(BEYOND_MAXIMUM) {
            Self::LowHighMax
        } else if source.contains(ABSOLUTE_MAXIMUM) {
            Self::MaxOnly
        } else {
            Self::Unknown
        }
    }
}

pub fn deepseek_v4(efforts: DeepSeekV4Efforts) -> String {
    let levels = match efforts {
        DeepSeekV4Efforts::MaxOnly => "max",
        DeepSeekV4Efforts::LowHighMax => "low, high, max",
        DeepSeekV4Efforts::Unknown => "unknown",
    };
    format!("{{%- set effort_levels = '{levels}' -%}}\n{DEEPSEEK_V4}")
}

/// DeepSeek-V4's template when `source` shows which release it is.
pub fn deepseek_v4_for(source: &str) -> Option<String> {
    let efforts = DeepSeekV4Efforts::of(source);
    (efforts != DeepSeekV4Efforts::Unknown).then(|| deepseek_v4(efforts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_v4_release_shows_in_its_effort_prompts() {
        let first = "PREFIX = 'Reasoning Effort: Absolute maximum with no shortcuts'";
        let later = format!("{first}\nMAX = 'Reasoning Effort: Beyond maximum'");
        assert_eq!(DeepSeekV4Efforts::of(first), DeepSeekV4Efforts::MaxOnly);
        assert_eq!(DeepSeekV4Efforts::of(&later), DeepSeekV4Efforts::LowHighMax);
        assert_eq!(
            DeepSeekV4Efforts::of("{{ messages[0].content }}"),
            DeepSeekV4Efforts::Unknown
        );
        assert_eq!(deepseek_v4_for("{{ messages[0].content }}"), None);
    }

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
