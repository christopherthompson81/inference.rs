//! Chat templates of the models that ship a Python prompt encoder and no template, written to match those encoders.

pub const KIMI_K3: &str = include_str!("kimi_k3.jinja");

const KIMI_K3_MESSAGE_END: &str = "<|end_of_msg|>";

/// Kimi K3's template when `source` writes K3's messages, as the published GGUFs' templates do, less exactly.
pub fn kimi_k3_for(source: &str) -> Option<String> {
    source
        .contains(KIMI_K3_MESSAGE_END)
        .then(|| KIMI_K3.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_of_other_formats_are_kept() {
        assert!(kimi_k3_for("{{ '<|end_of_msg|>' }}").is_some());
        // K2's messages
        assert_eq!(kimi_k3_for("<|im_middle|>{{ content }}<|im_end|>"), None);
    }
}
