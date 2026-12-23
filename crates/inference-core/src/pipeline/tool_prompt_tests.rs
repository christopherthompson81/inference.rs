//! Tool definitions in prompts against what transformers renders (`scripts/prompt_format_reference.py
//! --tool-definitions`).

use std::collections::BTreeMap;

use inference_protocol::chat_template::{ChatTemplateValue, PromptOrigin, RenderedPrompt};
use serde_json::Value;

use super::prompt_sweep_tests::{Conversation, messages, render, templates};
use crate::Tool;

const GOLDEN: &str = include_str!("tool_prompt_goldens.json");
/// A golden the script wrote for the templates of the directory `INFERENCE_TEST_PROMPT_TEMPLATES` names.
const GOLDEN_ENV: &str = "INFERENCE_TEST_TOOL_PROMPTS";
const REPEATS: usize = 20;
/// Published templates whose prompts still differ.
const UNLIKE_PYTHON: &[&str] = &[
    // `~` writes these in Rust's spelling, and minijinja lets nothing change that
    "GigaChat3-10B-A1.8B.jinja",
    "GigaChat3.1-10B-A1.8B.jinja",
    "meetkai-functionary-medium-v3.2.jinja",
    // Jinja2 escapes for HTML whatever is added to a `safe` string
    "meetkai-functionary-medium-v3.1.jinja",
];

fn goldens() -> Vec<Value> {
    let mut goldens = vec![serde_json::from_str(GOLDEN).unwrap()];
    if let Some(path) = std::env::var_os(GOLDEN_ENV) {
        goldens.push(serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap());
    }
    goldens
}

/// Renders the case `name` ("tools, conversation") of `golden`, its tools read as a client's JSON.
fn rendered(
    golden: &Value,
    template: &ChatTemplateValue,
    name: &str,
) -> anyhow::Result<RenderedPrompt> {
    let (tools, conversation) = name.split_once(", ").unwrap();
    let tools: Vec<Tool> = serde_json::from_str(golden["tools"][tools].as_str().unwrap())?;
    let conversation = Conversation {
        name: "",
        messages: messages(golden["conversations"][conversation].clone()),
        tools,
        thinking: None,
    };
    render(template, &conversation)
}

#[test]
fn tool_prompts_match_transformers() {
    let templates = templates();
    let mut differ = Vec::new();
    let mut compared = 0;
    for golden in goldens() {
        let prompts: BTreeMap<String, BTreeMap<String, Option<String>>> =
            serde_json::from_value(golden["prompts"].clone()).unwrap();
        for (file, cases) in prompts {
            if UNLIKE_PYTHON.contains(&file.as_str()) {
                continue;
            }
            for (name, expected) in cases {
                // a template that refuses a definition in Python may still take it here
                let Some(expected) = expected else { continue };
                compared += 1;
                match rendered(&golden, &templates[&file], &name) {
                    Ok(prompt) if prompt.text == expected => {}
                    Ok(prompt) => differ.push(format!(
                        "{file}: {name}\n--- ours\n{}\n--- transformers\n{expected}",
                        prompt.text
                    )),
                    Err(error) => differ.push(format!("{file}: {name}: {error:#}")),
                }
            }
        }
    }
    assert!(
        differ.is_empty(),
        "{} of {compared}:\n{}",
        differ.len(),
        differ.join("\n\n")
    );
}

#[test]
fn a_repeated_request_gives_the_same_prompt() {
    let golden = &goldens()[0];
    for (file, template) in templates() {
        let first = rendered(golden, &template, "unusual, user").ok();
        for _ in 1..REPEATS {
            assert_eq!(
                rendered(golden, &template, "unusual, user").ok(),
                first,
                "{file}"
            );
        }
        if let Some(prompt) = first {
            assert!(matches!(prompt.origin, PromptOrigin::Ranges(_)), "{file}");
        }
    }
}
