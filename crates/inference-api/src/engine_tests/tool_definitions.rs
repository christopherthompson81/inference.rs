//! What a chat template is given of the tools a request, the host and the engine define.

use std::sync::Arc;

use serde_json::json;

use super::tiny_engine_from;
use crate::{
    engine::{EngineCallbacks, Tool, ToolCallbackKind, ToolCallbackWithTool},
    media_source::MediaAttachments,
};

// Refuses the request with the tools it would have written, so the error carries the prompt's text.
const TEMPLATE: &str = "{% if tools %}{{ raise_exception(tools | tojson) }}{% endif %}";
const DEFINITION: &str = concat!(
    r#"{"cache_control": {"type": "ephemeral"}, "function": {"parameters": {"required": ["zone"], "#,
    r#""properties": {"zone": {"type": "string"}, "area": {"examples": [1.0, 2], "type": "number"}}, "#,
    r#""type": "object"}, "returns": {"type": "string"}, "name": "find_place"}, "type": "function"}"#
);
const HOST_TOOLS: [&str; 8] = [
    "walnut", "acorn", "maple", "cedar", "birch", "willow", "aspen", "larch",
];
const LOADS: usize = 3;

async fn engine(
    callbacks: EngineCallbacks,
) -> anyhow::Result<(tempfile::TempDir, tempfile::TempDir, crate::Engine)> {
    let templates = tempfile::tempdir()?;
    let template = templates.path().join("chat_template.jinja");
    std::fs::write(&template, TEMPLATE)?;
    let runtime = json!({"runtime": {"device": "cpu", "chat_template": template}});
    let (dir, engine) = tiny_engine_from(runtime, callbacks).await?;
    Ok((dir, templates, engine))
}

async fn tools_in_prompt(engine: &crate::Engine, fields: &str) -> String {
    let request = format!(
        r#"{{"model": "default", "messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 1, {fields}}}"#
    );
    let refused = engine
        .chat_json(request.as_bytes(), MediaAttachments::default())
        .await;
    refused.expect_err("the template refuses tools").message
}

#[tokio::test(flavor = "multi_thread")]
async fn a_requests_tools_reach_the_template_as_sent() -> anyhow::Result<()> {
    let (_dir, _templates, engine) = engine(EngineCallbacks::default()).await?;
    let sent = format!("[{DEFINITION}]");
    let chat = tools_in_prompt(&engine, &format!(r#""tools": {sent}"#)).await;
    assert!(chat.contains(&sent), "{chat}");

    let request = format!(
        r#"{{"model": "default", "messages": [{{"role": "user", "content": "hi"}}], "tools": {sent}}}"#
    );
    let tokenized = engine.tokenize_chat_json(request.as_bytes()).await;
    let tokenized = tokenized.expect_err("the template refuses tools").message;
    assert!(tokenized.contains(&sent), "{tokenized}");
    Ok(())
}

fn host_tool(definition: &str) -> anyhow::Result<ToolCallbackWithTool> {
    let tool: Tool = serde_json::from_str(definition)?;
    Ok(ToolCallbackWithTool {
        callback: ToolCallbackKind::Text(Arc::new(|_, _| Ok(String::new()))),
        tool,
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn host_and_built_in_tools_are_written_alike_by_every_engine() -> anyhow::Result<()> {
    let mut prompts = Vec::new();
    for _ in 0..LOADS {
        let tools = HOST_TOOLS
            .iter()
            .map(|name| host_tool(&DEFINITION.replace("find_place", name)))
            .collect::<anyhow::Result<_>>()?;
        let callbacks = EngineCallbacks {
            tools,
            search: Some(Arc::new(|_| Ok(Vec::new()))),
            progress: None,
        };
        let (_dir, _templates, engine) = engine(callbacks).await?;
        prompts.push(tools_in_prompt(&engine, r#""web_search_options": {}"#).await);
    }
    for name in HOST_TOOLS {
        let sent = DEFINITION.replace("find_place", name);
        assert!(prompts[0].contains(&sent), "{}", prompts[0]);
    }
    let search = r#""parameters": {"type": "object", "properties": {"query": {"#;
    assert!(prompts[0].contains(search), "{}", prompts[0]);
    assert!(!prompts[0].contains("strict"), "{}", prompts[0]);
    assert!(
        prompts.iter().all(|prompt| *prompt == prompts[0]),
        "{prompts:#?}"
    );
    Ok(())
}
