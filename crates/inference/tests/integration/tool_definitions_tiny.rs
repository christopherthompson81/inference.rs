//! Tools defined with the SDK, and by `#[tool]`, as the chat template is given them.

use inference::{
    Function, ModelDType, MultimodalModelBuilder, RequestBuilder, TextMessageRole, Tool, tool,
};

#[path = "../support/paddleocr_vl_tiny.rs"]
mod support;

// Refuses the request with the tools it would have written, so the error carries the prompt's text.
const TEMPLATE: &str = "{% if tools %}{{ raise_exception(tools | tojson) }}{% endif %}";
const PARAMETERS: &str = r#"{"required": ["zone"], "properties": {"zone": {"type": "string"}, "area": {"examples": [1.0], "type": "number"}}, "type": "object"}"#;

#[tool(description = "Finds a place")]
fn find_place(
    #[description = "Where"] zone: String,
    #[description = "How large"] area: Option<f64>,
    #[description = "How high"] height: Option<f64>,
    #[description = "Its kind"] kind: Option<String>,
) -> anyhow::Result<String> {
    Ok(format!("{zone} {area:?} {height:?} {kind:?}"))
}

#[tokio::test(flavor = "multi_thread")]
async fn tools_built_in_rust_reach_the_template_in_their_order() -> anyhow::Result<()> {
    let dir = support::tiny_checkpoint()?;
    let template = dir.path().join("refusing.jinja");
    std::fs::write(&template, TEMPLATE)?;
    let model = MultimodalModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_chat_template(template.to_string_lossy())
        .build()
        .await?;
    let built = Tool::from(Function {
        name: "built".to_string(),
        parameters: Some(serde_json::from_str(PARAMETERS)?),
        extra: serde_json::from_str(r#"{"returns": {"type": "string"}}"#)?,
        ..Default::default()
    });
    let request = RequestBuilder::new()
        .add_message(TextMessageRole::User, "hi")
        .set_tools(vec![built, find_place_tool_with_callback().tool]);
    let refused = model.send_chat_request(request).await;
    let message = refused.expect_err("the template refuses tools").to_string();

    let built = format!(r#""name": "built", "parameters": {PARAMETERS}"#);
    assert!(message.contains(&built), "{message}");
    assert!(
        message.contains(r#""returns": {"type": "string"}"#),
        "{message}"
    );
    let places =
        ["zone", "area", "height", "kind"].map(|name| message.rfind(&format!("\"{name}\": {{")));
    assert!(
        places.iter().all(Option::is_some) && places.is_sorted(),
        "{places:?} {message}"
    );
    Ok(())
}
