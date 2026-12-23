//! Restrict tool choice to an allowed subset.
//!
//! Run with: `cargo run --release --example allowed_tools -p inference-examples`

use anyhow::Result;
use inference::{
    AllowedToolChoice, AllowedToolsMode, AllowedToolsToolChoice, AllowedToolsToolChoiceType,
    Function, IsqBits, ModelBuilder, RequestBuilder, TextMessageRole, Tool, ToolChoice,
};
use serde_json::{Map, Value, json};

#[tokio::main]
async fn main() -> Result<()> {
    let model = ModelBuilder::new("Qwen/Qwen3-4B")
        .with_logging()
        .with_auto_isq(IsqBits::Eight)
        .build()
        .await?;

    let parameters: Map<String, Value> = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "The city to use for the tool call.",
            },
        },
        "required": ["city"],
    }))?;

    let tools = vec![
        Tool::from(Function {
            description: Some("Get the current weather for a city.".to_string()),
            name: "get_weather".to_string(),
            parameters: Some(parameters.clone()),
            strict: Some(true),
            ..Default::default()
        }),
        Tool::from(Function {
            description: Some("Book a flight to a city.".to_string()),
            name: "book_flight".to_string(),
            parameters: Some(parameters),
            strict: Some(true),
            ..Default::default()
        }),
    ];

    let response = model
        .send_chat_request(
            RequestBuilder::new()
                .add_message(
                    TextMessageRole::User,
                    "Use a tool to help me plan for Tokyo. Do not answer directly.",
                )
                .set_tools(tools)
                .set_tool_choice(ToolChoice::AllowedTools(AllowedToolsToolChoice {
                    tp: AllowedToolsToolChoiceType::AllowedTools,
                    mode: AllowedToolsMode::Required,
                    tools: vec![AllowedToolChoice::Function {
                        name: "get_weather".to_string(),
                    }],
                })),
        )
        .await?;

    if let Some(tool_calls) = &response.choices[0].message.tool_calls {
        let called = &tool_calls[0].function;
        println!("Model called `{}` with {}", called.name, called.arguments);
    }

    Ok(())
}
