//! The reasoning of a real Kimi-VL-Thinking GGUF, whose tags are plain text that only the weights know; skips unless
//! `INFERENCE_TEST_KIMI_VL_THINKING_GGUF` is a folder with the GGUF and its mmproj, and the build has CUDA.

use std::path::Path;

use inference::{GgufModelBuilder, RequestBuilder, TextMessageRole};

const GGUF_ENV: &str = "INFERENCE_TEST_KIMI_VL_THINKING_GGUF";
const MAX_TOKENS: usize = 1024;
const CUT_TOKENS: usize = 24;
const MAX_CONTEXT: usize = 4096;

#[tokio::test]
async fn reasoning_and_answer_come_apart() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        eprintln!("SKIP: the checkpoint is too slow without the cuda feature");
        return Ok(());
    }
    let Some(dir) = std::env::var(GGUF_ENV)
        .ok()
        .filter(|d| Path::new(d).is_dir())
    else {
        eprintln!("SKIP: {GGUF_ENV} is not a local folder");
        return Ok(());
    };
    let (mut texts, mut mmprojs) = (Vec::new(), Vec::new());
    for entry in std::fs::read_dir(&dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if name.ends_with(".gguf") {
            let files = if name.starts_with("mmproj") {
                &mut mmprojs
            } else {
                &mut texts
            };
            files.push(name);
        }
    }
    let model = GgufModelBuilder::new(&dir, texts)
        .with_mmproj_files(mmprojs)
        .with_paged_attn(
            inference::PagedAttentionMetaBuilder::default()
                .with_gpu_memory(inference::MemoryGpuConfig::ContextSize(MAX_CONTEXT))
                .build()?,
        )
        .build()
        .await?;
    for max_len in [MAX_TOKENS, CUT_TOKENS] {
        let request = RequestBuilder::new()
            .add_message(TextMessageRole::User, "What is 17 + 25?")
            .set_sampler_topk(1)
            .set_sampler_max_len(max_len);
        let response = model.send_chat_request(request).await?;
        let message = &response.choices[0].message;
        println!("{message:?}");
        let reasoning = message.reasoning_content.as_deref().unwrap_or_default();
        let content = message.content.as_deref().unwrap_or_default();
        anyhow::ensure!(!reasoning.is_empty(), "no reasoning beside {content:?}");
        for part in [reasoning, content] {
            let has_tag = part.contains("think\u{25b7}") || part.contains("\u{25c1}");
            anyhow::ensure!(!has_tag, "a tag in {part:?}");
        }
        let is_whole = max_len == MAX_TOKENS;
        anyhow::ensure!(content.contains("42") == is_whole, "answer: {content:?}");
        anyhow::ensure!(content.is_empty() != is_whole, "answer: {content:?}");
    }
    Ok(())
}
