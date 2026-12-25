//! Greedy decode traces and UQFF listings shared by the tiny-checkpoint tests.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use inference::{ChatStreamEvent, IsqType, Model, MultimodalModelBuilder, RequestBuilder};

const UQFF_EXTENSION: &str = "uqff";
const UQFF_FILE: &str = "model.uqff";
const WEIGHTS_EXTENSION: &str = "safetensors";

/// The greedy (token, logprob) per step.
pub type Trace = Vec<(u32, f32)>;

/// `request` decoded greedily for up to `max_len` steps: its trace and the prompt tokens served from the prefix cache.
pub async fn greedy(
    model: &Model,
    request: RequestBuilder,
    max_len: usize,
) -> anyhow::Result<(Trace, usize)> {
    let request = request
        .set_sampler_max_len(max_len)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(1);
    let response = model.send_chat_request(request).await?;
    let trace: Trace = response.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .map(|toks| {
            toks.iter()
                .map(|t| (t.top_logprobs[0].token_id, t.top_logprobs[0].logprob))
                .collect()
        })
        .unwrap_or_default();
    anyhow::ensure!(!trace.is_empty(), "the model generated nothing");
    let cached = response
        .usage
        .prompt_tokens_details
        .as_ref()
        .map_or(0, |details| details.cached_tokens);
    Ok((trace, cached))
}

/// As [`greedy`] (without the cached count), streamed: `started` fires once the first token is out, so the request
/// is decoding rather than waiting on its prompt.
pub async fn greedy_streamed(
    model: &Model,
    request: RequestBuilder,
    max_len: usize,
    started: tokio::sync::oneshot::Sender<()>,
) -> anyhow::Result<Trace> {
    let request = request
        .set_sampler_max_len(max_len)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(1);
    let mut stream = model.stream_chat_request(request).await?;
    let mut started = Some(started);
    let mut trace = Trace::new();
    while let Some(event) = stream.next().await {
        match event {
            ChatStreamEvent::Chunk(chunk) => {
                trace.extend(
                    chunk
                        .choices
                        .iter()
                        .filter_map(|choice| choice.logprobs.as_ref())
                        .map(|lp| (lp.top_logprobs[0].token_id, lp.top_logprobs[0].logprob)),
                );
                if !trace.is_empty()
                    && let Some(started) = started.take()
                {
                    let _ = started.send(());
                }
            }
            ChatStreamEvent::Error(error) => anyhow::bail!("{error:?}"),
            _ => {}
        }
    }
    anyhow::ensure!(!trace.is_empty(), "the model generated nothing");
    Ok(trace)
}

/// The same ids, each step's logprob within `tolerance`.
pub fn close(a: &[(u32, f32)], b: &[(u32, f32)], tolerance: f32) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.0 == y.0 && (x.1 - y.1).abs() < tolerance)
}

/// The `.uqff` files written into `dir`, sorted.
pub fn uqff_files(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut files = std::fs::read_dir(dir)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|path| path.extension().is_some_and(|ext| ext == UQFF_EXTENSION));
    files.sort();
    Ok(files)
}

/// A Q8_0 in-situ load of `checkpoint` that writes UQFF, then a load of the written files alone (as a UQFF repo
/// publishes them, the checkpoint's weights left behind): the greedy trace of `request` from each.
pub async fn isq_and_uqff_reload_traces(
    checkpoint: &Path,
    builder: impl Fn(&Path) -> MultimodalModelBuilder,
    request: impl Fn() -> RequestBuilder,
    max_len: usize,
) -> anyhow::Result<(Trace, Trace)> {
    let uqff_dir = tempfile::tempdir()?;
    let quantized = builder(checkpoint)
        .with_isq(IsqType::Q8_0)
        .write_uqff(uqff_dir.path().join(UQFF_FILE))
        .build()
        .await?;
    let (written, _) = greedy(&quantized, request(), max_len).await?;
    drop(quantized);
    let files = published_uqff(checkpoint, uqff_dir.path())?;
    let reloaded = builder(uqff_dir.path()).from_uqff(files).build().await?;
    let (read, _) = greedy(&reloaded, request(), max_len).await?;
    Ok((written, read))
}

/// Puts `checkpoint`'s files but its weights beside the UQFF written into `dir`, and names the file to load.
pub fn published_uqff(checkpoint: &Path, dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut files = uqff_files(dir)?;
    anyhow::ensure!(!files.is_empty(), "no UQFF written");
    files.truncate(1);
    for entry in std::fs::read_dir(checkpoint)? {
        let path = entry?.path();
        let copy = dir.join(path.file_name().unwrap());
        // the config the write leaves may say more than the checkpoint's
        if path.is_file()
            && !copy.exists()
            && path.extension().is_none_or(|ext| ext != WEIGHTS_EXTENSION)
        {
            std::fs::copy(&path, copy)?;
        }
    }
    Ok(files)
}
