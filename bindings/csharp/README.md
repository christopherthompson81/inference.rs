# InferenceRs for .NET

C# bindings for `libinference_ffi`, the inference.rs C ABI (`crates/inference-ffi/include/inference.h`).

- `InferenceEngine` loads a model from a JSON spec and serves the requests the HTTP server does, as JSON in and JSON
  out: chat (with media attachments), completions, embeddings, reranking, decisions, prompt logits, tokenization, model
  and LoRA adapter management, re-quantization and calibration, sessions, cache and speculative stats, image generation
  and editing, speech generation, transcription (whole files and `TranscriptionSession` streams), diarization, voice
  activity, device snapshots, placement and leases (`DeviceLease`), files and container files, skills, agent approvals,
  host tools and logits processors, and system reports, tuning, model inspection, scans and downloads.
  Streaming calls return an `EngineStream` of `StreamEvent`s. Failures throw `InferenceException`, whose `Detail` is the
  protocol's error JSON.
- `HostCallbacks` registers host tools, a search backend and a model-load progress listener (`Progress`, each stage's counts) when an engine loads.
- `LayoutModel` runs document layout detection: PP-DocLayoutV3 or V4 from the HF directory or a GGUF of it, or DocLayout-YOLO from its `.pt` checkpoint.

The bindings check the library's ABI version on first use and refuse any other: the ABI is unstable while it is
0.0.x.

## Building

```bash
cargo build --release -p inference-ffi   # or a debug build; add --features cuda for CUDA
dotnet build bindings/csharp/InferenceRs.slnx
```

The library is found through `INFERENCE_NATIVE_DIR`, then `target/release` and `target/debug` of the checkout the
bindings sit in, then the platform's own search.

```csharp
using InferenceRs;

using var engine = InferenceEngine.Load("""{"model": {"Plain": {"model_id": "Qwen/Qwen3-0.6B"}}}""");
var reply = engine.Chat("""{"model": "default", "messages": [{"role": "user", "content": "Hello"}]}""");
foreach (var streamEvent in engine.ChatStream("""{"model": "default", "messages": [{"role": "user", "content": "Hi"}]}"""))
{
    Console.WriteLine(streamEvent.Data);
}
```

## Demo

`examples/AvaloniaDemo` is a desktop app over the bindings, a tab per modality: chat with attachments, speech to text,
text to speech, images, document OCR and the engine's models and metrics. See its README.

## Tests

`scripts/local_ci.sh --bindings` builds the library, writes the tiny random-weight test checkpoint and runs
`tests/InferenceRs.BindingCoverage` (every header entry point is bound, at the header's ABI version) and
`tests/InferenceRs.EngineTest`.
