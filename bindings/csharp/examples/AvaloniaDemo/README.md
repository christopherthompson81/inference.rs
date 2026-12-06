# Avalonia demo

A desktop app (Avalonia 12, Linux, Windows and macOS) that runs the engine through the C# bindings, a tab per modality:

- **Chat:** streaming replies with Stop, sampling settings, the model's reasoning, and images or audio attached to a
  message, from a Hugging Face id, a model directory, or a GGUF with its mmproj.
- **Speech to text:** an audio file's transcript with segment timestamps, and speaker labels when a diarization model
  is loaded beside the recognizer.
- **Text to speech:** a WAV from Kokoro or Dia, played with the system player or saved.
- **Images:** text to image with HiDream-O1 or FLUX, and HiDream-O1's edits: one reference image to edit, or several
  as subjects for a new scene.
- **Documents:** PP-DocLayoutV3, PP-DocLayoutV4 or DocLayout-YOLO layout regions drawn over the page, each read by an OCR model such as PaddleOCR-VL with
  the prompt for its kind (text, table, formula, chart).
- **Engine:** the chat engine's models with unload and reload, its cache and speculative-decoding metrics, and the
  system report.

Each tab loads its own models, showing the load's progress (downloads included) and the C ABI's errors. Chat models
take a context length, which sizes their KV cache so several models fit on one GPU.

- **Models...** lists the models in your model folders and the Hugging Face cache (through the bindings' inventory
  calls, no engine needed): how each loads, its architecture, quantization, size, base model and, for a text GGUF,
  the projector beside it. A model goes into the tab that runs it with one click; cached repositories and local GGUF
  files can be deleted; and a Hugging Face repository, chosen files or one GGUF quant (with its projector) downloads
  with progress and cancel.
- **Settings...** holds the load defaults (device, context length, MTP speculative decoding for chat), the chat
  panel's sampling defaults, the model folders, the Hugging Face cache and token, and whether to restore each tab's
  model at startup (and load it). They live in `inference-rs-demo/settings.json` under the user's config directory.

```bash
cargo build --release -p inference-ffi --features cuda   # or without cuda; the bindings find target/release
dotnet run --project bindings/csharp/examples/AvaloniaDemo
```

On Linux, `install.sh` builds both and installs the demo for this user: the app with the native library and its CUDA
kernels in `~/.local/lib/inference-rs-demo`, `inference-rs-demo` on the PATH, and a launcher entry with the icon.
It builds with CUDA when `nvidia-smi` finds a GPU (`--cpu` or `--cuda` to choose); `--prefix` installs elsewhere,
`--profile debug` installs an existing dev build, and `--uninstall` removes it.

```bash
bindings/csharp/examples/AvaloniaDemo/install.sh
```

It depends only on the bindings project. `scripts/local_ci.sh --bindings` builds it with the solution.
