---
title: Use the built-in web UI
description: What you get from the built-in web UI mounted at /ui, and how to customize it.
---

```bash
inference serve --model-folder ~/models
```

Open `http://localhost:1234/ui`. The built-in web UI is mounted at `/ui` by default whenever you run `inference serve`. It is a single-page app bundled into the binary; nothing is fetched from the network at runtime.

Started without `-m` or `-f`, the server loads nothing until you choose models in the UI. It has a tab per job, each with its own model:

- **Chat**: the chat panel below, over a text or multimodal model.
- **Code**: a coding agent working in a project on the server's machine (the agent behind [`inference agent`](/guides/agents/coding-agent/#the-web-uis-code-tab)), over the chat model, for admins only. **Run demo** watches it fix a small Python package with planted bugs; `--code-root` (repeat for more) names the directories whose projects it may open.
- **Speech to text**: the transcript of an audio file or of a [recording](#recording-from-the-microphone), sentence by sentence. A recording's text appears as you speak when the model streams (Nemotron streaming ASR, VibeVoice-ASR Streaming), and once stopped it is transcribed again as a whole, for the times of the words; any other model transcribes it only then, and the tab says so before you record. With a diarization model loaded too, it finds the speakers first and transcribes each one's turns, with a progress bar counting them; each speaker can be given a name. Playback highlights each word as it is spoken, and clicking a word or a segment's time plays from there. The transcript exports as SRT or WebVTT subtitles, CSV, JSON (with word times) or plain text, under the speakers' names.
- **Text to speech**: a reader for long text. Paste or open a markdown file and it splits into paragraphs (headings, list items, quotes and table rows; code isn't read), each generated as its own clip with a badge showing whether it is waiting, generating, ready (with its length) or changed since. Editing the text re-generates only the paragraphs that changed, and changing how it is spoken re-generates them all. The tab shows what the loaded model takes: its voices by name (Kokoro's can be blended), a language, a speed, a seed, instructions in words, and a clip of a voice to clone, chosen or recorded, with the clip's words, typed or filled in by a loaded speech recognition model. Clone a voice only with its owner's consent. A model that makes up a voice when it is given none, and can clone one, speaks one paragraph first and the others in that paragraph's voice, so a reading keeps its voice; **Make up another** starts over with a new one. One that makes up a voice and cannot clone (Qwen3-TTS VoiceDesign, Dia) may change voice between paragraphs, whatever the seed. Playback highlights the word being read and runs from one paragraph into the next; clicking a word plays from it. The **IPA** option shows each word's IPA above it once its paragraph is generated. The history keeps a reading's settings and its clip with it. Exports the whole reading as one WAV, its word timings as JSON, or the markdown.
- **Music**: whole songs from a style and lyrics, with a [music model](/guides/models/use-music-models/) (YuE2 or MiniMax-Music3). The tab names the loaded model with what its license asks of its users, and shows the options it takes, with its own values where a field is left empty: the longest length (a limit; the model ends a song itself), a seed, the guidance, the steps and, for YuE2, the score. While a song is made the tab counts the seconds written and then the steps to sound; **Cancel** stops it on the server, and so does leaving the tab. The song plays in the page and downloads as a WAV, with the seed that repeats it and a note if the length limit cut it off. The score YuE2 wrote shows below in ABC notation: edit it, or paste your own, and **Sing this score** makes the next song from it.
- **Images**: text to image with HiDream-O1 or FLUX, and with reference images, HiDream-O1's edits. Clicking an image opens a gallery of every image in the history, flipped through with the arrows or the arrow keys, where an image can be downloaded or anchored. An anchored image starts a refinement: each message describes a change, the model edits the anchored image, and the result becomes the next anchor, so the image is refined turn by turn (any earlier turn can be anchored again). A refinement is kept in the history as one thread. Editing needs a HiDream-O1 checkpoint with its vision tower.
- **Documents**: layout regions (from PP-DocLayoutV4 or V3, or DocLayout-YOLO's [checkpoint folder](/reference/http-api/#document-layout)) drawn over a page image or each page of a PDF, each then read by an OCR model such as PaddleOCR-VL with the prompt for its kind (text, table, formula, chart). A PDF's pages render in the browser at 200 dpi (with pdf.js), and **Process all pages** lays out and reads every page not yet read, with a progress bar; a chip per page shows whether it is new, laid out, read or failed. The reading exports as Markdown (titles as headings, tables as tables, formulas as `$$` blocks, a rule between pages), HTML, plain text, or JSON with every region's label, score, box and text; headers, footers and page numbers are left out of all but the JSON.
- **Decisions**: typed questions about a text, a JSON value or pictures and audio clips, over a [decision model](/guides/models/use-decision-models/). Each question has a form for its type, showing only the types and options the loaded model takes, and its answer beside it: the pick, a bar per option for its probability, and the confidence. Passages read from the state are highlighted in it, and boxes are drawn over the picture. The pictures and clips of a state made of chat messages (JSON) show below it like attached ones, and are sent where they are in it. An answer whose question or state has changed since is marked. The request shows as JSON, to copy into code; **Paste a request** fills the form from one.
- **Search**: what an [embedding model](/guides/models/use-embeddings/) makes of your own texts. Paste them or open text, JSON or JSON Lines files, add pictures and audio clips for a model that reads them, type a query, and the items show ranked with their scores. With a [reranker](/guides/models/use-embeddings/#reranking-with-a-cross-encoder) loaded too, its order shows beside the embedding's with how far each item moved; it reads text only. The prompts a model expects before a query and an item are filled in from its own `config_sentence_transformers.json`, or, when it lists none, from its model card when its name is a known one; the page says which. Choose any other prompt the model lists for either side, another model's, or write your own. Where the item prompt has a place for a title, as EmbeddingGemma's `title: none | text: ` does, each item has a title field; an opened JSON list fills it from an object's `title`. Without a title an item goes as `title: none`, and other prompts send no titles. For a model trained for [shorter vectors](/guides/models/use-embeddings/#shorter-vectors), choose a vector size: the ranking at that size shows beside the full size's, with how far each item moved. A grid compares the items with each other (the first 50), and the vectors download as JSON or CSV, except from a history entry, which keeps the results without them.
- **3D**: long GPU jobs, each with its progress, previews and files shown. **Object from an image** makes a textured mesh (GLB) of the object in one photo ([image to 3D](/guides/models/image-to-3d/)); **Low-poly mesh from an image** makes LATO.2's untextured mesh with artist-like topology, shown flat-shaded so its faces show ([LATO.2](/guides/models/image-to-3d/#lato2-low-poly-meshes)); **Splats from an image** makes Idol's Gaussian splats of it, opened in the splat viewer from the photo's camera ([Idol](/guides/models/image-to-3d/#idol-gaussian-splats)); **Voxels from an image** makes JoVox's 64^3 voxel structure of it, meshed by TRELLIS.2 unless turned off ([`inference voxels`](/reference/cli/voxels/)); **Texture a mesh** paints a mesh you upload (glb, obj or ply) from a photo ([painting a mesh](/guides/models/image-to-3d/#painting-a-mesh)); **Refine a mesh** adds the detail a photo shows to a coarse mesh you upload, or to TRELLIS.2's, with Hi3D ([refining a mesh](/guides/models/image-to-3d/#refining-a-mesh-hi3d)); both open in a mesh viewer to turn around, with a brightness slider (1.5 by default, since the models' colors run darker than their photos; the browser remembers it). **World from a panorama** ([3D worlds](/guides/models/generate-3d-worlds/)) and **Scene from photos or a video** ([3D reconstruction](/guides/models/use-3d-reconstruction/)) open in a Gaussian splat viewer.
- **Models**: the models in the `--model-folder` folders and the Hugging Face cache, loaded into a tab with a click, downloaded from the Hub with progress, or deleted; and **Slot settings**, every slot's model and options in one place.

Each tab's model bar picks a model from those folders or the cache, or names a Hugging Face repository, and loads it; its **Settings** link opens the slot under Models, **Slot settings**, which holds the rest of its options: the KV context length, the KV cache's K and V storage (bf16, `f8e4m3`, or 2 to 8 bits each, such as 8-bit K with 4-bit V; see [KV cache quantization](/guides/perf/paged-attention/#kv-cache-quantization)), the concurrent sequences (each holds memory while it runs; the server's `--max-seqs`, 4, when left at 0) and MTP speculative decoding for chat models, the voice activity model beside speech recognition, the device for the layout model. Loading shows its progress and replaces the slot's previous model; **Unload** frees it. A load keeps its settings on the server (in `~/.cache/inference-rs/model-settings.json`, or under `$XDG_CACHE_HOME`), so every browser opens the slot as it was last loaded; **Save** keeps changes without loading, and a slot marked **Load at startup** loads again whenever the server starts. A model started with `-m` still loads at startup and can be chatted with as before.

Each job tab keeps a history beside it, as the chat keeps its chats: every finished transcription, speech, song, image, document, set of decisions and search is saved on the server with its inputs, its results and the model that made them. Clicking an entry shows it again, ready to run again; transcribing a history entry again, or reading a page after detecting its layout, updates that entry rather than adding another. Jobs are kept under `~/.cache/inference-rs/jobs` (or `$XDG_CACHE_HOME`).

Loading, unloading, downloading and deleting are an admin's. On a server without keys that is a browser on the server's own machine, whether it opens the UI at `localhost`, the machine's address or its hostname (not a dotted name such as `.local`, which the network may answer); everyone else, such as another device on the network, sees which models are loaded and uses them. With keys, the owners named with `--admin` are admins. See [the model manager](/reference/http-api/#model-manager) for the routes behind the tabs.

The chat panel provides:

- Markdown rendering, code block syntax highlighting, and streamed output.
- A settings drawer with sampling controls (temperature, top-p, top-k, max tokens) and a system prompt field.
- Inline rendering of thinking tokens when the model emits them, with Default, Off, Low, Medium, High, and XHigh reasoning controls.
- Tool-call visualization when `--enable-search`, `--enable-code-execution`, or `--enable-shell` is also set.
- Tool approval cards when approval mode is `ask`.
- [Spoken replies](#spoken-replies) from a model that speaks, such as LFM3-Audio.
- Multimodal attachments when the loaded model supports images, audio, or video; an attached audio file reaches the model as an `audio_url` part.
- [Recorded messages](#recorded-messages) to a model that takes audio.

### Spoken replies

A model that [speaks its replies](/guides/models/use-speech-models/#spoken-chat-replies) adds a speaker button beside **Send**. With it on, a reply plays while it streams, its words are the message, and the audio stays with the chat to play again. **Stop speaking** silences a reply without ending it. The prompt these models were trained to speak with goes ahead of your system prompt, and the tools are off, since the server takes none beside audio.

### Recorded messages

With a model that takes audio, **Record a message** is under the message box. **Stop recording** attaches the recording, to send with text or files; **Send** while recording stops and sends it at once. The recording stays with the chat like an attached clip, and starting one silences a spoken reply. If you leave the Chat tab, the recording stops, and is still attached when you come back.

A model that takes [audio buffers](/guides/models/use-speech-models/#audio-buffers), such as Fish Audio Realtime, encodes the recording while you talk. Any other model gets the clip whole when you send it, as does a browser that records at a rate other than the model's.

### Recording from the microphone

**Record a message** in Chat, **Record** in Speech to text and **Record a clip** in Text to speech use the browser's microphone, with its level shown. A recording stops when you press the button again, leave the tab or unplug the microphone. One made in Speech to text is kept in the history before it is transcribed, even with no model loaded.

Browsers give a page the microphone only over https and at `localhost`, so the UI opened at another machine's plain `http://` address says that recording is off. Put https in front of the server, or forward its port and open it at `localhost`:

```bash
ssh -L 1234:localhost:1234 my-server
```

## With agents enabled

```bash
inference serve --agent -m Qwen/Qwen3-4B
```

See [tool calling](/guides/agents/tool-calling-basics/) for what `--agent` enables and the individual flags behind it.

When the model calls a tool, the UI renders a collapsed block in the conversation. Expanding shows the tool arguments and result. Search blocks display the query and a result count; code-execution blocks display the executed Python and any output or images; shell blocks display the commands, stdout/stderr, and exit status.

The settings drawer controls search, code execution, shell, and tool approval per conversation without restarting the server. Set **Tool approval** to `ask` to approve or deny each agent action inline.

On Linux and macOS, code and shell execution use the default [OS-level sandbox](/reference/sandbox/) unless the server is started with `--sandbox off`. For the server, HTTP, Python, Rust, and sandbox settings, see [enable code execution](/guides/agents/enable-code-execution/) and [enable shell execution](/guides/agents/enable-shell/).

## With multimodal models

When the loaded model accepts images, a paperclip icon appears in the input bar. Attaching an image sends an `image_url` content part (`{"type": "image_url", "image_url": {"url": "..."}}`). Audio and video work the same on supporting models.

Modality support per model is in the [supported models reference](/reference/supported-models/).

## System prompt and sampling

The settings drawer state is persistent per browser. System prompts and sampling parameters survive reloads.

Clearing browser local storage for the site resets all UI state.

## Disabling the UI

Pass `--no-ui` to `inference serve` to skip mounting the UI router. The HTTP API continues to serve normally.

Without [API keys](/reference/http-api/#authentication) the UI is single-user: anyone who can reach `/ui` sees every
saved chat, and through them the sessions and files those chats used (`serve` warns when it is mounted on a
non-loopback address). With keys, the UI asks for one, signs the browser in with a cookie, and each key's owner sees
only its own saved chats, job history, sessions and files; **sign out** in the status bar ends the session. Chats saved before the
server had keys belong to no owner and don't show. Uploaded media and generated speech sit under random names in
shared directories, so anyone signed in who is given such a URL can fetch it.
