import { apiRoot, authedFetch } from "./auth";
import { lineEndings } from "./lineEndings";

/** How a model serves requests, as the server's model manager names it. */
export type ModelKind =
  | "text"
  | "multimodal"
  | "embedding"
  | "image_generation"
  | "speech"
  | "music"
  | "transcription"
  | "voice_activity"
  | "diarization"
  | "layout"
  | "projector"
  | "drafter";

/** One loadable model the server's folders or Hugging Face cache hold. */
export interface InventoryModel {
  path: string;
  source: "local" | "hf_cache";
  repo_id: string | null;
  format: "gguf" | "safetensors" | "nemo" | "other";
  kind: ModelKind | null;
  loader: string | null;
  architecture: string | null;
  name: string | null;
  size_label: string | null;
  quantization: string | null;
  context_length: number | null;
  base_model: string | null;
  /** The measured KV cache profile a quantized cache on it follows; null, the general rule. */
  kv_profile: string | null;
  size_bytes: number;
  modified: number | null;
  files: string[];
  projectors: string[];
  /** A model directory whose checkpoint carries a drafter (Inkling 2's `mtp.safetensors`), named as a load's drafter. */
  carries_drafter: boolean;
  /** A model directory that loads through a recipe (Inkling 2's) and holds a vision tower, which `vision` brings in. */
  recipe_vision: boolean;
  /** A looped model's (Inkling 2's) trained passes of its looped core, which a load runs unless told otherwise. */
  loop_passes: number | null;
  /** A looped model trained over several pass counts (TML's varloop), so a load may run more than `loop_passes`. */
  loop_varying: boolean;
  /** It answers decisions, beside what its kind does or in place of it. */
  decision: boolean;
  /** Whether it ranks documents rather than embedding them. */
  reranker: boolean;
  error: string | null;
}

export interface Inventory {
  models: InventoryModel[];
  hf_cache: { path: string; repos: { repo_id: string; size_bytes: number }[] } | null;
  errors: { path: string; error: string }[];
}

/** A served model and where it came from. */
export interface ManagedModel {
  model_id: string;
  kind: Exclude<ModelKind, "projector">;
  source: string | null;
  projector: string | null;
  /** The voice activity GGUF that cuts a speech recognition model's long recordings. */
  vad?: string;
  status: "loaded" | "unloaded" | "reloading";
}

/** A control vector derived on the model: line i of `positive` pairs with line i of `negative`. */
export interface DerivedControlVector {
  positive: string[];
  negative: string[];
  scale?: number;
}

/** What a model is steered by; empty, it is not. */
export interface ControlVectors {
  files?: { path: string; scale?: number }[];
  derived?: DerivedControlVector[];
  /** The first and last layer steered (0-based); every layer when absent. */
  layer_range?: [number, number] | null;
  /** A looped model's (Inkling 2's) loop guidance strength: the coda's input pushed away from the first pass's. */
  loop_guidance?: number | null;
}

export interface LoadRequest {
  source: string;
  model_id: string;
  paged_context_len?: number;
  /** `auto`, `f8e4m3`, `q2`..`q8`, or `qK/qV`; unset keeps the server's. */
  paged_cache_type?: string;
  /** Per-layer storage on top of it: `layers=type` items (`0=q8,20-27=q6`) or `uniform`. */
  paged_cache_layers?: string;
  max_seqs?: number;
  mtp?: { n_predict?: number; model?: string; draft_isq?: string; auto_depth?: boolean };
  mmproj?: string;
  /** A recipe-loaded checkpoint's vision tower loads too (its projector written beside the recipe once). */
  vision?: boolean;
  /** A looped model loads for LoopCD-Logits (its loop guidance then contrasts the passes' logits). */
  loop_guidance_logits?: boolean;
  /** A looped model's passes of its looped core; its trained count when unset. */
  loop_passes?: number;
  vad?: string;
  device?: string;
  control_vectors?: ControlVectors;
}

/** A load the server keeps under its model id, and whether it loads it again at startup. */
export interface SavedModel {
  request: LoadRequest;
  load_at_start: boolean;
}

export interface LoadProgress {
  stage: string;
  done: number;
  total: number;
  unit: "items" | "bytes";
}

export interface DownloadRequest {
  repo_id: string;
  revision?: string;
  files?: string[];
  quant?: string;
}

export interface DownloadProgress {
  file: string;
  done: number;
  total: number;
}

export interface LayoutRegion {
  label: string;
  score: number;
  bbox: [number, number, number, number];
  polygon: [number, number][];
  /** The region cut out of the page as a PNG data URL, when crops were asked for. */
  crop?: string;
}

/** A page's geometry, from PP-DocLayoutV4: the degrees that would turn it upright, shear, and keystone. */
export interface LayoutGeometry {
  roll: number;
  roll_confidence: number;
  shear: number;
  kx: number;
  ky: number;
}

export interface LayoutResult {
  width: number;
  height: number;
  regions: LayoutRegion[];
  geometry?: LayoutGeometry;
  /** How `straighten` corrected the crops: quarter turns, or a page homography. */
  correction?: { quarter_turns: number } | { homography: number[][] };
}

/** The OpenAI-style error a route answered with, or the status line when it gave none. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string | null = null,
    readonly param: string | null = null,
  ) {
    super(message);
  }
}

function url(path: string): string {
  return `${apiRoot()}${path}`;
}

async function failure(response: Response): Promise<ApiError> {
  try {
    const body = await response.json();
    const error = body?.error ?? body;
    return new ApiError(error?.message ?? response.statusText, response.status, error?.code ?? null, error?.param ?? null);
  } catch {
    return new ApiError(response.statusText || `HTTP ${response.status}`, response.status);
  }
}

async function getJson<T>(path: string): Promise<T> {
  const response = await authedFetch(url(path));
  if (!response.ok) throw await failure(response);
  return response.json();
}

async function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const response = await authedFetch(url(path), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) throw await failure(response);
  const text = await response.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

async function send(method: "PUT" | "DELETE", path: string, body?: unknown): Promise<void> {
  const response = await authedFetch(url(path), {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw await failure(response);
}

async function postForm<T>(path: string, form: FormData, signal?: AbortSignal): Promise<T> {
  const response = await authedFetch(url(path), { method: "POST", body: form, signal });
  if (!response.ok) throw await failure(response);
  return response.json();
}

/** Reads a POST's event stream, calling `onEvent` per event, until it ends or `signal` aborts it; a `FormData` body
 * goes as a multipart form, anything else as JSON. */
async function postEvents(
  path: string,
  body: unknown,
  onEvent: (event: string, data: unknown) => void,
  signal?: AbortSignal,
): Promise<void> {
  const form = body instanceof FormData;
  const response = await authedFetch(url(path), {
    method: "POST",
    headers: form ? { Accept: "text/event-stream" } : { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: form ? body : JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) throw await failure(response);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  // the event so far, joined only at its end: a song's is tens of MB, in pieces of a few KB
  const pieces: string[] = [];
  const lf = lineEndings();
  let last = "";
  for (;;) {
    const { value, done } = await reader.read();
    // a stream may end without the blank line after its last event
    const piece = done ? "\n\n" : lf(value);
    pieces.push(piece);
    const ends = (last + piece).includes("\n\n");
    last = piece.slice(-1) || last;
    if (!ends) continue;
    let buffer = pieces.splice(0).join("");
    let end: number;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      // keep-alive comments carry no data
      if (data.length === 0) continue;
      const text = data.join("\n");
      let parsed: unknown = text;
      try {
        parsed = JSON.parse(text);
      } catch {
        // a plain-text event
      }
      onEvent(event, parsed);
    }
    if (buffer) pieces.push(buffer);
    if (done) break;
  }
}

export const inventory = () => getJson<Inventory>("v1/manager/inventory");

export const servedModels = () => getJson<{ data: ManagedModel[] }>("v1/manager/models").then((r) => r.data);

/** Loads a model, reporting its progress; resolves with the loaded model, or rejects with the load's error. */
export async function loadModel(
  request: LoadRequest,
  onProgress: (progress: LoadProgress) => void,
): Promise<ManagedModel> {
  let loaded: ManagedModel | null = null;
  let error: ApiError | null = null;
  await postEvents("v1/manager/load", request, (event, data) => {
    if (event === "progress") onProgress(data as LoadProgress);
    else if (event === "loaded") loaded = data as ManagedModel;
    else if (event === "error") {
      const body = (data as { error?: { message?: string; code?: string } })?.error;
      error = new ApiError(body?.message ?? "the load failed", 400, body?.code ?? null);
    }
  });
  if (error) throw error;
  if (!loaded) throw new ApiError("the load ended without a result", 500);
  return loaded;
}

export const unloadModel = (model_id: string) => postJson<void>("v1/manager/unload", { model_id });

/** Steers a loaded model from its next step; empty `vectors` stops. A derived vector is derived on it first. */
export const setControlVectors = (model: string, vectors: ControlVectors) =>
  postJson<{ vectors: ControlVectors }>("control_vectors/set", { model, vectors });

export const savedModels = () =>
  getJson<{ saved: Record<string, SavedModel> }>("v1/manager/saved").then((r) => r.saved);

export const saveModel = (model_id: string, saved: SavedModel) =>
  send("PUT", `v1/manager/saved/${encodeURIComponent(model_id)}`, saved);

/** Downloads into the server's cache until done, canceled (by `signal`) or failed. */
export async function downloadModel(
  request: DownloadRequest,
  onProgress: (progress: DownloadProgress) => void,
  signal?: AbortSignal,
): Promise<"done" | "canceled"> {
  let outcome: "done" | "canceled" = "canceled";
  let error: ApiError | null = null;
  try {
    await postEvents(
      "v1/manager/download",
      request,
      (event, data) => {
        if (event === "progress") onProgress(data as DownloadProgress);
        else if (event === "done") outcome = "done";
        else if (event === "error") {
          const body = (data as { error?: { message?: string } })?.error;
          error = new ApiError(body?.message ?? "the download failed", 400);
        }
      },
      signal,
    );
  } catch (e) {
    if (signal?.aborted) return "canceled";
    throw e;
  }
  if (error) throw error;
  return outcome;
}

export const deleteModel = (target: { repo_id?: string; path?: string }) =>
  postJson<{ deleted: string; freed_bytes: number }>("v1/manager/delete", target);

/** `straighten` returns each region's crop, straightened by the page's geometry when the model estimates one. */
export const detectLayout = (model: string, image: string, threshold?: number, straighten = false) =>
  postJson<LayoutResult>("v1/layout/detect", { model, image, threshold, straighten });

export interface TranscriptSegment {
  start: number;
  end: number;
  text: string;
}

export interface TranscriptWord {
  word: string;
  start: number;
  end: number;
}

/** How far a streamed transcription is: windows done of those planned, and the seconds of audio they cover. */
export interface TranscriptionProgress {
  done: number;
  total: number;
  secondsDone: number;
  duration: number;
}

type TranscriptReply = {
  text: string;
  language?: string;
  duration?: number;
  segments?: (TranscriptSegment & { speaker?: number })[];
  words?: (TranscriptWord & { speaker?: number })[];
};

/** [`transcribe`] over the stream route, `onProgress` told as each window of the recording finishes. */
export async function transcribeStream(
  model: string,
  audio: Blob,
  options: {
    language?: string;
    diarizationModel?: string;
    signal?: AbortSignal;
    onProgress?: (progress: TranscriptionProgress) => void;
  } = {},
): Promise<TranscriptReply> {
  const form = new FormData();
  form.append("file", audio, audio instanceof File ? audio.name : "clip.wav");
  form.append("model", model);
  form.append("timestamp_granularities[]", "word");
  form.append("timestamp_granularities[]", "segment");
  if (options.language) form.append("language", options.language);
  if (options.diarizationModel) form.append("diarization_model", options.diarizationModel);
  let reply: TranscriptReply | undefined;
  let failed: string | undefined;
  let duration = 0;
  await postEvents(
    "v1/audio/transcriptions/stream",
    form,
    (event, data) => {
      const d = data as Record<string, unknown>;
      if (event === "started") {
        duration = Number(d.duration) || 0;
        const total = Array.isArray(d.windows) ? d.windows.length : 0;
        options.onProgress?.({ done: 0, total, secondsDone: 0, duration });
      } else if (event === "progress") {
        options.onProgress?.({
          done: Number(d.done) || 0,
          total: Number(d.total) || 0,
          secondsDone: Number(d.seconds_done) || 0,
          duration,
        });
      } else if (event === "done") {
        reply = d as unknown as TranscriptReply;
      } else if (event === "error") {
        const error = (d as { error?: { message?: string } }).error;
        failed = error?.message ?? "the transcription failed";
      } else if (event === "canceled") {
        failed = "Canceled";
      }
    },
    options.signal,
  );
  if (failed) throw new Error(failed);
  if (!reply) throw new Error("the transcription ended without a transcript");
  return reply;
}

export type QuestionType = "choice" | "score" | "noul" | "number" | "text" | "date" | "box" | "boxes";

/** What a loaded model takes in a decision request, each option named for the request's. */
export interface DecisionCapabilities {
  types: QuestionType[];
  multiple: boolean;
  score_readout: boolean;
  abstain_below: boolean;
  set_size: boolean;
  images: boolean;
  audio: boolean;
}

/** What each loaded model that answers decisions takes, by its id. */
export const decisionModels = () =>
  modelCards().then((cards) => new Map(cards.flatMap((card) => (card.decision ? [[card.id, card.decision] as const] : []))));

/** The sizes a model's vectors come in; the greatest is the full one, which it gives unasked. */
export type EmbeddingDimensions = { type: "list"; sizes: number[] } | { type: "range"; min: number; max: number };

/** What a loaded embedding model or reranker does with a text. */
export interface EmbeddingCapabilities {
  reranks: boolean;
  /** The texts its own settings put before an input, by their names there; empty when it has none, as a GGUF. */
  prompts: Record<string, string>;
  /** The tasks an embeddings request may name; the server adds a task's own prompt. */
  tasks: string[];
  /** Absent when the model takes no `dimensions` */
  dimensions?: EmbeddingDimensions;
}

export interface ModelCard {
  id: string;
  modalities?: { input: string[] };
  decision?: DecisionCapabilities;
  embedding?: EmbeddingCapabilities;
  /** Of a speech recognition model: whether it transcribes audio as it arrives. */
  transcription?: { streams: boolean };
}

export const modelCards = () => getJson<{ data: ModelCard[] }>("v1/models").then((reply) => reply.data);

/** The edges of a box, as fractions of the picture's height and width from its top left corner. */
export interface DecisionBox {
  top: number;
  bottom: number;
  left: number;
  right: number;
}

/** What an answer read from the state has: its passage, where that is, and the probability that there is one. */
interface ReadAnswer {
  text: string | null;
  span: [number, number] | null;
  found: number;
  /** The JSON pointer of the string of the state that holds it */
  path?: string;
}

export type DecisionAnswer =
  | { type: "choice"; choice: string; probabilities: Record<string, number>; confidence: number }
  | { type: "choice"; choices: string[]; probabilities: Record<string, number> }
  | { type: "score"; score: number; legend: Record<string, unknown>; probabilities: Record<string, number>; confidence: number }
  | { type: "noul"; noul: number }
  | { type: "number"; number: number; interval: [number, number]; unit: string | null }
  | ({ type: "number"; number: number | null; unit: string | null } & ReadAnswer)
  | ({ type: "text" } & ReadAnswer)
  | ({ type: "date"; date: string | null } & ReadAnswer)
  | { type: "box"; box: DecisionBox | null; found: number; confidence: number }
  | {
      type: "boxes";
      boxes: { box: DecisionBox; found: number; confidence: number }[];
      count: number;
      at_least: boolean;
      presence: number[];
    };

export interface DecisionReply {
  model: string;
  answers: Record<string, DecisionAnswer>;
  usage: { input_tokens: number; output_tokens: number };
}

/** Asks a decision model; `body` is the request as JSON text, whose order it reads. */
export async function decide(body: string, signal?: AbortSignal): Promise<DecisionReply> {
  const response = await authedFetch(url("v1/decisions"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body,
    signal,
  });
  if (!response.ok) throw await failure(response);
  return response.json();
}

/** Which media an embeddings request to each loaded model may hold, by its id. */
export const modelMedia = () =>
  modelCards().then(
    (cards) =>
      new Map(
        cards.map(({ id, modalities }) => [
          id,
          { images: modalities?.input.includes("vision") ?? false, audio: modalities?.input.includes("audio") ?? false },
        ]),
      ),
  );

export type EmbeddingPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } }
  | { type: "audio_url"; audio_url: { url: string } };

/** A vector for each of `input`, in its order; `task` names one of the model's task adapters, `dimensions` one of its sizes. */
export async function embed(
  request: { model: string; input: (string | EmbeddingPart[])[]; task?: string; dimensions?: number; truncate_sequence?: boolean },
  signal?: AbortSignal,
): Promise<{ vectors: number[][]; tokens: number }> {
  const reply = await postJson<{ data: { embedding: number[]; index: number }[]; usage: { total_tokens: number } }>(
    "v1/embeddings",
    request,
    signal,
  );
  const vectors: number[][] = [];
  for (const { embedding, index } of reply.data) vectors[index] = embedding;
  return { vectors, tokens: reply.usage.total_tokens };
}

/** Each document's relevance to the query, in the documents' order. */
export async function rerank(
  request: { model: string; query: string; documents: string[]; truncate_sequence?: boolean },
  signal?: AbortSignal,
): Promise<{ scores: number[]; tokens: number }> {
  const reply = await postJson<{ results: { index: number; relevance_score: number }[]; usage: { total_tokens: number } }>(
    "v1/rerank",
    request,
    signal,
  );
  const scores: number[] = [];
  for (const { relevance_score, index } of reply.results) scores[index] = relevance_score;
  return { scores, tokens: reply.usage.total_tokens };
}

export type OptionUse = "unused" | "optional" | "required";

/** What a loaded speech model takes, each field named for the request's. */
export interface SpeechCapabilities {
  voice: OptionUse;
  voices: string[];
  /** The voice that speaks when neither a voice nor a language is asked for. */
  default_voice?: string;
  /** Several voices separated by commas are blended. */
  blends_voices: boolean;
  /** Given neither a voice nor a clip, the model makes a voice up for each request. */
  invents_voice: boolean;
  languages: string[];
  reference_audio: OptionUse;
  reference_text: OptionUse;
  instructions: OptionUse;
  /** The only words the instructions may hold; empty when they are free text. */
  instruction_tags: string[];
  speed: boolean;
  seed: boolean;
}

/** What the speech model `id` takes; null when it is not loaded. */
export const speechCapabilities = (id: string) =>
  getJson<{ data: { id: string; speech?: SpeechCapabilities }[] }>("v1/models").then(
    (reply) => reply.data.find((model) => model.id === id)?.speech ?? null,
  );

export type ScoreMode = "full" | "melody" | "off";

/** What a loaded music model takes, as its card's `music` section says. */
export interface MusicCapabilities {
  /** What its publisher calls it; MiniMax-Music3's license asks for it to be shown prominently. */
  name: string;
  empty_lyrics: boolean;
  /** The longest song in seconds. */
  max_duration: number;
  /** The guidance in the first of `score_modes`. */
  guidance_scale: number;
  steps: number;
  /** The first is the default; empty for a model that writes no score and takes none. */
  score_modes: ScoreMode[];
}

export const musicCapabilities = (id: string) =>
  getJson<{ data: { id: string; music?: MusicCapabilities }[] }>("v1/models").then(
    (reply) => reply.data.find((model) => model.id === id)?.music ?? null,
  );

export interface MusicRequest {
  model: string;
  /** The style. */
  prompt: string;
  lyrics: string;
  max_duration?: number;
  score_mode?: ScoreMode;
  score?: string;
  seed?: number;
  guidance_scale?: number;
  steps?: number;
}

/** How far a song is: it ends itself, so only the way to sound has a total. */
export type MusicProgress =
  | { stage: "writing"; seconds_written: number }
  | { stage: "rendering"; done: number; total: number };

export interface MusicReply {
  /** Base64. */
  audio: string;
  content_type: string;
  duration: number;
  finish_reason: "stop" | "length";
  score?: string | null;
}

/** Composes a song until done or failed; aborting `signal` closes the connection, which stops it on the server. */
export async function composeStream(
  request: MusicRequest,
  onProgress: (progress: MusicProgress) => void,
  signal?: AbortSignal,
): Promise<MusicReply> {
  let reply: MusicReply | undefined;
  let failed: string | undefined;
  await postEvents(
    "v1/audio/music/stream",
    request,
    (event, data) => {
      if (event === "progress") onProgress(data as MusicProgress);
      else if (event === "done") reply = data as MusicReply;
      else if (event === "error") {
        failed = (data as { error?: { message?: string } }).error?.message ?? "the song failed";
      }
    },
    signal,
  );
  if (failed) throw new Error(failed);
  if (!reply) throw new Error("the connection ended before the song did");
  return reply;
}

export interface SpeechRequest {
  model: string;
  input: string;
  voice?: string;
  speed?: number;
  language?: string;
  instructions?: string;
  seed?: number;
  /** A clip of the voice to clone, base64-encoded, and what it says. */
  reference_audio?: string;
  reference_text?: string;
}

export interface SpokenWord {
  word: string;
  /** The word's IPA; empty when the phonemizer couldn't place it. */
  ipa: string;
  start: number;
  end: number;
}

/** Speech for `input` as a WAV blob, with when each of its words is spoken. */
export async function speakTimed(
  request: SpeechRequest,
  signal?: AbortSignal,
): Promise<{ audio: Blob; duration: number; words: SpokenWord[] }> {
  const response = await authedFetch(url("v1/audio/speech"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...request, response_format: "wav", timestamps: true }),
    signal,
  });
  if (!response.ok) throw await failure(response);
  const reply: { audio: string; content_type: string; duration: number; words: SpokenWord[] } = await response.json();
  const bytes = Uint8Array.from(atob(reply.audio), (c) => c.charCodeAt(0));
  return { audio: new Blob([bytes], { type: "audio/wav" }), duration: reply.duration, words: reply.words };
}

export interface ImageOptions {
  width?: number;
  height?: number;
  steps?: number;
  guidance_scale?: number;
  seed?: number;
}

type ImageReply = { data: { b64_json?: string; url?: string }[] };

function imageSources(reply: ImageReply): string[] {
  return reply.data.map((image) => (image.b64_json ? `data:image/png;base64,${image.b64_json}` : (image.url ?? "")));
}

export async function generateImage(model: string, prompt: string, options: ImageOptions): Promise<string[]> {
  const reply = await postJson<ImageReply>("v1/images/generations", {
    model,
    prompt,
    response_format: "b64_json",
    ...options,
  });
  return imageSources(reply);
}

/** An edit of one reference image, or a new scene with several as subjects. */
export async function editImage(model: string, prompt: string, images: File[], options: ImageOptions): Promise<string[]> {
  const form = new FormData();
  form.append("model", model);
  form.append("prompt", prompt);
  form.append("response_format", "b64_json");
  for (const [key, value] of Object.entries(options)) {
    if (value != null) form.append(key, String(value));
  }
  for (const image of images) form.append("image", image);
  return imageSources(await postForm<ImageReply>("v1/images/edits", form));
}

/** One chat turn with an image, for reading a page region; the reply's text. */
export async function readImage(model: string, image: string, prompt: string, signal?: AbortSignal): Promise<string> {
  const reply = await postJson<{ choices: { message: { content: string | null } }[] }>("v1/chat/completions", {
    model,
    messages: [
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: image } },
          { type: "text", text: prompt },
        ],
      },
    ],
    max_tokens: 2048,
    temperature: 0,
  }, signal);
  return reply.choices[0]?.message.content?.trim() ?? "";
}
