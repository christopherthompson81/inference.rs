import type { DecisionAnswer, DecisionBox, DecisionCapabilities, QuestionType } from "./manager";
import { blobOf, jobDataUrl, jobFileUrl, keptExtension, pngOf, type Job, type JobFile } from "./jobs";
import { isNull, list, parse, record, text, word, write, type Json } from "./orderedJson";
import { hash } from "./voiceClip";

export const QUESTION_TYPES = [
  { id: "choice", label: "Choice", hint: "One of several options" },
  { id: "score", label: "Score", hint: "A level on an ordered scale" },
  { id: "noul", label: "Yes or no", hint: "Whether a statement holds" },
  { id: "number", label: "Number", hint: "A number read from the state, or estimated within a range" },
  { id: "text", label: "Text", hint: "A passage of the state" },
  { id: "date", label: "Date", hint: "A date read from the state" },
  { id: "box", label: "Box", hint: "Where something is in the picture" },
  { id: "boxes", label: "Boxes", hint: "Every instance of something in the picture" },
] as const satisfies { id: QuestionType; label: string; hint: string }[];

export const SCORE_READOUTS = ["median", "mean", "argmax"] as const;
export type ScoreReadout = (typeof SCORE_READOUTS)[number];

/** A value of a request that is mostly text; `json` marks one holding another JSON value, as its source. */
export interface Part {
  text: string;
  json?: boolean;
}

export interface Option {
  name: string;
  description: Part;
}

/** One question of the form, with the fields of every type, so changing the type and back loses nothing. */
export interface Question {
  /** Tells the form's questions apart; `id` is the user's to edit. */
  key: number;
  id: string;
  type: QuestionType;
  instructions: Part;
  options: Option[];
  multiple: boolean;
  levels: Part[];
  /** What yes and no mean, for a `noul` */
  yes: Part;
  no: Part;
  /** Estimate a `number` between `low` and `high` rather than read it from the state */
  estimate: boolean;
  low: number | null;
  high: number | null;
  step: number | null;
  unit: string;
  max: number | null;
}

/** The options that hold for a whole request; null leaves the model's own. */
export interface RequestOptions {
  score_readout: ScoreReadout | null;
  abstain_below: number | null;
  set_size: number | null;
}

/** A picture or an audio clip of the state. */
export interface Media {
  id: string;
  name: string;
  kind: "image" | "audio";
  /** Its name among a job's files */
  file: string;
  /** What the page shows it from: the data URL, or the job's file */
  url: string;
  /** The data URL a request sends; null until read back from the job */
  data: string | null;
}

export interface DecisionForm {
  state: Part;
  media: Media[];
  questions: Question[];
  options: RequestOptions;
}

let keys = 0;
const part = (value = ""): Part => ({ text: value });

export function newQuestion(type: QuestionType, id: string): Question {
  return {
    key: ++keys,
    id,
    type,
    instructions: part(),
    options: [
      { name: "", description: part() },
      { name: "", description: part() },
    ],
    multiple: false,
    levels: [part(), part()],
    yes: part(),
    no: part(),
    estimate: false,
    low: 0,
    high: 10,
    step: 1,
    unit: "",
    max: null,
  };
}

export const defaultOptions = (): RequestOptions => ({ score_readout: null, abstain_below: null, set_size: null });

export const emptyForm = (): DecisionForm => ({
  state: part(),
  media: [],
  questions: [newQuestion("choice", "question_1")],
  options: defaultOptions(),
});

export function sampleForm(): DecisionForm {
  const names = (values: string[]) => values.map((name) => ({ name, description: part() }));
  return {
    state: part("Customer message: I was charged twice for my order last week and nobody has replied."),
    media: [],
    questions: [
      {
        ...newQuestion("choice", "route"),
        instructions: part("Which team should handle this?"),
        options: names(["billing", "shipping", "technical"]),
      },
      { ...newQuestion("noul", "angry"), instructions: part("Is the customer angry?") },
      {
        ...newQuestion("score", "urgency"),
        instructions: part("How urgent is this?"),
        levels: ["can wait", "this week", "today", "right now"].map(part),
      },
    ],
    options: defaultOptions(),
  };
}

/** An id no question of the form has. */
export function freeId(questions: Question[]): string {
  const taken = new Set(questions.map((question) => question.id));
  let n = questions.length + 1;
  while (taken.has(`question_${n}`)) n++;
  return `question_${n}`;
}

const isJson = (source: string): boolean => {
  try {
    JSON.parse(source);
    return true;
  } catch {
    return false;
  }
};

const named = (options: Option[]) => options.filter((option) => option.name !== "");
const doubled = (names: string[]) => names.find((name, i) => names.indexOf(name) !== i);

/** Why `question` cannot be written as a request, or that the model does not answer it; the rest the server checks. */
export function problem(question: Question, questions: Question[], takes: DecisionCapabilities | null): string {
  if (question.id === "") return "Give the question a name";
  if (questions.some((other) => other.key !== question.key && other.id === question.id)) {
    return `Two questions are named ${question.id}`;
  }
  if (takes && !takes.types.includes(question.type)) return "The loaded model does not answer this type of question";
  const parts = [question.instructions];
  if (question.type === "choice") {
    const options = named(question.options);
    if (options.length === 0) return "Give at least one option";
    const twice = doubled(options.map((option) => option.name));
    if (twice !== undefined) return `Two options are named ${twice}`;
    parts.push(...options.map((option) => option.description));
  } else if (question.type === "score") {
    parts.push(...question.levels);
  } else if (question.type === "noul") {
    parts.push(question.yes, question.no);
  } else if (question.type === "number" && question.estimate && (question.low == null || question.high == null)) {
    return "Give the lowest and the highest value";
  }
  const broken = parts.find((value) => value.json && !isJson(value.text));
  return broken ? `This is not valid JSON: ${broken.text.slice(0, 40)}` : "";
}

export function stateProblem(state: Part): string {
  if (!state.json) return "";
  try {
    JSON.parse(state.text);
    return "";
  } catch (e) {
    return `The state is not valid JSON: ${e instanceof Error ? e.message : String(e)}`;
  }
}

const valueOf = (value: Part): Json => (value.json ? parse(value.text) : text(value.text));
const described = (value: Part): Json => (value.text === "" ? word(null) : valueOf(value));

function questionJson(question: Question, takes: DecisionCapabilities | null): Json {
  const fields: [string, Json][] = [
    ["type", text(question.type)],
    ["instructions", valueOf(question.instructions)],
  ];
  switch (question.type) {
    case "choice":
      fields.push(["criteria", record(named(question.options).map((o) => [o.name, described(o.description)]))]);
      if (question.multiple && takes?.multiple !== false) fields.push(["multiple", word(true)]);
      break;
    case "score":
      fields.push(["criteria", list(question.levels.map(valueOf))]);
      break;
    case "noul": {
      const sides: [string, Part][] = [
        ["true", question.yes],
        ["false", question.no],
      ];
      const given = sides.filter(([, side]) => side.text !== "");
      if (given.length > 0) fields.push(["criteria", record(given.map(([key, side]) => [key, valueOf(side)]))]);
      break;
    }
    case "number":
      if (question.estimate) {
        fields.push(["range", list([word(question.low), word(question.high)])]);
        if (question.step != null) fields.push(["step", word(question.step)]);
      }
      if (question.unit !== "") fields.push(["unit", text(question.unit)]);
      break;
    case "boxes":
      if (question.max != null) fields.push(["max", word(question.max)]);
  }
  return record(fields);
}

/** The request's body. `mediaUrl` gives each attached picture's or clip's text, so a preview can leave its bytes out.
 * Throws where a part marked as JSON is not. */
export function requestText(
  model: string,
  form: DecisionForm,
  takes: DecisionCapabilities | null,
  mediaUrl: (media: Media) => string,
): string {
  const fields: [string, Json][] = [
    ["model", text(model)],
    ["state", valueOf(form.state)],
  ];
  if (form.media.length > 0) fields.push(["files", list(form.media.map((media) => text(mediaUrl(media))))]);
  fields.push(["questions", record(form.questions.map((question) => [question.id, questionJson(question, takes)]))]);
  for (const name of ["score_readout", "abstain_below", "set_size"] as const) {
    const value = form.options[name];
    if (value == null || takes?.[name] === false) continue;
    fields.push([name, typeof value === "string" ? text(value) : word(value)]);
  }
  return write(record(fields));
}

/** What an answer depends on beside its own question; an answer whose context or question changed is out of date. */
export const contextKey = (form: DecisionForm): string =>
  JSON.stringify([form.state.json ?? false, form.state.text, form.media.map((media) => media.id), form.options]);

/** Its name and all it asks, as one string. */
export function questionKey(question: Question): string {
  try {
    return `${question.id}\n${write(questionJson(question, null))}`;
  } catch {
    return "";
  }
}

/** A picture or clip a chat message of the state holds. */
export interface StateMedia {
  name: string;
  kind: Media["kind"];
  /** Its data URL */
  url: string;
}

const valueAt = (value: Json | undefined, name: string): Json | undefined =>
  value?.kind === "object" ? value.entries.find(([key]) => key === name)?.[1] : undefined;
const withField = (value: Json, name: string, field: Json): Json =>
  value.kind === "object" ? record(value.entries.map(([key, old]) => [key, key === name ? field : old])) : value;
const stringAt = (value: Json | undefined, name: string): string | undefined => {
  const found = valueAt(value, name);
  return found?.kind === "string" ? found.value : undefined;
};

/** The data URL of a message's part: undefined for a part the server leaves in the state, null for one it refuses. */
function partUrl(value: Json): string | null | undefined {
  const type = stringAt(value, "type");
  if (type === "image_url") {
    const image = valueAt(value, "image_url");
    if (!image) return undefined;
    const url = image.kind === "string" ? image.value : stringAt(image, "url");
    return url?.startsWith("data:") ? url : null;
  }
  if (type === "input_audio") {
    const audio = valueAt(value, "input_audio");
    if (!audio) return undefined;
    const data = stringAt(audio, "data");
    return data === undefined ? null : `data:audio/${stringAt(audio, "format") ?? "wav"};base64,${data}`;
  }
  return undefined;
}

/** What the server takes out of chat messages, or an object's `messages`, and the state it leaves (`collect_media`). */
function chatState(state: Json): { media: StateMedia[]; rest: Json } {
  const wrapped = valueAt(state, "messages");
  const messages = wrapped?.kind === "array" ? wrapped : state;
  const media: StateMedia[] = [];
  if (messages.kind !== "array") return { media, rest: state };
  const kept = messages.items.map((message, i) => {
    const content = valueAt(message, "content");
    if (content?.kind !== "array") return message;
    const parts = content.items.filter((item) => {
      const url = partUrl(item);
      if (url) {
        const kind = url.startsWith("data:audio/") ? "audio" : "image";
        media.push({ name: `${kind === "image" ? "picture" : "clip"} in message ${i + 1}`, kind, url });
      }
      return url === undefined;
    });
    return withField(message, "content", list(parts));
  });
  const rest = messages === state ? list(kept) : withField(state, "messages", list(kept));
  return { media, rest };
}

/** The pictures and clips in the state's chat messages, in the order the server reads them, which is after the
 * attached ones. Those in a state sent as text are found too, though a model is not shown them. */
export function stateMedia(state: Part): StateMedia[] {
  if (!/^\s*[[{]/.test(state.text)) return [];
  try {
    return chatState(parse(state.text)).media;
  } catch {
    return [];
  }
}

const BASE64 = /^data:[^,]*;base64,/;
const bytesOf = (url: string) => (BASE64.test(url) ? url.slice(url.indexOf(",") + 1) : "");
const sizeOf = (base64: string) => `${Math.ceil((base64.length * 3) / 4 / 1024)} KB`;

/** The request with its pictures and clips named instead of written out, which would drown the rest. */
export function previewText(model: string, form: DecisionForm, takes: DecisionCapabilities | null): string {
  const attached = (media: Media) =>
    `data:${media.kind}/...;base64,<${media.name}${media.data ? `, ${sizeOf(media.data)}` : ""}>`;
  return stateMedia(form.state).reduce((request, { name, url }) => {
    const bytes = bytesOf(url);
    return bytes ? request.replaceAll(bytes, `<${name}, ${sizeOf(bytes)}>`) : request;
  }, requestText(model, form, takes, attached));
}

const heldAs = (file: string) => `<${file}>`;

/** The state as a job keeps it: its chat messages' pictures and clips as files, `<name>` in place of their bytes. One
 * that would not come back as it is written stays in the text. */
export async function heldState(state: Part): Promise<{ text: string; files: JobFile[] }> {
  let whole = state.text;
  const files = new Map<string, JobFile>();
  for (const { kind, url } of stateMedia(state)) {
    const bytes = bytesOf(url);
    if (!bytes) continue;
    try {
      const blob = await blobOf(url);
      const extension = keptExtension(blob, kind);
      if (!extension || (await dataUrl(blob)).split(",", 2)[1] !== bytes) continue;
      const name = `state-${hash(bytes)}-${blob.size}.${extension}`;
      if (state.text.includes(heldAs(name))) continue;
      whole = whole.replaceAll(bytes, heldAs(name));
      files.set(name, { name, blob });
    } catch {
      // not base64: the server refused it too, or never read it
    }
  }
  return { text: whole, files: [...files.values()] };
}

/** A kept state's text with its files' bytes back in it. */
export async function wholeState(held: string, files: string[], job: Job): Promise<string> {
  const bytes = await Promise.all(files.map(async (file) => (await jobDataUrl(job, file)).split(",", 2)[1] ?? ""));
  return files.reduce((whole, file, i) => whole.replaceAll(heldAs(file), bytes[i]), held);
}

/** The state as the model read it, which spans count in: without its chat messages' pictures and clips. */
export function stateText(state: Part): string {
  return state.json ? write(chatState(parse(state.text)).rest) : state.text;
}

const partOf = (value: Json | undefined): Part => {
  if (isNull(value)) return part();
  return value!.kind === "string" ? part(value!.value) : { text: write(value!), json: true };
};

function fieldsOf(value: Json, what: string, known: string[]): Map<string, Json> {
  if (value.kind !== "object") throw new Error(`${what} must be an object`);
  const stranger = value.entries.find(([key]) => !known.includes(key));
  if (stranger) throw new Error(`${what} has \`${stranger[0]}\`, which the form has no place for`);
  return new Map(value.entries);
}

function numberOf(value: Json | undefined, what: string): number | null {
  if (isNull(value)) return null;
  const number = value!.kind === "word" ? Number(value!.text) : NaN;
  if (!Number.isFinite(number)) throw new Error(`${what} must be a number`);
  return number;
}

function stringOf(value: Json | undefined, what: string): string | null {
  if (isNull(value)) return null;
  if (value!.kind !== "string") throw new Error(`${what} must be text`);
  return value!.value;
}

const QUESTION_FIELDS = ["type", "instructions", "criteria", "multiple", "range", "step", "unit", "max"];
const REQUEST_FIELDS = ["model", "state", "questions", "files", "images", "assets", "score_readout", "abstain_below", "set_size"];

function questionOf(id: string, value: Json): Question {
  const what = `question \`${id}\``;
  const fields = fieldsOf(value, what, QUESTION_FIELDS);
  // a request may leave out a choice's type
  const type = stringOf(fields.get("type"), `${what}: \`type\``) ?? "choice";
  if (!QUESTION_TYPES.some((known) => known.id === type)) throw new Error(`${what}: there is no type \`${type}\``);
  const question = newQuestion(type as QuestionType, id);
  question.instructions = partOf(fields.get("instructions"));
  const criteria = fields.get("criteria");
  if (!isNull(criteria)) {
    if (type === "choice" && criteria!.kind === "object") {
      question.options = criteria!.entries.map(([name, description]) => ({ name, description: partOf(description) }));
    } else if (type === "score" && criteria!.kind === "array") {
      question.levels = criteria!.items.map(partOf);
    } else if (type === "noul" && criteria!.kind === "object") {
      const sides = fieldsOf(criteria!, `${what}: \`criteria\``, ["true", "false"]);
      question.yes = partOf(sides.get("true"));
      question.no = partOf(sides.get("false"));
    } else {
      throw new Error(`${what}: these \`criteria\` do not fit a ${type}`);
    }
  }
  const multiple = fields.get("multiple");
  question.multiple = multiple?.kind === "word" && multiple.text === "true";
  const range = fields.get("range");
  question.estimate = !isNull(range);
  if (question.estimate) {
    if (range!.kind !== "array" || range!.items.length !== 2) throw new Error(`${what}: \`range\` must be two numbers`);
    [question.low, question.high] = range!.items.map((edge) => numberOf(edge, `${what}: \`range\``));
    question.step = numberOf(fields.get("step"), `${what}: \`step\``);
  }
  question.unit = stringOf(fields.get("unit"), `${what}: \`unit\``) ?? "";
  question.max = numberOf(fields.get("max"), `${what}: \`max\``);
  return question;
}

/** The form a pasted request fills; its model is left to the tab's slot. */
export async function formOf(source: string): Promise<DecisionForm> {
  const fields = fieldsOf(parse(source), "the request", REQUEST_FIELDS);
  const asked = fields.get("questions");
  if (asked?.kind !== "object") throw new Error("the request needs `questions`, an object of them by name");
  const assets = fields.get("assets");
  if (!isNull(assets) && !(assets!.kind === "object" && assets!.entries.length === 0)) {
    throw new Error("the form has no place for `assets`");
  }
  const media: Media[] = [];
  for (const name of ["files", "images"]) {
    const given = fields.get(name);
    if (isNull(given)) continue;
    if (given!.kind !== "array") throw new Error(`\`${name}\` must be a list`);
    for (const item of given!.items) {
      if (item.kind !== "string" || !item.value.startsWith("data:")) throw new Error(`\`${name}\` must hold data URLs`);
      media.push(await mediaOf(await blobOf(item.value)));
    }
  }
  const readout = stringOf(fields.get("score_readout"), "`score_readout`");
  if (readout != null && !SCORE_READOUTS.includes(readout as ScoreReadout)) {
    throw new Error(`\`score_readout\` is one of ${SCORE_READOUTS.join(", ")}`);
  }
  const state = fields.get("state");
  return {
    // a null state is not an empty text
    state: isNull(state) ? { text: "null", json: true } : partOf(state),
    media,
    questions: asked.entries.map(([id, question]) => questionOf(id, question)),
    options: {
      score_readout: readout as ScoreReadout | null,
      abstain_below: numberOf(fields.get("abstain_below"), "`abstain_below`"),
      set_size: numberOf(fields.get("set_size"), "`set_size`"),
    },
  };
}

function dataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

/** `file` as a picture or clip of the state, in a type the history keeps. */
export async function mediaOf(file: Blob & { name?: string }): Promise<Media> {
  const named = file.name ?? "";
  let extension = keptExtension(file, "audio");
  const kind = extension && !file.type.startsWith("image/") ? "audio" : "image";
  let blob: Blob = file;
  if (kind === "image") {
    extension = keptExtension(file, "image");
    if (!extension) {
      if (!file.type.startsWith("image/")) throw new Error(`${named || "This file"} is neither a picture nor an audio file the server reads`);
      blob = await pngOf(file);
      extension = "png";
    }
  }
  const data = (await dataUrl(blob)).split(",", 2)[1];
  if (!data) throw new Error(`${named || "The file"} is empty`);
  const url = `data:${kind}/${extension === "jpg" ? "jpeg" : extension};base64,${data}`;
  const id = `${hash(data)}-${blob.size}`;
  return { id, name: named || (kind === "image" ? "picture" : "clip"), kind, file: `media-${id}.${extension}`, url, data: url };
}

export type KeptMedia = Pick<Media, "id" | "name" | "kind" | "file">;

/** A job's media, their bytes left on the server until `withBytes`. */
export const keptMedia = (job: Job, media: KeptMedia[]): Media[] =>
  media
    .filter((entry) => job.files.includes(entry.file))
    .map((entry) => ({ ...entry, url: jobFileUrl(job, entry.file), data: null }));

export async function withBytes(media: Media, job: Job | undefined): Promise<Media> {
  if (media.data !== null) return media;
  if (!job) throw new Error(`${media.name} is no longer kept; choose it again`);
  const data = (await jobDataUrl(job, media.file)).split(",", 2)[1] ?? "";
  const extension = media.file.split(".").pop()!;
  return { ...media, data: `data:${media.kind}/${extension === "jpg" ? "jpeg" : extension};base64,${data}` };
}

/** A question's form given new keys, as a job's questions come back. */
export const reopened = (questions: Question[]): Question[] => questions.map((question) => ({ ...question, key: ++keys }));

/** A stretch of the state, and the questions whose answers it is part of. */
export interface Stretch {
  text: string;
  questions: number[];
}

/** Where `answer` is in `state`, in characters; null when it has no passage, or it is not where the span says. */
function passage(state: string[], json: boolean, answer: DecisionAnswer | undefined): [number, number] | null {
  if (!answer || !("span" in answer) || !answer.span || answer.text == null) return null;
  const holds = ([start, end]: [number, number]) => {
    const written = state.slice(start, end).join("");
    if (written === answer.text) return true;
    try {
      return json && JSON.parse(`"${written}"`) === answer.text;
    } catch {
      return false;
    }
  };
  if (holds(answer.span)) return answer.span;
  // the server may write a state's numbers in another way, which moves what comes after them
  const whole = state.join("");
  const sought = json ? JSON.stringify(answer.text).slice(1, -1) : answer.text;
  const at = whole.indexOf(sought);
  if (at < 0 || whole.indexOf(sought, at + 1) >= 0) return null;
  const start = Array.from(whole.slice(0, at)).length;
  return [start, start + Array.from(sought).length];
}

/** `state` cut where the answers' passages start and end; answers in the questions' order. */
export function stretches(state: Part, answers: (DecisionAnswer | undefined)[]): Stretch[] {
  const characters = Array.from(stateText(state));
  const passages = answers.map((answer) => passage(characters, state.json ?? false, answer));
  const edges = new Set([0, characters.length, ...passages.flatMap((found) => found ?? [])]);
  const cuts = [...edges].sort((a, b) => a - b);
  return cuts.slice(1).map((end, i) => ({
    text: characters.slice(cuts[i], end).join(""),
    questions: passages.flatMap((found, q) => (found && found[0] <= cuts[i] && end <= found[1] ? [q] : [])),
  }));
}

/** The boxes an answer found. */
export function boxesOf(answer: DecisionAnswer | undefined): { box: DecisionBox; confidence: number }[] {
  if (answer?.type === "box") return answer.box ? [{ box: answer.box, confidence: answer.confidence }] : [];
  return answer?.type === "boxes" ? answer.boxes : [];
}

// told apart on light and dark, and over pictures
const COLORS = ["#2563eb", "#ea580c", "#16a34a", "#db2777", "#9333ea", "#0891b2", "#ca8a04", "#dc2626"];
/** The color a question's passages and boxes are drawn in. */
export const colorOf = (index: number) => COLORS[index % COLORS.length];

const SHOWN_SHARE = 0.0005;
export const percent = (share: number) => `${(100 * share).toFixed(share >= SHOWN_SHARE && share < 0.1 ? 1 : 0)}%`;
