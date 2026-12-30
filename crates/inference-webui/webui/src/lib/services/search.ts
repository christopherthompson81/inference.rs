import type { EmbeddingDimensions, EmbeddingPart } from "./manager";
import type { PromptUse, Side } from "./embeddingPrompts";
import { keptExtension } from "./jobs";
import type { Media } from "./media";
import { csvField } from "./transcriptExport";

/** One thing to search among: a text, a picture or clip, or both, which then have one vector. */
export interface Item {
  /** Tells the form's items apart */
  key: number;
  text: string;
  /** Goes before the text where the prompt has a place for it */
  title: string;
  media: Media | null;
}

let keys = 0;
export const newItem = (text: string, media: Media | null = null, title = ""): Item => ({ key: ++keys, text, title, media });
/** A job's items given new keys. */
export const reopenedItems = (items: Omit<Item, "key">[]): Item[] => items.map((item) => newItem(item.text, item.media, item.title));

type Written = Pick<Item, "text" | "title">;
type Input = Pick<Item, "text" | "title" | "media">;

// EmbeddingGemma's document prompt, `title: none | text: `
const TITLE_SLOT = /\btitle: none(?= \|)/;
export const takesTitle = (side: Side): boolean => TITLE_SLOT.test(side.prefix);

/** The title an item is sent with, empty for none. */
export const titleSent = ({ text, title }: Written, side: Side): string => (text !== "" && takesTitle(side) ? title.trim() : "");

function prefixOf(item: Written, side: Side): string {
  const title = titleSent(item, side);
  return title === "" ? side.prefix : side.prefix.replace(TITLE_SLOT, () => `title: ${title}`);
}

export const SPLITS = [
  { id: "lines", label: "Each line an item" },
  { id: "paragraphs", label: "Each paragraph an item" },
  { id: "whole", label: "The whole text one item" },
] as const;
export type Split = (typeof SPLITS)[number]["id"];

export function split(text: string, how: Split): string[] {
  const pieces = how === "lines" ? text.split(/\r?\n/) : how === "paragraphs" ? text.split(/\r?\n[^\S\n]*\r?\n/) : [text];
  return pieces.map((piece) => piece.trim()).filter((piece) => piece !== "");
}

function textIn(value: unknown, name: string): Written {
  if (typeof value === "string") return { text: value, title: "" };
  const { text, title } = (value ?? {}) as { text?: unknown; title?: unknown };
  if (typeof text === "string") return { text, title: typeof title === "string" ? title.replace(/\s+/g, " ").trim() : "" };
  throw new Error(`${name} must hold a list of texts, or of objects with a \`text\``);
}

/** The texts of a file, with their titles: a JSON or JSON Lines list as it is, anything else split as pasted text is. */
export function textsOf(content: string, name: string, how: Split): Written[] {
  if (content.includes("\0")) throw new Error(`${name} is not a text file`);
  const body = content.replace(/^\ufeff/, "");
  if (/\.jsonl$/i.test(name)) return split(body, "lines").map((line) => textIn(JSON.parse(line), name));
  if (!/\.json$/i.test(name)) return split(body, how).map((text) => ({ text, title: "" }));
  const list: unknown = JSON.parse(body);
  if (!Array.isArray(list)) throw new Error(`${name} must hold a list of texts, or of objects with a \`text\``);
  return list.map((entry) => textIn(entry, name));
}

export const isMedia = (file: File): boolean =>
  file.type.startsWith("image/") || keptExtension(file, "image") !== null || keptExtension(file, "audio") !== null;

/** An item as an embeddings request takes it. The prefix goes before a text only: a picture or clip alone has none. */
export function inputOf({ media, ...item }: Input, side: Side): string | EmbeddingPart[] {
  const written = prefixOf(item, side) + item.text;
  if (!media) return written;
  const url = media.data!;
  const part: EmbeddingPart = media.kind === "image" ? { type: "image_url", image_url: { url } } : { type: "audio_url", audio_url: { url } };
  return item.text === "" ? [part] : [{ type: "text", text: written }, part];
}

export const fullSize = (sizes: EmbeddingDimensions): number => (sizes.type === "list" ? Math.max(...sizes.sizes) : sizes.max);
export const takesSize = (sizes: EmbeddingDimensions, size: number): boolean =>
  sizes.type === "list" ? sizes.sizes.includes(size) : Number.isInteger(size) && size >= sizes.min && size <= sizes.max;

/** How a side's inputs are embedded. */
export interface Embedding {
  side: Side;
  truncate: boolean;
  /** Null for the full size, which is not asked for */
  size: number | null;
}

/** What an item's vector depends on, as one string. */
export const inputKey = ({ media, ...item }: Input, { side, truncate, size }: Embedding): string =>
  JSON.stringify([item.text === "" && media ? "" : prefixOf(item, side), side.task ?? "", item.text, media?.id ?? "", truncate, size]);

/** The cosine similarity of every two of `vectors`. */
export function similarities(vectors: number[][]): number[][] {
  const lengths = vectors.map((vector) => Math.hypot(...vector));
  return vectors.map((a, i) => vectors.map((b, j) => cosine(a, b, lengths[i] * lengths[j])));
}

function cosine(a: number[], b: number[], lengths: number): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return lengths === 0 ? 0 : sum / lengths;
}

/** The cosine similarity of `query` to each of `vectors`. */
export function scoresOf(query: number[], vectors: number[][]): number[] {
  const length = Math.hypot(...query);
  return vectors.map((vector) => cosine(query, vector, length * Math.hypot(...vector)));
}

/** The indexes of the scored items, the best first. */
export const ranked = (scores: (number | null)[]): number[] =>
  scores.flatMap((score, i) => (score === null ? [] : [i])).sort((a, b) => scores[b]! - scores[a]!);

/** What a set of vectors was made from. */
export interface Vectors {
  model: string;
  dimensions: number;
  prompt: PromptUse;
  query: { text: string; vector: number[] } | null;
  /** Each with the title it was sent with */
  items: { text: string; title: string; media: string | null; vector: number[] }[];
}

const DIGITS = 9; // an f32 written with this many reads back the same
const written = (value: number) => String(Number(value.toPrecision(DIGITS)));

export function vectorsJson({ model, dimensions, prompt, query, items }: Vectors): string {
  const vector = (values: number[]) => values.map((value) => Number(written(value)));
  const row = (entry: object) => `    ${JSON.stringify(entry)}`;
  const side = ({ prefix, task }: Side) => ({ prefix, ...(task ? { task } : {}) });
  const asked = query ? JSON.stringify({ text: query.text, embedding: vector(query.vector) }) : "null";
  const rows = items.map((item) => row({ ...(item.title ? { title: item.title } : {}), text: item.text, ...(item.media ? { media: item.media } : {}), embedding: vector(item.vector) }));
  return `{
  "model": ${JSON.stringify(model)},
  "dimensions": ${dimensions},
  "query_prompt": ${JSON.stringify(side(prompt.query))},
  "item_prompt": ${JSON.stringify(side(prompt.item))},
  "query": ${asked},
  "items": [\n${rows.join(",\n")}\n  ]
}
`;
}

/** A row for the query, if there is one, and for each item, with a column for each dimension, and for titles if any. */
export function vectorsCsv({ query, items }: Vectors): string {
  const width = items[0]?.vector.length ?? query?.vector.length ?? 0;
  const titled = items.some((item) => item.title !== "");
  const row = (kind: string, title: string, text: string, media: string | null, vector: number[]) =>
    [kind, ...(titled ? [csvField(title)] : []), csvField(text), csvField(media ?? ""), ...vector.map(written)].join(",");
  return `${[
    ["kind", ...(titled ? ["title"] : []), "text", "media", ...Array.from({ length: width }, (_, i) => String(i))].join(","),
    ...(query ? [row("query", "", query.text, null, query.vector)] : []),
    ...items.map((item) => row("item", item.title, item.text, item.media, item.vector)),
  ].join("\n")}\n`;
}
