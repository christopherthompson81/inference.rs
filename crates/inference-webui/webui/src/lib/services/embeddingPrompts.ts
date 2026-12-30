import type { EmbeddingCapabilities } from "./manager";

/** What goes before a text; `task` instead names a task adapter, whose instruction the server adds itself. */
export interface Side {
  prefix: string;
  task?: string;
}

/** One way to use a model: what it expects before a query and before an item. */
export interface PromptUse {
  label: string;
  query: Side;
  item: Side;
}

export interface PromptFamily {
  name: string;
  /** The names its models go by: a repository, folder or file */
  match: RegExp;
  /** The model card that documents the prompts */
  source: string;
  uses: PromptUse[];
}

const both = (label: string, prefix: string): PromptUse => ({ label, query: { prefix }, item: { prefix } });
const pair = (label: string, query: string, item: string): PromptUse => ({ label, query: { prefix: query }, item: { prefix: item } });
const tasks = (label: string, query: string, item = query): PromptUse => ({
  label,
  query: { prefix: "", task: query },
  item: { prefix: "", task: item },
});
const card = (repo: string) => `https://huggingface.co/${repo}`;

const WEB_SEARCH = "Given a web search query, retrieve relevant passages that answer the query";
const GEMMA_ITEM = "title: none | text: ";
const gemma = (task: string) => `task: ${task} | query: `;

// copied from each model's card, or the `prompts` of its config_sentence_transformers.json, not worked out here; the
// first family whose `match` fits is taken, so a name that holds another's comes first
export const PROMPT_FAMILIES: PromptFamily[] = [
  {
    name: "EmbeddingGemma",
    match: /embeddinggemma/i,
    source: card("google/embeddinggemma-2"),
    uses: [
      pair("Search", gemma("search result"), GEMMA_ITEM),
      pair("Question answering", gemma("question answering"), GEMMA_ITEM),
      pair("Fact checking", gemma("fact checking"), GEMMA_ITEM),
      pair("Code search", gemma("code retrieval"), GEMMA_ITEM),
      both("Similarity", gemma("sentence similarity")),
      both("Clustering", gemma("clustering")),
      both("Classification", gemma("classification")),
    ],
  },
  {
    name: "Qwen3-Embedding",
    match: /qwen3-embedding/i,
    source: card("Qwen/Qwen3-Embedding-0.6B"),
    uses: [pair("Search", `Instruct: ${WEB_SEARCH}\nQuery:`, "")],
  },
  {
    name: "Multilingual E5 instruct",
    match: /multilingual-e5-large-instruct/i,
    source: card("intfloat/multilingual-e5-large-instruct"),
    uses: [pair("Search", `Instruct: ${WEB_SEARCH}\nQuery: `, "")],
  },
  {
    name: "Multilingual E5",
    match: /multilingual-e5-(small|base|large)/i,
    source: card("intfloat/multilingual-e5-small"),
    uses: [pair("Search", "query: ", "passage: "), both("Similarity", "query: ")],
  },
  {
    name: "Nomic Embed",
    match: /nomic-embed-text-v(1|2-moe)/i,
    source: card("nomic-ai/nomic-embed-text-v1.5"),
    uses: [
      pair("Search", "search_query: ", "search_document: "),
      both("Clustering", "clustering: "),
      both("Classification", "classification: "),
    ],
  },
  {
    name: "BGE English",
    match: /bge-(small|base|large)-en/i,
    source: card("BAAI/bge-small-en-v1.5"),
    uses: [pair("Search", "Represent this sentence for searching relevant passages: ", "")],
  },
  {
    name: "LFM2.5-Embedding",
    match: /lfm2\.5-embedding/i,
    source: card("LiquidAI/LFM2.5-Embedding-350M"),
    uses: [pair("Search", "query: ", "document: ")],
  },
  {
    name: "Llama Embed Nemotron 8B",
    match: /llama-embed-nemotron-8b/i,
    source: card("nvidia/llama-embed-nemotron-8b"),
    uses: [pair("Search", "Instruct: Given a question, retrieve passages that answer the question\nQuery: ", "")],
  },
  {
    name: "Llama Nemotron Embed 1B",
    match: /llama-nemotron-embed-1b-v2/i,
    source: card("nvidia/llama-nemotron-embed-1b-v2"),
    uses: [pair("Search", "query: ", "passage: ")],
  },
  {
    name: "Jina v5 retrieval",
    match: /jina-embeddings-v5-text-(small|nano)-retrieval|v5-(small|nano)-retrieval/i,
    source: card("jinaai/jina-embeddings-v5-text-small-retrieval"),
    uses: [pair("Search", "Query: ", "Document: ")],
  },
  {
    name: "Jina v5",
    match: /jina-embeddings-v5-text-(small|nano)$/im,
    source: card("jinaai/jina-embeddings-v5-text-small"),
    uses: [
      tasks("Search", "retrieval.query", "retrieval.passage"),
      tasks("Similarity", "text-matching"),
      tasks("Clustering", "clustering"),
      tasks("Classification", "classification"),
    ],
  },
  {
    name: "Jina v3",
    match: /jina-embeddings-v3/i,
    source: card("jinaai/jina-embeddings-v3"),
    uses: [
      tasks("Search", "retrieval.query", "retrieval.passage"),
      tasks("Similarity", "text-matching"),
      tasks("Clustering", "separation"),
      tasks("Classification", "classification"),
    ],
  },
];

/** The family a model belongs to by the names it goes by. */
export const familyOf = (names: string[]): PromptFamily | undefined => {
  const known = names.join("\n");
  return PROMPT_FAMILIES.find((family) => family.match.test(known));
};

export const NO_PROMPT: PromptUse = { label: "Nothing added", query: { prefix: "" }, item: { prefix: "" } };

/** What a model's own settings offer to put before a text, and the use its plainly named ones make. */
export interface OwnPrompts {
  choices: { name: string; /** Its other names */ also: string[]; side: Side }[];
  /** Null when no name says which side it is for */
  use: PromptUse | null;
}

// the words left of a name such as `search_query` or `retrieval.passage` once the ones for searching are taken out
const SEARCHING = ["search", "retrieval"];
const QUERY_NAMES = ["query", "queries"];
const ITEM_NAMES = ["document", "documents", "passage", "passages", "corpus"];

function sideNamed(names: string[]): (name: string) => boolean {
  return (name) => {
    const words = name.toLowerCase().split(/[^a-z0-9]+/).filter((word) => word !== "" && !SEARCHING.includes(word));
    return words.length === 1 && names.includes(words[0]);
  };
}

const sameSide = (a: Side, b: Side): boolean => a.prefix === b.prefix && (a.task ?? "") === (b.task ?? "");
const forQuery = sideNamed(QUERY_NAMES);
const forItem = sideNamed(ITEM_NAMES);

/** The prompts and tasks the loaded model lists itself; null when it lists none, or only empty ones. */
export function ownPrompts({ prompts, tasks }: EmbeddingCapabilities): OwnPrompts | null {
  // a prompt that shares a task's name is the one the server adds for the task, which would then go in twice
  const named = [
    ...tasks.map((task) => ({ name: task, side: { prefix: "", task } })),
    ...Object.entries(prompts)
      .filter(([name, prefix]) => prefix !== "" && !tasks.includes(name))
      .map(([name, prefix]) => ({ name, side: { prefix } })),
  ];
  if (named.length === 0) return null;
  const query = named.find(({ name }) => forQuery(name));
  const item = named.find(({ name }) => forItem(name));
  // EmbeddingGemma 2 lists each of its prompts under several names; the plainest one speaks for them
  const plain = ({ name }: { name: string }) => (forQuery(name) || forItem(name) ? 0 : 1);
  const choices: OwnPrompts["choices"] = [];
  for (const { name, side } of named.sort((a, b) => plain(a) - plain(b))) {
    const same = choices.find((choice) => sameSide(choice.side, side));
    if (same) same.also.push(name);
    else choices.push({ name, also: [], side });
  }
  const nothing: Side = { prefix: "" };
  const use = query || item ? { label: "Search", query: query?.side ?? nothing, item: item?.side ?? nothing } : null;
  return { choices, use };
}

/** The name of the model's own prompt a side puts in, if it is one of them. */
export const nameOfSide = (own: OwnPrompts, side: Side): string | undefined =>
  own.choices.find((choice) => sameSide(choice.side, side))?.name;
