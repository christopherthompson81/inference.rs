/** JSON with its objects' order and its numbers' spelling kept, which `JSON.parse` loses: it moves keys such as `"2"`
 * to the front and reads `1.0` as `1`, while a decision model reads the options and the state as they are written. */
export type Json =
  | { kind: "object"; entries: [string, Json][] }
  | { kind: "array"; items: Json[] }
  | { kind: "string"; value: string }
  | { kind: "word"; text: string };

const TOKEN = /\s*([{}[\],:]|"[^"\\]*(?:\\.[^"\\]*)*"|[^\s{}[\],:"]+)/y;

export const text = (value: string): Json => ({ kind: "string", value });
export const word = (value: number | boolean | null): Json => ({ kind: "word", text: String(value) });
export const list = (items: Json[]): Json => ({ kind: "array", items });
export const record = (entries: [string, Json][]): Json => ({ kind: "object", entries });

/** Throws `JSON.parse`'s error for text that is not JSON. */
export function parse(source: string): Json {
  JSON.parse(source);
  let at = 0;
  const next = (): string => {
    TOKEN.lastIndex = at;
    const token = TOKEN.exec(source)!;
    at = TOKEN.lastIndex;
    return token[1];
  };
  const read = (token: string): Json => {
    if (token === "{") {
      const entries = new Map<string, Json>();
      for (let key = next(); key !== "}"; key = next()) {
        if (key === ",") continue;
        next();
        entries.set(JSON.parse(key), read(next()));
      }
      return record([...entries]);
    }
    if (token === "[") {
      const items: Json[] = [];
      for (let item = next(); item !== "]"; item = next()) if (item !== ",") items.push(read(item));
      return list(items);
    }
    return token.startsWith('"') ? text(JSON.parse(token)) : { kind: "word", text: token };
  };
  return read(next());
}

/** `value` indented by two spaces, as the server writes a state to the model. */
export function write(value: Json, indent = ""): string {
  const inner = `${indent}  `;
  const block = (open: string, lines: string[], close: string) =>
    lines.length === 0 ? open + close : `${open}\n${lines.map((line) => inner + line).join(",\n")}\n${indent}${close}`;
  switch (value.kind) {
    case "object":
      return block("{", value.entries.map(([key, item]) => `${JSON.stringify(key)}: ${write(item, inner)}`), "}");
    case "array":
      return block("[", value.items.map((item) => write(item, inner)), "]");
    case "string":
      return JSON.stringify(value.value);
    case "word":
      return value.text;
  }
}

export const isNull = (value: Json | undefined) => value === undefined || (value.kind === "word" && value.text === "null");
