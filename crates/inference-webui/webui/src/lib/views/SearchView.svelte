<script lang="ts">
  import JobHistory from "../components/JobHistory.svelte";
  import RankList from "../components/RankList.svelte";
  import SimilarityGrid from "../components/SimilarityGrid.svelte";
  import SlotBar from "../components/SlotBar.svelte";
  import { jobsStore } from "../stores/jobs.svelte";
  import { baseName, displayName, managerStore, serving } from "../stores/manager.svelte";
  import { embed, modelMedia, rerank, type ManagedModel } from "../services/manager";
  import { familyOf, nameOfSide, NO_PROMPT, ownPrompts, PROMPT_FAMILIES, type PromptUse, type Side } from "../services/embeddingPrompts";
  import {
    fullSize,
    inputKey,
    inputOf,
    isMedia,
    newItem,
    reopenedItems,
    scoresOf,
    similarities,
    split,
    SPLITS,
    takesSize,
    takesTitle,
    textsOf,
    titleSent,
    vectorsCsv,
    vectorsJson,
    type Embedding,
    type Item,
    type Split,
  } from "../services/search";
  import type { Job } from "../services/jobs";
  import { keptMedia, mediaFiles, mediaOf, withBytes, type KeptMedia } from "../services/media";
  import { download } from "../services/transcriptExport";

  interface Form {
    query: string;
    items: Item[];
    /** The chosen use of a model family, as `family/use`; null follows the loaded model */
    format: string | null;
    /** The prompts as the user wrote them, in place of a format's */
    own: PromptUse | null;
    truncate: boolean;
    /** The vectors' size, null for the model's full one */
    size: number | null;
    /** Shows the full size's order beside a shorter one's */
    beside: boolean;
  }

  interface Ranking {
    model: string;
    scores: (number | null)[];
  }

  interface Sized {
    dimensions: number;
    scores: number[];
  }

  /** A finished run: what was asked, and what came back. */
  interface Asked {
    form: Form;
    prompt: PromptUse;
    embedded: Ranking | null;
    reranked: Ranking | null;
    /** The similarities of the first items; null without an embedding model */
    grid: number[][] | null;
    dimensions: number;
    /** The full size's ranking, asked for beside a shorter one's */
    full: Sized | null;
    /** The vectors themselves, which the history does not keep */
    vectors: { query: number[] | null; items: number[][] } | null;
  }

  interface SearchJob extends Omit<Form, "items"> {
    /** Jobs of an earlier version have no titles */
    items: { text: string; title?: string; media: KeptMedia | null }[];
    prompt: PromptUse;
    embedded: Ranking | null;
    reranked: Ranking | null;
    grid: number[][] | null;
    dimensions: number;
    /** Jobs of an earlier version have none */
    full?: Sized | null;
  }

  // inputs a request, so a large set shows its progress and can be canceled
  const BATCH = 32;
  const GRID_ITEMS = 50;
  const GRID_DECIMALS = 4;
  // rows of the form drawn at once
  const LISTED = 100;
  const TITLE_UNTITLED = "Search";
  const FOLLOW = "";
  const NOTHING = "none";
  const OWN = "own";

  const emptyForm = (): Form => ({ query: "", items: [], format: null, own: null, truncate: false, size: null, beside: true });
  const sampleForm = (): Form => ({
    ...emptyForm(),
    query: "How do I get my money back?",
    items: [
      "Refunds are paid to the original card within five days of a return.",
      "Parcels leave the warehouse every weekday at noon.",
      "To send an item back, print the label from your order page.",
      "Your money is safe with us: every payment is encrypted.",
      "The kettle holds 1.7 liters and switches itself off.",
      "Orders above fifty dollars ship for free.",
    ].map((text) => newItem(text)),
  });

  let form = $state<Form>(sampleForm());
  let asked = $state.raw<Asked | null>(null);
  let takes = $state<{ images: boolean; audio: boolean } | null>(null);
  let pasted = $state("");
  let how = $state<Split>("lines");
  let busy = $state(false);
  let status = $state("");
  let failures = $state<string[]>([]);
  let controller: AbortController | null = null;
  // vectors already made by the served model, so a new query embeds only itself
  let known = new Map<string, number[]>();
  let knownOf = "";

  let embedder = $derived(managerStore.servedIn("embedding"));
  let reranker = $derived(managerStore.servedIn("reranker"));
  let embedderServed = $derived(embedder && embedder.status === "loaded" ? serving(embedder) : "");
  // a model in the wrong slot, as one loaded from a repository may be
  let embedderReranks = $derived(embedder !== undefined && managerStore.reranks(embedder) === true);
  let rerankerRefuses = $derived(reranker !== undefined && managerStore.reranks(reranker) === false);

  $effect(() => {
    const id = embedderServed && embedder?.model_id;
    void embedderServed;
    let stale = false;
    takes = null;
    if (id) {
      modelMedia()
        .then((models) => {
          if (!stale) takes = models.get(id) ?? null;
        })
        .catch((e) => console.error("Failed to read which media the embedding model takes:", e));
    }
    return () => (stale = true);
  });

  // the file, folder and repository a model goes by; not a GGUF's own title, which a reranker may share with an embedder
  function namesOf(model: ManagedModel | undefined): string[] {
    if (!model?.source) return model ? [model.model_id] : [];
    const entry = managerStore.entry(model.source);
    return [baseName(model.source), ...(entry ? [displayName(entry), entry.repo_id ?? ""] : [model.source])];
  }
  const nameOf = (model: ManagedModel) => {
    const entry = model.source ? managerStore.entry(model.source) : undefined;
    return entry ? displayName(entry) : baseName(model.source ?? model.model_id);
  };

  let family = $derived(familyOf(namesOf(embedder)));
  let families = $derived(family ? [family, ...PROMPT_FAMILIES.filter((other) => other !== family)] : PROMPT_FAMILIES);
  let does = $derived(embedder ? managerStore.embedding(embedder) : undefined);
  let listed = $derived(does ? ownPrompts(does) : null);
  // the model's own prompts go before the ones known for its family
  let followed = $derived(form.format === null ? (listed?.use ?? null) : null);
  let chosen = $derived.by(() => {
    if (followed) return null;
    if (form.format === null) return family ? { family, use: family.uses[0] } : null;
    const from = PROMPT_FAMILIES.find((other) => form.format!.startsWith(`${other.name}/`));
    const use = from?.uses.find((other) => form.format === `${from.name}/${other.label}`);
    return from && use ? { family: from, use } : null;
  });
  let prompt = $derived(form.own ?? followed ?? chosen?.use ?? NO_PROMPT);
  let sizes = $derived(does?.dimensions);
  // a size this model does not list falls back to the full one, but for a range's, which is typed and gets told
  let size = $derived.by(() => {
    if (!does || form.size === null) return form.size;
    if (!sizes || form.size === fullSize(sizes)) return null;
    return sizes.type === "list" && !takesSize(sizes, form.size) ? null : form.size;
  });
  let wrongSize = $derived(
    sizes?.type === "range" && size !== null && !takesSize(sizes, size) ? `The vectors of this model have ${sizes.min} to ${sizes.max} dimensions` : "",
  );
  let withTasks = $derived(prompt.query.task !== undefined || prompt.item.task !== undefined);
  let formatChoice = $derived(form.own ? OWN : (form.format ?? FOLLOW));

  function pickFormat(value: string) {
    if (value === OWN) form.own = structuredClone($state.snapshot(prompt));
    else {
      form.own = null;
      form.format = value === FOLLOW ? null : value;
    }
  }

  function editPrompt(side: "query" | "item", change: Partial<Side>) {
    const own = structuredClone($state.snapshot(prompt));
    own.label = "Your own";
    own[side] = { ...own[side], ...change };
    form.own = own;
  }

  // which of the model's own prompts a side puts in, or that it puts in none or another
  function pickOwn(side: "query" | "item", name: string) {
    const picked = listed?.choices.find((choice) => choice.name === name)?.side ?? NO_PROMPT[side];
    editPrompt(side, { prefix: picked.prefix, task: picked.task });
  }
  function ownOf(side: Side): string {
    return (listed && nameOfSide(listed, side)) ?? (side.prefix === "" && !side.task ? NOTHING : OWN);
  }
  const usedNames = $derived(
    (["query", "item"] as const).map((side) => ownOf(prompt[side])).filter((name) => name !== NOTHING && name !== OWN),
  );

  let wrongMedia = $derived.by(() => {
    if (!takes) return "";
    if (!takes.images && form.items.some((item) => item.media?.kind === "image")) return "The loaded embedding model takes no pictures";
    if (!takes.audio && form.items.some((item) => item.media?.kind === "audio")) return "The loaded embedding model takes no audio clips";
    return "";
  });
  let embeds = $derived(embedder !== undefined && !embedderReranks);
  let reranks = $derived(reranker !== undefined && !rerankerRefuses);
  let titles = $derived(takesTitle(prompt.item));
  let untold = $derived(form.items.filter((item) => item.title.trim() !== "" && titleSent(item, prompt.item) === "").length);
  let empty = $derived(form.items.some((item) => item.text.trim() === "" && !item.media));
  let query = $derived(form.query.trim());
  let able = $derived(form.items.length > 0 && !empty && (embeds ? wrongMedia === "" && wrongSize === "" : reranks && query !== ""));

  // what the results on show depend on
  const formKey = (of: Form, by: PromptUse) =>
    JSON.stringify([
      of.query.trim(),
      of.items.map((item) => [item.text, item.title.trim(), item.media?.id]),
      by.query,
      by.item,
      of.truncate,
      of.size,
      of.size !== null && of.beside,
    ]);
  let moved = $derived(asked !== null && formKey({ ...form, size }, prompt) !== formKey(asked.form, asked.prompt));

  const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

  function addTexts(texts: Pick<Item, "text" | "title">[]) {
    form.items.push(...texts.map(({ text, title }) => newItem(text, null, title)));
  }

  async function addFiles(files: Iterable<File>) {
    failures = [];
    for (const file of files) {
      try {
        if (isMedia(file)) form.items.push(newItem("", await mediaOf(file)));
        else addTexts(textsOf(await file.text(), file.name, how));
      } catch (e) {
        failures.push(`${file.name}: ${message(e)}`);
      }
    }
  }

  async function chooseFiles(input: HTMLInputElement) {
    const files = [...(input.files ?? [])];
    input.value = "";
    await addFiles(files);
  }

  function pasteFiles(event: ClipboardEvent) {
    const files = [...(event.clipboardData?.files ?? [])];
    if (files.length === 0 || busy) return;
    event.preventDefault();
    void addFiles(files);
  }

  /** Runs `run` over `list` a batch at a time, naming the items of one that failed. */
  async function inBatches<T, R>(list: T[], what: string, run: (batch: T[]) => Promise<R[]>): Promise<R[]> {
    const done: R[] = [];
    for (let i = 0; i < list.length; i += BATCH) {
      if (list.length > BATCH) status = `${what} ${i + 1} to ${Math.min(i + BATCH, list.length)} of ${list.length}`;
      done.push(...(await run(list.slice(i, i + BATCH))));
    }
    return done;
  }

  async function vectorsOf(inputs: Pick<Item, "text" | "title" | "media">[], as: Embedding, what: string, signal: AbortSignal) {
    const model = embedder!;
    if (knownOf !== serving(model)) {
      known = new Map();
      knownOf = serving(model);
    }
    const store = known;
    const keyed = inputs.map((input) => ({ ...input, key: inputKey(input, as) }));
    const missing = [...new Map(keyed.filter(({ key }) => !store.has(key)).map((input) => [input.key, input])).values()];
    await inBatches(missing, what, async (batch) => {
      const { vectors } = await embed(
        {
          model: model.model_id,
          input: batch.map((input) => inputOf(input, as.side)),
          task: as.side.task || undefined,
          dimensions: as.size ?? undefined,
          truncate_sequence: as.truncate,
        },
        signal,
      );
      batch.forEach(({ key }, i) => store.set(key, vectors[i]));
      return [];
    });
    return keyed.map(({ key }) => store.get(key)!);
  }

  /** The vectors of what `sent` asks, all of one size. */
  async function embedAll(sent: Form, by: PromptUse, size: number | null, signal: AbortSignal) {
    const { truncate } = sent;
    const items = await vectorsOf(sent.items, { side: by.item, truncate, size }, "Embedding items", signal);
    if (sent.query === "") return { query: null, items };
    const [query] = await vectorsOf([{ text: sent.query, title: "", media: null }], { side: by.query, truncate, size }, "", signal);
    return { query, items };
  }

  const currentJob = () => jobsStore.lists.search.find((entry) => entry.id === jobsStore.current.search);

  async function run() {
    if (!able) return;
    busy = true;
    status = "Working...";
    failures = [];
    controller = new AbortController();
    const signal = controller.signal;
    const started = performance.now();
    try {
      const job = currentJob();
      form.items = await Promise.all(
        $state.snapshot(form.items).map(async (item) => ({ ...item, media: item.media && (await withBytes(item.media, job)) })),
      );
      const sent = $state.snapshot(form) as Form;
      sent.query = sent.query.trim();
      sent.size = size;
      const by = $state.snapshot(prompt) as PromptUse;
      const next: Asked = { form: sent, prompt: by, embedded: null, reranked: null, grid: null, dimensions: 0, full: null, vectors: null };
      if (embeds) {
        const model = nameOf(embedder!);
        try {
          const { query: asking, items } = await embedAll(sent, by, sent.size, signal);
          if (sent.size !== null && sent.beside && asking) {
            const full = await embedAll(sent, by, null, signal);
            next.full = { dimensions: full.items[0].length, scores: scoresOf(full.query!, full.items) };
          }
          next.vectors = { query: asking, items };
          next.dimensions = items[0].length;
          next.embedded = { model, scores: asking ? scoresOf(asking, items) : items.map(() => null) };
          next.grid = similarities(items.slice(0, GRID_ITEMS)).map((row) => row.map((value) => Number(value.toFixed(GRID_DECIMALS))));
        } catch (e) {
          if (signal.aborted) throw e;
          failures.push(`${model}: ${message(e)}`);
        }
      }
      const texts = sent.items.flatMap((item, i) => (item.text.trim() === "" ? [] : [i]));
      if (reranks && sent.query !== "" && texts.length > 0) {
        const model = nameOf(reranker!);
        const id = reranker!.model_id;
        try {
          const found = await inBatches(texts, "Reranking items", async (batch) => {
            const documents = batch.map((i) => sent.items[i].text);
            return (await rerank({ model: id, query: sent.query, documents, truncate_sequence: sent.truncate }, signal)).scores;
          });
          const scores: (number | null)[] = sent.items.map(() => null);
          texts.forEach((i, n) => (scores[i] = found[n]));
          next.reranked = { model, scores };
        } catch (e) {
          if (signal.aborted) throw e;
          failures.push(`${model}: ${message(e)}`);
        }
      }
      status = "";
      if (!next.embedded && !next.reranked) return;
      asked = next;
      status = `Done in ${((performance.now() - started) / 1000).toFixed(2)} s`;
      await keep(next);
    } catch (e) {
      status = signal.aborted ? "Canceled" : "";
      if (!signal.aborted) failures.push(message(e));
    } finally {
      busy = false;
      controller = null;
    }
  }

  async function keep({ form: sent, vectors: _, ...results }: Asked) {
    const media = sent.items.flatMap((item) => item.media ?? []);
    const data: SearchJob = {
      ...sent,
      ...results,
      items: sent.items.map(({ text, title, media }) => ({ text, title, media: media && { id: media.id, name: media.name, kind: media.kind, file: media.file } })),
    };
    const title = sent.query || sent.items[0].text || sent.items[0].media?.name || TITLE_UNTITLED;
    try {
      await jobsStore.save({ kind: "search", title, slot: results.embedded ? "embedding" : "reranker", data }, await mediaFiles(media));
    } catch (e) {
      status += `; not kept: ${message(e)}`;
    }
  }

  function clear() {
    asked = null;
    status = "";
    failures = [];
  }

  function startNew() {
    clear();
    form = emptyForm();
    jobsStore.current.search = null;
  }

  function open(job: Job) {
    const { prompt: by, embedded, reranked, grid, dimensions, full = null, items, ...fields } = $state.snapshot(job.data) as unknown as SearchJob;
    clear();
    const restored: Form = {
      ...emptyForm(),
      ...fields,
      items: reopenedItems(items.map(({ text, title = "", media }) => ({ text, title, media: media && (keptMedia(job, [media])[0] ?? null) }))),
    };
    // the prompts it was asked with, whichever model is loaded now
    if (!restored.own && restored.format === null) restored.own = by;
    form = restored;
    asked = { form: structuredClone(restored), prompt: by, embedded, reranked, grid, dimensions, full, vectors: null };
    jobsStore.current.search = job.id;
  }

  function saveVectors(format: "json" | "csv") {
    const { vectors, embedded, dimensions, prompt: by, form: sent } = asked!;
    const set = {
      model: embedded!.model,
      dimensions,
      prompt: by,
      query: vectors!.query && { text: sent.query, vector: vectors!.query },
      items: sent.items.map((item, i) => ({ text: item.text, title: titleSent(item, by.item), media: item.media?.name ?? null, vector: vectors!.items[i] })),
    };
    if (format === "json") download(vectorsJson(set), `embeddings-${dimensions}.json`, "application/json");
    else download(vectorsCsv(set), `embeddings-${dimensions}.csv`, "text/csv");
  }

  const sizeText = (dimensions: number) => `${dimensions.toLocaleString("en")} dimensions`;
  function sizeOf(job: Job): string {
    const { embedded, dimensions } = job.data as unknown as SearchJob;
    return embedded ? sizeText(dimensions) : "";
  }

  let unranked = $derived(asked?.reranked?.scores.filter((score) => score === null).length ?? 0);
  let titled = $derived(asked?.form.items.some((item) => item.title.trim() !== "") ?? false);
  let captioned = $derived(asked?.reranked !== null && (asked?.form.items.some((item) => item.media && item.text.trim() !== "") ?? false));

  const field = "rounded-md border border-gray-300 bg-white px-2 py-1.5 text-sm disabled:opacity-50 dark:border-gray-700 dark:bg-gray-950";
  const plain = "rounded-md border border-gray-300 px-3 py-1.5 text-sm hover:bg-gray-100 disabled:opacity-50 dark:border-gray-700 dark:hover:bg-gray-800";
  const caption = "text-[11px] text-gray-500";
  const heading = "text-xs font-semibold tracking-wider text-gray-500 uppercase dark:text-gray-400";
  const alarm = "text-xs text-red-700 dark:text-red-300";
</script>

<div class="flex min-h-0 w-full flex-1 flex-col md:flex-row">
  <JobHistory kind="search" newLabel="New search" onOpen={open} onNew={startNew} noteOf={sizeOf} {busy} />
  <div class="min-h-0 min-w-0 flex-1 overflow-y-auto">
    <div class="mx-auto flex w-full max-w-5xl flex-col gap-4 p-4">
      <SlotBar slot="embedding" />
      {#if embedderReranks}<p class={alarm}>This model scores a query and a text together and writes no vector for each. Load it as the reranker below.</p>{/if}
      <SlotBar slot="reranker" />
      {#if rerankerRefuses}<p class={alarm}>This model does not rerank. Load it as the embedding model above.</p>{/if}

      <section class="flex flex-col gap-2" aria-label="Items">
        <div class="flex flex-wrap items-center gap-3">
          <h3 class={heading}>Items{form.items.length > 0 ? ` (${form.items.length})` : ""}</h3>
          <label class="cursor-pointer text-xs text-gray-600 underline hover:text-blue-600 dark:text-gray-300" title="Text files, JSON or JSON Lines lists{takes?.images ? ', pictures' : ''}{takes?.audio ? ', audio clips' : ''}">
            Open files...
            <input type="file" multiple class="hidden" disabled={busy} onchange={(e) => chooseFiles(e.currentTarget)} />
          </label>
          {#if form.items.length > 0}
            <button class="text-xs text-gray-500 hover:text-red-600" onclick={() => (form.items = [])} disabled={busy}>Remove all</button>
          {/if}
        </div>
        {#if form.items.length > 0}
          <ul class="flex max-h-96 flex-col gap-1.5 overflow-y-auto">
            {#each form.items.slice(0, LISTED) as item, i (item.key)}
              <li class="flex items-center gap-2">
                <span class="w-7 shrink-0 text-right text-xs text-gray-500">{i + 1}</span>
                {#if item.media?.kind === "image"}
                  <img src={item.media.url} alt={item.media.name} class="h-12 max-w-24 rounded object-contain" />
                {:else if item.media}
                  <audio class="h-9 w-48 dark:scheme-dark" controls preload="metadata" src={item.media.url} aria-label={item.media.name}></audio>
                {/if}
                <div class="flex min-w-0 flex-1 flex-col gap-1 sm:flex-row sm:items-center">
                  {#if item.title !== "" || (embeds && titles && (item.text !== "" || !item.media))}
                    <input class="min-w-0 sm:w-44 {field}" aria-label="Title of item {i + 1}" placeholder="Title (optional)" bind:value={item.title} disabled={busy} />
                  {/if}
                  <textarea
                    rows={item.text.includes("\n") ? 3 : 1}
                    class="min-w-0 flex-1 resize-y {field}"
                    aria-label="Item {i + 1}"
                    placeholder={item.media ? `${item.media.name}: a caption, read with it as one item (optional)` : "A text"}
                    bind:value={item.text}
                    disabled={busy}
                  ></textarea>
                </div>
                <button class="px-1 text-gray-500 hover:text-red-600" aria-label="Remove item {i + 1}" onclick={() => form.items.splice(i, 1)} disabled={busy}>&times;</button>
              </li>
            {/each}
          </ul>
          {#if form.items.length > LISTED}<p class="text-xs text-gray-500">And {form.items.length - LISTED} more, which are searched too.</p>{/if}
        {/if}
        <div class="flex flex-wrap items-end gap-2">
          <textarea
            spellcheck="false"
            class="max-h-60 min-h-9 min-w-0 flex-1 basis-64 resize-y {field}"
            rows="2"
            aria-label="Texts to add"
            placeholder="Paste texts to add"
            bind:value={pasted}
            onpaste={pasteFiles}
            disabled={busy}
          ></textarea>
          <select class={field} aria-label="How a text is split into items" bind:value={how} disabled={busy}>
            {#each SPLITS as { id, label } (id)}<option value={id}>{label}</option>{/each}
          </select>
          <button class={plain} onclick={() => (addTexts(split(pasted, how).map((text) => ({ text, title: "" }))), (pasted = ""))} disabled={busy || pasted.trim() === ""}>Add</button>
        </div>
        {#if embeds && untold > 0}
          <p class="text-xs text-gray-500">
            {untold === 1 ? "1 title is" : `${untold} titles are`} not sent: a title goes before an item's text, in a prompt with <code>title: none |</code>
          </p>
        {/if}
        {#if wrongMedia}<p class={alarm}>{wrongMedia}</p>{/if}
        {#if empty}<p class="text-xs text-amber-700 dark:text-amber-300">An item is empty: write its text or remove it</p>{/if}
      </section>

      {#if embeds}
        <section class="flex flex-col gap-2" aria-label="Prompts">
          <div class="flex flex-wrap items-center gap-3">
            <h3 class={heading}>Prompts</h3>
            <select class="{field} py-1 text-xs" aria-label="Prompt format" value={formatChoice} onchange={(e) => pickFormat(e.currentTarget.value)} disabled={busy}>
              <option value={FOLLOW}>{listed?.use
                  ? "The model's own, for a search"
                  : family
                    ? `Known for ${family.name}: ${family.uses[0].label.toLowerCase()}`
                    : listed
                      ? "The model's own: pick one for each side"
                      : "None known for this model"}</option>
              <option value={NOTHING}>Nothing added</option>
              <option value={OWN}>Your own</option>
              {#each families as other (other.name)}
                <optgroup label={other.name}>
                  {#each other.uses as use (use.label)}<option value="{other.name}/{use.label}">{other.name}: {use.label.toLowerCase()}</option>{/each}
                </optgroup>
              {/each}
            </select>
            {#if followed && !form.own}
              <span class="text-xs text-gray-500">From the model's own files: {usedNames.join(", ")}</span>
            {:else if chosen && !form.own}
              <a class="text-xs text-gray-600 underline hover:text-blue-600 dark:text-gray-300" href={chosen.family.source} target="_blank" rel="noreferrer">From the card of {chosen.family.name}</a>
            {:else if listed && !form.own && form.format === null}
              <span class="text-xs text-gray-500">No name in the model's own list says which side it is for</span>
            {:else if !form.own && form.format === null}
              <span class="text-xs text-gray-500">Many models rank worse without the prompts their model card gives</span>
            {/if}
          </div>
          <div class="grid gap-2 sm:grid-cols-2">
            {#each [["query", "Before the query"], ["item", "Before each item's text"]] as const as [side, label] (side)}
              <div class="flex min-w-0 flex-col gap-1">
                {#if listed}
                  {@const own = ownOf(prompt[side])}
                  <select
                    class="{field} py-1 text-xs"
                    aria-label="The model's own prompt {side === 'query' ? 'for the query' : 'for the items'}"
                    value={own}
                    onchange={(e) => pickOwn(side, e.currentTarget.value)}
                    disabled={busy}
                  >
                    <option value={NOTHING}>None of the model's own</option>
                    {#if own === OWN}<option value={OWN}>As written below</option>{/if}
                    {#each listed.choices as { name, also } (name)}<option value={name}>{name}{also.length > 0 ? ` (also ${also.join(", ")})` : ""}</option>{/each}
                  </select>
                {/if}
                <label class="flex flex-col gap-1">
                  <span class={caption}>{label}</span>
                  <textarea
                    rows={Math.max(1, prompt[side].prefix.split("\n").length)}
                    class="field-sizing-content resize-y font-mono text-xs {field}"
                    placeholder="nothing"
                    value={prompt[side].prefix}
                    oninput={(e) => editPrompt(side, { prefix: e.currentTarget.value })}
                    disabled={busy}
                  ></textarea>
                </label>
                {#if withTasks}
                  <label class="flex items-center gap-2" title="For models with an adapter for each task (Jina); the server adds the task's own prompt">
                    <span class={caption}>Task adapter</span>
                    <input
                      class="min-w-0 flex-1 py-1 font-mono text-xs {field}"
                      placeholder="none"
                      value={prompt[side].task ?? ""}
                      oninput={(e) => editPrompt(side, { task: e.currentTarget.value })}
                      disabled={busy}
                    />
                  </label>
                {/if}
              </div>
            {/each}
          </div>
        </section>
      {/if}

      <form
        class="flex flex-wrap items-end gap-2"
        onsubmit={(e) => {
          e.preventDefault();
          void run();
        }}
      >
        <label class="flex min-w-0 flex-1 basis-64 flex-col gap-1">
          <span class={caption}>Query{embeds ? " (empty: only compare the items with each other)" : ""}</span>
          <input class={field} bind:value={form.query} placeholder="What to look for" disabled={busy} />
        </label>
        {#if busy}
          <button type="button" class={plain} onclick={() => controller?.abort()}>Cancel</button>
        {:else}
          <button class="rounded-md bg-blue-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50" disabled={!able}>
            {query === "" && embeds ? "Compare" : "Search"}
          </button>
        {/if}
        <label class="flex items-center gap-1.5 pb-2 text-xs" title="Cut a text longer than the model reads, rather than refuse it">
          <input type="checkbox" class="accent-blue-600" bind:checked={form.truncate} disabled={busy} />
          Cut long texts
        </label>
        {#if embeds && sizes}
          <label class="flex items-center gap-1.5 text-xs" title="The model is trained so that the start of a vector works alone: smaller to store, a little less exact">
            Vector size
            {#if sizes.type === "list"}
              <select class="{field} py-1 text-xs" bind:value={() => size, (picked) => (form.size = picked)} disabled={busy}>
                {#each sizes.sizes.toSorted((a, b) => b - a) as listed (listed)}
                  <option value={listed === fullSize(sizes) ? null : listed}>{listed}{listed === fullSize(sizes) ? " (full)" : ""}</option>
                {/each}
              </select>
            {:else}
              <input
                type="number"
                min={sizes.min}
                max={sizes.max}
                class="w-28 {field} py-1 text-xs"
                placeholder="{sizes.max} (full)"
                bind:value={form.size}
                disabled={busy}
              />
            {/if}
          </label>
          {#if size !== null}
            <label class="flex items-center gap-1.5 pb-2 text-xs">
              <input type="checkbox" class="accent-blue-600" bind:checked={form.beside} disabled={busy} />
              Show the full size's order beside it
            </label>
          {/if}
        {/if}
        <span class="pb-2 text-xs text-gray-500" role="status">{!embeds && !reranks ? "Load an embedding model or a reranker first" : status}</span>
      </form>
      {#if wrongSize}<p class={alarm}>{wrongSize}</p>{/if}
      {#each failures as failure, i (i)}<p class={alarm} role="alert">{failure}</p>{/each}

      {#if asked}
        {#if moved}<p class="text-xs text-amber-700 dark:text-amber-300">Changed since these results</p>{/if}
        {#if asked.form.query !== ""}
          <div class="grid gap-4 {asked.full || (asked.embedded && asked.reranked) ? 'lg:grid-cols-2' : ''} {moved ? 'opacity-60' : ''}">
            {#if asked.embedded && asked.full}
              <RankList
                title="By embedding, full size"
                model="{asked.embedded.model}, {sizeText(asked.full.dimensions)}"
                items={asked.form.items}
                scores={asked.full.scores}
              />
            {/if}
            {#if asked.embedded}
              <RankList
                title="By embedding"
                model="{asked.embedded.model}, {sizeText(asked.dimensions)}"
                items={asked.form.items}
                scores={asked.embedded.scores}
                before={asked.full?.scores}
                note={["The score is the cosine similarity to the query.", asked.full ? "Moves are from the full size's order." : ""].filter(Boolean).join(" ")}
              />
            {/if}
            {#if asked.reranked}
              <RankList
                title="By reranker"
                model={asked.reranked.model}
                items={asked.form.items}
                scores={asked.reranked.scores}
                before={asked.embedded?.scores}
                note={[
                  "The score is the reranker's own.",
                  asked.full ? `Moves are from the order at ${sizeText(asked.dimensions)}.` : "",
                  unranked > 0 ? `It reads text only, so ${unranked} without text ${unranked === 1 ? "is" : "are"} left out.` : "",
                  titled ? "It is not given the titles." : "",
                  captioned ? "Of a picture or clip it reads the caption only." : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
              />
            {/if}
          </div>
        {/if}
        {#if asked.grid && asked.grid.length > 1}
          <section class="flex flex-col gap-2 {moved ? 'opacity-60' : ''}" aria-label="Similarity of the items">
            <h3 class={heading}>Items against each other{asked.form.items.length > asked.grid.length ? `, the first ${asked.grid.length}` : ""}</h3>
            <SimilarityGrid grid={asked.grid} items={asked.form.items} />
          </section>
        {/if}
        {#if asked.embedded}
          <section class="flex flex-wrap items-center gap-2" aria-label="Vectors">
            <h3 class={heading}>Vectors</h3>
            <span class="text-xs text-gray-500">{sizeText(asked.dimensions)}</span>
            <button class="{plain} px-2 py-1 text-xs" onclick={() => saveVectors("json")} disabled={!asked.vectors}>Download JSON</button>
            <button class="{plain} px-2 py-1 text-xs" onclick={() => saveVectors("csv")} disabled={!asked.vectors}>Download CSV</button>
            {#if !asked.vectors}<span class="text-xs text-gray-500">The history keeps no vectors: search again to download them.</span>{/if}
          </section>
        {/if}
      {/if}
    </div>
  </div>
</div>
