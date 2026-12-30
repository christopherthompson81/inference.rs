<script lang="ts">
  import { untrack } from "svelte";
  import DecisionAnswerView from "../components/DecisionAnswer.svelte";
  import DecisionQuestion from "../components/DecisionQuestion.svelte";
  import JobHistory from "../components/JobHistory.svelte";
  import SlotBar from "../components/SlotBar.svelte";
  import { jobsStore } from "../stores/jobs.svelte";
  import { managerStore } from "../stores/manager.svelte";
  import { ApiError, decide, decisionModels, type DecisionBox, type DecisionCapabilities, type DecisionReply } from "../services/manager";
  import {
    boxesOf,
    colorOf,
    contextKey,
    defaultOptions,
    emptyForm,
    formOf,
    freeId,
    heldState,
    keptMedia,
    mediaOf,
    newQuestion,
    percent,
    previewText,
    problem,
    questionKey,
    reopened,
    requestText,
    sampleForm,
    SCORE_READOUTS,
    stateMedia,
    stateProblem,
    stretches,
    wholeState,
    withBytes,
    type DecisionForm,
    type KeptMedia,
  } from "../services/decisions";
  import type { Job } from "../services/jobs";

  /** A request as it was asked, with its answers. */
  interface Asked {
    form: DecisionForm;
    reply: DecisionReply;
  }

  interface DecisionsJob extends Omit<DecisionForm, "media"> {
    media: KeptMedia[];
    /** The files whose bytes belong in the state's text */
    stateFiles?: string[];
    reply: DecisionReply;
  }

  const COPIED_MS = 1500;
  // of the picture's width or height
  const SAME_CORNER = 0.04;
  const LABEL_PIXELS = 16;
  const TITLE_UNTITLED = "Decisions";

  let form = $state<DecisionForm>(sampleForm());
  let asked = $state.raw<Asked | null>(null);
  let takes = $state<DecisionCapabilities | null>(null);
  // the served model was asked what it takes, and answers no decisions
  let refuses = $state(false);
  let busy = $state(false);
  let status = $state("");
  let failure = $state<{ question: string | null; message: string } | null>(null);
  let controller: AbortController | null = null;
  let pasted = $state<string | null>(null);
  let pasteError = $state("");
  let shows = $state<"request" | "answer">("request");
  let copied = $state(false);

  let model = $derived(managerStore.servedIn("decisions"));
  // the store lists the models anew at every poll, so what is served is compared by name
  let serving = $derived(model && `${model.model_id} ${model.source} ${model.status} ${managerStore.changes}`);
  let modelId = $derived(model?.model_id ?? managerStore.idIn("decisions"));

  $effect(() => {
    void serving;
    const id = untrack(() => model?.model_id);
    let stale = false;
    takes = null;
    refuses = false;
    if (id) {
      decisionModels()
        .then((models) => {
          if (stale) return;
          takes = models.get(id) ?? null;
          refuses = takes === null;
        })
        .catch((e) => console.error("Failed to read what the decision model takes:", e));
    }
    return () => (stale = true);
  });

  let problems = $derived(form.questions.map((question) => problem(question, form.questions, takes)));
  let wrongState = $derived(stateProblem(form.state));
  let inState = $derived(stateMedia(form.state));
  // chat messages sent as text are text to the model, their pictures too
  let shown = $derived(form.state.json ? inState : []);
  let wrongMedia = $derived.by(() => {
    if (!takes) return "";
    const kinds = [...form.media, ...shown].map((media) => media.kind);
    if (!takes.images && kinds.includes("image")) return "The loaded model takes no pictures";
    if (!takes.audio && kinds.includes("audio")) return "The loaded model takes no audio clips";
    return "";
  });
  let writable = $derived(wrongState === "" && form.questions.length > 0 && problems.every((found) => found === ""));
  let able = $derived(takes !== null && writable && wrongMedia === "");

  let preview = $derived(writable ? previewText(modelId, form, takes) : "");

  let context = $derived(asked ? contextKey(asked.form) : "");
  let moved = $derived(asked !== null && contextKey(form) !== context);

  // a question's answer, and whether it, or what it was asked about, has changed since
  function answerTo(index: number) {
    const question = form.questions[index];
    const before = asked?.form.questions.find((other) => other.key === question.key);
    const answer = before && asked!.reply.answers[before.id];
    return answer ? { answer, names: before.options.map((option) => option.name), stale: moved || questionKey(question) !== questionKey(before) } : null;
  }

  let answers = $derived(asked ? asked.form.questions.map((question) => asked!.reply.answers[question.id]) : []);
  let text = $derived(asked ? stretches(asked.form.state, answers) : []);
  let marked = $derived(text.some((stretch) => stretch.questions.length > 0));
  let picture = $derived(
    asked && [...asked.form.media, ...(asked.form.state.json ? stateMedia(asked.form.state) : [])].find((media) => media.kind === "image"),
  );
  let boxes = $derived(
    answers
      .flatMap((answer, question) => boxesOf(answer).map((found, n) => ({ ...found, question, n })))
      .map((found, i, all) => ({ ...found, row: all.slice(0, i).filter((other) => sameCorner(other.box, found.box)).length })),
  );
  // the names of boxes that start at one place are stacked, or the last would hide the others
  const sameCorner = (a: DecisionBox, b: DecisionBox) =>
    Math.abs(a.left - b.left) < SAME_CORNER && Math.abs(a.top - b.top) < SAME_CORNER;
  const nameOf = (index: number) => asked!.form.questions[index].id;
  // a question keeps its color as long as it is answered, wherever the form moves it
  const askedIndex = (key: number) => asked?.form.questions.findIndex((question) => question.key === key) ?? -1;
  let evident = $derived(new Set([...text.flatMap((stretch) => stretch.questions), ...boxes.map((box) => box.question)]));

  const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

  async function addMedia(files: Iterable<File>) {
    failure = null;
    for (const file of files) {
      try {
        form.media.push(await mediaOf(file));
      } catch (e) {
        failure = { question: null, message: message(e) };
      }
    }
  }

  async function chooseMedia(input: HTMLInputElement) {
    const files = [...(input.files ?? [])];
    input.value = "";
    await addMedia(files);
  }

  function pasteMedia(event: ClipboardEvent) {
    const files = [...(event.clipboardData?.files ?? [])];
    if (files.length === 0 || busy) return;
    event.preventDefault();
    void addMedia(files);
  }

  // counts what filled the form, so an entry still being read does not replace what came after it
  let opened = 0;

  const currentJob = () => jobsStore.lists.decisions.find((entry) => entry.id === jobsStore.current.decisions);

  async function loadMedia() {
    const job = currentJob();
    form.media = await Promise.all($state.snapshot(form.media).map((media) => withBytes(media, job)));
  }

  async function ask() {
    if (!able) return;
    busy = true;
    status = "";
    failure = null;
    controller = new AbortController();
    const signal = controller.signal;
    try {
      await loadMedia();
      const sent = $state.snapshot(form);
      const started = performance.now();
      const reply = await decide(requestText(modelId, sent, takes, (media) => media.data!), signal);
      asked = { form: sent, reply };
      status = `Answered in ${((performance.now() - started) / 1000).toFixed(2)} s, ${reply.usage.input_tokens.toLocaleString("en")} tokens read`;
      await keep(sent, reply);
    } catch (e) {
      if (signal.aborted) status = "Canceled";
      else {
        // the server names the question at fault: `questions.<id>` or `questions.<id>.criteria`
        const param = e instanceof ApiError ? e.param : null;
        const at = form.questions.find(({ id }) => param === `questions.${id}` || param?.startsWith(`questions.${id}.`));
        failure = { question: at?.id ?? null, message: message(e) };
      }
    } finally {
      busy = false;
      controller = null;
    }
  }

  async function keep(sent: DecisionForm, reply: DecisionReply) {
    const { media, ...fields } = sent;
    const title = sent.state.text.trim() || sent.questions[0].instructions.text || TITLE_UNTITLED;
    try {
      const held = await heldState(sent.state);
      const data: DecisionsJob = {
        ...fields,
        state: { ...sent.state, text: held.text },
        media: media.map(({ id, name, kind, file }) => ({ id, name, kind, file })),
        stateFiles: held.files.map((file) => file.name),
        reply,
      };
      const files = await Promise.all(
        [...new Map(media.map((entry) => [entry.file, entry])).values()].map(async (entry) => ({
          name: entry.file,
          blob: await (await fetch(entry.data!)).blob(),
        })),
      );
      await jobsStore.save({ kind: "decisions", title, slot: "decisions", data }, [...files, ...held.files]);
    } catch (e) {
      status += `; not kept: ${message(e)}`;
    }
  }

  function clear() {
    opened++;
    asked = null;
    status = "";
    failure = null;
    pasted = null;
    shows = "request";
  }

  function startNew() {
    clear();
    form = emptyForm();
    jobsStore.current.decisions = null;
  }

  async function open(job: Job) {
    const { reply, media, stateFiles, ...fields } = $state.snapshot(job.data) as unknown as DecisionsJob;
    const turn = ++opened;
    let state = fields.state;
    try {
      if (stateFiles?.length) state = { ...state, text: await wholeState(state.text, stateFiles, job) };
    } catch (e) {
      if (turn === opened) failure = { question: null, message: `Not opened: ${message(e)}` };
      return;
    }
    if (turn !== opened) return;
    clear();
    const restored: DecisionForm = {
      ...fields,
      state,
      options: { ...defaultOptions(), ...fields.options },
      questions: reopened(fields.questions),
      media: keptMedia(job, media ?? []),
    };
    form = restored;
    asked = { form: structuredClone(restored), reply };
    jobsStore.current.decisions = job.id;
  }

  async function usePasted() {
    try {
      const next = await formOf(pasted ?? "");
      startNew();
      form = next;
    } catch (e) {
      pasteError = message(e);
    }
  }

  async function copy() {
    try {
      if (shows === "request") await loadMedia();
      const whole = shows === "request" ? requestText(modelId, form, takes, (media) => media.data!) : JSON.stringify(asked!.reply, null, 2);
      await navigator.clipboard.writeText(whole);
      copied = true;
      setTimeout(() => (copied = false), COPIED_MS);
    } catch (e) {
      failure = { question: null, message: `Not copied: ${message(e)}` };
    }
  }

  const field = "rounded-md border border-gray-300 bg-white px-2 py-1.5 text-sm disabled:opacity-50 dark:border-gray-700 dark:bg-gray-950";
  const plain = "rounded-md border border-gray-300 px-3 py-1.5 text-sm hover:bg-gray-100 disabled:opacity-50 dark:border-gray-700 dark:hover:bg-gray-800";
  const caption = "text-[11px] text-gray-500";
  const heading = "text-xs font-semibold tracking-wider text-gray-500 uppercase dark:text-gray-400";
  const alarm = "text-xs text-red-700 dark:text-red-300";
</script>

<div class="flex min-h-0 w-full flex-1 flex-col md:flex-row">
  <JobHistory kind="decisions" newLabel="New decision" onOpen={open} onNew={startNew} {busy} />
  <div class="min-h-0 min-w-0 flex-1 overflow-y-auto">
    <div class="mx-auto flex w-full max-w-5xl flex-col gap-4 p-4">
      <SlotBar slot="decisions" />

      <section class="flex flex-col gap-2" aria-label="State">
        <div class="flex flex-wrap items-center gap-3">
          <h3 class={heading}>State</h3>
          <label class="flex items-center gap-1.5 text-xs" title="Send the state as a JSON value rather than as text">
            <input type="checkbox" class="accent-blue-600" checked={form.state.json ?? false} onchange={(e) => (form.state.json = e.currentTarget.checked)} disabled={busy} />
            JSON
          </label>
          {#if !takes || takes.images || takes.audio}
            <label class="cursor-pointer text-xs text-gray-600 underline hover:text-blue-600 dark:text-gray-300">
              {takes && !takes.audio ? "Add a picture..." : takes && !takes.images ? "Add an audio clip..." : "Add a picture or a clip..."}
              <input
                type="file"
                multiple
                accept={[!takes || takes.images ? "image/*" : "", !takes || takes.audio ? "audio/*,.wav,.mp3,.flac,.ogg" : ""].filter(Boolean).join(",")}
                class="hidden"
                disabled={busy}
                onchange={(e) => chooseMedia(e.currentTarget)}
              />
            </label>
          {/if}
        </div>
        <!-- Chromium hangs checking the spelling of a few MB of base64 -->
        <textarea
          spellcheck="false"
          class="min-h-28 resize-y {field} {form.state.json ? 'font-mono text-xs' : ''}"
          aria-label="What the questions are about"
          placeholder={form.state.json ? '{"message": "..."}' : "A message, a document or anything else to ask about"}
          bind:value={form.state.text}
          onpaste={pasteMedia}
          disabled={busy}
        ></textarea>
        {#if wrongState}<p class={alarm}>{wrongState}</p>{/if}
        {#if form.media.length + shown.length > 0}
          <ul class="flex flex-wrap gap-2" aria-label="Pictures and clips">
            {#each form.media as media, i (i)}
              <li class="flex items-center gap-2 rounded-lg border border-gray-200 p-1.5 text-xs dark:border-gray-800">
                {#if media.kind === "image"}
                  <img src={media.url} alt={media.name} class="h-16 max-w-32 rounded object-contain" />
                {:else}
                  <audio class="h-9 w-56 dark:scheme-dark" controls preload="metadata" src={media.url} aria-label={media.name}></audio>
                {/if}
                <span class="max-w-32 truncate text-gray-500" title={media.name}>{media.name}</span>
                <button class="px-1 text-gray-500 hover:text-red-600" aria-label="Remove {media.name}" onclick={() => form.media.splice(i, 1)} disabled={busy}>&times;</button>
              </li>
            {/each}
            {#each shown as media, i (i)}
              <li class="flex items-center gap-2 rounded-lg border border-dashed border-gray-200 p-1.5 text-xs dark:border-gray-800" title="Part of the state above">
                {#if media.kind === "image"}
                  <img src={media.url} alt={media.name} class="h-16 max-w-32 rounded object-contain" />
                {:else}
                  <audio class="h-9 w-56 dark:scheme-dark" controls preload="metadata" src={media.url} aria-label={media.name}></audio>
                {/if}
                <span class="text-gray-500">{media.name}</span>
              </li>
            {/each}
          </ul>
        {/if}
        {#if wrongMedia}<p class={alarm}>{wrongMedia}</p>{/if}
        {#if !form.state.json && inState.length > 0}
          <p class="text-xs text-amber-700 dark:text-amber-300">These chat messages are sent as text: tick JSON for the model to see their pictures and clips</p>
        {/if}
      </section>

      <section class="flex flex-col gap-2" aria-label="Questions">
        <h3 class={heading}>Questions</h3>
        {#each form.questions as question, i (question.key)}
          {@const found = answerTo(i)}
          {@const at = askedIndex(question.key)}
          <div class="grid gap-4 rounded-lg border border-gray-200 p-3 lg:grid-cols-2 dark:border-gray-800" role="group" aria-label="Question {question.id}">
            <div class="flex min-w-0 flex-col gap-2">
              <DecisionQuestion bind:question={form.questions[i]} {takes} disabled={busy} />
              {#if problems[i]}<p class="text-xs text-amber-700 dark:text-amber-300">{problems[i]}</p>{/if}
              {#if failure && failure.question === question.id}<p class={alarm}>{failure.message}</p>{/if}
              <button class="self-start text-xs text-gray-500 hover:text-red-600" onclick={() => form.questions.splice(i, 1)} disabled={busy}>Remove the question</button>
            </div>
            <div class="min-w-0 border-gray-200 lg:border-l lg:pl-4 dark:border-gray-800" aria-label="Answer to {question.id}" role="group">
              {#if found}
                {#if evident.has(at)}
                  <span class="mb-1 block h-1 w-8 rounded" style="background: {colorOf(at)}" title="Its color below"></span>
                {/if}
                <div class={found.stale ? "opacity-50" : ""}><DecisionAnswerView answer={found.answer} names={found.names} /></div>
                {#if found.stale}<p class="mt-1 text-xs text-amber-700 dark:text-amber-300">Changed since this answer</p>{/if}
              {:else}
                <p class="text-xs text-gray-400">{busy ? "Asking..." : "Its answer shows here."}</p>
              {/if}
            </div>
          </div>
        {/each}
        <button class="self-start {plain}" onclick={() => form.questions.push(newQuestion("choice", freeId(form.questions)))} disabled={busy}>Add a question</button>
      </section>

      <div class="flex flex-wrap items-end gap-2">
        {#if !takes || takes.score_readout}
          <label class="flex flex-col gap-1" title="How each score is read from its levels' probabilities">
            <span class={caption}>Scores read as</span>
            <select class={field} bind:value={form.options.score_readout} disabled={busy}>
              <option value={null}>Model's own</option>
              {#each SCORE_READOUTS as readout (readout)}<option value={readout}>{readout}</option>{/each}
            </select>
          </label>
        {/if}
        {#if !takes || takes.abstain_below}
          <label class="flex flex-col gap-1" title={'A choice with an "I don\'t know" option picks it when no other option has this share of the others\' probability'}>
            <span class={caption}>Abstain below (0 to 1)</span>
            <input type="number" min="0" max="1" step="0.05" placeholder="never" class="w-32 {field}" bind:value={form.options.abstain_below} disabled={busy} />
          </label>
        {/if}
        {#if !takes || takes.set_size}
          <label class="flex flex-col gap-1" title="More questions in one prompt read a long state fewer times, but then an answer depends a little on the others">
            <span class={caption}>Questions a prompt</span>
            <input type="number" min="1" step="1" placeholder="1" class="w-32 {field}" bind:value={form.options.set_size} disabled={busy} />
          </label>
        {/if}
        {#if busy}
          <button class={plain} onclick={() => controller?.abort()}>Cancel</button>
        {:else}
          <button class="rounded-md bg-blue-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50" onclick={ask} disabled={!able}>Ask</button>
        {/if}
        <span class="pb-1.5 text-xs text-gray-500" role="status">
          {!model ? "Load a decision model first" : refuses ? "The loaded model answers no decisions" : status}
        </span>
      </div>
      {#if failure && !form.questions.some((question) => question.id === failure!.question)}<p class={alarm} role="alert">{failure.message}</p>{/if}

      {#if marked}
        <section class="flex flex-col gap-2" aria-label="Where the answers are in the state">
          <h3 class={heading}>Read from the state{moved ? ", as it was" : ""}</h3>
          <!-- prettier-ignore -->
          <div class="max-h-96 overflow-y-auto rounded-lg border border-gray-200 p-3 text-sm break-words whitespace-pre-wrap dark:border-gray-800 {asked!.form.state.json ? 'font-mono text-xs' : ''}">{#each text as stretch, i (i)}{#if stretch.questions.length > 0}<mark class="rounded-sm text-inherit" style="background: {colorOf(stretch.questions[0])}33; box-shadow: inset 0 -2px {colorOf(stretch.questions[stretch.questions.length - 1])}" title={stretch.questions.map(nameOf).join(", ")}>{stretch.text}</mark>{:else}{stretch.text}{/if}{/each}</div>
        </section>
      {/if}

      {#if boxes.length > 0 && picture}
        <section class="flex flex-col gap-2" aria-label="Where the answers are in the picture">
          <h3 class={heading}>Found in the picture</h3>
          <div class="relative self-start">
            <img src={picture.url} alt={picture.name} class="block max-h-[36rem] max-w-full rounded" />
            {#each boxes as { box, question, n, confidence, row } (`${question}-${n}`)}
              <div
                class="absolute border-2"
                style="left: {100 * box.left}%; top: {100 * box.top}%; width: {100 * (box.right - box.left)}%; height: {100 * (box.bottom - box.top)}%; border-color: {colorOf(question)}"
                title="{nameOf(question)}, confidence {percent(confidence)}"
              >
                <span class="absolute left-0 max-w-full truncate px-1 text-[10px] leading-4 text-white" style="top: {LABEL_PIXELS * row}px; background: {colorOf(question)}">{nameOf(question)}</span>
              </div>
            {/each}
          </div>
        </section>
      {/if}

      <section class="flex flex-col gap-2" aria-label="JSON">
        <div class="flex flex-wrap items-center gap-2">
          <h3 class={heading}>JSON</h3>
          <button class="text-xs {shows === 'request' ? 'font-medium underline' : 'text-gray-500'}" aria-pressed={shows === "request"} onclick={() => (shows = "request")}>Request</button>
          <button class="text-xs disabled:opacity-50 {shows === 'answer' ? 'font-medium underline' : 'text-gray-500'}" aria-pressed={shows === "answer"} onclick={() => (shows = "answer")} disabled={!asked}>Answer</button>
          <span class="ml-auto flex gap-1.5">
            <button class="{plain} px-2 py-1 text-xs" onclick={copy} disabled={shows === "request" && !writable} title={form.media.length + inState.length > 0 && shows === "request" ? "With the pictures and clips whole" : undefined}>
              {copied ? "Copied" : "Copy"}
            </button>
            <button class="{plain} px-2 py-1 text-xs" onclick={() => ((pasted = pasted === null ? "" : null), (pasteError = ""))} aria-pressed={pasted !== null} disabled={busy}>Paste a request...</button>
          </span>
        </div>
        {#if pasted !== null}
          <textarea spellcheck="false" class="min-h-32 font-mono text-xs {field}" aria-label="A request to fill the form from" placeholder={'{"state": "...", "questions": {...}}'} bind:value={pasted}></textarea>
          {#if pasteError}<p class={alarm}>{pasteError}</p>{/if}
          <button class="self-start {plain}" onclick={usePasted} disabled={pasted.trim() === ""}>Fill the form</button>
        {/if}
        <pre class="max-h-96 overflow-auto rounded-lg bg-gray-50 p-3 font-mono text-xs whitespace-pre-wrap break-words dark:bg-gray-900">{shows === "answer" && asked ? JSON.stringify(asked.reply, null, 2) : preview || "The request shows here once the form is complete."}</pre>
        <p class="text-xs text-gray-500">The request is the body of a POST to <code>/v1/decisions</code>.</p>
      </section>
    </div>
  </div>
</div>
