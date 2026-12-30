<script lang="ts">
  import { onDestroy, untrack } from "svelte";
  import JobHistory from "../components/JobHistory.svelte";
  import SlotBar from "../components/SlotBar.svelte";
  import { jobsStore } from "../stores/jobs.svelte";
  import { managerStore, serving } from "../stores/manager.svelte";
  import { composeStream, musicCapabilities, type MusicCapabilities, type MusicProgress, type ScoreMode } from "../services/manager";
  import {
    emptyMusicForm,
    modeOf,
    MUSIC_LICENSES,
    musicOptions,
    musicProblem,
    randomSeed,
    singsOwn,
    type MusicForm,
  } from "../services/music";
  import { blobOf, jobFileUrl, type Job } from "../services/jobs";

  interface Song {
    url: string;
    duration: number;
    /** The length limit ended it. */
    cut: boolean;
    seed: number;
    /** What its publisher calls the model that made it */
    by: string;
    /** The form it was made from, before its score was filled in */
    asked: MusicForm;
  }

  interface MusicJob {
    form: MusicForm;
    asked: MusicForm;
    seed: number;
    duration: number;
    cut: boolean;
    by: string;
  }

  const SONG_FILE = "song.wav";
  const SECTIONS = ["Intro", "Verse", "Chorus", "Outro"];
  const TICK_MS = 1000;
  const MODE_LABELS: Record<ScoreMode, string> = { full: "Melody and chords", melody: "Melody only", off: "No score" };

  const sampleForm = (): MusicForm => ({
    ...emptyMusicForm(),
    style: "indie folk, warm female voice, acoustic guitar, 92 bpm",
    lyrics: "[Verse]\nThe tide turns at noon\nThe boats turn with it\n\n[Chorus]\nCome home, come home\n",
  });

  let form = $state<MusicForm>(sampleForm());
  let takes = $state<MusicCapabilities | null>(null);
  let song = $state.raw<Song | null>(null);
  let progress = $state.raw<MusicProgress | null>(null);
  let busy = $state(false);
  let elapsed = $state(0);
  let status = $state("");
  let failure = $state("");
  let controller: AbortController | null = null;
  let lyricsBox = $state<HTMLTextAreaElement | null>(null);

  let model = $derived(managerStore.servedIn("music"));
  // the store lists the models anew at every poll, so what is served is compared by name
  let served = $derived(model && model.status === "loaded" ? `${serving(model)} ${managerStore.changes}` : "");
  let wrong = $derived(takes ? musicProblem(form, takes) : "");
  let mode = $derived(takes ? modeOf(form, takes) : undefined);
  let license = $derived(takes ? MUSIC_LICENSES[takes.name] : undefined);

  // what a song depends on; the score counts only when it was the user's
  const keyOf = ({ score, singScore, seed: _, ...fields }: MusicForm) => JSON.stringify([fields, singScore ? score : null]);
  let moved = $derived(song !== null && (keyOf(form) !== keyOf(song.asked) || (form.seed != null && form.seed !== song.seed)));

  $effect(() => {
    const id = served && untrack(() => model?.model_id);
    let stale = false;
    takes = null;
    if (id) {
      musicCapabilities(id)
        .then((found) => {
          if (!stale) takes = found;
        })
        .catch((e) => console.error("Failed to read what the music model takes:", e));
    }
    return () => (stale = true);
  });

  const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
  const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

  let stage = $derived.by(() => {
    if (!progress) return "Waiting for the model";
    if (progress.stage === "rendering") return `Turning it into sound: step ${progress.done} of ${progress.total}`;
    if (progress.seconds_written > 0) return `Writing the song: ${clock(progress.seconds_written)} so far`;
    return takes && mode && mode !== "off" && !singsOwn(form, takes) ? "Writing the score" : "Writing the song";
  });

  function clear() {
    if (song?.url.startsWith("blob:")) URL.revokeObjectURL(song.url);
    song = null;
    status = "";
    failure = "";
  }

  onDestroy(() => {
    controller?.abort();
    clear();
  });

  function startNew() {
    clear();
    form = emptyMusicForm();
    jobsStore.current.music = null;
  }

  function open(job: Job) {
    const data = $state.snapshot(job.data) as unknown as MusicJob;
    clear();
    form = { ...emptyMusicForm(), ...data.form };
    song = {
      url: jobFileUrl(job, SONG_FILE),
      duration: data.duration,
      cut: data.cut,
      seed: data.seed,
      by: data.by,
      asked: { ...emptyMusicForm(), ...data.asked },
    };
    jobsStore.current.music = job.id;
  }

  async function generate() {
    if (!model || !takes || wrong) return;
    const accepts = takes;
    const asked = $state.snapshot(form) as MusicForm;
    const seed = asked.seed ?? randomSeed();
    busy = true;
    progress = null;
    status = "";
    failure = "";
    controller = new AbortController();
    const signal = controller.signal;
    const started = performance.now();
    elapsed = 0;
    const timer = setInterval(() => (elapsed = (performance.now() - started) / 1000), TICK_MS);
    try {
      const request = { model: model.model_id, seed, ...musicOptions(asked, accepts) };
      const reply = await composeStream(request, (now) => (progress = now), signal);
      const audio = await blobOf(`data:${reply.content_type};base64,${reply.audio}`);
      clear();
      if (!singsOwn(asked, accepts)) form.score = reply.score ?? "";
      song = {
        url: URL.createObjectURL(audio),
        duration: reply.duration,
        cut: reply.finish_reason === "length",
        seed,
        by: accepts.name,
        asked,
      };
      status = `Done in ${clock((performance.now() - started) / 1000)}`;
      await keep(song, audio);
    } catch (e) {
      if (signal.aborted) status = "Canceled";
      else failure = message(e);
    } finally {
      clearInterval(timer);
      busy = false;
      controller = null;
    }
  }

  async function keep({ url: _, ...made }: Song, audio: Blob) {
    const data: MusicJob = { form: $state.snapshot(form) as MusicForm, ...made };
    const sung = form.lyrics.split("\n").find((line) => line.trim() !== "" && !line.trim().startsWith("["));
    try {
      await jobsStore.save({ kind: "music", title: sung ?? form.style, slot: "music", data }, [{ name: SONG_FILE, blob: audio }]);
    } catch (e) {
      status += `; not kept: ${message(e)}`;
    }
  }

  // a section mark on a line of its own, where the cursor is
  function addSection(name: string) {
    const at = lyricsBox?.selectionStart ?? form.lyrics.length;
    const before = form.lyrics.slice(0, at);
    const gap = before === "" || before.endsWith("\n\n") ? "" : before.endsWith("\n") ? "\n" : "\n\n";
    const mark = `${gap}[${name}]\n`;
    form.lyrics = before + mark + form.lyrics.slice(at);
    // the textarea holds the new text only after the update
    setTimeout(() => {
      lyricsBox?.focus();
      lyricsBox?.setSelectionRange(at + mark.length, at + mark.length);
    });
  }

  const fileName = (of: Song) => {
    const sung = of.asked.lyrics.split("\n").find((line) => line.trim() !== "" && !line.trim().startsWith("[")) ?? of.asked.style;
    return `${sung.trim().replace(/[^\w-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40) || "song"}.wav`;
  };

  const field = "rounded-md border border-gray-300 bg-white px-2 py-1.5 text-sm disabled:opacity-50 dark:border-gray-700 dark:bg-gray-950";
  const plain = "rounded-md border border-gray-300 px-3 py-1.5 text-sm hover:bg-gray-100 disabled:opacity-50 dark:border-gray-700 dark:hover:bg-gray-800";
  const caption = "text-[11px] text-gray-500";
</script>

<div class="flex min-h-0 w-full flex-1 flex-col md:flex-row">
  <JobHistory kind="music" newLabel="New song" onOpen={open} onNew={startNew} {busy} />
  <div class="min-h-0 min-w-0 flex-1 overflow-y-auto">
    <div class="mx-auto flex w-full max-w-4xl flex-col gap-3 p-4">
      <SlotBar slot="music" />

      {#if takes}
        <section class="flex flex-col gap-1" aria-label="The model and its license">
          <h2 class="text-xl font-semibold">{takes.name}</h2>
          {#if license}
            <p class="text-xs text-gray-600 dark:text-gray-400">
              {license.text}
              {#each license.links as { label, url } (url)}
                <a class="mr-2 underline hover:text-blue-600" href={url} target="_blank" rel="noreferrer">{label}</a>{" "}
              {/each}
            </p>
          {/if}
        </section>
      {/if}

      <label class="flex flex-col gap-1">
        <span class={caption}>Style: genre, mood, instruments, voice, tempo</span>
        <textarea rows="2" class={field} bind:value={form.style} disabled={busy}></textarea>
      </label>

      <div class="flex flex-col gap-1">
        <div class="flex flex-wrap items-center gap-2 {caption}">
          <label for="music-lyrics">Lyrics{takes?.empty_lyrics ? " (can be empty)" : ""}</label>
          <span class="ml-auto">Add a section:</span>
          {#each SECTIONS as name (name)}
            <button class="hover:text-blue-600 disabled:opacity-50" onclick={() => addSection(name)} disabled={busy}>[{name}]</button>
          {/each}
        </div>
        <textarea id="music-lyrics" rows="10" class={field} bind:this={lyricsBox} bind:value={form.lyrics} disabled={busy}></textarea>
      </div>

      <div class="flex flex-wrap items-end gap-3">
        <label class="flex flex-col gap-1" title="A limit, not a target: the model ends a song itself">
          <span class={caption}>Longest length, seconds</span>
          <input type="number" min="1" max={takes?.max_duration} class="w-32 {field}" placeholder={takes ? `${takes.max_duration}` : ""} bind:value={form.maxDuration} disabled={busy} />
        </label>
        <label class="flex flex-col gap-1" title="The same seed and inputs repeat a song">
          <span class={caption}>Seed</span>
          <input type="number" min="0" step="1" class="w-32 {field}" placeholder="random" bind:value={form.seed} disabled={busy} />
        </label>
        {#if takes}
          <label class="flex flex-col gap-1" title="How closely the song follows what was asked; 1 is none">
            <span class={caption}>Guidance</span>
            <input type="number" min="0" max="20" step="any" class="w-24 {field}" placeholder={mode === takes.score_modes[0] ? `${takes.guidance_scale}` : "default"} bind:value={form.guidance} disabled={busy} />
          </label>
          <label class="flex flex-col gap-1" title="Steps from noise to sound">
            <span class={caption}>Steps</span>
            <input type="number" min="1" step="1" class="w-24 {field}" placeholder={`${takes.steps}`} bind:value={form.steps} disabled={busy} />
          </label>
          {#if takes.score_modes.length > 0}
            <label class="flex flex-col gap-1" title="What is written down before the song is sung">
              <span class={caption}>Score</span>
              <select class={field} value={mode} onchange={(e) => (form.scoreMode = e.currentTarget.value as ScoreMode)} disabled={busy}>
                {#each takes.score_modes as option (option)}
                  <option value={option}>{MODE_LABELS[option]}</option>
                {/each}
              </select>
            </label>
          {/if}
        {/if}
        {#if busy}
          <button class={plain} onclick={() => controller?.abort()}>Cancel</button>
        {:else}
          <button
            class="rounded-md bg-blue-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50"
            onclick={generate}
            disabled={!takes || wrong !== ""}
          >
            Generate
          </button>
        {/if}
      </div>

      {#if busy}
        <div class="flex flex-col gap-1">
          <div class="flex justify-between text-xs text-gray-600 dark:text-gray-300">
            <span role="status">{stage}</span>
            <span title="Since it was asked for">{clock(elapsed)}</span>
          </div>
          {#if progress?.stage === "rendering"}
            <div class="h-1.5 overflow-hidden rounded bg-gray-200 dark:bg-gray-800" role="progressbar" aria-label="Steps to sound" aria-valuemin={0} aria-valuemax={progress.total} aria-valuenow={progress.done}>
              <div class="h-full bg-green-600 transition-[width] duration-300" style="width: {(100 * progress.done) / Math.max(1, progress.total)}%"></div>
            </div>
          {:else}
            <div class="h-1.5 animate-pulse rounded bg-blue-400 dark:bg-blue-700" role="progressbar" aria-label="Writing"></div>
          {/if}
        </div>
      {:else}
        <div class="flex flex-wrap gap-2 text-xs text-gray-500">
          {#if !takes}<span>Load a music model first</span>{/if}
          {#if wrong}<span class="text-amber-700 dark:text-amber-300">{wrong}</span>{/if}
          {#if status}<span role="status">{status}</span>{/if}
        </div>
      {/if}
      {#if failure}<p class="text-xs text-red-700 dark:text-red-300" role="alert">{failure}</p>{/if}

      {#if song}
        <section class="flex flex-col gap-2 rounded-lg border border-gray-200 p-3 dark:border-gray-800" aria-label="The song">
          <div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-gray-500">
            <span class="text-sm font-semibold text-gray-800 dark:text-gray-100">Made with {song.by}</span>
            <span>{clock(song.duration)}</span>
            <span>
              Seed {song.seed}
              {#if form.seed !== song.seed}
                <button class="underline hover:text-blue-600 disabled:opacity-50" onclick={() => (form.seed = song!.seed)} disabled={busy}>Use it again</button>
              {/if}
            </span>
            {#if moved}<span class="text-amber-700 dark:text-amber-300">Changed since this song</span>{/if}
            <a class="ml-auto {plain} px-2 py-1 text-xs" href={song.url} download={fileName(song)}>Download WAV</a>
          </div>
          {#if song.cut}
            <p class="text-xs text-amber-700 dark:text-amber-300">The length limit cut this song off before its end.</p>
          {/if}
          <!-- svelte-ignore a11y_media_has_caption -->
          <audio class="w-full" controls src={song.url}></audio>
        </section>
      {/if}

      {#if takes && mode && mode !== "off"}
        <section class="flex flex-col gap-1" aria-label="The score">
          <div class="flex flex-wrap items-center gap-3 {caption}">
            <label for="music-score">Score, in ABC notation: {takes.name} writes one, or edit it or paste your own to sing</label>
            <label class="ml-auto flex items-center gap-1.5 text-sm text-gray-800 dark:text-gray-200">
              <input type="checkbox" class="accent-blue-600" bind:checked={form.singScore} disabled={busy} />
              Sing this score
            </label>
          </div>
          <textarea
            id="music-score"
            rows={form.score ? 12 : 3}
            class="font-mono {field}"
            spellcheck="false"
            bind:value={form.score}
            oninput={() => (form.singScore = form.score.trim() !== "")}
            disabled={busy}
          ></textarea>
        </section>
      {/if}
    </div>
  </div>
</div>
