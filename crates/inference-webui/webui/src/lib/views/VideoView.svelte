<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import {
    cancelJob,
    deleteJob,
    followJob,
    getJob,
    isFinished,
    jobFileUrl,
    listJobs,
    submitVideo,
    type JobEvent,
    type JobRecord,
    type JobStatus,
    type Placement,
  } from "../services/queuedJobs";

  const POLL_MS = 5000;
  const TICK_MS = 1000;
  const VIDEO_FILE = "video/video.mp4";
  const AUDIO_FILE = "video/audio.wav";
  const PREVIEW_FILE = "video/preview.png";

  const PRESETS = [
    { label: "512 x 320 (fast)", width: 512, height: 320 },
    { label: "768 x 512 (default)", width: 768, height: 512 },
    { label: "1024 x 576 (16:9)", width: 1024, height: 576 },
    { label: "1280 x 704 (HD)", width: 1280, height: 704 },
  ] as const;

  const FRAME_COUNTS = [25, 49, 73, 97, 121] as const;
  const ISQ_OPTIONS = [
    { value: "", label: "None (checkpoint native)" },
    { value: "Q8_0", label: "Q8_0" },
    { value: "Q6K", label: "Q6K" },
    { value: "Q4K", label: "Q4K (lowest VRAM)" },
  ] as const;

  const BADGES: Record<JobStatus, string> = {
    queued: "bg-gray-200 text-gray-700 dark:bg-gray-800 dark:text-gray-300",
    running: "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300",
    succeeded: "bg-green-100 text-green-800 dark:bg-green-950 dark:text-green-300",
    failed: "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300",
    cancelled: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  };

  const STAGE_LABELS: Record<string, string> = {
    download: "Downloading weights",
    encode_prompt: "Encoding prompt (Gemma 4)",
    denoise_stage_1: "Denoising Stage 1",
    upsample_latents: "Upsampling latents (x2)",
    denoise_stage_2: "Refining Stage 2",
    decode_video: "Decoding video VAE",
    decode_audio: "Decoding audio VAE & vocoder",
    mux_video: "Muxing MP4",
  };

  let jobs = $state<JobRecord[]>([]);
  let selected = $state<JobRecord | null>(null);
  let prompt = $state("");
  let width = $state(768);
  let height = $state(512);
  let numFrames = $state(49);
  let fps = $state(24);
  let seed = $state<number | null>(42);
  let twoStage = $state(true);
  let generateAudio = $state(true);
  let preferInt8 = $state(true);
  let isq = $state("");
  let placement = $state<"" | Placement>("");
  let image = $state<File | null>(null);
  let imageUrl = $state<string | null>(null);
  let submitting = $state(false);
  let error = $state<string | null>(null);
  let now = $state(Date.now() / 1000);

  let stopFollowing: (() => void) | null = null;
  let pollTimer: ReturnType<typeof setInterval> | null = null;
  let tickTimer: ReturnType<typeof setInterval> | null = null;

  function setImage(file: File | null) {
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    image = file;
    imageUrl = file ? URL.createObjectURL(file) : null;
  }

  function onImageInput(e: Event) {
    const input = e.currentTarget as HTMLInputElement;
    setImage(input.files?.[0] ?? null);
  }

  function applyPreset(w: number, h: number) {
    width = w;
    height = h;
  }

  function jobPrompt(job: JobRecord): string {
    const p = job.request?.prompt;
    return typeof p === "string" && p.trim() ? p.trim() : job.id;
  }

  function formatDuration(seconds: number): string {
    const s = Math.max(0, Math.round(seconds));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return m > 0 ? `${m}m ${rem}s` : `${rem}s`;
  }

  function elapsed(job: JobRecord): string {
    const start = job.started_at ?? job.created_at;
    const end = job.finished_at ?? now;
    return formatDuration(end - start);
  }

  function upsert(record: JobRecord) {
    const idx = jobs.findIndex((j) => j.id === record.id);
    if (idx >= 0) {
      jobs[idx] = record;
    } else {
      jobs = [record, ...jobs];
    }
    if (selected?.id === record.id) {
      selected = record;
    }
  }

  function applyEvent(id: string, event: JobEvent) {
    const cur = selected?.id === id ? selected : jobs.find((j) => j.id === id);
    if (!cur) return;
    const next: JobRecord = {
      ...cur,
      stages: cur.stages.map((s) => ({ ...s })),
      previews: [...cur.previews],
    };
    if (event.type === "status") {
      next.status = event.status;
      if (event.status === "running" && !next.started_at) next.started_at = Date.now() / 1000;
    } else if (event.type === "waiting") {
      next.waiting = event.reason;
    } else if (event.type === "stage") {
      next.waiting = null;
      const last = next.stages[next.stages.length - 1];
      if (last && !last.finished_at) last.finished_at = Date.now() / 1000;
      next.stages.push({ name: event.name, total: event.total, done: 0, started_at: Date.now() / 1000 });
    } else if (event.type === "progress") {
      const last = next.stages[next.stages.length - 1];
      if (last) {
        last.done = event.done;
        last.total = event.total;
      }
    } else if (event.type === "preview") {
      next.previews.push({ stage: event.stage, caption: event.caption, file: event.file });
    } else if (event.type === "finished") {
      next.status = event.status;
      next.error = event.error ?? null;
      next.finished_at = Date.now() / 1000;
      void getJob(id).then(upsert, () => {});
    }
    upsert(next);
  }

  function selectJob(job: JobRecord) {
    stopFollowing?.();
    stopFollowing = null;
    selected = job;
    if (!isFinished(job.status)) {
      stopFollowing = followJob(
        job.id,
        (rec) => upsert(rec),
        (ev) => applyEvent(job.id, ev),
        () => {},
      );
    }
  }

  async function refresh() {
    try {
      const all = await listJobs();
      const videoJobs = all.filter((j) => j.kind === "video");
      jobs = videoJobs;
      if (selected) {
        const updated = videoJobs.find((j) => j.id === selected!.id);
        if (updated) selected = updated;
      } else if (videoJobs.length > 0) {
        selectJob(videoJobs[0]);
      }
    } catch {
      // server may still be starting
    }
  }

  async function handleSubmit() {
    if (!prompt.trim() || submitting) return;
    error = null;
    submitting = true;
    try {
      const rec = await submitVideo(
        {
          prompt: prompt.trim(),
          width,
          height,
          num_frames: numFrames,
          fps,
          seed: typeof seed === "number" && Number.isFinite(seed) ? seed : null,
          two_stage: twoStage,
          generate_audio: generateAudio,
          int8: preferInt8,
          isq: isq || null,
          placement: placement || null,
        },
        image,
      );
      upsert(rec);
      selectJob(rec);
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    } finally {
      submitting = false;
    }
  }

  async function handleCancel(job: JobRecord) {
    try {
      upsert(await cancelJob(job.id));
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    }
  }

  async function handleDelete(job: JobRecord) {
    try {
      await deleteJob(job.id);
      if (selected?.id === job.id) {
        stopFollowing?.();
        stopFollowing = null;
        selected = null;
      }
      jobs = jobs.filter((j) => j.id !== job.id);
      if (!selected && jobs.length > 0) selectJob(jobs[0]);
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    }
  }

  function hasOutput(job: JobRecord, file: string): boolean {
    return job.outputs.some((o) => o.file === file);
  }

  onMount(() => {
    void refresh();
    pollTimer = setInterval(() => void refresh(), POLL_MS);
    tickTimer = setInterval(() => {
      now = Date.now() / 1000;
    }, TICK_MS);
  });

  onDestroy(() => {
    stopFollowing?.();
    if (pollTimer) clearInterval(pollTimer);
    if (tickTimer) clearInterval(tickTimer);
    if (imageUrl) URL.revokeObjectURL(imageUrl);
  });
</script>

<div class="flex min-h-0 flex-1 flex-col md:flex-row">
  <!-- Left panel: generation controls + video job history -->
  <aside class="flex w-full shrink-0 flex-col border-b border-gray-200 bg-gray-50 md:w-96 md:border-r md:border-b-0 dark:border-gray-800 dark:bg-gray-900">
    <div class="flex-1 overflow-y-auto p-4 space-y-4">
      <div>
        <h2 class="text-sm font-semibold text-gray-900 dark:text-gray-100">Video generation (LTX-2.5)</h2>
        <p class="mt-0.5 text-xs text-gray-500 dark:text-gray-400">
          Synchronized audio-video clips queued on the GPU via <code>/v1/jobs</code>.
        </p>
      </div>

      <div class="space-y-1.5">
        <label for="video-prompt" class="block text-xs font-medium text-gray-700 dark:text-gray-300">Prompt</label>
        <textarea
          id="video-prompt"
          rows="4"
          bind:value={prompt}
          placeholder="Describe the scene, camera motion, lighting, and any speech or ambient sounds..."
          onkeydown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
              e.preventDefault();
              void handleSubmit();
            }
          }}
          class="w-full rounded-md border border-gray-300 bg-white px-2.5 py-2 text-sm text-gray-900 focus:border-blue-500 focus:outline-none dark:border-gray-700 dark:bg-gray-950 dark:text-gray-100"
        ></textarea>
      </div>

      <div class="space-y-1.5">
        <span class="block text-xs font-medium text-gray-700 dark:text-gray-300">Resolution</span>
        <div class="flex flex-wrap gap-1.5">
          {#each PRESETS as preset}
            <button
              type="button"
              onclick={() => applyPreset(preset.width, preset.height)}
              class="rounded border px-2 py-0.5 text-xs {width === preset.width && height === preset.height
                ? 'border-blue-500 bg-blue-50 text-blue-700 dark:bg-blue-950 dark:text-blue-300'
                : 'border-gray-300 bg-white text-gray-600 hover:bg-gray-100 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-300'}"
            >
              {preset.label}
            </button>
          {/each}
        </div>
        <div class="grid grid-cols-3 gap-2 pt-1">
          <label class="text-xs text-gray-600 dark:text-gray-400">
            Width
            <input
              type="number"
              step="64"
              min="256"
              max="3840"
              bind:value={width}
              class="mt-0.5 w-full rounded border border-gray-300 bg-white px-2 py-1 text-xs text-gray-900 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-100"
            />
          </label>
          <label class="text-xs text-gray-600 dark:text-gray-400">
            Height
            <input
              type="number"
              step="64"
              min="256"
              max="2176"
              bind:value={height}
              class="mt-0.5 w-full rounded border border-gray-300 bg-white px-2 py-1 text-xs text-gray-900 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-100"
            />
          </label>
          <label class="text-xs text-gray-600 dark:text-gray-400">
            Frames
            <select
              bind:value={numFrames}
              class="mt-0.5 w-full rounded border border-gray-300 bg-white px-2 py-1 text-xs text-gray-900 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-100"
            >
              {#each FRAME_COUNTS as count}
                <option value={count}>{count} ({((count - 1) / fps).toFixed(1)}s)</option>
              {/each}
            </select>
          </label>
        </div>
      </div>

      <div class="grid grid-cols-2 gap-2">
        <label class="text-xs text-gray-600 dark:text-gray-400">
          FPS
          <input
            type="number"
            min="8"
            max="60"
            step="1"
            bind:value={fps}
            class="mt-0.5 w-full rounded border border-gray-300 bg-white px-2 py-1 text-xs text-gray-900 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-100"
          />
        </label>
        <label class="text-xs text-gray-600 dark:text-gray-400">
          Seed
          <input
            type="number"
            bind:value={seed}
            placeholder="Random"
            class="mt-0.5 w-full rounded border border-gray-300 bg-white px-2 py-1 text-xs text-gray-900 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-100"
          />
        </label>
      </div>

      <div class="space-y-1.5">
        <label class="flex items-center gap-2 text-xs text-gray-700 dark:text-gray-300">
          <input type="checkbox" bind:checked={twoStage} class="rounded" />
          Two-stage x2 spatial latent upsampling
        </label>
        <label class="flex items-center gap-2 text-xs text-gray-700 dark:text-gray-300">
          <input type="checkbox" bind:checked={generateAudio} class="rounded" />
          Generate synchronized stereo audio
        </label>
        <label class="flex items-center gap-2 text-xs text-gray-700 dark:text-gray-300">
          <input type="checkbox" bind:checked={preferInt8} class="rounded" />
          Use INT8-convrot checkpoints (fits 24 GB GPU)
        </label>
      </div>

      <div class="grid grid-cols-2 gap-2">
        <label class="text-xs text-gray-600 dark:text-gray-400">
          ISQ quantization
          <select
            bind:value={isq}
            class="mt-0.5 w-full rounded border border-gray-300 bg-white px-2 py-1 text-xs text-gray-900 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-100"
          >
            {#each ISQ_OPTIONS as opt}
              <option value={opt.value}>{opt.label}</option>
            {/each}
          </select>
        </label>
        <label class="text-xs text-gray-600 dark:text-gray-400">
          Placement
          <select
            bind:value={placement}
            class="mt-0.5 w-full rounded border border-gray-300 bg-white px-2 py-1 text-xs text-gray-900 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-100"
          >
            <option value="">Server default</option>
            <option value="fastest">Fastest (evict busy)</option>
            <option value="when_quiet">When quiet</option>
            <option value="no_eviction">No eviction</option>
          </select>
        </label>
      </div>

      <div class="space-y-1.5">
        <span class="block text-xs font-medium text-gray-700 dark:text-gray-300">
          Conditioning image (optional, for I2V)
        </span>
        {#if imageUrl}
          <div class="relative inline-block">
            <img src={imageUrl} alt="Conditioning" class="h-20 rounded border border-gray-300 object-cover dark:border-gray-700" />
            <button
              type="button"
              onclick={() => setImage(null)}
              class="absolute -top-1.5 -right-1.5 rounded-full bg-gray-900 px-1.5 py-0.5 text-[10px] text-white"
            >
              x
            </button>
          </div>
        {:else}
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onchange={onImageInput}
            class="block w-full text-xs text-gray-600 file:mr-2 file:rounded file:border-0 file:bg-gray-200 file:px-2 file:py-1 file:text-xs file:font-medium dark:text-gray-400 dark:file:bg-gray-800 dark:file:text-gray-200"
          />
        {/if}
      </div>

      {#if error}
        <p class="rounded bg-red-50 px-2.5 py-1.5 text-xs text-red-700 dark:bg-red-950/60 dark:text-red-300">
          {error}
        </p>
      {/if}

      <button
        type="button"
        disabled={!prompt.trim() || submitting}
        onclick={() => void handleSubmit()}
        class="w-full rounded-md bg-blue-600 px-3 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
      >
        {submitting ? "Queuing..." : "Generate video"}
      </button>

      <!-- History list -->
      <div class="border-t border-gray-200 pt-3 dark:border-gray-800">
        <div class="mb-2 flex items-center justify-between">
          <span class="text-xs font-semibold tracking-wide text-gray-500 uppercase dark:text-gray-400">
            Recent videos ({jobs.length})
          </span>
        </div>
        {#if jobs.length === 0}
          <p class="text-xs text-gray-400 dark:text-gray-500">No video jobs yet.</p>
        {:else}
          <ul class="space-y-1.5">
            {#each jobs as job (job.id)}
              <li>
                <button
                  type="button"
                  onclick={() => selectJob(job)}
                  class="flex w-full items-start justify-between gap-2 rounded-md border p-2 text-left transition {selected?.id === job.id
                    ? 'border-blue-500 bg-white dark:bg-gray-950'
                    : 'border-transparent bg-white/60 hover:bg-white dark:bg-gray-950/40 dark:hover:bg-gray-950'}"
                >
                  <div class="min-w-0 flex-1">
                    <p class="truncate text-xs font-medium text-gray-900 dark:text-gray-100">
                      {jobPrompt(job)}
                    </p>
                    <p class="mt-0.5 text-[11px] text-gray-500 dark:text-gray-400">
                      {elapsed(job)}
                    </p>
                  </div>
                  <span class="shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium {BADGES[job.status]}">
                    {job.status}
                  </span>
                </button>
              </li>
            {/each}
          </ul>
        {/if}
      </div>
    </div>
  </aside>

  <!-- Right panel: player, live stage progress, outputs -->
  <section class="flex min-h-0 flex-1 flex-col overflow-y-auto bg-white p-6 dark:bg-gray-950">
    {#if !selected}
      <div class="flex flex-1 flex-col items-center justify-center text-center text-gray-400 dark:text-gray-500">
        <p class="text-sm font-medium">Enter a prompt to generate a synchronized audio-video clip.</p>
        <p class="mt-1 text-xs">Powered by Lightricks LTX-2.5 with automatic GPU leasing and stage offloading.</p>
      </div>
    {:else}
      <div class="mx-auto flex w-full max-w-4xl flex-col gap-4">
        <div class="flex items-start justify-between gap-4">
          <div class="min-w-0">
            <div class="flex items-center gap-2">
              <span class="rounded px-2 py-0.5 text-xs font-medium {BADGES[selected.status]}">
                {selected.status}
              </span>
              <span class="text-xs text-gray-500 dark:text-gray-400">{selected.id}</span>
              <span class="text-xs text-gray-500 dark:text-gray-400">{elapsed(selected)}</span>
            </div>
            <p class="mt-1.5 text-sm text-gray-900 dark:text-gray-100">{jobPrompt(selected)}</p>
          </div>
          <div class="flex shrink-0 gap-2">
            {#if !isFinished(selected.status)}
              <button
                type="button"
                onclick={() => void handleCancel(selected!)}
                class="rounded border border-amber-400 px-2.5 py-1 text-xs font-medium text-amber-700 hover:bg-amber-50 dark:text-amber-300 dark:hover:bg-amber-950/40"
              >
                Cancel
              </button>
            {:else}
              <button
                type="button"
                onclick={() => void handleDelete(selected!)}
                class="rounded border border-gray-300 px-2.5 py-1 text-xs font-medium text-gray-600 hover:bg-gray-100 dark:border-gray-700 dark:text-gray-300 dark:hover:bg-gray-900"
              >
                Delete
              </button>
            {/if}
          </div>
        </div>

        {#if selected.waiting && !isFinished(selected.status)}
          <div class="rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
            Waiting: {selected.waiting}
          </div>
        {/if}

        {#if selected.error}
          <div class="rounded-md bg-red-50 px-3 py-2 text-xs text-red-700 dark:bg-red-950/50 dark:text-red-300">
            {selected.error}
          </div>
        {/if}

        <!-- Generated video player -->
        {#if selected.status === "succeeded" && hasOutput(selected, VIDEO_FILE)}
          <div class="overflow-hidden rounded-lg border border-gray-200 bg-black shadow-sm dark:border-gray-800">
            <!-- svelte-ignore a11y_media_has_caption -->
            <video
              src={jobFileUrl(selected.id, VIDEO_FILE)}
              poster={hasOutput(selected, PREVIEW_FILE) ? jobFileUrl(selected.id, PREVIEW_FILE) : undefined}
              controls
              autoplay
              loop
              playsinline
              class="max-h-[65vh] w-full object-contain"
            ></video>
          </div>

          <div class="flex flex-wrap items-center gap-2">
            <a
              href={jobFileUrl(selected.id, VIDEO_FILE)}
              download="{selected.id}.mp4"
              class="rounded-md bg-gray-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-gray-800 dark:bg-gray-100 dark:text-gray-900 dark:hover:bg-gray-200"
            >
              Download MP4
            </a>
            {#if hasOutput(selected, AUDIO_FILE)}
              <a
                href={jobFileUrl(selected.id, AUDIO_FILE)}
                download="{selected.id}.wav"
                class="rounded-md border border-gray-300 px-3 py-1.5 text-xs font-medium text-gray-700 hover:bg-gray-50 dark:border-gray-700 dark:text-gray-200 dark:hover:bg-gray-900"
              >
                Download WAV
              </a>
            {/if}
            {#if hasOutput(selected, PREVIEW_FILE)}
              <a
                href={jobFileUrl(selected.id, PREVIEW_FILE)}
                download="{selected.id}.png"
                class="rounded-md border border-gray-300 px-3 py-1.5 text-xs font-medium text-gray-700 hover:bg-gray-50 dark:border-gray-700 dark:text-gray-200 dark:hover:bg-gray-900"
              >
                Preview frame
              </a>
            {/if}
          </div>
        {/if}

        <!-- Stage progress -->
        {#if selected.stages.length > 0}
          <div class="rounded-lg border border-gray-200 p-4 dark:border-gray-800">
            <h3 class="mb-2.5 text-xs font-semibold tracking-wide text-gray-500 uppercase dark:text-gray-400">
              Pipeline stages
            </h3>
            <div class="space-y-2">
              {#each selected.stages as stage}
                {@const pct = stage.total > 0 ? Math.min(100, Math.round((stage.done / stage.total) * 100)) : stage.finished_at ? 100 : 0}
                <div>
                  <div class="flex items-center justify-between text-xs">
                    <span class="font-medium text-gray-800 dark:text-gray-200">
                      {STAGE_LABELS[stage.name] ?? stage.name}
                    </span>
                    <span class="text-gray-500 dark:text-gray-400">
                      {#if stage.total > 0}
                        {stage.done} / {stage.total}
                      {:else if stage.finished_at}
                        done
                      {:else}
                        running...
                      {/if}
                    </span>
                  </div>
                  <div class="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-gray-200 dark:bg-gray-800">
                    <div
                      class="h-full rounded-full transition-all {stage.finished_at ? 'bg-green-500' : 'bg-blue-500'}"
                      style="width: {pct}%"
                    ></div>
                  </div>
                </div>
              {/each}
            </div>
          </div>
        {/if}
      </div>
    {/if}
  </section>
</div>
