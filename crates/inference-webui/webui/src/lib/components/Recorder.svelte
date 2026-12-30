<script lang="ts">
  import { onDestroy } from "svelte";
  import { Microphone, microphoneBlocked } from "../services/microphone";

  interface Props {
    /** Samples a second to ask the browser for. */
    rate: number;
    /** What the button says before anything is recorded. */
    label: string;
    disabled?: boolean;
    unprocessed?: boolean;
    /** Set while the microphone is open. */
    recording?: boolean;
    onStart?: (rate: number) => void;
    onChunk?: (pcm: Int16Array<ArrayBuffer>) => void;
    /** The recording, once stopped. Leaving the page's tab stops it too, and this is still called. */
    onStop: (recording: File | null, seconds: number) => void;
  }

  let { rate, label, disabled = false, unprocessed, recording = $bindable(false), onStart, onChunk, onStop }: Props = $props();

  // the meter's quietest level; its loudest is full scale
  const QUIETEST_DB = -60;

  const blocked = microphoneBlocked();
  let opening = $state(false);
  let level = $state(0);
  let seconds = $state(0);
  let error = $state("");
  let microphone: Microphone | null = null;
  let stopping: Microphone | null = null;
  let gone = false;
  // props cannot be read once the component is gone
  let handOver: Props["onStop"] = () => {};

  onDestroy(() => {
    gone = true;
    void stop();
  });

  async function start() {
    opening = true;
    error = "";
    try {
      const opened = await Microphone.open({ rate, unprocessed, onChunk: heard, onLost: () => void stop("The microphone was disconnected.") });
      if (gone) return opened.close();
      microphone = opened;
      handOver = onStop;
      level = seconds = 0;
      recording = true;
      onStart?.(opened.rate);
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    } finally {
      opening = false;
    }
  }

  function heard(pcm: Int16Array<ArrayBuffer>) {
    if (!microphone) return;
    level = Math.max(0, 1 - (20 * Math.log10(microphone.level || Number.MIN_VALUE)) / QUIETEST_DB);
    seconds = microphone.samples / microphone.rate;
    onChunk?.(pcm);
  }

  export async function stop(why = "") {
    const open = microphone;
    if (!open || open === stopping) return;
    stopping = open;
    recording = false;
    const wav = await open.stop();
    microphone = null;
    error = why || (wav ? "" : "Nothing was recorded.");
    handOver(wav && new File([wav], `${stamp(new Date())}.wav`, { type: "audio/wav" }), open.samples / open.rate);
  }

  const two = (value: number) => String(value).padStart(2, "0");
  const stamp = (at: Date) =>
    `Recording ${at.getFullYear()}-${two(at.getMonth() + 1)}-${two(at.getDate())} ${two(at.getHours())}.${two(at.getMinutes())}.${two(at.getSeconds())}`;
  const clock = (total: number) => `${Math.floor(total / 60)}:${two(Math.floor(total) % 60)}`;
</script>

<svelte:window onbeforeunload={(e) => recording && e.preventDefault()} />

{#if blocked}
  <span class="max-w-xl text-xs text-gray-500" role="note">Recording is off: {blocked}</span>
{:else}
  <div class="flex flex-wrap items-center gap-2">
    <button
      class="flex items-center gap-2 rounded-md border px-3 py-1.5 text-sm disabled:opacity-50 {recording
        ? 'border-red-400 text-red-600 hover:bg-red-50 dark:border-red-700 dark:text-red-400 dark:hover:bg-red-950/40'
        : 'border-gray-300 hover:bg-gray-100 dark:border-gray-700 dark:hover:bg-gray-800'}"
      onclick={() => (recording ? stop() : start())}
      disabled={!recording && (disabled || opening)}
    >
      <span class="h-2.5 w-2.5 bg-red-600 {recording ? 'rounded-xs' : 'rounded-full'}"></span>
      {recording ? "Stop recording" : opening ? "Waiting for the microphone..." : label}
    </button>
    {#if recording}
      <div
        class="h-2 w-32 overflow-hidden rounded bg-gray-200 dark:bg-gray-800"
        role="meter"
        aria-label="Microphone level"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(100 * level)}
      >
        <div class="h-full rounded bg-green-600 transition-[width] duration-100" style="width: {100 * level}%"></div>
      </div>
      <span class="font-mono text-xs text-gray-500">{clock(seconds)}</span>
    {/if}
    {#if error}<span class="text-xs text-red-600 dark:text-red-400" role="alert">{error}</span>{/if}
  </div>
{/if}
