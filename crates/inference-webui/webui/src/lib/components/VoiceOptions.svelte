<script lang="ts">
  import { onDestroy } from "svelte";
  import Recorder from "./Recorder.svelte";
  import { managerStore } from "../stores/manager.svelte";
  import { transcribeStream, type SpeechCapabilities } from "../services/manager";
  import { label, type SpeechSettings } from "../services/speech";
  import { clipOf, readClip } from "../services/voiceClip";

  // `onChange` hears of every change to `settings`
  let {
    settings = $bindable(),
    takes,
    disabled,
    onChange,
  }: { settings: SpeechSettings; takes: SpeechCapabilities; disabled: boolean; onChange: () => void } = $props();

  const BLEND = "blend";
  // above every speech model's own rate
  const CLIP_RATE = 48_000;
  let blending = $state(false);
  let clipError = $state("");
  let hearing = $state(false);
  let recording = $state(false);
  let gone = false;

  onDestroy(() => (gone = true));

  let recognizer = $derived(managerStore.servedIn("transcription"));
  let cloning = $derived(takes.reference_audio !== "unused" && settings.clip !== null);
  let blend = $derived(takes.blends_voices && (blending || settings.voice.includes(",")));
  // a voice or language kept by a reading of another model
  let strangeVoice = $derived(settings.voice !== "" && !blend && !takes.voices.includes(settings.voice));
  let strangeLanguage = $derived(settings.language !== "" && !takes.languages.includes(settings.language));
  let ownVoice = $derived.by(() => {
    if (takes.voice === "required") return "Choose a voice";
    if (takes.invents_voice) return "Made up by the model";
    return takes.default_voice && !settings.language ? `Default (${takes.default_voice})` : "Default";
  });

  function pickVoice(choice: string) {
    blending = choice === BLEND;
    if (!blending) settings.voice = choice;
    onChange();
  }

  function chooseClip(input: HTMLInputElement) {
    const file = input.files?.[0];
    input.value = "";
    if (file) void useClip(file);
  }

  async function useClip(file: File) {
    clipError = "";
    try {
      const clip = await clipOf(file);
      dropClip();
      settings.clip = clip;
      onChange();
    } catch (e) {
      clipError = e instanceof Error ? e.message : String(e);
    }
  }

  function dropClip() {
    if (settings.clip?.url.startsWith("blob:")) URL.revokeObjectURL(settings.clip.url);
    settings.clip = null;
    settings.clipText = "";
    onChange();
  }

  async function hearWords() {
    const clip = settings.clip;
    if (!clip || !recognizer) return;
    hearing = true;
    clipError = "";
    try {
      const reply = await transcribeStream(recognizer.model_id, await readClip(clip));
      if (settings.clip?.id !== clip.id) return;
      settings.clipText = reply.text.trim();
      onChange();
    } catch (e) {
      clipError = e instanceof Error ? e.message : String(e);
    } finally {
      hearing = false;
    }
  }

  const field = "rounded-md border border-gray-300 bg-white px-2 py-1.5 text-sm disabled:opacity-50 dark:border-gray-700 dark:bg-gray-950";
  const plain = "rounded-md border border-gray-300 px-3 py-1.5 text-sm hover:bg-gray-100 disabled:opacity-50 dark:border-gray-700 dark:hover:bg-gray-800";
  const caption = "text-[11px] text-gray-500";
</script>

<div class="flex flex-wrap items-end gap-2">
  {#if takes.voice !== "unused"}
    <label class="flex flex-col gap-1">
      <span class={caption}>Voice</span>
      <select
        class="w-52 {field}"
        value={blend ? BLEND : settings.voice}
        onchange={(e) => pickVoice(e.currentTarget.value)}
        disabled={disabled || cloning}
        title={cloning ? "The clip's voice speaks" : undefined}
      >
        <option value="" disabled={takes.voice === "required"}>{ownVoice}</option>
        {#each takes.voices as voice (voice)}<option value={voice}>{voice}</option>{/each}
        {#if takes.blends_voices}<option value={BLEND}>Blend several...</option>{/if}
        {#if strangeVoice}<option value={settings.voice}>{settings.voice} (another model's)</option>{/if}
      </select>
    </label>
    {#if blend}
      <label class="flex flex-col gap-1">
        <span class={caption}>Voices to blend, separated by commas</span>
        <input class="w-60 {field}" placeholder={takes.voices.slice(0, 2).join(", ")} bind:value={settings.voice} onchange={onChange} {disabled} />
      </label>
    {/if}
  {/if}
  {#if takes.languages.length > 1}
    <label class="flex flex-col gap-1">
      <span class={caption}>Language</span>
      <select class="w-44 {field}" bind:value={settings.language} onchange={onChange} {disabled}>
        <option value="">Automatic</option>
        {#each takes.languages as language (language)}<option value={language}>{label(language)}</option>{/each}
        {#if strangeLanguage}<option value={settings.language}>{label(settings.language)} (another model's)</option>{/if}
      </select>
    </label>
  {/if}
  {#if takes.speed}
    <label class="flex flex-col gap-1">
      <span class={caption}>Speed</span>
      <input type="number" min="0.5" max="2" step="0.1" class="w-20 {field}" bind:value={settings.speed} onchange={onChange} {disabled} />
    </label>
  {/if}
  {#if takes.seed}
    <label class="flex flex-col gap-1" title="The same seed repeats a reading exactly">
      <span class={caption}>Seed (-1: random)</span>
      <input type="number" min="-1" step="1" class="w-28 {field}" bind:value={settings.seed} onchange={onChange} {disabled} />
    </label>
  {/if}
</div>

{#if takes.instructions !== "unused"}
  <label class="flex flex-col gap-1">
    <span class={caption}>{takes.instructions === "required" ? "Instructions: the voice, described" : "Instructions (optional)"}</span>
    <textarea
      class="min-h-10 resize-y {field}"
      rows="2"
      placeholder={takes.instruction_tags[0] ?? "A calm, low voice, speaking slowly"}
      bind:value={settings.instructions}
      onchange={onChange}
      {disabled}
    ></textarea>
    {#if takes.instruction_tags.length > 0}
      <span class={caption}>Separated by commas, any of: {takes.instruction_tags.join(", ")}</span>
    {/if}
  </label>
{/if}

{#if takes.reference_audio !== "unused"}
  <div class="flex flex-col gap-2 rounded-lg border border-gray-200 p-3 dark:border-gray-800" role="group" aria-label="Voice to clone">
    <div class="flex flex-wrap items-center gap-2">
      <label class="cursor-pointer {plain}" class:opacity-50={disabled || recording}>
        {settings.clip ? "Another clip..." : "Clone a voice..."}
        <input type="file" accept="audio/*,.wav,.mp3,.flac,.ogg" class="hidden" disabled={disabled || recording} onchange={(e) => chooseClip(e.currentTarget)} />
      </label>
      <Recorder
        rate={CLIP_RATE}
        label="Record a clip"
        unprocessed
        {disabled}
        bind:recording
        onStop={(file) => file && !gone && void useClip(file)}
      />
      {#if settings.clip}
        <audio class="h-9 w-full max-w-72 dark:scheme-dark" controls preload="metadata" src={settings.clip.url} aria-label="The clip of the voice"></audio>
        <span class="min-w-0 truncate text-xs text-gray-500">{settings.clip.name}</span>
        <button class={plain} onclick={dropClip} disabled={disabled || recording}>Remove</button>
      {/if}
    </div>
    {#if settings.clip && takes.reference_text !== "unused"}
      <label class="flex flex-col gap-1">
        <span class={caption}>
          What the clip says{takes.reference_text === "required" ? "" : " (optional)"}
        </span>
        <textarea class="min-h-10 resize-y {field}" rows="2" bind:value={settings.clipText} onchange={onChange} disabled={disabled || hearing}></textarea>
      </label>
      {#if recognizer}
        <button class="self-start {plain}" onclick={hearWords} disabled={disabled || hearing}>{hearing ? "Listening..." : "Fill in from the clip"}</button>
      {/if}
    {/if}
    {#if clipError}<p class="text-xs text-red-700 dark:text-red-300">{clipError}</p>{/if}
    <p class="text-xs text-gray-500">Clone a voice only with its owner's consent.</p>
  </div>
{/if}
