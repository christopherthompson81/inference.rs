<script lang="ts">
  import DecisionPart from "./DecisionPart.svelte";
  import { QUESTION_TYPES, type Question } from "../services/decisions";
  import type { DecisionCapabilities, QuestionType } from "../services/manager";

  let {
    question = $bindable(),
    takes,
    disabled,
  }: { question: Question; takes: DecisionCapabilities | null; disabled: boolean } = $props();

  // a type the model does not answer stays listed while a question has it, so an older request still shows
  let types = $derived(QUESTION_TYPES.filter((type) => !takes || takes.types.includes(type.id) || type.id === question.type));
  let hint = $derived(QUESTION_TYPES.find((type) => type.id === question.type)!.hint);
  let asks = $derived(question.type === "box" ? "What to find" : question.type === "boxes" ? "What to find every one of" : "The question");

  const field = "rounded-md border border-gray-300 bg-white px-2 py-1.5 text-sm disabled:opacity-50 dark:border-gray-700 dark:bg-gray-950";
  const caption = "text-[11px] text-gray-500";
  const small = "rounded px-1.5 py-1 text-xs text-gray-500 hover:text-blue-600 disabled:opacity-50";
</script>

<div class="flex min-w-0 flex-col gap-2">
  <div class="flex flex-wrap items-end gap-2">
    <label class="flex min-w-32 flex-1 flex-col gap-1">
      <span class={caption}>Name</span>
      <input class="min-w-0 font-mono {field}" bind:value={question.id} {disabled} />
    </label>
    <label class="flex flex-col gap-1">
      <span class={caption}>Type</span>
      <select
        class={field}
        title={hint}
        value={question.type}
        onchange={(e) => (question.type = e.currentTarget.value as QuestionType)}
        {disabled}
      >
        {#each types as type (type.id)}<option value={type.id}>{type.label}</option>{/each}
      </select>
    </label>
  </div>
  <DecisionPart bind:value={question.instructions} label={asks} placeholder="{asks}: {hint.toLowerCase()}" rows={2} {disabled} />

  {#if question.type === "choice"}
    <div class="flex flex-col gap-1" role="group" aria-label="Options">
      <span class={caption}>Options, each with a description if its name does not say enough</span>
      {#each question.options as option, i (i)}
        <div class="flex items-start gap-1">
          <input class="w-1/3 min-w-0 {field}" aria-label="Option {i + 1}" placeholder="Option {i + 1}" bind:value={option.name} {disabled} />
          <DecisionPart bind:value={option.description} label="Description of option {i + 1}" placeholder="Description" {disabled} />
          <button class={small} aria-label="Remove option {i + 1}" onclick={() => question.options.splice(i, 1)} {disabled}>&times;</button>
        </div>
      {/each}
      <div class="flex flex-wrap items-center gap-3">
        <button class={small} onclick={() => question.options.push({ name: "", description: { text: "" } })} {disabled}>Add an option</button>
        {#if !takes || takes.multiple}
          <label class="flex items-center gap-1.5 text-xs">
            <input type="checkbox" class="accent-blue-600" bind:checked={question.multiple} {disabled} />
            Any number may hold
          </label>
        {/if}
      </div>
    </div>
  {:else if question.type === "score"}
    <div class="flex flex-col gap-1" role="group" aria-label="Levels">
      <span class={caption}>Levels, the lowest first</span>
      {#each question.levels as _, i (i)}
        <div class="flex items-start gap-1">
          <span class="w-5 py-1.5 text-right text-xs text-gray-500">{i}</span>
          <DecisionPart bind:value={question.levels[i]} label="Level {i}" placeholder="Level {i}" {disabled} />
          <button class={small} aria-label="Remove level {i}" onclick={() => question.levels.splice(i, 1)} {disabled}>&times;</button>
        </div>
      {/each}
      <button class="self-start {small}" onclick={() => question.levels.push({ text: "" })} {disabled}>Add a level</button>
    </div>
  {:else if question.type === "noul"}
    <div class="flex flex-col gap-1" role="group" aria-label="What yes and no mean">
      <span class={caption}>What yes and no mean (optional)</span>
      <div class="flex gap-1">
        <DecisionPart bind:value={question.yes} label="What yes means" placeholder="Yes" {disabled} />
        <DecisionPart bind:value={question.no} label="What no means" placeholder="No" {disabled} />
      </div>
    </div>
  {:else if question.type === "number"}
    <div class="flex flex-wrap items-end gap-2">
      <label class="flex flex-col gap-1">
        <span class={caption}>Where it comes from</span>
        <select class={field} value={question.estimate ? "range" : "state"} onchange={(e) => (question.estimate = e.currentTarget.value === "range")} {disabled}>
          <option value="state">Read from the state</option>
          <option value="range">Estimated in a range</option>
        </select>
      </label>
      {#if question.estimate}
        <label class="flex flex-col gap-1"><span class={caption}>Lowest</span><input type="number" step="any" class="w-20 {field}" bind:value={question.low} {disabled} /></label>
        <label class="flex flex-col gap-1"><span class={caption}>Highest</span><input type="number" step="any" class="w-20 {field}" bind:value={question.high} {disabled} /></label>
        <label class="flex flex-col gap-1" title="How far apart the values are; it has to divide the range"><span class={caption}>Step</span><input type="number" step="any" min="0" class="w-20 {field}" bind:value={question.step} {disabled} /></label>
      {/if}
      <label class="flex flex-col gap-1"><span class={caption}>Unit (optional)</span><input class="w-28 {field}" placeholder="days" bind:value={question.unit} {disabled} /></label>
    </div>
  {:else if question.type === "boxes"}
    <label class="flex flex-col gap-1 self-start">
      <span class={caption}>At most (1 to 16; empty: 16)</span>
      <input type="number" min="1" max="16" class="w-24 {field}" bind:value={question.max} {disabled} />
    </label>
  {/if}
</div>
