<script lang="ts">
  import type { Part } from "../services/decisions";

  // a text of the request, or another JSON value from a pasted one, which stays JSON until it is emptied
  let {
    value = $bindable(),
    label,
    placeholder = "",
    rows = 0,
    disabled = false,
  }: { value: Part; label: string; placeholder?: string; rows?: number; disabled?: boolean } = $props();

  function edit(text: string) {
    value = value.json && text !== "" ? { text, json: true } : { text };
  }

  const field = "min-w-0 flex-1 rounded-md border border-gray-300 bg-white px-2 py-1.5 text-sm disabled:opacity-50 dark:border-gray-700 dark:bg-gray-950";
</script>

<span class="flex min-w-0 flex-1 items-start gap-1">
  {#if rows > 0 || value.json}
    <textarea
      class="resize-y {field} {value.json ? 'font-mono text-xs' : ''}"
      rows={rows || 2}
      aria-label={label}
      {placeholder}
      value={value.text}
      oninput={(e) => edit(e.currentTarget.value)}
      {disabled}
    ></textarea>
  {:else}
    <input class={field} aria-label={label} {placeholder} value={value.text} oninput={(e) => edit(e.currentTarget.value)} {disabled} />
  {/if}
  {#if value.json}<span class="mt-2 text-[10px] text-gray-500" title="Sent as this JSON value rather than as text">JSON</span>{/if}
</span>
