<script lang="ts">
  import { ranked, type Item } from "../services/search";

  let {
    title,
    model,
    items,
    scores,
    before = null,
    note = "",
  }: {
    title: string;
    model: string;
    items: Item[];
    /** An item's score, null for one that was not scored */
    scores: (number | null)[];
    /** The order to compare with, as the scores that make it */
    before?: (number | null)[] | null;
    note?: string;
  } = $props();

  // a long list is cut until asked for
  const SHOWN = 20;
  let all = $state(false);

  let order = $derived(ranked(scores));
  // places among the items both orders have, so one that only the first has moves no other
  let earlier = $derived(before ? ranked(before).filter((i) => scores[i] !== null) : null);

  // a reranker's scores may all be close to 0
  const SMALL = 0.001;
  const written = (score: number) => (score !== 0 && Math.abs(score) < SMALL ? score.toExponential(1) : score.toFixed(4));

  function moved(i: number, place: number): string {
    const was = earlier?.indexOf(i) ?? -1;
    if (was < 0) return "";
    return was === place ? "same place" : was > place ? `up ${was - place}` : `down ${place - was}`;
  }
</script>

<section class="flex min-w-0 flex-col gap-2" aria-label={title}>
  <h3 class="text-xs font-semibold tracking-wider text-gray-500 uppercase dark:text-gray-400">
    {title} <span class="font-mono font-normal tracking-normal normal-case">{model}</span>
  </h3>
  <ol class="flex flex-col gap-1.5">
    {#each all ? order : order.slice(0, SHOWN) as i, place (items[i].key)}
      {@const item = items[i]}
      {@const change = moved(i, place)}
      <li class="flex items-start gap-2 rounded-lg border border-gray-200 p-2 text-sm dark:border-gray-800">
        <span class="w-6 shrink-0 text-right font-medium text-gray-500">{place + 1}.</span>
        {#if item.media?.kind === "image"}
          <img src={item.media.url} alt={item.media.name} class="h-14 max-w-24 shrink-0 rounded object-contain" />
        {/if}
        <div class="min-w-0 flex-1">
          {#if item.media?.kind === "audio"}
            <audio class="mb-1 h-8 w-full max-w-64 dark:scheme-dark" controls preload="metadata" src={item.media.url} aria-label={item.media.name}></audio>
          {/if}
          {#if item.title}<p class="font-medium break-words">{item.title}</p>{/if}
          <p class="line-clamp-3 break-words whitespace-pre-wrap" title={item.text}>{item.text || item.media?.name}</p>
          <div class="mt-1 flex items-center gap-2 text-[11px] text-gray-500">
            <span>Item {i + 1}</span>
            <span class="h-1 w-24 overflow-hidden rounded bg-gray-200 dark:bg-gray-800">
              <span class="block h-full bg-blue-600" style="width: {100 * Math.min(1, Math.max(0, scores[i]!))}%"></span>
            </span>
            {#if change}
              <span class={change.startsWith("up") ? "text-green-700 dark:text-green-400" : change.startsWith("down") ? "text-amber-700 dark:text-amber-400" : ""}>{change}</span>
            {/if}
          </div>
        </div>
        <span class="shrink-0 font-mono text-xs tabular-nums">{written(scores[i]!)}</span>
      </li>
    {/each}
  </ol>
  {#if order.length > SHOWN}
    <button class="self-start text-xs text-gray-600 underline hover:text-blue-600 dark:text-gray-300" onclick={() => (all = !all)}>
      {all ? `Show the first ${SHOWN}` : `Show all ${order.length}`}
    </button>
  {/if}
  {#if note}<p class="text-xs text-gray-500">{note}</p>{/if}
</section>
