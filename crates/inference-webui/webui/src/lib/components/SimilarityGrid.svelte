<script lang="ts">
  import type { Item } from "../services/search";

  let { grid, items }: { grid: number[][]; items: Item[] } = $props();

  // above this many the cells are too narrow for their numbers
  const NUMBERED = 16;
  const DARK_CELL = 0.55;

  const nameOf = (i: number) => {
    const { title, text, media } = items[i];
    return [title, text || media?.name].filter(Boolean).join(": ");
  };
  // a model's similarities fill little of -1 to 1, so the colors span those between different items
  let range = $derived.by(() => {
    const values = grid.flatMap((row, i) => row.filter((_, j) => i !== j));
    return { low: Math.min(...values), high: Math.max(...values) };
  });
  const shade = (value: number) => (range.high > range.low ? Math.min(1, Math.max(0, (value - range.low) / (range.high - range.low))) : 0);
</script>

<div class="overflow-x-auto">
  <table class="border-separate border-spacing-0.5 text-[11px]">
    <thead>
      <tr>
        <td></td>
        {#each grid as _, j (j)}<th class="min-w-4 px-0.5 font-normal text-gray-500" scope="col" title={nameOf(j)}>{j + 1}</th>{/each}
      </tr>
    </thead>
    <tbody>
      {#each grid as row, i (i)}
        <tr>
          <th class="max-w-40 truncate pr-2 text-left font-normal text-gray-500 sm:max-w-64" scope="row" title={nameOf(i)}>{i + 1}. {nameOf(i)}</th>
          {#each row as value, j (j)}
            {@const strength = shade(value)}
            <td
              class="h-5 rounded-sm text-center tabular-nums {grid.length <= NUMBERED ? 'min-w-9 px-1' : 'min-w-4'} {i !== j && strength > DARK_CELL ? 'text-white' : ''}"
              style={i === j ? "" : `background: rgb(37 99 235 / ${0.06 + 0.94 * strength})`}
              title="{i + 1} and {j + 1}: {value.toFixed(4)}">{grid.length <= NUMBERED && i !== j ? value.toFixed(2) : ""}</td
            >
          {/each}
        </tr>
      {/each}
    </tbody>
  </table>
</div>
<p class="text-xs text-gray-500">
  The cosine similarity of every two items, {range.low.toFixed(2)} (pale) to {range.high.toFixed(2)} (dark).
</p>
