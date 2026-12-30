<script lang="ts">
  import { percent } from "../services/decisions";
  import type { DecisionAnswer } from "../services/manager";

  // `names` are the options in the question's order, which an object with keys such as "2" does not keep
  let { answer, names }: { answer: DecisionAnswer; names: string[] } = $props();

  const word = (value: unknown) => (typeof value === "string" ? value : JSON.stringify(value));

  interface Bar {
    name: string;
    share: number;
    picked: boolean;
  }

  let bars = $derived.by((): Bar[] => {
    if (answer.type === "choice") {
      const holds = "choices" in answer ? answer.choices : [answer.choice];
      return names.map((name) => ({ name, share: answer.probabilities[name] ?? 0, picked: holds.includes(name) }));
    }
    if (answer.type === "score") {
      const shares = answer.probabilities;
      // between two levels, the most probable one says more than the nearest
      const likeliest = Object.keys(shares).reduce((a, b) => (shares[b] > shares[a] ? b : a));
      const level = Number.isInteger(answer.score) ? String(answer.score) : likeliest;
      return Object.entries(answer.legend).map(([key, text]) => ({
        name: `${key}: ${word(text)}`,
        share: answer.probabilities[key] ?? 0,
        picked: key === level,
      }));
    }
    if (answer.type === "noul") {
      return [
        { name: "yes", share: answer.noul, picked: answer.noul >= 0.5 },
        { name: "no", share: 1 - answer.noul, picked: answer.noul < 0.5 },
      ];
    }
    return [];
  });

  const amount = (value: number, unit: string | null) => `${value.toLocaleString("en", { maximumFractionDigits: 10 })}${unit ? ` ${unit}` : ""}`;

  let headline = $derived.by(() => {
    switch (answer.type) {
      case "choice":
        return "choices" in answer ? answer.choices.join(", ") || "None of them" : answer.choice;
      case "score":
        return Number.isInteger(answer.score) ? `Level ${answer.score}` : `Level ${answer.score.toFixed(2)}`;
      case "noul":
        return answer.noul >= 0.5 ? "Yes" : "No";
      case "number":
        if (answer.number != null) return amount(answer.number, answer.unit);
        return "text" in answer && answer.text != null ? "Not clear which number" : "Not in the state";
      case "date":
        if (answer.date != null) return answer.date;
        return answer.text != null ? "Not clear which date" : "Not in the state";
      case "text":
        return answer.text ?? "Not in the state";
      case "box":
        return answer.box ? "Found" : "Not in the picture";
      case "boxes":
        return answer.count === 0 ? "None in the picture" : `${answer.at_least ? "At least " : ""}${answer.count} found`;
    }
  });
</script>

<div class="flex min-w-0 flex-col gap-1.5 text-sm">
  <p class="font-medium break-words whitespace-pre-wrap">{headline}</p>
  {#if bars.length > 0}
    <div class="grid grid-cols-[minmax(4rem,auto)_minmax(4rem,1fr)_auto] items-center gap-x-2 gap-y-1 text-xs">
      {#each bars as bar, i (i)}
        <span class="max-w-48 truncate {bar.picked ? 'font-medium' : 'text-gray-600 dark:text-gray-400'}" title={bar.name}>{bar.name}</span>
        <span class="h-2 overflow-hidden rounded bg-gray-200 dark:bg-gray-800">
          <span class="block h-full rounded {bar.picked ? 'bg-blue-600' : 'bg-gray-400 dark:bg-gray-600'}" style="width: {100 * bar.share}%"></span>
        </span>
        <span class="text-right tabular-nums">{percent(bar.share)}</span>
      {/each}
    </div>
  {/if}
  {#if "interval" in answer}
    <p class="text-xs text-gray-500">80% likely from {amount(answer.interval[0], null)} to {amount(answer.interval[1], answer.unit)}</p>
  {/if}
  {#if (answer.type === "number" || answer.type === "date") && "text" in answer && answer.text != null}
    <p class="text-xs text-gray-500">Read from "{answer.text}"</p>
  {/if}
  {#if "path" in answer && answer.path}<p class="font-mono text-xs text-gray-500">{answer.path}</p>{/if}
  {#if "found" in answer}
    <p class="text-xs text-gray-500">
      {percent(answer.found)} likely to be {answer.type === "box" ? "in the picture" : "in the state"}
    </p>
  {/if}
  {#if answer.type === "boxes" && answer.boxes.length > 0}
    <p class="text-xs text-gray-500">Confidence in each: {answer.boxes.map((found) => percent(found.confidence)).join(", ")}</p>
  {/if}
  {#if "confidence" in answer && !(answer.type === "box" && !answer.box)}
    <p class="text-xs text-gray-500">Confidence {percent(answer.confidence)}</p>
  {/if}
</div>
