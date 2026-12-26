"""Trains the MTP heads of a tiny published-layout checkpoint, so that they draft what the tiny model answers.

A random head's drafts are never taken, whatever is wrong with the engine that runs it. These heads predict one greedy
answer: the drafts of an engine that computes them the same way are all taken, and those of one that does not are
refused. To be sure of the second, they are also trained to miss a draft when they read the wrong side of a final
norm. (vLLM zeroes the first position's embedding and llama.cpp does not: the drafts have to be the same either way.)
The decoder block keeps its random weights; the projection and the norms around it, and the head's own output where it
has one, are fitted. llama.cpp's server then has to take every draft too.
"""

import json
import socket
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field

import torch

ANSWER = 25
# what the greedy answer leads by, so that 16-bit kernels give the same
LEAD = 0.04
# what each draft leads by after rounding to the stored type
DRAFT_LEAD = 1.0
STEPS = 1500
RATE = 3e-3
SERVER_START_SECONDS = 60


@dataclass
class Heads:
    # the checkpoint's names beside the block's own
    final_norm: str
    # a head's own output
    output: str | None
    # whether a draft reads the hidden states before the final norm, the stack's and the last head's
    pre_norm: bool
    window: int | None
    # vLLM zeroes the first position's embedding here
    masks_first: bool
    # drafts a step; past the heads there are, the last one drafts on
    drafts: int
    # a head's name, from its layer's number and its own
    name: str = "model.layers.{}"
    # the token embeddings the heads read, where they are not the stack's `embed_tokens`
    embeddings: str | None = None
    steps: int = STEPS
    # whether the norms of the two inputs start apart, so that a swap of them shows
    uneven_inputs: bool = False
    # the projection's and the input norms' names, where they are not DeepSeek's
    names: dict = field(default_factory=dict)


def answer(greedy, model, prompts, stops, tokens_known):
    """The first prompt whose greedy answer is clear, and the answer."""
    for prompt in prompts:
        tokens, rows = greedy(model, prompt)
        leads = [row[0] - row[1] for row in torch.tensor(rows[-ANSWER:]).topk(2).values]
        if min(leads) > LEAD and not set(tokens) & stops and max(tokens) < tokens_known:
            return prompt, tokens


def stored_name(heads, layer, i, part):
    return f"{heads.name.format(layer, i)}.{heads.names.get(part, part)}.weight"


def fitted(heads, layers, first, model, tensors, tokens, prompt_len, run_block, new_norm):
    """The heads' tensors, trained; `run_block(layer, xs, positions, mask)` runs a block."""
    stack, hidden = model.model, model.lm_head.weight.shape[1]
    seen = []
    hook = stack.norm.register_forward_hook(lambda _, args, out: seen.extend([args[0], out]))
    ids = torch.tensor(tokens)
    with torch.no_grad():
        model(input_ids=ids[None], past_key_values=None, use_cache=True)
        before, after = seen[0][0].float(), seen[1][0].float()
        # row p of a head pairs the state of token p with the embedding of the next
        table = tensors[f"{heads.embeddings}.weight"] if heads.embeddings else stack.embed_tokens.weight
        whole = table[ids].float()[1:]
        masked = whole.clone()
        masked[0] = 0
        embeddings = [masked, whole] if heads.masks_first else [whole]
    hook.remove()

    # whether an engine reads the stack's states, and a head's own, from before the final norm
    right = (heads.pre_norm, heads.pre_norm)
    mistakes = {"the stack's norm": (not heads.pre_norm, heads.pre_norm),
                "a head's norm": (heads.pre_norm, not heads.pre_norm)}

    parts = []
    for i in range(len(layers)):
        part = {key: tensors[stored_name(heads, first + i, i, key)]
                for key in ["eh_proj", "enorm", "hnorm", heads.final_norm]}
        # uneven, so that its two sides differ
        part[heads.final_norm] = part[heads.final_norm] + 0.7 * torch.randn(hidden)
        for norm in ["enorm", "hnorm"] if heads.uneven_inputs else []:
            part[norm] = part[norm] + 0.7 * torch.randn(hidden)
        if heads.output:
            part[heads.output] = tensors[stored_name(heads, first + i, i, heads.output)]
        parts.append({key: value.float().clone().requires_grad_() for key, value in part.items()})

    def normed(weight, xs):
        norm = new_norm(hidden)
        del norm.weight
        norm.weight = weight
        return norm(xs)

    # the last row before each draft, from the prompt's last token on
    starts = torch.arange(prompt_len - 1, len(tokens) - 1 - heads.drafts)

    def draft_logits(parts, stack_pre_norm, head_pre_norm, embeds=embeddings[0]):
        states = before if stack_pre_norm else after
        chained, out = [], []
        for step in range(heads.drafts):
            part, layer = parts[min(step, len(parts) - 1)], layers[min(step, len(parts) - 1)]
            length = int(starts[-1]) + 1 + step
            # each start's rows end with its drafted ones; what is before the first row is masked
            rows = starts[:, None] + step + torch.arange(1 - length, 1)
            drafted, real = rows > starts[:, None], rows >= 0
            rows = rows.clamp(min=0)
            state = states[rows]
            if step:
                state = torch.cat([state[:, :-step], torch.stack(chained, 1)], 1)
            assert drafted[:, -step:].all() if step else not drafted.any()
            xs = torch.cat([normed(part["enorm"], embeds[rows]), normed(part["hnorm"], state)], -1)
            xs = torch.nn.functional.linear(xs, part["eh_proj"])
            behind = torch.arange(length)[:, None] - torch.arange(length)
            seen_rows = (behind >= 0) & (behind < (heads.window or length + 1)) & real[:, None]
            seen_rows |= torch.eye(length, dtype=torch.bool)
            mask = torch.where(seen_rows, 0.0, torch.finfo(torch.float32).min)[:, None]
            # rotary positions count only relative to each other
            xs = run_block(layer, xs, torch.arange(length)[None], mask)[:, -1]
            final = normed(part[heads.final_norm], xs)
            chained.append(xs if head_pre_norm else final)
            out.append(torch.nn.functional.linear(final, part[heads.output] if heads.output else model.lm_head.weight))
        return torch.stack(out, 1)

    wanted = torch.stack([ids[starts + 2 + step] for step in range(heads.drafts)], 1)

    def leads(logits):
        others = logits.scatter(-1, wanted[..., None], -torch.inf).max(-1).values
        return logits.gather(-1, wanted[..., None])[..., 0] - others

    def refused(ahead, wrong):
        """What the draft a mistake moves most then leads by, among those made while all are taken, from each start."""
        rounds = [(ahead[first::heads.drafts + 1], wrong[first::heads.drafts + 1]) for first in range(heads.drafts + 1)]
        return torch.stack([row.flatten()[(kept - row).argmax()] for kept, row in rounds])

    weights = [value for part in parts for value in part.values()]
    optimizer = torch.optim.Adam(weights, RATE)
    for _ in range(heads.steps):
        loss = 0
        for embeds in embeddings:
            logits = draft_logits(parts, *right, embeds)
            loss = loss + torch.nn.functional.cross_entropy(logits.flatten(0, 1), wanted.flatten())
            loss = loss + torch.relu(2 * DRAFT_LEAD - leads(logits).min())
        ahead = leads(logits)
        for mistake in mistakes.values():
            wrong = refused(ahead, leads(draft_logits(parts, *mistake)))
            loss = loss + torch.relu(wrong + 2 * DRAFT_LEAD).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    stored = [{key: value.detach().bfloat16() for key, value in part.items()} for part in parts]
    with torch.no_grad():
        rounded = [{key: value.float() for key, value in part.items()} for part in stored]
        lead = min(leads(draft_logits(rounded, *right, embeds)).min() for embeds in embeddings)
        ahead = leads(draft_logits(rounded, *right))
        wrong = {name: refused(ahead, leads(draft_logits(rounded, *mistake))).max().item()
                 for name, mistake in mistakes.items()}
    print(f"MTP drafts lead by {lead:.3g} at least, loss {loss:.3g}; with a mistake one trails: {wrong}")
    assert lead > DRAFT_LEAD and max(wrong.values()) < -DRAFT_LEAD
    return {stored_name(heads, first + i, i, key): value
            for i, part in enumerate(stored) for key, value in part.items()}


def llama_cpp_acceptance(server, gguf, prompt, answer, drafts):
    """The answer of llama.cpp's server with the heads drafting, and the drafts it made and took."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    process = subprocess.Popen(
        [server, "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "-ngl", "0", "-c", "256", "-np", "1",
         "--no-warmup", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(drafts)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    body = {"prompt": prompt, "n_predict": len(answer), "temperature": 0, "return_tokens": True, "cache_prompt": False}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        for _ in range(SERVER_START_SECONDS):
            time.sleep(1)
            try:
                reply = json.load(urllib.request.urlopen(request, timeout=60))
                break
            except (urllib.error.HTTPError, urllib.error.URLError):
                if process.poll() is not None:
                    raise RuntimeError(process.stderr.read()[-2000:]) from None
        else:
            raise RuntimeError("llama-server never answered")
    finally:
        process.terminate()
        process.wait()
    timings = reply["timings"]
    return reply["tokens"], timings.get("draft_n", 0), timings.get("draft_n_accepted", 0)
