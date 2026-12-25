#!/usr/bin/env python3
"""Regenerates the goldens of crates/inference-protocol/src/tools/reply_tests.rs: replies as models write them, with the
reasoning, content and calls that the reference reads from them.

Each argument is a directory with that repository's small files, and only the ones given are regenerated:
  --kimi-k3          encoding_k3.py writes the replies; K3 publishes no decoder, so vLLM's parser reads them
  --deepseek-v32     encoding/ writes and reads them
  --deepseek-v4      encoding/ writes and reads them
  --deepseek-v41     encoding/ writes and reads them
  --minimax-text-01  the function call guide says what a call looks like
  --minimax-m1       docs/function_call_guide.md says what a reply looks like, and has the parser for its calls
  --minimax-m2       chat_template.jinja writes the replies, vLLM's parser reads them
  --minimax-m3       chat_template.jinja writes the replies, vLLM's parser reads them
  --command-3        Command A Reasoning's format, whose template is not ours to keep: any directory will do
  --command-4        North Mini's chat_template.jinja, which the tests keep as it is, says what a reply looks like

Cohere's own parser, the package cohere-melody, reads the replies of the last two.

Run it with a Python that has vLLM where the reference is vLLM's parser. Read an encoder before running this: it imports
them. The conversations are ours.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
GOLDENS = ROOT / "crates/inference-protocol/testdata/reply_goldens"
QUESTION = {"role": "user", "content": "Go."}


def tool(name, properties):
    parameters = {"type": "object", "properties": properties}
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


TOOLS = [
    tool(
        "get_weather",
        {
            "place": {"type": "string"},
            "days": {"type": "integer"},
            "exact": {"type": "boolean"},
            "unit": {"type": ["string", "null"]},
        },
    ),
    tool(
        "write_file",
        {
            "path": {"type": "string"},
            "text": {"type": "string"},
            "options": {
                "type": "object",
                "properties": {
                    "mode": {"type": "integer"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
            },
            "lines": {"type": "array", "items": {"type": "integer"}},
        },
    ),
    tool("list_trips", {}),
]

UNICODE = "\u00e9t\u00e9 \u2708 \U0001f600 \u65e5\u672c"
# what other models' markup looks like, and the start of nearly every marker
LOOKALIKES = (
    'a < b && c > d, <b>bold</b>, </, <|, <|op, <think, </thin, <tool_call>, <invoke name="x">, </parameter>, '
    '<\uff5c, <|DSML|tool_calls>, ]<], call tool="x" index="1"'
)
QUOTED = 'He said "hi" \\ and\n\tleft.\n\n{"a": 1}\n'


def call(name, **arguments):
    return name, json.dumps(arguments, ensure_ascii=False)


TYPED = {"place": "Oslo", "days": 3, "exact": True}
NESTED = {
    "options": {"mode": 420, "tags": ["a", 'b "c"', UNICODE]},
    "lines": [3, 1, 2],
}

# name, reasoning, content, calls
REPLIES = [
    ("a plain answer", None, "Hello there.", []),
    ("an answer after reasoning", "Short one.", "Hello there.", []),
    ("unicode", UNICODE, UNICODE, []),
    ("lookalikes", LOOKALIKES, LOOKALIKES, []),
    ("quotes and newlines", QUOTED, QUOTED, []),
    ("a call without text", "I need it.", "", [call("get_weather", place="Oslo")]),
    (
        "a call after text",
        "I need it.",
        "Let me look.",
        [call("get_weather", place="Oslo")],
    ),
    (
        "a call without reasoning",
        None,
        "Let me look.",
        [call("get_weather", place="Oslo")],
    ),
    (
        "several calls",
        "Three things.",
        "One moment.",
        [
            call("get_weather", place="Oslo", days=3, exact=True),
            call("list_trips"),
            call("get_weather", place="Rome", days=-1, exact=False),
        ],
    ),
    ("typed values", "x", "", [call("get_weather", **TYPED)]),
    (
        "empty containers",
        "x",
        "",
        [call("write_file", path="a", options={}, lines=[])],
    ),
    ("no arguments", "x", "", [call("list_trips")]),
    ("an empty string", "x", "", [call("write_file", path="", text="")]),
    ("strings that look typed", "x", "", [call("write_file", path="null", text="12")]),
    ("quotes in a string", "x", "", [call("write_file", path="a.txt", text=QUOTED)]),
    (
        "lookalikes in a string",
        "x",
        "",
        [call("write_file", path="a <b>", text=LOOKALIKES)],
    ),
    ("unicode in a string", "x", "", [call("write_file", path=UNICODE, text=UNICODE)]),
    ("nested values", "x", "", [call("write_file", path="a", **NESTED)]),
]


def message(reasoning, content, calls):
    reply = {"role": "assistant", "content": content}
    if reasoning is not None:
        reply["reasoning_content"] = reasoning
    if calls:
        reply["tool_calls"] = [
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            for index, (name, arguments) in enumerate(calls)
        ]
    return reply


def import_encoder(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def entry(name, opened, reply, read, written=False):
    """`opened` is how the prompt ends, `read` what the reference reads from `reply`, `written` whether the model's
    own encoder would write it for just that."""
    reasoning, content, calls = read
    return {
        "name": name,
        "opened": opened,
        "reply": reply,
        "reasoning": reasoning or "",
        "content": content or "",
        "calls": [{"name": n, "arguments": a} for n, a in calls or []],
        "written": written,
    }


def encoded(render, end):
    """The shared replies as the model's encoder writes them after a prompt, and what they were written from.

    `render(messages, thinking)` gives the prompt for the messages, ready for a reply if the last one is the user's.
    """
    cases = []
    for name, reasoning, content, calls in REPLIES:
        thinking = reasoning is not None
        prompt = render([QUESTION], thinking)
        full = render([QUESTION, message(reasoning, content, calls)], thinking)
        if not full.startswith(prompt):
            continue  # the prompt always opens the reasoning
        reply = full[len(prompt) :]
        assert reply.endswith(end), name
        parts = (reasoning, content, calls)
        cases.append((name, prompt[-24:], reply.removesuffix(end), parts, thinking))
    return cases


def vllm_reader(parser, tokens):
    """Reads a reply with one of vLLM's parsers over a tokenizer that knows only bytes and `tokens`."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_tokens([AddedToken(token, normalized=False) for token in tokens])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
    request = ChatCompletionRequest(
        messages=[QUESTION], model="m", tools=TOOLS, tool_choice="auto"
    )

    def read(reply, **options):
        reader = parser(tokenizer, request.tools, **options)
        reasoning, content, calls = reader.parse(reply, request, enable_auto_tools=True)
        return reasoning, content, [(c.name, c.arguments) for c in calls or []]

    return read


def without_cut_marker(read, *starts):
    """vLLM shows the marker a reply was cut off in, once nothing more can complete it; we do not."""
    reasoning, content, calls = read

    def shown(text):
        text = text or ""
        cut = min((at for s in starts if (at := text.find(s)) >= 0), default=len(text))
        return text[:cut]

    return shown(reasoning), shown(content), calls


def same(read, expected, by_value=False):
    def plain(parts):
        reasoning, content, calls = parts
        if by_value:
            calls = [(name, json.loads(arguments)) for name, arguments in calls]
        return reasoning or "", content or "", calls

    return plain(read) == plain(expected)


def kimi_k3(directory):
    from vllm.parser.kimi_k3 import KimiK3Parser
    from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser
    from vllm.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser

    encoder = import_encoder(directory / "encoding_k3.py")

    class Parser(KimiK3Parser):
        reasoning_parser_cls = KimiK3ReasoningParser
        tool_parser_cls = KimiK3ToolParser

    def render(messages, thinking):
        ready = messages[-1]["role"] == "user"
        segments = encoder.build_chat_segments(
            messages, thinking=thinking, add_generation_prompt=ready
        )
        return "".join(segment.text for segment in segments)

    read = vllm_reader(Parser, ["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"])
    think, response = "<|open|>think<|sep|>", "<|open|>response<|sep|>"
    cases = []
    for name, opened, reply, expected, thinking in encoded(render, "<|end_of_msg|>"):
        found = read(reply, chat_template_kwargs={"thinking": thinking})
        assert same(found, expected), (name, found, expected)
        cases.append(entry(name, opened, reply, found, written=True))

    def argument(key, kind, value):
        return f'<|open|>argument key="{key}" type="{kind}"<|sep|>{value}<|close|>argument<|sep|>'

    def called(name, *arguments, index=1):
        body = "".join(arguments)
        return f'<|open|>call tool="{name}" index="{index}"<|sep|>{body}<|close|>call<|sep|>'

    oslo = called("get_weather", argument("place", "string", "Oslo"))
    answered = f"Hm.<|close|>think<|sep|>{response}Hi.<|close|>response<|sep|>"
    tools = "<|open|>tools<|sep|>"
    # by hand: what the encoder never writes, and replies that stop early
    others = [
        ("reasoning that is cut off", think, "Hm, <b"),
        ("cut off in the marker after the reasoning", think, "Hm.<|close|>think"),
        ("cut off between the sections", think, "Hm.<|close|>think<|sep|>"),
        (
            "cut off in the marker of the response",
            think,
            "Hm.<|close|>think<|sep|><|open|>respon",
        ),
        ("a response that is cut off", think, f"Hm.<|close|>think<|sep|>{response}Hi"),
        ("cut off in the marker after the response", response, "Hi.<|close|>res"),
        ("cut off in the marker of the calls", think, answered + "<|open|>too"),
        ("cut off in the first call", think, answered + tools + oslo[:70]),
        ("cut off in the second call", think, answered + tools + oslo + oslo[:90]),
        ("cut off after the calls", think, answered + tools + oslo),
        (
            "calls straight after the reasoning",
            think,
            f"Hm.<|close|>think<|sep|>{tools}{oslo}<|close|>tools<|sep|>",
        ),
        (
            "a value that is not the JSON it claims",
            think,
            answered
            + tools
            + called("get_weather", argument("days", "number", "3 or 4"))
            + "<|close|>tools<|sep|>",
        ),
        (
            "numbers and names as written",
            think,
            answered
            + tools
            + called(
                "get_weather", argument("a &quot;b&quot; &amp;amp;", "null", "null")
            )
            + "<|close|>tools<|sep|>",
        ),
    ]
    for name, opened, reply in others:
        found = read(reply, chat_template_kwargs={"thinking": opened == think})
        cases.append(entry(name, opened, reply, without_cut_marker(found, "<|")))
    return cases


def deepseek(directory, encoder, wrapper, space=""):
    encoder = import_encoder(directory / "encoding" / encoder)
    end = encoder.eos_token

    def mode(thinking):
        return "thinking" if thinking else "chat"

    def read(reply, thinking):
        found = encoder.parse_message_from_completion_text(reply + end, mode(thinking))
        calls = [call["function"] for call in found["tool_calls"]]
        calls = [(c["name"], c["arguments"]) for c in calls]
        return found["reasoning_content"], found["content"], calls

    def render(messages, thinking):
        return encoder.encode_messages(messages, thinking_mode=mode(thinking))

    cases = []
    for name, opened, reply, expected, thinking in encoded(render, end):
        found = read(reply, thinking)
        assert same(found, expected), (name, found, expected)
        cases.append(entry(name, opened, reply, found, written=True))

    dsml = f"\uff5cDSML\uff5c{space}"

    def parameter(key, is_string, value):
        return f'<{dsml}parameter name="{key}" string="{is_string}">{value}</{dsml}parameter>\n'

    def invoke(name, *parameters):
        return f'<{dsml}invoke name="{name}">\n{"".join(parameters)}</{dsml}invoke>\n'

    oslo = invoke("get_weather", parameter("place", "true", "Oslo"))
    opener, closer = f"<{dsml}{wrapper}>\n", f"</{dsml}{wrapper}>"
    answered = f"Hm.</think>Hi.\n\n{opener}"
    # by hand: what the encoder never writes; the decoder reads them with the last part in place of what follows it
    others = [
        (
            "cut off in the marker of the calls",
            "Hm.</think>Hi.",
            f"\n\n<{dsml}{wrapper[:4]}",
            "",
        ),
        ("cut off after the marker of the calls", answered, "", closer),
        ("cut off in the first call", answered, oslo[:60], closer),
        ("cut off in the second call", answered + oslo, oslo[:-9], closer),
        ("cut off after the calls", answered + oslo, "", closer),
        ("cut off in the end of the calls", answered + oslo, closer[:-4], closer),
        (
            "more newlines before the calls",
            f"Hm.</think>Hi.\n\n\n{opener}{oslo}{closer}",
            "",
            "",
        ),
        (
            "numbers as written",
            answered
            + invoke(
                "get_weather",
                parameter("days", "false", "1.50"),
                parameter("x", "false", "[1e2,  2]"),
            )
            + closer,
            "",
            "",
        ),
        (
            "other closing tags in a string",
            answered
            + invoke(
                "write_file",
                parameter(
                    "text", "true", f"</{dsml}invoke>\n{closer}\n<{dsml}invoke name="
                ),
            )
            + closer,
            "",
            "",
        ),
    ]
    for name, kept, lost, closing in others:
        found = read(kept + closing, True)
        cases.append(entry(name, "<think>", kept + lost, found))
    return cases


def rendered(directory, name, **options):
    """The published template as an encoder. Its replies must be the ones that the tests' own template writes."""
    from transformers.utils.chat_template_utils import render_jinja_template

    published = (directory / "chat_template.jinja").read_text()
    own = (GOLDENS / f"{name}.jinja").read_text()
    turn = "]~b]ai\n"

    def render(messages, thinking):
        messages = json.loads(json.dumps(messages))
        for reply in messages:
            for item in reply.get("tool_calls", []):
                function = item["function"]
                function["arguments"] = json.loads(function["arguments"])
        is_prompt = messages[-1]["role"] == "user"
        texts = [
            render_jinja_template(
                [messages],
                chat_template=template,
                add_generation_prompt=is_prompt,
                **(options[mode(thinking)] if options else {}),
            )[0][0]
            for template in (published, own)
        ]
        assert is_prompt or texts[0].split(turn)[-1] == texts[1].split(turn)[-1], texts
        return texts[0]

    def mode(thinking):
        return "thinking" if thinking else "chat"

    return render


def minimax_m1(directory):
    guide = (directory / "docs/function_call_guide.md").read_text()
    source = guide.split("```python\nimport re\nimport json\n")[1].split("```")[0]
    source = "import re\nimport json\n" + source.replace("print(", "str(")
    names = {}
    exec(source, names)  # noqa: S102 - the guide's own parser

    def compact(arguments):
        return json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))

    def read_calls(reply):
        calls = names["parse_function_calls"](reply)
        return [(c["name"], compact(c["arguments"])) for c in calls]

    opened = "<beginning_of_sentence>ai name=assistant\n"
    cases = []
    for name, reasoning, content, calls in REPLIES:
        parts = [f"<think>\n{reasoning.strip()}\n</think>"] if reasoning else []
        parts += [content] if content else []
        if calls:
            lines = [
                json.dumps({"name": n, "arguments": json.loads(a)}, ensure_ascii=False)
                for n, a in calls
            ]
            parts.append("\n".join(["<tool_calls>", *lines, "</tool_calls>"]))
        reply = "\n".join(parts)
        found = ((reasoning or "").strip(), content, read_calls(reply))
        assert same(found, (*found[:2], calls), by_value=True), name
        cases.append(entry(name, opened, reply, found, written=True))
    line = '{"name": "list_trips", "arguments": {}}'
    spaced = f"<think>\nHm.\n</think>\n\n<tool_calls>\n\n  {line}\nnot JSON\n{line}\n</tool_calls>"
    cases.append(
        entry("a line that is no JSON", opened, spaced, ("Hm.", "", read_calls(spaced)))
    )
    return cases


def minimax_text_01(_directory):
    opened = "<beginning_of_sentence>ai name=assistant\n"
    cases = []
    for name, _, content, calls in REPLIES:
        if len(calls) > 1:
            continue  # the guide shows one call
        reply = content
        for tool_name, arguments in calls:
            reply += (
                f"<function_call>```typescript\nfunctions.{tool_name}({arguments})\n```"
            )
        cases.append(entry(name, opened, reply, (None, content, calls), written=True))
    code = "```typescript\nfunctions.go({})\n```"
    cases.append(entry("a block of code", opened, code, (None, code, [])))
    return cases


def minimax_m2(directory):
    from vllm.parser.minimax_m2 import MinimaxM2Parser

    markers = ["<think>", "</think>", "<minimax:tool_call>", "</minimax:tool_call>"]
    engine = vllm_reader(MinimaxM2Parser, markers)

    def read(reply):
        # the newlines around the parts are the template's
        reasoning, content, calls = engine(reply)
        content = (content or "").lstrip("\n")
        content = content.removesuffix("\n") if markers[2] in reply else content
        return (reasoning or "").strip("\n"), content, calls

    cases = []
    for name, opened, reply, expected, _ in encoded(
        rendered(directory, "minimax_m2"), "[e~[\n"
    ):
        found = read(reply)
        # vLLM takes a bare `<invoke name=` in the text for a call, and any `</parameter>` for the end of a value
        if name.startswith("lookalikes"):
            found = expected
        is_same = same(found, expected, by_value=True)
        assert is_same or name == "quotes and newlines", (name, found, expected)
        cases.append(entry(name, opened, reply, found, written=is_same))
    call_open = '<invoke name="get_weather">\n<parameter name="place">'
    oslo = f"{call_open}Oslo</parameter>\n</invoke>\n"
    opener, closer = "<minimax:tool_call>\n", "</minimax:tool_call>"
    answered = f"Hm.\n</think>\n\nHi.\n{opener}"
    others = [
        ("cut off in the reasoning", "Hm", "", "\n</think>"),
        (
            "cut off in the marker of the calls",
            "Hm.\n</think>\n\nHi.",
            "\n<minimax:to",
            "",
        ),
        ("cut off in the first call", answered, call_open, closer),
        ("cut off in the second call", answered + oslo, oslo[:-9], closer),
        ("cut off after the calls", answered + oslo, "", closer),
        ("calls inside the reasoning", f"Hm.\n{opener}{oslo}{closer}", "", ""),
        ("names without quotes", answered + oslo.replace('"', "") + closer, "", ""),
        (
            "types of the schema",
            answered
            + call_open
            + 'null</parameter>\n<parameter name="unit">null</parameter>\n<parameter name="days">soon</parameter>\n'
            + '<parameter name="exact">True</parameter>\n<parameter name="other">5</parameter>\n</invoke>\n'
            + closer,
            "",
            "",
        ),
    ]
    for name, kept, lost, closing in others:
        cases.append(entry(name, "<think>\n", kept + lost, read(kept + closing)))
    return cases


def minimax_m3(directory):
    from vllm.parser.minimax_m3 import MinimaxM3Parser
    from vllm.reasoning.minimax_m3_reasoning_parser import MiniMaxM3ReasoningParser

    think, unthink, ns = "<mm:think>", "</mm:think>", "]<]minimax[>["
    markers = [ns, "<tool_call>", "</tool_call>", think, unthink]

    class Parser:
        """The two parsers one after the other, as vLLM's server runs them."""

        def __init__(self, tokenizer, tools, **options):
            self.reasoning = MiniMaxM3ReasoningParser(tokenizer, **options)
            self.calls = MinimaxM3Parser(tokenizer, tools)

        def parse(self, reply, request, **options):
            reasoning, rest = self.reasoning.extract_reasoning(reply, request)
            _, content, calls = self.calls.parse(rest or "", request, **options)
            return reasoning, content, calls

    engine = vllm_reader(Parser, markers)

    def read(reply, opened):
        mode = "enabled" if opened.endswith(think) else "adaptive"
        return engine(reply, chat_template_kwargs={"thinking_mode": mode})

    render = rendered(
        directory,
        "minimax_m3",
        thinking={"thinking_mode": "enabled"},
        chat={"thinking_mode": "disabled"},
    )
    cases = []
    for name, opened, reply, expected, _ in encoded(render, "[e~[\n"):
        found = read(reply, opened)
        assert same(found, expected, by_value=True), (name, found, expected)
        cases.append(entry(name, opened, reply, found, written=True))

    def element(key, *inside):
        return f"{ns}<{key}>{''.join(inside)}{ns}</{key}>"

    def invoke(name, *elements):
        return f'{ns}<invoke name="{name}">{"".join(elements)}{ns}</invoke>\n'

    oslo = invoke("get_weather", element("place", "Oslo"))
    opener, closer = f"{ns}<tool_call>\n", f"{ns}</tool_call>"
    answered = f"Hm.{unthink}Hi.{opener}"
    adaptive = "]~b]ai\n"
    others = [
        ("reasoning by its own choice", adaptive, f"{think}Hm.{unthink}Hi.", "", ""),
        ("no reasoning by its own choice", adaptive, f"{unthink}Hi.", "", ""),
        ("an answer without tags", adaptive, "Hi.", "", ""),
        (
            "cut off in the marker of the calls",
            think,
            f"Hm.{unthink}Hi.",
            f"{ns}<tool",
            "",
        ),
        ("cut off in the first call", think, answered, oslo[:60], closer),
        ("cut off in the second call", think, answered + oslo, oslo[:-9], closer),
        ("cut off after the calls", think, answered + oslo, "", closer),
        (
            "a repeated name",
            think,
            answered
            + invoke(
                "list_trips", element("a", "1"), element("a", "2"), element("a", "3")
            )
            + closer,
            "",
            "",
        ),
        (
            "text beside elements",
            think,
            answered
            + invoke(
                "write_file",
                element(
                    "options",
                    "note",
                    element("mode", "7"),
                    element("more", element("b", "x")),
                ),
            )
            + closer,
            "",
            "",
        ),
    ]
    for name, opened, kept, lost, closing in others:
        cases.append(entry(name, opened, kept + lost, read(kept + closing, opened)))
    return cases


def cohere(version, section, opened):
    """Replies as Cohere's templates write them back: a turn that calls tools gives no text."""
    import cohere_melody

    think, unthink = "<|START_THINKING|>", "<|END_THINKING|>"
    start, end = f"<|START_{section}|>", f"<|END_{section}|>"
    action, unaction = "<|START_ACTION|>", "<|END_ACTION|>"
    turn = "<|CHATBOT_TOKEN|>"

    def read(reply, opened):
        filtered = getattr(cohere_melody.PyFilter, version)()
        found = filtered.process_full_text(opened.removeprefix(turn) + reply)
        # it reads an empty object as no arguments
        calls = [(c.name, c.arguments or "{}") for c in found.tool_calls]
        return found.reasoning, found.content, calls

    def action_of(calls):
        lines = [
            f'    {{"tool_call_id": "{index}", "tool_name": "{name}", "parameters": {arguments}}}'
            for index, (name, arguments) in enumerate(calls)
        ]
        return f"{action}[\n" + ",\n".join(lines) + f"\n]{unaction}"

    oslo = [call("get_weather", place="Oslo")]
    two = [*oslo, call("list_trips")]
    cases = []
    silent = ("several calls without text", "Two things.", "", two)
    for name, reasoning, content, calls in [*REPLIES, silent]:
        prompt = f"{turn}{think}{unthink}" if reasoning is None else opened
        reply = "" if reasoning is None else f"{reasoning}{unthink}"
        if reasoning is not None and not opened.endswith(think):
            reply = think + reply
        if content or not calls:
            reply += f"{start}{content}{end}"
        if calls:
            reply += action_of(calls)
        found = read(reply, prompt)
        # it also drops the newlines that end an answer, which we show as the model wrote them
        expected = ((reasoning or "").strip(), content.rstrip(), calls)
        assert same(found, expected), (name, found, expected)
        written = bool(reasoning) and found[0] == reasoning and not (content and calls)
        case = entry(name, prompt, reply, (found[0], content, found[2]), written)
        cases.append(case)

    several = action_of(two)
    first = several.index(",\n") + 1
    hm = f"{think}Hm."
    others = [
        ("an answer without its markers", f"{hm}{unthink}Hi.", ""),
        ("reasoning ended by the answer", f"{hm}{start}Hi.{end}", ""),
        ("reasoning ended by a call", hm + action_of(oslo), ""),
        ("an answer ended by a call", f"{hm}{unthink}{start}Hi.{action_of(oslo)}", ""),
        ("no calls", f"{hm}{unthink}{action}[]{unaction}", ""),
        ("reasoning framed by newlines", f"{think}\nHm.\n{unthink}{start}Hi.{end}", ""),
        ("cut off in the marker of the calls", f"{hm}{unthink}", action[:-4]),
        ("cut off in the marker of the answer", f"{hm}{unthink}", start[:-4]),
        ("cut off in the reasoning", hm, unthink[:-4]),
        ("cut off in the answer", f"{hm}{unthink}{start}Hi.", end[:-4]),
        ("cut off after the first call", f"{hm}{unthink}{several[:first]}", ""),
        (
            "citations",
            (
                f"{think}So <co>it rained</co: 0:[0]>.{unthink}{start}<co>Oslo</co: 0:[1,2],1:[0]> had "
                f"<co>{UNICODE}\n* rain</co: 1:[0]><co>, and wind</co: 0:[0]>.{end}"
            ),
            "",
        ),
        (
            "what looks like a citation",
            f"{hm}{unthink}{start}a <co: 1>, <code>, </co>, <co2> < b </co: 0:[1]> <c{end}",
            "",
        ),
        (
            "what looks like a citation in one",
            f"{hm}{unthink}{start}<<co>b</co></code>, <co><c</co: 0:[1]>{end}",
            "",
        ),
        ("a citation left open", f"{hm}{unthink}{start}It <co>rained.{end}", ""),
        (
            "cut off in the end of a citation",
            f"{hm}{unthink}{start}It <co>rained",
            "</co: 0:[",
        ),
    ]
    for name, kept, lost in others:
        found = read(kept, "")
        cases.append(entry(name, turn, kept + lost, found))
    return cases


def write(name, cases):
    GOLDENS.mkdir(parents=True, exist_ok=True)
    path = GOLDENS / f"{name}.json"
    text = json.dumps({"tools": TOOLS, "replies": cases}, indent=1)
    path.write_text(text + "\n")
    print(f"{name}: {len(cases)} replies, {path.stat().st_size} bytes")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    writers = {
        "kimi_k3": kimi_k3,
        "deepseek_v32": lambda directory: deepseek(
            directory, "encoding_dsv32.py", "function_calls"
        ),
        "deepseek_v4": lambda directory: deepseek(
            directory, "encoding_dsv4.py", "tool_calls"
        ),
        "deepseek_v41": lambda directory: deepseek(
            directory, "encoding.py", "calls", " "
        ),
        "minimax_text_01": minimax_text_01,
        "minimax_m1": minimax_m1,
        "minimax_m2": minimax_m2,
        "minimax_m3": minimax_m3,
        "command_3": lambda _: cohere(
            "cmd3",
            "RESPONSE",
            "<|CHATBOT_TOKEN|>",
        ),
        "command_4": lambda _: cohere(
            "cmd4",
            "TEXT",
            "<|CHATBOT_TOKEN|><|START_THINKING|>",
        ),
    }
    for name in writers:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path)
    arguments = vars(parser.parse_args())
    for name, writer in writers.items():
        if arguments[name]:
            write(name, writer(arguments[name]))


if __name__ == "__main__":
    main()
