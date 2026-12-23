#!/usr/bin/env python3
"""Regenerates the goldens of crates/inference/tests/integration/prompt_formats_tiny.rs from the models' own encoders.

Each golden holds conversations as an OpenAI client sends them, with the prompt the model's encoder writes for them, or
`refused` where the encoder rejects the conversation. The conversations are ours, except the ones named `published`,
which are DeepSeek's own test inputs (MIT license, Copyright (c) 2023 DeepSeek).

It also checks that every marker the prompts use is one token in the published tokenizer.

Each argument is a directory with that repository's small files, and `prompts` is only given the ones to regenerate:
  --kimi-k3           encoding_k3.py, tiktoken.model, tokenizer_config.json, config.json
  --deepseek-v32      encoding/ (the encoder and its tests), tokenizer.json
  --deepseek-v4       encoding/ of the first releases (V4-Flash, V4-Pro, the DSpark repositories), tokenizer.json
  --deepseek-v4-later encoding/ of the later ones (V4-Flash-0731, V4-Pro-0813, V4-Flash-Vision-Exp), tokenizer.json
  --minimax-m1        tokenizer.json, tokenizer_config.json, which holds the template

--tool-definitions renders tool lists with unusual definitions through every chat template of the repository, as
transformers' `apply_chat_template` does, into the golden of crates/inference-core/src/pipeline/tool_prompt_tests.rs.
With --templates DIR it renders the `.jinja` files of DIR (published ones, say) into the file --output names instead.

Read an encoder before running this: it imports them.
"""

import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
GOLDENS = ROOT / "crates/inference/tests/fixtures/prompt_goldens"
TOOL_PROMPTS = ROOT / "crates/inference-core/src/pipeline/tool_prompt_goldens.json"
IMAGE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def tool(name, description, properties, required):
    parameters = {"type": "object", "properties": properties, "required": required}
    function = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": function}


TOOLS = [
    tool(
        "get_weather",
        'Weather for a place, as "now" & <later>',
        {
            "place": {"type": "string", "description": "City name"},
            "days": {"type": "integer", "enum": [1, 7]},
        },
        ["place"],
    ),
    tool("list_trips", "Saved trips \u2708", {"filter": {"type": "object"}}, []),
]


def user(text):
    return {"role": "user", "content": text}


def system(text):
    return {"role": "system", "content": text}


def result(call_id, text):
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def reply(text, reasoning=None, calls=()):
    message = {"role": "assistant", "content": text}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            for call_id, name, arguments in calls
        ]
    return message


# As a client sends it: keys in an unusual order, fields that OpenAI's schema lacks, and numbers and escapes spelled in
# more than one way.
UNUSUAL_TOOLS = r"""[
  {"function": {
     "description": "Weather for a place, as \"now\" & <later>",
     "strict": true,
     "returns": {"type": "object", "properties": {"sky": {"type": "string"}, "low": {"type": "number"}}},
     "parameters": {
       "required": ["place", "at"],
       "$defs": {"point": {"type": "object", "required": ["lon", "lat"], "properties": {
         "lon": {"maximum": 180.0, "type": "number"}, "lat": {"type": "number", "minimum": -90.0}}}},
       "properties": {
         "place": {"description": "City, \u00e9t\u00e9 AS_IS", "type": "string", "examples": ["Oslo", "KOGE"]},
         "at": {"$ref": "#/$defs/point"},
         "days": {"enum": [7, 1, 3], "type": "integer", "default": 1},
         "limit": {"type": "number", "default": 1.0, "maximum": 1e3, "minimum": 1e-7, "exclusiveMaximum": 2.5E+20},
         "flags": {"type": "object", "additionalProperties": false, "properties": {
           "zeta": {"type": "boolean", "default": true}, "Alpha": {"items": {"type": "string"}, "type": "array"}}},
         "count": {"type": "integer", "description": "How many", "minimum": 0}
       },
       "additionalProperties": false,
       "type": "object"
     },
     "name": "get_weather",
     "cache_control": {"type": "ephemeral"}
   },
   "examples": [{"place": "Oslo"}],
   "type": "function"},
  {"type": "function", "function": {"name": "list_trips", "description": "Saved trips",
    "parameters": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "string"}}, "required": ["b"]}}}
]""".replace("AS_IS", "\u2708 \U0001f600").replace("KOGE", "K\u00f8ge")
SPARSE_TOOLS = r"""[
  {"type": "function", "function": {"parameters": {"properties": {}, "type": "object"}, "description": "", "name": "ping"}},
  {"type": "function", "function": {"name": "now", "description": "The time", "parameters": {}, "strict": false}}
]"""
NULL_TOOLS = r"""[
  {"type": "function", "function": {"name": "ping", "strict": null, "description": null, "parameters": null}}
]"""

WEATHER = ("call_a", "get_weather", '{"place": "Oslo", "days": 7}')
TRIPS = (
    "call_b",
    "list_trips",
    '{"filter": {"past": false, "tags": ["sea", "\u00e9t\u00e9"]}}',
)
ODD_ARGUMENTS = '{"text":"a \\"b\\" & <c>\\nnext","empty":"","number":-1.5,"yes":true,"nothing":null,"list":[1,"x",{"k":[]}],"a&\\"b":2}'

CHAT = [
    system("You are a careful assistant.\nAnswer in one line."),
    user("Hello, who are you?"),
    reply("An assistant.", "They greet me."),
    user("  What is 2 + 2?\n"),
]
CALLED = [
    system("Plan trips."),
    user("Weather in Oslo?"),
    reply("", "I need both tools.", [WEATHER, TRIPS]),
]
ANSWERED = [*CALLED, result("call_b", "[]"), result("call_a", '{"sky": "clear"}')]
FOLLOWED_UP = [
    *ANSWERED,
    reply("Clear skies.", "Both answered."),
    user("And tomorrow?"),
]


def case(name, messages, thinking=None, effort=None, tools=None):
    return {
        "name": name,
        "messages": messages,
        "tools": tools,
        "enable_thinking": thinking,
        "reasoning_effort": effort,
    }


def shared_cases():
    odd = [
        user("Go."),
        reply("On it.", "Odd arguments.", [("call_c", "list_trips", ODD_ARGUMENTS)]),
    ]
    no_arguments = [
        user("Go."),
        reply("", "None needed.", [("call_c", "list_trips", "{}")]),
    ]
    malformed = [
        user("Go."),
        reply("", "Broken.", [("call_c", "list_trips", '{"filter": ')]),
    ]
    several = [
        reply("", "One more.", [("call_d", "get_weather", '{"place": "Rome"}')]),
        result("call_d", "rain"),
    ]
    cases = [case("one user message", [user("Hi")])]
    for thinking, mode in [(True, "thinking"), (False, "no thinking")]:
        cases += [
            case(f"history, {mode}", CHAT, thinking),
            case(
                f"tools without a system message, {mode}",
                [user("Weather in Oslo?")],
                thinking,
                tools=TOOLS,
            ),
            case(f"results out of order, {mode}", ANSWERED, thinking, tools=TOOLS),
            case(
                f"a second round of calls, {mode}",
                [*ANSWERED, *several],
                thinking,
                tools=TOOLS,
            ),
            case(
                f"a question after an answer, {mode}",
                FOLLOWED_UP,
                thinking,
                tools=TOOLS,
            ),
            case(f"a tool history without tools, {mode}", FOLLOWED_UP, thinking),
            case(
                f"argument types, {mode}",
                [*odd, result("call_c", "done")],
                thinking,
                tools=TOOLS,
            ),
        ]
    cases += [
        case(name, [system("Be kind."), user("Hi")], tools=json.loads(tools))
        for name, tools in [
            ("unusual tools", UNUSUAL_TOOLS),
            ("sparse tools", SPARSE_TOOLS),
            ("null fields in a tool", NULL_TOOLS),
        ]
    ]
    return cases + [
        case("no arguments", [*no_arguments, result("call_c", "done")], tools=TOOLS),
        case(
            "malformed arguments", [*malformed, result("call_c", "failed")], tools=TOOLS
        ),
        case(
            "a call without reasoning",
            [user("Go."), reply("", None, [WEATHER]), result("call_a", "sun")],
            tools=TOOLS,
        ),
        case("two user messages", [user("First."), user("Second.")]),
        case(
            "a system message later on",
            [user("Hi"), reply("Hello."), system("Be brief."), user("Again")],
        ),
        case("a result without a call", [user("Hi"), result("call_a", "sun")]),
        case(
            "an unknown role",
            [user("Hi"), {"role": "narrator", "content": "Meanwhile"}],
        ),
        case("text that is empty", [system(""), user("")]),
        *[
            case(f"effort {effort}", CHAT, True, effort)
            for effort in ["low", "medium", "high", "max"]
        ],
    ]


def import_encoder(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def with_tools(messages, tools):
    """DeepSeek's encoders read the tools from the first message, a system message in its tests."""
    messages = copy.deepcopy(messages)
    if tools:
        if messages[0]["role"] != "system":
            messages.insert(0, system(""))
        messages[0]["tools"] = tools
    return messages


def record(cases, encode):
    for entry in cases:
        try:
            entry["prompt"] = encode(entry)
        except Exception as error:  # noqa: BLE001 - the encoders refuse with every exception type
            entry["refused"] = True
            print(
                f"  refused: {entry['name']}: {type(error).__name__}: {str(error)[:100]}"
            )
    return cases


def kimi_k3(directory):
    encoder = import_encoder(directory / "encoding_k3.py")

    def segments(entry):
        thinking = entry["enable_thinking"] is not False
        return encoder.build_chat_segments(
            entry["messages"],
            tools=entry["tools"],
            thinking=thinking,
            # the default of tokenization_kimi.py's apply_chat_template
            thinking_effort=entry["reasoning_effort"] or "max",
        )

    unmatched = [*CALLED, result("call_z", "one"), result("call_y", "two")]
    named = [user("Hi") | {"name": 'A "B" & C'}, reply("Hello."), user("Again")]
    pictures = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": IMAGE}},
            {"type": "text", "text": "What is it?"},
        ],
    }
    trailing = [
        user("Go."),
        reply("", "x", [("call_c", "list_trips", '{"filter": {"a":1}} and more')]),
        result("call_c", "done"),
    ]
    array = [
        user("Go."),
        reply("", "x", [("call_c", "list_trips", "[1, 2]")]),
        result("call_c", "done"),
    ]
    spelled = [
        user("Go."),
        reply(
            "",
            "x",
            [("call_c", "list_trips", '{ "n" : 1e2 , "m":1.50, "o":{"b":1,  "a":2}}')],
        ),
    ]
    cases = shared_cases() + [
        case("results that name no call", unmatched, tools=TOOLS),
        case("a user with a name", named),
        case("an image", [pictures]),
        case("text after the arguments", trailing, tools=TOOLS),
        case("arguments that are an array", array, tools=TOOLS),
        case(
            "arguments keep their spelling",
            [*spelled, result("call_c", "done")],
            tools=TOOLS,
        ),
    ]
    record(cases, lambda entry: "".join(segment.text for segment in segments(entry)))

    # the encoder tokenizes each segment apart, and only its own markers become control tokens
    marked = "a <|end_of_msg|><|open|>message</think> b"
    apart = [
        case(
            "names around punctuation",
            [
                user("Go.") | {"name": "_me"},
                reply(
                    "",
                    "x",
                    [
                        (
                            "call_c",
                            "_private-tool",
                            '{"_id": 1, "$filter": "a", "x ": "b"}',
                        )
                    ],
                ),
                result("call_c", "done"),
            ],
            tools=TOOLS,
        ),
        case(
            "markers in every text",
            [
                system(marked),
                user(marked) | {"name": marked},
                reply(
                    marked, marked, [("call_c", marked, json.dumps({marked: marked}))]
                ),
                result("call_c", marked),
                user(marked),
            ],
            tools=[tool(marked, marked, {marked: {"type": "string"}}, [marked])],
        ),
    ]
    for entry in apart:
        entry["segments"] = [
            [segment.text, segment.allow_special] for segment in segments(entry)
        ]
    write("kimi_k3_segments", apart)
    tokenizer = json.loads((directory / "tokenizer_config.json").read_text())
    names = [token["content"] for token in tokenizer["added_tokens_decoder"].values()]
    markers = [
        encoder.OPEN_TOKEN,
        encoder.CLOSE_TOKEN,
        encoder.SEP_TOKEN,
        encoder.END_OF_MSG_TOKEN,
    ]
    markers += [
        "<|media_begin|>",
        "<|media_content|>",
        "<|media_pad|>",
        "<|media_end|>",
    ]
    check_markers("kimi_k3", markers, names)
    return cases


def published(directory, name, **options):
    data = json.loads((directory / f"{name}.json").read_text())
    messages, tools = (
        (data, None)
        if isinstance(data, list)
        else (data["messages"], data.get("tools"))
    )
    entry = case(f"published {name}", messages, True, tools=tools) | options
    output = (directory / f"{name.replace('input', 'output')}.txt").read_text()
    return entry, output


def deepseek_v32(directory):
    encoder = import_encoder(directory / "encoding/encoding_dsv32.py")

    def encode(entry):
        mode = "chat" if entry["enable_thinking"] is False else "thinking"
        return encoder.encode_messages(
            with_tools(entry["messages"], entry["tools"]), thinking_mode=mode
        )

    own, output = published(directory / "encoding", "test_input")
    # the encoder has no effort: those cases say nothing about it
    cases = [entry for entry in shared_cases() if entry["reasoning_effort"] is None] + [
        case("an answer without reasoning", [user("Hi"), reply("Hello.")]),
        case(
            "a developer message",
            [system("Be kind."), {"role": "developer", "content": "Find it."}],
        ),
        case(
            "an earlier developer message",
            [
                {"role": "developer", "content": "Find it."},
                reply("Found.", "Easy."),
                user("Thanks"),
            ],
        ),
        own,
    ]
    record(cases, encode)
    assert own["prompt"].strip() == output.strip(), (
        "the encoder does not reproduce its own test output"
    )
    check_tokenizer("deepseek_v32", directory, DEEPSEEK_MARKERS)
    return cases


DEEPSEEK_MARKERS = [
    "<\uff5cbegin\u2581of\u2581sentence\uff5c>",
    "<\uff5cend\u2581of\u2581sentence\uff5c>",
    "<\uff5cUser\uff5c>",
    "<\uff5cAssistant\uff5c>",
    "\uff5cDSML\uff5c",
    "<think>",
    "</think>",
]


def deepseek_v4(directory, label):
    encoder = import_encoder(directory / "encoding/encoding_dsv4.py")

    def encode(entry):
        mode = "chat" if entry["enable_thinking"] is False else "thinking"
        messages = with_tools(entry["messages"], entry["tools"])
        return encoder.encode_messages(
            messages, thinking_mode=mode, reasoning_effort=entry["reasoning_effort"]
        )

    own = [
        published(directory / "encoding/tests", f"test_input_{index}")
        for index in (1, 2)
    ]
    reminder = {"role": "latest_reminder", "content": "2026-02-21, Oslo"}
    developer = {"role": "developer", "content": "Find it."}
    mixed = [
        *CALLED,
        result("call_b", "[]"),
        user("Hurry."),
        result("call_a", "clear"),
        user("Please."),
    ]
    cases = shared_cases() + [
        case("a user message between results", mixed, tools=TOOLS),
        case("a developer message", [system("Be kind."), developer]),
        case(
            "an earlier developer message",
            [
                user("Hi"),
                developer,
                user("Now"),
                reply("Found.", "Easy."),
                user("Thanks"),
            ],
        ),
        case(
            "a reminder",
            [
                system("Be kind."),
                user("Hi"),
                reply("Hello.", "Hm."),
                user("Date?"),
                reminder,
            ],
        ),
        case("an answer without reasoning", [user("Hi"), reply("Hello.")]),
        *[entry for entry, _ in own],
    ]
    record(cases, encode)
    for entry, output in own:
        assert entry["prompt"] == output, (
            "the encoder does not reproduce its own test output"
        )
    check_tokenizer(
        label, directory, [*DEEPSEEK_MARKERS, "<\uff5clatest_reminder\uff5c>"]
    )
    return cases


def minimax_m1(directory):
    from transformers.utils.chat_template_utils import render_jinja_template

    template = json.loads((directory / "tokenizer_config.json").read_text())[
        "chat_template"
    ]

    def parts(messages):
        """The content shape the template reads: a list of parts, a tool's result with the tool's name in it."""
        calls = {
            call["id"]: call["function"]["name"]
            for m in messages
            for call in m.get("tool_calls", [])
        }
        listed = []
        for message in messages:
            part = {"type": "text", "text": message["content"]}
            if message["role"] == "tool":
                part = {"name": calls[message["tool_call_id"]], **part}
            listed.append(message | {"content": [part]})
        return listed

    def encode(entry):
        rendered, _ = render_jinja_template(
            [parts(entry["messages"])],
            tools=entry["tools"],
            chat_template=template,
            add_generation_prompt=True,
        )
        return rendered[0]

    cases = [
        case("one user message", [user("Hi")]),
        case("history", CHAT),
        case("tools", CHAT[:2], tools=TOOLS),
        case("results", ANSWERED, tools=TOOLS),
        case("unusual tools", CHAT[:2], tools=json.loads(UNUSUAL_TOOLS)),
    ]
    record(cases, encode)
    markers = ["<begin_of_document>", "<beginning_of_sentence>", "<end_of_sentence>"]
    check_tokenizer("minimax_m1", directory, markers)
    return cases


def tool_definitions(templates, output):
    from transformers.utils.chat_template_utils import render_jinja_template

    lists = {"unusual": UNUSUAL_TOOLS, "sparse": SPARSE_TOOLS, "null": NULL_TOOLS}
    conversations = {
        "user": [user("Hi")],
        "system": [system("Be kind."), user("Hi")],
    }
    prompts = {}
    for name, template in templates.items():
        for tools_name, tools in lists.items():
            tools = json.loads(tools)
            for messages_name, messages in conversations.items():
                # a template that reads only parts of text, which the engine then gives it, drops a string
                if "line in message['content']" in template:
                    messages = [
                        {
                            **message,
                            "content": [{"type": "text", "text": message["content"]}],
                        }
                        for message in messages
                    ]
                try:
                    rendered, _ = render_jinja_template(
                        [copy.deepcopy(messages)],
                        tools=copy.deepcopy(tools),
                        chat_template=template,
                        add_generation_prompt=True,
                        # what the engine gives every template beside these
                        xml_tools=copy.deepcopy(tools),
                        builtin_tools=[],
                        bos_token="<s>",
                        eos_token="</s>",
                        unk_token="<unk>",
                        enable_thinking=True,
                        token_break="",
                    )
                    prompt = rendered[0]
                except Exception as error:  # noqa: BLE001 - templates fail in every way
                    print(
                        f"  refused: {name}: {tools_name}: {type(error).__name__}: {str(error)[:100]}"
                    )
                    prompt = None
                prompts.setdefault(name, {})[f"{tools_name}, {messages_name}"] = prompt
    golden = {"tools": lists, "conversations": conversations, "prompts": prompts}
    output.write_text(json.dumps(golden, indent=1) + "\n")
    print(f"{output}: {len(prompts)} templates, {output.stat().st_size} bytes")


def templates_in(root, directories):
    """The chat templates under `directories` by their path from `root`, without those that print the date."""
    found = {}
    for directory in directories:
        for path in sorted((root / directory).rglob("*")):
            name = path.relative_to(root).as_posix()
            if any(part in ("target", "tests", "node_modules") for part in path.parts):
                continue
            if path.suffix == ".jinja":
                found[name] = path.read_text()
            elif path.suffix == ".json" and name.startswith("chat_templates/"):
                template = json.loads(path.read_text()).get("chat_template")
                if isinstance(template, str):
                    found[name] = template
    return {
        name: source for name, source in found.items() if "strftime_now" not in source
    }


def check_tokenizer(label, directory, markers):
    tokenizer = json.loads((directory / "tokenizer.json").read_text())
    check_markers(
        label, markers, [token["content"] for token in tokenizer["added_tokens"]]
    )


def check_markers(label, markers, tokens):
    missing = [marker for marker in markers if marker not in tokens]
    print(
        f"{label}: {len(markers) - len(missing)} of {len(markers)} markers are one token; not: {missing}"
    )


def write(name, cases):
    GOLDENS.mkdir(parents=True, exist_ok=True)
    cases = [
        {key: value for key, value in entry.items() if value is not None}
        for entry in cases
    ]
    path = GOLDENS / f"{name}.json"
    path.write_text(json.dumps(cases, indent=1) + "\n")
    print(f"{name}: {len(cases)} cases, {path.stat().st_size} bytes")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    writers = {
        "kimi_k3": kimi_k3,
        "deepseek_v32": deepseek_v32,
        "deepseek_v4": lambda directory: deepseek_v4(directory, "deepseek_v4"),
        "deepseek_v4_later": lambda directory: deepseek_v4(
            directory, "deepseek_v4_later"
        ),
        "minimax_m1": minimax_m1,
    }
    for name in writers:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path)
    parser.add_argument("--tool-definitions", action="store_true")
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--output", type=Path, default=TOOL_PROMPTS)
    arguments = vars(parser.parse_args())
    for name, writer in writers.items():
        if arguments[name]:
            write(name, writer(arguments[name]))
    if arguments["tool_definitions"]:
        published = arguments["templates"]
        if published and arguments["output"] == TOOL_PROMPTS:
            parser.error(
                "--templates needs --output: the golden holds the repository's"
            )
        templates = (
            templates_in(published, ["."])
            if published
            else templates_in(ROOT, ["chat_templates", "crates"])
        )
        tool_definitions(templates, arguments["output"])


if __name__ == "__main__":
    main()
