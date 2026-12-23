# Tool definitions in prompts

Tool prompts should carry a client's definitions as it sent them: key order at every depth, unknown fields, and nothing
it did not send. The reference is transformers' `apply_chat_template`, which hands the template the client's dict, and
the models' own encoders.

## Run 1 - 2026-12-23 13:20

**Question:** where do definitions lose their order or fields, and what do the references do with them?

**Command:** reading `Function`, `tool_template_value`, `tojson`, the grammars and parsers, each entry point,
transformers 5.19's `render_jinja_template`, and the encoders of Kimi K3 and DeepSeek V3.2 and V4.

**Finding:**
- `parameters` is a `HashMap`; unknown fields of the function, the tool, Responses tools and Anthropic tools are
  dropped. `tool_template_value` then writes a fixed order, so prompts were stable but not the client's.
- transformers passes dicts through untouched. DeepSeek's encoders dump `tool["function"]` in its order. Only Kimi K3
  sorts, at every depth, and its template does so with `sort_keys=true`.
- MCP: `convert_mcp_schema_to_parameters` hands on the *contents* of `properties` as if they were the schema, so the
  model never saw `type`, `required` or `$defs`, and the enforced schema enforced nothing.
- Registered tools (MCP, host, built-in) are offered in the order of a `HashMap`, which differs between runs.
- Built-in and MCP tools set `strict` themselves, and the prompt shows it.
- `tojson` ignores `ensure_ascii`, `separators` together with `indent`, and spells floats as Rust does (`1e-7`, `1e20`)
  where `json.dumps` writes `1e-07` and `1e+20`.
- Gemma 4's strict grammar relies on `serde_json` sorting keys, which no build of the workspace does; Muse Glimmer's
  sorts names although its template keeps the client's order.
- `serde_json/preserve_order` is a feature of four crates, so core, protocol and mcp built without them sort.

**Implication:** an ordered map, a record of the client's key order, and the feature in the workspace's dependency.

## Run 2 - 2026-12-23 13:22

**Question:** how far are today's prompts from the references?

**Command:** `scripts/prompt_format_reference.py` with the encoders and `--tool-definitions`, once for the 28 templates
of the repository and once with `--templates` for the 76 undated ones of llama.cpp's `models/templates`; then, on the
unchanged engine, `scripts/local_ci.sh --tests --filter='test(/tool_prompt_tests|prompt_sweep_tests|^prompt_formats_tiny::/)'`

**Finding:** 370 of 552 prompts with tools differ, and the encoder comparisons of Kimi K3, DeepSeek V3.2 and V4 and
MiniMax M1 fail on the new cases only. A test that renders one request 20 times passes: the fixed order hid the
`HashMap` from the prompt. The run-to-run difference is in the order of registered tools and in strict grammars.

**Implication:** the goldens tell the difference; the repetition test has to look at registered tools.

## Run 3 - 2026-12-23 13:50

**Question:** what still differs once definitions keep the client's order, nulls and unknown fields, and `tojson` writes
what `json.dumps` writes?

**Command:** the filter of Run 2 with every test about tools: `scripts/local_ci.sh --tests --filter='...'`

**Finding:** all prompts of the encoders of Kimi K3, DeepSeek and MiniMax match. 58 of 552 against transformers do not:
- `idefics3` gives a string's text no place, so the engine hands it parts of text; the script did not. Script fixed.
- Values a template prints without `tojson`: Python writes `None`, `True`, `1e-07` and `{'a': 1}`, minijinja `none`,
  `true`, `0.0000001` and `{"a": 1}` (Qwen3-Coder, Nemotron 3 Nano, Command R7B, Gemma 4 31B, Apriel).
- `x|items` and `x|length` of something undefined are empty in Jinja2 and an error in minijinja (the Hermes templates of
  this repository and Command R+ with a function that has no properties).
- `val.items()` fails when the map has an entry named `items`, which every array in a schema has (GigaChat 3).

**Implication:** the engine prints as Python does. A failure to render is worse than a different prompt, so the last two
count although no order is involved.

## Run 4 - 2026-12-23 13:54

**Question:** does printing as Python does leave prompts without tools alone?

**Command:** as Run 3

**Finding:** no. The pins `llama3.json`, "parts" and `rwkv-world.jinja`, "parts" change: both templates print a list of
content parts as it is. transformers prints that list as Python does, so the new text is what it writes, but no prompt
without tools is to change here.

**Implication:** only the lists and maps of tools print as Python's; the messages' keep their form.

## Run 5 - 2026-12-23 13:59

**Question:** as Run 3, with that restriction.

**Command:** as Run 3

**Finding:** every prompt of the repository's 28 templates matches and no pin of the sweep changed, those with tools
included, since its tools were in the usual order already. 10 of 552 differ, in four published templates that this
repository does not ship:
- GigaChat 3 and 3.1 and Functionary 3.2 join booleans and `1e-7` to text with `~`, which minijinja lets nothing
  change;
- Functionary 3.1 adds text to a `safe` string, for which Jinja2 escapes the text for HTML.

**Implication:** the test names these four and compares the rest. `serde_json` reads some numbers one digit off without
`float_roundtrip` (31.245270191439438), so that feature is on too. With both, 420 tests pass (14:08).

## Run 6 - 2026-12-23 14:17

**Question:** does each new test fail without what it is for?

**Command:** the filter of Run 3 and `scripts/local_ci.sh --bindings`, with the old behavior put back for the run:
definitions sorted and stripped of unknown fields, registered tools in the order of a hash, MCP's `properties` alone,
schemas compared as maps, parameters sorted in Muse Glimmer's grammar and not sorted in Gemma 4's, `#[tool]` over a
`HashMap`

**Finding:** 19 of 421 fail: all new tests on definitions, entry points and grammars, and the sweep's pins; and the new
Python and C# checks. Two kinds pass:
- `a_repeated_request_gives_the_same_prompt`, as in Run 2. What varied between runs was the order of registered tools,
  which `host_and_built_in_tools_are_written_alike_by_every_engine` finds by loading the engine three times.
- the unit tests of `python_format`, whose functions did not exist.

The first run of the C# check failed for another reason: a template's file name has to end in `.jinja`.

**Implication:** the old behavior cannot come back unnoticed.

## Run 7 - 2026-12-23 14:21

**Question:** does the whole CPU suite pass, and the crates built alone?

**Command:** `scripts/local_ci.sh --lint --tests --bindings --slim`

**Finding:** the bindings pass. 3 of 3917 tests fail, and one of the 8 slim selections:
- `a_strict_call_writes_its_arguments_in_the_schemas_order`, new: its sample had newlines around the call, which the
  Qwen grammar does not take. So in Run 6 it failed for the wrong reason. Sample fixed.
- `deepseek_v32_forces_its_own_calls`, every time: its tools have `strict` before `parameters`, which the prompt now
  keeps, and after the changed prompt the random model writes a lone `DSML` token in its reasoning, where the test
  allows none. It opens no call. The test's tools now have the order that the prompt had before.
- `a_raw_linear_applies_its_tensor_wide_scale`: 0.00307 against a bound of 0.003 on random weights. It passes in five
  more runs, and nothing it uses changed.
- slim with `models-deepseek` alone does not compile: `MistralSmall4Loader` has its processor in a module of
  `models-llama`. Neither file changed on this branch.

**Implication:** the last two are not this change's. With names sorted in Muse Glimmer's grammar again, the new test now fails at the
argument that is out of order.
