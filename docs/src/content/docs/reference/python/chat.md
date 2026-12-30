---
title: Chat and completions
description: "Chat completion, completion, embedding, rerank and decision requests and responses, tools and output formats."
sidebar:
  order: 4
---
## `AdapterGenerationSelection`

An exact immutable LoRA adapter generation.

| Field | Type |
| --- | --- |
| `generation` | `str` |


## `AdapterSelection`

One of: `Union[str, AdapterGenerationSelection]`.


## `AllowedToolChoice`

One of: `Union[AllowedToolChoiceFunction, AllowedToolChoiceWebSearchPreview, AllowedToolChoiceCodeInterpreter, AllowedToolChoiceShell]`.


## `AllowedToolChoiceCodeInterpreter`

| Field | Type | Default |
| --- | --- | --- |
| `type` | `Literal['code_interpreter']` | `'code_interpreter'` |


## `AllowedToolChoiceFunction`

| Field | Type | Default |
| --- | --- | --- |
| `name` | `str` | required |
| `type` | `Literal['function']` | `'function'` |


## `AllowedToolChoiceShell`

| Field | Type | Default |
| --- | --- | --- |
| `type` | `Literal['shell']` | `'shell'` |


## `AllowedToolChoiceWebSearchPreview`

| Field | Type | Default |
| --- | --- | --- |
| `type` | `Literal['web_search_preview']` | `'web_search_preview'` |


## `AllowedToolsMode`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `AllowedToolsMode.AUTO` | `'auto'` |
| `AllowedToolsMode.REQUIRED` | `'required'` |


## `AllowedToolsToolChoice`

| Field | Type | Default |
| --- | --- | --- |
| `mode` | `AllowedToolsMode` | required |
| `tools` | `list[AllowedToolChoice]` | required |
| `type` | `AllowedToolsToolChoiceType` | `'allowed_tools'` |


## `AllowedToolsToolChoiceType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `AllowedToolsToolChoiceType.ALLOWED_TOOLS` | `'allowed_tools'` |


## `ApproximateUserLocation`

| Field | Type | Default |
| --- | --- | --- |
| `city` | `str \| None` | optional |
| `country` | `str \| None` | optional |
| `region` | `str \| None` | optional |
| `timezone` | `str \| None` | optional |


## `AudioReplyFormat`

How a spoken chat reply's audio is encoded; `pcm16` is headerless 16-bit little-endian samples.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `AudioReplyFormat.WAV` | `'wav'` |
| `AudioReplyFormat.PCM16` | `'pcm16'` |


## `BuiltinToolChoice`

| Field | Type |
| --- | --- |
| `type` | `BuiltinToolChoiceType` |


## `BuiltinToolChoiceType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `BuiltinToolChoiceType.WEB_SEARCH_PREVIEW` | `'web_search_preview'` |
| `BuiltinToolChoiceType.CODE_INTERPRETER` | `'code_interpreter'` |
| `BuiltinToolChoiceType.SHELL` | `'shell'` |


## `ChatAudioParams`

How a chat reply with `modalities: ["text", "audio"]` is spoken.

| Field | Type | Default |
| --- | --- | --- |
| `format` | `AudioReplyFormat \| None` | optional |
| `order` | `ReplyAudioOrder \| None` | optional |
| `temperature` | `float \| None` | optional |
| `top_k` | `int \| None` | optional |
| `voice` | `str \| None` | optional |


## `ChatCompletionChunkChoice`

| Field | Type | Default |
| --- | --- | --- |
| `delta` | `ChatCompletionChunkDelta` | required |
| `finish_reason` | `str \| None` | optional |
| `index` | `int` | required |
| `logprobs` | `Any` | optional |


## `ChatCompletionChunkDelta`

| Field | Type | Default |
| --- | --- | --- |
| `content` | `str \| None` | optional |
| `reasoning_content` | `str \| None` | optional |
| `role` | `str` | required |
| `tool_calls` | `list[Any] \| None` | optional |


## `ChatCompletionChunkResponse`

| Field | Type | Default |
| --- | --- | --- |
| `adapter_generation` | `str \| None` | optional |
| `choices` | `list[ChatCompletionChunkChoice]` | required |
| `created` | `int` | required |
| `id` | `str` | required |
| `model` | `str` | required |
| `object` | `str` | required |
| `session_id` | `str \| None` | optional |
| `system_fingerprint` | `str` | required |
| `usage` | `CompletionUsageResponse \| None` | optional |


## `ChatCompletionRequest`

Chat completion request following OpenAI's specification

| Field | Type | Default |
| --- | --- | --- |
| `adapter` | `AdapterSelection \| None` | optional |
| `agent_permission` | `str \| None` | optional |
| `audio` | `ChatAudioParams \| None` | optional |
| `chat_template_kwargs` | `dict[str, Any] \| None` | optional |
| `code_execution_permission` | `str \| None` | optional |
| `dry_allowed_length` | `int \| None` | optional |
| `dry_base` | `float \| None` | optional |
| `dry_multiplier` | `float \| None` | optional |
| `dry_sequence_breakers` | `list[str] \| None` | optional |
| `enable_shell` | `bool \| None` | optional |
| `enable_thinking` | `bool \| None` | optional |
| `files` | `list[Any] \| None` | optional |
| `frequency_penalty` | `float \| None` | optional |
| `grammar` | `Grammar \| None` | optional |
| `host_tools` | `list[str] \| None` | optional |
| `ignore_eos` | `bool \| None` | optional |
| `logit_bias` | `dict[str, float] \| None` | optional |
| `logits_processors` | `list[str] \| None` | optional |
| `logprobs` | `bool \| None` | optional |
| `max_tokens` | `int \| None` | optional |
| `max_tool_rounds` | `int \| None` | optional |
| `messages` | `Union[list[Message], str]` | required |
| `min_p` | `float \| None` | optional |
| `mm_processor_kwargs` | `dict[str, Any] \| None` | optional |
| `modalities` | `list[ReplyModality] \| None` | optional |
| `model` | `str \| None` | optional |
| `n` | `int \| None` | optional |
| `parallel_tool_calls` | `bool \| None` | optional |
| `prefix_cache_ttl_secs` | `int \| None` | optional |
| `presence_penalty` | `float \| None` | optional |
| `reasoning_effort` | `ReasoningEffort \| None` | optional |
| `repetition_penalty` | `float \| None` | optional |
| `response_format` | `ResponseFormat \| None` | optional |
| `seed` | `int \| None` | optional |
| `session_id` | `str \| None` | optional |
| `shell_skill_references` | `list[OpenAiShellSkillReference] \| None` | optional |
| `stop` | `StopTokens \| None` | optional |
| `stop_token_ids` | `list[int] \| None` | optional |
| `stream` | `bool \| None` | optional |
| `stream_options` | `ChatStreamOptions \| None` | optional |
| `temperature` | `float \| None` | optional |
| `thinking_budget` | `int \| None` | optional |
| `tool_choice` | `ToolChoice \| None` | optional |
| `tools` | `list[OpenAiTool] \| None` | optional |
| `top_k` | `int \| None` | optional |
| `top_logprobs` | `int \| None` | optional |
| `top_p` | `float \| None` | optional |
| `truncate_sequence` | `bool \| None` | optional |
| `web_search_options` | `WebSearchOptions \| None` | optional |


## `ChatCompletionResponse`

| Field | Type | Default |
| --- | --- | --- |
| `adapter_generation` | `str \| None` | optional |
| `agentic_tool_calls` | `list[Any] \| None` | optional |
| `choices` | `list[ChatCompletionResponseChoice]` | required |
| `created` | `int` | required |
| `files` | `list[Any] \| None` | optional |
| `id` | `str` | required |
| `model` | `str` | required |
| `object` | `str` | required |
| `session_id` | `str \| None` | optional |
| `system_fingerprint` | `str` | required |
| `usage` | `CompletionUsageResponse` | required |


## `ChatCompletionResponseChoice`

| Field | Type | Default |
| --- | --- | --- |
| `finish_reason` | `str` | required |
| `index` | `int` | required |
| `logprobs` | `Any` | optional |
| `message` | `ChatCompletionResponseMessage` | required |


## `ChatCompletionResponseMessage`

| Field | Type | Default |
| --- | --- | --- |
| `content` | `str \| None` | optional |
| `reasoning_content` | `str \| None` | optional |
| `role` | `str` | required |
| `tool_calls` | `list[Any] \| None` | optional |


## `ChatStreamOptions`

What a streamed chat reply reports besides its deltas.

| Field | Type | Default |
| --- | --- | --- |
| `continuous_usage_stats` | `bool \| None` | optional |
| `include_usage` | `bool \| None` | optional |


## `CompletionChunkChoice`

| Field | Type | Default |
| --- | --- | --- |
| `finish_reason` | `str \| None` | optional |
| `index` | `int` | required |
| `logprobs` | `Any` | optional |
| `text` | `str` | required |


## `CompletionChunkResponse`

| Field | Type | Default |
| --- | --- | --- |
| `adapter_generation` | `str \| None` | optional |
| `choices` | `list[CompletionChunkChoice]` | required |
| `created` | `int` | required |
| `id` | `str` | required |
| `model` | `str` | required |
| `object` | `str` | required |
| `system_fingerprint` | `str` | required |


## `CompletionPrompt`

One of: `Union[str, list[int]]`.


## `CompletionRequest`

Legacy OpenAI compatible text completion request

| Field | Type | Default |
| --- | --- | --- |
| `adapter` | `AdapterSelection \| None` | optional |
| `best_of` | `int \| None` | optional |
| `dry_allowed_length` | `int \| None` | optional |
| `dry_base` | `float \| None` | optional |
| `dry_multiplier` | `float \| None` | optional |
| `dry_sequence_breakers` | `list[str] \| None` | optional |
| `echo` | `bool \| None` | optional |
| `frequency_penalty` | `float \| None` | optional |
| `grammar` | `Grammar \| None` | optional |
| `ignore_eos` | `bool \| None` | optional |
| `logit_bias` | `dict[str, float] \| None` | optional |
| `logits_processors` | `list[str] \| None` | optional |
| `logprobs` | `int \| None` | optional |
| `max_tokens` | `int \| None` | optional |
| `min_p` | `float \| None` | optional |
| `model` | `str \| None` | optional |
| `n` | `int \| None` | optional |
| `presence_penalty` | `float \| None` | optional |
| `prompt` | `CompletionPrompt` | required |
| `repetition_penalty` | `float \| None` | optional |
| `seed` | `int \| None` | optional |
| `stop` | `StopTokens \| None` | optional |
| `stop_token_ids` | `list[int] \| None` | optional |
| `stream` | `bool \| None` | optional |
| `suffix` | `str \| None` | optional |
| `temperature` | `float \| None` | optional |
| `tool_choice` | `ToolChoice \| None` | optional |
| `tools` | `list[Tool] \| None` | optional |
| `top_k` | `int \| None` | optional |
| `top_p` | `float \| None` | optional |
| `truncate_sequence` | `bool \| None` | optional |
| `user` | `str \| None` | optional |


## `CompletionResponse`

| Field | Type | Default |
| --- | --- | --- |
| `adapter_generation` | `str \| None` | optional |
| `choices` | `list[CompletionResponseChoice]` | required |
| `created` | `int` | required |
| `id` | `str` | required |
| `model` | `str` | required |
| `object` | `str` | required |
| `system_fingerprint` | `str` | required |
| `usage` | `CompletionUsageResponse` | required |


## `CompletionResponseChoice`

| Field | Type | Default |
| --- | --- | --- |
| `finish_reason` | `str` | required |
| `index` | `int` | required |
| `logprobs` | `Any` | optional |
| `text` | `str` | required |


## `CompletionUsageResponse`

| Field | Type | Default |
| --- | --- | --- |
| `avg_compl_tok_per_sec` | `float` | required |
| `avg_prompt_tok_per_sec` | `float` | required |
| `avg_tok_per_sec` | `float` | required |
| `completion_tokens` | `int` | required |
| `prompt_tokens` | `int` | required |
| `prompt_tokens_details` | `PromptTokensDetailsResponse \| None` | optional |
| `speculative` | `SpeculativeUsageResponse \| None` | optional |
| `total_completion_time_sec` | `float` | required |
| `total_prompt_time_sec` | `float` | required |
| `total_time_sec` | `float` | required |
| `total_tokens` | `int` | required |


## `DecisionAnswer`

One of: `Union[DecisionAnswerChoice, DecisionAnswerChoices, DecisionAnswerScore, DecisionAnswerNoul, DecisionAnswerEstimate, DecisionAnswerNumber, DecisionAnswerText, DecisionAnswerDate, DecisionAnswerBox, DecisionAnswerBoxes]`.


## `DecisionAnswerBox`

| Field | Type | Default |
| --- | --- | --- |
| `box` | `DecisionBox \| None` | optional |
| `confidence` | `float` | required |
| `found` | `float` | required |
| `type` | `Literal['box']` | `'box'` |


## `DecisionAnswerBoxes`

| Field | Type | Default |
| --- | --- | --- |
| `at_least` | `bool` | required |
| `boxes` | `list[DecisionFoundBox]` | required |
| `count` | `int` | required |
| `presence` | `list[float]` | required |
| `type` | `Literal['boxes']` | `'boxes'` |


## `DecisionAnswerChoice`

| Field | Type | Default |
| --- | --- | --- |
| `choice` | `str` | required |
| `confidence` | `float` | required |
| `probabilities` | `dict[str, Any]` | required |
| `type` | `Literal['choice']` | `'choice'` |


## `DecisionAnswerChoices`

To a `choice` with `multiple`.

| Field | Type | Default |
| --- | --- | --- |
| `choices` | `list[str]` | required |
| `probabilities` | `dict[str, Any]` | required |
| `type` | `Literal['choice']` | `'choice'` |


## `DecisionAnswerDate`

| Field | Type | Default |
| --- | --- | --- |
| `date` | `str \| None` | optional |
| `found` | `float` | required |
| `path` | `str \| None` | optional |
| `span` | `list[int] \| None` | optional |
| `text` | `str \| None` | optional |
| `type` | `Literal['date']` | `'date'` |


## `DecisionAnswerEstimate`

To a `number` with a `range`.

| Field | Type | Default |
| --- | --- | --- |
| `interval` | `list[float]` | required |
| `number` | `float` | required |
| `type` | `Literal['number']` | `'number'` |
| `unit` | `str \| None` | optional |


## `DecisionAnswerNoul`

| Field | Type | Default |
| --- | --- | --- |
| `noul` | `float` | required |
| `type` | `Literal['noul']` | `'noul'` |


## `DecisionAnswerNumber`

To a `number` without a `range`.

| Field | Type | Default |
| --- | --- | --- |
| `found` | `float` | required |
| `number` | `float \| None` | optional |
| `path` | `str \| None` | optional |
| `span` | `list[int] \| None` | optional |
| `text` | `str \| None` | optional |
| `type` | `Literal['number']` | `'number'` |
| `unit` | `str \| None` | optional |


## `DecisionAnswerScore`

| Field | Type | Default |
| --- | --- | --- |
| `confidence` | `float` | required |
| `legend` | `dict[str, Any]` | required |
| `probabilities` | `dict[str, Any]` | required |
| `score` | `float` | required |
| `type` | `Literal['score']` | `'score'` |


## `DecisionAnswerText`

| Field | Type | Default |
| --- | --- | --- |
| `found` | `float` | required |
| `path` | `str \| None` | optional |
| `span` | `list[int] \| None` | optional |
| `text` | `str \| None` | optional |
| `type` | `Literal['text']` | `'text'` |


## `DecisionBox`

The edges of a box, as fractions of the picture's height and width from its top left corner.

| Field | Type |
| --- | --- |
| `bottom` | `float` |
| `left` | `float` |
| `right` | `float` |
| `top` | `float` |


## `DecisionCapabilities`

What a loaded model takes in a decision request, each option named for the request's.

| Field | Type |
| --- | --- |
| `abstain_below` | `bool` |
| `audio` | `bool` |
| `images` | `bool` |
| `multiple` | `bool` |
| `score_readout` | `bool` |
| `set_size` | `bool` |
| `types` | `list[DecisionQuestionType]` |


## `DecisionFoundBox`

One of the instances a `boxes` question found.

| Field | Type |
| --- | --- |
| `box` | `DecisionBox` |
| `confidence` | `float` |
| `found` | `float` |


## `DecisionQuestionType`

The kind of a decision question, which sets the shape of its criteria and of its answer.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `DecisionQuestionType.CHOICE` | `'choice'` |
| `DecisionQuestionType.SCORE` | `'score'` |
| `DecisionQuestionType.NOUL` | `'noul'` |
| `DecisionQuestionType.NUMBER` | `'number'` |
| `DecisionQuestionType.TEXT` | `'text'` |
| `DecisionQuestionType.DATE` | `'date'` |
| `DecisionQuestionType.BOX` | `'box'` |
| `DecisionQuestionType.BOXES` | `'boxes'` |


## `DecisionRequest`

Decision request: typed questions about a state, each answered by a decision model in one pass. It takes the shape of TypeSafe's System One API, which `/v1/systemone` also serves.

| Field | Type | Default |
| --- | --- | --- |
| `abstain_below` | `float \| None` | optional |
| `assets` | `dict[str, Any] \| None` | optional |
| `files` | `list[str] \| None` | optional |
| `images` | `list[str] \| None` | optional |
| `model` | `str \| None` | optional |
| `questions` | `dict[str, Any]` | required |
| `score_readout` | `DecisionScoreReadout \| None` | optional |
| `set_size` | `int \| None` | optional |
| `state` | `dict[str, Any]` | required |


## `DecisionRequestQuestion`

One typed question about the request's state.

| Field | Type | Default |
| --- | --- | --- |
| `criteria` | `dict[str, Any] \| None` | optional |
| `instructions` | `dict[str, Any] \| None` | optional |
| `max` | `int \| None` | optional |
| `multiple` | `bool \| None` | optional |
| `range` | `list[float] \| None` | optional |
| `step` | `float \| None` | optional |
| `type` | `DecisionQuestionType \| None` | optional |
| `unit` | `str \| None` | optional |


## `DecisionResponse`

| Field | Type |
| --- | --- |
| `answers` | `dict[str, Any]` |
| `model` | `str` |
| `usage` | `DecisionUsage` |


## `DecisionScoreReadout`

How a `score` is read from the probabilities of its levels.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `DecisionScoreReadout.MEDIAN` | `'median'` |
| `DecisionScoreReadout.MEAN` | `'mean'` |
| `DecisionScoreReadout.ARGMAX` | `'argmax'` |


## `DecisionUsage`

| Field | Type |
| --- | --- |
| `input_tokens` | `int` |
| `output_tokens` | `int` |


## `EmbeddingCapabilities`

What a loaded embedding model or reranker does with a text.

| Field | Type | Default |
| --- | --- | --- |
| `dimensions` | `EmbeddingDimensions \| None` | optional |
| `prompts` | `dict[str, str]` | required |
| `reranks` | `bool` | required |
| `tasks` | `list[str]` | required |


## `EmbeddingData`

| Field | Type |
| --- | --- |
| `embedding` | `EmbeddingVector` |
| `index` | `int` |
| `object` | `str` |


## `EmbeddingDimensions`

One of: `Union[EmbeddingDimensionsList, EmbeddingDimensionsRange]`.


## `EmbeddingDimensionsList`

Only the sizes listed

| Field | Type | Default |
| --- | --- | --- |
| `sizes` | `list[int]` | required |
| `type` | `Literal['list']` | `'list'` |


## `EmbeddingDimensionsRange`

Any whole number from `min` to `max`

| Field | Type | Default |
| --- | --- | --- |
| `max` | `int` | required |
| `min` | `int` | required |
| `type` | `Literal['range']` | `'range'` |


## `EmbeddingEncodingFormat`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `EmbeddingEncodingFormat.FLOAT` | `'float'` |
| `EmbeddingEncodingFormat.BASE64` | `'base64'` |


## `EmbeddingInput`

One of: `Union[str, list[str], list[int], list[list[int]], list[Union[str, list[dict[str, MessageInnerContent]]]]]`.


## `EmbeddingRequest`

| Field | Type | Default |
| --- | --- | --- |
| `dimensions` | `int \| None` | optional |
| `encoding_format` | `EmbeddingEncodingFormat \| None` | optional |
| `input` | `EmbeddingInput` | required |
| `model` | `str \| None` | optional |
| `task` | `str \| None` | optional |
| `truncate_sequence` | `bool \| None` | optional |
| `user` | `str \| None` | optional |


## `EmbeddingResponse`

| Field | Type |
| --- | --- |
| `data` | `list[EmbeddingData]` |
| `model` | `str` |
| `object` | `str` |
| `usage` | `EmbeddingUsage` |


## `EmbeddingUsage`

| Field | Type |
| --- | --- |
| `prompt_tokens` | `int` |
| `total_tokens` | `int` |


## `EmbeddingVector`

One of: `Union[list[float], str]`.


## `Function`

Function definition for a tool. The model's chat template gets every field as the client wrote it.

| Field | Type | Default |
| --- | --- | --- |
| `name` | `str` | required |
| `description` | `str \| None` | optional |
| `parameters` | `dict[str, Any] \| None` | optional |
| `strict` | `bool \| None` | optional |


## `FunctionCalled`

Represents a function call made by the assistant

| Field | Type |
| --- | --- |
| `arguments` | `str` |
| `name` | `str` |


## `Grammar`

One of: `Union[GrammarRegex, GrammarJsonSchema, GrammarLlguidance, GrammarLark]`.


## `GrammarJsonSchema`

| Field | Type | Default |
| --- | --- | --- |
| `type` | `Literal['json_schema']` | `'json_schema'` |
| `value` | `dict[str, Any]` | required |


## `GrammarLark`

| Field | Type | Default |
| --- | --- | --- |
| `type` | `Literal['lark']` | `'lark'` |
| `value` | `str` | required |


## `GrammarLlguidance`

| Field | Type | Default |
| --- | --- | --- |
| `type` | `Literal['llguidance']` | `'llguidance'` |
| `value` | `GrammarLlguidanceValue` | required |


## `GrammarLlguidanceValue`

Top-level grammar configuration for LLGuidance

| Field | Type | Default |
| --- | --- | --- |
| `grammars` | `list[GrammarLlguidanceValueGrammars]` | required |
| `max_tokens` | `int \| None` | optional |


## `GrammarLlguidanceValueGrammars`

Grammar configuration with lexer settings

| Field | Type | Default |
| --- | --- | --- |
| `json_schema` | `dict[str, Any] \| None` | optional |
| `lark_grammar` | `str \| None` | optional |
| `name` | `str \| None` | optional |


## `GrammarRegex`

| Field | Type | Default |
| --- | --- | --- |
| `type` | `Literal['regex']` | `'regex'` |
| `value` | `str` | required |


## `JsonSchemaResponseFormat`

JSON Schema for structured responses

| Field | Type |
| --- | --- |
| `name` | `str` |
| `schema` | `Any` |


## `Message`

Represents a single message in a conversation

| Field | Type | Default |
| --- | --- | --- |
| `audio` | `MessageAudio \| None` | optional |
| `content` | `MessageContent \| None` | optional |
| `name` | `str \| None` | optional |
| `reasoning_content` | `str \| None` | optional |
| `role` | `str` | required |
| `tool_call_id` | `str \| None` | optional |
| `tool_calls` | `list[ToolCall] \| None` | optional |


## `MessageAudio`

An earlier spoken reply, named by the `id` of its `message.audio`.

| Field | Type |
| --- | --- |
| `id` | `str` |


## `MessageContent`

One of: `Union[str, list[dict[str, MessageInnerContent]]]`.


## `MessageInnerContent`

One of: `Union[str, dict[str, str]]`.


## `NamedFunctionToolChoice`

| Field | Type | Default |
| --- | --- | --- |
| `name` | `str` | required |
| `type` | `ToolType` | `'function'` |


## `OpenAiCodeInterpreterAutoContainer`

| Field | Type | Default |
| --- | --- | --- |
| `file_ids` | `list[str] \| None` | optional |
| `memory_limit` | `str \| None` | optional |
| `type` | `OpenAiCodeInterpreterContainerType` | `'auto'` |


## `OpenAiCodeInterpreterContainer`

One of: `Union[str, OpenAiCodeInterpreterAutoContainer]`.


## `OpenAiCodeInterpreterContainerType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `OpenAiCodeInterpreterContainerType.AUTO` | `'auto'` |


## `OpenAiCodeInterpreterTool`

| Field | Type | Default |
| --- | --- | --- |
| `container` | `OpenAiCodeInterpreterContainer` | required |
| `type` | `OpenAiCodeInterpreterToolType` | `'code_interpreter'` |


## `OpenAiCodeInterpreterToolType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `OpenAiCodeInterpreterToolType.CODE_INTERPRETER` | `'code_interpreter'` |


## `OpenAiFunctionToolType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `OpenAiFunctionToolType.FUNCTION` | `'function'` |


## `OpenAiNamespaceEntry`

One of: `Union[OpenAiResponsesFunctionTool, Any]`.


## `OpenAiNamespaceTool`

A grouping of client-executed tools; the model sees each inner tool as `<namespace>.<name>`.

| Field | Type | Default |
| --- | --- | --- |
| `description` | `str \| None` | optional |
| `name` | `str` | required |
| `tools` | `list[OpenAiNamespaceEntry] \| None` | optional |
| `type` | `OpenAiNamespaceToolType` | `'namespace'` |


## `OpenAiNamespaceToolType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `OpenAiNamespaceToolType.NAMESPACE` | `'namespace'` |


## `OpenAiResponsesFunctionTool`

| Field | Type | Default |
| --- | --- | --- |
| `type` | `OpenAiFunctionToolType` | `'function'` |
| `name` | `str` | required |
| `description` | `str \| None` | optional |
| `parameters` | `dict[str, Any] \| None` | optional |
| `strict` | `bool \| None` | optional |


## `OpenAiShellEnvironment`

One of: `Union[OpenAiShellEnvironmentContainerAuto, OpenAiShellEnvironmentLocal, OpenAiShellEnvironmentContainerReference]`.


## `OpenAiShellEnvironmentContainerAuto`

| Field | Type | Default |
| --- | --- | --- |
| `skills` | `list[OpenAiShellSkill] \| None` | optional |
| `type` | `Literal['container_auto']` | `'container_auto'` |


## `OpenAiShellEnvironmentContainerReference`

| Field | Type | Default |
| --- | --- | --- |
| `container_id` | `str` | required |
| `type` | `Literal['container_reference']` | `'container_reference'` |


## `OpenAiShellEnvironmentLocal`

| Field | Type | Default |
| --- | --- | --- |
| `path` | `str` | required |
| `type` | `Literal['local']` | `'local'` |


## `OpenAiShellSkill`

One of: `Union[OpenAiShellSkillSkillReference, OpenAiShellSkillLocal]`.


## `OpenAiShellSkillLocal`

| Field | Type | Default |
| --- | --- | --- |
| `path` | `str` | required |
| `type` | `Literal['local']` | `'local'` |


## `OpenAiShellSkillReference`

A stored skill the shell tool copies into the session's working directory, under `skills/<name>/`.

| Field | Type | Default |
| --- | --- | --- |
| `skill_id` | `str` | required |
| `version` | `Any` | optional |


## `OpenAiShellSkillSkillReference`

| Field | Type | Default |
| --- | --- | --- |
| `skill_id` | `str` | required |
| `type` | `Literal['skill_reference']` | `'skill_reference'` |
| `version` | `Any` | optional |


## `OpenAiShellTool`

| Field | Type | Default |
| --- | --- | --- |
| `environment` | `OpenAiShellEnvironment` | required |
| `type` | `OpenAiShellToolType` | `'shell'` |


## `OpenAiShellToolType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `OpenAiShellToolType.SHELL` | `'shell'` |


## `OpenAiTool`

One of: `Union[Tool, OpenAiResponsesFunctionTool, OpenAiWebSearchTool, OpenAiCodeInterpreterTool, OpenAiShellTool, OpenAiNamespaceTool]`.


## `OpenAiWebSearchTool`

| Field | Type | Default |
| --- | --- | --- |
| `external_web_access` | `bool \| None` | optional |
| `filters` | `WebSearchFilters \| None` | optional |
| `image_settings` | `WebSearchImageSettings \| None` | optional |
| `return_token_budget` | `WebSearchReturnTokenBudget \| None` | optional |
| `search_content_types` | `list[WebSearchContentType] \| None` | optional |
| `search_context_size` | `SearchContextSize \| None` | optional |
| `type` | `OpenAiWebSearchToolType` | required |
| `user_location` | `OpenAiWebSearchUserLocation \| None` | optional |


## `OpenAiWebSearchToolType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `OpenAiWebSearchToolType.WEB_SEARCH` | `'web_search'` |
| `OpenAiWebSearchToolType.WEB_SEARCH_PREVIEW` | `'web_search_preview'` |


## `OpenAiWebSearchUserLocationApproximate`

| Field | Type | Default |
| --- | --- | --- |
| `city` | `str \| None` | optional |
| `country` | `str \| None` | optional |
| `region` | `str \| None` | optional |
| `timezone` | `str \| None` | optional |
| `type` | `Literal['approximate']` | `'approximate'` |


## `PromptTokensDetailsResponse`

| Field | Type |
| --- | --- |
| `cached_tokens` | `int` |


## `ReasoningEffort`

Reasoning effort. `none` aliases `off`. A chat template gets the nearest effort it knows.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ReasoningEffort.OFF` | `'off'` |
| `ReasoningEffort.NONE` | `'none'` |
| `ReasoningEffort.LOW` | `'low'` |
| `ReasoningEffort.MEDIUM` | `'medium'` |
| `ReasoningEffort.HIGH` | `'high'` |
| `ReasoningEffort.XHIGH` | `'xhigh'` |
| `ReasoningEffort.MAX` | `'max'` |


## `ReplyAudioOrder`

How a spoken reply orders its text and its audio.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ReplyAudioOrder.INTERLEAVED` | `'interleaved'` |
| `ReplyAudioOrder.SEQUENTIAL` | `'sequential'` |


## `ReplyModality`

What a chat reply is made of.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ReplyModality.TEXT` | `'text'` |
| `ReplyModality.AUDIO` | `'audio'` |


## `RerankDocument`

| Field | Type |
| --- | --- |
| `text` | `str` |


## `RerankRequest`

Rerank request: score each document against the query with a cross-encoder or a ColBERT model (Cohere / Jina shape).

| Field | Type | Default |
| --- | --- | --- |
| `documents` | `list[str]` | required |
| `model` | `str \| None` | optional |
| `query` | `str` | required |
| `raw_scores` | `bool \| None` | optional |
| `return_documents` | `bool \| None` | optional |
| `top_n` | `int \| None` | optional |
| `truncate_sequence` | `bool \| None` | optional |


## `RerankResponse`

Results ordered from the most to the least relevant.

| Field | Type |
| --- | --- |
| `model` | `str` |
| `object` | `str` |
| `results` | `list[RerankResult]` |
| `usage` | `EmbeddingUsage` |


## `RerankResult`

| Field | Type | Default |
| --- | --- | --- |
| `document` | `RerankDocument \| None` | optional |
| `index` | `int` | required |
| `relevance_score` | `float` | required |


## `ResponseFormat`

One of: `Union[ResponseFormatText, ResponseFormatJsonObject, ResponseFormatJsonSchema]`.


## `ResponseFormatJsonObject`

Structured response as any JSON object

| Field | Type | Default |
| --- | --- | --- |
| `type` | `Literal['json_object']` | `'json_object'` |


## `ResponseFormatJsonSchema`

Structured response following a JSON schema

| Field | Type | Default |
| --- | --- | --- |
| `json_schema` | `JsonSchemaResponseFormat` | required |
| `type` | `Literal['json_schema']` | `'json_schema'` |


## `ResponseFormatText`

Free-form text response

| Field | Type | Default |
| --- | --- | --- |
| `type` | `Literal['text']` | `'text'` |


## `SearchContextSize`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `SearchContextSize.LOW` | `'low'` |
| `SearchContextSize.MEDIUM` | `'medium'` |
| `SearchContextSize.HIGH` | `'high'` |


## `SerializedVideo`

| Field | Type | Default |
| --- | --- | --- |
| `audio` | `str \| None` | optional |
| `fps` | `float` | required |
| `frames` | `list[str]` | required |
| `sampled_indices` | `list[int]` | required |
| `total_num_frames` | `int` | required |


## `SpeculativeUsageResponse`

Speculative decoding's drafts over one request.

| Field | Type |
| --- | --- |
| `accepted_tokens` | `int` |
| `proposed_tokens` | `int` |
| `steps` | `int` |


## `StopTokens`

One of: `Union[list[str], str]`.


## `Tool`

Tool definition

| Field | Type | Default |
| --- | --- | --- |
| `type` | `ToolType` | `'function'` |
| `function` | `Function` | required |


## `ToolCall`

Represents a tool call made by the assistant

| Field | Type | Default |
| --- | --- | --- |
| `function` | `FunctionCalled` | required |
| `id` | `str \| None` | optional |
| `namespace` | `str \| None` | optional |
| `type` | `ToolType` | `'function'` |


## `ToolChoice`

One of: `Union[Literal['none'], Literal['auto'], Literal['required'], AllowedToolsToolChoice, BuiltinToolChoice, Tool, NamedFunctionToolChoice]`.


## `ToolType`

Type of tool

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ToolType.FUNCTION` | `'function'` |


## `WebSearchContentType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `WebSearchContentType.TEXT` | `'text'` |
| `WebSearchContentType.IMAGE` | `'image'` |


## `WebSearchFilters`

| Field | Type | Default |
| --- | --- | --- |
| `allowed_domains` | `list[str] \| None` | optional |
| `blocked_domains` | `list[str] \| None` | optional |


## `WebSearchImageSettings`

| Field | Type | Default |
| --- | --- | --- |
| `caption` | `bool \| None` | optional |
| `max_results` | `int \| None` | optional |


## `WebSearchOptions`

| Field | Type | Default |
| --- | --- | --- |
| `external_web_access` | `bool \| None` | optional |
| `extract_description` | `str \| None` | optional |
| `filters` | `WebSearchFilters \| None` | optional |
| `image_settings` | `WebSearchImageSettings \| None` | optional |
| `return_token_budget` | `WebSearchReturnTokenBudget \| None` | optional |
| `search_content_types` | `list[WebSearchContentType] \| None` | optional |
| `search_context_size` | `SearchContextSize \| None` | optional |
| `search_description` | `str \| None` | optional |
| `user_location` | `WebSearchUserLocation \| None` | optional |


## `WebSearchReturnTokenBudget`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `WebSearchReturnTokenBudget.DEFAULT` | `'default'` |
| `WebSearchReturnTokenBudget.UNLIMITED` | `'unlimited'` |


## `WebSearchUserLocationApproximate`

| Field | Type | Default |
| --- | --- | --- |
| `approximate` | `ApproximateUserLocation` | required |
| `type` | `Literal['approximate']` | `'approximate'` |

---

<small>Generated from [`bindings/python/inference_rs`](https://github.com/christopherthompson81/inference.rs/blob/master/bindings/python/inference_rs).</small>
