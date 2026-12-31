# Qwen4 chat goldens

Project Maya - qwen4moe
Specification: llama.cpp PR #33626 (commit c1ba741d), MIT

These files let the server side of qwen4moe be tested without a model: what prompt a request must
turn into (render goldens), and what message a model output must turn into (parse goldens).

| File | What it is |
| --- | --- |
| `render_cases.json` | 110 render cases: messages, tools, `add_generation_prompt`, template keyword arguments (`enable_thinking`, `reasoning_effort`, `preserve_thinking`), `continue_final_message`, and `expect_error` for inputs the template rejects. Also pins the template file and its sha256. The `fields` object documents every key. |
| `render_goldens.json` | case id -> the exact prompt string (97 cases), or `{"error": "<message>"}` for the 13 cases the template rejects with `raise_exception`. |
| `parse_cases.json` | 104 output-parser cases: generated text -> `{reasoning_content, content, tool_calls}` with the parse options. Also has the template facts the parser depends on and the table of tools the cases use. The `fields` object documents every key. |
| `tools/qwen4/make_chat_goldens.py` | writes `render_goldens.json` from `render_cases.json` |

## Regenerating

```
python3 tools/qwen4/make_chat_goldens.py                    # rewrite render_goldens.json
python3 tools/qwen4/make_chat_goldens.py --check            # CI: exit status 1 on any difference
python3 tools/qwen4/make_chat_goldens.py --show tools-one   # print the prompt of one case
```

The script needs Python 3 and jinja2 3.1 or later (the goldens were made with jinja2 3.1.6). It does not
need transformers and does not use the network. It reads the template from
the recorded model header in `tests/maya-core/real_stubs/real_headers.json` and refuses a template whose sha256 is not
the one pinned in `render_cases.json` (`50383841...72dd4e78`); `--any-template` lifts that check for
experiments. To add a render case, add it to `render_cases.json`, rerun the script and review the diff
of `render_goldens.json`. The script also fails when a case's error expectation does not hold, or when a
case passes a keyword argument the template never reads.

The script renders the way Hugging Face transformers' `apply_chat_template` does:
`ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)` with the `loopcontrols` extension
and a `{% generation %}` tag that renders its body unchanged; `tojson` is
`json.dumps(ensure_ascii=False)` with the default `", "` and `": "` separators and the key order kept;
the globals `raise_exception` and `strftime_now`; the template is called with `messages`, `tools`
(None when the case has none), `documents=None`, `add_generation_prompt` and the case's keyword
arguments. `continue_final_message` follows transformers' tag method: a marker is appended to the text
of the final message, the template is rendered without a generation prompt, and the prompt is cut at
the marker (and right-stripped when the template trimmed the space after it).

`parse_cases.json` is data kept by hand; no script regenerates it. Every expectation in it is the
output of llama.cpp's own parser at the commit of the specification (see Cross-checks).

## How the template renders

Every prompt starts with a system turn that the template writes itself, before any message:

```
<|im_start|>system
Reasoning effort is set to {effort}.<|im_end|>
```

With tools, the same turn continues after the effort line with `\n\n# Tools` and the function
signatures, one JSON object per line inside `<tools>` ... `</tools>`, followed by the call format
(`<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>`).
A tool given as a bare function, or as `{"function": ...}` without `"type"`, is wrapped into
`{"type": "function", "function": ...}`. An empty tool list renders like no tools.

### Effort levels and thinking on/off

The efforts are `xhigh`, `high`, `low` and `off`. The default is `high`. The effort comes from the
`enable_thinking` and `reasoning_effort` keyword arguments:

| `enable_thinking` | `reasoning_effort` | effort |
| --- | --- | --- |
| absent or null | absent or null | `high` |
| absent or null | `xhigh` / `high` / `low` / `off` | that value |
| `true` | absent or null | `high` |
| `true` | `xhigh` / `high` / `low` | that value |
| `true` | `off` | error: `Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.` |
| `false` | absent, null or `off` | `off` |
| `false` | `xhigh` / `high` / `low` | error: `Conflicting thinking settings: enable_thinking=false with reasoning_effort=<value>.` |

Any other `reasoning_effort` (`medium`, `none`, `HIGH`, ...) is an error:
`Unexpected reasoning effort <value>. Supported efforts are xhigh, high, low and off.` An
`enable_thinking` or `preserve_thinking` that is not a boolean or null is an error too.

The generation prompt depends only on the effort:

- thinking on (`xhigh`, `high`, `low`): `<|im_start|>assistant\n<think>`. The model writes its reasoning, then `</think>`, then the answer.
- thinking off (`off`): `<|im_start|>assistant\n<think></think>`. The model writes the answer only.

### Messages

- `system` and `user` messages: `<|im_start|>{role}\n{content}<|im_end|>\n`, content unchanged (not trimmed). `developer` renders as `system`. System messages render where they are in the conversation, each as its own turn; the template's effort turn always comes first.
- `assistant` messages: `<|im_start|>assistant\n<think>{reasoning}</think>{content}{tool calls}<|im_end|>\n`. Reasoning and content are trimmed; the `<think></think>` pair is always written, also when it is empty. The reasoning comes from `reasoning_content`, else from `reasoning`.
- History reasoning: `preserve_thinking` defaults to true (null also means true): every assistant turn keeps its reasoning. With `preserve_thinking=false` the reasoning of assistant turns before the last user message is dropped (they render `<think></think>`).
- Tool calls in an assistant turn follow the content with no separator, one after another:
  `<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n...</function>\n</tool_call>`.
  String values are written as they are; any other value is written as JSON (`tojson`). `arguments` must be an object; a string (unless blank), a list or a number is the error `Unexpected argument types. Expected dict.`
- `tool` messages: each one is its own turn, `<|im_start|>tool\n{content}\n<|im_end|>\n`. A run of consecutive tool messages with text-only content is put in the order of the calls of the latest assistant turn when every `tool_call_id` matches one of that turn's call ids (compared as strings). Otherwise (an id that matches no call, a missing id, or a result whose content is not text, such as media parts or an object) the run keeps its input order.
- Content parts: text parts are joined with no separator. `image` / `image_url` render as `<|vision_start|><|image_pad|><|vision_end|>`, `video` / `video_url` as `<|vision_start|><|video_pad|><|vision_end|>`, `audio` / `audio_url` as `<|audio_start|><|audio_pad|><|audio_end|>`. Any other part type (for example OpenAI's `input_audio`) is the error `Unexpected content part type <type>. ...`. Content that is neither a string nor a list is written as JSON; null content writes nothing.
- Any other role is the error `Unexpected message role <role>. ...`.

## Parse goldens

The parser of the specification is `common_chat_params_init_qwen3_coder` in
`common/parsers/qwen3-coder.cpp`, in its compact-think form: llama.cpp selects it for Qwen4 because the
template's thinking-off generation prompt ends with `<think></think>`. It parses
`generation_prompt + output`, so with thinking on (the generation prompt ends with `<think>`) the
output starts inside the reasoning. Thinking is never "forced open" in any other way.

- Reasoning runs from `<think>` to `</think>` (one newline right before `</think>` is not part of it), or up to a `<tool_call>` when the model calls a tool without closing the reasoning (a newline before that `<tool_call>` stays in the reasoning). White space right after `<think>` and right after `</think>` is skipped. An output that never closes the reasoning is all reasoning.
- With `reasoning_format` `none` nothing is extracted: content holds `<think>`, the reasoning and `</think>`. Every other `reasoning_format` (llama-server's default is `deepseek`) extracts the reasoning like `auto`.
- Without tools (or with `tool_choice` `none`) everything after the reasoning is content, tool-call text included; a `<tool_call>` still ends the reasoning.
- With tools, content runs up to the first `<tool_call>`; one or two newlines before it are not content. A call is `<tool_call>\n<function={name}>\n` + parameters + `</function>\n</tool_call>`, then optional white space. A bare `<function=...>` without `<tool_call>` is content for Qwen4.
- Parameter values end at `\n</parameter>\n`. A parameter whose schema has no string type is parsed as JSON, with no white space around it. A string-only parameter is the raw text. A parameter whose type is a union with string tries the other JSON types first and falls back to the raw text (so `null` for `["string", "null"]` is JSON null, `42` for `["string", "integer"]` is a number, and invalid JSON is a string). Required parameters may come in any order, optional ones after them. Arguments keep the order of the output.
- More than one call is accepted only with `parallel_tool_calls`.
- `json_schema` (response_format): after the reasoning the answer must be one JSON value; it becomes the content. The schema itself is not checked by the parser. Anything else in front of the value (a code fence, for example) is a parse error, the only one among the cases (`edge-json-schema-code-fence`).

### llama.cpp behaviour the goldens keep (worth a decision)

The goldens record what llama.cpp does, including these behaviours:

- The tool-call parser is not anchored at the end of the output. When it can go no further, the rest of the output is dropped without an error (`unparsed` holds the dropped tail): text after the last call, a second call when `parallel_tool_calls` is off, a call of an unknown tool, a call with an unknown or missing parameter or a value that is not valid JSON (the whole call is dropped, the message can end up empty), text after a JSON answer.
- When streaming (feed per token, then finish), a final parse that comes out empty keeps the last non-empty partial message, so the stream ends with an unfinished call (`expect_streamed`).
- `tool_choice` `required` is not enforced by the parser, only by the sampling grammar.
- `json_schema` with `reasoning_format` `none` consumes the reasoning without returning it anywhere.
- Partial messages hold back text that may be the start of a tag or of the newlines before `<tool_call>`; an unfinished call shows its arguments as the JSON text so far (`arguments_text`).

## llama.cpp's server

How llama-server at the commit of the specification feeds this template, for a server that should
behave the same:

- `enable_thinking` is always passed, as a boolean: true by default (false when the server runs with `--reasoning off`), overridden by `chat_template_kwargs`. A request that sets `reasoning_effort` to `off` through `chat_template_kwargs` and leaves `enable_thinking` alone therefore gets the conflict error, where transformers (no `enable_thinking`) renders effort `off`.
- The request field `reasoning_effort`: `none` or `off` sets `enable_thinking` to false and removes the effort keyword (effort `off`). llama.cpp probes the template for its levels: it lists `low`, `high` and `xhigh`, and the request values `minimal`, `medium` and `max` are refused with an error before rendering. Any other value goes to the template, which accepts only `xhigh`, `high`, `low` and `off`.
- Media parts do not reach the template: the server puts a media marker in the text and the multimodal projector inserts the embeddings there, so llama.cpp's prompt text never holds the pad placeholders.
- A trailing assistant message is continued (prefill) unless that is turned off, so `basic-ends-with-assistant` would be a continuation in llama-server. The continuation keeps the content as it is, trailing space included (`<think>I'm thinking</think>Hello, `), and an assistant message with reasoning but no content continues inside the reasoning (`<think>I'm`). transformers' `continue_final_message` gives `...Hello,` and `<think>I'm</think>` for the same messages (cases `continue-final-message*`).
- Tool call ids are not part of the parse; the server assigns them.

## Cross-checks

Both goldens were compared with llama.cpp at the commit of the specification (CPU build), through a
throwaway harness linking libllama-common.

Render (`common_chat_templates_apply`):

- Case JSON straight into llama.cpp's own Jinja engine: 94 identical prompts and 13 cases rejected by both with the same message, so 107 of the 108 comparable cases agree (the 2 continuation cases are not a template feature). The one difference, `tool-call-numbers`, is a llama.cpp bug: the integer 12345678901234567890 wraps to -6101065172474983726 when llama.cpp converts JSON to template values.
- Through llama.cpp's OpenAI message and tool parsers, as the server does: 79 identical prompts (9 of them with media passed as typed parts) and 10 rejected by both. 13 cases use input forms that llama.cpp's parsers refuse: 11 of them render with transformers (they carry a note in `render_cases.json`) and the template rejects the other 2 as well. 8 cases differ, all from llama.cpp's input normalisation: the `reasoning` key is ignored (`history-reasoning-key`), tool specs are reduced to name, description and parameters (`tools-extra-keys`, `tools-no-description`), string arguments are parsed as JSON (`tool-call-string-arguments` renders, `tool-call-blank-string-arguments` fails), the integer wrap above, and the two continuation cases.

Parse (`common_chat_session`, i.e. `common_chat_parse`): all 104 cases are machine-confirmed, 102 of
them fed three ways (one token at a time with the eight special tokens below registered as token ids,
one character at a time as text, and the whole output at once) and 2 cut-inside-a-tag cases fed as text
only. The generation prompt of every case, the `unparsed` tail and the template facts in
`parse_cases.json` were confirmed the same way. The special tokens are `<|im_start|>`, `<|im_end|>`,
`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>` and `</tool_response>`.

Sources of the parse cases: the Qwen4 cases of `tests/test-chat.cpp` (the Qwen4 block, the generation
prompts and `test_qwen4_chat_session`), the Qwen3.5 and Qwen3-Coder cases that apply (thinking cases
rewritten in the compact Qwen4 layout are marked "made compact"), parameter typing from
`common/parsers/qwen3-coder.cpp`, and added edge cases and partial states.
