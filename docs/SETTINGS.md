# Runtime settings

Use `./maya.sh paths` to locate managed state and `./maya.sh --probe` to inspect the
runtime before changing the configuration. The first [setup](SETUP.md) links local
weights and the selected runtime. Launch that configuration with `./maya.sh launch`.

## Configuration and paths

- `MAYA_DATA_DIR` selects the managed data directory. The packaged launchers set this for you.
- `--model` selects the model family. `--quant` selects a tier within the family.
- `--model-dir` names the local directory containing the weights and companions.
- `--backend` selects a backend for setup. Use `--cpu` for explicit CPU execution.
- `--port` changes the HTTP port. Keep the service on loopback unless access controls are in place.

## The expert pool's size

Allow for model weights, context, parallel requests, the display and other applications.
Compare the reported free VRAM with [memory requirements](MEMORY.md) for your model.
A smaller context or fewer parallel requests can leave more memory for experts.
When measuring a change, keep the model files, request, seed and backend fixed.

## Hy4-Flash

Use family `hy4`. The catalogue includes `Maya-XS-8GB`, `Maya-S` and `Maya-M`.
Keep the n-gram table associated with the selected weights. Avoid mixing companion
files from different model releases. Check the [catalogue](../models/production-catalogue.json)
for current identifiers.

## Engine options

For the direct engine, `--max-context` controls the context limit and `--parallel`
controls concurrent slots. Use `--kv-capabilities` to check cache support before selecting
a format. Backend and module capabilities vary. See the [interface inventory](maya-core/PARITY.md)
and [commands](FLAGS.md).

For existing installs, see [migration and recovery](LEGACY_MODELS.md). The
[v1.2.48 settings reference](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/SETTINGS.md)
documents the old engine-specific variables.

## DeepSeek native grammar

| Variable | Default | Effect |
| --- | --- | --- |
| `MAYA_DS4_GRAMMAR` | unset (off) | `1`: advertise native GBNF on supported DS4 byte-BPE GGUF starts |

Supply `grammar`, `guided_grammar` or `structured_outputs.grammar` explicitly to
chat completions or Anthropic messages. Existing JSON response-format settings
retain their handling. Native grammar supports delayed activation after reasoning
and request-local replay, including speculative verification. Active tools and
Responses grammar are currently rejected explicitly. `tool_choice: "none"` can
be used with an otherwise tool-capable client.
See [grammar syntax, bounds and protocol](maya-core/spec/grammar.md).
