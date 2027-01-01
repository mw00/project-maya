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

## GPU lights

NVIDIA Founders Edition cards (RTX 20 series and newer) report lighting zones through NVAPI: `libnvidia-api.so.1`
on Linux (driver 525+) and `nvapi64.dll` on Windows. Maya can use those lights as a sign of the server's state, so a
card across the room shows whether the model is idle, reading a prompt or writing an answer.

The feature is **off by default**. Enable it with `MAYA_GPU_LIGHT=1` in the shell environment or in the active model
config's `env` block; a shell `MAYA_GPU_LIGHT` wins over the config's env, and `0` / `off` / `false` turns it off.
The value may also be a JSON object string with the options below:

```sh
MAYA_GPU_LIGHT=1 ./maya.sh launch
MAYA_GPU_LIGHT='{"lettering_pulse_s": 4}' ./maya.sh launch
```

```json
{ "env": { "MAYA_GPU_LIGHT": "1" } }
```

| State | When | RGB/RGBW zones | Single-colour zones (white lettering) |
| --- | --- | --- | --- |
| Idle | no request running | dim white (`idle_color`, `idle_brightness`, 20%) | off (`lettering_idle`, 0%) |
| Reading | a prompt is being read (prefill) | amber (`reading_color`, `active_brightness`, 100%) | pulse (`lettering_pulse_min` 10% to `lettering_active` 100%) |
| Busy | thinking or answering | blue (`busy_color`, `active_brightness`, 100%) | pulse (`lettering_pulse_min` 10% to `lettering_active` 100%) |

On an **RTX 3090 Founders Edition** the X-shaped strip (`front`, RGBW) takes the state's colour, while the white
**"GEFORCE RTX" lettering** (`top`, single colour) is a white LED only: software switches it off when idle and pulses
its brightness while a request runs, but cannot change its hue. Cards with only single-colour lights (an RTX 5090,
for example) show the activity as that pulse. Answers and inference speed are unchanged: the RGB/RGBW zones are
written only when the state changes, and the lettering's pulse steps its brightness finely (about 33 steps a second
while a request runs, never per token).

| Setting | Default | What it does |
| --- | --- | --- |
| `idle_color`, `idle_brightness` | `#ffffff`, `20` | RGB/RGBW zones while idle |
| `reading_color` | `#ffb020` | RGB/RGBW zones while reading a prompt |
| `busy_color`, `active_brightness` | `#2f9bff`, `100` | RGB/RGBW zones while thinking / answering |
| `lettering_idle` | `0` | single-colour zones (the white lettering) while idle; `0` = off |
| `lettering_active` | `100` | peak (or steady) brightness of single-colour zones while active |
| `lettering_pulse_min` | `10` | dimmest point of the lettering's pulse |
| `lettering_pulse_s` | `3` | seconds per pulse (0-10 s); `0` = steady at `lettering_active` |
| `poll_s` | `0.03` | how often the state and pulse are checked (0.02-10 s; fine steps while active, 0.2 s while idle) |

The card's own saved lighting is restored when the server stops. `python -m maya_app.serve.gpu_light --check` lists
the cards and lighting zones NVAPI sees without changing them (run it on a server to see whether its card is
supported). Use one lighting program at a time: FE Light Controls or OpenRGB writing the same zones would fight
Maya's colours.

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
