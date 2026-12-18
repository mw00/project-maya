# The morning release check of maya-qwen4moe

One build, one run, one line. Four scripts, one driver:

    build.sh BACKEND [BUILD_DIR]      build maya-qwen4moe for one backend (cpu, cuda sm_70, hip gfx1151, sycl)
    run.sh MODEL_DIR BACKEND [flags]  the check: 3 answers through the server's API, then maya.py --bench
    build.ps1 / run.ps1               the Windows twins: the same arguments, steps, checks and summary line

`run.sh` and `run.ps1` both call `smoke.py`, so the two platforms cannot drift: one file decides what is asked, what
counts as an answer, and how the line is built. The scripts themselves only find Python (or the compilers) and pass
the arguments through.

The Python they find must also have the server's own modules (`jinja2`, which `serve/frontend.py` imports at its
start): a run on a Python without them stops with its one line naming `Q4_PYTHON` and Maya's `.venv`, instead of
failing later at the server's start for a reason that does not name the cause.

`build.ps1` hands the work to `tools/qwen4/ci/build_backend.ps1`, which needs PowerShell 7.2. On Windows PowerShell 5.1
it builds the cpu backend itself, in maya.py's order (Visual Studio's environment from vswhere and vcvars64.bat, then
`cmake -DMAYA_QWEN4MOE_ONLY=ON`, then the `maya-qwen4moe` target), and a GPU backend there stops with exit 2 and says
that it needs pwsh 7.

## What one run does

1. **The model folder.** The quant's parts are found as unsloth lays them out (the first part is what `--model`
   names), and with them the options as `tools/qwen4moe_setup.py` arranges them: `engram/*.gguf_file` is the n-gram
   table (`--ple`; without one the quant's own last part is the table), the drafter is the MTP block inside the model
   file (a separate `MTP/*.gguf` is passed as `--mtp` only where the engine's `--help` lists that flag - this engine
   does not, and a flag it does not list is never passed: the start would be `error: unknown argument`), and
   `mmproj-*.gguf` beside the model or in the folder is the vision projector. A tokenizer is written from the model's
   own GGUF into the run folder when the setup has not written one into `MODEL_DIR/maya-qwen4moe/tokenizer`.
2. **Three answers, through the server's OpenAI API** (`serve/server.py`, `POST /v1/chat/completions`, greedy,
   thinking off, 128 tokens each):
   - *chat*: why the sky is blue - prose, non-empty, and it must name the sky's colour (blue / sunset / Rayleigh /
     scattering / wavelength: a release line that says PASS must not carry text about something else);
   - *code*: `fib(n)` in Python - must hold a `def fib`;
   - *tool*: the weather in Lisbon with a `get_weather` tool offered - must come back as a call whose JSON arguments
     parse.
   Each answer must be non-empty, at least 8 characters, and free of a block of 24+ characters repeated three times;
   and `GET /metrics`' `loop_guard` counters must not move (detected / stopped / collapsed).
3. **The picture.** This engine refuses `GENI` in `--serve` (no vision tower in the serve path yet: `INFO vision=none`,
   `q4_serve.cpp`'s GENI refusal), so the picture question cannot be asked through the API today. With `--mmproj` the
   vision tower alone is checked instead - one fixed 32x32 picture through `--encode-image`/`--dump-image` - and the
   run folder's log says that no picture request was made. This is the one check that is not what a release wants.
4. **The numbers.** `maya.py --bench --config <run>/config.json` - Maya's own standard (`tools/maya_bench.py`): one
   engine session, the quiet-machine check (locks, CPU load, GPU busy), 3 answers of 256 tokens and the 2K / 8K
   prompts three times each, medians, and what drafting chose. The server is stopped first: the bench refuses a
   machine another server holds. The bench runs only when the three answers passed. The default `--ctx 16384` is what
   the 8K prompt needs (`maya_bench.plan_prompts` drops a size that does not fit `ctx - 64`); a release number taken
   at another context is not comparable, so keep it among the release's own settings.
5. **One line** on stdout:

       qwen4moe smoke: linux-x86_64 | backend cpu | devices CPU (<n> threads) | quant <the quant> | experts <v> VRAM / <r> RAM / <d> drive (of <n>) | prompt <p> tok/s | decode <k> tok/s | drafting <what> | PASS

   (the prompt field names every prompt size the bench read: `2K`, `8K`, comma-separated).

   Everything else - the config, the server's log, the bench's log, the answers - stays in the run folder (a new one
   under the system's temp folder; `--work DIR` to choose it, `--keep` to keep a passing one; a failed run keeps its
   folder). Exit status 0 PASS, 1 FAIL, 2 a usage error.

## The offload cases

| Flag | What it sets | For |
|---|---|---|
| `--vram-cap MIB` | `MAYA_Q4_GPU_VRAM_MIB` | force the experts above a small VRAM budget into RAM |
| `--drive [PCT]` | `MAYA_Q4_GPU_EXPERTS_RAM=PCT` (no value: 0) | force the experts above VRAM and RAM onto the drive tier |
| `--devices 0,1` | `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`, the config's `gpu`, and `--gpus` for two or more | one card, or a layer split |

These are the engine's own knobs (`src/qwen4moe/q4_dev_tiers.h`); the check adds no engine flag of its own. The
settings also go into the config's `env`, so the bench's engine gets exactly the placement the answers ran with.

## What is missing (said, not worked around)

- **Pictures in `--serve`**: the engine reads no pictures there (`GENI` is refused, `INFO vision=none`), so the
  picture question is the vision tower alone. Serving pictures needs the engine's own work, not a flag here.
- **`--backend sycl`**: the engine says "the sycl backend is not built into this maya-qwen4moe yet" unless the build
  defines `Q4_WITH_SYCL`; `build.sh sycl` builds and compiles the kernels (the compile gate), it cannot run the check.
- **A CPU run's quiet check**: `maya.py --bench` waits, for a `cpu` config, only on the CPU load, the hot flag and the
  run-wide lock - another program on a GPU does not slow a CPU number (every other backend still checks its GPUs).
  The lock stays, so a CPU check and a GPU benchmark cannot overlap on one box; when it is taken, the wait says so
  ("GPU lock gpu0 is held: ...") instead of failing as an unnamed quietness problem.

## Examples

    tools/qwen4/smoke/build.sh cpu build-q4
    tools/qwen4/smoke/run.sh ~/models/UD-IQ1_S cpu --build build-q4

    source ~/q4tc/env.sh
    CUDACXX=$Q4_CUDA12_HOME/bin/nvcc tools/qwen4/smoke/build.sh cuda build-q4-cu12
    tools/qwen4/smoke/run.sh ~/models/UD-Q4_K_XL cuda --build build-q4-cu12 --devices 0 --vram-cap 20480

    tools/qwen4/smoke/run.sh ~/models/UD-Q4_K_XL hip --build build-q4-hip --drive 50 --bench-wait 20
