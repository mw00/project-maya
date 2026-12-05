# tools/ci - finding a frozen decode (#1447, #1448)

`check.sh` and `t1.py` answer "same answers, same speed?". These three scripts answer a different question:
**which host wait is the engine stuck in**, and what happens when that wait is bounded. They do not change the engine's
defaults, and their numbers are the engine's own - not publishable speeds (that is `./maya.sh --bench`).

## One probe

`stall_probe.py` starts a build with a probe config, sends one GEN request (a prompt text or exact token ids), and
watches the engine log for `glm stream wait: ... stuck ...` (and the older `no progress for ...`). At the first report it
captures, before the serve watchdog or a SIGINT ends the engine: the trigger line, a 400-line log tail, a gdb
`thread apply all bt`, every thread's `/proc` wchan, the process status (RSS, swap, faults), per-GPU utilisation/power/
memory, and the tail of `MAYA_GLM_DFLASH_TL` / `_STATS`. It writes `meta.json` with the site, the seconds, the token
count from the last `thinking:` line and, with `--recovery`, the time until a fresh engine answers a short request.
`probe.log` is the run's own logger: the start, the engine's READY, the GEN, every report caught, the capture and the
final status, plus a heartbeat every 30 s with the last token count. A watcher that dies on its own is written there
and the run is marked `watcher-error` - such a run says nothing about freezes.

```sh
cd /media/alex/CUSU960/opt/maya/project-maya
python tools/ci/stall_probe.py --tree . --config maya-maya-l-probe.json --gpus 0,1,2,3,4,5,6,7,8 \
    --prompt /path/to/the-real-prompt.txt --ctx 262144 --max-new 1200 --stall-s 20 \
    --label 9gpu-baseline --out ~/maya-ci/stall/baseline
```

To check the recovery path (the request ends at the limit instead of the 180 s watchdog):

```sh
python tools/ci/stall_probe.py ... --fail --stall-s 30 --recovery --label 9gpu-fail \
    --out ~/maya-ci/stall/fail
```

Attach to an engine that is already frozen instead of starting one (capture only, no request):

```sh
python tools/ci/stall_probe.py --tree . --config maya-maya-l-probe.json \
    --attach <pid> --log maya-maya-l.log --label attached --out ~/maya-ci/stall/attached
```

`--env K=V`, `--arg "--name value"` and `--drop --name` change one run only. `--prompt-ids FILE` takes a JSON list of
token ids when the exact prompt of a past run has to be replayed. The tokenizer needs Python's `regex` module: the
script restarts itself under the install's `.venv` python when the system one lacks it; otherwise run it with that
python yourself (or `pip install regex`).

A short prompt tests only the decode: #1448's freeze came after a **65,618-token** prompt (`reading the prompt:
65,618 tokens` in its report), so use a long file, made with `make_long_prompt.py` below, or the real prompt from the
issue (with its checkpoint prefix reuse) for the faithful reproduction. To make a prompt of another size, measured with the pack's own tokenizer:

```sh
/media/alex/CUSU960/opt/maya/project-maya/.venv/bin/python3 tools/ci/make_long_prompt.py \
  --tokenizer /media/alex/ADATA_LLM_1TB/maya/Maya-data/models/Maya-L/pack/tokenizer \
  --tokens 140000 --out tools/ci/prompts/long-140k.txt
```

Without `--tokenizer` the script uses a characters-per-token estimate and says so; use the venv python for the exact
count. A 140K-token prompt needs a longer probe timeout (`--timeout 3600`): the load takes ~4.5 min and the prompt
read at ~240 tok/s takes ~10 min on the 9-GPU box.

## A sweep of arms

`stall_sweep.py` runs a JSON list of arms with the same tree, config, GPUs, prompt and context; only each arm's
`env`, `arg` and `drop` differ. `tools/ci/stall-arms.json` holds the arms of the two issues: baseline, ahead-off,
winthreads-off, prio-off, gpu-stage, win-prov-off, kda-graph-off, draft-off (a control) and parallel4-dflash.

```sh
python tools/ci/stall_sweep.py --tree . --config maya-maya-l-probe.json --gpus 0,1,2,3,4,5,6,7,8 \
    --prompt /path/to/the-real-prompt.txt --ctx 262144 --max-new 1200 \
    --arms tools/ci/stall-arms.json --out ~/maya-ci/stall/sweep-1 --timeout 900
```

It writes one folder per arm and `summary.tsv` / `summary.json` with: status, the site named by the report, seconds
to the report, the frozen token count, tok/s and drafts accepted from the request's DONE line (if it finished), and
the recovery time. Post that TSV with the first arm's `capture-1/gdb.txt` and `capture-1/engine-tail.log`.

## Prefill comparison

`prefill_report.py` turns `glm prefill:` / `glm vram:` lines of any logs into a TSV and a Markdown table: tokens,
chunk size, the engine's tok/s and ms/token, the largest `hop in` time across the parts, and the smallest free VRAM.

```sh
python tools/ci/prefill_report.py --log baseline=/tmp/stall/baseline/engine.log \
    --log chunks=/tmp/stall/chunks/engine.log --out ~/maya-ci/prefill
```

The engine's settings that produced each log belong beside the table: a number without them means nothing.

## Reading the site

- `glm dflash draft_finish` - the wait is on the drafter's stream on the last GPU (the two issues' backtrace).
- `glm window begin CUDA<n>` / `glm window crew CUDA<n>` - the wait is in the pipelined window's begin or in a crew
  thread waiting for the part before it.
- `glm window pick CUDA<n>` / `glm window commit wait` - the window's pick event or its commit never landed.
- `glm dflash drain (drafter)` - the final drain into the drafter's stream.
- `watchdog` with no `glm stream wait:` line - the engine does not carry the instrumented waits; rebuild it.

A stable site across three captures is the thing to fix; a different site each time points at a cross-stream cycle.

## Note on GLM's learned state

As in `README.md`, a start's learned CPU-lane timing and pack files decide where experts run, and with them the
answers. Use the same pack folder and the same learned files for every arm of one sweep, and run GLM arms one at a
time (they share the CPU lane). The scripts do not set those files aside: the sweep is a diagnosis of a freeze, not an
answer-equivalence check.
