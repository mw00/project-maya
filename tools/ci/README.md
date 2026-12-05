# tools/ci - the shared quick check of a test box (T1)

Finding a frozen decode (#1447, #1448) - `stall_probe.py`, `stall_sweep.py` and `prefill_report.py` - is described in
[STALL_PROBE.md](STALL_PROBE.md).

One script for every helper: `check.sh`. Nobody writes wait loops, lock files or build chains by hand.

    check.sh --tree DIR --config FILE.json --gpus 0[,1,2] [--env K=V]... [--arg "--name value"]... [--drop --name]...
             [--ctx 16384] [--label TEXT] [--lock NAME]... [--target NAME]... [--no-build] [--build-only]
             [--timeout SECONDS] [--keep-learned]

What a run does:
1. **Build** - `ninja` in `DIR/build`, only what changed (the config's engine; `--target` names others, e.g. a test).
   A first build of a tree is configured with the box's options in `$MAYA_CI/cmake.args`. One build a tree at a time.
2. **Lanes** - `flock` on `$MAYA_CI/locks/gpuN` for every GPU asked (and on any `--lock NAME`, e.g. `--lock ram` for
   a model that fills the RAM). A busy lane is waited for; the kernel frees a lane when the script ends, however it
   ends. Three single-GPU checks run side by side; a 3-GPU check waits for all three.
3. **T1** (`t1.py`) - the model loaded once at a small context (`--ctx`, 16384 by default), three fixed greedy
   requests (a short question, a ~2K-token text to summarise, a code request), then:
   - the hash of the answers' token ids (`ids`) - equal hash = same answers;
   - the hash of the input tokens (`input`) - two runs asked the same thing when it is equal;
   - the engine's own figures of each request (DONE line: prompt tokens/s, decode tokens/s, drafts accepted) and its
     log's speed and layout lines;
   - one line appended to `$MAYA_CI/results.tsv`; the engine log, the config used and the token ids in `$MAYA_CI/logs`.

T1 answers "same tokens as the last release?" and "did the speed line move?" in a few minutes. It is never a
publishable speed: that is `./maya.sh --bench` (T2), run only when a T1 speed moves more than 3%, a default hot path
changed, or a number will be published.

The config is any `maya-<model>.json` a setup wrote. The same file serves every build: paths under its own `cwd` are
moved to `--tree`. `--gpus`, `--ctx`, `--env`, `--arg` and `--drop` change one run only, e.g.

    check.sh --tree trees/v1187 --config cfg/glm-s.json --gpus 0                        # the last release, 1 GPU + RAM
    check.sh --tree trees/batch --config cfg/glm-s.json --gpus 0,1,2                    # the batch on a split
    check.sh --tree trees/batch --config cfg/glm-s.json --gpus 1 --env MAYA_GLM_DFLASH_GPU_STAGE=1 --label glm-1424
    check.sh --tree trees/batch --config cfg/ds-xs.json --gpus 0,1 --arg "--tp 2" --lock ram

The expert profile a start reads and rewrites (GLM, DeepSeek) is each run's own copy of the build's shipped one, so
two runs begin alike and lanes never share it (`--keep-learned`: the config's own file).

What a start measures once and keeps decides where experts run - and so the answers of a layout with a RAM tier.
T1 therefore gives every build the box's one copy of GLM's CPU-lane timing (`$MAYA_CI/learned/glm-cpu-cal.txt`, kept
from the first run that measured it) and sets a GLM pack folder's learned files aside (`vram-late.txt`, `slots/`).
Without that, two builds of the same source answer differently on one GPU + RAM. Compare a one-GPU run only with a
run on the same card number (GPU 0 and GPU 1 answer differently), and run GLM lanes one at a time (`--lock cpu`):
they share the pack folder and the CPU lane. DFlash2 drafting on a split is not steady between two runs of one build
on V100s: its hash proves nothing there.

Layout of `$MAYA_CI` (default `~/maya-ci`): `check.sh t1.py prompt2k.txt` (copies of this folder), `cmake.args`,
`python` (a link to a venv with the server's packages), `repo` (a clone fed by bundles) with its worktrees in
`trees/`, `cfg/` (the configs), `locks/`, `logs/`, `results.tsv`.

A new tree on a box that cannot reach the remote: bundle on the other PC, `git -C repo fetch <bundle>
"refs/heads/*:refs/heads/bx/*"`, then `git -C repo worktree add --detach ../trees/NAME bx/BRANCH`. A tree that only
moves to another commit (`git -C trees/NAME checkout --detach <commit>`) rebuilds only what changed.
