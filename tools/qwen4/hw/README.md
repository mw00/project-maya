# tools/qwen4/hw - one command per test PC

The hardware validation of maya-qwen4moe (docs/QWEN4MOE_PLAN.md, Step 9 and section 8) runs the harness
tools/qwen4/hw_validate.py on each test PC. These scripts are the wrapper the lead starts there: they check that
the PC is free, build the engine for that PC's backend, run the rows the engine has, hold the GPU lock, and leave
one folder with the report.

    tools/qwen4/hw/run_linux_nvidia.sh   Linux, NVIDIA (CUDA): the three-V100 PC
    tools/qwen4/hw/run_linux_amd.sh      Linux, AMD through ROCm (HIP): the integrated-graphics PC
    tools/qwen4/hw/run_windows.ps1       Windows 11 with WSL2 (SYCL): the Arc PC, native and in WSL2
    tools/qwen4/hw/collect.py            one report.md and report.json out of a folder of runs

Nothing in them names a machine, a user, an address or a vendor's serial: every value is an option or an
environment variable, and each script prints its plan first with `--dry-run` (nothing is built or run then).

## The commands

Three V100s, building and testing the CPU and CUDA backends, real model in a quant folder:

    tools/qwen4/hw/run_linux_nvidia.sh --dry-run
    tools/qwen4/hw/run_linux_nvidia.sh --model <path-to-model-folder> \
        --lock-dir <path-to-lock-dir> --out <path-to-results>

Integrated AMD graphics, HIP, no real model (row d is not available without `--model`):

    tools/qwen4/hw/run_linux_amd.sh --dry-run
    tools/qwen4/hw/run_linux_amd.sh --rows build,a,b,c,f,speed --gpus 0 \
        --lock-dir <path-to-lock-dir> --out <path-to-results>

Windows 11 with WSL2, SYCL with icx on Windows and icpx in WSL2:

    pwsh -File tools/qwen4/hw/run_windows.ps1 -DryRun
    pwsh -File tools/qwen4/hw/run_windows.ps1 -LockDir <path-to-lock-dir> -Out <path-to-results> \
        -WslconfigMemoryGb 40

`--help` (`-?` on PowerShell) prints every option; anything the harness has and a script does not (a picture for
row j, a temperature command, an extra option) goes after a bare `--` on Linux (`-HarnessArgs @('--picture', $p)`
on PowerShell) and reaches tools/qwen4/hw_validate.py unchanged. A dropped connection costs nothing that passed: rerun with
`--resume` (`-Resume`), and the newest `<label>-*` folder under `--out` is used again, keeping the items that
passed on the same commit with the same options (`--run DIR`, `-RunFolder DIR` names the folder instead).

## What a run folder holds

`<out>/<label>-<UTC stamp>/`:

    report.md, report.json        the runs merged: every item with its status and reason, one table per row
    run/ or windows/, wsl/        one folder per platform: report.md, report.json, items/<row>-<backend>.json,
                                  logs/<row>-<backend>.log
    harness.log                   everything the harness printed (one file per platform on Windows)
    wslconfig.orig                the .wslconfig backup, when the run changed it (kept, never overwritten)

Statuses are the harness's: pass, fail, known_fail, not_available, not_run, stopped, error. `not_available` is
what a row gets while the engine has no such backend or feature; it is never a pass.

The report also carries every row of the plan's matrix (Step 9.2) that the run did not measure: the rows the
harness has no row for yet (e, g, h, i, k, l) and the harness rows a run did not ask for are `not_run` with the
reason, so a report cannot read as full Step 9 coverage while a row was never measured.

## The rules, and where they are

| Rule (plan section 8) | Option |
|---|---|
| a lock file per GPU, held only while running | `--lock-dir DIR` (Windows: `-LockDir`), `--no-lock` (Windows: `-NoLock`), `--lock-held-ok` (Windows: `-LockHeldOk`) |
| the lock file the plan names for a machine | `--lock FILE` (repeatable; e.g. a `radeon` lock rather than `<lock dir>/gpu0`), or `$Q4_HW_LOCK_DIR` |
| never a given GPU index | `--gpus 0,1,2` and `--never-gpu 3` (Windows: `-Gpus`) |
| stop at once at 80 C | `--max-temp 80`, `--temp-cmd`, `--hot-flag FILE`; Windows: `-MaxTemp`, `-TempCmd`, `-HotFlag` |
| keep 40 to 60 GB of disk free | `--min-free-gb 50` (AMD: 10, Windows: `-MinFreeGb`, 15), checked before the build and before every item |
| the owner's service on port 8080 | `--server-port 8080`, `--server-in-use-ok` (Windows: `-ServerPort`, `-ServerInUseOk`) |
| the real-model rows | `--model PATH` (adds row d), `--mmproj PATH`; Windows: `-Model`, `-Mmproj` (and `-WslModel`, `-WslMmproj` for a file on WSL's own disk) |
| WSL2 memory, then `.wslconfig` back | `-WslconfigMemoryGb N` (a backup in the run folder that a resume never overwrites, restored in `finally`) |
| the lock dir of the machine | `$Q4_HW_LOCK_DIR`, or the option above |
| silence is not a pass | every row the engine cannot run is `not_available` with the reason |

`--dry-run` on all three scripts prints the plan and stops at nothing: the checks that belong to a real run (a
busy port, a hot flag, too little disk) are warnings there, never an exit.

The AMD script never stops, restarts or reconfigures the owner's service: it checks the port before the GPU rows
and refuses to start unless `--server-in-use-ok` says the service stays up (it is left alone either way). The
same holds on Windows (`-ServerPort`, `-ServerInUseOk`).

The Windows script holds one lock file for the whole PC, because Windows and WSL2 see the same GPU, and it is the
only script that writes `.wslconfig`: only with `-WslconfigMemoryGb`, only after copying the original into the
run folder (a copy a resume never overwrites), and it puts it back at the end, `wsl --shutdown` included. Both of
its platforms build the CPU backend as well as SYCL, and the WSL2 run builds in a tree of its own
(`<checkout>/build-q4-hw-wsl`) when the Windows run builds too: an MSVC cache and a gcc cache cannot share one
folder. Rows c and d compare a GPU's tokens with the CPU engine's, so a run without the CPU build cannot pass them.

## collect.py

A folder of runs on its own (the Windows one is the case it exists for):

    tools/qwen4/hw/collect.py <run folder>
    tools/qwen4/hw/collect.py <run folder> --title "hardware validation"

It reads every `report.json` below the folder (not the folder's own), tags each item with the run it came from,
and writes `report.md` and `report.json` at the top. Standard library only.

## Before a run

- Free the machine as the owner directs; the scripts stop at the first rule they can check, before a build.
- The free-space figure is the one at `--out`/`-Out`: keep `--build-root`/`-BuildRoot` on the same filesystem, or the
  build's own disk use is not the figure that was checked.
- The first start after a SYCL build compiles kernels for about ten minutes: that is the long build row.
- On Windows, start the shell from the oneAPI environment (`setvars.bat` or its PowerShell script) so icx is on
  PATH; in WSL2 icpx must be on PATH too (`oneapi-vars.sh`).
- On WSL2 the GPU is behind /dev/dxg and not in sysfs: give `-Gpus` by hand, and with `-MaxTemp` a `-TempCmd`.
- A speed number from WSL2 is only worth one when the checkout and the model sit on WSL's own ext4 disk, not under
  /mnt/c: `-WslRepo /path/in/wsl` names such a checkout.
- The AMD script adds ROCm's CMake package (`-DCMAKE_PREFIX_PATH`) when `hip-config.cmake` sits where CMake does not
  look, as a versioned `core-N.N` ROCm install does; an explicit `--cmake-arg` wins over it.
- Kill by PID only; these scripts kill nothing but the processes they started, and nothing at all on exit.
