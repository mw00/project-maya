# Project Maya - qwen4moe
#
# The morning release check of maya-qwen4moe on Windows - the twin of run.sh, the same checks in the same order: the
# engine on a quant in MODEL_DIR, the three answers every release gives (chat, code, a tool call) through the server's
# OpenAI API, and the speed standard of maya.py --bench. The checks themselves live in smoke.py (one file for both
# platforms); this script finds Python and hands the arguments over unchanged.
#
#   pwsh tools/qwen4/smoke/run.ps1 MODEL_DIR BACKEND [options] [-- more engine arguments]
#
#   MODEL_DIR  the model folder (the quant's parts, engram\ for the n-gram table, MTP\ for the drafter,
#              mmproj-*.gguf for the vision projector) or one of its GGUFs
#   BACKEND    cpu | cuda | hip | sycl - the backend the engine was built for (build.ps1)
#
#   --build DIR          the build folder (default: build-q4-<BACKEND>, then build-q4)
#   --engine FILE        the engine binary (default: maya-qwen4moe.exe in the build folder)
#   --mmproj FILE        the vision projector (default: beside the model, mmproj-*.gguf)
#   --ple FILE           the n-gram table (default: engram\*.gguf_file in the model folder)
#   --mtp FILE           the drafter (default: MTP\*.gguf in the model folder); passed only when the engine's --help
#                        lists --mtp - this engine drafts from the MTP block inside the model file, so today it is not
#   --vram-cap MIB       MAYA_Q4_GPU_VRAM_MIB: the device memory the engine may take
#   --drive [PCT]        MAYA_Q4_GPU_EXPERTS_RAM=PCT: at most PCT percent of the experts in RAM, the rest on the drive
#   --devices 0,1        CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES: the GPUs the engine uses
#   --port N             the server's port (default 18096)
#   --ctx N              --max-context (default 16384: the bench's 2K and 8K prompts both fit)
#   --kv f16|q8          the KV cache's format (default f16)
#   --drafting X         --drafting (default auto)
#   --bench-wait MIN     minutes to wait for a quiet machine (default 10)
#   --no-bench           the answers only
#   --work DIR           the run folder (default: a new one under %TEMP%)
#   --keep               keep the run folder
#   --verbose            the whole log on the terminal too
#
# ONE line goes to stdout; the logs stay in the run folder. Exit status: 0 PASS, 1 FAIL, 2 a usage error.
#
# Python: $env:Q4_PYTHON, else the checkout's .venv, else "py -3", else python on PATH (3.10 or newer).

param(
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Pass = @()
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$Smoke = Join-Path $Root "tools\qwen4\smoke\smoke.py"

function Test-Py([string]$exe, [string[]]$pre) {
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { return $null }
    & $exe @pre -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) { return ,(@($exe) + $pre) }   # (the comma: one element stays an array, not a string)
    return $null
}

$py = $null
if ($env:Q4_PYTHON) { $py = Test-Py $env:Q4_PYTHON @() }
if (-not $py) { $venv = Join-Path $Root ".venv\Scripts\python.exe"; if (Test-Path $venv) { $py = Test-Py $venv @() } }
if (-not $py) { $py = Test-Py "py" @("-3") }
if (-not $py) { $py = Test-Py "python" @() }
if (-not $py) {
    Write-Error "run.ps1: no Python 3.10 or newer found (set `$env:Q4_PYTHON)" -ErrorAction Continue
    exit 2
}

$exe = $py[0]
$pre = @()
if ($py.Count -gt 1) { $pre = $py[1..($py.Count - 1)] }
& $exe @pre $Smoke @Pass
exit $LASTEXITCODE
