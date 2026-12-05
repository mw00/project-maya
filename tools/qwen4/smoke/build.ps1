# Project Maya - qwen4moe
#
# The release check's build on Windows: maya-qwen4moe.exe for one backend, into one folder. run.ps1 is the check.
#
#   pwsh tools/qwen4/smoke/build.ps1 BACKEND [BUILD_DIR]
#
#   BACKEND    cpu | cuda | hip | sycl - the one the check runs on, with the release's own targets:
#                cpu   no target (the engine and its test programs)
#                cuda  sm_70 (V100 / Turing: the reference card of the release check)
#                hip   gfx1151 (Strix Halo)
#                sycl  spir64 (the compile gate; the SYCL backend is not in the engine yet)
#   BUILD_DIR  where the build goes (default: build-q4-<BACKEND> in this checkout)
#
# It is tools/qwen4/ci/build_backend.ps1 under a fixed recipe: the same steps, the same log files and the same summary
# line as Linux's build.sh, so a release day's build and a CI build cannot disagree. The Visual Studio / oneAPI
# environment, Ninja on PATH and the backend's compiler are build_backend.ps1's business; a missing one stops the build
# with exit 2 and says which.
#
# Environment: Q4_CI_JOBS (parallel jobs), Q4_CI_TEST=1 (run ctest too: the tiny GGUFs must be in bench\qwen4moe).
#
# Exit status: 0 when the build is there, 1 when a step failed, 2 for a usage error or a missing compiler.

param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Backend,
    [Parameter(Position = 1)][string]$BuildDir = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
if ($BuildDir -eq "") { $BuildDir = "build-q4-$Backend" }

switch ($Backend) {
    "cpu"  { $Targets = "-" }
    "cuda" { $Targets = "70" }
    "hip"  { $Targets = "gfx1151" }
    "sycl" { $Targets = "spir64" }
    default {
        Write-Error "build.ps1: unknown backend '$Backend' (cpu, cuda, hip or sycl)" -ErrorAction Continue
        exit 2
    }
}

$inner = Join-Path $Root "tools\qwen4\ci\build_backend.ps1"
if (-not (Test-Path $inner)) {
    Write-Error "build.ps1: $inner is missing" -ErrorAction Continue
    exit 2
}
# a process of its own: build_backend.ps1 ends with an exit code of its own, and that must not end this script first
$hostExe = (Get-Process -Id $PID).Path
& $hostExe -NoProfile -File $inner $Backend $Targets $BuildDir
$rc = $LASTEXITCODE
if ($null -eq $rc) { $rc = 0 }
if ($rc -eq 0) {
    $exe = Join-Path $BuildDir "maya-qwen4moe.exe"
    if (Test-Path $exe) {
        Write-Host "[smoke] engine: $((Resolve-Path $exe).Path)"
    } else {
        Write-Error "[smoke] the build passed but maya-qwen4moe.exe is not in $BuildDir: say so in the release note" -ErrorAction Continue
        exit 1
    }
}
exit $rc
