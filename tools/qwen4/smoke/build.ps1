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
# With PowerShell 7.2 or newer it is tools/qwen4/ci/build_backend.ps1 under a fixed recipe: the same steps, the same log
# files and the same summary line as Linux's build.sh, so a release day's build and a CI build cannot disagree. The Visual
# Studio / oneAPI environment, Ninja on PATH and the backend's compiler are build_backend.ps1's business; a missing one
# stops the build with exit 2 and says which.
#
# Windows PowerShell 5.1 cannot run build_backend.ps1 (it needs 7.2; a 7.0 or 7.1 pwsh counts here as 5.1). There the
# cpu backend is built here, in maya.py's own order (compile_engine_qwen4moe_cpu): the Visual Studio environment from
# vswhere and vcvars64.bat, then cmake with MAYA_QWEN4MOE_ONLY=ON, then the engine target. A GPU backend on 5.1 stops
# with exit 2 and says that it needs pwsh 7.2.
#
# Environment: Q4_CI_JOBS (parallel jobs), Q4_CI_TEST=1 (run ctest too: the tiny GGUFs must be in bench\qwen4moe, and
# the CI script - pwsh 7 - builds the test programs).
#
# Exit status: 0 when the build is there, 1 when a step failed, 2 for a usage error or a missing compiler.

param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Backend,
    [Parameter(Position = 1)][string]$BuildDir = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
if ($BuildDir -eq "") { $BuildDir = "build-q4-$Backend" }
if (-not [IO.Path]::IsPathRooted($BuildDir)) { $BuildDir = Join-Path $Root $BuildDir }   # (this checkout, not the cwd)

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

# ------------------------------------------------------------------------------------------------- 5.1: the cpu build
# (both helpers are build_backend.ps1's, kept small here: this script must parse and run in Windows PowerShell 5.1)

function Import-BatchEnvironment([string]$Batch, [string]$BatchArgs) {
    # vcvars64.bat runs in cmd.exe, and its variables are copied into this process
    $Batch = [IO.Path]::GetFullPath($Batch)    # backslashes only: cmd.exe and the batch file's %~dp0
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('q4ci-env-{0}.cmd' -f [Guid]::NewGuid().ToString('N'))
    $log = "$tmp.log"
    [IO.File]::WriteAllLines($tmp, [string[]]@('@echo off', ('call "{0}" {1} > "{2}" 2>&1' -f $Batch, $BatchArgs, $log), 'set'))
    try {
        $lines = & $env:ComSpec /d /c $tmp
    } finally {
        Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
    }
    foreach ($l in @($lines)) {
        $i = "$l".IndexOf('=')
        if ($i -gt 0) { [Environment]::SetEnvironmentVariable("$l".Substring(0, $i), "$l".Substring($i + 1)) }
    }
    return $log
}

function Find-VcVars {
    # Visual Studio's own locator (installed with every Visual Studio since 2017), VS 2022 first as maya.py looks for it
    $pf86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    if (-not $pf86) { return $null }
    $vswhere = Join-Path $pf86 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { return $null }
    foreach ($range in @('[17.0,18.0)', '[15.0,18.0)')) {
        $dir = & $vswhere -latest -products '*' -version $range -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -property installationPath 2>$null | Select-Object -First 1
        if (-not $dir) { continue }
        $bat = Join-Path "$dir".Trim() 'VC\Auxiliary\Build\vcvars64.bat'
        if (Test-Path -LiteralPath $bat) { return [pscustomobject]@{ Path = $bat; Args = "" } }
        $bat = Join-Path "$dir".Trim() 'VC\Auxiliary\Build\vcvarsall.bat'
        if (Test-Path -LiteralPath $bat) { return [pscustomobject]@{ Path = $bat; Args = "x64" } }
    }
    return $null
}

# a process of its own: build_backend.ps1 ends with an exit code of its own, and that must not end this script first.
# It needs 7.2 (#Requires), so the host it would run on is asked for its version first: a 7.0 or 7.1 pwsh - this one or
# the one on PATH - aborts on that line, and the cpu build below would never be taken
$minPS = [version]'7.2.0'
$hostPS = [version]($PSVersionTable.PSVersion.ToString())   # (7.x reports a semver: compare as System.Version)
$seven = $null
if ($hostPS -ge $minPS) {
    $seven = (Get-Process -Id $PID).Path
} else {
    $found = Get-Command pwsh -ErrorAction SilentlyContinue
    if ($found) {
        $pv = $null
        try {
            $out = & $found.Source -NoProfile -Command '$PSVersionTable.PSVersion.ToString()'
            if ($out) { $pv = [version](@($out)[0]) }
        } catch { $pv = $null }
        if ($pv -and $pv -ge $minPS) { $seven = $found.Source }
        else { Write-Host "[smoke] $($found.Source) is not PowerShell 7.2 ($pv): $Backend is built here instead" }
    }
}

if ($seven) {
    & $seven -NoProfile -File $inner $Backend $Targets $BuildDir
    $rc = $LASTEXITCODE
    if ($null -eq $rc) { $rc = 0 }
} else {
    if ($Backend -ne "cpu") {
        Write-Error ("build.ps1: the $Backend backend needs PowerShell 7.2 for tools/qwen4/ci/build_backend.ps1, and no " +
            "7.2 is here (this host is $($PSVersionTable.PSVersion); winget install Microsoft.PowerShell); build.ps1 cpu " +
            "builds the cpu engine here instead") -ErrorAction Continue
        exit 2
    }
    $cmakeExe = $null
    $found = Get-Command cmake -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { $cmakeExe = $found.Source }
    if (-not $cmakeExe) {
        $venvCmake = Join-Path $Root ".venv\Scripts\cmake.exe"      # (maya.py --setup puts one there)
        if (Test-Path -LiteralPath $venvCmake) { $cmakeExe = $venvCmake }
    }
    if (-not $cmakeExe) {
        Write-Error "build.ps1: no cmake (Maya's .venv has one: .venv\Scripts\cmake.exe - run python maya.py --setup)" -ErrorAction Continue
        exit 2
    }
    $gen = @("-G", "Ninja")
    $found = Get-Command ninja -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $found) {
        $venvNinja = Join-Path $Root ".venv\Scripts\ninja.exe"      # (CMake is told where it is: it is not on PATH)
        if (Test-Path -LiteralPath $venvNinja) {
            $gen += "-DCMAKE_MAKE_PROGRAM=$venvNinja"
        } else {
            Write-Error "build.ps1: no Ninja (Maya's .venv has one: .venv\Scripts\ninja.exe - run python maya.py --setup)" -ErrorAction Continue
            exit 2
        }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vc = Find-VcVars
        if (-not $vc) {
            Write-Error ("build.ps1: no Visual Studio with the C++ tools (vswhere found none): install the Build Tools, " +
                "or PowerShell 7 for the CI script") -ErrorAction Continue
            exit 2
        }
        Write-Host "[smoke] Visual Studio environment: $($vc.Path) $($vc.Args)"
        $vcLog = Import-BatchEnvironment $vc.Path $vc.Args
        if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
            if (Test-Path -LiteralPath $vcLog) { Get-Content -LiteralPath $vcLog -Tail 20 | ForEach-Object { Write-Host "    $_" } }
            Write-Error "build.ps1: no cl.exe after $($vc.Path) $($vc.Args)" -ErrorAction Continue
            exit 2
        }
        Remove-Item -LiteralPath $vcLog -Force -ErrorAction SilentlyContinue
    }
    Write-Host ("[smoke] cmake -S $Root -B $BuildDir " + ($gen -join " ") + " -DCMAKE_BUILD_TYPE=Release -DMAYA_QWEN4MOE_ONLY=ON")
    & $cmakeExe -S $Root -B $BuildDir @gen -DCMAKE_BUILD_TYPE=Release -DMAYA_QWEN4MOE_ONLY=ON
    $rc = 0
    if ($LASTEXITCODE -ne 0) { $rc = 1 }
    if ($rc -eq 0) {
        $jobs = $env:Q4_CI_JOBS
        if (-not $jobs) { $jobs = "$env:NUMBER_OF_PROCESSORS" }
        if (-not $jobs) { $jobs = "8" }
        & $cmakeExe --build $BuildDir --target maya-qwen4moe -j $jobs
        if ($LASTEXITCODE -ne 0) { $rc = 1 }
    }
    if ($env:Q4_CI_TEST -and $rc -eq 0) {
        Write-Host ("[smoke] Q4_CI_TEST is set: ctest needs the test programs, which only " +
            "tools/qwen4/ci/build_backend.ps1 builds (pwsh 7); this build made the engine alone")
    }
}

if ($rc -eq 0) {
    $exe = Join-Path $BuildDir "maya-qwen4moe.exe"
    if (Test-Path $exe) {
        Write-Host "[smoke] engine: $((Resolve-Path $exe).Path)"
    } else {
        Write-Error "[smoke] the build passed but maya-qwen4moe.exe is not in ${BuildDir}: say so in the release note" -ErrorAction Continue
        exit 1
    }
}
exit $rc
