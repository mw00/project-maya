# Project Maya - qwen4moe
#
# The Windows twin of tools/qwen4/ci/build_backend.sh: the CI build of the qwen4moe engine (src/qwen4moe) for one
# backend. It configures and builds maya-qwen4moe.exe and its test programs with the backend switched on, then compiles
# every GPU kernel for the backend's targets. Used by .github/workflows/qwen4moe-windows-build.yml (windows-2022: the
# CPU build with the unit tests, and compile-only builds for CUDA, HIP and SYCL). The arguments, the steps, the summary
# line and the exit status are those of build_backend.sh; what differs on Windows is said below.
#
#   pwsh tools/qwen4/ci/build_backend.ps1 BACKEND TARGETS BUILD_DIR
#
#   BACKEND    cpu, cuda, hip or sycl
#   TARGETS    the backend's GPU targets, separated by ';' or ',' ('-' or '' for cpu):
#                cuda  CUDA architectures: "70;75;80;86;89;90;100;120" (CUDA 12.9),
#                      "75;80;86;89;90;100;120" (CUDA 13.x, which dropped 70)
#                hip   AMD targets: "gfx1151;gfx1100;gfx1201" (the HIP SDK for Windows has no gfx9 runtime)
#                sycl  SYCL targets: "spir64" (intel_gpu_* targets need ocloc)
#   BUILD_DIR  the CMake build directory, created when missing (relative to the current directory)
#
# The steps, in order. A failing step does not stop the ones that do not need it, so one failure hides no other:
#   toolchain  the compilers' environment first, as llama.cpp's Windows builds: for cpu and cuda Visual Studio's
#              vcvarsall.bat x64 (found with vswhere, VS 2022 first) when cl.exe is not on PATH; for sycl oneAPI's
#              setvars.bat intel64 when icx is not (it runs vcvarsall.bat too); none for hip (ROCm's clang finds Visual
#              Studio itself). Then the backend's compiler, which must know every target (exit 2 when not). Ninja must
#              be on PATH.
#   configure  cmake -G Ninja -DCMAKE_BUILD_TYPE=Release with MAYA_ENABLE_CUDA / _HIP / _SYCL=ON and the targets
#              (CMAKE_CUDA_ARCHITECTURES, CMAKE_HIP_ARCHITECTURES, Q4_SYCL_TARGETS). The source is the top-level
#              CMakeLists.txt with MAYA_QWEN4MOE_ONLY=ON and MAYA_BUILD_TESTS=ON once it defines that option, else
#              tests/qwen4moe (the standalone build). The C++ compiler is cl (cpu, cuda), ROCm's clang++ (hip, with
#              clang.exe as the C and HIP compiler) or icx (sycl, with cl for C). cmake/qwen4moe.cmake builds the GPU
#              library (q4_gpu, q4_sycl) as soon as kernel sources exist, and its configure-time checks run here.
#   build      every target: maya-qwen4moe.exe, the test programs and the GPU library. Nothing is run.
#   runtime    Windows only. hip: once maya-qwen4moe.exe loads amdhip64*.dll (dumpbin /dependents), that DLL,
#              rocm_kpack.dll and amd_comgr*.dll must be beside the exe (plan 4.8: otherwise Windows loads the display
#              driver's amdhip64 from System32 first). cuda and sycl: the toolkit DLLs the exe loads are only listed.
#   tests      only with Q4_CI_TEST=1: ctest, which needs the tiny GGUFs in bench/qwen4moe (tools/qwen4/make_tiny_gguf.py)
#   kernels    cuda, hip, sycl: what tools/qwen4/gpu_compile_check.sh compiles on Linux - every src/qwen4moe/gpu/*.cu
#              and *.h (but q4_gpu_emu.h), and for sycl the gpu headers and src/qwen4moe/sycl/*.cpp and *.h - each file
#              on its own, all targets in one compile, warnings as errors, with the Windows flags of
#              docs/qwen4moe/GPU_DESIGN.md 1.4:
#                cuda  nvcc -std=c++17 -O3 --fmad=false -Werror all-warnings -Xptxas --warning-as-error, and for cl
#                      /W4 /WX /permissive- /utf-8 /Zc:__cplusplus /EHsc, with the toolkit's <headers> external
#                      (/external:anglebrackets /external:W0) and C4505 off (nvcc's own host stub defines unused statics)
#                hip   clang++ -x hip -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror --offload-arch=...
#                sycl  icx -fsycl /std:c++17 /O3 /W4 /WX /EHsc /fp:precise /Qfma- -Wno-overriding-option, at sub-groups
#                      16 and 32
#              plus the engine's Windows defines (_CRT_SECURE_NO_WARNINGS, NOMINMAX, WIN32_LEAN_AND_MEAN). A failing
#              compile is repeated per target, so that the report names the targets that fail. The lint pass of
#              gpu_compile_check.sh reads text only and runs in the Linux jobs.
#
# Compilers, the first one found:
#   cpu   $CXX, else cl
#   cuda  $CUDACXX, $CUDA_PATH\bin\nvcc.exe, nvcc on PATH; host compiler $CUDAHOSTCXX when set, else cl
#   hip   $HIPCXX, $Q4_ROCM_CLANG, $HIP_PATH\lib\llvm\bin\clang++.exe (the ROCm wheels llama.cpp's CI installs),
#         $HIP_PATH\bin\clang++.exe (AMD's HIP SDK installer); ROCm in $HIP_PATH, its device libraries in
#         $Q4_ROCM_DEVICE_LIBS, $HIP_DEVICE_LIB_PATH or under $HIP_PATH
#   sycl  $Q4_SYCL_HOME\bin\icx.exe, icx on PATH, else after $ONEAPI_ROOT\setvars.bat intel64 (default C:\Program Files
#         (x86)\Intel\oneAPI)
#
# Environment: Q4_CI_JOBS (parallel jobs; default the CPU count), Q4_CI_TEST=1 (run the tests),
#   Q4_CI_ENTRY=auto|top|standalone (which CMakeLists.txt; default auto, as above).
#
# Output: the log of each step (also kept in BUILD_DIR\q4-ci-<step>.log), then one summary line, which is written to
# BUILD_DIR\q4-ci-summary.txt as well and, under GitHub Actions, to the step outputs `summary` and `engine` (the path
# of the built maya-qwen4moe.exe, empty when it was not built). The workflow appends the summary line to the job summary.
#
# Needs PowerShell 7.2 or newer (pwsh). It runs on Linux too, with the GNU-style flags of gpu_compile_check.sh and
# without the runtime step, which is how the script itself is checked against tools/qwen4/gpu_toolchains.sh's
# compilers; the Linux CI uses build_backend.sh.
#
# Exit status: 0 when every step passed, 1 when a step failed, 2 for a usage error or a missing compiler or target.

#Requires -Version 7.2

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ProgressPreference = 'SilentlyContinue'

function Show-Usage {
    foreach ($line in (Get-Content -LiteralPath $PSCommandPath | Select-Object -Skip 1)) {
        if (-not $line.StartsWith('#')) {
            break
        }
        Write-Output ($line -replace '^# ?', '')
    }
}

if ($args.Count -ge 1 -and @('-h', '--help', '-help', '-?', '/?') -contains "$($args[0])") {
    Show-Usage
    exit 0
}
if ($args.Count -ne 3) {
    [Console]::Error.WriteLine('usage: tools/qwen4/ci/build_backend.ps1 BACKEND TARGETS BUILD_DIR   (--help for more)')
    exit 2
}

$Backend = "$($args[0])".ToLowerInvariant()
$TargetsArg = "$($args[1])"
$BuildArg = "$($args[2])"
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$Jobs = if ($env:Q4_CI_JOBS) { $env:Q4_CI_JOBS } else { "$([Environment]::ProcessorCount)" }
$RunTests = $env:Q4_CI_TEST -eq '1'
$Entry = if ($env:Q4_CI_ENTRY) { $env:Q4_CI_ENTRY } else { 'auto' }
$OnGha = $env:GITHUB_ACTIONS -eq 'true'
$Clock = [Diagnostics.Stopwatch]::StartNew()
$Exe = if ($IsWindows) { '.exe' } else { '' }

function Say([string] $Message) {
    Write-Host "[build_backend] $Message"
}

function Start-LogGroup([string] $Title) {
    if ($OnGha) { Write-Host "::group::$Title" } else { Say "--- $Title" }
}

function Stop-LogGroup {
    if ($OnGha) { Write-Host '::endgroup::' }
}

function Write-Annotation([string] $Message) {
    if ($OnGha) { Write-Host ('::error title=qwen4moe {0}::{1}' -f $Backend, $Message) }
}

function Format-Duration([int] $Seconds) {
    if ($Seconds -ge 60) { return '{0} min {1} s' -f [int][Math]::Floor($Seconds / 60), ($Seconds % 60) }
    return "$Seconds s"
}

function Get-Seconds([Diagnostics.Stopwatch] $Watch) {
    return [int][Math]::Round($Watch.Elapsed.TotalSeconds)
}

function ConvertTo-CMakePath([string] $Path) {
    return $Path.Replace('\', '/')
}

# ------------------------------------------------------------------------------------------------------------------
# arguments

if (@('cpu', 'cuda', 'hip', 'sycl') -notcontains $Backend) {
    [Console]::Error.WriteLine("build_backend: unknown backend '$Backend' (cpu, cuda, hip or sycl)")
    exit 2
}
if ($Jobs -notmatch '^[0-9]+$' -or [int]$Jobs -lt 1) {
    [Console]::Error.WriteLine("build_backend: Q4_CI_JOBS must be a positive number, not '$Jobs'")
    exit 2
}
if (@('auto', 'top', 'standalone') -notcontains $Entry) {
    [Console]::Error.WriteLine("build_backend: Q4_CI_ENTRY must be auto, top or standalone, not '$Entry'")
    exit 2
}

$Targets = @()
$t = $TargetsArg.Replace(',', ';').Replace(' ', '')
if ($t -eq '-') { $t = '' }
foreach ($p in $t.Split(';')) {
    if ($p) { $Targets += $p }
}
$bad = @()
foreach ($p in $Targets) {
    $ok = switch ($Backend) {
        'cuda' { $p -cmatch '^[0-9]+[af]?$' }
        'hip' { $p -cmatch '^gfx[0-9a-f]+$' }
        'sycl' { $p -cmatch '^[a-z0-9_]+$' }
        default { $false }
    }
    if (-not $ok) { $bad += $p }
}
if ($bad.Count -gt 0) {
    [Console]::Error.WriteLine("build_backend: targets that $Backend does not take: $($bad -join ' ')")
    exit 2
}
if ($Backend -ne 'cpu' -and $Targets.Count -eq 0) {
    [Console]::Error.WriteLine("build_backend: $Backend needs at least one target")
    exit 2
}
$TList = $Targets -join ';'     # "70;60;61", for CMake

try {
    $null = New-Item -ItemType Directory -Force -Path $BuildArg
    $Build = (Resolve-Path -LiteralPath $BuildArg).Path
} catch {
    [Console]::Error.WriteLine("build_backend: cannot create $BuildArg")
    exit 2
}
$SummaryFile = Join-Path $Build 'q4-ci-summary.txt'
Remove-Item -LiteralPath $SummaryFile -Force -ErrorAction SilentlyContinue

$St = [ordered]@{ configure = '-'; build = '-'; runtime = '-'; tests = '-'; kernels = '-' }
$Dt = @{ configure = 0; build = 0; runtime = 0; tests = 0; kernels = 0 }
$Desc = @{ configure = ''; build = ''; runtime = ''; tests = ''; kernels = '' }
$TcDesc = ''
$Engine = ''

function Complete-Run([int] $Code, [string] $Note = '') {
    # the summary line, its copies, and exit
    $result = switch ($Code) { 0 { 'PASS' } 1 { 'FAIL' } default { 'ERROR' } }
    $parts = @()
    foreach ($step in $St.Keys) {
        if ($St[$step] -ne '-') {
            $d = Format-Duration $Dt[$step]
            if ($Desc[$step]) { $d = "${d}: $($Desc[$step])" }
            $parts += "$step $($St[$step]) ($d)"
        }
    }
    if ($Note) { $parts += $Note }
    $tc = if ($TcDesc) { $TcDesc } else { 'no compiler' }
    $tl = if ($TList) { "$TList " } else { '' }
    $line = "**$Backend** $tl(${tc}): $result"
    if ($parts.Count -gt 0) { $line = "$line - $($parts -join ', ')" }
    $line = "$line; $(Format-Duration (Get-Seconds $Clock))"
    Write-Host ''
    Write-Host $line
    Set-Content -LiteralPath $SummaryFile -Value $line
    if ($env:GITHUB_OUTPUT) {
        Add-Content -LiteralPath $env:GITHUB_OUTPUT -Value @("summary=$line", "engine=$Engine")
    }
    exit $Code
}

function Stop-Setup([string] $Message) {
    # a usage or toolchain problem (exit 2)
    [Console]::Error.WriteLine("build_backend: $Message")
    Write-Annotation $Message
    Complete-Run 2 $Message
}

function Invoke-Logged([string] $Log, [string] $Program, [string[]] $Arguments) {
    # runs Program with Arguments, its output to the console and to Log; returns the exit status
    Write-Host ('+ {0} {1}' -f $Program, ($Arguments -join ' '))
    & $Program @Arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log | Out-Host
    return $LASTEXITCODE
}

function Get-FirstLine([string] $Program, [string[]] $Arguments) {
    # the first non-empty line a program prints (stdout and stderr), '' when it does not run
    try {
        $out = & $Program @Arguments 2>&1 | ForEach-Object { "$_" } | Where-Object { $_.Trim() }
        return "$(@($out) | Select-Object -First 1)".Trim()
    } catch {
        return ''
    }
}

function Find-Program([string[]] $Names) {
    foreach ($n in $Names) {
        $c = Get-Command -Name $n -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c) { return $c.Source }
    }
    return ''
}

# ------------------------------------------------------------------------------------------------------------------
# the Windows build environments: vcvarsall.bat and setvars.bat run in cmd.exe, and their variables are copied here

function Import-BatchEnvironment([string] $Batch, [string] $BatchArgs) {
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

function Show-LogTail([string] $Log, [int] $Lines = 25) {
    if (Test-Path -LiteralPath $Log) {
        Get-Content -LiteralPath $Log -Tail $Lines | ForEach-Object { Write-Host "    $_" }
    }
}

function Get-VsWhere {
    # Visual Studio's own locator, installed with every Visual Studio since 2017
    $pf86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    if (-not $pf86) { return '' }
    $vswhere = Join-Path $pf86 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) { return $vswhere }
    return ''
}

function Find-VcVarsAll {
    $vswhere = Get-VsWhere
    if (-not $vswhere) { return '' }
    # VS 2022 first: CUDA 12.x accepts MSVC up to 19.4x only
    foreach ($range in @('[17.0,18.0)', '[17.0,)')) {
        $dir = & $vswhere -latest -products '*' -version $range -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -property installationPath 2>$null | Select-Object -First 1
        if ($dir) {
            $bat = Join-Path "$dir".Trim() 'VC\Auxiliary\Build\vcvarsall.bat'
            if (Test-Path -LiteralPath $bat) { return $bat }
        }
    }
    return ''
}

function Initialize-MsvcEnvironment {
    # cl.exe, link.exe, rc.exe and dumpbin.exe on PATH, and INCLUDE / LIB for the compilers
    if (Find-Program @('cl.exe')) { return }
    $bat = Find-VcVarsAll
    if (-not $bat) { Stop-Setup 'no Visual Studio with the C++ tools (vswhere found none)' }
    Say "Visual Studio environment: $bat x64"
    $log = Import-BatchEnvironment $bat 'x64'
    if (-not (Find-Program @('cl.exe'))) {
        Show-LogTail $log
        Stop-Setup "no cl.exe after $bat x64"
    }
    Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
}

function Find-Dumpbin {
    # dumpbin.exe: on PATH after vcvarsall.bat, else in the newest Visual Studio's MSVC tools
    $d = Find-Program @('dumpbin.exe')
    if ($d) { return $d }
    $vswhere = Get-VsWhere
    if (-not $vswhere) { return '' }
    $d = & $vswhere -latest -products '*' -find 'VC\Tools\MSVC\**\bin\Hostx64\x64\dumpbin.exe' 2>$null | Select-Object -First 1
    if ($d) { return "$d".Trim() }
    return ''
}

# ------------------------------------------------------------------------------------------------------------------
# toolchain

function Test-AmdTarget([string] $Clang, [string] $Gfx, [string] $Scratch) {
    # the compiler can target this AMD GPU
    $null = New-Item -ItemType Directory -Force -Path $Scratch
    $src = Join-Path $Scratch 'empty.c'
    if (-not (Test-Path -LiteralPath $src)) { Set-Content -LiteralPath $src -Value '' }
    & $Clang --target=amdgcn-amd-amdhsa "-mcpu=$Gfx" -nogpulib -x c -c $src -o (Join-Path $Scratch "probe-$Gfx.o") *> $null
    return $LASTEXITCODE -eq 0
}

$Nvcc = ''
$HipClang = ''
$HipC = ''
$Rocm = ''
$RocmDeviceLibs = ''
$Icx = ''
$CxxUsed = ''
$Scratch = Join-Path $Build 'q4-ci-scratch'    # the target probes of hip

Start-LogGroup "toolchain ($Backend$(if ($TList) { " $TList" }))"
switch ($Backend) {
    'cpu' {
        if ($env:CXX) {
            $CxxUsed = $env:CXX
        } elseif ($IsWindows) {
            Initialize-MsvcEnvironment
            $CxxUsed = 'cl'
        } else {
            $CxxUsed = Find-Program @('c++', 'g++', 'clang++')
            if (-not $CxxUsed) { Stop-Setup 'no C++ compiler (set CXX)' }
        }
        $TcDesc = Split-Path -Leaf $CxxUsed     # CMake's name for it after the configure
    }
    'cuda' {
        $Nvcc = "$env:CUDACXX"
        if (-not $Nvcc -and $env:CUDA_PATH -and (Test-Path -LiteralPath (Join-Path $env:CUDA_PATH "bin/nvcc$Exe"))) {
            $Nvcc = [IO.Path]::GetFullPath((Join-Path $env:CUDA_PATH "bin/nvcc$Exe"))
        }
        if (-not $Nvcc) { $Nvcc = Find-Program @("nvcc$Exe") }
        if (-not $Nvcc -and -not $IsWindows -and (Test-Path -LiteralPath '/usr/local/cuda/bin/nvcc')) {
            $Nvcc = '/usr/local/cuda/bin/nvcc'
        }
        if (-not $Nvcc -or -not (Test-Path -LiteralPath $Nvcc)) {
            Stop-Setup 'no nvcc (set CUDACXX or CUDA_PATH, or put nvcc on PATH)'
        }
        if ($IsWindows -and -not $env:CUDAHOSTCXX) { Initialize-MsvcEnvironment }
        $v = & $Nvcc --version 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match 'release' } | Select-Object -First 1
        $rel = if ("$v" -match 'release [0-9.]+, V([0-9.]+)') { $Matches[1] } else { '?' }
        $TcDesc = "nvcc $rel"
        $known = ' ' + ((& $Nvcc --list-gpu-code 2>$null | ForEach-Object { "$_".Trim() }) -join ' ') + ' '
        $missing = @($Targets | Where-Object { -not $known.Contains(" sm_$_ ") } | ForEach-Object { "sm_$_" })
        if ($missing.Count -gt 0) { Stop-Setup "$TcDesc ($Nvcc) cannot compile for $($missing -join ' ')" }
    }
    'hip' {
        if ($IsWindows) {
            $Rocm = "$env:HIP_PATH".TrimEnd('\', '/')
        } else {
            $Rocm = if ($env:ROCM_PATH) { $env:ROCM_PATH } elseif ($env:Q4_ROCM_HOME) { $env:Q4_ROCM_HOME } else { '/opt/rocm' }
        }
        $cands = @("$env:HIPCXX", "$env:Q4_ROCM_CLANG")
        if ($Rocm) {
            foreach ($sub in @('lib/llvm/bin', 'bin', 'llvm/bin')) { $cands += Join-Path $Rocm "$sub/clang++$Exe" }
        }
        foreach ($c in $cands) {
            if ($c -and (Test-Path -LiteralPath $c)) { $HipClang = $c; break }
        }
        if (-not $HipClang) {
            Stop-Setup "no HIP compiler (set HIPCXX, or HIP_PATH to the ROCm root$(if (-not $IsWindows) { '; ROCM_PATH on Linux' }))"
        }
        if ($IsWindows) {
            # as llama.cpp's Windows HIP builds: no vcvarsall.bat (ROCm's clang finds Visual Studio itself), and
            # clang.exe beside clang++.exe for C and as CMake's HIP compiler
            $HipC = Join-Path (Split-Path -Parent $HipClang) "clang$Exe"
            if (-not (Test-Path -LiteralPath $HipC)) { $HipC = $HipClang }
        }
        foreach ($d in @("$env:Q4_ROCM_DEVICE_LIBS", "$env:HIP_DEVICE_LIB_PATH")) {
            if ($d -and (Test-Path -LiteralPath $d)) { $RocmDeviceLibs = $d; break }
        }
        if (-not $RocmDeviceLibs -and $Rocm) {
            foreach ($d in @((Join-Path $Rocm 'lib/llvm/amdgcn/bitcode'), (Join-Path $Rocm 'amdgcn/bitcode'))) {
                if (Test-Path -LiteralPath $d) { $RocmDeviceLibs = $d; break }
            }
        }
        $ver = ''
        if ((Get-FirstLine $HipClang @('--version')) -match 'clang version ([0-9.]+)') { $ver = $Matches[1] }
        $rver = ''
        if ($Rocm -and (Test-Path -LiteralPath (Join-Path $Rocm '.info/version'))) {
            $rver = "$(Get-Content -LiteralPath (Join-Path $Rocm '.info/version') -TotalCount 1)".Trim()
        }
        $TcDesc = "$(if ($rver) { "ROCm $rver, " })clang $(if ($ver) { $ver } else { '?' })"
        $missing = @($Targets | Where-Object { -not (Test-AmdTarget $HipClang $_ $Scratch) })
        if ($missing.Count -gt 0) { Stop-Setup "$TcDesc ($HipClang) does not know $($missing -join ' ')" }
    }
    'sycl' {
        $name = if ($IsWindows) { 'icx.exe' } else { 'icpx' }
        if ($env:Q4_SYCL_HOME -and (Test-Path -LiteralPath (Join-Path $env:Q4_SYCL_HOME "bin/$name"))) {
            $Icx = Join-Path $env:Q4_SYCL_HOME "bin/$name"
        } else {
            $Icx = Find-Program @($name)
        }
        if (-not $Icx -and $IsWindows) {
            $oneapi = $env:ONEAPI_ROOT
            if (-not $oneapi) { $oneapi = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Intel\oneAPI' }
            $setvars = Join-Path $oneapi 'setvars.bat'
            if (Test-Path -LiteralPath $setvars) {
                Say "oneAPI environment: $setvars intel64 --force"
                $log = Import-BatchEnvironment $setvars 'intel64 --force'
                $Icx = Find-Program @($name)
                if (-not $Icx) { Show-LogTail $log }
                Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
            }
        }
        if (-not $Icx) {
            Stop-Setup "no $name (oneAPI DPC++/C++; set Q4_SYCL_HOME or ONEAPI_ROOT, or put it on PATH)"
        }
        if ($IsWindows) { Initialize-MsvcEnvironment }
        $ver = ''
        if ((Get-FirstLine $Icx @('--version')) -match 'Compiler ([0-9.]+)') { $ver = $Matches[1] }
        $TcDesc = "$($name -replace '\.exe$', '') $(if ($ver) { $ver } else { '?' })"
        foreach ($a in $Targets) {
            if ($a -eq 'spir64' -or $a -eq 'spir64_x86_64') { continue }
            if ($a -like 'intel_gpu_*') {
                if (-not $env:Q4_OCLOC -and -not (Find-Program @("ocloc$Exe"))) {
                    Stop-Setup "$a needs ocloc (Intel's offline GPU compiler), which this machine lacks"
                }
                continue
            }
            Stop-Setup "${TcDesc}: unknown SYCL target $a (spir64, spir64_x86_64 or intel_gpu_*)"
        }
    }
}
$cmakeVer = ''
if ((Get-FirstLine 'cmake' @('--version')) -match '^cmake version (.+)$') { $cmakeVer = $Matches[1] }
if (-not $cmakeVer) { Stop-Setup 'no cmake' }
$Gen = @()
if (-not (Test-Path -LiteralPath (Join-Path $Build 'CMakeCache.txt'))) {
    if (Find-Program @("ninja$Exe")) {
        $Gen = @('-G', 'Ninja')
    } elseif ($IsWindows) {
        Stop-Setup 'no ninja on PATH (choco install ninja)'
    }
}
$compilerPath = @($Nvcc, $HipClang, $Icx, $CxxUsed) | Where-Object { $_ } | Select-Object -First 1
Say "root      $Root"
Say "compiler  $TcDesc ($compilerPath)"
Say "cmake     $cmakeVer$(if ($Gen.Count) { ", $($Gen[1])" })"
Say "build     $Build, -j$Jobs"
Stop-LogGroup

# ------------------------------------------------------------------------------------------------------------------
# configure

if ($Entry -eq 'auto') {
    $Entry = 'standalone'
    $top = Join-Path $Root 'CMakeLists.txt'
    if ((Test-Path -LiteralPath $top) -and
        (Select-String -LiteralPath $top -Pattern '^\s*(option|set)\s*\(\s*MAYA_QWEN4MOE_ONLY(\s|\))' -Quiet)) {
        $Entry = 'top'
    }
}
if ($Entry -eq 'top') {
    $srcDir = $Root
    $srcDesc = 'CMakeLists.txt, MAYA_QWEN4MOE_ONLY=ON'
    $entryArgs = @('-DMAYA_QWEN4MOE_ONLY=ON', '-DMAYA_BUILD_TESTS=ON')
} else {
    $srcDir = Join-Path $Root 'tests/qwen4moe'
    $srcDesc = 'tests/qwen4moe'
    $entryArgs = @()
}
$cfg = @('-S', $srcDir, '-B', $Build) + $Gen + @('-DCMAKE_BUILD_TYPE=Release') + $entryArgs
switch ($Backend) {
    'cpu' {
        if ($IsWindows -and -not $env:CXX) { $cfg += @('-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl') }
    }
    'cuda' {
        $cfg += @('-DMAYA_ENABLE_CUDA=ON', "-DCMAKE_CUDA_COMPILER=$(ConvertTo-CMakePath $Nvcc)", "-DCMAKE_CUDA_ARCHITECTURES=$TList")
        if ([int]$Jobs -ge 2 -and -not $env:Q4_CUDA_NVCC_THREADS) {
            $cfg += '-DQ4_CUDA_NVCC_THREADS=1'
        }
        if ($env:CUDAHOSTCXX) {
            $cfg += "-DCMAKE_CUDA_HOST_COMPILER=$(ConvertTo-CMakePath $env:CUDAHOSTCXX)"
        } elseif ($IsWindows) {
            $cfg += @('-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl')
        }
    }
    'hip' {
        # on Windows as llama.cpp's HIP builds: clang.exe as the HIP and C compiler, clang++.exe for C++, and HIP_PATH
        $hipCompiler = if ($IsWindows) { $HipC } else { $HipClang }
        $cfg += @('-DMAYA_ENABLE_HIP=ON', "-DCMAKE_HIP_COMPILER=$(ConvertTo-CMakePath $hipCompiler)", "-DCMAKE_HIP_ARCHITECTURES=$TList",
            "-DCMAKE_PREFIX_PATH=$(ConvertTo-CMakePath $Rocm)")
        if ($IsWindows) {
            $cfg += @("-DCMAKE_C_COMPILER=$(ConvertTo-CMakePath $HipC)", "-DCMAKE_CXX_COMPILER=$(ConvertTo-CMakePath $HipClang)",
                "-DHIP_PATH=$(ConvertTo-CMakePath $Rocm)")
        }
    }
    'sycl' {
        $cfg += @('-DMAYA_ENABLE_SYCL=ON', "-DCMAKE_CXX_COMPILER=$(ConvertTo-CMakePath $Icx)", "-DQ4_SYCL_TARGETS=$TList")
        if ($IsWindows) { $cfg += '-DCMAKE_C_COMPILER=cl' }
    }
}

Start-LogGroup "configure ($srcDesc)"
$w = [Diagnostics.Stopwatch]::StartNew()
$cfgLog = Join-Path $Build 'q4-ci-configure.log'
$rc = Invoke-Logged $cfgLog 'cmake' $cfg
$Dt.configure = Get-Seconds $w
Stop-LogGroup
# the C++ compiler as CMake names it ("MSVC 19.44.35222.0", "Clang 22.0.0", "GNU 13.3.0"), for the summary
$cxxId = Select-String -LiteralPath $cfgLog -Pattern '^-- The CXX compiler identification is (.+)$' -ErrorAction SilentlyContinue |
    Select-Object -First 1
if ($cxxId) {
    $id = $cxxId.Matches[0].Groups[1].Value.Trim()
    switch ($Backend) {
        'cpu' { $TcDesc = $id }
        { $_ -eq 'cuda' -or $_ -eq 'hip' } { $TcDesc = "$TcDesc, C++ $id" }
    }
}
if ($rc -eq 0) {
    $St.configure = 'ok'
} else {
    $St.configure = 'FAILED'
    Write-Annotation "configure failed (cmake exit $rc); see the configure step of the log"
}

# ------------------------------------------------------------------------------------------------------------------
# build

function Find-BuildFile([string] $Filter) {
    return @(Get-ChildItem -LiteralPath $Build -Recurse -File -Filter $Filter -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -notmatch '[\\/]CMakeFiles[\\/]' })
}

if ($St.configure -eq 'ok') {
    Start-LogGroup 'build'
    $w = [Diagnostics.Stopwatch]::StartNew()
    $rc = Invoke-Logged (Join-Path $Build 'q4-ci-build.log') 'cmake' @('--build', $Build, '--parallel', $Jobs)
    $Dt.build = Get-Seconds $w
    Stop-LogGroup
    if ($rc -eq 0) {
        $St.build = 'ok'
    } else {
        $St.build = 'FAILED'
        Write-Annotation "build failed (exit $rc)"
    }

    $found = Find-BuildFile "maya-qwen4moe$Exe" | Select-Object -First 1
    if ($found) { $Engine = $found.FullName }
    if ($IsWindows) {
        $progs = Find-BuildFile 'q4_*.exe'
        $libs = @(Find-BuildFile 'q4_*.lib' | ForEach-Object { $_.BaseName } | Where-Object { $_ -in @('q4_gpu', 'q4_sycl') })
    } else {
        $progs = @(Find-BuildFile 'q4_*' |
                Where-Object { $_.Extension -eq '' -and ($_.UnixFileMode -band [IO.UnixFileMode]::UserExecute) })
        $libs = @(Find-BuildFile 'libq4_*' | ForEach-Object { $_.Name -replace '^lib(q4_[a-z]*)\..*$', '$1' } |
                Where-Object { $_ -in @('q4_gpu', 'q4_sycl') })
    }
    $libs = @($libs | Sort-Object -Unique)
    $Desc.build = "$(if ($Engine) { 'maya-qwen4moe, ' })$($progs.Count) test programs"
    if ($Backend -ne 'cpu') {
        $kdir = if ($Backend -eq 'sycl') { 'sycl' } else { 'gpu' }
        $kext = if ($Backend -eq 'sycl') { '*.cpp' } else { '*.cu' }
        $kpat = "src/qwen4moe/$kdir/$kext"
        $ksrc = @(Get-ChildItem -LiteralPath (Join-Path $Root "src/qwen4moe/$kdir") -Filter $kext -File -ErrorAction SilentlyContinue)
        if ($libs.Count -gt 0) {
            $Desc.build = "$($Desc.build), GPU library $($libs -join ' ')"
        } elseif ($ksrc.Count -gt 0) {
            $Desc.build = "$($Desc.build), no GPU library although $kpat exist"
            if ($OnGha) { Write-Host "::warning title=qwen4moe ${Backend}::kernel sources exist but CMake built no GPU library" }
        } else {
            $Desc.build = "$($Desc.build), no GPU library yet (no $kpat)"
        }
    }
    if ($St.build -eq 'ok' -and -not $Engine) {
        $St.build = 'FAILED'
        Write-Annotation 'the build passed but made no maya-qwen4moe.exe'
    }
} else {
    $St.build = 'skipped'
}

# ------------------------------------------------------------------------------------------------------------------
# runtime: the toolkit DLLs maya-qwen4moe.exe loads (Windows)

function Get-ImportedDlls([string] $File) {
    # the DLLs a program imports (dumpbin /dependents; delay-loaded ones included), $null when dumpbin fails
    $dumpbin = Find-Dumpbin
    if (-not $dumpbin) { return $null }
    $out = & $dumpbin /nologo /dependents $File 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { return $null }
    return @($out | Where-Object { $_ -match '^\s+(\S+\.dll)\s*$' } | ForEach-Object { $_.Trim() })
}

if ($IsWindows -and $Backend -ne 'cpu' -and $Engine) {
    Start-LogGroup 'runtime (the toolkit DLLs maya-qwen4moe.exe loads)'
    $w = [Diagnostics.Stopwatch]::StartNew()
    $dirs = @()
    switch ($Backend) {
        'cuda' { $tk = Split-Path -Parent (Split-Path -Parent $Nvcc); $dirs = @((Join-Path $tk 'bin'), (Join-Path $tk 'bin\x64')) }
        'hip' {
            $dirs = @(Join-Path $Rocm 'bin')
            # the ROCm wheels keep the runtime in their own bin directory, which the workflow puts on PATH
            foreach ($p in "$env:PATH".Split([IO.Path]::PathSeparator)) {
                if (-not $p -or -not (Test-Path -LiteralPath $p)) { continue }
                if (Get-ChildItem -LiteralPath $p -Filter 'amdhip64*.dll' -File -ErrorAction SilentlyContinue) { $dirs += $p }
            }
        }
        'sycl' {
            $dirs = @(Split-Path -Parent $Icx)
            if ($env:CMPLR_ROOT) { $dirs += Join-Path $env:CMPLR_ROOT 'bin' }
        }
    }
    $dirs = @($dirs | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique)
    $exeDir = Split-Path -Parent $Engine
    $imports = Get-ImportedDlls $Engine
    $rows = @()
    $missing = @()
    if ($null -eq $imports) {
        $St.runtime = 'FAILED'
        $Desc.runtime = 'dumpbin /dependents failed'
    } else {
        $fromKit = @{}
        foreach ($dll in $imports) {
            foreach ($d in $dirs) {
                if (Test-Path -LiteralPath (Join-Path $d $dll)) { $fromKit[$dll] = $d; break }
            }
        }
        $needed = @($fromKit.Keys | Sort-Object)
        if ($Backend -eq 'hip' -and @($needed | Where-Object { $_ -like 'amdhip64*' }).Count -gt 0) {
            # amdhip64's own dependency and the code-object library it loads at run time, from the same directory
            # (llama.cpp ships the same three DLLs beside its HIP backend, ggml-org/llama.cpp issue 26929)
            $kit = $fromKit[@($needed | Where-Object { $_ -like 'amdhip64*' })[0]]
            foreach ($pattern in @('rocm_kpack.dll', 'amd_comgr*.dll')) {
                foreach ($f in @(Get-ChildItem -LiteralPath $kit -Filter $pattern -File -ErrorAction SilentlyContinue)) {
                    if ($needed -notcontains $f.Name) { $needed += $f.Name }
                }
            }
        }
        foreach ($dll in $needed) {
            $beside = Test-Path -LiteralPath (Join-Path $exeDir $dll)
            $rows += "$dll ($(if ($beside) { 'beside the exe' } else { 'not beside the exe' }))"
            if (-not $beside) { $missing += $dll }
        }
        if ($Backend -eq 'hip') {
            if ($needed.Count -eq 0) {
                $St.runtime = 'ok'
                $Desc.runtime = 'loads no ROCm DLL yet'
            } elseif ($missing.Count -eq 0) {
                $St.runtime = 'ok'
                $Desc.runtime = "$($needed -join ', ') beside the exe"
            } else {
                $St.runtime = 'FAILED'
                $Desc.runtime = "not beside the exe: $($missing -join ', ')"
                Write-Annotation ("maya-qwen4moe.exe loads {0} but the build did not put them beside it " -f ($missing -join ', ') +
                    '(cmake/qwen4moe.cmake must copy them, plan 4.8)')
            }
        } else {
            $St.runtime = 'ok'
            $Desc.runtime = if ($needed.Count -eq 0) { 'loads no toolkit DLL' } else { "loads $($rows -join ', ')" }
        }
        Write-Host "maya-qwen4moe.exe imports: $($imports -join ' ')"
        Write-Host "toolkit directories: $($dirs -join '; ')"
        foreach ($r in $rows) { Write-Host "  $r" }
    }
    $Dt.runtime = Get-Seconds $w
    Stop-LogGroup
}

# ------------------------------------------------------------------------------------------------------------------
# tests

if ($RunTests) {
    if ($St.build -eq 'ok') {
        Start-LogGroup 'tests (ctest)'
        $w = [Diagnostics.Stopwatch]::StartNew()
        if (-not $env:TMPDIR) {
            # test_gguf writes its scratch files to $TMPDIR, else to the current directory (the repository)
            $env:TMPDIR = Join-Path $Build 'q4-ci-tmp'
            $null = New-Item -ItemType Directory -Force -Path $env:TMPDIR
        }
        $log = Join-Path $Build 'q4-ci-tests.log'
        $rc = Invoke-Logged $log 'ctest' @('--test-dir', $Build, '--parallel', $Jobs, '--output-on-failure', '--timeout', '900', '--no-tests=error')
        $Dt.tests = Get-Seconds $w
        Stop-LogGroup
        $m = Select-String -LiteralPath $log -Pattern 'tests passed, ([0-9]+) tests? failed out of ([0-9]+)' | Select-Object -Last 1
        if ($m) {
            $Desc.tests = if ($m.Matches[0].Groups[1].Value -eq '0') { "$($m.Matches[0].Groups[2].Value) passed" } else {
                "$($m.Matches[0].Groups[1].Value) of $($m.Matches[0].Groups[2].Value) failed" }
        } else {
            $m2 = Select-String -LiteralPath $log -Pattern 'tests passed out of ([0-9]+)' | Select-Object -Last 1
            if ($m2) { $Desc.tests = "$($m2.Matches[0].Groups[1].Value) passed" }
        }
        if ($rc -eq 0) {
            $St.tests = 'ok'
        } else {
            $St.tests = 'FAILED'
            Write-Annotation "tests failed$(if ($Desc.tests) { ": $($Desc.tests)" })"
        }
    } else {
        $St.tests = 'skipped'
    }
}

# ------------------------------------------------------------------------------------------------------------------
# kernels: each GPU source and header compiled on its own, as tools/qwen4/gpu_compile_check.sh does on Linux

if ($Backend -ne 'cpu') {
    Start-LogGroup 'kernels (each GPU source and header compiled on its own)'
    $w = [Diagnostics.Stopwatch]::StartNew()
    $gpuDir = Join-Path $Root 'src/qwen4moe/gpu'
    $syclDir = Join-Path $Root 'src/qwen4moe/sycl'
    $work = Join-Path $Build 'q4-ci-kernels'
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    $null = New-Item -ItemType Directory -Force -Path (Join-Path $work 'tu'), (Join-Path $work 'obj'), (Join-Path $work 'log')

    $gpuFiles = @(Get-ChildItem -LiteralPath $gpuDir -File -ErrorAction SilentlyContinue |
            Where-Object { ($_.Extension -eq '.cu' -or $_.Extension -eq '.h') -and $_.Name -ne 'q4_gpu_emu.h' } | Sort-Object Name)
    $syclFiles = @(Get-ChildItem -LiteralPath $syclDir -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Extension -eq '.cpp' -or $_.Extension -eq '.h' } | Sort-Object Name)
    $files = if ($Backend -eq 'sycl') { @($gpuFiles | Where-Object { $_.Extension -eq '.h' }) + $syclFiles } else { $gpuFiles }

    $inc = @('-I', $gpuDir, '-I', (Join-Path $Root 'src/qwen4moe'))
    if (Test-Path -LiteralPath $syclDir) { $inc += @('-I', $syclDir) }
    # the engine's Windows defines (cmake/qwen4moe.cmake gives them to every MSVC-style build of q4_core)
    $defs = if ($IsWindows) { @('-D_CRT_SECURE_NO_WARNINGS', '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN') } else { @() }

    # toolchains: name, the targets of one compile, and a function of (translation unit, output, targets) -> arguments
    $toolchains = @()
    switch ($Backend) {
        'cuda' {
            $hostFlags = if ($IsWindows) {
                '/W4,/WX,/permissive-,/utf-8,/Zc:__cplusplus,/EHsc,/external:anglebrackets,/external:W0,/wd4505,/wd4211'
            } else { '-Wall,-Wextra,-Werror' }
            $toolchains += @{ Name = 'nvcc'; Ext = '.cu'; Program = $Nvcc; Sg = ''; Args = {
                    param($tu, $out, $targets)
                    $a = @('-std=c++17', '-O3', '--fmad=false', '-c', $tu, '-o', $out, '-Werror', 'all-warnings', '-Xptxas',
                        '--warning-as-error', '-Xcompiler', $hostFlags)
                    if ($env:CUDAHOSTCXX) { $a += @('-ccbin', $env:CUDAHOSTCXX) }
                    foreach ($t in $targets) { $a += @('-gencode', "arch=compute_$t,code=sm_$t") }
                    return $a
                }.GetNewClosure()
            }
        }
        'hip' {
            $toolchains += @{ Name = 'hip'; Ext = '.cu'; Program = $HipClang; Sg = ''; Args = {
                    param($tu, $out, $targets)
                    $a = @('-x', 'hip', '-std=c++17', '-O3', '-ffp-contract=off', '-c', $tu, '-o', $out, '-Wall', '-Wextra', '-Werror')
                    if ($Rocm) { $a += "--rocm-path=$Rocm" }
                    if ($RocmDeviceLibs) { $a += "--rocm-device-lib-path=$RocmDeviceLibs" }
                    foreach ($t in $targets) { $a += "--offload-arch=$t" }
                    return $a
                }.GetNewClosure()
            }
        }
        'sycl' {
            foreach ($sg in @('16', '32')) {
                $toolchains += @{ Name = "sycl$sg"; Ext = '.cpp'; Program = $Icx; Sg = $sg; Args = {
                        param($tu, $out, $targets)
                        $aot = @($targets | Where-Object { $_ -ne 'spir64' }).Count -gt 0
                        if ($IsWindows) {
                            $a = @('-fsycl', '/std:c++17', '/O3', '/W4', '/WX', '/EHsc', '/fp:precise', '/Qfma-', '-Wno-overriding-option')
                        } else {
                            $a = @('-fsycl', '-std=c++17', '-O3', '-fno-fast-math', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror')
                        }
                        $a += @("-DQ4_SYCL_SG=$sg", "-fsycl-targets=$($targets -join ',')")
                        if (-not $aot) {
                            if ($IsWindows) { $a += @('/c', $tu, "/Fo$out") } else { $a += @('-c', $tu, '-o', $out) }
                        } else {
                            # ahead of time: DPC++ compiles the device code at the link, so link a shared library
                            $a += @('-foffload-fp32-prec-div', '-foffload-fp32-prec-sqrt')
                            if ($IsWindows) { $a += @('/LD', $tu, "/Fe$([IO.Path]::ChangeExtension($out, '.dll'))") } else {
                                $a += @('-fPIC', '-shared', $tu, '-o', [IO.Path]::ChangeExtension($out, '.so')) }
                        }
                        return $a
                    }.GetNewClosure()
                }
            }
        }
    }

    # one job per (file, toolchain), all of the toolchain's targets in one compile
    $jobList = @()
    foreach ($f in $files) {
        foreach ($tc in $toolchains) {
            if ($f.Extension -eq '.h') {
                $tu = Join-Path $work "tu/$($f.BaseName).hdr$($tc.Ext)"
                $path = $f.FullName.Replace('\', '/')
                Set-Content -LiteralPath $tu -Value @('// header check', "#include `"$path`"")
            } else {
                $tu = $f.FullName
            }
            $id = "$($f.Name.Replace('.', '_'))__$($tc.Name)"
            $obj = Join-Path $work "obj/$id.o"
            $per = [ordered]@{}
            if ($Targets.Count -gt 1) {
                foreach ($t in $Targets) {
                    $per[$t] = @(& $tc.Args $tu (Join-Path $work "obj/$id.$t.o") @($t)) + $inc + $defs
                }
            }
            $jobList += [pscustomobject]@{
                Id = $id; File = $f.Name; Toolchain = $tc.Name; Program = $tc.Program
                Args = @(& $tc.Args $tu $obj $Targets) + $inc + $defs
                PerTarget = $per; Log = Join-Path $work "log/$id.log"
            }
        }
    }
    $inSycl = if ($Backend -eq 'sycl') { ", $($syclFiles.Count) in src/qwen4moe/sycl" } else { '' }
    Write-Host "kernels: $($gpuFiles.Count) files in src/qwen4moe/gpu$inSycl, $($jobList.Count) compiles, -j$Jobs"
    foreach ($tc in $toolchains) {
        Write-Host "  $($tc.Name): $($tc.Program)$(if ($tc.Sg) { ", sub-group $($tc.Sg)" }): $($Targets -join ' ')"
    }

    $results = @($jobList | ForEach-Object -ThrottleLimit ([int]$Jobs) -Parallel {
            $j = $_
            $t0 = [Diagnostics.Stopwatch]::StartNew()
            $a = @($j.Args)
            & $j.Program @a *> $j.Log
            $ok = $LASTEXITCODE -eq 0
            $failing = @()
            if (-not $ok) {
                foreach ($t in $j.PerTarget.Keys) {
                    $pa = @($j.PerTarget[$t])
                    & $j.Program @pa *> "$($j.Log).$t"
                    if ($LASTEXITCODE -ne 0) { $failing += $t }
                }
            }
            [pscustomobject]@{ Id = $j.Id; Ok = $ok; Failing = $failing; Seconds = [int][Math]::Round($t0.Elapsed.TotalSeconds) }
        })

    $report = @('', ('{0,-34} {1,-8} {2,-6} {3}' -f 'file', 'compiler', 'result', 'targets'))
    $nFail = 0
    foreach ($j in $jobList) {
        $r = $results | Where-Object { $_.Id -eq $j.Id } | Select-Object -First 1
        $res = if ($r -and $r.Ok) { 'ok' } else { 'FAIL' }
        $report += ('{0,-34} {1,-8} {2,-6} {3} ({4}s)' -f $j.File, $j.Toolchain, $res, ($Targets -join ' '), $(if ($r) { $r.Seconds } else { '?' }))
        if ($res -ne 'ok') {
            $nFail++
            if ($r -and $r.Failing.Count -gt 0) { $report += "    failing: $($r.Failing -join ' ')" }
            $report += "    + $($j.Program) $($j.Args -join ' ')"
            if (Test-Path -LiteralPath $j.Log) {
                $report += @(Get-Content -LiteralPath $j.Log -TotalCount 30 | ForEach-Object { "    $_" })
            }
        }
    }
    $report | Tee-Object -FilePath (Join-Path $Build 'q4-ci-kernels.log') | Out-Host
    $Dt.kernels = Get-Seconds $w
    Stop-LogGroup
    if ($nFail -eq 0) {
        $St.kernels = 'ok'
        $Desc.kernels = if ($jobList.Count -eq 1) { '1 compile' } else { "$($jobList.Count) compiles" }
    } else {
        $St.kernels = 'FAILED'
        $Desc.kernels = "$nFail of $($jobList.Count) compiles failed"
        Write-Annotation 'a GPU source or header does not compile (see the kernels step of the log)'
    }
}

# ------------------------------------------------------------------------------------------------------------------

foreach ($s in $St.Values) {
    if ($s -eq 'FAILED') { Complete-Run 1 }
}
Complete-Run 0
