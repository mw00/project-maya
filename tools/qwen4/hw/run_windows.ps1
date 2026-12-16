# Project Maya - qwen4moe
#
# Hardware validation of maya-qwen4moe on a Windows 11 PC with an Intel GPU, natively and in WSL2 (docs/QWEN4MOE_PLAN.md,
# Step 9 and section 8), in one command: it checks that the PC is free, builds the engine and its tests for the CPU and
# for SYCL on Windows (icx) and inside WSL2 (icpx), runs the harness rows the engine has (tools/qwen4/hw_validate.py) on
# both, holds one GPU lock file for the whole GPU work, restores .wslconfig if the run had to change it, and leaves one
# folder with the report (markdown and JSON). Nothing here names a machine, a user or an address: every value is a
# parameter or an environment variable.
#
#   pwsh -File tools/qwen4/hw/run_windows.ps1 [parameters] [--harness args]
#     -Repo DIR            the checkout to build (default: this repository)
#     -Out DIR             where the run folder goes (default: <repo>\hw-results)
#     -Label NAME          the report's label (default: windows-intel)
#     -Rows LIST           harness rows (default: build,a,b,c,f,j,api,speed, plus d with -Model or -WslModel)
#     -Gpus LIST           the GPU indices sycl-ls prints (default: 0)
#     -LockDir DIR         hold <DIR>\gpu<N>.lock for the whole run (default: %Q4_HW_LOCK_DIR%, else %USERPROFILE%\q4hw-locks)
#     -NoLock              hold no lock file (a PC where nothing else uses the GPU)
#     -LockHeldOk          a lock file that already exists was taken by hand: run anyway
#     -MinFreeGb N         free disk to keep on the results drive (default: 15)
#     -MaxTemp C           stop the run when a GPU reaches C degrees (needs -TempCmd; default: off)
#     -TempCmd CMD         the command that prints the GPU temperatures
#     -HotFlag FILE        stop while FILE exists (repeatable)
#     -Model PATH          the real model on Windows: a quant folder or its first .gguf (adds row d)
#     -Mmproj PATH         the vision projector for row j
#     -WslModel PATH       the model as WSL2 sees it, for a model on WSL's own disk (adds row d for the WSL run);
#                          default: -Model mapped with wslpath
#     -WslMmproj PATH      the mmproj as WSL2 sees it; default: -Mmproj mapped with wslpath
#     -Jobs N              build parallelism (default: 8)
#     -CmakeArg ARG        an extra -D argument for the configure step (repeatable; -D values are fine)
#     -BuildRoot DIR       where build-q4-hw-<backend> go (default: the checkout)
#     -Python EXE          the interpreter for the harness on Windows (default: python)
#     -WslDistro NAME      the WSL2 distribution (default: WSL's own default)
#     -WslRepo DIR         the checkout inside WSL (default: the WSL path of -Repo)
#     -WslPython EXE       the interpreter inside WSL (default: python3)
#     -WslconfigMemoryGb N give WSL2 N GB of memory for this run, then put .wslconfig back (default: 0, leave it)
#     -ServerPort N        a service port to look at before the GPU rows (default: 8080; 0 = no check)
#     -ServerInUseOk       the service may stay up: run anyway, and never touch it
#     -SkipWindows         do not build or run on Windows (the WSL2 rows only)
#     -SkipWsl             do not build or run in WSL2 (the Windows rows only)
#     -CleanBuilds         delete the build-q4-hw-* folders this run made, at the end
#     -DryRun              print the plan, build nothing, run nothing
#     -RunFolder DIR       continue in this run folder (an earlier run's folder)
#     -Resume              keep the items that passed on this commit; the newest folder of this label when
#                          -RunFolder is not given, a new one otherwise
#     -HarnessArgs ARRAY   extra options for tools/qwen4/hw_validate.py, passed to both runs
#     -? | -Help           this text
#
# The run folder is <out>\<label>-<UTC stamp>\: report.md and report.json at its top (the two runs merged, the items
# tagged windows/ and wsl/), one subfolder per platform with the harness's per-item results and logs, harness-windows.log
# and harness-wsl.log, and the .wslconfig backup when one was made.
#
# Both platforms build the CPU backend as well as SYCL, and the WSL2 run builds in a tree of its own
# (<checkout>/build-q4-hw-wsl) when the Windows run builds too: an MSVC cache and a gcc cache cannot share one folder.
# Rows c and d compare the GPU tokens with the CPU engine, so a run without the CPU build cannot pass them.
#
# Exit status: 0 every item passed or is not available on this engine; 1 an item failed or the run stopped; 2 a setup or
# usage error; 3 the PC was not free to use.
#
# The engine's first start after a build compiles the SYCL kernels for about ten minutes: the harness's build row is the
# long one. The GPU lock is one file for the whole PC, because Windows and WSL2 see the same Arc card.

#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Repo = "",
    [string]$Out = "",
    [string]$Label = "windows-intel",
    [string]$Rows = "",
    [string]$Gpus = "0",
    [string]$LockDir = "",
    [switch]$NoLock,
    [switch]$LockHeldOk,
    [double]$MinFreeGb = 15,
    [string]$MaxTemp = "off",
    [string]$TempCmd = "",
    [string[]]$HotFlag = @(),
    [string]$Model = "",
    [string]$Mmproj = "",
    [string]$WslModel = "",
    [string]$WslMmproj = "",
    [int]$Jobs = 8,
    [string[]]$CmakeArg = @(),
    [string]$BuildRoot = "",
    [string]$Python = "python",
    [string]$WslDistro = "",
    [string]$WslRepo = "",
    [string]$WslPython = "python3",
    [int]$WslconfigMemoryGb = 0,
    [string]$ServerPort = "8080",
    [switch]$ServerInUseOk,
    [switch]$SkipWindows,
    [switch]$SkipWsl,
    [switch]$CleanBuilds,
    [switch]$DryRun,
    [string]$RunFolder = "",
    [switch]$Resume,
    [string[]]$HarnessArgs = @(),
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$Tool = "hw-windows"

function Get-Header {
    $text = Get-Content -LiteralPath $PSCommandPath
    $out = @()
    foreach ($line in $text[1..($text.Count - 1)]) {
        if ($line -notmatch '^#') { break }
        $out += ($line -replace '^# ?', '')
    }
    $out -join [Environment]::NewLine
}
function Say([string]$m) { Write-Host "[$Tool] $m" }
function Die([string]$m) { [Console]::Error.WriteLine("[$Tool] error: $m"); exit 2 }
function Busy([string]$m) { [Console]::Error.WriteLine("[$Tool] the PC is not free: $m"); exit 3 }

if ($Help) { Get-Header; exit 0 }

# -------------------------------------------------------------------------------------------------------------------
# the setup
# -------------------------------------------------------------------------------------------------------------------
if (-not $Repo) { $Repo = (Resolve-Path (Join-Path $PSScriptRoot "../../..")).Path }
if (-not (Test-Path -LiteralPath $Repo -PathType Container)) { Die "no such checkout: $Repo" }
$Repo = (Resolve-Path -LiteralPath $Repo).Path
$Harness = Join-Path $Repo "tools/qwen4/hw_validate.py"
$Collect = Join-Path $PSScriptRoot "collect.py"
if (-not (Test-Path -LiteralPath $Harness)) { Die "no harness at $Harness (is -Repo the qwen4moe checkout?)" }
if (-not (Test-Path -LiteralPath (Join-Path $Repo "tests/qwen4moe/CMakeLists.txt"))) {
    Die "no tests/qwen4moe/CMakeLists.txt in $Repo"
}
if (-not $Out) { $Out = Join-Path $Repo "hw-results" }
if ($MaxTemp -in @("off", "none", "no", "")) { $MaxTemp = "" }
if (-not $LockDir) {
    $LockDir = if ($env:Q4_HW_LOCK_DIR) { $env:Q4_HW_LOCK_DIR } else { Join-Path $env:USERPROFILE "q4hw-locks" }
}
if ($SkipWindows -and $SkipWsl) { Die "-SkipWindows and -SkipWsl leave nothing to do" }

$tools = @()
if (-not $SkipWindows) { $tools += @("$Python", "cmake", "ctest", "ninja") }
if (-not $SkipWsl) { $tools += "wsl" }
$missing = @()
foreach ($t in $tools) {
    if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { $missing += $t }
}
if ($missing.Count -gt 0) { Die ("not on PATH: " + ($missing -join ", ") + " (the harness configures with cmake and Ninja)") }

New-Item -ItemType Directory -Force -Path $Out | Out-Null
$root = [IO.Path]::GetPathRoot($Out)
$freeGb = $null
try {
    $driveName = $root.Substring(0, 1)
    $freeGb = [math]::Floor((Get-PSDrive -Name $driveName).Free / 1GB)
} catch { Say "cannot read the free space of ${root}: $($_.Exception.Message)" }
if ($null -ne $freeGb -and $freeGb -lt $MinFreeGb) {
    if ($DryRun) {
        Say "dry run: only $freeGb GB free on $root; a real run would stop here ($MinFreeGb GB is the figure)"
    } else {
        Die "only $freeGb GB free on $root; the builds and the results need $MinFreeGb GB at least (-MinFreeGb)"
    }
}

# the owner's service: it is never touched; a run next to it needs the flag
function Test-Port([int]$p) {
    $c = Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue
    if ($c) {
        return [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue)
    }
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $task = $client.ConnectAsync("127.0.0.1", $p)
        return $task.Wait(500) -and $client.Connected
    } catch { return $false } finally { $client.Dispose() }
}
if ($ServerPort -ne "0" -and (Test-Port ([int]$ServerPort))) {
    if (-not $ServerInUseOk -and -not $DryRun) {
        Busy "a service is listening on port $ServerPort; stop it by PID yourself if that is allowed, or pass -ServerInUseOk to leave it running (this script never touches it)"
    }
    if (-not $ServerInUseOk) { Say "dry run: port $ServerPort is in use; a real run would stop here" }
    Say "port $ServerPort is in use: the service stays up and is not touched"
}

# the lock: one file for the PC, held from the first GPU row to the last
$lockPath = Join-Path $LockDir ("gpu" + ($Gpus -replace ',', '-') + ".lock")
$lockStream = $null
$lockNote = $lockPath
if ($NoLock) {
    $lockNote = "none (-NoLock)"
} elseif ($DryRun) {
    $lockNote = "$lockPath (dry run: not taken)"
} else {
    New-Item -ItemType Directory -Force -Path $LockDir | Out-Null
    try {
        $lockStream = [IO.File]::Open($lockPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    } catch {
        # a .NET call surfaces as MethodInvocationException: ask the file system, not the exception type
        if (-not (Test-Path -LiteralPath $lockPath)) { throw }
        if (-not $LockHeldOk) { Busy "the lock $lockPath exists (taken by hand? pass -LockHeldOk)" }
        Say "the lock $lockPath already exists: -LockHeldOk, running anyway"
    }
    if ($lockStream) {
        $note = [Text.Encoding]::UTF8.GetBytes("qwen4moe hw_validate windows pid " + $PID + [Environment]::NewLine)
        $lockStream.Write($note, 0, $note.Length)
        $lockStream.Flush()
    }
}

function Release-Lock {
    if ($script:lockStream) {
        try { $script:lockStream.Dispose() } catch { }
        $script:lockStream = $null
        try { Remove-Item -LiteralPath $script:lockPath -Force -ErrorAction Stop } catch { }
    }
}

$RowsList = $Rows
if (-not $RowsList) {
    $RowsList = "build,a,b,c,f,j,api,speed"
    if ($Model -or $WslModel) { $RowsList += ",d" }
}
if ($Model -and -not (Test-Path -LiteralPath $Model)) { Release-Lock; Die "no such model: $Model" }

$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
if (-not $RunFolder -and $Resume) {
    $older = Get-ChildItem -LiteralPath $Out -Directory -Filter "$Label-*" -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -Last 1
    if ($older) { $RunFolder = $older.FullName }
}
if ($RunFolder) {
    $run = $RunFolder
    Say "continuing in $run"
} else {
    $run = Join-Path $Out "$Label-$stamp"
}
New-Item -ItemType Directory -Force -Path $run | Out-Null
$logWin = Join-Path $run "harness-windows.log"
$logWsl = Join-Path $run "harness-wsl.log"

$commit = "unknown (no git)"
if (Get-Command git -ErrorAction SilentlyContinue) {
    $c = (& git -C $Repo rev-parse --short HEAD 2>$null)
    if ($LASTEXITCODE -eq 0 -and $c) { $commit = $c.Trim() }
}
Say "commit $commit; rows $RowsList; GPU $Gpus; lock $lockNote; free disk $(if ($null -eq $freeGb) { 'unknown' } else { "$freeGb GB" })"
Say "run folder $run"

function Invoke-Harness([string]$outDir, [string]$log, [string]$shell, [string[]]$extra) {
    $a = @($Harness, "--repo", $Repo, "--label", $Label, "--rows", $RowsList, "--out", $outDir,
        "--jobs", "$Jobs", "--gpus", $Gpus, "--shell", $shell, "--backends", "cpu,sycl",
        "--min-free-gb", "$MinFreeGb")
    if ($MaxTemp) { $a += @("--max-temp", $MaxTemp) }
    if ($TempCmd) { $a += @("--temp-cmd", $TempCmd) }
    foreach ($h in $HotFlag) { $a += @("--hot-flag", $h) }
    if ($Model) { $a += @("--model", $Model) }
    if ($Mmproj) { $a += @("--mmproj", $Mmproj) }
    foreach ($x in $CmakeArg) { $a += "--cmake-arg=$x" }
    if ($BuildRoot) { $a += @("--build-root", $BuildRoot) }
    if ($Resume) { $a += "--resume" }
    if ($DryRun) { $a += "--dry-run" }
    if ($extra) { $a += $extra }
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
    # Write-Host, not a bare pass-through: the function's own output is its exit code alone
    & $Python @a 2>&1 | Tee-Object -FilePath $log -Append | ForEach-Object { Write-Host $_ }
    return $LASTEXITCODE
}

function Get-WslPath([string]$path) {
    $p = & wsl.exe @wslSel -e wslpath -a -u $path 2>$null
    if ($LASTEXITCODE -eq 0 -and $p) { return $p.Trim() }
    # the plain mapping, when wslpath is not there
    $q = $path -replace '\\', '/'
    if ($q -match '^([A-Za-z]):(.*)$') { return "/mnt/" + $Matches[1].ToLower() + $Matches[2] }
    return $null
}

$wslSel = @()
if ($WslDistro) { $wslSel = @("-d", $WslDistro) }

function Update-Wslconfig([int]$gb, [string]$backup, [string]$where) {
    $cfg = Join-Path $env:USERPROFILE ".wslconfig"
    if (Test-Path -LiteralPath $backup) {
        # an earlier attempt of this run folder already saved the owner's original: never copy over that copy,
        # or a resume would replace the original with the file the earlier attempt had already changed
        $text = [IO.File]::ReadAllText($backup)
        Say "keeping the .wslconfig original saved in $where"
    } elseif (Test-Path -LiteralPath $cfg) {
        Copy-Item -LiteralPath $cfg -Destination $backup -Force
        $text = [IO.File]::ReadAllText($cfg)
    } else {
        [void][IO.File]::WriteAllText($backup, "")   # 0 bytes: the run's finally block deletes .wslconfig again
        $text = ""
    }
    $new = $text
    if ($new -match '(?m)^\[wsl2\]\s*$') {
        if ($new -match '(?m)^\s*memory\s*=') {
            $new = [regex]::Replace($new, '(?m)^\s*memory\s*=.*$', "memory=${gb}GB")
        } else {
            $new = [regex]::Replace($new, '(?m)^\[wsl2\]\s*$', "[wsl2]`r`nmemory=${gb}GB")
        }
    } else {
        $new = $new.TrimEnd() + "`r`n`r`n[wsl2]`r`nmemory=${gb}GB`r`n"
    }
    Set-Content -LiteralPath $cfg -Value $new -NoNewline
    Say "wrote $cfg (memory=${gb}GB); the original is saved in $where"
}

# -------------------------------------------------------------------------------------------------------------------
# the runs
# -------------------------------------------------------------------------------------------------------------------
$rcWin = 0
$rcWsl = 0
$changedWslconfig = $false
$wslBuildRoot = ""
$backupPath = Join-Path $run "wslconfig.orig"
try {
    if (-not $SkipWindows) {
        Say "Windows: CPU and SYCL (icx), rows $RowsList"
        $rcWin = Invoke-Harness (Join-Path $run "windows") $logWin "powershell" $HarnessArgs
        Say "Windows: harness exit $rcWin"
    }

    if (-not $SkipWsl) {
        $wpath = if ($WslRepo) { $WslRepo } else { Get-WslPath $Repo }
        if (-not $wpath) { Die "cannot map $Repo into WSL (pass -WslRepo /path/in/wsl)" }
        $woutWin = Join-Path $run "wsl"
        New-Item -ItemType Directory -Force -Path $woutWin | Out-Null
        $wout = Get-WslPath $woutWin
        if (-not $wout) { Die "cannot map $woutWin into WSL" }
        # the model, the mmproj and the build tree are Windows paths until they are mapped: bash would take
        # C:\x as a file name of its own working folder and every row that reads them would come back not run
        $wModel = ""
        if ($WslModel) { $wModel = $WslModel } elseif ($Model) { $wModel = Get-WslPath $Model }
        if ($Model -and -not $wModel) { Die "cannot map $Model into WSL (pass -WslModel /path/in/wsl)" }
        $wMmproj = ""
        if ($WslMmproj) { $wMmproj = $WslMmproj } elseif ($Mmproj) { $wMmproj = Get-WslPath $Mmproj }
        if ($Mmproj -and -not $wMmproj) { Die "cannot map $Mmproj into WSL (pass -WslMmproj /path/in/wsl)" }
        # the two platforms never share a CMake tree: an MSVC cache and a gcc one cannot live in one folder
        $wBuild = ""
        if ($BuildRoot) {
            $wBuild = Get-WslPath $BuildRoot
            if (-not $wBuild) { Die "cannot map $BuildRoot into WSL" }
        } elseif (-not $SkipWindows) {
            # a forward slash: this string is a WSL path, where Join-Path would write a backslash
            $wBuild = "$wpath/build-q4-hw-wsl"
        }
        $wslBuildRoot = $wBuild
        $wdistro = $WslDistro
        if (-not $wdistro) {
            # wsl.exe -l -q answers in UTF-16: keep the first line's printable characters only
            $names = @(wsl.exe -l -q 2>$null | ForEach-Object { [regex]::Replace([string]$_, '[^\x20-\x7E]', '').Trim() } |
                Where-Object { $_ })
            if ($names.Count -gt 0) { $wdistro = $names[0] }
        }
        if (-not $wdistro) { Die "no WSL2 distribution (wsl -l -q prints none)" }

        if ($WslconfigMemoryGb -gt 0) {
            if ($DryRun) {
                Say "dry run: would write memory=${WslconfigMemoryGb}GB into .wslconfig and restart WSL2"
            } else {
                Update-Wslconfig $WslconfigMemoryGb $backupPath $run
                & wsl.exe --shutdown
                $changedWslconfig = $true
                Say "WSL2 restarted with memory=${WslconfigMemoryGb}GB"
            }
        }

        # one bash line: every path and option in single quotes, a quote of its own escaped the bash way
        $Q = { param($s) "'" + ($s -replace "'", "'\''") + "'" }
        $cmd = "cd $(& $Q $wpath) && $WslPython tools/qwen4/hw_validate.py --repo $(& $Q $wpath) " +
            "--label $(& $Q $Label) --rows $(& $Q $RowsList) --out $(& $Q $wout) --jobs $Jobs " +
            "--gpus $(& $Q $Gpus) --shell wsl --backends cpu,sycl --min-free-gb $MinFreeGb"
        if ($MaxTemp) { $cmd += " --max-temp $MaxTemp" }
        if ($TempCmd) { $cmd += " --temp-cmd $(& $Q $TempCmd)" }
        foreach ($h in $HotFlag) { $cmd += " --hot-flag $(& $Q $h)" }
        if ($wModel) { $cmd += " --model $(& $Q $wModel)" }
        if ($wMmproj) { $cmd += " --mmproj $(& $Q $wMmproj)" }
        foreach ($x in $CmakeArg) { $cmd += " --cmake-arg=$(& $Q $x)" }
        if ($wBuild) { $cmd += " --build-root $(& $Q $wBuild)" }
        if ($Resume) { $cmd += " --resume" }
        if ($DryRun) { $cmd += " --dry-run" }
        if ($HarnessArgs) { $cmd += " " + ($HarnessArgs -join " ") }
        Say "WSL2 ($wdistro): CPU and SYCL (icpx), rows $RowsList"
        & wsl.exe @wslSel -e bash -lc $cmd 2>&1 | Tee-Object -FilePath $logWsl -Append
        $rcWsl = $LASTEXITCODE
        Say "WSL2: harness exit $rcWsl"
    }
} finally {
    # put the owner's .wslconfig back whenever this run folder holds a copy of it: after a dropped connection the
    # next attempt may find the file still changed, and it is only this folder's copy that has the original
    $orig = $null
    if (Test-Path -LiteralPath $backupPath) { $orig = [IO.File]::ReadAllText($backupPath) }
    $cfg = Join-Path $env:USERPROFILE ".wslconfig"
    $now = if (Test-Path -LiteralPath $cfg) { [IO.File]::ReadAllText($cfg) } else { $null }
    if ($DryRun -and $null -ne $orig) {
        Say "dry run: left .wslconfig alone (the original is saved in $backupPath)"
    } elseif ($changedWslconfig -or ($null -ne $orig -and $now -ne $orig)) {
        try {
            if ($null -eq $orig -or $orig.Length -eq 0) {
                Remove-Item -LiteralPath $cfg -Force -ErrorAction SilentlyContinue
            } else {
                Copy-Item -LiteralPath $backupPath -Destination $cfg -Force
            }
            Say ".wslconfig restored; shutting WSL2 down"
        } catch {
            Say "could not restore .wslconfig from $backupPath : $_"
        }
        & wsl.exe --shutdown
    }
    Release-Lock
}

if ($DryRun) {
    Say "dry run: nothing was built or run (the plans are in $logWin and $logWsl)"
    if ($rcWin -ne 0) { Say "Windows: the harness exited $rcWin" }
    if ($rcWsl -ne 0) { Say "WSL2: the harness exited $rcWsl" }
    if ($rcWin -ne 0 -or $rcWsl -ne 0) { exit 1 }
    exit 0
}

# one report out of the two runs
$collected = $false
if (Get-Command $Python -ErrorAction SilentlyContinue) {
    & $Python $Collect $run
    $collected = ($LASTEXITCODE -eq 0)
} elseif (-not $SkipWsl) {
    # collect.py lives beside this script, not in the run folder: map that file, not the folder
    $wc = Get-WslPath $Collect
    $wp = Get-WslPath $run
    if ($wc -and $wp) {
        & wsl.exe @wslSel -e bash -lc ("python3 '" + ($wc -replace "'", "'\''") + "' '" +
            ($wp -replace "'", "'\''") + "'")
        $collected = ($LASTEXITCODE -eq 0)
    }
}
if ($collected) {
    Say "report: $(Join-Path $run 'report.md') and $(Join-Path $run 'report.json')"
    $line = Select-String -LiteralPath (Join-Path $run "report.md") -Pattern '^- result: ' | Select-Object -First 1
    if ($line) { Say ($line.Line -replace '^- result: ', '') }
} else {
    Say "the runs are in $run (the combined report failed; see the harness logs)"
}

if ($CleanBuilds) {
    $broot = if ($BuildRoot) { $BuildRoot } else { $Repo }
    $dirs = @()
    foreach ($b in @("cpu", "sycl")) { $dirs += (Join-Path $broot "build-q4-hw-$b") }
    if ($wslBuildRoot -and -not $BuildRoot -and -not $WslRepo) {
        # the WSL2 trees of the default build root, under the checkout as Windows sees it
        foreach ($b in @("cpu", "sycl")) { $dirs += (Join-Path $Repo "build-q4-hw-wsl/build-q4-hw-$b") }
    }
    foreach ($d in $dirs) {
        if (Test-Path -LiteralPath $d) {
            Remove-Item -LiteralPath $d -Recurse -Force
            Say "deleted $d"
        }
    }
}

if ($rcWin -ne 0 -or $rcWsl -ne 0) { exit 1 }
exit 0
