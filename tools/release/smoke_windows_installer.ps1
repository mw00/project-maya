# SPDX-License-Identifier: MIT
# Pre-scripted 5-minute cold Windows installer smoke test for MayaEngine releases.
#
# Steps:
#   1. Verify native Windows payload (and optional staged release directory / pubkey)
#   2. Optional Inno Setup build via packaging/windows/build-installer.ps1
#   3. First-try /VERYSILENT cold install into isolated scratch directory
#   4. Verify maya-core.exe --version and --module-check (all 6 modules)
#   5. Timed Arc / GPU backend probe (--backend-probe)
#   6. Offline Textual TUI dependency import (bundled runtime, zero network)
#   7. Optional 1-turn live chat when -ModelPath is supplied
#   8. Model-preserving uninstall verifying user model sentinel stays untouched
#   9. Clean up scratch directory and any spawned processes

[CmdletBinding()]
param(
    [string]$RepoRoot = "",
    [string]$InstallerExe = "",
    [string]$StagingDir = "",
    [string]$PubKeyHex = "",
    [string]$CoreBin = "",
    [string]$SignedBundle = "",
    [string]$RuntimeDir = "",
    [string]$ExpectedVersion = "",
    [string]$ModelPath = "",
    [string]$ScratchDir = "",
    [switch]$BuildInno,
    [switch]$SkipGpuProbe,
    [switch]$KeepScratch
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONDONTWRITEBYTECODE = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $RepoRoot) {
    $RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

if (-not $ExpectedVersion) {
    $VerFile = Join-Path $RepoRoot "VERSION"
    if (Test-Path -LiteralPath $VerFile) {
        $ExpectedVersion = (Get-Content -LiteralPath $VerFile -Raw).Trim()
    } else {
        throw "-ExpectedVersion is required when VERSION file is absent."
    }
}

if (-not $ScratchDir) {
    $ScratchDir = Join-Path $env:TEMP ("maya-smoke-win-" + [Guid]::NewGuid().ToString("N").Substring(0, 10))
}
New-Item -ItemType Directory -Force -Path $ScratchDir | Out-Null

$InstallDir = Join-Path $ScratchDir "install"
$InnoOutDir = Join-Path $ScratchDir "inno-out"
$SwTotal = [System.Diagnostics.Stopwatch]::StartNew()

function Resolve-HostPython {
    if ($RuntimeDir -and (Test-Path -LiteralPath (Join-Path $RuntimeDir "python\python.exe"))) {
        return (Resolve-Path (Join-Path $RuntimeDir "python\python.exe")).Path
    }
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike "*WindowsApps*") {
        return $cmd.Source
    }
    throw "No 64-bit Python interpreter found for verification."
}

try {
    Write-Output "[smoke-win] Expected version: $ExpectedVersion"
    Write-Output "[smoke-win] Scratch dir:      $ScratchDir"

    # 1. Verify native Windows payload (native execution mandatory on Windows).
    Write-Output "[smoke-win] [1/8] Verifying native Windows payload"
    $HostPy = Resolve-HostPython
    if ($StagingDir) {
        if (-not $PubKeyHex) {
            throw "-PubKeyHex is required when -StagingDir is supplied."
        }
        $PackerPy = Join-Path $RepoRoot "tools\maya_core_release_pack.py"
        $VerifyArgs = @(
            "-I", "-X", "utf8", $PackerPy,
            "--verify", $StagingDir,
            "--pubkey", $PubKeyHex,
            "--channel", "production",
            "--repo-root", $RepoRoot
        )
        if ($CoreBin) {
            $VerifyArgs += @("--core-bin", $CoreBin)
        }
        & $HostPy @VerifyArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Native Windows staging verification failed (exit $LASTEXITCODE)."
        }
    } elseif ($CoreBin) {
        if (-not (Test-Path -LiteralPath $CoreBin -PathType Leaf)) {
            throw "Core binary missing: $CoreBin"
        }
        $verOut = (& $CoreBin --version 2>&1) -join "`n"
        if ($LASTEXITCODE -ne 0 -or $verOut -notmatch [Regex]::Escape($ExpectedVersion)) {
            throw "Native maya-core.exe --version mismatch: got '$verOut', expected '$ExpectedVersion'"
        }
    }

    # 2. Optional Inno Setup build.
    if ($BuildInno -or (-not $InstallerExe -and $SignedBundle)) {
        Write-Output "[smoke-win] [2/8] Building Inno Setup installer via packaging/windows/build-installer.ps1"
        if (-not $SignedBundle -or -not (Test-Path -LiteralPath $SignedBundle -PathType Leaf)) {
            throw "-SignedBundle is required when building Inno Setup installer."
        }
        $BuildScript = Join-Path $RepoRoot "packaging\windows\build-installer.ps1"
        $BuildParams = @{
            RepoRoot = $RepoRoot
            OutDir = $InnoOutDir
            SignedBundle = $SignedBundle
            RequireInstaller = $true
        }
        if ($RuntimeDir) {
            $BuildParams["RuntimeDir"] = $RuntimeDir
        }
        & $BuildScript @BuildParams
        if ($LASTEXITCODE -ne 0) {
            throw "packaging/windows/build-installer.ps1 failed (exit $LASTEXITCODE)."
        }
        $InstallerExe = Join-Path $InnoOutDir "dist\MayaEngine-Setup-$ExpectedVersion-win-x64.exe"
    } else {
        Write-Output "[smoke-win] [2/8] Using pre-built installer executable"
    }

    if (-not $InstallerExe -or -not (Test-Path -LiteralPath $InstallerExe -PathType Leaf)) {
        throw "Installer executable not found: '$InstallerExe'. Pass -InstallerExe or -BuildInno -SignedBundle."
    }

    # 3. First-try /VERYSILENT cold install with oneAPI stripped from PATH/env.
    Write-Output "[smoke-win] [3/8] Running first-try /VERYSILENT cold install -> $InstallDir (ONEAPI_ON_PATH=False)"
    $StartMenuMaya = Join-Path ([Environment]::GetFolderPath("Programs")) "MayaEngine"
    $StartMenuExisted = Test-Path -LiteralPath $StartMenuMaya

    # Strip oneAPI/SYCL/Level-Zero variables and directories so cold standalone loading is verified.
    $OrigEnv = @{}
    Get-ChildItem Env: | ForEach-Object { $OrigEnv[$_.Name] = $_.Value }
    $StripPrefixes = @("ONEAPI", "CMPLR", "SYCL_", "OCLOC", "UMF_", "TCM_", "UR_", "ZE_", "ZES_", "NEO_CACHE_DIR")
    foreach ($name in @($OrigEnv.Keys)) {
        foreach ($pfx in $StripPrefixes) {
            if ($name.StartsWith($pfx, [System.StringComparison]::OrdinalIgnoreCase)) {
                Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
                break
            }
        }
    }
    $CleanPathParts = @()
    foreach ($seg in ($env:PATH -split ";")) {
        if ($seg -and ($seg -notmatch "(?i)oneapi|intel\\compiler|ocloc|levelzero")) {
            $CleanPathParts += $seg
        }
    }
    $env:PATH = ($CleanPathParts -join ";")
    $env:MAYA_DATA_DIR = $InstallDir

    $InnoLog = Join-Path $ScratchDir "inno-install.log"
    $Proc = Start-Process -FilePath $InstallerExe -ArgumentList @(
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/NOICONS",
        "/TASKS=",
        "/DIR=$InstallDir",
        "/LOG=$InnoLog"
    ) -Wait -PassThru
    if ($Proc.ExitCode -ne 0) {
        if (Test-Path -LiteralPath $InnoLog) {
            Get-Content -LiteralPath $InnoLog -Tail 40 | Write-Error
        }
        throw "Inno Setup /VERYSILENT cold install failed with exit code $($Proc.ExitCode)."
    }

    $ManifestPath = Join-Path $InstallDir "install_manifest.json"
    $ActiveRelPath = Join-Path $InstallDir "active_release.json"
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        throw "install_manifest.json missing after cold install: $ManifestPath"
    }
    if (-not (Test-Path -LiteralPath $ActiveRelPath -PathType Leaf)) {
        throw "active_release.json missing after cold install: $ActiveRelPath"
    }
    Write-Output "[smoke-win] Cold /VERYSILENT install PASS"

    # 4. Verify installed maya-core.exe --version and --module-check (6 modules).
    Write-Output "[smoke-win] [4/8] Verifying installed maya-core.exe --version and 6 modules"
    $ActiveDoc = Get-Content -LiteralPath $ActiveRelPath -Raw | ConvertFrom-Json
    $ReleaseDir = ""
    if ($ActiveDoc.PSObject.Properties.Name -contains "release_dir" -and $ActiveDoc.release_dir) {
        $ReleaseDir = [string]$ActiveDoc.release_dir
    } elseif ($ActiveDoc.PSObject.Properties.Name -contains "payload_key" -and $ActiveDoc.payload_key) {
        $ReleaseDir = Join-Path (Join-Path $InstallDir "releases") ([string]$ActiveDoc.payload_key)
    } elseif ($ActiveDoc.PSObject.Properties.Name -contains "release_key" -and $ActiveDoc.release_key) {
        $ReleaseDir = Join-Path (Join-Path $InstallDir "releases") ([string]$ActiveDoc.release_key)
    }

    $InstalledCore = ""
    if ($ActiveDoc.PSObject.Properties.Name -contains "core_binary" -and $ActiveDoc.core_binary) {
        $InstalledCore = [string]$ActiveDoc.core_binary
    } elseif ($ReleaseDir) {
        $InstalledCore = Join-Path $ReleaseDir "maya-core.exe"
    }
    if (-not $InstalledCore -or -not (Test-Path -LiteralPath $InstalledCore -PathType Leaf)) {
        throw "Installed maya-core.exe not found: '$InstalledCore'"
    }

    $ModulesDir = ""
    if ($ActiveDoc.PSObject.Properties.Name -contains "modules_dir" -and $ActiveDoc.modules_dir) {
        $ModulesDir = [string]$ActiveDoc.modules_dir
    } elseif ($ActiveDoc.PSObject.Properties.Name -contains "active_modules_dir" -and $ActiveDoc.active_modules_dir) {
        $ModulesDir = [string]$ActiveDoc.active_modules_dir
    } elseif ($ReleaseDir) {
        $CandMods = Join-Path $ReleaseDir "modules"
        if (Test-Path -LiteralPath $CandMods -PathType Container) {
            $ModulesDir = $CandMods
        }
    }

    $CoreVerOut = (& $InstalledCore --version 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0 -or $CoreVerOut -notmatch [Regex]::Escape($ExpectedVersion)) {
        throw "Installed maya-core.exe --version mismatch: got '$CoreVerOut', expected '$ExpectedVersion'"
    }
    if ($ModulesDir) {
        & $InstalledCore --module-check $ModulesDir
    } else {
        & $InstalledCore --module-check
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Installed maya-core.exe --module-check failed (exit $LASTEXITCODE)."
    }
    Write-Output "[smoke-win] --version and --module-check PASS ($CoreVerOut)"

    # 5. Timed Arc / GPU backend probe (requires explicit target: pack dir or 'cpu').
    $ProbeTarget = "cpu"
    $ActivePacksDir = if ($ReleaseDir) { Join-Path $ReleaseDir "packs" } else { Join-Path (Split-Path -Parent $InstalledCore) "packs" }
    if (Test-Path -LiteralPath $ActivePacksDir -PathType Container) {
        $SyclPack = Join-Path $ActivePacksDir "sycl"
        if (Test-Path -LiteralPath $SyclPack -PathType Container) {
            $ProbeTarget = $SyclPack
        } else {
            $FirstPack = Get-ChildItem -LiteralPath $ActivePacksDir -Directory | Select-Object -First 1
            if ($FirstPack) {
                $ProbeTarget = $FirstPack.FullName
            }
        }
    }
    if (-not $SkipGpuProbe) {
        Write-Output "[smoke-win] [5/8] Running Arc/GPU --backend-probe $ProbeTarget --json"
        $SwProbe = [System.Diagnostics.Stopwatch]::StartNew()
        $ProbeOut = (& $InstalledCore --backend-probe $ProbeTarget --json 2>&1) -join "`n"
        $ProbeRc = $LASTEXITCODE
        $SwProbe.Stop()
        if ($ProbeRc -ne 0) {
            throw "maya-core.exe --backend-probe failed (exit $ProbeRc): $ProbeOut"
        }
        Write-Output ("[smoke-win] --backend-probe PASS in {0:F2}s" -f $SwProbe.Elapsed.TotalSeconds)
    } else {
        Write-Output "[smoke-win] [5/8] Skipping GPU probe (-SkipGpuProbe)"
    }

    # 6. Offline Textual TUI import check (bundled runtime, zero network).
    Write-Output "[smoke-win] [6/8] Checking offline Textual TUI import"
    $BundledPy = Join-Path $InstallDir "runtime\python\python.exe"
    $AppDir = Join-Path $InstallDir "app"
    if (Test-Path -LiteralPath $BundledPy -PathType Leaf) {
        $TuiPy = $BundledPy
        $TuiDeps = Join-Path $InstallDir "runtime\python\Lib\site-packages\_tui_deps"
    } else {
        $TuiPy = $HostPy
        $TuiDeps = Join-Path $AppDir "_tui_deps"
    }
    $TuiCode = "import sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(1, sys.argv[2]); import textual, maya_app.tui; print('offline textual import OK:', getattr(textual, '__version__', 'unknown'))"
    & $TuiPy -B -I -X utf8 -c $TuiCode $AppDir $TuiDeps
    if ($LASTEXITCODE -ne 0) {
        throw "Offline Textual TUI import failed (exit $LASTEXITCODE)."
    }

    # 7. Optional 1-turn live chat via production server factory (port 0, zero :8080 use).
    if ($ModelPath) {
        Write-Output "[smoke-win] [7/8] Running optional 1-turn live chat against $ModelPath"
        if (-not (Test-Path -LiteralPath $ModelPath)) {
            throw "-ModelPath does not exist: $ModelPath"
        }
        $IsSycl = ($ProbeTarget -like "*\sycl")
        $ChatScript = @"
import json, os, sys, urllib.request
from pathlib import Path
app_dir, data_dir, core_bin, model_path, is_sycl = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], (sys.argv[5] == "1")
)
sys.path.insert(0, app_dir)
os.environ["MAYA_DATA_DIR"] = data_dir
from maya_app import paths as maya_paths
from maya_app.cli import create_unified_runtime_server
env_overrides = None
if is_sycl:
    from maya_app.runtime_parity import build_sycl_env
    env_overrides = build_sycl_env([0], base_env=os.environ)
srv, eng, _mcp, _spec = create_unified_runtime_server(
    core_path=Path(core_bin),
    opts={"model_path": str(Path(model_path)), "ctx_max": 32768},
    paths=maya_paths.resolve_paths(data_dir=data_dir),
    host="127.0.0.1",
    port=0,
    base_env=env_overrides,
    ready_timeout=180.0,
    auto_restart=False,
    enable_web_ui=False,
    env=env_overrides,
    production=True,
    require_existing_companions=False,
)
try:
    _, port = srv.start_background()
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=180) as mresp:
        assert mresp.status == 200, f"/v1/models HTTP {mresp.status}"
        models_payload = json.loads(mresp.read().decode("utf-8"))
    model_entries = models_payload.get("data") or []
    assert model_entries and model_entries[0].get("id"), f"Missing model_id in /v1/models: {models_payload}"
    model_id = str(model_entries[0]["id"])
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
        "max_tokens": 32,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        data = json.loads(resp.read().decode("utf-8"))
    content = (data["choices"][0]["message"].get("content") or "").strip()
    assert content, f"Empty chat completion: {data}"
    print(f"[smoke-win] live chat HTTP 200 (model={model_id}):", repr(content))
finally:
    try:
        srv.stop()
    finally:
        eng.close()
"@
        $ChatPy = Join-Path $ScratchDir "live_chat_smoke.py"
        [System.IO.File]::WriteAllText($ChatPy, $ChatScript, (New-Object System.Text.UTF8Encoding($false)))
        $SyclFlag = if ($IsSycl) { "1" } else { "0" }
        & $TuiPy -B -I -X utf8 $ChatPy $AppDir $InstallDir $InstalledCore $ModelPath $SyclFlag
        if ($LASTEXITCODE -ne 0) {
            throw "1-turn live chat failed (exit $LASTEXITCODE)."
        }
        Write-Output "[smoke-win] 1-turn live chat PASS"
    } else {
        Write-Output "[smoke-win] [7/8] Skipping optional 1-turn live chat (no -ModelPath supplied)"
    }

    # 8. Model-preserving uninstall check.
    Write-Output "[smoke-win] [8/8] Verifying model-preserving uninstall"
    $ModelsDir = Join-Path $InstallDir "models"
    New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
    $SentinelModel = Join-Path $ModelsDir "user-sentinel.gguf"
    [System.IO.File]::WriteAllText($SentinelModel, "MAYA-MODEL-SENTINEL-$ExpectedVersion`n", (New-Object System.Text.UTF8Encoding($false)))
    $SentinelHash = (Get-FileHash -LiteralPath $SentinelModel -Algorithm SHA256).Hash

    $UninstPs1 = Join-Path $InstallDir "uninstall.ps1"
    $UninsExe = Join-Path $InstallDir "unins000.exe"
    if (Test-Path -LiteralPath $UninsExe -PathType Leaf) {
        $UProc = Start-Process -FilePath $UninsExe -ArgumentList @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART") -Wait -PassThru
        if ($UProc.ExitCode -ne 0) {
            throw "unins000.exe silent uninstall failed (exit $($UProc.ExitCode))."
        }
    } elseif (Test-Path -LiteralPath $UninstPs1 -PathType Leaf) {
        & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $UninstPs1 -InstallDir $InstallDir -SkipPathUpdate
        if ($LASTEXITCODE -ne 0) {
            throw "uninstall.ps1 failed (exit $LASTEXITCODE)."
        }
    } else {
        throw "No uninstaller found under '$InstallDir'."
    }

    if (Test-Path -LiteralPath $ManifestPath) {
        throw "install_manifest.json still present after uninstall: $ManifestPath"
    }
    if (-not (Test-Path -LiteralPath $SentinelModel -PathType Leaf)) {
        throw "Uninstall deleted user model sentinel file: $SentinelModel"
    }
    $AfterHash = (Get-FileHash -LiteralPath $SentinelModel -Algorithm SHA256).Hash
    if ($AfterHash -ne $SentinelHash) {
        throw "Uninstall modified user model sentinel file: $SentinelModel"
    }
    if (-not $StartMenuExisted -and (Test-Path -LiteralPath $StartMenuMaya -PathType Container)) {
        $Leftovers = Get-ChildItem -LiteralPath $StartMenuMaya -Force -ErrorAction SilentlyContinue
        if (-not $Leftovers) {
            Remove-Item -LiteralPath $StartMenuMaya -Force -ErrorAction SilentlyContinue
        }
    }

    $SwTotal.Stop()
    Write-Output ("[smoke-win] PASS (all steps verified, user model preserved, elapsed={0:F1}s)" -f $SwTotal.Elapsed.TotalSeconds)
    exit 0
} finally {
    # Terminate any stray maya-core.exe launched from this smoke install directory.
    try {
        Get-Process -Name "maya-core" -ErrorAction SilentlyContinue | Where-Object {
            try { $_.Path -and $_.Path.StartsWith($ScratchDir, [System.StringComparison]::OrdinalIgnoreCase) } catch { $false }
        } | Stop-Process -Force -ErrorAction SilentlyContinue
    } catch {}
    if (-not $KeepScratch -and (Test-Path -LiteralPath $ScratchDir)) {
        Remove-Item -Recurse -Force -LiteralPath $ScratchDir -ErrorAction SilentlyContinue
    }
}
