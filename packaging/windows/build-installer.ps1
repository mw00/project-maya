# SPDX-License-Identifier: MIT
# Build script for the Windows per-user MayaEngine v2.0.0 installer package (P0-D1).
[CmdletBinding()]
param(
    [string]$RepoRoot = "",
    [string]$OutDir = "",
    [string]$EngineBin = "",
    [string]$PackDir = "",
    [string]$RuntimeDir = "",
    [string]$SignedBundle = "",
    [string]$PythonExe = "",
    [string]$SignTool = "",
    [string]$CertThumbprint = "",
    [string]$CertFile = "",
    [string]$TimestampUrl = "http://timestamp.digicert.com",
    [string]$TestPublicKeyHex = "",
    [switch]$AllowTestPublicKey,
    [switch]$RequireInstaller,
    [switch]$RequireSignedOutput,
    [switch]$AllowDevUnsigned
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $RepoRoot) {
    $RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
}
if (-not $OutDir) {
    $OutDir = Join-Path $ScriptDir "dist"
}

function Test-PinnedPython64 {
    param([string]$Exe, [switch]$RequireGuiDeps)
    if (-not $Exe -or -not (Test-Path $Exe)) { return $false }
    $code = if ($RequireGuiDeps) {
        "import sys, tkinter; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)"
    } else {
        "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)"
    }
    & $Exe -I -X utf8 -c $code 2>$null
    return ($LASTEXITCODE -eq 0)
}

$BuildPy = ""
if ($RuntimeDir -and (Test-Path (Join-Path $RuntimeDir "python\python.exe"))) {
    $cand = (Resolve-Path (Join-Path $RuntimeDir "python\python.exe")).Path
    if (-not (Test-PinnedPython64 -Exe $cand -RequireGuiDeps:$RequireInstaller)) {
        throw "Bundled runtime interpreter at '$cand' failed 64-bit Python 3.10+ / GUI dependency check."
    }
    $BuildPy = $cand
} elseif ($PythonExe) {
    if (-not (Test-PinnedPython64 -Exe $PythonExe -RequireGuiDeps:$RequireInstaller)) {
        throw "Specified -PythonExe '$PythonExe' failed 64-bit Python 3.10+ / GUI dependency check."
    }
    $BuildPy = (Resolve-Path $PythonExe).Path
} else {
    $cmdPy = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmdPy -and $cmdPy.Source -notlike "*WindowsApps*" -and (Test-PinnedPython64 -Exe $cmdPy.Source -RequireGuiDeps:$RequireInstaller)) {
        $BuildPy = $cmdPy.Source
    }
}
if (-not $BuildPy) {
    throw "A verified 64-bit Python 3.10+ interpreter (with tkinter when -RequireInstaller is set) is required."
}
if ($RequireInstaller -and (-not $RuntimeDir -or -not (Test-Path (Join-Path $RuntimeDir "python\python.exe")) -or -not (Test-Path (Join-Path $RuntimeDir "python\pythonw.exe")))) {
    throw "-RequireInstaller requires a pinned 64-bit bundled Python runtime with python.exe and pythonw.exe under -RuntimeDir."
}
if ($RuntimeDir -and (Test-Path (Join-Path $RuntimeDir "python\python.exe")) -and (-not (Test-Path (Join-Path $RuntimeDir "python\pythonw.exe")))) {
    throw "Bundled runtime under '$RuntimeDir' is missing required pythonw.exe."
}

if ($AllowTestPublicKey -and ($RequireSignedOutput -or $RequireInstaller)) {
    throw "-AllowTestPublicKey cannot be combined with -RequireInstaller or -RequireSignedOutput."
}
if ($EngineBin -and -not $AllowDevUnsigned) {
    throw "Refusing to stage unsigned -EngineBin in production build. Supply a cryptographically signed -SignedBundle or pass -AllowDevUnsigned for development only."
}
if ($RequireInstaller -and (-not $SignedBundle -or -not (Test-Path $SignedBundle))) {
    throw "-RequireInstaller requires a verified -SignedBundle release-bundle.zip."
}
if ($RequireSignedOutput -and -not $SignTool) {
    throw "-RequireSignedOutput requires -SignTool to Authenticode-sign the compiled installer executable."
}

$StageDir = Join-Path $OutDir "stage"
if (Test-Path $StageDir) {
    Remove-Item -Recurse -Force $StageDir
}
New-Item -ItemType Directory -Force -Path (Join-Path $StageDir "app") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $StageDir "bin") | Out-Null

# Copy maya_app package cleanly (including packaged model manifests, web UI, fonts, icons, and notices)
$SrcMayaApp = Join-Path $RepoRoot "maya_app"
$DstMayaApp = Join-Path $StageDir "app\maya_app"
Copy-Item -Recurse -Force $SrcMayaApp $DstMayaApp
Get-ChildItem -Path $DstMayaApp -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Path $DstMayaApp -Recurse -File -Include "*.pyc","*.pyo","*.spec" | Remove-Item -Force -ErrorAction SilentlyContinue

# Verify packaged resources exist inside staged app before building installer (P1-D3)
& $BuildPy -I -X utf8 -c "import sys; sys.path.insert(0, sys.argv[1]); from maya_app.resources import verify_installed_resources; ok, missing = verify_installed_resources(); assert ok, f'missing resources: {missing}'" (Join-Path $StageDir "app")
if ($LASTEXITCODE -ne 0) {
    throw "Staged maya_app resource verification failed."
}

Copy-Item -Force (Join-Path $ScriptDir "launcher.pyw") (Join-Path $StageDir "launcher.pyw")
Copy-Item -Force (Join-Path $ScriptDir "uninstall.ps1") (Join-Path $StageDir "uninstall.ps1")
Copy-Item -Force (Join-Path $ScriptDir "install-per-user.ps1") (Join-Path $StageDir "install-per-user.ps1")
Copy-Item -Force (Join-Path $ScriptDir "install-per-user.ps1") (Join-Path $OutDir "install-per-user.ps1")

$RequiredLicences = @(
    @{ Src = "LICENSE"; Dst = "LICENSE" },
    @{ Src = "LICENSES.md"; Dst = "LICENSES.md" },
    @{ Src = "NOTICE"; Dst = "NOTICE" },
    @{ Src = "TRADEMARKS.md"; Dst = "TRADEMARKS.md" },
    @{ Src = "maya-core\LICENSE"; Dst = "LICENSE.maya-core" }
)
foreach ($lic in $RequiredLicences) {
    $srcPath = Join-Path $RepoRoot $lic.Src
    if (-not (Test-Path -LiteralPath $srcPath -PathType Leaf)) {
        throw "Required licence/notice file missing: '$srcPath'."
    }
    $licItem = Get-Item -LiteralPath $srcPath -Force
    if ($licItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
        throw "Refusing reparse-point/symlink licence/notice file: '$srcPath'."
    }
    if ($licItem.Length -le 0) {
        throw "Required licence/notice file is empty: '$srcPath'."
    }
    Copy-Item -Force -LiteralPath $srcPath -Destination (Join-Path $StageDir $lic.Dst)
}

if ($RuntimeDir -and (Test-Path $RuntimeDir)) {
    Copy-Item -Recurse -Force $RuntimeDir (Join-Path $StageDir "runtime")
    $TuiLib = Join-Path $StageDir "runtime\python\Lib\site-packages"
    New-Item -ItemType Directory -Force -Path $TuiLib | Out-Null
} else {
    $TuiLib = Join-Path $StageDir "app"
}
& $BuildPy -B -I -X utf8 (Join-Path $SrcMayaApp "tui\__init__.py") --vendor (Join-Path $TuiLib "_tui_deps")
if ($LASTEXITCODE -ne 0) { throw "Offline terminal dependencies could not be staged." }


if ($SignedBundle -and (Test-Path $SignedBundle)) {
    # Verify signed bundle via the production InstallManager.verify_bundle verifier
    # targeting windows-x86_64 BEFORE staging (P0-D1 / P0-05 / P1-S4).
    # Write to a private temp script to avoid Windows PowerShell 5.1 native -c quote stripping.
    $VerifyCode = @'
import sys, tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from maya_app.install.manager import InstallManager
from maya_app.install.repo_identity import get_trusted_public_keys

bundle_path = Path(sys.argv[2])
test_key_hex = sys.argv[3].strip() if len(sys.argv) > 3 else ""
allow_test_key = (sys.argv[4] == "1") if len(sys.argv) > 4 else False
keys = [bytes.fromhex(test_key_hex)] if (test_key_hex and allow_test_key) else get_trusted_public_keys()

with tempfile.TemporaryDirectory() as td:
    mgr = InstallManager(
        Path(td),
        public_key=keys,
        production=True,
        expected_platform="windows-x86_64",
        force_pure_python_crypto=True,
    )
    res = mgr.verify_bundle(bundle_path, public_key=keys)
    assert res.get("ok") is True and res.get("platform") == "windows-x86_64"
'@
    $VerifyPy = Join-Path $OutDir ".verify_bundle_tmp.py"
    [System.IO.File]::WriteAllText($VerifyPy, $VerifyCode, (New-Object System.Text.UTF8Encoding($false)))
    $AllowKeyFlag = if ($AllowTestPublicKey) { "1" } else { "0" }
    try {
        & $BuildPy -I -X utf8 $VerifyPy (Join-Path $StageDir "app") (Resolve-Path $SignedBundle).Path $TestPublicKeyHex $AllowKeyFlag
        if ($LASTEXITCODE -ne 0) {
            throw "Signed bundle preflight/verification failed for '$SignedBundle'."
        }
    } finally {
        if (Test-Path -LiteralPath $VerifyPy) { Remove-Item -Force -ErrorAction SilentlyContinue $VerifyPy }
    }
    Copy-Item -Force $SignedBundle (Join-Path $StageDir "release-bundle.zip")
}

# Stage isolated UTF-8 launchers bin\maya.cmd and bin\maya-gui.cmd (never inherit untrusted PYTHONPATH/CWD)
$MayaCmdStage = @"
@echo off
setlocal
chcp 65001 >nul 2>nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined MAYA_DATA_DIR set "MAYA_DATA_DIR=%LOCALAPPDATA%\MayaEngine"
set "MAYA_APP_DIR=%~dp0..\app"
if exist "%~dp0..\runtime\python\python.exe" (
  "%~dp0..\runtime\python\python.exe" -I -X utf8 -c "import os, sys; sys.path.insert(0, os.environ['MAYA_APP_DIR']); sys.path.insert(1, os.path.join(sys.path[0], '..', 'runtime', 'python', 'Lib', 'site-packages', '_tui_deps')); from maya_app.launch import main; sys.exit(main(sys.argv[1:]))" %*
) else (
  py -3 -I -X utf8 -c "import os, sys; sys.path.insert(0, os.environ['MAYA_APP_DIR']); sys.path.insert(1, os.path.join(sys.path[0], '_tui_deps')); from maya_app.launch import main; sys.exit(main(sys.argv[1:]))" %*
)
set "RC=%errorlevel%"
endlocal & exit /b %RC%
"@
[System.IO.File]::WriteAllText((Join-Path $StageDir "bin\maya.cmd"), $MayaCmdStage, (New-Object System.Text.UTF8Encoding($false)))

$MayaGuiCmdStage = @"
@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined MAYA_DATA_DIR set "MAYA_DATA_DIR=%LOCALAPPDATA%\MayaEngine"
if exist "%~dp0..\runtime\python\pythonw.exe" (
  "%~dp0..\runtime\python\pythonw.exe" -I -X utf8 "%~dp0..\launcher.pyw" --data-dir "%MAYA_DATA_DIR%" %*
) else (
  pyw -3 -I -X utf8 "%~dp0..\launcher.pyw" --data-dir "%MAYA_DATA_DIR%" %*
)
set "RC=%errorlevel%"
endlocal & exit /b %RC%
"@
[System.IO.File]::WriteAllText((Join-Path $StageDir "bin\maya-gui.cmd"), $MayaGuiCmdStage, (New-Object System.Text.UTF8Encoding($false)))

if ($EngineBin -and $AllowDevUnsigned -and (Test-Path $EngineBin)) {
    $RelDir = Join-Path $StageDir "dev-release"
    New-Item -ItemType Directory -Force -Path $RelDir | Out-Null
    Copy-Item -Force $EngineBin (Join-Path $RelDir "maya-core.exe")
    if ($PackDir -and (Test-Path $PackDir)) {
        $PackName = Split-Path -Leaf $PackDir
        $DstPack = Join-Path $RelDir "packs\$PackName"
        New-Item -ItemType Directory -Force -Path $DstPack | Out-Null
        Copy-Item -Recurse -Force (Join-Path $PackDir "*") $DstPack
    }
}

# Compile Inno Setup installer if ISCC.exe is installed; verify Authenticode signature when required.
$Iscc = Get-Command iscc.exe -ErrorAction SilentlyContinue
if (-not $Iscc) {
    $DefaultIscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
    if (Test-Path $DefaultIscc) {
        $Iscc = $DefaultIscc
    }
} else {
    $Iscc = $Iscc.Source
}

if ($Iscc) {
    $IsccDir = Split-Path -Parent $Iscc
    $RequiredIsl = @(
        "Default.isl",
        "Languages\BrazilianPortuguese.isl",
        "Languages\ChineseSimplified.isl",
        "Languages\Japanese.isl",
        "Languages\Spanish.isl",
        "Languages\German.isl"
    )
    foreach ($isl in $RequiredIsl) {
        $islPath = Join-Path $IsccDir $isl
        if (-not (Test-Path -LiteralPath $islPath)) {
            throw "Required Inno Setup language file missing: '$islPath'."
        }
    }
    Copy-Item -Force (Join-Path $ScriptDir "MayaEngine.iss") (Join-Path $OutDir "MayaEngine.iss")
    $IsccArgs = @()
    if ($AllowDevUnsigned) {
        $IsccArgs += "/DALLOW_DEV_UNSIGNED=1"
    }
    $IsccArgs += (Join-Path $OutDir "MayaEngine.iss")
    & $Iscc @IsccArgs
    if ($LASTEXITCODE -ne 0) {
        throw "ISCC.exe failed with exit code $LASTEXITCODE"
    }
    $BuiltExe = Join-Path $OutDir "dist\MayaEngine-Setup-2.0.4-win-x64.exe"
    if (-not (Test-Path $BuiltExe)) {
        throw "Expected compiled installer executable missing at '$BuiltExe'."
    }
    if ($SignTool) {
        $SignArgs = @("sign", "/fd", "SHA256")
        if ($CertThumbprint) {
            $SignArgs += @("/sha1", $CertThumbprint)
        } elseif ($CertFile) {
            $SignArgs += @("/f", $CertFile)
        } else {
            $SignArgs += "/a"
        }
        if ($TimestampUrl) {
            $SignArgs += @("/tr", $TimestampUrl, "/td", "SHA256")
        }
        $SignArgs += $BuiltExe
        & $SignTool @SignArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Authenticode signing via '$SignTool' failed with exit code $LASTEXITCODE"
        }
    }
    if ($RequireSignedOutput -or $RequireInstaller) {
        $sig = Get-AuthenticodeSignature -FilePath $BuiltExe
        if ($sig.Status -ne "Valid") {
            throw "Compiled installer '$BuiltExe' Authenticode signature check failed (status: $($sig.Status))."
        }
    }
    Write-Output "Built Inno Setup installer in $OutDir"
} else {
    if ($RequireInstaller -or $RequireSignedOutput) {
        throw "ISCC.exe is required when -RequireInstaller or -RequireSignedOutput is set, but Inno Setup 6 was not found."
    }
    Write-Output "Staged per-user Windows installer bundle in $OutDir (Inno Setup ISCC.exe not present; install-per-user.ps1 ready)."
}
exit 0
