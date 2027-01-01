# SPDX-License-Identifier: MIT
# Per-user zero-terminal Windows installer for MayaEngine v2.0.0 (P0-D1 / R3-02 / R3-14).
[CmdletBinding()]
param(
    [string]$PayloadDir = "",
    [string]$InstallDir = "",
    [string]$DataDir = "",
    [string]$StartMenuDir = "",
    [string]$DesktopDir = "",
    [switch]$CreateDesktopShortcut,
    [switch]$SkipShortcuts,
    [switch]$SkipPathUpdate,
    [switch]$RequireGuiDeps,
    [switch]$SkipNativeProbe,
    [string]$PythonExe = "",
    [string]$PriorDistributionHashesPath = "",
    [string]$ErrorLogPath = ""
)

$ErrorActionPreference = "Stop"
$RollbackStatus = "not started"
try {
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONDONTWRITEBYTECODE = "1"

$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $PayloadDir) {
    $PayloadDir = Join-Path $ScriptRoot "stage"
}
if (-not (Test-Path -LiteralPath (Join-Path $PayloadDir "app\maya_app"))) {
    throw "Installer payload missing app\maya_app under '$PayloadDir'."
}

if (-not $InstallDir) {
    $InstallDir = Join-Path $env:LOCALAPPDATA "MayaEngine"
}
if (-not $DataDir) {
    $DataDir = $InstallDir
}
if (-not $StartMenuDir) {
    $StartMenuDir = Join-Path ([Environment]::GetFolderPath("Programs")) "MayaEngine"
}
if (-not $DesktopDir) {
    $DesktopDir = [Environment]::GetFolderPath("Desktop")
}

function Test-IsReparsePoint {
    param([string]$PathToCheck)
    if (-not $PathToCheck -or -not (Test-Path -LiteralPath $PathToCheck)) { return $false }
    $item = Get-Item -LiteralPath $PathToCheck -Force -ErrorAction SilentlyContinue
    if (-not $item) { return $false }
    return (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
}

function Assert-PathSafeNoReparse {
    param([string]$TargetPath)
    if (-not $TargetPath) {
        throw "Empty target path is not allowed."
    }
    $full = [System.IO.Path]::GetFullPath($TargetPath)
    $root = [System.IO.Path]::GetPathRoot($full)
    $cur = $full
    while ($cur -and $cur -ne $root) {
        if (Test-IsReparsePoint $cur) {
            throw "Refusing to operate through reparse point/junction: '$cur'"
        }
        $cur = Split-Path -Parent $cur
    }
}

function Get-FileSha256Hex {
    param([string]$FilePath)
    return (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Normalize-WinPath {
    param([string]$RawPath)
    if (-not $RawPath) { return "" }
    try {
        $full = [System.IO.Path]::GetFullPath($RawPath)
        $root = [System.IO.Path]::GetPathRoot($full)
        if ($full.Equals($root, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $full
        }
        return $full.TrimEnd('\', '/')
    } catch {
        return $RawPath.TrimEnd('\', '/')
    }
}

function Normalize-ArgPath {
    param([string]$RawPath)
    # Normalize non-root trailing backslashes before native command-line quoting so \" cannot escape closing quotes!
    return (Normalize-WinPath $RawPath)
}

function Ensure-DirectoryLiteral {
    param([string]$DirPath)
    if (-not $DirPath) { return }
    [void][System.IO.Directory]::CreateDirectory($DirPath)
}

if (-not ("MayaDirSync" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

public static class MayaDirSync {
    private const uint GENERIC_WRITE = 0x40000000;
    private const uint FILE_LIST_DIRECTORY = 0x0001;
    private const uint FILE_WRITE_ATTRIBUTES = 0x0100;
    private const uint FILE_SHARE_READ = 0x00000001;
    private const uint FILE_SHARE_WRITE = 0x00000002;
    private const uint FILE_SHARE_DELETE = 0x00000004;
    private const uint OPEN_EXISTING = 3;
    private const uint FILE_FLAG_BACKUP_SEMANTICS = 0x02000000;
    private static readonly IntPtr INVALID_HANDLE_VALUE = new IntPtr(-1);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateFileW(
        string lpFileName, uint dwDesiredAccess, uint dwShareMode, IntPtr lpSecurityAttributes,
        uint dwCreationDisposition, uint dwFlagsAndAttributes, IntPtr hTemplateFile);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool FlushFileBuffers(IntPtr hFile);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CloseHandle(IntPtr hObject);

    private static bool IsUnsupportedFs(int err) {
        // N08: Genuine unsupported-filesystem errors ONLY (NEVER error 5 ERROR_ACCESS_DENIED!).
        return err == 1 || err == 50 || err == 87;
    }

    public static bool SyncDirectory(string dirPath) {
        uint share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        IntPtr h = CreateFileW(dirPath, GENERIC_WRITE, share, IntPtr.Zero, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, IntPtr.Zero);
        if (h == INVALID_HANDLE_VALUE) {
            int err = Marshal.GetLastWin32Error();
            if (err == 5) {
                h = CreateFileW(dirPath, FILE_LIST_DIRECTORY | FILE_WRITE_ATTRIBUTES, share, IntPtr.Zero, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, IntPtr.Zero);
                if (h == INVALID_HANDLE_VALUE) {
                    int err2 = Marshal.GetLastWin32Error();
                    if (IsUnsupportedFs(err2)) return false;
                    throw new Win32Exception(err2);
                }
            } else if (IsUnsupportedFs(err)) {
                return false;
            } else {
                throw new Win32Exception(err);
            }
        }
        try {
            if (!FlushFileBuffers(h)) {
                int ferr = Marshal.GetLastWin32Error();
                if (IsUnsupportedFs(ferr)) return false;
                throw new Win32Exception(ferr);
            }
            return true;
        } finally {
            CloseHandle(h);
        }
    }
}
"@ -ErrorAction Stop
}

function Invoke-SyncDirectory {
    param([string]$DirPath)
    if ($DirPath -and (Test-Path -LiteralPath $DirPath)) {
        $okSync = [MayaDirSync]::SyncDirectory($DirPath)
        if (-not $okSync) {
            Write-Warning "Directory flush unsupported on filesystem for '$DirPath' (explicit fallback)."
        }
    }
}

function Acquire-SharedByteLock {
    param([string]$LockPath, [int]$TimeoutSeconds = 30)
    if (Test-IsReparsePoint $LockPath) {
        throw "Refusing reparse-point lock file: '$LockPath'"
    }
    $par = Split-Path -Parent $LockPath
    Ensure-DirectoryLiteral $par
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ($true) {
        $fs = $null
        try {
            if (Test-IsReparsePoint $LockPath) {
                throw "Refusing reparse-point lock file: '$LockPath'"
            }
            $fs = [System.IO.File]::Open(
                $LockPath,
                [System.IO.FileMode]::OpenOrCreate,
                [System.IO.FileAccess]::ReadWrite,
                [System.IO.FileShare]::ReadWrite
            )
            if ($fs.Length -eq 0) {
                $fs.WriteByte(0)
                $fs.Flush()
            }
            $fs.Lock(0, 1)
            return $fs
        } catch [System.IO.IOException] {
            if ($null -ne $fs) {
                try { $fs.Dispose() } catch {}
            }
            if ([DateTime]::UtcNow -ge $deadline) {
                throw "Timed out waiting for exclusive lock at '$LockPath'."
            }
            Start-Sleep -Milliseconds 50
        } catch {
            if ($null -ne $fs) {
                try { $fs.Dispose() } catch {}
            }
            throw
        }
    }
}

function Release-SharedByteLock {
    param($LockStream)
    if ($null -ne $LockStream) {
        try { $LockStream.Unlock(0, 1) } catch {}
        try { $LockStream.Close() } catch {}
        try { $LockStream.Dispose() } catch {}
    }
}

function Write-DurableTextFile {
    param([string]$Path, [string]$Text)
    $parent = Split-Path -Parent $Path
    Ensure-DirectoryLiteral $parent
    $tmp = Join-Path $parent (".tmp_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 12))
    $bytes = (New-Object System.Text.UTF8Encoding($false)).GetBytes($Text)
    $fs = [System.IO.File]::Open($tmp, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    try {
        $fs.Write($bytes, 0, $bytes.Length)
        $fs.Flush($true)
    } finally {
        $fs.Dispose()
    }
    if (Test-Path -LiteralPath $Path) {
        [System.IO.File]::Replace($tmp, $Path, [NullString]::Value)
    } else {
        [System.IO.File]::Move($tmp, $Path)
    }
    Invoke-SyncDirectory $parent
}

function Copy-FileToPrivateTemp {
    param([string]$SrcPath, [string]$TmpPath)
    $srcStream = [System.IO.File]::Open($SrcPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        $dstStream = [System.IO.File]::Open($TmpPath, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        try {
            $srcStream.CopyTo($dstStream)
            $dstStream.Flush($true)
        } finally {
            $dstStream.Dispose()
        }
    } finally {
        $srcStream.Dispose()
    }
}

function Copy-FileNoReplace {
    param([string]$SrcPath, [string]$DstPath, [scriptblock]$OnPublished = $null)
    # A30: Copy+flush to a PRIVATE sibling FIRST, then publish atomically without replacement via File.Move!
    # Mark mutation IMMEDIATELY via OnPublished BEFORE parent directory sync!
    $dstParent = Split-Path -Parent $DstPath
    Ensure-DirectoryLiteral $dstParent
    $tmp = Join-Path $dstParent (".stage_new_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 12))
    $moved = $false
    try {
        Copy-FileToPrivateTemp -SrcPath $SrcPath -TmpPath $tmp
        [System.IO.File]::Move($tmp, $DstPath)
        $moved = $true
        if ($null -ne $OnPublished) { & $OnPublished }
        Invoke-SyncDirectory $dstParent
    } finally {
        if ((-not $moved) -and (Test-Path -LiteralPath $tmp)) {
            Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $tmp
        }
    }
}

function Replace-FileVerified {
    param(
        [string]$SrcPath,
        [string]$DstPath,
        [string]$ExpectedCurrentSha256 = "",
        [string]$PlannedSha256 = "",
        [scriptblock]$OnReplaced = $null
    )
    # A30: Reversible side-move + exact moved-bytes hash verification on BOTH upgrade AND rollback!
    # Never blindly overwrites a live file edited after backup/ledger write.
    $dstParent = Split-Path -Parent $DstPath
    $tmp = Join-Path $dstParent (".stage_rep_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 12))
    $disp = Join-Path $dstParent (".disp_rep_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 12))
    $replaced = $false
    $movedAside = $false
    try {
        Copy-FileToPrivateTemp -SrcPath $SrcPath -TmpPath $tmp
        if ($PlannedSha256 -and ((Get-FileSha256Hex $tmp) -ne $PlannedSha256)) {
            throw "Staged replacement digest mismatch for '$DstPath'."
        }
        if ($ExpectedCurrentSha256) {
            if (-not (Test-Path -LiteralPath $DstPath) -or (Test-IsReparsePoint $DstPath)) {
                throw "Authorized file '$DstPath' disappeared or became reparse point before side-move."
            }
            [System.IO.File]::Move($DstPath, $disp)
            $movedAside = $true
            $movedSha = Get-FileSha256Hex $disp
            if ($movedSha -ne $ExpectedCurrentSha256) {
                # External edit saved after backup/ledger write! Restore moved file without replacement and abort!
                try {
                    [System.IO.File]::Move($disp, $DstPath)
                    $movedAside = $false
                    Invoke-SyncDirectory $dstParent
                } catch {
                    throw "Refusing to overwrite concurrently modified file '$DstPath' (moved copy preserved at '$disp'; restore failed: $($_.Exception.Message))."
                }
                throw "CONCURRENT_EDIT: Refusing to overwrite file '$DstPath' modified after preflight/ledger write (moved digest $movedSha != expected $ExpectedCurrentSha256); edit restored."
            }
            [System.IO.File]::Move($tmp, $DstPath)
            $replaced = $true
            if ($null -ne $OnReplaced) { & $OnReplaced }
            Invoke-SyncDirectory $dstParent
            if ($PlannedSha256 -and ((Get-FileSha256Hex $DstPath) -ne $PlannedSha256)) {
                throw "Observed bytes for replaced '$DstPath' differ from planned digest."
            }
            Remove-Item -Force -LiteralPath $disp
            $movedAside = $false
            Invoke-SyncDirectory $dstParent
        } else {
            [System.IO.File]::Replace($tmp, $DstPath, [NullString]::Value)
            $replaced = $true
            if ($null -ne $OnReplaced) { & $OnReplaced }
            Invoke-SyncDirectory $dstParent
        }
    } catch {
        if ((-not $replaced) -and $movedAside -and (Test-Path -LiteralPath $disp) -and (-not (Test-Path -LiteralPath $DstPath))) {
            try {
                [System.IO.File]::Move($disp, $DstPath)
                $movedAside = $false
                try { Invoke-SyncDirectory $dstParent } catch {}
            } catch {}
        }
        throw
    } finally {
        if ((-not $replaced) -and (Test-Path -LiteralPath $tmp)) {
            Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $tmp
        }
        if ($replaced -and $movedAside -and (Test-Path -LiteralPath $disp)) {
            Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $disp
        }
    }
}

function Remove-NewFileVerified {
    param(
        [string]$DstPath,
        [string]$PlannedSha256,
        [string]$Label = "newly created file"
    )
    # A30 / N27: Side-move the exact live occupant aside BEFORE hashing and deleting so a concurrent
    # save between hash and delete can NEVER be lost! Track $livePath IMMEDIATELY after each successful
    # move and handle directory flush / digest read errors separately from move failures so RetainedPath
    # ALWAYS names the exact current existing path containing the retained bytes.
    $dstParent = Split-Path -Parent $DstPath
    $disp = Join-Path $dstParent (".disp_rm_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 12))
    $livePath = $DstPath
    try {
        [System.IO.File]::Move($DstPath, $disp)
        $livePath = $disp
    } catch {
        $keptNow = if (Test-Path -LiteralPath $DstPath) { $DstPath } else { "" }
        return @{
            Removed = $false
            RetainedPath = $keptNow
            Message = "Failed side-moving $Label '$DstPath' during rollback (retained path '$keptNow'): $($_.Exception.Message)"
        }
    }

    # Helper inline restore attempt for first-flush or digest-read errors (never overwrites a later occupant).
    $attemptRestoreAfterErr = {
        param([string]$StageMsg, [string]$ErrMsg, [string]$CurrentPath)
        $curPath = $CurrentPath
        try {
            [System.IO.File]::Move($disp, $DstPath)
            $curPath = $DstPath
        } catch {
            return @{
                Removed = $false
                RetainedPath = $curPath
                Message = "$StageMsg for $Label '$DstPath' ($ErrMsg); file retained at '$curPath' (restore failed: $($_.Exception.Message))."
            }
        }
        try {
            Invoke-SyncDirectory $dstParent
        } catch {
            return @{
                Removed = $false
                RetainedPath = $curPath
                Message = "$StageMsg for $Label '$DstPath' ($ErrMsg); file restored and retained at '$curPath' (post-restore directory flush failed: $($_.Exception.Message))."
            }
        }
        return @{
            Removed = $false
            RetainedPath = $curPath
            Message = "$StageMsg for $Label '$DstPath' ($ErrMsg); file restored and retained at '$curPath'."
        }
    }

    try {
        Invoke-SyncDirectory $dstParent
    } catch {
        return (& $attemptRestoreAfterErr "Rollback directory flush failed" $_.Exception.Message $livePath)
    }

    $movedSha = ""
    try {
        $movedSha = Get-FileSha256Hex $disp
    } catch {
        return (& $attemptRestoreAfterErr "Rollback digest read failed" $_.Exception.Message $livePath)
    }

    if ($movedSha -ne $PlannedSha256) {
        try {
            [System.IO.File]::Move($disp, $DstPath)
            $livePath = $DstPath
        } catch {
            return @{
                Removed = $false
                RetainedPath = $livePath
                Message = "Preserving modified $Label '$DstPath' during rollback at retained path '$livePath' (later occupant at '$DstPath' left untouched: $($_.Exception.Message))."
            }
        }
        try {
            Invoke-SyncDirectory $dstParent
        } catch {
            return @{
                Removed = $false
                RetainedPath = $livePath
                Message = "Preserving modified $Label '$DstPath' during rollback (moved digest $movedSha != planned $PlannedSha256); edit restored and retained at '$livePath' (post-restore directory flush failed: $($_.Exception.Message))."
            }
        }
        return @{
            Removed = $false
            RetainedPath = $livePath
            Message = "Preserving modified $Label '$DstPath' during rollback (moved digest $movedSha != planned $PlannedSha256); edit restored at '$livePath'."
        }
    }

    try {
        Remove-Item -Force -LiteralPath $disp
    } catch {
        $keptDisp = if (Test-Path -LiteralPath $disp) { $disp } else { "" }
        return @{
            Removed = $false
            RetainedPath = $keptDisp
            Message = "Failed removing verified $Label '$DstPath' during rollback (retained path '$keptDisp'): $($_.Exception.Message)"
        }
    }
    try {
        Invoke-SyncDirectory $dstParent
    } catch {
        return @{
            Removed = $false
            RetainedPath = ""
            Message = "Removed $Label '$DstPath' during rollback, but directory flush failed: $($_.Exception.Message)"
        }
    }
    return @{ Removed = $true; RetainedPath = ""; Message = "" }
}

function Resolve-PythonRuntime {
    param([string]$ExplicitExe, [string]$PayloadRoot, [string]$InstRoot, [switch]$CheckGui)
    function Test-ValidPy {
        param([string]$Exe)
        if (-not $Exe -or -not (Test-Path -LiteralPath $Exe)) { return $false }
        if (Test-IsReparsePoint $Exe) { return $false }
        $expr = if ($CheckGui) {
            "import sys, tkinter; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)"
        } else {
            "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)"
        }
        & $Exe -B -I -X utf8 -c $expr 2>$null
        return ($LASTEXITCODE -eq 0)
    }
    if ($ExplicitExe) {
        if (-not (Test-ValidPy $ExplicitExe)) {
            throw "Specified -PythonExe '$ExplicitExe' is not a valid 64-bit Python 3.10+ interpreter."
        }
        return (Resolve-Path -LiteralPath $ExplicitExe).Path
    }
    $bundledPayload = Join-Path $PayloadRoot "runtime\python\python.exe"
    if (Test-ValidPy $bundledPayload) {
        return (Resolve-Path -LiteralPath $bundledPayload).Path
    }
    $bundledInst = Join-Path $InstRoot "runtime\python\python.exe"
    if (Test-ValidPy $bundledInst) {
        return (Resolve-Path -LiteralPath $bundledInst).Path
    }
    $cmdPy = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmdPy -and $cmdPy.Source -notlike "*WindowsApps*" -and (Test-ValidPy $cmdPy.Source)) {
        return $cmdPy.Source
    }
    foreach ($ver in @("313", "312", "311", "310")) {
        $cand = Join-Path $env:LOCALAPPDATA "Programs\Python\Python$ver\python.exe"
        if (Test-ValidPy $cand) {
            return $cand
        }
    }
    throw "64-bit Python 3.10+ runtime not found (bundle a runtime under runtime\python\ or install Python 3.12)."
}

$InstallDir = Normalize-ArgPath $InstallDir
$DataDir = Normalize-ArgPath $DataDir
$StartMenuDir = Normalize-ArgPath $StartMenuDir
if ($DesktopDir) { $DesktopDir = Normalize-ArgPath $DesktopDir }
Assert-PathSafeNoReparse $InstallDir
Assert-PathSafeNoReparse $DataDir
Ensure-DirectoryLiteral $InstallDir

# A30: Serialize ALL prefix updates under a stable prefix lock (.prefix.lock)!
$PrefixLockPath = Join-Path $InstallDir ".prefix.lock"
$PrefixLockStream = Acquire-SharedByteLock -LockPath $PrefixLockPath -TimeoutSeconds 30

try {

$AppDest = Join-Path $InstallDir "app"
$BinDest = Join-Path $InstallDir "bin"
$RuntimeDest = Join-Path $InstallDir "runtime"
$LauncherDest = Join-Path $InstallDir "launcher.pyw"
$UninstallDest = Join-Path $InstallDir "uninstall.ps1"
$ManifestDest = Join-Path $InstallDir "install_manifest.json"
$ActiveReleasePath = Join-Path $DataDir "active_release.json"

# A30: Include install_manifest.json itself in preflight verification!
$PreflightManifestSha = "ABSENT"
if (Test-Path -LiteralPath $ManifestDest) {
    Assert-PathSafeNoReparse $ManifestDest
    $PreflightManifestSha = Get-FileSha256Hex $ManifestDest
}

# Load verified prior ownership ledger BEFORE modifying any live files (A03 / A30 / R3-02 / R3-14).
$PriorOwnedHashes = @{}
$PriorShortcutHashes = @{}
$PriorShortcutPaths = @{}
$PriorPathEntry = ""
$HadPriorManifest = $false
$IsLegacyBaseMigration = $false
$LegacyOwnedRelSet = @{}
if (Test-Path -LiteralPath $ManifestDest) {
    Assert-PathSafeNoReparse $ManifestDest
    try {
        $priorDoc = Get-Content -Raw -Encoding UTF8 -LiteralPath $ManifestDest | ConvertFrom-Json
        if ($priorDoc -and $priorDoc.owned_file_hashes) {
            foreach ($prop in $priorDoc.owned_file_hashes.PSObject.Properties) {
                $rk = ([string]$prop.Name).Replace('/', '\').TrimStart('\').ToLowerInvariant()
                $rv = ([string]$prop.Value).Trim().ToLowerInvariant()
                if ($rk -and ($rv -match '^[0-9a-f]{64}$')) {
                    $PriorOwnedHashes[$rk] = $rv
                }
            }
            $HadPriorManifest = ($PriorOwnedHashes.Count -gt 0)
        } elseif ($priorDoc -and $priorDoc.schema -and ([int]$priorDoc.schema -in @(2, 3)) -and $priorDoc.install_dir) {
            # A30: Verified migration path from base schema-2/3 desktop install (no per-file hash map).
            $priorInstNorm = Normalize-WinPath ([string]$priorDoc.install_dir)
            $curInstNorm = Normalize-WinPath $InstallDir
            if (-not $priorInstNorm.Equals($curInstNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Existing base install_manifest.json belongs to '$priorInstNorm', not '$curInstNorm'; install side-by-side into a fresh -InstallDir."
            }
            $IsLegacyBaseMigration = $true
            $HadPriorManifest = $true
            if ($priorDoc.owned_files) {
                foreach ($of in @($priorDoc.owned_files)) {
                    $rk = ([string]$of).Replace('/', '\').TrimStart('\').ToLowerInvariant()
                    if ($rk) { $LegacyOwnedRelSet[$rk] = $true }
                }
            }
            foreach ($stdRel in @("launcher.pyw", "uninstall.ps1", "bin\maya.cmd", "bin\maya-gui.cmd")) {
                $LegacyOwnedRelSet[$stdRel] = $true
            }
        }
        if ($priorDoc -and $priorDoc.owned_shortcuts) {
            foreach ($scRec in @($priorDoc.owned_shortcuts)) {
                if ($scRec -and $scRec.path -and ($scRec.sha256 -match '^[0-9a-fA-F]{64}$')) {
                    $scNormKey = (Normalize-WinPath ([string]$scRec.path)).ToLowerInvariant()
                    $PriorShortcutHashes[$scNormKey] = ([string]$scRec.sha256).ToLowerInvariant()
                    $PriorShortcutPaths[$scNormKey] = [string]$scRec.path
                }
            }
        } elseif ($IsLegacyBaseMigration -and $priorDoc -and $priorDoc.shortcuts) {
            foreach ($scOld in @($priorDoc.shortcuts)) {
                if ($scOld) {
                    $scNormKey = (Normalize-WinPath ([string]$scOld)).ToLowerInvariant()
                    $PriorShortcutPaths[$scNormKey] = [string]$scOld
                }
            }
        }
        if ($HadPriorManifest -and $priorDoc.path_entry) {
            $PriorPathEntry = [string]$priorDoc.path_entry
        }
        if (-not $HadPriorManifest) {
            throw "Existing install_manifest.json at '$ManifestDest' lacks a supported ownership ledger; install side-by-side into a fresh -InstallDir or uninstall the old build first."
        }
    } catch {
        throw "Existing install_manifest.json at '$ManifestDest' could not be validated ($($_.Exception.Message)); refusing to overwrite existing installation blindly."
    }
}

$PriorDistributionHashes = @{}
if ($PriorDistributionHashesPath) {
    Assert-PathSafeNoReparse $PriorDistributionHashesPath
    if (-not (Test-Path -LiteralPath $PriorDistributionHashesPath)) {
        throw "Specified -PriorDistributionHashesPath '$PriorDistributionHashesPath' does not exist."
    }
    $distDoc = Get-Content -Raw -Encoding UTF8 -LiteralPath $PriorDistributionHashesPath | ConvertFrom-Json
    if (-not $distDoc) {
        throw "Specified -PriorDistributionHashesPath '$PriorDistributionHashesPath' is empty or malformed."
    }
    foreach ($dProp in $distDoc.PSObject.Properties) {
        $dk = ([string]$dProp.Name).Replace('/', '\').TrimStart('\').ToLowerInvariant()
        $dv = ([string]$dProp.Value).Trim().ToLowerInvariant()
        if ($dk -and ($dv -match '^[0-9a-f]{64}$')) {
            $PriorDistributionHashes[$dk] = $dv
        }
    }
}

function Test-LegacyOwnedMayaFile {
    param([string]$FilePath, [string]$RelPath, [string]$StagedFilePath)
    # A30: Never claim ownership from generic header comments, project strings, or web asset paths.
    # Require an exact SHA-256 digest match against the verified incoming distribution file OR
    # a verified prior shipped distribution digest catalogue; otherwise preserve untouched!
    $relLow = $RelPath.Replace('/', '\').TrimStart('\').ToLowerInvariant()
    if (-not ($LegacyOwnedRelSet.ContainsKey($relLow) -or $relLow.StartsWith("app\maya_app\"))) {
        return $false
    }
    $curHash = Get-FileSha256Hex $FilePath
    if ($StagedFilePath -and (Test-Path -LiteralPath $StagedFilePath)) {
        if ($curHash -eq (Get-FileSha256Hex $StagedFilePath)) {
            return $true
        }
    }
    if ($PriorDistributionHashes.ContainsKey($relLow)) {
        if ($curHash -eq $PriorDistributionHashes[$relLow]) {
            return $true
        }
    }
    return $false
}

function Invoke-ActiveReleaseLockedOp {
    param(
        [string]$PyExe,
        [string]$AppDir,
        [string]$DataRoot,
        [string]$OpMode,
        [string]$ReceiptFile,
        [string]$BundleZip = "",
        [string]$ProbeFlag = "1"
    )
    # A04 / N01 / N03: Persist prepared activation_receipt atomically INSIDE InstallManager's lock
    # BEFORE replacing active_release.json, and emit structured JSON with backend and probe status!
    $opScript = @'
import argparse, json, os, sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ap = argparse.ArgumentParser()
ap.add_argument("--app-dir", required=True)
ap.add_argument("--data-dir", required=True)
ap.add_argument("--mode", required=True, choices=["activate", "rollback"])
ap.add_argument("--receipt-file", required=True)
ap.add_argument("--bundle", default="")
ap.add_argument("--probe", default="1")
args = ap.parse_args()

sys.path.insert(0, args.app_dir)
from maya_app.install.manager import InstallManager
from maya_app.install.repo_identity import get_trusted_public_keys
from maya_app.install.release_index import current_platform_id

data_dir = Path(args.data_dir)
receipt_path = Path(args.receipt_file)
keys = get_trusted_public_keys()
mgr = InstallManager(
    data_dir,
    public_key=keys,
    production=True,
    expected_platform=current_platform_id(),
)

if args.mode == "activate":
    if not args.bundle:
        raise SystemExit("activate mode requires --bundle")
    do_probe = (args.probe == "1")
    plan = mgr.inspect_bundle_release_plan(Path(args.bundle), public_key=keys)
    bres = mgr.install_from_bundle(
        Path(args.bundle),
        public_key=keys,
        expected_index_sha256=plan["index_canon_sha256"],
        expected_packs=plan["packs"],
        probe_binary=do_probe,
        run_native_module_check=do_probe,
        activation_receipt_path=receipt_path,
    )
    receipt = bres.activation_receipt
    if not isinstance(receipt, dict) or not receipt_path.is_file():
        raise SystemExit("bundle activation did not durably persist locked activation_receipt")
    pub_digest = str(receipt.get("published_digest") or "").strip().lower()
    if len(pub_digest) != 64:
        raise SystemExit("activation_receipt missing valid 64-hex published_digest")
    probe_res = dict(bres.probe_results) if isinstance(bres.probe_results, dict) else {
        "core_version_probed": False,
        "core_packs_probed": False,
        "probed_packs": [],
        "module_checks_executed": False,
        "verified_modules": [],
        "probes_executed": False,
    }
    print(json.dumps({
        "published_digest": pub_digest,
        "publication_id": str(receipt.get("publication_id") or ""),
        "release_version": str(bres.release_version or ""),
        "ed25519_backend": str(bres.ed25519_backend or mgr.last_ed25519_backend or ""),
        "probes_executed": bool(probe_res.get("probes_executed", False)),
        "probe_results": probe_res,
    }))
elif args.mode == "rollback":
    if not receipt_path.is_file():
        raise SystemExit(f"activation receipt missing: {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    outcome = mgr.rollback_activation_receipt(receipt)
    print(json.dumps(outcome))
'@
    $tmpPy = Join-Path $TxnBackup ".active_op_$([System.Guid]::NewGuid().ToString('N').Substring(0,8)).py"
    [System.IO.File]::WriteAllText($tmpPy, $opScript, (New-Object System.Text.UTF8Encoding($false)))
    $pyArgs = @("--app-dir", (Normalize-ArgPath $AppDir), "--data-dir", (Normalize-ArgPath $DataRoot), "--mode", $OpMode, "--receipt-file", (Normalize-ArgPath $ReceiptFile))
    if ($OpMode -eq "activate") {
        $pyArgs += @("--bundle", (Normalize-ArgPath $BundleZip), "--probe", $ProbeFlag)
    }
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $out = & $PyExe -B -I -X utf8 $tmpPy @pyArgs 2>&1
        $rc = $LASTEXITCODE
        return @{ Code = $rc; Output = (($out | Out-String).Trim()) }
    } finally {
        $ErrorActionPreference = $prevEap
        if (Test-Path -LiteralPath $tmpPy) { Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $tmpPy }
    }
}

$TxnId = [System.Guid]::NewGuid().ToString("N").Substring(0, 12)
$TxnStage = Join-Path $InstallDir ".stage-$TxnId"
$TxnBackup = Join-Path $InstallDir ".backup-$TxnId"
Ensure-DirectoryLiteral (Join-Path $TxnStage "app")
Ensure-DirectoryLiteral (Join-Path $TxnStage "bin")
Ensure-DirectoryLiteral $TxnBackup

# A04: Preserve an intact immutable rollback helper outside the mutable stage!
$RollbackHelperApp = Join-Path $TxnBackup ".rollback_helper_app"
Ensure-DirectoryLiteral $RollbackHelperApp

$FileUndoEntries = @()
$FileUndoLedger = Join-Path $TxnBackup "file_undo.json"
$CreatedNewDirs = @()
$ShortcutUndoEntries = @()
$ShortcutUndoLedger = Join-Path $TxnBackup "shortcut_undo.json"
$PathModified = $false
$OrigUserPath = $null
$BundleAttempted = $false
$BundleActivated = $false
$BundleReleaseVersion = ""
$ActivationRollbackPending = $false
$ActivationReceiptFile = Join-Path $TxnBackup "activation_receipt.json"
$ActivatedActiveReleaseSha = ""
$InnerEd25519Backend = ""
$ProbesExecuted = $false
$ProbeResults = [ordered]@{
    core_version_probed = $false
    core_packs_probed = $false
    probed_packs = @()
    module_checks_executed = $false
    verified_modules = @()
    probes_executed = $false
}
$PreActivateActiveReleaseSha = if ((Test-Path -LiteralPath $ActiveReleasePath) -and (-not (Test-IsReparsePoint $ActiveReleasePath))) {
    Get-FileSha256Hex $ActiveReleasePath
} else {
    ""
}
$PreflightFileState = @{}
$PreflightShortcutState = @{}
$StagePy = ""
$Committed = $false
$BackupCleanupAllowed = $false
$RestoreFailed = $false
$RestoreErrors = @()

function Save-ShortcutUndoLedger {
    param([array]$Entries, [string]$LedgerPath)
    $payload = ConvertTo-Json -InputObject @($Entries) -Depth 6
    Write-DurableTextFile -Path $LedgerPath -Text $payload
}

function Save-FileUndoLedger {
    param([array]$Entries, [string]$LedgerPath)
    $payload = ConvertTo-Json -InputObject @($Entries) -Depth 6
    Write-DurableTextFile -Path $LedgerPath -Text $payload
}

try {
    # 1. Stage complete app, intact rollback helper, runtime, launcher, uninstaller, and shims in isolated staging dir
    $SrcApp = Join-Path $PayloadDir "app\maya_app"
    $StageMayaApp = Join-Path $TxnStage "app\maya_app"
    Copy-Item -Recurse -Force -LiteralPath $SrcApp -Destination $StageMayaApp
    Get-ChildItem -LiteralPath $StageMayaApp -Recurse -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -eq "__pycache__" } | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Get-ChildItem -LiteralPath $StageMayaApp -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in @(".pyc", ".pyo", ".spec") } | Remove-Item -Force -ErrorAction SilentlyContinue

    $TuiDeps = Join-Path $PayloadDir "app\_tui_deps"
    if (Test-Path -LiteralPath $TuiDeps) {
        Assert-PathSafeNoReparse $TuiDeps
        Copy-Item -Recurse -Force -LiteralPath $TuiDeps -Destination (Join-Path $TxnStage "app\_tui_deps")
    }

    # A04: Snapshot intact rollback helper BEFORE bundle alignment or any live mutation!
    Copy-Item -Recurse -Force -LiteralPath $StageMayaApp -Destination (Join-Path $RollbackHelperApp "maya_app")

    $SrcRuntime = Join-Path $PayloadDir "runtime"
    $HasBundledRuntime = Test-Path -LiteralPath (Join-Path $SrcRuntime "python\python.exe")
    if ($HasBundledRuntime) {
        $SrcPyW = Join-Path $SrcRuntime "python\pythonw.exe"
        if (-not (Test-Path -LiteralPath $SrcPyW) -or (Test-IsReparsePoint $SrcPyW)) {
            throw "Bundled runtime under '$SrcRuntime' is missing required pythonw.exe (P0-D1)."
        }
        Copy-Item -Recurse -Force -LiteralPath $SrcRuntime -Destination (Join-Path $TxnStage "runtime")
    }

    $StagePy = Resolve-PythonRuntime -ExplicitExe $PythonExe -PayloadRoot $TxnStage -InstRoot $InstallDir -CheckGui:$RequireGuiDeps

    # Verify packaged app resources BEFORE activating or replacing live app (P1-D3 / N01)
    & $StagePy -B -I -X utf8 -c "import os, sys; sys.dont_write_bytecode = True; os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; sys.path.insert(0, sys.argv[1]); from maya_app.resources import verify_installed_resources; ok, missing = verify_installed_resources(); assert ok, f'missing resources: {missing}'" (Normalize-ArgPath (Join-Path $TxnStage "app"))
    if ($LASTEXITCODE -ne 0) {
        throw "Staged maya_app resource verification failed."
    }

    $LauncherSrc = Join-Path $PayloadDir "launcher.pyw"
    if (-not (Test-Path -LiteralPath $LauncherSrc)) {
        $LauncherSrc = Join-Path $ScriptRoot "launcher.pyw"
    }
    Copy-Item -Force -LiteralPath $LauncherSrc -Destination (Join-Path $TxnStage "launcher.pyw")

    $UninstallSrc = Join-Path $PayloadDir "uninstall.ps1"
    if (-not (Test-Path -LiteralPath $UninstallSrc)) {
        $UninstallSrc = Join-Path $ScriptRoot "uninstall.ps1"
    }
    Copy-Item -Force -LiteralPath $UninstallSrc -Destination (Join-Path $TxnStage "uninstall.ps1")

    $ReqLicNames = @("LICENSE", "LICENSES.md", "NOTICE", "TRADEMARKS.md", "LICENSE.maya-core")
    $AnyLicPresent = $false
    foreach ($ln in $ReqLicNames) {
        if (Test-Path -LiteralPath (Join-Path $PayloadDir $ln)) {
            $AnyLicPresent = $true
            break
        }
    }
    foreach ($licName in $ReqLicNames) {
        $licSrc = Join-Path $PayloadDir $licName
        if (Test-Path -LiteralPath $licSrc) {
            Assert-PathSafeNoReparse $licSrc
            $licInfo = Get-Item -LiteralPath $licSrc -Force
            if ($licInfo.Length -le 0) {
                throw "Required licence/notice file is empty: '$licSrc'."
            }
            Copy-Item -Force -LiteralPath $licSrc -Destination (Join-Path $TxnStage $licName)
        } elseif ($AnyLicPresent) {
            throw "Required licence/notice file missing from payload: '$licSrc'."
        }
    }

    $ResolvedPy = if ($HasBundledRuntime) {
        Join-Path $RuntimeDest "python\python.exe"
    } else {
        $StagePy
    }
    $PyDir = Split-Path -Parent $ResolvedPy
    $ResolvedPyW = Join-Path $PyDir "pythonw.exe"
    if ($HasBundledRuntime) {
        if (-not (Test-Path -LiteralPath (Join-Path $TxnStage "runtime\python\pythonw.exe"))) {
            throw "Staged bundled runtime is missing pythonw.exe."
        }
    } elseif (-not (Test-Path -LiteralPath $ResolvedPyW)) {
        $ResolvedPyW = $ResolvedPy
    }

    $NormDataDir = Normalize-ArgPath $DataDir
    $MayaCmd = (@"
@echo off
setlocal
chcp 65001 >nul 2>nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "MAYA_DEFAULT_DATA_DIR=$NormDataDir"
set "MAYA_APP_DIR=%~dp0..\app"
"$ResolvedPy" -B -I -X utf8 -c "import os, sys; sys.dont_write_bytecode = True; os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; from pathlib import Path; argv = list(sys.argv[1:]); sep = argv.index('--') if '--' in argv else len(argv); opt_argv, tail_argv = argv[:sep], argv[sep:]; cli_dd = None; clean_argv = []; i = 0; exec('''while i < len(opt_argv):\n a = opt_argv[i]\n if a == '--data-dir':\n  if i + 1 >= len(opt_argv) or not opt_argv[i + 1].strip() or opt_argv[i + 1].startswith('-'):\n   print('maya: error: --data-dir requires a non-empty path', file=sys.stderr)\n   sys.exit(2)\n  cli_dd = opt_argv[i + 1].strip()\n  i += 2\n  continue\n if a.startswith('--data-dir='):\n  val = a.split('=', 1)[1]\n  if not val.strip():\n   print('maya: error: --data-dir requires a non-empty path', file=sys.stderr)\n   sys.exit(2)\n  cli_dd = val.strip()\n  i += 1\n  continue\n head = a.split('=', 1)[0]\n if head.startswith('--data-') and '--data-dir'.startswith(head) and head != '--data-dir':\n  print(f'maya: error: abbreviated option {head!r} is not allowed; use exact --data-dir', file=sys.stderr)\n  sys.exit(2)\n if a in ('--core-bin', '--bench-export'):\n  if i + 1 >= len(opt_argv) or not opt_argv[i + 1].strip() or opt_argv[i + 1].startswith('-'):\n   print(f'maya: error: {a} requires a non-empty path', file=sys.stderr)\n   sys.exit(2)\n  clean_argv.append(a)\n  clean_argv.append(opt_argv[i + 1])\n  i += 2\n  continue\n if a.startswith('--core-bin=') or a.startswith('--bench-export='):\n  opt_n, val = a.split('=', 1)\n  if not val.strip():\n   print(f'maya: error: {opt_n} requires a non-empty path', file=sys.stderr)\n   sys.exit(2)\n  clean_argv.append(a)\n  i += 1\n  continue\n clean_argv.append(a)\n i += 1\nclean_argv.extend(tail_argv)'''); raw_dd = cli_dd if cli_dd is not None else (os.environ.get('MAYA_DATA_DIR') or os.environ.get('MAYA_DEFAULT_DATA_DIR') or ''); eff_dd = os.path.abspath(os.path.expanduser(raw_dd)); os.environ['MAYA_DATA_DIR'] = eff_dd; sys.path.insert(0, os.environ['MAYA_APP_DIR']); from maya_app.install.manager import resolve_active_release_app_state; st = resolve_active_release_app_state(Path(eff_dd)); (sys.exit('MayaEngine active release verification failed: ' + str(st.get('error') or 'invalid active release')) if st.get('status') == 'verification_failed' else None); info = st.get('info') if st.get('status') == 'verified_app' else None; ad = str(info['app_dir']) if info and info.get('app_dir') else ''; ([sys.path.insert(0, ad), [sys.modules.pop(k, None) for k in list(sys.modules) if k == 'maya_app' or k.startswith('maya_app.')]] if ad and ad != os.environ['MAYA_APP_DIR'] else None); app = Path(os.environ['MAYA_APP_DIR']).resolve(); rt = app.parent / 'runtime' / 'python'; lib = rt / 'Lib' / 'site-packages' if Path(sys.executable).parent == rt else app; sys.path.insert(1, str(lib / '_tui_deps')); dispatch_argv = (['--data-dir', eff_dd] + clean_argv) if cli_dd is not None else clean_argv; from maya_app.launch import main; sys.exit(main(dispatch_argv))" %*
set "RC=%errorlevel%"
endlocal & exit /b %RC%
"@ -replace "`r?`n", "`r`n") + "`r`n"
    [System.IO.File]::WriteAllText((Join-Path $TxnStage "bin\maya.cmd"), $MayaCmd, (New-Object System.Text.UTF8Encoding($false)))

    $MayaGuiCmd = (@"
@echo off
setlocal
chcp 65001 >nul 2>nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "MAYA_DEFAULT_DATA_DIR=$NormDataDir"
"$ResolvedPyW" -B -I -X utf8 "%~dp0..\launcher.pyw" %*
set "RC=%errorlevel%"
endlocal & exit /b %RC%
"@ -replace "`r?`n", "`r`n") + "`r`n"
    [System.IO.File]::WriteAllText((Join-Path $TxnStage "bin\maya-gui.cmd"), $MayaGuiCmd, (New-Object System.Text.UTF8Encoding($false)))

    # 2. Verify and activate optional signed release bundle BEFORE replacing live app,
    #    durably persisting prepared receipt BEFORE pointer write (A04 / N03) and aligning staged app\maya_app (A18)!
    $StagedBundle = Join-Path $PayloadDir "release-bundle.zip"
    if (Test-Path -LiteralPath $StagedBundle) {
        if (Test-Path -LiteralPath $ActiveReleasePath) {
            Assert-PathSafeNoReparse $ActiveReleasePath
        }
        $ProbeFlag = if ($SkipNativeProbe) { "0" } else { "1" }
        $BundleAttempted = $true
        $actRes = Invoke-ActiveReleaseLockedOp -PyExe $StagePy -AppDir (Join-Path $TxnStage "app") -DataRoot $DataDir -OpMode "activate" -ReceiptFile $ActivationReceiptFile -BundleZip $StagedBundle -ProbeFlag $ProbeFlag
        if ($actRes.Code -ne 0) {
            throw "Signed release bundle verification/activation failed: $($actRes.Output)"
        }
        $actLastLine = ($actRes.Output -split "`r?`n")[-1].Trim()
        try {
            $actParsed = $actLastLine | ConvertFrom-Json
            $ActivatedActiveReleaseSha = ([string]$actParsed.published_digest).Trim().ToLowerInvariant()
            $InnerEd25519Backend = ([string]$actParsed.ed25519_backend).Trim()
            if ($actParsed.release_version) {
                $BundleReleaseVersion = ([string]$actParsed.release_version).Trim()
            }
            if ($actParsed.probe_results) {
                $ProbeResults = $actParsed.probe_results
                $ProbesExecuted = [bool]$actParsed.probe_results.probes_executed
            } else {
                $ProbesExecuted = [bool]$actParsed.probes_executed
            }
        } catch {
            $ActivatedActiveReleaseSha = $actLastLine.ToLowerInvariant()
            $ProbesExecuted = $false
        }
        if ($ActivatedActiveReleaseSha -notmatch '^[0-9a-f]{64}$' -or -not (Test-Path -LiteralPath $ActivationReceiptFile)) {
            throw "Signed release bundle activation did not produce a valid locked activation_receipt."
        }
        $BundleActivated = $true

        # A18: Align staged desktop app with verified signed active release app tree or wheel when present!
        $alignPy = @'
import os, shutil, sys, zipfile
from pathlib import Path
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, sys.argv[1])
from maya_app.install.manager import resolve_active_release_app_info
info = resolve_active_release_app_info(Path(sys.argv[2]))
dst = Path(sys.argv[3])
if info:
    src = info.get("maya_app_dir")
    whl = info.get("wheel_path")
    if src and Path(src).is_dir() and not Path(src).is_symlink():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(Path(src), dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.spec"))
    elif whl and Path(whl).is_file() and not Path(whl).is_symlink():
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(Path(whl), "r") as zf:
            for member in zf.infolist():
                if member.is_dir() or not member.filename.startswith("maya_app/"):
                    continue
                rel_sub = member.filename[len("maya_app/"):]
                if not rel_sub or ".." in Path(rel_sub).parts:
                    continue
                out_f = dst / rel_sub
                out_f.parent.mkdir(parents=True, exist_ok=True)
                out_f.write_bytes(zf.read(member.filename))
'@
        $alignTmp = Join-Path $TxnBackup ".align_app_$TxnId.py"
        [System.IO.File]::WriteAllText($alignTmp, $alignPy, (New-Object System.Text.UTF8Encoding($false)))
        try {
            & $StagePy -B -I -X utf8 $alignTmp (Normalize-ArgPath (Join-Path $TxnStage "app")) (Normalize-ArgPath $DataDir) (Normalize-ArgPath $StageMayaApp)
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to align staged desktop app with verified signed active release app generation."
            }
        } finally {
            if (Test-Path -LiteralPath $alignTmp) { Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $alignTmp }
        }
    } elseif (Test-Path -LiteralPath (Join-Path $PayloadDir "release")) {
        throw "Refusing to activate unsigned payload\release; supply signed release-bundle.zip."
    }

    # Compute exact per-file SHA-256 ownership inventory from final staged tree BEFORE promoting (P0-D1 / A18)
    $OwnedFileHashes = [ordered]@{}
    $StageNorm = [System.IO.Path]::GetFullPath($TxnStage).TrimEnd('\') + '\'
    foreach ($f in (Get-ChildItem -LiteralPath $TxnStage -Recurse -File | Sort-Object FullName)) {
        if (Test-IsReparsePoint $f.FullName) {
            throw "Refusing reparse point inside staged payload: '$($f.FullName)'"
        }
        $rel = $f.FullName.Substring($StageNorm.Length)
        $OwnedFileHashes[$rel] = Get-FileSha256Hex $f.FullName
    }

    # Pre-validate ownership of EVERY colliding destination path BEFORE mutating live state,
    # capturing exact preflight digest (or "ABSENT") to re-verify right before promotion (A30 / R3-02).
    foreach ($rel in $OwnedFileHashes.Keys) {
        $dstPath = Join-Path $InstallDir $rel
        Assert-PathSafeNoReparse $dstPath
        $relLow = $rel.ToLowerInvariant()
        if (Test-Path -LiteralPath $dstPath) {
            $dstItem = Get-Item -LiteralPath $dstPath -Force
            if ($dstItem.PSIsContainer) {
                throw "Refusing to overwrite directory '$rel' with file during install."
            }
            $curSha = Get-FileSha256Hex $dstPath
            if ($PriorOwnedHashes.ContainsKey($relLow)) {
                if ($curSha -ne $PriorOwnedHashes[$relLow]) {
                    throw "Refusing to overwrite user-modified file '$rel' (SHA-256 differs from verified prior install_manifest.json)."
                }
                $PreflightFileState[$relLow] = $curSha
            } elseif ($IsLegacyBaseMigration) {
                if (-not (Test-LegacyOwnedMayaFile -FilePath $dstPath -RelPath $rel -StagedFilePath (Join-Path $TxnStage $rel))) {
                    throw "Refusing to overwrite unverified file '$rel' during base schema-2 migration. Install side-by-side into a fresh -InstallDir or remove the custom file first."
                }
                $PreflightFileState[$relLow] = $curSha
            } else {
                throw "Refusing to overwrite unowned existing file '$rel' (not recorded in verified prior install_manifest.json)."
            }
        } else {
            $PreflightFileState[$relLow] = "ABSENT"
        }
    }

    # Pre-validate planned shortcuts BEFORE modifying any live files or shortcuts (A03).
    # NEVER claim a name-only legacy shortcut by Arguments substring; require verified SHA-256
    # and record preflight state to re-verify immediately before each shortcut write.
    $PlannedShortcutTargets = @()
    if (-not $SkipShortcuts) {
        Assert-PathSafeNoReparse $StartMenuDir
        $StartShortcutPath = Join-Path $StartMenuDir "MayaEngine.lnk"
        $PlannedShortcutTargets += $StartShortcutPath
        if ($CreateDesktopShortcut -and $DesktopDir) {
            Assert-PathSafeNoReparse $DesktopDir
            $DeskShortcutPath = Join-Path $DesktopDir "MayaEngine.lnk"
            $PlannedShortcutTargets += $DeskShortcutPath
        }
        foreach ($scCheck in $PlannedShortcutTargets) {
            Assert-PathSafeNoReparse $scCheck
            $scNormKey = (Normalize-WinPath $scCheck).ToLowerInvariant()
            if (Test-Path -LiteralPath $scCheck) {
                if ($PriorShortcutHashes.ContainsKey($scNormKey)) {
                    $curScSha = Get-FileSha256Hex $scCheck
                    if ($curScSha -ne $PriorShortcutHashes[$scNormKey]) {
                        throw "Refusing to overwrite user-edited shortcut '$scCheck' (SHA-256 differs from verified prior install_manifest.json)."
                    }
                    $PreflightShortcutState[$scNormKey] = $curScSha
                } else {
                    throw "Refusing to overwrite unverified existing shortcut '$scCheck' (no matching SHA-256 in verified prior install_manifest.json); remove/rename the shortcut or pass -SkipShortcuts."
                }
            } else {
                $PreflightShortcutState[$scNormKey] = "ABSENT"
            }
        }
    }

    # 3. Promote ONLY owned staged files file-by-file (A30):
    #    - Persist approved old state AND planned new hash BEFORE EVERY live mutation!
    #    - For absent names: copy+flush to private sibling FIRST, then atomic no-replace File.Move!
    #    - Mark Mutated = $true IMMEDIATELY on publish (BEFORE sync or live read!), then verify observed
    #      bytes match the PLANNED hash (never adopting an intervening edit as installer-owned!).
    $NewRelLowSet = @{}
    foreach ($rel in $OwnedFileHashes.Keys) {
        $NewRelLowSet[$rel.ToLowerInvariant()] = $true
        $srcFile = Join-Path $TxnStage $rel
        $dstFile = Join-Path $InstallDir $rel
        $plannedFileSha = [string]$OwnedFileHashes[$rel]
        $dstParent = Split-Path -Parent $dstFile
        if (-not (Test-Path -LiteralPath $dstParent)) {
            $missingDirs = @()
            $probeDir = $dstParent
            while ($probeDir -and -not (Test-Path -LiteralPath $probeDir)) {
                $missingDirs += $probeDir
                $probeDir = Split-Path -Parent $probeDir
            }
            for ($dIdx = $missingDirs.Count - 1; $dIdx -ge 0; $dIdx--) {
                Ensure-DirectoryLiteral $missingDirs[$dIdx]
                $CreatedNewDirs += $missingDirs[$dIdx]
            }
        }
        Assert-PathSafeNoReparse $dstFile
        $relLowKey = $rel.ToLowerInvariant()
        $expectedPreFile = [string]$PreflightFileState[$relLowKey]
        if ($expectedPreFile -eq "ABSENT") {
            if (Test-Path -LiteralPath $dstFile) {
                throw "Refusing to overwrite file '$rel' that appeared after preflight verification."
            }
            $uEnt = [ordered]@{
                Kind = "new"
                Dst = $dstFile
                Bak = ""
                OrigSha256 = ""
                PlannedSha256 = $plannedFileSha
                Mutated = $false
            }
            $FileUndoEntries += $uEnt
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
            Copy-FileNoReplace -SrcPath $srcFile -DstPath $dstFile -OnPublished {
                $uEnt.Mutated = $true
            }
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
            $obsFileSha = Get-FileSha256Hex $dstFile
            if ($obsFileSha -ne $plannedFileSha) {
                throw "Observed bytes for newly promoted '$rel' ($obsFileSha) differ from planned digest ($plannedFileSha)."
            }
        } else {
            if (-not (Test-Path -LiteralPath $dstFile)) {
                throw "Authorized file '$rel' disappeared after preflight verification."
            }
            $curDstItem = Get-Item -LiteralPath $dstFile -Force
            if ($curDstItem.PSIsContainer) {
                throw "Authorized file '$rel' became a directory after preflight verification."
            }
            $bakFile = Join-Path (Join-Path $TxnBackup "files") $rel
            Ensure-DirectoryLiteral (Split-Path -Parent $bakFile)
            Copy-Item -Force -LiteralPath $dstFile -Destination $bakFile
            $capturedBakSha = Get-FileSha256Hex $bakFile
            if ($capturedBakSha -ne $expectedPreFile) {
                throw "Refusing to overwrite file '$rel': captured backup digest ($capturedBakSha) differs from preflight-approved ($expectedPreFile)."
            }
            if ((Get-FileSha256Hex $dstFile) -ne $expectedPreFile) {
                throw "Refusing to overwrite file '$rel' that changed since preflight verification."
            }
            $uEnt = [ordered]@{
                Kind = "replace"
                Dst = $dstFile
                Bak = $bakFile
                OrigSha256 = $capturedBakSha
                PlannedSha256 = $plannedFileSha
                Mutated = $false
            }
            $FileUndoEntries += $uEnt
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
            try {
                Replace-FileVerified -SrcPath $srcFile -DstPath $dstFile -ExpectedCurrentSha256 $expectedPreFile -PlannedSha256 $plannedFileSha -OnReplaced {
                    $uEnt.Mutated = $true
                }
            } catch {
                if ($_.Exception.Message -like "CONCURRENT_EDIT:*") {
                    $uEnt.Kind = "preserved_user_edit"
                    Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
                }
                throw
            }
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
        }
    }

    # Retire obsolete files strictly owned by the verified prior manifest (A30):
    # Move atomically to a same-directory private quarantine sibling FIRST so retirement is reversible
    # until the EXACT moved bytes are verified against prior manifest digest (edits right before unlink
    # are never lost!).
    foreach ($oldRelLow in $PriorOwnedHashes.Keys) {
        if ($NewRelLowSet.ContainsKey($oldRelLow)) { continue }
        $oldDst = Join-Path $InstallDir $oldRelLow
        if (-not (Test-Path -LiteralPath $oldDst)) { continue }
        if (Test-IsReparsePoint $oldDst) { continue }
        $oldItem = Get-Item -LiteralPath $oldDst -Force -ErrorAction SilentlyContinue
        if (-not $oldItem -or $oldItem.PSIsContainer) { continue }
        $oldParent = Split-Path -Parent $oldDst
        $obsQuar = Join-Path $oldParent (".retire_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 12))
        $uEnt = [ordered]@{
            Kind = "obsolete"
            Dst = $oldDst
            Bak = $obsQuar
            OrigSha256 = [string]$PriorOwnedHashes[$oldRelLow]
            PlannedSha256 = "__ABSENT__"
            Mutated = $false
        }
        $FileUndoEntries += $uEnt
        Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
        [System.IO.File]::Move($oldDst, $obsQuar)
        $uEnt.Mutated = $true
        Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
        Invoke-SyncDirectory $oldParent
        $movedObsSha = Get-FileSha256Hex $obsQuar
        if ($movedObsSha -ne [string]$PriorOwnedHashes[$oldRelLow]) {
            # Exact moved file was modified externally: restore without replacement and preserve user edit!
            $uEnt.OrigSha256 = $movedObsSha
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
            [System.IO.File]::Move($obsQuar, $oldDst)
            Invoke-SyncDirectory $oldParent
            $uEnt.Kind = "preserved_user_edit"
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
            continue
        }
        $bakObs = Join-Path (Join-Path $TxnBackup "obsolete") $oldRelLow
        Ensure-DirectoryLiteral (Split-Path -Parent $bakObs)
        Copy-Item -Force -LiteralPath $obsQuar -Destination $bakObs
        if ((Get-FileSha256Hex $bakObs) -ne [string]$PriorOwnedHashes[$oldRelLow]) {
            throw "Backup copy digest mismatch for retired file '$oldRelLow'."
        }
        $uEnt.Bak = $bakObs
        Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
        Remove-Item -Force -LiteralPath $obsQuar
        Invoke-SyncDirectory $oldParent
    }

    # 4. Advertise Start Menu & optional Desktop shortcuts (A03):
    #    Protect the ENTIRE temp-link lifetime inside try/finally cleanup; record Promoted = $true
    #    IMMEDIATELY upon successful move (BEFORE sync/live-hash); distinguish definite name collision
    #    from interrupted move and NEVER delete an unestablished competing link even with identical bytes!
    $CreatedShortcuts = @()
    $OwnedShortcuts = @()
    $WrittenShortcutKeys = @{}
    if (-not $SkipShortcuts) {
        Assert-PathSafeNoReparse $StartMenuDir
        $Wsh = New-Object -ComObject WScript.Shell
        Ensure-DirectoryLiteral $StartMenuDir

        $scSpecs = @(
            @{ Path = (Join-Path $StartMenuDir "MayaEngine.lnk"); BakName = "start_shortcut.lnk"; Dir = $StartMenuDir }
        )
        if ($CreateDesktopShortcut -and $DesktopDir) {
            Assert-PathSafeNoReparse $DesktopDir
            Ensure-DirectoryLiteral $DesktopDir
            $scSpecs += @{ Path = (Join-Path $DesktopDir "MayaEngine.lnk"); BakName = "desk_shortcut.lnk"; Dir = $DesktopDir }
        }

        $NormDataArg = Normalize-ArgPath $DataDir
        $NormInstArg = Normalize-ArgPath $InstallDir

        foreach ($scSpec in $scSpecs) {
            $liveScPath = [string]$scSpec.Path
            $scDir = [string]$scSpec.Dir
            Assert-PathSafeNoReparse $liveScPath
            $scKey = (Normalize-WinPath $liveScPath).ToLowerInvariant()
            $scExpected = [string]$PreflightShortcutState[$scKey]

            $tmpScPath = Join-Path $scDir (".MayaEngine.tmp.$TxnId." + [System.Guid]::NewGuid().ToString("N").Substring(0, 6) + ".lnk")
            try {
                # A03 Step 1: Save & hash temporary .lnk inside try/finally lifetime guard!
                $scObj = $Wsh.CreateShortcut($tmpScPath)
                $scObj.TargetPath = Join-Path $InstallDir "bin\maya.cmd"
                $scObj.Arguments = "--data-dir `"$NormDataArg`""
                $scObj.WorkingDirectory = $NormInstArg
                $scObj.Description = "Launch MayaEngine v2.0.2"
                $scObj.Save()
                if (-not (Test-Path -LiteralPath $tmpScPath)) {
                    throw "Failed to save temporary shortcut '$tmpScPath'."
                }
                $tmpWrittenSha = Get-FileSha256Hex $tmpScPath

                # A03 Step 2: Verify backup & preflight state BEFORE ledger write / promotion.
                $hadExisting = $false
                $scBakPath = ""
                $scOrigSha = ""
                if ($scExpected -eq "ABSENT") {
                    if (Test-Path -LiteralPath $liveScPath) {
                        throw "Refusing to overwrite shortcut '$liveScPath' that appeared after preflight verification."
                    }
                } else {
                    if (-not (Test-Path -LiteralPath $liveScPath)) {
                        throw "Authorized shortcut '$liveScPath' disappeared after preflight verification."
                    }
                    $scBakPath = Join-Path $TxnBackup ([string]$scSpec.BakName)
                    Copy-Item -Force -LiteralPath $liveScPath -Destination $scBakPath
                    $scOrigSha = Get-FileSha256Hex $scBakPath
                    if ($scOrigSha -ne $scExpected -or ((Get-FileSha256Hex $liveScPath) -ne $scExpected)) {
                        throw "Refusing to overwrite shortcut '$liveScPath' that changed since preflight verification."
                    }
                    $hadExisting = $true
                }

                # A03 Step 3: Durably append pending undo entry BEFORE move/replace!
                $undoEntry = [ordered]@{
                    Dst = $liveScPath
                    HadExisting = $hadExisting
                    Bak = $scBakPath
                    Sha256 = $scOrigSha
                    WrittenSha256 = $tmpWrittenSha
                    Promoted = $false
                    PromotionState = "pending"
                }
                $ShortcutUndoEntries += $undoEntry
                Save-ShortcutUndoLedger -Entries $ShortcutUndoEntries -LedgerPath $ShortcutUndoLedger

                # A03 Step 4: Promote temp .lnk to live path; record Promoted = $true IMMEDIATELY on move
                # (BEFORE sync/live-hash!) and distinguish definite collision from interrupted move!
                if (-not $hadExisting) {
                    try {
                        [System.IO.File]::Move($tmpScPath, $liveScPath)
                        $undoEntry.Promoted = $true
                        $undoEntry.PromotionState = "moved"
                    } catch [System.IO.IOException] {
                        $hr = $_.Exception.HResult
                        if (($hr -eq -2147024713 -or $hr -eq -2147024816) -and (Test-Path -LiteralPath $tmpScPath) -and (Test-Path -LiteralPath $liveScPath)) {
                            $undoEntry.PromotionState = "collision_not_moved"
                        } else {
                            $undoEntry.PromotionState = "move_uncertain"
                        }
                        try { Save-ShortcutUndoLedger -Entries $ShortcutUndoEntries -LedgerPath $ShortcutUndoLedger } catch {}
                        throw
                    }
                } else {
                    $dispScPath = Join-Path $scDir (".MayaEngine.disp.$TxnId." + [System.Guid]::NewGuid().ToString("N").Substring(0, 6) + ".lnk")
                    $scMovedAside = $false
                    try {
                        [System.IO.File]::Move($liveScPath, $dispScPath)
                        $scMovedAside = $true
                        $movedScSha = Get-FileSha256Hex $dispScPath
                        if ($movedScSha -ne $scExpected) {
                            [System.IO.File]::Move($dispScPath, $liveScPath)
                            $scMovedAside = $false
                            Invoke-SyncDirectory $scDir
                            $undoEntry.PromotionState = "preserved_user_edit"
                            try { Save-ShortcutUndoLedger -Entries $ShortcutUndoEntries -LedgerPath $ShortcutUndoLedger } catch {}
                            throw "CONCURRENT_EDIT: Refusing to overwrite shortcut '$liveScPath' modified after preflight/ledger write; edit restored."
                        }
                        [System.IO.File]::Move($tmpScPath, $liveScPath)
                        $undoEntry.Promoted = $true
                        $undoEntry.PromotionState = "moved"
                        Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $dispScPath
                        $scMovedAside = $false
                    } catch {
                        if ((-not $undoEntry.Promoted) -and $scMovedAside -and (Test-Path -LiteralPath $dispScPath) -and (-not (Test-Path -LiteralPath $liveScPath))) {
                            try {
                                [System.IO.File]::Move($dispScPath, $liveScPath)
                                $scMovedAside = $false
                                try { Invoke-SyncDirectory $scDir } catch {}
                            } catch {}
                        }
                        if ($undoEntry.PromotionState -ne "preserved_user_edit") {
                            $undoEntry.PromotionState = "replace_uncertain"
                            try { Save-ShortcutUndoLedger -Entries $ShortcutUndoEntries -LedgerPath $ShortcutUndoLedger } catch {}
                        }
                        throw
                    }
                }
                Save-ShortcutUndoLedger -Entries $ShortcutUndoEntries -LedgerPath $ShortcutUndoLedger
                Invoke-SyncDirectory $scDir
                $postScSha = Get-FileSha256Hex $liveScPath
                if ($postScSha -ne $tmpWrittenSha) {
                    throw "Shortcut post-promotion SHA-256 verification failed for '$liveScPath'."
                }
                $undoEntry.PromotionState = "verified"
                Save-ShortcutUndoLedger -Entries $ShortcutUndoEntries -LedgerPath $ShortcutUndoLedger

                $CreatedShortcuts += $liveScPath
                # A30: Record PLANNED digest ($tmpWrittenSha), never adopting post-creation live edits!
                $OwnedShortcuts += [ordered]@{ path = $liveScPath; sha256 = $tmpWrittenSha }
                $WrittenShortcutKeys[$scKey] = $true
            } finally {
                if (Test-Path -LiteralPath $tmpScPath) {
                    Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $tmpScPath
                }
            }
        }
    }
    # Carry forward verified ownership of untouched prior installer shortcuts (e.g. -SkipShortcuts or omitted -CreateDesktopShortcut, A03).
    foreach ($priorKey in $PriorShortcutHashes.Keys) {
        if ($WrittenShortcutKeys.ContainsKey($priorKey)) { continue }
        $origScPath = $PriorShortcutPaths[$priorKey]
        if (-not $origScPath -or -not (Test-Path -LiteralPath $origScPath) -or (Test-IsReparsePoint $origScPath)) { continue }
        $curScHash = Get-FileSha256Hex $origScPath
        if ($curScHash -eq $PriorShortcutHashes[$priorKey]) {
            $CreatedShortcuts += $origScPath
            $OwnedShortcuts += [ordered]@{ path = $origScPath; sha256 = $curScHash }
        }
    }

    # 5. Update User PATH and preserve verified prior PATH ownership even when -SkipPathUpdate is passed (A15 / R3-14).
    $AddedPathEntry = ""
    $BinNorm = Normalize-WinPath $BinDest
    $OrigUserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Parts = @()
    if ($OrigUserPath) { $Parts = @($OrigUserPath -split ";" | Where-Object { $_ -ne "" }) }
    $AlreadyPresent = $false
    foreach ($part in $Parts) {
        if ((Normalize-WinPath $part).Equals($BinNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
            $AlreadyPresent = $true
            break
        }
    }
    $PriorOwnsBinPath = (
        $HadPriorManifest -and
        $PriorPathEntry -and
        (Normalize-WinPath $PriorPathEntry).Equals($BinNorm, [System.StringComparison]::OrdinalIgnoreCase)
    )
    if (-not $SkipPathUpdate) {
        if (-not $AlreadyPresent) {
            $NewPath = ($Parts + $BinDest) -join ";"
            [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
            $PathModified = $true
            $AddedPathEntry = $BinDest
        } elseif ($PriorOwnsBinPath) {
            $AddedPathEntry = $BinDest
        }
    } elseif ($PriorOwnsBinPath -and $AlreadyPresent) {
        # A15: Optional PATH task deselected on repair; keep verified ownership so uninstall still removes our entry cleanly!
        $AddedPathEntry = $BinDest
    }

    # 6. Write verified ownership ledger via ONE checked atomic replacement (A30 / A31)
    $OwnedDirs = @("app", "bin")
    if ($HasBundledRuntime) {
        $OwnedDirs += "runtime"
    }
    $ManifestObj = [ordered]@{
        schema = 4
        version = "2.0.2"
        platform = "windows"
        install_dir = (Resolve-Path -LiteralPath $InstallDir).Path
        data_dir = $(if (Test-Path -LiteralPath $DataDir) { (Resolve-Path -LiteralPath $DataDir).Path } else { [System.IO.Path]::GetFullPath($DataDir) })
        bin_dir = (Resolve-Path -LiteralPath $BinDest).Path
        runtime_bundled = [bool]$HasBundledRuntime
        python_exe = $ResolvedPy
        pythonw_exe = $ResolvedPyW
        path_entry = $AddedPathEntry
        release_version = $BundleReleaseVersion
        probes_executed = $ProbesExecuted
        probe_results = $ProbeResults
        skip_native_probe = [bool]$SkipNativeProbe
        inner_ed25519_backend = $InnerEd25519Backend
        owned_dirs = $OwnedDirs
        owned_files = @($OwnedFileHashes.Keys)
        owned_file_hashes = $OwnedFileHashes
        shortcuts = $CreatedShortcuts
        owned_shortcuts = $OwnedShortcuts
    }
    $ManifestJson = $ManifestObj | ConvertTo-Json -Depth 6
    $ManifestTmp = Join-Path $InstallDir ".install_manifest.json.tmp.$TxnId"
    $ManifestReplaceBak = Join-Path $InstallDir ".install_manifest.json.bak.$TxnId"
    $mMovedOrReplaced = $false
    try {
        $mBytes = (New-Object System.Text.UTF8Encoding($false)).GetBytes($ManifestJson)
        $mFs = [System.IO.File]::Open($ManifestTmp, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        try {
            $mFs.Write($mBytes, 0, $mBytes.Length)
            $mFs.Flush($true)
        } finally {
            $mFs.Dispose()
        }
        $ExpectedManifestSha = Get-FileSha256Hex $ManifestTmp
        # A30: Persist undo entry BEFORE mutating install_manifest.json; mark Mutated IMMEDIATELY on publish!
        if ($PreflightManifestSha -eq "ABSENT") {
            if (Test-Path -LiteralPath $ManifestDest) {
                throw "Refusing to overwrite install_manifest.json that appeared after preflight verification."
            }
            $uMan = [ordered]@{
                Kind = "new"
                Dst = $ManifestDest
                Bak = ""
                OrigSha256 = ""
                PlannedSha256 = $ExpectedManifestSha
                Mutated = $false
            }
            $FileUndoEntries += $uMan
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
            [System.IO.File]::Move($ManifestTmp, $ManifestDest)
            $mMovedOrReplaced = $true
            $uMan.Mutated = $true
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
            Invoke-SyncDirectory $InstallDir
        } else {
            if (-not (Test-Path -LiteralPath $ManifestDest)) {
                throw "Authorized install_manifest.json disappeared after preflight verification."
            }
            $mBak = Join-Path $TxnBackup "install_manifest.json"
            Copy-Item -Force -LiteralPath $ManifestDest -Destination $mBak
            $capturedMSha = Get-FileSha256Hex $mBak
            if ($capturedMSha -ne $PreflightManifestSha -or ((Get-FileSha256Hex $ManifestDest) -ne $PreflightManifestSha)) {
                throw "Refusing to overwrite install_manifest.json that changed since preflight verification."
            }
            $uMan = [ordered]@{
                Kind = "replace"
                Dst = $ManifestDest
                Bak = $mBak
                OrigSha256 = $capturedMSha
                PlannedSha256 = $ExpectedManifestSha
                Mutated = $false
            }
            $FileUndoEntries += $uMan
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
            try {
                Replace-FileVerified -SrcPath $ManifestTmp -DstPath $ManifestDest -ExpectedCurrentSha256 $PreflightManifestSha -PlannedSha256 $ExpectedManifestSha -OnReplaced {
                    $mMovedOrReplaced = $true
                    $uMan.Mutated = $true
                }
            } catch {
                if ($_.Exception.Message -like "CONCURRENT_EDIT:*") {
                    $uMan.Kind = "preserved_user_edit"
                    Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
                }
                throw
            }
            Save-FileUndoLedger -Entries $FileUndoEntries -LedgerPath $FileUndoLedger
        }
        if ((Get-FileSha256Hex $ManifestDest) -ne $ExpectedManifestSha) {
            throw "install_manifest.json post-replace SHA-256 verification failed."
        }
    } finally {
        if ((-not $mMovedOrReplaced) -and (Test-Path -LiteralPath $ManifestTmp)) {
            Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $ManifestTmp
        }
    }

    $Committed = $true
    $BackupCleanupAllowed = $true
} catch {
    $OrigErr = $_
    $RollbackStatus = "incomplete"
    # A04: Disable backup cleanup IMMEDIATELY before ANY undo reads; mark activation rollback pending upfront;
    # guard EVERY single read individually so an unreadable backup NEVER skips pointer rollback or deletes recovery!
    $BackupCleanupAllowed = $false
    if ($BundleAttempted -or $BundleActivated) {
        $ActivationRollbackPending = $true
    }

    if ($PathModified) {
        try {
            [Environment]::SetEnvironmentVariable("Path", $OrigUserPath, "User")
            $curP = [Environment]::GetEnvironmentVariable("Path", "User")
            if ([string]$curP -ne [string]$OrigUserPath) {
                $RestoreFailed = $true
                $RestoreErrors += "User PATH restore verification mismatch."
            }
        } catch {
            $RestoreFailed = $true
            $RestoreErrors += "Failed to restore User PATH: $($_.Exception.Message)"
        }
    }

    # A03: Reconcile all pending/promoted shortcut undo entries (every read guarded individually!).
    $allScEntries = @($ShortcutUndoEntries)
    if (($allScEntries.Count -eq 0) -and (Test-Path -LiteralPath $ShortcutUndoLedger)) {
        try {
            $loadedSc = Get-Content -Raw -Encoding UTF8 -LiteralPath $ShortcutUndoLedger | ConvertFrom-Json
            if ($null -ne $loadedSc) {
                $allScEntries = @($loadedSc)
            }
        } catch {
            $RestoreFailed = $true
            $RestoreErrors += "Corrupt shortcut undo ledger at '$ShortcutUndoLedger'; preserving backups."
        }
    }

    for ($sIdx = $allScEntries.Count - 1; $sIdx -ge 0; $sIdx--) {
        $scEntry = $allScEntries[$sIdx]
        $scPath = [string]$scEntry.Dst
        $scHadExisting = [bool]$scEntry.HadExisting
        $scBakPath = [string]$scEntry.Bak
        $scOrigSha = [string]$scEntry.Sha256
        $scWrittenSha = [string]$scEntry.WrittenSha256
        $scPromoted = [bool]$scEntry.Promoted
        $scState = if ($scEntry.PromotionState) { [string]$scEntry.PromotionState } else { if ($scPromoted) { "verified" } else { "pending" } }

        if (-not $scPath) { continue }
        try {
            $liveExists = (Test-Path -LiteralPath $scPath)
            # A03: Check uncertain move/replace states BEFORE the absent-live-name branch so an interrupted
            # new-shortcut move NEVER drops its backup/ledger even when the destination is currently absent!
            if ($scState -eq "move_uncertain" -or $scState -eq "replace_uncertain") {
                $RestoreFailed = $true
                $presNote = if ($liveExists) { "present" } else { "absent" }
                $RestoreErrors += "Shortcut '$scPath' ended in $scState (destination currently $presNote); refusing cleanup and retaining backup '$scBakPath' and undo ledger."
                continue
            }
            if ($scState -eq "preserved_user_edit") {
                continue
            }
            if (-not $liveExists) {
                if ($scHadExisting -or $scPromoted) {
                    # A03: Disappearance after move or for previously owned link -> UNCERTAIN! Do NOT force-restore!
                    $RestoreFailed = $true
                    $RestoreErrors += "Live shortcut '$scPath' is missing during rollback (uncertain state); preserving backup '$scBakPath' and undo ledger."
                }
                continue
            }
            if (Test-IsReparsePoint $scPath) {
                $RestoreFailed = $true
                $RestoreErrors += "Live shortcut '$scPath' is a reparse point (uncertain state); preserving live link, backup, and undo ledger."
                continue
            }
            try {
                $curScSha = Get-FileSha256Hex $scPath
            } catch {
                $RestoreFailed = $true
                $RestoreErrors += "Live shortcut '$scPath' is unreadable during rollback (uncertain state): $($_.Exception.Message)"
                continue
            }

            if ($scHadExisting) {
                if (-not $scBakPath -or -not (Test-Path -LiteralPath $scBakPath)) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Expected shortcut backup missing for '$scPath' at '$scBakPath'."
                    continue
                }
                $bakScSha = Get-FileSha256Hex $scBakPath
                if ($bakScSha -ne $scOrigSha) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Shortcut backup digest mismatch for '$scPath' at '$scBakPath'."
                    continue
                }
                if ((-not $scPromoted) -and ($curScSha -eq $scOrigSha)) {
                    # Promotion never overwrote live file; original generation intact.
                    continue
                }
                if (-not $scPromoted) {
                    # Replace outcome unconfirmed and bytes differ from original -> UNCERTAIN!
                    $RestoreFailed = $true
                    $RestoreErrors += "Shortcut '$scPath' changed during unconfirmed replace; preserving live link, backup '$scBakPath', and undo ledger."
                    continue
                }
                if ($curScSha -ne $scWrittenSha) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Preserving user-edited shortcut '$scPath' and retaining prior backup at '$scBakPath'."
                    continue
                }
                Replace-FileVerified -SrcPath $scBakPath -DstPath $scPath -ExpectedCurrentSha256 $scWrittenSha -PlannedSha256 $scOrigSha
                if ((Get-FileSha256Hex $scPath) -ne $scOrigSha) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Shortcut restore digest mismatch for '$scPath'."
                }
            } else {
                # A03: For new links, NEVER delete a competing link whose creation is NOT established!
                if ($scState -eq "collision_not_moved") {
                    # Definite name collision before move succeeded: competing link is NOT ours -> preserve untouched!
                    continue
                }
                if (-not $scPromoted) {
                    # Interrupted/uncertain move: even if bytes match $scWrittenSha, creation is NOT established -> DO NOT delete!
                    $RestoreFailed = $true
                    $RestoreErrors += "Shortcut '$scPath' exists after unconfirmed move ($scState); refusing deletion and retaining undo ledger."
                    continue
                }
                $rmScRes = Remove-NewFileVerified -DstPath $scPath -PlannedSha256 $scWrittenSha -Label "shortcut"
                if (-not $rmScRes.Removed) {
                    $RestoreFailed = $true
                    $RestoreErrors += $rmScRes.Message
                    continue
                }
                if (Test-Path -LiteralPath $scPath) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Failed to remove newly created shortcut '$scPath'."
                }
            }
        } catch {
            $RestoreFailed = $true
            $RestoreErrors += "Failed shortcut rollback for '$scPath': $($_.Exception.Message)"
        }
    }

    # A30 / A04: Reconcile all persisted + in-memory file undo entries (new, replace, obsolete, manifest),
    # guarding EVERY read individually and matching against PLANNED hash!
    $allFileEntries = @($FileUndoEntries)
    if (($allFileEntries.Count -eq 0) -and (Test-Path -LiteralPath $FileUndoLedger)) {
        try {
            $loadedF = Get-Content -Raw -Encoding UTF8 -LiteralPath $FileUndoLedger | ConvertFrom-Json
            if ($null -ne $loadedF) {
                $allFileEntries = @($loadedF)
            }
        } catch {
            $RestoreFailed = $true
            $RestoreErrors += "Corrupt file undo ledger at '$FileUndoLedger'; preserving backups."
        }
    }

    for ($i = $allFileEntries.Count - 1; $i -ge 0; $i--) {
        $fEnt = $allFileEntries[$i]
        $fKind = [string]$fEnt.Kind
        $fDst = [string]$fEnt.Dst
        $fBak = [string]$fEnt.Bak
        $fOrigSha = [string]$fEnt.OrigSha256
        $fPlannedSha = [string]$fEnt.PlannedSha256
        $fMutated = [bool]$fEnt.Mutated
        if (-not $fDst) { continue }
        try {
            if ($fKind -eq "new") {
                if (-not (Test-Path -LiteralPath $fDst)) {
                    if ($fMutated) {
                        $RestoreFailed = $true
                        $RestoreErrors += "Newly promoted file '$fDst' missing during rollback (uncertain state)."
                    }
                    continue
                }
                if (-not $fMutated) {
                    $RestoreFailed = $true
                    $RestoreErrors += "File '$fDst' exists after unconfirmed creation; refusing deletion (uncertain state)."
                    continue
                }
                if (Test-IsReparsePoint $fDst) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Preserving reparse-point file '$fDst' during rollback."
                    continue
                }
                $rmNewRes = Remove-NewFileVerified -DstPath $fDst -PlannedSha256 $fPlannedSha -Label "newly created file"
                if (-not $rmNewRes.Removed) {
                    $RestoreFailed = $true
                    $RestoreErrors += $rmNewRes.Message
                    continue
                }
                if (Test-Path -LiteralPath $fDst) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Failed to remove newly staged file '$fDst'."
                }
            } elseif ($fKind -eq "obsolete") {
                if (-not $fMutated) {
                    if ((Test-Path -LiteralPath $fDst) -and (-not (Test-IsReparsePoint $fDst)) -and ((Get-FileSha256Hex $fDst) -eq $fOrigSha)) {
                        continue
                    }
                    if (Test-Path -LiteralPath $fDst) {
                        $RestoreFailed = $true
                        $RestoreErrors += "Obsolete file '$fDst' changed during unconfirmed removal; backup kept at '$fBak'."
                        continue
                    }
                } elseif (Test-Path -LiteralPath $fDst) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Preserving conflicting file at '$fDst' where obsolete file was retired; backup kept at '$fBak'."
                    continue
                }
                if (-not $fBak -or -not (Test-Path -LiteralPath $fBak) -or ((Get-FileSha256Hex $fBak) -ne $fOrigSha)) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Backup missing or unreadable for retired file '$fDst' at '$fBak'."
                    continue
                }
                Ensure-DirectoryLiteral (Split-Path -Parent $fDst)
                Copy-FileNoReplace -SrcPath $fBak -DstPath $fDst
                if (-not (Test-Path -LiteralPath $fDst) -or ((Get-FileSha256Hex $fDst) -ne $fOrigSha)) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Restored obsolete file verification failed for '$fDst'."
                }
            } elseif ($fKind -eq "preserved_user_edit") {
                continue
            } elseif ($fKind -eq "replace") {
                if (-not $fBak -or -not (Test-Path -LiteralPath $fBak)) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Backup missing for '$fDst' at '$fBak'."
                    continue
                }
                $bakSha = Get-FileSha256Hex $fBak
                if ($bakSha -ne $fOrigSha) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Backup digest mismatch for '$fDst' at '$fBak'."
                    continue
                }
                if (-not (Test-Path -LiteralPath $fDst) -or (Test-IsReparsePoint $fDst)) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Preserving missing/reparse replaced file '$fDst'; backup kept at '$fBak'."
                    continue
                }
                $curFSha = Get-FileSha256Hex $fDst
                if ((-not $fMutated) -and ($curFSha -eq $fOrigSha)) {
                    continue
                }
                if ((-not $fMutated) -and ($curFSha -ne $fOrigSha)) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Preserving modified file '$fDst' after unconfirmed replace; backup kept at '$fBak'."
                    continue
                }
                if ($curFSha -ne $fPlannedSha) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Preserving modified file '$fDst' during rollback (digest differs from planned digest); backup kept at '$fBak'."
                    continue
                }
                Replace-FileVerified -SrcPath $fBak -DstPath $fDst -ExpectedCurrentSha256 $fPlannedSha -PlannedSha256 $fOrigSha
                if (-not (Test-Path -LiteralPath $fDst) -or ((Get-FileSha256Hex $fDst) -ne $fOrigSha)) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Restored file verification failed for '$fDst'."
                }
            }
        } catch {
            $RestoreFailed = $true
            $RestoreErrors += "Failed to rollback '$fDst': $($_.Exception.Message)"
        }
    }

    # A04: Pointer rollback ALWAYS executes even if earlier backup reads failed!
    if ($BundleAttempted -or $BundleActivated) {
        $HasPersistedReceipt = $false
        try { $HasPersistedReceipt = (Test-Path -LiteralPath $ActivationReceiptFile) } catch { $HasPersistedReceipt = $false }
        if (-not $HasPersistedReceipt) {
            $curActiveSha = "__UNREADABLE__"
            try {
                $curActiveSha = if ((Test-Path -LiteralPath $ActiveReleasePath) -and (-not (Test-IsReparsePoint $ActiveReleasePath))) {
                    Get-FileSha256Hex $ActiveReleasePath
                } else {
                    ""
                }
            } catch {
                $RestoreFailed = $true
                $RestoreErrors += "Failed inspecting active_release.json during rollback: $($_.Exception.Message)"
            }
            if ((-not $BundleActivated) -and ($curActiveSha -eq $PreActivateActiveReleaseSha)) {
                $ActivationRollbackPending = $false
            } else {
                $RestoreFailed = $true
                $RestoreErrors += "Expected locked activation_receipt missing at '$ActivationReceiptFile' while active_release state is uncertain."
            }
        } elseif (-not $StagePy -or -not (Test-Path -LiteralPath (Join-Path $RollbackHelperApp "maya_app"))) {
            $RestoreFailed = $true
            $RestoreErrors += "Python runtime or intact rollback helper unavailable; recovery receipt preserved at '$ActivationReceiptFile'."
        } else {
            try {
                $rbRes = Invoke-ActiveReleaseLockedOp -PyExe $StagePy -AppDir $RollbackHelperApp -DataRoot $DataDir -OpMode "rollback" -ReceiptFile $ActivationReceiptFile
                if ($rbRes.Code -ne 0) {
                    $RestoreFailed = $true
                    $RestoreErrors += "Failed to rollback active_release.json under lock: $($rbRes.Output)"
                } else {
                    $rbLastLine = ($rbRes.Output -split "`r?`n")[-1].Trim()
                    $rbParsed = $rbLastLine | ConvertFrom-Json
                    if ($rbParsed -and ($rbParsed.classified -eq $true) -and ($rbParsed.cleanup_authorized -eq $true)) {
                        $ActivationRollbackPending = $false
                    } else {
                        $RestoreFailed = $true
                        $RestoreErrors += "Activation rollback did not authorize cleanup (outcome=$($rbRes.Output)); preserving receipt and rollback helper."
                    }
                }
            } catch {
                $RestoreFailed = $true
                $RestoreErrors += "Exception invoking locked activation rollback: $($_.Exception.Message)"
            }
        }
    }

    for ($dIdx = $CreatedNewDirs.Count - 1; $dIdx -ge 0; $dIdx--) {
        $nd = $CreatedNewDirs[$dIdx]
        if ($nd -and (Test-Path -LiteralPath $nd)) {
            if ((Get-ChildItem -LiteralPath $nd -Force -ErrorAction SilentlyContinue).Count -eq 0) {
                try { Remove-Item -Force -LiteralPath $nd } catch {}
            }
        }
    }
    if ($RestoreFailed -or $ActivationRollbackPending) {
        $BackupCleanupAllowed = $false
        $recLines = @("MayaEngine install rollback encountered errors; recovery backup preserved at: $TxnBackup") + $RestoreErrors
        try {
            Write-DurableTextFile -Path (Join-Path $TxnBackup "RECOVERY.txt") -Text ($recLines -join "`r`n")
        } catch {}
        throw "Install failed ($($OrigErr.Exception.Message)) AND rollback was incomplete; recovery backup preserved at '$TxnBackup': $($RestoreErrors -join '; ')"
    }
    # A04: Permit backup deletion ONLY after explicit verified completion of ALL rollback phases!
    $BackupCleanupAllowed = $true
    $RollbackStatus = "complete"
    throw $OrigErr
} finally {
    if (Test-Path -LiteralPath $TxnStage) {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue -LiteralPath $TxnStage
    }
    if ($BackupCleanupAllowed -and (Test-Path -LiteralPath $TxnBackup)) {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue -LiteralPath $TxnBackup
    }
}

Write-Output "MayaEngine 2.0.2 installed cleanly to $InstallDir (probes_executed=$ProbesExecuted; ed25519_backend=$InnerEd25519Backend)"
exit 0

} finally {
    Release-SharedByteLock -LockStream $PrefixLockStream
}
} catch {
    # Include preflight failures and the final transaction error (including any rollback errors).
    try {
        if (-not $ErrorLogPath) {
            $ErrorLogPath = Join-Path $env:TEMP "MayaEngine-install-error.log"
        }
        $Diagnostic = @(
            [DateTime]::UtcNow.ToString("o")
            $_.Exception.Message
            "Rollback: $RollbackStatus"
        ) -join "`r`n"
        [System.IO.File]::WriteAllText($ErrorLogPath, $Diagnostic, (New-Object System.Text.UTF8Encoding($false)))
    } catch {
        # A logging failure must never replace the installation error.
    }
    throw
}
