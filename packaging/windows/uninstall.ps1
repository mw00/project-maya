# SPDX-License-Identifier: MIT
# Clean per-user Windows uninstaller for MayaEngine v2.0.0 (strict ledger-verified ownership, P0-D1 / R3-14).
[CmdletBinding()]
param(
    [string]$InstallDir = "",
    [switch]$PurgeUserData,
    [switch]$PurgeModels,
    [switch]$SkipPathUpdate
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Test-IsReparsePoint {
    param([string]$PathToCheck)
    if (-not $PathToCheck -or -not (Test-Path -LiteralPath $PathToCheck)) { return $false }
    $item = Get-Item -LiteralPath $PathToCheck -Force -ErrorAction SilentlyContinue
    if (-not $item) { return $false }
    return (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
}

function Assert-AncestorsNoReparse {
    param([string]$TargetPath)
    if (-not $TargetPath) { throw "Empty path is disallowed." }
    $full = [System.IO.Path]::GetFullPath($TargetPath)
    $root = [System.IO.Path]::GetPathRoot($full)
    $cur = $full
    while ($cur -and $cur -ne $root) {
        if (Test-IsReparsePoint $cur) {
            throw "Refusing to uninstall through reparse point/junction: '$cur'"
        }
        $cur = Split-Path -Parent $cur
    }
}

function Normalize-WinPath {
    param([string]$RawPath)
    if (-not $RawPath) { return "" }
    try {
        return [System.IO.Path]::GetFullPath($RawPath).TrimEnd('\')
    } catch {
        return $RawPath.TrimEnd('\')
    }
}

function Test-PathSafeUnderRoot {
    param([string]$RootDir, [string]$CandidatePath)
    if (-not $RootDir -or -not $CandidatePath) { return $false }
    if (Test-IsReparsePoint $RootDir) { return $false }
    if (-not (Test-Path -LiteralPath $CandidatePath)) { return $false }
    $rootNorm = [System.IO.Path]::GetFullPath($RootDir).TrimEnd('\') + '\'
    $candNorm = [System.IO.Path]::GetFullPath($CandidatePath)
    if (-not $candNorm.StartsWith($rootNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $false
    }
    $rel = $candNorm.Substring($rootNorm.Length)
    $cur = $rootNorm.TrimEnd('\')
    foreach ($seg in ($rel -split '[\\/]')) {
        if (-not $seg -or $seg -eq '.' -or $seg -eq '..') { return $false }
        $cur = Join-Path $cur $seg
        if (Test-IsReparsePoint $cur) { return $false }
    }
    return $true
}

function Get-FileSha256Hex {
    param([string]$FilePath)
    return (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
}

if (-not ("MayaUninstallDirSync" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

public static class MayaUninstallDirSync {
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

$script:FsyncUnsupportedFallbacks = @()
function Invoke-SyncDirectory {
    param([string]$DirPath)
    if ($DirPath -and (Test-Path -LiteralPath $DirPath)) {
        $okSync = [MayaUninstallDirSync]::SyncDirectory($DirPath)
        if (-not $okSync) {
            $script:FsyncUnsupportedFallbacks += "dir_fsync_unsupported:$DirPath"
            Write-Warning "Directory flush unsupported on filesystem for '$DirPath' (explicit fallback)."
        }
        return $okSync
    }
    return $true
}

function Acquire-AlignedByteLock {
    param([string]$LockPath, [int]$TimeoutSeconds = 30)
    # N09: Align Windows lock contention handling directly with manager.py (FileShare.ReadWrite + byte-0 Lock + retry)!
    if (Test-IsReparsePoint $LockPath) {
        throw "Refusing purge/uninstall through reparse point lock file: '$LockPath'"
    }
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ($true) {
        $fs = $null
        try {
            if (Test-IsReparsePoint $LockPath) {
                throw "Refusing purge/uninstall through reparse point lock file: '$LockPath'"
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
                throw "Timed out waiting for shared lock at '$LockPath'."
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

function Release-AlignedByteLock {
    param($LockStream)
    if ($null -ne $LockStream) {
        try { $LockStream.Unlock(0, 1) } catch {}
        try { $LockStream.Close() } catch {}
        try { $LockStream.Dispose() } catch {}
    }
}

if (-not $InstallDir) {
    $InstallDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}
Assert-AncestorsNoReparse $InstallDir
$InstallDir = (Resolve-Path -LiteralPath $InstallDir).Path
$PrefixLockPath = Join-Path $InstallDir ".prefix.lock"
$PrefixLockStream = Acquire-AlignedByteLock -LockPath $PrefixLockPath -TimeoutSeconds 30

try {
$ManifestPath = Join-Path $InstallDir "install_manifest.json"

# Fail closed if ownership ledger is missing, reparse-linked, or corrupt (NEVER delete whole directories blindly, P0-D1).
if (-not (Test-Path -LiteralPath $ManifestPath) -or -not (Test-PathSafeUnderRoot -RootDir $InstallDir -CandidatePath $ManifestPath)) {
    throw "Refusing to uninstall '$InstallDir': verified install_manifest.json ownership ledger is missing or unsafe."
}

$Manifest = Get-Content -Raw -Encoding UTF8 -LiteralPath $ManifestPath | ConvertFrom-Json
if (-not $Manifest -or -not $Manifest.owned_file_hashes) {
    throw "Refusing to uninstall '$InstallDir': install_manifest.json is missing required SHA-256 owned_file_hashes inventory."
}

# Validate every hash entry upfront (NEVER tolerate missing or malformed hashes, P0-D1).
$ValidatedHashes = [ordered]@{}
foreach ($prop in $Manifest.owned_file_hashes.PSObject.Properties) {
    $relFile = [string]$prop.Name
    $expHash = ([string]$prop.Value).Trim().ToLowerInvariant()
    if (-not $relFile -or $relFile.Contains("..") -or $relFile.StartsWith("\") -or $relFile.StartsWith("/")) {
        throw "Refusing to uninstall '$InstallDir': unsafe relative path '$relFile' in install_manifest.json."
    }
    if (-not ($expHash -match '^[0-9a-f]{64}$')) {
        throw "Refusing to uninstall '$InstallDir': missing or invalid SHA-256 hash for '$relFile' in install_manifest.json."
    }
    $ValidatedHashes[$relFile] = $expHash
}
if ($ValidatedHashes.Count -eq 0) {
    throw "Refusing to uninstall '$InstallDir': install_manifest.json contains an empty owned_file_hashes ledger."
}

# A31: Validate ALL planned side effects (PATH entry & optional data-root purge) UP FRONT BEFORE deleting any files or ledger!
$RecordedPathEntry = if ($Manifest.path_entry) { [string]$Manifest.path_entry } else { "" }
$ExpectedBinNorm = Normalize-WinPath (Join-Path $InstallDir "bin")
$RecPathNorm = ""
if (-not $SkipPathUpdate -and $RecordedPathEntry) {
    $RecPathNorm = Normalize-WinPath $RecordedPathEntry
    if (-not $RecPathNorm.Equals($ExpectedBinNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to modify User PATH: recorded path_entry '$RecordedPathEntry' does not match verified install bin directory '$ExpectedBinNorm'."
    }
}

$ValidatedPurgeDataDir = $null
if ($PurgeUserData) {
    $ValidatedPurgeDataDir = $InstallDir
    if ($Manifest.data_dir) {
        Assert-AncestorsNoReparse ([string]$Manifest.data_dir)
        $candDataNorm = Normalize-WinPath ([string]$Manifest.data_dir)
        $allowedDataRoots = @(
            (Normalize-WinPath $InstallDir),
            (Normalize-WinPath (Join-Path $env:LOCALAPPDATA "MayaEngine"))
        )
        if ($env:MAYA_DATA_DIR) {
            $allowedDataRoots += (Normalize-WinPath $env:MAYA_DATA_DIR)
        }
        $dataAllowed = $false
        foreach ($ar in $allowedDataRoots) {
            if ($ar -and $candDataNorm.Equals($ar, [System.StringComparison]::OrdinalIgnoreCase)) {
                $dataAllowed = $true
                break
            }
        }
        if (-not $dataAllowed) {
            throw "Refusing to purge unverified data_dir '$($Manifest.data_dir)' recorded in manifest."
        }
        $ValidatedPurgeDataDir = $candDataNorm
    }
}

$SkippedUnowned = @()

# Remove ONLY shortcuts with verified SHA-256 ledger ownership under Programs/Desktop (never by name alone, P0-D1).
$AllowedShortcutRoots = @(
    [Environment]::GetFolderPath("Programs"),
    [Environment]::GetFolderPath("Desktop")
)
if ($Manifest.owned_shortcuts) {
    foreach ($scRec in @($Manifest.owned_shortcuts)) {
        $sc = [string]$scRec.path
        $scExpHash = ([string]$scRec.sha256).Trim().ToLowerInvariant()
        if (-not $sc -or -not ($sc -like "*MayaEngine.lnk") -or -not ($scExpHash -match '^[0-9a-f]{64}$')) {
            if ($sc) { $SkippedUnowned += $sc }
            continue
        }
        if (-not (Test-Path -LiteralPath $sc)) { continue }
        $inOwnedRoot = $false
        foreach ($r in $AllowedShortcutRoots) {
            if ($r -and (Test-PathSafeUnderRoot -RootDir $r -CandidatePath $sc)) {
                $inOwnedRoot = $true
                break
            }
        }
        if (-not $inOwnedRoot) {
            $SkippedUnowned += $sc
            continue
        }
        if ((Get-FileSha256Hex $sc) -ne $scExpHash) {
            $SkippedUnowned += $sc
            continue
        }
        Remove-Item -Force -LiteralPath $sc
    }
}

# A31: Remove ONLY verified ledger-owned files, deferring uninstall.ps1 until AFTER PATH & optional purge succeed!
$DeferredUninstallerHash = $null
foreach ($relFile in $ValidatedHashes.Keys) {
    $expHash = $ValidatedHashes[$relFile]
    if ($relFile.Replace('/', '\').TrimStart('\').Equals("uninstall.ps1", [System.StringComparison]::OrdinalIgnoreCase)) {
        $DeferredUninstallerHash = $expHash
        continue
    }
    $target = Join-Path $InstallDir $relFile
    if (-not (Test-Path -LiteralPath $target)) { continue }
    if (-not (Test-PathSafeUnderRoot -RootDir $InstallDir -CandidatePath $target)) {
        $SkippedUnowned += $relFile
        continue
    }
    $item = Get-Item -LiteralPath $target -Force -ErrorAction SilentlyContinue
    if (-not $item -or $item.PSIsContainer) {
        $SkippedUnowned += $relFile
        continue
    }
    $actualHash = Get-FileSha256Hex $target
    if ($actualHash -ne $expHash) {
        # Preserve user-modified or replaced files instead of deleting blindly.
        $SkippedUnowned += $relFile
        continue
    }
    Remove-Item -Force -LiteralPath $target
}

# Clean ONLY compiled bytecode files (*.pyc, *.pyo) inside __pycache__ under owned app/runtime, then prune empty dirs.
$AllowedOwnedDirs = @("app", "bin", "runtime")
$OwnedDirs = @()
if ($Manifest.owned_dirs) {
    $OwnedDirs = @($Manifest.owned_dirs | Where-Object { $AllowedOwnedDirs -contains $_ })
}
foreach ($relDir in $OwnedDirs) {
    $rootSub = Join-Path $InstallDir $relDir
    if (-not (Test-PathSafeUnderRoot -RootDir $InstallDir -CandidatePath $rootSub)) { continue }
    if ($relDir -in @("app", "runtime")) {
        foreach ($cacheDir in (Get-ChildItem -LiteralPath $rootSub -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue)) {
            if (-not (Test-PathSafeUnderRoot -RootDir $InstallDir -CandidatePath $cacheDir.FullName)) { continue }
            foreach ($pyc in (Get-ChildItem -LiteralPath $cacheDir.FullName -File -ErrorAction SilentlyContinue)) {
                if (($pyc.Extension -in @(".pyc", ".pyo")) -and (Test-PathSafeUnderRoot -RootDir $InstallDir -CandidatePath $pyc.FullName)) {
                    Remove-Item -Force -LiteralPath $pyc.FullName -ErrorAction SilentlyContinue
                }
            }
        }
    }
    $subDirs = @(Get-ChildItem -LiteralPath $rootSub -Recurse -Directory -ErrorAction SilentlyContinue | Sort-Object { $_.FullName.Length } -Descending)
    foreach ($sd in $subDirs) {
        if ((Test-PathSafeUnderRoot -RootDir $InstallDir -CandidatePath $sd.FullName) -and ((Get-ChildItem -LiteralPath $sd.FullName -Force -ErrorAction SilentlyContinue).Count -eq 0)) {
            Remove-Item -Force -LiteralPath $sd.FullName -ErrorAction SilentlyContinue
        }
    }
    if ((Test-PathSafeUnderRoot -RootDir $InstallDir -CandidatePath $rootSub) -and ((Get-ChildItem -LiteralPath $rootSub -Force -ErrorAction SilentlyContinue).Count -eq 0)) {
        Remove-Item -Force -LiteralPath $rootSub -ErrorAction SilentlyContinue
    }
}

# Remove ONLY a pre-validated PATH entry owned by THIS installation (A31 / R3-14).
if (-not $SkipPathUpdate -and $RecPathNorm) {
    $CurPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($CurPath) {
        $Kept = @()
        foreach ($p in ($CurPath -split ";")) {
            if (-not $p) { continue }
            if (-not (Normalize-WinPath $p).Equals($RecPathNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
                $Kept += $p
            }
        }
        [Environment]::SetEnvironmentVariable("Path", ($Kept -join ";"), "User")
    }
}

$ModelsPreserved = $true
$PreservedRecoveryBackups = @()
# N08: Preserve unresolved recovery backup directories (containing RECOVERY.txt or RECOVERY.json) intact!
foreach ($recCand in (Get-ChildItem -LiteralPath $InstallDir -Directory -Force -ErrorAction SilentlyContinue | Where-Object { $_.Name -like ".backup-*" })) {
    if ((Test-Path -LiteralPath (Join-Path $recCand.FullName "RECOVERY.txt")) -or (Test-Path -LiteralPath (Join-Path $recCand.FullName "RECOVERY.json"))) {
        $PreservedRecoveryBackups += $recCand.FullName
    }
}

if ($PurgeUserData -and $ValidatedPurgeDataDir) {
    # N08 / N09: Coordinate purge under aligned shared .install.lock (FileShare.ReadWrite + byte-0 Lock),
    # durably retire ALL centralized journal/receipt/temp files (single-dot AND double-dot!) + sync parent dir
    # BEFORE deleting any purge targets, and NEVER unlink .install.lock so concurrent/subsequent openers share one lock!
    $LockPath = Join-Path $ValidatedPurgeDataDir ".install.lock"
    $LockStream = Acquire-AlignedByteLock -LockPath $LockPath -TimeoutSeconds 30
    try {
        $ExactTxnNames = @(".pending_commit.json", ".prepared_activation_receipt.json", "activation_receipt.json")
        $TmpTxnPatterns = @(
            ".pending_commit.json.tmp.*",
            "..pending_commit.json.tmp.*",
            ".prepared_activation_receipt.json.tmp.*",
            "..prepared_activation_receipt.json.tmp.*",
            ".activation_receipt.json.tmp.*",
            "activation_receipt.json.tmp.*"
        )

        # 1. Retire ALL transaction journal/receipt files & pending temp files FIRST (strict enumeration, NO -File filter so unexpected directories are rejected, N08)!
        foreach ($journalRel in $ExactTxnNames) {
            $jTarget = Join-Path $ValidatedPurgeDataDir $journalRel
            if (Test-Path -LiteralPath $jTarget) {
                if (Test-IsReparsePoint $jTarget) {
                    Remove-Item -Force -ErrorAction Stop -LiteralPath $jTarget
                } elseif (Test-PathSafeUnderRoot -RootDir $ValidatedPurgeDataDir -CandidatePath $jTarget) {
                    $jItem = Get-Item -LiteralPath $jTarget -Force -ErrorAction Stop
                    if ($jItem.PSIsContainer) {
                        throw "Unexpected non-file transaction artifact directory during purge retirement: '$jTarget'"
                    }
                    Remove-Item -Force -ErrorAction Stop -LiteralPath $jTarget
                } else {
                    throw "Refusing unsafe transaction artifact path during purge: '$jTarget'"
                }
            }
        }
        $rootItems = @(Get-ChildItem -LiteralPath $ValidatedPurgeDataDir -Force -ErrorAction Stop)
        foreach ($rf in $rootItems) {
            $matchedTmp = $false
            foreach ($pat in $TmpTxnPatterns) {
                if ($rf.Name -like $pat) {
                    $matchedTmp = $true
                    break
                }
            }
            if ($matchedTmp) {
                if (Test-IsReparsePoint $rf.FullName) {
                    Remove-Item -Force -ErrorAction Stop -LiteralPath $rf.FullName
                } elseif (Test-PathSafeUnderRoot -RootDir $ValidatedPurgeDataDir -CandidatePath $rf.FullName) {
                    if ($rf.PSIsContainer) {
                        throw "Unexpected non-file transaction temp directory during purge retirement: '$($rf.FullName)'"
                    }
                    Remove-Item -Force -ErrorAction Stop -LiteralPath $rf.FullName
                } else {
                    throw "Refusing unsafe transaction temp path during purge: '$($rf.FullName)'"
                }
            }
        }

        # N08: Strict durable Windows parent directory sync BEFORE deleting any purge targets (always runs even on retries with 0 targets; error 5 fails purge)!
        $null = Invoke-SyncDirectory $ValidatedPurgeDataDir

        foreach ($journalRel in $ExactTxnNames) {
            $chk = Join-Path $ValidatedPurgeDataDir $journalRel
            if (Test-Path -LiteralPath $chk) {
                throw "Failed to retire '$journalRel' before purge; aborting target deletion."
            }
        }
        $leftoverTmps = @(Get-ChildItem -LiteralPath $ValidatedPurgeDataDir -Force -ErrorAction Stop | Where-Object {
            $n = $_.Name
            $hit = $false
            foreach ($pat in $TmpTxnPatterns) { if ($n -like $pat) { $hit = $true; break } }
            $hit
        })
        if ($leftoverTmps.Count -gt 0) {
            throw "Failed to retire transaction temp artifact '$($leftoverTmps[0].Name)' before purge; aborting target deletion."
        }

        # 2. Delete purge targets while holding .install.lock (preserving unresolved recovery backups).
        $PurgeTargets = @("releases", "release_meta", "active", "downloads", "cache", "logs", "config", "quarantine", "active_release.json", "library.json")
        if ($PurgeModels) {
            $PurgeTargets += "models"
        }
        foreach ($rel in $PurgeTargets) {
            $target = Join-Path $ValidatedPurgeDataDir $rel
            if (Test-PathSafeUnderRoot -RootDir $ValidatedPurgeDataDir -CandidatePath $target) {
                Remove-Item -Recurse -Force -LiteralPath $target
                if ($rel -eq "models" -and -not (Test-Path -LiteralPath $target)) {
                    $ModelsPreserved = $false
                }
            }
        }
        Invoke-SyncDirectory $ValidatedPurgeDataDir
    } finally {
        Release-AlignedByteLock -LockStream $LockStream
    }
    # N09: Keep .install.lock stable in place (NEVER unlink active lock file during purge)!
}

# A31: Remove the uninstaller entry point and ownership ledger VERY LAST after files, PATH, and optional purge succeed!
if ($DeferredUninstallerHash) {
    $UninstTarget = Join-Path $InstallDir "uninstall.ps1"
    if ((Test-Path -LiteralPath $UninstTarget) -and (Test-PathSafeUnderRoot -RootDir $InstallDir -CandidatePath $UninstTarget)) {
        $uItem = Get-Item -LiteralPath $UninstTarget -Force -ErrorAction SilentlyContinue
        if ($uItem -and (-not $uItem.PSIsContainer)) {
            if ((Get-FileSha256Hex $UninstTarget) -eq $DeferredUninstallerHash) {
                Remove-Item -Force -LiteralPath $UninstTarget
            } else {
                $SkippedUnowned += "uninstall.ps1"
            }
        }
    }
}
if (Test-PathSafeUnderRoot -RootDir $InstallDir -CandidatePath $ManifestPath) {
    Remove-Item -Force -LiteralPath $ManifestPath
}
Invoke-SyncDirectory $InstallDir

if ($ModelsPreserved) {
    Write-Output "MayaEngine uninstalled from $InstallDir (user models preserved; skipped_unowned=$($SkippedUnowned.Count); preserved_recovery=$($PreservedRecoveryBackups.Count); fsync_fallbacks=$($script:FsyncUnsupportedFallbacks.Count))."
} else {
    Write-Output "MayaEngine uninstalled from $InstallDir (user models purged as requested; skipped_unowned=$($SkippedUnowned.Count); preserved_recovery=$($PreservedRecoveryBackups.Count); fsync_fallbacks=$($script:FsyncUnsupportedFallbacks.Count))."
}
exit 0

} finally {
    Release-AlignedByteLock -LockStream $PrefixLockStream
}
