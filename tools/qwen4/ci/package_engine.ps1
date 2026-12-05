# Project Maya - qwen4moe
#
# Package maya-qwen4moe.exe for the release: the exe, the runtime DLLs cmake copied beside it (amdhip64*.dll and the
# rest for HIP, sycl*.dll and the rest for SYCL; none for CUDA, whose cudart is linked statically) and the Visual C++
# runtime the exe imports, app-local. The zip then starts on a Windows PC that has the GPU driver but neither the
# toolkit nor the Visual C++ redistributable installed: the repo builds with the dynamic CRT (CMakeLists.txt sets
# MultiThreaded only under MAYA_PORTABLE, which its MSVC test alone does not give the HIP job's clang or the SYCL job's
# icx), so vcruntime140*.dll and msvcp140*.dll have to travel with it.
#
#   tools/qwen4/ci/package_engine.ps1 BUILD_DIR NAME OUT_DIR
#
#   BUILD_DIR  a build directory of tools/qwen4/ci/build_backend.ps1
#   NAME       the job's name ("cpu", "cuda12", ...); the zip is maya-qwen4moe-windows-NAME.zip
#   OUT_DIR    where the exe is staged and the zip written
#
# Under GitHub Actions the path of the zip also goes to the step output `zip` (GITHUB_OUTPUT).
# Output: the staged files with their sizes, then one line `packaged <zip> (<MiB> MiB, <n> files)`.
# Exit status: 0 when the zip is written, 1 when the build has no maya-qwen4moe.exe, the Visual C++ runtime cannot be
# found or the zip failed, 2 for a usage error.

$ErrorActionPreference = 'Stop'

if ($args.Count -ne 3) {
    [Console]::Error.WriteLine('package_engine: usage: tools/qwen4/ci/package_engine.ps1 BUILD_DIR NAME OUT_DIR')
    exit 2
}
$Build = $args[0]
$Name = $args[1]
$Out = $args[2]
if (-not (Test-Path -LiteralPath $Build)) {
    [Console]::Error.WriteLine("package_engine: no build directory $Build")
    exit 1
}

# ------------------------------------------------------------------------------------------------------------------
# the exe

$exe = Get-ChildItem -LiteralPath $Build -Recurse -File -Filter 'maya-qwen4moe.exe' -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notmatch '[\\/]CMakeFiles[\\/]' } | Select-Object -First 1
if (-not $exe) {
    [Console]::Error.WriteLine("package_engine: the build made no maya-qwen4moe.exe to package (in $Build)")
    exit 1
}

$stage = Join-Path $Out 'stage'
if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
$null = New-Item -ItemType Directory -Force -Path $stage
Copy-Item -LiteralPath $exe.FullName -Destination $stage

# the backend's runtime DLLs, which cmake/qwen4moe.cmake copies beside the exe (HIP, SYCL)
$beside = @(Get-ChildItem -LiteralPath $exe.DirectoryName -Filter '*.dll' -File)
foreach ($d in $beside) { Copy-Item -LiteralPath $d.FullName -Destination $stage }

# ------------------------------------------------------------------------------------------------------------------
# the Visual C++ runtime: the Microsoft.VC*.CRT folder of the newest Visual Studio installed, x64

function Find-CrtDlls {
    $roots = @()
    foreach ($v in @($env:VCToolsRedistDir, $env:VCINSTALLDIR)) {
        if ($v) { $roots += (Join-Path $v 'Redist\MSVC') }
    }
    # neither vcvarsall.bat nor setvars.bat has run in this step: ask Visual Studio's own locator (Get-VsWhere in
    # tools/qwen4/ci/build_backend.ps1) where its installation is
    $pf86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    if ($pf86) {
        $vswhere = Join-Path $pf86 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (Test-Path -LiteralPath $vswhere) {
            $inst = & $vswhere -latest -products '*' -property installationPath 2>$null | Select-Object -First 1
            if ($inst) { $roots += (Join-Path "$inst".Trim() 'VC\Redist\MSVC') }
        }
    }
    foreach ($root in $roots) {
        if (-not (Test-Path -LiteralPath $root)) { continue }
        # the newest toolset first, whatever the folder is called
        $dirs = @(Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | ForEach-Object {
                Get-ChildItem -LiteralPath (Join-Path $_.FullName 'x64') -Directory -Filter 'Microsoft.VC*.CRT' `
                    -ErrorAction SilentlyContinue
            })
        foreach ($d in $dirs) {
            $dlls = @(Get-ChildItem -LiteralPath $d.FullName -Filter '*.dll' -File -ErrorAction SilentlyContinue)
            if ($dlls.Count -gt 0) { return @{ dir = $d.FullName; dlls = $dlls } }
        }
    }
    return $null
}

$crt = Find-CrtDlls
if (-not $crt) {
    # the installed redistributable's own copies (the same bits): the runner's System32 has them, a clean PC need not
    $names = @('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll',
        'msvcp140_atomic_wait.dll', 'msvcp140_codecvt_ids.dll', 'concrt140.dll', 'vccorlib140.dll')
    $found = @($names | ForEach-Object { Join-Path $env:SystemRoot "System32\$_" } |
        Where-Object { Test-Path -LiteralPath $_ } | ForEach-Object { Get-Item -LiteralPath $_ })
    if ($found.Count -gt 0) {
        Write-Host 'no Microsoft.VC*.CRT folder of an installed Visual Studio: taking the Visual C++ runtime from the'
        Write-Host "runner's System32 ($($found.Count) DLLs of the installed redistributable)"
        $crt = @{ dir = (Join-Path $env:SystemRoot 'System32'); dlls = $found }
    }
}
if (-not $crt) {
    Write-Host 'no Visual C++ runtime found (no Microsoft.VC*.CRT folder of an installed Visual Studio): the zip would '
    Write-Host 'need the Visual C++ redistributable on the PC that runs it'
    exit 1
}
foreach ($d in $crt.dlls) { Copy-Item -LiteralPath $d.FullName -Destination $stage -Force }

# ------------------------------------------------------------------------------------------------------------------
# the zip

$zip = Join-Path $Out "maya-qwen4moe-windows-$Name.zip"
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }
Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $zip -Force
$files = @(Get-ChildItem -LiteralPath $stage -File)

Write-Host "maya-qwen4moe.exe from $($exe.FullName)"
Write-Host "Visual C++ runtime from $($crt.dir)"
Write-Host "packaged ${zip}:"
foreach ($f in $files) { Write-Host ("  {0} ({1} KiB)" -f $f.Name, [Math]::Round($f.Length / 1KB)) }
$size = [Math]::Round((Get-Item -LiteralPath $zip).Length / 1MB, 1)
Write-Host "packaged $zip ($size MiB, $($files.Count) files)"
if ($env:GITHUB_OUTPUT) { "zip=$zip" | Out-File -FilePath $env:GITHUB_OUTPUT -Encoding utf8 -Append }
exit 0
