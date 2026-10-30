param([string]$Experiment = 'F:/workspace/abaqus-research/local/experiments/s42-controlled-20261030')
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path "$PSScriptRoot/../../..").Path
$diagnosticExe = "$repoRoot/test_case/.work/diagnostics/s42_overlap/export_stiffness.exe"
New-Item -ItemType Directory -Path (Split-Path $diagnosticExe) -Force | Out-Null
& 'D:/Program Files/LLVM/bin/clang++.exe' '--target=x86_64-w64-windows-gnu' '-DENTT_ID_TYPE=std::uint64_t' '-std=gnu++20' '-O3' '-flto=thin' '-fuse-ld=lld' '-Wl,--gc-sections' "-I$repoRoot/data_center" "-I$repoRoot/system" "-isystem" "$repoRoot/vcpkg_installed/x64-mingw-clang-dynamic/include" '-isystem' "$repoRoot/vcpkg_installed/x64-mingw-clang-dynamic/include/eigen3" "$PSScriptRoot/export_stiffness.cpp" "$repoRoot/bin/Release/libnovafea_core.a" '-o' $diagnosticExe
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic exporter build failed' }
$env:PATH = "$repoRoot/bin/Release;$env:PATH"
& $diagnosticExe "$Experiment/mesh.json" "$PSScriptRoot/novafea_stiffness.bin"
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic stiffness export failed' }
