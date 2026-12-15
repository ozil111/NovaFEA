@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM Get workspace directory from script location
for %%i in ("%~dp0.") do set "SCRIPT_DIR=%%~fi"
set "WORKSPACE=%SCRIPT_DIR%\.."
cd /d "%WORKSPACE%"
set "WORKSPACE=%cd%"

echo WORKSPACE directory: %WORKSPACE%

REM Install x64-windows version
echo Installing x64-windows version...
vcpkg install --triplet=x64-windows
if errorlevel 1 (
    echo [ERROR] x64-windows installation failed
    exit /b 1
)

REM Copy x64-windows to workspace root as backup
echo Copying x64-windows folder to workspace root...
robocopy "%WORKSPACE%\vcpkg_installed\x64-windows" "%WORKSPACE%\x64-windows" /E /R:0 /W:0 /IS /IT
if errorlevel 8 (
    echo [ERROR] Failed to copy x64-windows
    exit /b 1
)

REM Install x64-mingw-dynamic version (GCC-built MinGW libs)
REM Disabled: vcpkg's bundled CMake cannot detect the MinGW compiler on this machine
REM (CMAKE_SYSTEM_NAME=MinGW reports "System is unknown to cmake" and it falls back to MSVC cl.exe),
REM so this step always fails and aborts the script. Only needed for the gcc / gcc-release presets.
REM echo Installing x64-mingw-dynamic version...
REM vcpkg install --triplet=x64-mingw-dynamic
REM if errorlevel 1 (
REM     echo [ERROR] x64-mingw-dynamic installation failed
REM     exit /b 1
REM )

REM Install x64-mingw-clang-dynamic (Clang-built MinGW libs; requires MinGW on PATH for linker/windres)
if not defined VCPKG_LLVM_ROOT set "VCPKG_LLVM_ROOT=D:\Program Files\LLVM"
REM Prepend LLVM bin so vcpkg compiler detection and the triplet toolchain agree (avoids another clang earlier on PATH)
set "PATH=%VCPKG_LLVM_ROOT%\bin;%PATH%"
echo Installing x64-mingw-clang-dynamic version...
echo Using VCPKG_LLVM_ROOT=%VCPKG_LLVM_ROOT% ^(override PATH order; set VCPKG_LLVM_ROOT if needed^)
vcpkg install --triplet=x64-mingw-clang-dynamic --overlay-triplets="%WORKSPACE%\vcpkg-triplets"
if errorlevel 1 (
    echo [ERROR] x64-mingw-clang-dynamic installation failed
    exit /b 1
)

REM Restore x64-windows from backup
echo Restoring x64-windows folder...
robocopy "%WORKSPACE%\x64-windows" "%WORKSPACE%\vcpkg_installed\x64-windows" /E /R:0 /W:0 /IS /IT
if errorlevel 8 (
    echo [ERROR] Failed to restore x64-windows
    exit /b 1
)

REM Clean up temporary backup directory
echo Cleaning up temporary backup directory...
if exist "%WORKSPACE%\x64-windows" (
    rmdir /s /q "%WORKSPACE%\x64-windows"
    if errorlevel 1 (
        echo [WARNING] Failed to remove temporary x64-windows directory
    ) else (
        echo Temporary backup directory removed successfully
    )
)

echo All operations completed successfully!
endlocal