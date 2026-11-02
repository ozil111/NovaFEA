#!/bin/bash

echo "===== NovaFEA Build Script ====="

# Check if CMake is installed
if ! command -v cmake &> /dev/null; then
    echo "Error: CMake not found. Please install CMake and add it to your PATH."
    exit 1
fi

# Check if vcpkg is available
if [ -n "$VCPKG_ROOT" ] && [ ! -f "$VCPKG_ROOT/vcpkg" ]; then
    echo "Warning: vcpkg not found at \$VCPKG_ROOT=$VCPKG_ROOT. You may need to install dependencies manually."
fi

# Detect host platform (MSYS2/MinGW report MINGW*/MSYS*, i.e. still Windows)
UNAME_S="$(uname -s)"
case "$UNAME_S" in
    MINGW*|MSYS*|CYGWIN*) PLATFORM="Windows" ;;
    *) PLATFORM="$UNAME_S" ;;
esac

# Parse command line arguments
BUILD_TYPE="Debug"
BUILD_MODE="default"
PRESET_NAME="default"

while [[ $# -gt 0 ]]; do
    case $1 in
        --release)
            BUILD_TYPE="Release"
            shift
            ;;
        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        --msvc)
            BUILD_MODE="msvc"
            PRESET_NAME="msvc"
            shift
            ;;
        --msvc-release)
            BUILD_MODE="msvc_release"
            PRESET_NAME="msvc_release"
            BUILD_TYPE="Release"
            shift
            ;;
        --gcc)
            BUILD_MODE="gcc"
            PRESET_NAME="gcc"
            shift
            ;;
        --gcc-release)
            BUILD_MODE="gcc_release"
            PRESET_NAME="gcc-release"
            BUILD_TYPE="Release"
            shift
            ;;
        --rg)
            BUILD_MODE="rg"
            PRESET_NAME="rg"
            BUILD_TYPE="RelWithDebInfo"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Set preset name based on build mode and type
if [ "$BUILD_MODE" = "default" ]; then
    if [ "$BUILD_TYPE" = "Release" ]; then
        PRESET_NAME="release"
    else
        PRESET_NAME="default"
    fi
fi
if [ "$BUILD_MODE" = "gcc" ]; then
    if [ "$BUILD_TYPE" = "Release" ]; then
        PRESET_NAME="gcc-release"
    else
        PRESET_NAME="gcc"
    fi
fi

# --rg is a Windows-only profiling preset (CodeView/PDB via lld)
if [ "$PRESET_NAME" = "rg" ] && [ "$PLATFORM" != "Windows" ]; then
    echo "Error: --rg is Windows-only (CodeView/PDB profiling build)."
    exit 1
fi

# The default/gcc presets are Windows-only; on other hosts redirect them to the
# equivalent linux/ linux-release presets (Ninja + system GCC, x64-linux).
if [ "$PLATFORM" != "Windows" ]; then
    case "$PRESET_NAME" in
        default|gcc)     PRESET_NAME="linux" ;;
        release|gcc-release) PRESET_NAME="linux-release" ;;
    esac
fi

echo "Platform: $PLATFORM"
echo "Build type: $BUILD_TYPE"
echo "Build mode: $BUILD_MODE"
echo "Preset: $PRESET_NAME"

# Define the build directory based on the preset name for consistency
BUILD_DIR="build/$PRESET_NAME"

# Create build directory if it doesn't exist
if [ ! -d "$BUILD_DIR" ]; then
    mkdir -p "$BUILD_DIR"
fi

# Configure CMake
echo "Configuring CMake..."
cmake --preset "$PRESET_NAME"

if [ $? -ne 0 ]; then
    echo "CMake configuration failed"
    exit 1
fi

# Build
echo "Building..."
if [ "$BUILD_MODE" = "msvc_release" ]; then
    cmake --build "$BUILD_DIR" --config Release
elif [ "$BUILD_MODE" = "msvc" ]; then
    cmake --build "$BUILD_DIR" --config "$BUILD_TYPE"
else
    cmake --build "$BUILD_DIR"
fi

if [ $? -ne 0 ]; then
    echo "Build failed"
    exit 1
fi

# Tests are now handled separately by the test scripts

echo "Build completed successfully"
exit 0 