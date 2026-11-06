cmake_minimum_required(VERSION 3.19)

# Set CMake policy
cmake_policy(SET CMP0167 NEW)

# Disable automatic vcpkg install
set(VCPKG_MANIFEST_INSTALL OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set vcpkg toolchain file path.
# Windows keeps the historical hardcoded location; on other platforms honour
# $VCPKG_ROOT (or a vcpkg on PATH) so no machine-specific path is committed.
if(DEFINED ENV{VCPKG_ROOT} AND EXISTS "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake")
    set(NOVAFEA_DEFAULT_VCPKG_TOOLCHAIN "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake")
else()
    # Fall back to a vcpkg executable reachable from PATH, then to the
    # historical Windows location.
    find_program(NOVAFEA_VCPKG_EXECUTABLE NAMES vcpkg vcpkg.exe)
    if(NOVAFEA_VCPKG_EXECUTABLE)
        get_filename_component(NOVAFEA_VCPKG_ROOT_DIR "${NOVAFEA_VCPKG_EXECUTABLE}" DIRECTORY)
        set(NOVAFEA_DEFAULT_VCPKG_TOOLCHAIN "${NOVAFEA_VCPKG_ROOT_DIR}/scripts/buildsystems/vcpkg.cmake")
    else()
        set(NOVAFEA_DEFAULT_VCPKG_TOOLCHAIN "D:/Document/vcpkg/scripts/buildsystems/vcpkg.cmake")
    endif()
endif()
set(CMAKE_TOOLCHAIN_FILE "${NOVAFEA_DEFAULT_VCPKG_TOOLCHAIN}" CACHE STRING "Vcpkg toolchain file")

# Set vcpkg installation path - dynamically based on triplet
if(DEFINED VCPKG_TARGET_TRIPLET)
    set(NOVAFEA_VCPKG_TRIPLET "${VCPKG_TARGET_TRIPLET}")
elseif(WIN32)
    set(NOVAFEA_VCPKG_TRIPLET "x64-mingw-dynamic")
else()
    set(NOVAFEA_VCPKG_TRIPLET "x64-linux")
endif()
set(CMAKE_PREFIX_PATH "${CMAKE_SOURCE_DIR}/vcpkg_installed/${NOVAFEA_VCPKG_TRIPLET}" "${CMAKE_PREFIX_PATH}")

# Project name and C++ standard
project(NovaFEA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set output directories
if(MSVC)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin/msvc)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin/msvc)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin/msvc)
else()
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin/${CMAKE_BUILD_TYPE})
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin/${CMAKE_BUILD_TYPE})
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin/${CMAKE_BUILD_TYPE})
endif()

# MSVC specific settings
if(MSVC)
    add_compile_options(/utf-8 /bigobj)
    add_definitions(-D_USE_MATH_DEFINES)
    # Generated kernels use the GCC/Clang spelling __restrict__ (trailing
    # underscores); MSVC only supports __restrict. Map it at compile time.
    add_compile_definitions(__restrict__=__restrict)
endif()

# MinGW ABI on Windows (GCC or Clang): support for large object files (resolves 'too many sections')
# This resolves compilation errors caused by large header libraries like nlohmann/json.hpp
if(WIN32 AND NOT MSVC)
    add_compile_options(-Wa,-mbig-obj)
endif()

# Set default build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

# Include header directories
include_directories(${CMAKE_SOURCE_DIR}/data_center)
include_directories(${CMAKE_SOURCE_DIR}/system)

# Find dependencies
find_package(spdlog CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
# NOTE: package names must match the case of the installed config files
# (Eigen3Config.cmake / EnTTConfig.cmake). Windows filesystems are
# case-insensitive so a lowercase name works there, but it fails on Linux.
find_package(Eigen3 CONFIG REQUIRED)
find_package(metis CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(EnTT CONFIG REQUIRED)
find_package(tinyxml2 CONFIG REQUIRED)

# MKL Pardiso (可选): SparseLU 的加速后端, 找不到 MKL 时回退 Eigen::SparseLU。
# MKL_ROOT 指向包含 MKLConfig.cmake 的前缀 (本机用 NovaFEA-perf/.venv 里 pip 的 mkl-devel)。
# Eigen 3.4 SparseMatrix 的 StorageIndex=int, 必须 LP64 接口;
# NovaFea 自身链接 GNU OpenMP(libgomp), MKL 线程层需用 gnu_thread 避免与 intel 的 iomp5 混用。
set(MKL_INTERFACE lp64)
set(MKL_THREADING gnu_thread)
set(MKL_LINK dynamic)
find_package(MKL CONFIG QUIET PATHS "$ENV{MKL_ROOT}")

# OpenMP (nonlinearstatic 单元级并行; 可选, 找不到时源码自动退回串行)
find_package(OpenMP QUIET)

# Header-only spdlog + external fmt (no spdlog/fmt shared library usage)
add_compile_definitions(FMT_HEADER_ONLY)
add_compile_definitions(SPDLOG_HEADER_ONLY)
add_compile_definitions(SPDLOG_FMT_EXTERNAL)

# Clang + libstdc++ (e.g. clang++ --target=x86_64-w64-windows-gnu): fmt's consteval format
# string checker is not a constant expression; empty FMT_CONSTEVAL skips FMT_HAS_CONSTEVAL.
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    add_compile_definitions("FMT_CONSTEVAL=")
endif()

# 64-bit entity IDs to support large-scale meshes (default 32-bit caps at ~1M entities)
add_compile_definitions(ENTT_ID_TYPE=std::uint64_t)

# ============================================================================
# Source groups (explicit per-directory grouping; replaces the previous
# single GLOB_RECURSE over all of system/ so that the solver and the
# Simdroid tool have separate, auditable dependency closures)
# ============================================================================

# --- Solver core: kernel + data center + solver-side IO (no TUI, no Simdroid tooling) ---
set(NOVAFEA_CORE_SUBDIRS
    element material assemble force mass explicit dof load curve output mesh contact
    nonlinearstatic
    parser_json parser_abaqus
    exporter_json exporter_abaqus
)

set(NOVAFEA_CORE_SOURCES)
foreach(_dir ${NOVAFEA_CORE_SUBDIRS})
    file(GLOB_RECURSE _dir_sources
        ${CMAKE_SOURCE_DIR}/system/${_dir}/*.cpp
        ${CMAKE_SOURCE_DIR}/system/${_dir}/*.c
    )
    list(APPEND NOVAFEA_CORE_SOURCES ${_dir_sources})
endforeach()
list(APPEND NOVAFEA_CORE_SOURCES
    ${CMAKE_SOURCE_DIR}/system/linearstatic_runner.cpp
    ${CMAKE_SOURCE_DIR}/system/nonlinearstatic_runner.cpp
    ${CMAKE_SOURCE_DIR}/system/explicit_runner.cpp
)

# ============================================================================
# Targets
# ============================================================================

# --- Solver core static library ---
add_library(novafea_core STATIC ${NOVAFEA_CORE_SOURCES})

# Link dependencies (spdlog/fmt: header-only targets only — never mix with compiled ::spdlog / ::fmt)
target_link_libraries(novafea_core PUBLIC
    fmt::fmt-header-only
    spdlog::spdlog_header_only
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
    EnTT::EnTT
    tinyxml2::tinyxml2
    metis
)

# Eigen::MetisSupport 依赖 metis 头文件与该宏（tie 消除求解用 METIS 排序）
target_compile_definitions(novafea_core PUBLIC EIGEN_METIS_SUPPORT)

if(MKL_FOUND)
    target_link_libraries(novafea_core PUBLIC MKL::MKL)
    # PardisoSupport 分支由该宏启用 (nonlinearstatic solve_reduced)
    target_compile_definitions(novafea_core PUBLIC NOVA_PARDISO)
    message(STATUS "MKL Pardiso enabled: ${MKL_VERSION}")
endif()

if(OpenMP_CXX_FOUND)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32)
        # Clang (windows-gnu 目标) 不会自动链接 OpenMP 运行库:
        # 使用 MinGW sysroot 自带的 libgomp (与本项目 libstdc++ ABI 一致)
        target_compile_options(novafea_core PUBLIC -fopenmp=libgomp)
        target_link_options(novafea_core PUBLIC -fopenmp=libgomp -lgomp)
    else()
        target_link_libraries(novafea_core PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

# --- Batch solver executable (no ftxui; model-editing tools live in simdroid-tool repo) ---
add_executable(NovaFEA_app
    ${CMAKE_SOURCE_DIR}/system/main_novafea.cpp
)
target_link_libraries(NovaFEA_app PRIVATE novafea_core)

# Set working directory for main program
set_target_properties(NovaFEA_app PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

if(MKL_FOUND)
    # 运行时直接指向 MKL 动态库目录, 不依赖 LD_LIBRARY_PATH (pip 布局: <prefix>/lib)
    set_property(TARGET NovaFEA_app APPEND PROPERTY
        BUILD_RPATH "${MKL_ROOT}/lib")
    set_property(TARGET NovaFEA_app APPEND PROPERTY
        INSTALL_RPATH "${MKL_ROOT}/lib")
endif()

# 'rg' preset (Clang/MinGW + lld): MinGW 模式的 lld 不会自动命名/生成 PDB，
# 按目标显式指定，让 VTune 能解析符号（每个可执行文件一个 PDB，避免互相覆盖）
if(WIN32 AND NOT MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_link_options(NovaFEA_app PRIVATE
        "$<$<CONFIG:RelWithDebInfo>:-Wl,--pdb=$<TARGET_FILE_DIR:NovaFEA_app>/$<TARGET_FILE_BASE_NAME:NovaFEA_app>.pdb>"
    )
endif()

# ========== Automatically copy dependent DLLs to output directory ==========
if(WIN32)
    if(MSVC)
        # MSVC: Copy vcpkg DLLs
        # NOTE: `cmake -E copy_if_different` does not expand globs — "*.dll" is
        # taken literally and fails. copy_directory works without shell globbing.
        add_custom_command(TARGET NovaFEA_app POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E echo "Copying MSVC DLLs..."
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${CMAKE_SOURCE_DIR}/vcpkg_installed/x64-windows/$<IF:$<CONFIG:Debug>,debug/,>bin"
                "$<TARGET_FILE_DIR:NovaFEA_app>"
            COMMENT "Copying runtime DLLs for MSVC build"
        )
    elseif(WIN32 AND NOT MSVC)
        # MinGW ABI: Copy vcpkg DLLs and MinGW runtime DLLs (Clang driver lives in LLVM bin, not MinGW)
        find_program(MINGW_GXX g++ REQUIRED)
        get_filename_component(MINGW_BIN_DIR ${MINGW_GXX} DIRECTORY)

        # vcpkg shared libs for this triplet (must match NOVAFEA_VCPKG_TRIPLET / CMAKE_PREFIX_PATH)
        if(CMAKE_BUILD_TYPE STREQUAL "Debug")
            set(VCPKG_BIN_DIR "${CMAKE_SOURCE_DIR}/vcpkg_installed/${NOVAFEA_VCPKG_TRIPLET}/debug/bin")
        else()
            set(VCPKG_BIN_DIR "${CMAKE_SOURCE_DIR}/vcpkg_installed/${NOVAFEA_VCPKG_TRIPLET}/bin")
        endif()
        set(TINYXML2_DLL "libtinyxml2.dll")

        # OpenMP 运行库 (clang + MinGW libgomp): 从 libgomp 导入库定位 bin/libgomp-1.dll
        set(NOVA_GOMP_HINTS)
        if(OpenMP_libomp_LIBRARY)
            get_filename_component(NOVA_GOMP_HINTS "${OpenMP_libomp_LIBRARY}" DIRECTORY)
        endif()
        find_library(NOVA_LIBGOMP gomp HINTS ${NOVA_GOMP_HINTS})
        if(NOVA_LIBGOMP)
            get_filename_component(NOVA_MINGW_LIBDIR "${NOVA_LIBGOMP}" DIRECTORY)
            get_filename_component(NOVA_MINGW_ROOT "${NOVA_MINGW_LIBDIR}" DIRECTORY)
            foreach(_omp_dll libgomp-1.dll libgomp.dll)
                if(EXISTS "${NOVA_MINGW_ROOT}/bin/${_omp_dll}")
                    add_custom_command(TARGET NovaFEA_app POST_BUILD
                        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            "${NOVA_MINGW_ROOT}/bin/${_omp_dll}"
                            "$<TARGET_FILE_DIR:NovaFEA_app>"
                        COMMENT "Copying ${_omp_dll} (OpenMP runtime)"
                    )
                    break()
                endif()
            endforeach()
        endif()

        add_custom_command(TARGET NovaFEA_app POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E echo "Copying MinGW DLLs for ${CMAKE_BUILD_TYPE} build..."

            # Copy vcpkg DLLs (spdlog/fmt are header-only; tinyxml2 may still be shared)
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MINGW_BIN_DIR}/libgcc_s_seh-1.dll"
                "$<TARGET_FILE_DIR:NovaFEA_app>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MINGW_BIN_DIR}/libstdc++-6.dll"
                "$<TARGET_FILE_DIR:NovaFEA_app>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MINGW_BIN_DIR}/libwinpthread-1.dll"
                "$<TARGET_FILE_DIR:NovaFEA_app>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${VCPKG_BIN_DIR}/${TINYXML2_DLL}"
                "$<TARGET_FILE_DIR:NovaFEA_app>"
            COMMENT "Copying runtime DLLs for MinGW build"
        )
    endif()
endif()

# ============================================================================
# Unit tests (GoogleTest) — enabled when GTest is present in vcpkg_installed
# ============================================================================
enable_testing()

find_package(GTest CONFIG QUIET)
if(GTest_FOUND)
    file(GLOB_RECURSE NOVAFEA_TEST_SOURCES ${CMAKE_SOURCE_DIR}/tests/*.cpp)
    add_executable(novafea_tests ${NOVAFEA_TEST_SOURCES})
    target_link_libraries(novafea_tests PRIVATE novafea_core GTest::gtest_main)
    add_test(NAME novafea_tests COMMAND novafea_tests)

    # 同 NovaFEA_app：rg 构建下为 lld 显式指定 PDB
    if(WIN32 AND NOT MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_link_options(novafea_tests PRIVATE
            "$<$<CONFIG:RelWithDebInfo>:-Wl,--pdb=$<TARGET_FILE_DIR:novafea_tests>/$<TARGET_FILE_BASE_NAME:novafea_tests>.pdb>"
        )
    endif()

    # Runtime DLLs next to the test executable (same triplet layout as NovaFEA_app).
    if(WIN32)
        if(MSVC)
            add_custom_command(TARGET novafea_tests POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${CMAKE_SOURCE_DIR}/vcpkg_installed/x64-windows/$<IF:$<CONFIG:Debug>,debug/,>bin"
                    "$<TARGET_FILE_DIR:novafea_tests>"
                COMMENT "Copying runtime DLLs for unit tests (MSVC)"
            )
        else()
            if(CMAKE_BUILD_TYPE STREQUAL "Debug")
                set(TEST_VCPKG_BIN_DIR "${CMAKE_SOURCE_DIR}/vcpkg_installed/${NOVAFEA_VCPKG_TRIPLET}/debug/bin")
            else()
                set(TEST_VCPKG_BIN_DIR "${CMAKE_SOURCE_DIR}/vcpkg_installed/${NOVAFEA_VCPKG_TRIPLET}/bin")
            endif()
            add_custom_command(TARGET novafea_tests POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${TEST_VCPKG_BIN_DIR}" "$<TARGET_FILE_DIR:novafea_tests>"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${MINGW_BIN_DIR}/libgcc_s_seh-1.dll" "$<TARGET_FILE_DIR:novafea_tests>"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${MINGW_BIN_DIR}/libstdc++-6.dll" "$<TARGET_FILE_DIR:novafea_tests>"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${MINGW_BIN_DIR}/libwinpthread-1.dll" "$<TARGET_FILE_DIR:novafea_tests>"
                COMMENT "Copying runtime DLLs for unit tests (MinGW)"
            )
        endif()
    endif()
else()
    message(STATUS "GTest not found in ${CMAKE_PREFIX_PATH} — unit tests disabled")
endif()