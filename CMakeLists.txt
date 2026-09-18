cmake_minimum_required(VERSION 3.19)

# Set CMake policy
cmake_policy(SET CMP0167 NEW)

# Disable automatic vcpkg install
set(VCPKG_MANIFEST_INSTALL OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set vcpkg toolchain file path
set(CMAKE_TOOLCHAIN_FILE "D:/Document/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "Vcpkg toolchain file")

# Set vcpkg installation path - dynamically based on triplet
if(DEFINED VCPKG_TARGET_TRIPLET)
    set(NOVAFEA_VCPKG_TRIPLET "${VCPKG_TARGET_TRIPLET}")
else()
    set(NOVAFEA_VCPKG_TRIPLET "x64-mingw-dynamic")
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
find_package(eigen3 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(entt CONFIG REQUIRED)
find_package(tinyxml2 CONFIG REQUIRED)
find_package(ftxui CONFIG REQUIRED)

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
    element material assemble force mass explicit dof load curve output mesh
    parser_json parser_abaqus parser_base
    exporter_json exporter_abaqus exporter_base
)

# --- Simdroid auxiliary tool: inspection / graph / delete / remesh / blueprint export ---
set(SIMDROID_TOOL_SUBDIRS
    commands tui simdroid analysis remesh parser_simdroid exporter_simdroid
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
    ${CMAKE_SOURCE_DIR}/system/main0_linearstatic.cpp
    ${CMAKE_SOURCE_DIR}/system/main0_explicit.cpp
)

set(SIMDROID_TOOL_SOURCES)
foreach(_dir ${SIMDROID_TOOL_SUBDIRS})
    file(GLOB_RECURSE _dir_sources
        ${CMAKE_SOURCE_DIR}/system/${_dir}/*.cpp
        ${CMAKE_SOURCE_DIR}/system/${_dir}/*.c
    )
    list(APPEND SIMDROID_TOOL_SOURCES ${_dir_sources})
endforeach()
list(APPEND SIMDROID_TOOL_SOURCES
    ${CMAKE_SOURCE_DIR}/system/CommandProcessor.cpp
)

# ============================================================================
# Targets
# ============================================================================

# --- Solver core static library (shared by both executables) ---
add_library(novafea_core STATIC ${NOVAFEA_CORE_SOURCES})

# Link dependencies (spdlog/fmt: header-only targets only — never mix with compiled ::spdlog / ::fmt)
target_link_libraries(novafea_core PUBLIC
    fmt::fmt-header-only
    spdlog::spdlog_header_only
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
    EnTT::EnTT
    tinyxml2::tinyxml2
)

# --- Batch solver executable (no ftxui, no tool sources) ---
add_executable(NovaFEA_app
    ${CMAKE_SOURCE_DIR}/system/main_novafea.cpp
)
target_link_libraries(NovaFEA_app PRIVATE novafea_core)

# --- Simdroid auxiliary tool executable (interactive TUI + script mode) ---
add_executable(simdroid_tool
    ${CMAKE_SOURCE_DIR}/system/main_tool.cpp
    ${SIMDROID_TOOL_SOURCES}
)
target_link_libraries(simdroid_tool PRIVATE
    novafea_core
    ftxui::dom
    ftxui::component
    ftxui::screen
)

# Set working directory for both programs
set_target_properties(NovaFEA_app simdroid_tool PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# ========== Automatically copy dependent DLLs to output directory ==========
if(WIN32)
    if(MSVC)
        # MSVC: Copy vcpkg DLLs
        # NOTE: `cmake -E copy_if_different` does not expand globs — "*.dll" is
        # taken literally and fails. copy_directory works without shell globbing.
        foreach(_exe_target NovaFEA_app simdroid_tool)
            add_custom_command(TARGET ${_exe_target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E echo "Copying MSVC DLLs..."
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${CMAKE_SOURCE_DIR}/vcpkg_installed/x64-windows/$<IF:$<CONFIG:Debug>,debug/,>bin"
                    "$<TARGET_FILE_DIR:${_exe_target}>"
                COMMENT "Copying runtime DLLs for MSVC build"
            )
        endforeach()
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

        foreach(_exe_target NovaFEA_app simdroid_tool)
            add_custom_command(TARGET ${_exe_target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E echo "Copying MinGW DLLs for ${CMAKE_BUILD_TYPE} build..."

                # Copy vcpkg DLLs (spdlog/fmt are header-only; tinyxml2 may still be shared)
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${MINGW_BIN_DIR}/libgcc_s_seh-1.dll"
                    "$<TARGET_FILE_DIR:${_exe_target}>"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${MINGW_BIN_DIR}/libstdc++-6.dll"
                    "$<TARGET_FILE_DIR:${_exe_target}>"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${MINGW_BIN_DIR}/libwinpthread-1.dll"
                    "$<TARGET_FILE_DIR:${_exe_target}>"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${VCPKG_BIN_DIR}/${TINYXML2_DLL}"
                    "$<TARGET_FILE_DIR:${_exe_target}>"
                COMMENT "Copying runtime DLLs for MinGW build"
            )
        endforeach()
    endif()
endif()