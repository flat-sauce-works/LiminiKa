# name: ffi/CMakeLists.txt
# SPDX-License-Identifier: MIT OR Apache-2.0

cmake_minimum_required(VERSION 3.18)
project(LiminiKa VERSION 0.11.0 LANGUAGES C CXX)

# Enforce C11 and C++20 specifications for LiminiKa C-ABI compilation
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable Position Independent Code (PIC) for Rust FFI static and shared linking
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Default to RelWithDebInfo if no build type is specified
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Choose the type of build." FORCE)
endif()

# Optional explicit directory containing Rust-built `liminika_ffi` libraries
set(LMNK_RUST_LIB_DIR "" CACHE PATH "Directory containing Rust-built liminika_ffi library")
option(LMNK_TEST_SHARED "Build and run cdylib shared-library smoke CTest" OFF)

# Target-scoped compiler and linker flags (never mutating global CMAKE_*_FLAGS)
add_library(liminika_build_options INTERFACE)
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    target_compile_options(liminika_build_options INTERFACE
        $<$<COMPILE_LANGUAGE:C>:/W4 /WX /utf-8 /Zc:preprocessor /Zc:inline>
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /WX /utf-8 /permissive- /EHsc /Zc:preprocessor /Zc:inline>
        $<$<CONFIG:Release>:/O2>
        $<$<CONFIG:RelWithDebInfo>:/O2>
    )
    target_link_options(liminika_build_options INTERFACE /STACK:16777216)
else()
    target_compile_options(liminika_build_options INTERFACE
        $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -Werror -Wpedantic -Wconversion -Wno-unused-parameter -Wstrict-prototypes>
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror -Wpedantic -Wconversion -Wno-unused-parameter>
        $<$<CONFIG:Release>:-O3 -fstrict-aliasing>
        $<$<CONFIG:RelWithDebInfo>:-O3 -fstrict-aliasing>
    )
endif()

# Define global header target for LiminiKa C-ABI
if(NOT TARGET liminika_headers)
    add_library(liminika_headers INTERFACE)
    target_include_directories(liminika_headers INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
endif()

# Enable CTest (tests are registered in ffi/examples/CMakeLists.txt and ffi/tests/CMakeLists.txt)
enable_testing()

# Locate the Rust-built liminika_ffi static library (staticlib preferred so CTest runs standalone)
set(_LMNK_LIB_SEARCH_PATHS)
if(LMNK_RUST_LIB_DIR)
    list(APPEND _LMNK_LIB_SEARCH_PATHS "${LMNK_RUST_LIB_DIR}")
endif()
list(APPEND _LMNK_LIB_SEARCH_PATHS
    "${CMAKE_CURRENT_SOURCE_DIR}/../target/release"
    "${CMAKE_CURRENT_SOURCE_DIR}/../target/debug"
)

find_library(LMNK_FFI_STATIC_LIB
    NAMES libliminika_ffi.a liminika_ffi.lib liminika_ffi
    PATHS ${_LMNK_LIB_SEARCH_PATHS}
    NO_DEFAULT_PATH
)

if(NOT LMNK_FFI_STATIC_LIB)
    message(FATAL_ERROR
        "Rust static library `liminika_ffi` was not found in "
        "`${_LMNK_LIB_SEARCH_PATHS}`. "
        "Run `cargo build --locked --release -p liminika-ffi` before configuring CMake, "
        "or pass `-DLMNK_RUST_LIB_DIR=/path/to/target/release`."
    )
endif()

add_library(liminika_ffi INTERFACE)
target_link_libraries(liminika_ffi INTERFACE
    liminika_headers
    "${LMNK_FFI_STATIC_LIB}"
)
if(WIN32)
    target_link_libraries(liminika_ffi INTERFACE
        ws2_32
        userenv
        bcrypt
        ntdll
        advapi32
        synchronization
        dbghelp
    )
elseif(UNIX)
    target_link_libraries(liminika_ffi INTERFACE
        m
        pthread
        dl
    )
endif()

# Optional cdylib shared-library target for LMNK_SHARED_IMPORTS / dynamic linking CTest verification
if(LMNK_TEST_SHARED)
    if(WIN32)
        find_library(LMNK_FFI_SHARED_IMPLIB
            NAMES liminika_ffi.dll.lib
            PATHS ${_LMNK_LIB_SEARCH_PATHS}
            NO_DEFAULT_PATH
        )
        find_file(LMNK_FFI_SHARED_DLL
            NAMES liminika_ffi.dll
            PATHS ${_LMNK_LIB_SEARCH_PATHS}
            NO_DEFAULT_PATH
        )
        if(NOT LMNK_FFI_SHARED_IMPLIB OR NOT LMNK_FFI_SHARED_DLL)
            message(FATAL_ERROR
                "Rust shared library `liminika_ffi.dll` / `liminika_ffi.dll.lib` was not found in "
                "`${_LMNK_LIB_SEARCH_PATHS}`. "
                "Run `cargo build --locked --release -p liminika-ffi` before configuring CMake, "
                "or pass `-DLMNK_RUST_LIB_DIR=/path/to/target/release`."
            )
        endif()
        add_library(liminika_ffi_shared INTERFACE)
        target_compile_definitions(liminika_ffi_shared INTERFACE LMNK_SHARED_IMPORTS)
        target_link_libraries(liminika_ffi_shared INTERFACE
            liminika_headers
            "${LMNK_FFI_SHARED_IMPLIB}"
        )
    else()
        find_library(LMNK_FFI_SHARED_LIB
            NAMES libliminika_ffi.so libliminika_ffi.dylib
            PATHS ${_LMNK_LIB_SEARCH_PATHS}
            NO_DEFAULT_PATH
        )
        if(NOT LMNK_FFI_SHARED_LIB)
            message(FATAL_ERROR
                "Rust shared library `libliminika_ffi.{so,dylib}` was not found in "
                "`${_LMNK_LIB_SEARCH_PATHS}`. "
                "Run `cargo build --locked --release -p liminika-ffi` before configuring CMake, "
                "or pass `-DLMNK_RUST_LIB_DIR=/path/to/target/release`."
            )
        endif()
        add_library(liminika_ffi_shared INTERFACE)
        target_link_libraries(liminika_ffi_shared INTERFACE
            liminika_headers
            "${LMNK_FFI_SHARED_LIB}"
        )
    endif()
endif()

# Include examples subdirectory if CMakeLists.txt exists
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt")
    add_subdirectory(examples)
endif()

# Include tests subdirectory if CMakeLists.txt exists
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
endif()

# Configure clang-format target for automatic code formatting in CI/local environments
find_program(CLANG_FORMAT_BIN clang-format)
if(CLANG_FORMAT_BIN)
    file(GLOB_RECURSE ALL_CXX_SOURCE_FILES
        CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/*.inl"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/*.c"
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.c"
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.c"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.hpp"
    )

    if(ALL_CXX_SOURCE_FILES)
        add_custom_target(format
            COMMAND ${CLANG_FORMAT_BIN} -i -style=file ${ALL_CXX_SOURCE_FILES}
            COMMENT "Running clang-format on C/C++ source files..."
        )
        add_custom_target(format-check
            COMMAND ${CLANG_FORMAT_BIN} --dry-run --Werror -style=file ${ALL_CXX_SOURCE_FILES}
            COMMENT "Checking C/C++ code formatting with clang-format..."
        )
    else()
        add_custom_target(format
            COMMAND ${CMAKE_COMMAND} -E echo "No C/C++ source files found for formatting."
            COMMENT "Skipping clang-format (no matching source files)..."
        )
        add_custom_target(format-check
            COMMAND ${CMAKE_COMMAND} -E echo "No C/C++ source files found for formatting check."
            COMMENT "Skipping clang-format check (no matching source files)..."
        )
    endif()
endif()
