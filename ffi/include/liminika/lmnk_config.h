// name: ffi/include/liminika/lmnk_config.h
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file lmnk_config.h
 * @brief LiminiKa C11/C++20 ABI portability, compiler attribute, and static assertion macros.
 *
 * Designed for clean cross-platform compilation across MSVC, GCC, Clang, and embedded/WebAssembly
 * toolchains (Rust FFI counterpart: `liminika-ffi` ABI v0.11.0 / `0x00000B00`).
 */

#ifndef LIMINIKA_LMNK_CONFIG_H
#define LIMINIKA_LMNK_CONFIG_H

#if defined(__cplusplus)
    #include <cstddef>
    #include <cstdint>
#else
    #include <stddef.h>
    #include <stdint.h>
#endif

/* -------------------------------------------------------------------------- */
/* C++ standard version detection (handles MSVC without /Zc:__cplusplus)      */
/* -------------------------------------------------------------------------- */
#if defined(__cplusplus)
    #if defined(_MSVC_LANG) && _MSVC_LANG > __cplusplus
        #define LMNK_CPLUSPLUS _MSVC_LANG
    #else
        #define LMNK_CPLUSPLUS __cplusplus
    #endif
#else
    #define LMNK_CPLUSPLUS 0L
#endif

/* -------------------------------------------------------------------------- */
/* C++ linkage guard                                                          */
/* -------------------------------------------------------------------------- */
#ifdef __cplusplus
    #define LMNK_EXTERN_C_BEGIN extern "C" {
    #define LMNK_EXTERN_C_END }
#else
    #define LMNK_EXTERN_C_BEGIN
    #define LMNK_EXTERN_C_END
#endif

/* -------------------------------------------------------------------------- */
/* Symbol export / visibility and calling convention                          */
/* -------------------------------------------------------------------------- */
#if defined(_WIN32) || defined(__CYGWIN__)
    #if defined(LMNK_SHARED_IMPORTS)
        #define LMNK_API __declspec(dllimport)
    #else
        #define LMNK_API
    #endif
#elif defined(__GNUC__) || defined(__clang__)
    #define LMNK_API __attribute__((visibility("default")))
#else
    #define LMNK_API
#endif

#if defined(_WIN32) && (defined(_M_IX86) || defined(__i386__))
    #define LMNK_CALL __cdecl
#else
    #define LMNK_CALL
#endif

/* -------------------------------------------------------------------------- */
/* Nodiscard and noexcept attributes                                          */
/* -------------------------------------------------------------------------- */
#if LMNK_CPLUSPLUS >= 201703L || (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L)
    #define LMNK_NODISCARD [[nodiscard]]
    #define LMNK_MAYBE_UNUSED [[maybe_unused]]
#elif defined(__GNUC__) || defined(__clang__)
    #define LMNK_NODISCARD __attribute__((warn_unused_result))
    #define LMNK_MAYBE_UNUSED __attribute__((unused))
#elif defined(_MSC_VER) && _MSC_VER >= 1900 && defined(_Check_return_)
    #define LMNK_NODISCARD _Check_return_
    #define LMNK_MAYBE_UNUSED
#else
    #define LMNK_NODISCARD
    #define LMNK_MAYBE_UNUSED
#endif

#if LMNK_CPLUSPLUS >= 201103L
    #define LMNK_NOEXCEPT noexcept
    #define LMNK_CONSTEXPR constexpr
#else
    #define LMNK_NOEXCEPT
    #define LMNK_CONSTEXPR
#endif

/* -------------------------------------------------------------------------- */
/* Portable alignment query macro (all ABI PODs use natural align <= 8 B)     */
/* -------------------------------------------------------------------------- */
#if LMNK_CPLUSPLUS >= 201103L
    #define LMNK_ALIGNOF(type) alignof(type)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
    #define LMNK_ALIGNOF(type) _Alignof(type)
#elif defined(_MSC_VER)
    #define LMNK_ALIGNOF(type) __alignof(type)
#elif defined(__GNUC__) || defined(__clang__)
    #define LMNK_ALIGNOF(type) __alignof__(type)
#else
    #error "LiminiKa C-ABI requires C++11+, ISO C11+, MSVC, GCC, or Clang for alignment support."
#endif

/* -------------------------------------------------------------------------- */
/* Compile-time layout assertions                                             */
/* -------------------------------------------------------------------------- */
#if LMNK_CPLUSPLUS >= 201103L
    #define LMNK_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
    #define LMNK_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
    #error "LiminiKa C-ABI requires C++11+ or ISO C11+ for compile-time layout assertions."
#endif

#endif /* LIMINIKA_LMNK_CONFIG_H */
