// name: ffi/include/liminika/lmnk_config.h
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file lmnk_config.h
 * @brief LiminiKa C11/C++20 ABI portability, compiler attribute, and static assertion macros.
 *
 * Designed for clean cross-platform compilation across MSVC, GCC, Clang, and embedded/WebAssembly
 * toolchains (Rust FFI counterpart: `liminika-ffi` v0.9.0 / `0x00000900`).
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
    #if defined(LMNK_SHARED_EXPORTS)
        #define LMNK_API __declspec(dllexport)
    #elif defined(LMNK_SHARED_IMPORTS)
        #define LMNK_API __declspec(dllimport)
    #else
        #define LMNK_API
    #endif
#elif defined(__GNUC__) || defined(__clang__)
    #define LMNK_API __attribute__((visibility("default")))
#else
    #define LMNK_API
#endif

#if defined(_WIN32) && defined(_MSC_VER) && !defined(_M_X64) && !defined(_M_ARM64)
    #define LMNK_CALL __cdecl
#else
    #define LMNK_CALL
#endif

/* -------------------------------------------------------------------------- */
/* Restrict, nodiscard, and noexcept attributes                               */
/* -------------------------------------------------------------------------- */
#ifdef __cplusplus
    #if defined(_MSC_VER)
        #define LMNK_RESTRICT __restrict
    #elif defined(__GNUC__) || defined(__clang__)
        #define LMNK_RESTRICT __restrict__
    #else
        #define LMNK_RESTRICT
    #endif
#else
    #if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
        #define LMNK_RESTRICT restrict
    #elif defined(_MSC_VER)
        #define LMNK_RESTRICT __restrict
    #elif defined(__GNUC__) || defined(__clang__)
        #define LMNK_RESTRICT __restrict__
    #else
        #define LMNK_RESTRICT
    #endif
#endif

#if LMNK_CPLUSPLUS >= 201703L
    #define LMNK_NODISCARD [[nodiscard]]
#elif defined(__GNUC__) || defined(__clang__)
    #define LMNK_NODISCARD __attribute__((warn_unused_result))
#elif defined(_MSC_VER) && _MSC_VER >= 1900
    #define LMNK_NODISCARD _Check_return_
#else
    #define LMNK_NODISCARD
#endif

#if LMNK_CPLUSPLUS >= 201103L
    #define LMNK_NOEXCEPT noexcept
#else
    #define LMNK_NOEXCEPT
#endif

/* -------------------------------------------------------------------------- */
/* Cacheline / POD alignment macros (C11, C++11/20, MSVC, GCC, Clang)         */
/* -------------------------------------------------------------------------- */
#if LMNK_CPLUSPLUS >= 201103L
    #define LMNK_ALIGN_PREFIX(n) alignas(n)
    #define LMNK_ALIGN_SUFFIX(n)
    #define LMNK_ALIGN_MEMBER(n)
    #define LMNK_ALIGNOF(type) alignof(type)
#elif defined(_MSC_VER)
    #define LMNK_ALIGN_PREFIX(n) __declspec(align(n))
    #define LMNK_ALIGN_SUFFIX(n)
    #define LMNK_ALIGN_MEMBER(n)
    #define LMNK_ALIGNOF(type) __alignof(type)
#elif defined(__GNUC__) || defined(__clang__)
    #define LMNK_ALIGN_PREFIX(n)
    #define LMNK_ALIGN_SUFFIX(n) __attribute__((aligned(n)))
    #define LMNK_ALIGN_MEMBER(n)
    #if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
        #define LMNK_ALIGNOF(type) _Alignof(type)
    #else
        #define LMNK_ALIGNOF(type) __alignof__(type)
    #endif
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
    #define LMNK_ALIGN_PREFIX(n)
    #define LMNK_ALIGN_SUFFIX(n)
    #define LMNK_ALIGN_MEMBER(n) _Alignas(n)
    #define LMNK_ALIGNOF(type) _Alignof(type)
#else
    #error "LiminiKa C-ABI requires C++11+, ISO C11+, MSVC, GCC, or Clang for alignment support."
#endif

/* -------------------------------------------------------------------------- */
/* Compile-time layout assertions                                             */
/* -------------------------------------------------------------------------- */
#define LMNK_CONCAT_IMPL(a, b) a##b
#define LMNK_CONCAT(a, b) LMNK_CONCAT_IMPL(a, b)

#if LMNK_CPLUSPLUS >= 201103L
    #define LMNK_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
    #define LMNK_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#elif defined(__GNUC__) || defined(__clang__)
    #define LMNK_STATIC_ASSERT(cond, msg)                                        \
        typedef char LMNK_CONCAT(lmnk_static_assert_, __LINE__)[(cond) ? 1 : -1] \
            __attribute__((unused))
#else
    #define LMNK_STATIC_ASSERT(cond, msg) \
        typedef char LMNK_CONCAT(lmnk_static_assert_, __LINE__)[(cond) ? 1 : -1]
#endif

#endif /* LIMINIKA_LMNK_CONFIG_H */
