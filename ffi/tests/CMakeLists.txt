# name: ffi/tests/CMakeLists.txt
# SPDX-License-Identifier: MIT OR Apache-2.0

find_package(Threads REQUIRED)

add_executable(liminika_c_abi_smoke_test
    "${CMAKE_CURRENT_SOURCE_DIR}/test_c_abi_smoke.cpp"
)
target_link_libraries(liminika_c_abi_smoke_test PRIVATE liminika_ffi liminika_build_options)
target_compile_features(liminika_c_abi_smoke_test PRIVATE cxx_std_20)
add_test(NAME liminika_c_abi_smoke_test COMMAND liminika_c_abi_smoke_test)

add_executable(liminika_c_abi_adversarial_test
    "${CMAKE_CURRENT_SOURCE_DIR}/test_c_abi_adversarial.cpp"
)
target_link_libraries(liminika_c_abi_adversarial_test PRIVATE
    liminika_ffi
    liminika_build_options
    Threads::Threads
)
target_compile_features(liminika_c_abi_adversarial_test PRIVATE cxx_std_20)
add_test(NAME liminika_c_abi_adversarial_test COMMAND liminika_c_abi_adversarial_test)

if(LMNK_TEST_SHARED AND TARGET liminika_ffi_shared)
    add_executable(liminika_c_abi_shared_smoke_test
        "${CMAKE_CURRENT_SOURCE_DIR}/test_c_abi_smoke.cpp"
    )
    target_link_libraries(liminika_c_abi_shared_smoke_test PRIVATE
        liminika_ffi_shared
        liminika_build_options
    )
    target_compile_features(liminika_c_abi_shared_smoke_test PRIVATE cxx_std_20)
    if(WIN32 AND LMNK_FFI_SHARED_DLL)
        add_custom_command(TARGET liminika_c_abi_shared_smoke_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${LMNK_FFI_SHARED_DLL}"
                "$<TARGET_FILE_DIR:liminika_c_abi_shared_smoke_test>"
        )
    endif()
    add_test(NAME liminika_c_abi_shared_smoke_test COMMAND liminika_c_abi_shared_smoke_test)

    add_executable(liminika_c_abi_shared_adversarial_test
        "${CMAKE_CURRENT_SOURCE_DIR}/test_c_abi_adversarial.cpp"
    )
    target_link_libraries(liminika_c_abi_shared_adversarial_test PRIVATE
        liminika_ffi_shared
        liminika_build_options
        Threads::Threads
    )
    target_compile_features(liminika_c_abi_shared_adversarial_test PRIVATE cxx_std_20)
    if(WIN32 AND LMNK_FFI_SHARED_DLL)
        add_custom_command(TARGET liminika_c_abi_shared_adversarial_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${LMNK_FFI_SHARED_DLL}"
                "$<TARGET_FILE_DIR:liminika_c_abi_shared_adversarial_test>"
        )
    endif()
    add_test(
        NAME liminika_c_abi_shared_adversarial_test
        COMMAND liminika_c_abi_shared_adversarial_test
    )

    find_package(Python3 3.10 COMPONENTS Interpreter REQUIRED)
    if(WIN32)
        set(_LMNK_PY_SHARED_LIB "${LMNK_FFI_SHARED_DLL}")
    else()
        set(_LMNK_PY_SHARED_LIB "${LMNK_FFI_SHARED_LIB}")
    endif()
    add_test(
        NAME liminika_python_ffi_adversarial_test
        COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover
            -s "${PROJECT_SOURCE_DIR}/bindings/python/tests" -v
    )
    set(_LMNK_PY_TEST_ENV
        "LMNK_FFI_LIB=${_LMNK_PY_SHARED_LIB}"
        "LMNK_ABI_MANIFEST=${PROJECT_SOURCE_DIR}/abi_manifest.json"
        "PYTHONPATH=${PROJECT_SOURCE_DIR}/bindings/python"
        "PYTHONDONTWRITEBYTECODE=1"
    )
    set_tests_properties(liminika_python_ffi_adversarial_test PROPERTIES
        ENVIRONMENT "${_LMNK_PY_TEST_ENV}"
    )
endif()
