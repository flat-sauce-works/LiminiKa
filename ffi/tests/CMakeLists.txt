# name: ffi/tests/CMakeLists.txt
# SPDX-License-Identifier: MIT OR Apache-2.0

add_executable(liminika_c_abi_smoke_test
    "${CMAKE_CURRENT_SOURCE_DIR}/test_c_abi_smoke.cpp"
)
target_link_libraries(liminika_c_abi_smoke_test PRIVATE liminika_ffi liminika_build_options)
target_compile_features(liminika_c_abi_smoke_test PRIVATE cxx_std_20)
add_test(NAME liminika_c_abi_smoke_test COMMAND liminika_c_abi_smoke_test)

if(LMNK_TEST_SHARED AND TARGET liminika_ffi_shared)
    add_executable(liminika_c_abi_shared_smoke_test
        "${CMAKE_CURRENT_SOURCE_DIR}/test_c_abi_smoke.cpp"
    )
    target_link_libraries(liminika_c_abi_shared_smoke_test PRIVATE
        liminika_ffi_shared
        liminika_build_options
    )
    target_compile_features(liminika_c_abi_shared_smoke_test PRIVATE cxx_std_20)
    if(WIN32 AND LIMINIKA_FFI_SHARED_DLL)
        add_custom_command(TARGET liminika_c_abi_shared_smoke_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${LIMINIKA_FFI_SHARED_DLL}"
                "$<TARGET_FILE_DIR:liminika_c_abi_shared_smoke_test>"
        )
    endif()
    add_test(NAME liminika_c_abi_shared_smoke_test COMMAND liminika_c_abi_shared_smoke_test)
endif()
