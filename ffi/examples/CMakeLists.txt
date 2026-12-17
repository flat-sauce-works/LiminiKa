# name: ffi/examples/CMakeLists.txt
# SPDX-License-Identifier: MIT OR Apache-2.0

add_executable(lmnk_minimal_kernel_example
    "${CMAKE_CURRENT_SOURCE_DIR}/minimal_kernel_example.c"
)
target_link_libraries(lmnk_minimal_kernel_example PRIVATE liminika_ffi liminika_build_options)
target_compile_features(lmnk_minimal_kernel_example PRIVATE c_std_11)
add_test(NAME lmnk_minimal_kernel_example_test COMMAND lmnk_minimal_kernel_example)
