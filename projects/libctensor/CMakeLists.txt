## libctensor -> static library target "ctensor": the fp32 tensor operations inference needs, on the CPU and on HIP,
## CUDA and Metal. No GPU SDK is a build dependency; each runtime is opened when first used.

base_native_project()

# src/Kernels.inl is both host C++ and, embedded as text, the source the GPU runtimes compile.
set(kernels "${CMAKE_CURRENT_SOURCE_DIR}/src/Kernels.inl")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${kernels}")
file(READ "${kernels}" kernel_text)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/KernelSource.cpp" @ONLY CONTENT
        "namespace Ct::detail {\n    const char *KernelSource() { return R\"CTKERNEL(\n@kernel_text@)CTKERNEL\"; }\n} // namespace Ct::detail\n")
target_sources(ctensor PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/KernelSource.cpp")
target_link_libraries(ctensor PRIVATE ${CMAKE_DL_LIBS})

if (BUILD_TESTING)
    base_add_test(ctensor_tests tests/CtTests.cpp)
    target_link_libraries(ctensor_tests PRIVATE ctensor)
endif ()

install(TARGETS ctensor core COMPONENT ctensor)
install(DIRECTORY include/ "${CMAKE_SOURCE_DIR}/projects/libcore/include/" DESTINATION include COMPONENT ctensor)
install(FILES "${CMAKE_SOURCE_DIR}/LICENSE" DESTINATION . COMPONENT ctensor)
