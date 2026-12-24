# Sanitizers are directory-level options, not per-target ones: every object linked into an
# instrumented binary (CPM dependencies included) has to agree on the runtime instrumentation.

if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "GNU")
    if (USE_LTO AND (ENABLE_ASAN OR ENABLE_UBSAN))
        message(FATAL_ERROR "You must disable Link Time Optimization to use sanitisers.")
    endif ()

    if (ENABLE_ASAN AND ENABLE_UBSAN)
        add_compile_options(-fsanitize=address,undefined)
        add_link_options(-fsanitize=address,undefined)
    elseif (ENABLE_ASAN)
        add_compile_options(-fsanitize=address)
        add_link_options(-fsanitize=address)
    elseif (ENABLE_UBSAN)
        add_compile_options(-fsanitize=undefined)
        add_link_options(-fsanitize=undefined)
    endif ()
elseif (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    if (ENABLE_UBSAN)
        message(FATAL_ERROR "The Undefined Behaviour Sanitiser is not available on MSVC front-end compilers!")
    endif ()

    if (ENABLE_ASAN)
        add_compile_options(/fsanitize=address)
    endif ()
endif ()

# clang ships AddressSanitizer as a DLL on Windows; copy it next to the binaries so an
# instrumented executable runs from bin/ without the toolchain directory on PATH.
set(BASE_SANITIZER_RUNTIME_DLLS "")
if (ENABLE_ASAN AND WIN32 AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "GNU")
    execute_process(
            COMMAND "${CMAKE_CXX_COMPILER}" -print-resource-dir
            OUTPUT_VARIABLE base_resource_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
    )
    file(GLOB BASE_SANITIZER_RUNTIME_DLLS "${base_resource_dir}/lib/windows/clang_rt.asan_dynamic-*.dll")
    if (NOT BASE_SANITIZER_RUNTIME_DLLS)
        message(WARNING "AddressSanitizer is enabled, but its runtime DLL was not found under ${base_resource_dir}.")
    endif ()
endif ()
