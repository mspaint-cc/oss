set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Modules are unused; scanning for them only adds a BMI interface unit to every compile.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

option(USE_CCACHE "Use ccache as the compiler launcher when available." ON)
option(STATIC_CRT "Link the C/C++ runtime statically." ON)
option(USE_LTO "Enable link-time optimization." OFF)
option(ENABLE_ASAN "Enable AddressSanitizer." OFF)
option(ENABLE_UBSAN "Enable UndefinedBehaviorSanitizer." OFF)
option(WARNINGS_AS_ERRORS "Treat compiler warnings as errors." ON)
option(ALLOW_NON_STANDARD_MATH "Enable non-standard fast-math optimizations." OFF)
option(DEBUG_INFORMATION_EXTENSIVE "Emit extensive debug information." ON)
option(DEBUG_NO_INLINING "Disable function inlining for Debug builds." ON)

if (WIN32)
    # The release dynamic CRT matches the Windows ASan runtime.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif ()
