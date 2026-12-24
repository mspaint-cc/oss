include(identify_compiler)

if (CXX_COMPILER_KIND STREQUAL "clang-cl")
    # While clang-cl provides better diagnostics, it is still scuffed on some aspects
    # and could cause previously compatible with MSVC code to stop working.
    message(FATAL_ERROR "Clang (with MSVC front-end) is not supported! Please use clang with a GNU front-end, or the Visual C/C++ compiler instead.")
endif ()

set(CXX_COMPILE_OPTIONS "")
set(CXX_LINK_OPTIONS "")

if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "GNU")
    set(CXX_COMPILE_OPTIONS
            -Wall -Wextra -Wpedantic -pedantic
            -ffunction-sections
            -fdata-sections
            -fmerge-all-constants
            -fstack-protector-all
    )

    if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        list(APPEND CXX_COMPILE_OPTIONS -march=x86-64-v2)
    endif ()

    if (CXX_COMPILER_KIND STREQUAL "clang")
        list(APPEND CXX_COMPILE_OPTIONS
                -Wmicrosoft
                -Wno-c2y-extensions
                -Wno-gnu-anonymous-struct
                -Wno-language-extension-token
                -Wno-microsoft-cpp-macro
                -Wno-nested-anon-types
        )
    endif ()

    if (WARNINGS_AS_ERRORS)
        list(APPEND CXX_COMPILE_OPTIONS -Werror)
    endif ()

    if (ALLOW_NON_STANDARD_MATH)
        list(APPEND CXX_COMPILE_OPTIONS -ffast-math)
    endif ()

    if (CMAKE_BUILD_TYPE STREQUAL "Debug")
        list(APPEND CXX_COMPILE_OPTIONS -Og)
        if (DEBUG_NO_INLINING)
            list(APPEND CXX_COMPILE_OPTIONS -fno-inline-functions)
        endif ()
    else ()
        list(APPEND CXX_COMPILE_OPTIONS -O3)
    endif ()

    if (DEBUG_INFORMATION_EXTENSIVE)
        list(APPEND CXX_COMPILE_OPTIONS -g3)
        list(APPEND CXX_LINK_OPTIONS -g3)
    else ()
        list(APPEND CXX_COMPILE_OPTIONS -g)
    endif ()

    if (WIN32)
        list(APPEND CXX_COMPILE_OPTIONS -gcodeview-ghash)
        if (DEBUG_INFORMATION_EXTENSIVE)
            list(APPEND CXX_COMPILE_OPTIONS -fstandalone-debug)
        endif ()
        list(APPEND CXX_LINK_OPTIONS
                "-Wl,/DEBUG"
                "-Wl,/MAP"
                "-Wl,/OPT:REF"
        )
        # ICF folds overlapping literals onto one address, which the ASan ODR checker reports
        # as a violation; instrumented builds keep identical-COMDAT folding off.
        if (ENABLE_ASAN OR ENABLE_UBSAN)
            list(APPEND CXX_LINK_OPTIONS "-Wl,/OPT:NOICF")
        else ()
            list(APPEND CXX_LINK_OPTIONS "-Wl,/OPT:ICF")
        endif ()
        list(APPEND CXX_LINK_OPTIONS
                "-Wl,/DYNAMICBASE"
                "-Wl,/HIGHENTROPYVA"
                "-Wl,/GUARD:CF"
        )
    endif ()

    if (STATIC_CRT AND WIN32 AND CXX_TOOLCHAIN STREQUAL "mingw")
        list(APPEND CXX_COMPILE_OPTIONS -static)
        list(APPEND CXX_LINK_OPTIONS -static)
    elseif (STATIC_CRT AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        list(APPEND CXX_LINK_OPTIONS -static-libgcc -static-libstdc++)
    endif ()

    if (USE_LTO)
        list(APPEND CXX_COMPILE_OPTIONS -flto=thin)
        if (CXX_COMPILER_KIND STREQUAL "clang")
            list(APPEND CXX_COMPILE_OPTIONS -fwhole-program-vtables)
            list(APPEND CXX_LINK_OPTIONS -fwhole-program-vtables)
        endif ()

        list(APPEND CXX_LINK_OPTIONS -flto=thin)

        if (WIN32)
            list(APPEND CXX_LINK_OPTIONS "-Wl,/opt:lldltojobs=all")
        endif ()
    endif ()

elseif (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(CXX_COMPILE_OPTIONS
            /MP
            /W4
            /permissive-
            /Zc:preprocessor
            /Zc:inline
            /utf-8

            /wd4068 #[==[ unknown pragma '...' ]==]
            /wd4127 #[==[ conditional expression is constant ]==]
            /wd4324 #[==[ structure was padded due to alignment specifier ]==]
            /wd4365 #[==[ 'argument': conversion from '...' to '...', signed/unsigned mismatch ]==]
            /wd4464 #[==[ relative include path contains '..' ]==]
            /wd4625 #[==[ copy constructor was implicitly deleted ]==]
            /wd4626 #[==[ assignment operator was implicitly deleted ]==]
            /wd4668 #[==[ '...' is not defined as a preprocessor macro ]==]
            /wd4702 #[==[ unreachable code (it is not.) ]==]
            /wd4820 #[==[ padding added after a member ]==]
            /wd5026 #[==[ move constructor was implicitly deleted ]==]
            /wd5027 #[==[ move assignment operator was implicitly deleted ]==]
            /wd5039 #[==[ pointer to potentially throwing function passed to 'extern "C"' ]==]
            /wd5045 #[==[ compiler will insert Spectre mitigation ]==]
            /wd5219 #[==[ implicit conversion, possible loss of data ]==]
            /wd5267 #[==[ definition of implicit copy constructor is deprecated ]==]
    )

    if (WARNINGS_AS_ERRORS)
        list(APPEND CXX_COMPILE_OPTIONS /WX)
    endif ()

    if (CMAKE_BUILD_TYPE STREQUAL "Debug")
        list(APPEND CXX_COMPILE_OPTIONS /Od)
        if (DEBUG_NO_INLINING)
            list(APPEND CXX_COMPILE_OPTIONS /Ob0)
        endif ()
    else ()
        list(APPEND CXX_COMPILE_OPTIONS /O2 /Ob3 /Ot)
    endif ()

    if (DEBUG_INFORMATION_EXTENSIVE)
        list(APPEND CXX_COMPILE_OPTIONS /Z7)
        list(APPEND CXX_LINK_OPTIONS /Z7)
    else ()
        list(APPEND CXX_COMPILE_OPTIONS /Zi)
    endif ()

    if (USE_LTO)
        list(APPEND CXX_COMPILE_OPTIONS /GL)
        list(APPEND CXX_LINK_OPTIONS /LTCG /GL)
    endif ()

    list(APPEND CXX_LINK_OPTIONS
            /DEBUG
            /MAP
            /OPT:REF
    )
    # ICF folds overlapping literals onto one address, which the ASan ODR checker reports
    # as a violation; instrumented builds keep identical-COMDAT folding off.
    if (ENABLE_ASAN OR ENABLE_UBSAN)
        list(APPEND CXX_LINK_OPTIONS /OPT:NOICF)
    else ()
        list(APPEND CXX_LINK_OPTIONS /OPT:ICF)
    endif ()
    list(APPEND CXX_LINK_OPTIONS
            /DYNAMICBASE
            /HIGHENTROPYVA
            /GUARD:CF
    )
endif ()

# Be lenient in C: third-party C sources still use legacy declarations and pointer conversions.
if (CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "GNU")
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-Wno-error=incompatible-pointer-types>)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-Wno-implicit-function-declaration>)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-Wno-deprecated-declarations>)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-Wno-unused-parameter>)
endif ()
