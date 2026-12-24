## Helpers for first-party native projects.
##
## A project's public include directory is its include/ folder, so project
## CMakeLists only list sources. Every target is registered with the project
## registry, which lets the root build the all-projects target.

# Libraries linked into every first-party native target. "core" carries the
# cross-platform utilities (environment, process, assertions), so projects do
# not repeat it in their own CMakeLists.
set(BASE_COMMON_LIBRARIES core)

function(base_define_target target include_visibility)
    if (IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_include_directories(${target} ${include_visibility} "${CMAKE_CURRENT_SOURCE_DIR}/include")
    endif ()

    target_compile_options(${target} PRIVATE ${CXX_COMPILE_OPTIONS})
    target_link_options(${target} PRIVATE ${CXX_LINK_OPTIONS})

    foreach (common_library IN LISTS BASE_COMMON_LIBRARIES)
        if (NOT target STREQUAL common_library)
            target_link_libraries(${target} PUBLIC ${common_library})
        endif ()
    endforeach ()

    base_register_project_target(${target})
endfunction()

function(base_add_library target)
    add_library(${target} STATIC ${ARGN})
    base_define_target(${target} PUBLIC)
endfunction()

function(base_add_shared_library target)
    add_library(${target} SHARED ${ARGN})
    base_define_target(${target} PUBLIC)
endfunction()

function(base_add_executable target)
    add_executable(${target} ${ARGN})
    base_define_target(${target} PRIVATE)

    if (BASE_SANITIZER_RUNTIME_DLLS)
        add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${BASE_SANITIZER_RUNTIME_DLLS}
                "$<TARGET_FILE_DIR:${target}>"
                COMMENT "Copying the sanitizer runtime next to ${target}"
                VERBATIM
        )
    endif ()
endfunction()

## Creates the primary target for a native project from the folder name
## convention set by cmake/languages/native.cmake:
##
##     libfoo -> static library target foo
##     sofoo  -> shared library target foo
##     foo    -> executable target foo
##
## Sources are globbed from src/ so adding a file does not require editing the
## project's CMakeLists. Tests and extra targets are declared explicitly.

function(base_native_project)
    if (NOT DEFINED BASE_PROJECT_NAME OR NOT DEFINED BASE_PROJECT_KIND)
        message(FATAL_ERROR
                "base_native_project() must be called from a project added by the native language module")
    endif ()

    file(GLOB_RECURSE sources
            CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/*.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cxx"
    )

    if (NOT sources)
        message(FATAL_ERROR "Project '${BASE_PROJECT_NAME}' has no sources under src/")
    endif ()

    if (BASE_PROJECT_KIND STREQUAL "STATIC")
        base_add_library(${BASE_PROJECT_NAME} ${sources})
    elseif (BASE_PROJECT_KIND STREQUAL "SHARED")
        base_add_shared_library(${BASE_PROJECT_NAME} ${sources})
    elseif (BASE_PROJECT_KIND STREQUAL "EXECUTABLE")
        base_add_executable(${BASE_PROJECT_NAME} ${sources})
    else ()
        message(FATAL_ERROR "Unknown native project kind '${BASE_PROJECT_KIND}'")
    endif ()
endfunction()
