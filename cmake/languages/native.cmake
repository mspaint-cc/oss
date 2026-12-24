## Native (C/C++) projects are ordinary CMake directories named by convention:
##
##     projects/libfoo  -> static library target "foo"
##     projects/sofoo   -> shared library target "foo"
##     projects/foo     -> executable target "foo"
##
## Because "lib"/"so" are reserved prefixes, a project whose name happens to
## start with one can pin its kind with a project.kind file:
##
##     projects/solver/project.kind   # static | shared | executable
##
## The module sets BASE_PROJECT_NAME/BASE_PROJECT_KIND for the project's
## CMakeLists, adds the directory, and lets base_native_project() create the
## primary target.

function(base_native_is_compatible_project directory out_var)
    if (EXISTS "${directory}/CMakeLists.txt")
        set(${out_var} TRUE PARENT_SCOPE)
    else ()
        set(${out_var} FALSE PARENT_SCOPE)
    endif ()
endfunction()

function(base_native_add_project directory name)
    set(kind "")
    set(kind_from_prefix FALSE)
    set(target "${name}")

    if (EXISTS "${directory}/project.kind")
        file(READ "${directory}/project.kind" declared)
        string(STRIP "${declared}" declared)

        if (NOT declared STREQUAL "")
            string(TOUPPER "${declared}" kind)
            if (NOT kind MATCHES "^(STATIC|SHARED|EXECUTABLE)$")
                message(FATAL_ERROR
                        "Project '${name}' has invalid project.kind '${declared}' "
                        "(expected static, shared, or executable)")
            endif ()
        endif ()
    endif ()

    if (kind STREQUAL "")
        if (name MATCHES "^lib(.+)$")
            set(kind "STATIC")
            set(kind_from_prefix TRUE)
        elseif (name MATCHES "^so(.+)$")
            set(kind "SHARED")
            set(kind_from_prefix TRUE)
        else ()
            set(kind "EXECUTABLE")
        endif ()
    endif ()

    # project.kind is an explicit escape hatch, so it keeps the folder name as
    # the target. Only an inferred kind strips the lib/so prefix.
    if (kind_from_prefix AND name MATCHES "^(lib|so)(.+)$")
        set(target "${CMAKE_MATCH_2}")
    endif ()

    set(BASE_PROJECT_FOLDER "${name}")
    set(BASE_PROJECT_NAME "${target}")
    set(BASE_PROJECT_KIND "${kind}")
    set(BASE_PROJECT_DIRECTORY "${directory}")

    message(STATUS "  native target '${target}' (${kind})")
    add_subdirectory("${directory}" "${CMAKE_BINARY_DIR}/projects/${name}")
endfunction()
