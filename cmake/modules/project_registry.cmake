## Project registry.
##
## The repository is a set of peer project folders under projects/. Each folder
## is classified into a language, then handed to that language's wrapper.
##
## Language support is auto-loaded from cmake/languages/*.cmake. A module named
## <language>.cmake must define:
##
##     base_<language>_is_compatible_project(<directory> <out_var>)
##     base_<language>_add_project(<directory> <name>)
##
## The first function receives a project directory and must set out_var to TRUE
## or FALSE. The second defines the CMake targets for that project. Modules are
## loaded in lexical order; use a one-word project.type file to override
## detection when a project matches more than one language.

set_property(GLOBAL PROPERTY BASE_LANGUAGES "")
set_property(GLOBAL PROPERTY BASE_PROJECT_TARGETS "")

function(base_load_languages directory)
    if (NOT IS_DIRECTORY "${directory}")
        message(FATAL_ERROR "Language directory does not exist: ${directory}")
    endif ()

    file(GLOB language_files CONFIGURE_DEPENDS "${directory}/*.cmake")
    list(SORT language_files)
    set_property(GLOBAL PROPERTY BASE_LANGUAGES "")

    foreach (file IN LISTS language_files)
        get_filename_component(language "${file}" NAME_WE)
        string(MAKE_C_IDENTIFIER "${language}" language_id)

        include("${file}")

        if (NOT COMMAND base_${language_id}_is_compatible_project)
            message(FATAL_ERROR
                    "Language module ${file} must define base_${language_id}_is_compatible_project")
        endif ()
        if (NOT COMMAND base_${language_id}_add_project)
            message(FATAL_ERROR
                    "Language module ${file} must define base_${language_id}_add_project")
        endif ()

        set_property(GLOBAL APPEND PROPERTY BASE_LANGUAGES "${language_id}")
        message(STATUS "Loaded language: ${language_id}")
    endforeach ()
endfunction()

function(base_register_project_target target)
    if (NOT TARGET "${target}")
        message(FATAL_ERROR "base_register_project_target(${target}): target does not exist")
    endif ()
    set_property(GLOBAL APPEND PROPERTY BASE_PROJECT_TARGETS "${target}")
endfunction()

function(base_detect_project_language directory out_var)
    # An explicit project.type wins over heuristics. "skip" keeps helper folders
    # (shared code, docs) out of the build.
    if (EXISTS "${directory}/project.type")
        file(READ "${directory}/project.type" declared)
        string(STRIP "${declared}" declared)

        if (declared STREQUAL "skip" OR declared STREQUAL "none")
            set(${out_var} "" PARENT_SCOPE)
            return()
        elseif (NOT declared STREQUAL "")
            string(MAKE_C_IDENTIFIER "${declared}" declared)
            set(${out_var} "${declared}" PARENT_SCOPE)
            return()
        endif ()
    endif ()

    get_property(languages GLOBAL PROPERTY BASE_LANGUAGES)
    foreach (language IN LISTS languages)
        set(compatible FALSE)
        cmake_language(CALL base_${language}_is_compatible_project "${directory}" compatible)
        if (compatible)
            set(${out_var} "${language}" PARENT_SCOPE)
            return()
        endif ()
    endforeach ()

    set(${out_var} "" PARENT_SCOPE)
endfunction()

function(base_add_project directory)
    if (NOT IS_ABSOLUTE "${directory}")
        set(directory "${CMAKE_CURRENT_SOURCE_DIR}/${directory}")
    endif ()
    get_filename_component(name "${directory}" NAME)

    base_detect_project_language("${directory}" language)
    if (NOT language)
        message(STATUS "Skipping project '${name}': no language matched")
        return()
    endif ()

    get_property(languages GLOBAL PROPERTY BASE_LANGUAGES)
    list(FIND languages "${language}" index)
    if (index EQUAL -1)
        message(FATAL_ERROR "Project '${name}' declares unknown language '${language}'")
    endif ()

    message(STATUS "Project '${name}' -> ${language}")
    cmake_language(CALL base_${language}_add_project "${directory}" "${name}")
endfunction()

function(base_discover_projects root)
    file(GLOB entries
            LIST_DIRECTORIES TRUE
            RELATIVE "${root}"
            CONFIGURE_DEPENDS
            "${root}/*"
    )

    foreach (entry IN LISTS entries)
        # Dot- and underscore-prefixed folders are support folders, not projects.
        if (entry MATCHES "^[._]")
            continue()
        endif ()

        set(directory "${root}/${entry}")
        if (IS_DIRECTORY "${directory}")
            base_add_project("${directory}")
        endif ()
    endforeach ()
endfunction()

function(base_finalize_projects)
    get_property(targets GLOBAL PROPERTY BASE_PROJECT_TARGETS)
    list(REMOVE_DUPLICATES targets)

    if (targets)
        add_custom_target(all-projects DEPENDS ${targets})
        message(STATUS "all-projects -> ${targets}")
    else ()
        add_custom_target(all-projects)
        message(STATUS "all-projects -> no targets registered")
    endif ()
endfunction()
