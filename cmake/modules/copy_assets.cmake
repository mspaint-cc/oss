# Mirrors an assets directory next to the target's output so the executable can
# load resources relative to its own directory. The copies are a build dependency
# of the target rather than a post-build step, so an up-to-date executable still
# picks up edited assets.
#
#   base_target_copy_assets(<target> [SOURCE_DIR <dir>] [DESTINATION <name>])
#
# SOURCE_DIR defaults to <project>/assets. DESTINATION defaults to the source
# directory's name, so the output keeps the same relative layout.

function(base_target_copy_assets target)
    cmake_parse_arguments(ARG "" "SOURCE_DIR;DESTINATION" "" ${ARGN})

    if (NOT ARG_SOURCE_DIR)
        set(ARG_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets")
    endif ()

    if (NOT IS_DIRECTORY "${ARG_SOURCE_DIR}")
        message(STATUS "No assets directory at ${ARG_SOURCE_DIR}; skipping assets for ${target}")
        return()
    endif ()

    file(GLOB_RECURSE asset_files
            RELATIVE "${ARG_SOURCE_DIR}"
            LIST_DIRECTORIES FALSE
            CONFIGURE_DEPENDS
            "${ARG_SOURCE_DIR}/*"
    )
    # .gitkeep only exists so an empty assets/ survives version control.
    list(FILTER asset_files EXCLUDE REGEX "(^|/)\\.gitkeep$")

    if (NOT asset_files)
        message(STATUS "No assets found in ${ARG_SOURCE_DIR}; skipping assets for ${target}")
        return()
    endif ()

    if (NOT ARG_DESTINATION)
        get_filename_component(ARG_DESTINATION "${ARG_SOURCE_DIR}" NAME)
    endif ()

    # add_custom_command(OUTPUT) cannot use target generator expressions, so derive the
    # destination from the runtime output directory the presets configure instead.
    set(output_root "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    if (NOT output_root)
        set(output_root "${CMAKE_CURRENT_BINARY_DIR}")
    elseif (CMAKE_CONFIGURATION_TYPES)
        # Multi-config generators append the configuration to the runtime output directory.
        string(APPEND output_root "/$<CONFIG>")
    endif ()

    set(copied_assets "")
    foreach (asset IN LISTS asset_files)
        set(source_path "${ARG_SOURCE_DIR}/${asset}")
        set(destination_path "${output_root}/${ARG_DESTINATION}/${asset}")
        get_filename_component(destination_dir "${destination_path}" DIRECTORY)

        add_custom_command(
                OUTPUT "${destination_path}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${destination_dir}"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${source_path}" "${destination_path}"
                DEPENDS "${source_path}"
                COMMENT "copying resource ${asset} to output directory"
                VERBATIM
        )
        list(APPEND copied_assets "${destination_path}")
    endforeach ()

    add_custom_target(${target}.Assets
            DEPENDS ${copied_assets}
    )
    add_dependencies(${target} ${target}.Assets)
endfunction()
