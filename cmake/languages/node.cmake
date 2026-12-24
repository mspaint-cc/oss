## JS/TS projects stay owned by their package manager. CMake only adds wrapper
## targets for installation and the scripts declared in package.json.

function(base_node_is_compatible_project directory out_var)
    if (EXISTS "${directory}/package.json")
        set(${out_var} TRUE PARENT_SCOPE)
    else ()
        set(${out_var} FALSE PARENT_SCOPE)
    endif ()
endfunction()

function(base_node_add_project directory name)
    file(READ "${directory}/package.json" package_json)

    # Prefer the Windows command shims; the extensionless npm/pnpm files are
    # POSIX shell scripts and cannot be launched directly by CTest.
    find_program(PNPM_EXECUTABLE NAMES pnpm.cmd pnpm)
    find_program(YARN_EXECUTABLE NAMES yarn.cmd yarn)
    find_program(NPM_EXECUTABLE NAMES npm.cmd npm)

    if (PNPM_EXECUTABLE)
        set(package_manager "${PNPM_EXECUTABLE}")
    elseif (YARN_EXECUTABLE)
        set(package_manager "${YARN_EXECUTABLE}")
    elseif (NPM_EXECUTABLE)
        set(package_manager "${NPM_EXECUTABLE}")
    else ()
        message(WARNING "Skipping Node project '${name}': no package manager was found on PATH")
        return()
    endif ()

    string(MAKE_C_IDENTIFIER "${name}" project_id)
    set(install_target "node.${project_id}.install")
    set(build_target "")

    add_custom_target(${install_target}
            COMMAND ${package_manager} install
            WORKING_DIRECTORY "${directory}"
            USES_TERMINAL
            COMMENT "Installing Node project ${name}"
    )

    if (package_json MATCHES "\"build\"[ \t\r\n]*:")
        set(build_target "node.${project_id}.build")
        add_custom_target(${build_target}
                COMMAND ${package_manager} run build
                WORKING_DIRECTORY "${directory}"
                USES_TERMINAL
                COMMENT "Building Node project ${name}"
        )
        add_dependencies(${build_target} ${install_target})
        base_register_project_target(${build_target})
    else ()
        message(STATUS "Node project '${name}' has no build script; no build target added")
    endif ()

    if (package_json MATCHES "\"test\"[ \t\r\n]*:")
        set(test_target "node.${project_id}.test")
        add_custom_target(${test_target}
                COMMAND ${package_manager} run test
                WORKING_DIRECTORY "${directory}"
                USES_TERMINAL
                COMMENT "Testing Node project ${name}"
        )
        add_dependencies(${test_target} ${install_target})
        if (build_target)
            add_dependencies(${test_target} ${build_target})
        endif ()

        if (BUILD_TESTING)
            add_test(NAME "node.${project_id}.test"
                    COMMAND ${package_manager} run test
                    WORKING_DIRECTORY "${directory}"
            )
        endif ()
    endif ()
endfunction()
