## .NET projects stay owned by MSBuild/dotnet. CMake only adds wrapper targets so
## one build entry point can drive them without pretending CMake understands
## NuGet project references.

function(base_dotnet_is_compatible_project directory out_var)
    file(GLOB project_files
            CONFIGURE_DEPENDS
            "${directory}/*.sln"
            "${directory}/*.slnx"
            "${directory}/*.csproj"
            "${directory}/*.fsproj"
            "${directory}/*.vbproj"
    )

    if (project_files)
        set(${out_var} TRUE PARENT_SCOPE)
    else ()
        set(${out_var} FALSE PARENT_SCOPE)
    endif ()
endfunction()

function(base_dotnet_add_project directory name)
    find_program(DOTNET_EXECUTABLE NAMES dotnet dotnet.exe)

    if (NOT DOTNET_EXECUTABLE)
        message(WARNING "Skipping .NET project '${name}': dotnet was not found on PATH")
        return()
    endif ()

    # A VS developer prompt exports Platform=x64, which makes MSBuild look for a
    # solution configuration that .NET solutions do not define by default.
    set(dotnet_command
            "${CMAKE_COMMAND}" -E env --unset=Platform
            "${DOTNET_EXECUTABLE}"
    )

    string(MAKE_C_IDENTIFIER "${name}" project_id)
    set(restore_target "dotnet.${project_id}.restore")
    set(build_target "dotnet.${project_id}.build")
    set(test_target "dotnet.${project_id}.test")

    add_custom_target(${restore_target}
            COMMAND ${dotnet_command} restore "${directory}" --nologo
            WORKING_DIRECTORY "${directory}"
            USES_TERMINAL
            COMMENT "dotnet restore ${name}"
    )

    add_custom_target(${build_target}
            COMMAND ${dotnet_command} build "${directory}" --nologo --no-restore
            WORKING_DIRECTORY "${directory}"
            USES_TERMINAL
            COMMENT "dotnet build ${name}"
    )
    add_dependencies(${build_target} ${restore_target})
    base_register_project_target(${build_target})

    add_custom_target(${test_target}
            COMMAND ${dotnet_command} test "${directory}" --nologo --no-build --no-restore
            WORKING_DIRECTORY "${directory}"
            USES_TERMINAL
            COMMENT "dotnet test ${name}"
    )
    add_dependencies(${test_target} ${build_target})

    if (BUILD_TESTING)
        add_test(NAME "dotnet.${project_id}.test"
                COMMAND ${dotnet_command} test "${directory}" --nologo
                WORKING_DIRECTORY "${directory}"
        )
    endif ()
endfunction()
