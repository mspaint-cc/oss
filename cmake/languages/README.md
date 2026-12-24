# Language modules

Each `*.cmake` file here teaches the root build about one language. The loader
in [`cmake/modules/project_registry.cmake`](../modules/project_registry.cmake)
sorts the files lexically, includes them, and uses them to classify every folder
under `projects/`.

A module named `<language>.cmake` must export two functions:

```cmake
# Return TRUE in out_var when this module understands the project directory.
function(base_<language>_is_compatible_project directory out_var)
    if (EXISTS "${directory}/some-project-file")
        set(${out_var} TRUE PARENT_SCOPE)
    else ()
        set(${out_var} FALSE PARENT_SCOPE)
    endif ()
endfunction()

# Define the CMake targets for the project. name is the project folder name.
function(base_<language>_add_project directory name)
    # add_subdirectory(...) for native CMake projects, or add_custom_target(...)
    # wrappers that delegate to the ecosystem's own build tool.
endfunction()
```

`add_project` owns setup for its ecosystem. Native projects call
`add_subdirectory`; the .NET module adds restore/build targets; the Node module
adds install/build targets. Keep setup that mutates the project tree (package
installs, restores) in build targets rather than running it during configure.

Modules are loaded inside the loader's function scope. Define functions (and
cache or global properties) at file scope if they need to outlive loading; an
ordinary variable set at file scope will not persist.

The filename is normalised with `string(MAKE_C_IDENTIFIER)`, so
`c-sharp.cmake` becomes language id `c_sharp` and must export
`base_c_sharp_is_compatible_project` / `base_c_sharp_add_project`.

## Detection order and overrides

Modules are tried in lexical filename order. The first compatible module owns
the project. To remove ambiguity, put a one-word `project.type` file in the
project root:

```text
projects/my-app/project.type   # contains: node
```

`skip` or `none` keeps a folder out of the build entirely.

## Adding a language

1. Add `cmake/languages/<language>.cmake` with the two functions above.
2. Re-run CMake.

No root file needs editing; the loader discovers the module. See
`native.cmake`, `dotnet.cmake`, and `node.cmake` for working examples.
