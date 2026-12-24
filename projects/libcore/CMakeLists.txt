## libcore -> static library target "core".
base_native_project()

## Tests live with the project they exercise.
if (BUILD_TESTING)
    base_add_test(core_tests
            tests/CoreTests.cpp
    )
endif ()
