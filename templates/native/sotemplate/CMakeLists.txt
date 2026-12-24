## Shared library template.
##
## Copy this folder to projects/so<name> (for example projects/sowidget).
## The target name comes from the folder, so ${BASE_PROJECT_NAME} becomes
## "widget" after the copy.

base_native_project()

# Export public symbols on Windows without requiring an API macro in the
# template. Replace this with an explicit export macro when the library grows.
set_target_properties(${BASE_PROJECT_NAME} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

if (BUILD_TESTING)
    base_add_test(${BASE_PROJECT_NAME}_tests
            tests/SampleTests.cpp
    )
    target_link_libraries(${BASE_PROJECT_NAME}_tests PRIVATE ${BASE_PROJECT_NAME})
endif ()
