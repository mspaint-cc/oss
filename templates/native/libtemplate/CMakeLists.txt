## Static library template.
##
## Copy this folder to projects/lib<name> (for example projects/libwidget).
## The target name comes from the folder, so ${BASE_PROJECT_NAME} becomes
## "widget" after the copy.

base_native_project()

if (BUILD_TESTING)
    base_add_test(${BASE_PROJECT_NAME}_tests
            tests/TemplateTests.cpp
    )
    target_link_libraries(${BASE_PROJECT_NAME}_tests PRIVATE ${BASE_PROJECT_NAME})
endif ()

# Link dependencies here, for example:
# target_link_libraries(${BASE_PROJECT_NAME} PUBLIC other_target)
