CPMAddPackage(
        NAME nlohmann_json
        GITHUB_REPOSITORY nlohmann/json
        GIT_TAG v3.12.0
        OPTIONS
        "JSON_BuildTests OFF"
        "JSON_Install OFF"
)

if (TARGET nlohmann_json)
    set_target_properties(nlohmann_json PROPERTIES SYSTEM ON)
endif ()
