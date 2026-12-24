cmake_minimum_required(VERSION 4.0)

project(oss
        VERSION 0.1.0
        DESCRIPTION "mspaint open-source monorepo"
        LANGUAGES CXX C
)

# CMake modules live outside the project tree so project folders stay self-contained.
list(APPEND CMAKE_MODULE_PATH
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules"
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/deps"
)

include(project_options)
include(caches)
include(sanitizers)
include(compiler_flags)

if (USE_CCACHE)
    include(ccache)
endif ()

# CTest must be included before dependencies so BUILD_TESTING decides whether
# Catch2 is fetched at all.
include(CTest)
include(dependencies)

include(targets)
if (BUILD_TESTING)
    include(testing)
endif ()
include(copy_assets)
include(project_registry)

# Shared runtime resources. Applications opt in with base_target_copy_assets().
set(BASE_ASSETS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets"
        CACHE PATH "Directory mirrored next to built applications")

## Languages
##
## Every cmake/languages/*.cmake module is loaded automatically. Detection runs
## in lexical order; a one-word project.type file overrides it when needed.

base_load_languages("${CMAKE_CURRENT_SOURCE_DIR}/cmake/languages")

## Projects
##
## Every immediate child of projects/ is inspected. Native projects are added
## as CMake subdirectories; other languages get native-tool wrapper targets.

base_discover_projects("${CMAKE_CURRENT_SOURCE_DIR}/projects")
base_finalize_projects()
