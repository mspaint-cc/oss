# Cache locations are environment-driven so CI and local checkouts can share them.
#
#   CPM_SOURCE_CACHE=/path/to/cpm-cache
#   CCACHE_DIR=/path/to/ccache
#
# CPM reads CPM_SOURCE_CACHE from the environment by itself; mirroring it into
# the CMake cache makes it visible in CMakeCache.txt and IDE settings.

if (NOT DEFINED CPM_SOURCE_CACHE AND DEFINED ENV{CPM_SOURCE_CACHE})
    set(CPM_SOURCE_CACHE "$ENV{CPM_SOURCE_CACHE}" CACHE PATH "Shared CPM dependency cache")
endif ()

if (DEFINED ENV{CCACHE_DIR})
    message(STATUS "ccache directory from environment: $ENV{CCACHE_DIR}")
endif ()

# Keep FetchContent's build directories inside each preset's binary tree.
# Configurations must not share them: parallel Debug/Release/ASan configures
# race while populating/removing the same dependency source directories.
# Downloaded sources are still shared through CPM_SOURCE_CACHE.
set(FETCHCONTENT_BASE_DIR "${CMAKE_BINARY_DIR}/fetchcontent"
        CACHE PATH "Per-build FetchContent directory" FORCE)
