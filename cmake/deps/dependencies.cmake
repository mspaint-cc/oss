# Third-party packages are fetched through CPM. Their cache location comes from
# the CPM_SOURCE_CACHE environment variable; see cmake/modules/caches.cmake.
include("${CMAKE_CURRENT_LIST_DIR}/CPM.cmake")

include("${CMAKE_CURRENT_LIST_DIR}/nlohmann_json.cmake")

if (BUILD_TESTING)
    include("${CMAKE_CURRENT_LIST_DIR}/catch2.cmake")
endif ()
