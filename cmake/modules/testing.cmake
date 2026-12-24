## Test projects are ordinary native executables that link Catch2::Catch2WithMain.
## Registration with CTest is part of the wrapper so a test project only declares
## its sources and the library it exercises.

function(base_add_test target)
    base_add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE Catch2::Catch2WithMain)
    catch_discover_tests(${target})
endfunction()
