## fae -> executable target "fae": inference for Fae checkpoints.
base_native_project()
target_link_libraries(fae PRIVATE ctensor nlohmann_json)

if (BUILD_TESTING)
    base_add_test(fae_tests
            tests/FaeTests.cpp
            src/Encode.cpp
            src/LuauLexer.cpp
            src/Model.cpp
            src/Rename.cpp
            src/VariableGraph.cpp
    )
    target_link_libraries(fae_tests PRIVATE ctensor nlohmann_json)
    target_include_directories(fae_tests PRIVATE src)
    target_compile_definitions(fae_tests PRIVATE _CRT_SECURE_NO_WARNINGS)
endif ()

install(TARGETS fae COMPONENT fae)
install(FILES "${CMAKE_SOURCE_DIR}/LICENSE" DESTINATION . COMPONENT fae)
