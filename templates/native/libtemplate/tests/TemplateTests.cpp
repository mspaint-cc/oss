#include <catch2/catch_test_macros.hpp>

#include "Template/Template.hpp"

TEST_CASE("Template greets", "[template]") {
    REQUIRE_FALSE(Template::Greeting().empty());
}
