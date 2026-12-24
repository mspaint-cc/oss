#include <catch2/catch_test_macros.hpp>

#include "Sample/Sample.hpp"

TEST_CASE("Sample returns a value", "[sample]") { REQUIRE(Sample::Value() == 42); }
