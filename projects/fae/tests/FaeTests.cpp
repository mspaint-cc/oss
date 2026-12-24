//
// Created by Dottik on 24/12/2026.
//
#include "Rename.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstdlib>

static const char *const kScript = R"(local Players = game:GetService("Players")
local v1 = Players.LocalPlayer
local function v2(v3)
    local v4 = v3.Character
    return v4 and v4:FindFirstChild("HumanoidRootPart")
end
print(v2(v1))
)";

TEST_CASE("Fae checkpoint renames a script", "[fae]") {
    // Weights are not part of the repository; point FAE_MODEL at a checkpoint to run this.
    const char *path = std::getenv("FAE_MODEL");
    if (path == nullptr) {
        SKIP("FAE_MODEL is not set");
    }
    const Fae::Model model = Fae::Model::Load(path, Ct::Device::Cpu);
    CHECK(model.Parameters() > 0);
    const Fae::Renaming renaming = Fae::RenameScript(model, kScript, 5);
    CHECK(renaming.locals.size() > 0);
    CHECK(renaming.source.find("local v1 ") == std::string::npos);
}

TEST_CASE("Fae never renames a local onto a name another keeps", "[fae]") {
    const char *path = std::getenv("FAE_MODEL");
    if (path == nullptr) {
        SKIP("FAE_MODEL is not set");
    }
    const Fae::Model model = Fae::Model::Load(path, Ct::Device::Cpu);
    const Fae::Renaming renaming =
        Fae::RenameScript(model, "local Players = 1\nlocal v1 = game:GetService(\"Players\")\nprint(v1, Players)\n", 5, {.only = {"v1"}, .skip = {}});
    CHECK(renaming.source.find("local Players = game") == std::string::npos);
}

TEST_CASE("Fae rejects a file that is not a checkpoint", "[fae]") { CHECK_THROWS(Fae::Model::Load("does-not-exist.snm", Ct::Device::Cpu)); }
