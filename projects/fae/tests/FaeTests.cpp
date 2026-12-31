//
// Created by Dottik on 24/12/2026.
//
#include "LuauLexer.hpp"
#include "Rename.hpp"
#include "VariableGraph.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <set>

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

TEST_CASE("Type annotations declare no names and if-expressions open no block", "[fae][lexer]") {
    const Fae::DocumentGraph graph = Fae::ExtractGraph(Fae::LexLuau(
        "local function pick(config: {title: string, size: number}, other: Map<string, number>)\n"
        "    local flags: {first: number, second: number} = config\n"
        "    local chosen = if other then flags else config\n"
        "    return chosen\n"
        "end\n"
        "local function later()\n"
        "    local inner = 1\n"
        "    return inner\n"
        "end\n"));
    std::set<std::string> declared;
    for (const auto& variable : graph.variables) {
        if (!variable.declaration.empty()) {
            declared.insert(variable.name);
        }
    }
    CHECK(declared == std::set<std::string>{"pick", "config", "other", "flags", "chosen", "later", "inner"});
}

TEST_CASE("Locals read inside string interpolation bind to their declaration", "[fae][graph]") {
    const std::string source =
        "do local a = 1 print(`x {a} \\{a} {`{a + #{a}}`}`) end\n"
        "do local a = 2 print(a) end\n";
    const std::vector<Fae::LexToken> tokens = Fae::LexLuau(source);
    std::string joined;
    for (const Fae::LexToken& token : tokens) {
        joined += token.text;
    }
    REQUIRE(joined == source);
    std::vector<std::int64_t> counts;
    for (const Fae::GraphVariable& variable : Fae::ExtractGraph(tokens).variables) {
        counts.push_back(variable.occurrences);
    }
    REQUIRE(counts == std::vector<std::int64_t>{4, 2});
}

TEST_CASE("Type names are not uses of a local with the same name", "[fae][graph]") {
    const Fae::DocumentGraph graph = Fae::ExtractGraph(Fae::LexLuau(
        "local Legend = {}\n"
        "local T = require(script.T)\n"
        "export type Legend<V = string> = { Legend: V, make: (Legend: number) -> Legend<V>? }\n"
        "local later: Legend\n"
        "later = Legend :: Legend | T.Legend | typeof(Legend)\n"
        "local function f<Legend>(a: Legend, ...: Legend): Legend return a end\n"));
    std::map<std::string, std::int64_t> counts;
    for (const Fae::GraphVariable& variable : graph.variables) {
        counts[variable.name] += variable.occurrences;
    }
    REQUIRE(counts == std::map<std::string, std::int64_t>{{"Legend", 3}, {"T", 2}, {"a", 2}, {"f", 1}, {"later", 2}});
}

TEST_CASE("An if statement after `;` or an optional type keeps the enclosing scope", "[fae][graph]") {
    const Fae::DocumentGraph graph = Fae::ExtractGraph(Fae::LexLuau(
        "local function f(value: Instance)\n"
        "  local a = value; if a then return end; if a then return end\n"
        "  local b = a :: Instance?\n"
        "  if b then end\n"
        "  local c, d = ...\n"
        "  c.x = d :: number?\n"
        "  return value, a, b, c, d\n"
        "end\n"));
    std::map<std::string, std::int64_t> counts;
    for (const Fae::GraphVariable& variable : graph.variables) {
        counts[variable.name] += variable.occurrences;
    }
    REQUIRE(counts == std::map<std::string, std::int64_t>{{"a", 5}, {"b", 3}, {"c", 3}, {"d", 3}, {"f", 1}, {"value", 3}});
}

TEST_CASE("Initialisers and loop iterators read the outer name", "[fae][graph]") {
    const Fae::DocumentGraph graph = Fae::ExtractGraph(Fae::LexLuau(
        "local next, type, pairs = next, type, pairs\n"
        "local skill = {}\n"
        "for _, skill in ipairs(skill.list) do print(skill) end\n"
        "for _, part in if skill then skill.parts else {} do print(part) end\n"
        "local type = skill.kind\n"
        "local part = if skill then part else if skill then nil else nil\n"
        "return next, pairs, skill, part\n"));
    std::vector<std::pair<std::string, std::int64_t>> counts;
    for (const Fae::GraphVariable& variable : graph.variables) {
        if (variable.name != "_") {
            counts.emplace_back(variable.name, variable.occurrences);
        }
    }
    std::ranges::sort(counts);
    REQUIRE(counts == std::vector<std::pair<std::string, std::int64_t>>{
        {"next", 2}, {"pairs", 2}, {"part", 2}, {"part", 2}, {"skill", 2}, {"skill", 8}});
}

// Occurrences per declared local, in declaration order.
static std::vector<std::int64_t> Occurrences(const std::string &source) {
    std::vector<std::int64_t> counts;
    for (const Fae::GraphVariable &variable : Fae::ExtractGraph(Fae::LexLuau(source)).variables) {
        counts.push_back(variable.occurrences);
    }
    return counts;
}

TEST_CASE("A condition's local is visible only in the block it guards", "[fae][graph]") {
    using Counts = std::vector<std::int64_t>;
    CHECK(Occurrences("local x = 1 if local x = x then print(x) else print(x) end print(x)") == Counts{4, 2});
    CHECK(Occurrences("local x = 1 if const x = 2 then print(x) elseif local y = x then print(y, x) end print(x)") == Counts{4, 2, 2});
    CHECK(Occurrences("local x = 1 while local x = x do print(x) end print(x)") == Counts{3, 2});
    CHECK(Occurrences("local x = 1 local y = if local x = x then x elseif local z = x then z else x print(x, y)") == Counts{5, 2, 2, 2});
}

TEST_CASE("A parenthesis after a value that cannot be called starts a statement", "[fae][graph]") {
    using Counts = std::vector<std::int64_t>;
    for (const char *value : {"1", "nil", "true", "'s'", "{}", "function() end"}) {
        CHECK(Occurrences("local a = " + std::string(value) + " (function() a = 2 end)() return a") == Counts{3});
    }
    // A call's string or table argument can be called again, so `b` still reads the outer `a`.
    CHECK(Occurrences("local a = 1 local a = f 'x' (a) return a") == Counts{2, 2});
    CHECK(Occurrences("local a = 1 local a = f {} (a) return a") == Counts{2, 2});
}

TEST_CASE("Relations record sibling arguments and the order of a local's uses", "[fae][graph]") {
    const std::string source = "local a = get()\nwarn(\"missing\", a.Name)\na:Destroy()\n";
    const auto has = [&](bool relations, std::string_view prefix) {
        const Fae::DocumentGraph graph = Fae::ExtractGraph(Fae::LexLuau(source), 0.0, 0, nullptr, relations);
        return std::ranges::any_of(graph.variables.at(0).features, [&](const std::string &feature) { return feature.starts_with(prefix); });
    };
    for (const std::string_view prefix : {"sib:", "then:"}) {
        CHECK(has(true, prefix));
        CHECK_FALSE(has(false, prefix));
    }
}
