//
// Created by Dottik on 24/12/2026.
//
#pragma once

#include "VariableGraph.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

/// Turns a script's scope graph into the model's input windows.
namespace Fae {
    inline constexpr std::int64_t kPiecePad = 0, kPieceBos = 1, kPieceEos = 2, kPieceUnk = 3, kPieceMask = 4, kPieceSpecials = 5;
    // Words fall back to letters and bytes, so the unknown row is free to separate lines.
    inline constexpr std::int64_t kPieceSeparator = kPieceUnk;
    inline constexpr std::string_view kContinuation = "##";
    inline constexpr std::int64_t kScriptRoles = 9, kEngramReads = 4;
    inline constexpr std::int64_t kStructureFields = 22, kStructureBaseFields = 16, kStructureBuckets = 16, kStructureFineBuckets = 64;
    inline constexpr std::int64_t kFlowFields = 3, kFlowBuckets = 16;
    inline constexpr std::uint8_t kStructureAbsent = 255;

    /// The checkpoint's "config" object; a key the checkpoint omits takes the default given at the read.
    struct Config {
        std::unordered_map<std::string, std::int64_t> values;

        std::int64_t Get(const std::string &key, std::int64_t fallback = 0) const {
            const auto found = values.find(key);
            return found == values.end() ? fallback : found->second;
        }
    };

    struct Vocab {
        std::vector<std::string> pieces; // index = row; specials are empty
        std::unordered_map<std::string, std::int64_t> index;
        std::unordered_map<std::string, std::int64_t> feature_index;
        std::unordered_set<std::string> engram_names;

        /// Longest known piece at each position, falling back to a letter or byte.
        std::vector<std::int64_t> Encode(const std::string &word) const;
        /// Pieces back to the one word they spell.
        std::string Decode(const std::vector<std::int64_t> &rows) const;
    };

    struct Anchor {
        std::int64_t kind = 0;
        std::vector<std::int64_t> pieces;
    };

    struct Local {
        std::int32_t origin = 0; // index into DocumentGraph::variables
        bool target = false;     // whether this window names it
        std::vector<std::int64_t> features;
        std::vector<Anchor> anchors;
    };

    struct Sample {
        std::vector<std::int32_t> pieces, locals; // [tokens]; locals: index into `variables`, -1 = none
        std::vector<std::int8_t> kinds;           // [tokens] 0 first piece, 1 continuation, 2 string, 3 hidden
        std::vector<std::int32_t> scopes;         // [tokens] function or block id, empty without scope rotation
        std::vector<std::int32_t> functions;      // [tokens] innermost function, empty without function_read
        // Per scope id, cos then sin of each plane; one copy shared by the script's windows.
        std::shared_ptr<const std::vector<float>> scope_angles;
        std::vector<std::uint8_t> structure, flow;
        std::shared_ptr<const std::vector<std::uint64_t>> engram_keys; // [symbols of the script], shared likewise
        std::vector<std::int32_t> engram_symbol; // [tokens]
        std::vector<Local> variables;
    };

    bool IsScriptKeyword(const std::string &text);

    std::uint64_t FeatureHash(const std::string &feature);

    /// Windows of at most `context` tokens; windows with nothing to name are left out.
    std::vector<Sample> EncodeScript(const DocumentGraph &graph, const Vocab &vocab, const Config &config);
} // namespace Fae
