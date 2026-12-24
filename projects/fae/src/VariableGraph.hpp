#pragma once

/// Per-variable usage graphs for the graph renamer.
///
/// Every local, parameter and loop binding of a document is one node. Its own
/// name and the names of all other locals are hidden (obfuscated input has
/// neither), except function locals: compiled Luau keeps their debug names, so
/// they are never renamed and their names are evidence for the variables around
/// them. Otherwise only surviving evidence is kept: field and method names, global
/// names, strings, keywords and the syntactic role of each occurrence. Locals
/// that appear in each other's initialiser, assignment or loop source are
/// linked as neighbours.

#include "LuauLexer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace Fae {

/// A name as lowercase subtokens: `getPlayerHealth` -> {get, player, health}.
using NameParts = std::vector<std::string>;

NameParts NormalizeName(std::string_view name);
/// Temporaries and generic names of 1 to 3 letters (`i`, `v2`, `obj`); they are not graded.
bool TrivialName(const NameParts& name);
/// Equal up to casing, numbering, plurals and common abbreviations (`str`/`string`). Synonyms do not count.
bool SameName(const NameParts& guess, const NameParts& truth);
/// Every word of a string literal, normalized: `"Player died"` -> {player, died}.
NameParts StringParts(std::string_view text);
std::string JoinParts(const NameParts& parts);
/// Names a decompiler invents (`__fission_v1`, `anon_41_0`): always hidden, never a target.
bool DecompilerPlaceholder(std::string_view name);
/// DecompilerPlaceholder plus `v12`, `arg3`, `upval2`: no source name even on a debug-named function.
bool PlaceholderName(std::string_view name);

struct GraphEvidence {
    std::string relation;
    NameParts parts;
};

struct GraphVariable {
    std::string name;
    NameParts target;
    std::int64_t occurrences = 0;
    /// `local function f` / `local f = function`: the name survives compilation.
    bool debug_named = false;
    /// How it was declared (`local`, `param`, `method_param`, `for_in0`, `for_num`, `local_function`, ...), and
    /// its place in that declaration's name list.
    std::string declaration;
    std::int32_t declaration_position = 0;
    /// Sparse relation features, e.g. `decl:local`, `use_method:connect`.
    std::vector<std::string> features;
    /// Identifier or string evidence a name can be copied from.
    std::vector<GraphEvidence> evidence;
    std::vector<std::int64_t> neighbours;
    /// Token stream of the function body a function local or parameter belongs to, locals
    /// blanked (`p0..` parameters, `@` the function, `$` other locals).
    std::vector<std::string> body;
    /// Per occurrence (first `kWindowOccurrences`), the 2 * kWindowRadius + 1 symbols centred on
    /// it, blanked like the n-grams; "" past the document edge.
    std::vector<std::vector<std::string>> windows;
    /// Name candidates read off the code (`kAnchorTypes` kind, parts), at most kMaxAnchors.
    std::vector<std::pair<std::int32_t, NameParts>> anchors;
    /// Per anchor, the source text it was read from as written (`Players`, `PlayerData`).
    std::vector<std::string> raw_anchors;
};

/// Anchor kinds: init tail, GetService string, child-lookup string, require tail, iterated
/// collection singular, indexed collection singular, table-constructor key, stripped callee,
/// Instance.new class.
inline constexpr std::int32_t kAnchorTypes = 9;
inline constexpr std::size_t kMaxAnchors = 8;

inline constexpr std::int64_t kWindowRadius = 16;
inline constexpr std::size_t kWindowOccurrences = 16;

struct DocumentGraph {
    std::vector<GraphVariable> variables;
    /// Every document symbol, blanked like the windows with no variable as `@` (hidden locals
    /// are `$`), and per symbol the local it names (-1 for anything else).
    std::vector<std::string> sequence;
    std::vector<std::int32_t> sequence_variable;
    std::vector<std::size_t> sequence_token;  // per symbol, index of its first lexer token
    /// Per symbol, a string literal's text ("" for anything else); `sequence` shows it as `"`.
    std::vector<std::string> sequence_literal;
    /// Per symbol, its innermost function (1.. in source order, 0 = top level) and that function's
    /// enclosing one; `function` through its `end` belong to the function.
    std::vector<std::int32_t> sequence_scope, sequence_parent;
    /// The same over every block (function, do, for, while, repeat, and each if / elseif / else branch).
    std::vector<std::int32_t> sequence_block, sequence_block_parent;
    std::vector<std::int32_t> sequence_line;  // per symbol, its source line
    /// Per symbol: 1 when a function opens at it / closes at it.
    std::vector<std::uint8_t> sequence_open, sequence_close;
};

/// `hide_functions`: share of debug-named function locals hidden and kept as targets (seeded by `seed`).
/// `shown`: variable ids whose names in `tokens` are read as visible names, not as targets.
DocumentGraph ExtractGraph(const std::vector<LexToken>& tokens, double hide_functions = 0.0, std::uint64_t seed = 0,
                           const std::vector<std::int64_t>* shown = nullptr);

/// Copy candidates: contiguous runs of 1-3 evidence subtokens plus the
/// singular of each, deduplicated, with the relations that produced them.
struct NameCandidate {
    NameParts parts;
    std::vector<std::string> sources;
};

std::vector<NameCandidate> CopyCandidates(const GraphVariable& variable);

} // namespace Fae
