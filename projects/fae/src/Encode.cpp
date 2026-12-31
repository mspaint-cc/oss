//
// Created by Dottik on 24/12/2026.
//
#include "Encode.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <numbers>
#include <set>

namespace Fae {
    static std::string BytePiece(unsigned char value) {
        static constexpr std::string_view kHex = "0123456789abcdef";
        return std::string{'<', kHex[value >> 4], kHex[value & 15], '>'};
    }

    std::vector<std::int64_t> Vocab::Encode(const std::string &word) const {
        if (const auto found = index.find(word); found != index.end()) {
            return {found->second};
        }
        constexpr std::size_t kLongest = 24;
        std::vector<std::int64_t> rows;
        std::string key;
        for (std::size_t at = 0; at < word.size();) {
            std::size_t length = std::min(kLongest, word.size() - at);
            for (; length > 1; --length) {
                key.assign(at == 0 ? std::string_view() : kContinuation);
                key.append(word, at, length);
                if (const auto found = index.find(key); found != index.end()) {
                    rows.push_back(found->second);
                    break;
                }
            }
            if (length == 1) {
                key.assign(at == 0 ? std::string_view() : kContinuation);
                key.push_back(word[at]);
                auto found = index.find(key);
                if (found == index.end()) {
                    found = index.find(BytePiece(static_cast<unsigned char>(word[at])));
                }
                if (found == index.end()) {
                    return {kPieceUnk};
                }
                rows.push_back(found->second);
            }
            at += length;
        }
        return rows.empty() ? std::vector<std::int64_t>{kPieceUnk} : rows;
    }

    std::string Vocab::Decode(const std::vector<std::int64_t> &rows) const {
        std::string word;
        for (const std::int64_t row : rows) {
            const std::string &piece = pieces[static_cast<std::size_t>(row)];
            if (piece.size() == 4 && piece.front() == '<' && piece.back() == '>') {
                word.push_back(static_cast<char>(std::stoi(piece.substr(1, 2), nullptr, 16)));
            } else {
                word += piece.starts_with(kContinuation) ? piece.substr(kContinuation.size()) : piece;
            }
        }
        return word;
    }

    bool IsScriptKeyword(const std::string &text) {
        static const std::set<std::string> keywords{"and",   "break", "do",  "else", "elseif", "end",    "false", "for",  "function", "if",    "in",
                                                    "local", "nil",   "not", "or",   "repeat", "return", "then",  "true", "until",    "while", "continue"};
        return keywords.contains(text);
    }

    std::uint64_t FeatureHash(const std::string &feature) {
        std::uint64_t hash = 1469598103934665603ull;
        for (const char value : feature) {
            hash = (hash ^ static_cast<unsigned char>(value)) * 1099511628211ull;
        }
        return hash;
    }

    // Identifiers whole; string contents as their words and punctuation, all as written.
    static std::vector<std::string> SymbolPieces(const std::string &symbol, const std::string &literal) {
        if (symbol != "\"") {
            return {symbol};
        }
        std::vector<std::string> out;
        for (std::size_t at = 0; at < literal.size();) {
            const unsigned char value = static_cast<unsigned char>(literal[at]);
            std::size_t end = at + 1;
            if (std::isspace(value) != 0) {
                ++at;
                continue;
            }
            if (std::isalnum(value) != 0 || value == '_') {
                while (end < literal.size() && (std::isalnum(static_cast<unsigned char>(literal[end])) != 0 || literal[end] == '_')) {
                    ++end;
                }
            } else if (value == '%' && end < literal.size() && std::isalpha(static_cast<unsigned char>(literal[end])) != 0) {
                ++end;
            }
            out.push_back(literal.substr(at, end - at));
            at = end;
        }
        if (out.empty()) {
            out.push_back("\"\"");
        }
        return out;
    }

    static std::vector<float> ScopeAngles(const DocumentGraph &graph, std::int64_t planes, bool blocks, bool graded) {
        const std::vector<std::int32_t> &scopes = blocks ? graph.sequence_block : graph.sequence_scope;
        const std::vector<std::int32_t> &parents = blocks ? graph.sequence_block_parent : graph.sequence_parent;
        std::size_t functions = 1;
        for (const std::int32_t scope : scopes) {
            functions = std::max(functions, static_cast<std::size_t>(scope) + 1);
        }
        std::vector<std::size_t> parent(functions, 0);
        for (std::size_t at = 0; at < scopes.size() && at < parents.size(); ++at) {
            parent[static_cast<std::size_t>(scopes[at])] = static_cast<std::size_t>(parents[at]);
        }
        const std::size_t count = static_cast<std::size_t>(planes), depth_planes = count / 2;
        std::vector<double> angle(functions * count, 0.0);
        std::vector<std::uint64_t> depth(functions, 0), children(functions, 0);
        // Ids open in source order, so a parent's angles are final before its children's.
        for (std::size_t function = 1; function < functions; ++function) {
            const std::size_t up = parent[function] < function ? parent[function] : 0;
            depth[function] = depth[up] + 1;
            const std::uint64_t child = children[up]++;
            for (std::size_t plane = 0; plane < count; ++plane) {
                if (plane < depth_planes) {
                    angle[function * count + plane] = static_cast<double>(depth[function]) * std::pow(0.5, 0.5 * static_cast<double>(plane));
                    continue;
                }
                std::uint64_t z = (depth[function] << 40) ^ (child << 8) ^ plane ^ 0x9e3779b97f4a7c15ull;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
                z ^= z >> 31;
                const double reach = graded ? std::numbers::pi / 2.0 * std::pow(0.5, 0.5 * static_cast<double>(plane - depth_planes)) : std::numbers::pi;
                const double edge = (static_cast<double>(z >> 11) * 0x1.0p-53 * 2.0 - 1.0) * reach;
                angle[function * count + plane] = angle[up * count + plane] + edge;
            }
        }
        std::vector<float> table(functions * 2 * count);
        for (std::size_t function = 0; function < functions; ++function) {
            for (std::size_t plane = 0; plane < count; ++plane) {
                table[function * 2 * count + plane] = static_cast<float>(std::cos(angle[function * count + plane]));
                table[function * 2 * count + count + plane] = static_cast<float>(std::sin(angle[function * count + plane]));
            }
        }
        return table;
    }

    // Per symbol, kStructureFields log2 buckets (0 = none or zero): block depth, function depth, locals visible,
    // locals declared in its block so far, a local's ordinal, total uses and gap since its last use, lines since its
    // block opened, and whether it starts a line. A local is declared in the block of its first occurrence. Then: blocks
    // and lines since the local's declaration, tokens to its next use, the next and previous symbol's role, locals the
    // function declares, and loop depth.
    // `spans`, per variable, gets the first and last symbol its declaration codes were read from.
    static std::vector<std::uint8_t>
    StructureCodes(const DocumentGraph &graph, bool absent, bool fine, std::vector<std::pair<std::size_t, std::size_t>> &spans) {
        const std::size_t count = graph.sequence.size();
        std::vector<std::uint8_t> codes(count * static_cast<std::size_t>(kStructureFields), 0);
        if (graph.sequence_block.size() != count || graph.sequence_line.size() != count) {
            return codes;
        }
        // log2 buckets; fine: exact below 32, then one per power of two from 32 up.
        const std::int64_t buckets = fine ? kStructureFineBuckets : kStructureBuckets;
        const auto bucket = [&](std::int64_t value) {
            const std::int64_t wide = std::bit_width(static_cast<std::uint64_t>(std::max<std::int64_t>(value, 0)));
            const std::int64_t code = !fine ? wide : value < 32 ? value : 32 + wide - 6;
            return static_cast<std::uint8_t>(value <= 0 ? 0 : std::min(buckets - 1, code));
        };
        std::size_t blocks = 1, functions = 1;
        for (std::size_t at = 0; at < count; ++at) {
            blocks = std::max(blocks, static_cast<std::size_t>(graph.sequence_block[at]) + 1);
            functions = std::max(functions, static_cast<std::size_t>(graph.sequence_scope[at]) + 1);
        }
        std::vector<std::int32_t> block_parent(blocks, 0), block_depth(blocks, 0), function_depth(functions, 0), block_line(blocks, -1);
        std::vector<std::int64_t> declared(blocks, 0);
        std::vector<std::int64_t> uses(graph.variables.size(), 0), seen(graph.variables.size(), 0), last(graph.variables.size(), 0);
        std::vector<std::int64_t> declared_block(graph.variables.size(), 0), declared_line(graph.variables.size(), 0), next_gap(count, 0);
        std::vector<std::int64_t> function_locals(functions, 0), loop_depth(blocks, 0), next_use(graph.variables.size(), -1);
        bool pending_loop = false;
        for (std::size_t at = 0; at < count; ++at) {
            const std::size_t block = static_cast<std::size_t>(graph.sequence_block[at]), function = static_cast<std::size_t>(graph.sequence_scope[at]);
            const std::string &symbol = graph.sequence[at];
            if (symbol == "for" || symbol == "while" || symbol == "repeat") {
                pending_loop = true;
            } else if (symbol == "if" || symbol == "function") {
                pending_loop = false;
            }
            if (block != 0 && block_line[block] < 0) {
                block_parent[block] = graph.sequence_block_parent[at];
                block_depth[block] = block_depth[static_cast<std::size_t>(block_parent[block])] + 1;
                loop_depth[block] = loop_depth[static_cast<std::size_t>(block_parent[block])] + (pending_loop ? 1 : 0);
                pending_loop = false;
            }
            if (const std::int32_t local = graph.sequence_variable[at]; local >= 0 && uses[static_cast<std::size_t>(local)] == 0) {
                declared_block[static_cast<std::size_t>(local)] = static_cast<std::int64_t>(block);
                declared_line[static_cast<std::size_t>(local)] = graph.sequence_line[at];
                ++function_locals[function];
            }
            if (function != 0 && function_depth[function] == 0) {
                function_depth[function] = function_depth[static_cast<std::size_t>(graph.sequence_parent[at])] + 1;
            }
            if (block_line[block] < 0) {
                block_line[block] = graph.sequence_line[at];
            }
            if (graph.sequence_variable[at] >= 0) {
                ++uses[static_cast<std::size_t>(graph.sequence_variable[at])];
            }
        }
        for (std::size_t at = count; at-- > 0;) {
            if (const std::int32_t local = graph.sequence_variable[at]; local >= 0) {
                std::int64_t &next = next_use[static_cast<std::size_t>(local)];
                next_gap[at] = next < 0 ? 0 : next - static_cast<std::int64_t>(at);
                next = static_cast<std::int64_t>(at);
            }
        }
        const auto role = [&](std::size_t at, bool next) -> std::uint8_t {
            if (next ? at + 1 >= count : at == 0) {
                return 0;
            }
            const std::string &s = graph.sequence[next ? at + 1 : at - 1];
            const bool compare = s == "==" || s == "~=" || s == "<" || s == ">" || s == "<=" || s == ">=";
            const bool arith = s == "+" || s == "-" || s == "*" || s == "/" || s == "%" || s == "^" || s == ".." || s == "//";
            if (next) {
                return s == "="                            ? 1
                       : s == "(" || s == "\"" || s == "{" ? 2
                       : s == "."                          ? 3
                       : s == ":"                          ? 4
                       : s == "["                          ? 5
                       : s == ","                          ? 6
                       : s == ")"                          ? 7
                       : compare                           ? 8
                       : arith                             ? 9
                       : s == "then" || s == "do"          ? 10
                                                           : 11;
            }
            return s == "local"                                                 ? 1
                   : s == "for"                                                 ? 2
                   : s == "in"                                                  ? 3
                   : s == "function"                                            ? 4
                   : s == "="                                                   ? 5
                   : s == "("                                                   ? 6
                   : s == ","                                                   ? 7
                   : s == "return"                                              ? 8
                   : s == "."                                                   ? 9
                   : s == ":"                                                   ? 10
                   : compare                                                    ? 11
                   : arith                                                      ? 12
                   : s == "if" || s == "while" || s == "elseif" || s == "until" ? 13
                   : s == "not" || s == "#" || s == "and" || s == "or"          ? 14
                                                                                : 15;
        };
        const auto named = [&](const std::string &s) {
            return !s.empty() && (std::isalpha(static_cast<unsigned char>(s.front())) || s.front() == '_' || s.front() == '$' || s.front() == '@') &&
                   !IsScriptKeyword(s);
        };
        // What follows the `=` of a declaration: 1 table, 2 function, 3 string, 4 number, 5 call, 6 member, 7 name,
        // 8 boolean or nil, 9 other; 0 when it has none.
        const auto assigned = [&](std::size_t from, std::size_t &last) -> std::uint8_t {
            std::size_t equals = from + 1;
            while (equals < count && equals < from + 16 && graph.sequence[equals] != "=" && graph.sequence_line[equals] == graph.sequence_line[from]) {
                ++equals;
            }
            if (equals + 1 >= count || graph.sequence[equals] != "=") {
                return 0;
            }
            std::size_t value = equals + 1;
            last = value;
            const std::string &s = graph.sequence[value];
            if (s == "{" || s == "function" || s == "\"") {
                return s == "{" ? 1 : s == "function" ? 2 : 3;
            }
            if (s == "true" || s == "false" || s == "nil") {
                return 8;
            }
            if (std::isdigit(static_cast<unsigned char>(s.front()))) {
                return 4;
            }
            if (!named(s)) {
                return 9;
            }
            bool member = false;
            while (value + 2 < count && (graph.sequence[value + 1] == "." || graph.sequence[value + 1] == ":")) {
                member = true;
                value += 2;
            }
            const std::string next = value + 1 < count ? graph.sequence[value + 1] : std::string();
            last = std::min(value + 1, count - 1);
            return next == "(" || next == "\"" || next == "{" ? 5 : member ? 6 : 7;
        };
        std::vector<std::uint8_t> declaration(graph.variables.size(), 0), initializer(graph.variables.size(), 0);
        spans.assign(graph.variables.size(), {0, 0});
        for (std::size_t at = 0; at < count; ++at) {
            const std::int32_t local = graph.sequence_variable[at];
            if (local < 0 || declaration[static_cast<std::size_t>(local)] != 0) {
                continue;
            }
            const std::size_t index = static_cast<std::size_t>(local);
            const std::string &kind = graph.variables[index].declaration;
            declaration[index] = kind == "local"              ? 1
                                 : kind == "param"            ? 2
                                 : kind == "method_param"     ? 3
                                 : kind == "for_in0"          ? 4
                                 : kind.starts_with("for_in") ? 5
                                 : kind == "for_num"          ? 6
                                 : kind == "local_function"   ? 7
                                                              : 8;
            std::size_t last = std::min(at + 2, count - 1);
            if (kind == "local" || kind == "for_num") {
                initializer[index] = assigned(at, last);
            }
            spans[index] = {at >= 2 ? at - 2 : 0, std::max(last, std::min(at + 2, count - 1))};
        }
        std::fill(block_line.begin(), block_line.end(), -1);
        std::size_t line_first = 0;
        for (std::size_t at = 0; at < count; ++at) {
            const std::size_t block = static_cast<std::size_t>(graph.sequence_block[at]);
            block_line[block] = block_line[block] < 0 ? graph.sequence_line[at] : block_line[block];
            std::int64_t visible = 0;
            for (std::size_t up = block;; up = static_cast<std::size_t>(block_parent[up])) {
                visible += declared[up];
                if (up == 0) {
                    break;
                }
            }
            std::uint8_t *code = codes.data() + at * static_cast<std::size_t>(kStructureFields);
            code[0] = bucket(block_depth[block]);
            code[1] = bucket(function_depth[static_cast<std::size_t>(graph.sequence_scope[at])]);
            code[2] = bucket(visible);
            code[3] = bucket(declared[block]);
            if (const std::int32_t local = graph.sequence_variable[at]; local >= 0) {
                const std::size_t index = static_cast<std::size_t>(local);
                if (seen[index] == 0) {
                    ++declared[block];
                }
                code[4] = bucket(++seen[index]);
                code[5] = bucket(uses[index]);
                code[6] = seen[index] == 1 ? 0 : bucket(static_cast<std::int64_t>(at) - last[index]);
                last[index] = static_cast<std::int64_t>(at);
                code[9] = bucket(block_depth[block] - block_depth[static_cast<std::size_t>(declared_block[index])]);
                code[10] = bucket(graph.sequence_line[at] - declared_line[index]);
                code[11] = bucket(next_gap[at]);
                code[19] = declaration[index];
                code[20] = initializer[index];
                code[21] = static_cast<std::uint8_t>(std::min<std::int64_t>(buckets - 1, graph.variables[index].declaration_position + 1));
            } else {
                if (absent) {
                    code[4] = code[5] = code[6] = code[9] = code[10] = code[11] = kStructureAbsent;
                }
                code[19] = code[20] = code[21] = kStructureAbsent;
            }
            if (at == 0 || graph.sequence_line[at] != graph.sequence_line[at - 1]) {
                line_first = at;
            }
            code[16] = at > 0 ? role(at - 1, false) : 0;
            code[17] = at + 1 < count ? role(at + 1, true) : 0;
            code[18] = role(line_first + 1, false);
            code[7] = bucket(graph.sequence_line[at] - block_line[block]);
            code[8] = at == 0 || graph.sequence_line[at] != graph.sequence_line[at - 1] ? 1 : 0;
            code[12] = role(at, true);
            code[13] = role(at, false);
            code[14] = bucket(function_locals[static_cast<std::size_t>(graph.sequence_scope[at])]);
            code[15] = bucket(loop_depth[block]);
        }
        return codes;
    }

    // Input_flow: bracket depth, argument position and the side of the line's `=`.
    static std::vector<std::array<std::uint8_t, kFlowFields>> FlowCodes(const DocumentGraph &graph) {
        const std::size_t count = graph.sequence.size();
        std::vector<std::array<std::uint8_t, kFlowFields>> flow(count);
        std::vector<std::size_t> open{0}; // commas seen per open bracket; the first entry is outside any
        const auto capped = [](std::size_t value) { return static_cast<std::uint8_t>(std::min<std::size_t>(value, kFlowBuckets - 1)); };
        for (std::size_t at = 0; at < count;) {
            std::size_t end = at, equals = count;
            for (; end < count && graph.sequence_line[end] == graph.sequence_line[at]; ++end) {
                if (equals == count && graph.sequence[end] == "=") {
                    equals = end;
                }
            }
            for (; at < end; ++at) {
                flow[at] = {
                    capped(open.size() - 1), capped(open.size() > 1 ? open.back() + 1 : 0),
                    static_cast<std::uint8_t>(
                        equals == count || at == equals ? 0
                        : at < equals                   ? 1
                                                        : 2
                    )
                };
                const std::string &symbol = graph.sequence[at];
                if (symbol == "(" || symbol == "{" || symbol == "[") {
                    open.push_back(0);
                } else if ((symbol == ")" || symbol == "}" || symbol == "]") && open.size() > 1) {
                    open.pop_back();
                } else if (symbol == ",") {
                    ++open.back();
                }
            }
        }
        return flow;
    }

    // Evidence card lines, `relation words...`, most telling first; only relations the declaring line cannot show.
    static std::vector<std::pair<std::string, std::string>> CardLines(const std::vector<std::string> &features, std::size_t limit) {
        static constexpr std::string_view kOrder[] = {"param_arg", "fn", "callee_", "cb", "link_"};
        static const std::unordered_set<std::string_view> silent{"fn_arity",        "fn_ret",       "fn_kw",        "fn_op",
                                                                 "callee_fn_arity", "callee_fn_kw", "callee_fn_ret", "callee_fn_op"};
        std::vector<std::pair<std::string, std::string>> lines;
        for (const std::string_view prefix : kOrder) {
            // A relation's whole names (`=`) when it has them, else its parts (`:`) joined.
            std::vector<std::pair<std::string, std::string>> whole, parts;
            for (const std::string &feature : features) {
                const std::size_t split = feature.find_first_of(":=");
                if (split == std::string::npos || !feature.starts_with(prefix)) {
                    continue;
                }
                const std::string relation = feature.substr(0, split), value = feature.substr(split + 1);
                if (silent.contains(relation) || value.starts_with('#')) {
                    continue;
                }
                if (feature[split] == '=') {
                    whole.emplace_back(relation, value);
                    continue;
                }
                const auto same = std::ranges::find(parts, relation, &std::pair<std::string, std::string>::first);
                if (same == parts.end()) {
                    parts.emplace_back(relation, value);
                } else {
                    same->second += ' ' + value;
                }
            }
            for (const auto &line : parts) {
                if (std::ranges::find(whole, line.first, &std::pair<std::string, std::string>::first) == whole.end()) {
                    whole.push_back(line);
                }
            }
            for (const auto &line : whole) {
                // Two call sites passing the same name say it once.
                if (std::ranges::find(lines, line) == lines.end()) {
                    lines.push_back(line);
                }
            }
        }
        lines.resize(std::min(lines.size(), limit));
        return lines;
    }

    // Which symbols the input shows. View 1 drops filler; view 2 also drops lines with no local and no control flow.
    static std::vector<char> View(const DocumentGraph &graph, std::int64_t view) {
        std::vector<char> shown(graph.sequence.size(), 1);
        if (view > 1) {
            static const std::unordered_set<std::string> block_words{"if",     "for",  "while", "function", "repeat", "else",
                                                                    "elseif", "end",  "until", "return",   "break",  "continue"};
            for (std::size_t first = 0, end = 0; first < graph.sequence.size(); first = end) {
                bool keep = false;
                for (end = first; end < graph.sequence.size() && graph.sequence_line[end] == graph.sequence_line[first]; ++end) {
                    keep = keep || graph.sequence_variable[end] >= 0 || block_words.contains(graph.sequence[end]);
                }
                std::fill(shown.begin() + static_cast<std::ptrdiff_t>(first), shown.begin() + static_cast<std::ptrdiff_t>(end), keep);
            }
        }
        for (std::size_t at = 0; view > 0 && at < graph.sequence.size(); ++at) {
            const std::string &symbol = graph.sequence[at];
            const bool filler = symbol == "local" || symbol == "then" || symbol == "do" || symbol == "," || symbol == ")" || symbol == "]" ||
                                symbol == "}" || (view > 2 && (symbol == "end" || symbol == "(" || symbol == "[" || symbol == "{" || symbol == "."));
            shown[at] = shown[at] && !filler;
        }
        return shown;
    }

    static Local DescribeLocal(const DocumentGraph &graph, std::int32_t id, bool owned, const Vocab &vocab, const Config &config) {
        const GraphVariable &variable = graph.variables[static_cast<std::size_t>(id)];
        Local local{id, owned && !variable.target.empty(), {}, {}};
        for (const std::string &feature : variable.features) {
            if (const auto found = vocab.feature_index.find(feature); found != vocab.feature_index.end()) {
                local.features.push_back(found->second);
            }
        }
        if (config.Get("anchor_bias") <= 0 || !local.target) {
            return local;
        }
        const std::vector<std::int64_t> spelled_name = vocab.Encode(variable.name);
        if (std::ranges::find(spelled_name, kPieceUnk) != spelled_name.end()) {
            return local;
        }
        for (std::size_t at = 0; at < variable.anchors.size(); ++at) {
            const auto &[kind, parts] = variable.anchors[at];
            const std::vector<std::int64_t> spelled = vocab.Encode(at < variable.raw_anchors.size() ? variable.raw_anchors[at] : JoinParts(parts));
            if (!spelled.empty() && std::ranges::find(spelled, kPieceUnk) == spelled.end()) {
                local.anchors.push_back({kind, spelled});
            }
        }
        return local;
    }

    std::vector<Sample> EncodeScript(const DocumentGraph &graph, const Vocab &vocab, const Config &config) {
        const std::size_t symbols = graph.sequence.size(), variables = graph.variables.size();
        const bool blocks = config.Get("block_scopes") > 0;
        const std::vector<std::int32_t> &scope_ids = blocks ? graph.sequence_block : graph.sequence_scope;
        const bool rotated = config.Get("scope_rotation") > 0 && scope_ids.size() == symbols;
        const bool keyed = config.Get("engram_general") > 0;

        std::vector<std::pair<std::size_t, std::size_t>> declaration_spans;
        const std::vector<std::uint8_t> structure =
            config.Get("structure_codes") > 0 ? StructureCodes(graph, config.Get("structure_absent") > 0, config.Get("structure_codes") > 1, declaration_spans)
                                              : std::vector<std::uint8_t>();
        const auto flow = config.Get("input_flow") > 0 ? FlowCodes(graph) : std::vector<std::array<std::uint8_t, kFlowFields>>();

        Sample document;
        std::vector<std::uint64_t> engram_keys; // [symbols]
        std::vector<std::size_t> token_symbol; // [tokens] the symbol each piece spells
        const std::int64_t view = config.Get("view"), cards = config.Get("cards");
        const std::vector<char> in_view = View(graph, view);
        std::int32_t last_line = -1;
        std::vector<char> carded(variables, 0);
        std::vector<std::int32_t> pending; // locals first met on the current line
        // Each pending local's card follows its line, reading as part of the line's last symbol.
        const auto deal_cards = [&](std::size_t symbol) {
            const auto push = [&](std::int64_t piece, std::int8_t kind, std::int32_t owner) {
                document.pieces.push_back(static_cast<std::int32_t>(piece));
                document.kinds.push_back(kind);
                document.locals.push_back(owner);
                token_symbol.push_back(symbol);
            };
            const auto words = [&](std::string_view text, std::int32_t owner) {
                for (std::size_t begin = 0; begin < text.size();) {
                    std::size_t end = begin;
                    while (end < text.size() && std::isalnum(static_cast<unsigned char>(text[end]))) {
                        ++end;
                    }
                    if (end == begin) {
                        ++begin;
                        continue;
                    }
                    std::vector<std::int64_t> rows;
                    for (const std::string &word : SymbolPieces(std::string(text.substr(begin, end - begin)), "")) {
                        const std::vector<std::int64_t> spelled = vocab.Encode(word);
                        rows.insert(rows.end(), spelled.begin(), spelled.end());
                    }
                    for (std::size_t piece = 0; piece < rows.size(); ++piece) {
                        push(rows[piece], static_cast<std::int8_t>(piece == 0 ? 0 : 1), owner);
                    }
                    begin = end;
                }
            };
            for (const std::int32_t owner : pending) {
                for (const auto &[relation, value] : CardLines(graph.variables[static_cast<std::size_t>(owner)].features, static_cast<std::size_t>(cards))) {
                    push(kPieceSeparator, 0, -1);
                    words(relation, -1);
                    words(value, owner); // the local's pooled uses read its evidence
                }
            }
            pending.clear();
        };
        for (std::size_t at = 0; at < symbols; ++at) {
            const std::string &symbol = graph.sequence[at];
            const std::int32_t local = graph.sequence_variable[at];
            if (!pending.empty() && graph.sequence_line[at] != last_line) {
                deal_cards(at - 1);
            }
            if (keyed) {
                const bool syntax = !symbol.empty() && symbol != "\"" &&
                                    (IsScriptKeyword(symbol) || !(std::isalnum(static_cast<unsigned char>(symbol[0])) || symbol[0] == '_'));
                engram_keys.push_back(
                    local >= 0                                      ? 1ull
                    : symbol == "\""                                ? 2ull
                    : syntax || vocab.engram_names.contains(symbol) ? FeatureHash(symbol)
                                                                    : 3ull
                );
            }
            const auto push = [&](std::int64_t piece, std::int8_t kind, std::int32_t owner) {
                document.pieces.push_back(static_cast<std::int32_t>(piece));
                document.kinds.push_back(kind);
                document.locals.push_back(owner);
                token_symbol.push_back(at);
            };
            if (!in_view[at]) {
                continue;
            }
            if (cards > 0 && local >= 0 && symbol == "$" && !carded[static_cast<std::size_t>(local)]) {
                carded[static_cast<std::size_t>(local)] = 1;
                pending.push_back(local);
            }
            if (config.Get("line_separator") > 0 && last_line >= 0 && graph.sequence_line[at] != last_line) {
                push(kPieceSeparator, 0, -1);
            }
            last_line = graph.sequence_line[at];
            // "$" marks a hidden local; a local that kept its name reads like any other symbol.
            if (local >= 0 && symbol == "$") {
                push(kPieceMask, 3, local);
                continue;
            }
            const bool string = symbol == "\"";
            const std::string literal = string && at < graph.sequence_literal.size() ? graph.sequence_literal[at] : std::string();
            std::vector<std::int64_t> rows;
            for (const std::string &word : SymbolPieces(symbol, literal)) {
                const std::vector<std::int64_t> spelled = vocab.Encode(word);
                rows.insert(rows.end(), spelled.begin(), spelled.end());
            }
            for (std::size_t piece = 0; piece < rows.size(); ++piece) {
                push(rows[piece], static_cast<std::int8_t>(string ? 2 : piece == 0 ? 0 : 1), -1);
            }
        }
        if (symbols > 0) {
            deal_cards(symbols - 1);
        }
        const bool functioned = config.Get("function_read") > 0 && graph.sequence_scope.size() == symbols;
        for (const std::size_t symbol : token_symbol) {
            if (functioned) {
                document.functions.push_back(graph.sequence_scope[symbol]);
            }
            if (!structure.empty()) {
                const auto begin = structure.begin() + static_cast<std::ptrdiff_t>(symbol * kStructureFields);
                document.structure.insert(document.structure.end(), begin, begin + kStructureFields);
            }
            if (!flow.empty()) {
                document.flow.insert(document.flow.end(), flow[symbol].begin(), flow[symbol].end());
            }
            if (keyed) {
                document.engram_symbol.push_back(static_cast<std::int32_t>(symbol));
            }
            if (rotated) {
                document.scopes.push_back(scope_ids[symbol]);
            }
        }

        const std::int64_t length = static_cast<std::int64_t>(document.pieces.size()), context = config.Get("context");
        std::vector<std::int64_t> starts;
        for (std::int64_t start = 0; start == 0 || start < length; start += context) {
            starts.push_back(std::min(start, std::max<std::int64_t>(0, length - context)));
        }
        // A local is named by the window holding most of its uses.
        std::vector<std::vector<std::int64_t>> uses(starts.size(), std::vector<std::int64_t>(variables, 0));
        std::vector<std::size_t> home(variables, 0);
        for (std::size_t window = 0; window < starts.size(); ++window) {
            for (std::int64_t at = starts[window]; at < std::min(length, starts[window] + context); ++at) {
                if (const std::int32_t local = document.locals[static_cast<std::size_t>(at)]; local >= 0) {
                    const auto index = static_cast<std::size_t>(local);
                    if (++uses[window][index] > uses[home[index]][index]) {
                        home[index] = window;
                    }
                }
            }
        }
        const auto scope_angles = std::make_shared<const std::vector<float>>(
            rotated ? ScopeAngles(graph, config.Get("width") / config.Get("heads") / 2, blocks, config.Get("scope_graded") > 0) : std::vector<float>()
        );
        const auto shared_keys = std::make_shared<const std::vector<std::uint64_t>>(std::move(engram_keys));

        std::vector<Sample> windows;
        for (std::size_t window = 0; window < starts.size(); ++window) {
            Sample part;
            part.scope_angles = scope_angles;
            part.engram_keys = shared_keys;
            std::vector<std::int32_t> compact(variables, -1);
            bool targeted = false;
            const auto begin = static_cast<std::size_t>(starts[window]);
            const auto end = static_cast<std::size_t>(std::min(length, starts[window] + context));
            const auto slice = [&](const auto &from, std::size_t stride, auto &to) {
                if (!from.empty()) {
                    to.assign(from.begin() + static_cast<std::ptrdiff_t>(begin * stride), from.begin() + static_cast<std::ptrdiff_t>(end * stride));
                }
            };
            slice(document.pieces, 1, part.pieces);
            slice(document.kinds, 1, part.kinds);
            slice(document.scopes, 1, part.scopes);
            slice(document.functions, 1, part.functions);
            slice(document.structure, kStructureFields, part.structure);
            slice(document.flow, kFlowFields, part.flow);
            slice(document.engram_symbol, 1, part.engram_symbol);
            for (std::size_t at = begin; at < end; ++at) {
                std::int32_t local = document.locals[at];
                if (local >= 0) {
                    std::int32_t &renamed = compact[static_cast<std::size_t>(local)];
                    if (renamed < 0) {
                        renamed = static_cast<std::int32_t>(part.variables.size());
                        part.variables.push_back(DescribeLocal(graph, local, home[static_cast<std::size_t>(local)] == window, vocab, config));
                        targeted = targeted || part.variables.back().target;
                    }
                    local = renamed;
                }
                part.locals.push_back(local);
            }
            if (targeted) {
                windows.push_back(std::move(part));
            }
        }
        return windows;
    }
} // namespace Fae
