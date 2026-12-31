//
// Created by Dottik on 24/12/2026.
//
#include "Rename.hpp"

#include "LuauLexer.hpp"
#include "VariableGraph.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>

namespace Fae {
    static bool Matches(const std::vector<std::string> &patterns, std::string_view name) {
        return std::ranges::any_of(patterns, [&](std::string_view pattern) {
            return pattern.ends_with('*') ? name.starts_with(pattern.substr(0, pattern.size() - 1)) : name == pattern;
        });
    }

    // The identifier each local with guesses takes: the best one no global, named local or overlapping local holds.
    static std::map<std::int32_t, std::string> FreeNames(const DocumentGraph &graph, const std::vector<std::vector<Guess>> &names) {
        std::vector<std::pair<std::size_t, std::size_t>> spans(graph.variables.size(), {SIZE_MAX, 0});
        std::set<std::string> taken; // globals and kept local-function names: a local renamed to one would shadow it
        const auto &keywords = LuauKeywords();
        const auto keyword = [&](const std::string &name) { return std::ranges::find(keywords, name) != keywords.end(); };
        std::string open; // the brackets around the current symbol
        for (std::size_t at = 0; at < graph.sequence.size(); ++at) {
            const std::string &symbol = graph.sequence[at];
            if (symbol == "{" || symbol == "(" || symbol == "[") {
                open.push_back(symbol[0]);
            } else if ((symbol == "}" || symbol == ")" || symbol == "]") && !open.empty()) {
                open.pop_back();
            }
            const std::int32_t local = graph.sequence_variable[at];
            if (local >= 0) {
                auto &[first, last] = spans[static_cast<std::size_t>(local)];
                first = std::min(first, at);
                last = std::max(last, at);
                if (graph.variables[static_cast<std::size_t>(local)].debug_named) {
                    taken.insert(symbol);
                }
                continue;
            }
            const bool member = at > 0 && (graph.sequence[at - 1] == "." || graph.sequence[at - 1] == ":");
            // Only inside braces: the comma of `a, b = 1, 2` also precedes a `=`.
            const bool key = at > 0 && !open.empty() && open.back() == '{' && (graph.sequence[at - 1] == "{" || graph.sequence[at - 1] == ",") &&
                             at + 1 < graph.sequence.size() && graph.sequence[at + 1] == "=";
            const bool word = !symbol.empty() && (std::isalpha(static_cast<unsigned char>(symbol[0])) != 0 || symbol[0] == '_');
            if (word && !member && !key && !keyword(symbol)) {
                taken.insert(symbol);
            }
        }
        // Two locals may share a name when their occurrence spans are disjoint: neither can see the other.
        std::map<std::string, std::vector<std::pair<std::size_t, std::size_t>>> used;
        std::map<std::int32_t, std::string> renamed;
        // Pieces copied from strings or operators can spell non-identifiers (`^`); those are never written.
        const auto identifier = [&](const std::string &name) {
            return !name.empty() && (std::isalpha(static_cast<unsigned char>(name[0])) != 0 || name[0] == '_') &&
                   std::ranges::all_of(name, [](char value) { return std::isalnum(static_cast<unsigned char>(value)) != 0 || value == '_'; }) && !keyword(name);
        };
        const auto renamable = [&](std::size_t variable) {
            const GraphVariable &local = graph.variables[variable];
            return local.name != "_" && !local.debug_named && std::ranges::any_of(names[variable], identifier, &Guess::name);
        };
        // A local that keeps its name holds it over its own span, so no other local may take it there.
        for (std::size_t variable = 0; variable < graph.variables.size(); ++variable) {
            if (!renamable(variable)) {
                used[graph.variables[variable].name].push_back(spans[variable]);
            }
        }
        for (std::size_t variable = 0; variable < graph.variables.size(); ++variable) {
            if (!renamable(variable)) {
                continue;
            }
            const auto span = spans[variable];
            const auto free = [&](const std::string &name) {
                return !taken.contains(name) &&
                       std::ranges::none_of(used[name], [&](const auto &other) { return other.first <= span.second && span.first <= other.second; });
            };
            std::string stem;
            for (const Guess &guess : names[variable]) {
                if (identifier(guess.name)) {
                    if (free(guess.name)) {
                        stem = guess.name;
                        break;
                    }
                    stem = stem.empty() ? guess.name : stem;
                }
            }
            std::string chosen = stem;
            for (int suffix = 2; !free(chosen); ++suffix) {
                chosen = stem + std::to_string(suffix);
            }
            used[chosen].push_back(span);
            renamed[static_cast<std::int32_t>(variable)] = chosen;
        }
        return renamed;
    }

    // `code` with the tokens at the given indices replaced. Each token is located in the original text and the gaps
    // are copied, so characters the lexer does not keep (long-bracket delimiters) survive.
    static std::string ReplaceTokens(const std::string &code, const std::vector<LexToken> &tokens, const std::map<std::size_t, std::string> &replacements) {
        std::string out;
        std::size_t cursor = 0;
        for (std::size_t at = 0; at < tokens.size(); ++at) {
            if (tokens[at].text.empty()) {
                continue;
            }
            const std::size_t found = code.find(tokens[at].text, cursor);
            if (found == std::string::npos) {
                break;
            }
            const auto replaced = replacements.find(at);
            out.append(code, cursor, found - cursor);
            out += replaced != replacements.end() ? replaced->second : tokens[at].text;
            cursor = found + tokens[at].text.size();
        }
        out.append(code, cursor, std::string::npos);
        return out;
    }

    Renaming RenameScript(const Model &model, const std::string &code, std::int64_t beam, const Selection &selection) {
        const std::vector<LexToken> tokens = LexLuau(code);
        const bool relations = model.Settings().Get("cards") > 0;
        DocumentGraph graph = ExtractGraph(tokens, 0.0, 0, nullptr, relations);
        std::vector<std::int64_t> kept, shown;
        for (std::size_t id = 0; id < graph.variables.size(); ++id) {
            const std::string &name = graph.variables[id].name;
            if ((!selection.only.empty() && !Matches(selection.only, name)) || Matches(selection.skip, name)) {
                kept.push_back(static_cast<std::int64_t>(id));
                if (!PlaceholderName(name)) {
                    shown.push_back(static_cast<std::int64_t>(id));
                }
            }
        }
        if (!shown.empty()) {
            graph = ExtractGraph(tokens, 0.0, 0, &shown, relations);
        }
        // Only locals with a target are decoded, and `anon_N` / `__x` come out of extraction without one.
        for (GraphVariable &variable : graph.variables) {
            if (variable.target.empty() && !variable.debug_named && variable.name != "_") {
                variable.target = {"x"};
            }
        }
        for (const std::int64_t id : kept) {
            graph.variables[static_cast<std::size_t>(id)].target.clear();
        }

        std::vector<std::vector<Guess>> names(graph.variables.size());
        const std::vector<Sample> windows = EncodeScript(graph, model.Vocabulary(), model.Settings());
        for (std::size_t first = 0; first < windows.size(); first += model.WindowsPerPass()) {
            const std::span pass = std::span(windows).subspan(first, std::min(model.WindowsPerPass(), windows.size() - first));
            auto generated = model.Generate(pass, beam);
            std::size_t at = 0;
            for (const Sample &window : pass) {
                for (const Local &local : window.variables) {
                    if (local.target) {
                        names[static_cast<std::size_t>(local.origin)] = std::move(generated[at]);
                    }
                    ++at;
                }
            }
        }

        std::vector<std::vector<Guess>> confident = names;
        for (std::size_t variable = 0; variable < confident.size(); ++variable) {
            std::erase_if(confident[variable], [&](const Guess &guess) { return std::exp(guess.score) < selection.min_confidence; });
            if (confident[variable].empty()) {
                graph.variables[variable].debug_named = true;
            }
        }
        Renaming result;
        const std::map<std::int32_t, std::string> renamed = FreeNames(graph, confident);
        for (const auto &[variable, chosen] : renamed) {
            RenamedLocal local{graph.variables[static_cast<std::size_t>(variable)].name, chosen, {}};
            for (const Guess &guess : names[static_cast<std::size_t>(variable)]) {
                local.candidates.emplace_back(guess.name, std::exp(guess.score));
            }
            result.locals.push_back(std::move(local));
        }
        std::map<std::size_t, std::string> replacements;
        for (std::size_t at = 0; at < graph.sequence.size(); ++at) {
            if (const auto found = renamed.find(graph.sequence_variable[at]); found != renamed.end()) {
                replacements[graph.sequence_token[at]] = found->second;
            }
        }
        result.source = ReplaceTokens(code, tokens, replacements);
        return result;
    }
} // namespace Fae
