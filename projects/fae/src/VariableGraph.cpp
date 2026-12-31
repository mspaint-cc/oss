#include "VariableGraph.hpp"

#include <algorithm>
#include <initializer_list>
#include <cstdlib>
#include <cmath>
#include <array>
#include <cctype>
#include <map>
#include <random>
#include <set>
#include <string_view>
#include <unordered_map>

namespace Fae {

namespace {

enum class ItemKind { Name, Keyword, Op, Number, String };

struct Item {
    ItemKind kind = ItemKind::Op;
    std::string text;
    std::int64_t line = 0;
    std::size_t token = 0;
};

bool Is(const Item& item, ItemKind kind, std::string_view text) {
    return item.kind == kind && item.text == text;
}

bool IsOp(const Item& item, std::string_view text) {
    return Is(item, ItemKind::Op, text);
}

bool IsKeyword(const Item& item, std::string_view text) {
    return Is(item, ItemKind::Keyword, text);
}

// The `(` opening the parameters of the `function` at `at`, past a dotted name and generics; size() if none.
std::size_t HeaderOpen(const std::vector<Item>& items, std::size_t at) {
    std::size_t open = at + 1;
    while (open < items.size() && !IsOp(items[open], "(")) {
        const Item& item = items[open];
        if (item.kind != ItemKind::Name && !IsOp(item, ".") && !IsOp(item, ":") && !IsOp(item, "<")
            && !IsOp(item, ">") && !IsOp(item, ",") && !IsOp(item, "...")) {
            return items.size();
        }
        ++open;
    }
    return open;
}

// Code tokens without whitespace; string bodies collapse into one String item
// and comments are dropped (they can spell out the hidden name).
std::vector<Item> CodeItems(const std::vector<LexToken>& tokens) {
    std::vector<Item> items;
    std::int64_t line = 0;
    std::size_t index = 0;
    while (index < tokens.size()) {
        const LexToken& token = tokens[index];
        if (token.kind == TokenKind::Newline) {
            ++line;
            ++index;
            continue;
        }
        if (token.kind == TokenKind::Whitespace && token.code) {
            ++index;
            continue;
        }
        if (token.kind == TokenKind::Op && token.text == "--") {
            ++index;
            const bool block = index < tokens.size() && tokens[index].code
                               && tokens[index].kind == TokenKind::Op
                               && tokens[index].text == "[";
            index += block ? 1 : 0;
            while (index < tokens.size() && !tokens[index].code) {
                line += tokens[index].kind == TokenKind::Newline ? 1 : 0;
                ++index;
            }
            if (block && index < tokens.size() && tokens[index].text == "]") {
                ++index;
            }
            continue;
        }
        if (!token.code) {
            const std::size_t first = index;
            std::string text;
            while (index < tokens.size() && !tokens[index].code) {
                line += tokens[index].kind == TokenKind::Newline ? 1 : 0;
                text += tokens[index].text;
                ++index;
            }
            items.push_back({ItemKind::String, std::move(text), line, first});
            continue;
        }
        if (token.kind == TokenKind::Op
            && (token.text == "\"" || token.text == "'" || token.text == "`")) {
            if (index + 1 < tokens.size() && tokens[index + 1].code && tokens[index + 1].text == token.text) {
                items.push_back({ItemKind::String, std::string(), line, index});
                index += 2;
                continue;
            }
            ++index;
            continue;
        }
        ItemKind kind = ItemKind::Op;
        switch (token.kind) {
        case TokenKind::Name: kind = ItemKind::Name; break;
        case TokenKind::Keyword: kind = ItemKind::Keyword; break;
        case TokenKind::Number: kind = ItemKind::Number; break;
        default: break;
        }
        items.push_back({kind, token.text, line, index});
        ++index;
    }
    return items;
}

bool OpensBlock(const Item& item) {
    return IsOp(item, "(") || IsOp(item, "{") || IsOp(item, "[");
}

bool ClosesBlock(const Item& item) {
    return IsOp(item, ")") || IsOp(item, "}") || IsOp(item, "]");
}

bool StartsStatement(const Item& item) {
    static const std::set<std::string> words = {"local", "const", "return", "if",    "for",
                                                "while", "end",    "else",  "elseif",
                                                "until", "do",     "then",  "repeat",
                                                "break", "continue"};
    return item.kind == ItemKind::Keyword && words.contains(item.text);
}

// End (exclusive) of the expression starting at `begin`: the first depth-0
// statement keyword, `,`/`=` at depth 0 when `stop_at_comma`, or a depth-0
// line change.
std::size_t ExpressionEnd(const std::vector<Item>& items, std::size_t begin,
                          bool stop_at_comma) {
    std::int64_t depth = 0;
    const std::int64_t line = begin < items.size() ? items[begin].line : 0;
    for (std::size_t at = begin; at < items.size(); ++at) {
        const Item& item = items[at];
        if (depth == 0 && at > begin) {
            if (StartsStatement(item) || (stop_at_comma && IsOp(item, ","))
                || IsOp(item, "=")) {
                return at;
            }
            if (item.line != line && at > 0 && !IsOp(items[at - 1], ",")
                && items[at - 1].kind != ItemKind::Op) {
                return at;
            }
        }
        if (OpensBlock(item)) {
            ++depth;
        } else if (ClosesBlock(item)) {
            if (depth == 0) {
                return at;
            }
            --depth;
        } else if (IsKeyword(item, "function") && depth == 0 && at == begin) {
            return at + 1;
        }
    }
    return items.size();
}

// The `local`/`const` of `if local x = e`, `elseif local x = e` or `while local x = e`.
bool ConditionBinding(const std::vector<Item>& items, std::size_t at) {
    return at > 0 && (IsKeyword(items[at], "local") || IsKeyword(items[at], "const"))
        && (IsKeyword(items[at - 1], "if") || IsKeyword(items[at - 1], "elseif") || IsKeyword(items[at - 1], "while"));
}

// Whether the operand ending before `at` cannot be called, so a `(` there starts the next statement.
bool Uncallable(const std::vector<Item>& items, std::size_t at) {
    std::size_t last = at - 1;
    const Item& item = items[last];
    if (item.kind == ItemKind::Number || IsKeyword(item, "nil") || IsKeyword(item, "true") || IsKeyword(item, "false")
        || IsKeyword(item, "end") || IsOp(item, "...")) {
        return true;
    }
    // A string or table is a value, unless it was a call's argument: `f "x" (y)`, `f {} (y)`.
    if (IsOp(item, "}")) {
        for (std::int64_t depth = 0; last > 0; --last) {
            depth += IsOp(items[last], "}") ? 1 : IsOp(items[last], "{") ? -1 : 0;
            if (depth == 0) {
                break;
            }
        }
    } else if (item.kind != ItemKind::String) {
        return false;
    }
    return last == 0 || (items[last - 1].kind != ItemKind::Name && !ClosesBlock(items[last - 1])
        && items[last - 1].kind != ItemKind::String);
}

// `if` after an operator or `return` is an if-expression: `then`/`else` without `end`.
bool IfExpression(const std::vector<Item>& items, std::size_t at) {
    if (at == 0) {
        return false;
    }
    const Item& previous = items[at - 1];
    // `;` and `T?` end what came before; `>` and `...` do when the `if` starts a line.
    if (IsOp(previous, ";") || IsOp(previous, "?")
        || ((IsOp(previous, ">") || IsOp(previous, "...")) && items[at].line != previous.line)) {
        return false;
    }
    // A `>` with a `<` shortly before it closed a generic type (`Spring<T>if`), not a comparison.
    if (IsOp(previous, ">")) {
        std::int64_t depth = 0;
        for (std::size_t open = at; open-- > 0 && at - open < 64;) {
            depth += IsOp(items[open], ">") ? 1 : IsOp(items[open], "<") ? -1 : 0;
            if (depth == 0) {
                return false;
            }
        }
    }
    return (previous.kind == ItemKind::Op && !ClosesBlock(previous)) || IsKeyword(previous, "return")
        || IsKeyword(previous, "and") || IsKeyword(previous, "or") || IsKeyword(previous, "not")
        || IsKeyword(previous, "in");
}

// Keywords only in some positions: `type`, `typeof` and `export` may name a variable.
bool Contextual(const Item& item) {
    return IsKeyword(item, "type") || IsKeyword(item, "typeof") || IsKeyword(item, "export");
}

// End (exclusive) of the bracket group opening at `at`; `<>` count, as inside types.
std::size_t GroupEnd(const std::vector<Item>& items, std::size_t at) {
    std::int64_t depth = 0;
    for (; at < items.size(); ++at) {
        const Item& item = items[at];
        depth += OpensBlock(item) || IsOp(item, "<") ? 1 : ClosesBlock(item) || IsOp(item, ">") ? -1 : 0;
        if (depth <= 0) {
            return at + 1;
        }
    }
    return at;
}

// End (exclusive) of the type expression starting at `at`.
std::size_t TypeEnd(const std::vector<Item>& items, std::size_t at) {
    while (at < items.size()) {
        if (IsOp(items[at], "|") || IsOp(items[at], "&") || IsOp(items[at], "...")) {
            ++at;
            continue;
        }
        if (IsOp(items[at], "<")) {  // generic function type
            at = GroupEnd(items, at);
            continue;
        }
        if (IsKeyword(items[at], "typeof")) {
            at = GroupEnd(items, at + 1);
        } else if (IsOp(items[at], "(") || IsOp(items[at], "{")) {
            at = GroupEnd(items, at);
        } else {
            ++at;
            if (at + 1 < items.size() && IsOp(items[at], ".")) {
                at += 2;
            }
            if (at < items.size() && IsOp(items[at], "<")) {
                at = GroupEnd(items, at);
            }
        }
        while (at < items.size() && (IsOp(items[at], "?") || IsOp(items[at], "..."))) {
            ++at;
        }
        if (at >= items.size() || !(IsOp(items[at], "->") || IsOp(items[at], "|") || IsOp(items[at], "&"))) {
            return at;
        }
        ++at;
    }
    return items.size();
}

// Past the `: Type` annotation at `at`, if there is one.
std::size_t SkipType(const std::vector<Item>& items, std::size_t at) {
    return at < items.size() && IsOp(items[at], ":") ? TypeEnd(items, at + 1) : at;
}

// Items that name a type, a namespace apart from locals. `Module.Type` prefixes and `typeof(...)`
// arguments are values and stay unmarked.
std::vector<bool> TypeNames(const std::vector<Item>& items) {
    std::vector<bool> typed(items.size());
    const auto mark = [&](std::size_t at, std::size_t end) {
        for (; at < std::min(end, items.size()); ++at) {
            if (IsKeyword(items[at], "typeof")) {
                at = GroupEnd(items, at + 1) - 1;
            } else if (items[at].kind == ItemKind::Name && !(at + 1 < items.size() && IsOp(items[at + 1], "."))) {
                typed[at] = true;
            }
        }
    };
    for (std::size_t at = 0; at + 1 < items.size(); ++at) {
        const Item& next = items[at + 1];
        if (IsKeyword(items[at], "type") && next.kind == ItemKind::Name && !(at > 0 && IsOp(items[at - 1], "."))) {
            std::size_t equals = at + 2;
            if (equals < items.size() && IsOp(items[equals], "<")) {
                equals = GroupEnd(items, equals);
            }
            if (equals < items.size() && IsOp(items[equals], "=")) {
                mark(at + 1, TypeEnd(items, equals + 1));
            }
        } else if (IsKeyword(items[at], "type") && IsKeyword(next, "function") && at + 2 < items.size()) {
            typed[at + 2] = true;
        } else if (IsOp(items[at], "::")) {
            mark(at + 1, TypeEnd(items, at + 1));
        } else if (IsOp(items[at], ":")) {
            const bool method = next.kind == ItemKind::Name && at + 2 < items.size()
                && (IsOp(items[at + 2], "(") || IsOp(items[at + 2], "{") || items[at + 2].kind == ItemKind::String);
            if (!method) {
                mark(at + 1, TypeEnd(items, at + 1));
            }
        } else if (IsKeyword(items[at], "function")) {
            std::size_t open = at + 1;
            while (open < items.size() && (items[open].kind == ItemKind::Name || IsOp(items[open], ".") || IsOp(items[open], ":"))) {
                ++open;
            }
            if (open < items.size() && IsOp(items[open], "<")) {
                mark(open, GroupEnd(items, open));
            }
        }
    }
    return typed;
}

// End (exclusive) of the statement whose expression starts at `begin`: a statement keyword, `;`,
// a name juxtaposed to a finished operand, or a line break that no operator carries over.
std::size_t StatementEnd(const std::vector<Item>& items, std::size_t begin) {
    std::int64_t depth = 0, choices = 0;  // `choices`: if-expressions awaiting their `else`
    std::size_t branch = items.size();  // the last `then`/`else` of an if-expression; an `if` right after it nests
    for (std::size_t at = begin; at < items.size(); ++at) {
        const Item& item = items[at];
        const bool starts = IsKeyword(item, "if") && (IfExpression(items, at) || (at > 0 && branch == at - 1));
        const bool choice = starts
            || (choices > 0 && (IsKeyword(item, "then") || IsKeyword(item, "elseif") || IsKeyword(item, "else")));
        choices += starts ? 1 : choice && IsKeyword(item, "else") ? -1 : 0;
        branch = choice && !starts && !IsKeyword(item, "elseif") ? at : branch;
        if (depth == 0 && at > begin && !choice && !ConditionBinding(items, at)) {
            const Item& previous = items[at - 1];
            const bool operand = previous.kind == ItemKind::Name || previous.kind == ItemKind::Number
                || previous.kind == ItemKind::String || ClosesBlock(previous) || IsKeyword(previous, "end")
                || IsKeyword(previous, "nil") || IsKeyword(previous, "true") || IsKeyword(previous, "false")
                || IsOp(previous, "...") || IsOp(previous, "?") || (IsOp(previous, ">") && item.line != previous.line)
                || Contextual(previous);
            const bool carried = (item.kind == ItemKind::Op && !IsOp(item, "("))
                || IsKeyword(item, "and") || IsKeyword(item, "or");
            if (StartsStatement(item) || IsOp(item, ";") || (operand && (item.kind == ItemKind::Name || IsKeyword(item, "function")))
                || (IsOp(item, "(") && Uncallable(items, at))
                || (item.line != previous.line && operand && !carried)) {
                return at;
            }
        }
        if (OpensBlock(item) || IsKeyword(item, "function") || IsKeyword(item, "do")
            || (IsKeyword(item, "if") && !starts) || IsKeyword(item, "repeat")) {
            ++depth;
        } else if (ClosesBlock(item) || IsKeyword(item, "end") || IsKeyword(item, "until")) {
            if (depth == 0) {
                return at;
            }
            --depth;
        }
    }
    return items.size();
}

// Per item, the declaration a local name resolves to under Luau block scoping ("name#n"); any
// other item keeps its text. `local` names become visible after their initialisers.
std::vector<std::string> ScopeKeys(const std::vector<Item>& items) {
    std::vector<std::string> keys(items.size());
    const std::vector<bool> typed = TypeNames(items);
    std::vector<std::unordered_map<std::string, std::string>> scopes(1);
    struct Pending {
        std::string name, key;
        std::size_t scope = 0, activate = 0;
    };
    // Initialisers may declare their own locals (function literals), so each waiting name keeps its own scope.
    std::vector<Pending> pending;
    std::size_t params_at = items.size();
    std::vector<std::size_t> closes;  // `repeat` scopes end after their `until` condition
    // `bound`: a condition binding awaits its `then`; `scoped`: an if-expression opened a scope for it.
    struct Choice {
        bool expression = false, bound = false, scoped = false;
    };
    std::vector<Choice> ifs;  // open `if`s, innermost last
    std::size_t branch = items.size();  // last `then`/`else` of an if-expression; an `if` right after it is one too
    std::vector<bool> if_scopes(1, false);  // per scope, whether an `if` statement's `end` closes it
    std::int64_t declared = 0, loop_do = 0;
    // Open brackets and scopes, innermost last ('B' = scope): a name directly inside `{}` before `=` is a field key.
    std::vector<char> nesting;
    const auto push = [&](bool if_scope = false) {
        scopes.emplace_back();
        if_scopes.push_back(if_scope);
        nesting.push_back('B');
    };
    const auto pop = [&]() {
        if (scopes.size() > 1) {
            scopes.pop_back();
            if_scopes.pop_back();
        }
        if (!nesting.empty() && nesting.back() == 'B') {
            nesting.pop_back();
        }
    };
    const auto declare = [&](std::size_t at, bool now) {
        keys[at] = items[at].text + "#" + std::to_string(declared++);
        if (now) {
            scopes.back()[items[at].text] = keys[at];
        } else {
            pending.push_back({items[at].text, keys[at]});
        }
    };
    const auto declare_list = [&](std::size_t at, bool now) {
        while (at < items.size() && (items[at].kind == ItemKind::Name || Contextual(items[at]))) {
            if (items[at].kind == ItemKind::Name) {
                declare(at, now);
            }
            ++at;
            if (at < items.size() && IsOp(items[at], ":")) {
                at = SkipType(items, at);
            }
            if (at >= items.size() || !IsOp(items[at], ",")) {
                break;
            }
            ++at;
        }
        return at;
    };
    for (std::size_t at = 0; at < items.size(); ++at) {
        std::erase_if(pending, [&](const Pending& waiting) {
            if (at < waiting.activate) {
                return false;
            }
            scopes[std::min(waiting.scope, scopes.size() - 1)][waiting.name] = waiting.key;
            return true;
        });
        while (!closes.empty() && closes.back() == at) {
            pop();
            closes.pop_back();
        }
        const Item& item = items[at];
        if (at == params_at) {
            push();
            for (std::size_t cursor = at + 1; cursor < items.size() && !IsOp(items[cursor], ")");) {
                if (items[cursor].kind == ItemKind::Name) {
                    declare(cursor, true);
                    ++cursor;
                } else if (IsOp(items[cursor], ":")) {
                    cursor = SkipType(items, cursor);
                } else {
                    ++cursor;
                }
            }
        }
        if (OpensBlock(item)) {
            nesting.push_back(item.text[0]);
        } else if (ClosesBlock(item)) {
            const char open = IsOp(item, ")") ? '(' : IsOp(item, "]") ? '[' : '{';
            while (!nesting.empty()) {
                const char top = nesting.back();
                nesting.pop_back();
                if (top == open) {
                    break;
                }
            }
        }
        if (!keys[at].empty()) {
            continue;
        }
        keys[at] = item.text;
        if (item.kind == ItemKind::Name) {
            if (typed[at] || (at > 0 && (IsOp(items[at - 1], ".") || IsOp(items[at - 1], ":")))) {
                continue;
            }
            const bool field_key = !nesting.empty() && nesting.back() == '{' && at > 0
                && (IsOp(items[at - 1], "{") || IsOp(items[at - 1], ",") || IsOp(items[at - 1], ";"))
                && at + 1 < items.size() && IsOp(items[at + 1], "=");
            if (field_key) {
                continue;
            }
            for (auto scope = scopes.rbegin(); scope != scopes.rend(); ++scope) {
                const auto found = scope->find(item.text);
                if (found != scope->end()) {
                    keys[at] = found->second;
                    break;
                }
            }
            continue;
        }
        if (item.kind != ItemKind::Keyword) {
            continue;
        }
        if (item.text == "local" || item.text == "const") {
            if (at + 2 < items.size() && IsKeyword(items[at + 1], "function")
                && items[at + 2].kind == ItemKind::Name) {
                declare(at + 2, true);
                continue;
            }
            const std::size_t first = pending.size(), cursor = declare_list(at + 1, false);
            std::size_t activate =
                cursor < items.size() && IsOp(items[cursor], "=") ? StatementEnd(items, cursor + 1) : cursor;
            std::size_t scope = scopes.size() - 1;
            // A condition binding lives in the block its `then` or `do` opens, not around the statement.
            if (ConditionBinding(items, at)) {
                ++activate;
                ++scope;
                if (!IsKeyword(items[at - 1], "while") && !ifs.empty()) {
                    ifs.back().bound = true;
                }
            }
            for (std::size_t waiting = first; waiting < pending.size(); ++waiting) {
                pending[waiting].scope = scope;
                pending[waiting].activate = activate;
            }
        } else if (item.text == "function") {
            params_at = HeaderOpen(items, at);
            if (params_at == items.size()) {
                push();
            }
        } else if (item.text == "for") {
            push();
            // Loop variables are not visible to the bounds or the iterator.
            const std::size_t first = pending.size(), cursor = declare_list(at + 1, false);
            const std::size_t activate = cursor < items.size() && (IsOp(items[cursor], "=") || IsKeyword(items[cursor], "in"))
                ? StatementEnd(items, cursor + 1) : cursor;
            for (std::size_t waiting = first; waiting < pending.size(); ++waiting) {
                pending[waiting].scope = scopes.size() - 1;
                pending[waiting].activate = activate;
            }
            ++loop_do;
        } else if (item.text == "do") {
            if (loop_do > 0) {
                --loop_do;
            } else {
                push();
            }
        } else if (item.text == "repeat") {
            push();
        } else if (item.text == "until") {
            closes.push_back(StatementEnd(items, at + 1));
        } else if (item.text == "if") {
            ifs.push_back({IfExpression(items, at) || (at > 0 && branch == at - 1)});
        } else if (item.text == "end") {
            if (if_scopes.back() && !ifs.empty()) {
                ifs.pop_back();
            }
            pop();
        } else if (!ifs.empty() && ifs.back().expression) {
            Choice& choice = ifs.back();
            branch = item.text == "then" || item.text == "else" ? at : branch;
            if (item.text == "then" && choice.bound) {
                push();
                choice.bound = false;
                choice.scoped = true;
            } else if (choice.scoped && (item.text == "elseif" || item.text == "else")) {
                pop();
                choice.scoped = false;
            }
            if (item.text == "else") {
                ifs.pop_back();
            }
        } else if (item.text == "then") {
            push(true);
        } else if (item.text == "elseif") {
            pop();
        } else if (item.text == "else") {
            pop();
            push(true);
        }
    }
    return keys;
}

std::string NumberBucket(std::string_view text) {
    std::string digits(text);
    std::erase(digits, '_');
    const double value = digits.starts_with("0b") || digits.starts_with("0B")
                             ? static_cast<double>(std::strtoull(digits.c_str() + 2, nullptr, 2))
                             : std::strtod(digits.c_str(), nullptr);
    return value == 0 ? "#zero" : value == 1 ? "#one" : value == 2 ? "#two" : value != std::floor(value) ? "#fraction"
         : value <= 10 ? "#small" : value <= 100 ? "#hundred" : "#big";
}

struct Builder {
    const std::vector<Item>& items;
    std::vector<std::string> keys;
    std::unordered_map<std::string, std::int64_t> ids;
    DocumentGraph graph;
    // Same-document functions: name -> parameter variable ids, returned ids.
    std::map<std::string, std::vector<std::int64_t>> parameters;
    std::map<std::string, std::vector<std::int64_t>> returns;
    std::set<std::size_t> declaration_sites;
    std::set<std::int64_t> hidden_functions;
    struct UseShape {
        std::int64_t reads = 0, writes = 0, arith = 0;
        bool append = false, length = false, iterated = false, loop_index = false, nil_compare = false;
        std::map<std::string, std::int64_t> methods;
    };
    std::vector<UseShape> shapes;
    std::set<std::int64_t> numeric_loops;
    std::map<std::int64_t, std::string> decl_kinds;
    // First pass only registers variables and functions so later references resolve.
    std::vector<std::pair<std::int64_t, std::int64_t>> callees;  // (argument local, local function)
    bool collecting = true;
    std::map<std::int64_t, std::vector<std::string>> steps;  // per local, its uses in order
    /// Also record what linked locals and local callees do; evidence cards are read from it.
    bool relations = false;

    explicit Builder(const std::vector<Item>& source) : items(source), keys(ScopeKeys(source)) {}

    std::int64_t Variable(std::size_t at) {
        const auto found = ids.find(keys[at]);
        if (found != ids.end()) {
            return found->second;
        }
        const std::int64_t id = static_cast<std::int64_t>(graph.variables.size());
        ids.emplace(keys[at], id);
        const std::string& name = items[at].text;
        GraphVariable variable;
        variable.name = name;
        variable.target = NormalizeName(name);
        graph.variables.push_back(std::move(variable));
        return id;
    }

    std::int64_t Lookup(const Item& item) const {
        if (item.kind != ItemKind::Name) {
            return -1;
        }
        const std::size_t at = static_cast<std::size_t>(&item - items.data());
        const auto found = ids.find(at < items.size() ? keys[at] : item.text);
        return found == ids.end() ? -1 : found->second;
    }

    bool Named(std::int64_t id) const {
        return id >= 0 && graph.variables[static_cast<std::size_t>(id)].debug_named && !hidden_functions.contains(id);
    }

    /// Unknown globals and debug-named locals both read as names.
    bool Visible(const Item& item) const {
        const std::int64_t id = Lookup(item);
        return id < 0 || Named(id);
    }

    void Feature(std::int64_t id, std::string feature) {
        if (collecting) {
            return;
        }
        graph.variables[static_cast<std::size_t>(id)].features.push_back(std::move(feature));
    }

    void Evidence(std::int64_t id, const std::string& relation, const NameParts& parts) {
        if (parts.empty() || collecting) {
            return;
        }
        GraphVariable& variable = graph.variables[static_cast<std::size_t>(id)];
        variable.features.push_back(relation + "=" + JoinParts(parts));
        for (const std::string& part : parts) {
            variable.features.push_back(relation + ":" + part);
        }
        variable.evidence.push_back({relation, parts});
    }

    void Link(std::int64_t left, std::int64_t right, const std::string& relation) {
        if (left < 0 || right < 0 || left == right || collecting) {
            return;
        }
        graph.variables[static_cast<std::size_t>(left)].neighbours.push_back(right);
        graph.variables[static_cast<std::size_t>(right)].neighbours.push_back(left);
        Feature(left, "edge:" + relation);
        Feature(right, "edge:" + relation);
    }

    // The strings, shown names and number sizes written in [begin, end), at most 8, as `prefix` features.
    void Words(std::int64_t id, std::size_t begin, std::size_t end, const std::string& prefix, std::size_t skip) {
        std::int64_t found = 0;
        for (std::size_t at = begin; at < std::min({end, items.size(), begin + 64}) && found < 8; ++at) {
            const Item& item = items[at];
            if (IsKeyword(item, "function")) {
                break;
            }
            std::string word = at == skip                        ? std::string()
                               : item.kind == ItemKind::String   ? JoinParts(StringParts(item.text))
                               : item.kind == ItemKind::Number   ? NumberBucket(item.text)
                               : item.kind == ItemKind::Name && Shown(at) ? JoinParts(NormalizeName(item.text))
                                                                          : std::string();
            if (!word.empty()) {
                Feature(id, prefix + word);
                ++found;
            }
        }
    }

    // `open` is a call's "(" or its lone string argument.
    void ArgumentWords(std::int64_t id, std::size_t open, const std::string& prefix, std::size_t skip) {
        if (items[open].kind == ItemKind::String) {
            Words(id, open, open + 1, prefix, skip);
            return;
        }
        if (!IsOp(items[open], "(")) {
            return;
        }
        std::size_t close = open + 1;
        for (std::int64_t depth = 0; close < items.size() && close < open + 64; ++close) {
            if (IsOp(items[close], "(")) {
                ++depth;
            } else if (IsOp(items[close], ")") && depth-- == 0) {
                break;
            }
        }
        Words(id, open + 1, close, prefix, skip);
    }

    void Step(std::int64_t id, std::string kind) {
        if (relations && !collecting && steps[id].size() < 16) {
            steps[id].push_back(std::move(kind));
        }
    }

    // One hop, from each local's own features: what linked locals and the local functions it is passed to do,
    // and which use follows which.
    void Propagate() {
        std::vector<std::vector<std::string>> own;
        for (const GraphVariable& variable : graph.variables) {
            own.push_back(variable.features);
        }
        const auto take = [&](std::int64_t id, std::int64_t from, const std::string& prefix,
                              std::initializer_list<std::string_view> kinds) {
            std::int64_t taken = 0;
            for (const std::string& feature : own[static_cast<std::size_t>(from)]) {
                if (taken < 12 && std::ranges::any_of(kinds, [&](std::string_view kind) { return feature.starts_with(kind); })) {
                    graph.variables[static_cast<std::size_t>(id)].features.push_back(prefix + feature);
                    ++taken;
                }
            }
        };
        for (std::size_t id = 0; id < graph.variables.size(); ++id) {
            const std::vector<std::int64_t>& linked = graph.variables[id].neighbours;
            for (std::size_t at = 0; at < std::min<std::size_t>(linked.size(), 4); ++at) {
                take(static_cast<std::int64_t>(id), linked[at], "link_",
                     {"use_field:", "use_method:", "init_str:", "init_field:", "write:", "marg:", "fn="});
            }
        }
        std::ranges::sort(callees);
        callees.erase(std::unique(callees.begin(), callees.end()), callees.end());
        for (const auto& [id, function] : callees) {
            take(id, function, "callee_", {"fn_", "fn="});
        }
        for (const auto& [id, kinds] : steps) {
            std::set<std::string> seen;
            for (std::size_t at = 1; at < kinds.size() && seen.size() < 8; ++at) {
                if (const std::string pair = "then:" + kinds[at - 1] + "|" + kinds[at]; seen.insert(pair).second) {
                    graph.variables[static_cast<std::size_t>(id)].features.push_back(pair);
                }
            }
        }
    }

    // Member names and globals; hidden locals never spell a feature or anchor.
    bool Shown(std::size_t at) const {
        return items[at].kind == ItemKind::Name
            && ((at > 0 && (IsOp(items[at - 1], ".") || IsOp(items[at - 1], ":"))) || Visible(items[at]));
    }

    bool Called(std::size_t at, std::size_t end) const {
        return at + 1 < end && (IsOp(items[at + 1], "(") || items[at + 1].kind == ItemKind::String);
    }

    // String literal right after a call name (`f"x"` or `f("x"`), else items.size().
    std::size_t CallString(std::size_t at, std::size_t end) const {
        if (at + 1 < end && items[at + 1].kind == ItemKind::String) {
            return at + 1;
        }
        return at + 2 < end && IsOp(items[at + 1], "(") && items[at + 2].kind == ItemKind::String ? at + 2 : items.size();
    }

    static NameParts Singular(NameParts parts) {
        if (parts.empty()) {
            return {};
        }
        std::string& last = parts.back();
        if (last.size() > 4 && last.ends_with("ies")) {
            last.resize(last.size() - 3);
            last.push_back('y');
        } else if (last.size() > 3 && last.back() == 's' && last[last.size() - 2] != 's') {
            last.pop_back();
        } else if (last == "children") {
            last = "child";
        } else {
            return {};
        }
        return parts;
    }

    static NameParts StripVerb(NameParts parts) {
        static const std::set<std::string> verbs{"get", "create", "make", "new", "build", "find", "fetch", "load"};
        if (parts.size() < 2 || !verbs.contains(parts.front())) {
            return {};
        }
        parts.erase(parts.begin());
        return parts;
    }

    // The span of `source` the normalized parts were read from, as written; the parts joined when they are not found in order.
    static std::string RawSpan(const NameParts& parts, std::string_view source) {
        const auto lowered = [](std::string_view text) {
            std::string out(text);
            std::transform(out.begin(), out.end(), out.begin(), [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
            return out;
        };
        const std::string haystack = lowered(source);
        std::size_t first = std::string::npos, end = 0;
        for (const std::string& part : parts) {
            const std::size_t found = haystack.find(part, end);
            if (found == std::string::npos) {
                return JoinParts(parts);
            }
            first = first == std::string::npos ? found : first;
            end = found + part.size();
        }
        return std::string(source.substr(first, end - first));
    }

    void Anchor(std::int64_t id, std::int32_t kind, NameParts parts, std::string_view source) {
        if (collecting || parts.empty()) {
            return;
        }
        GraphVariable& variable = graph.variables[static_cast<std::size_t>(id)];
        if (variable.anchors.size() == kMaxAnchors) {
            return;
        }
        for (const auto& anchor : variable.anchors) {
            if (anchor.second == parts) {
                return;
            }
        }
        Feature(id, "anchor:" + std::to_string(kind));
        variable.raw_anchors.push_back(RawSpan(parts, source));
        variable.anchors.emplace_back(kind, std::move(parts));
    }

    // Anchors of a local's initialiser [begin, end): depth-0 tail name, call strings, require
    // target, stripped callee, indexed collection.
    void InitAnchors(std::int64_t id, std::size_t begin, std::size_t end) {
        std::int64_t depth = 0;
        std::size_t tail = end;
        for (std::size_t at = begin; at < end; ++at) {
            const Item& item = items[at];
            if (IsOp(item, "(") || IsOp(item, "[") || IsOp(item, "{")) {
                if (IsOp(item, "[") && depth == 0 && at > begin && Shown(at - 1)) {
                    Anchor(id, 5, Singular(NormalizeName(items[at - 1].text)), items[at - 1].text);
                }
                ++depth;
            } else if (IsOp(item, ")") || IsOp(item, "]") || IsOp(item, "}")) {
                --depth;
            }
            if (depth != 0 || item.kind != ItemKind::Name || !Shown(at)) {
                continue;
            }
            tail = at;
            const std::size_t literal = CallString(at, end);
            if (literal < items.size()) {
                const std::string& text = items[literal].text;
                if (item.text == "GetService") {
                    Anchor(id, 1, StringParts(text), text);
                } else if (item.text.starts_with("FindFirst") || item.text == "WaitForChild") {
                    Anchor(id, 2, StringParts(text), text);
                } else if (item.text == "require") {
                    const std::size_t slash = text.find_last_of("/.");
                    Anchor(id, 3, StringParts(slash == std::string::npos ? text : text.substr(slash + 1)), text);
                } else if (item.text == "new" && at >= begin + 2 && items[at - 2].text == "Instance") {
                    Anchor(id, 8, StringParts(text), text);
                }
            } else if (item.text == "require" && Called(at, end)) {
                for (std::size_t inner = end; inner > at + 1; --inner) {
                    if (Shown(inner - 1)) {
                        Anchor(id, 3, NormalizeName(items[inner - 1].text), items[inner - 1].text);
                        break;
                    }
                }
            }
        }
        if (tail < end && items[tail].text != "require") {
            Anchor(id, 0, NormalizeName(items[tail].text), items[tail].text);
            if (Called(tail, end)) {
                Anchor(id, 7, StripVerb(NormalizeName(items[tail].text)), items[tail].text);
            }
        }
    }

    // Callee name of the first call in [begin, end), "-" when none shows.
    std::string FirstCall(std::size_t begin, std::size_t end) const {
        for (std::size_t at = begin; at < end; ++at) {
            if (Called(at, end) && Shown(at)) {
                return JoinParts(NormalizeName(items[at].text));
            }
        }
        return "-";
    }

    // Declares the names of the comma list at `at` (stopping at `=`/`in`).
    std::vector<std::int64_t> DeclareList(std::size_t& at, const std::string& kind) {
        std::vector<std::int64_t> declared;
        for (; at + 1 < items.size() && Contextual(items[at]) && IsOp(items[at + 1], ","); at += 2) {
        }
        while (at < items.size() && items[at].kind == ItemKind::Name) {
            const std::int64_t id = Variable(at);
            declaration_sites.insert(at);
            Feature(id, "decl:" + kind);
            decl_kinds.emplace(id, kind);
            graph.variables[static_cast<std::size_t>(id)].declaration_position = static_cast<std::int32_t>(declared.size());
            if (!declared.empty()) {
                Feature(id, "decl_pos:" + std::to_string(declared.size()));
            }
            declared.push_back(id);
            ++at;
            if (at < items.size() && IsOp(items[at], ":")) {
                at = SkipType(items, at);
            }
            if (at < items.size() && IsOp(items[at], ",")) {
                for (++at; at + 1 < items.size() && Contextual(items[at]) && IsOp(items[at + 1], ","); at += 2) {
                }
                continue;
            }
            break;
        }
        return declared;
    }

    std::vector<std::int64_t> DeclareParameters(std::size_t open, const std::string& kind) {
        std::vector<std::int64_t> declared;
        std::size_t at = open + 1;
        std::int64_t position = 0;
        while (at < items.size() && !IsOp(items[at], ")")) {
            if (items[at].kind == ItemKind::Name) {
                const std::int64_t id = Variable(at);
                declaration_sites.insert(at);
                Feature(id, "decl:" + kind);
                Feature(id, "param_pos:" + std::to_string(position));
                graph.variables[static_cast<std::size_t>(id)].declaration_position = static_cast<std::int32_t>(position);
                decl_kinds.emplace(id, kind);
                declared.push_back(id);
                ++position;
                ++at;
                continue;
            }
            at = IsOp(items[at], ":") ? SkipType(items, at) : at + 1;
        }
        return declared;
    }

    // Context words of a parameter list's function: the declared name path or,
    // for an anonymous callback, the call and event it is passed to.
    void FunctionContext(std::size_t function_at, std::size_t open,
                         const std::vector<std::int64_t>& params) {
        std::vector<NameParts> named;
        for (std::size_t at = function_at + 1; at < open; ++at) {
            if (items[at].kind == ItemKind::Name && Visible(items[at])) {
                named.push_back(NormalizeName(items[at].text));
            }
        }
        for (std::size_t position = 0; position < params.size(); ++position) {
            const std::int64_t id = params[position];
            if (!named.empty()) {
                Evidence(id, "fn", named.back());
                if (named.size() > 1) {
                    Evidence(id, "fn_owner", named[named.size() - 2]);
                }
                continue;
            }
            if (function_at == 0) {
                continue;
            }
            std::size_t at = function_at - 1;
            if (IsOp(items[at], "=") && at > 0 && items[at - 1].kind == ItemKind::Name
                && Visible(items[at - 1])) {
                Evidence(id, "fn", NormalizeName(items[at - 1].text));
                continue;
            }
            if (!IsOp(items[at], "(") && !IsOp(items[at], ",")) {
                continue;
            }
            std::int64_t depth = 0;
            while (at > 0) {
                if (ClosesBlock(items[at])) {
                    ++depth;
                } else if (OpensBlock(items[at])) {
                    if (depth == 0) {
                        break;
                    }
                    --depth;
                }
                --at;
            }
            if (at == 0 || !IsOp(items[at], "(")) {
                continue;
            }
            const Item& callee = items[at - 1];
            if (callee.kind == ItemKind::Name && Visible(callee)) {
                Evidence(id, "cb_call", NormalizeName(callee.text));
                const std::string slot = "|" + std::to_string(position) + "|" + std::to_string(params.size());
                Feature(id, "cb:" + JoinParts(NormalizeName(callee.text)) + slot);
                if (at >= 3 && (IsOp(items[at - 2], ":") || IsOp(items[at - 2], "."))
                    && items[at - 3].kind == ItemKind::Name && Visible(items[at - 3])) {
                    Evidence(id, "cb_event", NormalizeName(items[at - 3].text));
                    Feature(id, "cbev:" + JoinParts(NormalizeName(items[at - 3].text)) + slot);
                }
            }
        }
    }

    // Evidence and neighbour links from the expression [begin, end).
    void Expression(std::int64_t id, std::size_t begin, std::size_t end,
                    const std::string& prefix) {
        if (begin + 1 == end && items[begin].kind == ItemKind::Name) {
            const std::int64_t other = Lookup(items[begin]);
            if (other >= 0) {
                Link(id, other, "copy");
                return;
            }
        }
        for (std::size_t at = begin; at < end; ++at) {
            const Item& item = items[at];
            const bool after_dot = at > begin && IsOp(items[at - 1], ".");
            const bool after_colon = at > begin && IsOp(items[at - 1], ":");
            switch (item.kind) {
            case ItemKind::Name: {
                const std::int64_t other = after_dot || after_colon ? -1 : Lookup(item);
                const bool called = at + 1 < end
                                    && (IsOp(items[at + 1], "(")
                                        || items[at + 1].kind == ItemKind::String);
                if (other >= 0) {
                    if (called) {
                        for (const std::int64_t returned : returns[item.text]) {
                            Link(id, returned, "return");
                        }
                    } else {
                        Link(id, other, prefix + "ref");
                    }
                    if (!Named(other)) {
                        break;
                    }
                }
                const std::string role = after_colon ? "method"
                                         : called    ? "call"
                                         : after_dot ? "field"
                                                     : "name";
                Evidence(id, prefix + role, NormalizeName(item.text));
                if (const std::size_t literal = CallString(at, end); literal < items.size()) {
                    Feature(id, prefix + "callstr:" + JoinParts(NormalizeName(item.text)) + "|"
                                    + JoinParts(StringParts(items[literal].text)));
                }
                break;
            }
            case ItemKind::String:
                Evidence(id, prefix + "str", StringParts(item.text));
                break;
            case ItemKind::Keyword:
                Feature(id, prefix + "kw:" + item.text);
                break;
            case ItemKind::Number:
                Feature(id, prefix + "num");
                if (relations) {
                    Feature(id, prefix + "num:" + NumberBucket(item.text));
                }
                break;
            case ItemKind::Op:
                if (item.text == "{" || item.text == "#" || item.text == ".."
                    || item.text == "+" || item.text == "-" || item.text == "*"
                    || item.text == "/" || item.text == "==" || item.text == "~="
                    || item.text == "<" || item.text == ">" || item.text == "[") {
                    Feature(id, prefix + "op:" + item.text);
                }
                break;
            }
        }
    }

    void Declarations() {
        for (std::size_t at = 0; at < items.size(); ++at) {
            const Item& item = items[at];
            if (IsKeyword(item, "local") || IsKeyword(item, "const")) {
                std::size_t cursor = at + 1;
                if (cursor < items.size() && IsKeyword(items[cursor], "function")) {
                    ++cursor;
                    if (cursor < items.size() && items[cursor].kind == ItemKind::Name) {
                        const std::int64_t id = Variable(cursor);
                        graph.variables[static_cast<std::size_t>(id)].debug_named = !PlaceholderName(items[cursor].text);
                        declaration_sites.insert(cursor);
                        Feature(id, "decl:local_function");
                        decl_kinds.emplace(id, "local_function");
                    }
                    continue;
                }
                const std::vector<std::int64_t> declared = DeclareList(cursor, "local");
                if (declared.size() == 1 && cursor + 1 < items.size() && IsOp(items[cursor], "=")
                    && IsKeyword(items[cursor + 1], "function")) {
                    GraphVariable& variable = graph.variables[static_cast<std::size_t>(declared[0])];
                    variable.debug_named = !PlaceholderName(variable.name);
                }
                if (cursor < items.size() && IsOp(items[cursor], "=")) {
                    std::size_t begin = cursor + 1;
                    std::string callee;
                    bool multi = false;
                    bool listed = true;
                    for (std::size_t slot = 0; slot < declared.size(); ++slot) {
                        const bool last = slot + 1 == declared.size();
                        const std::size_t end = listed ? ExpressionEnd(items, begin, !last) : begin;
                        listed = end < items.size() && IsOp(items[end], ",");
                        if (begin < end) {
                            Expression(declared[slot], begin, end, "init_");
                            InitAnchors(declared[slot], begin, end);
                            callee = FirstCall(begin, end);
                        } else {
                            Feature(declared[slot], "init_multi");
                            multi = true;
                        }
                        begin = end < items.size() && IsOp(items[end], ",") ? end + 1 : end;
                    }
                    for (std::size_t slot = 0; multi && slot < declared.size(); ++slot) {
                        Feature(declared[slot], "multi:" + callee + "|" + std::to_string(slot) + "|"
                                                    + std::to_string(declared.size()));
                    }
                } else {
                    for (const std::int64_t id : declared) {
                        Feature(id, "init_none");
                    }
                }
            } else if (IsKeyword(item, "for")) {
                std::size_t cursor = at + 1;
                const std::vector<std::int64_t> declared = DeclareList(cursor, "for");
                if (cursor < items.size() && IsKeyword(items[cursor], "in")) {
                    std::size_t end = cursor + 1;
                    while (end < items.size() && !IsKeyword(items[end], "do")) {
                        ++end;
                    }
                    std::string head = "-", inner = "-";
                    std::size_t collection = end;
                    for (std::size_t at = cursor + 1; at < end; ++at) {
                        if (!Shown(at)) {
                            continue;
                        }
                        const bool walker = items[at].text == "pairs" || items[at].text == "ipairs" || items[at].text == "next";
                        if (Called(at, end)) {
                            (head == "-" ? head : inner) = JoinParts(NormalizeName(items[at].text));
                        }
                        if (!walker) {
                            collection = at;
                        }
                    }
                    for (std::size_t slot = 0; slot < declared.size(); ++slot) {
                        Feature(declared[slot], "for_in:" + std::to_string(slot));
                        Expression(declared[slot], cursor + 1, end, "iter_");
                        const std::string place = "|" + std::to_string(slot) + "|" + std::to_string(declared.size());
                        Feature(declared[slot], "iter:" + head + place);
                        Feature(declared[slot], "iter_inner:" + inner + place);
                        decl_kinds[declared[slot]] = "for_in" + std::to_string(slot);
                    }
                    if (collection < end) {
                        const NameParts parts = NormalizeName(items[collection].text);
                        const NameParts stripped = StripVerb(parts);
                        Anchor(declared.back(), 4, Singular(stripped.empty() ? parts : stripped), items[collection].text);
                    }
                } else {
                    for (const std::int64_t id : declared) {
                        Feature(id, "for_num");
                        decl_kinds[id] = "for_num";
                        numeric_loops.insert(id);
                    }
                }
            }
        }
        // Functions after locals so their names resolve as variables.
        for (std::size_t at = 0; at < items.size(); ++at) {
            if (!IsKeyword(items[at], "function")) {
                continue;
            }
            const std::size_t open = HeaderOpen(items, at);
            if (open >= items.size()) {
                continue;
            }
            const bool method = open >= 2 && IsOp(items[open - 2], ":");
            const std::vector<std::int64_t> params =
                DeclareParameters(open, method ? "method_param" : "param");
            FunctionContext(at, open, params);
            if (collecting && open > at + 1 && items[open - 1].kind == ItemKind::Name) {
                std::vector<std::int64_t>& list = parameters[items[open - 1].text];
                if (list.empty()) {
                    list = params;
                }
                CollectReturns(open, items[open - 1].text);
            }
        }
    }

    // `return a, b` inside the body opened at `open` (depth-tracked by
    // function/do/then ... end).
    void CollectReturns(std::size_t open, const std::string& function) {
        std::int64_t depth = 1;
        for (std::size_t at = open + 1; at < items.size(); ++at) {
            const Item& item = items[at];
            // while/for open their block with `do`, if with `if` (not `then`).
            if (IsKeyword(item, "function") || IsKeyword(item, "do")
                || (IsKeyword(item, "if") && !Fae::IfExpression(items, at)) || IsKeyword(item, "repeat")) {
                ++depth;
            } else if (IsKeyword(item, "end") || IsKeyword(item, "until")) {
                if (--depth == 0) {
                    return;
                }
            } else if (depth == 1 && IsKeyword(item, "return") && at + 1 < items.size()) {
                const std::int64_t id = Lookup(items[at + 1]);
                if (id >= 0) {
                    returns[function].push_back(id);
                }
            }
        }
    }

    // What a returned expression starting at `at` looks like.
    std::string ReturnKind(std::size_t at, std::int64_t line) const {
        if (at >= items.size() || items[at].line != line || IsKeyword(items[at], "end")) {
            return "void";
        }
        const Item& item = items[at];
        if (IsKeyword(item, "true") || IsKeyword(item, "false") || IsKeyword(item, "not")) {
            return "bool";
        }
        if (IsKeyword(item, "nil")) {
            return "nil";
        }
        if (item.kind == ItemKind::Number) {
            return "num";
        }
        if (item.kind == ItemKind::String) {
            return "str";
        }
        if (IsOp(item, "{")) {
            return "table";
        }
        if (item.kind == ItemKind::Name) {
            const bool called = at + 1 < items.size() && IsOp(items[at + 1], "(");
            return Lookup(item) >= 0 ? (called ? "local_call" : "local") : (called ? "call" : "global");
        }
        return "expr";
    }

    // A function-valued local is named for what its body does: the fields, methods,
    // globals and strings it touches, what it returns, its arity and control flow.
    void FunctionBodies() {
        for (std::size_t at = 0; at < items.size(); ++at) {
            if (!IsKeyword(items[at], "function")) {
                continue;
            }
            const std::size_t open = HeaderOpen(items, at);
            if (open >= items.size()) {
                continue;
            }
            std::int64_t id = -1;
            if (open == at + 2) {
                id = Lookup(items[at + 1]);
            } else if (open == at + 1 && at >= 2 && IsOp(items[at - 1], "=")
                       && (at < 3 || (!IsOp(items[at - 3], ".") && !IsOp(items[at - 3], ":")))) {
                id = Lookup(items[at - 2]);
            }
            std::size_t close = open + 1;
            std::int64_t arity = 0;
            for (; close < items.size() && !IsOp(items[close], ")"); ++close) {
                arity += items[close].kind == ItemKind::Name || IsOp(items[close], "...");
            }
            if (id < 0) {
                continue;
            }
            Feature(id, "fn_arity:" + std::to_string(arity));
            std::int64_t depth = 1;
            bool returned = false;
            for (std::size_t cursor = close + 1; cursor < items.size(); ++cursor) {
                const Item& item = items[cursor];
                if (IsKeyword(item, "function") || IsKeyword(item, "do") || (IsKeyword(item, "if") && !Fae::IfExpression(items, cursor))
                    || IsKeyword(item, "repeat")) {
                    ++depth;
                } else if (IsKeyword(item, "end") || IsKeyword(item, "until")) {
                    if (--depth == 0) {
                        break;
                    }
                }
                if (IsKeyword(item, "return")) {
                    returned = true;
                    Feature(id, "fn_ret:" + ReturnKind(cursor + 1, item.line));
                    continue;
                }
                if (item.kind == ItemKind::Keyword
                    && (item.text == "for" || item.text == "while" || item.text == "if")) {
                    Feature(id, "fn_kw:" + item.text);
                } else if (item.kind == ItemKind::Op
                           && (item.text == "+=" || item.text == "-=" || item.text == ".."
                               || item.text == "#" || item.text == "<" || item.text == ">"
                               || item.text == "==")) {
                    Feature(id, "fn_op:" + item.text);
                }
                const bool after_dot = IsOp(items[cursor - 1], ".");
                const bool after_colon = IsOp(items[cursor - 1], ":");
                if (item.kind == ItemKind::Name && (after_dot || after_colon || Visible(item))) {
                    const bool called = cursor + 1 < items.size()
                        && (IsOp(items[cursor + 1], "(") || items[cursor + 1].kind == ItemKind::String);
                    Evidence(id, after_colon ? "fn_method" : called ? "fn_call" : after_dot ? "fn_field"
                                                                                            : "fn_global",
                             NormalizeName(item.text));
                } else if (item.kind == ItemKind::String) {
                    Evidence(id, "fn_str", StringParts(item.text));
                }
            }
            if (!returned) {
                Feature(id, "fn_ret:none");
            }
        }
    }

    bool IsDeclarationSite(std::size_t at) const {
        return declaration_sites.contains(at);
    }

    void Occurrences() {
        for (std::size_t at = 0; at < items.size(); ++at) {
            const std::int64_t id = Lookup(items[at]);
            if (id < 0 || (at > 0 && (IsOp(items[at - 1], ".") || IsOp(items[at - 1], ":")))) {
                continue;
            }
            ++graph.variables[static_cast<std::size_t>(id)].occurrences;
            NGrams(id, at);
            if (IsDeclarationSite(at)) {
                continue;
            }
            Use(id, at);
        }
        ShapeFeatures();
    }

    UseShape& ShapeOf(std::int64_t id) {
        if (shapes.size() < graph.variables.size()) {
            shapes.resize(graph.variables.size());
        }
        return shapes[static_cast<std::size_t>(id)];
    }

    static bool Arithmetic(const Item& item) {
        static const std::set<std::string> ops{"+", "-", "*", "/", "%", "^", "//", "+=", "-=", "*=", "/=", "%=", "^=", "//="};
        return item.kind == ItemKind::Op && ops.contains(item.text);
    }

    static bool Compound(const Item& item) {
        return item.kind == ItemKind::Op && item.text.size() >= 2 && item.text.back() == '='
            && item.text != "==" && item.text != "~=" && item.text != "<=" && item.text != ">=";
    }

    // Counts the mean-pooled features cannot carry: use counts, read/write split and use shapes.
    void ShapeFeatures() {
        static constexpr std::array<std::int64_t, 5> kOccurrenceEdges{1, 2, 3, 6, 12};
        for (std::size_t index = 0; index < graph.variables.size(); ++index) {
            const std::int64_t id = static_cast<std::int64_t>(index);
            const UseShape& shape = ShapeOf(id);
            const std::int64_t occurrences = graph.variables[index].occurrences;
            std::size_t bucket = 0;
            while (bucket < kOccurrenceEdges.size() && occurrences > kOccurrenceEdges[bucket]) {
                ++bucket;
            }
            const auto few = [](std::int64_t count) { return std::to_string(std::min<std::int64_t>(count, 2)); };
            Feature(id, "occ:" + std::to_string(bucket));
            Feature(id, "reads:" + few(shape.reads));
            Feature(id, "writes:" + few(shape.writes));
            const std::string kind = decl_kinds.contains(id) ? decl_kinds[id] : "none";
            graph.variables[static_cast<std::size_t>(id)].declaration = kind;
            Feature(id, "shape:" + kind + "|r" + few(shape.reads) + "|w" + few(shape.writes));
            if (shape.reads == 0) {
                Feature(id, "unused");
            }
            if (shape.append) {
                Feature(id, "append");
            }
            if (shape.length) {
                Feature(id, "len");
            }
            if (shape.iterated) {
                Feature(id, "iterated");
            }
            if (shape.loop_index) {
                Feature(id, "index_by_loopvar");
            }
            if (shape.nil_compare) {
                Feature(id, "nil_cmp");
            }
            const std::int64_t uses = shape.reads + shape.writes;
            if (uses > 0) {
                Feature(id, std::string("arith:") + (shape.arith == 0 ? "0" : shape.arith * 2 < uses ? "lo" : "hi"));
            }
            if (!shape.methods.empty()) {
                std::vector<std::pair<std::int64_t, std::string>> ranked;
                for (const auto& [method, count] : shape.methods) {
                    ranked.emplace_back(-count, method);
                }
                std::sort(ranked.begin(), ranked.end());
                ranked.resize(std::min<std::size_t>(ranked.size(), 3));
                std::vector<std::string> top;
                for (const auto& entry : ranked) {
                    top.push_back(entry.second);
                }
                std::sort(top.begin(), top.end());
                std::string joined;
                for (const std::string& method : top) {
                    joined += (joined.empty() ? "" : "|") + method;
                }
                Feature(id, "methods:" + joined);
            }
        }
    }

    // Locals are blanked (`$`, self `@`) so n-grams never spell a hidden name.
    std::string Symbol(std::int64_t id, std::size_t at) const {
        const Item& item = items[at];
        const bool member = at > 0 && (IsOp(items[at - 1], ".") || IsOp(items[at - 1], ":"));
        if (item.kind == ItemKind::Name && !member) {
            const std::int64_t local = Lookup(item);
            if (local >= 0) {
                return local == id ? "@" : Named(local) ? item.text : "$";
            }
        }
        if (item.kind == ItemKind::String) {
            return "\"";
        }
        return item.text;
    }

    void Sequence() {
        graph.sequence.reserve(items.size());
        graph.sequence_variable.reserve(items.size());
        for (std::size_t at = 0; at < items.size(); ++at) {
            const bool member = at > 0 && (IsOp(items[at - 1], ".") || IsOp(items[at - 1], ":"));
            const std::int64_t local = items[at].kind == ItemKind::Name && !member ? Lookup(items[at]) : -1;
            graph.sequence.push_back(Symbol(-1, at));
            graph.sequence_variable.push_back(static_cast<std::int32_t>(local));
            graph.sequence_token.push_back(items[at].token);
            graph.sequence_literal.push_back(items[at].kind == ItemKind::String ? items[at].text : std::string());
            graph.sequence_line.push_back(static_cast<std::int32_t>(items[at].line));
        }
    }

    void Scopes() {
        struct Open {
            std::int32_t function;  // -1 for do / if / repeat blocks
            bool branches = false;  // an `if`: elseif / else start a sibling block
        };
        std::vector<Open> open;
        std::vector<std::int32_t> functions{0}, parents{0}, blocks{0}, block_parents{0};
        std::int32_t next = 1, next_block = 1;
        std::int64_t loop_headers = 0;  // `for` / `while` opened the block their `do` would
        const std::size_t count = items.size();
        graph.sequence_scope.assign(count, 0);
        graph.sequence_parent.assign(count, 0);
        graph.sequence_block.assign(count, 0);
        graph.sequence_block_parent.assign(count, 0);
        graph.sequence_open.assign(count, 0);
        graph.sequence_close.assign(count, 0);
        const auto open_block = [&] {
            block_parents.push_back(blocks.back());
            blocks.push_back(next_block++);
        };
        for (std::size_t at = 0; at < count; ++at) {
            const Item& item = items[at];
            if (IsKeyword(item, "function")) {
                open.push_back({next});
                parents.push_back(functions.back());
                functions.push_back(next++);
                graph.sequence_open[at] = 1;
                open_block();
            } else if (IsKeyword(item, "for") || IsKeyword(item, "while")) {
                open.push_back({-1});
                ++loop_headers;
                open_block();
            } else if (IsKeyword(item, "do") && loop_headers > 0) {
                --loop_headers;
            } else if (IsKeyword(item, "do") || IsKeyword(item, "repeat") || (IsKeyword(item, "if") && !IfExpression(at))) {
                open.push_back({-1, IsKeyword(item, "if")});
                open_block();
            } else if ((IsKeyword(item, "elseif") || IsKeyword(item, "else")) && !open.empty() && open.back().branches) {
                blocks.back() = next_block++;
            }
            graph.sequence_scope[at] = functions.back();
            graph.sequence_parent[at] = parents.back();
            graph.sequence_block[at] = blocks.back();
            graph.sequence_block_parent[at] = block_parents.back();
            if ((IsKeyword(item, "end") || IsKeyword(item, "until")) && !open.empty()) {
                if (open.back().function >= 0) {
                    graph.sequence_close[at] = 1;
                    functions.pop_back();
                    parents.pop_back();
                }
                open.pop_back();
                if (blocks.size() > 1) {
                    blocks.pop_back();
                    block_parents.pop_back();
                }
            }
        }
    }

    // Luau `if a then b else c` in expression position has no `end`.
    bool IfExpression(std::size_t at) const {
        if (at == 0) {
            return false;
        }
        const Item& before = items[at - 1];
        if (before.kind == ItemKind::Op) {
            return !IsOp(before, ")") && !IsOp(before, "]") && !IsOp(before, "}") && !IsOp(before, ";");
        }
        return IsKeyword(before, "return") || IsKeyword(before, "and") || IsKeyword(before, "or") || IsKeyword(before, "not")
            || IsKeyword(before, "in");
    }

    // Left, right and centred token windows of one to three tokens.
    void NGrams(std::int64_t id, std::size_t at) {
        std::string left, right;
        for (std::size_t span = 1; span <= 3; ++span) {
            if (at >= span) {
                left = Symbol(id, at - span) + " " + left;
                Feature(id, "ngl:" + left);
            }
            if (at + span < items.size()) {
                right += " " + Symbol(id, at + span);
                Feature(id, "ngr:" + right);
            }
            if (span == 1 && at >= 1 && at + 1 < items.size()) {
                Feature(id, "ngc:" + left + "|" + right);
            }
        }
    }

    void Use(std::int64_t id, std::size_t at) {
        UseShape& shape = ShapeOf(id);
        const Item* next_item = at + 1 < items.size() ? &items[at + 1] : nullptr;
        const Item* previous_item = at > 0 ? &items[at - 1] : nullptr;
        if (next_item != nullptr && (IsOp(*next_item, "=") || Compound(*next_item))) {
            ++shape.writes;
        } else {
            ++shape.reads;
        }
        if ((next_item != nullptr && Arithmetic(*next_item)) || (previous_item != nullptr && Arithmetic(*previous_item))) {
            ++shape.arith;
        }
        if (previous_item != nullptr && IsOp(*previous_item, "#")) {
            shape.length = true;
        }
        if (previous_item != nullptr && IsOp(*previous_item, "(") && at >= 4 && items[at - 2].text == "insert"
            && IsOp(items[at - 3], ".") && items[at - 4].text == "table") {
            shape.append = true;
        }
        if (next_item != nullptr && IsOp(*next_item, "[") && at + 2 < items.size()) {
            shape.append = shape.append || IsOp(items[at + 2], "#");
            shape.loop_index = shape.loop_index || numeric_loops.contains(Lookup(items[at + 2]));
        }
        if (previous_item != nullptr && (IsKeyword(*previous_item, "in")
                                         || (IsOp(*previous_item, "(") && at >= 2
                                             && (items[at - 2].text == "pairs" || items[at - 2].text == "ipairs")))) {
            shape.iterated = true;
        }
        const bool compares = next_item != nullptr && (IsOp(*next_item, "==") || IsOp(*next_item, "~="));
        const bool compared = previous_item != nullptr && (IsOp(*previous_item, "==") || IsOp(*previous_item, "~="));
        if ((compares && at + 2 < items.size() && IsKeyword(items[at + 2], "nil"))
            || (compared && at >= 2 && IsKeyword(items[at - 2], "nil"))) {
            shape.nil_compare = true;
        }
        // `{Key = x}` / `obj.Key = x`: the key the value is stored under.
        if (previous_item != nullptr && IsOp(*previous_item, "=") && at >= 3 && Shown(at - 2)
            && (IsOp(items[at - 3], "{") || IsOp(items[at - 3], ",") || IsOp(items[at - 3], ".") || IsOp(items[at - 3], ";"))
            && (next_item == nullptr || next_item->kind != ItemKind::Op || IsOp(*next_item, ",") || IsOp(*next_item, "}")
                || IsOp(*next_item, ";"))) {
            Anchor(id, 6, NormalizeName(items[at - 2].text), items[at - 2].text);
        }
        if (at + 1 < items.size()) {
            const Item& next = items[at + 1];
            if ((IsOp(next, ".") || IsOp(next, ":")) && at + 2 < items.size()
                && items[at + 2].kind == ItemKind::Name) {
                Evidence(id, IsOp(next, ".") ? "use_field" : "use_method",
                         NormalizeName(items[at + 2].text));
                Step(id, JoinParts(NormalizeName(items[at + 2].text)));
                if (relations) {
                    // The field written or method called may sit further down the chain: `x.Label.Text = "a"`.
                    std::size_t last = at + 2;
                    while (last + 2 < items.size() && (IsOp(items[last + 1], ".") || IsOp(items[last + 1], ":"))
                           && items[last + 2].kind == ItemKind::Name) {
                        last += 2;
                    }
                    const std::string tail = JoinParts(NormalizeName(items[last].text));
                    if (last + 2 < items.size() && (IsOp(items[last + 1], "=") || Compound(items[last + 1]))) {
                        Words(id, last + 2, ExpressionEnd(items, last + 2, false), "write:" + tail + "|", items.size());
                    } else if (IsOp(items[last - 1], ":") && last + 1 < items.size()) {
                        ArgumentWords(id, last + 1, "marg:" + tail + "|", items.size());
                    }
                }
                if (IsOp(next, ":")) {
                    ++shape.methods[JoinParts(NormalizeName(items[at + 2].text))];
                }
            } else if (IsOp(next, "(") || next.kind == ItemKind::String) {
                Feature(id, "use:call");
                Step(id, ".call");
                CallArguments(items[at].text, at + 1);
            } else if (IsOp(next, "[")) {
                Feature(id, "use:index");
                Step(id, ".index");
            } else if (IsOp(next, "=")) {
                Feature(id, "use:assign");
                Step(id, ".assign");
                const std::size_t end = ExpressionEnd(items, at + 2, false);
                Expression(id, at + 2, end, "assign_");
            } else if (next.kind == ItemKind::Op) {
                Feature(id, "next_op:" + next.text);
                Step(id, ".op");
                if (relations && at + 2 < items.size() && items[at + 2].kind == ItemKind::Number) {
                    Feature(id, "opnum:" + next.text + "|" + NumberBucket(items[at + 2].text));
                }
                if ((next.text == "==" || next.text == "~=") && at + 2 < items.size()
                    && items[at + 2].kind == ItemKind::String) {
                    Evidence(id, "cmp_str", StringParts(items[at + 2].text));
                }
            }
        }
        if (at > 0) {
            const Item& previous = items[at - 1];
            if (previous.kind == ItemKind::Keyword) {
                Feature(id, "prev_kw:" + previous.text);
            } else if (previous.kind == ItemKind::Op && !IsOp(previous, "(")
                       && !IsOp(previous, ",")) {
                Feature(id, "prev_op:" + previous.text);
            }
        }
        Argument(id, at);
    }

    // `f(a, b)` on a same-document function links a/b to its parameters.
    void CallArguments(const std::string& callee, std::size_t open) {
        const auto found = parameters.find(callee);
        if (found == parameters.end() || !IsOp(items[open], "(")) {
            return;
        }
        std::size_t begin = open + 1;
        for (const std::int64_t parameter : found->second) {
            const std::size_t end = ExpressionEnd(items, begin, true);
            if (begin + 1 == end) {
                Link(Lookup(items[begin]), parameter, "arg_param");
            }
            // `f(player.Character)`: the argument's trailing field or global names the parameter.
            const Item& last = items[end - 1];
            const bool field = end - 1 > begin
                && (IsOp(items[end - 2], ".") || IsOp(items[end - 2], ":"));
            if (end > begin && last.kind == ItemKind::Name && (field || Lookup(last) < 0)) {
                Evidence(parameter, "param_arg", NormalizeName(last.text));
            }
            if (end >= items.size() || !IsOp(items[end], ",")) {
                break;
            }
            begin = end + 1;
        }
    }

    // Callee and position when the occurrence is a call argument.
    void Argument(std::int64_t id, std::size_t at) {
        std::int64_t depth = 0;
        std::int64_t commas = 0;
        std::size_t cursor = at;
        for (std::size_t steps = 0; cursor > 0 && steps < 64; ++steps) {
            --cursor;
            const Item& item = items[cursor];
            if (ClosesBlock(item)) {
                ++depth;
            } else if (OpensBlock(item)) {
                if (depth == 0) {
                    break;
                }
                --depth;
            } else if (depth == 0 && IsOp(item, ",")) {
                ++commas;
            } else if (depth == 0 && (StartsStatement(item) || IsOp(item, "="))) {
                return;
            }
        }
        if (cursor == 0 || !IsOp(items[cursor], "(")) {
            return;
        }
        const Item& callee = items[cursor - 1];
        const bool method_call = cursor >= 2 && (IsOp(items[cursor - 2], ".") || IsOp(items[cursor - 2], ":"));
        if (const std::int64_t function = method_call ? -1 : Lookup(callee); function >= 0 && function != id && !collecting && relations) {
            callees.emplace_back(id, function);
        }
        if (callee.kind != ItemKind::Name) {
            return;
        }
        const auto params = parameters.find(callee.text);
        if (params != parameters.end()
            && commas < static_cast<std::int64_t>(params->second.size())) {
            Link(id, params->second[static_cast<std::size_t>(commas)], "arg_param");
        }
        if (!Visible(callee) && !(cursor >= 2 && (IsOp(items[cursor - 2], ".")
                                                  || IsOp(items[cursor - 2], ":")))) {
            Feature(id, "arg_of_local");
            return;
        }
        Evidence(id, "arg", NormalizeName(callee.text));
        Step(id, JoinParts(NormalizeName(callee.text)));
        if (relations) {
            ArgumentWords(id, cursor, "sib:" + JoinParts(NormalizeName(callee.text)) + "|", at);
        }
        Feature(id, "arg_pos:" + std::to_string(commas));
        Feature(id, "argp:" + JoinParts(NormalizeName(callee.text)) + "|" + std::to_string(commas));
    }
};

} // namespace

NameParts StringParts(std::string_view text) {
    NameParts parts;
    std::string word;
    const auto flush = [&]() {
        if (!word.empty()) {
            for (std::string& part : NormalizeName(word)) {
                parts.push_back(std::move(part));
            }
            word.clear();
        }
    };
    for (const char value : text) {
        if (std::isalnum(static_cast<unsigned char>(value)) != 0 || value == '_') {
            word.push_back(value);
        } else {
            flush();
        }
    }
    flush();
    return parts;
}

NameParts NormalizeName(std::string_view name) {
    NameParts parts;
    for (const std::string& part : SplitIdentifier(name)) {
        std::string lowered;
        for (const char value : part) {
            if (std::isalnum(static_cast<unsigned char>(value)) != 0) {
                lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(value))));
            }
        }
        if (!lowered.empty()) {
            parts.push_back(std::move(lowered));
        }
    }
    return parts;
}

namespace {

// Short and long spellings, the long one written without separators.
const std::set<std::pair<std::string_view, std::string_view>> kAbbreviations{
    {"str", "string"}, {"num", "number"}, {"idx", "index"}, {"ind", "index"}, {"indices", "index"}, {"plr", "player"},
    {"ply", "player"}, {"char", "character"}, {"chr", "character"}, {"btn", "button"}, {"cfg", "config"},
    {"cfg", "configuration"}, {"config", "configuration"}, {"conf", "config"}, {"msg", "message"}, {"conn", "connection"},
    {"con", "connection"}, {"pos", "position"}, {"hum", "humanoid"}, {"hrp", "humanoidrootpart"}, {"rs", "replicatedstorage"},
    {"ws", "workspace"}, {"uis", "userinputservice"}, {"ts", "tweenservice"}, {"lp", "localplayer"}, {"fn", "function"},
    {"func", "function"}, {"cb", "callback"}, {"tbl", "table"}, {"val", "value"}, {"arg", "argument"}, {"obj", "object"},
    {"inst", "instance"}, {"rot", "rotation"}, {"vel", "velocity"}, {"dir", "direction"}, {"dir", "directory"},
    {"dist", "distance"}, {"mag", "magnitude"}, {"info", "information"}, {"res", "result"}, {"ret", "result"},
    {"err", "error"}, {"len", "length"}, {"tmp", "temporary"}, {"temp", "temporary"}, {"tmp", "temp"}, {"prev", "previous"},
    {"cur", "current"}, {"curr", "current"}, {"src", "source"}, {"dst", "destination"}, {"dest", "destination"},
    {"param", "parameter"}, {"prop", "property"}, {"attr", "attribute"}, {"anim", "animation"}, {"img", "image"},
    {"txt", "text"}, {"lbl", "label"}, {"cam", "camera"}, {"mod", "module"}, {"evt", "event"}, {"ev", "event"},
    {"opt", "option"}, {"env", "environment"}, {"lib", "library"}, {"util", "utility"}, {"ctx", "context"},
    {"cnt", "count"}, {"sec", "second"}, {"max", "maximum"}, {"cd", "cooldown"}, {"dmg", "damage"}, {"buf", "buffer"},
    {"buff", "buffer"}, {"ref", "reference"}, {"req", "request"}, {"resp", "response"}, {"sig", "signal"},
    {"db", "database"}, {"doc", "document"}, {"fmt", "format"}, {"sel", "selected"}, {"addr", "address"},
    {"expr", "expression"}, {"stmt", "statement"}, {"var", "variable"}, {"pkg", "package"}, {"hl", "highlight"},
    {"desc", "description"}, {"char", "characters"}, {"dt", "deltatime"}, {"bg", "background"}, {"lang", "language"}, {"colour", "color"}, {"pts", "point"}};

bool SameWord(std::string_view left, std::string_view right) {
    return left == right || kAbbreviations.contains({left, right}) || kAbbreviations.contains({right, left});
}

// Lowercase words without numbering or plural endings.
NameParts Canonical(const NameParts& name) {
    NameParts words;
    for (std::string word : name) {
        while (!word.empty() && std::isdigit(static_cast<unsigned char>(word.back())) != 0) {
            word.pop_back();
        }
        if (word.size() > 4 && word.ends_with("ies")) {
            word.replace(word.size() - 3, 3, "y");
        } else if (word.size() > 4 && (word.ends_with("ches") || word.ends_with("shes") || word.ends_with("xes") || word.ends_with("sses"))) {
            word.resize(word.size() - 2);
        } else if (word.size() > 3 && word.back() == 's' && word[word.size() - 2] != 's' && !word.ends_with("us")) {
            word.pop_back();
        } else if (word == "children") {
            word = "child";
        }
        if (!word.empty()) {
            words.push_back(std::move(word));
        }
    }
    return words;
}

bool Initials(const NameParts& word, const NameParts& words) {
    return word.size() == 1 && words.size() >= 3 && word[0].size() == words.size()
        && std::ranges::equal(word[0], words, [](char letter, const std::string& part) { return part.front() == letter; });
}

} // namespace

bool TrivialName(const NameParts& name) {
    std::size_t length = 0;
    for (const std::string& part : name) {
        length += part.size();
    }
    return length <= 3;
}

bool SameName(const NameParts& guess, const NameParts& truth) {
    const NameParts left = Canonical(guess), right = Canonical(truth);
    if (left.empty() || right.empty()) {
        return guess == truth;
    }
    std::string joined_left, joined_right;
    for (const std::string& word : left) {
        joined_left += word;
    }
    for (const std::string& word : right) {
        joined_right += word;
    }
    return SameWord(joined_left, joined_right) || std::ranges::equal(left, right, SameWord) || Initials(left, right)
        || Initials(right, left);
}

bool DecompilerPlaceholder(std::string_view name) {
    if (name.starts_with("__")) {
        return true;
    }
    if (!name.starts_with("anon_") || name.size() == 5) {
        return false;
    }
    return std::all_of(name.begin() + 5, name.end(),
                       [](char value) { return std::isdigit(static_cast<unsigned char>(value)) != 0 || value == '_'; });
}

bool PlaceholderName(std::string_view name) {
    if (DecompilerPlaceholder(name)) {
        return true;
    }
    std::size_t stem = 0;
    for (const std::string_view prefix : {"upval", "arg"}) {
        if (name.starts_with(prefix)) {
            stem = prefix.size();
            break;
        }
    }
    stem = stem == 0 && !name.empty() && std::isalpha(static_cast<unsigned char>(name[0])) != 0 ? 1 : stem;
    return stem > 0 && name.size() > stem
        && std::all_of(name.begin() + static_cast<std::ptrdiff_t>(stem), name.end(),
                       [](char value) { return std::isdigit(static_cast<unsigned char>(value)) != 0; });
}

std::string JoinParts(const NameParts& parts) {
    std::string joined;
    for (const std::string& part : parts) {
        if (!joined.empty()) {
            joined.push_back('_');
        }
        joined += part;
    }
    return joined;
}

DocumentGraph ExtractGraph(const std::vector<LexToken>& tokens, double hide_functions, std::uint64_t seed,
                           const std::vector<std::int64_t>* shown, bool relations) {
    const std::vector<Item> items = CodeItems(tokens);
    Builder builder(items);
    builder.relations = relations;
    builder.Declarations();
    if (hide_functions > 0.0) {
        std::mt19937_64 random(seed);
        std::uniform_real_distribution<double> chance(0.0, 1.0);
        for (std::size_t id = 0; id < builder.graph.variables.size(); ++id) {
            if (builder.graph.variables[id].debug_named && chance(random) < hide_functions) {
                builder.hidden_functions.insert(static_cast<std::int64_t>(id));
            }
        }
    }
    builder.collecting = false;
    builder.Declarations();
    if (shown != nullptr) {
        for (const std::int64_t id : *shown) {
            builder.graph.variables.at(static_cast<std::size_t>(id)).debug_named = true;
        }
    }
    builder.Occurrences();
    builder.Sequence();
    builder.Scopes();
    builder.FunctionBodies();
    for (const std::int64_t id : builder.hidden_functions) {
        builder.graph.variables[static_cast<std::size_t>(id)].debug_named = false;
    }
    for (GraphVariable& variable : builder.graph.variables) {
        if (variable.debug_named || DecompilerPlaceholder(variable.name)) {
            variable.target.clear();
        }
        std::sort(variable.neighbours.begin(), variable.neighbours.end());
        variable.neighbours.erase(
            std::unique(variable.neighbours.begin(), variable.neighbours.end()),
            variable.neighbours.end());
    }
    if (relations) {
        builder.Propagate();
    }
    return std::move(builder.graph);
}

std::vector<NameCandidate> CopyCandidates(const GraphVariable& variable) {
    std::map<std::string, NameCandidate> found;
    const auto add = [&](NameParts parts, const std::string& source) {
        const std::string key = JoinParts(parts);
        NameCandidate& candidate = found[key];
        if (candidate.parts.empty()) {
            candidate.parts = std::move(parts);
        }
        candidate.sources.push_back(source);
    };
    for (const GraphEvidence& evidence : variable.evidence) {
        const std::size_t count = std::min<std::size_t>(evidence.parts.size(), 8);
        for (std::size_t begin = 0; begin < count; ++begin) {
            for (std::size_t length = 1; length <= 3 && begin + length <= count; ++length) {
                NameParts parts(evidence.parts.begin() + static_cast<std::ptrdiff_t>(begin),
                                evidence.parts.begin()
                                    + static_cast<std::ptrdiff_t>(begin + length));
                const std::string source =
                    evidence.relation + (begin == 0 ? "@head" : "")
                    + (begin + length == evidence.parts.size() ? "@tail" : "");
                std::string& last = parts.back();
                if (last.size() > 3 && last.back() == 's' && last[last.size() - 2] != 's') {
                    NameParts singular = parts;
                    singular.back().pop_back();
                    add(std::move(singular), source + "@singular");
                }
                add(std::move(parts), source);
            }
        }
    }
    std::vector<NameCandidate> candidates;
    candidates.reserve(found.size());
    for (auto& [key, candidate] : found) {
        (void)key;
        candidates.push_back(std::move(candidate));
    }
    return candidates;
}

} // namespace Fae
