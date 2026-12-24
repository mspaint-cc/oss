#pragma once

/// A Luau lexer for the renamer.
///
/// The model reads lexemes, not bytes: keywords and operators are tokens, an
/// identifier is split into its subtokens (`getPlayerHealth` -> `get`,
/// `Player`, `Health`), and strings/comments are lexed as text so the words in
/// `game:GetService("Players")` and `-- player health` are evidence too.

#include <string>
#include <string_view>
#include <vector>

namespace Fae {

enum class TokenKind { Name, Keyword, Number, Op, Whitespace, Newline };

struct LexToken {
    std::string text;
    TokenKind kind = TokenKind::Op;
    bool code = true;
};

std::vector<LexToken> LexLuau(std::string_view code);

const std::vector<std::string>& LuauKeywords();
const std::vector<std::string>& LuauOperators();

bool IsCodeName(const LexToken& token);

/// `getPlayerHealth` -> `get`, `Player`, `Health`; `snake_case` -> `snake`,
/// `_`, `case`; `HTTPServer` -> `HTTP`, `Server`.
std::vector<std::string> SplitIdentifier(std::string_view name);

} // namespace Fae
