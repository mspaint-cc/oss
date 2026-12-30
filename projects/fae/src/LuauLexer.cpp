#include "LuauLexer.hpp"

#include <algorithm>
#include <cctype>
#include <unordered_set>

namespace Fae {

namespace {

const std::vector<std::string>& KeywordList() {
    static const std::vector<std::string> keywords = {
        "and",     "break",  "do",     "else",   "elseif", "end",     "false",
        "for",     "function", "if",   "in",     "local",  "nil",     "not",
        "or",      "repeat", "return", "then",   "true",   "until",   "while",
        "continue", "type",  "export", "typeof", "const",
    };
    return keywords;
}

const std::unordered_set<std::string>& Keywords() {
    static const std::unordered_set<std::string> keywords(KeywordList().begin(),
                                                          KeywordList().end());
    return keywords;
}

const std::vector<std::string>& Operators() {
    static const std::vector<std::string> operators = {
        "...", "..=", "..", "->", "::", "==", "~=", "<=", ">=", "+=", "-=",
        "*=",  "/=",  "//=", "%=", "^=", "//", "+",  "-",  "*",  "/",  "%",
        "^",   "#",   "=",   "<",  ">",  "(",  ")",  "{",  "}",  "[",  "]",
        ";",   ":",   ",",   ".",  "?",  "&",  "|",  "~",  "@",  "\\", "'",
        "\"",  "`",
    };
    return operators;
}

bool IsIdentifierStart(char value) {
    return std::isalpha(static_cast<unsigned char>(value)) != 0 || value == '_';
}

bool IsIdentifierBody(char value) {
    return std::isalnum(static_cast<unsigned char>(value)) != 0 || value == '_';
}

void PushTextTokens(std::string_view segment, bool code, std::vector<LexToken>& out) {
    std::size_t index = 0;
    while (index < segment.size()) {
        const char value = segment[index];
        if (value == '\n') {
            out.push_back({"\n", TokenKind::Newline, code});
            ++index;
        } else if (value == ' ' || value == '\t' || value == '\r') {
            std::size_t end = index + 1;
            while (end < segment.size()
                   && (segment[end] == ' ' || segment[end] == '\t' || segment[end] == '\r')) {
                ++end;
            }
            out.push_back({std::string(segment.substr(index, end - index)),
                           TokenKind::Whitespace, code});
            index = end;
        } else if (std::isdigit(static_cast<unsigned char>(value)) != 0) {
            std::size_t end = index + 1;
            while (end < segment.size()
                   && std::isdigit(static_cast<unsigned char>(segment[end])) != 0) {
                ++end;
            }
            out.push_back({std::string(segment.substr(index, end - index)),
                           TokenKind::Number, code});
            index = end;
        } else if (IsIdentifierStart(value)) {
            std::size_t end = index + 1;
            while (end < segment.size() && IsIdentifierBody(segment[end])) {
                ++end;
            }
            out.push_back({std::string(segment.substr(index, end - index)),
                           TokenKind::Name, code});
            index = end;
        } else {
            out.push_back({std::string(1, value), TokenKind::Op, code});
            ++index;
        }
    }
}

/// `[=*[` at `start`; returns content and closing bracket positions.
bool LongBracket(std::string_view code, std::size_t start, std::size_t& body,
                 std::size_t& close, std::string& closing) {
    if (start >= code.size() || code[start] != '[') {
        return false;
    }
    std::size_t index = start + 1;
    while (index < code.size() && code[index] == '=') {
        ++index;
    }
    if (index >= code.size() || code[index] != '[') {
        return false;
    }
    closing = "]" + std::string(index - start - 1, '=') + "]";
    body = index + 1;
    const std::size_t found = code.find(closing, body);
    close = found == std::string_view::npos ? code.size() : found;
    return true;
}

// Lexes from `index`; inside a string interpolation, stops at the `}` that closes it.
void LexCode(std::string_view code, std::size_t& index, bool interpolation, std::vector<LexToken>& tokens) {
    std::size_t braces = 0;
    while (index < code.size()) {
        const char value = code[index];
        if (interpolation && value == '}' && braces == 0) {
            return;
        }
        braces += value == '{' ? 1 : 0;
        braces -= value == '}' && braces > 0 ? 1 : 0;
        if (value == '\n') {
            tokens.push_back({"\n", TokenKind::Newline, true});
            ++index;
            continue;
        }
        if (value == ' ' || value == '\t' || value == '\r') {
            std::size_t end = index + 1;
            while (end < code.size()
                   && (code[end] == ' ' || code[end] == '\t' || code[end] == '\r')) {
                ++end;
            }
            tokens.push_back({std::string(code.substr(index, end - index)),
                              TokenKind::Whitespace, true});
            index = end;
            continue;
        }

        if (code.substr(index, 2) == "--") {
            std::size_t body = 0;
            std::size_t close = 0;
            std::string closing;
            if (LongBracket(code, index + 2, body, close, closing)) {
                tokens.push_back({"--", TokenKind::Op, true});
                tokens.push_back({"[", TokenKind::Op, true});
                PushTextTokens(code.substr(body, close - body), false, tokens);
                tokens.push_back({"]", TokenKind::Op, true});
                const std::size_t after = close + closing.size();
                index = std::min(after, code.size());
            } else {
                const std::size_t end = code.find('\n', index);
                const std::size_t stop = end == std::string_view::npos ? code.size() : end;
                tokens.push_back({"--", TokenKind::Op, true});
                PushTextTokens(code.substr(index + 2, stop - (index + 2)), false, tokens);
                index = stop;
            }
            continue;
        }

        if (value == '"' || value == '\'') {
            const char quote = value;
            std::size_t end = index + 1;
            while (end < code.size()) {
                if (code[end] == '\\') {
                    end += 2;
                    continue;
                }
                if (code[end] == quote) {
                    break;
                }
                ++end;
            }
            tokens.push_back({std::string(1, quote), TokenKind::Op, true});
            PushTextTokens(code.substr(index + 1, std::min(end, code.size()) - (index + 1)),
                           false, tokens);
            tokens.push_back({std::string(1, quote), TokenKind::Op, true});
            index = std::min(end + 1, code.size());
            continue;
        }

        if (value == '`') {
            tokens.push_back({"`", TokenKind::Op, true});
            std::size_t text = ++index;
            const auto flush = [&] {
                PushTextTokens(code.substr(text, std::min(index, code.size()) - text), false, tokens);
            };
            while (index < code.size() && code[index] != '`') {
                if (code.substr(index, 3) == "\\u{") {
                    index = std::min(code.find('}', index), code.size() - 1) + 1;
                } else if (code[index] == '\\') {
                    index += 2;
                } else if (code[index] == '{') {
                    flush();
                    tokens.push_back({"{", TokenKind::Op, true});
                    LexCode(code, ++index, true, tokens);
                    if (index < code.size()) {
                        tokens.push_back({"}", TokenKind::Op, true});
                        ++index;
                    }
                    text = index;
                } else {
                    ++index;
                }
            }
            flush();
            if (index < code.size()) {
                tokens.push_back({"`", TokenKind::Op, true});
                ++index;
            }
            index = std::min(index, code.size());
            continue;
        }

        if (value == '[') {
            std::size_t body = 0;
            std::size_t close = 0;
            std::string closing;
            if (LongBracket(code, index, body, close, closing)) {
                tokens.push_back({"[", TokenKind::Op, true});
                PushTextTokens(code.substr(body, close - body), false, tokens);
                tokens.push_back({"]", TokenKind::Op, true});
                index = std::min(close + closing.size(), code.size());
                continue;
            }
        }

        if (std::isdigit(static_cast<unsigned char>(value)) != 0
            || (value == '.' && index + 1 < code.size()
                && std::isdigit(static_cast<unsigned char>(code[index + 1])) != 0)) {
            std::size_t end = index;
            if (code.substr(index, 2) == "0x" || code.substr(index, 2) == "0X") {
                end = index + 2;
                while (end < code.size()
                       && (std::isxdigit(static_cast<unsigned char>(code[end])) != 0)) {
                    ++end;
                }
            } else {
                while (end < code.size()
                       && std::isdigit(static_cast<unsigned char>(code[end])) != 0) {
                    ++end;
                }
                if (end < code.size() && code[end] == '.') {
                    ++end;
                    while (end < code.size()
                           && std::isdigit(static_cast<unsigned char>(code[end])) != 0) {
                        ++end;
                    }
                }
                if (end < code.size() && (code[end] == 'e' || code[end] == 'E')) {
                    ++end;
                    if (end < code.size() && (code[end] == '+' || code[end] == '-')) {
                        ++end;
                    }
                    while (end < code.size()
                           && std::isdigit(static_cast<unsigned char>(code[end])) != 0) {
                        ++end;
                    }
                }
            }
            while (end < code.size() && (std::isalnum(static_cast<unsigned char>(code[end])) != 0 || code[end] == '_')) {
                ++end;
            }
            tokens.push_back({std::string(code.substr(index, end - index)),
                              TokenKind::Number, true});
            index = end;
            continue;
        }

        if (IsIdentifierStart(value)) {
            std::size_t end = index + 1;
            while (end < code.size() && IsIdentifierBody(code[end])) {
                ++end;
            }
            std::string text(code.substr(index, end - index));
            const bool keyword = Keywords().contains(text);
            tokens.push_back({std::move(text),
                              keyword ? TokenKind::Keyword : TokenKind::Name, true});
            index = end;
            continue;
        }

        bool matched = false;
        for (const std::string& symbol : Operators()) {
            if (code.substr(index, symbol.size()) == symbol) {
                tokens.push_back({symbol, TokenKind::Op, true});
                index += symbol.size();
                matched = true;
                break;
            }
        }
        if (!matched) {
            tokens.push_back({std::string(1, value), TokenKind::Op, true});
            ++index;
        }
    }
}

} // namespace

std::vector<LexToken> LexLuau(std::string_view code) {
    std::vector<LexToken> tokens;
    std::size_t index = 0;
    LexCode(code, index, false, tokens);
    return tokens;
}

const std::vector<std::string>& LuauKeywords() {
    return KeywordList();
}

const std::vector<std::string>& LuauOperators() {
    return Operators();
}

bool IsCodeName(const LexToken& token) {
    return token.kind == TokenKind::Name && token.code;
}

std::vector<std::string> SplitIdentifier(std::string_view name) {
    std::vector<std::string> parts;
    std::string current;
    const auto flush = [&]() {
        if (!current.empty()) {
            parts.push_back(current);
            current.clear();
        }
    };
    std::size_t index = 0;
    while (index < name.size()) {
        const char value = name[index];
        if (value == '_') {
            flush();
            std::size_t end = index + 1;
            while (end < name.size() && name[end] == '_') {
                ++end;
            }
            parts.push_back(std::string(name.substr(index, end - index)));
            index = end;
            continue;
        }
        const bool upper = std::isupper(static_cast<unsigned char>(value)) != 0;
        const bool lower = std::islower(static_cast<unsigned char>(value)) != 0;
        const bool digit = std::isdigit(static_cast<unsigned char>(value)) != 0;
        if (!upper && !lower && !digit) {
            flush();
            parts.push_back(std::string(1, value));
            ++index;
            continue;
        }
        if (digit) {
            if (!current.empty()
                && std::isdigit(static_cast<unsigned char>(current.back())) == 0) {
                flush();
            }
            current.push_back(value);
            ++index;
            continue;
        }
        const char previous = current.empty() ? '\0' : current.back();
        const char next = index + 1 < name.size() ? name[index + 1] : '\0';
        if (upper) {
            const bool previous_lower = std::islower(static_cast<unsigned char>(previous)) != 0;
            const bool previous_digit = std::isdigit(static_cast<unsigned char>(previous)) != 0;
            const bool previous_upper = std::isupper(static_cast<unsigned char>(previous)) != 0;
            const bool next_lower = std::islower(static_cast<unsigned char>(next)) != 0;
            if (!current.empty() && (previous_lower || previous_digit
                                     || (previous_upper && next_lower))) {
                flush();
            }
            current.push_back(value);
            ++index;
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(previous)) != 0) {
            flush();
        }
        current.push_back(value);
        ++index;
    }
    flush();
    if (parts.empty()) {
        parts.push_back(std::string(name));
    }
    return parts;
}

} // namespace Fae
