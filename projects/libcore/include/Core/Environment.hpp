#pragma once

#include <string>
#include <string_view>

namespace Dottik::Core {
    // Returns an empty string when the variable is not present.
    std::string GetEnv(std::string_view name);
    // Directory holding the running executable; empty when it cannot be determined.
    std::string ExecutableDirectory();
} // namespace Dottik::Core
