#include "Core/Environment.hpp"

#include <cstdlib>
#include <filesystem>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace Dottik::Core {
    std::string GetEnv(std::string_view name) {
        // getenv/_dupenv_s need a NUL-terminated key; string_view is not.
        const std::string key(name);
        if (key.empty()) {
            return {};
        }

#ifdef _WIN32
        char *value = nullptr;
        size_t length = 0;
        if (_dupenv_s(&value, &length, key.c_str()) == 0 && value != nullptr) {
            std::string result(value);
            std::free(value);
            return result;
        }
#else
        if (const char *value = std::getenv(key.c_str()); value != nullptr) {
            return value;
        }
#endif

        return {};
    }

    std::string ExecutableDirectory() {
#ifdef _WIN32
        wchar_t path[32768];
        const DWORD length = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
        if (length == 0 || length == std::size(path)) {
            return {};
        }
        return std::filesystem::path(std::wstring(path, length)).parent_path().string();
#else
        std::error_code error;
        const std::filesystem::path path = std::filesystem::read_symlink("/proc/self/exe", error);
        return error ? std::string() : path.parent_path().string();
#endif
    }
} // namespace Dottik::Core
