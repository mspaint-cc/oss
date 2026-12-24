//
// Created by Dottik on 24/12/2026.
//
// GPU runtimes are opened at run time, never linked.
#pragma once

#include <Core/Environment.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace Ct::detail {
    /// Opens a full path, or a bare name among system libraries only (never the working directory or PATH).
    inline void *OpenLibrary(const std::string &path) {
#ifdef _WIN32
        const bool bare = path.find_first_of("\\/") == std::string::npos;
        const std::filesystem::path wide(path);
        return reinterpret_cast<void *>(
            LoadLibraryExW(wide.c_str(), nullptr, bare ? LOAD_LIBRARY_SEARCH_SYSTEM32 : LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR)
        );
#else
        return dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
#endif
    }

    template <typename Function> void Bind(void *library, const char *name, Function &slot) {
#ifdef _WIN32
        slot = reinterpret_cast<Function>(reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(library), name)));
#else
        slot = reinterpret_cast<Function>(dlsym(library, name));
#endif
        if (slot == nullptr) {
            throw std::runtime_error(std::string("GPU runtime lacks ") + name);
        }
    }

    inline std::string Environment(const char *name) {
#ifdef _WIN32
        char *value = nullptr;
        std::size_t length = 0;
        if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) {
            return {};
        }
        std::string result(value);
        std::free(value);
        return result;
#else
        const char *value = std::getenv(name);
        return value == nullptr ? std::string() : std::string(value);
#endif
    }

    /// Where to look: the named variables (and their bin/lib), a `beside` folder next to the executable, then each
    /// `versions/<newest first>/<inside>` install and the fixed `system` folders.
    inline std::vector<std::filesystem::path> SearchDirectories(
        std::initializer_list<const char *> variables, const char *beside, const std::filesystem::path &versions, const char *inside,
        std::initializer_list<const char *> system
    ) {
        std::vector<std::filesystem::path> out;
        for (const char *name : variables) {
            if (const std::string value = Environment(name); !value.empty()) {
                for (const char *part : {"", "bin", "lib", "lib64"}) {
                    out.push_back(std::filesystem::path(value) / part);
                }
            }
        }
        if (const std::string executable = Dottik::Core::ExecutableDirectory(); !executable.empty()) {
            out.push_back(std::filesystem::path(executable) / beside);
        }
        std::error_code error;
        std::vector<std::filesystem::path> installed;
        if (!versions.empty()) {
            for (const auto &entry : std::filesystem::directory_iterator(versions, error)) {
                installed.push_back(entry.path() / inside);
            }
        }
        std::ranges::sort(installed, std::greater<>());
        out.insert(out.end(), installed.begin(), installed.end());
        out.insert(out.end(), system.begin(), system.end());
        return out;
    }

    /// The newest file in `directory` named `prefix...extension...` without `exclude`; empty when there is none.
    inline std::string
    FindLibrary(const std::filesystem::path &directory, const std::string &prefix, const std::string &extension, const std::string &exclude) {
        std::error_code error;
        std::string best;
        for (const auto &entry : std::filesystem::directory_iterator(directory, error)) {
            const std::string name = entry.path().filename().string();
            if (name.starts_with(prefix) && name.find(extension) != std::string::npos && name.find(exclude) == std::string::npos) {
                best = std::max(best, entry.path().string());
            }
        }
        return best;
    }
} // namespace Ct::detail
