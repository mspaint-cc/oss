//
// Created by Dottik on 24/12/2026.
//
#include "Rename.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#ifdef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif

static constexpr const char *kUsage = "usage: fae rename --model <checkpoint.snm> --file <script.luau> [--device cpu|hip|cuda|metal] [--beam 1-16]\n"
                                      "                  [--min-confidence 0-1] [--only a,b*] [--skip a,b*] [--json]\n";

static std::vector<std::string> Split(const std::string &list) {
    std::vector<std::string> out;
    for (std::size_t from = 0; from <= list.size();) {
        const std::size_t comma = std::min(list.find(',', from), list.size());
        if (comma > from) {
            out.push_back(list.substr(from, comma - from));
        }
        from = comma + 1;
    }
    return out;
}

static int Run(std::span<char *> arguments) {
    std::string model, file, device;
    std::int64_t beam = 5;
    bool json = false;
    Fae::Selection selection{.only = {}, .skip = {}, .min_confidence = 0.9};
    if (arguments.size() < 2 || std::string_view(arguments[1]) != "rename") {
        std::cerr << kUsage;
        return 2;
    }
    for (std::size_t at = 2; at < arguments.size(); ++at) {
        const std::string option = arguments[at];
        if (option == "--json") {
            json = true;
            continue;
        }
        if (at + 1 == arguments.size()) {
            std::cerr << kUsage;
            return 2;
        }
        const std::string value = arguments[++at];
        if (option == "--model") {
            model = value;
        } else if (option == "--file") {
            file = value;
        } else if (option == "--device") {
            device = value;
        } else if (option == "--beam") {
            beam = std::clamp<std::int64_t>(std::stoll(value), 1, 16);
        } else if (option == "--min-confidence") {
            selection.min_confidence = std::stod(value);
        } else if (option == "--only") {
            selection.only = Split(value);
        } else if (option == "--skip") {
            selection.skip = Split(value);
        } else {
            std::cerr << kUsage;
            return 2;
        }
    }
    std::ifstream input(file, std::ios::binary);
    if (model.empty() || !input) {
        std::cerr << kUsage;
        return 2;
    }
    const std::string code(std::istreambuf_iterator<char>(input), {});
    const Fae::Model loaded = Fae::Model::Load(model, device.empty() ? Ct::Device::Cpu : Ct::ParseDevice(device));
    const Fae::Renaming renaming = Fae::RenameScript(loaded, code, beam, selection);
    if (!json) {
#ifdef _WIN32
        // The script's own line endings come through: text mode would turn its CRLF into CR CRLF.
        _setmode(_fileno(stdout), _O_BINARY);
#endif
        std::cout << renaming.source;
        return 0;
    }
    nlohmann::json locals = nlohmann::json::array();
    for (const Fae::RenamedLocal &local : renaming.locals) {
        locals.push_back({{"original", local.original}, {"renamed", local.renamed}, {"candidates", local.candidates}});
    }
    std::cout << nlohmann::json{{"source", renaming.source}, {"locals", locals}}.dump(2) << '\n';
    return 0;
}

int main(int argc, char **argv) {
    try {
        return Run({argv, static_cast<std::size_t>(argc)});
    } catch (const std::exception &error) {
        std::cerr << "fae: " << error.what() << '\n';
        return 1;
    }
}
