//
// Created by Dottik on 24/12/2026.
//
#pragma once

#include "Model.hpp"

#include <string>
#include <vector>

namespace Fae {
    struct RenamedLocal {
        std::string original, renamed;
        std::vector<std::pair<std::string, double>> candidates; // name and probability, best first
    };

    struct Renaming {
        std::string source;
        std::vector<RenamedLocal> locals;
    };

    /// Original local names, exact or with a trailing `*`. An empty `only` selects every local; `skip` wins.
    struct Selection {
        std::vector<std::string> only, skip;
        double min_confidence = 0.0; // a local keeps its name when no candidate is this probable
    };

    /// Renames the locals of a Luau script. Unselected locals keep their names and are read as context.
    Renaming RenameScript(const Model &model, const std::string &code, std::int64_t beam, const Selection &selection = {});
} // namespace Fae
