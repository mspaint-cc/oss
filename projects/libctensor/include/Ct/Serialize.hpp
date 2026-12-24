//
// Created by Dottik on 24/12/2026.
//
#pragma once

#include <Ct/Tensor.hpp>

#include <string>
#include <utility>
#include <vector>

namespace Ct::serialize {
    /// Reads an fp32 `.snm` checkpoint onto the CPU, in file order. Throws on a malformed, corrupt or truncated file.
    std::vector<std::pair<std::string, Tensor>> ReadAll(const std::string &path, std::string *metadata = nullptr);
} // namespace Ct::serialize
