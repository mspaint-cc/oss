//
// Created by Dottik on 24/12/2026.
//
#pragma once

#include "Encode.hpp"

#include <Ct/Tensor.hpp>

#include <memory>
#include <span>
#include <string>

namespace Fae {
    struct Guess {
        std::string name;
        double score = 0.0; // log probability
    };

    /// A Fae checkpoint ready to run. The network is assembled from the checkpoint's config and tensors.
    class Model {
      public:
        /// Throws when the file is not a Fae checkpoint, asks for a feature this engine lacks, or holds a tensor
        /// the assembled network does not read.
        static Model Load(const std::string &path, Ct::Device device);

        Model(Model &&) noexcept;
        ~Model();

        const Config &Settings() const;
        const Vocab &Vocabulary() const;
        std::int64_t Parameters() const;

        /// How many windows Generate is best given at once on this model's device.
        std::size_t WindowsPerPass() const;

        /// Beam search over windows encoded together: per local of each in turn, up to `beam` names, best first. Empty
        /// for a local that is not a target.
        std::vector<std::vector<Guess>> Generate(std::span<const Sample> windows, std::int64_t beam) const;

      private:
        struct State;
        explicit Model(std::unique_ptr<State> state);
        std::unique_ptr<State> state_;
    };
} // namespace Fae
