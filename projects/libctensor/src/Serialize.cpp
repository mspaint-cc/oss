//
// Created by Dottik on 24/12/2026.
//
#include <Ct/Serialize.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace Ct::serialize {
    static constexpr std::uint32_t kVersion = 3;

    static void Read(std::ifstream &stream, void *into, std::uint64_t bytes) {
        if (!stream.read(static_cast<char *>(into), static_cast<std::streamsize>(bytes))) {
            throw std::runtime_error("Ct::serialize: truncated checkpoint");
        }
    }

    template <typename Value> static Value Read(std::ifstream &stream) {
        Value value{};
        Read(stream, &value, sizeof(value));
        return value;
    }

    static std::uint64_t Hash(const void *data, std::size_t bytes) {
        std::uint64_t hash = 1469598103934665603ull;
        const auto *at = static_cast<const unsigned char *>(data);
        for (std::size_t index = 0; index < bytes; ++index) {
            hash = (hash ^ at[index]) * 1099511628211ull;
        }
        return hash;
    }

    std::vector<std::pair<std::string, Tensor>> ReadAll(const std::string &path, std::string *metadata) {
        std::ifstream stream(path, std::ios::binary);
        if (!stream) {
            throw std::runtime_error("Ct::serialize: cannot open " + path);
        }
        const std::uint64_t file_size = std::filesystem::file_size(path);
        // Sizes read from the file are bounded by the file before anything is allocated for them.
        const auto remaining = [&] { return file_size - static_cast<std::uint64_t>(stream.tellg()); };
        char magic[8] = {};
        Read(stream, magic, sizeof(magic));
        if (std::memcmp(magic, "CTCHK001", sizeof(magic)) != 0) {
            throw std::runtime_error("Ct::serialize: not a checkpoint: " + path);
        }
        if (Read<std::uint32_t>(stream) != kVersion) {
            throw std::runtime_error("Ct::serialize: unsupported checkpoint version");
        }
        const auto header = Read<std::uint32_t>(stream);
        if (header > remaining()) {
            throw std::runtime_error("Ct::serialize: truncated checkpoint");
        }
        std::string text(header, '\0');
        Read(stream, text.data(), header);
        if (metadata != nullptr) {
            *metadata = std::move(text);
        }
        const auto count = Read<std::uint32_t>(stream);
        std::vector<std::pair<std::string, Tensor>> out;
        for (std::uint32_t index = 0; index < count; ++index) {
            const auto name_size = Read<std::uint32_t>(stream);
            if (name_size == 0 || name_size > 4096) {
                throw std::runtime_error("Ct::serialize: bad tensor name");
            }
            std::string name(name_size, '\0');
            Read(stream, name.data(), name_size);
            if (Read<std::uint32_t>(stream) != 0) {
                throw std::runtime_error("Ct::serialize: only fp32 tensors are supported: " + name);
            }
            const auto rank = Read<std::uint32_t>(stream);
            if (rank > 8) {
                throw std::runtime_error("Ct::serialize: bad rank for " + name);
            }
            Shape shape;
            std::uint64_t elements = 1;
            for (std::uint32_t axis = 0; axis < rank; ++axis) {
                const auto size = Read<std::int64_t>(stream);
                if (size < 0 || (size > 0 && elements > file_size / static_cast<std::uint64_t>(size))) {
                    throw std::runtime_error("Ct::serialize: bad shape for " + name);
                }
                elements *= static_cast<std::uint64_t>(size);
                shape.push_back(size);
            }
            const auto bytes = Read<std::uint64_t>(stream);
            if (elements > file_size / sizeof(float) || bytes != elements * sizeof(float) || bytes > remaining()) {
                throw std::runtime_error("Ct::serialize: bad payload size for " + name);
            }
            std::vector<float> values(static_cast<std::size_t>(elements));
            Read(stream, values.data(), bytes);
            if (Read<std::uint64_t>(stream) != Hash(values.data(), static_cast<std::size_t>(bytes))) {
                throw std::runtime_error("Ct::serialize: checksum mismatch for " + name);
            }
            out.emplace_back(std::move(name), Tensor::FromData(shape, std::move(values)));
        }
        char trailer[8] = {};
        Read(stream, trailer, sizeof(trailer));
        if (std::memcmp(trailer, "CTEND001", sizeof(trailer)) != 0) {
            throw std::runtime_error("Ct::serialize: missing checkpoint trailer");
        }
        return out;
    }
} // namespace Ct::serialize
