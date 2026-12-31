//
// Created by Dottik on 24/12/2026.
//
#include <Ct/Serialize.hpp>
#include <Ct/Tensor.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <random>

using Ct::Device;
using Ct::Tensor;

static Tensor Random(const Ct::Shape &shape, Device device, unsigned seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> spread(-1.0f, 1.0f);
    std::size_t count = 1;
    for (const std::int64_t size : shape) {
        count *= static_cast<std::size_t>(size);
    }
    std::vector<float> values(count);
    for (float &value : values) {
        value = spread(engine);
    }
    return Tensor::FromData(shape, std::move(values), device);
}

static Ct::RowIndex Ids(Device device, std::int64_t count, std::int64_t rows) {
    std::vector<std::int64_t> ids;
    for (std::int64_t at = 0; at < count; ++at) {
        ids.push_back(at * 7 % rows);
    }
    Ct::RowIndex index = Ct::RowIndex::Prepare(ids, rows);
    index.Upload(device);
    return index;
}

// Every kernel once, on shapes that are not multiples of the kernels' block sizes.
static std::vector<std::pair<std::string, std::vector<float>>> Outputs(Device device) {
    std::vector<std::pair<std::string, std::vector<float>>> out;
    const auto record = [&](const std::string &name, const Tensor &value) { out.emplace_back(name, value.Data()); };
    const Tensor a = Random({1, 37, 24}, device, 1), b = Random({24}, device, 2), m = Random({19, 24}, device, 3);
    record("binary", a * b + a / (b + 3.0f) - a);
    record("unary", ((a.Exp() + 2.0f).Pow(-0.5f) * a.Sigmoid() + a.Silu()).Clamp(-0.4f, 0.4f));
    record("concat", Tensor::Concat({a, a.Narrow(1, 3, 5), a}, 1));
    record("narrow", a.Narrow(2, 5, 7));
    record("sum", a.Sum(1, true));
    record("softmax", a.Softmax(2) * a.Softmax(1));
    record("matmul", a.MatMul(Random({24, 40}, device, 4)));
    record("matmul_transposed", a.MatMulTransposed(m));
    record("transposed_matmul", a.TransposedMatMul(Random({1, 37, 40}, device, 5)));
    const Ct::RowIndex ids = Ids(device, 23, 19);
    record("gather", m.GatherRows(ids));
    record("gather_sum", m.GatherWeightedSum(Ids(device, 30, 19), Random({10, 3, 1}, device, 6)));
    const Tensor rows = Random({23, 24}, device, 7);
    record("rms_norm", rows.RmsNorm(b, 1e-5f, 1.0f, rows));
    record("rms_shift", rows.RmsNormShift(b, 1e-5f, Random({24}, device, 8), m, &ids, Random({23}, device, 9)));
    record("quantize", rows.QuantizeRowsAbsMax(127.0f));
    const Tensor query = Random({2, 9, 3, 8}, device, 10), key = Random({2, 9, 3, 8}, device, 11);
    record("masked_attention", query.MaskedAttention(key, key, Random({2 * 3 * 9}, device, 12), 0.35f));
    record("window_attention", query.WindowAttention(key, key, Random({2 * 3 * 9}, device, 13), 2, 0.35f));
    record("sequence_conv", a.SequenceConv(Random({24, 5}, device, 14)));
    record("rotate", query.RotatePairs(key));
    record("rope", query.Rope(Random({1, 12, 1, 4}, device, 15), Random({1, 12, 1, 4}, device, 16)));
    record("batched_matmul", Random({3, 50, 24}, device, 20).MatMul(Random({3, 24, 40}, device, 21)));
    record("batched_transposed", Random({3, 24, 50}, device, 22).TransposedMatMul(Random({3, 24, 20}, device, 23)));
    record("transpose", a.Transpose(1, 2));
    record("topk", m.TopK(5));
    // Past one tile of the GPU matrix product, and the width-32 GPU attention with few keys and with many.
    record("tiled_matmul", Random({2, 70, 33}, device, 26).MatMul(Random({2, 33, 130}, device, 27)));
    record("tiled_transposed", Random({130, 33}, device, 28).MatMulTransposed(Random({70, 33}, device, 29)));
    for (const std::int64_t keys : {9, 700}) {
        const Tensor asked = Random({2, 75, 2, 32}, device, 30), keyed = Random({2, keys, 2, 32}, device, 31);
        record("attention32_" + std::to_string(keys), asked.MaskedAttention(keyed, keyed, Random({2 * 2 * keys}, device, 32), 0.35f));
    }
    const Tensor narrow = Random({1, 300, 2, 32}, device, 33);
    const Tensor runs = Random({1, 140, 2, 32}, device, 35), seen = Random({2, 300, 2, 32}, device, 36);
    record("run_attention", runs.RunAttention(seen, seen, Random({2 * 2 * 300}, device, 37), {{1, 70}, {0, 70}}, 0.35f));
    record("window32", narrow.WindowAttention(narrow, narrow, Random({2 * 300}, device, 34), 8, 0.35f));
    record("blend", Tensor::BlendSum({m, m * m}, Random({2, 24}, device, 17)));
    const Tensor at = Tensor::FromData({3}, {1.0f, 1.0f, 4.0f}, device);
    record("add_at", m.AddAt(at, at, Random({3}, device, 18)));
    return out;
}

TEST_CASE("CPU operations compute what they say", "[ct]") {
    const Tensor a = Tensor::FromData({2, 2}, {1, 2, 3, 4});
    const Tensor b = Tensor::FromData({2, 2}, {5, 6, 7, 8});
    CHECK(a.MatMul(b).Data() == std::vector<float>{19, 22, 43, 50});
    CHECK(a.MatMulTransposed(b).Data() == std::vector<float>{17, 23, 39, 53});
    CHECK(a.Sum(0).Data() == std::vector<float>{4, 6});
    const Tensor two = Tensor::FromData({2, 1, 2}, {1, 2, 3, 4}), by = Tensor::FromData({2, 2, 1}, {5, 6, 7, 8});
    CHECK(two.MatMul(by).Data() == std::vector<float>{17, 53});
    const Tensor tall = Tensor::FromData({2, 2, 1}, {1, 2, 3, 4});
    CHECK(tall.TransposedMatMul(tall).Data() == std::vector<float>{5, 25});
    CHECK(Tensor::FromData({2, 3}, {1, 3, 2, 5, 4, 5}).TopK(2).Data() == std::vector<float>{3, 2, 1, 2, 5, 5, 0, 2});
    const Tensor twice = Tensor::FromData({2}, {1, 1});
    CHECK(a.AddAt(twice, twice, Tensor::FromData({2}, {10, 20})).Data() == std::vector<float>{1, 2, 3, 34});
    CHECK(a.Transpose(0, 1).Data() == std::vector<float>{1, 3, 2, 4});
    CHECK(Tensor::FromData({1, 2, 3, 1}, {1, 2, 3, 4, 5, 6}).Transpose(1, 2).Data() == std::vector<float>{1, 4, 2, 5, 3, 6});
    CHECK((a - Tensor::FromData({2, 1}, {1, 3})).Data() == std::vector<float>{0, 1, 0, 1});
    CHECK(a.Softmax(1).Data()[0] == Catch::Approx(1.0f / (1.0f + std::exp(1.0f))));
}

// Sizes past the tile and block sizes of the CPU kernels, against plain loops.
TEST_CASE("Tiled CPU matrix product and attention match plain loops", "[ct]") {
    constexpr std::int64_t tokens = 130, heads = 3, width = 32, step = heads * width;
    const auto worst = [](const std::vector<float> &want, const std::vector<float> &got) {
        float out = 0.0f;
        for (std::size_t at = 0; at < want.size(); ++at) {
            out = std::max(out, std::abs(want[at] - got[at]) / std::max(1.0f, std::abs(want[at])));
        }
        return out;
    };
    const Tensor a = Random({tokens, width}, Device::Cpu, 20), b = Random({40, width}, Device::Cpu, 21);
    std::vector<float> product(tokens * 40, 0.0f);
    for (std::int64_t r = 0; r < tokens; ++r) {
        for (std::int64_t c = 0; c < 40; ++c) {
            for (std::int64_t k = 0; k < width; ++k) {
                product[r * 40 + c] += a.Data()[r * width + k] * b.Data()[c * width + k];
            }
        }
    }
    CHECK(worst(product, a.MatMulTransposed(b).Data()) < 1e-5f);

    const Tensor query = Random({1, tokens, heads, width}, Device::Cpu, 22), key = Random({1, tokens, heads, width}, Device::Cpu, 23);
    const Tensor value = Random({1, tokens, heads, width}, Device::Cpu, 24), mask = Random({heads * tokens}, Device::Cpu, 25);
    for (const std::int64_t radius : {std::int64_t{-1}, std::int64_t{7}}) {
        std::vector<float> expected(tokens * step, 0.0f);
        for (std::int64_t t = 0; t < tokens; ++t) {
            for (std::int64_t h = 0; h < heads; ++h) {
                const std::int64_t first = radius < 0 ? 0 : std::max<std::int64_t>(0, t - radius);
                const std::int64_t last = radius < 0 ? tokens : std::min(tokens, t + radius + 1);
                std::vector<float> weight(tokens, 0.0f);
                float total = 0.0f;
                for (std::int64_t s = first; s < last; ++s) {
                    float score = 0.0f;
                    for (std::int64_t k = 0; k < width; ++k) {
                        score += query.Data()[t * step + h * width + k] * key.Data()[s * step + h * width + k];
                    }
                    weight[s] = std::exp(score * 0.35f + mask.Data()[h * tokens + s]);
                    total += weight[s];
                }
                for (std::int64_t s = first; s < last; ++s) {
                    for (std::int64_t k = 0; k < width; ++k) {
                        expected[t * step + h * width + k] += weight[s] / total * value.Data()[s * step + h * width + k];
                    }
                }
            }
        }
        const Tensor got = radius < 0 ? query.MaskedAttention(key, value, mask, 0.35f) : query.WindowAttention(key, value, mask, radius, 0.35f);
        CHECK(worst(expected, got.Data()) < 1e-4f);
    }
}

TEST_CASE("Bad shapes and ids are rejected", "[ct]") {
    const Tensor table = Tensor::Zeros({4, 2});
    CHECK_THROWS(Ct::RowIndex::Prepare({4}, 4));
    CHECK_THROWS(Ct::RowIndex::Prepare({-1}, 4));
    CHECK_THROWS(table.GatherRows(Ct::RowIndex::Prepare({4}, 5)));
    CHECK_THROWS(table.MatMul(table));
    CHECK_THROWS(Tensor::FromData({3}, {1.0f}));
}

TEST_CASE("A file that is not a checkpoint is rejected", "[ct]") {
    CHECK_THROWS(Ct::serialize::ReadAll("does-not-exist.snm"));
    std::ofstream("ct_bad.snm", std::ios::binary) << "CTCHK001\x03";
    CHECK_THROWS(Ct::serialize::ReadAll("ct_bad.snm"));
    std::filesystem::remove("ct_bad.snm");
}

TEST_CASE("GPU kernels agree with the CPU", "[ct][gpu]") {
    std::optional<Device> device;
    try {
        device = Ct::ParseDevice("gpu");
    } catch (const std::runtime_error &error) {
        SKIP(error.what());
    }
    const auto expected = Outputs(Device::Cpu), actual = Outputs(*device);
    REQUIRE(expected.size() == actual.size());
    for (std::size_t op = 0; op < expected.size(); ++op) {
        INFO(expected[op].first);
        REQUIRE(expected[op].second.size() == actual[op].second.size());
        float worst = 0.0f;
        for (std::size_t at = 0; at < expected[op].second.size(); ++at) {
            const float want = expected[op].second[at];
            worst = std::max(worst, std::abs(want - actual[op].second[at]) / std::max(1.0f, std::abs(want)));
        }
        CHECK(worst < 1e-4f);
    }
}
