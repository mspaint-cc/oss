//
// Created by Dottik on 24/12/2026.
//
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Ct {
    enum class Device { Cpu, Hip, Cuda, Metal };

    /// "cpu", "hip"/"rocm", "cuda"/"nvidia", "metal"/"mps", or "gpu"/"auto" for the first usable GPU.
    Device ParseDevice(const std::string &name);

    using Shape = std::vector<std::int64_t>;

    struct RowIndex;

    namespace detail {
        struct Storage;
        struct Operation;
    } // namespace detail

    /// An immutable fp32 tensor on one device. Operations check shapes and throw on a mismatch.
    class Tensor {
      public:
        Tensor() = default;

        static Tensor Zeros(const Shape &shape, Device device = Device::Cpu);
        static Tensor FromData(const Shape &shape, std::vector<float> data, Device device = Device::Cpu);

        bool Defined() const { return storage_ != nullptr; }
        std::int64_t Dim() const { return static_cast<std::int64_t>(shape_.size()); }
        std::int64_t Size(std::int64_t axis) const;
        std::int64_t Numel() const;
        const Shape &ShapeVec() const { return shape_; }
        Device GetDevice() const { return device_; }
        /// Host copy of the values; downloads from the device on first use.
        const std::vector<float> &Data() const;

        Tensor Reshape(const Shape &shape) const;
        /// Swaps `axis` with the one after it.
        Tensor Transpose(std::int64_t axis, std::int64_t next) const;
        Tensor Narrow(std::int64_t axis, std::int64_t start, std::int64_t length) const;
        static Tensor Concat(const std::vector<Tensor> &tensors, std::int64_t axis);

        // Elementwise, with numpy broadcasting up to rank 4.
        Tensor operator+(const Tensor &other) const;
        Tensor operator-(const Tensor &other) const;
        Tensor operator*(const Tensor &other) const;
        Tensor operator/(const Tensor &other) const;
        Tensor operator+(float scalar) const;
        Tensor operator-(float scalar) const;
        Tensor operator*(float scalar) const;
        Tensor Exp() const;
        Tensor Pow(float exponent) const;
        Tensor Sigmoid() const;
        Tensor Silu() const;
        Tensor Clamp(float low, float high) const;

        Tensor Sum(std::int64_t axis, bool keep_dim = false) const;
        Tensor Softmax(std::int64_t axis) const;

        /// {.., m, k} x {k, n}; leading axes of `other` must be 1.
        Tensor MatMul(const Tensor &other) const;
        /// {.., m, k} x {n, k}^T.
        Tensor MatMulTransposed(const Tensor &other) const;
        /// {1, k, m}^T x {1, k, n} -> {1, m, n}.
        Tensor TransposedMatMul(const Tensor &other) const;
        /// x {.., in} -> x weight^T + bias + residual, with weight {out, in}.
        Tensor Linear(const Tensor &weight, const Tensor &bias) const;
        Tensor Linear(const Tensor &weight, const Tensor &bias, const Tensor &residual) const;
        std::vector<Tensor> LinearShared(const std::vector<Tensor> &weights) const;
        /// down(silu(first half of up(x)) * second half) + residual.
        Tensor SwiGLUMlp(const Tensor &up, const Tensor &down, const Tensor &residual) const;

        /// Rows of a {rows, cols} tensor over their RMS, times (weight + offset), plus residual.
        Tensor RmsNorm(const Tensor &weight, float eps, float offset = 0.0f) const;
        Tensor RmsNorm(const Tensor &weight, float eps, float offset, const Tensor &residual) const;
        /// RmsNorm with offset 1, then + shift + table[row_ids], then * post[row].
        Tensor RmsNormShift(const Tensor &weight, float eps, const Tensor &shift, const Tensor &table, const RowIndex *row_ids, const Tensor &post) const;
        /// Each row of a matrix rounded onto the symmetric grid of `limit` steps spanned by its largest value.
        Tensor QuantizeRowsAbsMax(float limit) const;

        /// Rows of a matrix picked by `index`.
        Tensor GatherRows(const RowIndex &index) const;
        /// Row r is the sum over k of weights[r, k] * this[ids[r * k_count + k]], with weights {rows, k_count, 1}.
        Tensor GatherWeightedSum(const RowIndex &index, const Tensor &weights) const;

        /// Pairs (i, i + d/2) of the last axis turned by cos = turn[i], sin = turn[i + d/2]; turn has this shape.
        Tensor RotatePairs(const Tensor &turn) const;
        /// Rotary positions: x {b, t, h, d}, cos and sin {1, >= t, 1, d / 2}.
        Tensor Rope(const Tensor &cos, const Tensor &sin) const;

        /// Query {b, t, h, d} over key/value {b, s, h, d}; `mask` holds b * h * s additive logits.
        Tensor MaskedAttention(const Tensor &key, const Tensor &value, const Tensor &mask, float scale) const;
        /// One batch of queries whose consecutive `runs` {key batch, tokens} each attend that batch of key, value and mask.
        Tensor RunAttention(
            const Tensor &key, const Tensor &value, const Tensor &mask, const std::vector<std::pair<std::int64_t, std::int64_t>> &runs, float scale
        ) const;
        /// Self attention where token t reads [t - radius, t + radius]; `mask` holds b * h * t additive logits.
        Tensor WindowAttention(const Tensor &key, const Tensor &value, const Tensor &mask, std::int64_t radius, float scale) const;

        /// Depthwise convolution along t of {b, t, c} with weight {c, taps}, zero padded.
        Tensor SequenceConv(const Tensor &weight) const;

        /// Sum over s of streams[s] * (1 + offsets[s, column]).
        static Tensor BlendSum(const std::vector<Tensor> &streams, const Tensor &offsets);
        /// Adds values[i] at (rows[i], cols[i]) of a matrix; repeats accumulate.
        Tensor AddAt(const Tensor &rows, const Tensor &cols, const Tensor &values) const;
        /// {rows, 2 * count}: each row's `count` largest values, largest first, then their columns.
        Tensor TopK(std::int64_t count) const;

      private:
        friend struct detail::Operation;
        Shape shape_;
        std::shared_ptr<detail::Storage> storage_;
        Device device_ = Device::Cpu;
    };

    /// Row ids checked against a table height and placed on a device.
    struct RowIndex {
        std::int64_t count = 0;
        std::int64_t rows = 0;
        std::vector<float> ids;
        Tensor ids_device;

        /// Throws unless every id is in [0, rows).
        static RowIndex Prepare(const std::vector<std::int64_t> &indices, std::int64_t rows);
        void Upload(Device device);
    };
} // namespace Ct
