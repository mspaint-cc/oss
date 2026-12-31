//
// Created by Dottik on 24/12/2026.
//
#include "Device.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace Ct {
    namespace detail {
        // Released CPU buffers of 1 MiB and up are kept for reuse: fresh ones cost a page fault per 4 KiB.
        struct HostCache {
            static constexpr std::size_t kSmallest = 1 << 18, kLimit = std::size_t{1} << 27;
            std::mutex lock;
            std::multimap<std::size_t, std::vector<float>> free;
            std::size_t held = 0;

            static HostCache &Instance() {
                static HostCache cache;
                return cache;
            }

            std::vector<float> Take(std::size_t count) {
                std::vector<float> out;
                if (count >= kSmallest) {
                    const std::lock_guard guard(lock);
                    auto found = free.lower_bound(count);
                    if (found != free.end() && found->first <= 2 * count) {
                        // The newest of that size is the one most likely still in cache.
                        found = std::prev(free.upper_bound(found->first));
                        held -= found->first;
                        out = std::move(found->second);
                        free.erase(found);
                    }
                }
                out.resize(count);
                return out;
            }

            void Give(std::vector<float> &&buffer) {
                const std::size_t capacity = buffer.capacity();
                if (capacity < kSmallest || capacity > kLimit) {
                    return;
                }
                const std::lock_guard guard(lock);
                while (held + capacity > kLimit) {
                    held -= free.begin()->first;
                    free.erase(free.begin());
                }
                held += capacity;
                free.emplace(capacity, std::move(buffer));
            }
        };

        struct Storage {
            std::vector<float> host; // the values on the CPU, else the download cache
            void *memory = nullptr;
            Gpu *gpu = nullptr;
            std::size_t bytes = 0;

            Storage() = default;
            Storage(const Storage &) = delete;
            Storage &operator=(const Storage &) = delete;
            ~Storage() {
                if (memory != nullptr) {
                    gpu->Free(memory, bytes);
                } else {
                    HostCache::Instance().Give(std::move(host));
                }
            }
        };

        static std::int64_t CheckedNumel(const Shape &shape) {
            std::int64_t count = 1;
            for (const std::int64_t size : shape) {
                // Kernel grids and ids are 32 bit.
                if (size < 0 || (size > 0 && count > INT32_MAX / size)) {
                    throw std::invalid_argument("Ct: bad tensor shape");
                }
                count *= size;
            }
            return count;
        }

        struct Operation {
            // An output whose values a kernel is about to write.
            static Tensor Make(const Shape &shape, Device device) {
                Tensor out;
                out.shape_ = shape;
                out.device_ = device;
                out.storage_ = std::make_shared<Storage>();
                const auto count = static_cast<std::size_t>(CheckedNumel(shape));
                if (device == Device::Cpu) {
                    out.storage_->host = HostCache::Instance().Take(count);
                } else {
                    out.storage_->gpu = &BackendFor(device);
                    out.storage_->bytes = std::max<std::size_t>(count, 1) * sizeof(float);
                    out.storage_->memory = out.storage_->gpu->Allocate(out.storage_->bytes);
                }
                return out;
            }

            static const void *Read(const Tensor &tensor) {
                if (!tensor.Defined()) {
                    return nullptr;
                }
                return tensor.device_ == Device::Cpu ? tensor.storage_->host.data() : tensor.storage_->memory;
            }

            static void
            Run(Kernel kernel, const Params &params, std::initializer_list<const Tensor *> inputs, Tensor &out, std::int64_t items, std::int64_t cost) {
                if (items == 0 || out.Numel() == 0) {
                    return;
                }
                Inputs pointers{};
                std::size_t at = 0;
                for (const Tensor *input : inputs) {
                    if (input->Defined() && input->device_ != out.device_) {
                        throw std::invalid_argument("Ct: operands are on different devices");
                    }
                    pointers[at++] = Read(*input);
                }
                if (out.device_ == Device::Cpu) {
                    RunCpu(kernel, params, pointers, out.storage_->host.data(), static_cast<std::int32_t>(items), cost);
                    return;
                }
                // Every binding must be a buffer, even one the kernel does not read.
                const Tensor &filler = **inputs.begin();
                for (const void *&pointer : pointers) {
                    pointer = pointer != nullptr ? pointer : Read(filler);
                }
                out.storage_->gpu->Launch(kernel, params, pointers, out.storage_->memory, static_cast<std::int32_t>(items));
            }
        };
    } // namespace detail

    using detail::Kernel;
    using detail::Operation;
    using detail::Params;

    static void Require(bool condition, const char *what) {
        if (!condition) {
            throw std::invalid_argument(what);
        }
    }

    static std::int64_t Product(const Shape &shape, std::int64_t first, std::int64_t last) {
        std::int64_t out = 1;
        for (std::int64_t axis = first; axis < last; ++axis) {
            out *= shape[static_cast<std::size_t>(axis)];
        }
        return out;
    }

    Device ParseDevice(const std::string &name) {
        if (name == "cpu") {
            return Device::Cpu;
        }
        if (name == "hip" || name == "rocm") {
            return Device::Hip;
        }
        if (name == "cuda" || name == "nvidia") {
            return Device::Cuda;
        }
        if (name == "metal" || name == "mps") {
            return Device::Metal;
        }
        Require(name == "gpu" || name == "auto", "Ct: unknown device");
        for (const Device device : {Device::Hip, Device::Cuda, Device::Metal}) {
            try {
                detail::BackendFor(device);
                return device;
            } catch (const std::runtime_error &) {
            }
        }
        throw std::runtime_error("Ct: no usable GPU");
    }

    detail::Gpu &detail::BackendFor(Device device) {
        switch (device) {
        case Device::Hip:
            return HipBackend();
        case Device::Cuda:
            return CudaBackend();
        case Device::Metal:
            return MetalBackend();
        default:
            throw std::invalid_argument("Ct: the CPU has no GPU backend");
        }
    }

    Tensor Tensor::FromData(const Shape &shape, std::vector<float> data, Device device) {
        Require(static_cast<std::int64_t>(data.size()) == detail::CheckedNumel(shape), "Ct: data does not fill the shape");
        if (device == Device::Cpu) {
            Tensor out;
            out.shape_ = shape;
            out.storage_ = std::make_shared<detail::Storage>();
            out.storage_->host = std::move(data);
            return out;
        }
        Tensor out = Operation::Make(shape, device);
        if (!data.empty()) {
            out.storage_->gpu->Upload(out.storage_->memory, data.data(), data.size() * sizeof(float));
        }
        return out;
    }

    Tensor Tensor::Zeros(const Shape &shape, Device device) {
        return FromData(shape, std::vector<float>(static_cast<std::size_t>(detail::CheckedNumel(shape)), 0.0f), device);
    }

    std::int64_t Tensor::Size(std::int64_t axis) const {
        Require(axis >= 0 && axis < Dim(), "Ct: axis out of range");
        return shape_[static_cast<std::size_t>(axis)];
    }

    std::int64_t Tensor::Numel() const { return Product(shape_, 0, Dim()); }

    const std::vector<float> &Tensor::Data() const {
        Require(Defined(), "Ct: undefined tensor");
        detail::Storage &storage = *storage_;
        if (device_ != Device::Cpu && storage.host.empty() && Numel() > 0) {
            storage.host.resize(static_cast<std::size_t>(Numel()));
            storage.gpu->Download(storage.host.data(), storage.memory, storage.host.size() * sizeof(float));
        }
        return storage.host;
    }

    Tensor Tensor::Reshape(const Shape &shape) const {
        Require(Defined() && detail::CheckedNumel(shape) == Numel(), "Ct: reshape changes the element count");
        Tensor out = *this;
        out.shape_ = shape;
        return out;
    }

    // Blocks of `block` values: one every `out_stride` of the output, one every `in_stride` of the input.
    static Params CopyParams(std::int64_t block, std::int64_t out_stride, std::int64_t out_offset, std::int64_t in_stride, std::int64_t in_offset) {
        Params params;
        std::int32_t at = 0;
        for (const std::int64_t value : {block, out_stride, out_offset, in_stride, in_offset}) {
            params.n[at++] = static_cast<std::int32_t>(value);
        }
        return params;
    }

    Tensor Tensor::Transpose(std::int64_t axis, std::int64_t next) const {
        Require(axis >= 0 && next == axis + 1 && next < Dim(), "Ct: Transpose swaps neighbouring axes");
        const std::int64_t outer = Product(shape_, 0, axis), first = Size(axis), second = Size(next), inner = Product(shape_, next + 1, Dim());
        std::vector<std::int64_t> ids;
        ids.reserve(static_cast<std::size_t>(outer * first * second));
        for (std::int64_t block = 0; block < outer; ++block) {
            for (std::int64_t to = 0; to < second; ++to) {
                for (std::int64_t from = 0; from < first; ++from) {
                    ids.push_back((block * first + from) * second + to);
                }
            }
        }
        RowIndex index = RowIndex::Prepare(ids, outer * first * second);
        index.Upload(device_);
        Shape shape = shape_;
        std::swap(shape[static_cast<std::size_t>(axis)], shape[static_cast<std::size_t>(next)]);
        return Reshape({outer * first * second, inner}).GatherRows(index).Reshape(shape);
    }

    Tensor Tensor::Narrow(std::int64_t axis, std::int64_t start, std::int64_t length) const {
        Require(axis >= 0 && axis < Dim() && start >= 0 && length >= 0 && start + length <= Size(axis), "Ct: narrow out of range");
        Shape shape = shape_;
        shape[static_cast<std::size_t>(axis)] = length;
        const std::int64_t inner = Product(shape_, axis + 1, Dim()), block = length * inner;
        Tensor out = Operation::Make(shape, device_);
        Operation::Run(Kernel::ct_copy, CopyParams(block, block, 0, Size(axis) * inner, start * inner), {this}, out, out.Numel(), 1);
        return out;
    }

    Tensor Tensor::Concat(const std::vector<Tensor> &tensors, std::int64_t axis) {
        Require(!tensors.empty() && axis >= 0 && axis < tensors.front().Dim(), "Ct: nothing to concatenate on that axis");
        Shape shape = tensors.front().shape_;
        std::int64_t total = 0;
        for (const Tensor &part : tensors) {
            Shape other = part.shape_;
            Require(other.size() == shape.size(), "Ct: concat ranks differ");
            other[static_cast<std::size_t>(axis)] = shape[static_cast<std::size_t>(axis)];
            Require(other == shape, "Ct: concat shapes differ");
            total += part.Size(axis);
        }
        shape[static_cast<std::size_t>(axis)] = total;
        Tensor out = Operation::Make(shape, tensors.front().device_);
        const std::int64_t inner = Product(shape, axis + 1, static_cast<std::int64_t>(shape.size()));
        std::int64_t offset = 0;
        for (const Tensor &part : tensors) {
            const std::int64_t block = part.Size(axis) * inner;
            if (block > 0) {
                Operation::Run(Kernel::ct_copy, CopyParams(block, total * inner, offset, block, 0), {&part}, out, part.Numel(), 1);
            }
            offset += block;
        }
        return out;
    }

    static Tensor Binary(const Tensor &left, const Tensor &right, int op) {
        Require(left.Defined() && right.Defined() && left.Dim() <= 4 && right.Dim() <= 4, "Ct: elementwise needs rank <= 4");
        const auto pad = [](Shape shape) {
            shape.insert(shape.begin(), 4 - shape.size(), 1);
            return shape;
        };
        const Shape a = pad(left.ShapeVec()), b = pad(right.ShapeVec());
        Shape out_shape(4);
        Params params;
        std::int64_t a_stride = 1, b_stride = 1;
        for (int axis = 3; axis >= 0; --axis) {
            const auto at = static_cast<std::size_t>(axis);
            Require(a[at] == b[at] || a[at] == 1 || b[at] == 1, "Ct: shapes do not broadcast");
            out_shape[at] = a[at] == 1 ? b[at] : a[at];
            params.n[axis] = static_cast<std::int32_t>(out_shape[at]);
            params.n[4 + axis] = static_cast<std::int32_t>(a[at] == 1 ? 0 : a_stride);
            params.n[8 + axis] = static_cast<std::int32_t>(b[at] == 1 ? 0 : b_stride);
            a_stride *= a[at];
            b_stride *= b[at];
        }
        params.n[12] = op;
        const auto rank = std::max(left.Dim(), right.Dim());
        Tensor out = Operation::Make(Shape(out_shape.end() - rank, out_shape.end()), left.GetDevice());
        Operation::Run(Kernel::ct_binary, params, {&left, &right}, out, out.Numel(), 8);
        return out;
    }

    static Tensor Unary(const Tensor &input, int op, float first = 0.0f, float second = 0.0f) {
        Params params;
        params.n[0] = op;
        params.f[0] = first;
        params.f[1] = second;
        Tensor out = Operation::Make(input.ShapeVec(), input.GetDevice());
        Operation::Run(Kernel::ct_unary, params, {&input}, out, out.Numel(), 8);
        return out;
    }

    Tensor Tensor::operator+(const Tensor &other) const { return Binary(*this, other, 0); }
    Tensor Tensor::operator-(const Tensor &other) const { return Binary(*this, other, 1); }
    Tensor Tensor::operator*(const Tensor &other) const { return Binary(*this, other, 2); }
    Tensor Tensor::operator/(const Tensor &other) const { return Binary(*this, other, 3); }
    Tensor Tensor::operator*(float scalar) const { return Unary(*this, 0, scalar); }
    Tensor Tensor::operator+(float scalar) const { return Unary(*this, 1, scalar); }
    Tensor Tensor::operator-(float scalar) const { return Unary(*this, 1, -scalar); }
    Tensor Tensor::Exp() const { return Unary(*this, 2); }
    Tensor Tensor::Pow(float exponent) const { return Unary(*this, 3, exponent); }
    Tensor Tensor::Sigmoid() const { return Unary(*this, 4); }
    Tensor Tensor::Silu() const { return Unary(*this, 5); }
    Tensor Tensor::Clamp(float low, float high) const { return Unary(*this, 6, low, high); }

    Tensor Tensor::Sum(std::int64_t axis, bool keep_dim) const {
        const std::int64_t length = Size(axis), inner = Product(shape_, axis + 1, Dim());
        Shape shape = shape_;
        if (keep_dim) {
            shape[static_cast<std::size_t>(axis)] = 1;
        } else {
            shape.erase(shape.begin() + axis);
        }
        Params params;
        params.n[0] = static_cast<std::int32_t>(length);
        params.n[1] = static_cast<std::int32_t>(inner);
        Tensor out = Operation::Make(shape, device_);
        Operation::Run(Kernel::ct_sum, params, {this}, out, out.Numel(), length);
        return out;
    }

    Tensor Tensor::Softmax(std::int64_t axis) const {
        const std::int64_t length = Size(axis), inner = Product(shape_, axis + 1, Dim());
        Params params;
        params.n[0] = static_cast<std::int32_t>(length);
        params.n[1] = static_cast<std::int32_t>(inner);
        Tensor out = Operation::Make(shape_, device_);
        Operation::Run(Kernel::ct_softmax, params, {this}, out, length == 0 ? 0 : Numel() / length, 24 * length);
        return out;
    }

    // a[r * ar + k * ak] against b[c * bc + k * bk] into {rows, columns}, reported as `shape`.
    static Tensor Contract(
        const Tensor &a, std::int64_t ar, std::int64_t ak, const Tensor &b, std::int64_t bc, std::int64_t bk, std::int64_t rows, std::int64_t columns,
        std::int64_t terms, const Shape &shape, std::int64_t per = 0, std::int64_t a_step = 0, std::int64_t b_step = 0
    ) {
        Params params;
        std::int32_t at = 0;
        for (const std::int64_t value : {rows, columns, terms, ar, ak, bc, bk, per, a_step, b_step}) {
            params.n[at++] = static_cast<std::int32_t>(value);
        }
        Tensor out = Operation::Make(shape, a.GetDevice());
        Operation::Run(Kernel::ct_matmul, params, {&a, &b}, out, rows * ((columns + 15) / 16), terms * 32);
        return out;
    }

    Tensor Tensor::MatMul(const Tensor &other) const {
        Require(Dim() >= 2 && other.Dim() >= 2 && Size(Dim() - 1) == other.Size(other.Dim() - 2), "Ct: MatMul shapes do not agree");
        const std::int64_t terms = Size(Dim() - 1), columns = other.Size(other.Dim() - 1);
        // One matrix on the right serves every row; otherwise the two sides pair up batch by batch.
        const bool batched = Product(other.shape_, 0, other.Dim() - 2) != 1;
        Require(!batched || (Dim() == other.Dim() && std::equal(shape_.begin(), shape_.end() - 2, other.shape_.begin())), "Ct: MatMul batches differ");
        Shape shape = shape_;
        shape.back() = columns;
        const std::int64_t rows = Product(shape_, 0, Dim() - 1);
        if (!batched) {
            return Contract(*this, terms, 1, other, 1, columns, rows, columns, terms, shape);
        }
        const std::int64_t per = Size(Dim() - 2);
        return Contract(*this, terms, 1, other, 1, columns, rows, columns, terms, shape, per, per * terms, terms * columns);
    }

    Tensor Tensor::MatMulTransposed(const Tensor &other) const {
        Require(Dim() >= 1 && other.Dim() == 2 && Size(Dim() - 1) == other.Size(1), "Ct: MatMulTransposed shapes do not agree");
        const std::int64_t terms = other.Size(1), columns = other.Size(0);
        Shape shape = shape_;
        shape.back() = columns;
        return Contract(*this, terms, 1, other, terms, 1, Product(shape_, 0, Dim() - 1), columns, terms, shape);
    }

    Tensor Tensor::TransposedMatMul(const Tensor &other) const {
        Require(
            Dim() == 3 && other.Dim() == 3 && Size(0) == other.Size(0) && Size(1) == other.Size(1),
            "Ct: TransposedMatMul expects {b, k, m} and {b, k, n}"
        );
        const std::int64_t batch = Size(0), terms = Size(1), m = Size(2), columns = other.Size(2);
        return Contract(*this, 1, m, other, 1, columns, batch * m, columns, terms, {batch, m, columns}, m, terms * m, terms * columns);
    }

    Tensor Tensor::Linear(const Tensor &weight, const Tensor &bias) const {
        const Tensor out = MatMulTransposed(weight);
        return bias.Defined() ? out + bias : out;
    }

    Tensor Tensor::Linear(const Tensor &weight, const Tensor &bias, const Tensor &residual) const {
        const Tensor out = Linear(weight, bias);
        return residual.Defined() ? out + residual : out;
    }

    std::vector<Tensor> Tensor::LinearShared(const std::vector<Tensor> &weights) const {
        std::vector<Tensor> out;
        for (const Tensor &weight : weights) {
            out.push_back(MatMulTransposed(weight));
        }
        return out;
    }

    Tensor Tensor::SwiGLUMlp(const Tensor &up, const Tensor &down, const Tensor &residual) const {
        Require(Dim() >= 1 && down.Dim() == 2 && up.Dim() == 2 && up.Size(0) == 2 * down.Size(1), "Ct: SwiGLUMlp weights do not agree");
        const std::int64_t hidden = down.Size(1), rows = Product(shape_, 0, Dim() - 1);
        const Tensor raised = MatMulTransposed(up).Reshape({rows, 2 * hidden});
        Tensor gated;
        if (device_ == Device::Cpu) {
            gated = Operation::Make({rows, hidden}, device_);
            const float *from = raised.Data().data();
            float *to = gated.storage_->host.data();
            detail::RunCpuRows(static_cast<std::int32_t>(rows), 8 * hidden, [=](std::int32_t first, std::int32_t last) {
                for (std::int64_t row = first; row < last; ++row) {
                    const float *x = from + row * 2 * hidden;
                    for (std::int64_t at = 0; at < hidden; ++at) {
                        to[row * hidden + at] = x[at] / (1.0f + std::exp(-x[at])) * x[hidden + at];
                    }
                }
            });
        } else {
            gated = raised.Narrow(1, 0, hidden).Silu() * raised.Narrow(1, hidden, hidden);
        }
        Shape shape = shape_;
        shape.back() = down.Size(0);
        const Tensor out = gated.MatMulTransposed(down).Reshape(shape);
        return residual.Defined() ? out + residual : out;
    }

    static Tensor
    Normalize(const Tensor &input, const Tensor &weight, float eps, float offset, const Tensor &shift, const Tensor &table, const RowIndex *row_ids) {
        const std::int64_t columns = input.Size(input.Dim() - 1);
        Require(columns > 0 && weight.Numel() == columns && (!shift.Defined() || shift.Numel() == columns), "Ct: RmsNorm weight does not match the input");
        const std::int64_t rows = input.Numel() / columns;
        const Tensor none, &ids = row_ids != nullptr ? row_ids->ids_device : none;
        if (table.Defined()) {
            Require(
                row_ids != nullptr && table.Dim() == 2 && table.Size(1) == columns && row_ids->count == rows && row_ids->rows <= table.Size(0),
                "Ct: RmsNorm table does not match the input"
            );
        }
        Params params;
        params.n[0] = static_cast<std::int32_t>(columns);
        params.n[1] = shift.Defined();
        params.n[2] = table.Defined();
        params.f[0] = offset;
        params.f[1] = eps;
        Tensor out = Operation::Make(input.ShapeVec(), input.GetDevice());
        Operation::Run(Kernel::ct_rms_norm, params, {&input, &weight, &shift, &table, &ids}, out, rows, 4 * columns);
        return out;
    }

    Tensor Tensor::RmsNorm(const Tensor &weight, float eps, float offset) const { return Normalize(*this, weight, eps, offset, Tensor(), Tensor(), nullptr); }

    Tensor Tensor::RmsNorm(const Tensor &weight, float eps, float offset, const Tensor &residual) const {
        const Tensor out = Normalize(*this, weight, eps, offset, Tensor(), Tensor(), nullptr);
        return residual.Defined() ? out + residual : out;
    }

    Tensor Tensor::RmsNormShift(const Tensor &weight, float eps, const Tensor &shift, const Tensor &table, const RowIndex *row_ids, const Tensor &post) const {
        const Tensor out = Normalize(*this, weight, eps, 1.0f, shift, table, row_ids);
        if (!post.Defined()) {
            return out;
        }
        Require(Dim() == 2 && post.Numel() == Size(0), "Ct: RmsNorm needs one post scale per row");
        return out * post.Reshape({Size(0), 1});
    }

    Tensor Tensor::QuantizeRowsAbsMax(float limit) const {
        Require(Dim() == 2 && limit > 0.0f, "Ct: QuantizeRowsAbsMax expects a matrix");
        Params params;
        params.n[0] = static_cast<std::int32_t>(Size(1));
        params.f[0] = limit;
        Tensor out = Operation::Make(shape_, device_);
        Operation::Run(Kernel::ct_quantize_rows, params, {this}, out, Size(0), 4 * Size(1));
        return out;
    }

    Tensor Tensor::GatherRows(const RowIndex &index) const {
        Require(Dim() == 2 && index.rows <= Size(0), "Ct: GatherRows ids exceed the table");
        Params params;
        params.n[0] = static_cast<std::int32_t>(Size(1));
        Tensor out = Operation::Make({index.count, Size(1)}, device_);
        Operation::Run(Kernel::ct_gather, params, {this, &index.ids_device}, out, out.Numel(), 4);
        return out;
    }

    Tensor Tensor::GatherWeightedSum(const RowIndex &index, const Tensor &weights) const {
        Require(
            Dim() == 2 && index.rows <= Size(0) && weights.Dim() == 3 && weights.Size(1) > 0 && weights.Numel() == index.count,
            "Ct: GatherWeightedSum index and weights do not agree"
        );
        const std::int64_t terms = weights.Size(1);
        Params params;
        params.n[0] = static_cast<std::int32_t>(terms);
        params.n[1] = static_cast<std::int32_t>(Size(1));
        Tensor out = Operation::Make({index.count / terms, Size(1)}, device_);
        Operation::Run(Kernel::ct_gather_sum, params, {this, &index.ids_device, &weights}, out, out.Numel(), 4 * terms);
        return out;
    }

    static Tensor Turn(const Tensor &input, const Tensor &turn, std::int64_t per_token, std::int64_t tokens) {
        const std::int64_t width = input.Size(input.Dim() - 1);
        Require(width > 0 && width % 2 == 0, "Ct: rotation needs an even last axis");
        Params params;
        params.n[0] = static_cast<std::int32_t>(width);
        params.n[1] = static_cast<std::int32_t>(per_token);
        params.n[2] = static_cast<std::int32_t>(tokens);
        Tensor out = Operation::Make(input.ShapeVec(), input.GetDevice());
        Operation::Run(Kernel::ct_rotate, params, {&input, &turn}, out, input.Numel() / 2, 8);
        return out;
    }

    Tensor Tensor::RotatePairs(const Tensor &turn) const {
        Require(Dim() >= 1 && turn.shape_ == shape_, "Ct: RotatePairs turn does not match the input");
        return Turn(*this, turn, 0, 0);
    }

    Tensor Tensor::Rope(const Tensor &cos, const Tensor &sin) const {
        Require(
            Dim() == 4 && cos.Dim() == 4 && sin.shape_ == cos.shape_ && cos.Size(0) == 1 && cos.Size(2) == 1 && cos.Size(1) >= Size(1) &&
                cos.Size(3) * 2 == Size(3),
            "Ct: Rope expects {b, t, h, d} and {1, >= t, 1, d / 2} cos and sin"
        );
        return Turn(*this, Concat({cos.Narrow(1, 0, Size(1)), sin.Narrow(1, 0, Size(1))}, 3), Size(2), Size(1));
    }

    // `runs` is empty when query batch b attends key batch b.
    static Tensor Attend(
        const Tensor &query, const Tensor &key, const Tensor &value, const Tensor &mask, std::int64_t radius, float scale,
        const std::vector<std::pair<std::int64_t, std::int64_t>> &runs = {}
    ) {
        Require(
            query.Dim() == 4 && key.Dim() == 4 && key.ShapeVec() == value.ShapeVec() && key.Size(0) == (runs.empty() ? query.Size(0) : key.Size(0)) &&
                key.Size(2) == query.Size(2) && key.Size(3) == query.Size(3),
            "Ct: attention query, key and value do not agree"
        );
        const std::int64_t batch = query.Size(0), tokens = query.Size(1), heads = query.Size(2), width = query.Size(3), keys = key.Size(1);
        Require(width <= 128 && mask.Numel() == key.Size(0) * heads * keys, "Ct: attention head or mask size");
        Params params;
        std::int32_t at = 0;
        for (const std::int64_t value_at : {tokens, heads, width, keys, radius}) {
            params.n[at++] = static_cast<std::int32_t>(value_at);
        }
        params.f[0] = scale;
        // HIP and CUDA split many keys between threads: one block per row of {key batch, first query token, tokens <= 64}.
        Tensor blocks;
        const Device device = query.GetDevice();
        if ((device == Device::Hip || device == Device::Cuda) && radius < 0 && width == 32 && keys >= 256) {
            std::vector<float> table;
            std::int64_t first = 0;
            const auto cut = [&](std::int64_t from, std::int64_t count) {
                for (std::int64_t left = count; left > 0; left -= 64) {
                    const std::int64_t size = std::min<std::int64_t>(64, left);
                    table.insert(table.end(), {static_cast<float>(from), static_cast<float>(first), static_cast<float>(size)});
                    first += size;
                }
            };
            for (std::int64_t at = 0; runs.empty() && at < batch; ++at) {
                cut(at, tokens);
            }
            for (const auto &[from, count] : runs) {
                cut(from, count);
            }
            const auto many = static_cast<std::int64_t>(table.size()) / 3;
            params.n[5] = static_cast<std::int32_t>(many);
            blocks = Tensor::FromData({many, 3}, std::move(table), device);
        }
        Tensor out = Operation::Make(query.ShapeVec(), device);
        const std::int64_t reach = radius < 0 ? keys : std::min(keys, 2 * radius + 1);
        Operation::Run(Kernel::ct_attention, params, {&query, &key, &value, &mask, &blocks}, out, batch * tokens * heads, 4 * reach * width);
        return out;
    }

    Tensor Tensor::MaskedAttention(const Tensor &key, const Tensor &value, const Tensor &mask, float scale) const {
        return Attend(*this, key, value, mask, -1, scale);
    }

    Tensor Tensor::RunAttention(
        const Tensor &key, const Tensor &value, const Tensor &mask, const std::vector<std::pair<std::int64_t, std::int64_t>> &runs, float scale
    ) const {
        std::int64_t total = 0;
        for (const auto &[from, count] : runs) {
            Require(from >= 0 && from < key.Size(0) && count > 0, "Ct: attention run out of range");
            total += count;
        }
        Require(Dim() == 4 && Size(0) == 1 && total == Size(1), "Ct: attention runs do not cover the queries");
        if (key.Size(0) == 1) {
            return Attend(*this, key, value, mask, -1, scale);
        }
        if (device_ == Device::Hip || device_ == Device::Cuda) {
            if (Size(3) == 32 && key.Size(1) >= 256) {
                return Attend(*this, key, value, mask, -1, scale, runs);
            }
        }
        const Tensor masks = mask.Reshape({key.Size(0), mask.Numel() / key.Size(0)});
        std::vector<Tensor> read;
        std::int64_t first = 0;
        for (const auto &[from, count] : runs) {
            const Tensor own = Narrow(1, first, count);
            read.push_back(Attend(own, key.Narrow(0, from, 1), value.Narrow(0, from, 1), masks.Narrow(0, from, 1), -1, scale));
            first += count;
        }
        return Concat(read, 1);
    }

    Tensor Tensor::WindowAttention(const Tensor &key, const Tensor &value, const Tensor &mask, std::int64_t radius, float scale) const {
        Require(radius >= 0 && key.shape_ == shape_, "Ct: window attention is self attention");
        return Attend(*this, key, value, mask, radius, scale);
    }

    Tensor Tensor::SequenceConv(const Tensor &weight) const {
        Require(Dim() == 3 && weight.Dim() == 2 && weight.Size(0) == Size(2) && weight.Size(1) >= 1, "Ct: SequenceConv expects {b, t, c} and {c, taps}");
        Params params;
        params.n[0] = static_cast<std::int32_t>(Size(1));
        params.n[1] = static_cast<std::int32_t>(Size(2));
        params.n[2] = static_cast<std::int32_t>(weight.Size(1));
        Tensor out = Operation::Make(shape_, device_);
        Operation::Run(Kernel::ct_sequence_conv, params, {this, &weight}, out, Numel(), 4 * weight.Size(1));
        return out;
    }

    Tensor Tensor::BlendSum(const std::vector<Tensor> &streams, const Tensor &offsets) {
        const auto count = static_cast<std::int64_t>(streams.size());
        Require(count > 0 && offsets.Dim() == 2 && offsets.Size(0) == count, "Ct: BlendSum needs one offset row per stream");
        const Shape &shape = streams.front().shape_;
        const bool alike = std::all_of(streams.begin(), streams.end(), [&](const Tensor &part) { return part.shape_ == shape && part.device_ == Device::Cpu; });
        if (alike && offsets.device_ == Device::Cpu && shape.back() == offsets.Size(1)) {
            // The same products and sums as below, without a temporary per stream.
            const std::int64_t width = offsets.Size(1), rows = streams.front().Numel() / width;
            Tensor out = Operation::Make(shape, Device::Cpu);
            float *to = out.storage_->host.data();
            const float *offset = offsets.Data().data();
            std::vector<const float *> from;
            for (const Tensor &part : streams) {
                from.push_back(part.Data().data());
            }
            detail::RunCpuRows(static_cast<std::int32_t>(rows), 2 * count * width, [&](std::int32_t first, std::int32_t last) {
#pragma clang fp contract(off)
                for (std::int64_t row = first; row < last; ++row) {
                    float *__restrict sum = to + row * width;
                    for (std::size_t stream = 0; stream < from.size(); ++stream) {
                        const float *part = from[stream] + row * width, *scale = offset + static_cast<std::int64_t>(stream) * width;
                        for (std::int64_t at = 0; at < width; ++at) {
                            sum[at] = stream == 0 ? part[at] * (scale[at] + 1.0f) : sum[at] + part[at] * (scale[at] + 1.0f);
                        }
                    }
                }
            });
            return out;
        }
        Tensor out;
        for (std::int64_t at = 0; at < count; ++at) {
            const Tensor part = streams[static_cast<std::size_t>(at)] * (offsets.Narrow(0, at, 1) + 1.0f);
            out = out.Defined() ? out + part : part;
        }
        return out;
    }

    // Repeats of one cell must accumulate, which a parallel kernel would race on: they are summed on the host first.
    Tensor Tensor::AddAt(const Tensor &rows, const Tensor &cols, const Tensor &values) const {
        Require(Dim() == 2 && rows.Numel() == values.Numel() && cols.Numel() == values.Numel(), "Ct: AddAt sizes differ");
        std::map<std::pair<std::int64_t, std::int64_t>, float> cells;
        const std::vector<float> &row = rows.Data(), &col = cols.Data(), &value = values.Data();
        for (std::size_t at = 0; at < value.size(); ++at) {
            const auto r = static_cast<std::int64_t>(row[at]), c = static_cast<std::int64_t>(col[at]);
            Require(r >= 0 && r < Size(0) && c >= 0 && c < Size(1), "Ct: AddAt index out of range");
            cells[{r, c}] += value[at];
        }
        std::vector<float> at_row, at_col, sums;
        for (const auto &[cell, sum] : cells) {
            at_row.push_back(static_cast<float>(cell.first));
            at_col.push_back(static_cast<float>(cell.second));
            sums.push_back(sum);
        }
        const auto count = static_cast<std::int64_t>(sums.size());
        const Tensor row_ids = FromData({count}, std::move(at_row), device_), col_ids = FromData({count}, std::move(at_col), device_);
        const Tensor added = FromData({count}, std::move(sums), device_);
        Tensor out = Narrow(0, 0, Size(0));
        Params params;
        params.n[0] = static_cast<std::int32_t>(Size(1));
        Operation::Run(Kernel::ct_scatter_add, params, {this, &row_ids, &col_ids, &added}, out, count, 4);
        return out;
    }

    Tensor Tensor::TopK(std::int64_t count) const {
        Require(Dim() == 2 && count >= 1 && count <= 32 && count <= Size(1), "Ct: TopK takes 1 to 32 values of a matrix's rows");
        Params params;
        params.n[0] = static_cast<std::int32_t>(Size(1));
        params.n[1] = static_cast<std::int32_t>(count);
        Tensor out = Operation::Make({Size(0), 2 * count}, device_);
        Operation::Run(Kernel::ct_topk, params, {this}, out, Size(0), 2 * Size(1));
        return out;
    }

    RowIndex RowIndex::Prepare(const std::vector<std::int64_t> &indices, std::int64_t rows) {
        // Ids travel as floats, exact up to 2^24.
        Require(rows >= 0 && rows <= (1 << 24), "Ct: table too tall for a row index");
        RowIndex out;
        out.count = static_cast<std::int64_t>(indices.size());
        out.rows = rows;
        out.ids.reserve(indices.size());
        for (const std::int64_t id : indices) {
            Require(id >= 0 && id < rows, "Ct: row id out of range");
            out.ids.push_back(static_cast<float>(id));
        }
        return out;
    }

    void RowIndex::Upload(Device device) { ids_device = Tensor::FromData({count}, ids, device); }
} // namespace Ct
