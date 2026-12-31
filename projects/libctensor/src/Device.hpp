//
// Created by Dottik on 24/12/2026.
//
#pragma once

#include <Ct/Tensor.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>

#define CT_KERNEL_LIST(X)                                                                                                                                      \
    X(ct_binary)                                                                                                                                               \
    X(ct_unary)                                                                                                                                                \
    X(ct_copy)                                                                                                                                                 \
    X(ct_gather)                                                                                                                                               \
    X(ct_gather_sum)                                                                                                                                           \
    X(ct_sum)                                                                                                                                                  \
    X(ct_softmax)                                                                                                                                              \
    X(ct_matmul)                                                                                                                                               \
    X(ct_rms_norm)                                                                                                                                             \
    X(ct_quantize_rows)                                                                                                                                        \
    X(ct_attention)                                                                                                                                            \
    X(ct_sequence_conv)                                                                                                                                        \
    X(ct_rotate)                                                                                                                                               \
    X(ct_topk)                                                                                                                                                 \
    X(ct_scatter_add)

namespace Ct::detail {
    enum class Kernel {
#define CT_ENUM(name) name,
        CT_KERNEL_LIST(CT_ENUM)
#undef CT_ENUM
            count
    };

    /// Passed by value to every kernel; the device preludes declare the same layout.
    struct Params {
        std::int32_t n[16] = {};
        float f[4] = {};
    };

    constexpr std::size_t kInputs = 5;
    using Inputs = std::array<const void *, kInputs>;

    class Gpu {
      public:
        virtual ~Gpu() = default;
        virtual void *Allocate(std::size_t bytes) = 0;
        virtual void Free(void *memory, std::size_t bytes) = 0;
        virtual void Upload(void *to, const void *from, std::size_t bytes) = 0;
        virtual void Download(void *to, const void *from, std::size_t bytes) = 0;
        /// Queues `items` work items of a kernel. Launches, uploads and downloads take effect in call order.
        virtual void Launch(Kernel kernel, const Params &params, const Inputs &inputs, void *out, std::int32_t items) = 0;
    };

    /// The backend of a GPU device; throws with the reason when its runtime or a device is missing.
    Gpu &BackendFor(Device device);
    Gpu &HipBackend();
    Gpu &CudaBackend();
    Gpu &MetalBackend();

    /// Runs `items` work items on the CPU; `cost` is a rough operation count per item, to decide on threading.
    void RunCpu(Kernel kernel, const Params &params, const Inputs &inputs, void *out, std::int32_t items, std::int64_t cost);

    /// Runs body(first, last) over [0, rows) on the CPU threads, for host loops that fuse several kernels.
    void RunCpuRows(std::int32_t rows, std::int64_t cost, const std::function<void(std::int32_t, std::int32_t)> &body);

    /// The text of Kernels.inl.
    const char *KernelSource();
} // namespace Ct::detail
