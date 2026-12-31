//
// Created by Dottik on 24/12/2026.
//
#include "Device.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_WIN32)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(__clang__)
// Kernels declare one signature for every kernel; most leave some inputs unused.
#pragma clang diagnostic ignored "-Wunused-parameter"
// The vector type only crosses inlined functions.
#pragma clang diagnostic ignored "-Wpsabi"
#define CT_REASSOCIATE _Pragma("clang fp reassociate(on)")
#else
#define CT_REASSOCIATE
#endif

namespace Ct::detail {
    using std::exp;
    using std::fabs;
    using std::fmax;
    using std::fmin;
    using std::pow;
    using std::rint;
    using std::sqrt;

#define CT_PARAMS const Params &
#define CT_IN const float *
#define CT_OUT float *

    using F8 = float __attribute__((vector_size(32)));
    using I8 = std::int32_t __attribute__((vector_size(32)));
    // Queries that share one packed set of keys; windows drift apart, so they take fewer.
    static constexpr int AttentionBlock(int radius) { return radius < 0 ? 48 : 12; }
    using Range = void (*)(const Params &, const float *, const float *, const float *, const float *, const float *, float *, std::int32_t, std::int32_t);

    namespace base {
#include "CpuKernels.inl"
    } // namespace base

#if defined(__x86_64__) || defined(_M_X64)
#pragma clang attribute push(__attribute__((target("avx2,fma,tune=haswell"))), apply_to = function)
    namespace avx2 {
#include "CpuKernels.inl"
    } // namespace avx2
#pragma clang attribute pop

    __attribute__((target("xsave"))) static bool HasAvx2() {
        int leaf1[4] = {}, leaf7[4] = {};
#if defined(_WIN32)
        __cpuidex(leaf1, 1, 0);
        __cpuidex(leaf7, 7, 0);
#else
        __cpuid_count(1, 0, leaf1[0], leaf1[1], leaf1[2], leaf1[3]);
        __cpuid_count(7, 0, leaf7[0], leaf7[1], leaf7[2], leaf7[3]);
#endif
        const bool fma = (leaf1[2] & (1 << 12)) != 0, osxsave = (leaf1[2] & (1 << 27)) != 0;
        return fma && osxsave && (leaf7[1] & (1 << 5)) != 0 && (_xgetbv(0) & 6) == 6;
    }
    static const Range *const kTable = HasAvx2() ? avx2::kRanges : base::kRanges;
#else
    static const Range *const kTable = base::kRanges;
#endif

    // Waking the workers costs more than this much arithmetic.
    static constexpr std::int64_t kInlineWork = 1 << 18;

    // Persistent workers; one job at a time, its caller working beside them.
    class Pool {
      public:
        static Pool &Instance() {
            static Pool pool;
            return pool;
        }

        void Run(std::int32_t items, const std::function<void(std::int32_t, std::int32_t)> &body) {
            const std::lock_guard job(job_);
            {
                const std::lock_guard lock(lock_);
                body_ = &body;
                items_ = items;
                chunk_ = std::max<std::int32_t>(1, items / static_cast<std::int32_t>(4 * (workers_.size() + 1)));
                next_ = 0;
                active_ = workers_.size();
                ++generation_;
            }
            wake_.notify_all();
            Drain();
            std::unique_lock lock(lock_);
            done_.wait(lock, [this] { return active_ == 0; });
        }

      private:
        Pool() {
            const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
            for (unsigned index = 1; index < threads; ++index) {
                workers_.emplace_back([this] { Work(); });
            }
        }

        ~Pool() {
            {
                const std::lock_guard lock(lock_);
                stop_ = true;
            }
            wake_.notify_all();
            for (std::thread &worker : workers_) {
                worker.join();
            }
        }

        void Drain() {
            for (std::int64_t first = next_.fetch_add(chunk_); first < items_; first = next_.fetch_add(chunk_)) {
                (*body_)(static_cast<std::int32_t>(first), static_cast<std::int32_t>(std::min<std::int64_t>(items_, first + chunk_)));
            }
        }

        void Work() {
            std::uint64_t seen = 0;
            for (;;) {
                {
                    std::unique_lock lock(lock_);
                    wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
                    if (stop_) {
                        return;
                    }
                    seen = generation_;
                }
                Drain();
                const std::lock_guard lock(lock_);
                if (--active_ == 0) {
                    done_.notify_one();
                }
            }
        }

        std::mutex job_, lock_;
        std::condition_variable wake_, done_;
        std::vector<std::thread> workers_;
        const std::function<void(std::int32_t, std::int32_t)> *body_ = nullptr;
        std::int32_t items_ = 0, chunk_ = 1;
        std::atomic<std::int64_t> next_{0};
        std::size_t active_ = 0;
        std::uint64_t generation_ = 0;
        bool stop_ = false;
    };

    void RunCpu(Kernel kernel, const Params &params, const Inputs &inputs, void *out, std::int32_t items, std::int64_t cost) {
        const Range range = kTable[static_cast<std::size_t>(kernel)];
        const std::int64_t work = static_cast<std::int64_t>(items) * cost;
        if (kernel == Kernel::ct_matmul) {
            const int per = params.n[7] > 0 ? params.n[7] : params.n[0];
            items = params.n[0] / std::max(1, per) * ((per + base::kMatRows - 1) / base::kMatRows) * ((params.n[1] + 15) / 16);
        } else if (kernel == Kernel::ct_attention) {
            const int block = AttentionBlock(params.n[4]);
            items = items / params.n[0] * ((params.n[0] + block - 1) / block);
        }
        const auto in = [&](std::size_t at) { return static_cast<const float *>(inputs[at]); };
        const auto body = [&](std::int32_t first, std::int32_t last) {
            range(params, in(0), in(1), in(2), in(3), in(4), static_cast<float *>(out), first, last);
        };
        if (work < kInlineWork) {
            body(0, items);
        } else {
            Pool::Instance().Run(items, body);
        }
    }

    void RunCpuRows(std::int32_t rows, std::int64_t cost, const std::function<void(std::int32_t, std::int32_t)> &body) {
        if (rows * cost < kInlineWork) {
            body(0, rows);
        } else {
            Pool::Instance().Run(rows, body);
        }
    }
} // namespace Ct::detail
