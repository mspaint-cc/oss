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

#if defined(__clang__)
// Kernels declare one signature for every kernel; most leave some inputs unused.
#pragma clang diagnostic ignored "-Wunused-parameter"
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
#define CT_KERNEL(name) static void name(CT_PARAMS p, CT_IN a, CT_IN b, CT_IN c, CT_IN d, CT_IN e, CT_OUT out, std::int32_t i)
#include "Kernels.inl"
#undef CT_KERNEL

    using Function = void (*)(const Params &, const float *, const float *, const float *, const float *, const float *, float *, std::int32_t);
    static constexpr Function kKernels[] = {
#define CT_ENTRY(name) name,
        CT_KERNEL_LIST(CT_ENTRY)
#undef CT_ENTRY
    };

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
        const Function function = kKernels[static_cast<std::size_t>(kernel)];
        const auto in = [&](std::size_t at) { return static_cast<const float *>(inputs[at]); };
        const auto body = [&](std::int32_t first, std::int32_t last) {
            for (std::int32_t item = first; item < last; ++item) {
                function(params, in(0), in(1), in(2), in(3), in(4), static_cast<float *>(out), item);
            }
        };
        // Waking the workers costs more than this much arithmetic.
        if (static_cast<std::int64_t>(items) * cost < (1 << 16)) {
            body(0, items);
        } else {
            Pool::Instance().Run(items, body);
        }
    }
} // namespace Ct::detail
