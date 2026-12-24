#pragma once

#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <type_traits>
#include <utility>

namespace Dottik::Core {
    // Fixed-size worker pool. Submit() returns a std::future for the task's
    // result; tasks run on the pool's threads instead of a thread per call.
    //
    // The destructor stops accepting work, drains queued tasks, and joins the
    // workers. Wait on outstanding futures before destroying the pool.
    class TaskPool {
    public:
        // Zero (or std::thread::hardware_concurrency() == 0) selects a
        // hardware-derived size, clamped to at least one worker.
        explicit TaskPool(std::size_t threads = 0);
        ~TaskPool();

        TaskPool(const TaskPool &) = delete;
        TaskPool &operator=(const TaskPool &) = delete;
        TaskPool(TaskPool &&) = delete;
        TaskPool &operator=(TaskPool &&) = delete;

        [[nodiscard]] std::size_t size() const noexcept;

        template <typename F, typename... Args>
        auto Submit(F &&function, Args &&...args)
                -> std::future<std::invoke_result_t<F, Args...>> {
            using Result = std::invoke_result_t<F, Args...>;
            auto task = std::make_shared<std::packaged_task<Result()>>(
                    [function = std::forward<F>(function),
                     ... arguments = std::forward<Args>(args)]() mutable -> Result {
                        return std::invoke(std::move(function),
                                           std::move(arguments)...);
                    });
            std::future<Result> future = task->get_future();
            Enqueue([task]() mutable { (*task)(); });
            return future;
        }

    private:
        void Enqueue(std::function<void()> task);

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Shared process-wide pool for small background tasks. Callers that need
    // isolation should construct their own TaskPool.
    std::shared_ptr<TaskPool> SharedTaskPool();
} // namespace Dottik::Core
