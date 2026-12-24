#include "Core/TaskPool.hpp"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace Dottik::Core {
    struct TaskPool::Impl {
        explicit Impl(std::size_t threads) {
            if (threads == 0) {
                threads = std::max<std::size_t>(
                        1, std::thread::hardware_concurrency());
            }
            workers.reserve(threads);
            for (std::size_t index = 0; index < threads; ++index) {
                workers.emplace_back([this] { Run(); });
            }
        }

        ~Impl() { Shutdown(); }

        void Run() {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock lock(mutex);
                    condition.wait(lock, [this] {
                        return stopping || !tasks.empty();
                    });
                    if (tasks.empty()) {
                        if (stopping) {
                            return;
                        }
                        continue;
                    }
                    task = std::move(tasks.front());
                    tasks.pop_front();
                }
                try {
                    task();
                } catch (...) {
                    // A task's exception is delivered through its future.
                }
            }
        }

        void Enqueue(std::function<void()> task) {
            {
                std::lock_guard lock(mutex);
                if (stopping) {
                    throw std::runtime_error("TaskPool is stopping");
                }
                tasks.push_back(std::move(task));
            }
            condition.notify_one();
        }

        void Shutdown() {
            {
                std::lock_guard lock(mutex);
                stopping = true;
            }
            condition.notify_all();
            for (std::thread &worker : workers) {
                if (worker.joinable()) {
                    worker.join();
                }
            }
            workers.clear();
        }

        mutable std::mutex mutex;
        std::condition_variable condition;
        std::deque<std::function<void()>> tasks;
        std::vector<std::thread> workers;
        bool stopping = false;
    };

    TaskPool::TaskPool(std::size_t threads)
        : impl_(std::make_unique<Impl>(threads)) {}

    TaskPool::~TaskPool() = default;

    std::size_t TaskPool::size() const noexcept {
        return impl_->workers.size();
    }

    void TaskPool::Enqueue(std::function<void()> task) {
        impl_->Enqueue(std::move(task));
    }

    std::shared_ptr<TaskPool> SharedTaskPool() {
        static std::shared_ptr<TaskPool> pool = std::make_shared<TaskPool>();
        return pool;
    }
} // namespace Dottik::Core
