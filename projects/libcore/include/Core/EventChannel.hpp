#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <future>
#include <mutex>
#include <optional>
#include <utility>

namespace Dottik::Core {
    // Thread-safe single-consumer event channel.
    //
    // Producers call Push; one consumer drains events either with the blocking
    // Wait/TryNext helpers or with Next(), which returns a future that resolves
    // as soon as an event is available. Next() does not spawn a thread: Push
    // completes the oldest pending future directly.
    //
    // Close() wakes every pending future with std::nullopt. Events queued
    // before Close() are still delivered first.
    template <typename T>
    class EventChannel {
    public:
        EventChannel() = default;
        EventChannel(const EventChannel &) = delete;
        EventChannel &operator=(const EventChannel &) = delete;

        // Returns false when the channel is already closed.
        bool Push(T value) {
            std::optional<std::promise<std::optional<T>>> waiter;
            {
                std::lock_guard lock(mutex_);
                if (closed_) {
                    return false;
                }
                if (!waiters_.empty()) {
                    waiter.emplace(std::move(waiters_.front()));
                    waiters_.pop_front();
                } else {
                    events_.push_back(std::move(value));
                }
            }
            if (waiter) {
                waiter->set_value(std::move(value));
            }
            condition_.notify_all();
            return true;
        }

        std::optional<T> TryNext() {
            std::lock_guard lock(mutex_);
            return PopLocked();
        }

        // Blocks until an event arrives, the timeout expires, or the channel
        // closes. Returns std::nullopt in the latter two cases.
        std::optional<T> Wait(std::chrono::milliseconds timeout) {
            std::unique_lock lock(mutex_);
            condition_.wait_for(lock, timeout, [this] {
                return closed_ || !events_.empty();
            });
            return PopLocked();
        }

        std::future<std::optional<T>> Next() {
            std::promise<std::optional<T>> promise;
            std::future<std::optional<T>> future = promise.get_future();
            std::optional<T> ready;
            bool resolve_now = false;
            {
                std::lock_guard lock(mutex_);
                if (!events_.empty()) {
                    ready.emplace(std::move(events_.front()));
                    events_.pop_front();
                    resolve_now = true;
                } else if (closed_) {
                    resolve_now = true;
                } else {
                    waiters_.push_back(std::move(promise));
                }
            }
            if (resolve_now) {
                promise.set_value(std::move(ready));
            }
            return future;
        }

        void Close() {
            std::deque<std::promise<std::optional<T>>> waiters;
            {
                std::lock_guard lock(mutex_);
                if (closed_) {
                    return;
                }
                closed_ = true;
                waiters.swap(waiters_);
            }
            for (auto &waiter : waiters) {
                waiter.set_value(std::nullopt);
            }
            condition_.notify_all();
        }

        [[nodiscard]] bool closed() const {
            std::lock_guard lock(mutex_);
            return closed_;
        }

        [[nodiscard]] std::size_t size() const {
            std::lock_guard lock(mutex_);
            return events_.size();
        }

        [[nodiscard]] bool empty() const {
            std::lock_guard lock(mutex_);
            return events_.empty();
        }

        void Clear() {
            std::lock_guard lock(mutex_);
            events_.clear();
        }

    private:
        std::optional<T> PopLocked() {
            if (events_.empty()) {
                return std::nullopt;
            }
            T value = std::move(events_.front());
            events_.pop_front();
            return value;
        }

        mutable std::mutex mutex_;
        std::condition_variable condition_;
        std::deque<T> events_;
        std::deque<std::promise<std::optional<T>>> waiters_;
        bool closed_ = false;
    };
} // namespace Dottik::Core
