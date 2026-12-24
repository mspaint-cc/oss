#include <catch2/catch_test_macros.hpp>

#include "Core/Core.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <string>
#include <thread>
#include <vector>

TEST_CASE("GetEnv reads a set variable", "[core]") {
#ifdef _WIN32
    _putenv_s("OSS_CORE_TEST", "value");
#else
    setenv("OSS_CORE_TEST", "value", 1);
#endif
    REQUIRE(Dottik::Core::GetEnv("OSS_CORE_TEST") == "value");
}

TEST_CASE("GetEnv returns empty for a missing variable", "[core]") {
    REQUIRE(Dottik::Core::GetEnv("OSS_CORE_MISSING_VARIABLE").empty());
}

TEST_CASE("EventChannel delivers queued and pending events", "[core][async]") {
    using namespace std::chrono_literals;
    Dottik::Core::EventChannel<std::string> channel;

    REQUIRE(channel.Push("first"));
    REQUIRE(channel.size() == 1);
    REQUIRE(channel.TryNext().value() == "first");
    REQUIRE_FALSE(channel.TryNext().has_value());

    // A pending future is completed by the push, without a polling thread.
    std::future<std::optional<std::string>> pending = channel.Next();
    REQUIRE(channel.Push("second"));
    REQUIRE(pending.wait_for(1s) == std::future_status::ready);
    REQUIRE(pending.get().value() == "second");

    // A next() call with an event already queued resolves immediately.
    REQUIRE(channel.Push("third"));
    REQUIRE(channel.Next().get().value() == "third");
    REQUIRE(channel.empty());
}

TEST_CASE("EventChannel close wakes waiters and rejects pushes", "[core][async]") {
    using namespace std::chrono_literals;
    Dottik::Core::EventChannel<int> channel;

    std::future<std::optional<int>> pending = channel.Next();
    channel.Close();

    REQUIRE(pending.wait_for(1s) == std::future_status::ready);
    REQUIRE_FALSE(pending.get().has_value());
    REQUIRE(channel.closed());
    REQUIRE_FALSE(channel.Push(1));
    REQUIRE_FALSE(channel.Wait(10ms).has_value());
}

TEST_CASE("TaskPool runs tasks concurrently and reports results", "[core][async]") {
    using namespace std::chrono_literals;
    Dottik::Core::TaskPool pool(2);
    REQUIRE(pool.size() == 2);

    std::atomic<int> running = 0;
    std::atomic<int> peak = 0;
    std::vector<std::future<int>> futures;
    for (int index = 0; index < 4; ++index) {
        futures.push_back(pool.Submit([&running, &peak, index] {
            const int active = ++running;
            peak.store(std::max(peak.load(), active));
            std::this_thread::sleep_for(50ms);
            --running;
            return index * index;
        }));
    }

    for (int index = 0; index < 4; ++index) {
        REQUIRE(futures[static_cast<std::size_t>(index)].get() == index * index);
    }
    REQUIRE(peak.load() == 2);

    std::future<void> void_task = pool.Submit([] {});
    REQUIRE_NOTHROW(void_task.get());
}

TEST_CASE("Process reports when a child has exited", "[core]") {
#ifdef _WIN32
    Dottik::Core::Process process;
    process.Start("cmd.exe", {"/c", "exit", "0"});
#else
    Dottik::Core::Process process;
    process.Start("/bin/true", {});
#endif
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    REQUIRE_FALSE(process.Running());
}

TEST_CASE("RunProcess captures stdout and a zero exit code", "[core][process]") {
#ifdef _WIN32
    const Dottik::Core::ProcessResult result = Dottik::Core::RunProcess("cmd.exe", {"/c", "echo", "hello"});
#else
    const Dottik::Core::ProcessResult result = Dottik::Core::RunProcess("/bin/sh", {"-c", "printf hello"});
#endif
    REQUIRE(result.started);
    REQUIRE_FALSE(result.timed_out);
    REQUIRE_FALSE(result.crashed);
    REQUIRE(result.exit_code == 0);
    REQUIRE(result.standard_output.find("hello") != std::string::npos);
}

TEST_CASE("RunProcess captures stderr and the exit code", "[core][process]") {
#ifdef _WIN32
    const Dottik::Core::ProcessResult result =
            Dottik::Core::RunProcess("cmd.exe", {"/c", "echo oops 1>&2 & exit /b 7"});
#else
    const Dottik::Core::ProcessResult result =
            Dottik::Core::RunProcess("/bin/sh", {"-c", "echo oops 1>&2; exit 7"});
#endif
    REQUIRE(result.started);
    REQUIRE(result.exit_code == 7);
    REQUIRE(result.standard_error.find("oops") != std::string::npos);
}

TEST_CASE("RunProcess feeds standard input", "[core][process]") {
    Dottik::Core::ProcessOptions options;
    options.standard_input = "abc\n";
#ifdef _WIN32
    const Dottik::Core::ProcessResult result =
            Dottik::Core::RunProcess("cmd.exe", {"/c", "findstr", "/R", "."}, options);
#else
    const Dottik::Core::ProcessResult result = Dottik::Core::RunProcess("/bin/sh", {"-c", "cat"}, options);
#endif
    REQUIRE(result.started);
    REQUIRE(result.exit_code == 0);
    REQUIRE(result.standard_output.find("abc") != std::string::npos);
}

TEST_CASE("RunProcess kills a child that exceeds its deadline", "[core][process]") {
    using namespace std::chrono_literals;
    Dottik::Core::ProcessOptions options;
    options.timeout = 100ms;
#ifdef _WIN32
    const Dottik::Core::ProcessResult result =
            Dottik::Core::RunProcess("cmd.exe", {"/c", "ping", "-n", "4", "127.0.0.1"}, options);
#else
    const Dottik::Core::ProcessResult result =
            Dottik::Core::RunProcess("/bin/sh", {"-c", "sleep 2"}, options);
#endif
    REQUIRE(result.started);
    REQUIRE(result.timed_out);
}
