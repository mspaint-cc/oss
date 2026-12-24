#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace Dottik::Core {
    // Minimal cross-platform child process handle.
    //
    // Start() throws std::runtime_error when the executable cannot be launched.
    // The destructor terminates a still-running child. On POSIX the child is
    // placed in its own process group so helpers are terminated with it.
    class Process {
    public:
        Process() = default;
        ~Process();

        Process(Process &&other) noexcept;
        Process &operator=(Process &&other) noexcept;
        Process(const Process &) = delete;
        Process &operator=(const Process &) = delete;

        void Start(const std::string &executable, const std::vector<std::string> &arguments);
        bool Running();
        void Terminate();

    private:
        void MoveFrom(Process &other) noexcept;

#ifdef _WIN32
        void *process_ = nullptr;
        void *job_ = nullptr;
#else
        int pid_ = -1;
#endif
    };

    // One-shot child process with captured stdio and a deadline.
    //
    // Unlike Process, this helper is intentionally blocking: it writes optional
    // standard input, drains stdout/stderr while the child runs, and terminates
    // the whole process group/tree when the timeout expires. It never throws for
    // a failed launch; inspect `started` and `launch_error` instead.
    struct ProcessOptions {
        std::chrono::milliseconds timeout{30000};
        std::string working_directory;
        std::string standard_input;
        std::size_t output_limit = 16u * 1024u * 1024u;
        // Maximum committed memory for the child process, in bytes. Zero means
        // no explicit limit. Windows uses a job-object limit; POSIX uses
        // RLIMIT_AS in the child before exec.
        std::size_t max_memory_bytes = 0;
    };

    struct ProcessResult {
        bool started = false;
        bool timed_out = false;
        bool crashed = false;
        bool output_limit_exceeded = false;
        int64_t exit_code = -1;
        std::string standard_output;
        std::string standard_error;
        std::string launch_error;
    };

    ProcessResult RunProcess(const std::string &executable,
                             const std::vector<std::string> &arguments,
                             const ProcessOptions &options = {});
} // namespace Dottik::Core
