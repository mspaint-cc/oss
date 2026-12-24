#include "Core/Process.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace Dottik::Core {
    namespace {
        void AppendLimited(std::string &output, const char *data, std::size_t size, std::size_t limit,
                           bool &exceeded) {
            const std::size_t available = output.size() < limit ? limit - output.size() : 0;
            const std::size_t copied = std::min(size, available);
            output.append(data, copied);
            if (copied != size) {
                exceeded = true;
            }
        }
    } // namespace

#ifdef _WIN32
    namespace {
        std::wstring Widen(const std::string &text) {
            if (text.empty()) {
                return {};
            }
            const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
            if (size <= 0) {
                throw std::runtime_error("Could not convert a process argument to UTF-16");
            }
            std::wstring result(static_cast<size_t>(size), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), size);
            return result;
        }

        std::wstring QuoteWindowsArg(const std::wstring &arg) {
            if (arg.empty()) {
                return L"\"\"";
            }
            if (arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
                return arg;
            }

            std::wstring result = L"\"";
            for (auto it = arg.begin();; ++it) {
                size_t backslashes = 0;
                while (it != arg.end() && *it == L'\\') {
                    ++it;
                    ++backslashes;
                }
                if (it == arg.end()) {
                    result.append(backslashes * 2, L'\\');
                    break;
                }
                if (*it == L'"') {
                    result.append(backslashes * 2 + 1, L'\\');
                } else {
                    result.append(backslashes, L'\\');
                }
                result.push_back(*it);
            }
            result.push_back(L'"');
            return result;
        }

        struct PipePair {
            HANDLE read = nullptr;
            HANDLE write = nullptr;
        };

        bool MakePipe(PipePair &pipe) {
            SECURITY_ATTRIBUTES attributes{};
            attributes.nLength = sizeof(attributes);
            attributes.bInheritHandle = TRUE;
            return CreatePipe(&pipe.read, &pipe.write, &attributes, 1u << 20) != 0;
        }

        void CloseIfValid(HANDLE &handle) {
            if (handle != nullptr) {
                CloseHandle(handle);
                handle = nullptr;
            }
        }

        void DrainPipe(HANDLE pipe, std::string &output, std::size_t limit, bool &exceeded) {
            for (;;) {
                DWORD available = 0;
                if (PeekNamedPipe(pipe, nullptr, 0, nullptr, &available, nullptr) == 0 || available == 0) {
                    return;
                }

                char buffer[8192];
                const DWORD request = std::min<DWORD>(available, static_cast<DWORD>(sizeof(buffer)));
                DWORD read = 0;
                if (ReadFile(pipe, buffer, request, &read, nullptr) == 0 || read == 0) {
                    return;
                }
                AppendLimited(output, buffer, read, limit, exceeded);
            }
        }
    } // namespace
#else
    namespace {
        // Close-on-exec status pipe: EOF means exec succeeded, otherwise the child sent errno.
        [[noreturn]] void ReportLaunchFailure(int statusWrite) {
            const int error = errno;
            while (write(statusWrite, &error, sizeof(error)) < 0 && errno == EINTR) {
            }
            _exit(127);
        }

        int WaitForLaunch(int statusRead) {
            int error = 0;
            ssize_t size = 0;
            do {
                size = read(statusRead, &error, sizeof(error));
            } while (size < 0 && errno == EINTR);
            close(statusRead);
            return size == static_cast<ssize_t>(sizeof(error)) ? error : 0;
        }
    } // namespace
#endif

    Process::~Process() { Terminate(); }

    Process::Process(Process &&other) noexcept { MoveFrom(other); }

    Process &Process::operator=(Process &&other) noexcept {
        if (this != &other) {
            Terminate();
            MoveFrom(other);
        }
        return *this;
    }

    void Process::Start(const std::string &executable, const std::vector<std::string> &arguments) {
        Terminate();
#ifdef _WIN32
        std::wstring command = QuoteWindowsArg(Widen(executable));
        for (const std::string &argument : arguments) {
            command += L' ';
            command += QuoteWindowsArg(Widen(argument));
        }

        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION process{};
        std::vector<wchar_t> buffer(command.begin(), command.end());
        buffer.push_back(L'\0');

        if (CreateProcessW(nullptr, buffer.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW | CREATE_SUSPENDED,
                           nullptr, nullptr, &startup, &process) == 0) {
            throw std::runtime_error("Could not start process: " + executable);
        }

        process_ = process.hProcess;

        // Put the child in a kill-on-close job. Chrome-style process trees
        // spawn renderer children; terminating only the launcher leaves them
        // behind, and a forced test-process exit still closes this handle.
        // The child starts suspended so nothing it spawns escapes the job.
        HANDLE job = CreateJobObjectW(nullptr, nullptr);
        if (job != nullptr) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if (SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits,
                                        sizeof(limits)) == 0 ||
                AssignProcessToJobObject(job, process_) == 0) {
                CloseHandle(job);
            } else {
                job_ = job;
            }
        }
        ResumeThread(process.hThread);
        CloseHandle(process.hThread);
#else
        // Built before fork: allocating in the child of a threaded process can deadlock.
        std::vector<char *> argv;
        argv.push_back(const_cast<char *>(executable.c_str()));
        for (const std::string &argument : arguments) {
            argv.push_back(const_cast<char *>(argument.c_str()));
        }
        argv.push_back(nullptr);

        int status[2] = {-1, -1};
        if (pipe(status) != 0) {
            throw std::runtime_error("Could not create process pipes");
        }
        fcntl(status[0], F_SETFD, FD_CLOEXEC);
        fcntl(status[1], F_SETFD, FD_CLOEXEC);

        const pid_t pid = fork();
        if (pid < 0) {
            close(status[0]);
            close(status[1]);
            throw std::runtime_error("Could not fork process");
        }
        if (pid == 0) {
            close(status[0]);
            setsid();
            const int nullFile = open("/dev/null", O_RDWR);
            if (nullFile >= 0) {
                dup2(nullFile, STDIN_FILENO);
                dup2(nullFile, STDOUT_FILENO);
                dup2(nullFile, STDERR_FILENO);
                if (nullFile > STDERR_FILENO) {
                    close(nullFile);
                }
            }

            execvp(executable.c_str(), argv.data());
            ReportLaunchFailure(status[1]);
        }
        close(status[1]);
        if (WaitForLaunch(status[0]) != 0) {
            int ignored = 0;
            waitpid(pid, &ignored, 0);
            throw std::runtime_error("Could not start process: " + executable);
        }
        pid_ = pid;
#endif
    }

    bool Process::Running() {
#ifdef _WIN32
        if (process_ == nullptr) {
            return false;
        }
        if (WaitForSingleObject(process_, 0) == WAIT_TIMEOUT) {
            return true;
        }
        CloseHandle(process_);
        process_ = nullptr;
        return false;
#else
        if (pid_ <= 0) {
            return false;
        }
        int status = 0;
        const pid_t result = waitpid(pid_, &status, WNOHANG);
        if (result == 0) {
            return true;
        }
        pid_ = -1;
        return false;
#endif
    }

    void Process::Terminate() {
#ifdef _WIN32
        if (job_ != nullptr) {
            TerminateJobObject(job_, 1);
            CloseHandle(job_);
            job_ = nullptr;
        }
        if (process_ != nullptr) {
            TerminateProcess(process_, 1);
            WaitForSingleObject(process_, 5000);
            CloseHandle(process_);
            process_ = nullptr;
        }
#else
        if (pid_ > 0) {
            if (kill(-pid_, SIGTERM) != 0) {
                kill(pid_, SIGTERM);
            }
            for (int attempt = 0; attempt < 500; ++attempt) {
                int status = 0;
                if (waitpid(pid_, &status, WNOHANG) == pid_) {
                    pid_ = -1;
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            kill(-pid_, SIGKILL);
            kill(pid_, SIGKILL);
            int status = 0;
            waitpid(pid_, &status, 0);
            pid_ = -1;
        }
#endif
    }

    void Process::MoveFrom(Process &other) noexcept {
#ifdef _WIN32
        process_ = other.process_;
        other.process_ = nullptr;
        job_ = other.job_;
        other.job_ = nullptr;
#else
        pid_ = other.pid_;
        other.pid_ = -1;
#endif
    }

    ProcessResult RunProcess(const std::string &executable, const std::vector<std::string> &arguments,
                             const ProcessOptions &options) {
        ProcessResult result;
        if (executable.empty()) {
            result.launch_error = "Empty executable path";
            return result;
        }

        const auto timeout =
                options.timeout.count() > 0 ? options.timeout : std::chrono::milliseconds(1);
        const auto deadline = std::chrono::steady_clock::now() + timeout;

#ifdef _WIN32
        PipePair standardInput;
        PipePair standardOutput;
        PipePair standardError;

        if (!MakePipe(standardInput) || !MakePipe(standardOutput) || !MakePipe(standardError)) {
            CloseIfValid(standardInput.read);
            CloseIfValid(standardInput.write);
            CloseIfValid(standardOutput.read);
            CloseIfValid(standardOutput.write);
            CloseIfValid(standardError.read);
            CloseIfValid(standardError.write);
            result.launch_error = "Could not create process pipes";
            return result;
        }

        // Only the child ends are inherited. The parent keeps the opposite ends.
        SetHandleInformation(standardInput.write, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(standardOutput.read, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(standardError.read, HANDLE_FLAG_INHERIT, 0);

        std::wstring command = QuoteWindowsArg(Widen(executable));
        for (const std::string &argument : arguments) {
            command += L' ';
            command += QuoteWindowsArg(Widen(argument));
        }

        std::vector<wchar_t> commandBuffer(command.begin(), command.end());
        commandBuffer.push_back(L'\0');

        std::wstring workingDirectory;
        const wchar_t *workingDirectoryPointer = nullptr;
        if (!options.working_directory.empty()) {
            workingDirectory = Widen(options.working_directory);
            workingDirectoryPointer = workingDirectory.c_str();
        }

        // Only these three handles may be inherited; without the list, concurrent
        // RunProcess calls leak each other's pipe ends and never see EOF.
        HANDLE inherited[3] = {standardInput.read, standardOutput.write, standardError.write};
        SIZE_T attributeSize = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &attributeSize);
        std::vector<unsigned char> attributeBuffer(attributeSize);
        auto *attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributeBuffer.data());
        bool attributesReady = InitializeProcThreadAttributeList(attributes, 1, 0, &attributeSize) != 0;
        if (attributesReady && UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                                         sizeof(inherited), nullptr, nullptr) == 0) {
            DeleteProcThreadAttributeList(attributes);
            attributesReady = false;
        }

        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = standardInput.read;
        startup.StartupInfo.hStdOutput = standardOutput.write;
        startup.StartupInfo.hStdError = standardError.write;
        startup.lpAttributeList = attributes;

        PROCESS_INFORMATION process{};
        const BOOL created =
                attributesReady &&
                CreateProcessW(nullptr, commandBuffer.data(), nullptr, nullptr, TRUE,
                               CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                               workingDirectoryPointer, &startup.StartupInfo, &process);
        const DWORD error = GetLastError();
        if (attributesReady) {
            DeleteProcThreadAttributeList(attributes);
        }
        if (created == 0) {
            result.launch_error = "Could not start process: " + executable + " (error " + std::to_string(error) + ")";
            CloseIfValid(standardInput.read);
            CloseIfValid(standardInput.write);
            CloseIfValid(standardOutput.read);
            CloseIfValid(standardOutput.write);
            CloseIfValid(standardError.read);
            CloseIfValid(standardError.write);
            return result;
        }

        result.started = true;
        CloseIfValid(standardInput.read);
        CloseIfValid(standardOutput.write);
        CloseIfValid(standardError.write);

        HANDLE job = CreateJobObjectW(nullptr, nullptr);
        if (job != nullptr) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if (options.max_memory_bytes > 0) {
                limits.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
                limits.ProcessMemoryLimit = options.max_memory_bytes;
            }
            if (SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)) == 0 ||
                AssignProcessToJobObject(job, process.hProcess) == 0) {
                CloseHandle(job);
                job = nullptr;
            }
        }
        ResumeThread(process.hThread);
        CloseHandle(process.hThread);

        HANDLE inputWrite = standardInput.write;
        standardInput.write = nullptr;
        std::thread writer;
        if (!options.standard_input.empty()) {
            writer = std::thread([inputWrite, input = options.standard_input]() mutable {
                std::size_t offset = 0;
                while (offset < input.size()) {
                    const DWORD request = static_cast<DWORD>(std::min<std::size_t>(input.size() - offset, 64 * 1024));
                    DWORD written = 0;
                    if (WriteFile(inputWrite, input.data() + offset, request, &written, nullptr) == 0 ||
                        written == 0) {
                        break;
                    }
                    offset += written;
                }
                CloseHandle(inputWrite);
            });
        } else {
            CloseIfValid(inputWrite);
        }

        bool exited = false;
        while (!exited) {
            if (WaitForSingleObject(process.hProcess, 10) == WAIT_OBJECT_0) {
                exited = true;
            }

            DrainPipe(standardOutput.read, result.standard_output, options.output_limit,
                      result.output_limit_exceeded);
            DrainPipe(standardError.read, result.standard_error, options.output_limit,
                      result.output_limit_exceeded);

            if (!exited && std::chrono::steady_clock::now() >= deadline) {
                result.timed_out = true;
                if (job != nullptr) {
                    TerminateJobObject(job, 1);
                } else {
                    TerminateProcess(process.hProcess, 1);
                }
                WaitForSingleObject(process.hProcess, 5000);
                DrainPipe(standardOutput.read, result.standard_output, options.output_limit,
                          result.output_limit_exceeded);
                DrainPipe(standardError.read, result.standard_error, options.output_limit,
                          result.output_limit_exceeded);
                exited = true;
            }
        }

        DWORD exitCode = 0;
        if (GetExitCodeProcess(process.hProcess, &exitCode) != 0) {
            result.exit_code = static_cast<int64_t>(exitCode);
            result.crashed = (exitCode & 0xC0000000u) == 0xC0000000u || exitCode == 0x80000003u;
        }

        if (writer.joinable()) {
            writer.join();
        }

        CloseIfValid(standardOutput.read);
        CloseIfValid(standardError.read);
        CloseIfValid(standardInput.write);
        if (job != nullptr) {
            CloseHandle(job);
        }
        CloseHandle(process.hProcess);
#else
        int inputPipe[2] = {-1, -1};
        int outputPipe[2] = {-1, -1};
        int errorPipe[2] = {-1, -1};

        const auto closePipe = [](int pipe[2]) {
            if (pipe[0] >= 0) {
                close(pipe[0]);
                pipe[0] = -1;
            }
            if (pipe[1] >= 0) {
                close(pipe[1]);
                pipe[1] = -1;
            }
        };

        int statusPipe[2] = {-1, -1};
        if (pipe(inputPipe) != 0 || pipe(outputPipe) != 0 || pipe(errorPipe) != 0 || pipe(statusPipe) != 0) {
            closePipe(inputPipe);
            closePipe(outputPipe);
            closePipe(errorPipe);
            closePipe(statusPipe);
            result.launch_error = "Could not create process pipes";
            return result;
        }
        // dup2 clears FD_CLOEXEC on the child's stdio copies; every other copy
        // must not leak into this or concurrently spawned children.
        for (const int descriptor : {inputPipe[0], inputPipe[1], outputPipe[0], outputPipe[1], errorPipe[0],
                                     errorPipe[1], statusPipe[0], statusPipe[1]}) {
            fcntl(descriptor, F_SETFD, FD_CLOEXEC);
        }

        std::vector<char *> argv;
        argv.push_back(const_cast<char *>(executable.c_str()));
        for (const std::string &argument : arguments) {
            argv.push_back(const_cast<char *>(argument.c_str()));
        }
        argv.push_back(nullptr);

        const pid_t pid = fork();
        if (pid < 0) {
            closePipe(inputPipe);
            closePipe(outputPipe);
            closePipe(errorPipe);
            closePipe(statusPipe);
            result.launch_error = "Could not fork process";
            return result;
        }

        if (pid == 0) {
            setsid();
            dup2(inputPipe[0], STDIN_FILENO);
            dup2(outputPipe[1], STDOUT_FILENO);
            dup2(errorPipe[1], STDERR_FILENO);
            closePipe(inputPipe);
            closePipe(outputPipe);
            closePipe(errorPipe);
            close(statusPipe[0]);

            if (!options.working_directory.empty() && chdir(options.working_directory.c_str()) != 0) {
                ReportLaunchFailure(statusPipe[1]);
            }

            if (options.max_memory_bytes > 0) {
                rlimit limit{};
                limit.rlim_cur = static_cast<rlim_t>(options.max_memory_bytes);
                limit.rlim_max = static_cast<rlim_t>(options.max_memory_bytes);
                setrlimit(RLIMIT_AS, &limit);
            }

            execvp(executable.c_str(), argv.data());
            ReportLaunchFailure(statusPipe[1]);
        }

        close(statusPipe[1]);
        if (const int error = WaitForLaunch(statusPipe[0]); error != 0) {
            int ignored = 0;
            waitpid(pid, &ignored, 0);
            closePipe(inputPipe);
            closePipe(outputPipe);
            closePipe(errorPipe);
            result.launch_error = "Could not start process: " + executable + " (error " + std::to_string(error) + ")";
            return result;
        }

        result.started = true;
        close(inputPipe[0]);
        inputPipe[0] = -1;
        close(outputPipe[1]);
        outputPipe[1] = -1;
        close(errorPipe[1]);
        errorPipe[1] = -1;

        const auto makeNonBlocking = [](int descriptor) {
            const int flags = fcntl(descriptor, F_GETFL, 0);
            if (flags >= 0) {
                fcntl(descriptor, F_SETFL, flags | O_NONBLOCK);
            }
        };
        makeNonBlocking(outputPipe[0]);
        makeNonBlocking(errorPipe[0]);

        const auto drain = [](int descriptor, std::string &output, std::size_t limit, bool &exceeded) {
            char buffer[8192];
            for (;;) {
                const ssize_t readSize = read(descriptor, buffer, sizeof(buffer));
                if (readSize > 0) {
                    AppendLimited(output, buffer, static_cast<std::size_t>(readSize), limit, exceeded);
                    continue;
                }
                if (readSize == 0) {
                    return;
                }
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    return;
                }
                return;
            }
        };

        // A child that exits without draining stdin would otherwise deliver
        // SIGPIPE to the writer thread and take down the whole harness.
        std::signal(SIGPIPE, SIG_IGN);

        const int inputWrite = inputPipe[1];
        inputPipe[1] = -1;
        std::thread writer;
        if (!options.standard_input.empty()) {
            writer = std::thread([inputWrite, input = options.standard_input]() mutable {
                std::size_t offset = 0;
                while (offset < input.size()) {
                    const ssize_t written = write(inputWrite, input.data() + offset, input.size() - offset);
                    if (written <= 0) {
                        break;
                    }
                    offset += static_cast<std::size_t>(written);
                }
                close(inputWrite);
            });
        } else {
            close(inputWrite);
        }

        int status = 0;
        bool exited = false;
        bool reaped = false;
        while (!exited) {
            const pid_t waitResult = waitpid(pid, &status, WNOHANG);
            if (waitResult == pid) {
                exited = true;
                reaped = true;
            } else if (waitResult < 0 && errno == ECHILD) {
                exited = true;
            }

            if (!exited) {
                pollfd descriptors[2] = {{outputPipe[0], POLLIN, 0}, {errorPipe[0], POLLIN, 0}};
                poll(descriptors, 2, 10);
            }

            drain(outputPipe[0], result.standard_output, options.output_limit, result.output_limit_exceeded);
            drain(errorPipe[0], result.standard_error, options.output_limit, result.output_limit_exceeded);

            if (!exited && std::chrono::steady_clock::now() >= deadline) {
                result.timed_out = true;
                kill(-pid, SIGKILL);
                kill(pid, SIGKILL);
                if (!reaped) {
                    waitpid(pid, &status, 0);
                    reaped = true;
                }
                drain(outputPipe[0], result.standard_output, options.output_limit,
                      result.output_limit_exceeded);
                drain(errorPipe[0], result.standard_error, options.output_limit,
                      result.output_limit_exceeded);
                exited = true;
            }
        }

        if (!reaped) {
            waitpid(pid, &status, 0);
        }

        if (writer.joinable()) {
            writer.join();
        }

        if (WIFEXITED(status)) {
            result.exit_code = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            result.exit_code = 128 + WTERMSIG(status);
            result.crashed = true;
        }

        if (outputPipe[0] >= 0) {
            close(outputPipe[0]);
        }
        if (errorPipe[0] >= 0) {
            close(errorPipe[0]);
        }
#endif
        return result;
    }
} // namespace Dottik::Core
