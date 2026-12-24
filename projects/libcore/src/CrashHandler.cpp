//
// Created by Dottik on 13/12/2026.
//
#include "Core/CrashHandler.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <initializer_list>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#if __has_include(<execinfo.h>)
#include <execinfo.h>
#endif
#endif

namespace Dottik::Core {
    void PrintStack(std::FILE *out, int skip) {
#ifdef _WIN32
        void *frames[32];
        const USHORT count = CaptureStackBackTrace(static_cast<DWORD>(skip + 1), 32, frames, nullptr);
        for (USHORT at = 0; at < count; ++at) {
            HMODULE owner = nullptr;
            GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               static_cast<LPCSTR>(frames[at]), &owner);
            char path[MAX_PATH] = "?";
            if (owner != nullptr) {
                GetModuleFileNameA(owner, path, MAX_PATH);
            }
            const char *name = path;
            for (const char *cursor = path; *cursor != '\0'; ++cursor) {
                name = *cursor == '\\' || *cursor == '/' ? cursor + 1 : name;
            }
            std::fprintf(out, "  #%u %s+0x%llX\n", at, name,
                         static_cast<unsigned long long>(static_cast<char *>(frames[at]) - reinterpret_cast<char *>(owner)));
        }
#elif __has_include(<execinfo.h>)
        void *frames[32];
        const int count = backtrace(frames, 32);
        std::fflush(out);
        if (count > skip + 1) {
            backtrace_symbols_fd(frames + skip + 1, count - skip - 1, fileno(out));
        }
#else
        (void) out;
        (void) skip;
#endif
    }

    static void FlushAll() {
#ifdef _WIN32
        _flushall();
#else
        std::fflush(nullptr);
#endif
    }

    static void OnSignal(int signal) {
        std::fprintf(stderr, "\nfatal: signal %d\n", signal);
        FlushAll();
        std::signal(signal, SIG_DFL);
        std::raise(signal);
    }

    static void OnTerminate() {
        const char *what = "no active exception";
        try {
            if (const std::exception_ptr current = std::current_exception()) {
                std::rethrow_exception(current);
            }
        } catch (const std::exception &error) {
            what = error.what();
        } catch (...) {
            what = "non-std exception";
        }
        std::fprintf(stderr, "\nfatal: std::terminate: %s\n", what);
        FlushAll();
        std::abort();
    }

#ifdef _WIN32
    static LONG WINAPI OnException(EXCEPTION_POINTERS *info) {
        const EXCEPTION_RECORD *record = info->ExceptionRecord;
        const void *address = record->ExceptionAddress;
        char module[MAX_PATH] = "?";
        HMODULE base = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               static_cast<LPCSTR>(address), &base)) {
            GetModuleFileNameA(base, module, MAX_PATH);
        }
        std::fprintf(stderr, "\nfatal: exception 0x%08lX at %p (%s+0x%llX)%s\n", record->ExceptionCode, address, module,
                     static_cast<unsigned long long>(static_cast<const char *>(address) - reinterpret_cast<const char *>(base)),
                     record->ExceptionCode == EXCEPTION_STACK_OVERFLOW ? " stack overflow" : "");
        PrintStack(stderr);
        FlushAll();
        return EXCEPTION_CONTINUE_SEARCH;
    }
#endif

    void InstallCrashHandler() {
        std::set_terminate(OnTerminate);
        for (const int code : std::initializer_list<int>{SIGSEGV, SIGFPE, SIGILL, SIGABRT}) {
            std::signal(code, OnSignal);
        }
#ifdef _WIN32
        ULONG reserve = 64 * 1024;
        SetThreadStackGuarantee(&reserve);
        SetUnhandledExceptionFilter(OnException);
#else
        static char alternate[64 * 1024];
        stack_t stack{};
        stack.ss_sp = alternate;
        stack.ss_size = sizeof(alternate);
        sigaltstack(&stack, nullptr);
        struct sigaction action{};
        action.sa_handler = OnSignal;
        action.sa_flags = SA_ONSTACK;
        for (const int code : std::initializer_list<int>{SIGSEGV, SIGBUS, SIGFPE, SIGILL}) {
            sigaction(code, &action, nullptr);
        }
#endif
    }
} // namespace Dottik::Core
