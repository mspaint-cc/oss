//
// Created by Dottik on 13/12/2026.
//
#pragma once

#include <cstdio>

namespace Dottik::Core {
    // On a fatal signal, SEH exception, std::terminate or abort: report the cause (and the faulting
    // module offset on Windows) to stderr, flush every C stdio stream, then let the process die.
    // Call once, early in main; reserves stack so a stack overflow can still be reported.
    void InstallCrashHandler();

    // Writes the caller's stack as module+offset lines (Windows; elsewhere backtrace symbols), skipping `skip` frames.
    void PrintStack(std::FILE *out, int skip = 0);
} // namespace Dottik::Core
