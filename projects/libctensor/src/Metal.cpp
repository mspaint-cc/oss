//
// Created by Dottik on 24/12/2026.
//
// Metal and libobjc are opened at run time and every Objective-C call goes through objc_msgSend, so no Apple SDK symbol
// is linked.
#include "Device.hpp"

#include <stdexcept>

#ifdef __APPLE__
#include <dlfcn.h>

#include <cstring>
#include <string>

namespace Ct::detail {
    static constexpr const char *kPrelude = R"CT(
#include <metal_stdlib>
using namespace metal;
struct Params { int n[16]; float f[4]; };
#define CT_REASSOCIATE
#define CT_ARGS device const float* a, device const float* b, device const float* c, device const float* d, \
    device const float* e, device float* out
#define CT_KERNEL(name)                                                                    \
    static void name##_body(constant Params& p, CT_ARGS, int i);                            \
    kernel void name(constant Params& p [[buffer(0)]], device const float* a [[buffer(1)]], \
        device const float* b [[buffer(2)]], device const float* c [[buffer(3)]],           \
        device const float* d [[buffer(4)]], device const float* e [[buffer(5)]],           \
        device float* out [[buffer(6)]], uint i [[thread_position_in_grid]]) {              \
        name##_body(p, a, b, c, d, e, out, int(i));                                         \
    }                                                                                      \
    static void name##_body(constant Params& p, CT_ARGS, int i)
)CT";

    using Id = void *;

    struct Size3 {
        unsigned long width, height, depth;
    };

    class Metal final : public Gpu {
      public:
        Metal() {
            void *objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_NOW | RTLD_GLOBAL);
            void *framework = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW | RTLD_GLOBAL);
            if (objc == nullptr || framework == nullptr) {
                throw std::runtime_error("Metal is not available");
            }
            get_class_ = reinterpret_cast<Id (*)(const char *)>(dlsym(objc, "objc_getClass"));
            select_ = reinterpret_cast<Id (*)(const char *)>(dlsym(objc, "sel_registerName"));
            send_ = dlsym(objc, "objc_msgSend");
            push_ = reinterpret_cast<void *(*)()>(dlsym(objc, "objc_autoreleasePoolPush"));
            pop_ = reinterpret_cast<void (*)(void *)>(dlsym(objc, "objc_autoreleasePoolPop"));
            const auto create = reinterpret_cast<Id (*)()>(dlsym(framework, "MTLCreateSystemDefaultDevice"));
            device_ = create != nullptr ? create() : nullptr;
            if (device_ == nullptr) {
                throw std::runtime_error("no Metal device");
            }
            queue_ = Send<Id>(device_, "newCommandQueue");
            const Pool pool(*this);
            const std::string source = std::string(kPrelude) + KernelSource();
            Id error = nullptr;
            const Id library = Send<Id>(device_, "newLibraryWithSource:options:error:", String(source.c_str()), Id{nullptr}, &error);
            if (library == nullptr) {
                throw std::runtime_error("Metal kernels failed to compile: " + Describe(error));
            }
#define CT_PIPELINE(name)                                                                                                                                      \
    {                                                                                                                                                          \
        const Id function = Send<Id>(library, "newFunctionWithName:", String(#name));                                                                          \
        pipelines_[static_cast<std::size_t>(Kernel::name)] = Send<Id>(device_, "newComputePipelineStateWithFunction:error:", function, &error);                \
        if (pipelines_[static_cast<std::size_t>(Kernel::name)] == nullptr) {                                                                                   \
            throw std::runtime_error("Metal pipeline " #name " failed: " + Describe(error));                                                                   \
        }                                                                                                                                                      \
    }
            CT_KERNEL_LIST(CT_PIPELINE)
#undef CT_PIPELINE
        }

        // Tensors hold the MTLBuffer itself; unified memory lets the host copy through its contents.
        void *Allocate(std::size_t bytes) override {
            const Id buffer = Send<Id>(device_, "newBufferWithLength:options:", static_cast<unsigned long>(bytes), 0ul);
            if (buffer == nullptr) {
                throw std::runtime_error("Metal buffer allocation failed");
            }
            return buffer;
        }

        // Command buffers retain what they bind, so releasing a buffer still in flight is safe.
        void Free(void *memory, std::size_t) override { Send<void>(memory, "release"); }

        void Upload(void *to, const void *from, std::size_t bytes) override {
            Wait();
            std::memcpy(Send<void *>(to, "contents"), from, bytes);
        }

        void Download(void *to, const void *from, std::size_t bytes) override {
            Wait();
            std::memcpy(to, Send<void *>(const_cast<void *>(from), "contents"), bytes);
        }

        void Launch(Kernel kernel, const Params &params, const Inputs &inputs, void *out, std::int32_t items) override {
            const Pool pool(*this);
            const Id pipeline = pipelines_[static_cast<std::size_t>(kernel)];
            const Id commands = Send<Id>(queue_, "commandBuffer");
            const Id encoder = Send<Id>(commands, "computeCommandEncoder");
            Send<void>(encoder, "setComputePipelineState:", pipeline);
            Send<void>(encoder, "setBytes:length:atIndex:", static_cast<const void *>(&params), static_cast<unsigned long>(sizeof(params)), 0ul);
            for (std::size_t at = 0; at < kInputs; ++at) {
                Send<void>(encoder, "setBuffer:offset:atIndex:", const_cast<void *>(inputs[at]), 0ul, static_cast<unsigned long>(at + 1));
            }
            Send<void>(encoder, "setBuffer:offset:atIndex:", out, 0ul, static_cast<unsigned long>(kInputs + 1));
            const auto limit = Send<unsigned long>(pipeline, "maxTotalThreadsPerThreadgroup");
            Send<void>(encoder, "dispatchThreads:threadsPerThreadgroup:", Size3{static_cast<unsigned long>(items), 1, 1}, Size3{limit < 64 ? limit : 64, 1, 1});
            Send<void>(encoder, "endEncoding");
            Send<void>(commands, "commit");
            if (last_ != nullptr) {
                Send<void>(last_, "release");
            }
            last_ = Send<Id>(commands, "retain");
        }

      private:
        class Pool {
          public:
            explicit Pool(Metal &owner) : owner_(owner), token_(owner.push_()) {}
            ~Pool() { owner_.pop_(token_); }
            Pool(const Pool &) = delete;
            Pool &operator=(const Pool &) = delete;

          private:
            Metal &owner_;
            void *token_;
        };

        template <typename Result, typename... Arguments> Result Send(Id receiver, const char *selector, Arguments... arguments) {
            return reinterpret_cast<Result (*)(Id, Id, Arguments...)>(send_)(receiver, select_(selector), arguments...);
        }

        Id String(const char *text) { return Send<Id>(get_class_("NSString"), "stringWithUTF8String:", text); }

        std::string Describe(Id error) {
            if (error == nullptr) {
                return "unknown error";
            }
            return Send<const char *>(Send<Id>(error, "localizedDescription"), "UTF8String");
        }

        // The queue runs in order, so the last command buffer finishing means all have.
        void Wait() {
            if (last_ != nullptr) {
                Send<void>(last_, "waitUntilCompleted");
                const auto status = Send<unsigned long>(last_, "status");
                Send<void>(last_, "release");
                last_ = nullptr;
                if (status == 5) { // MTLCommandBufferStatusError
                    throw std::runtime_error("a Metal command failed");
                }
            }
        }

        Id (*get_class_)(const char *) = nullptr;
        Id (*select_)(const char *) = nullptr;
        void *send_ = nullptr;
        void *(*push_)() = nullptr;
        void (*pop_)(void *) = nullptr;
        Id device_ = nullptr, queue_ = nullptr, last_ = nullptr;
        Id pipelines_[static_cast<std::size_t>(Kernel::count)] = {};
    };

    Gpu &MetalBackend() {
        static Gpu *const backend = new Metal();
        return *backend;
    }
} // namespace Ct::detail

#else

namespace Ct::detail {
    Gpu &MetalBackend() { throw std::runtime_error("Metal is only available on Apple systems"); }
} // namespace Ct::detail

#endif
