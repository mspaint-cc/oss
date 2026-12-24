//
// Created by Dottik on 24/12/2026.
//
// HIP and CUDA share their launch model and kernel dialect; only loading, symbol names and memory calls differ.
#include "Device.hpp"
#include "Library.hpp"

#include <map>
#include <memory>

namespace Ct::detail {
    static constexpr const char *kPrelude = R"CT(
struct Params { int n[16]; float f[4]; };
#define CT_REASSOCIATE
#define CT_ARGS const float* a, const float* b, const float* c, const float* d, const float* e, float* out
#define CT_KERNEL(name)                                                                   \
    __device__ void name##_body(const Params& p, CT_ARGS, int i);                          \
    extern "C" __global__ void name(const Params p, CT_ARGS, int items) {                  \
        const int i = blockIdx.x * blockDim.x + threadIdx.x;                               \
        if (i < items) name##_body(p, a, b, c, d, e, out, i);                              \
    }                                                                                     \
    __device__ void name##_body(const Params& p, CT_ARGS, int i)
)CT";

    static constexpr unsigned kGroup = 64;

    // The entry points both runtimes name alike in signature. Handles are opaque pointers, status 0 is success.
    struct Api {
        int (*init)(unsigned) = nullptr;
        int (*load_module)(void **, const void *) = nullptr;
        int (*get_function)(void **, void *, const char *) = nullptr;
        int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) = nullptr;
        int (*create_program)(void **, const char *, const char *, int, const char **, const char **) = nullptr;
        int (*compile)(void *, int, const char **) = nullptr;
        int (*code_size)(void *, std::size_t *) = nullptr;
        int (*code)(void *, char *) = nullptr;
        int (*log_size)(void *, std::size_t *) = nullptr;
        int (*log)(void *, char *) = nullptr;
        int (*destroy_program)(void **) = nullptr;
    };

    class CudaLike : public Gpu {
      public:
        void *Allocate(std::size_t bytes) override {
            // Reusing a block is safe while everything runs on one in-order stream.
            if (const auto found = free_.find(bytes); found != free_.end()) {
                void *memory = found->second;
                free_.erase(found);
                return memory;
            }
            void *memory = nullptr;
            if (Malloc(&memory, bytes) != 0) {
                Trim();
                Check(Malloc(&memory, bytes), "device allocation");
            }
            return memory;
        }

        void Free(void *memory, std::size_t bytes) override { free_.emplace(bytes, memory); }

        void Launch(Kernel kernel, const Params &params, const Inputs &inputs, void *out, std::int32_t items) override {
            Bind();
            Params values = params;
            const void *pointers[kInputs];
            std::ranges::copy(inputs, pointers);
            void *arguments[kInputs + 3];
            arguments[0] = &values;
            for (std::size_t at = 0; at < kInputs; ++at) {
                arguments[at + 1] = &pointers[at];
            }
            arguments[kInputs + 1] = &out;
            arguments[kInputs + 2] = &items;
            const unsigned groups = (static_cast<unsigned>(items) + kGroup - 1) / kGroup;
            Check(api_.launch(functions_[static_cast<std::size_t>(kernel)], groups, 1, 1, kGroup, 1, 1, 0, nullptr, arguments, nullptr), "kernel launch");
        }

      protected:
        virtual int Malloc(void **memory, std::size_t bytes) = 0;
        virtual void Release(void *memory) = 0;
        virtual void Bind() {}

        static void Check(int status, const char *what) {
            if (status != 0) {
                throw std::runtime_error(std::string("GPU ") + what + " failed with status " + std::to_string(status));
            }
        }

        void Trim() {
            for (const auto &[bytes, memory] : free_) {
                Release(memory);
            }
            free_.clear();
        }

        void Build(const std::vector<std::string> &options) {
            const std::string source = std::string(kPrelude) + KernelSource();
            void *program = nullptr;
            Check(api_.create_program(&program, source.c_str(), "ct_kernels", 0, nullptr, nullptr), "program creation");
            std::vector<const char *> arguments;
            for (const std::string &option : options) {
                arguments.push_back(option.c_str());
            }
            const int status = api_.compile(program, static_cast<int>(arguments.size()), arguments.data());
            if (status != 0) {
                std::size_t size = 0;
                api_.log_size(program, &size);
                std::string log(size + 1, '\0');
                api_.log(program, log.data());
                api_.destroy_program(&program);
                throw std::runtime_error("GPU kernels failed to compile:\n" + log);
            }
            std::size_t size = 0;
            Check(api_.code_size(program, &size), "code size query");
            std::vector<char> code(size);
            Check(api_.code(program, code.data()), "code query");
            api_.destroy_program(&program);
            void *module = nullptr;
            Check(api_.load_module(&module, code.data()), "module load");
#define CT_FUNCTION(name) Check(api_.get_function(&functions_[static_cast<std::size_t>(Kernel::name)], module, #name), #name);
            CT_KERNEL_LIST(CT_FUNCTION)
#undef CT_FUNCTION
        }

        Api api_;

      private:
        void *functions_[static_cast<std::size_t>(Kernel::count)] = {};
        std::multimap<std::size_t, void *> free_;
    };

    class Hip final : public CudaLike {
      public:
        Hip() {
#ifdef _WIN32
            const std::string runtime_prefix = "amdhip64", compiler_prefix = "hiprtc", extension = ".dll";
            const auto directories = SearchDirectories({"CT_ROCM_BIN", "ROCM_PATH", "HIP_PATH"}, "hip", "C:/Program Files/AMD/ROCm", "bin", {});
#else
            const std::string runtime_prefix = "libamdhip64", compiler_prefix = "libhiprtc", extension = ".so";
            const auto directories = SearchDirectories({"CT_ROCM_BIN", "ROCM_PATH", "HIP_PATH"}, "hip", {}, "", {"/opt/rocm/lib"});
#endif
            void *runtime = nullptr, *compiler = nullptr;
            for (const auto &directory : directories) {
                const std::string runtime_path = FindLibrary(directory, runtime_prefix, extension, "builtins");
                const std::string compiler_path = FindLibrary(directory, compiler_prefix, extension, "builtins");
                if (!runtime_path.empty() && !compiler_path.empty()) {
                    runtime = OpenLibrary(runtime_path);
                    compiler = OpenLibrary(compiler_path);
                    if (runtime != nullptr && compiler != nullptr) {
                        break;
                    }
                }
            }
            if (runtime == nullptr || compiler == nullptr) {
                throw std::runtime_error("the AMD ROCm runtime was not found; set CT_ROCM_BIN");
            }
            using Ct::detail::Bind;
            Bind(runtime, "hipInit", api_.init);
            Bind(runtime, "hipGetDeviceProperties", properties_);
            Bind(runtime, "hipMalloc", malloc_);
            Bind(runtime, "hipFree", free_memory_);
            Bind(runtime, "hipMemcpy", copy_);
            Bind(runtime, "hipModuleLoadData", api_.load_module);
            Bind(runtime, "hipModuleGetFunction", api_.get_function);
            Bind(runtime, "hipModuleLaunchKernel", api_.launch);
            Bind(compiler, "hiprtcCreateProgram", api_.create_program);
            Bind(compiler, "hiprtcCompileProgram", api_.compile);
            Bind(compiler, "hiprtcGetCodeSize", api_.code_size);
            Bind(compiler, "hiprtcGetCode", api_.code);
            Bind(compiler, "hiprtcGetProgramLogSize", api_.log_size);
            Bind(compiler, "hiprtcGetProgramLog", api_.log);
            Bind(compiler, "hiprtcDestroyProgram", api_.destroy_program);
            Check(api_.init(0), "HIP initialisation");
            // The architecture name sits inside the properties struct, whose layout differs between ROCm releases.
            std::string properties(8192, '\0');
            Check(properties_(properties.data(), 0), "HIP device query");
            const std::size_t at = properties.find("gfx");
            if (at == std::string::npos) {
                throw std::runtime_error("could not detect the GPU architecture");
            }
            const std::size_t end = properties.find_first_of(std::string(":\0", 2), at);
            Build({"--offload-arch=" + properties.substr(at, end - at), "-O3"});
        }

        void Upload(void *to, const void *from, std::size_t bytes) override { Check(copy_(to, from, bytes, 1), "upload"); }
        void Download(void *to, const void *from, std::size_t bytes) override { Check(copy_(to, from, bytes, 2), "download"); }

      private:
        int Malloc(void **memory, std::size_t bytes) override { return malloc_(memory, bytes); }
        void Release(void *memory) override { free_memory_(memory); }

        int (*properties_)(void *, int) = nullptr;
        int (*malloc_)(void **, std::size_t) = nullptr;
        int (*free_memory_)(void *) = nullptr;
        int (*copy_)(void *, const void *, std::size_t, int) = nullptr;
    };

    class Cuda final : public CudaLike {
      public:
        Cuda() {
#ifdef _WIN32
            void *driver = OpenLibrary("nvcuda.dll");
            const std::string prefix = "nvrtc64_", extension = ".dll";
            const auto directories = SearchDirectories({"CT_CUDA_BIN", "CUDA_PATH"}, "cuda", "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA", "bin", {});
#else
            void *driver = OpenLibrary("libcuda.so.1");
            const std::string prefix = "libnvrtc.so", extension = ".so";
            const auto directories =
                SearchDirectories({"CT_CUDA_BIN", "CUDA_PATH"}, "cuda", {}, "", {"/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"});
#endif
            if (driver == nullptr) {
                throw std::runtime_error("the CUDA driver was not found");
            }
            void *compiler = nullptr;
            for (const auto &directory : directories) {
                if (const std::string path = FindLibrary(directory, prefix, extension, ".alt"); !path.empty()) {
                    if ((compiler = OpenLibrary(path)) != nullptr) {
                        break;
                    }
                }
            }
            if (compiler == nullptr) {
                throw std::runtime_error("the NVRTC library was not found; set CT_CUDA_BIN or CUDA_PATH");
            }
            using Ct::detail::Bind;
            int (*get_device)(int *, int) = nullptr;
            int (*retain)(void **, int) = nullptr;
            Bind(driver, "cuInit", api_.init);
            Bind(driver, "cuDeviceGet", get_device);
            Bind(driver, "cuDevicePrimaryCtxRetain", retain);
            Bind(driver, "cuCtxSetCurrent", set_current_);
            Bind(driver, "cuMemAlloc_v2", malloc_);
            Bind(driver, "cuMemFree_v2", free_memory_);
            Bind(driver, "cuMemcpyHtoD_v2", upload_);
            Bind(driver, "cuMemcpyDtoH_v2", download_);
            Bind(driver, "cuModuleLoadData", api_.load_module);
            Bind(driver, "cuModuleGetFunction", api_.get_function);
            Bind(driver, "cuLaunchKernel", api_.launch);
            Bind(compiler, "nvrtcCreateProgram", api_.create_program);
            Bind(compiler, "nvrtcCompileProgram", api_.compile);
            Bind(compiler, "nvrtcGetPTXSize", api_.code_size);
            Bind(compiler, "nvrtcGetPTX", api_.code);
            Bind(compiler, "nvrtcGetProgramLogSize", api_.log_size);
            Bind(compiler, "nvrtcGetProgramLog", api_.log);
            Bind(compiler, "nvrtcDestroyProgram", api_.destroy_program);
            Check(api_.init(0), "CUDA initialisation");
            int device = 0;
            Check(get_device(&device, 0), "CUDA device query");
            Check(retain(&context_, device), "CUDA context");
            Cuda::Bind();
            Build({});
        }

        void Upload(void *to, const void *from, std::size_t bytes) override {
            Bind();
            Check(upload_(to, from, bytes), "upload");
        }

        void Download(void *to, const void *from, std::size_t bytes) override {
            Bind();
            Check(download_(to, from, bytes), "download");
        }

      private:
        void Bind() override { Check(set_current_(context_), "CUDA context switch"); }
        int Malloc(void **memory, std::size_t bytes) override {
            Bind();
            return malloc_(memory, bytes);
        }
        void Release(void *memory) override { free_memory_(memory); }

        void *context_ = nullptr;
        int (*set_current_)(void *) = nullptr;
        int (*malloc_)(void **, std::size_t) = nullptr;
        int (*free_memory_)(void *) = nullptr;
        int (*upload_)(void *, const void *, std::size_t) = nullptr;
        int (*download_)(void *, const void *, std::size_t) = nullptr;
    };

    // Never destroyed: tensors with static lifetime may outlive the runtimes, and the process exit reclaims both.
    Gpu &HipBackend() {
        static Gpu *const backend = new Hip();
        return *backend;
    }

    Gpu &CudaBackend() {
        static Gpu *const backend = new Cuda();
        return *backend;
    }
} // namespace Ct::detail
