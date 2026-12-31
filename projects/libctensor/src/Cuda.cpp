//
// Created by Dottik on 24/12/2026.
//
// HIP and CUDA share their launch model and kernel dialect; only loading, symbol names and memory calls differ.
#include "Device.hpp"
#include "Library.hpp"

#include <bit>
#include <cstring>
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

    // ct_attention for heads of 32: the fixed width keeps the running sum in registers, not scratch memory. With many
    // keys a block of 256 threads tiles queries against keys. Both add each query's terms in the portable order.
    static constexpr const char *kAttention32 = R"CT(
__device__ void ct_attend32(const float* query, const float* b, const float* c, const float* mask, int first, int last,
                            int stride, float scale, float* result, float& peak, float& total) {
    for (int k = 0; k < 32; ++k) {
        result[k] = 0.0f;
    }
    peak = -3.402823e38f;
    total = 0.0f;
    for (int s = first; s < last; ++s) {
        const float* key = b + s * stride;
        const float* value = c + s * stride;
        float score = 0.0f;
        for (int k = 0; k < 32; ++k) {
            score += query[k] * key[k];
        }
        score = score * scale + mask[s];
        if (score > peak) {
            const float shrink = exp(peak - score);
            total *= shrink;
            for (int k = 0; k < 32; ++k) {
                result[k] *= shrink;
            }
            peak = score;
        }
        const float weight = exp(score - peak);
        total += weight;
        for (int k = 0; k < 32; ++k) {
            result[k] += weight * value[k];
        }
    }
}
extern "C" __global__ void ct_attention_32(const Params p, CT_ARGS, int items) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items) {
        return;
    }
    const int tokens = p.n[0], heads = p.n[1], keys = p.n[3], radius = p.n[4];
    const int head = i % heads, token = (i / heads) % tokens, batch = i / (heads * tokens);
    int first = 0, last = keys;
    if (radius >= 0) {
        first = token > radius ? token - radius : 0;
        last = token + radius + 1 < keys ? token + radius + 1 : keys;
    }
    const int entry = (batch * keys * heads + head) * 32;
    float result[32], peak, total;
    ct_attend32(a + i * 32, b + entry, c + entry, d + (batch * heads + head) * keys, first, last, heads * 32, p.f[0], result, peak, total);
    for (int k = 0; k < 32; ++k) {
        out[i * 32 + k] = result[k] / total;
    }
}
// 64 queries of one head against 32 keys at a time. Keys and values leave global memory once per 64 queries; scores,
// weights and sums stay in shared memory and registers.
extern "C" __global__ void ct_attention_32_shared(const Params p, CT_ARGS, int groups) {
    __shared__ float queries[64][32];
    __shared__ float near_keys[32][32];
    __shared__ float near_values[32][32];
    __shared__ float masks[32];
    __shared__ float scores[64][32];
    __shared__ float weights[64][32];
    __shared__ float shrinks[64][32];
    __shared__ float totals[64];
    const int heads = p.n[1], keys = p.n[3];
    const int head = blockIdx.x % heads, slot = blockIdx.x / heads;
    // e: {key batch, first query token, tokens} per block of queries.
    const int batch = (int)e[slot * 3], first = (int)e[slot * 3 + 1], count = (int)e[slot * 3 + 2], stride = heads * 32;
    const int entry = (batch * keys * heads + head) * 32, masked = (batch * heads + head) * keys;
    const int t = threadIdx.x;
    for (int at = t; at < 64 * 32; at += 256) {
        queries[at / 32][at % 32] = at / 32 < count ? a[((first + at / 32) * heads + head) * 32 + at % 32] : 0.0f;
    }
    // Scoring: 4 queries by 2 keys a thread. Softmax: a query a thread. Summing: 8 queries of one column a thread.
    const int key0 = t % 16 * 2, query0 = t / 16 * 4, column = t % 32, owned = t / 32 * 8;
    float peak = -3.402823e38f, total = 0.0f, sums[8] = {};
    for (int base = 0; base < keys; base += 32) {
        const int width = keys - base < 32 ? keys - base : 32;
        for (int at = t; at < 32 * 32; at += 256) {
            const int s = at / 32;
            near_keys[s][at % 32] = s < width ? b[entry + (base + s) * stride + at % 32] : 0.0f;
            near_values[s][at % 32] = s < width ? c[entry + (base + s) * stride + at % 32] : 0.0f;
        }
        if (t < width) {
            masks[t] = d[masked + base + t];
        }
        __syncthreads();
        float dot[4][2] = {};
        for (int k = 0; k < 32; ++k) {
            const float left[4] = {queries[query0][k], queries[query0 + 1][k], queries[query0 + 2][k], queries[query0 + 3][k]};
            const float right[2] = {near_keys[key0][k], near_keys[key0 + 1][k]};
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 2; ++j) {
                    dot[i][j] += left[i] * right[j];
                }
            }
        }
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 2; ++j) {
                scores[query0 + i][key0 + j] = dot[i][j];
            }
        }
        __syncthreads();
        if (t < count) {
            for (int s = 0; s < width; ++s) {
                const float score = scores[t][s] * p.f[0] + masks[s];
                float shrink = 1.0f;
                if (score > peak) {
                    shrink = exp(peak - score);
                    total *= shrink;
                    peak = score;
                }
                const float weight = exp(score - peak);
                total += weight;
                shrinks[t][s] = shrink;
                weights[t][s] = weight;
            }
            totals[t] = total;
        }
        __syncthreads();
        for (int s = 0; s < width; ++s) {
            const float value = near_values[s][column];
            for (int j = 0; j < 8; ++j) {
                sums[j] = fma(weights[owned + j][s], value, sums[j] * shrinks[owned + j][s]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 8; ++j) {
        if (owned + j < count) {
            out[((first + owned + j) * heads + head) * 32 + column] = sums[j] / totals[owned + j];
        }
    }
}
)CT";

    // ct_rms_norm with one block of 64 threads a row of up to 1024: parallel loads, the portable kernel's add order.
    static constexpr const char *kRmsNorm = R"CT(
extern "C" __global__ void ct_rms_norm_wide(const Params p, CT_ARGS, int rows) {
    __shared__ float row[1024];
    __shared__ float shared_inverse;
    const int columns = p.n[0], i = blockIdx.x, t = threadIdx.x, start = i * columns;
    for (int k = t; k < columns; k += 64) {
        row[k] = a[start + k];
    }
    __syncthreads();
    if (t == 0) {
        float total = 0.0f;
        for (int k = 0; k < columns; ++k) {
            total += row[k] * row[k];
        }
        shared_inverse = 1.0f / sqrt(total / (float)columns + p.f[1]);
    }
    __syncthreads();
    const int table = p.n[2] != 0 ? (int)e[i] * columns : 0;
    for (int k = t; k < columns; k += 64) {
        float value = row[k] * shared_inverse * (b[k] + p.f[0]);
        if (p.n[1] != 0) {
            value += c[k];
        }
        if (p.n[2] != 0) {
            value += d[table + k];
        }
        out[start + k] = value;
    }
}
)CT";

    // ct_matmul tiled through shared memory: one block of 256 threads per 64 x 64 outputs, 4 x 4 a thread. Each output
    // adds its terms in order, as the portable kernel does.
    static constexpr const char *kTiledMatMul = R"CT(
extern "C" __global__ void ct_matmul_tiled(const Params p, CT_ARGS, int tiles) {
    __shared__ float left[16][68];
    __shared__ float right[16][68];
    const int rows = p.n[0], columns = p.n[1], terms = p.n[2], ar = p.n[3], ak = p.n[4], bc = p.n[5], bk = p.n[6];
    const int per = p.n[7] > 0 ? p.n[7] : rows, across = (columns + 63) / 64, in_batch = (per + 63) / 64 * across;
    const int batch = blockIdx.x / in_batch, at = blockIdx.x % in_batch;
    const int row0 = at / across * 64, column0 = at % across * 64;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const float* x = a + batch * p.n[8];
    const float* y = b + batch * p.n[9];
    float total[4][4] = {};
    for (int k0 = 0; k0 < terms; k0 += 16) {
        for (int n = 0; n < 4; ++n) {
            const int cell = threadIdx.x * 4 + n;
            const int k = cell & 15, row = cell >> 4;
            left[k][row] = k0 + k < terms && row0 + row < per ? x[(row0 + row) * ar + (k0 + k) * ak] : 0.0f;
            // Neighbouring threads read neighbouring floats along whichever axis of b is contiguous.
            const int bk0 = bk == 1 ? cell & 15 : cell >> 6, column = bk == 1 ? cell >> 4 : cell & 63;
            right[bk0][column] = k0 + bk0 < terms && column0 + column < columns ? y[(column0 + column) * bc + (k0 + bk0) * bk] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < 16; ++k) {
            const float l[4] = {left[k][ty * 4], left[k][ty * 4 + 1], left[k][ty * 4 + 2], left[k][ty * 4 + 3]};
            const float r[4] = {right[k][tx * 4], right[k][tx * 4 + 1], right[k][tx * 4 + 2], right[k][tx * 4 + 3]};
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    total[i][j] += l[i] * r[j];
                }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        const int row = row0 + ty * 4 + i;
        for (int j = 0; j < 4; ++j) {
            const int column = column0 + tx * 4 + j;
            if (row < per && column < columns) {
                out[(batch * per + row) * columns + column] = total[i][j];
            }
        }
    }
}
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
            bytes = Rounded(bytes);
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

        void Free(void *memory, std::size_t bytes) override { free_.emplace(Rounded(bytes), memory); }

        // Copies through pinned memory, so the copy queues behind earlier kernels instead of waiting for them.
        void Upload(void *to, const void *from, std::size_t bytes) override {
            Bind();
            if (bytes > kStaging / 4) {
                Check(CopyNow(to, from, bytes), "upload");
                return;
            }
            if (staged_ + bytes > kStaging) {
                Check(Synchronize(), "synchronisation");
                staged_ = 0;
            }
            std::memcpy(staging_ + staged_, from, bytes);
            Check(CopyQueued(to, staging_ + staged_, bytes), "upload");
            staged_ += (bytes + 63) & ~std::size_t{63};
        }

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
            void *function = functions_[static_cast<std::size_t>(kernel)];
            unsigned group = kGroup, groups = (static_cast<unsigned>(items) + kGroup - 1) / kGroup;
            if (kernel == Kernel::ct_matmul) {
                const std::int32_t rows = params.n[0], columns = params.n[1], per = params.n[7] > 0 ? params.n[7] : rows;
                function = matmul_;
                group = 256;
                groups = static_cast<unsigned>(rows / per * ((per + 63) / 64) * ((columns + 63) / 64));
            } else if (kernel == Kernel::ct_rms_norm && params.n[0] <= 1024) {
                function = rms_norm_;
                groups = static_cast<unsigned>(items);
            } else if (kernel == Kernel::ct_attention && params.n[2] == 32) {
                const bool shared = params.n[5] > 0;
                function = shared ? attention_shared_ : attention_;
                groups = shared ? static_cast<unsigned>(params.n[5] * params.n[1]) : groups;
                group = shared ? 256 : kGroup;
            }
            Check(api_.launch(function, groups, 1, 1, group, 1, 1, 0, nullptr, arguments, nullptr), "kernel launch");
        }

      protected:
        virtual int Malloc(void **memory, std::size_t bytes) = 0;
        virtual void Release(void *memory) = 0;
        virtual void Bind() {}
        virtual int CopyNow(void *to, const void *from, std::size_t bytes) = 0;
        virtual int CopyQueued(void *to, const void *from, std::size_t bytes) = 0;
        virtual int Synchronize() = 0;

        static constexpr std::size_t kStaging = std::size_t{1} << 24;
        std::byte *staging_ = nullptr;

        // A quarter of a power of two at least, so that tensors of nearly one size share buffers.
        static std::size_t Rounded(std::size_t bytes) {
            const std::size_t step = std::max<std::size_t>(std::bit_floor(bytes) / 4, 256);
            return (bytes + step - 1) / step * step;
        }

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
            const std::string source = std::string(kPrelude) + KernelSource() + kTiledMatMul + kAttention32 + kRmsNorm;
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
            Check(api_.get_function(&matmul_, module, "ct_matmul_tiled"), "ct_matmul_tiled");
            Check(api_.get_function(&rms_norm_, module, "ct_rms_norm_wide"), "ct_rms_norm_wide");
            Check(api_.get_function(&attention_, module, "ct_attention_32"), "ct_attention_32");
            Check(api_.get_function(&attention_shared_, module, "ct_attention_32_shared"), "ct_attention_32_shared");
        }

        Api api_;

      private:
        void *functions_[static_cast<std::size_t>(Kernel::count)] = {};
        void *matmul_ = nullptr;
        void *rms_norm_ = nullptr;
        void *attention_ = nullptr;
        void *attention_shared_ = nullptr;
        std::size_t staged_ = 0;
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
            Bind(runtime, "hipMemcpyAsync", copy_async_);
            Bind(runtime, "hipHostMalloc", host_malloc_);
            Bind(runtime, "hipDeviceSynchronize", synchronize_);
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
            void *pinned = nullptr;
            Check(host_malloc_(&pinned, kStaging, 0), "staging allocation");
            staging_ = static_cast<std::byte *>(pinned);
            Build({"--offload-arch=" + properties.substr(at, end - at), "-O3"});
        }

        void Download(void *to, const void *from, std::size_t bytes) override { Check(copy_(to, from, bytes, 2), "download"); }

      private:
        int Malloc(void **memory, std::size_t bytes) override { return malloc_(memory, bytes); }
        void Release(void *memory) override { free_memory_(memory); }
        int CopyNow(void *to, const void *from, std::size_t bytes) override { return copy_(to, from, bytes, 1); }
        int CopyQueued(void *to, const void *from, std::size_t bytes) override { return copy_async_(to, from, bytes, 1, nullptr); }
        int Synchronize() override { return synchronize_(); }

        int (*properties_)(void *, int) = nullptr;
        int (*malloc_)(void **, std::size_t) = nullptr;
        int (*free_memory_)(void *) = nullptr;
        int (*copy_)(void *, const void *, std::size_t, int) = nullptr;
        int (*copy_async_)(void *, const void *, std::size_t, int, void *) = nullptr;
        int (*host_malloc_)(void **, std::size_t, unsigned) = nullptr;
        int (*synchronize_)() = nullptr;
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
            Bind(driver, "cuMemcpyHtoDAsync_v2", upload_async_);
            Bind(driver, "cuMemHostAlloc", host_malloc_);
            Bind(driver, "cuCtxSynchronize", synchronize_);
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
            void *pinned = nullptr;
            Check(host_malloc_(&pinned, kStaging, 0), "staging allocation");
            staging_ = static_cast<std::byte *>(pinned);
            Build({});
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
        int CopyNow(void *to, const void *from, std::size_t bytes) override { return upload_(to, from, bytes); }
        int CopyQueued(void *to, const void *from, std::size_t bytes) override { return upload_async_(to, from, bytes, nullptr); }
        int Synchronize() override { return synchronize_(); }

        void *context_ = nullptr;
        int (*set_current_)(void *) = nullptr;
        int (*malloc_)(void **, std::size_t) = nullptr;
        int (*free_memory_)(void *) = nullptr;
        int (*upload_)(void *, const void *, std::size_t) = nullptr;
        int (*upload_async_)(void *, const void *, std::size_t, void *) = nullptr;
        int (*host_malloc_)(void **, std::size_t, unsigned) = nullptr;
        int (*synchronize_)() = nullptr;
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
