//
// Created by Dottik on 30/12/2026.
//
// Host versions of the kernels over item ranges, included by Cpu.cpp once per instruction set. Kernels that dominate
// CPU inference have their own loops; the rest run the Kernels.inl body per item, inlined.

#define CT_KERNEL(name) static inline void name(CT_PARAMS p, CT_IN a, CT_IN b, CT_IN c, CT_IN d, CT_IN e, CT_OUT out, std::int32_t i)
#include "Kernels.inl"
#undef CT_KERNEL

#define CT_RANGE(name) static void name(CT_PARAMS p, CT_IN a, CT_IN b, CT_IN c, CT_IN d, CT_IN e, CT_OUT out, std::int32_t first, std::int32_t last)

template <auto Kernel> CT_RANGE(Each) {
    for (std::int32_t i = first; i < last; ++i) {
        Kernel(p, a, b, c, d, e, out, i);
    }
}

static inline void Load(F8 &to, const float *from) { __builtin_memcpy(&to, from, sizeof(F8)); }
static inline void Store(float *to, const F8 &from) { __builtin_memcpy(to, &from, sizeof(F8)); }
static inline float Total(const F8 &v) { return ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7])); }

static inline float Dot(const float *a, const float *b, int count) {
    float total = 0.0f;
    for (int k = 0; k < count; ++k) {
        CT_REASSOCIATE
        total += a[k] * b[k];
    }
    return total;
}

template <int Op, int StepA, int StepB> static inline void Zip(const float *a, const float *b, float *__restrict out, int count) {
    for (int k = 0; k < count; ++k) {
        const float l = a[k * StepA], r = b[k * StepB];
        out[k] = Op == 0 ? l + r : Op == 1 ? l - r : Op == 2 ? l * r : l / r;
    }
}

// The trailing axes over which both operands stay contiguous or stay broadcast form one run.
template <int Op, int StepA, int StepB> static void BinaryRuns(CT_PARAMS p, CT_IN a, CT_IN b, CT_OUT out, std::int32_t first, std::int32_t last) {
    int outer = 3, run = p.n[3];
    while (outer > 0) {
        const int axis = outer - 1;
        if (p.n[axis] != 1 && (p.n[4 + axis] != (StepA ? run : 0) || p.n[8 + axis] != (StepB ? run : 0))) {
            break;
        }
        run *= p.n[axis];
        --outer;
    }
    for (std::int32_t i = first; i < last;) {
        int rest = i / run, x = 0, y = 0;
        const int at = i % run, count = run - at < last - i ? run - at : last - i;
        for (int axis = outer - 1; axis >= 0; --axis) {
            const int index = rest % p.n[axis];
            rest /= p.n[axis];
            x += index * p.n[4 + axis];
            y += index * p.n[8 + axis];
        }
        Zip<Op, StepA, StepB>(a + x + at * StepA, b + y + at * StepB, out + i, count);
        i += count;
    }
}

template <int Op> static void BinaryOp(CT_PARAMS p, CT_IN a, CT_IN b, CT_OUT out, std::int32_t first, std::int32_t last) {
    // Strides of a length-1 last axis are zero for both.
    if (p.n[7] != 0 && p.n[11] != 0) {
        BinaryRuns<Op, 1, 1>(p, a, b, out, first, last);
    } else if (p.n[7] != 0) {
        BinaryRuns<Op, 1, 0>(p, a, b, out, first, last);
    } else if (p.n[11] != 0) {
        BinaryRuns<Op, 0, 1>(p, a, b, out, first, last);
    } else {
        BinaryRuns<Op, 0, 0>(p, a, b, out, first, last);
    }
}

CT_RANGE(Binary) {
    switch (p.n[12]) {
    case 0: BinaryOp<0>(p, a, b, out, first, last); break;
    case 1: BinaryOp<1>(p, a, b, out, first, last); break;
    case 2: BinaryOp<2>(p, a, b, out, first, last); break;
    default: BinaryOp<3>(p, a, b, out, first, last); break;
    }
}

CT_RANGE(Copy) {
    const int block = p.n[0];
    for (std::int32_t i = first; i < last;) {
        const int row = i / block, at = i % block, count = block - at < last - i ? block - at : last - i;
        __builtin_memcpy(out + row * p.n[1] + p.n[2] + at, a + row * p.n[3] + p.n[4] + at, static_cast<std::size_t>(count) * sizeof(float));
        i += count;
    }
}

CT_RANGE(Gather) {
    const int columns = p.n[0];
    for (std::int32_t i = first; i < last;) {
        const int row = i / columns, at = i % columns, count = columns - at < last - i ? columns - at : last - i;
        __builtin_memcpy(out + i, a + static_cast<int>(b[row]) * columns + at, static_cast<std::size_t>(count) * sizeof(float));
        i += count;
    }
}

CT_RANGE(GatherSum) {
    const int terms = p.n[0], columns = p.n[1];
    for (std::int32_t i = first; i < last;) {
        const int row = i / columns, at = i % columns, count = columns - at < last - i ? columns - at : last - i;
        float *__restrict to = out + i;
        for (int j = 0; j < count; ++j) {
            to[j] = 0.0f;
        }
        for (int k = 0; k < terms; ++k) {
            const float weight = c[row * terms + k];
            const float *from = a + static_cast<int>(b[row * terms + k]) * columns + at;
            for (int j = 0; j < count; ++j) {
                to[j] += weight * from[j];
            }
        }
        i += count;
    }
}

CT_RANGE(Sum) {
    const int length = p.n[0], inner = p.n[1];
    for (std::int32_t i = first; i < last;) {
        const int outer = i / inner, at = i % inner, count = inner - at < last - i ? inner - at : last - i;
        const float *from = a + outer * length * inner + at;
        float *__restrict to = out + i;
        if (inner == 1) {
            float total = 0.0f;
            for (int k = 0; k < length; ++k) {
                CT_REASSOCIATE
                total += from[k];
            }
            to[0] = total;
        } else {
            for (int j = 0; j < count; ++j) {
                to[j] = 0.0f;
            }
            for (int k = 0; k < length; ++k) {
                for (int j = 0; j < count; ++j) {
                    to[j] += from[k * inner + j];
                }
            }
        }
        i += count;
    }
}

// out[r][0..16) = sum_k a[r * ar + k * ak] * panel[k * stride + 0..16) for R rows.
template <int R> static inline void Tile(const float *a, int ar, int ak, const float *panel, int stride, int terms, float *out, int columns) {
    F8 low[R] = {}, high[R] = {};
    for (int k = 0; k < terms; ++k) {
        F8 left, right;
        Load(left, panel + k * stride);
        Load(right, panel + k * stride + 8);
        for (int r = 0; r < R; ++r) {
            const float scale = a[r * ar + k * ak];
            low[r] += left * scale;
            high[r] += right * scale;
        }
    }
    for (int r = 0; r < R; ++r) {
        Store(out + r * columns, low[r]);
        Store(out + r * columns + 8, high[r]);
    }
}

static inline void TileRows(int rows, const float *a, int ar, int ak, const float *panel, int stride, int terms, float *out, int columns) {
    switch (rows) {
    case 6: Tile<6>(a, ar, ak, panel, stride, terms, out, columns); break;
    case 5: Tile<5>(a, ar, ak, panel, stride, terms, out, columns); break;
    case 4: Tile<4>(a, ar, ak, panel, stride, terms, out, columns); break;
    case 3: Tile<3>(a, ar, ak, panel, stride, terms, out, columns); break;
    case 2: Tile<2>(a, ar, ak, panel, stride, terms, out, columns); break;
    default: Tile<1>(a, ar, ak, panel, stride, terms, out, columns); break;
    }
}

// Dot products of one row with N contiguous rows of `b`, `step` apart.
template <int N> static inline void Dots(const float *a, const float *b, int step, int terms, float *out) {
    F8 total[N] = {};
    const int whole = terms / 8 * 8;
    for (int k = 0; k < whole; k += 8) {
        F8 left;
        Load(left, a + k);
        for (int j = 0; j < N; ++j) {
            F8 right;
            Load(right, b + j * step + k);
            total[j] += left * right;
        }
    }
    for (int j = 0; j < N; ++j) {
        float sum = Total(total[j]);
        for (int k = whole; k < terms; ++k) {
            sum += a[k] * b[j * step + k];
        }
        out[j] = sum;
    }
}

static constexpr int kMatRows = 48; // rows that share one packed panel

// One unit is up to kMatRows rows of one batch in a 16-column chunk.
CT_RANGE(MatMul) {
    const int rows = p.n[0], columns = p.n[1], terms = p.n[2], ar = p.n[3], ak = p.n[4], bc = p.n[5], bk = p.n[6];
    const int chunks = (columns + 15) / 16;
    const int per = p.n[7] > 0 ? p.n[7] : rows, blocks = (per + kMatRows - 1) / kMatRows;
    const float *const a_first = a, *const b_first = b;
    float *const out_first = out;
    static thread_local std::vector<float> packed;
    for (std::int32_t unit = first; unit < last; ++unit) {
        const int batch = unit / chunks / blocks, top = unit / chunks % blocks * kMatRows, left = unit % chunks * 16;
        const int height = per - top < kMatRows ? per - top : kMatRows;
        a = a_first + static_cast<std::size_t>(batch) * p.n[8];
        b = b_first + static_cast<std::size_t>(batch) * p.n[9];
        out = out_first + static_cast<std::size_t>(batch) * per * columns;
        const int width = columns - left < 16 ? columns - left : 16;
        if (height < 4 && bk == 1 && ak == 1) {
            for (int r = 0; r < height; ++r) {
                const float *row = a + (top + r) * ar;
                float *to = out + (top + r) * columns + left;
                int j = 0;
                for (; j + 4 <= width; j += 4) {
                    Dots<4>(row, b + (left + j) * bc, bc, terms, to + j);
                }
                for (; j < width; ++j) {
                    Dots<1>(row, b + (left + j) * bc, bc, terms, to + j);
                }
            }
            continue;
        }
        const float *panel = b + left * bc;
        int stride = bk;
        if (bc != 1 || width != 16) {
            packed.assign(static_cast<std::size_t>(terms) * 16, 0.0f);
            for (int j = 0; j < width; ++j) {
                for (int k = 0; k < terms; ++k) {
                    packed[static_cast<std::size_t>(k) * 16 + j] = b[(left + j) * bc + k * bk];
                }
            }
            panel = packed.data();
            stride = 16;
        }
        for (int r = 0; r < height; r += 6) {
            const int count = height - r < 6 ? height - r : 6;
            float *to = out + (top + r) * columns + left;
            if (width == 16) {
                TileRows(count, a + (top + r) * ar, ar, ak, panel, stride, terms, to, columns);
            } else {
                float edge[6 * 16];
                TileRows(count, a + (top + r) * ar, ar, ak, panel, stride, terms, edge, 16);
                for (int row = 0; row < count; ++row) {
                    __builtin_memcpy(to + row * columns, edge + row * 16, static_cast<std::size_t>(width) * sizeof(float));
                }
            }
        }
    }
}

// e^x to about 2 ulp; inputs below the fp32 range give a negligible positive value.
static inline void Exp(F8 &x) {
    x = x > -87.0f ? x : F8{} - 87.0f;
    const F8 n = __builtin_elementwise_floor(x * 1.44269504f + 0.5f);
    const F8 r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    F8 y = F8{} + 1.9875691e-4f;
    y = y * r + 1.3981999e-3f;
    y = y * r + 8.3334519e-3f;
    y = y * r + 4.1665795e-2f;
    y = y * r + 1.6666665e-1f;
    y = y * r + 5.0000001e-1f;
    const F8 value = y * r * r + r + 1.0f;
    const I8 bits = (__builtin_convertvector(n, I8) + 127) << 23;
    F8 power;
    __builtin_memcpy(&power, &bits, sizeof(F8));
    x = value * power;
}

// One unit is a block of queries of one {batch, head}: its keys are packed into 16-wide panels once, so scores and
// weighted values are both matrix products.
CT_RANGE(Attention) {
    const int tokens = p.n[0], heads = p.n[1], width = p.n[2], keys = p.n[3], radius = p.n[4];
    const int block = AttentionBlock(radius), blocks = (tokens + block - 1) / block, step = heads * width;
    const float scale = p.f[0];
    static thread_local std::vector<float> packed, scores, bias;
    for (std::int32_t unit = first; unit < last; ++unit) {
        const int group = unit / blocks, batch = group / heads, head = group % heads;
        const int top = unit % blocks * block, count = tokens - top < block ? tokens - top : block;
        int low = 0, high = keys;
        if (radius >= 0) {
            low = top > radius ? top - radius : 0;
            high = top + count + radius < keys ? top + count + radius : keys;
        }
        const int span = high - low, padded = (span + 15) / 16 * 16;
        const float *key = b + (batch * keys * heads + head) * width + low * step;
        const float *value = c + (batch * keys * heads + head) * width + low * step;
        const float *query = a + ((batch * tokens + top) * heads + head) * width;
        float *to = out + ((batch * tokens + top) * heads + head) * width;
        packed.assign(static_cast<std::size_t>(padded) * width, 0.0f);
        for (int s = 0; s < span; ++s) {
            float *panel = packed.data() + s / 16 * width * 16 + s % 16;
            for (int k = 0; k < width; ++k) {
                panel[k * 16] = key[s * step + k];
            }
        }
        bias.assign(static_cast<std::size_t>(padded), -3.402823e38f);
        __builtin_memcpy(bias.data(), d + (batch * heads + head) * keys + low, static_cast<std::size_t>(span) * sizeof(float));
        scores.resize(static_cast<std::size_t>(count) * padded);
        for (int column = 0; column < padded; column += 16) {
            for (int r = 0; r < count; r += 6) {
                TileRows(count - r < 6 ? count - r : 6, query + r * step, step, 1, packed.data() + column * width, 16, width,
                         scores.data() + r * padded + column, padded);
            }
        }
        for (int q = 0; q < count; ++q) {
            float *row = scores.data() + q * padded;
            for (int s = 0; s < padded; ++s) {
                row[s] = row[s] * scale + bias[s];
            }
            if (radius >= 0) {
                const int begin = (top + q > radius ? top + q - radius : 0) - low;
                const int end = (top + q + radius + 1 < keys ? top + q + radius + 1 : keys) - low;
                for (int s = 0; s < begin; ++s) {
                    row[s] = -3.402823e38f;
                }
                for (int s = end; s < padded; ++s) {
                    row[s] = -3.402823e38f;
                }
            }
            F8 peaks = F8{} - 3.402823e38f, totals = {};
            for (int s = 0; s < padded; s += 8) {
                F8 part;
                Load(part, row + s);
                peaks = part > peaks ? part : peaks;
            }
            float peak = peaks[0];
            for (int lane = 1; lane < 8; ++lane) {
                peak = peaks[lane] > peak ? peaks[lane] : peak;
            }
            for (int s = 0; s < padded; s += 8) {
                F8 part;
                Load(part, row + s);
                part -= peak;
                Exp(part);
                totals += part;
                Store(row + s, part);
            }
            const float inverse = 1.0f / Total(totals);
            for (int s = 0; s < padded; ++s) {
                row[s] *= inverse;
            }
        }
        if (width % 16 == 0) {
            for (int column = 0; column < width; column += 16) {
                for (int r = 0; r < count; r += 6) {
                    TileRows(count - r < 6 ? count - r : 6, scores.data() + r * padded, padded, 1, value + column, step, span,
                             to + r * step + column, step);
                }
            }
        } else {
            for (int q = 0; q < count; ++q) {
                for (int k = 0; k < width; ++k) {
                    float sum = 0.0f;
                    for (int s = 0; s < span; ++s) {
                        sum += scores[static_cast<std::size_t>(q) * padded + s] * value[s * step + k];
                    }
                    to[q * step + k] = sum;
                }
            }
        }
    }
}

static constexpr Range kRanges[] = {
    Binary,
    Each<ct_unary>,
    Copy,
    Gather,
    GatherSum,
    Sum,
    Each<ct_softmax>,
    MatMul,
    Each<ct_rms_norm>,
    Each<ct_quantize_rows>,
    Attention,
    Each<ct_sequence_conv>,
    Each<ct_rotate>,
    Each<ct_topk>,
    Each<ct_scatter_add>,
};

#undef CT_RANGE
