//
// Created by Dottik on 24/12/2026.
//
// One source for every device: compiled as host C++ by Cpu.cpp, and at run time as HIP, CUDA or Metal source. The
// includer defines CT_KERNEL(name), CT_IN, CT_OUT and CT_PARAMS. A kernel computes work item `i` of its grid.

// out = a (op) b over a rank-4 broadcast. n: out dims [0,4), a strides [4,8), b strides [8,12), [12] op.
CT_KERNEL(ct_binary) {
    int rest = i, x = 0, y = 0;
    for (int axis = 3; axis >= 0; --axis) {
        const int at = rest % p.n[axis];
        rest /= p.n[axis];
        x += at * p.n[4 + axis];
        y += at * p.n[8 + axis];
    }
    const float l = a[x], r = b[y];
    const int op = p.n[12];
    out[i] = op == 0 ? l + r : op == 1 ? l - r : op == 2 ? l * r : l / r;
}

CT_KERNEL(ct_unary) {
    const float x = a[i];
    const int op = p.n[0];
    float y;
    if (op == 0) {
        y = x * p.f[0];
    } else if (op == 1) {
        y = x + p.f[0];
    } else if (op == 2) {
        y = exp(x);
    } else if (op == 3) {
        y = pow(x, p.f[0]);
    } else if (op == 4) {
        y = 1.0f / (1.0f + exp(-x));
    } else if (op == 5) {
        y = x / (1.0f + exp(-x));
    } else {
        y = fmin(fmax(x, p.f[0]), p.f[1]);
    }
    out[i] = y;
}

// Blocks of n[0] values, one every n[1] of `out` from n[2] and one every n[3] of `a` from n[4].
CT_KERNEL(ct_copy) {
    const int block = i / p.n[0], at = i % p.n[0];
    out[block * p.n[1] + p.n[2] + at] = a[block * p.n[3] + p.n[4] + at];
}

// out[row] = a[b[row]], n[0] columns.
CT_KERNEL(ct_gather) {
    const int row = i / p.n[0], column = i % p.n[0];
    out[i] = a[(int)b[row] * p.n[0] + column];
}

// out[row] = sum_k c[row, k] * a[b[row, k]]. n: k count, columns.
CT_KERNEL(ct_gather_sum) {
    const int terms = p.n[0], columns = p.n[1], row = i / columns, column = i % columns;
    float total = 0.0f;
    for (int k = 0; k < terms; ++k) {
        total += c[row * terms + k] * a[(int)b[row * terms + k] * columns + column];
    }
    out[i] = total;
}

// Sum over the middle axis of {outer, n[0], n[1]}.
CT_KERNEL(ct_sum) {
    const int length = p.n[0], inner = p.n[1], outer = i / inner, at = i % inner;
    float total = 0.0f;
    for (int k = 0; k < length; ++k) {
        total += a[(outer * length + k) * inner + at];
    }
    out[i] = total;
}

// Softmax over the middle axis of {outer, n[0], n[1]}; one item per line.
CT_KERNEL(ct_softmax) {
    const int length = p.n[0], inner = p.n[1], base = (i / inner) * length * inner + i % inner;
    float peak = -3.402823e38f, total = 0.0f;
    for (int k = 0; k < length; ++k) {
        peak = fmax(peak, a[base + k * inner]);
    }
    for (int k = 0; k < length; ++k) {
        const float value = exp(a[base + k * inner] - peak);
        out[base + k * inner] = value;
        total += value;
    }
    for (int k = 0; k < length; ++k) {
        out[base + k * inner] /= total;
    }
}

// out[r, c] = sum_k a[r * ar + k * ak] * b[c * bc + k * bk], 16 columns per item.
// n: rows, columns, terms, ar, ak, bc, bk, rows per batch (0: one batch), a step and b step between batches.
CT_KERNEL(ct_matmul) {
    const int columns = p.n[1], terms = p.n[2], ar = p.n[3], ak = p.n[4], bc = p.n[5], bk = p.n[6];
    const int chunks = (columns + 15) / 16, row = i / chunks, first = (i % chunks) * 16;
    const int per = p.n[7] > 0 ? p.n[7] : p.n[0], batch = row / per;
    const float *left_rows = a + batch * p.n[8] + row % per * ar, *right = b + batch * p.n[9];
    const int count = columns - first < 16 ? columns - first : 16;
    float total[16];
    for (int j = 0; j < 16; ++j) {
        total[j] = 0.0f;
    }
    if (bk == 1) {
        for (int j = 0; j < count; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < terms; ++k) {
                CT_REASSOCIATE
                sum += left_rows[k * ak] * right[(first + j) * bc + k];
            }
            total[j] = sum;
        }
    } else {
        for (int k = 0; k < terms; ++k) {
            const float left = left_rows[k * ak];
            for (int j = 0; j < count; ++j) {
                total[j] += left * right[(first + j) * bc + k * bk];
            }
        }
    }
    for (int j = 0; j < count; ++j) {
        out[row * columns + first + j] = total[j];
    }
}

// One row per item. a: input, b: weight, c: shift, d: table, e: table row per input row. n: columns, shift?, table?.
CT_KERNEL(ct_rms_norm) {
    const int columns = p.n[0], start = i * columns;
    const float offset = p.f[0], eps = p.f[1];
    float total = 0.0f;
    for (int k = 0; k < columns; ++k) {
        CT_REASSOCIATE
        total += a[start + k] * a[start + k];
    }
    const float inverse = 1.0f / sqrt(total / (float)columns + eps);
    for (int k = 0; k < columns; ++k) {
        float value = a[start + k] * inverse * (b[k] + offset);
        if (p.n[1] != 0) {
            value += c[k];
        }
        if (p.n[2] != 0) {
            value += d[(int)e[i] * columns + k];
        }
        out[start + k] = value;
    }
}

// One row of n[0] columns per item.
CT_KERNEL(ct_quantize_rows) {
    const int columns = p.n[0], start = i * columns;
    const float limit = p.f[0];
    float peak = 0.0f;
    for (int k = 0; k < columns; ++k) {
        peak = fmax(peak, fabs(a[start + k]));
    }
    const float scale = fmax(peak, 1e-8f) * (1.0f / limit), inverse = 1.0f / scale;
    for (int k = 0; k < columns; ++k) {
        out[start + k] = fmin(fmax(rint(a[start + k] * inverse), -limit), limit) * scale;
    }
}

// One {batch, token, head} per item. a: query, b: key, c: value, d: mask [batch * head, keys].
// n: tokens, heads, head width (at most 128), keys, window radius (negative: every key).
CT_KERNEL(ct_attention) {
    const int tokens = p.n[0], heads = p.n[1], width = p.n[2], keys = p.n[3], radius = p.n[4];
    const int head = i % heads, token = (i / heads) % tokens, batch = i / (heads * tokens);
    const float scale = p.f[0];
    int first = 0, last = keys;
    if (radius >= 0) {
        first = token > radius ? token - radius : 0;
        last = token + radius + 1 < keys ? token + radius + 1 : keys;
    }
    float result[128];
    for (int k = 0; k < width; ++k) {
        result[k] = 0.0f;
    }
    const int query = i * width, mask = (batch * heads + head) * keys;
    float peak = -3.402823e38f, total = 0.0f;
    for (int s = first; s < last; ++s) {
        const int entry = ((batch * keys + s) * heads + head) * width;
        float score = 0.0f;
        for (int k = 0; k < width; ++k) {
            CT_REASSOCIATE
            score += a[query + k] * b[entry + k];
        }
        score = score * scale + d[mask + s];
        // Softmax in one pass: what was accumulated is rescaled whenever a larger score shows up.
        if (score > peak) {
            const float shrink = exp(peak - score);
            total *= shrink;
            for (int k = 0; k < width; ++k) {
                result[k] *= shrink;
            }
            peak = score;
        }
        const float weight = exp(score - peak);
        total += weight;
        for (int k = 0; k < width; ++k) {
            result[k] += weight * c[entry + k];
        }
    }
    for (int k = 0; k < width; ++k) {
        out[query + k] = result[k] / total;
    }
}

// a {b, t, c}, b {c, taps}. n: t, c, taps.
CT_KERNEL(ct_sequence_conv) {
    const int length = p.n[0], channels = p.n[1], taps = p.n[2];
    const int row = i / channels, channel = i % channels, start = row / length * length, at = row - start;
    float total = 0.0f;
    for (int tap = 0; tap < taps; ++tap) {
        const int source = at + tap - taps / 2;
        if (source >= 0 && source < length) {
            total += a[(start + source) * channels + channel] * b[channel * taps + tap];
        }
    }
    out[i] = total;
}

// One pair per item. n: width, rows of the turn per token (heads for rope, 0 when the turn has a's shape), tokens.
CT_KERNEL(ct_rotate) {
    const int width = p.n[0], middle = width / 2, row = i / middle, pair = i % middle;
    const int turn = p.n[1] == 0 ? row : (row / p.n[1]) % p.n[2];
    const float x = a[row * width + pair], y = a[row * width + middle + pair];
    const float cosine = b[turn * width + pair], sine = b[turn * width + middle + pair];
    out[row * width + pair] = x * cosine - y * sine;
    out[row * width + middle + pair] = y * cosine + x * sine;
}

// One row of n[0] values per item; its n[1] (at most 32) largest, then their columns. Equal values keep column order.
CT_KERNEL(ct_topk) {
    const int columns = p.n[0], count = p.n[1], start = i * columns;
    float best[32], floor = -3.402823e38f;
    int where[32], held = 0;
    for (int column = 0; column < columns; ++column) {
        const float value = a[start + column];
        if (held == count && !(value > floor)) {
            continue;
        }
        int at = held < count ? held++ : count - 1;
        for (; at > 0 && value > best[at - 1]; --at) {
            best[at] = best[at - 1];
            where[at] = where[at - 1];
        }
        best[at] = value;
        where[at] = column;
        floor = best[held - 1];
    }
    for (int rank = 0; rank < count; ++rank) {
        out[i * 2 * count + rank] = best[rank];
        out[i * 2 * count + count + rank] = (float)where[rank];
    }
}

// One distinct cell (b row, c column) per item: out = a + d there; `out` already holds a. n: columns.
CT_KERNEL(ct_scatter_add) {
    const int cell = (int)b[i] * p.n[0] + (int)c[i];
    out[cell] = a[cell] + d[i];
}
