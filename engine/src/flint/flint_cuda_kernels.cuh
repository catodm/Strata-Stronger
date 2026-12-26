// flint_cuda_kernels.cuh - the GPU kernels of the Flint lane, written so that each thread's work is
// independent of every other thread's.
//
// Why independent threads: a kernel that only reads its own inputs and writes its own output needs
// no shared memory and no barrier, so the same source runs unchanged under a host emulation loop
// (one thread at a time) and under CUDA (thousands at a time). That lets the unit tests check the
// kernel math on a machine with no GPU, and it keeps the first CUDA lane easy to read. The tuned
// kernels with shared memory, tensor cores and fused passes come later.
//
// Compiled as CUDA when the build enables STRATA_ENABLE_CUDA; otherwise the emulation macros make
// this file ordinary C++.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "flint_math.hpp"
#include "flint_quant_decode.hpp"

#if defined(__CUDACC__)

#define FLINT_GLOBAL __global__
#define FLINT_TID() (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x)
#define FLINT_LAUNCH(kernel, threads, ...)                                              \
    do {                                                                                \
        const long flint_n_ = static_cast<long>(threads);                               \
        if (flint_n_ > 0) {                                                             \
            kernel<<<static_cast<unsigned>((flint_n_ + 255) / 256), 256>>>(__VA_ARGS__); \
        }                                                                               \
    } while (0)

#else  // host emulation

namespace flint {
// The index of the thread the emulation loop is currently running.
extern long flint_emulated_tid;
}  // namespace flint

#define FLINT_GLOBAL
#define FLINT_TID() (::flint::flint_emulated_tid)
#define FLINT_LAUNCH(kernel, threads, ...)                            \
    do {                                                              \
        const long flint_n_ = static_cast<long>(threads);             \
        for (::flint::flint_emulated_tid = 0; ::flint::flint_emulated_tid < flint_n_; ++::flint::flint_emulated_tid) { \
            kernel(__VA_ARGS__);                                      \
        }                                                             \
    } while (0)

#endif

namespace flint {
namespace kernels {

FLINT_HD inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            int e = -1;
            uint32_t m = man;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

FLINT_HD inline float bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// ---- normalization ---------------------------------------------------------------------------------

// One thread per element: out[i] = x[i]^2. The caller sums the squares next.
FLINT_GLOBAL void squares(const float* x, float* out, int n) {
    const long i = FLINT_TID();
    if (i >= n) return;
    out[i] = x[i] * x[i];
}

// One thread: out[0] = sum of a[0..n). Used for the sums of squares (n is a few thousand at most).
FLINT_GLOBAL void sum(const float* a, float* out, int n) {
    if (FLINT_TID() != 0) return;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += a[i];
    out[0] = static_cast<float>(acc);
}

// One thread per element: out[i] = x[i] * rsqrt(sum_sq / n + eps) * w[i].
FLINT_GLOBAL void rmsnorm_apply(const float* x, const float* w, const float* sum_sq, float* out, int n, float eps) {
    const long i = FLINT_TID();
    if (i >= n) return;
    const float scale = 1.0f / ::sqrtf(sum_sq[0] / static_cast<float>(n) + eps);
    out[i] = x[i] * scale * w[i];
}

// ---- matrix-vector products: one thread per output row --------------------------------------------

FLINT_GLOBAL void matvec_f32(const float* w, const float* x, float* y, long rows, long cols, long first_row) {
    const long r = FLINT_TID();
    if (r >= rows) return;
    const float* row = w + (first_row + r) * cols;
    double acc = 0.0;
    for (long i = 0; i < cols; ++i) acc += static_cast<double>(row[i]) * x[i];
    y[r] = static_cast<float>(acc);
}

FLINT_GLOBAL void matvec_f16(const uint16_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    const long r = FLINT_TID();
    if (r >= rows) return;
    const uint16_t* row = w + (first_row + r) * cols;
    double acc = 0.0;
    for (long i = 0; i < cols; ++i) acc += static_cast<double>(f16_to_f32(row[i])) * x[i];
    y[r] = static_cast<float>(acc);
}

FLINT_GLOBAL void matvec_bf16(const uint16_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    const long r = FLINT_TID();
    if (r >= rows) return;
    const uint16_t* row = w + (first_row + r) * cols;
    double acc = 0.0;
    for (long i = 0; i < cols; ++i) acc += static_cast<double>(bf16_to_f32(row[i])) * x[i];
    y[r] = static_cast<float>(acc);
}

// Q8_0 rows: blocks of 32 values, each block a fp16 scale followed by 32 int8 values.
FLINT_GLOBAL void matvec_q8_0(const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    const long r = FLINT_TID();
    if (r >= rows) return;
    const uint8_t* row = w + (first_row + r) * (cols / 32) * 34;
    double acc = 0.0;
    for (long b = 0; b < cols / 32; ++b) {
        uint16_t h;
        memcpy(&h, row, 2);
        const float d = f16_to_f32(h);
        const int8_t* q = reinterpret_cast<const int8_t*>(row + 2);
        double block = 0.0;
        for (int i = 0; i < 32; ++i) block += static_cast<double>(q[i]) * x[b * 32 + i];
        acc += block * d;
        row += 34;
    }
    y[r] = static_cast<float>(acc);
}

// Q4_0 rows: fp16 scale, 16 bytes of nibbles, value = (nibble - 8) * scale.
FLINT_GLOBAL void matvec_q4_0(const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    const long r = FLINT_TID();
    if (r >= rows) return;
    const uint8_t* row = w + (first_row + r) * (cols / 32) * 18;
    double acc = 0.0;
    for (long b = 0; b < cols / 32; ++b) {
        uint16_t h;
        memcpy(&h, row, 2);
        const float d = f16_to_f32(h);
        const uint8_t* q = row + 2;
        double block = 0.0;
        for (int i = 0; i < 16; ++i) {
            block += (static_cast<double>(q[i] & 0x0f) - 8.0) * x[b * 32 + i];
            block += (static_cast<double>(q[i] >> 4) - 8.0) * x[b * 32 + i + 16];
        }
        acc += block * d;
        row += 18;
    }
    y[r] = static_cast<float>(acc);
}

// Q4_1 rows: fp16 scale, fp16 min, 16 bytes of nibbles, value = nibble * scale + min.
FLINT_GLOBAL void matvec_q4_1(const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    const long r = FLINT_TID();
    if (r >= rows) return;
    const uint8_t* row = w + (first_row + r) * (cols / 32) * 20;
    double acc = 0.0;
    for (long b = 0; b < cols / 32; ++b) {
        uint16_t hd, hm;
        memcpy(&hd, row, 2);
        memcpy(&hm, row + 2, 2);
        const float d = f16_to_f32(hd);
        const float mn = f16_to_f32(hm);
        const uint8_t* q = row + 4;
        double block = 0.0;
        for (int i = 0; i < 16; ++i) {
            block += static_cast<double>(q[i] & 0x0f) * x[b * 32 + i];
            block += static_cast<double>(q[i] >> 4) * x[b * 32 + i + 16];
        }
        acc += block * d;
        // Every element of the block carries the same min, so its contribution is min * sum(x).
        double sx = 0.0;
        for (int i = 0; i < 32; ++i) sx += x[b * 32 + i];
        acc += static_cast<double>(mn) * sx;
        row += 20;
    }
    y[r] = static_cast<float>(acc);
}

// Any format with block_elements(type) <= 256: decode one block at a time with the shared scalar
// decoder, then accumulate element by element in double, in the same order as the reference lane.
FLINT_GLOBAL void matvec_quant(const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row,
                               uint32_t type, long block_elems, long block_bytes_len) {
    const long r = FLINT_TID();
    if (r >= rows) return;
    const uint8_t* row = w + (first_row + r) * (cols / block_elems) * block_bytes_len;
    float decoded[256];
    double acc = 0.0;
    for (long b = 0; b < cols / block_elems; ++b) {
        quant::decode_block(type, row, decoded);
        const long base = b * block_elems;
        for (long i = 0; i < block_elems; ++i) acc += static_cast<double>(decoded[i]) * x[base + i];
        row += block_bytes_len;
    }
    y[r] = static_cast<float>(acc);
}

// ---- elementwise -----------------------------------------------------------------------------------

FLINT_GLOBAL void swiglu(const float* gate, const float* up, float* out, int n) {
    const long i = FLINT_TID();
    if (i >= n) return;
    out[i] = silu(gate[i]) * up[i];
}

FLINT_GLOBAL void axpy(float* y, const float* x, float a, int n) {
    const long i = FLINT_TID();
    if (i >= n) return;
    y[i] += a * x[i];
}

FLINT_GLOBAL void softcap(float* v, int n, float cap) {
    const long i = FLINT_TID();
    if (i >= n || cap <= 0.0f) return;
    v[i] = cap * ::tanhf(v[i] / cap);
}

// ---- RoPE: one thread per (head, pair) -------------------------------------------------------------

FLINT_GLOBAL void rope(float* v, int heads, int head_dim, float pos, float theta, int interleaved) {
    const long t = FLINT_TID();
    const int half = head_dim / 2;
    if (t >= static_cast<long>(heads) * half) return;
    const int h = static_cast<int>(t / half);
    const int i = static_cast<int>(t % half);
    const float inv = 1.0f / ::powf(theta, (2.0f * i) / static_cast<float>(head_dim));
    const float ang = pos * inv;
    const float c = ::cosf(ang);
    const float s = ::sinf(ang);
    float* p = v + static_cast<long>(h) * head_dim;
    const int a = interleaved ? 2 * i : i;
    const int b = interleaved ? 2 * i + 1 : i + half;
    const float x0 = p[a];
    const float x1 = p[b];
    p[a] = x0 * c - x1 * s;
    p[b] = x0 * s + x1 * c;
}

// ---- attention: three passes, no shared memory ----------------------------------------------------
//
// K and V are laid out [position][kv_head][head_dim] for one layer, `stride` floats apart.
// scores is [head][position] with `max_pos` columns.

// One thread per (head, position): the scaled dot product of a query head with one key.
FLINT_GLOBAL void attn_scores(const float* q, const float* K, float* scores, int pos, int first, int heads, int kv_heads,
                                     int head_dim, int kv_width, int max_pos, float inv_sqrt) {
    const long t = FLINT_TID();
    const int count = pos - first + 1;
    if (t >= static_cast<long>(heads) * count) return;
    const int h = static_cast<int>(t / count);
    const int j = first + static_cast<int>(t % count);
    const int kvh = h / (heads / kv_heads);
    const float* qh = q + static_cast<long>(h) * head_dim;
    const float* kj = K + static_cast<long>(j) * kv_width + static_cast<long>(kvh) * head_dim;
    double acc = 0.0;
    for (int i = 0; i < head_dim; ++i) acc += static_cast<double>(qh[i]) * kj[i];
    scores[static_cast<long>(h) * max_pos + j] = static_cast<float>(acc) * inv_sqrt;
}

// One thread per head: softmax over the window plus the learned sink logit.
FLINT_GLOBAL void attn_softmax(float* scores, const float* sinks, int pos, int first, int heads, int max_pos) {
    const long h = FLINT_TID();
    if (h >= heads) return;
    float* s = scores + h * max_pos + first;
    const float sink = sinks ? sinks[h] : -INFINITY;
    softmax_with_sink(s, static_cast<uint32_t>(pos - first + 1), sink);
}

// One thread per (head, dimension): the probability-weighted sum of the values.
FLINT_GLOBAL void attn_output(const float* probs, const float* V, float* out, int pos, int first, int heads, int kv_heads,
                                     int head_dim, int kv_width, int max_pos) {
    const long t = FLINT_TID();
    if (t >= static_cast<long>(heads) * head_dim) return;
    const int h = static_cast<int>(t / head_dim);
    const int i = static_cast<int>(t % head_dim);
    const int kvh = h / (heads / kv_heads);
    double acc = 0.0;
    for (int j = first; j <= pos; ++j) {
        const float p = probs[static_cast<long>(h) * max_pos + j];
        acc += static_cast<double>(p) * V[static_cast<long>(j) * kv_width + static_cast<long>(kvh) * head_dim + i];
    }
    out[t] = static_cast<float>(acc);
}

}  // namespace kernels
}  // namespace flint
