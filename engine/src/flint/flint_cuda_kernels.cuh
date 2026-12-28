// flint_cuda_kernels.cuh - the GPU kernels of the Flint lane, written so that each thread's work is
// independent of every other thread's.
//
// Why independent threads: a kernel that only reads its own inputs and writes its own output needs
// no shared memory and no barrier, so the same math runs under a host emulation loop, under CUDA,
// under AMD HIP, and under Intel SYCL. The Metal lane keeps its own kernel source file because it
// dequantizes rows on the host and runs float32 kernels there.
//
// The *_impl functions take the thread index explicitly. Each backend adds the thin launch
// wrapper it needs: __global__ entry points for CUDA/HIP, or ordinary inline functions for the
// SYCL/host-emulation FLINT_LAUNCH loops.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>

#include "flint_math.hpp"
#include "flint_quant_decode.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FLINT_GLOBAL __global__
#define FLINT_TID() (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x)
#define FLINT_KD __device__ inline
#define FLINT_LAUNCH(kernel, threads, ...)                                              \
    do {                                                                                \
        const long flint_n_ = static_cast<long>(threads);                               \
        if (flint_n_ > 0) {                                                             \
            kernel<<<static_cast<unsigned>((flint_n_ + 255) / 256), 256>>>(__VA_ARGS__); \
        }                                                                               \
    } while (0)

#elif defined(FLINT_SYCL)
#define FLINT_GLOBAL
#define FLINT_TID() (flint_tid_)
#define FLINT_KD inline
// The lambda captures the pointer and scalar arguments by value and calls the explicit-tid
// implementation. An in-order USM queue preserves launch order; device_synchronize() waits.
#define FLINT_LAUNCH(kernel, threads, ...)                                              \
    do {                                                                                \
        const long flint_n_ = static_cast<long>(threads);                               \
        if (flint_n_ > 0) {                                                             \
            const auto flint_args_ = std::make_tuple(__VA_ARGS__);                      \
            ::flint::sycl_queue().parallel_for(                                         \
                sycl::range<1>(static_cast<size_t>(flint_n_)),                          \
                [flint_args_](sycl::id<1> flint_id_) {                                  \
                    std::apply([&](auto... flint_a_) {                                  \
                        kernel(static_cast<long>(flint_id_[0]), flint_a_...);           \
                    }, flint_args_);                                                    \
                });                                                                     \
        }                                                                               \
    } while (0)

#else  // host emulation

#define FLINT_GLOBAL
#define FLINT_TID() (flint_tid_)
#define FLINT_KD inline
#define FLINT_LAUNCH(kernel, threads, ...)                                              \
    do {                                                                                \
        const long flint_n_ = static_cast<long>(threads);                               \
        for (long flint_tid_ = 0; flint_tid_ < flint_n_; ++flint_tid_) {                \
            kernel(flint_tid_, __VA_ARGS__);                                            \
        }                                                                               \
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
    FLINT_MEMCPY(&f, &bits, sizeof(f));
    return f;
}

// f32_to_f16 (the KV cache store's float32 -> IEEE half conversion) is flint_math.hpp's, shared
// with the Metal lane's host-side store.

FLINT_HD inline float bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    FLINT_MEMCPY(&f, &bits, sizeof(f));
    return f;
}

// ---- normalization ---------------------------------------------------------------------------------

FLINT_KD void squares_impl(long t, const float* x, float* out, int n) {
    if (t >= n) return;
    out[t] = x[t] * x[t];
}

FLINT_KD void sum_impl(long t, const float* a, float* out, int n) {
    if (t != 0) return;
    flint_acc acc = 0;
    for (int i = 0; i < n; ++i) acc += a[i];
    out[0] = static_cast<float>(acc);
}

FLINT_KD void rmsnorm_apply_impl(long t, const float* x, const float* w, const float* sum_sq, float* out, int n, float eps) {
    if (t >= n) return;
    const float scale = 1.0f / FLINT_SQRTF(sum_sq[0] / static_cast<float>(n) + eps);
    out[t] = x[t] * scale * w[t];
}

// ---- matrix-vector products: one thread per output row --------------------------------------------

FLINT_KD void matvec_f32_impl(long t, const float* w, const float* x, float* y, long rows, long cols, long first_row) {
    if (t >= rows) return;
    const float* row = w + (first_row + t) * cols;
    flint_acc acc = 0;
    for (long i = 0; i < cols; ++i) acc += static_cast<flint_acc>(row[i]) * x[i];
    y[t] = static_cast<float>(acc);
}

FLINT_KD void matvec_f16_impl(long t, const uint16_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    if (t >= rows) return;
    const uint16_t* row = w + (first_row + t) * cols;
    flint_acc acc = 0;
    for (long i = 0; i < cols; ++i) acc += static_cast<flint_acc>(f16_to_f32(row[i])) * x[i];
    y[t] = static_cast<float>(acc);
}

FLINT_KD void matvec_bf16_impl(long t, const uint16_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    if (t >= rows) return;
    const uint16_t* row = w + (first_row + t) * cols;
    flint_acc acc = 0;
    for (long i = 0; i < cols; ++i) acc += static_cast<flint_acc>(bf16_to_f32(row[i])) * x[i];
    y[t] = static_cast<float>(acc);
}

// Q8_0 rows: blocks of 32 values, each block a fp16 scale followed by 32 int8 values.
FLINT_KD void matvec_q8_0_impl(long t, const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    if (t >= rows) return;
    const uint8_t* row = w + (first_row + t) * (cols / 32) * 34;
    flint_acc acc = 0;
    for (long b = 0; b < cols / 32; ++b) {
        uint16_t h;
        FLINT_MEMCPY(&h, row, 2);
        const float d = f16_to_f32(h);
        const int8_t* q = reinterpret_cast<const int8_t*>(row + 2);
        flint_acc block = 0;
        for (int i = 0; i < 32; ++i) block += static_cast<flint_acc>(q[i]) * x[b * 32 + i];
        acc += block * d;
        row += 34;
    }
    y[t] = static_cast<float>(acc);
}

// Q4_0 rows: fp16 scale, 16 bytes of nibbles, value = (nibble - 8) * scale.
FLINT_KD void matvec_q4_0_impl(long t, const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    if (t >= rows) return;
    const uint8_t* row = w + (first_row + t) * (cols / 32) * 18;
    flint_acc acc = 0;
    for (long b = 0; b < cols / 32; ++b) {
        uint16_t h;
        FLINT_MEMCPY(&h, row, 2);
        const float d = f16_to_f32(h);
        const uint8_t* q = row + 2;
        flint_acc block = 0;
        for (int i = 0; i < 16; ++i) {
            block += (static_cast<flint_acc>(q[i] & 0x0f) - 8) * x[b * 32 + i];
            block += (static_cast<flint_acc>(q[i] >> 4) - 8) * x[b * 32 + i + 16];
        }
        acc += block * d;
        row += 18;
    }
    y[t] = static_cast<float>(acc);
}

// Q4_1 rows: fp16 scale, fp16 min, 16 bytes of nibbles, value = nibble * scale + min.
FLINT_KD void matvec_q4_1_impl(long t, const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row) {
    if (t >= rows) return;
    const uint8_t* row = w + (first_row + t) * (cols / 32) * 20;
    flint_acc acc = 0;
    for (long b = 0; b < cols / 32; ++b) {
        uint16_t hd, hm;
        FLINT_MEMCPY(&hd, row, 2);
        FLINT_MEMCPY(&hm, row + 2, 2);
        const float d = f16_to_f32(hd);
        const float mn = f16_to_f32(hm);
        const uint8_t* q = row + 4;
        flint_acc block = 0;
        for (int i = 0; i < 16; ++i) {
            block += static_cast<flint_acc>(q[i] & 0x0f) * x[b * 32 + i];
            block += static_cast<flint_acc>(q[i] >> 4) * x[b * 32 + i + 16];
        }
        acc += block * d;
        // Every element of the block carries the same min, so its contribution is min * sum(x).
        flint_acc sx = 0;
        for (int i = 0; i < 32; ++i) sx += x[b * 32 + i];
        acc += static_cast<flint_acc>(mn) * sx;
        row += 20;
    }
    y[t] = static_cast<float>(acc);
}

// Any format with block_elements(type) <= 256: decode one block at a time with the shared scalar
// decoder, then accumulate element by element, in the same order as the reference lane.
FLINT_KD void matvec_quant_impl(long t, const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row,
                                uint32_t type, long block_elems, long block_bytes_len) {
    if (t >= rows) return;
    const uint8_t* row = w + (first_row + t) * (cols / block_elems) * block_bytes_len;
    float decoded[256];
    flint_acc acc = 0;
    for (long b = 0; b < cols / block_elems; ++b) {
        quant::decode_block(type, row, decoded);
        const long base = b * block_elems;
        for (long i = 0; i < block_elems; ++i) acc += static_cast<flint_acc>(decoded[i]) * x[base + i];
        row += block_bytes_len;
    }
    y[t] = static_cast<float>(acc);
}

// ---- elementwise -----------------------------------------------------------------------------------

FLINT_KD void swiglu_impl(long t, const float* gate, const float* up, float* out, int n) {
    if (t >= n) return;
    out[t] = flint::silu(gate[t]) * up[t];
}

FLINT_KD void axpy_impl(long t, float* y, const float* x, float a, int n) {
    if (t >= n) return;
    y[t] += a * x[t];
}

FLINT_KD void softcap_impl(long t, float* v, int n, float cap) {
    if (t >= n || cap <= 0.0f) return;
    v[t] = cap * FLINT_TANHF(v[t] / cap);
}

// ---- RoPE: one thread per (head, pair) -------------------------------------------------------------

FLINT_KD void rope_impl(long t, float* v, int heads, int head_dim, float pos, float theta, int interleaved) {
    const int half = head_dim / 2;
    if (t >= static_cast<long>(heads) * half) return;
    const int h = static_cast<int>(t / half);
    const int i = static_cast<int>(t % half);
    const float inv = 1.0f / FLINT_POWF(theta, (2.0f * i) / static_cast<float>(head_dim));
    const float ang = pos * inv;
    const float c = FLINT_COSF(ang);
    const float s = FLINT_SINF(ang);
    float* p = v + static_cast<long>(h) * head_dim;
    const int a = interleaved ? 2 * i : i;
    const int b = interleaved ? 2 * i + 1 : i + half;
    const float x0 = p[a];
    const float x1 = p[b];
    p[a] = x0 * c - x1 * s;
    p[b] = x0 * s + x1 * c;
}

// ---- KV cache storage ------------------------------------------------------------------------------
//
// K and V are stored either as float32 or as IEEE half (`kh`/`vh` non-null selects half). The
// pointers passed to the attention kernels point at one layer's contiguous cache (resident fast
// path) or at one page segment (paged path); layout is [position][kv_head][head_dim].

FLINT_KD void kv_store_impl(long t, const float* src, float* dst_f, uint16_t* dst_h, int n) {
    if (t >= n) return;
    if (dst_h) {
        dst_h[t] = f32_to_f16(src[t]);
    } else if (dst_f) {
        dst_f[t] = src[t];
    }
}

// ---- attention: three passes, no shared memory ----------------------------------------------------
//
// scores is [head][position] with `max_pos` columns.

FLINT_KD void attn_scores_impl(long t, const float* q, const float* Kf, const uint16_t* Kh, float* scores, int pos, int first,
                               int heads, int kv_heads, int head_dim, int kv_width, int max_pos, float inv_sqrt) {
    const int count = pos - first + 1;
    if (t >= static_cast<long>(heads) * count) return;
    const int h = static_cast<int>(t / count);
    const int j = first + static_cast<int>(t % count);
    const int kvh = h / (heads / kv_heads);
    const float* qh = q + static_cast<long>(h) * head_dim;
    const long kbase = static_cast<long>(j) * kv_width + static_cast<long>(kvh) * head_dim;
    flint_acc acc = 0;
    if (Kh) {
        const uint16_t* kj = Kh + kbase;
        for (int i = 0; i < head_dim; ++i) acc += static_cast<flint_acc>(qh[i]) * f16_to_f32(kj[i]);
    } else {
        const float* kj = Kf + kbase;
        for (int i = 0; i < head_dim; ++i) acc += static_cast<flint_acc>(qh[i]) * kj[i];
    }
    scores[static_cast<long>(h) * max_pos + j] = static_cast<float>(acc) * inv_sqrt;
}

// Paged path: K/V point at the start of one segment of a page (cache layout [local][kv_width])
// and `pos` is the global position of local element 0.
FLINT_KD void attn_scores_page_impl(long t, const float* q, const float* Kf, const uint16_t* Kh, float* scores, int pos, int len,
                                    int heads, int kv_heads, int head_dim, int kv_width, int max_pos, float inv_sqrt) {
    if (t >= static_cast<long>(heads) * len) return;
    const int h = static_cast<int>(t / len);
    const int local = static_cast<int>(t % len);
    const int kvh = h / (heads / kv_heads);
    const int j = pos + local;
    const float* qh = q + static_cast<long>(h) * head_dim;
    const long kbase = static_cast<long>(local) * kv_width + static_cast<long>(kvh) * head_dim;
    flint_acc acc = 0;
    if (Kh) {
        const uint16_t* kj = Kh + kbase;
        for (int i = 0; i < head_dim; ++i) acc += static_cast<flint_acc>(qh[i]) * f16_to_f32(kj[i]);
    } else {
        const float* kj = Kf + kbase;
        for (int i = 0; i < head_dim; ++i) acc += static_cast<flint_acc>(qh[i]) * kj[i];
    }
    scores[static_cast<long>(h) * max_pos + j] = static_cast<float>(acc) * inv_sqrt;
}

FLINT_KD void attn_softmax_impl(long t, float* scores, const float* sinks, int pos, int first, int heads, int max_pos) {
    if (t >= heads) return;
    float* s = scores + t * max_pos + first;
    const float sink = sinks ? sinks[t] : -FLINT_INF;
    (void)softmax_with_sink(s, static_cast<uint32_t>(pos - first + 1), sink);
}

FLINT_KD void attn_output_impl(long t, const float* probs, const float* Vf, const uint16_t* Vh, float* out, int pos, int first,
                               int heads, int kv_heads, int head_dim, int kv_width, int max_pos) {
    if (t >= static_cast<long>(heads) * head_dim) return;
    const int h = static_cast<int>(t / head_dim);
    const int i = static_cast<int>(t % head_dim);
    const int kvh = h / (heads / kv_heads);
    flint_acc acc = 0;
    if (Vh) {
        for (int j = first; j <= pos; ++j) {
            const float p = probs[static_cast<long>(h) * max_pos + j];
            acc += static_cast<flint_acc>(p) * f16_to_f32(Vh[static_cast<long>(j) * kv_width + static_cast<long>(kvh) * head_dim + i]);
        }
    } else {
        for (int j = first; j <= pos; ++j) {
            const float p = probs[static_cast<long>(h) * max_pos + j];
            acc += static_cast<flint_acc>(p) * Vf[static_cast<long>(j) * kv_width + static_cast<long>(kvh) * head_dim + i];
        }
    }
    out[t] = static_cast<float>(acc);
}

FLINT_KD void attn_output_page_impl(long t, const float* probs, const float* Vf, const uint16_t* Vh, float* out, int pos, int len,
                                    int heads, int kv_heads, int head_dim, int kv_width, int max_pos, int accumulate) {
    if (t >= static_cast<long>(heads) * head_dim) return;
    const int h = static_cast<int>(t / head_dim);
    const int i = static_cast<int>(t % head_dim);
    const int kvh = h / (heads / kv_heads);
    flint_acc acc = accumulate ? static_cast<flint_acc>(out[t]) : 0;
    if (Vh) {
        for (int local = 0; local < len; ++local) {
            const float p = probs[static_cast<long>(h) * max_pos + (pos + local)];
            acc += static_cast<flint_acc>(p) * f16_to_f32(Vh[static_cast<long>(local) * kv_width + static_cast<long>(kvh) * head_dim + i]);
        }
    } else {
        for (int local = 0; local < len; ++local) {
            const float p = probs[static_cast<long>(h) * max_pos + (pos + local)];
            acc += static_cast<flint_acc>(p) * Vf[static_cast<long>(local) * kv_width + static_cast<long>(kvh) * head_dim + i];
        }
    }
    out[t] = static_cast<float>(acc);
}

// ---- backend entry points --------------------------------------------------------------------------

#if defined(__CUDACC__) || defined(__HIPCC__)

#define FLINT_KERNEL(name, params, args) FLINT_GLOBAL void name params { name##_impl args; }

FLINT_KERNEL(squares, (const float* x, float* out, int n), (FLINT_TID(), x, out, n))
FLINT_KERNEL(sum, (const float* a, float* out, int n), (FLINT_TID(), a, out, n))
FLINT_KERNEL(rmsnorm_apply, (const float* x, const float* w, const float* sum_sq, float* out, int n, float eps), (FLINT_TID(), x, w, sum_sq, out, n, eps))
FLINT_KERNEL(matvec_f32, (const float* w, const float* x, float* y, long rows, long cols, long first_row), (FLINT_TID(), w, x, y, rows, cols, first_row))
FLINT_KERNEL(matvec_f16, (const uint16_t* w, const float* x, float* y, long rows, long cols, long first_row), (FLINT_TID(), w, x, y, rows, cols, first_row))
FLINT_KERNEL(matvec_bf16, (const uint16_t* w, const float* x, float* y, long rows, long cols, long first_row), (FLINT_TID(), w, x, y, rows, cols, first_row))
FLINT_KERNEL(matvec_q8_0, (const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row), (FLINT_TID(), w, x, y, rows, cols, first_row))
FLINT_KERNEL(matvec_q4_0, (const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row), (FLINT_TID(), w, x, y, rows, cols, first_row))
FLINT_KERNEL(matvec_q4_1, (const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row), (FLINT_TID(), w, x, y, rows, cols, first_row))
FLINT_KERNEL(matvec_quant, (const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row, uint32_t type, long block_elems, long block_bytes_len),
             (FLINT_TID(), w, x, y, rows, cols, first_row, type, block_elems, block_bytes_len))
FLINT_KERNEL(swiglu, (const float* gate, const float* up, float* out, int n), (FLINT_TID(), gate, up, out, n))
FLINT_KERNEL(axpy, (float* y, const float* x, float a, int n), (FLINT_TID(), y, x, a, n))
FLINT_KERNEL(softcap, (float* v, int n, float cap), (FLINT_TID(), v, n, cap))
FLINT_KERNEL(rope, (float* v, int heads, int head_dim, float pos, float theta, int interleaved), (FLINT_TID(), v, heads, head_dim, pos, theta, interleaved))
FLINT_KERNEL(kv_store, (const float* src, float* dst_f, uint16_t* dst_h, int n), (FLINT_TID(), src, dst_f, dst_h, n))
FLINT_KERNEL(attn_scores, (const float* q, const float* Kf, const uint16_t* Kh, float* scores, int pos, int first, int heads, int kv_heads, int head_dim, int kv_width, int max_pos, float inv_sqrt),
             (FLINT_TID(), q, Kf, Kh, scores, pos, first, heads, kv_heads, head_dim, kv_width, max_pos, inv_sqrt))
FLINT_KERNEL(attn_scores_page, (const float* q, const float* Kf, const uint16_t* Kh, float* scores, int pos, int len, int heads, int kv_heads, int head_dim, int kv_width, int max_pos, float inv_sqrt),
             (FLINT_TID(), q, Kf, Kh, scores, pos, len, heads, kv_heads, head_dim, kv_width, max_pos, inv_sqrt))
FLINT_KERNEL(attn_softmax, (float* scores, const float* sinks, int pos, int first, int heads, int max_pos), (FLINT_TID(), scores, sinks, pos, first, heads, max_pos))
FLINT_KERNEL(attn_output, (const float* probs, const float* Vf, const uint16_t* Vh, float* out, int pos, int first, int heads, int kv_heads, int head_dim, int kv_width, int max_pos),
             (FLINT_TID(), probs, Vf, Vh, out, pos, first, heads, kv_heads, head_dim, kv_width, max_pos))
FLINT_KERNEL(attn_output_page, (const float* probs, const float* Vf, const uint16_t* Vh, float* out, int pos, int len, int heads, int kv_heads, int head_dim, int kv_width, int max_pos, int accumulate),
             (FLINT_TID(), probs, Vf, Vh, out, pos, len, heads, kv_heads, head_dim, kv_width, max_pos, accumulate))
#undef FLINT_KERNEL

#else  // SYCL and host emulation: FLINT_LAUNCH supplies the thread index

#define FLINT_ENTRY(name, params, args) inline void name params { name##_impl args; }

FLINT_ENTRY(squares, (long t, const float* x, float* out, int n), (t, x, out, n))
FLINT_ENTRY(sum, (long t, const float* a, float* out, int n), (t, a, out, n))
FLINT_ENTRY(rmsnorm_apply, (long t, const float* x, const float* w, const float* sum_sq, float* out, int n, float eps), (t, x, w, sum_sq, out, n, eps))
FLINT_ENTRY(matvec_f32, (long t, const float* w, const float* x, float* y, long rows, long cols, long first_row), (t, w, x, y, rows, cols, first_row))
FLINT_ENTRY(matvec_f16, (long t, const uint16_t* w, const float* x, float* y, long rows, long cols, long first_row), (t, w, x, y, rows, cols, first_row))
FLINT_ENTRY(matvec_bf16, (long t, const uint16_t* w, const float* x, float* y, long rows, long cols, long first_row), (t, w, x, y, rows, cols, first_row))
FLINT_ENTRY(matvec_q8_0, (long t, const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row), (t, w, x, y, rows, cols, first_row))
FLINT_ENTRY(matvec_q4_0, (long t, const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row), (t, w, x, y, rows, cols, first_row))
FLINT_ENTRY(matvec_q4_1, (long t, const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row), (t, w, x, y, rows, cols, first_row))
FLINT_ENTRY(matvec_quant, (long t, const uint8_t* w, const float* x, float* y, long rows, long cols, long first_row, uint32_t type, long block_elems, long block_bytes_len),
            (t, w, x, y, rows, cols, first_row, type, block_elems, block_bytes_len))
FLINT_ENTRY(swiglu, (long t, const float* gate, const float* up, float* out, int n), (t, gate, up, out, n))
FLINT_ENTRY(axpy, (long t, float* y, const float* x, float a, int n), (t, y, x, a, n))
FLINT_ENTRY(softcap, (long t, float* v, int n, float cap), (t, v, n, cap))
FLINT_ENTRY(rope, (long t, float* v, int heads, int head_dim, float pos, float theta, int interleaved), (t, v, heads, head_dim, pos, theta, interleaved))
FLINT_ENTRY(kv_store, (long t, const float* src, float* dst_f, uint16_t* dst_h, int n), (t, src, dst_f, dst_h, n))
FLINT_ENTRY(attn_scores, (long t, const float* q, const float* Kf, const uint16_t* Kh, float* scores, int pos, int first, int heads, int kv_heads, int head_dim, int kv_width, int max_pos, float inv_sqrt),
            (t, q, Kf, Kh, scores, pos, first, heads, kv_heads, head_dim, kv_width, max_pos, inv_sqrt))
FLINT_ENTRY(attn_scores_page, (long t, const float* q, const float* Kf, const uint16_t* Kh, float* scores, int pos, int len, int heads, int kv_heads, int head_dim, int kv_width, int max_pos, float inv_sqrt),
            (t, q, Kf, Kh, scores, pos, len, heads, kv_heads, head_dim, kv_width, max_pos, inv_sqrt))
FLINT_ENTRY(attn_softmax, (long t, float* scores, const float* sinks, int pos, int first, int heads, int max_pos), (t, scores, sinks, pos, first, heads, max_pos))
FLINT_ENTRY(attn_output, (long t, const float* probs, const float* Vf, const uint16_t* Vh, float* out, int pos, int first, int heads, int kv_heads, int head_dim, int kv_width, int max_pos),
            (t, probs, Vf, Vh, out, pos, first, heads, kv_heads, head_dim, kv_width, max_pos))
FLINT_ENTRY(attn_output_page, (long t, const float* probs, const float* Vf, const uint16_t* Vh, float* out, int pos, int len, int heads, int kv_heads, int head_dim, int kv_width, int max_pos, int accumulate),
            (t, probs, Vf, Vh, out, pos, len, heads, kv_heads, head_dim, kv_width, max_pos, accumulate))
#undef FLINT_ENTRY

#endif

}  // namespace kernels
}  // namespace flint
