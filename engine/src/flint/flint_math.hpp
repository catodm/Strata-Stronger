// flint_math.hpp - the small pieces of Flint's math, free of any tensor or file code.
//
// Everything the reference lane computes between "load a row" and "write a logit" lives here, so
// the unit tests can check each piece on its own with hand-computed values. The scalar and
// vector functions are compiled for the device as well when the file is built for CUDA, HIP or
// SYCL, so the GPU kernels and the CPU reference share one definition of the math.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if defined(FLINT_SYCL)
#include <sycl/sycl.hpp>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FLINT_HD __host__ __device__
#else
#define FLINT_HD
#endif

// Accumulation type: the CPU reference and CUDA/HIP lanes use double for closer parity with the
// reference; SYCL device code uses float so it also builds on Intel GPUs without FP64 hardware.
#if defined(FLINT_SYCL) && defined(__SYCL_DEVICE_ONLY__)
using flint_acc = float;
#else
using flint_acc = double;
#endif

// Math and byte helpers used by both host code and device kernels. SYCL device code calls the
// sycl:: overloads; CUDA/HIP and host builds use the C library functions. Plain `memcpy` is not a
// device function in SYCL, while clang's builtin is.
#if defined(FLINT_SYCL) && defined(__SYCL_DEVICE_ONLY__)
#define FLINT_SQRTF(x) sycl::sqrt(x)
#define FLINT_EXPF(x) sycl::exp(x)
#define FLINT_TANHF(x) sycl::tanh(x)
#define FLINT_POWF(x, y) sycl::pow((x), (y))
#define FLINT_COSF(x) sycl::cos(x)
#define FLINT_SINF(x) sycl::sin(x)
#define FLINT_FMAXF(x, y) sycl::fmax((x), (y))
#define FLINT_EXP(x) sycl::exp(x)
#define FLINT_INF (__builtin_inff())
#define FLINT_MEMCPY __builtin_memcpy
#elif defined(FLINT_SYCL)
#define FLINT_SQRTF(x) ::sqrtf(x)
#define FLINT_EXPF(x) ::expf(x)
#define FLINT_TANHF(x) ::tanhf(x)
#define FLINT_POWF(x, y) ::powf((x), (y))
#define FLINT_COSF(x) ::cosf(x)
#define FLINT_SINF(x) ::sinf(x)
#define FLINT_FMAXF(x, y) ::fmaxf((x), (y))
#define FLINT_EXP(x) ::exp(x)
#define FLINT_INF INFINITY
#define FLINT_MEMCPY ::memcpy
#else
#define FLINT_SQRTF(x) ::sqrtf(x)
#define FLINT_EXPF(x) ::expf(x)
#define FLINT_TANHF(x) ::tanhf(x)
#define FLINT_POWF(x, y) ::powf((x), (y))
#define FLINT_COSF(x) ::cosf(x)
#define FLINT_SINF(x) ::sinf(x)
#define FLINT_FMAXF(x, y) ::fmaxf((x), (y))
#define FLINT_EXP(x) ::exp(x)
#define FLINT_INF INFINITY
#define FLINT_MEMCPY ::memcpy
#endif

namespace flint {

// RMSNorm scale: 1 / sqrt(mean(x^2) + eps). Plain RMS, no 1+w.
FLINT_HD inline float rms_scale(const float* x, uint32_t n, float eps) {
    flint_acc ss = 0;
    for (uint32_t i = 0; i < n; ++i) ss += static_cast<flint_acc>(x[i]) * x[i];
    return 1.0f / FLINT_SQRTF(static_cast<float>(ss / n) + eps);
}

// out[i] = x[i] * rms_scale(x) * w[i]. `out` may alias `x`.
FLINT_HD inline void rmsnorm(const float* x, const float* w, float* out, uint32_t n, float eps) {
    const float s = rms_scale(x, n, eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * s * w[i];
}

FLINT_HD inline float silu(float z) { return z / (1.0f + FLINT_EXPF(-z)); }
FLINT_HD inline float sigmoid(float z) { return 1.0f / (1.0f + FLINT_EXPF(-z)); }

// RoPE on one head vector of `head_dim` values (head_dim must be even).
// interleaved = false: pairs (i, i + head_dim/2)   interleaved = true: pairs (2i, 2i+1)
FLINT_HD inline void rope_rotate(float* v, uint32_t head_dim, float pos, float theta, bool interleaved) {
    const uint32_t half = head_dim / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const float inv = 1.0f / FLINT_POWF(theta, (2.0f * i) / static_cast<float>(head_dim));
        const float ang = pos * inv;
        const float c = FLINT_COSF(ang);
        const float s = FLINT_SINF(ang);
        const uint32_t a = interleaved ? 2 * i : i;
        const uint32_t b = interleaved ? 2 * i + 1 : i + half;
        const float x0 = v[a];
        const float x1 = v[b];
        v[a] = x0 * c - x1 * s;
        v[b] = x0 * s + x1 * c;
    }
}

// Softmax over `n` scores plus one extra sink logit that has no value vector.
// Rewrites `scores` as probabilities and returns their sum, which is 1 - p(sink).
// `sink_logit` may be -infinity when the model has no sinks.
FLINT_HD inline flint_acc softmax_with_sink(float* scores, uint32_t n, float sink_logit) {
    // Written with explicit infinity comparisons so the same line compiles on the host and on the
    // device: a NaN `top` fails both comparisons and is treated as "nothing to normalize".
    const float inf = FLINT_INF;
    float top = sink_logit;
    for (uint32_t i = 0; i < n; ++i) top = FLINT_FMAXF(top, scores[i]);
    if (!(top < inf && top > -inf)) return 0;
    const bool has_sink = sink_logit < inf && sink_logit > -inf;
    const flint_acc sink_exp = has_sink ? FLINT_EXP(static_cast<flint_acc>(sink_logit - top)) : 0;
    flint_acc denom = sink_exp;
    for (uint32_t i = 0; i < n; ++i) {
        scores[i] = static_cast<float>(FLINT_EXP(static_cast<flint_acc>(scores[i] - top)));
        denom += scores[i];
    }
    if (denom <= 0) return 0;
    for (uint32_t i = 0; i < n; ++i) scores[i] = static_cast<float>(scores[i] / denom);
    return has_sink ? static_cast<flint_acc>(1) - sink_exp / denom : static_cast<flint_acc>(1);
}

// Round-to-nearest-even float32 -> IEEE half. A finite value that overflows the half range clamps
// to the largest finite half, so a stored key or value never turns into an infinity that would
// poison the attention softmax (an input infinity or NaN keeps its kind). Shared by the GPU
// kernels (KV cache store) and the Metal lane's host-side store.
FLINT_HD inline uint16_t f32_to_f16(float f) {
    uint32_t bits;
    FLINT_MEMCPY(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t man = bits & 0x7fffffu;
    if (exp == 0xffu) {
        if (man == 0) return static_cast<uint16_t>(sign | 0x7c00u);   // +/- infinity stays one
        return static_cast<uint16_t>(sign | 0x7e00u);                  // a NaN stays a NaN
    }
    if (exp == 0) return sign;                                         // a float32 subnormal rounds to signed zero
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 0x1f) return static_cast<uint16_t>(sign | 0x7bffu);       // overflow clamps to the largest finite half
    if (e <= 0) {
        if (e < -10) return sign;
        const uint32_t m = man | 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (h & 1u))) ++h;                 // round to nearest even
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(e) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    if ((h & 0x7c00u) == 0x7c00u) return static_cast<uint16_t>(sign | 0x7bffu);
    return static_cast<uint16_t>(sign | h);
}

struct RouteWeight {
    uint32_t expert = 0;
    float weight = 0.0f;
};

// Flint's router: sigmoid of the router logits, the top `k` of them, optionally renormalized over
// the selected experts, then multiplied by `scale`. Ties break towards the lower expert index.
// Host only: it allocates.
inline std::vector<RouteWeight> route_top_k(const float* router_logits, uint32_t n_experts, uint32_t k, bool normalize, float scale) {
    std::vector<std::pair<float, uint32_t>> scored(n_experts);
    for (uint32_t e = 0; e < n_experts; ++e) scored[e] = {sigmoid(router_logits[e]), e};
    const uint32_t take = std::min(k, n_experts);
    std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                      [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });
    double sum = 0.0;
    for (uint32_t i = 0; i < take; ++i) sum += scored[i].first;
    std::vector<RouteWeight> out(take);
    for (uint32_t i = 0; i < take; ++i) {
        out[i].expert = scored[i].second;
        const float w = normalize && sum > 0.0 ? static_cast<float>(scored[i].first / sum) : scored[i].first;
        out[i].weight = w * scale;
    }
    return out;
}

}  // namespace flint
