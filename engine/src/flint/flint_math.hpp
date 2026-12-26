// flint_math.hpp - the small pieces of Flint's math, free of any tensor or file code.
//
// Everything the reference lane computes between "load a row" and "write a logit" lives here, so
// the unit tests can check each piece on its own with hand-computed values. The scalar and
// vector functions are compiled for the device as well when the file is built as CUDA, so the GPU
// kernels and the CPU reference share one definition of the math.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#if defined(__CUDACC__)
#define FLINT_HD __host__ __device__
#else
#define FLINT_HD
#endif

namespace flint {

// RMSNorm scale: 1 / sqrt(mean(x^2) + eps). Plain RMS, no 1+w.
FLINT_HD inline float rms_scale(const float* x, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    return 1.0f / ::sqrtf(static_cast<float>(ss / n) + eps);
}

// out[i] = x[i] * rms_scale(x) * w[i]. `out` may alias `x`.
FLINT_HD inline void rmsnorm(const float* x, const float* w, float* out, uint32_t n, float eps) {
    const float s = rms_scale(x, n, eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * s * w[i];
}

FLINT_HD inline float silu(float z) { return z / (1.0f + ::expf(-z)); }
FLINT_HD inline float sigmoid(float z) { return 1.0f / (1.0f + ::expf(-z)); }

// RoPE on one head vector of `head_dim` values (head_dim must be even).
// interleaved = false: pairs (i, i + head_dim/2)   interleaved = true: pairs (2i, 2i+1)
FLINT_HD inline void rope_rotate(float* v, uint32_t head_dim, float pos, float theta, bool interleaved) {
    const uint32_t half = head_dim / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const float inv = 1.0f / ::powf(theta, (2.0f * i) / static_cast<float>(head_dim));
        const float ang = pos * inv;
        const float c = ::cosf(ang);
        const float s = ::sinf(ang);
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
FLINT_HD inline double softmax_with_sink(float* scores, uint32_t n, float sink_logit) {
    // Written with explicit infinity comparisons so the same line compiles on the host and on the
    // device: a NaN `top` fails both comparisons and is treated as "nothing to normalize".
    const float inf = INFINITY;
    float top = sink_logit;
    for (uint32_t i = 0; i < n; ++i) top = ::fmaxf(top, scores[i]);
    if (!(top < inf && top > -inf)) return 0.0;
    const bool has_sink = sink_logit < inf && sink_logit > -inf;
    const double sink_exp = has_sink ? ::exp(static_cast<double>(sink_logit - top)) : 0.0;
    double denom = sink_exp;
    for (uint32_t i = 0; i < n; ++i) {
        scores[i] = static_cast<float>(::exp(static_cast<double>(scores[i] - top)));
        denom += scores[i];
    }
    if (denom <= 0.0) return 0.0;
    for (uint32_t i = 0; i < n; ++i) scores[i] = static_cast<float>(scores[i] / denom);
    return has_sink ? 1.0 - sink_exp / denom : 1.0;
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
