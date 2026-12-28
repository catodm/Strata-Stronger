// flint_kernels.metal - float32 Metal kernels for the Flint lane, plus the half-reading attention
// kernels of the fp16 KV cache.
//
// The host lane dequantizes each streamed GGUF row with the shared scalar decoder into a shared
// float32 buffer, then runs these kernels. Keeping the dequantizer on the host means every GGUF
// type the CPU reference reads is available here too, without a duplicate codebook in MSL.
// All kernels are single-pass, one thread per output element or row; no threadgroup memory or
// barriers are used. Early, correctness-first implementation.

#include <metal_stdlib>
using namespace metal;

kernel void flint_squares(device const float* x [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          constant uint& n [[buffer(2)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    out[tid] = x[tid] * x[tid];
}

kernel void flint_sum(device const float* a [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]],
                      uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) acc += a[i];
    out[0] = acc;
}

kernel void flint_rmsnorm_apply(device const float* x [[buffer(0)]],
                                device const float* w [[buffer(1)]],
                                device const float* sum_sq [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant uint& n [[buffer(4)]],
                                constant float& eps [[buffer(5)]],
                                uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    const float scale = 1.0f / sqrt(sum_sq[0] / float(n) + eps);
    out[tid] = x[tid] * scale * w[tid];
}

kernel void flint_matvec_f32(device const float* w [[buffer(0)]],
                             device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]],
                             constant uint& rows [[buffer(3)]],
                             constant uint& cols [[buffer(4)]],
                             constant uint& out_offset [[buffer(5)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= rows) return;
    device const float* row = w + ulong(tid) * cols;
    float acc = 0.0f;
    for (uint i = 0; i < cols; ++i) acc += row[i] * x[i];
    y[out_offset + tid] = acc;
}

kernel void flint_swiglu(device const float* gate [[buffer(0)]],
                         device const float* up [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    const float g = gate[tid];
    out[tid] = (g / (1.0f + exp(-g))) * up[tid];
}

kernel void flint_axpy(device float* y [[buffer(0)]],
                       device const float* x [[buffer(1)]],
                       constant float& a [[buffer(2)]],
                       constant uint& n [[buffer(3)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    y[tid] += a * x[tid];
}

kernel void flint_softcap(device float* v [[buffer(0)]],
                          constant uint& n [[buffer(1)]],
                          constant float& cap [[buffer(2)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid >= n || cap <= 0.0f) return;
    v[tid] = cap * tanh(v[tid] / cap);
}

kernel void flint_rope(device float* v [[buffer(0)]],
                       constant uint& heads [[buffer(1)]],
                       constant uint& head_dim [[buffer(2)]],
                       constant float& pos [[buffer(3)]],
                       constant float& theta [[buffer(4)]],
                       constant uint& interleaved [[buffer(5)]],
                       uint tid [[thread_position_in_grid]]) {
    const uint half = head_dim / 2;
    if (tid >= heads * half) return;
    const uint h = tid / half;
    const uint i = tid % half;
    const float inv = 1.0f / pow(theta, (2.0f * float(i)) / float(head_dim));
    const float ang = pos * inv;
    const float c = cos(ang);
    const float s = sin(ang);
    device float* p = v + ulong(h) * head_dim;
    const uint a = interleaved ? 2 * i : i;
    const uint b = interleaved ? 2 * i + 1 : i + half;
    const float x0 = p[a];
    const float x1 = p[b];
    p[a] = x0 * c - x1 * s;
    p[b] = x0 * s + x1 * c;
}

kernel void flint_attn_scores(device const float* q [[buffer(0)]],
                              device const float* K [[buffer(1)]],
                              device float* scores [[buffer(2)]],
                              constant uint& pos [[buffer(3)]],
                              constant uint& first [[buffer(4)]],
                              constant uint& heads [[buffer(5)]],
                              constant uint& kv_heads [[buffer(6)]],
                              constant uint& head_dim [[buffer(7)]],
                              constant uint& kv_width [[buffer(8)]],
                              constant uint& max_pos [[buffer(9)]],
                              constant float& inv_sqrt [[buffer(10)]],
                              uint tid [[thread_position_in_grid]]) {
    const uint count = pos - first + 1;
    if (tid >= heads * count) return;
    const uint h = tid / count;
    const uint j = first + (tid % count);
    const uint kvh = h / (heads / kv_heads);
    device const float* qh = q + ulong(h) * head_dim;
    device const float* kj = K + ulong(j) * kv_width + ulong(kvh) * head_dim;
    float acc = 0.0f;
    for (uint i = 0; i < head_dim; ++i) acc += qh[i] * kj[i];
    scores[ulong(h) * max_pos + j] = acc * inv_sqrt;
}

// The fp16 KV cache: same math as flint_attn_scores with the keys stored as IEEE half (converted
// to float by the usual MSL arithmetic).
kernel void flint_attn_scores_h(device const float* q [[buffer(0)]],
                                device const half* K [[buffer(1)]],
                                device float* scores [[buffer(2)]],
                                constant uint& pos [[buffer(3)]],
                                constant uint& first [[buffer(4)]],
                                constant uint& heads [[buffer(5)]],
                                constant uint& kv_heads [[buffer(6)]],
                                constant uint& head_dim [[buffer(7)]],
                                constant uint& kv_width [[buffer(8)]],
                                constant uint& max_pos [[buffer(9)]],
                                constant float& inv_sqrt [[buffer(10)]],
                                uint tid [[thread_position_in_grid]]) {
    const uint count = pos - first + 1;
    if (tid >= heads * count) return;
    const uint h = tid / count;
    const uint j = first + (tid % count);
    const uint kvh = h / (heads / kv_heads);
    device const float* qh = q + ulong(h) * head_dim;
    device const half* kj = K + ulong(j) * kv_width + ulong(kvh) * head_dim;
    float acc = 0.0f;
    for (uint i = 0; i < head_dim; ++i) acc += qh[i] * float(kj[i]);
    scores[ulong(h) * max_pos + j] = acc * inv_sqrt;
}

kernel void flint_attn_softmax(device float* scores [[buffer(0)]],
                               device const float* sinks [[buffer(1)]],
                               constant uint& pos [[buffer(2)]],
                               constant uint& first [[buffer(3)]],
                               constant uint& heads [[buffer(4)]],
                               constant uint& max_pos [[buffer(5)]],
                               constant uint& has_sink [[buffer(6)]],
                               uint tid [[thread_position_in_grid]]) {
    if (tid >= heads) return;
    device float* s = scores + ulong(tid) * max_pos + first;
    const uint count = pos - first + 1;
    const float sink = has_sink ? sinks[tid] : -3.402823466e+38f;
    float top = sink;
    for (uint i = 0; i < count; ++i) top = fmax(top, s[i]);
    if (!(top > -3.402823466e+38f && top < 3.402823466e+38f)) return;
    const float sink_exp = has_sink ? exp(sink - top) : 0.0f;
    float denom = sink_exp;
    for (uint i = 0; i < count; ++i) {
        s[i] = exp(s[i] - top);
        denom += s[i];
    }
    if (denom <= 0.0f) return;
    for (uint i = 0; i < count; ++i) s[i] = s[i] / denom;
}

kernel void flint_attn_output(device const float* probs [[buffer(0)]],
                              device const float* V [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant uint& pos [[buffer(3)]],
                              constant uint& first [[buffer(4)]],
                              constant uint& heads [[buffer(5)]],
                              constant uint& kv_heads [[buffer(6)]],
                              constant uint& head_dim [[buffer(7)]],
                              constant uint& kv_width [[buffer(8)]],
                              constant uint& max_pos [[buffer(9)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= heads * head_dim) return;
    const uint h = tid / head_dim;
    const uint i = tid % head_dim;
    const uint kvh = h / (heads / kv_heads);
    float acc = 0.0f;
    for (uint j = first; j <= pos; ++j) {
        const float p = probs[ulong(h) * max_pos + j];
        acc += p * V[ulong(j) * kv_width + ulong(kvh) * head_dim + i];
    }
    out[tid] = acc;
}

// The fp16 KV cache: same math as flint_attn_output with the values stored as IEEE half.
kernel void flint_attn_output_h(device const float* probs [[buffer(0)]],
                                device const half* V [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant uint& pos [[buffer(3)]],
                                constant uint& first [[buffer(4)]],
                                constant uint& heads [[buffer(5)]],
                                constant uint& kv_heads [[buffer(6)]],
                                constant uint& head_dim [[buffer(7)]],
                                constant uint& kv_width [[buffer(8)]],
                                constant uint& max_pos [[buffer(9)]],
                                uint tid [[thread_position_in_grid]]) {
    if (tid >= heads * head_dim) return;
    const uint h = tid / head_dim;
    const uint i = tid % head_dim;
    const uint kvh = h / (heads / kv_heads);
    float acc = 0.0f;
    for (uint j = first; j <= pos; ++j) {
        const float p = probs[ulong(h) * max_pos + j];
        acc += p * float(V[ulong(j) * kv_width + ulong(kvh) * head_dim + i]);
    }
    out[tid] = acc;
}
