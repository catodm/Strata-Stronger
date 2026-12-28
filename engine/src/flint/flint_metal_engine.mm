// flint_metal_engine.mm - Apple Silicon Metal lane for the Flint engine.
//
// Cleanroom implementation without hardware validation in this build. The lane keeps the same
// forward-pass structure as flint_gpu_engine.cpp. Each streamed GGUF row is decoded on the host by
// the shared scalar decoder (flint_ref.hpp load_row) into a shared float32 staging buffer, then
// dequantized rows are multiplied by a Metal float32 matvec kernel. All other kernels (RMSNorm,
// elementwise, RoPE, attention) live in metal/flint_kernels.metal and are compiled at start-up
// from the embedded source. All device buffers use MTLResourceStorageModeShared (unified memory),
// so host reads/writes and command-buffer dispatch see the same bytes.
//
// The KV cache: --kv fp16 stores keys and values as IEEE half (converted on the host by the shared
// f32_to_f16 and read back by half-reading attention kernels); --kv auto keeps float32 while the
// whole cache fits the device's recommended working set, else switches to half. Apple Silicon has
// one memory pool, so there is no separate RAM to spill pages to: the cache stays resident in one
// piece (the CUDA/HIP/SYCL lane's paged swap has no Metal counterpart yet) and rewind() is what
// the serve lane's prefix reuse uses.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "flint_gpu_engine.hpp"
#include "flint_kernels_embedded.h"
#include "flint_math.hpp"
#include "flint_quant_decode.hpp"
#include "flint_ref.hpp"

namespace flint {
namespace {

struct MetalBuffer {
    id<MTLBuffer> buf = nil;
    size_t bytes = 0;

    MetalBuffer(id<MTLDevice> dev, size_t n) : bytes(n ? n : 1) {
        buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) throw std::runtime_error("Metal buffer allocation failed");
    }
    void* data() { return buf.contents; }
    const void* data() const { return buf.contents; }
    size_t size() const { return bytes; }
};

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSString* ns = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (!fn) throw std::runtime_error(std::string("Metal kernel missing: ") + name);
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        std::string why = err ? std::string(err.localizedDescription.UTF8String) : "unknown error";
        throw std::runtime_error(std::string("Metal pipeline ") + name + " failed: " + why);
    }
    return pso;
}

}  // namespace

struct GpuEngine::Impl {
    struct Binding {
        const uint8_t* base;
        size_t bytes;
        id<MTLBuffer> buf;
    };

    const Model& m_;
    const Weights& w_;
    const Geometry& g_;
    GpuOptions opt_;
    uint32_t pos_ = 0;
    std::vector<float> logits_;

    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> p_squares_ = nil, p_sum_ = nil, p_rmsnorm_ = nil, p_matvec_ = nil;
    id<MTLComputePipelineState> p_swiglu_ = nil, p_axpy_ = nil, p_softcap_ = nil, p_rope_ = nil;
    id<MTLComputePipelineState> p_scores_ = nil, p_scores_h_ = nil, p_softmax_ = nil, p_attn_out_ = nil, p_attn_out_h_ = nil;
    std::vector<Binding> bindings_;
    size_t device_bytes_ = 0;
    bool kv_fp16_ = false;   // the cache's actual storage, picked in the constructor

    std::unique_ptr<MetalBuffer> d_x_, d_h_, d_q_, d_k_, d_v_, d_attn_, d_o_, d_f_;
    std::unique_ptr<MetalBuffer> d_gate_, d_up_, d_act_, d_down_, d_scratch_, d_sum_, d_normw_, d_router_, d_sinks_;
    std::unique_ptr<MetalBuffer> d_logits_, d_scores_, d_kcache_, d_vcache_, d_wbuf_, d_sactpad_;

    Impl(const Model& m, const Weights& w, const GpuOptions& opt) : m_(m), w_(w), g_(w.geometry()), opt_(opt) {
        if (g_.gating_func != 2) {
            throw std::runtime_error("the Metal lane implements the sigmoid router (expert_gating_func 2); this file says " +
                                     std::to_string(g_.gating_func));
        }
        if (opt_.max_positions == 0) throw std::runtime_error("max_positions must be at least 1");
        if (opt_.max_positions > g_.context) opt_.max_positions = g_.context;

        dev_ = MTLCreateSystemDefaultDevice();
        if (!dev_) throw std::runtime_error("Metal is not available on this Mac");
        queue_ = [dev_ newCommandQueue];
        if (!queue_) throw std::runtime_error("could not create a Metal command queue");
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kFlintMetalKernelSource];
        id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            std::string why = err ? std::string(err.localizedDescription.UTF8String) : "unknown error";
            throw std::runtime_error("Metal kernel compilation failed: " + why);
        }
        p_squares_ = make_pipeline(dev_, lib, "flint_squares");
        p_sum_ = make_pipeline(dev_, lib, "flint_sum");
        p_rmsnorm_ = make_pipeline(dev_, lib, "flint_rmsnorm_apply");
        p_matvec_ = make_pipeline(dev_, lib, "flint_matvec_f32");
        p_swiglu_ = make_pipeline(dev_, lib, "flint_swiglu");
        p_axpy_ = make_pipeline(dev_, lib, "flint_axpy");
        p_softcap_ = make_pipeline(dev_, lib, "flint_softcap");
        p_rope_ = make_pipeline(dev_, lib, "flint_rope");
        p_scores_ = make_pipeline(dev_, lib, "flint_attn_scores");
        p_scores_h_ = make_pipeline(dev_, lib, "flint_attn_scores_h");
        p_softmax_ = make_pipeline(dev_, lib, "flint_attn_softmax");
        p_attn_out_ = make_pipeline(dev_, lib, "flint_attn_output");
        p_attn_out_h_ = make_pipeline(dev_, lib, "flint_attn_output_h");

        const size_t H = g_.hidden;
        const size_t q = static_cast<size_t>(g_.heads) * g_.head_dim;
        const size_t kv = g_.kv_width();
        const size_t ffn_max = std::max<size_t>({g_.dense_ffn, g_.expert_ffn, g_.shared_expert_ffn});
        const size_t scratch = std::max<size_t>({H, q, kv, g_.head_dim});
        d_x_ = make(H);
        d_h_ = make(H);
        d_q_ = make(q);
        d_k_ = make(kv);
        d_v_ = make(kv);
        d_attn_ = make(q);
        d_o_ = make(H);
        d_f_ = make(H);
        d_gate_ = make(ffn_max);
        d_up_ = make(ffn_max);
        d_act_ = make(ffn_max);
        d_down_ = make(H);
        d_scratch_ = make(scratch);
        d_sum_ = make(1);
        d_normw_ = make(std::max<size_t>(H, g_.head_dim));
        d_router_ = make(g_.experts);
        d_sinks_ = make(g_.heads);
        d_logits_ = make(g_.vocab);
        d_scores_ = make(static_cast<size_t>(g_.heads) * opt_.max_positions);

        // KV cache storage. An explicit byte cap is honoured as a format choice only (fp32 cache
        // up to the cap, else half): unified memory has no second pool to spill pages into. Auto
        // keeps float32 while the whole cache fits the recommended working set, else goes half.
        const size_t cache_rows = static_cast<size_t>(g_.layers) * opt_.max_positions * kv;
        const size_t cache_f32 = cache_rows * sizeof(float);
        const size_t cache_f16 = cache_rows * sizeof(uint16_t);
        size_t budget = 0;
        if (opt_.kv_device_bytes > 0) {
            budget = opt_.kv_device_bytes;
        } else {
            const size_t recommended = static_cast<size_t>(dev_.recommendedMaxWorkingSetSize);
            budget = recommended > device_bytes_ ? recommended - device_bytes_ : 0;
        }
        if (opt_.kv == KvFormat::Fp16) {
            kv_fp16_ = true;
        } else {
            kv_fp16_ = cache_f32 > budget;
        }
        if (kv_fp16_) {
            d_kcache_ = std::make_unique<MetalBuffer>(dev_, cache_f16);
            d_vcache_ = std::make_unique<MetalBuffer>(dev_, cache_f16);
        } else {
            d_kcache_ = std::make_unique<MetalBuffer>(dev_, cache_f32);
            d_vcache_ = std::make_unique<MetalBuffer>(dev_, cache_f32);
        }
        device_bytes_ += d_kcache_->size() + d_vcache_->size();
        bindings_.push_back({static_cast<const uint8_t*>(d_kcache_->data()), d_kcache_->size(), d_kcache_->buf});
        bindings_.push_back({static_cast<const uint8_t*>(d_vcache_->data()), d_vcache_->size(), d_vcache_->buf});

        d_wbuf_ = std::make_unique<MetalBuffer>(dev_, opt_.staging_bytes);
        device_bytes_ += d_wbuf_->size();
        d_sactpad_ = make(g_.shared_expert_ffn);
        logits_.assign(g_.vocab, 0.0f);
    }

    std::unique_ptr<MetalBuffer> make(size_t floats) {
        auto b = std::make_unique<MetalBuffer>(dev_, floats * sizeof(float));
        device_bytes_ += b->size();
        bindings_.push_back({static_cast<const uint8_t*>(b->data()), b->size(), b->buf});
        return b;
    }

    void bind_ptr(id<MTLComputeCommandEncoder> enc, const void* ptr, NSUInteger index) const {
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        for (const Binding& b : bindings_) {
            if (p >= b.base && p < b.base + b.bytes) {
                [enc setBuffer:b.buf offset:static_cast<NSUInteger>(p - b.base) atIndex:index];
                return;
            }
        }
        if (ptr == d_wbuf_->data()) {
            [enc setBuffer:d_wbuf_->buf offset:0 atIndex:index];
            return;
        }
        throw std::runtime_error("Metal kernel argument is not one of the lane's device buffers");
    }

    template <typename T>
    static void bind_const(id<MTLComputeCommandEncoder> enc, T value, NSUInteger index) {
        [enc setBytes:&value length:sizeof(T) atIndex:index];
    }

    template <typename Setup>
    void dispatch(id<MTLComputePipelineState> pso, NSUInteger count, Setup setup) {
        if (count == 0) return;
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        setup(enc);
        NSUInteger width = pso.maxTotalThreadsPerThreadgroup;
        if (width == 0 || width > 256) width = 256;
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            std::string why = cb.error.localizedDescription.UTF8String;
            throw std::runtime_error("Metal kernel failed: " + why);
        }
    }

    const Tensor& need(Role role, uint32_t layer = 0) const {
        const Tensor* t = w_.get(role, layer);
        if (!t) throw std::runtime_error(std::string("missing tensor for ") + role_name(role) + " at blk." + std::to_string(layer));
        return *t;
    }

    void matvec(const Tensor& t, uint64_t rows, uint64_t first_row, const float* d_x, float* d_y) {
        const uint64_t cols = t.row_width();
        if (cols == 0) throw std::runtime_error("empty tensor row in the Metal lane: " + t.name);
        const size_t staging_floats = std::max<size_t>(1, opt_.staging_bytes / sizeof(float));
        const size_t chunk = std::max<size_t>(1, staging_floats / static_cast<size_t>(cols));
        float* host = static_cast<float*>(d_wbuf_->data());
        uint64_t done = 0;
        while (done < rows) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(rows - done, chunk));
            for (size_t r = 0; r < n; ++r) load_row(m_, t, first_row + done + r, host + r * cols);
            const uint32_t n_rows = static_cast<uint32_t>(n);
            const uint32_t n_cols = static_cast<uint32_t>(cols);
            const uint32_t out_offset = static_cast<uint32_t>(done);
            dispatch(p_matvec_, n, [&](id<MTLComputeCommandEncoder> enc) {
                bind_ptr(enc, d_wbuf_->data(), 0);
                bind_ptr(enc, d_x, 1);
                bind_ptr(enc, d_y, 2);
                bind_const(enc, n_rows, 3);
                bind_const(enc, n_cols, 4);
                bind_const(enc, out_offset, 5);
            });
            done += n;
        }
    }

    void rmsnorm(const float* d_x, const Tensor& wt, float* d_out, uint32_t n) {
        load_row(m_, wt, 0, static_cast<float*>(d_normw_->data()));
        dispatch(p_squares_, n, [&](id<MTLComputeCommandEncoder> enc) {
            bind_ptr(enc, d_x, 0);
            bind_ptr(enc, d_scratch_->data(), 1);
            bind_const(enc, n, 2);
        });
        dispatch(p_sum_, 1, [&](id<MTLComputeCommandEncoder> enc) {
            bind_ptr(enc, d_scratch_->data(), 0);
            bind_ptr(enc, d_sum_->data(), 1);
            bind_const(enc, n, 2);
        });
        dispatch(p_rmsnorm_, n, [&](id<MTLComputeCommandEncoder> enc) {
            bind_ptr(enc, d_x, 0);
            bind_ptr(enc, d_normw_->data(), 1);
            bind_ptr(enc, d_sum_->data(), 2);
            bind_ptr(enc, d_out, 3);
            bind_const(enc, n, 4);
            bind_const(enc, g_.rms_eps, 5);
        });
    }

    void attention(uint32_t layer, const float* d_q, float* d_out) {
        const uint32_t pos = pos_;
        const uint32_t first = g_.is_full[layer] ? 0 : (pos + 1 > g_.sliding_window ? pos + 1 - g_.sliding_window : 0);
        const uint32_t count = pos - first + 1;
        const uint32_t heads = g_.heads;
        const uint32_t kv_heads = g_.kv_heads;
        const uint32_t d = g_.head_dim;
        const uint32_t kv_width = g_.kv_width();
        const uint32_t max_pos = opt_.max_positions;
        const size_t layer_off = static_cast<size_t>(layer) * max_pos * kv_width;
        const uint8_t* K = static_cast<const uint8_t*>(d_kcache_->data()) +
                           layer_off * (kv_fp16_ ? sizeof(uint16_t) : sizeof(float));
        const uint8_t* V = static_cast<const uint8_t*>(d_vcache_->data()) +
                           layer_off * (kv_fp16_ ? sizeof(uint16_t) : sizeof(float));
        float* scores = static_cast<float*>(d_scores_->data());
        const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(d));
        uint32_t has_sink = 0;
        if (const Tensor* st = w_.get(Role::Sink, layer)) {
            load_row(m_, *st, 0, static_cast<float*>(d_sinks_->data()));
            has_sink = 1;
        }
        dispatch(kv_fp16_ ? p_scores_h_ : p_scores_, static_cast<NSUInteger>(heads) * count,
                 [&](id<MTLComputeCommandEncoder> enc) {
            bind_ptr(enc, d_q, 0);
            bind_ptr(enc, K, 1);
            bind_ptr(enc, scores, 2);
            bind_const(enc, pos, 3);
            bind_const(enc, first, 4);
            bind_const(enc, heads, 5);
            bind_const(enc, kv_heads, 6);
            bind_const(enc, d, 7);
            bind_const(enc, kv_width, 8);
            bind_const(enc, max_pos, 9);
            bind_const(enc, inv_sqrt, 10);
        });
        dispatch(p_softmax_, heads, [&](id<MTLComputeCommandEncoder> enc) {
            bind_ptr(enc, scores, 0);
            bind_ptr(enc, d_sinks_->data(), 1);
            bind_const(enc, pos, 2);
            bind_const(enc, first, 3);
            bind_const(enc, heads, 4);
            bind_const(enc, max_pos, 5);
            bind_const(enc, has_sink, 6);
        });
        dispatch(kv_fp16_ ? p_attn_out_h_ : p_attn_out_, static_cast<NSUInteger>(heads) * d,
                 [&](id<MTLComputeCommandEncoder> enc) {
            bind_ptr(enc, scores, 0);
            bind_ptr(enc, V, 1);
            bind_ptr(enc, d_out, 2);
            bind_const(enc, pos, 3);
            bind_const(enc, first, 4);
            bind_const(enc, heads, 5);
            bind_const(enc, kv_heads, 6);
            bind_const(enc, d, 7);
            bind_const(enc, kv_width, 8);
            bind_const(enc, max_pos, 9);
        });
    }

    void ffn(uint32_t layer, const float* d_h, float* d_out) {
        const uint32_t H = g_.hidden;
        if (g_.is_dense(layer)) {
            matvec(need(Role::Gate, layer), g_.dense_ffn, 0, d_h, static_cast<float*>(d_gate_->data()));
            matvec(need(Role::Up, layer), g_.dense_ffn, 0, d_h, static_cast<float*>(d_up_->data()));
            dispatch(p_swiglu_, g_.dense_ffn, [&](id<MTLComputeCommandEncoder> enc) {
                bind_ptr(enc, d_gate_->data(), 0);
                bind_ptr(enc, d_up_->data(), 1);
                bind_ptr(enc, d_act_->data(), 2);
                bind_const(enc, g_.dense_ffn, 3);
            });
            matvec(need(Role::Down, layer), g_.hidden, 0, static_cast<const float*>(d_act_->data()), d_out);
            return;
        }

        matvec(need(Role::Router, layer), g_.experts, 0, d_h, static_cast<float*>(d_router_->data()));
        const std::vector<RouteWeight> route = route_top_k(static_cast<const float*>(d_router_->data()), g_.experts,
                                                           g_.experts_per_tok, g_.expert_weights_norm, g_.expert_weights_scale);
        std::fill(static_cast<float*>(d_f_->data()), static_cast<float*>(d_f_->data()) + H, 0.0f);
        for (const RouteWeight& rw : route) {
            const uint64_t e = rw.expert;
            matvec(need(Role::GateExps, layer), g_.expert_ffn, e * g_.expert_ffn, d_h, static_cast<float*>(d_gate_->data()));
            matvec(need(Role::UpExps, layer), g_.expert_ffn, e * g_.expert_ffn, d_h, static_cast<float*>(d_up_->data()));
            dispatch(p_swiglu_, g_.expert_ffn, [&](id<MTLComputeCommandEncoder> enc) {
                bind_ptr(enc, d_gate_->data(), 0);
                bind_ptr(enc, d_up_->data(), 1);
                bind_ptr(enc, d_act_->data(), 2);
                bind_const(enc, g_.expert_ffn, 3);
            });
            matvec(need(Role::DownExps, layer), g_.hidden, e * g_.hidden, static_cast<const float*>(d_act_->data()),
                   static_cast<float*>(d_down_->data()));
            dispatch(p_axpy_, H, [&](id<MTLComputeCommandEncoder> enc) {
                bind_ptr(enc, d_out, 0);
                bind_ptr(enc, d_down_->data(), 1);
                bind_const(enc, rw.weight, 2);
                bind_const(enc, H, 3);
            });
        }

        if (g_.has_shared_expert) {
            const Tensor& sg = need(Role::GateShared, layer);
            const Tensor& su = need(Role::UpShared, layer);
            const Tensor& sd = need(Role::DownShared, layer);
            const uint32_t count = sg.ne.size() == 3 ? static_cast<uint32_t>(sg.ne[2]) : g_.shared_expert_count;
            const uint32_t width = sg.ne.size() == 3 ? static_cast<uint32_t>(sg.ne[1]) : static_cast<uint32_t>(sg.ne[1]) / count;
            for (uint32_t s = 0; s < count; ++s) {
                const uint64_t base = static_cast<uint64_t>(s) * width;
                matvec(sg, width, base, d_h, static_cast<float*>(d_gate_->data()));
                matvec(su, width, base, d_h, static_cast<float*>(d_up_->data()));
                dispatch(p_swiglu_, width, [&](id<MTLComputeCommandEncoder> enc) {
                    bind_ptr(enc, d_gate_->data(), 0);
                    bind_ptr(enc, d_up_->data(), 1);
                    bind_ptr(enc, d_act_->data(), 2);
                    bind_const(enc, width, 3);
                });
                if (sd.ne.size() == 3) {
                    matvec(sd, g_.hidden, static_cast<uint64_t>(s) * g_.hidden, static_cast<const float*>(d_act_->data()),
                           static_cast<float*>(d_down_->data()));
                } else {
                    float* pad = static_cast<float*>(d_sactpad_->data());
                    std::fill(pad, pad + g_.shared_expert_ffn, 0.0f);
                    std::memcpy(pad + base, d_act_->data(), static_cast<size_t>(width) * sizeof(float));
                    matvec(sd, g_.hidden, 0, pad, static_cast<float*>(d_down_->data()));
                }
                dispatch(p_axpy_, H, [&](id<MTLComputeCommandEncoder> enc) {
                    bind_ptr(enc, d_out, 0);
                    bind_ptr(enc, d_down_->data(), 1);
                    bind_const(enc, 1.0f, 2);
                    bind_const(enc, H, 3);
                });
            }
        }
    }

    const std::vector<float>& forward(uint32_t token) {
        if (pos_ >= opt_.max_positions) throw std::runtime_error("the Metal lane reached its position limit");
        if (token >= g_.vocab) throw std::runtime_error("token " + std::to_string(token) + " is outside the vocabulary");
        const uint32_t H = g_.hidden;
        const uint32_t d = g_.head_dim;
        const uint32_t kv_width = g_.kv_width();

        load_row(m_, need(Role::Embed), token, static_cast<float*>(d_x_->data()));
        float* x = static_cast<float*>(d_x_->data());
        float* h = static_cast<float*>(d_h_->data());
        float* q = static_cast<float*>(d_q_->data());
        float* k = static_cast<float*>(d_k_->data());
        float* v = static_cast<float*>(d_v_->data());

        for (uint32_t l = 0; l < g_.layers; ++l) {
            rmsnorm(x, need(Role::AttnNorm, l), h, H);
            matvec(need(Role::Q, l), static_cast<uint64_t>(g_.heads) * d, 0, h, q);
            matvec(need(Role::K, l), kv_width, 0, h, k);
            matvec(need(Role::V, l), kv_width, 0, h, v);

            if (const Tensor* qn = w_.get(Role::QNorm, l)) {
                for (uint32_t hh = 0; hh < g_.heads; ++hh) {
                    float* slice = q + static_cast<size_t>(hh) * d;
                    rmsnorm(slice, *qn, slice, d);
                }
            }
            if (const Tensor* kn = w_.get(Role::KNorm, l)) {
                for (uint32_t hh = 0; hh < g_.kv_heads; ++hh) {
                    float* slice = k + static_cast<size_t>(hh) * d;
                    rmsnorm(slice, *kn, slice, d);
                }
            }

            if (g_.uses_rope(l)) {
                const uint32_t pairs = g_.heads * (d / 2);
                dispatch(p_rope_, pairs, [&](id<MTLComputeCommandEncoder> enc) {
                    bind_ptr(enc, q, 0);
                    bind_const(enc, g_.heads, 1);
                    bind_const(enc, d, 2);
                    bind_const(enc, static_cast<float>(pos_), 3);
                    bind_const(enc, g_.rope_theta, 4);
                    bind_const(enc, static_cast<uint32_t>(opt_.rope_interleaved ? 1 : 0), 5);
                });
                dispatch(p_rope_, g_.kv_heads * (d / 2), [&](id<MTLComputeCommandEncoder> enc) {
                    bind_ptr(enc, k, 0);
                    bind_const(enc, g_.kv_heads, 1);
                    bind_const(enc, d, 2);
                    bind_const(enc, static_cast<float>(pos_), 3);
                    bind_const(enc, g_.rope_theta, 4);
                    bind_const(enc, static_cast<uint32_t>(opt_.rope_interleaved ? 1 : 0), 5);
                });
            }

            const size_t layer_off = static_cast<size_t>(l) * opt_.max_positions * kv_width;
            const size_t slot = static_cast<size_t>(pos_) * kv_width;
            if (kv_fp16_) {
                // Shared storage conversion (flint_math.hpp): the cache holds IEEE half.
                uint16_t* kc = static_cast<uint16_t*>(d_kcache_->data()) + layer_off + slot;
                uint16_t* vc = static_cast<uint16_t*>(d_vcache_->data()) + layer_off + slot;
                for (uint32_t i = 0; i < kv_width; ++i) {
                    kc[i] = f32_to_f16(k[i]);
                    vc[i] = f32_to_f16(v[i]);
                }
            } else {
                std::memcpy(static_cast<float*>(d_kcache_->data()) + layer_off + slot, k, static_cast<size_t>(kv_width) * sizeof(float));
                std::memcpy(static_cast<float*>(d_vcache_->data()) + layer_off + slot, v, static_cast<size_t>(kv_width) * sizeof(float));
            }

            attention(l, q, static_cast<float*>(d_attn_->data()));
            matvec(need(Role::O, l), H, 0, static_cast<const float*>(d_attn_->data()), static_cast<float*>(d_o_->data()));
            dispatch(p_axpy_, H, [&](id<MTLComputeCommandEncoder> enc) {
                bind_ptr(enc, x, 0);
                bind_ptr(enc, d_o_->data(), 1);
                bind_const(enc, 1.0f, 2);
                bind_const(enc, H, 3);
            });

            rmsnorm(x, need(Role::FfnNorm, l), h, H);
            ffn(l, h, static_cast<float*>(d_f_->data()));
            dispatch(p_axpy_, H, [&](id<MTLComputeCommandEncoder> enc) {
                bind_ptr(enc, x, 0);
                bind_ptr(enc, d_f_->data(), 1);
                bind_const(enc, 1.0f, 2);
                bind_const(enc, H, 3);
            });

            if (opt_.verbose) std::fprintf(stderr, "[flint-metal] layer %u done at position %u\n", l, pos_);
        }

        rmsnorm(x, need(Role::OutputNorm), h, H);
        matvec(need(Role::Output), g_.vocab, 0, h, static_cast<float*>(d_logits_->data()));
        if (opt_.logit_softcap > 0.0f) {
            dispatch(p_softcap_, g_.vocab, [&](id<MTLComputeCommandEncoder> enc) {
                bind_ptr(enc, d_logits_->data(), 0);
                bind_const(enc, g_.vocab, 1);
                bind_const(enc, opt_.logit_softcap, 2);
            });
        }
        std::memcpy(logits_.data(), d_logits_->data(), logits_.size() * sizeof(float));
        ++pos_;
        return logits_;
    }
};

GpuEngine::GpuEngine(const Model& m, const Weights& w, const GpuOptions& opt) : impl_(new Impl(m, w, opt)) {}
GpuEngine::~GpuEngine() = default;

void GpuEngine::reset() { impl_->pos_ = 0; }

void GpuEngine::rewind(uint32_t position) {
    if (position > impl_->pos_) throw std::runtime_error("cannot rewind past the current position");
    impl_->pos_ = position;
}

const std::vector<float>& GpuEngine::forward(uint32_t token) { return impl_->forward(token); }

uint32_t GpuEngine::position() const { return impl_->pos_; }

const std::vector<float>& GpuEngine::logits() const { return impl_->logits_; }

uint32_t GpuEngine::greedy() const {
    uint32_t best = 0;
    for (uint32_t i = 1; i < impl_->logits_.size(); ++i) {
        if (impl_->logits_[i] > impl_->logits_[best]) best = i;
    }
    return best;
}

const char* GpuEngine::backend() const { return "metal"; }

size_t GpuEngine::device_bytes() const { return impl_->device_bytes_; }

// The Metal cache is one resident piece (no paged swap on unified memory), so the page counts of
// the other lanes are reported with every page resident and nothing in host RAM.
bool GpuEngine::kv_fp16() const { return impl_->kv_fp16_; }

size_t GpuEngine::kv_device_pages() const { return kv_total_pages(); }

size_t GpuEngine::kv_total_pages() const {
    constexpr uint32_t kPageTokens = 64;   // the same page size as the CUDA/HIP/SYCL lane
    const uint32_t per_layer = (impl_->opt_.max_positions + kPageTokens - 1) / kPageTokens;
    return static_cast<size_t>(impl_->g_.layers) * per_layer;
}

size_t GpuEngine::kv_host_bytes() const { return 0; }

}  // namespace flint
