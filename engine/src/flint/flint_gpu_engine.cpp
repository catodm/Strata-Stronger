// flint_gpu_engine.cpp - the GPU lane. See flint_gpu_engine.hpp for what it does and does not do.

#include "flint_gpu_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "flint_cuda_kernels.cuh"
#include "flint_quant_decode.hpp"
#include "flint_ref.hpp"   // load_row, for the rows that are prepared on the host

#if !defined(__CUDACC__)
namespace flint {
// Defined once for the host emulation build; the kernels' launch macro iterates it.
long flint_emulated_tid = 0;
}  // namespace flint
#endif

namespace flint {

namespace {

// Bytes one row of a tensor occupies, and whether a kernel can read it.
size_t row_bytes(const Tensor& t) {
    const uint64_t cols = t.row_width();
    const uint32_t els = quant::block_elements(t.type);
    const uint32_t bytes = quant::block_bytes(t.type);
    if (els == 0 || bytes == 0 || cols % els != 0) return 0;
    return static_cast<size_t>(cols / els) * bytes;
}

void require_row_alignment(const Tensor& t) {
    const uint32_t els = quant::block_elements(t.type);
    if (els > 1) {
        if (t.row_width() % els != 0) {
            throw std::runtime_error(std::string(t.type_name()) + " row of " + t.name + " is not a multiple of " +
                                     std::to_string(els));
        }
    }
}

}  // namespace

GpuEngine::GpuEngine(const Model& m, const Weights& w, const GpuOptions& opt) : m_(m), w_(w), g_(w.geometry()), opt_(opt) {
    if (g_.gating_func != 2) {
        throw std::runtime_error("the GPU lane implements the sigmoid router (expert_gating_func 2); this file says " +
                                 std::to_string(g_.gating_func));
    }
    if (opt_.max_positions == 0) throw std::runtime_error("max_positions must be at least 1");
    if (opt_.max_positions > g_.context) opt_.max_positions = g_.context;

    const size_t H = g_.hidden;
    const size_t q = static_cast<size_t>(g_.heads) * g_.head_dim;
    const size_t kv = g_.kv_width();
    const size_t ffn_max = std::max<size_t>({g_.dense_ffn, g_.expert_ffn, g_.shared_expert_ffn});
    const size_t scratch = std::max<size_t>({H, q, kv, g_.head_dim});

    auto make = [this](size_t floats) {
        auto b = std::make_unique<DeviceBuffer>(floats * sizeof(float));
        device_bytes_ += b->size();
        return b;
    };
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
    d_kcache_ = make(static_cast<size_t>(g_.layers) * opt_.max_positions * kv);
    d_vcache_ = make(static_cast<size_t>(g_.layers) * opt_.max_positions * kv);
    d_wbuf_ = std::make_unique<DeviceBuffer>(opt_.staging_bytes);
    device_bytes_ += d_wbuf_->size();
    d_sactpad_ = make(g_.shared_expert_ffn);   // padded input slice for a 2D shared-down tensor
    pinned_ = std::make_unique<PinnedBuffer>(opt_.staging_bytes);

    logits_.assign(g_.vocab, 0.0f);
    host_.assign(scratch, 0.0f);
}

GpuEngine::~GpuEngine() = default;

void GpuEngine::reset() { pos_ = 0; }

const Tensor& GpuEngine::need(Role role, uint32_t layer) const {
    const Tensor* t = w_.get(role, layer);
    if (!t) {
        std::string msg = std::string("missing tensor for ") + role_name(role) + " at blk." + std::to_string(layer);
        throw std::runtime_error(msg);
    }
    return *t;
}

void GpuEngine::matvec(const Tensor& t, uint64_t rows, uint64_t first_row, const float* d_x, float* d_y) {
    const size_t bytes_per_row = row_bytes(t);
    if (bytes_per_row == 0) {
        throw std::runtime_error(std::string("the GPU lane cannot read ") + t.type_name() + " tensors (" + t.name + ")");
    }
    require_row_alignment(t);
    const uint8_t* base = m_.payload(t);
    const long cols = static_cast<long>(t.row_width());
    const size_t chunk = std::max<size_t>(1, opt_.staging_bytes / bytes_per_row);

    uint64_t done = 0;
    while (done < rows) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(rows - done, chunk));
        const size_t bytes = n * bytes_per_row;
        std::memcpy(pinned_->data(), base + (first_row + done) * bytes_per_row, bytes);
        d_wbuf_->copy_from_host(pinned_->data(), bytes);
        const void* dw = d_wbuf_->data();
        float* dy = d_y + done;
        switch (t.type) {
        case 0: FLINT_LAUNCH(kernels::matvec_f32, n, static_cast<const float*>(dw), d_x, dy, static_cast<long>(n), cols, 0L); break;
        case 1: FLINT_LAUNCH(kernels::matvec_f16, n, static_cast<const uint16_t*>(dw), d_x, dy, static_cast<long>(n), cols, 0L); break;
        case 30: FLINT_LAUNCH(kernels::matvec_bf16, n, static_cast<const uint16_t*>(dw), d_x, dy, static_cast<long>(n), cols, 0L); break;
        case 8: FLINT_LAUNCH(kernels::matvec_q8_0, n, static_cast<const uint8_t*>(dw), d_x, dy, static_cast<long>(n), cols, 0L); break;
        case 2: FLINT_LAUNCH(kernels::matvec_q4_0, n, static_cast<const uint8_t*>(dw), d_x, dy, static_cast<long>(n), cols, 0L); break;
        case 3: FLINT_LAUNCH(kernels::matvec_q4_1, n, static_cast<const uint8_t*>(dw), d_x, dy, static_cast<long>(n), cols, 0L); break;
        default: {
            const uint32_t els = quant::block_elements(t.type);
            const uint32_t bytes = quant::block_bytes(t.type);
            if (els == 0 || bytes == 0 || els > 256) {
                throw std::runtime_error("unreachable: unsupported tensor type");
            }
            FLINT_LAUNCH(kernels::matvec_quant, n, static_cast<const uint8_t*>(dw), d_x, dy, static_cast<long>(n), cols, 0L,
                         t.type, static_cast<long>(els), static_cast<long>(bytes));
            break;
        }
        }
        done += n;
    }
}

void GpuEngine::rmsnorm(const float* d_x, const Tensor& wt, float* d_out, uint32_t n) {
    load_row(m_, wt, 0, host_.data());
    d_normw_->copy_from_host(host_.data(), static_cast<size_t>(n) * sizeof(float));
    FLINT_LAUNCH(kernels::squares, n, d_x, static_cast<float*>(d_scratch_->data()), static_cast<int>(n));
    FLINT_LAUNCH(kernels::sum, 1, static_cast<const float*>(d_scratch_->data()), static_cast<float*>(d_sum_->data()), static_cast<int>(n));
    FLINT_LAUNCH(kernels::rmsnorm_apply, n, d_x, static_cast<const float*>(d_normw_->data()), static_cast<const float*>(d_sum_->data()), d_out,
                 static_cast<int>(n), g_.rms_eps);
}

void GpuEngine::attention(uint32_t layer, const float* d_q, float* d_out) {
    const int pos = static_cast<int>(pos_);
    const int first = g_.is_full[layer] ? 0 : std::max(0, pos + 1 - static_cast<int>(g_.sliding_window));
    const int count = pos - first + 1;
    const int heads = static_cast<int>(g_.heads);
    const int kv_heads = static_cast<int>(g_.kv_heads);
    const int d = static_cast<int>(g_.head_dim);
    const int kv_width = static_cast<int>(g_.kv_width());
    const int max_pos = static_cast<int>(opt_.max_positions);
    const size_t layer_off = static_cast<size_t>(layer) * opt_.max_positions * g_.kv_width();
    const float* K = static_cast<const float*>(d_kcache_->data()) + layer_off;
    const float* V = static_cast<const float*>(d_vcache_->data()) + layer_off;
    float* scores = static_cast<float*>(d_scores_->data());
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(g_.head_dim));

    const float* sinks = nullptr;
    if (const Tensor* st = w_.get(Role::Sink, layer)) {
        load_row(m_, *st, 0, host_.data());
        d_sinks_->copy_from_host(host_.data(), static_cast<size_t>(g_.heads) * sizeof(float));
        sinks = static_cast<const float*>(d_sinks_->data());
    }

    FLINT_LAUNCH(kernels::attn_scores, static_cast<long>(heads) * count, d_q, K, scores, pos, first, heads, kv_heads, d, kv_width, max_pos,
                 inv_sqrt);
    FLINT_LAUNCH(kernels::attn_softmax, heads, scores, sinks, pos, first, heads, max_pos);
    FLINT_LAUNCH(kernels::attn_output, static_cast<long>(heads) * d, scores, V, d_out, pos, first, heads, kv_heads, d, kv_width, max_pos);
}

void GpuEngine::ffn(uint32_t layer, const float* d_h, float* d_out) {
    const int H = static_cast<int>(g_.hidden);
    if (g_.is_dense(layer)) {
        matvec(need(Role::Gate, layer), g_.dense_ffn, 0, d_h, static_cast<float*>(d_gate_->data()));
        matvec(need(Role::Up, layer), g_.dense_ffn, 0, d_h, static_cast<float*>(d_up_->data()));
        FLINT_LAUNCH(kernels::swiglu, g_.dense_ffn, static_cast<const float*>(d_gate_->data()), static_cast<const float*>(d_up_->data()),
                     static_cast<float*>(d_act_->data()), static_cast<int>(g_.dense_ffn));
        matvec(need(Role::Down, layer), g_.hidden, 0, static_cast<const float*>(d_act_->data()), d_out);
        return;
    }

    // Router on the device, top-k on the host: 256 logits are cheaper to sort on the CPU than to
    // write a selection kernel for, and the selection stays identical to the reference lane.
    matvec(need(Role::Router, layer), g_.experts, 0, d_h, static_cast<float*>(d_router_->data()));
    std::vector<float> router_logits(g_.experts);
    d_router_->copy_to_host(router_logits.data(), router_logits.size() * sizeof(float));
    const std::vector<RouteWeight> route = route_top_k(router_logits.data(), g_.experts, g_.experts_per_tok, g_.expert_weights_norm,
                                                      g_.expert_weights_scale);

    std::vector<float> zeros(g_.hidden, 0.0f);
    d_f_->copy_from_host(zeros.data(), zeros.size() * sizeof(float));
    for (const RouteWeight& rw : route) {
        const uint64_t e = rw.expert;
        matvec(need(Role::GateExps, layer), g_.expert_ffn, e * g_.expert_ffn, d_h, static_cast<float*>(d_gate_->data()));
        matvec(need(Role::UpExps, layer), g_.expert_ffn, e * g_.expert_ffn, d_h, static_cast<float*>(d_up_->data()));
        FLINT_LAUNCH(kernels::swiglu, g_.expert_ffn, static_cast<const float*>(d_gate_->data()), static_cast<const float*>(d_up_->data()),
                     static_cast<float*>(d_act_->data()), static_cast<int>(g_.expert_ffn));
        matvec(need(Role::DownExps, layer), g_.hidden, e * g_.hidden, static_cast<const float*>(d_act_->data()),
               static_cast<float*>(d_down_->data()));
        FLINT_LAUNCH(kernels::axpy, H, d_out, static_cast<const float*>(d_down_->data()), rw.weight, H);
    }

    if (g_.has_shared_expert) {
        const Tensor& sg = need(Role::GateShared, layer);
        const Tensor& su = need(Role::UpShared, layer);
        const Tensor& sd = need(Role::DownShared, layer);
        const uint32_t count = sg.ne.size() == 3 ? static_cast<uint32_t>(sg.ne[2]) : g_.shared_expert_count;
        const uint32_t width = sg.ne.size() == 3 ? static_cast<uint32_t>(sg.ne[1])
                                                 : static_cast<uint32_t>(sg.ne[1]) / count;
        std::vector<float> pad_zeros(g_.shared_expert_ffn, 0.0f);
        for (uint32_t s = 0; s < count; ++s) {
            const uint64_t base = static_cast<uint64_t>(s) * width;
            matvec(sg, width, base, d_h, static_cast<float*>(d_gate_->data()));
            matvec(su, width, base, d_h, static_cast<float*>(d_up_->data()));
            FLINT_LAUNCH(kernels::swiglu, width, static_cast<const float*>(d_gate_->data()), static_cast<const float*>(d_up_->data()),
                         static_cast<float*>(d_act_->data()), static_cast<int>(width));
            if (sd.ne.size() == 3) {
                matvec(sd, g_.hidden, static_cast<uint64_t>(s) * g_.hidden, static_cast<const float*>(d_act_->data()),
                       static_cast<float*>(d_down_->data()));
            } else {
                // sd is [count * width, H]: place this expert's activation in its column slice.
                d_sactpad_->copy_from_host(pad_zeros.data(), pad_zeros.size() * sizeof(float));
                d_sactpad_->copy_from_device(*d_act_, static_cast<size_t>(width) * sizeof(float), 0,
                                             static_cast<size_t>(base) * sizeof(float));
                matvec(sd, g_.hidden, 0, static_cast<const float*>(d_sactpad_->data()),
                       static_cast<float*>(d_down_->data()));
            }
            FLINT_LAUNCH(kernels::axpy, H, d_out, static_cast<const float*>(d_down_->data()), 1.0f, H);
        }
    }
}

const std::vector<float>& GpuEngine::forward(uint32_t token) {
    if (pos_ >= opt_.max_positions) throw std::runtime_error("the GPU lane reached its position limit");
    if (token >= g_.vocab) throw std::runtime_error("token " + std::to_string(token) + " is outside the vocabulary");

    const uint32_t H = g_.hidden;
    const uint32_t d = g_.head_dim;
    const uint32_t kv_width = g_.kv_width();

    load_row(m_, need(Role::Embed), token, host_.data());
    d_x_->copy_from_host(host_.data(), static_cast<size_t>(H) * sizeof(float));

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
            for (uint32_t hh = 0; hh < g_.heads; ++hh) rmsnorm(q + static_cast<size_t>(hh) * d, *qn, q + static_cast<size_t>(hh) * d, d);
        }
        if (const Tensor* kn = w_.get(Role::KNorm, l)) {
            for (uint32_t hh = 0; hh < g_.kv_heads; ++hh) rmsnorm(k + static_cast<size_t>(hh) * d, *kn, k + static_cast<size_t>(hh) * d, d);
        }

        if (g_.uses_rope(l)) {
            const long pairs = static_cast<long>(g_.heads) * (d / 2);
            FLINT_LAUNCH(kernels::rope, pairs, q, static_cast<int>(g_.heads), static_cast<int>(d), static_cast<float>(pos_), g_.rope_theta,
                         opt_.rope_interleaved ? 1 : 0);
            FLINT_LAUNCH(kernels::rope, static_cast<long>(g_.kv_heads) * (d / 2), k, static_cast<int>(g_.kv_heads), static_cast<int>(d),
                         static_cast<float>(pos_), g_.rope_theta, opt_.rope_interleaved ? 1 : 0);
        }

        // The new key and value go into this layer's cache at this position.
        const size_t layer_off = static_cast<size_t>(l) * opt_.max_positions * kv_width;
        const size_t slot = static_cast<size_t>(pos_) * kv_width;
        // copy_from_device takes byte offsets; layer_off and slot count floats.
        const size_t dst = (layer_off + slot) * sizeof(float);
        d_kcache_->copy_from_device(*d_k_, static_cast<size_t>(kv_width) * sizeof(float), 0, dst);
        d_vcache_->copy_from_device(*d_v_, static_cast<size_t>(kv_width) * sizeof(float), 0, dst);

        attention(l, q, static_cast<float*>(d_attn_->data()));
        matvec(need(Role::O, l), H, 0, static_cast<const float*>(d_attn_->data()), static_cast<float*>(d_o_->data()));
        FLINT_LAUNCH(kernels::axpy, H, x, static_cast<const float*>(d_o_->data()), 1.0f, static_cast<int>(H));

        rmsnorm(x, need(Role::FfnNorm, l), h, H);
        ffn(l, h, static_cast<float*>(d_f_->data()));
        FLINT_LAUNCH(kernels::axpy, H, x, static_cast<const float*>(d_f_->data()), 1.0f, static_cast<int>(H));

        if (opt_.verbose) std::fprintf(stderr, "[flint-gpu] layer %u done at position %u\n", l, pos_);
    }

    rmsnorm(x, need(Role::OutputNorm), h, H);
    matvec(need(Role::Output), g_.vocab, 0, h, static_cast<float*>(d_logits_->data()));
    if (opt_.logit_softcap > 0.0f) {
        FLINT_LAUNCH(kernels::softcap, g_.vocab, static_cast<float*>(d_logits_->data()), static_cast<int>(g_.vocab), opt_.logit_softcap);
    }
    device_synchronize();
    d_logits_->copy_to_host(logits_.data(), logits_.size() * sizeof(float));
    ++pos_;
    return logits_;
}

uint32_t GpuEngine::greedy() const {
    uint32_t best = 0;
    for (uint32_t i = 1; i < logits_.size(); ++i) {
        if (logits_[i] > logits_[best]) best = i;
    }
    return best;
}

size_t GpuEngine::device_bytes() const { return device_bytes_; }

}  // namespace flint
