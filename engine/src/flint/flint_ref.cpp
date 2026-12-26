// flint_ref.cpp - CPU reference forward pass. See flint_ref.hpp for what it implements and why.

#include "flint_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "flint_math.hpp"
#include "flint_quant_decode.hpp"

namespace flint {

void load_row(const Model& m, const Tensor& t, uint64_t row, float* dst) {
    const uint64_t width = t.row_width();
    if (row >= t.rows()) throw std::runtime_error("row " + std::to_string(row) + " is outside tensor " + t.name);
    const uint8_t* base = m.payload(t);
    const TypeInfo ti = type_info(t.type);
    const uint32_t els = quant::block_elements(t.type);
    const uint32_t bytes = quant::block_bytes(t.type);
    if (!ti.known || ti.block == 0 || ti.bytes == 0 || els == 0 || bytes == 0 || els != ti.block || bytes != ti.bytes) {
        throw std::runtime_error(std::string("the reference lane cannot read ") + ti.name + " tensors (" + t.name + ")");
    }
    if (width == 0 || width % els != 0) {
        throw std::runtime_error(std::string(ti.name) + " row of " + t.name + " is not a multiple of " + std::to_string(els));
    }
    const uint64_t row_bytes = (width / els) * static_cast<uint64_t>(bytes);
    if (!quant::decode_row(t.type, base + row * row_bytes, static_cast<uint32_t>(width), dst)) {
        throw std::runtime_error(std::string("the reference lane cannot read ") + ti.name + " tensors (" + t.name + ")");
    }
}

Reference::Reference(const Model& m, const Weights& w, const RefOptions& opt) : m_(m), w_(w), g_(w.geometry()), opt_(opt) {
    if (g_.gating_func != 2) {
        throw std::runtime_error("the reference lane implements the sigmoid router (expert_gating_func 2); this file says " +
                                 std::to_string(g_.gating_func));
    }
    max_positions_ = opt_.max_positions ? opt_.max_positions : g_.context;
    x_.assign(g_.hidden, 0.0f);
    logits_.assign(g_.vocab, 0.0f);
    k_cache_.resize(g_.layers);
    v_cache_.resize(g_.layers);
}

const Tensor& Reference::need(Role role, uint32_t layer) const {
    const Tensor* t = w_.get(role, layer);
    if (!t) {
        const std::vector<std::string> names = role_candidates(role, layer);
        std::string msg = std::string("missing tensor for ") + role_name(role);
        if (layer || role != Role::Embed) msg += " at blk." + std::to_string(layer);
        msg += " (looked for";
        for (const std::string& n : names) msg += " " + n;
        msg += ")";
        throw std::runtime_error(msg);
    }
    return *t;
}

void Reference::reset() {
    pos_ = 0;
    for (auto& k : k_cache_) k.clear();
    for (auto& v : v_cache_) v.clear();
}

void Reference::rmsnorm(const float* x, const Tensor& wt, float* out, uint32_t n) const {
    std::vector<float> wv(n);
    load_row(m_, wt, 0, wv.data());
    flint::rmsnorm(x, wv.data(), out, n, g_.rms_eps);
}

void Reference::matvec(const Tensor& t, const float* x, float* y, uint64_t rows, uint64_t first_row) const {
    const uint64_t width = t.row_width();
    std::vector<float> row(width);
    for (uint64_t r = 0; r < rows; ++r) {
        load_row(m_, t, first_row + r, row.data());
        double acc = 0.0;
        for (uint64_t i = 0; i < width; ++i) acc += static_cast<double>(row[i]) * x[i];
        y[r] = static_cast<float>(acc);
    }
}

void Reference::apply_rope(float* v, uint32_t heads, uint32_t pos) const {
    for (uint32_t h = 0; h < heads; ++h) {
        flint::rope_rotate(v + static_cast<size_t>(h) * g_.head_dim, g_.head_dim, static_cast<float>(pos), g_.rope_theta,
                           opt_.rope_interleaved);
    }
}

void Reference::attention(uint32_t layer, const float* q, float* out) {
    const uint32_t d = g_.head_dim;
    const uint32_t group = g_.kv_group();
    const uint32_t kv_width = g_.kv_width();
    const uint32_t pos = pos_;
    // A sliding layer reads the current token and the 512 before it; a full layer reads everything.
    const uint32_t first = g_.is_full[layer] ? 0 : (pos + 1 > g_.sliding_window ? pos + 1 - g_.sliding_window : 0);
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> sink;
    if (const Tensor* st = w_.get(Role::Sink, layer)) {
        sink.resize(g_.heads);
        load_row(m_, *st, 0, sink.data());
    }

    const std::vector<float>& K = k_cache_[layer];
    const std::vector<float>& V = v_cache_[layer];
    std::vector<float> scores(pos - first + 1);

    for (uint32_t h = 0; h < g_.heads; ++h) {
        const uint32_t kvh = h / group;
        const float* qh = q + static_cast<size_t>(h) * d;
        for (uint32_t j = first; j <= pos; ++j) {
            const float* kj = K.data() + static_cast<size_t>(j) * kv_width + static_cast<size_t>(kvh) * d;
            double acc = 0.0;
            for (uint32_t i = 0; i < d; ++i) acc += static_cast<double>(qh[i]) * kj[i];
            scores[j - first] = static_cast<float>(acc) * inv_sqrt;
        }
        // The learned sink is one more logit in the denominator; it carries no value vector.
        const float sink_logit = sink.empty() ? -INFINITY : sink[h];
        const double mass = flint::softmax_with_sink(scores.data(), pos - first + 1, sink_logit);

        float* oh = out + static_cast<size_t>(h) * d;
        for (uint32_t i = 0; i < d; ++i) oh[i] = 0.0f;
        if (mass <= 0.0) continue;
        for (uint32_t j = first; j <= pos; ++j) {
            const float p = scores[j - first];
            const float* vj = V.data() + static_cast<size_t>(j) * kv_width + static_cast<size_t>(kvh) * d;
            for (uint32_t i = 0; i < d; ++i) oh[i] += p * vj[i];
        }
    }
}

void Reference::ffn(uint32_t layer, const float* h, float* out) {
    const uint32_t H = g_.hidden;
    if (g_.is_dense(layer)) {
        std::vector<float> gate(g_.dense_ffn), up(g_.dense_ffn), act(g_.dense_ffn);
        matvec(need(Role::Gate, layer), h, gate.data(), g_.dense_ffn);
        matvec(need(Role::Up, layer), h, up.data(), g_.dense_ffn);
        for (uint32_t i = 0; i < g_.dense_ffn; ++i) act[i] = flint::silu(gate[i]) * up[i];
        matvec(need(Role::Down, layer), act.data(), out, H);
        return;
    }

    // Router: sigmoid scores, top-k, renormalized over the selected experts when the file says so,
    // then scaled by the file's expert_weights_scale.
    std::vector<float> logits(g_.experts);
    matvec(need(Role::Router, layer), h, logits.data(), g_.experts);
    const std::vector<RouteWeight> route =
        flint::route_top_k(logits.data(), g_.experts, g_.experts_per_tok, g_.expert_weights_norm, g_.expert_weights_scale);

    std::fill(out, out + H, 0.0f);
    std::vector<float> gate(g_.expert_ffn), up(g_.expert_ffn), act(g_.expert_ffn), down(H);
    for (const RouteWeight& rw : route) {
        const uint64_t e = rw.expert;
        matvec(need(Role::GateExps, layer), h, gate.data(), g_.expert_ffn, e * g_.expert_ffn);
        matvec(need(Role::UpExps, layer), h, up.data(), g_.expert_ffn, e * g_.expert_ffn);
        for (uint32_t j = 0; j < g_.expert_ffn; ++j) act[j] = flint::silu(gate[j]) * up[j];
        matvec(need(Role::DownExps, layer), act.data(), down.data(), H, e * H);
        for (uint32_t j = 0; j < H; ++j) out[j] += rw.weight * down[j];
    }

    if (g_.has_shared_expert) {
        // The shared experts are always active and unweighted. A file may store them side by side in
        // one 2D tensor of width shared_expert_ffn (count = expert_shared_count), or as a 3D tensor
        // with one slice per shared expert. Both are summed here.
        const Tensor& sg = need(Role::GateShared, layer);
        const Tensor& su = need(Role::UpShared, layer);
        const Tensor& sd = need(Role::DownShared, layer);
        const uint32_t count = sg.ne.size() == 3 ? static_cast<uint32_t>(sg.ne[2]) : g_.shared_expert_count;
        const uint32_t width = sg.ne.size() == 3 ? static_cast<uint32_t>(sg.ne[1])
                                                 : static_cast<uint32_t>(sg.ne[1]) / count;
        std::vector<float> sgate(width), sup(width), sact(width), sdown(H);
        for (uint32_t s = 0; s < count; ++s) {
            const uint64_t base = static_cast<uint64_t>(s) * width;
            matvec(sg, h, sgate.data(), width, base);
            matvec(su, h, sup.data(), width, base);
            for (uint32_t j = 0; j < width; ++j) sact[j] = flint::silu(sgate[j]) * sup[j];
            // A 3D shared-down tensor stores one [width, H] slice per shared expert; a 2D one
            // stores [count * width, H], so expert s reads columns [s*width, (s+1)*width) of every row.
            if (sd.ne.size() == 3) {
                std::vector<float> srow(width);
                for (uint32_t j = 0; j < H; ++j) {
                    load_row(m_, sd, static_cast<uint64_t>(s) * H + j, srow.data());
                    double acc = 0.0;
                    for (uint32_t k = 0; k < width; ++k) acc += static_cast<double>(srow[k]) * sact[k];
                    sdown[j] = static_cast<float>(acc);
                }
            } else {
                std::vector<float> srow(sd.ne[0]);
                for (uint32_t j = 0; j < H; ++j) {
                    load_row(m_, sd, j, srow.data());
                    double acc = 0.0;
                    for (uint32_t k = 0; k < width; ++k) acc += static_cast<double>(srow[base + k]) * sact[k];
                    sdown[j] = static_cast<float>(acc);
                }
            }
            for (uint32_t j = 0; j < H; ++j) out[j] += sdown[j];
        }
    }
}

const std::vector<float>& Reference::forward(uint32_t token) {
    if (pos_ >= max_positions_) throw std::runtime_error("the reference lane reached its position limit");
    if (token >= g_.vocab) throw std::runtime_error("token " + std::to_string(token) + " is outside the vocabulary");

    const uint32_t H = g_.hidden;
    const uint32_t d = g_.head_dim;
    const uint32_t kv_width = g_.kv_width();

    load_row(m_, need(Role::Embed), token, x_.data());

    std::vector<float> h(H), q(static_cast<size_t>(g_.heads) * d), k(kv_width), v(kv_width);
    std::vector<float> attn(static_cast<size_t>(g_.heads) * d), o(H), f(H);
    for (uint32_t l = 0; l < g_.layers; ++l) {
        rmsnorm(x_.data(), need(Role::AttnNorm, l), h.data(), H);
        matvec(need(Role::Q, l), h.data(), q.data(), static_cast<uint64_t>(g_.heads) * d);
        matvec(need(Role::K, l), h.data(), k.data(), kv_width);
        matvec(need(Role::V, l), h.data(), v.data(), kv_width);

        // Per-head Q/K RMSNorm, before RoPE.
        if (const Tensor* qn = w_.get(Role::QNorm, l)) {
            for (uint32_t hh = 0; hh < g_.heads; ++hh) rmsnorm(q.data() + static_cast<size_t>(hh) * d, *qn, q.data() + static_cast<size_t>(hh) * d, d);
        }
        if (const Tensor* kn = w_.get(Role::KNorm, l)) {
            for (uint32_t hh = 0; hh < g_.kv_heads; ++hh) rmsnorm(k.data() + static_cast<size_t>(hh) * d, *kn, k.data() + static_cast<size_t>(hh) * d, d);
        }

        // RoPE on the sliding layers only; the full-attention layers are NoPE.
        if (g_.uses_rope(l)) {
            apply_rope(q.data(), g_.heads, pos_);
            apply_rope(k.data(), g_.kv_heads, pos_);
        }

        k_cache_[l].insert(k_cache_[l].end(), k.begin(), k.end());
        v_cache_[l].insert(v_cache_[l].end(), v.begin(), v.end());

        attention(l, q.data(), attn.data());
        matvec(need(Role::O, l), attn.data(), o.data(), H);
        for (uint32_t i = 0; i < H; ++i) x_[i] += o[i];

        rmsnorm(x_.data(), need(Role::FfnNorm, l), h.data(), H);
        ffn(l, h.data(), f.data());
        for (uint32_t i = 0; i < H; ++i) x_[i] += f[i];

        if (opt_.verbose) std::fprintf(stderr, "[flint-ref] layer %u done at position %u\n", l, pos_);
    }

    rmsnorm(x_.data(), need(Role::OutputNorm), h.data(), H);
    matvec(need(Role::Output), h.data(), logits_.data(), g_.vocab);
    if (opt_.logit_softcap > 0.0f) {
        for (float& lg : logits_) lg = opt_.logit_softcap * std::tanh(lg / opt_.logit_softcap);
    }
    ++pos_;
    return logits_;
}

uint32_t Reference::greedy() const {
    uint32_t best = 0;
    for (uint32_t i = 1; i < logits_.size(); ++i) {
        if (logits_[i] > logits_[best]) best = i;
    }
    return best;
}

}  // namespace flint
