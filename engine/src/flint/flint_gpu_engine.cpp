// flint_gpu_engine.cpp - the GPU lane (CUDA, AMD HIP, Intel SYCL, or host emulation). See
// flint_gpu_engine.hpp for what it does and does not do.

#include "flint_gpu_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <list>
#include <stdexcept>

#include "flint_cuda_kernels.cuh"
#include "flint_quant_decode.hpp"
#include "flint_ref.hpp"   // load_row, for the rows that are prepared on the host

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

// Paged KV store. Every layer owns ceil(max_positions / kPageTokens) pages; each page holds K and
// V for that layer and those positions. `slots` pages live in device memory as `d_k`/`d_v`; when
// the whole cache fits (`slots == total_pages`) slot numbers equal global page numbers, which also
// makes the layers contiguous and lets attention read them in one pass. Otherwise pages are mapped
// dynamically and evicted to host RAM (`host_pages`) in least-recently-used order.
struct GpuEngine::KvCache {
    static constexpr uint32_t kPageTokens = 64;
    struct HostPage {
        std::vector<uint8_t> k, v;
    };

    uint32_t pages_per_layer = 0;
    size_t total_pages = 0;
    size_t slots = 0;
    bool fp16 = false;
    size_t elem_bytes = 4;
    size_t page_elems = 0;
    size_t page_bytes = 0;   // one K page or one V page
    bool full_resident = true;
    std::unique_ptr<DeviceBuffer> d_k, d_v;
    std::vector<int> page_slot;
    std::vector<uint32_t> slot_page;
    std::vector<uint32_t> free_slots;
    std::list<uint32_t> lru;
    std::vector<std::list<uint32_t>::iterator> lru_it;
    std::vector<HostPage> host_pages;
    std::vector<uint8_t> zeros;
    size_t host_bytes = 0;

    size_t slot_offset(size_t slot) const { return slot * page_bytes; }
    void* k_slot(size_t slot) const { return static_cast<uint8_t*>(d_k->data()) + slot_offset(slot); }
    void* v_slot(size_t slot) const { return static_cast<uint8_t*>(d_v->data()) + slot_offset(slot); }
};

GpuEngine::GpuEngine(const Model& m, const Weights& w, const GpuOptions& opt) : m_(m), w_(w), g_(w.geometry()), opt_(opt) {
    if (g_.gating_func != 2) {
        throw std::runtime_error("the GPU lane implements the sigmoid router (expert_gating_func 2); this file says " +
                                 std::to_string(g_.gating_func));
    }
    if (opt_.max_positions == 0) throw std::runtime_error("max_positions must be at least 1");
    if (opt_.max_positions > g_.context) opt_.max_positions = g_.context;

    const size_t H = g_.hidden;
    const size_t q = static_cast<size_t>(g_.heads) * g_.head_dim;
    const size_t kvw = g_.kv_width();
    const size_t ffn_max = std::max<size_t>({g_.dense_ffn, g_.expert_ffn, g_.shared_expert_ffn});
    const size_t scratch = std::max<size_t>({H, q, kvw, g_.head_dim});

    auto make = [this](size_t floats) {
        auto b = std::make_unique<DeviceBuffer>(floats * sizeof(float));
        device_bytes_ += b->size();
        return b;
    };
    auto make_raw = [this](size_t bytes) {
        auto b = std::make_unique<DeviceBuffer>(bytes);
        device_bytes_ += b->size();
        return b;
    };
    d_x_ = make(H);
    d_h_ = make(H);
    d_q_ = make(q);
    d_k_ = make(kvw);
    d_v_ = make(kvw);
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
    d_wbuf_ = std::make_unique<DeviceBuffer>(opt_.staging_bytes);
    device_bytes_ += d_wbuf_->size();
    d_sactpad_ = make(g_.shared_expert_ffn);   // padded input slice for a 2D shared-down tensor
    pinned_ = std::make_unique<PinnedBuffer>(opt_.staging_bytes);

    // KV cache format and device residency. An explicit device byte cap is used as is; otherwise
    // the lane asks the backend for free memory after the working buffers above and keeps a margin.
    kv_ = std::make_unique<KvCache>();
    KvCache& kv = *kv_;
    kv.pages_per_layer = (opt_.max_positions + KvCache::kPageTokens - 1) / KvCache::kPageTokens;
    kv.total_pages = static_cast<size_t>(g_.layers) * kv.pages_per_layer;
    kv.page_elems = static_cast<size_t>(KvCache::kPageTokens) * kvw;
    const size_t page_bytes_f32 = kv.page_elems * sizeof(float);
    const size_t page_bytes_f16 = kv.page_elems * sizeof(uint16_t);
    bool limited = false;
    size_t budget = 0;
    if (opt_.kv_device_bytes > 0) {
        budget = opt_.kv_device_bytes;
        limited = true;
    } else {
        const size_t available = device_available_bytes(device_bytes_);
        if (available > 0) {
            const size_t margin = 256u << 20;
            budget = available > margin ? available - margin : available / 2;
            limited = true;
        }
    }
    if (opt_.kv == KvFormat::Fp16) {
        kv.fp16 = true;
        const size_t total = kv.total_pages * 2 * page_bytes_f16;
        if (!limited || total <= budget) {
            kv.slots = kv.total_pages;
        } else {
            kv.slots = std::max<size_t>(1, budget / (2 * page_bytes_f16));
        }
    } else {
        const size_t total_f32 = kv.total_pages * 2 * page_bytes_f32;
        if (!limited || total_f32 <= budget) {
            kv.fp16 = false;
            kv.slots = kv.total_pages;
        } else {
            kv.fp16 = true;
            const size_t total_f16 = kv.total_pages * 2 * page_bytes_f16;
            kv.slots = total_f16 <= budget ? kv.total_pages : std::max<size_t>(1, budget / (2 * page_bytes_f16));
        }
    }
    if (kv.slots > kv.total_pages) kv.slots = kv.total_pages;
    kv.elem_bytes = kv.fp16 ? sizeof(uint16_t) : sizeof(float);
    kv.page_bytes = kv.page_elems * kv.elem_bytes;
    kv.full_resident = kv.slots == kv.total_pages;
    kv.d_k = make_raw(kv.slots * kv.page_bytes);
    kv.d_v = make_raw(kv.slots * kv.page_bytes);
    kv.page_slot.assign(kv.total_pages, -1);
    kv.slot_page.assign(kv.slots, UINT32_MAX);
    kv.host_pages.resize(kv.total_pages);
    if (kv.full_resident) {
        for (size_t pg = 0; pg < kv.total_pages; ++pg) {
            kv.page_slot[pg] = static_cast<int>(pg);
            kv.slot_page[pg] = static_cast<uint32_t>(pg);
        }
    } else {
        kv.free_slots.reserve(kv.slots);
        for (size_t i = kv.slots; i > 0; --i) kv.free_slots.push_back(static_cast<uint32_t>(i - 1));
        kv.lru_it.resize(kv.slots);
    }
    kv.zeros.assign(kv.page_bytes, 0);

    logits_.assign(g_.vocab, 0.0f);
    host_.assign(scratch, 0.0f);
}

GpuEngine::~GpuEngine() = default;

void GpuEngine::reset() { pos_ = 0; }

void GpuEngine::rewind(uint32_t position) {
    if (position > pos_) throw std::runtime_error("cannot rewind past the current position");
    pos_ = position;
}

int GpuEngine::kv_ensure_page(uint32_t layer, uint32_t page) {
    KvCache& kv = *kv_;
    const size_t gpage = static_cast<size_t>(layer) * kv.pages_per_layer + page;
    if (kv.full_resident) return static_cast<int>(gpage);
    const int mapped = kv.page_slot[gpage];
    if (mapped >= 0) {
        const uint32_t slot = static_cast<uint32_t>(mapped);
        if (kv.lru_it[slot] != kv.lru.begin()) {
            kv.lru.splice(kv.lru.begin(), kv.lru, kv.lru_it[slot]);
            kv.lru_it[slot] = kv.lru.begin();
        }
        return mapped;
    }

    uint32_t slot = 0;
    if (!kv.free_slots.empty()) {
        slot = kv.free_slots.back();
        kv.free_slots.pop_back();
    } else {
        slot = kv.lru.back();
        kv.lru.pop_back();
        const uint32_t evicted = kv.slot_page[slot];
        KvCache::HostPage& hp = kv.host_pages[evicted];
        if (hp.k.empty()) {
            hp.k.resize(kv.page_bytes);
            hp.v.resize(kv.page_bytes);
            kv.host_bytes += 2 * kv.page_bytes;
        }
        kv.d_k->copy_to_host(hp.k.data(), kv.page_bytes, kv.slot_offset(slot));
        kv.d_v->copy_to_host(hp.v.data(), kv.page_bytes, kv.slot_offset(slot));
        kv.page_slot[evicted] = -1;
    }
    kv.slot_page[slot] = static_cast<uint32_t>(gpage);
    kv.page_slot[gpage] = static_cast<int>(slot);
    kv.lru.push_front(slot);
    kv.lru_it[slot] = kv.lru.begin();

    KvCache::HostPage& hp = kv.host_pages[gpage];
    if (!hp.k.empty()) {
        kv.d_k->copy_from_host(hp.k.data(), kv.page_bytes, kv.slot_offset(slot));
        kv.d_v->copy_from_host(hp.v.data(), kv.page_bytes, kv.slot_offset(slot));
        std::vector<uint8_t>().swap(hp.k);
        std::vector<uint8_t>().swap(hp.v);
        kv.host_bytes -= 2 * kv.page_bytes;
    } else {
        kv.d_k->copy_from_host(kv.zeros.data(), kv.page_bytes, kv.slot_offset(slot));
        kv.d_v->copy_from_host(kv.zeros.data(), kv.page_bytes, kv.slot_offset(slot));
    }
    return static_cast<int>(slot);
}

void GpuEngine::kv_write(uint32_t layer, uint32_t position) {
    KvCache& kv = *kv_;
    const uint32_t page = position / KvCache::kPageTokens;
    const uint32_t local = position % KvCache::kPageTokens;
    const int slot = kv_ensure_page(layer, page);
    const size_t kvw = g_.kv_width();
    const size_t off = static_cast<size_t>(slot) * kv.page_bytes + static_cast<size_t>(local) * kvw * kv.elem_bytes;
    uint8_t* kd = static_cast<uint8_t*>(kv.d_k->data()) + off;
    uint8_t* vd = static_cast<uint8_t*>(kv.d_v->data()) + off;
    const int n = static_cast<int>(kvw);
    if (kv.fp16) {
        FLINT_LAUNCH(kernels::kv_store, n, static_cast<const float*>(d_k_->data()), static_cast<float*>(nullptr),
                     reinterpret_cast<uint16_t*>(kd), n);
        FLINT_LAUNCH(kernels::kv_store, n, static_cast<const float*>(d_v_->data()), static_cast<float*>(nullptr),
                     reinterpret_cast<uint16_t*>(vd), n);
    } else {
        FLINT_LAUNCH(kernels::kv_store, n, static_cast<const float*>(d_k_->data()), reinterpret_cast<float*>(kd),
                     static_cast<uint16_t*>(nullptr), n);
        FLINT_LAUNCH(kernels::kv_store, n, static_cast<const float*>(d_v_->data()), reinterpret_cast<float*>(vd),
                     static_cast<uint16_t*>(nullptr), n);
    }
}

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
    float* scores = static_cast<float*>(d_scores_->data());
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(g_.head_dim));
    const KvCache& kv = *kv_;

    const float* sinks = nullptr;
    if (const Tensor* st = w_.get(Role::Sink, layer)) {
        load_row(m_, *st, 0, host_.data());
        d_sinks_->copy_from_host(host_.data(), static_cast<size_t>(g_.heads) * sizeof(float));
        sinks = static_cast<const float*>(d_sinks_->data());
    }

    if (kv.full_resident) {
        const size_t layer_off = static_cast<size_t>(layer) * kv.pages_per_layer * kv.page_bytes;
        const uint8_t* kbase = static_cast<const uint8_t*>(kv.d_k->data()) + layer_off;
        const uint8_t* vbase = static_cast<const uint8_t*>(kv.d_v->data()) + layer_off;
        if (kv.fp16) {
            const uint16_t* Kh = reinterpret_cast<const uint16_t*>(kbase);
            const uint16_t* Vh = reinterpret_cast<const uint16_t*>(vbase);
            FLINT_LAUNCH(kernels::attn_scores, static_cast<long>(heads) * count, d_q, static_cast<const float*>(nullptr), Kh,
                         scores, pos, first, heads, kv_heads, d, kv_width, max_pos, inv_sqrt);
            FLINT_LAUNCH(kernels::attn_softmax, heads, scores, sinks, pos, first, heads, max_pos);
            FLINT_LAUNCH(kernels::attn_output, static_cast<long>(heads) * d, scores, static_cast<const float*>(nullptr), Vh,
                         d_out, pos, first, heads, kv_heads, d, kv_width, max_pos);
        } else {
            const float* K = reinterpret_cast<const float*>(kbase);
            const float* V = reinterpret_cast<const float*>(vbase);
            FLINT_LAUNCH(kernels::attn_scores, static_cast<long>(heads) * count, d_q, K, static_cast<const uint16_t*>(nullptr),
                         scores, pos, first, heads, kv_heads, d, kv_width, max_pos, inv_sqrt);
            FLINT_LAUNCH(kernels::attn_softmax, heads, scores, sinks, pos, first, heads, max_pos);
            FLINT_LAUNCH(kernels::attn_output, static_cast<long>(heads) * d, scores, V, static_cast<const uint16_t*>(nullptr),
                         d_out, pos, first, heads, kv_heads, d, kv_width, max_pos);
        }
        return;
    }

    const int page_tokens = static_cast<int>(KvCache::kPageTokens);
    const int first_page = first / page_tokens;
    const int last_page = pos / page_tokens;
    for (int pg = first_page; pg <= last_page; ++pg) {
        const int pstart = pg * page_tokens;
        const int seg_start = std::max(first, pstart);
        const int seg_end = std::min(pos + 1, pstart + page_tokens);
        const int len = seg_end - seg_start;
        if (len <= 0) continue;
        const int slot = kv_ensure_page(layer, static_cast<uint32_t>(pg));
        const size_t local_off = static_cast<size_t>(seg_start - pstart) * kv_width * kv.elem_bytes;
        const size_t slot_off = static_cast<size_t>(slot) * kv.page_bytes + local_off;
        const uint8_t* kp = static_cast<const uint8_t*>(kv.d_k->data()) + slot_off;
        if (kv.fp16) {
            FLINT_LAUNCH(kernels::attn_scores_page, static_cast<long>(heads) * len, d_q, static_cast<const float*>(nullptr),
                         reinterpret_cast<const uint16_t*>(kp), scores, seg_start, len, heads, kv_heads, d, kv_width, max_pos,
                         inv_sqrt);
        } else {
            FLINT_LAUNCH(kernels::attn_scores_page, static_cast<long>(heads) * len, d_q, reinterpret_cast<const float*>(kp),
                         static_cast<const uint16_t*>(nullptr), scores, seg_start, len, heads, kv_heads, d, kv_width, max_pos,
                         inv_sqrt);
        }
    }
    FLINT_LAUNCH(kernels::attn_softmax, heads, scores, sinks, pos, first, heads, max_pos);
    bool accumulate = false;
    for (int pg = first_page; pg <= last_page; ++pg) {
        const int pstart = pg * page_tokens;
        const int seg_start = std::max(first, pstart);
        const int seg_end = std::min(pos + 1, pstart + page_tokens);
        const int len = seg_end - seg_start;
        if (len <= 0) continue;
        const int slot = kv_ensure_page(layer, static_cast<uint32_t>(pg));
        const size_t local_off = static_cast<size_t>(seg_start - pstart) * kv_width * kv.elem_bytes;
        const size_t slot_off = static_cast<size_t>(slot) * kv.page_bytes + local_off;
        const uint8_t* vp = static_cast<const uint8_t*>(kv.d_v->data()) + slot_off;
        const int acc_flag = accumulate ? 1 : 0;
        if (kv.fp16) {
            FLINT_LAUNCH(kernels::attn_output_page, static_cast<long>(heads) * d, scores, static_cast<const float*>(nullptr),
                         reinterpret_cast<const uint16_t*>(vp), d_out, seg_start, len, heads, kv_heads, d, kv_width, max_pos,
                         acc_flag);
        } else {
            FLINT_LAUNCH(kernels::attn_output_page, static_cast<long>(heads) * d, scores, reinterpret_cast<const float*>(vp),
                         static_cast<const uint16_t*>(nullptr), d_out, seg_start, len, heads, kv_heads, d, kv_width, max_pos,
                         acc_flag);
        }
        accumulate = true;
    }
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

        // The new key and value go into this layer's cache page at this position.
        kv_write(l, pos_);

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

bool GpuEngine::kv_fp16() const { return kv_->fp16; }

size_t GpuEngine::kv_device_pages() const { return kv_->slots; }

size_t GpuEngine::kv_total_pages() const { return kv_->total_pages; }

size_t GpuEngine::kv_host_bytes() const { return kv_->host_bytes; }

}  // namespace flint
