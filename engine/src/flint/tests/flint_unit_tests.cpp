// flint_unit_tests.cpp - tests for the Flint reference lane. No framework, no model download.
//
// The tests write small GGUF files next to the test binary, read them back through the engine's own
// reader, and check the math against hand-computed values. Run: flint_unit_tests [scratch-dir]

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "flint_arch.hpp"
#include "flint_gguf.hpp"
#include "flint_gpu_engine.hpp"
#include "flint_math.hpp"
#include "flint_model.hpp"
#include "flint_ref.hpp"
#include "flint_quant_decode.hpp"
#include "flint_serve.hpp"

using namespace flint;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                        \
    do {                                                                                             \
        const double va = static_cast<double>(a), vb = static_cast<double>(b);                       \
        if (!(std::fabs(va - vb) <= (tol))) {                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s = %.9g, expected %.9g\n", __FILE__, __LINE__, #a, va, vb); \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

// ---- a minimal GGUF writer ------------------------------------------------------------------------

struct Buf {
    std::vector<uint8_t> b;
    template <class T>
    void pod(T v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void str(const std::string& s) {
        pod<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void pad(size_t to) {
        while (b.size() % to != 0) b.push_back(0);
    }
};

void kv_u32(Buf& h, const std::string& k, uint32_t v) { h.str(k); h.pod<uint32_t>(4); h.pod<uint32_t>(v); }
void kv_i32(Buf& h, const std::string& k, int32_t v) { h.str(k); h.pod<uint32_t>(5); h.pod<int32_t>(v); }
void kv_f32(Buf& h, const std::string& k, float v) { h.str(k); h.pod<uint32_t>(6); h.pod<float>(v); }
void kv_bool(Buf& h, const std::string& k, bool v) { h.str(k); h.pod<uint32_t>(7); h.pod<uint8_t>(v ? 1 : 0); }
void kv_str(Buf& h, const std::string& k, const std::string& v) { h.str(k); h.pod<uint32_t>(8); h.str(v); }
void kv_u64(Buf& h, const std::string& k, uint64_t v) { h.str(k); h.pod<uint32_t>(10); h.pod<uint64_t>(v); }
void kv_i64(Buf& h, const std::string& k, int64_t v) { h.str(k); h.pod<uint32_t>(11); h.pod<int64_t>(v); }
void kv_f64(Buf& h, const std::string& k, double v) { h.str(k); h.pod<uint32_t>(12); h.pod<double>(v); }
void kv_u8(Buf& h, const std::string& k, uint8_t v) { h.str(k); h.pod<uint32_t>(0); h.pod<uint8_t>(v); }
void kv_i8(Buf& h, const std::string& k, int8_t v) { h.str(k); h.pod<uint32_t>(1); h.pod<int8_t>(v); }
void kv_u16(Buf& h, const std::string& k, uint16_t v) { h.str(k); h.pod<uint32_t>(2); h.pod<uint16_t>(v); }
void kv_i16(Buf& h, const std::string& k, int16_t v) { h.str(k); h.pod<uint32_t>(3); h.pod<int16_t>(v); }
void kv_array_u32(Buf& h, const std::string& k, const std::vector<uint32_t>& v) {
    h.str(k);
    h.pod<uint32_t>(9);
    h.pod<uint32_t>(4);
    h.pod<uint64_t>(v.size());
    for (uint32_t x : v) h.pod<uint32_t>(x);
}
void kv_array_bool(Buf& h, const std::string& k, const std::vector<bool>& v) {
    h.str(k);
    h.pod<uint32_t>(9);
    h.pod<uint32_t>(7);
    h.pod<uint64_t>(v.size());
    for (bool x : v) h.pod<uint8_t>(x ? 1 : 0);
}
void kv_array_str(Buf& h, const std::string& k, const std::vector<std::string>& v) {
    h.str(k);
    h.pod<uint32_t>(9);
    h.pod<uint32_t>(8);
    h.pod<uint64_t>(v.size());
    for (const std::string& x : v) h.str(x);
}

struct TSpec {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type = 0;
    Buf data;
};

void write_gguf(const std::string& path, const Buf& kvs, const std::vector<TSpec>& tensors, size_t truncate_to = 0) {
    Buf head;
    head.pod<uint32_t>(0x46554747u);
    head.pod<uint32_t>(3);
    head.pod<uint64_t>(tensors.size());
    // `kvs` starts with the number of KV entries as a u64, then the entries themselves.
    head.b.insert(head.b.end(), kvs.b.begin(), kvs.b.end());

    Buf infos, data;
    for (const TSpec& t : tensors) {
        data.pad(32);
        const uint64_t off = data.b.size();
        infos.str(t.name);
        infos.pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
        for (uint64_t d : t.ne) infos.pod<uint64_t>(d);
        infos.pod<uint32_t>(t.type);
        infos.pod<uint64_t>(off);
        data.b.insert(data.b.end(), t.data.b.begin(), t.data.b.end());
    }
    Buf file;
    file.b = head.b;
    file.b.insert(file.b.end(), infos.b.begin(), infos.b.end());
    file.pad(32);
    file.b.insert(file.b.end(), data.b.begin(), data.b.end());
    if (truncate_to && truncate_to < file.b.size()) file.b.resize(truncate_to);

    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(file.b.data()), static_cast<std::streamsize>(file.b.size()));
}

// A KV block starts with the number of entries as a u64, then the entries.
struct Kvs {
    Buf b;
    Kvs() { b.pod<uint64_t>(0); }
    void done() { std::memcpy(b.b.data(), &count, 8); }
    void add(const std::function<void(Buf&, const std::string&)>& put, const std::string& key) {
        put(b, key);
        ++count;
    }
    uint64_t count = 0;
};

template <class T>
TSpec tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type, const std::vector<T>& values) {
    TSpec t;
    t.name = name;
    t.ne = std::move(ne);
    t.type = type;
    t.data.b.resize(values.size() * sizeof(T));
    if (!values.empty()) std::memcpy(t.data.b.data(), values.data(), values.size() * sizeof(T));
    return t;
}

// Deterministic filler in [-0.5, 0.5).
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<float>((s >> 40) & 0xffff) / 65536.0f) - 0.5f;
    }
    std::vector<float> take(size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = next();
        return v;
    }
};

// ---- a tiny but complete Flint model ----------------------------------------------------------------

struct Dims {
    uint32_t H, HD, HEADS, KV, E, EF, SF, DF, V, L;
};

constexpr Dims kTiny = {8, 4, 2, 1, 4, 8, 8, 8, 16, 2};
// Every width is a multiple of 256 (sinks are 32, Q/K norms 64) so any GGUF block format can be
// used for every weight tensor, including norm weights and attention sinks.
constexpr Dims kQuantTiny = {256, 64, 32, 4, 4, 256, 512, 256, 8, 2};

// Fills a byte buffer of n elements of GGUF type `type`, with finite half scale fields where the
// format has one. The bytes are arbitrary: the test checks lane parity, not quantization quality.
void fill_quant_bytes(Lcg& rng, uint32_t type, uint64_t n, Buf& out) {
    if (type == 0) {  // F32: small finite floats, not random bit patterns.
        for (float v : rng.take(static_cast<size_t>(n))) out.pod(v * 0.1f);
        return;
    }
    const uint32_t els = quant::block_elements(type);
    const uint32_t bs = quant::block_bytes(type);
    const uint64_t blocks = n / els;
    out.b.resize(blocks * bs);
    for (uint8_t& v : out.b) v = static_cast<uint8_t>(rng.next() * 256.0f + 128.0f);
    if (type == 1 || type == 30) {  // F16 / BF16: finite values in [0.25, 0.5] with random sign.
        for (uint64_t i = 0; i < blocks; ++i) {
            const uint16_t sign = static_cast<uint16_t>(out.b[2 * i] & 0x80u);
            const uint16_t h = type == 1
                                   ? static_cast<uint16_t>(sign | 0x3400u | (out.b[2 * i] & 0x03u) | ((out.b[2 * i + 1] & 0x0fu) << 4))
                                   : static_cast<uint16_t>(sign | 0x3e00u | ((out.b[2 * i] & 0x7fu) >> 2) | ((out.b[2 * i + 1] & 0x7fu) << 1));
            out.b[2 * i] = static_cast<uint8_t>(h & 0xff);
            out.b[2 * i + 1] = static_cast<uint8_t>(h >> 8);
        }
        return;
    }
    if (type == 29) {  // IQ1_M: the fp16 scale is spread over the top nibbles of four u16 words.
        const uint8_t words[8] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x10};  // d = 0x1400
        for (uint64_t b = 0; b < blocks; ++b) std::memcpy(out.b.data() + b * bs + 48, words, 8);
        return;
    }
    const uint8_t scale[2] = {0x00, 0x14};  // fp16 0x1400 ~= 4.88e-4
    for (uint64_t b = 0; b < blocks; ++b) {
        uint8_t* p = out.b.data() + b * bs;
        if (type == 15) {  // Q8_K: fp32 scale
            const uint8_t f32half[4] = {0x00, 0x00, 0x00, 0x3f};
            std::memcpy(p, f32half, 4);
            continue;
        }
        std::memcpy(p, scale, 2);
        if (type == 3) std::memcpy(p + 2, scale, 2);         // Q4_1 min
        if (type == 7) std::memcpy(p + 2, scale, 2);         // Q5_1 min
        if (type == 10) std::memcpy(p + 82, scale, 2);       // Q2_K dmin
        if (type == 11) std::memcpy(p + 108, scale, 2);      // Q3_K d
        if (type == 14) std::memcpy(p + 208, scale, 2);      // Q6_K d
    }
}

void write_tiny_model(const std::string& path, bool all_full_attention, bool drop_router = false,
                      uint32_t qtype = 0, uint32_t meta_qtype = 0, Dims d = kTiny, uint32_t context = 16) {
    const uint32_t H = d.H, DF = d.DF, EF = d.EF, SF = d.SF, E = d.E, HEADS = d.HEADS, KV = d.KV, HD = d.HD, V = d.V, L = d.L;
    Kvs k;
    k.add([](Buf& b, const std::string& key) { kv_str(b, key, "flint"); }, "general.architecture");
    k.add([](Buf& b, const std::string& key) { kv_str(b, key, "tiny"); }, "general.name");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, L); }, "flint.block_count");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, H); }, "flint.embedding_length");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, DF); }, "flint.feed_forward_length");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, EF); }, "flint.expert_feed_forward_length");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, E); }, "flint.expert_count");
    k.add([](Buf& b, const std::string& key) { kv_u32(b, key, 2); }, "flint.expert_used_count");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, SF * (d.H == kQuantTiny.H ? 2 : 1)); },
          "flint.expert_shared_feed_forward_length");
    if (d.H == kQuantTiny.H) k.add([](Buf& b, const std::string& key) { kv_u32(b, key, 2); }, "flint.expert_shared_count");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, HEADS); }, "flint.attention.head_count");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, KV); }, "flint.attention.head_count_kv");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, HD); }, "flint.attention.key_length");
    k.add([=](Buf& b, const std::string& key) { kv_u32(b, key, context); }, "flint.context_length");
    k.add([](Buf& b, const std::string& key) { kv_u32(b, key, 3); }, "flint.attention.sliding_window");
    k.add([](Buf& b, const std::string& key) { kv_f32(b, key, 10000.0f); }, "flint.rope.freq_base");
    k.add([](Buf& b, const std::string& key) { kv_f32(b, key, 1e-6f); }, "flint.attention.layer_norm_rms_epsilon");
    k.add([](Buf& b, const std::string& key) { kv_u32(b, key, 1); }, "flint.leading_dense_block_count");
    k.add([](Buf& b, const std::string& key) { kv_u32(b, key, 2); }, "flint.expert_gating_func");
    k.add([](Buf& b, const std::string& key) { kv_bool(b, key, true); }, "flint.expert_weights_norm");
    k.add([](Buf& b, const std::string& key) { kv_f32(b, key, 1.0f); }, "flint.expert_weights_scale");
    // No flint.vocab_size on purpose: the vocabulary comes from the embedding tensor's shape.
    k.add([&](Buf& b, const std::string& key) {
        kv_array_bool(b, key, all_full_attention ? std::vector<bool>{false, false} : std::vector<bool>{false, true});
    }, "flint.attention.rope_pattern");
    k.done();

    Lcg rng(12345);
    std::vector<TSpec> ts;
    auto f32 = [&](const std::string& name, std::vector<uint64_t> ne) {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        return tensor<float>(name, std::move(ne), 0, rng.take(static_cast<size_t>(n)));
    };
    auto any = [&](const std::string& name, std::vector<uint64_t> ne, uint32_t type) {
        uint64_t n = 1;
        for (uint64_t dim : ne) n *= dim;
        if (type == 0) return f32(name, std::move(ne));
        TSpec t;
        t.name = name;
        t.ne = std::move(ne);
        t.type = type;
        fill_quant_bytes(rng, type, n, t.data);
        return t;
    };
    ts.push_back(any("token_embd.weight", {H, V}, qtype));
    ts.push_back(any("output_norm.weight", {H}, qtype));
    ts.push_back(any("output.weight", {H, V}, qtype));
    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        ts.push_back(any(p + "attn_norm.weight", {H}, qtype));
        ts.push_back(any(p + "attn_q.weight", {H, HEADS * HD}, qtype));
        ts.push_back(any(p + "attn_k.weight", {H, KV * HD}, qtype));
        ts.push_back(any(p + "attn_v.weight", {H, KV * HD}, qtype));
        ts.push_back(any(p + "attn_output.weight", {HEADS * HD, H}, qtype));
        ts.push_back(any(p + "attn_q_norm.weight", {HD}, meta_qtype));
        ts.push_back(any(p + "attn_k_norm.weight", {HD}, meta_qtype));
        ts.push_back(any(p + "attn_sinks.weight", {HEADS}, meta_qtype));
        ts.push_back(any(p + "ffn_norm.weight", {H}, qtype));
        if (l == 0) {
            ts.push_back(any(p + "ffn_gate.weight", {H, DF}, qtype));
            ts.push_back(any(p + "ffn_up.weight", {H, DF}, qtype));
            ts.push_back(any(p + "ffn_down.weight", {DF, H}, qtype));
        } else {
            if (!drop_router) ts.push_back(any(p + "ffn_gate_inp.weight", {H, E}, meta_qtype));
            ts.push_back(any(p + "ffn_gate_exps.weight", {H, EF, E}, qtype));
            ts.push_back(any(p + "ffn_up_exps.weight", {H, EF, E}, qtype));
            ts.push_back(any(p + "ffn_down_exps.weight", {EF, H, E}, qtype));
            ts.push_back(any(p + "ffn_gate_shexp.weight", {H, SF * (d.H == kQuantTiny.H ? 2 : 1)}, qtype));
            ts.push_back(any(p + "ffn_up_shexp.weight", {H, SF * (d.H == kQuantTiny.H ? 2 : 1)}, qtype));
            ts.push_back(any(p + "ffn_down_shexp.weight", {SF * (d.H == kQuantTiny.H ? 2 : 1), H}, qtype));
        }
    }
    write_gguf(path, k.b, ts);
}

// ---- tests ------------------------------------------------------------------------------------------

void test_math() {
    const float x[4] = {1.0f, -2.0f, 3.0f, -4.0f};
    // mean(x^2) = 7.5, eps 0 -> scale = 1/sqrt(7.5)
    CHECK_NEAR(rms_scale(x, 4, 0.0f), 1.0f / std::sqrt(7.5f), 1e-6);
    const float w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float out[4];
    rmsnorm(x, w, out, 4, 0.0f);
    for (int i = 0; i < 4; ++i) CHECK_NEAR(out[i], x[i] / std::sqrt(7.5f), 1e-6);
    // in place is allowed
    float y[4] = {1.0f, -2.0f, 3.0f, -4.0f};
    rmsnorm(y, w, y, 4, 0.0f);
    for (int i = 0; i < 4; ++i) CHECK_NEAR(y[i], out[i], 1e-6);

    CHECK_NEAR(sigmoid(0.0f), 0.5f, 1e-7);
    CHECK_NEAR(sigmoid(2.0f), 1.0f / (1.0f + std::exp(-2.0f)), 1e-7);
    CHECK_NEAR(silu(0.0f), 0.0f, 1e-7);
    CHECK_NEAR(silu(1.0f), 1.0f / (1.0f + std::exp(-1.0f)), 1e-7);

    // RoPE: position 0 is the identity; a rotation keeps the pair's norm.
    float v[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    rope_rotate(v, 4, 0.0f, 10000.0f, false);
    CHECK_NEAR(v[0], 1.0f, 1e-7);
    CHECK_NEAR(v[3], 1.0f, 1e-7);
    float r[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float before = r[0] * r[0] + r[2] * r[2];
    rope_rotate(r, 4, 7.0f, 10000.0f, false);
    CHECK_NEAR(r[0] * r[0] + r[2] * r[2], before, 1e-4);
    float ri[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    rope_rotate(ri, 4, 7.0f, 10000.0f, true);
    CHECK_NEAR(ri[0] * ri[0] + ri[1] * ri[1], 1.0f + 4.0f, 1e-4);

    // Softmax without a sink sums to one; a large sink takes most of the mass.
    float s[3] = {1.0f, 2.0f, 3.0f};
    double mass = softmax_with_sink(s, 3, -INFINITY);
    CHECK_NEAR(mass, 1.0, 1e-6);
    CHECK_NEAR(s[0] + s[1] + s[2], 1.0, 1e-6);
    CHECK(s[2] > s[1] && s[1] > s[0]);
    float s2[3] = {1.0f, 2.0f, 3.0f};
    mass = softmax_with_sink(s2, 3, 30.0f);
    CHECK(mass < 1e-6);
    CHECK_NEAR(s2[0] + s2[1] + s2[2], mass, 1e-9);

    // Router: sigmoid is monotonic, so the top-k of the logits are the top-k of the scores.
    const float logits[5] = {-1.0f, 3.0f, 0.5f, 3.0f, 2.0f};
    std::vector<RouteWeight> rw = route_top_k(logits, 5, 3, true, 1.0f);
    CHECK(rw.size() == 3);
    CHECK(rw[0].expert == 1);   // tie at 3.0 breaks towards the lower index
    CHECK(rw[1].expert == 3);
    CHECK(rw[2].expert == 4);
    double sum = 0.0;
    for (const RouteWeight& rw1 : rw) sum += rw1.weight;
    CHECK_NEAR(sum, 1.0, 1e-6);
    std::vector<RouteWeight> un = route_top_k(logits, 5, 3, false, 2.0f);
    double usum = 0.0;
    for (const RouteWeight& rw2 : un) usum += rw2.weight;
    CHECK_NEAR(usum, 2.0 * (sigmoid(3.0f) + sigmoid(3.0f) + sigmoid(2.0f)), 1e-5);
}

void test_reader(const std::string& dir) {
    Kvs k;
    k.add([](Buf& b, const std::string& key) { kv_str(b, key, "flint"); }, "general.architecture");
    k.add([](Buf& b, const std::string& key) { kv_u8(b, key, 200); }, "t.u8");
    k.add([](Buf& b, const std::string& key) { kv_i8(b, key, -100); }, "t.i8");
    k.add([](Buf& b, const std::string& key) { kv_u16(b, key, 60000); }, "t.u16");
    k.add([](Buf& b, const std::string& key) { kv_i16(b, key, -30000); }, "t.i16");
    k.add([](Buf& b, const std::string& key) { kv_u32(b, key, 4000000000u); }, "t.u32");
    k.add([](Buf& b, const std::string& key) { kv_i32(b, key, -2000000000); }, "t.i32");
    k.add([](Buf& b, const std::string& key) { kv_f32(b, key, 1.5f); }, "t.f32");
    k.add([](Buf& b, const std::string& key) { kv_bool(b, key, true); }, "t.bool");
    k.add([](Buf& b, const std::string& key) { kv_str(b, key, "hello"); }, "t.str");
    k.add([](Buf& b, const std::string& key) { kv_array_u32(b, key, {1, 2, 3}); }, "t.arr_u32");
    k.add([](Buf& b, const std::string& key) { kv_array_str(b, key, {"a", "bb"}); }, "t.arr_str");
    k.add([](Buf& b, const std::string& key) { kv_u64(b, key, 123456789012345ULL); }, "t.u64");
    k.add([](Buf& b, const std::string& key) { kv_i64(b, key, -123456789012345LL); }, "t.i64");
    k.add([](Buf& b, const std::string& key) { kv_f64(b, key, 2.25); }, "t.f64");
    k.done();

    const std::vector<float> f = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<TSpec> ts;
    ts.push_back(tensor<float>("f32.weight", {4, 2}, 0, f));
    // Q8_0: one block of 32 values, scale 0.5, quants 0..31
    TSpec q;
    q.name = "q8.weight";
    q.ne = {32};
    q.type = 8;
    q.data.pod<uint16_t>(0x3800);   // fp16 0.5
    for (int i = 0; i < 32; ++i) q.data.pod<int8_t>(static_cast<int8_t>(i));
    ts.push_back(q);

    const std::string path = dir + "/reader.gguf";
    write_gguf(path, k.b, ts);

    Model m = Model::open(path);
    CHECK(m.files().size() == 1);
    CHECK(m.files()[0]->version() == 3);
    CHECK(m.architecture() == "flint");
    CHECK(m.tensors().size() == 2);
    CHECK(m.meta().size() == 15);   // general.architecture plus fourteen typed keys
    CHECK(m.meta_u64("t.u8", 0) == 200);
    CHECK(m.meta_u64("t.i8", 0) == static_cast<uint64_t>(-100));
    CHECK(m.meta_u64("t.u16", 0) == 60000);
    CHECK(m.meta_u64("t.i16", 0) == static_cast<uint64_t>(-30000));
    CHECK(m.meta_u64("t.u32", 0) == 4000000000u);
    CHECK(m.meta_u64("t.i32", 0) == static_cast<uint64_t>(-2000000000));
    CHECK_NEAR(m.meta_f64("t.f32", 0.0), 1.5, 1e-9);
    CHECK(m.meta_u64("t.bool", 0) == 1);
    CHECK(m.meta_str("t.str", "") == "hello");
    CHECK(m.meta_u64("t.u64", 0) == 123456789012345ULL);
    CHECK(m.meta_u64("t.i64", 0) == static_cast<uint64_t>(-123456789012345LL));
    CHECK_NEAR(m.meta_f64("t.f64", 0.0), 2.25, 1e-12);
    const MetaValue& au = m.meta().at("t.arr_u32");
    CHECK(au.kind == MetaValue::Kind::Array && au.items.size() == 3);
    CHECK(au.items[2].as_u64() == 3);
    const MetaValue& as = m.meta().at("t.arr_str");
    CHECK(as.items.size() == 2 && as.items[1].s == "bb");

    const Tensor* ft = m.find("f32.weight");
    CHECK(ft != nullptr);
    if (ft) {
        CHECK(ft->row_width() == 4 && ft->rows() == 2);
        CHECK(ft->nbytes() == 32);
        float row[4];
        load_row(m, *ft, 1, row);
        CHECK_NEAR(row[0], 5.0, 1e-9);
        CHECK_NEAR(row[3], 8.0, 1e-9);
    }
    const Tensor* qt = m.find("q8.weight");
    CHECK(qt != nullptr);
    if (qt) {
        float row[32];
        load_row(m, *qt, 0, row);
        CHECK_NEAR(row[0], 0.0, 1e-6);
        CHECK_NEAR(row[1], 0.5, 1e-6);
        CHECK_NEAR(row[31], 15.5, 1e-6);
    }

    // A truncated file must be refused, not read past its end.
    const std::string cut = dir + "/truncated.gguf";
    write_gguf(cut, k.b, ts, 40);
    bool threw = false;
    try {
        Model::open(cut);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

void test_dequant(const std::string& dir) {
    Kvs k;
    k.add([](Buf& b, const std::string& key) { kv_str(b, key, "flint"); }, "general.architecture");
    k.done();

    // Q4_0: scale 1.0, nibbles 0..15 twice -> values (n-8)
    TSpec a;
    a.name = "q4_0.weight";
    a.ne = {32};
    a.type = 2;
    a.data.pod<uint16_t>(0x3c00);   // fp16 1.0
    for (int i = 0; i < 16; ++i) a.data.pod<uint8_t>(static_cast<uint8_t>((i << 4) | i));
    // Q4_1: scale 0.5, min -1.0, nibbles 0..15 -> 0.5*n - 1
    TSpec b;
    b.name = "q4_1.weight";
    b.ne = {32};
    b.type = 3;
    b.data.pod<uint16_t>(0x3800);   // 0.5
    b.data.pod<uint16_t>(0xbc00);   // -1.0
    for (int i = 0; i < 16; ++i) b.data.pod<uint8_t>(static_cast<uint8_t>((i << 4) | i));
    // An unsupported type must be refused by name.
    TSpec c;
    c.name = "bad.weight";
    c.ne = {256};
    c.type = 99;   // unknown GGUF type
    c.data.b.resize(128);

    const std::string path = dir + "/dequant.gguf";
    write_gguf(path, k.b, {a, b, c});
    Model m = Model::open(path);
    float row[32];
    load_row(m, *m.find("q4_0.weight"), 0, row);
    CHECK_NEAR(row[0], -8.0, 1e-6);
    CHECK_NEAR(row[15], 7.0, 1e-6);
    CHECK_NEAR(row[16], -8.0, 1e-6);
    CHECK_NEAR(row[31], 7.0, 1e-6);
    load_row(m, *m.find("q4_1.weight"), 0, row);
    CHECK_NEAR(row[0], -1.0, 1e-6);
    CHECK_NEAR(row[15], 6.5, 1e-6);
    bool threw = false;
    try {
        load_row(m, *m.find("bad.weight"), 0, row);
    } catch (const std::exception& e) {
        threw = std::string(e.what()).find("unknown") != std::string::npos;
    }
    CHECK(threw);
}

// Compares floats by ULP distance (like engine/tests/clean_p2/dequant_vectors_test.cpp).
uint32_t ulp_diff(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    if (x & 0x80000000u) x = 0x80000000u - x;
    else x |= 0x80000000u;
    if (y & 0x80000000u) y = 0x80000000u - y;
    else y |= 0x80000000u;
    return x > y ? x - y : y - x;
}

struct VectorCase {
    const char* stem;
    uint32_t type;
    uint32_t els;
    uint32_t bs;
};

// Every codec Flint reads is checked block by block against cleanroom float32 vectors.
void test_quant_vectors() {
    static const VectorCase cases[] = {
        {"f32", 0, 1, 4}, {"f16", 1, 1, 2}, {"q4_0", 2, 32, 18}, {"q4_1", 3, 32, 20},
        {"q5_0", 6, 32, 22}, {"q5_1", 7, 32, 24},
        {"q8_0", 8, 32, 34}, {"q2_k", 10, 256, 84}, {"q3_k", 11, 256, 110},
        {"q4_k", 12, 256, 144}, {"q5_k", 13, 256, 176}, {"q6_k", 14, 256, 210},
        {"q8_k", 15, 256, 292},
        {"iq2_xxs", 16, 256, 66}, {"iq2_xs", 17, 256, 74}, {"iq3_xxs", 18, 256, 98},
        {"iq1_s", 19, 256, 50}, {"iq4_nl", 20, 32, 18}, {"iq3_s", 21, 256, 110},
        {"iq2_s", 22, 256, 82}, {"iq4_xs", 23, 256, 136}, {"iq1_m", 29, 256, 56},
        {"bf16", 30, 1, 2},
    };
    const std::filesystem::path dir = std::filesystem::path(__FILE__).parent_path() / "vectors";
    for (const VectorCase& c : cases) {
        CHECK(quant::block_elements(c.type) == c.els);
        CHECK(quant::block_bytes(c.type) == c.bs);
        CHECK(flint::type_info(c.type).block == c.els && flint::type_info(c.type).bytes == c.bs && flint::type_info(c.type).known);
        std::ifstream bf(dir / (std::string(c.stem) + ".bin"), std::ios::binary);
        std::ifstream ef(dir / (std::string(c.stem) + ".expected.txt"));
        CHECK(bf.good() && ef.good());
        if (!bf.good() || !ef.good()) continue;
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(bf)), std::istreambuf_iterator<char>());
        std::vector<float> want;
        float v;
        while (ef >> v) want.push_back(v);
        const size_t blocks = raw.size() / c.bs;
        CHECK(raw.size() % c.bs == 0 && want.size() == blocks * c.els);
        if (want.size() != blocks * c.els) continue;
        std::vector<float> got(want.size());
        CHECK(quant::decode_row(c.type, raw.data(), static_cast<uint32_t>(want.size()), got.data()));
        uint32_t worst = 0;
        for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, ulp_diff(got[i], want[i]));
        if (worst > 4) {
            std::fprintf(stderr, "FAIL vector %s: worst ULP diff %u\n", c.stem, worst);
            ++g_fail;
        }
    }
    CHECK(!quant::decode_block(99, nullptr, nullptr));
    CHECK(!quant::decode_block(4, nullptr, nullptr));  // Q4_2, unknown block layout
}

// Both lanes must agree on every codec, including quantized norm weights, sinks and
// the two shared experts stored side by side in one 2D tensor.
void test_quant_parity(const std::string& dir) {
    static const uint32_t types[] = {0, 1, 8, 2, 3, 6, 7, 20, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 29, 30};
    for (uint32_t type : types) {
        const std::string path = dir + "/quant_" + std::to_string(type) + ".gguf";
        const uint32_t meta_type = quant::block_elements(type) <= 32 ? type : 8;
        write_tiny_model(path, false, false, type, meta_type, kQuantTiny);
        Model m = Model::open(path);
        std::vector<std::string> notes;
        const Geometry g = geometry_from(m, notes);
        CHECK(g.shared_expert_count == 2 && g.shared_expert_ffn == 1024);
        CHECK(g.has_sinks && g.has_shared_expert);
        const Weights w(m, g);
        CHECK(w.coverage().missing.empty() && w.coverage().mismatched.empty());
        RefOptions ropt;
        ropt.max_positions = 8;
        Reference ref(m, w, ropt);
        GpuOptions gopt;
        gopt.max_positions = 8;
        GpuEngine gpu(m, w, gopt);
        double worst = 0.0;
        for (uint32_t t : {1u, 2u, 3u}) {
            const std::vector<float> a = ref.forward(t);
            const std::vector<float>& b = gpu.forward(t);
            CHECK(a.size() == b.size() && a.size() == kQuantTiny.V);
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
            }
        }
        // Random weights can produce logits of order 1e4; 1e-2 is ~1e-6 relative and still catches
        // any real decoding or lane mismatch.
        if (worst > 1e-2) {
            std::fprintf(stderr, "FAIL quant parity type %u (%s): worst %.6g\n", type, flint::type_info(type).name, worst);
            ++g_fail;
        }
    }
}

void test_geometry_and_roles(const std::string& dir) {
    const std::string path = dir + "/tiny.gguf";
    write_tiny_model(path, false);
    Model m = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    CHECK(g.layers == kTiny.L && g.hidden == kTiny.H && g.experts == kTiny.E);
    CHECK(g.vocab == kTiny.V);   // from token_embd.weight, the file has no vocab_size key
    CHECK(g.dense_layers == 1);
    CHECK(g.is_full[0] && !g.is_full[1]);
    CHECK(g.uses_rope(0) == false && g.uses_rope(1) == true);
    CHECK(g.gating_func == 2 && g.expert_weights_norm && g.expert_weights_scale == 1.0f);
    CHECK(g.problems().empty());

    const Weights w(m, g);
    const Coverage c = w.coverage();
    CHECK(c.missing.empty());
    CHECK(c.mismatched.empty());
    CHECK(c.resolved == 3 + 12 + 16);
    CHECK(w.unclaimed().empty());

    // A missing router must be reported, not silently skipped.
    const std::string broken = dir + "/tiny_broken.gguf";
    write_tiny_model(broken, false, true);
    Model mb = Model::open(broken);
    const Geometry gb = geometry_from(mb, notes);
    const Coverage cb = Weights(mb, gb).coverage();
    CHECK(cb.missing.size() == 1);
    CHECK(!cb.missing.empty() && cb.missing[0].find("router") != std::string::npos);

    // A gating function the reference lane does not implement is a geometry problem.
    Kvs k;
    k.add([](Buf& b, const std::string& key) { kv_str(b, key, "flint"); }, "general.architecture");
    k.add([](Buf& b, const std::string& key) { kv_u32(b, key, 1); }, "flint.expert_gating_func");
    k.done();
    const std::string odd = dir + "/odd.gguf";
    write_gguf(odd, k.b, {});
    Model mo = Model::open(odd);
    const Geometry go = geometry_from(mo, notes);
    CHECK(!go.problems().empty());
}

void test_reference(const std::string& dir) {
    const std::string path = dir + "/tiny.gguf";
    write_tiny_model(path, false);
    Model m = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    const Weights w(m, g);

    RefOptions opt;
    opt.max_positions = 16;
    Reference ref(m, w, opt);
    const std::vector<float> a = ref.forward(1);
    CHECK(ref.position() == 1);
    CHECK(a.size() == kTiny.V);
    bool finite = true;
    for (float v : a) finite = finite && std::isfinite(v);
    CHECK(finite);
    uint32_t best = 0;
    for (uint32_t i = 1; i < a.size(); ++i) {
        if (a[i] > a[best]) best = i;
    }
    CHECK(ref.greedy() == best);

    // The same tokens give the same logits, run after run.
    Reference ref2(m, w, opt);
    for (uint32_t t : {1u, 2u, 3u}) ref2.forward(t);
    Reference ref3(m, w, opt);
    std::vector<float> last;
    for (uint32_t t : {1u, 2u, 3u}) last = ref3.forward(t);
    bool same = true;
    for (uint32_t i = 0; i < last.size(); ++i) same = same && last[i] == ref2.logits()[i];
    CHECK(same);

    // The sliding layer must change the answer: with every layer full attention (NoPE, no window)
    // the logits differ from the sliding schedule on the same weights.
    const std::string full_path = dir + "/tiny_full.gguf";
    write_tiny_model(full_path, true);
    Model mf = Model::open(full_path);
    const Geometry gf = geometry_from(mf, notes);
    const Weights wf(mf, gf);
    Reference reff(mf, wf, opt);
    std::vector<float> last_full;
    for (uint32_t t : {1u, 2u, 3u}) last_full = reff.forward(t);
    bool differs = false;
    for (uint32_t i = 0; i < last.size(); ++i) differs = differs || std::fabs(last[i] - last_full[i]) > 1e-6f;
    CHECK(differs);

    // Out-of-range tokens and the position limit are refused.
    bool threw = false;
    try {
        ref.forward(kTiny.V + 1);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

void test_gpu_lane(const std::string& dir) {
    const std::string path = dir + "/tiny.gguf";
    write_tiny_model(path, false);
    Model m = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    const Weights w(m, g);

    RefOptions ropt;
    ropt.max_positions = 16;
    Reference ref(m, w, ropt);
    GpuOptions gopt;
    gopt.max_positions = 16;
    GpuEngine gpu(m, w, gopt);
    CHECK(gpu.position() == 0);

    // The GPU lane must reproduce the reference lane token by token, through the sliding window,
    // the learned sinks, the NoPE layers and the expert routing.
    double worst = 0.0;
    for (uint32_t t : {1u, 2u, 3u, 4u, 5u, 6u}) {
        const std::vector<float> a = ref.forward(t);
        const std::vector<float>& b = gpu.forward(t);
        CHECK(a.size() == b.size());
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
        }
        CHECK(ref.greedy() == gpu.greedy());
    }
    CHECK(worst < 1e-4);
    CHECK(gpu.position() == 6);

    // The two RoPE pairings are different code paths in the kernel; both must still agree.
    GpuOptions interleaved = gopt;
    interleaved.rope_interleaved = true;
    RefOptions ref_interleaved = ropt;
    ref_interleaved.rope_interleaved = true;
    GpuEngine gpu2(m, w, interleaved);
    Reference ref2(m, w, ref_interleaved);
    for (uint32_t t : {1u, 2u, 3u}) {
        const std::vector<float> a = ref2.forward(t);
        const std::vector<float>& b = gpu2.forward(t);
        for (size_t i = 0; i < a.size(); ++i) CHECK(std::fabs(a[i] - b[i]) < 1e-4f);
    }

    // Position limit and bad tokens are refused here too.
    bool threw = false;
    try {
        gpu.forward(kTiny.V + 1);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

// ---- the KV cache features: fp16 storage, the paged swap to RAM, and prefix reuse ---------------------

// fp16 storage must halve the cache bytes, report itself, and stay close to the fp32 lane. The
// cache is the only allocation that changes with the format, so the difference of device_bytes()
// between two engines is exactly the cache saving.
void test_kv_fp16(const std::string& dir) {
    const std::string path = dir + "/tiny.gguf";
    write_tiny_model(path, false);
    Model m = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    const Weights w(m, g);

    GpuOptions f32opt;
    f32opt.max_positions = 16;
    GpuEngine gpu32(m, w, f32opt);
    CHECK(!gpu32.kv_fp16());

    GpuOptions f16opt = f32opt;
    f16opt.kv = KvFormat::Fp16;
    GpuEngine gpu16(m, w, f16opt);
    CHECK(gpu16.kv_fp16());

    // The pool is padded to whole 64-token pages: 2 layers * 1 page * (K + V). fp16 halves it.
    const size_t kv_width = g.kv_width();
    const size_t pages = static_cast<size_t>(g.layers) * ((16 + 63) / 64);
    CHECK(gpu32.device_bytes() - gpu16.device_bytes() == pages * 2 * 64 * kv_width * 4 / 2);

    // Same tokens, logits within half-precision storage error of the fp32 lane.
    double worst = 0.0;
    for (uint32_t t : {1u, 2u, 3u, 4u, 5u, 6u}) {
        const std::vector<float>& a = gpu32.forward(t);
        const std::vector<float>& b = gpu16.forward(t);
        CHECK(a.size() == b.size());
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    // K and V are rounded to half (~1e-3 relative), so the logits drift by a similar fraction.
    // The tiny model's logits are of order 1; 0.05 catches any real lane bug with room to spare.
    if (worst > 0.05) {
        std::fprintf(stderr, "FAIL fp16 parity: worst %.6g\n", worst);
        ++g_fail;
    }
    CHECK(gpu16.kv_device_pages() == gpu16.kv_total_pages());
    CHECK(gpu16.kv_host_bytes() == 0);
}

// A tiny kv_device_bytes forces the cache into fewer device pages than the model needs: pages
// evict to host RAM in LRU order and come back unchanged. This runs a context longer than one
// page (64 tokens) so the attention window crosses page boundaries while it thrashes.
void test_kv_paged(const std::string& dir) {
    const std::string path = dir + "/tiny_long.gguf";
    write_tiny_model(path, false, false, 0, 0, kTiny, 160);
    Model m = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    const Weights w(m, g);

    RefOptions ropt;
    ropt.max_positions = 160;
    Reference ref(m, w, ropt);

    GpuOptions big;
    big.max_positions = 160;
    GpuEngine whole(m, w, big);
    CHECK(whole.kv_device_pages() == whole.kv_total_pages());

    // One page is 64 tokens * kv_width * 4 bytes (fp32) and holds K or V for one layer; the model
    // has 6 pages (2 layers x 3). A budget of 2 fp32 pages = 4 fp16 pages is not enough for the
    // whole cache either way, so auto falls to fp16 with 2 resident slots and the host store
    // behind them: the full layer reads 3 pages a token with 2 resident.
    const size_t page_bytes = 64 * static_cast<size_t>(g.kv_width()) * 4;
    GpuOptions small = big;
    small.kv_device_bytes = 2 * page_bytes;
    GpuEngine paged(m, w, small);
    CHECK(paged.kv_device_pages() < paged.kv_total_pages());
    CHECK(paged.kv_device_pages() == 2);
    CHECK(paged.kv_total_pages() == 6);
    CHECK(paged.kv_fp16());

    // The paged lane vs a full-resident fp16 engine over 70 tokens: the sliding layer's window
    // moves across page borders (positions 62..65) and the full layer reads every page on every
    // token. Same storage, same math: only the accumulation order differs.
    GpuOptions f16whole = big;
    f16whole.kv = KvFormat::Fp16;
    GpuEngine whole16(m, w, f16whole);
    CHECK(whole16.kv_fp16() && whole16.kv_device_pages() == whole16.kv_total_pages());
    double worst = 0.0;
    Lcg rng(77);
    const std::vector<float> toks = rng.take(70);
    bool spilled = false;
    for (uint32_t i = 0; i < 70; ++i) {
        const uint32_t t = static_cast<uint32_t>(std::fabs(toks[i]) * 15.0f);
        const std::vector<float>& a = whole16.forward(t);
        const std::vector<float>& b = paged.forward(t);
        for (size_t j = 0; j < a.size() && j < b.size(); ++j) worst = std::max(worst, std::fabs(static_cast<double>(a[j]) - b[j]));
        if (paged.kv_host_bytes() > 0) spilled = true;
    }
    if (worst > 1e-4) {
        std::fprintf(stderr, "FAIL paged vs resident parity: worst %.6g\n", worst);
        ++g_fail;
    }
    CHECK(spilled);
    CHECK(paged.kv_host_bytes() > 0);
    CHECK(paged.kv_host_bytes() <= paged.kv_total_pages() * 2 * page_bytes / 2);

    // The same paged run against the fp32 reference: fp16 storage noise, the looser bound.
    Reference ref16(m, w, ropt);
    GpuOptions again = small;
    GpuEngine paged2(m, w, again);
    Lcg rng2(77);
    const std::vector<float> toks2 = rng2.take(70);
    double worst16 = 0.0;
    for (uint32_t i = 0; i < 70; ++i) {
        const uint32_t t = static_cast<uint32_t>(std::fabs(toks2[i]) * 15.0f);
        const std::vector<float>& b = paged2.forward(t);
        const std::vector<float>& a = ref16.forward(t);
        for (size_t j = 0; j < a.size() && j < b.size(); ++j) worst16 = std::max(worst16, std::fabs(static_cast<double>(a[j]) - b[j]));
    }
    if (worst16 > 0.05) {
        std::fprintf(stderr, "FAIL paged fp16 vs reference: worst %.6g\n", worst16);
        ++g_fail;
    }
    CHECK(paged2.kv_host_bytes() > 0);
}

// rewind() keeps the KV cache below the position and drops the rest, so a divergent continuation
// from a shared prefix equals the same tokens fed to a fresh engine.
void test_rewind(const std::string& dir) {
    const std::string path = dir + "/tiny.gguf";
    write_tiny_model(path, false);
    Model m = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    const Weights w(m, g);

    GpuOptions opt;
    opt.max_positions = 16;
    GpuEngine gpu(m, w, opt);
    for (uint32_t t : {1u, 2u, 3u, 4u}) gpu.forward(t);
    CHECK(gpu.position() == 4);
    gpu.rewind(2);
    CHECK(gpu.position() == 2);

    GpuEngine fresh(m, w, opt);
    for (uint32_t t : {1u, 2u}) fresh.forward(t);

    // The same continuation [3, 5] after the rewind vs on a fresh engine: identical inputs, so
    // the logits agree to float noise (the cache below position 2 was written by the same tokens).
    const std::vector<float>& a = gpu.forward(3);
    const std::vector<float>& b = fresh.forward(3);
    double worst = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
    CHECK(worst < 1e-6);
    const std::vector<float>& c = gpu.forward(5);
    const std::vector<float>& d = fresh.forward(5);
    worst = 0.0;
    for (size_t i = 0; i < c.size() && i < d.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(c[i]) - d[i]));
    CHECK(worst < 1e-6);

    // Rewinding forward is refused (the position is 4 here: two more forwards after the rewind).
    bool threw = false;
    try {
        gpu.rewind(5);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    // rewind(0) is reset(): the next request starts from position 0.
    gpu.rewind(0);
    CHECK(gpu.position() == 0);

    // The paged lane rewinds too: pages of the dropped tail are stale but never read.
    GpuOptions small = opt;
    small.kv_device_bytes = 1;   // fewer than one page: every page swap goes through the host
    GpuEngine paged(m, w, small);
    CHECK(paged.kv_device_pages() < paged.kv_total_pages());
    for (uint32_t t : {1u, 2u, 3u, 4u}) paged.forward(t);
    paged.rewind(1);
    const std::vector<float>& e = paged.forward(7);
    GpuEngine pfresh(m, w, small);
    pfresh.forward(1);
    const std::vector<float>& f = pfresh.forward(7);
    worst = 0.0;
    for (size_t i = 0; i < e.size() && i < f.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(e[i]) - f[i]));
    CHECK(worst < 1e-6);
}

// The serve lane's reuse decision: how many prompt tokens a request continues from.
void test_serve_resume_start() {
    const std::vector<uint32_t> none;
    CHECK(serve_detail::resume_start(none, {1, 2, 3}) == 0);
    CHECK(serve_detail::resume_start({1, 2, 3}, none) == 0);
    CHECK(serve_detail::resume_start({1, 2, 3}, {4, 5}) == 0);            // nothing in common
    CHECK(serve_detail::resume_start({1, 2, 3}, {1, 2, 4}) == 2);        // common prefix of two
    CHECK(serve_detail::resume_start({1, 2, 3}, {1, 2, 3}) == 2);        // whole prompt resident: the last token is read again
    CHECK(serve_detail::resume_start({1, 2, 3, 4, 5}, {1, 2}) == 1);     // shorter prompt: one token short of it
    CHECK(serve_detail::resume_start({1, 2, 3}, {1, 2, 3, 4, 5}) == 3);  // the resident part is the whole prefix
    CHECK(serve_detail::resume_start({7}, {7}) == 0);                    // a one-token prompt has nothing to reuse
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::filesystem::create_directories(dir);
    test_math();
    test_reader(dir);
    test_dequant(dir);
    test_quant_vectors();
    test_geometry_and_roles(dir);
    test_reference(dir);
    test_gpu_lane(dir);
    test_kv_fp16(dir);
    test_kv_paged(dir);
    test_rewind(dir);
    test_serve_resume_start();
    test_quant_parity(dir);
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("all flint unit tests passed\n");
    return 0;
}
