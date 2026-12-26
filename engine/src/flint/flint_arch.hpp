// flint_arch.hpp - Recursive Flint / Flint v1.1 geometry, layer schedule and tensor roles.
//
// The numbers below are the published config.json of RecursiveSI/flint and RecursiveSI/flint-v1.1
// (the two files are byte-identical: one architecture, two post-trained weight sets). Nothing here
// is measured; every value is read from the model's own metadata first and only falls back to these
// defaults when the file does not carry the key.
//
// Cleanroom: written from config.json, the safetensors index and the public model cards. No ggml,
// no llama.cpp, no copied code.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace flint {

// ---- published defaults (config.json) -------------------------------------------------------------

struct Defaults {
    static constexpr uint32_t kLayers = 49;
    static constexpr uint32_t kHidden = 2048;
    static constexpr uint32_t kDenseFfn = 6144;          // intermediate_size (dense layers 0 and 1)
    static constexpr uint32_t kHeadDim = 128;
    static constexpr uint32_t kHeads = 32;               // num_attention_heads
    static constexpr uint32_t kKvHeads = 4;              // num_key_value_heads (GQA 8:1)
    static constexpr uint32_t kExperts = 256;
    static constexpr uint32_t kExpertsPerTok = 6;
    static constexpr uint32_t kExpertFfn = 512;          // moe_intermediate_size
    static constexpr uint32_t kSharedExpertFfn = 1024;   // shared_expert_intermediate_size
    static constexpr uint32_t kVocab = 150144;
    static constexpr uint32_t kContext = 262144;         // max_position_embeddings, native (no rope scaling)
    static constexpr uint32_t kSlidingWindow = 513;      // current token + 512 preceding
    static constexpr float kRopeTheta = 10000.0f;
    static constexpr float kRmsEps = 1e-6f;
    // mlp_only_layers: the first two layers have a dense FFN, every other layer is MoE.
    static constexpr uint32_t kDenseLayers = 2;
    // Special token ids.
    static constexpr uint32_t kBos = 150000;
    static constexpr uint32_t kEos = 150001;
    static constexpr uint32_t kEosUser = 150003;
    static constexpr uint32_t kEosObservation = 150005;
    static constexpr uint32_t kEosDeveloper = 150018;
    // Recommended sampling (generation_config.json).
    static constexpr float kTemperature = 1.0f;
    static constexpr float kTopP = 0.95f;
    static constexpr uint32_t kTopK = 20;
};

// ---- layer schedule --------------------------------------------------------------------------------
//
// layer_types[49] = 14 full_attention + 35 sliding_attention. Full indices are 0,1,5,9,...,45,48:
// two full layers, then "3 sliding + 1 full" repeating, and the last layer is full.
// no_rope_layer_indices equals the full-attention indices: RoPE is applied on the sliding layers
// only, and the full-attention layers are NoPE.

inline std::vector<uint32_t> default_full_attention_layers() {
    std::vector<uint32_t> full;
    full.push_back(0);
    full.push_back(1);
    for (uint32_t l = 5; l <= 45; l += 4) full.push_back(l);
    full.push_back(48);
    return full;
}

struct Geometry {
    uint32_t layers = Defaults::kLayers;
    uint32_t hidden = Defaults::kHidden;
    uint32_t dense_ffn = Defaults::kDenseFfn;
    uint32_t head_dim = Defaults::kHeadDim;
    uint32_t heads = Defaults::kHeads;
    uint32_t kv_heads = Defaults::kKvHeads;
    uint32_t experts = Defaults::kExperts;
    uint32_t experts_per_tok = Defaults::kExpertsPerTok;
    uint32_t expert_ffn = Defaults::kExpertFfn;
    uint32_t shared_expert_ffn = Defaults::kSharedExpertFfn;
    uint32_t vocab = Defaults::kVocab;
    uint32_t context = Defaults::kContext;
    uint32_t sliding_window = Defaults::kSlidingWindow;
    uint32_t dense_layers = Defaults::kDenseLayers;   // leading dense-FFN layers
    float rope_theta = Defaults::kRopeTheta;
    float rms_eps = Defaults::kRmsEps;
    bool has_shared_expert = true;
    bool has_sinks = true;                            // softmax_type: "learnable"
    float logit_softcap = 0.0f;                       // config.json has no soft-cap field
    // Router settings read from the file (flint.expert_* keys).
    uint32_t shared_expert_count = 1;                  // flint.expert_shared_count
    uint32_t gating_func = 2;                          // flint.expert_gating_func; 2 = sigmoid
    bool expert_weights_norm = true;                   // flint.expert_weights_norm
    float expert_weights_scale = 1.0f;                 // flint.expert_weights_scale

    // is_full[l]: true when layer l is a full-attention (NoPE) layer.
    std::vector<bool> is_full;

    void apply_default_schedule() {
        is_full.assign(layers, false);
        for (uint32_t l : default_full_attention_layers()) {
            if (l < layers) is_full[l] = true;
        }
    }

    bool is_dense(uint32_t layer) const { return layer < dense_layers; }
    bool uses_rope(uint32_t layer) const { return !is_full[layer]; }
    uint32_t kv_group() const { return heads / kv_heads; }
    uint32_t kv_width() const { return kv_heads * head_dim; }

    // Human-readable problems with the geometry; empty when it is internally consistent.
    std::vector<std::string> problems() const {
        std::vector<std::string> out;
        if (is_full.size() != layers) out.push_back("layer schedule size does not match the layer count");
        if (heads == 0 || kv_heads == 0 || head_dim == 0) out.push_back("attention head geometry has a zero");
        if (heads % kv_heads != 0) out.push_back("query heads are not a multiple of KV heads");
        if (experts_per_tok > experts) out.push_back("more experts per token than experts");
        if (dense_layers > layers) out.push_back("more dense layers than layers");
        if (sliding_window == 0) out.push_back("sliding window is zero");
        if (gating_func != 2) out.push_back("expert_gating_func " + std::to_string(gating_func) + " is not the sigmoid router the reference lane implements");
        return out;
    }
};

// ---- tensor roles ----------------------------------------------------------------------------------
//
// The GGUF tensor names of the flint architecture are not published in the model card. The
// candidates below follow the naming that GGUF conversions of this model family use; they are a
// hypothesis to be confirmed against a real file with `strata-flint --info`, which prints every
// tensor name and every role it could not find. Nothing in the engine depends on a name beyond
// this table.

enum class Role {
    Embed,
    OutputNorm,
    Output,
    AttnNorm,
    Q,
    K,
    V,
    O,
    QNorm,
    KNorm,
    Sink,
    FfnNorm,
    Router,
    GateExps,
    UpExps,
    DownExps,
    GateShared,
    UpShared,
    DownShared,
    Gate,
    Up,
    Down,
};

inline const char* role_name(Role r) {
    switch (r) {
    case Role::Embed: return "embedding";
    case Role::OutputNorm: return "output norm";
    case Role::Output: return "output head";
    case Role::AttnNorm: return "attention norm";
    case Role::Q: return "query";
    case Role::K: return "key";
    case Role::V: return "value";
    case Role::O: return "attention output";
    case Role::QNorm: return "query norm";
    case Role::KNorm: return "key norm";
    case Role::Sink: return "attention sink";
    case Role::FfnNorm: return "FFN norm";
    case Role::Router: return "router";
    case Role::GateExps: return "expert gate";
    case Role::UpExps: return "expert up";
    case Role::DownExps: return "expert down";
    case Role::GateShared: return "shared expert gate";
    case Role::UpShared: return "shared expert up";
    case Role::DownShared: return "shared expert down";
    case Role::Gate: return "dense gate";
    case Role::Up: return "dense up";
    case Role::Down: return "dense down";
    }
    return "role";
}

// Candidate GGUF names for a role. Layer roles take the layer index; "blk.N." is the GGUF block
// prefix. The first name that exists in the file wins.
inline std::vector<std::string> role_candidates(Role role, uint32_t layer = 0) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    switch (role) {
    case Role::Embed: return {"token_embd.weight"};
    case Role::OutputNorm: return {"output_norm.weight"};
    case Role::Output: return {"output.weight", "lm_head.weight"};
    case Role::AttnNorm: return {p + "attn_norm.weight"};
    case Role::Q: return {p + "attn_q.weight"};
    case Role::K: return {p + "attn_k.weight"};
    case Role::V: return {p + "attn_v.weight"};
    case Role::O: return {p + "attn_output.weight", p + "attn_o.weight"};
    case Role::QNorm: return {p + "attn_q_norm.weight"};
    case Role::KNorm: return {p + "attn_k_norm.weight"};
    case Role::Sink: return {p + "attn_sinks", p + "attn_sinks.weight", p + "attn_softmax_offset", p + "attn_sink.weight"};
    case Role::FfnNorm: return {p + "ffn_norm.weight"};
    case Role::Router: return {p + "ffn_gate_inp.weight"};
    case Role::GateExps: return {p + "ffn_gate_exps.weight"};
    case Role::UpExps: return {p + "ffn_up_exps.weight"};
    case Role::DownExps: return {p + "ffn_down_exps.weight"};
    case Role::GateShared: return {p + "ffn_gate_shexp.weight"};
    case Role::UpShared: return {p + "ffn_up_shexp.weight"};
    case Role::DownShared: return {p + "ffn_down_shexp.weight"};
    case Role::Gate: return {p + "ffn_gate.weight"};
    case Role::Up: return {p + "ffn_up.weight"};
    case Role::Down: return {p + "ffn_down.weight"};
    }
    return {};
}

// The roles a layer needs, in the order the forward pass uses them.
inline std::vector<Role> layer_roles(const Geometry& g, uint32_t layer) {
    std::vector<Role> r = {Role::AttnNorm, Role::Q, Role::K, Role::V, Role::O, Role::FfnNorm};
    if (g.has_sinks) {
        r.push_back(Role::QNorm);
        r.push_back(Role::KNorm);
        r.push_back(Role::Sink);
    }
    if (g.is_dense(layer)) {
        r.push_back(Role::Gate);
        r.push_back(Role::Up);
        r.push_back(Role::Down);
    } else {
        r.push_back(Role::Router);
        r.push_back(Role::GateExps);
        r.push_back(Role::UpExps);
        r.push_back(Role::DownExps);
        if (g.has_shared_expert) {
            r.push_back(Role::GateShared);
            r.push_back(Role::UpShared);
            r.push_back(Role::DownShared);
        }
    }
    return r;
}

}  // namespace flint
