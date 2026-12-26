// flint_model.hpp - geometry read from the file, and role -> tensor resolution with a coverage report.
//
// The engine never trusts the published defaults blindly: every value is taken from the file's own
// metadata when the key exists, and `notes` records where each value came from so `--info` can say
// what is confirmed by the file and what is still a default.

#pragma once

#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "flint_arch.hpp"
#include "flint_gguf.hpp"

namespace flint {

// Reads the geometry from the model's metadata. Keys are looked up under the file's own
// architecture prefix (for example "flint.block_count"); unknown keys leave the default in place.
inline Geometry geometry_from(const Model& m, std::vector<std::string>& notes) {
    Geometry g;
    const std::string p = m.architecture().empty() ? "flint" : m.architecture();

    auto u32 = [&](uint32_t& dst, const char* key, const char* what) {
        const std::string k = p + "." + key;
        if (m.has_meta(k)) {
            dst = static_cast<uint32_t>(m.meta_u64(k, dst));
            notes.push_back(std::string(what) + " from " + k);
        } else {
            notes.push_back(std::string(what) + " is the published default (no " + k + " in the file)");
        }
    };
    auto f32 = [&](float& dst, const char* key, const char* what) {
        const std::string k = p + "." + key;
        if (m.has_meta(k)) {
            dst = static_cast<float>(m.meta_f64(k, dst));
            notes.push_back(std::string(what) + " from " + k);
        } else {
            notes.push_back(std::string(what) + " is the published default (no " + k + " in the file)");
        }
    };
    auto boolean = [&](bool& dst, const char* key, const char* what) {
        const std::string k = p + "." + key;
        if (m.has_meta(k)) {
            dst = m.meta_u64(k, dst ? 1 : 0) != 0;
            notes.push_back(std::string(what) + " from " + k);
        } else {
            notes.push_back(std::string(what) + " is the published default (no " + k + " in the file)");
        }
    };

    u32(g.layers, "block_count", "layer count");
    u32(g.hidden, "embedding_length", "hidden size");
    u32(g.dense_ffn, "feed_forward_length", "dense FFN width");
    u32(g.expert_ffn, "expert_feed_forward_length", "expert FFN width");
    u32(g.experts, "expert_count", "expert count");
    u32(g.experts_per_tok, "expert_used_count", "experts per token");
    u32(g.shared_expert_ffn, "expert_shared_feed_forward_length", "shared expert FFN width");
    u32(g.heads, "attention.head_count", "query head count");
    u32(g.kv_heads, "attention.head_count_kv", "KV head count");
    u32(g.head_dim, "attention.key_length", "head dimension");
    u32(g.context, "context_length", "context length");
    u32(g.sliding_window, "attention.sliding_window", "sliding window");
    f32(g.rope_theta, "rope.freq_base", "RoPE base");
    f32(g.rms_eps, "attention.layer_norm_rms_epsilon", "RMS epsilon");
    u32(g.shared_expert_count, "expert_shared_count", "shared expert count");
    u32(g.gating_func, "expert_gating_func", "router gating function (2 = sigmoid)");
    boolean(g.expert_weights_norm, "expert_weights_norm", "router weight renormalization");
    f32(g.expert_weights_scale, "expert_weights_scale", "router weight scale");

    // Vocabulary: the metadata key when the file has one, otherwise the embedding tensor's shape.
    if (m.has_meta(p + ".vocab_size")) {
        u32(g.vocab, "vocab_size", "vocabulary size");
    } else if (const Tensor* emb = m.find("token_embd.weight")) {
        if (emb->ne.size() == 2) {
            g.vocab = static_cast<uint32_t>(emb->ne[1]);
            notes.push_back("vocabulary size from the shape of token_embd.weight (" + std::to_string(g.vocab) + ")");
        }
    } else {
        notes.push_back("vocabulary size is the published default (no " + p + ".vocab_size and no token_embd.weight)");
    }

    // Layer schedule: a string array of layer types, or an integer rope pattern where 1 means RoPE
    // is applied (the sliding layers) and 0 means NoPE (the full-attention layers).
    g.apply_default_schedule();
    const std::string types_key = p + ".attention.layer_types";
    const std::string rope_key = p + ".attention.rope_pattern";
    if (m.has_meta(types_key) && m.meta().at(types_key).kind == MetaValue::Kind::Array) {
        const auto& a = m.meta().at(types_key).items;
        if (a.size() != g.layers) {
            notes.push_back(types_key + " has " + std::to_string(a.size()) + " entries, not " + std::to_string(g.layers) + ": default schedule kept");
        } else {
            for (uint32_t l = 0; l < g.layers; ++l) {
                const std::string& t = a[l].s;
                g.is_full[l] = (t == "full_attention" || t == "full");
            }
            notes.push_back("layer schedule from " + types_key);
        }
    } else if (m.has_meta(rope_key) && m.meta().at(rope_key).kind == MetaValue::Kind::Array) {
        const auto& a = m.meta().at(rope_key).items;
        if (a.size() != g.layers) {
            notes.push_back(rope_key + " has " + std::to_string(a.size()) + " entries, not " + std::to_string(g.layers) + ": default schedule kept");
        } else {
            for (uint32_t l = 0; l < g.layers; ++l) g.is_full[l] = a[l].as_u64() == 0;
            notes.push_back("layer schedule from " + rope_key + " (1 = RoPE on a sliding layer, 0 = NoPE on a full layer)");
        }
    } else {
        notes.push_back("layer schedule is the published default (no " + types_key + " or " + rope_key + " in the file)");
    }

    // Cross-check against the sliding-window pattern when the file carries both: a layer is
    // sliding exactly when it is not a full-attention layer.
    const std::string sw_key = p + ".attention.sliding_window_pattern";
    if (m.has_meta(sw_key) && m.meta().at(sw_key).kind == MetaValue::Kind::Array) {
        const auto& a = m.meta().at(sw_key).items;
        uint32_t disagree = 0;
        if (a.size() == g.layers) {
            for (uint32_t l = 0; l < g.layers; ++l) {
                const bool sliding = a[l].as_u64() != 0;
                if (sliding == g.is_full[l]) ++disagree;
            }
        } else {
            disagree = g.layers;
        }
        if (disagree == 0) {
            notes.push_back("sliding_window_pattern agrees with the layer schedule on every layer");
        } else {
            notes.push_back("sliding_window_pattern disagrees with the layer schedule on " + std::to_string(disagree) +
                            " layers, or has the wrong length");
        }
    }

    // Dense leading layers: leading_dense_block_count, then mlp_only_layers, then the tensors.
    const std::string dense_key = p + ".leading_dense_block_count";
    if (m.has_meta(dense_key)) {
        g.dense_layers = static_cast<uint32_t>(m.meta_u64(dense_key, g.dense_layers));
        notes.push_back("leading dense layers from " + dense_key);
    } else if (m.has_meta(p + ".mlp_only_layers") && m.meta().at(p + ".mlp_only_layers").kind == MetaValue::Kind::Array) {
        const auto& items = m.meta().at(p + ".mlp_only_layers").items;
        uint32_t leading = 0;
        for (const auto& v : items) {
            if (v.as_u64() != leading) break;
            ++leading;
        }
        g.dense_layers = leading;
        notes.push_back("leading dense layers from " + p + ".mlp_only_layers");
    } else {
        uint32_t leading = 0;
        while (leading < g.layers) {
            const std::string lp = "blk." + std::to_string(leading) + ".";
            const bool dense = m.find(lp + "ffn_gate.weight") != nullptr && m.find(lp + "ffn_gate_exps.weight") == nullptr;
            if (!dense) break;
            ++leading;
        }
        if (leading > 0) {
            g.dense_layers = leading;
            notes.push_back("leading dense layers counted from the tensors (" + std::to_string(leading) + ")");
        } else {
            notes.push_back("leading dense layers are the published default (no " + dense_key + " and no dense FFN tensors found)");
        }
    }

    // Shared expert and sinks: decided by the tensors when they are there.
    g.has_shared_expert = m.find("blk." + std::to_string(std::min<uint32_t>(g.dense_layers, g.layers - 1)) + ".ffn_gate_shexp.weight") != nullptr;
    g.has_sinks = m.find("blk.0.attn_sinks") != nullptr || m.find("blk.0.attn_sinks.weight") != nullptr ||
                  m.find("blk.0.attn_softmax_offset") != nullptr || m.find("blk.0.attn_sink.weight") != nullptr;
    if (!g.has_sinks) notes.push_back("no attention-sink tensor found under the known names; the sink role stays unresolved");
    if (!g.has_shared_expert) notes.push_back("no shared-expert tensor found under the known names");
    if (g.has_shared_expert && g.shared_expert_count > 1) {
        const Tensor* sg = m.find("blk." + std::to_string(std::min<uint32_t>(g.dense_layers, g.layers - 1)) + ".ffn_gate_shexp.weight");
        if (sg && sg->ne.size() == 2) {
            notes.push_back("the file declares " + std::to_string(g.shared_expert_count) +
                            " always-active shared experts side by side in one tensor of width " + std::to_string(sg->ne[1]) +
                            " (" + std::to_string(sg->ne[1] / g.shared_expert_count) +
                            " each); their outputs are summed unweighted");
        }
    }
    if (g.gating_func != 2) {
        notes.push_back("expert_gating_func is " + std::to_string(g.gating_func) +
                        ", not the 2 (sigmoid) the reference lane implements");
    }

    return g;
}

// ---- role resolution -------------------------------------------------------------------------------

struct Coverage {
    size_t resolved = 0;
    std::vector<std::string> missing;    // "blk.7 router: none of blk.7.ffn_gate_inp.weight"
    std::vector<std::string> mismatched; // "blk.7 query: shape [..] does not match [2048, 4096]"
};

class Weights {
public:
    Weights(const Model& m, const Geometry& g) : m_(m), g_(g) {}

    // The tensor for a role, or nullptr. `used_name` reports which candidate matched.
    const Tensor* get(Role role, uint32_t layer = 0, std::string* used_name = nullptr) const {
        for (const std::string& name : role_candidates(role, layer)) {
            if (const Tensor* t = m_.find(name)) {
                if (used_name) *used_name = name;
                return t;
            }
        }
        return nullptr;
    }

    const Model& model() const { return m_; }
    const Geometry& geometry() const { return g_; }

    // Expected GGUF shapes (ne order) for a role, empty when the role has no fixed shape.
    // A role can have more than one acceptable shape: the shared expert is stored either as one
    // wide expert or as one tensor per shared expert.
    std::vector<std::vector<uint64_t>> expected_shapes(Role role, uint32_t layer) const {
        (void)layer;   // every layer of a role has the same shape in this architecture
        const uint64_t h = g_.hidden;
        const uint64_t q = static_cast<uint64_t>(g_.heads) * g_.head_dim;
        const uint64_t kv = static_cast<uint64_t>(g_.kv_heads) * g_.head_dim;
        switch (role) {
        case Role::Embed:
        case Role::Output: return {{h, g_.vocab}};
        case Role::OutputNorm:
        case Role::AttnNorm:
        case Role::FfnNorm: return {{h}};
        case Role::Q: return {{h, q}};
        case Role::K:
        case Role::V: return {{h, kv}};
        case Role::O: return {{q, h}};
        case Role::QNorm:
        case Role::KNorm: return {{g_.head_dim}};
        case Role::Sink: return {{g_.heads}};
        case Role::Router: return {{h, g_.experts}};
        case Role::GateExps:
        case Role::UpExps: return {{h, g_.expert_ffn, g_.experts}};
        case Role::DownExps: return {{g_.expert_ffn, h, g_.experts}};
        case Role::GateShared:
        case Role::UpShared:
            return {{h, g_.shared_expert_ffn}, {h, g_.shared_expert_ffn, g_.shared_expert_count}};
        case Role::DownShared:
            return {{g_.shared_expert_ffn, h}, {g_.shared_expert_ffn, h, g_.shared_expert_count}};
        case Role::Gate:
        case Role::Up: return {{h, g_.dense_ffn}};
        case Role::Down: return {{g_.dense_ffn, h}};
        }
        return {};
    }

    // Resolves every role of every layer and reports what is missing or has an unexpected shape.
    Coverage coverage() const {
        Coverage c;
        auto check = [&](Role role, uint32_t layer, const char* where) {
            std::string used;
            const Tensor* t = get(role, layer, &used);
            const std::vector<std::string> names = role_candidates(role, layer);
            if (!t) {
                std::string msg = std::string(where) + " " + role_name(role) + ": none of";
                for (const std::string& n : names) msg += " " + n;
                c.missing.push_back(msg);
                return;
            }
            ++c.resolved;
            const std::vector<std::vector<uint64_t>> wants = expected_shapes(role, layer);
            bool ok = wants.empty();
            for (const auto& w : wants) ok = ok || (w == t->ne);
            if (!ok) {
                std::ostringstream os;
                os << where << " " << role_name(role) << " (" << used << "): shape [";
                for (size_t k = 0; k < t->ne.size(); ++k) os << (k ? "," : "") << t->ne[k];
                os << "] does not match the expected ";
                for (size_t i = 0; i < wants.size(); ++i) {
                    os << (i ? " or [" : "[");
                    for (size_t k = 0; k < wants[i].size(); ++k) os << (k ? "," : "") << wants[i][k];
                    os << "]";
                }
                c.mismatched.push_back(os.str());
            }
        };

        check(Role::Embed, 0, "model");
        check(Role::OutputNorm, 0, "model");
        check(Role::Output, 0, "model");
        for (uint32_t l = 0; l < g_.layers; ++l) {
            const std::string where = "blk." + std::to_string(l);
            for (Role r : layer_roles(g_, l)) check(r, l, where.c_str());
        }
        return c;
    }

    // Every tensor name in the file that no role claimed. Useful when the names differ from the
    // candidates in flint_arch.hpp.
    std::vector<std::string> unclaimed() const {
        std::set<std::string> claimed;
        for (const std::string& n : role_candidates(Role::Embed)) claimed.insert(n);
        for (const std::string& n : role_candidates(Role::OutputNorm)) claimed.insert(n);
        for (const std::string& n : role_candidates(Role::Output)) claimed.insert(n);
        for (uint32_t l = 0; l < g_.layers; ++l) {
            for (Role r : {Role::AttnNorm, Role::Q, Role::K, Role::V, Role::O, Role::QNorm, Role::KNorm, Role::Sink,
                           Role::FfnNorm, Role::Router, Role::GateExps, Role::UpExps, Role::DownExps,
                           Role::GateShared, Role::UpShared, Role::DownShared, Role::Gate, Role::Up, Role::Down}) {
                for (const std::string& n : role_candidates(r, l)) claimed.insert(n);
            }
        }
        std::vector<std::string> out;
        for (const Tensor& t : m_.tensors()) {
            if (!claimed.count(t.name)) out.push_back(t.name);
        }
        return out;
    }

private:
    const Model& m_;
    const Geometry& g_;
};

}  // namespace flint
