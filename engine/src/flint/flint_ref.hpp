// flint_ref.hpp - CPU reference forward pass for Flint / Flint v1.1.
//
// Purpose: a numeric oracle, not a fast path. It reads weights straight from the mapped GGUF and
// dequantizes one row at a time, so it never materializes the model in memory. It exists so that
// every later GPU kernel can be checked against a plain, readable implementation of the published
// architecture:
//
//   * RMSNorm (pre-norm), plain RMS with eps 1e-6
//   * per-head Q/K RMSNorm over head_dim
//   * RoPE on the sliding-attention layers only; the full-attention layers are NoPE
//   * sliding window 513 on the sliding layers, full causal attention on the others
//   * a learned sink logit per query head in the softmax denominator (softmax_type: "learnable")
//   * sigmoid router scores, top-6, renormalized over the selected experts
//   * expert_shared_count always-active shared experts, added unweighted
//   * dense FFN on the first two layers, SwiGLU everywhere
//
// The reference lane decodes F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K..Q6_K, Q8_K,
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS tensors through
// flint_quant_decode.hpp. Other types are refused with the type name rather than approximated.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "flint_arch.hpp"
#include "flint_gguf.hpp"
#include "flint_math.hpp"
#include "flint_model.hpp"

namespace flint {

struct RefOptions {
    // RoPE pairing: false = rotate-half pairs (i, i + head_dim/2), true = interleaved pairs
    // (2i, 2i+1). The pairing used by the reference implementation is not stated in config.json.
    bool rope_interleaved = false;
    // 0 = use the geometry's context length.
    uint32_t max_positions = 0;
    // Applied as softcap * tanh(logits / softcap) when > 0. config.json has no soft-cap field.
    float logit_softcap = 0.0f;
    bool verbose = false;
};

// Dequantizes one row (row_width values) of a tensor into dst. Throws for unsupported types.
void load_row(const Model& m, const Tensor& t, uint64_t row, float* dst);

class Reference {
public:
    // The model, weights and geometry are held by reference: they must outlive this object.
    Reference(const Model& m, const Weights& w, const RefOptions& opt);

    void reset();

    // Feeds one token at the next position and returns the logits of that position.
    // Tokens must be fed in order; the first call is position 0.
    const std::vector<float>& forward(uint32_t token);

    uint32_t position() const { return pos_; }
    const std::vector<float>& logits() const { return logits_; }
    uint32_t greedy() const;

private:
    const Tensor& need(Role role, uint32_t layer = 0) const;
    void rmsnorm(const float* x, const Tensor& w, float* out, uint32_t n) const;
    void matvec(const Tensor& t, const float* x, float* y, uint64_t rows, uint64_t first_row = 0) const;
    void apply_rope(float* v, uint32_t heads, uint32_t pos) const;
    void attention(uint32_t layer, const float* q, float* out);
    void ffn(uint32_t layer, const float* h, float* out);

    const Model& m_;
    const Weights& w_;
    const Geometry& g_;
    RefOptions opt_;
    uint32_t pos_ = 0;
    uint32_t max_positions_ = 0;
    std::vector<float> x_;
    std::vector<float> logits_;
    // Per layer: K then V, laid out [position][kv_head][head_dim].
    std::vector<std::vector<float>> k_cache_;
    std::vector<std::vector<float>> v_cache_;
};

}  // namespace flint
