// flint_gpu_engine.hpp - the GPU lane of the Flint engine (M2: correctness first).
//
// It runs the same forward pass as the CPU reference, with the arithmetic in the kernels of
// flint_cuda_kernels.cuh. Weights are not uploaded as a whole: every matrix-vector product copies
// the rows it needs from the mapped GGUF into a staging buffer and dequantizes them inside the
// kernel, so a 42 GB Q8_0 file runs on a 10 GB card. The KV cache lives on the device.
//
// Built with STRATA_ENABLE_CUDA it uses the GPU; without it the same code runs on the host with
// the kernels executed one thread at a time, which is how the kernel math is tested.
//
// What this lane does not do yet (M3): fused kernels, tensor cores, expert caches, KV
// quantization, paged KV, batching, CUDA graphs.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "flint_arch.hpp"
#include "flint_device.hpp"
#include "flint_gguf.hpp"
#include "flint_model.hpp"

namespace flint {

struct GpuOptions {
    bool rope_interleaved = false;
    uint32_t max_positions = 4096;   // the KV cache is allocated for this many positions
    float logit_softcap = 0.0f;
    size_t staging_bytes = 64u << 20;   // weight bytes copied to the device per chunk
    bool verbose = false;
};

class GpuEngine {
public:
    // The model, weights and geometry are held by reference: they must outlive this object.
    GpuEngine(const Model& m, const Weights& w, const GpuOptions& opt);
    ~GpuEngine();

    void reset();
    // Feeds one token at the next position and returns the logits of that position.
    const std::vector<float>& forward(uint32_t token);

    uint32_t position() const { return pos_; }
    const std::vector<float>& logits() const { return logits_; }
    uint32_t greedy() const;
    const char* backend() const { return device_backend_name(); }
    size_t device_bytes() const;

private:
    const Tensor& need(Role role, uint32_t layer = 0) const;
    void matvec(const Tensor& t, uint64_t rows, uint64_t first_row, const float* d_x, float* d_y);
    void rmsnorm(const float* d_x, const Tensor& w, float* d_out, uint32_t n);
    void attention(uint32_t layer, const float* d_q, float* d_out);
    void ffn(uint32_t layer, const float* d_h, float* d_out);

    const Model& m_;
    const Weights& w_;
    const Geometry& g_;
    GpuOptions opt_;
    uint32_t pos_ = 0;
    std::vector<float> logits_;
    std::vector<float> host_;   // scratch for one host-side row

    std::unique_ptr<DeviceBuffer> d_x_, d_h_, d_q_, d_k_, d_v_, d_attn_, d_o_, d_f_;
    std::unique_ptr<DeviceBuffer> d_gate_, d_up_, d_act_, d_down_, d_scratch_, d_sum_, d_normw_, d_router_, d_sinks_;
    std::unique_ptr<DeviceBuffer> d_logits_, d_scores_, d_kcache_, d_vcache_, d_wbuf_, d_sactpad_;
    std::unique_ptr<PinnedBuffer> pinned_;
    size_t device_bytes_ = 0;
};

}  // namespace flint
