// flint_gpu_engine.hpp - the GPU lane of the Flint engine (M2: correctness first).
//
// It runs the same forward pass as the CPU reference, with the arithmetic in the kernels of
// flint_cuda_kernels.cuh (CUDA, AMD HIP, Intel SYCL, or host emulation), in the Metal
// implementation (flint_metal_engine.mm), or in the Vulkan compute implementation
// (flint_vulkan_engine.cpp with vulkan/flint_kernels.comp). Weights are not uploaded as a whole:
// every matrix-vector product copies or streams the rows it needs from the mapped GGUF into a
// staging buffer and dequantizes them, so a large GGUF runs on a smaller card. The KV cache is
// stored as float32 or IEEE half and kept in pages: resident pages live on the device, evicted
// pages swap to RAM. The Metal lane is the exception: Apple Silicon has one memory pool, so its
// cache stays in one resident piece (no paged swap).
//
// CUDA, HIP and SYCL dequantize inside the kernel. The Metal and Vulkan lanes dequantize each row
// on the host with the shared scalar decoder, copy float32 rows to device-visible staging memory
// and run float32 kernels there; this keeps every GGUF type available on those lanes without a
// second decoder, at the cost of more memory traffic. The Metal backend is not compiled or
// hardware-validated in this build. The HIP lane has passed the engine test suite on a Radeon
// 780M; the SYCL lane is not hardware-tested. The Vulkan lane has passed the engine test suite on
// a Radeon 780M (RADV) and on llvmpipe (CPU Vulkan) on Linux; other Vulkan devices are untested.
//
// What this lane does not do yet: fused kernels, tensor cores, expert caches, batching, command
// graphs.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "flint_arch.hpp"
#include "flint_gguf.hpp"
#include "flint_model.hpp"
#if !defined(FLINT_METAL) && !defined(FLINT_VULKAN)
#include "flint_device.hpp"
#endif

namespace flint {

enum class KvFormat {
    Auto,   // float32 when the whole cache fits the device budget, else fp16, else fp16 + RAM pages
    Fp16,   // IEEE half storage for K and V
};

struct GpuOptions {
    bool rope_interleaved = false;
    uint32_t max_positions = 4096;   // the KV cache is allocated for this many positions
    float logit_softcap = 0.0f;
    size_t staging_bytes = 64u << 20;   // weight bytes copied to the device per chunk
    KvFormat kv = KvFormat::Auto;
    size_t kv_device_bytes = 0;   // 0 = fit the device from free memory; >0 caps the device KV pool
    bool verbose = false;
};

#if defined(FLINT_METAL) || defined(FLINT_VULKAN)

// Objective-C++ (Metal) or C++ (Vulkan) backend with an opaque implementation; same public contract as the other lanes.
class GpuEngine {
public:
    GpuEngine(const Model& m, const Weights& w, const GpuOptions& opt);
    ~GpuEngine();

    void reset();
    // Drops positions at or after `position` but keeps the KV cache below it for prefix reuse.
    void rewind(uint32_t position);
    const std::vector<float>& forward(uint32_t token);

    uint32_t position() const;
    const std::vector<float>& logits() const;
    uint32_t greedy() const;
    const char* backend() const;
    size_t device_bytes() const;
    // The cache's real storage (fp16 = IEEE half) and its page counts; the resident-only Metal
    // cache reports every page on the device and nothing in host RAM, while Vulkan pages like the
    // CUDA/HIP/SYCL lane.
    bool kv_fp16() const;
    size_t kv_device_pages() const;
    size_t kv_total_pages() const;
    size_t kv_host_bytes() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

#else

class GpuEngine {
public:
    // The model, weights and geometry are held by reference: they must outlive this object.
    GpuEngine(const Model& m, const Weights& w, const GpuOptions& opt);
    ~GpuEngine();

    void reset();
    // Drops positions at or after `position` but keeps the KV cache below it for prefix reuse.
    void rewind(uint32_t position);
    // Feeds one token at the next position and returns the logits of that position.
    const std::vector<float>& forward(uint32_t token);

    uint32_t position() const { return pos_; }
    const std::vector<float>& logits() const { return logits_; }
    uint32_t greedy() const;
    const char* backend() const { return device_backend_name(); }
    size_t device_bytes() const;
    bool kv_fp16() const;
    size_t kv_device_pages() const;
    size_t kv_total_pages() const;
    size_t kv_host_bytes() const;

private:
    struct KvCache;

    const Tensor& need(Role role, uint32_t layer = 0) const;
    void matvec(const Tensor& t, uint64_t rows, uint64_t first_row, const float* d_x, float* d_y);
    void rmsnorm(const float* d_x, const Tensor& w, float* d_out, uint32_t n);
    void attention(uint32_t layer, const float* d_q, float* d_out);
    void ffn(uint32_t layer, const float* d_h, float* d_out);
    int kv_ensure_page(uint32_t layer, uint32_t page);
    void kv_write(uint32_t layer, uint32_t position);

    const Model& m_;
    const Weights& w_;
    const Geometry& g_;
    GpuOptions opt_;
    uint32_t pos_ = 0;
    std::vector<float> logits_;
    std::vector<float> host_;   // scratch for one host-side row

    std::unique_ptr<DeviceBuffer> d_x_, d_h_, d_q_, d_k_, d_v_, d_attn_, d_o_, d_f_;
    std::unique_ptr<DeviceBuffer> d_gate_, d_up_, d_act_, d_down_, d_scratch_, d_sum_, d_normw_, d_router_, d_sinks_;
    std::unique_ptr<DeviceBuffer> d_logits_, d_scores_, d_wbuf_, d_sactpad_;
    std::unique_ptr<KvCache> kv_;
    std::unique_ptr<PinnedBuffer> pinned_;
    size_t device_bytes_ = 0;
};

#endif

}  // namespace flint
