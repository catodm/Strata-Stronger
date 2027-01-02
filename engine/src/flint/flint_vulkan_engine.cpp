// flint_vulkan_engine.cpp - Vulkan compute lane for the Flint engine.
//
// Correctness-first implementation with the same forward-pass structure as flint_gpu_engine.cpp
// and flint_metal_engine.mm. Every streamed GGUF row is decoded on the host by the shared scalar
// decoder (flint_ref.hpp load_row) into a mapped float32 staging buffer; the device runs the
// float32 matvec, RMSNorm, elementwise, RoPE and attention compute shaders from
// vulkan/flint_kernels.comp, compiled to SPIR-V by glslc and embedded at build time.
//
// All lane buffers live in host-visible, host-coherent Vulkan memory and stay mapped for the
// lifetime of the engine. Every dispatch is a single command buffer that begins with a memory
// barrier and is waited on before the host touches its results, so the host can decode weights,
// pick the router experts, store KV rows and page the KV cache in and out without transfer
// commands. This keeps the lane simple and portable across Vulkan 1.1 compute devices; it is not
// a throughput path yet (fused kernels, batching and device-local copies are future work).
//
// The KV cache mirrors the CUDA/HIP/SYCL lane: 64-token pages, float32 or IEEE half, a device
// pool capped by --kv-mem or the available device heap, and least-recently-used eviction to host
// RAM. fp32 stores float words, fp16 stores packed IEEE half values (two per 32-bit word); the
// attention shaders read either representation.

#include "flint_gpu_engine.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "flint_math.hpp"
#include "flint_ref.hpp"
#include "flint_vulkan_embedded.h"

namespace flint {
namespace {

void vk_check(VkResult r, const char* what) {
    if (r == VK_SUCCESS) return;
    throw std::runtime_error(std::string(what) + " failed (VkResult " + std::to_string(static_cast<int>(r)) + ")");
}

uint32_t float_bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

}  // namespace

namespace {

class VkBufferWrap {
public:
    VkBufferWrap(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, size_t n) : device_(dev), bytes_(n ? n : 1) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes_;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(device_, &bci, nullptr, &buffer_), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buffer_, &req);
        std::vector<uint32_t> candidates;
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                if (!(req.memoryTypeBits & (1u << i))) continue;
                const VkMemoryPropertyFlags flags = mp.memoryTypes[i].propertyFlags;
                if ((flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) !=
                    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
                    continue;
                const bool local = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
                if ((pass == 0 && local) || (pass == 1 && !local)) candidates.push_back(i);
            }
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        VkResult alloc = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        for (uint32_t idx : candidates) {
            mai.memoryTypeIndex = idx;
            alloc = vkAllocateMemory(device_, &mai, nullptr, &memory_);
            if (alloc == VK_SUCCESS) {
                memory_type_ = idx;
                break;
            }
            memory_ = VK_NULL_HANDLE;
        }
        if (alloc != VK_SUCCESS) {
            vkDestroyBuffer(device_, buffer_, nullptr);
            buffer_ = VK_NULL_HANDLE;
            throw std::runtime_error("Vulkan buffer allocation failed: no host-visible memory for " + std::to_string(bytes_) + " bytes");
        }
        VkResult bind = vkBindBufferMemory(device_, buffer_, memory_, 0);
        if (bind != VK_SUCCESS) {
            vkFreeMemory(device_, memory_, nullptr);
            memory_ = VK_NULL_HANDLE;
            vkDestroyBuffer(device_, buffer_, nullptr);
            buffer_ = VK_NULL_HANDLE;
            vk_check(bind, "vkBindBufferMemory");
        }
        VkResult map = vkMapMemory(device_, memory_, 0, VK_WHOLE_SIZE, 0, &mapped_);
        if (map != VK_SUCCESS) {
            vkFreeMemory(device_, memory_, nullptr);
            memory_ = VK_NULL_HANDLE;
            vkDestroyBuffer(device_, buffer_, nullptr);
            buffer_ = VK_NULL_HANDLE;
            vk_check(map, "vkMapMemory");
        }
    }
    ~VkBufferWrap() {
        if (device_ == VK_NULL_HANDLE) return;
        if (mapped_) vkUnmapMemory(device_, memory_);
        if (buffer_) vkDestroyBuffer(device_, buffer_, nullptr);
        if (memory_) vkFreeMemory(device_, memory_, nullptr);
    }
    VkBufferWrap(const VkBufferWrap&) = delete;
    VkBufferWrap& operator=(const VkBufferWrap&) = delete;

    VkBuffer buffer() const { return buffer_; }
    uint32_t memory_type() const { return memory_type_; }
    size_t size() const { return bytes_; }
    void* data() { return mapped_; }
    const void* data() const { return mapped_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
    size_t bytes_ = 0;
    uint32_t memory_type_ = 0;
};

}  // namespace

struct GpuEngine::Impl {
    struct KvCache {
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
        size_t page_bytes = 0;
        bool full_resident = true;
        VkBufferWrap* d_k = nullptr;
        VkBufferWrap* d_v = nullptr;
        std::vector<int> page_slot;
        std::vector<uint32_t> slot_page;
        std::vector<uint32_t> free_slots;
        std::list<uint32_t> lru;
        std::vector<std::list<uint32_t>::iterator> lru_it;
        std::vector<HostPage> host_pages;
        std::vector<uint8_t> zeros;
        size_t host_bytes = 0;

        void* k_slot(size_t slot) const { return static_cast<uint8_t*>(d_k->data()) + slot * page_bytes; }
        void* v_slot(size_t slot) const { return static_cast<uint8_t*>(d_v->data()) + slot * page_bytes; }
    };

    const Model& m_;
    const Weights& w_;
    const Geometry& g_;
    GpuOptions opt_;
    uint32_t pos_ = 0;
    std::vector<float> logits_;
    size_t staging_bytes_ = 0;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet desc_ = VK_NULL_HANDLE;

    VkPipeline p_rms_scale_ = VK_NULL_HANDLE, p_rmsnorm_ = VK_NULL_HANDLE;
    VkPipeline p_headnorm_ = VK_NULL_HANDLE, p_matvec_ = VK_NULL_HANDLE, p_swiglu_ = VK_NULL_HANDLE;
    VkPipeline p_axpy_ = VK_NULL_HANDLE, p_softcap_ = VK_NULL_HANDLE, p_rope_ = VK_NULL_HANDLE;
    VkPipeline p_scores_ = VK_NULL_HANDLE, p_scores_h_ = VK_NULL_HANDLE, p_softmax_ = VK_NULL_HANDLE;
    VkPipeline p_attn_out_ = VK_NULL_HANDLE, p_attn_out_h_ = VK_NULL_HANDLE;

    std::vector<std::unique_ptr<VkBufferWrap>> owned_buffers_;
    VkBufferWrap *d_x_ = nullptr, *d_h_ = nullptr, *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr;
    VkBufferWrap *d_attn_ = nullptr, *d_o_ = nullptr, *d_f_ = nullptr;
    VkBufferWrap *d_gate_ = nullptr, *d_up_ = nullptr, *d_act_ = nullptr, *d_down_ = nullptr;
    VkBufferWrap *d_sum_ = nullptr, *d_normw_ = nullptr, *d_router_ = nullptr, *d_sinks_ = nullptr;
    VkBufferWrap *d_logits_ = nullptr, *d_scores_ = nullptr, *d_wbuf_ = nullptr, *d_sactpad_ = nullptr;
    VkBufferWrap *d_rope_ = nullptr, *d_kcache_ = nullptr, *d_vcache_ = nullptr;
    uint32_t rope_pos_ = UINT32_MAX;
    std::unique_ptr<KvCache> kv_;
    size_t device_bytes_ = 0;

    Impl(const Model& m, const Weights& w, const GpuOptions& opt) : m_(m), w_(w), g_(w.geometry()), opt_(opt) {
        if (g_.gating_func != 2) {
            throw std::runtime_error("the Vulkan lane implements the sigmoid router (expert_gating_func 2); this file says " +
                                     std::to_string(g_.gating_func));
        }
        if (opt_.max_positions == 0) throw std::runtime_error("max_positions must be at least 1");
        if (opt_.max_positions > g_.context) opt_.max_positions = g_.context;
        try {
            init();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Impl() { cleanup(); }

    void cleanup() {
        if (device_ != VK_NULL_HANDLE) vkDeviceWaitIdle(device_);
        owned_buffers_.clear();
        d_x_ = d_h_ = d_q_ = d_k_ = d_v_ = d_attn_ = d_o_ = d_f_ = nullptr;
        d_gate_ = d_up_ = d_act_ = d_down_ = d_sum_ = d_normw_ = d_router_ = d_sinks_ = nullptr;
        d_logits_ = d_scores_ = d_wbuf_ = d_sactpad_ = d_rope_ = d_kcache_ = d_vcache_ = nullptr;
        kv_.reset();
        if (device_ != VK_NULL_HANDLE) {
            auto destroy_pipeline = [&](VkPipeline& p) {
                if (p != VK_NULL_HANDLE) vkDestroyPipeline(device_, p, nullptr);
                p = VK_NULL_HANDLE;
            };
            destroy_pipeline(p_rms_scale_);
            destroy_pipeline(p_rmsnorm_);
            destroy_pipeline(p_headnorm_);
            destroy_pipeline(p_matvec_);
            destroy_pipeline(p_swiglu_);
            destroy_pipeline(p_axpy_);
            destroy_pipeline(p_softcap_);
            destroy_pipeline(p_rope_);
            destroy_pipeline(p_scores_);
            destroy_pipeline(p_scores_h_);
            destroy_pipeline(p_softmax_);
            destroy_pipeline(p_attn_out_);
            destroy_pipeline(p_attn_out_h_);
            if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
            if (cmd_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
            if (layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, layout_, nullptr);
            if (dsl_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, dsl_, nullptr);
            vkDestroyDevice(device_, nullptr);
        }
        desc_pool_ = VK_NULL_HANDLE;
        cmd_pool_ = VK_NULL_HANDLE;
        cmd_ = VK_NULL_HANDLE;
        layout_ = VK_NULL_HANDLE;
        dsl_ = VK_NULL_HANDLE;
        desc_ = VK_NULL_HANDLE;
        device_ = VK_NULL_HANDLE;
        if (instance_ != VK_NULL_HANDLE) vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
        phys_ = VK_NULL_HANDLE;
        queue_ = VK_NULL_HANDLE;
    }

    VkPipeline make_pipeline(const uint32_t* code, size_t words) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = words * sizeof(uint32_t);
        smci.pCode = code;
        VkShaderModule mod = VK_NULL_HANDLE;
        vk_check(vkCreateShaderModule(device_, &smci, nullptr, &mod), "vkCreateShaderModule");
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = layout_;
        ci.basePipelineHandle = VK_NULL_HANDLE;
        ci.basePipelineIndex = -1;
        VkPipeline p = VK_NULL_HANDLE;
        const VkResult r = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
        vkDestroyShaderModule(device_, mod, nullptr);
        vk_check(r, "vkCreateComputePipelines");
        return p;
    }

    void init() {
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "strata-flint";
        ai.applicationVersion = 1;
        ai.pEngineName = "strata-flint-vulkan";
        ai.engineVersion = 1;
        ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        vk_check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

        uint32_t count = 0;
        vk_check(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices");
        if (count == 0) throw std::runtime_error("Vulkan: no physical device with a compute queue");
        std::vector<VkPhysicalDevice> devices(count);
        vk_check(vkEnumeratePhysicalDevices(instance_, &count, devices.data()), "vkEnumeratePhysicalDevices");
        int best_rank = -1;
        VkPhysicalDevice best_dev = VK_NULL_HANDLE;
        uint32_t best_family = 0;
        for (VkPhysicalDevice dev : devices) {
            uint32_t nfam = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(dev, &nfam, nullptr);
            if (nfam == 0) continue;
            std::vector<VkQueueFamilyProperties> fams(nfam);
            vkGetPhysicalDeviceQueueFamilyProperties(dev, &nfam, fams.data());
            uint32_t family = UINT32_MAX;
            for (uint32_t i = 0; i < nfam; ++i) {
                if (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    family = i;
                    break;
                }
            }
            if (family == UINT32_MAX) continue;
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(dev, &props);
            int rank = 0;
            switch (props.deviceType) {
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: rank = 4; break;
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: rank = 3; break;
                case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: rank = 2; break;
                case VK_PHYSICAL_DEVICE_TYPE_CPU: rank = 1; break;
                default: rank = 0; break;
            }
            if (rank > best_rank) {
                best_rank = rank;
                best_dev = dev;
                best_family = family;
            }
        }
        if (best_dev == VK_NULL_HANDLE) throw std::runtime_error("Vulkan: no compute-capable device found");
        phys_ = best_dev;
        queue_family_ = best_family;

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        VkPhysicalDeviceFeatures supported{};
        vkGetPhysicalDeviceFeatures(phys_, &supported);
        if (!supported.shaderFloat64) {
            throw std::runtime_error("Vulkan: the selected device lacks shaderFloat64, which the Vulkan lane needs for reference-parity accumulation");
        }
        VkPhysicalDeviceFeatures features{};
        features.shaderFloat64 = VK_TRUE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &features;
        vk_check(vkCreateDevice(phys_, &dci, nullptr, &device_), "vkCreateDevice");
        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_;
        vk_check(vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(device_, &cbai, &cmd_), "vkAllocateCommandBuffers");

        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 4;
        dslci.pBindings = bindings;
        vk_check(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &dsl_), "vkCreateDescriptorSetLayout");
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 16 * sizeof(uint32_t);
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        vk_check(vkCreatePipelineLayout(device_, &plci, nullptr, &layout_), "vkCreatePipelineLayout");
        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = 4;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_size;
        vk_check(vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl_;
        vk_check(vkAllocateDescriptorSets(device_, &dsai, &desc_), "vkAllocateDescriptorSets");

        p_rms_scale_ = make_pipeline(kFlintSpv_rms_scale, sizeof(kFlintSpv_rms_scale) / sizeof(uint32_t));
        p_rmsnorm_ = make_pipeline(kFlintSpv_rmsnorm, sizeof(kFlintSpv_rmsnorm) / sizeof(uint32_t));
        p_headnorm_ = make_pipeline(kFlintSpv_headnorm, sizeof(kFlintSpv_headnorm) / sizeof(uint32_t));
        p_matvec_ = make_pipeline(kFlintSpv_matvec, sizeof(kFlintSpv_matvec) / sizeof(uint32_t));
        p_swiglu_ = make_pipeline(kFlintSpv_swiglu, sizeof(kFlintSpv_swiglu) / sizeof(uint32_t));
        p_axpy_ = make_pipeline(kFlintSpv_axpy, sizeof(kFlintSpv_axpy) / sizeof(uint32_t));
        p_softcap_ = make_pipeline(kFlintSpv_softcap, sizeof(kFlintSpv_softcap) / sizeof(uint32_t));
        p_rope_ = make_pipeline(kFlintSpv_rope, sizeof(kFlintSpv_rope) / sizeof(uint32_t));
        p_scores_ = make_pipeline(kFlintSpv_scores_f32, sizeof(kFlintSpv_scores_f32) / sizeof(uint32_t));
        p_scores_h_ = make_pipeline(kFlintSpv_scores_f16, sizeof(kFlintSpv_scores_f16) / sizeof(uint32_t));
        p_softmax_ = make_pipeline(kFlintSpv_softmax, sizeof(kFlintSpv_softmax) / sizeof(uint32_t));
        p_attn_out_ = make_pipeline(kFlintSpv_out_f32, sizeof(kFlintSpv_out_f32) / sizeof(uint32_t));
        p_attn_out_h_ = make_pipeline(kFlintSpv_out_f16, sizeof(kFlintSpv_out_f16) / sizeof(uint32_t));

        const size_t H = g_.hidden;
        const size_t q = static_cast<size_t>(g_.heads) * g_.head_dim;
        const size_t kv_width = g_.kv_width();
        const size_t ffn_max = std::max<size_t>({g_.dense_ffn, g_.expert_ffn, g_.shared_expert_ffn});
        staging_bytes_ = std::max<size_t>(opt_.staging_bytes, 4096);
        d_x_ = make(H);
        d_h_ = make(H);
        d_q_ = make(q);
        d_k_ = make(kv_width);
        d_v_ = make(kv_width);
        d_attn_ = make(q);
        d_o_ = make(H);
        d_f_ = make(H);
        d_gate_ = make(ffn_max);
        d_up_ = make(ffn_max);
        d_act_ = make(ffn_max);
        d_down_ = make(H);
        d_sum_ = make(1);
        d_normw_ = make(std::max<size_t>(H, g_.head_dim));
        d_router_ = make(g_.experts);
        d_sinks_ = make(g_.heads);
        d_logits_ = make(g_.vocab);
        d_scores_ = make(static_cast<size_t>(g_.heads) * opt_.max_positions);
        d_wbuf_ = make_raw(staging_bytes_);
        d_sactpad_ = make(g_.shared_expert_ffn);
        d_rope_ = make(g_.head_dim);

        kv_ = std::make_unique<KvCache>();
        KvCache& kv = *kv_;
        kv.pages_per_layer = (opt_.max_positions + KvCache::kPageTokens - 1) / KvCache::kPageTokens;
        kv.total_pages = static_cast<size_t>(g_.layers) * kv.pages_per_layer;
        kv.page_elems = static_cast<size_t>(KvCache::kPageTokens) * kv_width;
        const size_t page_bytes_f32 = kv.page_elems * sizeof(float);
        const size_t page_bytes_f16 = kv.page_elems * sizeof(uint16_t);
        bool limited = false;
        size_t budget = 0;
        if (opt_.kv_device_bytes > 0) {
            budget = opt_.kv_device_bytes;
            limited = true;
        } else {
            const size_t available = available_device_bytes();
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
        d_kcache_ = make_raw(kv.slots * kv.page_bytes);
        d_vcache_ = make_raw(kv.slots * kv.page_bytes);
        kv.d_k = d_kcache_;
        kv.d_v = d_vcache_;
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
    }

    VkBufferWrap* make(size_t floats) { return make_raw(floats * sizeof(float)); }

    VkBufferWrap* make_raw(size_t bytes) {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
        auto b = std::make_unique<VkBufferWrap>(device_, mp, bytes);
        VkBufferWrap* raw = b.get();
        device_bytes_ += raw->size();
        owned_buffers_.push_back(std::move(b));
        return raw;
    }

    size_t available_device_bytes() const {
        if (phys_ == VK_NULL_HANDLE || !d_wbuf_) return 0;
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
        const uint32_t mt = d_wbuf_->memory_type();
        if (mt >= mp.memoryTypeCount) return 0;
        const uint32_t heap = mp.memoryTypes[mt].heapIndex;
        if (heap >= mp.memoryHeapCount) return 0;
        const size_t total = static_cast<size_t>(mp.memoryHeaps[heap].size);
        return total > device_bytes_ ? total - device_bytes_ : 0;
    }

    static float* fptr(VkBufferWrap* b) { return static_cast<float*>(b->data()); }
    static const float* cfptr(const VkBufferWrap* b) { return static_cast<const float*>(b->data()); }

    void dispatch(VkPipeline p, uint32_t count, VkBufferWrap* b0, VkBufferWrap* b1 = nullptr, VkBufferWrap* b2 = nullptr,
                  VkBufferWrap* b3 = nullptr, const uint32_t* pc = nullptr) {
        if (count == 0) return;
        if (b0 == nullptr) b0 = d_sum_;
        if (b1 == nullptr) b1 = d_sum_;
        if (b2 == nullptr) b2 = d_sum_;
        if (b3 == nullptr) b3 = d_sum_;
        VkBufferWrap* bufs[4] = {b0, b1, b2, b3};
        VkDescriptorBufferInfo info[4]{};
        VkWriteDescriptorSet writes[4]{};
        for (int i = 0; i < 4; ++i) {
            info[i].buffer = bufs[i]->buffer();
            info[i].offset = 0;
            info[i].range = VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc_;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(device_, 4, writes, 0, nullptr);

        vk_check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &desc_, 0, nullptr);
        uint32_t pc_buf[16] = {};
        if (pc) std::memcpy(pc_buf, pc, sizeof(pc_buf));
        vkCmdPushConstants(cmd_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_buf), pc_buf);
        vkCmdDispatch(cmd_, (count + 63u) / 64u, 1, 1);
        vk_check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_;
        vk_check(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
        vk_check(vkQueueWaitIdle(queue_), "vkQueueWaitIdle");
    }

    const Tensor& need(Role role, uint32_t layer = 0) const {
        const Tensor* t = w_.get(role, layer);
        if (!t) throw std::runtime_error(std::string("missing tensor for ") + role_name(role) + " at blk." + std::to_string(layer));
        return *t;
    }

    void matvec(const Tensor& t, uint64_t rows, uint64_t first_row, VkBufferWrap* x, VkBufferWrap* y) {
        const uint64_t cols = t.row_width();
        if (cols == 0) throw std::runtime_error("empty tensor row in the Vulkan lane: " + t.name);
        const size_t staging_floats = std::max<size_t>(1, staging_bytes_ / sizeof(float));
        const size_t chunk = std::max<size_t>(1, staging_floats / static_cast<size_t>(cols));
        float* host = fptr(d_wbuf_);
        uint64_t done = 0;
        while (done < rows) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(rows - done, chunk));
            for (size_t r = 0; r < n; ++r) load_row(m_, t, first_row + done + r, host + r * cols);
            uint32_t pc[16] = {};
            pc[0] = static_cast<uint32_t>(n);
            pc[1] = static_cast<uint32_t>(cols);
            pc[2] = static_cast<uint32_t>(done);
            dispatch(p_matvec_, static_cast<uint32_t>(n), d_wbuf_, x, y, nullptr, pc);
            done += n;
        }
    }

    void rmsnorm(VkBufferWrap* x, const Tensor& wt, VkBufferWrap* out, uint32_t n) {
        load_row(m_, wt, 0, fptr(d_normw_));
        uint32_t pc_scale[16] = {};
        pc_scale[0] = n;
        pc_scale[1] = float_bits(g_.rms_eps);
        dispatch(p_rms_scale_, 1, x, d_sum_, nullptr, nullptr, pc_scale);
        uint32_t pc_norm[16] = {};
        pc_norm[0] = n;
        pc_norm[1] = float_bits(g_.rms_eps);
        dispatch(p_rmsnorm_, n, x, d_normw_, d_sum_, out, pc_norm);
    }

    void head_norm(VkBufferWrap* x, const Tensor& wt, uint32_t heads, uint32_t head_dim) {
        load_row(m_, wt, 0, fptr(d_normw_));
        uint32_t pc[16] = {};
        pc[0] = 0;
        pc[1] = heads;
        pc[2] = head_dim;
        pc[3] = float_bits(g_.rms_eps);
        dispatch(p_headnorm_, heads, x, d_normw_, nullptr, nullptr, pc);
    }

    void axpy(VkBufferWrap* y, VkBufferWrap* x, float a, uint32_t n) {
        uint32_t pc[16] = {};
        pc[0] = float_bits(a);
        pc[1] = n;
        dispatch(p_axpy_, n, y, x, nullptr, nullptr, pc);
    }

    void rope(VkBufferWrap* v, uint32_t heads, uint32_t pos) {
        const uint32_t d = g_.head_dim;
        const uint32_t half = d / 2;
        if (rope_pos_ != pos) {
            float* table = fptr(d_rope_);
            const float posf = static_cast<float>(pos);
            const float theta = g_.rope_theta;
            for (uint32_t i = 0; i < half; ++i) {
                const float inv = 1.0f / ::powf(theta, (2.0f * i) / static_cast<float>(d));
                const float ang = posf * inv;
                table[i] = ::cosf(ang);
                table[half + i] = ::sinf(ang);
            }
            rope_pos_ = pos;
        }
        uint32_t pc[16] = {};
        pc[0] = heads;
        pc[1] = d;
        pc[2] = float_bits(static_cast<float>(pos));
        pc[3] = float_bits(g_.rope_theta);
        pc[4] = opt_.rope_interleaved ? 1u : 0u;
        dispatch(p_rope_, heads * half, v, d_rope_, nullptr, nullptr, pc);
    }

    int kv_ensure_page(uint32_t layer, uint32_t page) {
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
            std::memcpy(hp.k.data(), kv.k_slot(slot), kv.page_bytes);
            std::memcpy(hp.v.data(), kv.v_slot(slot), kv.page_bytes);
            kv.page_slot[evicted] = -1;
        }
        kv.slot_page[slot] = static_cast<uint32_t>(gpage);
        kv.page_slot[gpage] = static_cast<int>(slot);
        kv.lru.push_front(slot);
        kv.lru_it[slot] = kv.lru.begin();

        KvCache::HostPage& hp = kv.host_pages[gpage];
        if (!hp.k.empty()) {
            std::memcpy(kv.k_slot(slot), hp.k.data(), kv.page_bytes);
            std::memcpy(kv.v_slot(slot), hp.v.data(), kv.page_bytes);
            std::vector<uint8_t>().swap(hp.k);
            std::vector<uint8_t>().swap(hp.v);
            kv.host_bytes -= 2 * kv.page_bytes;
        } else {
            std::memcpy(kv.k_slot(slot), kv.zeros.data(), kv.page_bytes);
            std::memcpy(kv.v_slot(slot), kv.zeros.data(), kv.page_bytes);
        }
        return static_cast<int>(slot);
    }

    void kv_write(uint32_t layer, uint32_t position) {
        KvCache& kv = *kv_;
        const uint32_t page = position / KvCache::kPageTokens;
        const uint32_t local = position % KvCache::kPageTokens;
        const int slot = kv_ensure_page(layer, page);
        const size_t width = g_.kv_width();
        const size_t off = static_cast<size_t>(slot) * kv.page_bytes + static_cast<size_t>(local) * width * kv.elem_bytes;
        uint8_t* kd = static_cast<uint8_t*>(kv.d_k->data()) + off;
        uint8_t* vd = static_cast<uint8_t*>(kv.d_v->data()) + off;
        const float* ks = cfptr(d_k_);
        const float* vs = cfptr(d_v_);
        if (kv.fp16) {
            uint16_t* kh = reinterpret_cast<uint16_t*>(kd);
            uint16_t* vh = reinterpret_cast<uint16_t*>(vd);
            for (size_t i = 0; i < width; ++i) {
                kh[i] = f32_to_f16(ks[i]);
                vh[i] = f32_to_f16(vs[i]);
            }
        } else {
            std::memcpy(kd, ks, width * sizeof(float));
            std::memcpy(vd, vs, width * sizeof(float));
        }
    }

    void attention(uint32_t layer, VkBufferWrap* q, VkBufferWrap* out) {
        const uint32_t pos = pos_;
        const uint32_t first = g_.is_full[layer] ? 0 : (pos + 1 > g_.sliding_window ? pos + 1 - g_.sliding_window : 0);
        const uint32_t count = pos - first + 1;
        const uint32_t heads = g_.heads;
        const uint32_t kv_heads = g_.kv_heads;
        const uint32_t d = g_.head_dim;
        const uint32_t kv_width = g_.kv_width();
        const uint32_t max_pos = opt_.max_positions;
        const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(d));
        uint32_t has_sink = 0;
        if (const Tensor* st = w_.get(Role::Sink, layer)) {
            load_row(m_, *st, 0, fptr(d_sinks_));
            has_sink = 1;
        }
        const KvCache& kv = *kv_;
        VkPipeline p_scores = kv.fp16 ? p_scores_h_ : p_scores_;
        VkPipeline p_out = kv.fp16 ? p_attn_out_h_ : p_attn_out_;
        VkBufferWrap* Kbuf = kv.d_k;
        VkBufferWrap* Vbuf = kv.d_v;

        if (kv.full_resident) {
            const size_t layer_elems = static_cast<size_t>(layer) * kv.pages_per_layer * kv.page_elems;
            const size_t base_elem = layer_elems + static_cast<size_t>(first) * kv_width;
            uint32_t pcs[16] = {};
            pcs[0] = pos;
            pcs[1] = heads;
            pcs[2] = kv_heads;
            pcs[3] = d;
            pcs[4] = kv_width;
            pcs[5] = max_pos;
            pcs[6] = float_bits(inv_sqrt);
            pcs[7] = first;
            pcs[8] = count;
            pcs[9] = static_cast<uint32_t>(base_elem);
            dispatch(p_scores, heads * count, q, Kbuf, d_scores_, nullptr, pcs);
            uint32_t pcsm[16] = {};
            pcsm[0] = pos;
            pcsm[1] = first;
            pcsm[2] = heads;
            pcsm[3] = max_pos;
            pcsm[4] = has_sink;
            dispatch(p_softmax_, heads, d_scores_, d_sinks_, nullptr, nullptr, pcsm);
            uint32_t pco[16] = {};
            pco[0] = heads;
            pco[1] = kv_heads;
            pco[2] = d;
            pco[3] = kv_width;
            pco[4] = max_pos;
            pco[5] = first;
            pco[6] = count;
            pco[7] = static_cast<uint32_t>(base_elem);
            pco[8] = 0;
            dispatch(p_out, heads * d, d_scores_, Vbuf, out, nullptr, pco);
            return;
        }

        const uint32_t page_tokens = KvCache::kPageTokens;
        const uint32_t first_page = first / page_tokens;
        const uint32_t last_page = pos / page_tokens;
        for (uint32_t pg = first_page; pg <= last_page; ++pg) {
            const uint32_t pstart = pg * page_tokens;
            const uint32_t seg_start = std::max(first, pstart);
            const uint32_t seg_end = std::min(pos + 1, pstart + page_tokens);
            if (seg_end <= seg_start) continue;
            const uint32_t len = seg_end - seg_start;
            const int slot = kv_ensure_page(layer, pg);
            const size_t base_elem = static_cast<size_t>(slot) * kv.page_elems + static_cast<size_t>(seg_start - pstart) * kv_width;
            uint32_t pcs[16] = {};
            pcs[0] = pos;
            pcs[1] = heads;
            pcs[2] = kv_heads;
            pcs[3] = d;
            pcs[4] = kv_width;
            pcs[5] = max_pos;
            pcs[6] = float_bits(inv_sqrt);
            pcs[7] = seg_start;
            pcs[8] = len;
            pcs[9] = static_cast<uint32_t>(base_elem);
            dispatch(p_scores, heads * len, q, Kbuf, d_scores_, nullptr, pcs);
        }
        uint32_t pcsm[16] = {};
        pcsm[0] = pos;
        pcsm[1] = first;
        pcsm[2] = heads;
        pcsm[3] = max_pos;
        pcsm[4] = has_sink;
        dispatch(p_softmax_, heads, d_scores_, d_sinks_, nullptr, nullptr, pcsm);
        bool accumulate = false;
        for (uint32_t pg = first_page; pg <= last_page; ++pg) {
            const uint32_t pstart = pg * page_tokens;
            const uint32_t seg_start = std::max(first, pstart);
            const uint32_t seg_end = std::min(pos + 1, pstart + page_tokens);
            if (seg_end <= seg_start) continue;
            const uint32_t len = seg_end - seg_start;
            const int slot = kv_ensure_page(layer, pg);
            const size_t base_elem = static_cast<size_t>(slot) * kv.page_elems + static_cast<size_t>(seg_start - pstart) * kv_width;
            uint32_t pco[16] = {};
            pco[0] = heads;
            pco[1] = kv_heads;
            pco[2] = d;
            pco[3] = kv_width;
            pco[4] = max_pos;
            pco[5] = seg_start;
            pco[6] = len;
            pco[7] = static_cast<uint32_t>(base_elem);
            pco[8] = accumulate ? 1u : 0u;
            dispatch(p_out, heads * d, d_scores_, Vbuf, out, nullptr, pco);
            accumulate = true;
        }
    }

    void ffn(uint32_t layer, VkBufferWrap* h, VkBufferWrap* out) {
        const uint32_t H = g_.hidden;
        if (g_.is_dense(layer)) {
            matvec(need(Role::Gate, layer), g_.dense_ffn, 0, h, d_gate_);
            matvec(need(Role::Up, layer), g_.dense_ffn, 0, h, d_up_);
            uint32_t pc[16] = {};
            pc[0] = g_.dense_ffn;
            dispatch(p_swiglu_, g_.dense_ffn, d_gate_, d_up_, d_act_, nullptr, pc);
            matvec(need(Role::Down, layer), g_.hidden, 0, d_act_, out);
            return;
        }

        matvec(need(Role::Router, layer), g_.experts, 0, h, d_router_);
        std::vector<float> router_logits(g_.experts);
        std::memcpy(router_logits.data(), cfptr(d_router_), router_logits.size() * sizeof(float));
        const std::vector<RouteWeight> route = route_top_k(router_logits.data(), g_.experts, g_.experts_per_tok, g_.expert_weights_norm,
                                                          g_.expert_weights_scale);
        std::fill(fptr(out), fptr(out) + H, 0.0f);
        for (const RouteWeight& rw : route) {
            const uint64_t e = rw.expert;
            matvec(need(Role::GateExps, layer), g_.expert_ffn, e * g_.expert_ffn, h, d_gate_);
            matvec(need(Role::UpExps, layer), g_.expert_ffn, e * g_.expert_ffn, h, d_up_);
            uint32_t pc[16] = {};
            pc[0] = g_.expert_ffn;
            dispatch(p_swiglu_, g_.expert_ffn, d_gate_, d_up_, d_act_, nullptr, pc);
            matvec(need(Role::DownExps, layer), g_.hidden, e * g_.hidden, d_act_, d_down_);
            axpy(out, d_down_, rw.weight, H);
        }

        if (g_.has_shared_expert) {
            const Tensor& sg = need(Role::GateShared, layer);
            const Tensor& su = need(Role::UpShared, layer);
            const Tensor& sd = need(Role::DownShared, layer);
            const uint32_t count = sg.ne.size() == 3 ? static_cast<uint32_t>(sg.ne[2]) : g_.shared_expert_count;
            const uint32_t width = sg.ne.size() == 3 ? static_cast<uint32_t>(sg.ne[1]) : static_cast<uint32_t>(sg.ne[1]) / count;
            for (uint32_t s = 0; s < count; ++s) {
                const uint64_t base = static_cast<uint64_t>(s) * width;
                matvec(sg, width, base, h, d_gate_);
                matvec(su, width, base, h, d_up_);
                uint32_t pc[16] = {};
                pc[0] = width;
                dispatch(p_swiglu_, width, d_gate_, d_up_, d_act_, nullptr, pc);
                if (sd.ne.size() == 3) {
                    matvec(sd, g_.hidden, static_cast<uint64_t>(s) * g_.hidden, d_act_, d_down_);
                } else {
                    float* pad = fptr(d_sactpad_);
                    std::fill(pad, pad + g_.shared_expert_ffn, 0.0f);
                    std::memcpy(pad + base, cfptr(d_act_), static_cast<size_t>(width) * sizeof(float));
                    matvec(sd, g_.hidden, 0, d_sactpad_, d_down_);
                }
                axpy(out, d_down_, 1.0f, H);
            }
        }
    }

    const std::vector<float>& forward(uint32_t token) {
        if (pos_ >= opt_.max_positions) throw std::runtime_error("the Vulkan lane reached its position limit");
        if (token >= g_.vocab) throw std::runtime_error("token " + std::to_string(token) + " is outside the vocabulary");
        const uint32_t H = g_.hidden;
        const uint32_t d = g_.head_dim;

        load_row(m_, need(Role::Embed), token, fptr(d_x_));

        for (uint32_t l = 0; l < g_.layers; ++l) {
            rmsnorm(d_x_, need(Role::AttnNorm, l), d_h_, H);
            matvec(need(Role::Q, l), static_cast<uint64_t>(g_.heads) * d, 0, d_h_, d_q_);
            matvec(need(Role::K, l), g_.kv_width(), 0, d_h_, d_k_);
            matvec(need(Role::V, l), g_.kv_width(), 0, d_h_, d_v_);

            if (const Tensor* qn = w_.get(Role::QNorm, l)) head_norm(d_q_, *qn, g_.heads, d);
            if (const Tensor* kn = w_.get(Role::KNorm, l)) head_norm(d_k_, *kn, g_.kv_heads, d);

            if (g_.uses_rope(l)) {
                rope(d_q_, g_.heads, pos_);
                rope(d_k_, g_.kv_heads, pos_);
            }

            kv_write(l, pos_);

            attention(l, d_q_, d_attn_);
            matvec(need(Role::O, l), H, 0, d_attn_, d_o_);
            axpy(d_x_, d_o_, 1.0f, H);

            rmsnorm(d_x_, need(Role::FfnNorm, l), d_h_, H);
            ffn(l, d_h_, d_f_);
            axpy(d_x_, d_f_, 1.0f, H);

            if (opt_.verbose) std::fprintf(stderr, "[flint-vulkan] layer %u done at position %u\n", l, pos_);
        }

        rmsnorm(d_x_, need(Role::OutputNorm), d_h_, H);
        matvec(need(Role::Output), g_.vocab, 0, d_h_, d_logits_);
        if (opt_.logit_softcap > 0.0f) {
            uint32_t pc[16] = {};
            pc[0] = g_.vocab;
            pc[1] = float_bits(opt_.logit_softcap);
            dispatch(p_softcap_, g_.vocab, d_logits_, nullptr, nullptr, nullptr, pc);
        }
        std::memcpy(logits_.data(), cfptr(d_logits_), logits_.size() * sizeof(float));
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

const char* GpuEngine::backend() const { return "vulkan"; }

size_t GpuEngine::device_bytes() const { return impl_->device_bytes_; }

bool GpuEngine::kv_fp16() const { return impl_->kv_->fp16; }

size_t GpuEngine::kv_device_pages() const { return impl_->kv_->slots; }

size_t GpuEngine::kv_total_pages() const { return impl_->kv_->total_pages; }

size_t GpuEngine::kv_host_bytes() const { return impl_->kv_->host_bytes; }

}  // namespace flint
