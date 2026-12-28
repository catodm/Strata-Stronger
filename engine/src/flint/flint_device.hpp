// flint_device.hpp - device memory for the Flint GPU lane.
//
// One backend is selected at compile time:
//   FLINT_CUDA  - NVIDIA CUDA runtime (cudaMalloc / cudaMemcpy)
//   FLINT_HIP   - AMD ROCm HIP runtime (hipMalloc / hipMemcpy)
//   FLINT_SYCL  - Intel oneAPI DPC++ SYCL USM (malloc_device / queue.memcpy)
//   (none)      - host emulation: the same buffers and kernels run on host memory, one thread at a time
//
// The Metal lane has its own translation unit and opaque implementation (flint_metal_engine.mm)
// because Objective-C++ types cannot appear in this pure C++ header.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(FLINT_CUDA)
#include <cuda_runtime.h>
#elif defined(FLINT_HIP)
#include <hip/hip_runtime.h>
#elif defined(FLINT_SYCL)
#include <sycl/sycl.hpp>
#endif

namespace flint {

#if defined(FLINT_CUDA)

inline void device_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

inline const char* device_backend_name() { return "cuda"; }

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes ? bytes : 1) {
        device_check(cudaMalloc(&ptr_, bytes_), "cudaMalloc");
    }
    ~DeviceBuffer() {
        if (ptr_) cudaFree(ptr_);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void* data() { return ptr_; }
    const void* data() const { return ptr_; }
    size_t size() const { return bytes_; }

    void copy_from_host(const void* src, size_t bytes, size_t offset = 0) {
        if (offset + bytes > bytes_) throw std::runtime_error("device copy runs past the buffer");
        device_check(cudaMemcpy(static_cast<uint8_t*>(ptr_) + offset, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }
    void copy_to_host(void* dst, size_t bytes, size_t offset = 0) const {
        if (offset + bytes > bytes_) throw std::runtime_error("device copy runs past the buffer");
        device_check(cudaMemcpy(dst, static_cast<const uint8_t*>(ptr_) + offset, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    }
    void copy_from_device(const DeviceBuffer& src, size_t bytes, size_t src_offset = 0, size_t dst_offset = 0) {
        if (src_offset + bytes > src.bytes_ || dst_offset + bytes > bytes_) throw std::runtime_error("device copy runs past a buffer");
        device_check(cudaMemcpy(static_cast<uint8_t*>(ptr_) + dst_offset, static_cast<const uint8_t*>(src.ptr_) + src_offset, bytes,
                                cudaMemcpyDeviceToDevice),
                     "cudaMemcpy D2D");
    }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

class PinnedBuffer {
public:
    explicit PinnedBuffer(size_t bytes) : bytes_(bytes ? bytes : 1) {
        device_check(cudaHostAlloc(&ptr_, bytes_, cudaHostAllocDefault), "cudaHostAlloc");
    }
    ~PinnedBuffer() {
        if (ptr_) cudaFreeHost(ptr_);
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    void* data() { return ptr_; }
    size_t size() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

inline void device_synchronize() { device_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

// Free device memory after the caller's allocations, or 0 when the backend cannot report it.
inline size_t device_available_bytes(size_t already_used) {
    (void)already_used;
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return 0;
    return free_bytes;
}

#elif defined(FLINT_HIP)

inline void device_check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

inline const char* device_backend_name() { return "hip"; }

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes ? bytes : 1) {
        device_check(hipMalloc(&ptr_, bytes_), "hipMalloc");
    }
    ~DeviceBuffer() {
        if (ptr_) (void)hipFree(ptr_);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void* data() { return ptr_; }
    const void* data() const { return ptr_; }
    size_t size() const { return bytes_; }

    void copy_from_host(const void* src, size_t bytes, size_t offset = 0) {
        if (offset + bytes > bytes_) throw std::runtime_error("device copy runs past the buffer");
        device_check(hipMemcpy(static_cast<uint8_t*>(ptr_) + offset, src, bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
    }
    void copy_to_host(void* dst, size_t bytes, size_t offset = 0) const {
        if (offset + bytes > bytes_) throw std::runtime_error("device copy runs past the buffer");
        device_check(hipMemcpy(dst, static_cast<const uint8_t*>(ptr_) + offset, bytes, hipMemcpyDeviceToHost), "hipMemcpy D2H");
    }
    void copy_from_device(const DeviceBuffer& src, size_t bytes, size_t src_offset = 0, size_t dst_offset = 0) {
        if (src_offset + bytes > src.bytes_ || dst_offset + bytes > bytes_) throw std::runtime_error("device copy runs past a buffer");
        device_check(hipMemcpy(static_cast<uint8_t*>(ptr_) + dst_offset, static_cast<const uint8_t*>(src.ptr_) + src_offset, bytes,
                               hipMemcpyDeviceToDevice),
                     "hipMemcpy D2D");
    }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

class PinnedBuffer {
public:
    explicit PinnedBuffer(size_t bytes) : bytes_(bytes ? bytes : 1) {
        device_check(hipHostMalloc(&ptr_, bytes_, hipHostMallocDefault), "hipHostMalloc");
    }
    ~PinnedBuffer() {
        if (ptr_) (void)hipHostFree(ptr_);
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    void* data() { return ptr_; }
    size_t size() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

inline void device_synchronize() { device_check(hipDeviceSynchronize(), "hipDeviceSynchronize"); }

// Free device memory after the caller's allocations, or 0 when the backend cannot report it.
inline size_t device_available_bytes(size_t already_used) {
    (void)already_used;
    size_t free_bytes = 0, total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) return 0;
    return free_bytes;
}

#elif defined(FLINT_SYCL)

inline const char* device_backend_name() { return "sycl"; }

// One in-order queue for the lane. USM keeps the same raw-pointer buffers as the CUDA and HIP
// lanes, so the kernels and GpuEngine share one implementation.
inline sycl::queue& sycl_queue() {
    try {
        static sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
        return q;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("SYCL GPU unavailable: ") + e.what());
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes ? bytes : 1) {
        ptr_ = sycl::malloc_device(bytes_, sycl_queue());
        if (!ptr_) throw std::runtime_error("sycl::malloc_device failed (out of device memory?)");
    }
    ~DeviceBuffer() {
        if (ptr_) {
            try { sycl::free(ptr_, sycl_queue()); } catch (...) { /* queue may already be gone at shutdown */ }
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void* data() { return ptr_; }
    const void* data() const { return ptr_; }
    size_t size() const { return bytes_; }

    void copy_from_host(const void* src, size_t bytes, size_t offset = 0) {
        if (offset + bytes > bytes_) throw std::runtime_error("device copy runs past the buffer");
        sycl_queue().memcpy(static_cast<uint8_t*>(ptr_) + offset, src, bytes).wait_and_throw();
    }
    void copy_to_host(void* dst, size_t bytes, size_t offset = 0) const {
        if (offset + bytes > bytes_) throw std::runtime_error("device copy runs past the buffer");
        sycl_queue().memcpy(dst, static_cast<const uint8_t*>(ptr_) + offset, bytes).wait_and_throw();
    }
    void copy_from_device(const DeviceBuffer& src, size_t bytes, size_t src_offset = 0, size_t dst_offset = 0) {
        if (src_offset + bytes > src.bytes_ || dst_offset + bytes > bytes_) throw std::runtime_error("device copy runs past a buffer");
        sycl_queue().memcpy(static_cast<uint8_t*>(ptr_) + dst_offset, static_cast<const uint8_t*>(src.ptr_) + src_offset, bytes).wait_and_throw();
    }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// Pinned host staging memory. malloc_host is USM host memory shared with the device.
class PinnedBuffer {
public:
    explicit PinnedBuffer(size_t bytes) : bytes_(bytes ? bytes : 1) {
        ptr_ = sycl::malloc_host(bytes_, sycl_queue());
        if (!ptr_) throw std::runtime_error("sycl::malloc_host failed");
    }
    ~PinnedBuffer() {
        if (ptr_) {
            try { sycl::free(ptr_, sycl_queue()); } catch (...) { /* queue may already be gone at shutdown */ }
        }
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    void* data() { return ptr_; }
    size_t size() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

inline void device_synchronize() { sycl_queue().wait_and_throw(); }

// SYCL has no free-memory query: report total device memory less what the lane already holds.
inline size_t device_available_bytes(size_t already_used) {
    const size_t total = static_cast<size_t>(sycl_queue().get_device().get_info<sycl::info::device::global_mem_size>());
    return total > already_used ? total - already_used : 0;
}

#else  // host emulation

inline const char* device_backend_name() { return "host emulation"; }

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes ? bytes : 1) {
        ptr_ = std::calloc(1, bytes_);
        if (!ptr_) throw std::runtime_error("out of memory");
    }
    ~DeviceBuffer() { std::free(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void* data() { return ptr_; }
    const void* data() const { return ptr_; }
    size_t size() const { return bytes_; }

    void copy_from_host(const void* src, size_t bytes, size_t offset = 0) {
        if (offset + bytes > bytes_) throw std::runtime_error("device copy runs past the buffer");
        std::memcpy(static_cast<uint8_t*>(ptr_) + offset, src, bytes);
    }
    void copy_to_host(void* dst, size_t bytes, size_t offset = 0) const {
        if (offset + bytes > bytes_) throw std::runtime_error("device copy runs past the buffer");
        std::memcpy(dst, static_cast<const uint8_t*>(ptr_) + offset, bytes);
    }
    void copy_from_device(const DeviceBuffer& src, size_t bytes, size_t src_offset = 0, size_t dst_offset = 0) {
        if (src_offset + bytes > src.bytes_ || dst_offset + bytes > bytes_) throw std::runtime_error("device copy runs past a buffer");
        std::memcpy(static_cast<uint8_t*>(ptr_) + dst_offset, static_cast<const uint8_t*>(src.ptr_) + src_offset, bytes);
    }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

class PinnedBuffer {
public:
    explicit PinnedBuffer(size_t bytes) : bytes_(bytes ? bytes : 1) {
        ptr_ = std::calloc(1, bytes_);
        if (!ptr_) throw std::runtime_error("out of memory");
    }
    ~PinnedBuffer() { std::free(ptr_); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    void* data() { return ptr_; }
    size_t size() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

inline void device_synchronize() {}

// Host emulation has no separate device pool: 0 means "not limited" to the engine.
inline size_t device_available_bytes(size_t already_used) {
    (void)already_used;
    return 0;
}

#endif

}  // namespace flint
