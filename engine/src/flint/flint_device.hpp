// flint_device.hpp - device memory for the Flint GPU lane, with a host emulation backend.
//
// With STRATA_ENABLE_CUDA the buffers are cudaMalloc'd and copies go through the CUDA runtime.
// Without it the same code runs on host memory and the kernels run one thread at a time, which is
// how the kernel math is tested on a machine with no GPU.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(FLINT_CUDA)
#include <cuda_runtime.h>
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

// Page-locked host staging memory, so host-to-device copies do not page.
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

#endif

}  // namespace flint
