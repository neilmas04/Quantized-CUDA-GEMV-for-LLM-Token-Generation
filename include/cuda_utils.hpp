#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <cstdio>

inline void check_cuda(cudaError_t status, const char* call) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}
#define CUDA_CHECK(call) check_cuda((call), #call)

template<class T> class DeviceBuffer {
    T* ptr = nullptr;
public:
    explicit DeviceBuffer(size_t count) {
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data() const { return ptr; }
    void release() {
        CUDA_CHECK(cudaFree(ptr));
        ptr = nullptr;
    }
    ~DeviceBuffer() {
        if (ptr) {
            auto err = cudaFree(ptr);
            if (err != cudaSuccess) std::fprintf(stderr, "cudaFree: %s\n", cudaGetErrorString(err));
        }
    }
};
