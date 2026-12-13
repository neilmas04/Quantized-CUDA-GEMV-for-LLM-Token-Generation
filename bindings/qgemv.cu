#include "int8_cuda.cuh"
#include "quantization.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>

namespace {
std::atomic<unsigned long long> calls{0};
thread_local char error_message[512];
const char* failure(const std::exception& e) {
    std::snprintf(error_message, sizeof(error_message), "%s", e.what());
    return error_message;
}
}

extern "C" __declspec(dllexport) unsigned long long qgemv_calls() {
    return calls.load();
}

// Input and output buffers for packing are host allocations owned by PyTorch.
extern "C" __declspec(dllexport) const char* qgemv_pack(
    const float* w, int rows, int cols, std::int8_t* codes, float* scales) {
    try {
        if (!w || !codes || !scales || rows <= 0 || cols <= 0)
            throw std::invalid_argument("Invalid host packing buffers");
        auto q = quantize_int8(Vector(w,w+size_t(rows)*cols),rows,cols);
        std::copy(q.values.begin(),q.values.end(),codes);
        std::copy(q.scales.begin(),q.scales.end(),scales);
        return nullptr;
    } catch (const std::exception& e) { return failure(e); }
}

// The Python wrapper validates dtype, shape, device and contiguity before dispatch.
extern "C" __declspec(dllexport) const char* qgemv_run(
    const std::int8_t* codes, const float* scales, const float* x, float* y,
    int rows, int cols, cudaStream_t stream) {
    try {
        launch_int8(codes,scales,x,y,rows,cols,128,stream);
        ++calls;
        return nullptr;
    } catch (const std::exception& e) { return failure(e); }
}
