#pragma once
#include "gpu_gemv.hpp"
#include "cuda_utils.hpp"
class Event {
    cudaEvent_t handle{};
public:
    Event() { CUDA_CHECK(cudaEventCreate(&handle)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record() { CUDA_CHECK(cudaEventRecord(handle)); }
    double elapsed_to(const Event& stop) const {
        CUDA_CHECK(cudaEventSynchronize(stop.handle));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, handle, stop.handle));
        return ms;
    }
    ~Event() {
        auto status = cudaEventDestroy(handle);
        if (status != cudaSuccess)
            std::fprintf(stderr, "cudaEventDestroy: %s\n", cudaGetErrorString(status));
    }
};

// Keep allocations out of both kernel-only and transfer-inclusive timings.
struct DeviceProblem {
    const Problem& p;
    DeviceBuffer<float> w, x, y;
    explicit DeviceProblem(const Problem& input)
        : p(input), w(p.weights.size()), x(p.cols), y(p.rows) {}
    void upload() {
        CUDA_CHECK(cudaMemcpy(w.data(), p.weights.data(), p.weights.size()*sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(x.data(), p.x.data(), p.x.size()*sizeof(float),
                              cudaMemcpyHostToDevice));
    }
    void run() {
        launch_basic(w.data(), x.data(), y.data(), p.rows, p.cols);
    }
    void download(Vector& output) {
        CUDA_CHECK(cudaMemcpy(output.data(), y.data(), p.rows*sizeof(float),
                              cudaMemcpyDeviceToHost));
    }
};


