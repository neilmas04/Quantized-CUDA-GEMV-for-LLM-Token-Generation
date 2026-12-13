#include "cuda_utils.hpp"
#include <vector>
#include <iostream>

__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

void vector_add() {
    CUDA_CHECK(cudaSetDevice(0));
    constexpr int threads = 256;
    std::cout << "QGEMV | CUDA vector addition | 256 threads/block\n";
    for (int n : {8, 1048576, 1000003}) {
        std::vector<float> a(n), b(n), c(n);
        // Small integers have exactly representable FP32 sums.
        for (int i = 0; i < n; ++i) {
            a[i] = float(i % 101 - 50);
            b[i] = float(i % 37 + 1);
        }
        DeviceBuffer<float> x(n), y(n), z(n);
        const size_t bytes = n * sizeof(float);
        CUDA_CHECK(cudaMemcpy(x.data(), a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(y.data(), b.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(z.data(), 0xff, bytes));
        int blocks = (n + threads - 1) / threads;
        add<<<blocks, threads>>>(x.data(), y.data(), z.data(), n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(c.data(), z.data(), bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i)
            if (c[i] != a[i] + b[i])
                throw std::runtime_error("Mismatch at index " + std::to_string(i));
        x.release();
        y.release();
        z.release();
        std::cout << "N=" << n << "  blocks=" << blocks << "  exact matches=" << n << "  PASS\n";
    }
}
