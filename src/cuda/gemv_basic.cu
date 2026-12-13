#include "gpu_gemv.hpp"
#include "cuda_utils.hpp"

// One thread owns one row. Adjacent threads read weights a row apart.
__global__ void gemv_basic(const float* weights, const float* x, float* y,
                           int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const size_t offset = size_t(row) * cols;
    float sum = 0.0f;
    for (int col = 0; col < cols; ++col)
        sum += weights[offset + col] * x[col];
    y[row] = sum;
}

void launch_basic(const float* weights, const float* x, float* y, int rows, int cols) {
    gemv_basic<<<basic_blocks(rows), basic_threads>>>(weights, x, y, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}
