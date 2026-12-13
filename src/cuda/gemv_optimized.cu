#include "gpu_gemv.hpp"
#include "cuda_utils.hpp"
#include "reduction.cuh"

__global__ void gemv_optimized(const float* w, const float* x, float* y, int cols) {
    extern __shared__ float sums[];
    const size_t row = blockIdx.x;
    const float* weights = w + row * cols;
    float partial = 0.0f;
    // Adjacent threads load adjacent weights and activations in each pass.
    for (size_t j = threadIdx.x; j < size_t(cols); j += blockDim.x)
        partial += weights[j] * x[j];
    reduce_row(partial, sums, y + row);
}

void launch_optimized(const float* w, const float* x, float* y,
                      int rows, int cols, int threads) {
    if (rows <= 0 || cols <= 0 ||
        (threads != 64 && threads != 128 && threads != 256 && threads != 512))
        throw std::invalid_argument("Unsupported optimized GEMV launch");
    gemv_optimized<<<rows, threads, threads*sizeof(float)>>>(w,x,y,cols);
    CUDA_CHECK(cudaGetLastError());
}
