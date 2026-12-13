#include "cuda_utils.hpp"
#include "int8_cuda.cuh"
#include "quantization.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>

namespace {
template<class A, class B>
double max_difference(const A& a, const B& b) {
    if (a.size() != b.size()) throw std::runtime_error("Size mismatch");
    double worst = 0;
    for (size_t i=0; i<a.size(); ++i)
        worst = std::max(worst,std::abs(double(a[i])-double(b[i])));
    return worst;
}

template<class Values>
void show(const char* name, const Values& v) {
    std::cout << std::left << std::setw(24) << name << "[";
    for (auto value : v) std::cout << " " << +value;
    std::cout << " ]\n";
}

double check_int8(const Problem& p, bool demo) {
    auto original = reference(p);
    Vector cpu(p.rows), gpu(p.rows);
    sequential(p,cpu);
    verify(cpu,original);
    auto q = quantize_int8(p.weights,p.rows,p.cols);
    auto restored = reconstruct_int8(q);
    auto reconstructed = reference({p.rows,p.cols,restored,p.x});

    DeviceBuffer<std::int8_t> weights(q.values.size());
    DeviceBuffer<float> scales(p.rows), x(p.cols), y(p.rows);
    CUDA_CHECK(cudaMemcpy(weights.data(), q.values.data(), q.values.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(scales.data(), q.scales.data(), p.rows*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(x.data(), p.x.data(), p.cols*sizeof(float), cudaMemcpyHostToDevice));
    double worst = 0;
    for (int threads : {64,128,256,512}) {
        CUDA_CHECK(cudaMemset(y.data(),0xff,p.rows*sizeof(float)));
        launch_int8(weights.data(),scales.data(),x.data(),y.data(),p.rows,p.cols,threads);
        CUDA_CHECK(cudaMemcpy(gpu.data(),y.data(),p.rows*sizeof(float),cudaMemcpyDeviceToHost));
        double error = verify(gpu,reconstructed);
        worst = std::max(worst,error);
        if (demo && threads == 128) {
            std::cout << std::setprecision(8) << "Fused CUDA INT8 | 3x3 row-major | 128 threads/block\n";
            show("Original FP32 W",p.weights);
            show("Signed INT8 W",q.values);
            show("FP32 scales",q.scales);
            show("Reconstructed W",restored);
            show("FP32 input x",p.x);
            show("Original CPU FP32 y",cpu);
            show("Reconstructed CPU y",reconstructed);
            show("Fused CUDA INT8 y",gpu);
            std::cout << "Max abs quantization error (CPU references): " << max_difference(original,reconstructed)
                      << "\nMax abs CUDA error vs reconstructed reference: " << error
                      << "\nMax abs CUDA difference vs original FP32: " << max_difference(gpu,cpu) << "\n";
        }
    }
    return worst;
}
}

void int8_tests() {
    CUDA_CHECK(cudaSetDevice(0));
    double worst = check_int8({3,3,{1,2,3,-4,5,-6,0,0,0},{1,2,3}},true);
    int cases = 1;
    for (const auto& p : {Problem{1,1,{-3},{4}}, make_problem(17,63),
                          make_problem(127,129), make_problem(256,256),
                          make_problem(513,1025), make_problem(1025,4097)}) {
        worst = std::max(worst,check_int8(p,false));
        ++cases;
    }
    std::cout << cases << " shapes x 4 block sizes | worst CUDA error " << worst << " | PASS\n";
}
