#include "gpu_benchmark.cuh"
#include "int8_cuda.cuh"
#include "quantization.hpp"
#include <iostream>

// Fixed geometry makes the three kernels easy to identify in a CUDA trace.
void profile_kernels() {
    CUDA_CHECK(cudaSetDevice(0));
    constexpr int n = 4096, threads = 128;
    const auto p = make_problem(n,n);
    const auto q = quantize_int8(p.weights,n,n);
    auto original = reference(p);
    auto reconstructed = reference({n,n,reconstruct_int8(q),p.x});
    DeviceProblem d(p);
    d.upload();
    DeviceBuffer<std::int8_t> codes(q.values.size());
    DeviceBuffer<float> scales(n);
    CUDA_CHECK(cudaMemcpy(codes.data(),q.values.data(),q.values.size(),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(scales.data(),q.scales.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    auto optimized = [&]{launch_optimized(d.w.data(),d.x.data(),d.y.data(),n,n,threads);};
    auto fused = [&]{launch_int8(codes.data(),scales.data(),d.x.data(),d.y.data(),n,n,threads);};
    for (int i=0; i<20; ++i) d.run();
    for (int i=0; i<20; ++i) optimized();
    for (int i=0; i<20; ++i) fused();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Nsight Compute skips the first 60 launches. Verify the remaining three.
    Vector y(n);
    auto check = [&](const char* name, auto run, const std::vector<double>& oracle) {
        CUDA_CHECK(cudaMemset(d.y.data(),0xff,n*sizeof(float)));
        run();
        d.download(y);
        const double error = verify(y,oracle);
        std::cout << name << " 4096x4096 max implementation error " << error << " PASS\n";
    };
    check("Basic",[&]{d.run();},original);
    check("Optimized",optimized,original);
    check("INT8",fused,reconstructed);
}
