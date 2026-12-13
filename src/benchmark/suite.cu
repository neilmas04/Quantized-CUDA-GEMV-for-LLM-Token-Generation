#include "gpu_benchmark.cuh"
#include "accuracy.hpp"
#include "int8_cuda.cuh"
#include "quantization.hpp"
#include "benchmark.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <filesystem>

namespace {
using Samples = std::vector<double>;
using Timer = std::chrono::steady_clock;

template<class Run>
Samples wall_times(Run run, const Vector& y, const Samples& expected) {
    Samples times;
    for (int i=-3; i<21; ++i) {
        auto begin = Timer::now();
        run();
        auto end = Timer::now();
        verify(y,expected);
        if (i>=0) times.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
    }
    return times;
}

template<class Run>
Samples event_times(Run run) {
    Event start, stop;
    Samples times;
    for (int i=0; i<20; ++i) run();
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i=0; i<101; ++i) {
        start.record();
        run();
        stop.record();
        times.push_back(start.elapsed_to(stop));
    }
    return times;
}

void metrics(std::ostream& out, const Accuracy& a) {
    out << ',' << a.mae << ',' << a.max_abs << ',' << a.rmse
        << ',' << a.relative_l2 << ',' << a.cosine;
}

void run_shape(std::ostream& out, int m, int n, int team) {
    const auto p = make_problem(m,n);
    const auto expected = reference(p);
    auto begin = Timer::now();
    const auto q = quantize_int8(p.weights,m,n);
    const double setup = std::chrono::duration<double,std::milli>(Timer::now()-begin).count();
    const auto rebuilt = reference({m,n,reconstruct_int8(q),p.x});
    const auto approximation = accuracy(rebuilt,expected);
    const size_t fp_bytes = p.weights.size()*sizeof(float);
    const size_t q_bytes = q.values.size()*sizeof(std::int8_t);
    const size_t scale_bytes = q.scales.size()*sizeof(float);
    Vector y(m);

    auto save = [&](const char* method, const char* scope, int threads, int blocks,
                    bool quant, const Samples& times) {
        const auto& oracle = quant ? rebuilt : expected;
        verify(y,oracle);
        out << m << ',' << n << ',' << method << ',' << scope << ',' << threads << ','
            << blocks << ',' << (quant ? "INT8" : "FP32") << ','
            << (quant ? q_bytes+scale_bytes : fp_bytes) << ',';
        if (quant) out << setup;
        metrics(out,accuracy(y,oracle));
        metrics(out,accuracy(y,expected));
        if (quant) metrics(out,approximation);
        else out << ",,,,,";
        out << ",PASS,";
        for (size_t i=0; i<times.size(); ++i) {
            if (!(times[i]>0)) throw std::runtime_error("Invalid latency sample");
            if (i) out << '|';
            out << times[i];
        }
        out << '\n';
    };

    auto serial = wall_times([&]{sequential(p,y);},y,expected);
    save("Sequential","cpu",1,0,false,serial);
    auto parallel = wall_times([&]{
        if (parallel_gemv(p,y,team) != team) throw std::runtime_error("Unexpected team size");
    },y,expected);
    save("OpenMP","cpu",team,0,false,parallel);

    DeviceProblem d(p);
    DeviceBuffer<std::int8_t> codes(q.values.size());
    DeviceBuffer<float> scales(m);
    auto upload_q = [&] {
        CUDA_CHECK(cudaMemcpy(codes.data(),q.values.data(),q_bytes,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(scales.data(),q.scales.data(),scale_bytes,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.x.data(),p.x.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    };
    d.upload();
    upload_q();
    auto gpu = [&](const char* method, int threads, int blocks, bool quant, auto launch) {
        CUDA_CHECK(cudaMemset(d.y.data(),0xff,m*sizeof(float)));
        auto times = event_times(launch);
        d.download(y);
        save(method,"resident",threads,blocks,quant,times);
        if (threads==128 || blocks==basic_blocks(m)) {
            auto full = wall_times([&] {
                if (quant) upload_q();
                else d.upload();
                launch();
                d.download(y);
            },y,quant ? rebuilt : expected);
            save(method,"transfers",threads,blocks,quant,full);
        }
    };
    gpu("Basic",basic_threads,basic_blocks(m),false,[&]{d.run();});
    for (int t : {64,128,256,512})
        gpu("Optimized",t,m,false,[&]{launch_optimized(d.w.data(),d.x.data(),d.y.data(),m,n,t);});
    gpu("Fused",128,m,true,[&]{launch_int8(codes.data(),scales.data(),d.x.data(),d.y.data(),m,n,128);});
    out.flush();
    std::cout << m << "x" << n << " verified" << std::endl;
}
}

void benchmark_suite(const char* path, int team, bool classroom) {
    CUDA_CHECK(cudaSetDevice(0));
    if (std::filesystem::exists(path)) throw std::runtime_error("Output already exists");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << std::setprecision(15)
        << "rows,cols,method,scope,threads,blocks,precision,weight_bytes,quantization_ms";
    for (auto prefix : {"implementation","overall","quantization"})
        for (auto field : {"mae","max_abs","rmse","relative_l2","cosine"})
            out << ',' << prefix << '_' << field;
    out << ",status,samples_ms\n";
    if (classroom) { run_shape(out,4096,4096,team); out.close(); return; }
    for (int size : {256,512,1024,2048,4096,8192}) run_shape(out,size,size,team);
    run_shape(out,127,129,team);
    run_shape(out,513,1025,team);
    run_shape(out,1025,4097,team);
    run_shape(out,1536,576,team);
    run_shape(out,576,1536,team);
    out.close();
}

