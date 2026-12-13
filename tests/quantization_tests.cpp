#include "accuracy.hpp"
#include "quantization.hpp"
#include <cmath>
#include <iostream>
#include <limits>

void quantization_tests() {
    const auto known = accuracy(Vector{3,4}, Vector{0,4});
    const auto zero = accuracy(Vector{1}, Vector{0});
    const auto empty_output = accuracy(Vector{0}, Vector{2});
    if (known.mae != 1.5 || known.max_abs != 3 || known.relative_l2 != 0.75 ||
        std::abs(known.rmse-std::sqrt(4.5)) > 1e-12 || std::abs(known.cosine-0.8) > 1e-12 ||
        !std::isnan(zero.relative_l2) || !std::isnan(zero.cosine) ||
        empty_output.relative_l2 != 1 || !std::isnan(empty_output.cosine))
        throw std::runtime_error("Accuracy metrics failed");
    // Independent expected codes including +/- half ties, unequal scales and zero.
    auto q = quantize_int8({-127,-0.5f,0.5f,127, -254,-2,2,254, 0,0,0,0},3,4);
    if (q.scales != Vector{1,2,0} ||
        q.values != std::vector<std::int8_t>{-127,-1,1,127,-127,-1,1,127,0,0,0,0} ||
        reconstruct_int8(q) != Vector{-127,-1,1,127,-254,-2,2,254,0,0,0,0})
        throw std::runtime_error("Expected INT8 codes or scales differ");
    for (float bad : {NAN, INFINITY, -INFINITY}) {
        try { quantize_int8({0,bad},1,2); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("Nonfinite weight accepted");
    }
    auto p = make_problem(513,1025);
    auto codes = quantize_int8(p.weights,p.rows,p.cols);
    auto restored = reconstruct_int8(codes);
    for (size_t k=0; k<restored.size(); ++k) {
        double scale = codes.scales[k/p.cols];
        double delta = std::abs(double(restored[k])-p.weights[k]);
        if (delta > 0.5*scale + 2*std::numeric_limits<float>::epsilon())
            throw std::runtime_error("Reconstruction exceeded half-step bound");
    }
    std::cout << "CPU INT8: ties, signs, row scales, zeros, NaN/Inf rejection, half-step bound PASS\n";
}

