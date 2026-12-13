#include "gemv.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <string>

Problem make_problem(int rows, int cols) {
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("Nonpositive shape");
    Problem p{rows, cols, Vector(size_t(rows) * cols), Vector(cols)};
    std::mt19937 rng(304);
    auto sample = [&]() { return float(rng() >> 8) / 8388608.0f - 1.0f; };
    std::generate(p.weights.begin(), p.weights.end(), sample);
    std::generate(p.x.begin(), p.x.end(), sample);
    return p;
}

std::vector<double> reference(const Problem& p) {
    p.validate();
    std::vector<double> result(p.rows);
    // Walk the flat array independently of the FP32 row loops.
    for (size_t k = 0; k < p.weights.size(); ++k)
        result[k / p.cols] += double(p.weights[k]) * p.x[k % p.cols];
    return result;
}

double verify(const Vector& y, const std::vector<double>& expected) {
    if (y.size() != expected.size()) throw std::runtime_error("Output shape mismatch");
    double worst = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        double error = std::abs(y[i] - expected[i]);
        if (!std::isfinite(error) || error > 0.0002 + 0.00002 * std::abs(expected[i]))
            throw std::runtime_error("Mismatch at row " + std::to_string(i) +
                                     ", error " + std::to_string(error));
        worst = std::max(worst, error);
    }
    return worst;
}
