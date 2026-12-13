#pragma once
#include <vector>
#include <stdexcept>
#include <cstddef>

using Vector = std::vector<float>;
struct Problem {
    int rows, cols;
    Vector weights, x;
    void validate() const {
        if (rows <= 0 || cols <= 0 || x.size() != size_t(cols) ||
            weights.size() != size_t(rows) * cols)
            throw std::invalid_argument("Invalid GEMV dimensions or storage");
    }
};

// Output must be preallocated and separate from both inputs.
inline void validate_output(const Problem& p, const Vector& y) {
    p.validate();
    if (y.size() != size_t(p.rows) || &y == &p.x || &y == &p.weights)
        throw std::invalid_argument("Invalid GEMV output buffer");
}

void sequential(const Problem& p, Vector& y);
Problem make_problem(int rows, int cols);
std::vector<double> reference(const Problem& p);
double verify(const Vector& y, const std::vector<double>& expected);
void cpu_tests(bool parallel = false);
void cpu_benchmark(bool compare = false);
int parallel_gemv(const Problem& p, Vector& y, int requested);

