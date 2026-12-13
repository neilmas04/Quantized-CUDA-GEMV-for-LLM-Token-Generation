#include "gemv.hpp"
#include <omp.h>

int parallel_gemv(const Problem& p, Vector& y, int requested) {
    validate_output(p, y);
    if (requested < 1 || requested > omp_get_num_procs())
        throw std::invalid_argument("Unsupported OpenMP team size");
    int actual = 0;
    const int rows = p.rows;
    // Only row zero writes actual. The implicit barrier precedes the return.
#pragma omp parallel for schedule(static) num_threads(requested)
    for (int i = 0; i < rows; ++i) {
        if (i == 0) actual = omp_get_num_threads();
        float sum = 0.0f;
        for (int j = 0; j < p.cols; ++j)
            sum += p.weights[size_t(i) * p.cols + j] * p.x[j];
        y[i] = sum;
    }
    return actual;
}
