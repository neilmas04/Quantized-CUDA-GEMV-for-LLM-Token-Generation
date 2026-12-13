#include "gemv.hpp"

void sequential(const Problem& p, Vector& y) {
    validate_output(p, y);
    for (int i = 0; i < p.rows; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < p.cols; ++j)
            sum += p.weights[size_t(i) * p.cols + j] * p.x[j];
        y[i] = sum;
    }
}
