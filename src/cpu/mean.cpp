#include "cpu/mean.hpp"

void cpu_mean(const float *in, float *out, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += in[i];
    }

    out[0] = sum / static_cast<float>(n);
}

void cpu_mean_backward(const float *grad, float *grad_in, size_t n) {
    float grad_value = grad[0] / static_cast<float>(n);

    for (size_t i = 0; i < n; ++i) {
        grad_in[i] += grad_value;
    }
}
