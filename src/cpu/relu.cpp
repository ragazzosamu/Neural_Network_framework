#include "cpu/relu.hpp"

void cpu_relu(const float *in, float *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = in[i] > 0.0f ? in[i] : 0.0f;
    }
}

void cpu_relu_backward(const float *in, const float *grad, float *grad_in, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        // Route the gradient through only where the input was positive
        // (the "gate" left open by relu's derivative).
        if (in[i] > 0.0f) {
            grad_in[i] += grad[i];
        }
    }
}
