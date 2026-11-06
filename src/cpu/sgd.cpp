#include "cpu/sgd.hpp"

void cpu_sgd_step(const float *grad, float *param, size_t n, float learning_rate) {
    for (size_t i = 0; i < n; ++i) {
        param[i] -= learning_rate * grad[i];
    }
}
