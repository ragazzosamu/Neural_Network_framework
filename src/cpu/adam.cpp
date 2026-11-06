#include "cpu/adam.hpp"
#include <cmath>

void cpu_adam_step(const float *grad, float *param, float *m, float *v, size_t n, float beta1, float beta2, float step_size,
                   float sqrt_bias_correction2, float epsilon) {
    for (size_t i = 0; i < n; ++i) {
        m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
        v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
    }

    // param -= lr * m_hat / (sqrt(v_hat) + epsilon), with the 1 / (1 - beta1^t)
    // of m_hat folded into step_size and sqrt(v_hat) = sqrt(v) / sqrt(1 - beta2^t).
    for (size_t i = 0; i < n; ++i) {
        param[i] -= step_size * m[i] / (std::sqrt(v[i]) / sqrt_bias_correction2 + epsilon);
    }
}
