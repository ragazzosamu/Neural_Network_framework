#pragma once
#include <cstddef>

// CPU kernel of the Adam optimizer. Implemented in src/cpu/adam.cpp.
// Every pointer is a contiguous CPU buffer of n floats.

/**
 * @brief One Adam step for one parameter tensor:
 *        m = beta1 * m + (1 - beta1) * grad
 *        v = beta2 * v + (1 - beta2) * grad^2
 *        param -= step_size * m / (sqrt(v) / sqrt_bias_correction2 + epsilon)
 *
 * The bias corrections are the same for every element, so the optimizer
 * computes them once per step: step_size = learning_rate / (1 - beta1^t),
 * sqrt_bias_correction2 = sqrt(1 - beta2^t).
 */
void cpu_adam_step(const float *grad, float *param, float *m, float *v, size_t n, float beta1, float beta2, float step_size,
                   float sqrt_bias_correction2, float epsilon);
