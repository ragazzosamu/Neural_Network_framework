#pragma once
#include <cstddef>

// CUDA kernels of the optimizers (SGD, Adam). Implemented in src/cuda/optimizer.cu.
//
// Every pointer is a contiguous GPU buffer of n floats; n == 0 is allowed.
// Every function throws std::runtime_error if a CUDA call fails.

/// @brief One SGD step: param[i] -= learning_rate * grad[i].
void cuda_sgd_step(const float *grad, float *param, size_t n, float learning_rate);

/**
 * @brief One Adam step, same formulas as cpu_adam_step():
 *        m = beta1 * m + (1 - beta1) * grad
 *        v = beta2 * v + (1 - beta2) * grad^2
 *        param -= step_size * m / (sqrt(v) / sqrt_bias_correction2 + epsilon)
 */
void cuda_adam_step(const float *grad, float *param, float *m, float *v, size_t n, float beta1, float beta2, float step_size,
                    float sqrt_bias_correction2, float epsilon);
