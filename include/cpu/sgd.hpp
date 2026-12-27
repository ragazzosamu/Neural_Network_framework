#pragma once
#include <cstddef>

// CPU kernel of the SGD optimizer. Implemented in src/cpu/sgd.cpp.
// Every pointer is a contiguous CPU buffer of n floats.

/// @brief One SGD step: param[i] -= learning_rate * grad[i].
void cpu_sgd_step(const float *grad, float *param, size_t n, float learning_rate);
