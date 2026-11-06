#pragma once
#include <cstddef>

// CPU kernels of ReluOp. Implemented in src/cpu/relu.cpp.
// Every pointer is a contiguous CPU buffer of n floats.

/// @brief out[i] = max(0, in[i]). out is overwritten.
void cpu_relu(const float *in, float *out, size_t n);

/// @brief grad_in[i] += grad[i] wherever in[i] > 0 (the derivative of relu is 1 there, 0 elsewhere).
void cpu_relu_backward(const float *in, const float *grad, float *grad_in, size_t n);
