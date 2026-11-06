#pragma once
#include <cstddef>

// CPU kernels of MeanOp. Implemented in src/cpu/mean.cpp.
// in and grad_in are contiguous buffers of n floats; n must be non-zero.

/// @brief out[0] = (in[0] + ... + in[n - 1]) / n.
void cpu_mean(const float *in, float *out, size_t n);

/// @brief grad_in[i] += grad[0] / n: every element contributed equally to the mean.
void cpu_mean_backward(const float *grad, float *grad_in, size_t n);
