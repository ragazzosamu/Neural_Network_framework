#pragma once
#include <cstddef>

// CPU kernels of MseOp. Implemented in src/cpu/mse.cpp.
// predicted and target are contiguous [rows, cols]; loss and grad have one
// value per row. cols must be non-zero.

/// @brief loss[r] = sum_j((predicted[r][j] - target[r][j])^2) / cols.
void cpu_mse(const float *predicted, const float *target, float *loss, size_t rows, size_t cols);

/// @brief grad_predicted[r][j] += grad[r] / cols * 2 * (predicted[r][j] - target[r][j]).
void cpu_mse_backward(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t rows, size_t cols);
