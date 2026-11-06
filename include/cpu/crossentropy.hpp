#pragma once
#include <cstddef>

// CPU kernels of CrossEntropyOp. Implemented in src/cpu/crossentropy.cpp.
// predicted and target are contiguous [rows, cols]; loss and grad have one
// value per row. A small epsilon is added to the predicted probabilities to
// avoid log(0) and divisions by zero.

/// @brief loss[r] = -sum_j(target[r][j] * log(predicted[r][j] + epsilon)).
void cpu_crossentropy(const float *predicted, const float *target, float *loss, size_t rows, size_t cols);

/// @brief grad_predicted[r][j] -= grad[r] * target[r][j] / (predicted[r][j] + epsilon).
void cpu_crossentropy_backward(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t rows, size_t cols);
