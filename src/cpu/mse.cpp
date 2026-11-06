#include "cpu/mse.hpp"

void cpu_mse(const float *predicted, const float *target, float *loss, size_t rows, size_t cols) {
    for (size_t i = 0; i < rows; ++i) {
        size_t offset = i * cols;
        float sum = 0.0f;

        for (size_t j = 0; j < cols; ++j) {
            float diff = predicted[offset + j] - target[offset + j];
            sum += diff * diff;
        }

        loss[i] = sum / static_cast<float>(cols);
    }
}

void cpu_mse_backward(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t rows, size_t cols) {
    for (size_t i = 0; i < rows; ++i) {
        size_t offset = i * cols;
        float grad_row = grad[i] / static_cast<float>(cols);

        for (size_t j = 0; j < cols; ++j) {
            float final_grad = grad_row * 2.0f * (predicted[offset + j] - target[offset + j]);
            grad_predicted[offset + j] += final_grad;
        }
    }
}
