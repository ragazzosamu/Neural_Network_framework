#include "cpu/crossentropy.hpp"
#include <cmath>

namespace {
// Added to the predicted probability before taking its log (forward) or
// dividing by it (backward), to avoid log(0) / division by zero when a
// predicted probability underflows to exactly 0.
constexpr float kEpsilon = 1e-7f;
} // namespace

void cpu_crossentropy(const float *predicted, const float *target, float *loss, size_t rows, size_t cols) {
    for (size_t i = 0; i < rows; ++i) {
        size_t offset = i * cols;
        float sum = 0.0f;

        // sum_j(target_j * log(p_j)) for this row. Adding kEpsilon guards
        // against log(0): when target_j is 0 (as it is for every non-target
        // class in a one-hot target), that term should contribute 0 to the
        // sum regardless of p_j, but 0 * log(0) would otherwise evaluate to
        // NaN (0 * -inf) in floating point.
        for (size_t j = 0; j < cols; ++j) {
            sum += target[offset + j] * std::log(predicted[offset + j] + kEpsilon);
        }

        loss[i] = -sum;
    }
}

void cpu_crossentropy_backward(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t rows, size_t cols) {
    const size_t size = rows * cols;

    for (size_t i = 0; i < size; ++i) {
        size_t batch_idx = i / cols;

        // grad holds one value per row (loss has shape (...,1)), so every
        // element within a row shares the same incoming gradient.
        float local_grad = target[i] / (predicted[i] + kEpsilon);
        float total_grad = grad[batch_idx] * local_grad;

        grad_predicted[i] -= total_grad;
    }
}
