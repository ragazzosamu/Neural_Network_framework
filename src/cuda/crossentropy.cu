#include "cuda/crossentropy.hpp"
#include "utils.cuh"

// Same epsilon as the CPU kernel (src/cpu/crossentropy.cpp).
constexpr float kEpsilon = 1e-7f;

// Forward: one warp per row, as in softmax.cu.
static __global__ void crossentropy_kernel(const float *predicted, const float *target, float *loss, size_t rows, size_t cols) {
    const size_t row = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP_SIZE;
    const unsigned int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) {
        return;
    }

    const size_t offset = row * cols;
    float sum = 0.0f;
    for (size_t j = lane; j < cols; j += WARP_SIZE) {
        sum += target[offset + j] * logf(predicted[offset + j] + kEpsilon);
    }
    sum = warp_sum(sum);

    if (lane == 0) {
        loss[row] = -sum;
    }
}

// Backward: element-wise grid-stride loop, one thread per element of predicted.
static __global__ void crossentropy_backward_kernel(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t n,
                                                    size_t cols) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        // grad has one value per row, shared by every element of that row.
        grad_predicted[i] -= grad[i / cols] * (target[i] / (predicted[i] + kEpsilon));
    }
}

void cuda_crossentropy(const float *predicted, const float *target, float *loss, size_t rows, size_t cols) {
    if (rows == 0) {
        return;
    }
    crossentropy_kernel<<<blocks_for_rows(rows), BLOCK_SIZE>>>(predicted, target, loss, rows, cols);
    check(cudaGetLastError(), "crossentropy_kernel launch");
}

void cuda_crossentropy_backward(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t rows, size_t cols) {
    const size_t n = rows * cols;
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(crossentropy_backward_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    crossentropy_backward_kernel<<<blocks, BLOCK_SIZE>>>(predicted, target, grad, grad_predicted, n, cols);
    check(cudaGetLastError(), "crossentropy_backward_kernel launch");
}
