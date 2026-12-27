#include "cuda/mse.hpp"
#include "utils.cuh"

// Forward: one warp per row, as in softmax.cu.
static __global__ void mse_kernel(const float *predicted, const float *target, float *loss, size_t rows, size_t cols) {
    const size_t row = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP_SIZE;
    const unsigned int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) {
        return;
    }

    const size_t offset = row * cols;
    float sum = 0.0f;
    for (size_t j = lane; j < cols; j += WARP_SIZE) {
        const float diff = predicted[offset + j] - target[offset + j];
        sum += diff * diff;
    }
    sum = warp_sum(sum);

    if (lane == 0) {
        loss[row] = sum / static_cast<float>(cols);
    }
}

// Backward: element-wise grid-stride loop, one thread per element of predicted.
static __global__ void mse_backward_kernel(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t n,
                                           size_t cols) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        // grad has one value per row, shared by every element of that row.
        const float grad_row = grad[i / cols] / static_cast<float>(cols);
        grad_predicted[i] += grad_row * 2.0f * (predicted[i] - target[i]);
    }
}

void cuda_mse(const float *predicted, const float *target, float *loss, size_t rows, size_t cols) {
    if (rows == 0) {
        return;
    }
    mse_kernel<<<blocks_for_rows(rows), BLOCK_SIZE>>>(predicted, target, loss, rows, cols);
    check(cudaGetLastError(), "mse_kernel launch");
}

void cuda_mse_backward(const float *predicted, const float *target, const float *grad, float *grad_predicted, size_t rows, size_t cols) {
    const size_t n = rows * cols;
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(mse_backward_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    mse_backward_kernel<<<blocks, BLOCK_SIZE>>>(predicted, target, grad, grad_predicted, n, cols);
    check(cudaGetLastError(), "mse_backward_kernel launch");
}
