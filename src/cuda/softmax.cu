#include "cuda/softmax.hpp"
#include "utils.cuh"
#include <cmath>

// One warp per row: lane l handles the elements l, l + 32, l + 64, ... of its
// row, so at every step the 32 threads read 32 consecutive floats (coalesced),
// and the row's max and sum are combined with warp_max() / warp_sum().
// BLOCK_SIZE is a multiple of 32, so the 32 threads of a warp always share the
// same row: the early return below takes out whole warps, never part of one.

static __global__ void softmax_kernel(const float *in, float *out, size_t rows, size_t row_length) {
    const size_t row = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP_SIZE;
    const unsigned int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) {
        return;
    }

    const float *x = in + row * row_length;
    float *y = out + row * row_length;

    // Subtracting the row's max before exponentiating avoids overflow in
    // expf without changing the result (softmax is shift-invariant).
    float max_value = -INFINITY;
    for (size_t j = lane; j < row_length; j += WARP_SIZE) {
        max_value = fmaxf(max_value, x[j]);
    }
    max_value = warp_max(max_value);

    float sum = 0.0f;
    for (size_t j = lane; j < row_length; j += WARP_SIZE) {
        const float e = expf(x[j] - max_value);
        y[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);

    // Every thread divides the elements it wrote itself, so no
    // synchronization is needed between the two loops.
    for (size_t j = lane; j < row_length; j += WARP_SIZE) {
        y[j] /= sum;
    }
}

static __global__ void softmax_backward_kernel(const float *out, const float *grad, float *grad_in, size_t rows, size_t row_length) {
    const size_t row = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / WARP_SIZE;
    const unsigned int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) {
        return;
    }

    const float *y = out + row * row_length;
    const float *g = grad + row * row_length;
    float *dx = grad_in + row * row_length;

    // dot_product = sum_k(g_k * y_k) for this row.
    float dot_product = 0.0f;
    for (size_t j = lane; j < row_length; j += WARP_SIZE) {
        dot_product += g[j] * y[j];
    }
    dot_product = warp_sum(dot_product);

    for (size_t j = lane; j < row_length; j += WARP_SIZE) {
        dx[j] += y[j] * (g[j] - dot_product);
    }
}

void cuda_softmax(const float *in, float *out, size_t rows, size_t row_length) {
    if (rows == 0) {
        return;
    }
    softmax_kernel<<<blocks_for_rows(rows), BLOCK_SIZE>>>(in, out, rows, row_length);
    check(cudaGetLastError(), "softmax_kernel launch");
}

void cuda_softmax_backward(const float *out, const float *grad, float *grad_in, size_t rows, size_t row_length) {
    if (rows == 0) {
        return;
    }
    softmax_backward_kernel<<<blocks_for_rows(rows), BLOCK_SIZE>>>(out, grad, grad_in, rows, row_length);
    check(cudaGetLastError(), "softmax_backward_kernel launch");
}
