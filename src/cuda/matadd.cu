#include "cuda/matadd.hpp"
#include "utils.cuh"
#include <cuda_runtime.h>

// Every kernel below is a grid-stride loop over the n elements of the output
// (or of grad): thread i handles elements i, i + stride, i + 2 * stride, ...,
// where stride is the total number of threads of the grid. This way the grid
// can be smaller than n (see block_counting() in utils.cuh).
// The indices are size_t, and the first factor is cast before multiplying:
// blockIdx.x * blockDim.x alone is computed in unsigned int and would
// overflow before being converted.

__global__ static void matadd_kernel(const float *a, const float *b, float *out, size_t n) {

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        out[i] = a[i] + b[i];
    }
}

__global__ static void matadd_row_bias_kernel(const float *a, const float *b, float *out, size_t n, size_t cols) {

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        // Column of element i, i.e. its feature: every row (sample) of the
        // batch gets the same bias for that feature.
        size_t j = i % cols;
        out[i] = a[i] + b[j];
    }
}

__global__ static void matadd_channel_bias_kernel(const float *a, const float *b, float *out, size_t n, size_t channels,
                                                  size_t elements_per_channel) {

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        // The channel stays the same for elements_per_channel consecutive
        // elements, so dividing gives the group, i.e. the (batch, channel)
        // row of element i. The groups repeat 0, 1, ..., channels - 1 in every
        // batch, so the remainder gives the channel, which indexes the bias.
        // With elements_per_channel = 1 this is the row bias (j = i % channels).
        size_t j = i / elements_per_channel;
        j = j % channels;
        out[i] = a[i] + b[j];
    }
}

__global__ static void matadd_kernel_backward(float *grad_a, float *grad_b, const float *grad, size_t n) {
    // Same shape: every element of A and B contributed to exactly one output
    // element, so both receive grad unchanged. Every thread writes its own
    // elements, so no two threads touch the same cell.

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        grad_a[i] += grad[i];
        grad_b[i] += grad[i];
    }
}

__global__ static void matadd_row_bias_kernel_backward(float *grad_a, float *grad_bias, const float *grad, size_t n, size_t cols) {

    //   dA = grad (same shape as the output).
    //   dB[column] = sum of grad over all the rows of that column, since
    //   bias[column] was added to every row in forward().
    //
    // grad_a[i] is written by one thread only, so a plain += is enough.
    // grad_bias[j] instead is shared by all the elements of column j, i.e. by
    // many threads at the same time: a plain += (read, add, write) would lose
    // some of the additions (race condition). atomicAdd does the three steps
    // as one indivisible operation. The order of the additions then changes
    // from run to run, so the result can differ in the last bits.

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {

        size_t j = i % cols;
        grad_a[i] += grad[i];
        atomicAdd(&grad_bias[j], grad[i]);
    }
}

__global__ static void matadd_channel_bias_kernel_backward(float *grad_a, float *grad_bias, const float *grad, size_t n, size_t channels,
                                                           size_t elements_per_channel) {

    //   dA = grad (same shape as the output).
    //   dB[channel] = sum of grad over every element of every (batch, channel)
    //   row with that channel: in forward() bias[channel] was added to all the
    //   positions of that row, in every batch, so its gradient collects all of
    //   those contributions.
    //
    // Same race as in matadd_row_bias_kernel_backward: every element of a
    // channel adds into the same grad_bias cell, hence atomicAdd.

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {

        // Channel of element i, as in matadd_channel_bias_kernel.
        size_t j = i / elements_per_channel;
        j = j % channels;
        grad_a[i] += grad[i];
        atomicAdd(&grad_bias[j], grad[i]);
    }
}

// Every launcher follows the same steps:
// 1. n == 0: nothing to do, and a launch with 0 blocks would be an error;
// 2. the block limit of its kernel, cached in a static of the launcher itself
//    (see max_blocks() in utils.cuh for why the cache is here);
// 3. the launch, then cudaGetLastError(): a launch returns nothing, so an
//    invalid launch configuration is only reported there. Errors raised while
//    the kernel runs show up at the next synchronizing CUDA call.

void cuda_matadd(const float *a, const float *b, float *out, size_t n) {
    // Nothing to do, and a launch with 0 blocks would be an error.
    if (n == 0) {
        return;
    }

    // static: computed only on the first call, then the cached value is used.
    static const unsigned int blocks_limit = max_blocks(matadd_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    matadd_kernel<<<blocks, BLOCK_SIZE>>>(a, b, out, n);
    // A launch returns nothing: an invalid launch configuration is reported here.
    check(cudaGetLastError(), "matadd_kernel launch");
}

void cuda_matadd_row_bias(const float *a, const float *b, float *out, size_t n, size_t cols) {

    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(matadd_row_bias_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    matadd_row_bias_kernel<<<blocks, BLOCK_SIZE>>>(a, b, out, n, cols);
    check(cudaGetLastError(), "matadd_row_bias kernel launch");
}

void cuda_matadd_channel(const float *a, const float *b, float *out, size_t n, size_t channels, size_t elements_per_channel) {
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(matadd_channel_bias_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    matadd_channel_bias_kernel<<<blocks, BLOCK_SIZE>>>(a, b, out, n, channels, elements_per_channel);
    check(cudaGetLastError(), "matadd_channel_bias kernel launch");
}

void cuda_matadd_backward(const float *grad, float *grad_a, float *grad_b, size_t n) {

    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(matadd_kernel_backward);
    const unsigned int blocks = block_counting(n, blocks_limit);
    matadd_kernel_backward<<<blocks, BLOCK_SIZE>>>(grad_a, grad_b, grad, n);
    check(cudaGetLastError(), "matadd_kernel_backward launch");
}

void cuda_matadd_row_bias_backward(const float *grad, float *grad_a, float *grad_bias, size_t n, size_t cols) {

    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(matadd_row_bias_kernel_backward);
    const unsigned int blocks = block_counting(n, blocks_limit);
    matadd_row_bias_kernel_backward<<<blocks, BLOCK_SIZE>>>(grad_a, grad_bias, grad, n, cols);
    check(cudaGetLastError(), "matadd_row_bias_kernel_backward launch");
}

void cuda_matadd_channel_bias_backward(const float *grad, float *grad_a, float *grad_bias, size_t n, size_t channels, size_t elements_per_channel) {

    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(matadd_channel_bias_kernel_backward);
    const unsigned int blocks = block_counting(n, blocks_limit);
    matadd_channel_bias_kernel_backward<<<blocks, BLOCK_SIZE>>>(grad_a, grad_bias, grad, n, channels, elements_per_channel);
    check(cudaGetLastError(), "matadd_channel_bias_kernel_backward launch");
}
