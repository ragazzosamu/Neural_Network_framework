#include "cuda/im2col.hpp"
#include "utils.cuh"
#include <cstdint>

// The geometry is passed to the kernels by value: a struct of plain numbers
// is copied to the GPU together with the other launch arguments.

// Forward: one thread per element of the column matrix (grid-stride loop).
// Element i is (batch, row, patch), with row = (channel, kernel_y, kernel_x)
// and patch = (output_y, output_x), as in the CPU kernel. Consecutive threads
// have consecutive output_x, so they write consecutive elements of the column
// matrix and read image pixels `stride` apart.
static __global__ void im2col_kernel(const float *input, float *output, Im2ColGeometry g, size_t n) {
    const size_t patches = g.output_height * g.output_width;
    const size_t values_per_patch = g.channels * g.kernel_height * g.kernel_width;

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        const size_t patch = i % patches;
        const size_t row = (i / patches) % values_per_patch;
        const size_t batch = i / (patches * values_per_patch);

        const size_t output_x = patch % g.output_width;
        const size_t output_y = patch / g.output_width;
        const size_t kernel_x = row % g.kernel_width;
        const size_t kernel_y = (row / g.kernel_width) % g.kernel_height;
        const size_t channel = row / (g.kernel_width * g.kernel_height);

        // Signed: with padding the position can be negative.
        const std::int64_t input_y = static_cast<std::int64_t>(output_y * g.stride + kernel_y * g.dilation) - static_cast<std::int64_t>(g.padding);
        const std::int64_t input_x = static_cast<std::int64_t>(output_x * g.stride + kernel_x * g.dilation) - static_cast<std::int64_t>(g.padding);

        float value = 0.0f; // zero padding
        if (input_y >= 0 && input_y < static_cast<std::int64_t>(g.input_height) && input_x >= 0 && input_x < static_cast<std::int64_t>(g.input_width)) {
            value = input[((batch * g.channels + channel) * g.input_height + static_cast<size_t>(input_y)) * g.input_width + static_cast<size_t>(input_x)];
        }
        output[i] = value;
    }
}

// Backward: one thread per pixel of the image (gather). Different elements of
// the column matrix come from the same pixel (the patches overlap), so a thread
// per column element would need atomics. Here every pixel has one thread,
// which finds all the (kernel_y, kernel_x, output_y, output_x) that read it,
// sums their gradients in a register and writes once.
static __global__ void im2col_backward_kernel(const float *grad, float *input_grad, Im2ColGeometry g, size_t n) {
    const size_t patches = g.output_height * g.output_width;
    const size_t values_per_patch = g.channels * g.kernel_height * g.kernel_width;
    const std::int64_t S = static_cast<std::int64_t>(g.stride);

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += grid_stride) {
        const std::int64_t x = static_cast<std::int64_t>(i % g.input_width);
        const std::int64_t y = static_cast<std::int64_t>((i / g.input_width) % g.input_height);
        const size_t channel = (i / (g.input_width * g.input_height)) % g.channels;
        const size_t batch = i / (g.input_width * g.input_height * g.channels);

        float sum = 0.0f;
        for (size_t kernel_y = 0; kernel_y < g.kernel_height; ++kernel_y) {
            // In the forward: input_y = output_y * stride + kernel_y * dilation - padding.
            // Solved for output_y: it must be an integer inside the output.
            const std::int64_t ty = y + static_cast<std::int64_t>(g.padding) - static_cast<std::int64_t>(kernel_y * g.dilation);
            if (ty < 0 || ty % S != 0 || ty / S >= static_cast<std::int64_t>(g.output_height)) {
                continue;
            }
            const size_t output_y = static_cast<size_t>(ty / S);

            for (size_t kernel_x = 0; kernel_x < g.kernel_width; ++kernel_x) {
                const std::int64_t tx = x + static_cast<std::int64_t>(g.padding) - static_cast<std::int64_t>(kernel_x * g.dilation);
                if (tx < 0 || tx % S != 0 || tx / S >= static_cast<std::int64_t>(g.output_width)) {
                    continue;
                }
                const size_t output_x = static_cast<size_t>(tx / S);

                const size_t row = (channel * g.kernel_height + kernel_y) * g.kernel_width + kernel_x;
                sum += grad[(batch * values_per_patch + row) * patches + output_y * g.output_width + output_x];
            }
        }
        input_grad[i] += sum;
    }
}

void cuda_im2col(const float *input, float *output, const Im2ColGeometry &geometry) {
    const size_t n = geometry.batch_size * geometry.channels * geometry.kernel_height * geometry.kernel_width * geometry.output_height *
                     geometry.output_width;
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(im2col_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    im2col_kernel<<<blocks, BLOCK_SIZE>>>(input, output, geometry, n);
    check(cudaGetLastError(), "im2col_kernel launch");
}

void cuda_im2col_backward(const float *grad, float *input_grad, const Im2ColGeometry &geometry) {
    const size_t n = geometry.batch_size * geometry.channels * geometry.input_height * geometry.input_width;
    if (n == 0) {
        return;
    }

    static const unsigned int blocks_limit = max_blocks(im2col_backward_kernel);
    const unsigned int blocks = block_counting(n, blocks_limit);
    im2col_backward_kernel<<<blocks, BLOCK_SIZE>>>(grad, input_grad, geometry, n);
    check(cudaGetLastError(), "im2col_backward_kernel launch");
}
