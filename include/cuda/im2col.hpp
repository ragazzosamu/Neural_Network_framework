#pragma once
#include "cpu/im2col.hpp" // Im2ColGeometry: plain struct, shared with the CPU kernels
#include <cstddef>

// CUDA kernels of im2ColOp. Implemented in src/cuda/im2col.cu.
//
// The image is a contiguous [batch, channels, input_height, input_width] GPU
// buffer, the column matrix a contiguous
// [batch, channels * kernel_height * kernel_width, output_height * output_width]
// one (same layout as the CPU kernels). Every function throws
// std::runtime_error if a CUDA call fails.

/// @brief Copies every patch of the image into the column matrix. output is
///        overwritten: the positions in the zero padding are written as 0.
void cuda_im2col(const float *input, float *output, const Im2ColGeometry &geometry);

/**
 * @brief Backward of cuda_im2col(): adds to every pixel of input_grad the
 *        gradient of all the column-matrix elements that were copied from it.
 *        input_grad is accumulated, not overwritten; the padding receives no
 *        gradient.
 */
void cuda_im2col_backward(const float *grad, float *input_grad, const Im2ColGeometry &geometry);
