#pragma once
#include <cstddef>
#include <vector>

// CPU kernels of im2ColOp. Implemented in src/cpu/im2col.cpp.

/**
 * @brief Sizes of an im2col transformation: the image [batch, channels,
 *        input_height, input_width] becomes the column matrix
 *        [batch, channels * kernel_height * kernel_width, output_height * output_width].
 *        The op validates them and computes output_height / output_width.
 */
struct Im2ColGeometry {
    size_t batch_size;
    size_t channels;
    size_t input_height;
    size_t input_width;
    size_t kernel_height;
    size_t kernel_width;
    size_t padding;
    size_t stride;
    size_t dilation;
    size_t output_height;
    size_t output_width;
};

/**
 * @brief Copies every patch of the image into the column matrix. Positions
 *        that fall in the zero padding are not written: output must be
 *        zero-initialized (as a new Tensor is).
 *
 * @param input         The image. It may be a non-contiguous view.
 * @param input_strides Strides of input (4 entries).
 * @param output        Contiguous column matrix.
 */
void cpu_im2col(const float *input, const std::vector<size_t> &input_strides, float *output, const Im2ColGeometry &geometry);

/**
 * @brief Backward of cpu_im2col(): adds every element of the column-matrix
 *        gradient back to the image position it was copied from. The padding
 *        receives no gradient.
 *
 * @param grad               Contiguous gradient of the column matrix.
 * @param input_grad         Gradient of the image (accumulated).
 * @param input_grad_strides Strides of input_grad (4 entries).
 */
void cpu_im2col_backward(const float *grad, float *input_grad, const std::vector<size_t> &input_grad_strides, const Im2ColGeometry &geometry);
