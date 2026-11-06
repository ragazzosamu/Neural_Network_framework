#include "cpu/im2col.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>

// The same loop is used in both directions:
// - forward (is_backward == false): output[column] = input_data[image];
// - backward (is_backward == true): input_grad[image] += grad_data[column].
// `image_strides` are the strides of the image-side buffer actually accessed
// (input_data in forward, input_grad in backward).
static void im2col_loops(bool is_backward, const float *input_data, float *output_data, const float *grad_data, float *input_grad,
                         const std::vector<size_t> &image_strides, const Im2ColGeometry &g) {
    const size_t patches_number = g.output_height * g.output_width;
    const size_t values_per_patch = g.channels * g.kernel_height * g.kernel_width;

    // Signed copies of the sizes used in the valid-range formulas below: those
    // formulas involve negative offsets, and mixing them with size_t would turn
    // the arithmetic unsigned.
    const std::int64_t S = static_cast<std::int64_t>(g.stride);
    const std::int64_t W = static_cast<std::int64_t>(g.input_width);
    const std::int64_t H = static_cast<std::int64_t>(g.input_height);
    const std::int64_t OW = static_cast<std::int64_t>(g.output_width);

    for (size_t batch = 0; batch < g.batch_size; ++batch) {
        const size_t batch_offset = batch * image_strides[0];

        // Loop order: channel -> kernel_y -> kernel_x -> output_y -> output_x.
        // It fixes one relative kernel value, visits every patch, and completes
        // one row of [kernel_value, patch] at a time.
        //
        // The alternative order
        // output_y -> output_x -> channel -> kernel_y -> kernel_x
        // copies one complete patch at a time. It produces the same matrix, but
        // this order makes patch_index consecutive within one matrix row.
        for (size_t channel = 0; channel < g.channels; ++channel) {
            const size_t channel_offset = batch_offset + channel * image_strides[1];

            for (size_t kernel_y = 0; kernel_y < g.kernel_height; ++kernel_y) {
                for (size_t kernel_x = 0; kernel_x < g.kernel_width; ++kernel_x) {
                    const size_t output_row_index = (channel * g.kernel_height + kernel_y) * g.kernel_width + kernel_x;

                    // For a fixed kernel element, the input position seen from each output
                    // position is:
                    //   input_y = output_y * stride + off_y
                    //   input_x = output_x * stride + off_x
                    // The offsets depend only on (kernel_y, kernel_x), so they are computed
                    // once here instead of once per output element. They are signed
                    // because padding can make them negative.
                    const std::int64_t off_y = static_cast<std::int64_t>(kernel_y * g.dilation) - static_cast<std::int64_t>(g.padding);
                    const std::int64_t off_x = static_cast<std::int64_t>(kernel_x * g.dilation) - static_cast<std::int64_t>(g.padding);

                    // Valid range [start, end) of output_x: the positions whose
                    // input_x falls inside the image (0 <= input_x <= W - 1). Everything
                    // before start and from end on reads the zero padding.

                    // Lower bound: input_x >= 0  ->  output_x >= -off_x / S.
                    // start is the FIRST output_x satisfying it, so the division is
                    // rounded up.
                    // If off_x >= 0, even output_x = 0 is already inside the image.
                    std::int64_t start = off_x >= 0 ? 0 : (-off_x + S - 1) / S;

                    // Upper bound: input_x <= W - 1  ->  output_x <= (W - 1 - off_x) / S.
                    // The LAST valid output_x is wanted, so the integer division (rounding
                    // down) is correct; + 1 turns it into the exclusive end used by
                    // `output_x < end`. The `< 0` case (empty range) is handled explicitly
                    // because integer division rounds a negative result towards zero.
                    std::int64_t end = (W - 1 - off_x) < 0 ? 0 : (W - 1 - off_x) / S + 1;
                    // The formulas only look at the image edges, not at the length of the
                    // output row: clamp end to it, and keep start <= end so an
                    // empty range stays empty.
                    end = std::min(end, OW);
                    start = std::min(start, end);

                    for (size_t output_y = 0; output_y < g.output_height; ++output_y) {
                        const std::int64_t input_y = static_cast<std::int64_t>(output_y) * S + off_y;
                        const size_t row_output_offset =
                            batch * values_per_patch * patches_number + output_row_index * patches_number + output_y * g.output_width;

                        // Whole segment in the top/bottom padding: the output is already zero
                        // and the padding receives no gradient.
                        if (input_y < 0 || input_y >= H) {
                            continue;
                        }

                        const size_t row_input_offset = channel_offset + static_cast<size_t>(input_y) * image_strides[2];

                        if (is_backward) {
                            for (std::int64_t output_x = start; output_x < end; ++output_x) {
                                input_grad[row_input_offset + (output_x * S + off_x) * image_strides[3]] += grad_data[row_output_offset + output_x];
                            }
                        } else if (S == 1 && image_strides[3] == 1) {
                            // For a fixed kernel element, consecutive patches along a row
                            // (output_x, output_x + 1, ...) see image pixels that are `stride`
                            // columns apart. With stride 1 (and a contiguous image row) those
                            // pixels are consecutive in memory, just like their destination
                            // in the column matrix, so the whole valid part [start, end) is a
                            // single block copy: output_x = start maps to input_x = start + off_x.
                            std::memcpy(output_data + row_output_offset + start, input_data + row_input_offset + start + off_x,
                                        static_cast<size_t>(end - start) * sizeof(float)); // output_x = start -> input_x = start + off_x
                        } else {
                            // Stride > 1: elements are not consecutive, but there is no padding check.
                            for (std::int64_t output_x = start; output_x < end; ++output_x) {
                                output_data[row_output_offset + output_x] = input_data[row_input_offset + (output_x * S + off_x) * image_strides[3]];
                            }
                        }
                    }
                }
            }
        }
    }
}

void cpu_im2col(const float *input, const std::vector<size_t> &input_strides, float *output, const Im2ColGeometry &geometry) {
    im2col_loops(false, input, output, nullptr, nullptr, input_strides, geometry);
}

void cpu_im2col_backward(const float *grad, float *input_grad, const std::vector<size_t> &input_grad_strides, const Im2ColGeometry &geometry) {
    im2col_loops(true, nullptr, nullptr, grad, input_grad, input_grad_strides, geometry);
}
