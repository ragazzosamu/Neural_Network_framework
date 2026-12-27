#include "cpu/matadd.hpp"

// Given a flat output index `i` and the output's shape, decomposes `i` back
// into per-dimension coordinates (row-major, starting from the last
// dimension) and uses them, together with each tensor's broadcast strides,
// to compute the corresponding memory offset in A and B.
static void broadcast_offsets(size_t i, const std::vector<size_t> &outShape, const std::vector<size_t> &stridesA, const std::vector<size_t> &stridesB,
                              size_t &offsetA, size_t &offsetB) {
    size_t maxRank = outShape.size();
    size_t temp = i;
    offsetA = 0;
    offsetB = 0;

    for (size_t d = 0; d < maxRank; ++d) {
        size_t coord = temp % outShape[maxRank - d - 1];
        temp = temp / outShape[maxRank - d - 1];

        offsetA += coord * stridesA[maxRank - d - 1];
        offsetB += coord * stridesB[maxRank - d - 1];
    }
}

void cpu_matadd(const float *a, const float *b, float *out, size_t n) {
    // Both operands have the exact same shape, so they can be walked with a
    // single flat index, without going through the offset machinery.
    for (size_t i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

void cpu_matadd_row_bias(const float *a, const float *bias, float *out, size_t rows, size_t cols) {
    // Z + b: the same bias row is added to each of the rows (= batch size) of A.
    for (size_t i = 0; i < rows; ++i) {

        size_t row_offset = i * cols;
        for (size_t j = 0; j < cols; ++j) {
            out[row_offset + j] = a[row_offset + j] + bias[j];
        }
    }
}

void cpu_matadd_channel_bias(const float *a, const float *bias, float *out, size_t batch, size_t channels, size_t positions) {
    // Each (batch, channel) row of `positions` elements gets the same constant
    // bias[channel]: the bias depends on the channel (i), not on the position
    // inside the row (j).
    for (size_t b = 0; b < batch; ++b) {

        size_t batch_offset = b * channels * positions;
        for (size_t i = 0; i < channels; ++i) {

            size_t row_offset = batch_offset + i * positions;
            for (size_t j = 0; j < positions; ++j) {

                out[row_offset + j] = a[row_offset + j] + bias[i];
            }
        }
    }
}

void cpu_matadd_broadcast(const float *a, const float *b, float *out, const std::vector<size_t> &out_shape, const std::vector<size_t> &strides_a,
                          const std::vector<size_t> &strides_b) {
    size_t output_size = 1;
    for (size_t dim : out_shape) {
        output_size *= dim;
    }

    // At least one axis is being broadcast, so A and B each need their own
    // (possibly repeated) offset for every output element.
    for (size_t i = 0; i < output_size; ++i) {
        size_t offsetA, offsetB;
        broadcast_offsets(i, out_shape, strides_a, strides_b, offsetA, offsetB);

        out[i] = a[offsetA] + b[offsetB];
    }
}

void cpu_matadd_backward(const float *grad, float *grad_a, float *grad_b, size_t n) {
    // Same shape: every element of A and B contributed to exactly one output
    // element, so both receive grad unchanged.
    for (size_t i = 0; i < n; ++i) {
        grad_a[i] += grad[i];
        grad_b[i] += grad[i];
    }
}

void cpu_matadd_row_bias_backward(const float *grad, float *grad_a, float *grad_bias, size_t rows, size_t cols) {
    //   dA = grad (same shape as the output).
    //   dB[column] = sum of grad over all the rows of that column, since
    //   bias[column] was added to every row in forward().
    for (size_t i = 0; i < rows; ++i) {

        size_t row_offset = i * cols;
        for (size_t j = 0; j < cols; ++j) {
            grad_a[row_offset + j] += grad[row_offset + j];
            grad_bias[j] += grad[row_offset + j];
        }
    }
}

void cpu_matadd_channel_bias_backward(const float *grad, float *grad_a, float *grad_bias, size_t batch, size_t channels, size_t positions) {
    //   dA = grad (same shape as the output).
    //   dB[channel] = sum of grad over every element of every (batch, channel)
    //   row with that channel: in forward() bias[channel] was added to all the
    //   positions of that row, in every batch, so its gradient collects all of
    //   those contributions.
    for (size_t b = 0; b < batch; ++b) {

        size_t batch_offset = b * channels * positions;
        for (size_t i = 0; i < channels; ++i) {

            size_t row_offset = batch_offset + i * positions;
            float sum = 0.0f;
            for (size_t j = 0; j < positions; ++j) {
                grad_a[row_offset + j] += grad[row_offset + j];
                sum += grad[row_offset + j];
            }
            grad_bias[i] += sum;
        }
    }
}

void cpu_matadd_broadcast_backward(const float *grad, float *grad_a, float *grad_b, const std::vector<size_t> &grad_shape,
                                   const std::vector<size_t> &strides_grad_a, const std::vector<size_t> &strides_grad_b) {
    size_t grad_size = 1;
    for (size_t dim : grad_shape) {
        grad_size *= dim;
    }

    for (size_t i = 0; i < grad_size; ++i) {
        size_t offsetA, offsetB;
        broadcast_offsets(i, grad_shape, strides_grad_a, strides_grad_b, offsetA, offsetB);

        // Route (and, on broadcast axes, sum) the gradient back to A and B.
        grad_a[offsetA] += grad[i];
        grad_b[offsetB] += grad[i];
    }
}
