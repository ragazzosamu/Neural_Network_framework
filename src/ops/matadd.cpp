#include "ops/matadd.hpp"
#include "cpu/matadd.hpp"
#include "cuda/matadd.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>

// Computes C = A + B element-wise, with NumPy-style broadcasting on every
// dimension (unlike MatMulOp, there's no "special" last-two-dimensions
// treatment here: every axis is broadcast the same way).
std::shared_ptr<Tensor> MatAddOp::forward() {
    if (o_inputs.size() != 2) {
        throw std::invalid_argument("The number of inputs must be 2");
    }

    const auto &tensorA = o_inputs[0];
    const auto &tensorB = o_inputs[1];

    // Guard against null operands before dereferencing them below.
    if (tensorA == nullptr || tensorB == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    if (tensorA->device() != tensorB->device()) {
        throw std::invalid_argument("Input tensors are on different devices");
    }

    std::vector<size_t> shapeA = tensorA->shape();
    std::vector<size_t> shapeB = tensorB->shape();

    size_t maxRank = std::max(shapeA.size(), shapeB.size());

    // Pad the shorter shape with leading 1s so both tensors have the same rank
    // (this is what makes the broadcasting rules below simple to apply).
    shapeA.insert(shapeA.begin(), maxRank - shapeA.size(), 1);
    shapeB.insert(shapeB.begin(), maxRank - shapeB.size(), 1);

    // Every dimension follows standard broadcasting rules: equal, or one of the
    // two is 1. The output takes the larger of the two sizes on each axis.
    std::vector<size_t> shapeOutput(maxRank);
    for (size_t i = 0; i < maxRank; ++i) {
        if (shapeA[i] != shapeB[i] && shapeA[i] != 1 && shapeB[i] != 1) {
            throw std::invalid_argument("The two shapes are not compatible for broadcasting");
        }
        shapeOutput[i] = std::max(shapeA[i], shapeB[i]);
    }

    // The output lives on the same device as the inputs: on CUDA its buffer
    // must be a GPU address, since the kernels write into it.
    Tensor output(shapeOutput, true, tensorA->device());

    const float *dataA = tensorA->data();
    const float *dataB = tensorB->data();
    float *dataOutput = output.data();

    // The fast paths below walk the buffers with plain row-major indices
    // (i, or row * N + j), which is only valid for contiguous tensors: a
    // non-contiguous view (transpose()/permute()) must take the general path.
    const bool contiguous = tensorA->is_contiguous() && tensorB->is_contiguous();

    if (tensorA->device() == Device::CUDA) {
        // On the GPU only the three contiguous cases used by Linear and Conv2D
        // are implemented: the general broadcast path (and non-contiguous
        // inputs) would need the shapes and strides on the device.
        if (contiguous && shapeA == shapeB) {

            cuda_matadd(dataA, dataB, dataOutput, output.size());
        } else if (contiguous && is_row_bias(tensorA->shape(), tensorB->shape())) {
            // Linear bias: B = [1, O] is added to each of the R rows of A = [R, O]. -> R = Batch_size
            cuda_matadd_row_bias(dataA, dataB, dataOutput, output.size(), shapeB[1]);

        } else if (contiguous && is_channel_bias(tensorA->shape(), tensorB->shape())) {
            // Conv2D bias: A = [batch, C, P] (values), B = [C, 1] (bias).
            cuda_matadd_channel(dataA, dataB, dataOutput, output.size(), shapeA[1], shapeA[2]);

        } else {
            throw std::runtime_error("MatAddOp: broadcasting and non-contiguous inputs are not supported on CUDA yet");
        }

    } else {
        if (contiguous && shapeA == shapeB) {
            // Fast path: no broadcasting is actually needed (both operands already
            // have the exact same shape).
            cpu_matadd(dataA, dataB, dataOutput, output.size());
        } else if (contiguous && is_row_bias(tensorA->shape(), tensorB->shape())) {
            // Linear bias: B = [1, O] is added to each of the R rows of A = [R, O]. -> R = Batch_size
            cpu_matadd_row_bias(dataA, dataB, dataOutput, shapeA[0], shapeA[1]);

        } else if (contiguous && is_channel_bias(tensorA->shape(), tensorB->shape())) {
            // Conv2D bias: A = [batch, C, P] (values), B = [C, 1] (bias).
            cpu_matadd_channel_bias(dataA, dataB, dataOutput, shapeA[0], shapeA[1], shapeA[2]);

        } else {
            // General path: at least one axis is being broadcast.
            std::vector<size_t> stridesA = broadcast_strides(tensorA->strides(), shapeA, maxRank);
            std::vector<size_t> stridesB = broadcast_strides(tensorB->strides(), shapeB, maxRank);

            cpu_matadd_broadcast(dataA, dataB, dataOutput, shapeOutput, stridesA, stridesB);
        }
    }

    if (tensorA->requires_grad() || tensorB->requires_grad()) {
        output.set_requires_grad(true);
        output.set_operation(shared_from_this());
    }

    return std::make_shared<Tensor>(std::move(output));
}

// Backward pass for C = A + B: the local derivative of a sum with respect to
// each operand is 1, so the incoming gradient is simply routed to A and B
// unchanged, element by element — except that any axis A or B was broadcast
// over must be summed back over. Accumulating the same grad element into
// every broadcast position (via +=) is exactly what
// "collapses" that axis back down, which is the correct gradient for a
// broadcast sum.
void MatAddOp::backward(std::shared_ptr<Tensor> grad) const {
    // Guard against a null gradient before dereferencing it below.
    if (grad == nullptr) {
        throw std::invalid_argument("Gradient tensor must not be null");
    }

    if (o_inputs.size() != 2) {
        throw std::invalid_argument("The number of inputs must be 2");
    }

    const auto &tensorA = o_inputs[0];
    const auto &tensorB = o_inputs[1];

    // Guard against null operands before dereferencing them below.
    if (tensorA == nullptr || tensorB == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    // The gradients are created on the device of their tensor, so that on
    // CUDA the kernels below accumulate into GPU buffers.
    std::vector<size_t> shapeA = tensorA->shape();
    if (tensorA->get_grad() == nullptr) {
        tensorA->set_grad(std::make_shared<Tensor>(shapeA, true, tensorA->device()));
    }

    std::vector<size_t> shapeB = tensorB->shape();
    if (tensorB->get_grad() == nullptr) {
        tensorB->set_grad(std::make_shared<Tensor>(shapeB, true, tensorB->device()));
    }

    if (tensorA->get_grad()->device() != tensorB->get_grad()->device()) {
        throw std::invalid_argument("Grad tensors are on different devices");
    }

    const float *gradData = grad->data();
    float *gradA = tensorA->get_grad()->data();
    float *gradB = tensorB->get_grad()->data();
    const auto &gradShape = grad->shape();

    // Same layouts as in forward(): A = values, B = bias. The fast paths walk
    // grad, dA and dB with plain row-major indices, so those three buffers
    // must be contiguous (A and B don't need to be, since they are not read).
    const bool contiguous = grad->is_contiguous() && tensorA->get_grad()->is_contiguous() && tensorB->get_grad()->is_contiguous();

    if (tensorA->get_grad()->device() == Device::CUDA) {
        // Same three cases as the CUDA branch of forward(). The bias kernels
        // sum grad_bias with atomicAdd (see src/cuda/matadd.cu).
        if (contiguous && tensorA->shape() == tensorB->shape()) {
            cuda_matadd_backward(gradData, gradA, gradB, grad->size());

        } else if (contiguous && is_row_bias(tensorA->shape(), tensorB->shape())) {
            // Linear bias: A = [R, N] (values), B = [1, N] (bias).
            cuda_matadd_row_bias_backward(gradData, gradA, gradB, grad->size(), gradShape[1]);

        } else if (contiguous && is_channel_bias(tensorA->shape(), tensorB->shape())) {
            // Conv2D bias: A = [batch, C, P] (values), B = [C, 1] (bias).
            cuda_matadd_channel_bias_backward(gradData, gradA, gradB, grad->size(), gradShape[1], gradShape[2]);

        } else {
            throw std::runtime_error("MatAddOp: broadcasting and non-contiguous gradients are not supported on CUDA yet");
        }

    } else {

        if (contiguous && tensorA->shape() == tensorB->shape()) {
            cpu_matadd_backward(gradData, gradA, gradB, grad->size());

        } else if (contiguous && is_row_bias(tensorA->shape(), tensorB->shape())) {
            // Linear bias: A = [R, N] (values), B = [1, N] (bias).
            cpu_matadd_row_bias_backward(gradData, gradA, gradB, gradShape[0], gradShape[1]);

        } else if (contiguous && is_channel_bias(tensorA->shape(), tensorB->shape())) {
            // Conv2D bias: A = [batch, C, P] (values), B = [C, 1] (bias).
            cpu_matadd_channel_bias_backward(gradData, gradA, gradB, gradShape[0], gradShape[1], gradShape[2]);

        } else {
            // General path: at least one axis is being broadcast in an arbitrary way.
            size_t maxRank = std::max(shapeA.size(), shapeB.size());

            shapeA.insert(shapeA.begin(), maxRank - shapeA.size(), 1);
            shapeB.insert(shapeB.begin(), maxRank - shapeB.size(), 1);

            // Broadcast-adjusted strides: on a broadcast axis (size 1), the stride is
            // zeroed, so every position along that axis maps back to the same element
            // of A/B — this is what makes the += below accumulate (sum) the
            // gradient over that axis instead of overwriting it.
            //
            // The strides come from the gradient tensors (not from A and B): dA and dB
            // have their own (normally contiguous) layout, which differs from A's/B's
            // when A or B is a non-contiguous view.
            std::vector<size_t> stridesA = broadcast_strides(tensorA->get_grad()->strides(), shapeA, maxRank);
            std::vector<size_t> stridesB = broadcast_strides(tensorB->get_grad()->strides(), shapeB, maxRank);

            cpu_matadd_broadcast_backward(gradData, gradA, gradB, gradShape, stridesA, stridesB);
        }
    }
}

// ---------- Private Helper ----------

// A = [R, N] (values), B = [1, N] (bias).
bool MatAddOp::is_row_bias(const std::vector<size_t> &shapeA, const std::vector<size_t> &shapeB) {
    return shapeA.size() == 2 && shapeB.size() == 2 && shapeB[0] == 1 && shapeB[1] == shapeA[1];
}

// A = [batch, C, P] (values), B = [C, 1] (bias).
bool MatAddOp::is_channel_bias(const std::vector<size_t> &shapeA, const std::vector<size_t> &shapeB) {
    return shapeA.size() == 3 && shapeB.size() == 2 && shapeB[1] == 1 && shapeB[0] == shapeA[1];
}

// Pads `strides` on the left with 0s up to `maxRank`, then zeroes out the
// stride of every axis where `shape` is 1 (broadcast axis), so that iterating
// along a broadcast axis always re-reads/re-writes the same element.
std::vector<size_t> MatAddOp::broadcast_strides(const std::vector<size_t> &strides, const std::vector<size_t> &shape, size_t maxRank) {
    std::vector<size_t> result = strides;
    result.insert(result.begin(), maxRank - result.size(), 0);

    for (size_t d = 0; d < maxRank; ++d) {
        if (shape[d] == 1)
            result[d] = 0;
    }

    return result;
}
