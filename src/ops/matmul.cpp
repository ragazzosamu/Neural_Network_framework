#include "ops/matmul.hpp"
#include "cpu/matmul.hpp"
#include "cuda/matmul.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>

// Computes C = A @ B with NumPy-style broadcasting on all dimensions
// except the last two (which are treated as the actual matrix rows/columns).
std::shared_ptr<Tensor> MatMulOp::forward() {
    if (o_inputs.size() != 2) {
        throw std::invalid_argument("The number of inputs must be 2");
    }

    const auto &tensorA = o_inputs[0];
    const auto &tensorB = o_inputs[1];

    if (tensorA == nullptr || tensorB == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    if (tensorA->device() != tensorB->device()) {
        throw std::invalid_argument("Input tensors are on different devices");
    }

    std::vector<size_t> shapeA = tensorA->shape();
    std::vector<size_t> shapeB = tensorB->shape();

    // Fast paths for contiguous matrices (OpenBLAS when available, see
    // cpu/matmul.hpp). Zero-sized matrices are left to the generic path below,
    // which rejects them with std::invalid_argument (cblas_sgemm would
    // silently accept them).
    const bool contiguous = tensorA->is_contiguous() && tensorB->is_contiguous();
    const bool contiguous_2d = contiguous && shapeA.size() == 2 && shapeB.size() == 2 && shapeA[1] == shapeB[0] && shapeA[0] != 0 && shapeB[1] != 0;
    const bool contiguous_batched =
        contiguous && shapeA.size() == 2 && shapeB.size() == 3 && shapeA[1] == shapeB[1] && shapeA[0] != 0 && shapeB[2] != 0;

    if (tensorA->device() == Device::CUDA) {
        // On the GPU only the two contiguous cases used by Linear and Conv2D
        // are implemented; the general broadcast path is CPU only for now.
        if (contiguous_2d) {
            // [M, K] @ [K, N]: a batch of one, so the batch strides are not used.
            Tensor output(std::vector<size_t>{shapeA[0], shapeB[1]}, true, Device::CUDA);
            cuda_matmul(tensorA->data(), tensorB->data(), output.data(), 0, 0, shapeA[1], shapeB[1], shapeA[0], 1);

            if (tensorA->requires_grad() || tensorB->requires_grad()) {
                output.set_requires_grad(true);
                output.set_operation(shared_from_this());
            }
            return std::make_shared<Tensor>(std::move(output));
        }

        if (contiguous_batched) {
            // Conv2D: [M, K] @ [batch, K, N]. A is shared by the whole batch
            // (batch stride 0), every matrix of B has K * N floats.
            const size_t batch_size = shapeB[0];
            const size_t rows = shapeA[0];
            const size_t inner = shapeA[1];
            const size_t columns = shapeB[2];
            Tensor output(std::vector<size_t>{batch_size, rows, columns}, true, Device::CUDA);
            cuda_matmul(tensorA->data(), tensorB->data(), output.data(), 0, inner * columns, inner, columns, rows, batch_size);

            if (tensorA->requires_grad() || tensorB->requires_grad()) {
                output.set_requires_grad(true);
                output.set_operation(shared_from_this());
            }
            return std::make_shared<Tensor>(std::move(output));
        }

        throw std::runtime_error("MatMulOp: only contiguous [M, K] @ [K, N] and [M, K] @ [batch, K, N] are supported on CUDA yet");
    }

    if (contiguous_batched) {
        const size_t batch_size = shapeB[0];
        const size_t rows = shapeA[0];
        const size_t inner = shapeA[1];
        const size_t columns = shapeB[2];
        Tensor output(std::vector<size_t>{batch_size, rows, columns});

        cpu_matmul_batched(tensorA->data(), tensorB->data(), output.data(), batch_size, rows, columns, inner);

        if (tensorA->requires_grad() || tensorB->requires_grad()) {
            output.set_requires_grad(true);
            output.set_operation(shared_from_this());
        }

        return std::make_shared<Tensor>(std::move(output));
    }

    if (contiguous_2d) {
        Tensor output(std::vector<size_t>{shapeA[0], shapeB[1]});

        cpu_matmul(tensorA->data(), tensorB->data(), output.data(), shapeA[0], shapeB[1], shapeA[1]);

        if (tensorA->requires_grad() || tensorB->requires_grad()) {
            output.set_requires_grad(true);
            output.set_operation(shared_from_this());
        }

        return std::make_shared<Tensor>(std::move(output));
    }

    size_t maxRank = std::max(shapeA.size(), shapeB.size());

    // Matrix multiplication needs at least a row and a column dimension on each
    // side. Without this check, maxRank < 2 would make `maxRank - 2` underflow
    // (size_t is unsigned) and cause out-of-bounds accesses further down.
    if (maxRank < 2) {
        throw std::invalid_argument("Both tensors must have at least 2 dimensions to be multiplied");
    }

    // Pad the shorter shape with leading 1s so both tensors have the same rank
    // (this is what makes the broadcasting rules below simple to apply).
    shapeA.insert(shapeA.begin(), maxRank - shapeA.size(), 1);
    shapeB.insert(shapeB.begin(), maxRank - shapeB.size(), 1);

    std::vector<size_t> shapeOutput(maxRank);
    if (shapeA[maxRank - 1] != shapeB[maxRank - 2]) {
        throw std::invalid_argument("The two shapes are not compatible for moltiplication");
    }
    // Last two dims follow standard matrix-multiplication rules: (n x m) @ (m x p) = (n x p).
    shapeOutput[maxRank - 1] = shapeB[maxRank - 1];
    shapeOutput[maxRank - 2] = shapeA[maxRank - 2];

    // All the other (batch) dimensions follow standard broadcasting: equal, or one of them is 1.
    for (size_t i = 0; i < maxRank - 2; ++i) {
        if (shapeA[i] != shapeB[i] && shapeA[i] != 1 && shapeB[i] != 1) {
            throw std::invalid_argument("The two shapes are not compatible for broadcasting");
        }
        shapeOutput[i] = std::max(shapeA[i], shapeB[i]);
    }

    // A zero-sized row/column dimension would make the number of batches
    // (computed by dividing by rows * columns) undefined behaviour instead of
    // just an empty result.
    if (shapeOutput[maxRank - 2] == 0 || shapeOutput[maxRank - 1] == 0) {
        throw std::invalid_argument("Matrix dimensions must be non-zero");
    }

    Tensor output(shapeOutput);

    // Broadcast-adjusted strides (batch dimensions with size 1 get stride 0, so that
    // iterating over them always points back to the same, single, slice of the tensor).
    std::vector<size_t> stridesA = broadcast_strides(tensorA->strides(), shapeA, maxRank);
    std::vector<size_t> stridesB = broadcast_strides(tensorB->strides(), shapeB, maxRank);
    std::vector<size_t> stridesOutput = broadcast_strides(output.strides(), shapeOutput, maxRank);

    cpu_matmul_broadcast(tensorA->data(), tensorB->data(), output.data(), shapeOutput, shapeA[maxRank - 1], stridesA, stridesB, stridesOutput);

    if (tensorA->requires_grad() || tensorB->requires_grad()) {
        output.set_requires_grad(true);
        output.set_operation(shared_from_this());
    }

    return std::make_shared<Tensor>(std::move(output));
}

// Backward pass for C = A @ B: given dC (grad), accumulates dA and dB into
// A's and B's gradient tensors.
void MatMulOp::backward(std::shared_ptr<Tensor> grad) const {

    if (grad == nullptr) {
        throw std::invalid_argument("Gradient tensor must not be null");
    }

    if (o_inputs.size() != 2) {
        throw std::invalid_argument("The number of inputs must be 2");
    }

    const auto &tensorA = o_inputs[0];
    const auto &tensorB = o_inputs[1];

    if (tensorA == nullptr || tensorB == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    if (grad->device() != tensorA->device() || tensorA->device() != tensorB->device()) {
        throw std::invalid_argument("Gradient and input tensors are on different devices");
    }

    // The gradients are created on the device of their tensor, so that on
    // CUDA the kernels accumulate into GPU buffers.
    std::vector<size_t> shapeA = tensorA->shape();
    if (tensorA->get_grad() == nullptr) {
        tensorA->set_grad(std::make_shared<Tensor>(shapeA, true, tensorA->device()));
    }
    std::vector<size_t> shapeB = tensorB->shape();
    if (tensorB->get_grad() == nullptr) {
        tensorB->set_grad(std::make_shared<Tensor>(shapeB, true, tensorB->device()));
    }

    const auto &shapeGrad = grad->shape();
    // As in forward(), zero-sized matrices fall through to the generic path,
    // which rejects them.
    const bool contiguous = tensorA->is_contiguous() && tensorB->is_contiguous() && grad->is_contiguous();
    const bool contiguous_batched = contiguous && shapeA.size() == 2 && shapeB.size() == 3 && shapeGrad.size() == 3 && shapeA[1] == shapeB[1] &&
                                    shapeGrad[1] != 0 && shapeGrad[2] != 0 && shapeGrad[0] == shapeB[0] && shapeGrad[1] == shapeA[0] &&
                                    shapeGrad[2] == shapeB[2];
    const bool contiguous_2d = contiguous && shapeA.size() == 2 && shapeB.size() == 2 && shapeGrad.size() == 2 && shapeA[1] == shapeB[0] &&
                               shapeGrad[0] == shapeA[0] && shapeGrad[1] == shapeB[1] && shapeGrad[0] != 0 && shapeGrad[1] != 0;

    if (tensorA->device() == Device::CUDA) {
        // Same two cases as the CUDA branch of forward(). cuda_matmul_backward
        // launches the kernel twice (grad_A, then grad_B); for Conv2D the
        // shared A gets the sum of the gradients of the whole batch.
        if (contiguous_2d) {
            cuda_matmul_backward(tensorA->data(), tensorB->data(), tensorA->get_grad()->data(), tensorB->get_grad()->data(), grad->data(), 0, 0,
                                 shapeA[1], shapeB[1], shapeA[0], 1);
            return;
        }

        if (contiguous_batched) {
            const size_t inner = shapeA[1];
            const size_t columns = shapeB[2];
            cuda_matmul_backward(tensorA->data(), tensorB->data(), tensorA->get_grad()->data(), tensorB->get_grad()->data(), grad->data(), 0,
                                 inner * columns, inner, columns, shapeA[0], shapeB[0]);
            return;
        }

        throw std::runtime_error("MatMulOp: only contiguous [M, K] @ [K, N] and [M, K] @ [batch, K, N] are supported on CUDA yet");
    }

    if (contiguous_batched) {
        cpu_matmul_batched_backward(tensorA->data(), tensorB->data(), grad->data(), tensorA->get_grad()->data(), tensorB->get_grad()->data(),
                                    shapeB[0], shapeA[0], shapeB[2], shapeA[1]);
        return;
    }

    if (contiguous_2d) {
        cpu_matmul_backward(tensorA->data(), tensorB->data(), grad->data(), tensorA->get_grad()->data(), tensorB->get_grad()->data(), shapeA[0],
                            shapeB[1], shapeA[1]);
        return;
    }

    size_t maxRank = std::max(shapeA.size(), shapeB.size());

    // Same reasoning as in forward(): with maxRank < 2, `maxRank - 2` would
    // underflow (size_t is unsigned) and cause out-of-bounds accesses below.
    if (maxRank < 2) {
        throw std::invalid_argument("Both tensors must have at least 2 dimensions");
    }

    shapeA.insert(shapeA.begin(), maxRank - shapeA.size(), 1);
    shapeB.insert(shapeB.begin(), maxRank - shapeB.size(), 1);

    // A zero-sized row/column dimension would make the number of batches
    // undefined behaviour instead of just an empty result.
    if (shapeGrad[maxRank - 2] == 0 || shapeGrad[maxRank - 1] == 0) {
        throw std::invalid_argument("Gradient matrix dimensions must be non-zero");
    }

    // Broadcast-adjusted strides, used to find each batch's offset.
    std::vector<size_t> stridesA = broadcast_strides(tensorA->strides(), shapeA, maxRank);
    std::vector<size_t> stridesB = broadcast_strides(tensorB->strides(), shapeB, maxRank);
    std::vector<size_t> stridesgrad = broadcast_strides(grad->strides(), shapeGrad, maxRank);

    // A and B are read through their own strides (they may be non-contiguous
    // views), but dA and dB are separate tensors with their own (normally
    // contiguous) layout, so they must be written through *their* strides.
    std::vector<size_t> stridesGradA = broadcast_strides(tensorA->get_grad()->strides(), shapeA, maxRank);
    std::vector<size_t> stridesGradB = broadcast_strides(tensorB->get_grad()->strides(), shapeB, maxRank);

    cpu_matmul_broadcast_backward(tensorA->data(), tensorB->data(), grad->data(), tensorA->get_grad()->data(), tensorB->get_grad()->data(), shapeGrad,
                                  shapeB[maxRank - 2], stridesA, stridesB, stridesgrad, stridesGradA, stridesGradB);
}

// ---------- Private Helper ----------

// Pads `strides` on the left with 0s up to `maxRank`, then zeroes out the stride of
// every axis where `shape` is 1 (broadcast axis), so that iterating along a broadcast
// axis always re-reads the same element.
std::vector<size_t> MatMulOp::broadcast_strides(const std::vector<size_t> &strides, const std::vector<size_t> &shape, size_t maxRank) {
    std::vector<size_t> result = strides;
    result.insert(result.begin(), maxRank - result.size(), 0);

    for (size_t d = 0; d < maxRank; ++d) {
        if (shape[d] == 1)
            result[d] = 0;
    }

    return result;
}
