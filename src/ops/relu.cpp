#include "ops/relu.hpp"
#include "cpu/relu.hpp"
#include "cuda/relu.hpp"
#include <stdexcept>

// Computes C = relu(A) = max(0, A), element-wise.
std::shared_ptr<Tensor> ReluOp::forward() {
    if (o_inputs.size() != 1) {
        throw std::invalid_argument("The number of inputs must be 1");
    }

    const auto &input = o_inputs[0];

    // Guard against a null operand before dereferencing it below.
    if (input == nullptr) {
        throw std::invalid_argument("Input tensor must not be null");
    }

    // The output lives on the same device as the input.
    Tensor output(input->shape(), true, input->device());

    if (input->device() == Device::CUDA) {
        // The kernel walks the buffer with a flat index, which matches the
        // logical order only for a contiguous tensor.
        if (!input->is_contiguous()) {
            throw std::runtime_error("ReluOp: non-contiguous inputs are not supported on CUDA yet");
        }
        cuda_relu(input->data(), output.data(), input->size());
    } else {
        cpu_relu(input->data(), output.data(), input->size());
    }

    if (input->requires_grad()) {
        output.set_requires_grad(true);
        output.set_operation(shared_from_this());
    }
    return std::make_shared<Tensor>(std::move(output));
}

// Backward pass for C = relu(A): the derivative of relu is 1 where the input
// was positive and 0 elsewhere, so the incoming gradient is passed straight
// through to A wherever A was positive, and blocked (contributes nothing)
// wherever A was zero or negative.
void ReluOp::backward(std::shared_ptr<Tensor> grad) const {
    // Guard against a null gradient before dereferencing it below.
    if (grad == nullptr) {
        throw std::invalid_argument("Gradient tensor must not be null");
    }

    if (o_inputs.size() != 1) {
        throw std::invalid_argument("The number of inputs must be 1");
    }

    const auto &input = o_inputs[0];

    // Guard against a null operand before dereferencing it below.
    if (input == nullptr) {
        throw std::invalid_argument("Input tensor must not be null");
    }

    if (grad->device() != input->device()) {
        throw std::invalid_argument("Gradient and input tensors are on different devices");
    }

    // The gradient is created on the device of the input.
    if (input->get_grad() == nullptr) {
        input->set_grad(std::make_shared<Tensor>(input->shape(), true, input->device()));
    }

    if (input->device() == Device::CUDA) {
        if (!input->is_contiguous() || !grad->is_contiguous() || !input->get_grad()->is_contiguous()) {
            throw std::runtime_error("ReluOp: non-contiguous tensors are not supported on CUDA yet");
        }
        cuda_relu_backward(input->data(), grad->data(), input->get_grad()->data(), input->size());
    } else {
        cpu_relu_backward(input->data(), grad->data(), input->get_grad()->data(), input->size());
    }
}