#include "ops/col2im.hpp"
#include "cpu/elementwise.hpp"
#include "cuda/elementwise.hpp"
#include <stdexcept>

col2ImOp::col2ImOp(std::vector<std::shared_ptr<Tensor>> inputs, size_t output_height, size_t output_width)
    : Operation(std::move(inputs)), output_height(output_height), output_width(output_width) {}

std::shared_ptr<Tensor> col2ImOp::forward() {
    if (o_inputs.size() != 1) {
        throw std::invalid_argument("Col2ImOp expects exactly one input");
    }
    if (output_height == 0 || output_width == 0) {
        throw std::invalid_argument("Col2ImOp output dimensions must be non-zero");
    }

    const auto &input = o_inputs[0];
    if (input == nullptr) {
        throw std::invalid_argument("Input tensor must not be null");
    }
    if (input->shape().size() != 3) {
        throw std::invalid_argument("Col2ImOp expects an input with shape [B, C_out, H_out * W_out]");
    }
    if (input->shape()[2] != output_height * output_width) {
        throw std::invalid_argument("Input shape does not match Col2ImOp output dimensions");
    }

    auto output = std::make_shared<Tensor>(std::vector<size_t>{input->shape()[0], input->shape()[1], output_height, output_width}, true,
                                           input->device());
    if (input->device() == Device::CUDA) {
        // The copy walks the buffer with a flat index: only valid for a contiguous input.
        if (!input->is_contiguous()) {
            throw std::runtime_error("Col2ImOp: non-contiguous inputs are not supported on CUDA yet");
        }
        cuda_copy(input->data(), output->data(), input->size());
    } else {
        cpu_copy(input->data(), output->data(), input->size());
    }

    if (input->requires_grad()) {
        output->set_requires_grad(true);
        output->set_operation(shared_from_this());
    }
    return output;
}

void col2ImOp::backward(std::shared_ptr<Tensor> grad) const {
    if (grad == nullptr) {
        throw std::invalid_argument("Gradient tensor must not be null");
    }
    if (o_inputs.size() != 1) {
        throw std::invalid_argument("Col2ImOp expects exactly one input");
    }

    const auto &input = o_inputs[0];
    if (input == nullptr) {
        throw std::invalid_argument("Input tensor must not be null");
    }
    if (input->shape().size() != 3 || output_height == 0 || output_width == 0 || input->shape()[2] != output_height * output_width) {
        throw std::invalid_argument("Input shape does not match Col2ImOp output dimensions");
    }
    if (grad->shape() != std::vector<size_t>{input->shape()[0], input->shape()[1], output_height, output_width}) {
        throw std::invalid_argument("Gradient shape does not match Col2ImOp output");
    }

    if (grad->device() != input->device()) {
        throw std::invalid_argument("Gradient and input tensors are on different devices");
    }
    if (input->get_grad() == nullptr) {
        input->set_grad(std::make_shared<Tensor>(input->shape(), true, input->device()));
    }

    if (input->device() == Device::CUDA) {
        if (!grad->is_contiguous() || !input->get_grad()->is_contiguous()) {
            throw std::runtime_error("Col2ImOp: non-contiguous gradients are not supported on CUDA yet");
        }
        cuda_accumulate(grad->data(), input->get_grad()->data(), input->size());
    } else {
        cpu_accumulate(grad->data(), input->get_grad()->data(), input->size());
    }
}
