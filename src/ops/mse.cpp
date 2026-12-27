#include "ops/mse.hpp"
#include "cpu/mse.hpp"
#include "cuda/mse.hpp"
#include <stdexcept>

std::shared_ptr<Tensor> MseOp::forward() {
    if (o_inputs.size() != 2) {
        throw std::invalid_argument("MseOp expects exactly two input tensors");
    }

    auto &predicted = o_inputs[0];
    auto &target = o_inputs[1];

    if (predicted == nullptr || target == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    if (predicted->shape() != target->shape()) {
        throw std::invalid_argument("Predicted and target tensors must have the same shape");
    }

    vector<size_t> shape = predicted->shape();

    if (shape.empty()) {
        throw std::invalid_argument("Input tensors must have at least 1 dimension");
    }

    size_t column_number = shape.back();

    if (column_number == 0) {
        throw std::invalid_argument("The last dimension must be non-zero");
    }

    vector<size_t> loss_shape = shape;
    loss_shape.back() = 1;
    if (predicted->device() != target->device()) {
        throw std::invalid_argument("Predicted and target tensors are on different devices");
    }
    Tensor loss(loss_shape, true, predicted->device());

    size_t operation_number = predicted->size() / column_number;

    if (predicted->device() == Device::CUDA) {
        // The kernels walk the rows with flat indices: only valid for contiguous inputs.
        if (!predicted->is_contiguous() || !target->is_contiguous()) {
            throw std::runtime_error("MseOp: non-contiguous inputs are not supported on CUDA yet");
        }
        cuda_mse(predicted->data(), target->data(), loss.data(), operation_number, column_number);
    } else {
        cpu_mse(predicted->data(), target->data(), loss.data(), operation_number, column_number);
    }

    auto output = std::make_shared<Tensor>(loss);

    if (predicted->requires_grad() || target->requires_grad()) {
        output->set_requires_grad(true);
        output->set_operation(shared_from_this());
    }
    return output;
}

void MseOp::backward(std::shared_ptr<Tensor> grad) const {
    if (grad == nullptr) {
        throw std::invalid_argument("Gradient tensor must not be null");
    }

    if (o_inputs.size() != 2) {
        throw std::invalid_argument("MseOp expects exactly two input tensors");
    }

    auto &predicted = o_inputs[0];
    auto &target = o_inputs[1];

    if (predicted == nullptr || target == nullptr) {
        throw std::invalid_argument("Input tensors must not be null");
    }

    if (predicted->shape() != target->shape()) {
        throw std::invalid_argument("Predicted and target tensors must have the same shape");
    }

    vector<size_t> shape = predicted->shape();

    if (shape.empty()) {
        throw std::invalid_argument("Input tensors must have at least 1 dimension");
    }

    size_t column_number = shape.back();

    if (column_number == 0) {
        throw std::invalid_argument("The last dimension must be non-zero");
    }

    if (predicted->get_grad() == nullptr) {
        predicted->set_grad(std::make_shared<Tensor>(shape, true, predicted->device()));
    }

    size_t operation_number = predicted->size() / column_number;

    if (predicted->device() == Device::CUDA) {
        if (grad->device() != Device::CUDA || target->device() != Device::CUDA) {
            throw std::invalid_argument("Gradient, predicted and target tensors are on different devices");
        }
        if (!grad->is_contiguous() || !predicted->get_grad()->is_contiguous()) {
            throw std::runtime_error("MseOp: non-contiguous gradients are not supported on CUDA yet");
        }
        cuda_mse_backward(predicted->data(), target->data(), grad->data(), predicted->get_grad()->data(), operation_number, column_number);
    } else {
        cpu_mse_backward(predicted->data(), target->data(), grad->data(), predicted->get_grad()->data(), operation_number, column_number);
    }
}