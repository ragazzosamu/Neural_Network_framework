#include "ops/im2col.hpp"
#include "cpu/im2col.hpp"
#include "cuda/im2col.hpp"
#include <stdexcept>

im2ColOp::im2ColOp(std::vector<std::shared_ptr<Tensor>> inputs, size_t kernel_height, size_t kernel_width, size_t padding, size_t kernel_stride,
                   size_t dilatation)
    : Operation(std::move(inputs)), kernel_height(kernel_height), kernel_width(kernel_width), padding(padding), kernel_stride(kernel_stride),
      dilatation(dilatation) {}

std::shared_ptr<Tensor> im2ColOp::forward() {
    auto output = process(false, nullptr);

    if (o_inputs[0]->requires_grad()) {
        output->set_requires_grad(true);
        output->set_operation(shared_from_this());
    }
    return output;
}

void im2ColOp::backward(std::shared_ptr<Tensor> grad) const { process(true, grad); }

std::shared_ptr<Tensor> im2ColOp::process(bool is_backward, const std::shared_ptr<Tensor> &grad) const {
    if (o_inputs.size() != 1) {
        throw std::invalid_argument("Im2ColOp expects exactly one input");
    }
    if (is_backward && grad == nullptr) {
        throw std::invalid_argument("Gradient tensor must not be null");
    }
    if (kernel_height == 0 || kernel_width == 0 || kernel_stride == 0 || dilatation == 0) {
        throw std::invalid_argument("Kernel dimensions, stride and dilation must be non-zero");
    }

    const auto &input = o_inputs[0];
    if (input == nullptr) {
        throw std::invalid_argument("Input tensor must not be null");
    }

    const auto &input_shape = input->shape();
    if (input_shape.size() != 4) {
        throw std::invalid_argument("Im2ColOp expects an input with shape [B, C, H, W]");
    }

    const size_t batch_size = input_shape[0];
    const size_t channels = input_shape[1];
    const size_t input_height = input_shape[2];
    const size_t input_width = input_shape[3];
    const size_t effective_kernel_height = dilatation * (kernel_height - 1) + 1;
    const size_t effective_kernel_width = dilatation * (kernel_width - 1) + 1;
    const size_t padded_height = input_height + 2 * padding;
    const size_t padded_width = input_width + 2 * padding;

    if (padded_height < effective_kernel_height || padded_width < effective_kernel_width) {
        throw std::invalid_argument("Effective kernel is larger than the padded input");
    }

    const size_t output_height = (padded_height - effective_kernel_height) / kernel_stride + 1;
    const size_t output_width = (padded_width - effective_kernel_width) / kernel_stride + 1;
    const size_t patches_number = output_height * output_width;
    const size_t values_per_patch = channels * kernel_height * kernel_width;

    if (is_backward && grad->shape() != std::vector<size_t>{batch_size, values_per_patch, patches_number}) {
        throw std::invalid_argument("Gradient shape does not match Im2Col output");
    }

    const Im2ColGeometry geometry{.batch_size = batch_size,
                                  .channels = channels,
                                  .input_height = input_height,
                                  .input_width = input_width,
                                  .kernel_height = kernel_height,
                                  .kernel_width = kernel_width,
                                  .padding = padding,
                                  .stride = kernel_stride,
                                  .dilation = dilatation,
                                  .output_height = output_height,
                                  .output_width = output_width};

    // The image-side index is computed with the strides of the tensor that is
    // actually accessed: the input (read) in forward, its gradient (written)
    // in backward. They differ when the input is a non-contiguous view, since
    // the gradient is always allocated with its own contiguous layout.
    if (is_backward) {
        if (grad->device() != input->device()) {
            throw std::invalid_argument("Gradient and input tensors are on different devices");
        }
        if (input->get_grad() == nullptr) {
            input->set_grad(std::make_shared<Tensor>(input_shape, true, input->device()));
        }

        if (input->device() == Device::CUDA) {
            // The CUDA kernels index the buffers as contiguous [B, C, H, W] /
            // [B, C*KH*KW, OH*OW]: no strides.
            if (!grad->is_contiguous() || !input->get_grad()->is_contiguous()) {
                throw std::runtime_error("Im2ColOp: non-contiguous gradients are not supported on CUDA yet");
            }
            cuda_im2col_backward(grad->data(), input->get_grad()->data(), geometry);
        } else {
            cpu_im2col_backward(grad->data(), input->get_grad()->data(), input->get_grad()->strides(), geometry);
        }
        return nullptr;
    }

    auto output = std::make_shared<Tensor>(std::vector<size_t>{batch_size, values_per_patch, patches_number}, true, input->device());
    if (input->device() == Device::CUDA) {
        if (!input->is_contiguous()) {
            throw std::runtime_error("Im2ColOp: non-contiguous inputs are not supported on CUDA yet");
        }
        cuda_im2col(input->data(), output->data(), geometry);
    } else {
        cpu_im2col(input->data(), input->strides(), output->data(), geometry);
    }
    return output;
}
