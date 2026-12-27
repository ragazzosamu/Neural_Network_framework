#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/tensor.hpp"
#include "cuda/memory.hpp"
#include "ops/matadd.hpp"
#include "ops/matmul.hpp"
#include "ops/relu.hpp"

using Catch::Approx;

// GPU tests: every test is skipped on machines without a CUDA GPU, so that
// the suite still passes there (e.g. on CI).
#define REQUIRE_CUDA()                                                                                                                               \
    do {                                                                                                                                             \
        if (!cuda_is_available()) {                                                                                                                  \
            SKIP("CUDA is not available");                                                                                                           \
        }                                                                                                                                            \
    } while (false)

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

// Tensor with deterministic, non-trivial values, created on `device`. On
// Device::CUDA the constructor copies the CPU values to the GPU, so the same
// seed gives the same values on both devices.
static std::shared_ptr<Tensor> make_tensor(const std::vector<size_t> &shape, Device device, float seed, bool requires_grad = true) {
    size_t n = 1;
    for (size_t dim : shape) {
        n *= dim;
    }
    std::shared_ptr<float[]> data(new float[n]);
    for (size_t i = 0; i < n; ++i) {
        data[i] = std::sin(seed + 0.37f * static_cast<float>(i));
    }
    return std::make_shared<Tensor>(shape, data, requires_grad, device);
}

// Values of `tensor` as a CPU vector. The copy is moved, not the tensor itself.
static std::vector<float> to_host(const std::shared_ptr<Tensor> &tensor) {
    Tensor copy = tensor->clone();
    copy.to(Device::CPU);
    return std::vector<float>(copy.data(), copy.data() + copy.size());
}

// Compares two buffers element by element with a relative tolerance (plus a
// small absolute one, for values close to 0). It stops at the first
// mismatch, so a wrong buffer reports one failure instead of millions.
static void require_close(const std::vector<float> &expected, const std::vector<float> &actual, double epsilon = 1e-5, double margin = 1e-6) {
    REQUIRE(expected.size() == actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != Approx(expected[i]).epsilon(epsilon).margin(margin)) {
            INFO("first mismatch at index " << i);
            REQUIRE(actual[i] == Approx(expected[i]).epsilon(epsilon).margin(margin));
        }
    }
}

struct OpResult {
    std::shared_ptr<Tensor> output;
    std::shared_ptr<Tensor> grad_a;
    std::shared_ptr<Tensor> grad_b;
};

// Runs the forward and backward of a two-input operation (MatAddOp, MatMulOp)
// on `device`, with the same inputs and incoming gradient whatever the device.
template <typename Op> static OpResult run_op(const std::vector<size_t> &shapeA, const std::vector<size_t> &shapeB, Device device) {
    auto a = make_tensor(shapeA, device, 1.0f);
    auto b = make_tensor(shapeB, device, 2.0f);
    auto op = std::make_shared<Op>(std::vector<std::shared_ptr<Tensor>>{a, b});

    auto output = op->forward();
    auto grad = make_tensor(output->shape(), device, 3.0f, false);
    op->backward(grad);

    return {output, a->get_grad(), b->get_grad()};
}

// Checks that output and gradients of a CUDA run live on the GPU and have the
// same shapes as the CPU ones.
static void require_on_gpu_like(const OpResult &cpu, const OpResult &gpu) {
    REQUIRE(gpu.output->device() == Device::CUDA);
    REQUIRE(gpu.grad_a->device() == Device::CUDA);
    REQUIRE(gpu.grad_b->device() == Device::CUDA);
    REQUIRE(gpu.output->shape() == cpu.output->shape());
}

// Checks that MatAddOp on CUDA gives the same output and gradients as on the CPU.
static void check_matadd_matches_cpu(const std::vector<size_t> &shapeA, const std::vector<size_t> &shapeB) {
    OpResult cpu = run_op<MatAddOp>(shapeA, shapeB, Device::CPU);
    OpResult gpu = run_op<MatAddOp>(shapeA, shapeB, Device::CUDA);

    require_on_gpu_like(cpu, gpu);

    // Same operations in the same order: the values match exactly.
    require_close(to_host(cpu.output), to_host(gpu.output));
    require_close(to_host(cpu.grad_a), to_host(gpu.grad_a));

    // The bias gradients are summed with atomicAdd, whose order changes from
    // run to run, so they only match up to rounding.
    require_close(to_host(cpu.grad_b), to_host(gpu.grad_b), 1e-4, 1e-4);
}

// Checks that MatMulOp on CUDA gives the same output and gradients as on the CPU.
static void check_matmul_matches_cpu(const std::vector<size_t> &shapeA, const std::vector<size_t> &shapeB) {
    OpResult cpu = run_op<MatMulOp>(shapeA, shapeB, Device::CPU);
    OpResult gpu = run_op<MatMulOp>(shapeA, shapeB, Device::CUDA);

    require_on_gpu_like(cpu, gpu);

    // The GPU adds the products in a different order than the CPU, so the
    // values only match up to float rounding, which grows with the number of
    // terms summed. grad_A gets the largest sums: for the shared weights of
    // Conv2D it adds up the whole batch.
    require_close(to_host(cpu.output), to_host(gpu.output), 1e-5, 1e-4);
    require_close(to_host(cpu.grad_b), to_host(gpu.grad_b), 1e-5, 1e-4);
    require_close(to_host(cpu.grad_a), to_host(gpu.grad_a), 1e-4, 1e-3);
}

// Checks that ReluOp on CUDA gives the same output and gradient as on the CPU.
// backward() runs twice, so the test also checks that the gradient is
// accumulated (+=) and not overwritten.
static void check_relu_matches_cpu(const std::vector<size_t> &shape) {
    auto run = [&](Device device) {
        auto input = make_tensor(shape, device, 1.0f); // sin values: positive and negative
        auto op = std::make_shared<ReluOp>(std::vector<std::shared_ptr<Tensor>>{input});
        auto output = op->forward();
        auto grad = make_tensor(output->shape(), device, 3.0f, false);
        op->backward(grad);
        op->backward(grad);
        return std::make_pair(output, input->get_grad());
    };

    auto [cpu_output, cpu_grad] = run(Device::CPU);
    auto [gpu_output, gpu_grad] = run(Device::CUDA);

    REQUIRE(gpu_output->device() == Device::CUDA);
    REQUIRE(gpu_grad->device() == Device::CUDA);

    // A max and a select: the values match exactly.
    require_close(to_host(cpu_output), to_host(gpu_output));
    require_close(to_host(cpu_grad), to_host(gpu_grad));
}

// ---------------------------------------------------------------------------
// GPU memory and Tensor
// ---------------------------------------------------------------------------

TEST_CASE("CUDA memory: CPU -> GPU -> CPU round trip keeps the values", "[cuda][memory]") {
    REQUIRE_CUDA();

    const std::vector<float> values = {1.5f, -2.0f, 0.0f, 3.25f, 42.0f};
    float *gpu = cuda_alloc(values.size());
    cuda_copy_cpu_to_gpu(gpu, values.data(), values.size());

    std::vector<float> back(values.size(), -1.0f);
    cuda_copy_gpu_to_cpu(back.data(), gpu, values.size());
    cuda_free(gpu);

    REQUIRE(back == values);
}

TEST_CASE("CUDA memory: memset_zero clears the buffer", "[cuda][memory]") {
    REQUIRE_CUDA();

    const std::vector<float> values(17, 7.0f);
    float *gpu = cuda_alloc(values.size());
    cuda_copy_cpu_to_gpu(gpu, values.data(), values.size());
    cuda_memset_zero(gpu, values.size());

    std::vector<float> back(values.size(), -1.0f);
    cuda_copy_gpu_to_cpu(back.data(), gpu, values.size());
    cuda_free(gpu);

    REQUIRE(back == std::vector<float>(17, 0.0f));
}

TEST_CASE("Tensor on CUDA: creation, move and copy", "[cuda][tensor]") {
    REQUIRE_CUDA();

    SECTION("A new tensor on CUDA is zero-initialized") {
        auto t = std::make_shared<Tensor>(std::vector<size_t>{3, 4}, false, Device::CUDA);
        REQUIRE(t->device() == Device::CUDA);
        REQUIRE(to_host(t) == std::vector<float>(12, 0.0f));
    }

    SECTION("CPU data passed with Device::CUDA is copied to the GPU") {
        auto cpu = make_tensor({2, 5}, Device::CPU, 1.0f);
        auto gpu = make_tensor({2, 5}, Device::CUDA, 1.0f);
        REQUIRE(gpu->device() == Device::CUDA);
        REQUIRE(to_host(gpu) == to_host(cpu));
    }

    SECTION("to() moves the tensor there and back") {
        auto t = make_tensor({4, 3}, Device::CPU, 1.0f);
        const std::vector<float> before = to_host(t);

        t->to(Device::CUDA);
        REQUIRE(t->device() == Device::CUDA);
        t->to(Device::CPU);
        REQUIRE(t->device() == Device::CPU);

        REQUIRE(to_host(t) == before);
    }

    SECTION("clone() of a contiguous GPU tensor stays on the GPU") {
        auto t = make_tensor({6}, Device::CUDA, 1.0f);
        Tensor copy = t->clone();
        REQUIRE(copy.device() == Device::CUDA);
        REQUIRE(copy.data() != t->data());
    }

    SECTION("item() reads a single GPU value") {
        auto t = std::make_shared<Tensor>(std::vector<size_t>{1}, std::shared_ptr<float[]>(new float[1]{2.5f}), false, Device::CUDA);
        REQUIRE(t->item() == Approx(2.5f));
    }
}

// ---------------------------------------------------------------------------
// MatAddOp on CUDA
// ---------------------------------------------------------------------------

TEST_CASE("MatAddOp on CUDA matches the CPU", "[cuda][operation][matadd]") {
    REQUIRE_CUDA();

    // Sizes are not multiples of the block size, so the last block is only
    // partially used and the bounds of the grid-stride loop are exercised.
    SECTION("Same shape") { check_matadd_matches_cpu({17, 33}, {17, 33}); }

    SECTION("Row bias (Linear)") { check_matadd_matches_cpu({17, 33}, {1, 33}); }

    SECTION("Channel bias (Conv2D)") { check_matadd_matches_cpu({3, 5, 7}, {5, 1}); }

    // More elements than the threads of one full wave (56 SMs x 1536 threads
    // on an RTX 4070 SUPER), so every thread runs more than one iteration.
    SECTION("Large row bias: grid-stride loop with several iterations") { check_matadd_matches_cpu({4096, 300}, {1, 300}); }
}

TEST_CASE("MatAddOp on CUDA rejects what it does not support", "[cuda][operation][matadd]") {
    REQUIRE_CUDA();

    SECTION("General broadcasting is not implemented on CUDA yet") {
        auto a = make_tensor({4, 3}, Device::CUDA, 1.0f);
        auto b = make_tensor({4, 1}, Device::CUDA, 2.0f);
        auto op = std::make_shared<MatAddOp>(std::vector<std::shared_ptr<Tensor>>{a, b});
        REQUIRE_THROWS_AS(op->forward(), std::runtime_error);
    }

    SECTION("Inputs on different devices") {
        auto a = make_tensor({2, 3}, Device::CUDA, 1.0f);
        auto b = make_tensor({2, 3}, Device::CPU, 2.0f);
        auto op = std::make_shared<MatAddOp>(std::vector<std::shared_ptr<Tensor>>{a, b});
        REQUIRE_THROWS_AS(op->forward(), std::invalid_argument);
    }
}

// ---------------------------------------------------------------------------
// MatMulOp on CUDA
// ---------------------------------------------------------------------------

TEST_CASE("MatMulOp on CUDA matches the CPU", "[cuda][operation][matmul]") {
    REQUIRE_CUDA();

    // Sizes are not multiples of the 16 x 16 blocks, so the last blocks on x
    // and y have threads outside the matrices.
    SECTION("2D (Linear): [M, K] @ [K, N]") { check_matmul_matches_cpu({17, 13}, {13, 33}); }

    // A is shared by the whole batch: its gradient is the sum over the batch.
    SECTION("Batched (Conv2D): [M, K] @ [batch, K, N]") { check_matmul_matches_cpu({5, 27}, {4, 27, 49}); }

    SECTION("Large batched: many blocks per matrix and long sums") { check_matmul_matches_cpu({64, 288}, {32, 288, 196}); }
}

TEST_CASE("MatMulOp on CUDA rejects what it does not support", "[cuda][operation][matmul]") {
    REQUIRE_CUDA();

    SECTION("General broadcasting is not implemented on CUDA yet") {
        auto a = make_tensor({2, 3, 4}, Device::CUDA, 1.0f);
        auto b = make_tensor({2, 4, 5}, Device::CUDA, 2.0f);
        auto op = std::make_shared<MatMulOp>(std::vector<std::shared_ptr<Tensor>>{a, b});
        REQUIRE_THROWS_AS(op->forward(), std::runtime_error);
    }

    SECTION("Inputs on different devices") {
        auto a = make_tensor({2, 3}, Device::CUDA, 1.0f);
        auto b = make_tensor({3, 4}, Device::CPU, 2.0f);
        auto op = std::make_shared<MatMulOp>(std::vector<std::shared_ptr<Tensor>>{a, b});
        REQUIRE_THROWS_AS(op->forward(), std::invalid_argument);
    }
}

// ---------------------------------------------------------------------------
// ReluOp on CUDA
// ---------------------------------------------------------------------------

TEST_CASE("ReluOp on CUDA matches the CPU", "[cuda][operation][relu]") {
    REQUIRE_CUDA();

    // Not a multiple of the block size: the last block is only partially used.
    SECTION("Small tensor") { check_relu_matches_cpu({17, 33}); }

    // More elements than one full wave of threads: the grid-stride loop runs
    // more than one iteration per thread.
    SECTION("Large tensor: grid-stride loop with several iterations") { check_relu_matches_cpu({64, 32, 28, 28}); }
}

TEST_CASE("ReluOp on CUDA rejects a non-contiguous input", "[cuda][operation][relu]") {
    REQUIRE_CUDA();

    // transpose() returns a view on the same buffer, with swapped strides.
    auto transposed = std::make_shared<Tensor>(make_tensor({3, 4}, Device::CUDA, 1.0f)->transpose());
    REQUIRE_FALSE(transposed->is_contiguous());

    auto op = std::make_shared<ReluOp>(std::vector<std::shared_ptr<Tensor>>{transposed});
    REQUIRE_THROWS_AS(op->forward(), std::runtime_error);
}
