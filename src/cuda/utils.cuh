#pragma once
#include "cuda/memory.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

// Internal header, shared by the .cu files of src/cuda/ only (it includes the
// CUDA runtime, so it must never be included by the public headers).

// Throws if a CUDA call returned an error. `what` names the failed call,
// so the message says where the error came from.
inline void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(err));
    }
}

constexpr int BLOCK_SIZE = 256;

// Blocks of `kernel` that fill the whole GPU in one wave:
// (blocks that fit on one SM at the same time) x (number of SMs).
//
// The result is not cached here: each launcher keeps it in a static of its
// own, so every kernel gets its own value. A static inside this template
// would exist once per kernel *type*, i.e. per signature, and would be
// shared by every kernel with the same signature in every .cu file.
template <typename Kernel> inline unsigned int max_blocks(Kernel kernel) {
    int blocks_per_sm;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, BLOCK_SIZE, 0), "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    return static_cast<unsigned int>(blocks_per_sm * cuda_sm_count());
}

// Blocks to launch for a grid-stride kernel over n elements, with
// `blocks_limit` = max_blocks() of that kernel. n must be non-zero: a launch
// with 0 blocks is an error.
inline unsigned int block_counting(size_t n, unsigned int blocks_limit) {
    // Blocks needed to give one thread to every element: n / BLOCK_SIZE
    // rounded up, so that the last, partially filled block is counted too.
    const size_t needed_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Launch at most as many blocks as the GPU can run at the same time:
    // - small n: needed_blocks is the smaller one, so no useless blocks are launched;
    // - large n: blocks_limit is the smaller one, and the grid-stride loop in
    //   the kernel makes each thread process more than one element.
    return static_cast<unsigned int>(std::min(needed_blocks, static_cast<size_t>(blocks_limit)));
}
