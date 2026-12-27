#pragma once
#include <cstddef>

// Generic element-wise CUDA kernels, shared by the ops that only move values
// (Col2ImOp, Weight2ColOp, FlattenConvolutionOutputOp). Implemented in
// src/cuda/elementwise.cu.
//
// Every pointer is a contiguous GPU buffer of n floats; n == 0 is allowed.
// Every function throws std::runtime_error if a CUDA call fails.

/// @brief dst[i] = src[i] for i in [0, n).
void cuda_copy(const float *src, float *dst, size_t n);

/// @brief dst[i] += src[i] for i in [0, n): how a gradient is accumulated.
void cuda_accumulate(const float *src, float *dst, size_t n);
