#pragma once
#include <cstddef>

// Generic element-wise CPU kernels, shared by the ops that only move values
// (Col2ImOp, Weight2ColOp, FlattenConvolutionOutputOp). Implemented in
// src/cpu/elementwise.cpp. Every pointer is a contiguous CPU buffer of n floats.

/// @brief dst[i] = src[i] for i in [0, n).
void cpu_copy(const float *src, float *dst, size_t n);

/// @brief dst[i] += src[i] for i in [0, n): how a gradient is accumulated.
void cpu_accumulate(const float *src, float *dst, size_t n);
