cmake_minimum_required(VERSION 3.24)

# GPU architecture the CUDA kernels are compiled for. "native" = the GPU(s) of
# the build machine (e.g. 89 for an RTX 4070 SUPER). It must be set before
# project(), otherwise CMake picks the compiler's default (an older, generic one).
# Override it with -DCMAKE_CUDA_ARCHITECTURES=89 (or a list, e.g. "75;86;89").
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(Neural_Networks_framework VERSION 1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA is optional. ON by default when a CUDA compiler is found: the .cu files
# are compiled by nvcc, which on Windows only works with MSVC (use the Visual
# Studio generator, not MinGW). OFF: the CUDA functions are replaced by stubs
# (src/cuda/no_cuda_*.cpp), everything runs on the CPU and the GPU tests are
# skipped.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    set(NN_CUDA_FOUND ON)
else()
    set(NN_CUDA_FOUND OFF)
endif()
option(NN_USE_CUDA "Build the CUDA kernels (needs the CUDA Toolkit)" ${NN_CUDA_FOUND})

if(NN_USE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED) # CUDA::cudart, CUDA::cublas
    message(STATUS "CUDA: ON")
else()
    message(STATUS "CUDA: OFF (CPU only)")
endif()
include(FetchContent)

# Keep every FetchContent dependency inside the selected build directory.
# This makes `build` self-contained and avoids creating/using sibling build
# directories for downloaded sources and generated dependency files.
set(FETCHCONTENT_BASE_DIR "${CMAKE_BINARY_DIR}/_deps" CACHE PATH
    "Directory used for all FetchContent dependencies")


FetchContent_Declare(
  googlebenchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG        v1.8.3
)

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googlebenchmark) #benchmark::benchmark

FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG        v3.5.2
)
FetchContent_MakeAvailable(Catch2) #Catch2::Catch2

# Target CPU for the project's own code (the -march= value), which decides
# which SIMD instructions the compiler may use when auto-vectorizing loops.
# Empty (default): the compiler's generic x86-64 target, i.e. SSE2 only
# (4 floats per instruction). "native": every extension of the build machine
# (e.g. AVX2 = 8 floats, AVX-512 = 16); the executables may then not run on
# other CPUs. "haswell": AVX2 without AVX-512, which Valgrind/Callgrind
# supports, so it is the one to use for profiling builds.
set(NN_MARCH "" CACHE STRING "Value passed to -march= for the project's code (e.g. native, haswell); empty = compiler default")

# Interface target carrying the flag: linked PUBLIC by tensor_lib below, it
# reaches every project library and executable (all of them depend on
# tensor_lib), but not the FetchContent dependencies (Catch2, benchmark,
# OpenBLAS), which keep their own build settings.
add_library(nn_arch_flags INTERFACE)
if(NN_MARCH)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        # C++ sources only: nvcc does not understand -march.
        target_compile_options(nn_arch_flags INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-march=${NN_MARCH}>)
    else()
        message(WARNING "NN_MARCH is only supported with GCC/Clang; ignoring it for ${CMAKE_CXX_COMPILER_ID}")
    endif()
endif()

add_library(tensor_lib
            src/core/tensor.cpp
            src/core/rng.cpp)
target_include_directories(tensor_lib PUBLIC include)
target_link_libraries(tensor_lib PUBLIC nn_arch_flags)
if(NN_USE_CUDA)
    target_sources(tensor_lib PRIVATE src/cuda/memory.cu)
    # The CUDA runtime is used only inside the .cu files: the headers in
    # include/cuda/ are plain C++, so nothing else needs the CUDA headers.
    target_link_libraries(tensor_lib PRIVATE CUDA::cudart)
else()
    target_sources(tensor_lib PRIVATE src/cuda/no_cuda_memory.cpp)
endif()

# Kernels: the loops on raw buffers, one file per op, called by the ops and
# the optimizers. They know nothing about Tensor. The ops validate the
# shapes, allocate the outputs and pick the kernel to call.
add_library(cpu_kernels_lib
            src/cpu/matadd.cpp
            src/cpu/matmul.cpp
            src/cpu/relu.cpp
            src/cpu/softmax.cpp
            src/cpu/crossentropy.cpp
            src/cpu/mean.cpp
            src/cpu/mse.cpp
            src/cpu/im2col.cpp
            src/cpu/elementwise.cpp
            src/cpu/sgd.cpp
            src/cpu/adam.cpp)
target_include_directories(cpu_kernels_lib PUBLIC include)
# The hot loops live here, so they must get the -march flag too.
target_link_libraries(cpu_kernels_lib PUBLIC nn_arch_flags)

if(NN_USE_CUDA)
    add_library(cuda_kernels_lib
                src/cuda/matadd.cu
                src/cuda/matmul.cu
                src/cuda/relu.cu
                src/cuda/softmax.cu
                src/cuda/crossentropy.cu
                src/cuda/mean.cu
                src/cuda/mse.cu
                src/cuda/im2col.cu
                src/cuda/elementwise.cu
                src/cuda/optimizer.cu)
    # As for tensor_lib: the CUDA runtime is used only inside the .cu files.
    target_link_libraries(cuda_kernels_lib PRIVATE CUDA::cudart CUDA::cublas)
else()
    add_library(cuda_kernels_lib src/cuda/no_cuda_kernels.cpp)
endif()
target_include_directories(cuda_kernels_lib PUBLIC include)
# cuda_sm_count() comes from tensor_lib (src/cuda/memory.cu).
target_link_libraries(cuda_kernels_lib PUBLIC tensor_lib)

add_library(operations_lib
            src/ops/matadd.cpp
            src/ops/matmul.cpp
            src/ops/relu.cpp
            src/ops/softmax.cpp
            src/ops/crossentropy.cpp
            src/ops/mean.cpp
            src/ops/mse.cpp
            src/ops/im2col.cpp
            src/ops/col2im.cpp
            src/ops/flatten_convolution_output.cpp
            src/ops/weight2col.cpp)
target_include_directories(operations_lib PUBLIC include)
target_link_libraries(operations_lib PUBLIC tensor_lib)
target_link_libraries(operations_lib PRIVATE cpu_kernels_lib cuda_kernels_lib)

option(NN_USE_OPENBLAS "Use OpenBLAS for 2D operations" OFF)
option(NN_FETCH_OPENBLAS "Download OpenBLAS with FetchContent" ON)

if(NN_USE_OPENBLAS)
    if(NN_FETCH_OPENBLAS)
        set(BUILD_TESTING OFF CACHE BOOL "Disable OpenBLAS tests" FORCE)
        set(BUILD_BENCHMARKS OFF CACHE BOOL "Disable OpenBLAS benchmarks" FORCE)
        set(BUILD_WITHOUT_LAPACK ON CACHE BOOL "Build only BLAS and CBLAS" FORCE)
        set(ONLY_CBLAS ON CACHE BOOL "Build only the CBLAS interface" FORCE)

        FetchContent_Declare(
            openblas
            GIT_REPOSITORY https://github.com/OpenMathLib/OpenBLAS.git
            GIT_TAG v0.3.29
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(openblas)

        if(TARGET openblas)
            set(OPENBLAS_TARGET openblas)
        elseif(TARGET OpenBLAS::OpenBLAS)
            set(OPENBLAS_TARGET OpenBLAS::OpenBLAS)
        else()
            message(FATAL_ERROR "FetchContent downloaded OpenBLAS, but no CMake target was created.")
        endif()

        target_include_directories(cpu_kernels_lib PRIVATE
            ${openblas_SOURCE_DIR}
            ${openblas_SOURCE_DIR}/include
            ${openblas_SOURCE_DIR}/lapack-netlib/CBLAS/include
            ${openblas_BINARY_DIR}
            ${openblas_BINARY_DIR}/include
            ${openblas_BINARY_DIR}/include/openblas
        )
        target_link_libraries(cpu_kernels_lib PRIVATE ${OPENBLAS_TARGET})
    else()
        set(OPENBLAS_ROOT "" CACHE PATH "OpenBLAS installation directory")

        find_path(OPENBLAS_INCLUDE_DIR
            NAMES cblas.h
            HINTS ${OPENBLAS_ROOT}
            PATH_SUFFIXES include
        )
        find_library(OPENBLAS_LIBRARY
            NAMES openblas libopenblas
            HINTS ${OPENBLAS_ROOT}
            PATH_SUFFIXES lib
        )

        if(NOT OPENBLAS_INCLUDE_DIR OR NOT OPENBLAS_LIBRARY)
            message(FATAL_ERROR
                "OpenBLAS was not found. Set OPENBLAS_ROOT or enable NN_FETCH_OPENBLAS."
            )
        endif()

        target_include_directories(cpu_kernels_lib PRIVATE ${OPENBLAS_INCLUDE_DIR})
        target_link_libraries(cpu_kernels_lib PRIVATE ${OPENBLAS_LIBRARY})
    endif()

    target_compile_definitions(cpu_kernels_lib PRIVATE NN_USE_OPENBLAS)
endif()

add_library(loss_lib
            src/loss.cpp)
            
target_include_directories(loss_lib PUBLIC include)
target_link_libraries(loss_lib PUBLIC operations_lib)
target_link_libraries(loss_lib PUBLIC tensor_lib)

add_library(nn_lib
            src/nn/conv2D.cpp
            src/nn/linear.cpp
            src/nn/sequential.cpp
            src/nn/relu.cpp)

target_include_directories(nn_lib PUBLIC include)
target_link_libraries(nn_lib PUBLIC operations_lib)
target_link_libraries(nn_lib PUBLIC tensor_lib)

add_library(optimizer_lib
            src/optimizer/sgd.cpp
            src/optimizer/adam.cpp)
target_include_directories(optimizer_lib PUBLIC include)
target_link_libraries(optimizer_lib PUBLIC tensor_lib)
target_link_libraries(optimizer_lib PRIVATE cpu_kernels_lib cuda_kernels_lib)

add_executable(TensorTest tests/test_tensor.cpp)
target_link_libraries(TensorTest PRIVATE tensor_lib)
target_link_libraries(TensorTest PRIVATE Catch2::Catch2WithMain)

add_executable(OperationTest tests/test_operations.cpp)
target_link_libraries(OperationTest PRIVATE operations_lib tensor_lib)
target_link_libraries(OperationTest PRIVATE Catch2::Catch2WithMain)


add_executable(LossTest tests/test_loss.cpp)
target_link_libraries(LossTest PRIVATE loss_lib)
target_link_libraries(LossTest PRIVATE Catch2::Catch2WithMain)

add_executable(ModuleTest tests/test_modules.cpp)
target_link_libraries(ModuleTest PRIVATE nn_lib)
target_link_libraries(ModuleTest PRIVATE Catch2::Catch2WithMain)

add_executable(OptimizerTest tests/test_optimizer.cpp)
target_link_libraries(OptimizerTest PRIVATE optimizer_lib nn_lib operations_lib tensor_lib)
target_link_libraries(OptimizerTest PRIVATE Catch2::Catch2WithMain)

# GPU tests: they compare the CUDA kernels with the CPU ones, and are skipped
# when no CUDA GPU is available.
add_executable(CudaTest tests/test_cuda.cpp)
target_link_libraries(CudaTest PRIVATE optimizer_lib nn_lib loss_lib operations_lib tensor_lib)
target_link_libraries(CudaTest PRIVATE Catch2::Catch2WithMain)

add_executable(xor examples/cpp/xor.cpp)
target_link_libraries(xor PRIVATE optimizer_lib nn_lib operations_lib tensor_lib loss_lib)
target_link_libraries(xor PRIVATE Catch2::Catch2WithMain)
target_compile_definitions(xor PRIVATE NEURAL_NETWORK_PROJECT_ROOT="${CMAKE_SOURCE_DIR}")

add_executable(mnist examples/cpp/mnist/mnist.cpp)
target_link_libraries(mnist PRIVATE optimizer_lib nn_lib loss_lib operations_lib tensor_lib)
target_compile_definitions(mnist PRIVATE NEURAL_NETWORK_PROJECT_ROOT="${CMAKE_SOURCE_DIR}")

add_executable(benchmarc_mnist examples/cpp/mnist/benchmarc_mnist.cpp)
target_link_libraries(benchmarc_mnist PRIVATE optimizer_lib nn_lib loss_lib operations_lib tensor_lib Catch2::Catch2WithMain)
target_compile_definitions(benchmarc_mnist PRIVATE NEURAL_NETWORK_PROJECT_ROOT="${CMAKE_SOURCE_DIR}")



