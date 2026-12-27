# Neural Network Framework

A small C++20 framework for building and training neural networks, written
from scratch for learning: tensors with autograd, layers (Linear, Conv2D,
ReLU), losses, optimizers (SGD, Adam), CPU kernels and, optionally, CUDA
kernels for the GPU (matrix products with cuBLAS).

## Requirements

- CMake 3.24 or newer
- A C++20 compiler: Visual Studio 2022 (MSVC) on Windows, GCC on Linux
- Git and an internet connection for the first configuration: CMake downloads
  Catch2, Google Benchmark and (optionally) OpenBLAS.
- Optional, for the GPU: an NVIDIA GPU and the
  [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (tested with 13.4).
  On Windows nvcc only works with the Visual Studio generator, not with MinGW
  or Ninja.

CUDA is used automatically when CMake finds the CUDA Toolkit; without it the
project builds for the CPU only and the GPU tests are skipped.

## Quick start

**Windows** (PowerShell, from the repository root):

```powershell
cmake -S . -B build -G "Visual Studio 17 2022"
cmake --build build --config Release
.\build\Release\CudaTest.exe
```

**Linux**:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
./build/CudaTest
```

The CMake output says `CUDA: ON` or `CUDA: OFF (CPU only)`. Add
`-DNN_USE_CUDA=OFF` to the first command to build for the CPU only even when
CUDA is installed. The CUDA kernels are compiled for the GPU of the build
machine; for a specific GPU add `-DCMAKE_CUDA_ARCHITECTURES=89`
(89 = RTX 40xx, 86 = RTX 30xx, 75 = RTX 20xx).

## Running on the GPU

Tensors are on the CPU unless you create or move them on `Device::CUDA`; every
operation runs on the device of its inputs, and its output and gradients stay
there:

```cpp
Linear layer(784, 128);
layer.to(Device::CUDA);                     // move the parameters to the GPU
auto x = std::make_shared<Tensor>(shape, data, false, Device::CUDA); // copies data to the GPU
auto y = layer.forward(x);                  // runs on the GPU
y->to(Device::CPU);                         // back to the CPU, e.g. to print it
```

Create the optimizer after moving the model. On the GPU the operations
support contiguous tensors and the shapes used by Linear and Conv2D; the
others throw an exception that says so.

## Tests

Every test suite is a separate executable (on Windows they are in
`build\Release\` and end in `.exe`):

| Executable | What it tests |
|---|---|
| `TensorTest` | tensors: shapes, views, devices |
| `OperationTest` | the operations on the CPU, forward and backward |
| `LossTest` | MSE and cross-entropy losses |
| `ModuleTest` | layers: Linear, Conv2D, ReLU, Sequential |
| `OptimizerTest` | SGD and Adam |
| `CudaTest` | every CUDA kernel against its CPU version (skipped without a GPU) |

To run a single group of tests, pass a Catch2 tag, for example
`CudaTest "[matmul]"`.

## Examples

### MNIST

Download the MNIST binary files from
[Kaggle](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) and put them in
`examples/data/mnist/` (the folder is in the repository, the files are ignored
by Git). Then:

```powershell
.\build\Release\mnist.exe
```

### MNIST benchmark

`benchmarc_mnist` trains and tests the MNIST models and prints the metrics and
the time spent in the model (data loading is not timed). It is configured with
environment variables:

| Variable | Meaning |
|---|---|
| `BENCH_MODEL` | `linear`, `conv` or `all` (default) |
| `BENCH_SEED` | fixed initial weights, e.g. `42`: same results on every run |
| `BENCH_MAX_BATCHES` | stop after this many batches (default: all) |

```powershell
$env:BENCH_MODEL = "conv"; $env:BENCH_SEED = "42"
.\build\Release\benchmarc_mnist.exe
```

```bash
BENCH_MODEL=conv BENCH_SEED=42 ./build/benchmarc_mnist
```

To compare two builds, use the same settings and the median of a few runs.

### XOR

```powershell
.\build\Release\xor.exe
```

It trains a tiny network and writes its initial weights to
`weights/xor_weights.csv` and its gradients to `gradients/gradients_cpp.json`.
`examples/python/xor.py` (needs `pip install torch pandas`) recomputes the same
gradients with PyTorch, to check them against the C++ ones.

## Build options

Pass them to the first `cmake -S . -B build` command.

| Option | Default | Effect |
|---|---|---|
| `NN_USE_OPENBLAS` | `OFF` | CPU matrix products with OpenBLAS |
| `NN_FETCH_OPENBLAS` | `ON` | download OpenBLAS; `OFF` + `OPENBLAS_ROOT=<path>` uses a local installation (`include/cblas.h`, `lib/`) |
| `NN_MARCH` | empty | GCC/Clang only: `-march` for the CPU code, e.g. `native` (all SIMD extensions of this CPU) or `haswell` (AVX2, works with Valgrind) |
| `NN_USE_CUDA` | `ON` if the CUDA Toolkit is found | build the CUDA kernels; `OFF` = CPU only |
| `CMAKE_CUDA_ARCHITECTURES` | `native` | GPU architecture of the CUDA kernels |

## Profiling (Linux / WSL)

`scripts/profile_mnist_callgrind.sh` runs the MNIST benchmark under Callgrind
on a couple of batches and writes the hottest functions to
`callgrind-results/`:

```bash
cmake -S . -B build-profile -DCMAKE_BUILD_TYPE=RelWithDebInfo -DNN_MARCH=haswell -DNN_USE_CUDA=OFF
cmake --build build-profile -j"$(nproc)"
sudo apt install valgrind
BENCH_MODEL=conv BUILD_DIR=build-profile bash scripts/profile_mnist_callgrind.sh
```

Callgrind slows the program down a lot: use it for the share of instructions
per function, and the normal Release build for timings. In WSL, build in the
Linux filesystem (e.g. `~/Neural_Network_framework`), not under `/mnt/c`, which
is much slower.

## Project layout

| Folder | Contents |
|---|---|
| `include/core`, `src/core` | `Tensor` (buffer on CPU or GPU, autograd) and devices |
| `include/ops`, `src/ops` | operations: check shapes, allocate outputs, pick the CPU or CUDA kernel |
| `include/cpu`, `src/cpu` | CPU kernels: the loops on raw buffers, one file per operation |
| `include/cuda`, `src/cuda` | CUDA kernels and GPU memory, one file per operation; `no_cuda_*.cpp` replace them in a CPU-only build |
| `include/nn`, `src/nn` | layers |
| `include/optimizer`, `src/optimizer` | SGD and Adam |
| `tests/` | Catch2 tests |
| `examples/` | MNIST and XOR examples, Python comparison |

## Articles

- Article 1: [From zero to backprop: building a neural network framework in C++](https://medium.com/@ragazzosamuele7/from-zero-to-backprop-building-a-neural-network-framework-in-c-150677a84112?sharedUserId=ragazzosamuele7)
- Article 2: _coming soon_
