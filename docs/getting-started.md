# Getting started

Linker is a native Mozhi tensor package. The current release is v0.4.0 and adds a float32 tensor/autograd API to the existing MZX ABI v1 module. It is a CPU engine and does not yet implement a Transformer or LLM.

## Install the binary package

Install the published platform-specific MZX package with a Mozhi CLI that supports MZX imports:

```sh
mz i github:mozhi-cb/Linker@v0.4.0
```

The package/import name remains `linker`. v0.4.0 is published with Linux x86-64 and ARM64 binaries; see the [release assets](https://github.com/mozhi-cb/Linker/releases/tag/v0.4.0). The documented install command fetches the binary-only MZX package for the CLI's platform.

## Run native tensor operations in Mozhi

```mozhi
import linker

let left = linker.tensor_create([[1.0, 2.0], [3.0, 4.0]], true)
let right = linker.tensor_create([[10.0, 20.0], [30.0, 40.0]], false)
let total = linker.tensor_add(left, right)
echo(linker.tensor_data(total))
echo(linker.tensor_shape(total))

let parameter = linker.tensor_parameter([[2.0]])
let input = linker.tensor_create([[1.0]], false)
let target = linker.tensor_create([[0.0]], false)
let loss = linker.tensor_mse(linker.tensor_matmul(input, parameter), target)
linker.tensor_backward(loss)
echo(linker.tensor_grad(parameter))
linker.optimizer_sgd_step(parameter, 0.25)
echo(linker.tensor_data(parameter))

linker.tensor_free_all()
```

Tensor handles own native allocations and do not have a Mozhi GC finalizer under ABI v1. Call `tensor_free(handle)` when an individual handle is no longer needed, or `tensor_free_all()` when the session's tensors are finished. Module shutdown releases any remaining registered handles.

For a first input-hidden-output example, see [Build a small neural network with Linker](neural-math.md) (`mz examples/neural_math.mz`). For a classifier trained on real labeled tabular data with a held-out evaluation split, see [Train a classifier on the Iris dataset](iris-classifier.md) (`mz examples/iris_classifier.mz`). Both use only the installed native MZX API; image data remains unsupported.

## Build and test from source

A C11 compiler is required for native code. These targets do not require Python:

```sh
make native-test
make all
```

Container creation and package verification use the Go-based MZX package writer:

```sh
make package-test
```

The broader `make test` also runs the optional Python reference suite and C++/Rust tests. See the [native backend guide](../native-backend/) for tensor limits, operator semantics, autograd coverage, CPU dispatch, and benchmark procedure.
