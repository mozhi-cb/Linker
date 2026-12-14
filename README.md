
<div align="center">
  <img src="linker.png">
</div>

# Linker

Linker provides native float32 tensor, neural-network, and reverse-mode autograd operations through its MZX ABI v1 module. See [the native backend guide](docs/native-backend.md) for the C/MZX APIs, build requirements, CPU dispatch, limits, and benchmark procedure. The Python package remains optional and is not used to execute native tensors or models.

**Linker** is a small CPU-first neural library for Mozhi (`.mz`) with a Python
training API and native C/C++/Rust matrix primitives. It is an early prototype,
not a PyTorch or TensorFlow replacement: it has no GPU backend, data loaders,
serialization, or production-scale tensor kernels.

## Mozhi binary package

The MZX module preserves the original `version()`, scalar `relu(number)`,
`squared_error(prediction, target)`, and `matmul(left, right)` functions, and
adds owned native float32 tensors, broadcasting, matrix operations, activations,
losses, reverse-mode autograd, linear layers, and SGD. The native implementation
executes in C through MZX ABI v1; Python is not involved in tensor, training, or
inference execution. See [the native backend guide](docs/native-backend.md) for
the API and its current limits.

Use a Mozhi CLI release with MZX library imports and per-platform package
support (3.15.1 or newer). Install the published v0.4.0 binary-only package:

```sh
mz i github:mozhi-cb/Linker@v0.4.0
```

Then use the native exports from Mozhi:

```mozhi
import linker

echo(linker.version())
echo(linker.relu(-2))
echo(linker.squared_error(3, 2))
echo(linker.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]))

let weight = linker.tensor_parameter([[2.0]])
let input = linker.tensor_create([[1.0]], false)
let target = linker.tensor_create([[0.0]], false)
let loss = linker.tensor_mse(linker.tensor_matmul(input, weight), target)
linker.tensor_backward(loss)
echo(linker.tensor_grad(weight))
linker.optimizer_sgd_step(weight, 0.25)
echo(linker.tensor_data(weight))
linker.tensor_free_all()
```

Two MZ training examples compose native input, hidden, and output layers with
backpropagation and SGD. The addition tutorial uses synthetic data; the Iris
classifier trains on a real labeled tabular dataset and evaluates a held-out
split. After installing v0.4.0, run either from the repository checkout:

```sh
mz examples/neural_math.mz
mz examples/iris_classifier.mz
```

See [`docs/neural-math.md`](docs/neural-math.md) and
[`docs/iris-classifier.md`](docs/iris-classifier.md) for walkthroughs and
limitations. Image and icon recognition remain future work; no image pipeline
is currently implemented.

The proposed [LINKM native model package specification](docs/linkm-format.md)
describes a data-only model package and MZX API design. It is a draft only;
model serialization and loading are not implemented yet. The existing
`MZXL/1` format remains the binary-only native-library container.

The import name is `linker` (`[mzx].module`), and the package identity is
`linker` (`[package].name`). Releases install the verified MZX container,
manifest, and module metadata only; source files are excluded. The module is
native code and therefore runs with the privileges of the `mz` process—only
install packages from sources you trust.

## Building and testing the MZX module

The C/MZX native test and shared-library build require only a C compiler and
POSIX dynamic loading support. Producing and verifying a binary MZX container
also requires Go 1.21+ for the package writer; neither action requires Python.
Python is used only by the optional Python API/tests. Cargo is needed only for
the optional Rust tests.

```sh
make native-test   # native tensor and MZX ABI tests; no Python/Go required
make test          # existing Python, C, C++, MZX ABI; Rust tests if Cargo exists
make package       # build build/linker-linux-<arch>.mzx
make verify        # verify and inspect the container
make package-test  # container verification, ABI load test, binary-only layout
make benchmark     # correctness-checked timings for the active CPU matmul kernel
```

The MZX module retains ABI v1 and delegates tensor operations to the C core.
C++ and Rust continue to provide separate CPU matrix primitives; they are not
loaded by the MZX module.

## Automated releases

GitHub Actions runs checks on pushes and pull requests. Push a version tag to
build Linux x86-64 and ARM64 MZX containers and publish a GitHub Release:

```sh
git tag v0.4.0
git push origin v0.4.0
```

The workflow checks that the tag matches `mozhi.toml`, builds/tests each
platform, verifies the container and ABI exports, runs the binary-only package
smoke test, publishes SHA-256 sidecars and a combined release manifest, and
attaches the per-platform artifacts. The x86-64 asset is also published as
`linker.mzx` for installers that use the default artifact field.

## Python quick start

The Python CPU implementation has no third-party runtime dependency. From the
repository root:

```sh
PYTHONPATH=python python3 python/examples/train_linear.py
```

A small training loop:

```python
from linker import Linear, SGD, Sequential, Tensor, mse

model = Sequential(Linear(1, 1, seed=7))
optimizer = SGD(model.parameters(), lr=0.05)
x = Tensor([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
y = Tensor([[-3.0], [-1.0], [1.0], [3.0], [5.0]])  # y = 2x + 1

for _ in range(160):
    optimizer.zero_grad()
    loss = mse(model(x), y)
    loss.backward()
    optimizer.step()
```

The initial Python API includes 2-D tensors, matrix multiplication, scalar and
row-bias addition, ReLU, MSE, `Linear`, `Sequential`, and SGD with eager
reverse-mode autodiff.

## Project layout

```text
mozhi.toml                 # binary-only Mozhi package and MZX build manifest
src/main.mz                # scalar source reference (not in binary installs)
module/metadata.json       # MZX export table
native/c/                  # float32 tensor/autograd engine and CPU kernels
native/cpp/                # C++ wrapper over the C kernel
native/mzx/                # Mozhi MZX ABI adapter
native/rust/               # dependency-free Rust matrix primitive
sdk/include/mzx_abi.h      # vendored MZX ABI v1 header
sdk/mzx_value_helpers.c    # ABI value constructors and ownership helpers
tools/mzxpkg/              # MZXL container writer/verifier used by CI
python/linker/             # Python tensor/autograd and neural-network API
.github/workflows/         # test and tagged-release automation
```

The package structure follows the native-module conventions in
[`mozhi-cb/mz-http`](https://github.com/mozhi-cb/mz-http): ABI adapter,
manifest export metadata, MZX tooling, verification, and binary-only release
assets. The local `tools/mzxpkg` writer and SDK are MIT-licensed; see their
`LICENSE-MIT` files. The rest of this repository is under Apache-2.0.

## License

Apache-2.0 for Linker; vendored SDK and MZX packaging components include their
MIT license notices.
