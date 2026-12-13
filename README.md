# Linker

**Linker** is a small CPU-first neural library for Mozhi (`.mz`) with a Python
training API and native C/C++/Rust matrix primitives. It is an early prototype,
not a PyTorch or TensorFlow replacement: it has no GPU backend, data loaders,
serialization, or production-scale tensor kernels.

## Mozhi binary package

The MZX module exports `version()`, `relu(number)`,
`squared_error(prediction, target)`, and `matmul(left, right)`. `matmul` accepts
rectangular 2-D nested arrays and returns a nested array. Invalid native-module
inputs return a Mozhi error.

Use a Mozhi CLI release with MZX library imports and per-platform package
support (3.15.1 or newer). After a tagged release is published, install the
binary-only package locally:

```sh
mz i github:mozhi-cb/Linker@v0.3.0
```

Then use the native exports from Mozhi:

```mozhi
import linker

echo(linker.version())
echo(linker.relu(-2))
echo(linker.squared_error(3, 2))
echo(linker.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]))
```

The import name is `linker` (`[mzx].module`), and the package identity is
`linker` (`[package].name`). Releases install the verified MZX container,
manifest, and module metadata only; source files are excluded. The module is
native code and therefore runs with the privileges of the `mz` process—only
install packages from sources you trust.

## Building and testing the MZX module

Requirements: a C compiler, Python 3.11+ for the build helpers, and Go 1.21+
for the container writer. Cargo is needed only to run the Rust tests.

```sh
make test          # Python, C, C++, MZX ABI; Rust tests if Cargo is installed
make package       # build build/linker-linux-<arch>.mzx
make verify        # verify and inspect the container
make package-test  # extract, load, and test the packaged MZX payload
```

The MZX module uses Mozhi's ABI v1. The C ABI adapter delegates matrix
multiplication to the C core. C++ and Rust currently provide separate CPU
matrix primitives; they are not loaded by the MZX module yet.

## Automated releases

GitHub Actions runs checks on pushes and pull requests. Push a version tag to
build Linux x86-64 and ARM64 MZX containers and publish a GitHub Release:

```sh
git tag v0.3.0
git push origin v0.3.0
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
native/c/                  # float32 matrix kernel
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
