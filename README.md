<div align="center">
  <img src="linker.png" alt="Linker Logo">
</div>

# Linker

Linker provides native float32 tensor, neural-network, and reverse-mode autograd operations through its MZX ABI v1 module.

See [the native backend guide](docs/native-backend.md) for the C/MZX APIs, build requirements, CPU dispatch, limits, and benchmark procedure.

Linker is a small CPU-first neural library for Mozhi (`.mz`) with a Python training API and native C/C++/Rust matrix primitives.

It is an early prototype, not a PyTorch or TensorFlow replacement: it has no GPU backend, data loaders, serialization, or production-scale tensor kernels.

## Mozhi binary package

The MZX module preserves the original `version()`, scalar `relu(number)`, `squared_error(prediction, target)`, and `matmul(left, right)` functions.

It adds:

- Owned native float32 tensors
- Broadcasting and matrix operations
- Activations and losses
- Reverse-mode autograd
- Linear layers and SGD

The native implementation executes in C through MZX ABI v1. Python is not involved in tensor, training, or inference execution.

## Installation

Use Mozhi CLI 3.15.1 or newer.

```mz
mz i github:mozhi-cb/Linker@v0.4.0
```

## Mozhi usage

```mz
import linker

echo(linker.version())
echo(linker.relu(-2))
echo(linker.squared_error(3, 2))
echo(linker.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]))

let weight = linker.tensor_parameter([[2.0]])
let input = linker.tensor_create([[1.0]], false)
let target = linker.tensor_create([[0.0]], false)

let loss = linker.tensor_mse(
    linker.tensor_matmul(input, weight),
    target
)

linker.tensor_backward(loss)
echo(linker.tensor_grad(weight))

linker.optimizer_sgd_step(weight, 0.25)
echo(linker.tensor_data(weight))

linker.tensor_free_all()
```

### Training examples

Three MZ training examples compose native input, hidden, and output layers with backpropagation and SGD.

| Example              | Dataset                |
|----------------------|------------------------|
| `neural_math.mz`     | Synthetic data         |
| `iris_classifier.mz` | Real labeled Iris dataset |
| `bilingual-lm/`      | Tamil Wikipedia + Gutenberg classics (13M chars), 3-stage training |

```shell
mz examples/neural_math.mz
mz examples/iris_classifier.mz
```

## Documentation

- [Neural Math](docs/neural-math.md)
- [Iris Classifier](docs/iris-classifier.md)
- [Native Backend](docs/native-backend.md)
- [Tiny LM](docs/tiny-lm.md)
- [Bilingual LM (Tamil + English)](docs/bilingual-lm.md)

Image and icon recognition remain future work; no image pipeline is currently implemented.

## LINKM native model format

The proposed [LINKM native model package specification](docs/linkm-format.md) describes a data-only model package and MZX API design.

**Status:** The LINKM v1 writer/reader (`python/linker/linkm.py`) and the native `.lmt` tensor codec are implemented; the MZX-level model load/predict API is still future work (see [llm-roadmap.md](docs/llm-roadmap.md)).

The existing `MZXL/1` format remains the binary-only native-library container.

## Package identity

| Property         | Value              |
|------------------|--------------------|
| Import name      | `linker`           |
| Module identity  | `[mzx].module`     |
| Package identity | `linker`           |
| Package name     | `[package].name`   |
| ABI              | MZX ABI v1         |

Releases install the verified MZX container, manifest, and module metadata only. Source files are excluded.

The module is native code and therefore runs with the privileges of the `mz` process. Only install packages from sources you trust.

## Building and testing

**Requirements:**

- C compiler and POSIX dynamic loading support
- Go 1.21+ for MZX package writing
- Python for optional Python API/tests
- Cargo for optional Rust tests

```shell
make native-test
make test
make package
make verify
make package-test
make benchmark
```

| Command            | Purpose                                      |
|--------------------|----------------------------------------------|
| `make native-test` | Native tensor and MZX ABI tests              |
| `make test`        | Python, C, C++, MZX ABI and optional Rust tests |
| `make package`     | Build platform MZX container                 |
| `make verify`      | Verify and inspect container                 |
| `make package-test`| Container and ABI smoke tests                |
| `make benchmark`   | CPU matrix multiplication benchmark          |

## Automated releases

GitHub Actions runs checks on pushes and pull requests.

Push a version tag to build Linux x86-64 and ARM64 MZX containers and publish a GitHub Release.

```shell
git tag v0.4.0
git push origin v0.4.0
```

**The workflow:**

1. Checks tag against `mozhi.toml`.
2. Builds and tests both platforms.
3. Verifies the container and ABI exports.
4. Runs binary-only package smoke tests.
5. Publishes SHA-256 sidecars.
6. Publishes a combined release manifest.
7. Attaches platform-specific artifacts.

The x86-64 asset is also published as `linker.mzx`.

## Python quick start

The Python CPU implementation has no third-party runtime dependency.

```shell
PYTHONPATH=python python3 python/examples/train_linear.py
```

### Training example

```python
from linker import Linear, SGD, Sequential, Tensor, mse

model = Sequential(Linear(1, 1, seed=7))
optimizer = SGD(model.parameters(), lr=0.05)

x = Tensor([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
y = Tensor([[-3.0], [-1.0], [1.0], [3.0], [5.0]])

for _ in range(160):
    optimizer.zero_grad()
    loss = mse(model(x), y)
    loss.backward()
    optimizer.step()
```

The initial Python API includes:

- 2-D tensors
- Matrix multiplication
- Scalar and row-bias addition
- ReLU
- MSE
- Linear and Sequential layers
- SGD with eager reverse-mode autodiff

## Project layout

```
mozhi.toml
src/main.mz
module/metadata.json

native/
├── c/
├── cpp/
├── mzx/
└── rust/

sdk/
├── include/mzx_abi.h
└── mzx_value_helpers.c

tools/
└── mzxpkg/

python/
└── linker/

.github/
└── workflows/
```

## Project components

| Directory          | Description                                      |
|--------------------|--------------------------------------------------|
| `native/c/`        | Float32 tensor/autograd engine and CPU kernels   |
| `native/cpp/`      | C++ wrapper over C kernel                        |
| `native/mzx/`      | Mozhi MZX ABI adapter                            |
| `native/rust/`     | Dependency-free Rust matrix primitive            |
| `sdk/`             | MZX ABI v1 header and helpers                    |
| `tools/mzxpkg/`    | MZXL container writer/verifier                   |
| `python/linker/`   | Python tensor/autograd and neural-network API    |
| `.github/workflows/` | Tests and tagged-release automation            |

The package structure follows the native-module conventions in [mozhi-cb/mz-http](https://github.com/mozhi-cb/mz-http).

The local `tools/mzxpkg` writer and SDK are MIT-licensed. The rest of the repository is under Apache-2.0.

## License

- **Linker:** Apache-2.0
- **Vendored SDK and MZX packaging components:** MIT (with their respective license notices)
