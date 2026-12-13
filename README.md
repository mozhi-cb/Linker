# Linker

**Linker** is an early, CPU-first neural-network library prototype for the Mozhi
(`.mz`) ecosystem. The first increment gives the project a working Python
training path and small native matrix-multiplication implementations in C,
C++, and Rust. It is an educational foundation—not a PyTorch/TensorFlow
replacement: it currently has no GPU backend, data loaders, serialization, or
production-scale tensor kernels.

## Current layout

```text
.
├── mozhi.toml                 # Mozhi package metadata
├── src/main.mz                # current Mozhi package entry/starter API
├── python/
│   ├── linker/                # eager Tensor/autograd, layers, SGD
│   ├── tests/
│   └── examples/train_linear.py
├── native/
│   ├── c/                     # float32 row-major C ABI kernel + tests
│   ├── cpp/                   # C++ Matrix wrapper over the C kernel
│   └── rust/                  # dependency-free Rust Matrix primitive
├── examples/                  # Mozhi package example
├── tests/                     # Mozhi package tests
└── Makefile                   # Python, C, C++, and optional Rust checks
```

The Python engine is the first end-to-end model API. C exposes a small stable
kernel function, C++ wraps that ABI, and Rust contains a safe CPU matrix type.
These are currently separate language surfaces; Python/Mozhi do not yet load
the native libraries automatically.

## Python quick start

No third-party Python dependency is required. From the repository root:

```sh
PYTHONPATH=python python3 python/examples/train_linear.py
```

A minimal training loop:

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

The initial Python API includes 2-D `Tensor` values, matrix multiplication,
addition with scalar/row-bias broadcasting, ReLU, MSE, `Linear`, `Sequential`,
and SGD. Gradients are computed eagerly with a small reverse-mode autograd
graph.

## Native checks

```sh
make test
```

This runs Python unit tests and compiles/runs the C and C++ tests with the
system compiler. Rust tests run when `cargo` is installed; otherwise the
Makefile reports that they were skipped. The C++ wrapper calls the C ABI
kernel. The Rust implementation is an independent, dependency-free CPU
reference for matrix multiplication.

## Mozhi package

The Mozhi package exposes scalar `relu(value)` and `squared_error(prediction,
target)` helpers in `src/main.mz`, with examples and tests. Its manifest names
`src/main.mz` as the package entry point. These `.mz` helpers are not yet
connected to the Python or native tensor engines; the trainable 2-D model API
currently runs in Python. A future integration step can add a stable C ABI
adapter and expose tensor/model operations to Mozhi.

Mozhi's package imports and richer value features are documented for the
interpreter. The experimental native compiler's documented baseline is much
smaller (scalar Number/Bool/literal String, with limited numeric functions),
so do not assume this package's map-based error returns, dynamic strings, or
package imports work in that native engine. Check the installed CLI's version
and engine support before running the `.mz` examples.

## Design notes from `mz-http`

The layout borrows the useful separation in
[`mozhi-cb/mz-http`](https://github.com/mozhi-cb/mz-http): package manifest,
source, examples, and tests are kept distinct. `mz-http` additionally has C
headers/SDK files, module export metadata, tools for MZX containers, and
release CI because it ships a compiled native module. Linker now has a native
area too, but deliberately does not copy its binary-release machinery until
there is a real cross-platform package artifact to publish.

## License

MIT. See [LICENSE](LICENSE).
