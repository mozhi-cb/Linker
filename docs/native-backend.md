# Native tensor and neural-network backend

Linker keeps its `linker` MZX package identity and MZX ABI v1 descriptor. Tensor storage, kernels, activation/loss evaluation, reverse-mode differentiation, and SGD execute in C; the MZX module does not call Python. Existing `matmul`, scalar `relu`, `squared_error`, and `version` exports remain available. The `linker` Python package remains a separate optional reference/training surface.

## Build and test without Python

The native C and MZX ABI suites can be built with a C11 compiler and a POSIX loader:

```sh
make native-test
```

The complete existing `make test` also runs the optional Python and C++/Rust language suites. Creating an MZX container uses the Go package writer and does not require Python:

```sh
make package-test
```

The build selects the platform-specific artifact name from `mozhi.toml`; native code is compiled for the host architecture. The release workflow builds and verifies Linux x86-64 and AArch64 packages separately. Each artifact is architecture-specific; it is not a universal binary.

## C API

Include `native/c/include/linker_tensor.h` and link `native/c/src/tensor.c`, `native/c/src/linker.c`, and the platform math library (`-lm` on Unix-like systems). Tensors own contiguous row-major `float` storage. `linker_tensor_new` copies its input; `linker_tensor_retain`/`linker_tensor_release` manage atomic reference counts. Every successful constructor returns one caller-owned reference. Graph edges retain their differentiable inputs, so a graph remains alive until its output and any other retained handles have been released.

Limits are explicit: rank is at most 8 and a tensor contains at most 16,777,216 elements. A scalar has rank zero and one element. Dimensions are positive. The current matmul and linear operators accept rank-2 matrices only. Binary elementwise arithmetic supports NumPy-style trailing-axis broadcasting. `reshape` preserves element count; `slice` uses a positive step and a nonempty half-open interval `[start, stop)`; `get` accepts one index per dimension.

The available elementwise operations are add, subtract, multiply, and divide. Division by zero and non-finite forward results return errors. Elementwise activations and functions are ReLU, sigmoid, tanh, exact erf-based GELU, SiLU, exp, natural log, square root, and reciprocal; log, square root, and reciprocal validate their domains. Softmax and numerically stable log-softmax operate over the last axis. Layer normalization and RMS normalization also operate over the last axis, with broadcastable scale and (for layer norm) optional bias parameters and a positive finite epsilon. Losses are mean-squared error (equal shapes) and mean cross-entropy over rows of logits, with nonnegative target distributions summing to one. `linear` computes `input[batch,in] * weight[in,out]` and optionally adds a broadcastable bias. Parameters are explicitly marked at construction; SGD only updates marked parameters and requires a finite positive learning rate.

`linker_tensor_backward` requires a differentiable scalar output. Gradients accumulate until `linker_tensor_zero_grad` is called. The reverse pass covers elementwise operations and broadcast reductions, matrix multiplication, activations, softmax/log-softmax, layer/RMS normalization, both losses, reshape, and slice. The current implementation is eager: it stores each result tensor and its graph links; it is not a lazy compiler or an in-place tensor API. Concurrent mutation/backward on the same graph is not supported.

## MZX ABI v1 exports

Tensor constructors and operations are exported from the existing `linker` module. A tensor returned to Mozhi is an opaque map containing an implementation tag, a handle, shape metadata, and parameter/gradient flags. Treat the entire value as opaque; pass it back to Linker rather than editing its fields. `tensor_data` and `tensor_grad` return copied nested numeric arrays. `tensor_shape` returns a copied integer array; `tensor_get` returns one scalar. The ABI v1 value model has no custom-object finalizer, so handles must be explicitly released with `tensor_free`; `tensor_free_all` releases all active handles owned by the module. Module shutdown also releases them.

Available operations are `tensor_create(data, requires_grad=false)`, `tensor_parameter(data)`, `tensor_zeros(shape, requires_grad=false)`, `tensor_data`, `tensor_shape`, `tensor_grad`, `tensor_get`, `tensor_reshape`, `tensor_slice`, `tensor_add`, `tensor_sub`, `tensor_mul`, `tensor_div`, `tensor_matmul`, `tensor_linear`, `tensor_relu`, `tensor_sigmoid`, `tensor_tanh`, `tensor_gelu`, `tensor_silu`, `tensor_exp`, `tensor_log`, `tensor_sqrt`, `tensor_reciprocal`, `tensor_softmax`, `tensor_log_softmax`, `tensor_layer_norm(input, scale, bias_or_null, epsilon)`, `tensor_rms_norm(input, scale, epsilon)`, `tensor_mse`, `tensor_cross_entropy`, `tensor_backward`, `tensor_zero_grad`, `optimizer_sgd_step`, `tensor_transpose`, `tensor_sum`, `tensor_one_hot(ids, classes)`, `tensor_argmax` (returns `[groups, 1]`), `tensor_from_file(path)` and `tensor_to_file(tensor, path)` (MZT/1 format), `tensor_mark_parameter`, `tensor_clip_grad_norm(parameter, max_norm)`, `optimizer_adam_step(parameter, lr)`, `optimizer_adamw_step(parameter, lr, weight_decay)`, `tensor_free`, `tensor_free_all`, and `tensor_live_count`. `tensor_linear` keeps the leading axis as the batch and flattens every remaining axis into the feature row (`[batch, d1, ..., dn] -> [batch, in]`), and `tensor_cross_entropy` folds both operands to `[groups, classes]` for the same convention. `cpu_backend()` reports the selected implementation (`avx2`, `neon`, or `scalar`). Existing ABI v1 exports and descriptor version remain compatible.

## CPU dispatch and scope

The scalar matmul is the portable baseline. On supported x86 builds, an AVX2-targeted kernel is called only after runtime CPU feature detection. On AArch64, the NEON kernel is used when the platform reports Advanced SIMD support (mandatory for the baseline AArch64 profile). Other targets use scalar code. There are no GPU kernels and no GPU execution claims. The elementwise/autograd paths currently use portable scalar C; SIMD dispatch currently applies to matrix multiplication only.

## Benchmarks

Run `make benchmark` to time the active native matmul backend after warm-up and compare its output against a scalar reference. The benchmark prints the detected backend, dimensions, iteration count, elapsed time, and effective throughput for that run. Results are hardware/compiler/build dependent; one machine's timing is not a cross-architecture claim. No performance claim is made without recording those run details.
