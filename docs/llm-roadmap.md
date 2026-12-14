# Native AI engine roadmap

This document records the released native baseline and the work still required to turn Linker into a general tensor, neural-network, and LLM engine. Passing tensor, package, or ABI tests does not demonstrate successful GPT training or language generation; no such end-to-end run is claimed.

## Current baseline: v0.4.0 (released)

Implemented in the native C core and available through MZX ABI v1:

- Owned, contiguous row-major **float32** tensors; rank 0–8 and bounded element count; explicit reference-counted lifetime and MZX handle cleanup.
- Elementwise add/subtract/multiply/divide with trailing-axis broadcasting; rank-2 matmul and linear; reshape, positive-step slicing, and indexed reads.
- ReLU, sigmoid, tanh, exact erf-based GELU, SiLU, exp, natural log, sqrt, reciprocal, last-axis stable softmax and log-softmax.
- Last-axis layer norm and RMS norm with broadcastable scale, optional layer-norm bias, and positive finite epsilon.
- Equal-shape MSE and mean cross-entropy over rows of logits.
- Eager reverse-mode autodiff for implemented operators, broadcast gradient accumulation, scalar-loss backward, explicit gradient clearing, and SGD updates for marked parameters. Finite-difference tests cover extended unary and normalization gradients.
- Scalar CPU fallback plus runtime-selected AVX2 matmul on supported x86 and NEON matmul on AArch64. Other tensor and backward operations use scalar C.
- Binary-only platform-specific MZX packages, ABI/container verification, per-platform checksums and manifests, hosted x86-64 and ARM64 build/test jobs, and an actual published v0.4.0 release.
- Next.js documentation published at [mozhi-cb.github.io/Linker](https://mozhi-cb.github.io/Linker/).

The MZX implementation is native C and does not require Python at runtime. The separate Python package remains an optional reference surface. Existing legacy MZX exports (`version`, scalar `relu`, `squared_error`, and `matmul`) are retained.

## Phase status and remaining work

### 1. Upgrade and compatibility — released baseline; upgrade acceptance is being strengthened

ABI v1 compatibility, binary-only packaging, checksum verification, x86-64/AArch64 hosted builds, and legacy exports are present. Hosted CI installs v0.3.0 in an isolated Mozhi consumer, replaces it with v0.4.0, and executes both legacy and native MZ suites against the installed v0.4.0 package; this CLI install/upgrade smoke test passed on Ubuntu x86-64. Separate native package tests pass on x86-64 and ARM64. A dedicated rollback/partial-failure test remains open.

### 2. Tensor engine — partial

Float32 ownership, creation, broadcast arithmetic, rank-2 matmul, reshape, slicing, reads, activations, losses, and last-axis normalization are implemented. Float64, Int32, Int64, transpose, reductions (sum/mean/max/min), broader vector operations, and batched/arbitrary-rank matmul are not implemented.

### 3. Autograd engine — partial

Dynamic eager graphs, reverse-mode gradients, accumulation, zeroing, memory-managed graph edges, scalar-loss backward, and numerical checks for selected operations exist. There is no general-purpose gradient-checking framework yet; gradients for future operators must be validated before they are advertised.

### 4. CPU acceleration — partial

Runtime-safe AVX2 and AArch64 NEON dispatch is implemented for matmul, with a scalar fallback. The elementwise and autograd kernels are scalar. Cache-blocked tensor kernels, multithreading, and parallel elementwise operations are not implemented. Never call an ISA-specific kernel without a positive runtime/target capability check.

### 5. Neural network — partial

The native surface has a linear operation, activations, normalization, MSE/cross-entropy, and SGD. The examples include a synthetic addition fit and an Iris MLP that trains on 120 measured samples and evaluates 30 deterministic held-out samples using cross-entropy. The Iris MZ test checks a minimum held-out accuracy and lower held-out loss; this is an educational integration sample, not a benchmark or production-training claim. Reusable module/Sequential ownership, Embedding, Dropout, residual modules, Adam/AdamW, training/inference orchestration, and optimizer state are not implemented.

### 6. Transformer engine — not implemented

No attention, causal masking, RoPE, grouped-query attention, transformer block, feed-forward module, KV cache, prefill, or decode implementation is available.

### 7. LLM support — not implemented

No tokenizer/vocabulary integration, model configuration or weight loader, quantized-weight support, GGUF loader, context manager, or token generation exists. The original LINKM data-only package format has a published design draft, but no serializer or loader is implemented. GGUF and all untested model formats remain unsupported.

### Future vision and icon recognition — not implemented

Linker currently has no image decoder, image/CHW tensor contract, resize or normalization pipeline, convolution/pooling operators, image dataset loader, or vision model. Icon classification is a possible later application after those pieces exist. Before making any image/vision claim, define image layout and color semantics, implement and test the native operators, and run an end-to-end example on real labeled images. The current synthetic addition demo is not image support.

### 8. Mozhi API — native ABI surface available; higher-level composition is open

Mozhi can import the `linker` module and call the functions listed in the [native backend guide](native-backend.md). Do not assume the proposed `sequential`/layer-constructor syntax exists: only actual MZX exports are supported. Add higher-level APIs only after their native forward/backward behavior and MZ execution tests exist.

### 9. Testing and benchmarking — partial

C correctness tests, MZX ABI/load tests, finite-difference checks, local ASan/UBSan runs, scalar-reference matmul comparisons, hosted x86-64/ARM64 package tests, and installed-package MZ smoke tests exist. The neural-math and Iris training examples are included in that MZ acceptance path; the Iris case checks held-out classification/loss criteria. ThreadSanitizer coverage, a dedicated ARM cross-compilation matrix (in addition to native ARM hosted CI), per-operation performance comparisons, and documented repeatable multi-platform benchmark runs remain open. Do not invent benchmark results.

### 10. Release and documentation — v0.4.0 complete; later acceptance remains

The v0.4.0 release includes Linux x86-64 and ARM64 packages, sidecar SHA-256 checksums, and release manifests. The documentation site is deployed. The release workflow verifies the packages on both architectures. Expand Mozhi install/upgrade and real MZ execution tests for each future release. Do not call any LLM feature complete until a real model loads and an end-to-end run passes on the claimed platform.

## Next implementation order

1. Add rollback and partial-failure package-upgrade tests, while keeping the v0.3.0 → v0.4.0 installed-package MZ acceptance check in CI.
2. Add shape-safe reductions and transpose, with scalar references and finite-difference coverage where differentiable.
3. Add dtype support only with explicit storage, arithmetic, promotion, ABI, and test design; do not imply wider dtypes from float32 code.
4. Add reusable neural layers and optimizer state after tensor ownership/mutation rules are defined.
5. Implement attention and transformer primitives incrementally; test causal masking, gradients, and cache-vs-full-context equivalence.
6. Investigate model formats independently; claim a format only after representative test models load successfully.
7. Benchmark on x86-64 and ARM64 only after correctness, recording hardware, compiler, flags, dimensions, and methodology.

For every increment: inspect current implementation, make the smallest safe change, add regression tests, run the relevant architecture/package checks, and update this status before moving to the next phase.
