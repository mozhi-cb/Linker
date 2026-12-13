# LLM development roadmap

This roadmap separates implemented native functionality from work that is still required before Linker can train and run a GPT-style model. It is intentionally conservative: a passing tensor/ABI suite is not evidence of a trained language model.

## Current baseline (v0.4.0 development branch)

Implemented in the native C core and exposed through MZX ABI v1:

- Owned, contiguous row-major float32 tensors, rank 0–8, with an explicit maximum element count.
- Elementwise add/subtract/multiply/divide with trailing-axis broadcasting.
- Rank-2 matrix multiplication and a linear operator.
- ReLU, sigmoid, tanh, stable last-axis softmax, mean-squared error, and mean cross-entropy.
- Eager reverse-mode autograd for those operations, broadcast reductions, reshape, and slice; accumulated gradients; zeroing; scalar-loss backward; SGD.
- Scalar matmul reference plus runtime-dispatched AVX2 or AArch64 NEON matmul. Elementwise and backward kernels are currently scalar.
- MZX ABI v1 tensor handles, data/shape/gradient access, explicit free, and module-shutdown cleanup.

Existing C/C++/Rust/Python surfaces and legacy MZX exports remain in the repository. They are not interchangeable: MZX native model execution does not use Python, while the Python API is an optional reference implementation.

## Not implemented yet

The current native API is **not** a Transformer or LLM engine. It does not yet provide batched matrix multiplication, arbitrary-axis reductions, variance/norm operators, float64, a general module/parameter container, Embedding, Dropout, LayerNorm/RMSNorm, GELU/SiLU/SwiGLU, momentum/Adam/AdamW, clipping/schedulers, a tokenizer, a Transformer/GPT, causal attention, KV cache, checkpoint/model serialization, or autoregressive generation. FP16/BF16/INT8/INT4 and GGUF are also unsupported. Do not infer support from roadmap examples or planned names.

No GPT training run has been completed, and no claim of language-model loss reduction or learned text generation is made.

## Staged implementation plan

1. **Numerical core:** complete reductions, stable scalar math, transpose, batched matmul, and FP32 finite-difference coverage. Keep a portable scalar reference for every optimized path.
2. **Neural-network primitives:** implement and verify Linear, Embedding, normalization, activations/losses, and training-time Dropout. Add reusable parameter/module ownership only after tensor lifetime and mutation rules are explicit.
3. **Optimizers:** add momentum SGD, Adam, AdamW, clipping, warmup/cosine schedules, deterministic tests, and state serialization. Verify update equations against small hand-computed examples.
4. **Transformer:** implement causal masking, scaled dot-product attention, multi-head attention, positional/RoPE support, feed-forward blocks, and normalization; test no-future-token leakage and finite-difference gradients before model composition.
5. **Training and inference:** add token batches, next-token loss, deterministic mini-batch training, checkpoint round-trip, greedy/sampling decode, and cache-vs-full-context equivalence.
6. **Performance and formats:** optimize ARM64/x86 only after scalar correctness, benchmark each operation independently, then consider FP16/BF16/quantization and a documented native checkpoint format. GGUF remains separate interoperability work.
7. **Release acceptance:** train a small randomly initialized model on a tiny controlled corpus, record loss per step and the exact configuration, save/load it, and generate tokens using only the native MZX runtime. Publish only after this end-to-end acceptance and both architecture builds pass.

Each stage should land with executable tests and explicit limits. APIs should be added when their forward/backward behavior is implemented, not as placeholders.
