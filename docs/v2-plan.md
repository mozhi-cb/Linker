# Linker v2 — Phase 0 audit and dependency map

Status: **Phase 0 complete, Phase 1 in progress.**
This document records the Phase 0 repository audit and the dependency map that
every later phase must follow. It is a planning document; behavioural specs
stay in the existing guides (`native-backend.md`, `linkm-format.md`,
`tiny-lm.md`, `bilingual-lm.md`, `llm-roadmap.md`).

## 1. Phase 0 audit (verified against origin/main `51caa22`)

### 1.1 Structure inventory (preserved as-is — highest-priority rule)

| Area | Path | Contents |
|---|---|---|
| C core | `native/c/src/tensor.c` (1088 lines), `linker.c`, `linkm_tensor_file.c`, `sha256.c` | F32 tensors, reverse-mode autograd, matmul kernel dispatch, LINKM `.lmt` codec, SHA-256 |
| C headers | `native/c/include/linker_tensor.h`, `linker.h`, `linker_linkm.h`, `linker_sha256.h` | public C API |
| MZX binding | `native/mzx/linker_module.c`, `tensor_api.c/.h` | MZX ABI v1 export table + tensor handle registry |
| MZX packaging | `module/metadata.json`, `mozhi.toml`, `tools/mzxpkg` (Go), `sdk/` | package identity `linker` v0.4.0, ABI 1 |
| Python (optional) | `python/linker/{tensor,nn,optim,text,linkm}.py`, `python/tests/` | eager reference engine + LINKM v1 writer/reader |
| Examples | `examples/*.mz`, `examples/bilingual-lm/` | neural_math, iris, bilingual LM |
| Tests | `native/c/tests/`, `tests/mzx_load_test.c`, `tests/mz*.test.mz`, `tests/package_test.sh` | C unit, MZX ABI, MZ-level, package tests |
| CI | `.github/workflows/{ci,Mz-linker,release}.yml` | `make test` + `make native-test` + `make package-test` on x86-64 and ARM, plus Mozhi CLI smoke tests |

### 1.2 API inventory (MZX exports, 43 symbols)

Constructors: `tensor_create`, `tensor_parameter`, `tensor_zeros`.
Reads: `tensor_data`, `tensor_shape`, `tensor_grad`, `tensor_get`, `tensor_live_count`.
Elementwise: `tensor_add/sub/mul/div`, unary set `relu…reciprocal`.
Shape: `tensor_reshape`, `tensor_slice`.
Compound: `tensor_matmul`, `tensor_linear`, `tensor_layer_norm`, `tensor_rms_norm`.
Losses: `tensor_mse`, `tensor_cross_entropy`.
Autograd/optim: `tensor_backward`, `tensor_zero_grad`, `optimizer_sgd_step`.
Lifecycle: `tensor_free`, `tensor_free_all`; plus scalar `matmul`, `relu`,
`squared_error`, `version`, `cpu_backend`.

### 1.3 Findings that drive Phase 1

1. **Lost native exports (regression).** The bilingual-LM example merged in
   PR #11 calls `tensor_one_hot`, `tensor_argmax`, `tensor_from_file`,
   `tensor_to_file`, `tensor_mark_parameter`. These exports exist in the
   installed MZX artifact from the training session, but the corresponding C
   source was never committed and is not on `main`. Phase 1 restores them in
   the existing modules with tests so the published pipeline no longer
   depends on a stale binary.
2. **Registry exhaustion hang (fixed in Phase 1).** The MZX handle registry
   probed for an empty slot without a bound. Training loops insert and free
   ~9 handles per step, so after a few hundred cycles every slot holds a live
   entry or tombstone and the next insert spins forever — the trainer stalled
   around step 31. The probe is now bounded, reuses tombstones, and grows the
   table only when every slot is genuinely live; a 400-cycle churn regression
   test covers it.
3. Autograd already accumulates gradients natively (`grad += delta`), so
   *gradient accumulation* needs no new engine code — only documentation plus
   a clipping helper.
4. The engine is F32-only by design (`linker_tensor.h` documents this).
   F16/BF16/integer storage and quantized formats are deferred to Phase 8,
   where they land together with block quantization; Phase 1 does not
   half-measure dtypes.
5. `mozhi.toml` uses section headers `[zx]` / `[zx.exports]`; the build and
   packaging tools accept them, so they are preserved untouched.
6. Ecosystem facts: Mozhi CLI 3.16.0; published models
   `Crossberry/linker-tiny-lm` and `Crossberry/linker-ta-en-lm` (805,561
   params, val CE 2.074, 39.1% next-codepoint accuracy) verified on
   Hugging Face during this audit.

## 2. Dependency map (spec section -> existing module -> extension)

| Spec area | Extends | Strategy |
|---|---|---|
| §4 Tensor ops: transpose, reduction | `native/c/src/tensor.c` (graph nodes), `native/mzx/tensor_api.c`, `module/metadata.json`, `mozhi.toml`, `python/linker/tensor.py` | new `NODE_TRANSPOSE`, `NODE_SUM`; new exports `tensor_transpose`, `tensor_sum` |
| §4 Tensor ops: one-hot, argmax (discrete) | same files | leaf (non-differentiable) ops `tensor_one_hot`, `tensor_argmax` |
| §4 Autograd: gradient clipping | `native/c/src/tensor.c` + MZX export | `linker_tensor_clip_grad_norm` in place on parameter gradients |
| §4 Tensor IO / checkpointing | `native/c/src/tensor.c` + MZX export | `tensor_from_file` / `tensor_to_file` reading and writing MZT/1 (the format the offline prep scripts already emit) |
| §4 Autograd: parameter promotion | same | `tensor_mark_parameter` promotes a loaded tensor to a trainable parameter |
| §4 Optimizers: Adam/AdamW | `native/c/src/tensor.c` (per-tensor m/v state), `python/linker/optim.py` | `optimizer_adam_step`, `optimizer_adamw_step`; SGD/momentum/RMSProp follow in later increments |
| §5 Layers, §6 Transformer | `tensor.c` op set + new `native/c/src/` ops as needed | embedding, RoPE, attention build on Phase 1 ops (matmul, softmax, sum, reshape) |
| §7 Tokenizer | new `python/linker/text.py` extension + MZ-level tokenizer | extend existing `text.py` (CharVocab) first, BPE later |
| §8 GGUF, §9 Quantization | `linkm_tensor_file.c` codec area + new focused modules | F16/blocked formats defined and tested before any GGUF claim |
| §10 LINKM v2 | `python/linker/linkm.py` + `native/c/src/linkm_tensor_file.c` | versioned, backward-compatible extension of LINKM v1 |
| §11 Training engine | `examples/bilingual-lm` loop patterns + optimizer exports | Mozhi training loops stay the execution engine |
| §12 Inference API | MZX export table (`linker.model_*`) | new exports, same module, ABI bump where required |
| §14 Playground, §15 Registry | optional Python tooling + CLI | never mandatory for training/inference |

## 3. Status ledger

- **Implemented + tested (Phase 1):** `tensor_transpose`, `tensor_sum`,
  `tensor_one_hot`, `tensor_argmax`, `tensor_from_file`, `tensor_to_file`,
  `tensor_mark_parameter`, `tensor_clip_grad_norm`, `optimizer_adam_step`,
  `optimizer_adamw_step` across C core, MZX exports and the Python reference
  engine; trailing-axis fold semantics for `tensor_linear` and
  `tensor_cross_entropy` (the one-hot contract the bilingual pipeline uses);
  the handle-registry bounded-probe fix with a churn regression test.
  Verified with C unit tests, the MZX ABI load test (51 exports), MZ-level
  tests through a freshly packaged MZX artifact, the Python suite, and a
  100-step smoke run of the published bilingual trainer.
- **Planned (next phases):** everything else in the map above, phase by
  phase, never skipping the regression suite.
