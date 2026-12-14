---
title: Tiny language model
description: Train a next-character text-to-text model with Linker and publish it as a LINKM v1 package.
section: Guides
icon: sparkles
order: 12
---

# Tiny language model

Linker can now train a small **next-character language model** — a
text-to-text model that reads a short character context and predicts the
next character — and save the trained parameters as a LINKM v1 package.
This page shows the workflow end to end.

## Scope

This is an educational, CPU-scale language model, not a transformer or a
production LLM. It uses only the LINKM v1 sequential operator allowlist
(`linear`, `tanh`, `softmax`) and Linker's eager autograd:

```text
one-hot(context of C characters)  [batch, C*V]
  -> linear  weight [C*V, H], bias [1, H]
  -> tanh
  -> linear  weight [H, V], bias [1, V]
  -> logits  [batch, V]      training loss: mean cross-entropy
```

`V` is the vocabulary size (the sorted character set of the training text)
and `H` the hidden width. Sampling from the final `softmax` turns the
model into a text generator. There is no tokenizer, attention, KV cache,
or GPU backend; see the [LLM roadmap](llm-roadmap.md) for the full
transformer plan.

## What was added

- `python/linker/text.py` — `CharVocab` (character tokenizer), sliding
  context windows, one-hot expansion. Deterministic and dependency-free.
- `python/linker/tensor.py` — `cross_entropy(logits, targets)` with eager
  autograd, matching the native `linker_tensor_cross_entropy` semantics
  (mean over rows, probability-row targets).
- `python/linker/linkm.py` — LINKM v1 package writer and reader: manifest,
  architecture, `.lmt` tensor files (128-byte headers, little-endian,
  payload SHA-256), passive metadata, and a sorted integrity index. The
  reader validates the whole package before returning data and rejects
  corruption, traversal, unindexed files, unknown operators, and shape
  mismatches.
- `python/examples/train_tiny_lm.py` — end-to-end training example.
- `python/examples/generate_tiny_lm.py` — loads a package and samples text.

## Train and generate

The example is fully dependency-free and runs on the built-in excerpt:

```sh
PYTHONPATH=python python3 python/examples/train_tiny_lm.py
PYTHONPATH=python python3 python/examples/generate_tiny_lm.py \
    tiny-lm.linkm "To be" --chars 160 --temperature 0.7
```

Train on your own corpus by passing a UTF-8 text file:

```sh
PYTHONPATH=python python3 python/examples/train_tiny_lm.py corpus.txt my-model.linkm \
    --context 8 --hidden 128 --steps 2000
```

The trainer refuses to overwrite an existing `.linkm` destination, writes
tensors in sorted-name order, and records the character set as an optional
`extensions/vocab.txt` file plus the training facts in
`metadata/training.lm` — all passive data per the LINKM contract.

## Larger runs on the native engine

For heavier training, the same architecture can run on Linker's native C
engine (`linker_tensor` C API, AVX2 matmul on x86-64) through a small
ctypes driver: batches are built as float32 one-hot tensors, the loss is
`linker_tensor_cross_entropy`, gradients flow through
`linker_tensor_backward`, and `linker_tensor_sgd_step` updates the marked
parameters. A 183k-parameter model (context 10, hidden 256) reached a
held-out cross-entropy of **2.19 nats/char** on the Tiny Shakespeare
corpus (1.1 MB, 90/10 split, 6,000 SGD steps, seed 1337) in about seven
minutes on two sandbox vCPUs. The trained package is published as
[`Crossberry/linker-tiny-lm`](https://huggingface.co/Crossberry/linker-tiny-lm)
on Hugging Face. Treat that run as a demonstration of the engine and the
package format, not as a language-quality benchmark.

## Verification

- `make test` runs the Python suite, including LINKM round-trip and
  corruption-rejection tests (`python/tests/test_linkm.py`).
- The Python `.lmt` encoder was cross-checked byte-for-byte against the
  native C codec (`linker_linkm_tensor_encode`) on the published model's
  four tensors.
- Package digests can be verified independently:

```sh
cd linker-tiny-lm.linkm
sha256sum -c <(tail -n +2 integrity/sha256.lm | awk '{print $1"  "$3}')
```

LINKM packages are data-only: the reader interprets the versioned operator
allowlist and never executes package-provided code. Install or load
packages only from sources you trust.
