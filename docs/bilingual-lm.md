# Training a bilingual LM entirely in Mozhi

`docs/tiny-lm.md` introduced the next-codepoint MLP language model and the
LINKM v1 packaging flow. This document shows the next step: the same pipeline
scaled to a **bilingual Tamil + English corpus**, with the whole training loop
— batching, forward/backward, SGD, checkpointing, sampling — written in
**Mozhi (.mz)** and executed on the Linker native MZX engine. Python appears
only in the offline corpus-preparation step.

The trained artifact is published as
[Crossberry/linker-ta-en-lm](https://huggingface.co/Crossberry/linker-ta-en-lm)
with a LINKM v1 data package.

## Why an MLP, again

LINKM v1 whitelists `linear`, `relu`, `sigmoid`, `tanh`, `gelu`, `silu`,
`softmax` and `log_softmax`. There is no attention or embedding operator yet
(see `llm-roadmap.md`), so the trainable family is MLP-style maps. The
bilingual model keeps the tiny-lm topology and scales it:

```
one-hot(context, V) -> linear(ctx*V -> H) -> tanh -> linear(H -> V) -> softmax
```

with context 16, hidden 256 and vocab 185 codepoints — 805,561 parameters,
about 4.4x the English-only tiny LM.

## The training loop in .mz

Each stage script (`examples/bilingual-lm/train_stage{1,2,3}.mz`) is a single
Mozhi program:

1. Load the token stream and fixed validation grid:
   `tensor_from_file` -> `tensor_reshape` -> `tensor_slice` -> `tensor_one_hot`.
2. Mark the four parameter tensors with `tensor_mark_parameter`.
3. Per step: slice a random 64x16 window of ids, one-hot encode, run
   `tensor_linear -> tensor_tanh -> tensor_linear -> tensor_cross_entropy`,
   then `tensor_backward` and four `optimizer_sgd_step` calls.
4. Every 500 steps evaluate the fixed validation grid and report
   cross-entropy plus next-codepoint accuracy (`tensor_argmax`).
5. Checkpoint with `tensor_to_file` and assert `tensor_live_count() == 0` so
   no native tensor leaks.

```text
let pre = linker.tensor_linear(x, w1, b1)
let act = linker.tensor_tanh(pre)
let logits = linker.tensor_linear(act, w2, b2)
let loss = linker.tensor_cross_entropy(logits, y)
linker.tensor_backward(loss)
linker.optimizer_sgd_step(w1, lr)
```

Batch offsets come from an inline LCG with a fixed seed, which makes every
run bit-reproducible: re-running all three stages reproduces the exact
metrics below on any machine.

## Corpus

| Language | Source | Chars | License |
|---|---|---|---|
| Tamil | wikimedia/wikipedia `20231101.ta` (Tamil Wikipedia) | 8.0M | CC-BY-SA 3.0 |
| English | Project Gutenberg classics + tinyshakespeare | 5.0M | public domain |

Preprocessing keeps only Tamil-block codepoints, printable ASCII, newline and
space; the 185-type codepoint vocab is the union over the mixed corpus. The
offline prep scripts under `examples/bilingual-lm/prep/` emit MZT/1 float32
id streams, the vocab file, four prompt files and seeded weight
initializers — everything the .mz trainer reads.

## Metrics

| Stage | Steps | LR | Val cross-entropy | Val accuracy |
|---|---|---|---|---|
| uniform baseline | — | — | 5.2204 | 0.54% |
| 1 | 4,000 | 0.30 | 2.1908 | 36.7% |
| 2 | 4,000 | 0.18 | 2.1135 | 38.7% |
| 3 | 4,000 | 0.09 | 2.0742 | 39.1% |

The model reaches 2.074 nats/codepoint over a 185-class bilingual vocab —
the same regime as the English-only tiny LM (2.188 nats over 65 classes),
despite a three-times larger output space and a much more heterogeneous
corpus.

## Sampling and packaging

`examples/bilingual-lm/generate.mz` reloads the checkpoints and temperature-samples
220 codepoints per prompt in pure .mz, with an inverse-CDF sampler over the
softmax logits and the vocab embedded as an array. Prompting in Tamil yields
Tamil text, prompting in English yields English text.

The final checkpoints are packaged by the same triple-verified LINKM v1 flow
as tiny-lm: reload round-trip bit-exact against the .mzt files the MZ trainer
wrote, native C codec re-encode byte-identical, and an independent SHA-256
check of all 9 package files.

## Reproducing

```bash
mz install /path/to/Linker          # register the MZX package
python3 examples/bilingual-lm/prep/download_corpora.py
python3 examples/bilingual-lm/prep/prep_ta_en_data.py
mz run examples/bilingual-lm/train_stage1.mz
mz run examples/bilingual-lm/train_stage2.mz
mz run examples/bilingual-lm/train_stage3.mz
mz run examples/bilingual-lm/generate.mz
```
