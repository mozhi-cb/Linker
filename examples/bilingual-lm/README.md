# Bilingual (Tamil + English) LM — pure-Mozhi training example

This example trains a bilingual next-codepoint language model **entirely in
Mozhi (.mz)** on the Linker native MZX engine. There is no Python in the
training, evaluation or sampling path: dataset loading, batch construction,
one-hot encoding, the forward and backward passes, SGD updates, checkpoint
writing and temperature sampling all happen in the `.mz` scripts.

The exported model is published on Hugging Face as
[Crossberry/linker-ta-en-lm](https://huggingface.co/Crossberry/linker-ta-en-lm)
(a LINKM v1 data package with a bilingual model card).

## Model

```
one-hot(context, 185) -> linear(2960 -> 256) -> tanh -> linear(256 -> 185) -> softmax
cross-entropy against the next codepoint
```

- 805,561 parameters, context 16 codepoints, vocab 185 codepoints
  (Tamil block + printable ASCII + punctuation)
- Same MLP shape as `docs/tiny-lm.md`, scaled up 4.4x and trained on a
  13M-character bilingual corpus

## Corpus

| Language | Source | Chars | License |
|---|---|---|---|
| Tamil | wikimedia/wikipedia `20231101.ta` (Tamil Wikipedia) | 8.0M | CC-BY-SA 3.0 |
| English | Project Gutenberg classics + tinyshakespeare | 5.0M | public domain |

12,744,352 train tokens, 4,352 validation tokens, shuffled with seed
20261214 (61.5% Tamil share).

## Pipeline

```
prep/download_corpora.py     (Python, offline only)  -> data/*.txt
prep/prep_ta_en_data.py      (Python, offline only)  -> data/*.mzt, vocab, prompts
train_stage1.mz              (Mozhi)                 -> out/w{1,2}.mzt, out/b{1,2}.mzt
train_stage2.mz              (Mozhi)                 -> refined checkpoints
train_stage3.mz              (Mozhi)                 -> final checkpoints
generate.mz                  (Mozhi)                 -> bilingual samples
```

The Python prep scripts are the only non-Mozhi code and run strictly offline,
before training; they emit MZT/1 float32 id streams that the .mz trainer
consumes. Everything after that point — including sampling — is pure Mozhi.

## Results

| Stage | Steps | LR | Val cross-entropy | Val accuracy |
|---|---|---|---|---|
| uniform baseline | — | — | 5.2204 | 0.54% |
| 1 | 4,000 | 0.30 | 2.1908 | 36.7% |
| 2 | 4,000 | 0.18 | 2.1135 | 38.7% |
| 3 | 4,000 | 0.09 | 2.0742 | 39.1% |

Training is fully deterministic (fixed-seed LCG batch offsets), so re-running
the three stages reproduces these numbers exactly.

Sample (temperature 0.8, Tamil prompt):

> ஒரு ஊரில் வில் நார்டங்கள்
> திரின் உடினப். எ8 புவின இசிம்பரும் மன்தன் தூனிர்சாக் காடியதில் ...

Syllable structure and agglutination look Tamil, but at 805k parameters the
text is not semantically coherent — this is a demonstration artifact, not a
production model.

## Running it

```bash
# 1. install Mozhi (>= 3.16) and register the Linker MZX package
mz install /path/to/Linker

# 2. build the corpus + MZT files (offline; writes mz-work/data/)
python3 prep/download_corpora.py
python3 prep/prep_ta_en_data.py

# 3. train three stages, then sample — all Mozhi
mz run train_stage1.mz
mz run train_stage2.mz
mz run train_stage3.mz
mz run generate.mz
```

On a modern AVX2 CPU each 4,000-step stage takes a few minutes.

## Files

- `train_stage1.mz` / `train_stage2.mz` / `train_stage3.mz` — the pure-.mz
  training loop (lr 0.30 / 0.18 / 0.09), including fixed validation grid
  evaluation and `.mzt` checkpointing
- `generate.mz` — pure-.mz temperature sampling with four bilingual prompts,
  decoding through the embedded 185-codepoint vocab
- `prep/download_corpora.py` — fetch Tamil Wikipedia parquet + Gutenberg texts
- `prep/prep_ta_en_data.py` — clean, budget, tokenize to MZT/1 id streams,
  emit vocab + seeded weight initializers
