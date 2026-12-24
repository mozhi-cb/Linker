"""Prepare the bilingual Tamil + English training corpus for the MZ trainer.

Pipeline (offline data engineering; the training itself runs in .mz):
1. Clean Tamil Wikipedia articles (wikimedia/wikipedia 20231101.ta) and
   Project Gutenberg English classics.
2. Keep only Tamil-block codepoints, printable ASCII, newline and space.
3. Shuffle articles with a fixed seed, take per-language character budgets.
4. Build a codepoint-level vocab from the combined corpus (cap 480 types).
5. Encode to MZT/1 float32 id streams: train, val (256*ctx exact), prompts.
6. Emit seeded MLP weight-initialisation tensors (W1/b1/W2/b2).
7. Write vocab.json, corpus_stats.json and vocab.mz for the MZ generator.

MZT/1 format: b"MZT1" + u32 LE rank + rank x u32 LE dims + f32 LE row-major data.
"""
import json
import math
import pathlib
import random
import struct

import pyarrow.parquet as pq

DATA = pathlib.Path("/home/z/my-project/data")
OUT = pathlib.Path("/home/z/my-project/mz-work/data")
OUT.mkdir(parents=True, exist_ok=True)

CTX = 16
VAL_WINDOWS = 256
VOCAB_CAP = 480
TAMIL_CHAR_BUDGET = 8_000_000
ENGLISH_CHAR_BUDGET = 5_000_000
SEED = 20261214

EN_BOOKS = ["pride_and_prejudice", "adventures_of_sherlock_holmes",
            "alice_in_wonderland", "dracula", "war_and_peace", "frankenstein"]


def mzt_write(path: pathlib.Path, values) -> None:
    values = [float(v) for v in values]
    rank = 1
    dims = [len(values)]
    with open(path, "wb") as fh:
        fh.write(b"MZT1")
        fh.write(struct.pack("<I", rank))
        fh.write(struct.pack(f"<{rank}I", *dims))
        fh.write(struct.pack(f"<{len(values)}f", *values))


def clean_tamil(text: str) -> str:
    import re
    text = re.sub(r"\[\d+\]", "", text)          # strip [1] style citations
    text = re.sub(r"\[\w*\]\]", "", text)        # strip leftover wiki links
    out = []
    for ch in text:
        code = ord(ch)
        if 0x0B80 <= code <= 0x0BFF:             # Tamil block incl. digits/grantha
            out.append(ch)
        elif code == 0x0A:                       # newline
            out.append("\n")
        elif code == 0x09:
            out.append(" ")
        elif 0x20 <= code <= 0x7E:               # printable ASCII
            out.append(ch)
        elif code in (0x0D, 0xA0, 0x200C, 0x200D):
            out.append(" ")
        # everything else (other scripts, emoji, symbols) is dropped
    s = "".join(out)
    s = s.replace("\r", "")
    lines = [ln.strip() for ln in s.split("\n")]
    s = "\n".join(lines)
    while "\n\n\n" in s:
        s = s.replace("\n\n\n", "\n\n")
    return s


def clean_english(text: str) -> str:
    import re
    start = text.find("*** START OF")
    if start >= 0:
        text = text[text.find("\n", start) + 1:]
    end = text.find("*** END OF")
    if end >= 0:
        text = text[:end]
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def tamil_corpus() -> str:
    table = pq.read_table(DATA / "tawiki-0.parquet", columns=["title", "text"])
    texts = table.column("text").to_pylist()
    rng = random.Random(SEED)
    order = list(range(len(texts)))
    rng.shuffle(order)
    parts, total = [], 0
    for idx in order:
        cleaned = clean_tamil(texts[idx])
        if len(cleaned) < 400:                    # skip stubs
            continue
        parts.append(cleaned)
        total += len(cleaned)
        if total >= TAMIL_CHAR_BUDGET:
            break
    corpus = "\n\n".join(parts)
    return corpus[:TAMIL_CHAR_BUDGET]


def english_corpus() -> str:
    parts = []
    for name in EN_BOOKS:
        raw = (DATA / f"gutenberg-{name}.txt").read_text(encoding="utf-8", errors="ignore")
        parts.append(clean_english(raw))
    parts.append((DATA / "tinyshakespeare.txt").read_text(encoding="utf-8"))
    corpus = "\n\n".join(parts)
    return corpus[:ENGLISH_CHAR_BUDGET]


def main() -> None:
    ta = tamil_corpus()
    en = english_corpus()
    print(f"tamil chars: {len(ta):,}  english chars: {len(en):,}")

    combined = ta + "\n\n" + en
    from collections import Counter
    counts = Counter(combined)
    if len(counts) > VOCAB_CAP:
        keep = [ch for ch, _ in counts.most_common(VOCAB_CAP - 1)]
    else:
        keep = list(counts)
    if "\n" not in keep:
        keep.append("\n")
    keep = sorted(set(keep))
    c2i = {ch: i for i, ch in enumerate(keep)}
    unk = c2i[" "]                              # rare codepoints map to space
    vocab = len(keep)
    print(f"vocab size: {vocab}")
    ta_ids = [c2i.get(ch, unk) for ch in ta]
    en_ids = [c2i.get(ch, unk) for ch in en]

    # Split: last 2% of each language stream goes to validation.
    ta_cut = int(len(ta_ids) * 0.98)
    en_cut = int(len(en_ids) * 0.98)
    train_ids = ta_ids[:ta_cut] + en_ids[:en_cut]
    val_ids = ta_ids[ta_cut:] + en_ids[en_cut:]
    val_ids = val_ids[:VAL_WINDOWS * (CTX + 1)]  # exact multiple; windows + targets
    while len(val_ids) < VAL_WINDOWS * (CTX + 1):
        val_ids.append(unk)
    train_ids = train_ids + val_ids              # no orphan tail; train may reuse
    print(f"train tokens: {len(train_ids):,}  val tokens: {len(val_ids):,}")

    mzt_write(OUT / "train_tokens.mzt", train_ids)
    mzt_write(OUT / "val_tokens.mzt", val_ids)

    # Seed prompts (>= CTX chars, left-padded with newline).
    prompts = {
        "prompt_en_1": "Once upon a time ",
        "prompt_en_2": "The king said to ",
        "prompt_ta_1": "தமிழ் மொழி ",
        "prompt_ta_2": "ஒரு ஊரில் ",
    }
    for name, text in prompts.items():
        text = ("\n" * max(0, CTX - len(text))) + text
        mzt_write(OUT / f"{name}.mzt", [c2i.get(ch, unk) for ch in text])

    # Seeded MLP initialisation: linear(tanh) MLP, Xavier-style scales.
    rng = random.Random(SEED + 1)
    in_dim = CTX * vocab
    hidden = 256
    w1 = [rng.gauss(0.0, 1.0 / math.sqrt(in_dim)) for _ in range(in_dim * hidden)]
    b1 = [0.0] * hidden
    w2 = [rng.gauss(0.0, 1.0 / math.sqrt(hidden)) for _ in range(hidden * vocab)]
    b2 = [0.0] * vocab
    with open(OUT / "w1_init.mzt", "wb") as fh:
        fh.write(b"MZT1"); fh.write(struct.pack("<I", 2))
        fh.write(struct.pack("<2I", in_dim, hidden))
        fh.write(struct.pack(f"<{len(w1)}f", *w1))
    with open(OUT / "w2_init.mzt", "wb") as fh:
        fh.write(b"MZT1"); fh.write(struct.pack("<I", 2))
        fh.write(struct.pack("<2I", hidden, vocab))
        fh.write(struct.pack(f"<{len(w2)}f", *w2))
    mzt_write(OUT / "b1_init.mzt", b1)
    mzt_write(OUT / "b2_init.mzt", b2)

    stats = {
        "tamil_chars": len(ta), "english_chars": len(en),
        "train_tokens": len(train_ids), "val_tokens": len(val_ids),
        "val_windows": VAL_WINDOWS, "context": CTX, "vocab": vocab,
        "hidden": hidden, "parameters": in_dim * hidden + hidden + hidden * vocab + vocab,
        "seed": SEED, "unk_id": unk,
        "tamil_share": round(len(ta) / (len(ta) + len(en)), 4),
        "uniform_ce": round(math.log(vocab), 4),
    }
    (OUT / "corpus_stats.json").write_text(json.dumps(stats, indent=2))
    (OUT / "vocab.json").write_text(json.dumps(
        {"chars": keep, "id_to_char": {str(i): ch for i, ch in enumerate(keep)}},
        ensure_ascii=False, indent=1))

    # vocab.mz lets the MZ generator decode ids to characters.
    def mz_escape(ch: str) -> str:
        if ch == "\n":
            return "\\n"
        if ch == "\"":
            return "\\\""
        if ch == "\\":
            return "\\\\"
        return ch
    lines = ["// Codepoint vocab for the bilingual linker LM (generated).",
             "pub let vocab_chars = ["]
    rows = [", ".join(f"\"{mz_escape(ch)}\"" for ch in keep[i:i + 8])
            for i in range(0, len(keep), 8)]
    lines.append(",\n".join("    " + r for r in rows))
    lines.append("]\n")
    (OUT / "vocab.mz").write_text("\n".join(lines))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
