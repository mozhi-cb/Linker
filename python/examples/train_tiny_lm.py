"""Train a small next-character language model with Linker and save it as
a LINKM v1 package.

This example is fully dependency-free: it trains a one-hot context MLP
(context -> linear -> tanh -> linear -> softmax logits) using Linker's
pure-Python eager autograd, then serializes the trained parameters into a
validated ``.linkm`` directory package.

Usage:
    PYTHONPATH=python python3 python/examples/train_tiny_lm.py [text.txt] [out.linkm]

Without arguments it trains on a small built-in Shakespeare excerpt; pass a
UTF-8 text file (for example the Tiny Shakespeare corpus) for a larger run.
Larger inputs need more steps; tune --steps and --hidden accordingly.
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from linker import CharVocab, Linear, Sequential, Tensor, cross_entropy, next_char_windows, one_hot_row, write_linkm

EXCERPT = """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die, to sleep—
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to, 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep: perchance to dream: ay, there's the rub;
For in that sleep of death what dreams may come
When we have shuffled off this mortal coil,
Must give us pause: there's the respect
That makes calamity of so long life;
"""


def build_model(vocab_size, context, hidden, seed):
    return Sequential(
        Linear(context * vocab_size, hidden, seed=seed),
        Linear(hidden, vocab_size, seed=seed + 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default=None, help="training text file (UTF-8)")
    parser.add_argument("output", nargs="?", default="tiny-lm.linkm", help="output package path")
    parser.add_argument("--context", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    from linker import SGD

    text = open(args.text, encoding="utf-8").read() if args.text else EXCERPT
    vocab = CharVocab.from_text(text)
    ids = vocab.encode(text)
    windows = list(next_char_windows(ids, args.context))
    if len(windows) < args.batch:
        raise SystemExit("not enough text for one batch; provide a longer file")

    model = build_model(vocab.size, args.context, args.hidden, args.seed)
    optimizer = SGD(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    width = vocab.size

    print(f"vocab={vocab.size} context={args.context} hidden={args.hidden} "
          f"windows={len(windows)} steps={args.steps}")
    for step in range(1, args.steps + 1):
        batch = rng.sample(range(len(windows)), args.batch)
        inputs, targets = [], []
        for index in batch:
            ctx_ids, nxt = windows[index]
            inputs.append(one_hot_row(ctx_ids, width))
            row = [0.0] * width
            row[nxt] = 1.0
            targets.append(row)
        x = Tensor(inputs)
        t = Tensor(targets)
        optimizer.zero_grad()
        loss = cross_entropy(model(x), t)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"step {step:5d}  loss {loss.item():.4f}")

    layers = [
        {"operator": "linear", "input_width": args.context * vocab.size,
         "output_width": args.hidden, "weight": "hidden.weight", "bias": "hidden.bias"},
        {"operator": "tanh", "input_width": args.hidden, "output_width": args.hidden},
        {"operator": "linear", "input_width": args.hidden, "output_width": vocab.size,
         "weight": "output.weight", "bias": "output.bias"},
        {"operator": "softmax", "input_width": vocab.size, "output_width": vocab.size},
    ]
    hidden_weight = model.layers[0].weight
    hidden_bias = model.layers[0].bias
    output_weight = model.layers[1].weight
    output_bias = model.layers[1].bias
    tensors = {
        "hidden.weight": {"dtype": "F32", "shape": hidden_weight.shape, "data": hidden_weight.data},
        "hidden.bias": {"dtype": "F32", "shape": hidden_bias.shape, "data": hidden_bias.data},
        "output.weight": {"dtype": "F32", "shape": output_weight.shape, "data": output_weight.data},
        "output.bias": {"dtype": "F32", "shape": output_bias.shape, "data": output_bias.data},
    }
    vocab_text = "".join(_encode_char(ch) + "\n" for ch in vocab.chars)
    write_linkm(
        args.output, "linker_tiny_lm", layers, tensors,
        model_metadata={
            "producer": "linker-python-examples",
            "application": "next-character language model",
            "vocab_size": str(vocab.size),
            "context": str(args.context),
            "hidden": str(args.hidden),
        },
        training_metadata={
            "optimizer": "sgd",
            "learning_rate": str(args.lr),
            "steps": str(args.steps),
            "batch": str(args.batch),
            "seed": str(args.seed),
            "data_description": _encode_desc(os.path.basename(args.text)) if args.text else "built-in excerpt",
        },
        extension_files={"extensions/vocab.txt": vocab_text.encode("utf-8")},
    )
    print(f"wrote {args.output}")
    print("generate with: PYTHONPATH=python python3 python/examples/generate_tiny_lm.py "
          f"{args.output} SEED_PROMPT")


def _encode_char(ch):
    """Percent-encode one character: bytes outside [A-Za-z0-9._-] as %HH."""
    import re
    safe = re.compile(r"^[A-Za-z0-9._-]$")
    out = []
    for byte in ch.encode("utf-8"):
        c = chr(byte)
        out.append(c if safe.match(c) else f"%{byte:02X}")
    return "".join(out)


def _encode_desc(text):
    return _encode_char(text or "inline")


if __name__ == "__main__":
    main()
