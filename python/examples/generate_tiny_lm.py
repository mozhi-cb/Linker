"""Generate text continuations from a LINKM v1 next-character model package.

Loads a ``.linkm`` package written by ``train_tiny_lm.py`` (or any package
with the one-hot MLP architecture: linear -> tanh -> linear -> softmax),
validates it, and samples characters from the softmax output.

Usage:
    PYTHONPATH=python python3 python/examples/generate_tiny_lm.py PACKAGE.linkm [PROMPT] [--chars N] [--temperature T] [--seed S]
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from linker import Linear, Tensor, read_linkm


def _layer_weight(model, name):
    if name is None:
        return None
    spec = model["tensors"].get(name)
    if spec is None:
        raise SystemExit(f"package does not contain tensor {name!r}")
    return Tensor(_rows(spec["data"], spec["shape"]), requires_grad=False)


def _rows(flat, shape):
    rows, cols = shape
    return [flat[r * cols:(r + 1) * cols] for r in range(rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", help="path to a .linkm package")
    parser.add_argument("prompt", nargs="?", default="", help="seed prompt")
    parser.add_argument("--chars", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model = read_linkm(args.package)
    arch = model["architecture"]
    layers = arch["layers"]
    if [layer["operator"] for layer in layers] != ["linear", "tanh", "linear", "softmax"]:
        raise SystemExit("this generator expects the linear/tanh/linear/softmax MLP architecture")
    context = layers[0]["input_width"] // _vocab_size(model)
    hidden = layers[0]["output_width"]
    vocab = _vocab(model)

    hidden_layer = Linear(context * vocab.size, hidden)
    hidden_layer.weight = _layer_weight(model, layers[0]["weight"])
    hidden_layer.bias = _layer_weight(model, layers[0]["bias"])
    output_layer = Linear(hidden, vocab.size)
    output_layer.weight = _layer_weight(model, layers[2]["weight"])
    output_layer.bias = _layer_weight(model, layers[2]["bias"])

    prompt = args.prompt if args.prompt else vocab.decode([len(vocab.chars) // 2])
    rng = random.Random(args.seed)
    generated = list(prompt)
    window = prompt[-context:] if len(prompt) >= context else prompt.rjust(context, " ")

    for _ in range(args.chars):
        ids = vocab.encode(window)
        inputs = [_one_hot(ids, context, vocab.size)]
        logits = output_layer(hidden_layer(Tensor(inputs)))
        values = logits.data
        maximum = max(values)
        probs = [pow(2.718281828459045, (v - maximum) / max(args.temperature, 1e-6)) for v in values]
        total = sum(probs)
        pick, acc = rng.random() * total, 0.0
        chosen = vocab.size - 1
        for index, p in enumerate(probs):
            acc += p
            if acc >= pick:
                chosen = index
                break
        ch = vocab.decode([chosen])
        generated.append(ch)
        window = window[1:] + ch

    print("".join(generated))


def _one_hot(ids, context, width):
    row = [0.0] * (context * width)
    for slot, token in enumerate(ids[-context:]):
        row[slot * width + token] = 1.0
    return row


def _vocab(model):
    try:
        raw = open(os.path.join(model["path"], "extensions/vocab.txt"), "rb").read().decode("utf-8")
    except FileNotFoundError:
        raise SystemExit("package has no extensions/vocab.txt; cannot rebuild the character set")

    from linker import CharVocab
    chars = []
    for line in raw.split("\n"):
        if not line:
            continue
        chars.append(_decode_vocab_entry(line))
    return CharVocab(chars)


def _decode_vocab_entry(line):
    """Decode one vocab line: safe bytes verbatim, %HH escapes as UTF-8 bytes."""
    raw = bytearray()
    index = 0
    while index < len(line):
        ch = line[index]
        if ch == "%":
            hexpart = line[index + 1:index + 3]
            if len(hexpart) != 2 or any(c not in "0123456789ABCDEF" for c in hexpart):
                raise SystemExit(f"malformed vocab entry: {line!r}")
            raw.append(int(hexpart, 16))
            index += 3
        elif all(c.isascii() and (c.isalnum() or c in "._-") for c in ch):
            raw.extend(ch.encode("utf-8"))
            index += 1
        else:
            raise SystemExit(f"malformed vocab entry: {line!r}")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"vocab entry is not valid UTF-8: {line!r}") from exc


def _vocab_size(model):
    return len(_vocab(model).chars)


if __name__ == "__main__":
    main()
