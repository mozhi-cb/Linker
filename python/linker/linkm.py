"""LINKM v1 model-package writer and reader for Linker's Python backend.

Implements the LINKM v1 contract documented in ``docs/linkm-format.md``:

- ``manifest.lm``: tab-separated records with tensor and metadata index.
- ``architecture.lm``: ordered sequential layers from the v1 operator
  allowlist (linear, relu, sigmoid, tanh, gelu, silu, softmax, log_softmax).
- ``tensors/*.lmt``: 128-byte little-endian v1 tensor headers with F32/F64
  payloads and payload SHA-256.
- ``metadata/*.lm``: passive, non-executable model/training facts.
- ``integrity/sha256.lm``: sorted digest index over every package file
  except the index itself.

The reader validates the whole package (digests, grammar, tensor headers,
shape agreement, allowlisted operators) before returning any data, matching
the documented "validate everything, then load" behaviour. This module is
pure Python and dependency-free; it is a reference implementation that
publishes packages such as the tiny text-to-text language model, and the
native C/MZX loader described in the format document supersedes it later.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import struct
import tempfile

MANIFEST_HEADER = "LINKM-MANIFEST"
ARCHITECTURE_HEADER = "LINKM-ARCHITECTURE"
MODEL_META_HEADER = "LINKM-MODEL"
TRAINING_META_HEADER = "LINKM-TRAINING"
SHA256_HEADER = "LINKM-SHA256"
TENSOR_MAGIC = b"LINKMTN\x00"
TENSOR_HEADER_SIZE = 128
MAX_RANK = 8
MAX_ELEMENTS = 16_777_216
MAX_TENSORS = 4096
MAX_LINE = 4096
ALLOWED_OPERATORS = {"linear", "relu", "sigmoid", "tanh", "gelu", "silu", "softmax", "log_softmax"}
ACTIVATION_OPERATORS = ALLOWED_OPERATORS - {"linear"}
DTYPE_IDS = {"F32": 1, "F64": 2}
DTYPE_NAMES = {1: "F32", 2: "F64"}
DTYPE_WIDTHS = {"F32": 4, "F64": 8}
NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,126}$")
SAFE_BYTE = re.compile(r"^[A-Za-z0-9._-]+$")


class LinkmError(ValueError):
    """Raised for any LINKM package validation or format failure."""


def _encode_field(text: str) -> str:
    """Percent-encode bytes outside [A-Za-z0-9._-] as uppercase %HH."""
    raw = text.encode("utf-8")
    out = []
    for byte in raw:
        ch = chr(byte)
        if SAFE_BYTE.match(ch):
            out.append(ch)
        else:
            out.append(f"%{byte:02X}")
    return "".join(out)


def _decode_field(field: str) -> str:
    raw = bytearray()
    i = 0
    while i < len(field):
        ch = field[i]
        if ch == "%":
            hexpart = field[i + 1:i + 3]
            if len(hexpart) != 2 or not re.fullmatch(r"[0-9A-F]{2}", hexpart):
                raise LinkmError(f"malformed percent escape in field: {field!r}")
            raw.append(int(hexpart, 16))
            i += 3
        elif ch in "\t\r\n\x00":
            raise LinkmError(f"forbidden control byte in field: {field!r}")
        else:
            raw.extend(ch.encode("utf-8"))
            i += 1
    return raw.decode("utf-8")


def _check_line(line: str) -> None:
    if len(line.encode("utf-8")) > MAX_LINE:
        raise LinkmError("record exceeds the 4096-byte line limit")
    if "\t" not in line and line:
        pass  # single-field lines are not produced by this writer
    if "%" in line:
        _decode_field(line.split("\t", 1)[-1]) if "\t" in line else _decode_field(line)


def _records(path_kind: str, version: int, rows) -> bytes:
    lines = [f"{path_kind}\t{version}"]
    for row in rows:
        line = "\t".join(row)
        if len(line.encode("utf-8")) > MAX_LINE:
            raise LinkmError("record exceeds the 4096-byte line limit")
        for field in row[1:]:
            if "%" in field:
                _decode_field(field)
        lines.append(line)
    text = "\n".join(lines) + "\n"
    cap = 4 * 1024 * 1024 if path_kind == MANIFEST_HEADER else 1024 * 1024
    if len(text.encode("utf-8")) > cap:
        raise LinkmError(f"{path_kind} file exceeds its size cap")
    return text.encode("utf-8")


def _encode_tensor(name: str, dtype: str, shape, values) -> bytes:
    """Encode one .lmt v1 record: 128-byte header + name + payload."""
    if not NAME_PATTERN.match(name):
        raise LinkmError(f"invalid tensor name: {name!r}")
    if dtype not in DTYPE_IDS:
        raise LinkmError(f"unsupported dtype: {dtype!r}")
    shape = tuple(int(dim) for dim in shape)
    rank = len(shape)
    if rank > MAX_RANK:
        raise LinkmError(f"tensor rank {rank} exceeds the limit of {MAX_RANK}")
    if rank == 0:
        if len(values) != 1:
            raise LinkmError("rank-zero tensor must hold exactly one value")
        dims = (0,) * MAX_RANK
        numel = 1
    else:
        if any(dim < 1 for dim in shape):
            raise LinkmError("tensor dimensions must be positive")
        numel = 1
        for dim in shape:
            numel *= dim
        if numel > MAX_ELEMENTS:
            raise LinkmError(f"tensor holds {numel} elements; limit is {MAX_ELEMENTS}")
        if len(values) != numel:
            raise LinkmError(f"tensor {name} declares {numel} elements but holds {len(values)}")
        dims = shape + (0,) * (MAX_RANK - rank)
    if dtype == "F32":
        payload = struct.pack(f"<{numel}f", *[float(v) for v in values])
    else:
        payload = struct.pack(f"<{numel}d", *[float(v) for v in values])
    for v in values:
        if v != v or v in (float("inf"), float("-inf")):
            raise LinkmError(f"tensor {name} holds a non-finite value")
    digest = hashlib.sha256(payload).digest()
    header = struct.pack(
        "<8sHHHBBIIQ8Q32s",
        TENSOR_MAGIC, TENSOR_HEADER_SIZE, 1, 0,
        DTYPE_IDS[dtype], rank, 0, len(name.encode("ascii")), len(payload),
        *dims, digest,
    )
    return header + name.encode("ascii") + payload


def _decode_tensor(blob: bytes, expect_name: str | None = None):
    if len(blob) < TENSOR_HEADER_SIZE:
        raise LinkmError(".lmt record shorter than the 128-byte header")
    (magic, header_size, major, minor, dtype_id, rank, flags,
     name_len, payload_len) = struct.unpack_from("<8sHHHBBIIQ", blob, 0)
    if magic != TENSOR_MAGIC:
        raise LinkmError("bad .lmt magic")
    if header_size != TENSOR_HEADER_SIZE:
        raise LinkmError(f".lmt header size must be 128, got {header_size}")
    if major != 1:
        raise LinkmError(f"unsupported .lmt major version {major}")
    if minor != 0:
        raise LinkmError(f"unsupported .lmt minor version {minor}")
    if dtype_id not in DTYPE_NAMES:
        raise LinkmError(f"unknown .lmt dtype id {dtype_id}")
    if flags != 0:
        raise LinkmError(".lmt reserved flags must be zero in v1")
    if not 1 <= name_len <= 127:
        raise LinkmError(".lmt name length outside 1..127")
    dims = struct.unpack_from("<8Q", blob, 32)
    digest = blob[96:128]
    if rank > MAX_RANK:
        raise LinkmError(f".lmt rank {rank} exceeds the limit")
    if rank == 0:
        if any(dims):
            raise LinkmError("rank-zero tensor must have all dimension slots zero")
        shape, numel = (), 1
    else:
        if any(dim < 1 for dim in dims[:rank]) or any(dims[rank:]):
            raise LinkmError("invalid .lmt dimension slots")
        shape = dims[:rank]
        numel = 1
        for dim in shape:
            numel *= dim
        if numel > MAX_ELEMENTS:
            raise LinkmError(".lmt element count exceeds the limit")
    dtype = DTYPE_NAMES[dtype_id]
    if payload_len != numel * DTYPE_WIDTHS[dtype]:
        raise LinkmError(".lmt payload length does not match shape and dtype")
    name_bytes = blob[TENSOR_HEADER_SIZE:TENSOR_HEADER_SIZE + name_len]
    if len(blob) != TENSOR_HEADER_SIZE + name_len + payload_len:
        raise LinkmError(".lmt file length does not match header fields")
    try:
        name = name_bytes.decode("ascii")
    except UnicodeDecodeError as exc:
        raise LinkmError(".lmt tensor name must be ASCII") from exc
    if not NAME_PATTERN.match(name):
        raise LinkmError(f"invalid .lmt tensor name {name!r}")
    if expect_name is not None and name != expect_name:
        raise LinkmError(f".lmt name {name!r} does not match manifest entry {expect_name!r}")
    payload = blob[TENSOR_HEADER_SIZE + name_len:]
    if hashlib.sha256(payload).digest() != digest:
        raise LinkmError(f"payload SHA-256 mismatch for tensor {name!r}")
    fmt = f"<{numel}f" if dtype == "F32" else f"<{numel}d"
    values = list(struct.unpack(fmt, payload))
    for v in values:
        if v != v or v in (float("inf"), float("-inf")):
            raise LinkmError(f"tensor {name} holds a non-finite value")
    return name, dtype, shape, values


def _write_text_file(path: str, blob: bytes) -> None:
    with open(path, "wb") as handle:
        handle.write(blob)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_linkm(path, model_name, layers, tensors, model_metadata,
                training_metadata=None, extension_files=None):
    """Write a complete LINKM v1 package directory.

    ``layers`` is an ordered list of dicts with keys ``operator``,
    ``input_width``, ``output_width`` and, for ``linear`` layers,
    ``weight``/``bias`` naming tensors in ``tensors``. ``tensors`` maps
    tensor names to ``{"dtype": "F32"|"F64", "shape": (...), "data": [...]}``.
    ``model_metadata``/``training_metadata`` map field names to string
    values; ``extension_files`` maps relative paths (under ``extensions/``)
    to bytes. Refuses to overwrite an existing destination.
    """
    if os.path.lexists(path):
        raise LinkmError(f"refusing to overwrite existing destination: {path}")

    # -- validate architecture -------------------------------------------
    if not layers:
        raise LinkmError("architecture needs at least one layer")
    if not NAME_PATTERN.match(model_name):
        raise LinkmError(f"invalid model name: {model_name!r}")
    names = set(tensors)
    if not names or len(names) > MAX_TENSORS:
        raise LinkmError("tensor count outside 1..4096")
    for index, layer in enumerate(layers):
        operator = layer["operator"]
        if operator not in ALLOWED_OPERATORS:
            raise LinkmError(f"layer {index}: operator {operator!r} is not in the v1 allowlist")
        in_w, out_w = int(layer["input_width"]), int(layer["output_width"])
        if in_w < 1 or out_w < 1:
            raise LinkmError(f"layer {index}: widths must be positive")
        if index and int(layers[index - 1]["output_width"]) != in_w:
            raise LinkmError(f"layer {index}: input width does not connect to previous output")
        if operator == "linear":
            weight, bias = layer.get("weight"), layer.get("bias")
            spec = tensors.get(weight)
            if spec is None:
                raise LinkmError(f"layer {index}: weight tensor {weight!r} missing")
            if spec["dtype"] != "F32":
                raise LinkmError(f"layer {index}: native v1 execution is F32-only")
            if tuple(spec["shape"]) != (in_w, out_w):
                raise LinkmError(f"layer {index}: weight {weight!r} must have shape [{in_w},{out_w}]")
            if bias is not None:
                bspec = tensors.get(bias)
                if bspec is None:
                    raise LinkmError(f"layer {index}: bias tensor {bias!r} missing")
                if tuple(bspec["shape"]) != (1, out_w):
                    raise LinkmError(f"layer {index}: bias {bias!r} must have shape [1,{out_w}]")
        else:
            if in_w != out_w:
                raise LinkmError(f"layer {index}: activation widths must match")
            if layer.get("weight") not in (None,) or layer.get("bias") not in (None,):
                raise LinkmError(f"layer {index}: activations must not name tensors")

    # -- stage the package -------------------------------------------------
    stage = tempfile.mkdtemp(prefix=".linkm-stage-")
    try:
        tensor_dir = os.path.join(stage, "tensors")
        meta_dir = os.path.join(stage, "metadata")
        ext_dir = os.path.join(stage, "extensions")
        integrity_dir = os.path.join(stage, "integrity")
        for directory in (tensor_dir, meta_dir, integrity_dir):
            os.makedirs(directory)
        if extension_files:
            os.makedirs(ext_dir)

        tensor_rows, ordinal = [], 1
        for name in sorted(names):
            spec = tensors[name]
            blob = _encode_tensor(name, spec["dtype"], spec["shape"], spec["data"])
            rel = f"tensors/{ordinal:08d}.lmt"
            _write_text_file(os.path.join(stage, rel), blob)
            dims_field = ",".join(str(dim) for dim in spec["shape"])
            tensor_rows.append(["tensor", name, rel, spec["dtype"],
                                str(len(spec["shape"])), dims_field,
                                str(os.path.getsize(os.path.join(stage, rel)) - TENSOR_HEADER_SIZE - len(name))])
            ordinal += 1

        arch_rows = [
            ["format", "1.0"],
            ["input_features", str(int(layers[0]["input_width"]))],
            ["layer_count", str(len(layers))],
        ]
        for index, layer in enumerate(layers):
            arch_rows.append(["layer", str(index), layer["operator"],
                              str(int(layer["input_width"])), str(int(layer["output_width"])),
                              layer.get("weight", "-") or "-", layer.get("bias", "-") or "-"])
        arch_rows.append(["output_features", str(int(layers[-1]["output_width"]))])

        def meta_rows(kind, meta):
            rows = [["format", "1.0"]]
            for key in sorted(meta):
                rows.append([key, _encode_field(str(meta[key]))])
            return _records(kind, 1, rows)

        manifest_rows = [
            ["format", "1.0"],
            ["min_reader", "1.0"],
            ["model_name", _encode_field(model_name)],
            ["architecture", "architecture.lm"],
            ["tensor_count", str(len(names))],
            ["required_feature", "sha256-index"],
        ]
        manifest_rows.extend(tensor_rows)
        manifest_rows.append(["metadata", "metadata/model.lm", "required"])
        if training_metadata is not None:
            manifest_rows.append(["metadata", "metadata/training.lm", "optional"])
        for rel in sorted(extension_files or {}):
            if not rel.startswith("extensions/") or ".." in rel or rel.endswith("/"):
                raise LinkmError(f"extension files must live under extensions/: {rel!r}")
            manifest_rows.append(["metadata", rel, "optional"])

        _write_text_file(os.path.join(stage, "manifest.lm"),
                         _records(MANIFEST_HEADER, 1, manifest_rows))
        _write_text_file(os.path.join(stage, "architecture.lm"),
                         _records(ARCHITECTURE_HEADER, 1, arch_rows))
        _write_text_file(os.path.join(meta_dir, "model.lm"),
                         meta_rows(MODEL_META_HEADER, model_metadata))
        if training_metadata is not None:
            _write_text_file(os.path.join(meta_dir, "training.lm"),
                             meta_rows(TRAINING_META_HEADER, training_metadata))
        for rel, blob in (extension_files or {}).items():
            target = os.path.join(stage, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as handle:
                handle.write(blob)

        # integrity index over every regular file except the index itself
        indexed = []
        for root, _dirs, files in os.walk(stage):
            for fname in files:
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, stage).replace(os.sep, "/")
                if rel == "integrity/sha256.lm":
                    continue
                indexed.append(rel)
        lines = [f"{SHA256_HEADER}\t1"]
        for rel in sorted(indexed):
            full = os.path.join(stage, rel)
            lines.append(f"{_sha256_file(full)}\t{os.path.getsize(full)}\t{rel}")
        index_blob = ("\n".join(lines) + "\n").encode("utf-8")
        os.makedirs(integrity_dir, exist_ok=True)
        _write_text_file(os.path.join(integrity_dir, "sha256.lm"), index_blob)

        read_linkm(stage)  # validate the staged package before publishing
        shutil.move(stage, path)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return path


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def _parse_records(blob: bytes, expected_kind: str, path: str):
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LinkmError(f"{path}: not valid UTF-8") from exc
    if "\r" in text or (text and not text.endswith("\n")):
        raise LinkmError(f"{path}: LF line endings and trailing newline required")
    lines = text.split("\n")[:-1]
    header = lines[0].split("\t")
    if len(header) != 2 or header[0] != expected_kind:
        raise LinkmError(f"{path}: unexpected file-kind header {lines[0]!r}")
    version = int(header[1])
    rows = []
    for line in lines[1:]:
        if len(line.encode("utf-8")) > MAX_LINE:
            raise LinkmError(f"{path}: record exceeds the line limit")
        rows.append(line.split("\t"))
    return version, rows


def read_linkm(path):
    """Load and fully validate a LINKM v1 package; returns manifest data."""
    if not os.path.isdir(path) or os.path.islink(path):
        raise LinkmError(f"{path}: package must be a real directory")
    required = ["manifest.lm", "architecture.lm", "metadata/model.lm",
                "integrity/sha256.lm"]
    for rel in required:
        full = os.path.join(path, rel)
        if not os.path.isfile(full) or os.path.islink(full):
            raise LinkmError(f"{path}: missing required file {rel}")

    # 1. integrity index coverage
    entries = {}
    _, sha_rows = _parse_records(
        _read_bytes(os.path.join(path, "integrity/sha256.lm")), SHA256_HEADER,
        "integrity/sha256.lm")
    for row in sha_rows:
        if len(row) != 3:
            raise LinkmError("integrity/sha256.lm: malformed record")
        digest, size, rel = row
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise LinkmError(f"integrity index: bad digest for {rel!r}")
        if rel in entries:
            raise LinkmError(f"integrity index: duplicate path {rel!r}")
        entries[rel] = (digest, int(size))
    if "integrity/sha256.lm" in entries:
        raise LinkmError("integrity index must not contain itself")
    actual = set()
    for root, dirs, files in os.walk(path):
        for fname in files:
            full = os.path.join(root, fname)
            rel = os.path.relpath(full, path).replace(os.sep, "/")
            if rel == "integrity/sha256.lm":
                continue
            if os.path.islink(full) or not os.path.isfile(full):
                raise LinkmError(f"package contains a non-regular file: {rel}")
            actual.add(rel)
    if actual != set(entries):
        missing, extra = set(entries) - actual, actual - set(entries)
        raise LinkmError(f"integrity coverage mismatch; unindexed={sorted(extra)} missing={sorted(missing)}")
    for rel, (digest, size) in entries.items():
        full = os.path.join(path, rel)
        if os.path.getsize(full) != size:
            raise LinkmError(f"{rel}: size does not match integrity index")
        if _sha256_file(full) != digest:
            raise LinkmError(f"{rel}: SHA-256 does not match integrity index")

    # 2. manifest
    _, man_rows = _parse_records(
        _read_bytes(os.path.join(path, "manifest.lm")), MANIFEST_HEADER, "manifest.lm")
    manifest, tensor_rows, metadata_rows = {}, [], []
    for row in man_rows:
        key = row[0]
        if key in manifest and key not in ("tensor", "metadata", "required_feature"):
            raise LinkmError(f"manifest.lm: duplicate singleton record {key!r}")
        if key == "tensor":
            if len(row) != 7:
                raise LinkmError("manifest.lm: tensor record needs 7 fields")
            tensor_rows.append(row)
        elif key == "metadata":
            if len(row) != 3 or row[2] not in ("required", "optional"):
                raise LinkmError("manifest.lm: metadata record needs path and required/optional")
            metadata_rows.append(row)
        elif key in ("format", "min_reader", "model_name", "architecture",
                     "tensor_count", "required_feature"):
            manifest[key] = _decode_field(row[1]) if key == "model_name" else row[1]
        else:
            raise LinkmError(f"manifest.lm: unknown record {key!r}")
    if manifest.get("format") != "1.0":
        raise LinkmError(f"manifest.lm: unsupported format {manifest.get('format')!r}")
    if manifest.get("min_reader", "1.0") > "1.0":
        raise LinkmError("manifest.lm: min_reader newer than this reader")
    if "required_feature" not in manifest:
        raise LinkmError("manifest.lm: required_feature sha256-index must be declared")
    if manifest.get("architecture") != "architecture.lm":
        raise LinkmError("manifest.lm: architecture record must point at architecture.lm")
    declared = set()
    for row in tensor_rows:
        name, rel, dtype, rank, dims_field = row[1], row[2], row[3], row[4], row[5]
        if name in declared:
            raise LinkmError(f"manifest.lm: duplicate tensor name {name!r}")
        if rel in [r[2] for r in tensor_rows[:tensor_rows.index(row)]]:
            raise LinkmError(f"manifest.lm: duplicate tensor path {rel!r}")
        declared.add(name)
        if not NAME_PATTERN.match(name) or dtype not in DTYPE_IDS:
            raise LinkmError(f"manifest.lm: invalid tensor record for {name!r}")
        blob = _read_bytes(os.path.join(path, rel))
        got_name, got_dtype, shape, _values = _decode_tensor(blob, expect_name=name)
        if got_dtype != dtype:
            raise LinkmError(f"{rel}: dtype disagrees with manifest")
        want_dims = [int(d) for d in dims_field.split(",")] if dims_field else []
        if list(shape) != want_dims or int(rank) != len(shape):
            raise LinkmError(f"{rel}: shape disagrees with manifest")
    if int(manifest.get("tensor_count", "-1")) != len(tensor_rows):
        raise LinkmError("manifest.lm: tensor_count does not match tensor records")

    # 3. architecture
    _, arch_rows = _parse_records(
        _read_bytes(os.path.join(path, "architecture.lm")), ARCHITECTURE_HEADER,
        "architecture.lm")
    arch, layer_rows = {}, []
    for row in arch_rows:
        if row[0] == "layer":
            if len(row) != 7:
                raise LinkmError("architecture.lm: layer record needs 7 fields")
            layer_rows.append(row)
        elif row[0] in ("format", "input_features", "layer_count", "output_features"):
            arch[row[0]] = row[1]
        else:
            raise LinkmError(f"architecture.lm: unknown record {row[0]!r}")
    if arch.get("format") != "1.0":
        raise LinkmError("architecture.lm: unsupported format")
    if int(arch.get("layer_count", "-1")) != len(layer_rows):
        raise LinkmError("architecture.lm: layer_count disagrees with layer records")
    prev_out = int(arch["input_features"])
    for index, row in enumerate(layer_rows):
        if int(row[1]) != index:
            raise LinkmError(f"architecture.lm: layer indexes must be contiguous (got {row[1]})")
        operator, in_w, out_w = row[2], int(row[3]), int(row[4])
        if operator not in ALLOWED_OPERATORS:
            raise LinkmError(f"architecture.lm: operator {operator!r} outside the v1 allowlist")
        if in_w != prev_out:
            raise LinkmError(f"architecture.lm: layer {index} input width does not connect")
        weight_name, bias_name = row[5], row[6]
        if operator == "linear":
            spec = next((t for t in tensor_rows if t[1] == weight_name), None)
            if spec is None:
                raise LinkmError(f"architecture.lm: layer {index} references unknown weight {weight_name!r}")
            blob = _read_bytes(os.path.join(path, spec[2]))
            _, _, shape, _ = _decode_tensor(blob)
            if list(shape) != [in_w, out_w]:
                raise LinkmError(f"architecture.lm: weight {weight_name!r} shape must be [{in_w},{out_w}]")
            if bias_name != "-":
                bspec = next((t for t in tensor_rows if t[1] == bias_name), None)
                if bspec is None:
                    raise LinkmError(f"architecture.lm: layer {index} references unknown bias {bias_name!r}")
                blob = _read_bytes(os.path.join(path, bspec[2]))
                _, _, bshape, _ = _decode_tensor(blob)
                if list(bshape) != [1, out_w]:
                    raise LinkmError(f"architecture.lm: bias {bias_name!r} shape must be [1,{out_w}]")
        else:
            if in_w != out_w:
                raise LinkmError(f"architecture.lm: activation layer {index} widths must match")
            if weight_name != "-" or bias_name != "-":
                raise LinkmError(f"architecture.lm: activation layer {index} must not name tensors")
        prev_out = out_w
    if int(arch["output_features"]) != prev_out:
        raise LinkmError("architecture.lm: output_features disagrees with the last layer")

    # 4. metadata presence per manifest
    for _kind, rel, mode in metadata_rows:
        exists = os.path.isfile(os.path.join(path, rel))
        if mode == "required" and not exists:
            raise LinkmError(f"manifest.lm: required metadata {rel} is missing")

    # 5. load tensors
    tensors = {}
    for row in tensor_rows:
        blob = _read_bytes(os.path.join(path, row[2]))
        name, _dtype, shape, values = _decode_tensor(blob)
        tensors[name] = {"dtype": row[3], "shape": list(shape), "data": values}

    return {
        "path": path,
        "model_name": manifest["model_name"],
        "architecture": {
            "input_features": int(arch["input_features"]),
            "output_features": int(arch["output_features"]),
            "layers": [{"index": int(r[1]), "operator": r[2],
                        "input_width": int(r[3]), "output_width": int(r[4]),
                        "weight": None if r[5] == "-" else r[5],
                        "bias": None if r[6] == "-" else r[6]} for r in layer_rows],
        },
        "tensors": tensors,
        "metadata_files": [r[1] for r in metadata_rows],
    }
