#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONTAINER="${1:-}"
[ -f "$CONTAINER" ] || { echo "usage: $0 <linker.mzx>" >&2; exit 2; }
TOOL="${MZX_TOOL:-$ROOT/build/mzxpkg}"
LOAD_TEST="$ROOT/build/mzx-load-test"

"$TOOL" verify "$CONTAINER"
"$TOOL" inspect "$CONTAINER"

python3 - "$ROOT" "$CONTAINER" "$ROOT/build/linker-unpacked.so" <<'PY'
import hashlib
import json
import os
import re
import struct
import sys

root, container_path, payload_path = sys.argv[1:]
raw = open(container_path, "rb").read()
if raw[:4] != b"MZXL":
    raise SystemExit("not an MZXL container")
if struct.unpack_from("<H", raw, 4)[0] != 1:
    raise SystemExit("unexpected MZXL container version")
header_len = struct.unpack_from("<I", raw, 8)[0]
total_len = struct.unpack_from("<I", raw, 36)[0]
manifest_at = struct.unpack_from("<I", raw, 44)[0]
manifest_len = struct.unpack_from("<I", raw, 52)[0]
payload_at = struct.unpack_from("<I", raw, 56)[0]
payload_len = struct.unpack_from("<I", raw, 64)[0]
if header_len != 160 or total_len != len(raw):
    raise SystemExit("invalid container/header length")
if manifest_at != header_len or manifest_at + manifest_len != payload_at:
    raise SystemExit("invalid manifest/payload offsets")
if payload_at + payload_len != len(raw):
    raise SystemExit("invalid payload length")
manifest_bytes = raw[manifest_at:manifest_at + manifest_len]
payload = raw[payload_at:payload_at + payload_len]
expected_payload = raw[72:104]
container_digest = hashlib.sha256(raw[:104] + raw[136:]).digest()
if hashlib.sha256(payload).digest() != expected_payload:
    raise SystemExit("payload checksum mismatch")
if container_digest != raw[104:136]:
    raise SystemExit("container checksum mismatch")
if payload[:4] != b"\x7fELF":
    raise SystemExit("payload is not a Linux shared object")

meta = json.loads(manifest_bytes)
toml = open(os.path.join(root, "mozhi.toml"), encoding="utf-8").read()

def section(name):
    match = re.search(rf"(?ms)^\[{re.escape(name)}\]\s*$(.*?)(?=^\[|\Z)", toml)
    return match.group(1) if match else ""

def value(sec, key):
    match = re.search(rf'^{re.escape(key)}\s*=\s*"([^"]*)"', section(sec), re.M)
    return match.group(1) if match else ""

assert meta["name"] == value("package", "name")
assert meta["version"] == value("package", "version")
assert meta["module"] == value("mzx", "module")
exports = {item["name"]: item["arity"] for item in meta["exports"]}
declared = {name: int(arity) for name, arity in re.findall(
    r"^([A-Za-z0-9_]+)\s*=\s*(-?\d+)", section("mzx.exports"), re.M)}
assert exports == declared, (exports, declared)
open(payload_path, "wb").write(payload)
print(f"MZX identity/exports/checksums verified: {meta['name']} {meta['version']}")
PY

"$LOAD_TEST" "$ROOT/build/linker-unpacked.so"

# Model the package contents required by release.install=binary-only: no
# source or development files are copied into an installed package.
STAGE="$ROOT/build/binary-only-install"
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp "$ROOT/mozhi.toml" "$STAGE/mozhi.toml"
cp "$CONTAINER" "$STAGE/$(basename "$CONTAINER")"
cp "$ROOT/module/metadata.json" "$STAGE/metadata.json"
[ "$(find "$STAGE" -maxdepth 1 -type f | wc -l)" -eq 3 ]
if find "$STAGE" -type f \( -name '*.c' -o -name '*.h' -o -name '*.mz' -o -name '*.py' -o -name '*.so' \) | grep -q .; then
    echo "source files leaked into binary-only package" >&2
    exit 1
fi
printf 'binary-only package contents: '
find "$STAGE" -maxdepth 1 -type f -printf '%f ' | sort
printf '\n'
