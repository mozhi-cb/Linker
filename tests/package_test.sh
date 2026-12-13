#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONTAINER="${1:-}"
[ -f "$CONTAINER" ] || { echo "usage: $0 <linker.mzx>" >&2; exit 2; }
TOOL="${MZX_TOOL:-$ROOT/build/mzxpkg}"
LOAD_TEST="$ROOT/build/mzx-load-test"

"$TOOL" verify "$CONTAINER"
"$TOOL" inspect "$CONTAINER"
"$LOAD_TEST" "$ROOT/build/linker.so"

# Model binary-only installation contents without copying compiler inputs.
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
