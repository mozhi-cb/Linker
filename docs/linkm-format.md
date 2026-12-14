# LINKM native model package — format and architecture design

**Status: staged implementation in progress.** The v1 `.lmt` in-memory tensor codec (F32/F64 payloads, bounds, and SHA-256) is implemented and unit-tested in this branch. The `.linkm` directory writer/loader, manifest and architecture parser, model handles, MZX save/load/predict API, and Iris save/reload integration are not implemented. No current Linker release can save or load a complete `.linkm` model package; this document remains the proposed format contract until all package-level acceptance gates pass.

LINKM is a Linker-owned, data-only model package. It is separate from the existing `MZXL/1` binary container used to distribute native MZX libraries. LINKM does not use or claim compatibility with Safetensors, PyTorch serialization, executable model code, or another framework's package layout.

## Goals and non-goals

- Save and restore a model's declarative architecture and named parameter tensors.
- Preserve F32 and F64 IEEE-754 values exactly; never silently cast F64 to F32.
- Detect truncated, malformed, mismatched, or accidentally corrupted files before constructing an executable model.
- Keep packages portable across little- and big-endian hosts and across x86-64 and ARM64.
- Keep the package data-only. A reader interprets only a small, versioned allowlist of native operators; it never evaluates package-provided code.
- Add MZX functions without removing exports or changing the MZX ABI v1 descriptor.
- Do not require Python, a GPU library, or a new runtime package dependency.

LINKM v1 does not define a tokenizer, arbitrary computation graph, user-defined operator/plugin, optimizer-state resume, image format, or compressed tensor storage. Training provenance/configuration can be stored as passive metadata, but that metadata is not executable.

## Package shape

A package named `iris.linkm` is a directory (not a ZIP, tar, or other outer archive):

```text
iris.linkm/
  manifest.lm
  architecture.lm
  tensors/
    00000001.lmt
    00000002.lmt
    ...
  metadata/
    model.lm
    training.lm          # optional
  integrity/
    sha256.lm
  extensions/            # optional, data-only future extension files
```

The directory suffix is `.linkm` (confirmed design choice). `manifest.lm`, `architecture.lm`, `metadata/model.lm`, and `integrity/sha256.lm` are required. Tensor filenames are deterministic ordinals and are not derived from user-controlled tensor names. The manifest maps stable tensor names (for example, `hidden.weight`) to those paths.

The directory package is intentionally not an executable or loadable MZX module. It is not handled by `tools/mzxpkg`; that tool continues to build and verify `MZXL/1` library containers only.

## Text metadata files

`manifest.lm`, `architecture.lm`, and `metadata/*.lm` use a small LINKM text-record syntax:

- UTF-8 without a BOM; line endings are LF; the final line ends in LF.
- The first line is a file-kind header such as `LINKM-MANIFEST<TAB>1` or `LINKM-ARCHITECTURE<TAB>1`.
- Each later record is tab-separated. Record keys and enum tokens are ASCII. Free-text fields use UTF-8 percent encoding: bytes outside `[A-Za-z0-9._-]` are written as uppercase `%HH` escapes. Literal tabs, CR, LF, NUL, and unescaped percent are forbidden in fields.
- Empty fields are allowed only where the record schema explicitly allows them. Duplicate singleton records, duplicate tensor names, duplicate paths, unknown mandatory records, and malformed escapes are errors.
- Maximum line length is 4096 bytes. `manifest.lm` is capped at 4 MiB; `architecture.lm` and each metadata file are capped at 1 MiB.

The manifest carries `format`, `min_reader`, `model_name`, `architecture`, `tensor_count`, tensor records, metadata-file records, and feature records. A minimal v1 manifest looks like this (`<TAB>` in examples denotes one literal tab byte):

```text
LINKM-MANIFEST<TAB>1
format<TAB>1.0
min_reader<TAB>1.0
model_name<TAB>iris_mlp
architecture<TAB>architecture.lm
tensor_count<TAB>4
required_feature<TAB>sha256-index
tensor<TAB>hidden.weight<TAB>tensors/00000001.lmt<TAB>F32<TAB>2<TAB>4,8<TAB>128
metadata<TAB>metadata/model.lm<TAB>required
metadata<TAB>metadata/training.lm<TAB>optional
```

A tensor record has this field order:

```text
tensor<TAB>name<TAB>path<TAB>dtype<TAB>rank<TAB>dimensions<TAB>payload_bytes
```

`dtype` is `F32` or `F64`; dimensions are comma-separated unsigned decimal integers, with an empty dimensions field only for a rank-zero scalar. Values in this manifest are descriptive and MUST be cross-checked against the corresponding `.lmt` header; the binary header is not trusted just because the manifest repeats it.

The architecture file records an input feature width, ordered layer count, and one record per layer. LINKM v1's sequential graph allowlist is `linear`, `relu`, `sigmoid`, `tanh`, `gelu`, `silu`, `softmax`, and `log_softmax`. A layer record has the form `layer<TAB>index<TAB>operator<TAB>input_width<TAB>output_width<TAB>weight_name<TAB>bias_name`; non-linear activations use `-` for both tensor names. A `linear` record names its weight tensor and optional bias tensor and declares input/output widths. Weights have shape `[in_features, out_features]`; a present bias has shape `[1, out_features]`. Activation and normalization semantics must match the named native Linker operator. A layer index must be contiguous, dimensions must connect, and all referenced tensors must exist exactly once. Unknown operators are rejected rather than skipped.

A minimal Iris network is represented by records such as:

```text
LINKM-ARCHITECTURE<TAB>1
format<TAB>1.0
input_features<TAB>4
layer_count<TAB>3
layer<TAB>0<TAB>linear<TAB>4<TAB>8<TAB>hidden.weight<TAB>hidden.bias
layer<TAB>1<TAB>relu<TAB>8<TAB>8<TAB>-<TAB>-
layer<TAB>2<TAB>linear<TAB>8<TAB>3<TAB>output.weight<TAB>output.bias
output_features<TAB>3
```

Here `<TAB>` denotes one literal tab byte. A manifest tensor record for the first weight is `tensor<TAB>hidden.weight<TAB>tensors/00000001.lmt<TAB>F32<TAB>2<TAB>4,8<TAB>128`; its shape and payload length are independently checked against the `.lmt` header.

`metadata/model.lm` contains model/configuration fields such as producer, creation timestamp, and application label. Optional `metadata/training.lm` may contain passive facts such as optimizer name, learning rate, epoch count, data description, and seed. Metadata is never interpreted as code and is not required for inference.

## Binary tensor file: `.lmt` v1

All multibyte integers and all IEEE-754 payload values are encoded **little-endian**, regardless of host endianness. A reader on a big-endian host decodes fields explicitly; it must not cast file bytes to native structs. There is no compression, padding, or trailing data.

Every tensor file begins with this fixed 128-byte header, followed immediately by the tensor name and then the payload:

| Offset | Size | Field | v1 rule |
|---:|---:|---|---|
| 0 | 8 | Magic | Exact bytes `LINKMTN\0` |
| 8 | 2 | Header size | Unsigned LE; exactly 128 |
| 10 | 2 | Major version | Unsigned LE; exactly 1 |
| 12 | 2 | Minor version | Unsigned LE; v1 readers accept supported additive minor versions only (see version policy) |
| 14 | 1 | Dtype id | `1` = IEEE-754 binary32 (`F32`); `2` = IEEE-754 binary64 (`F64`) |
| 15 | 1 | Rank | Unsigned; 0 through 8 |
| 16 | 4 | Flags | Unsigned LE; all bits zero in v1 |
| 20 | 4 | Name length | Unsigned LE; 1 through 127 bytes |
| 24 | 8 | Payload length | Unsigned LE byte count |
| 32 | 64 | Dimensions | Eight unsigned LE u64 values; first `rank` are positive, all remaining entries are zero |
| 96 | 32 | Payload SHA-256 | SHA-256 of the payload bytes only |
| 128 | name length | Tensor name | ASCII `[A-Za-z][A-Za-z0-9_.-]{0,126}`, no NUL |
| 128 + name length | payload length | Payload | Contiguous row-major scalar values, as raw LE IEEE-754 bits |

For rank zero, the tensor has one element and all eight dimension slots are zero. For rank greater than zero, the element count is the checked product of the first `rank` dimensions. `payload_length` MUST equal `element_count * 4` for F32 or `element_count * 8` for F64, with overflow checked before allocation or multiplication. The file length MUST equal `128 + name_length + payload_length` exactly.

The v1 safety limits are rank at most 8, at most 16,777,216 elements per tensor, at most 4096 tensors, and at most 1 GiB for the complete uncompressed package. F64 payloads therefore top out at 128 MiB per tensor. Readers reject zero dimensions, nonzero unused dimension slots, unknown dtype ids, nonzero reserved flags, non-finite model values, name mismatches, length overflows, and truncated or trailing bytes. Finite values—including negative zero—round-trip without numeric conversion. F64 bit patterns are not narrowed to F32.

## Integrity and validation

`integrity/sha256.lm` is a sorted tab-separated index:

```text
LINKM-SHA256<TAB>1
<lowercase-64-hex-digest><TAB><decimal-size><TAB><relative-path>
...
```

It contains one entry for every regular file in the package except `integrity/sha256.lm` itself. Digests cover complete file bytes, including each tensor header and name. Tensor payloads are additionally checked against the SHA-256 in their `.lmt` header. Paths are relative, normalized, case-sensitive, and may not be absolute, contain `.` or `..` components, backslashes, NUL, or symlinks. Unknown files not listed in the index are rejected. Optional future data files are allowed only beneath `extensions/`, must be indexed, and must be explicitly listed as optional in the manifest.

Loading validates the directory tree, file-count and size caps, index coverage, every digest, text grammar, tensor header/payload sizes, tensor-name agreement, architecture references and shapes, and feature requirements before returning a model handle. Any validation failure returns an error and no partially loaded model. The loader rejects symbolic links and non-regular files and never follows package-provided paths outside the package root.

The hashes detect accidental corruption and inconsistent contents; they are **not signatures** and do not prove who created a package. LINKM v1 has no authenticity/trust mechanism. As with the MZX package, users should load only packages from trusted sources.

## Versioning and forward compatibility

The package manifest, architecture file, and tensor header each carry a major/minor version. A change to interpretation or incompatible layout increments the major version; v1 readers reject an unknown major. Additive minor revisions may add optional records or optional files only. A v1 reader may accept a newer minor when `min_reader` is no newer than itself, every required feature is known, every unknown record is explicitly optional and namespaced `x-`, and all required v1 records remain valid. Unknown required features, unknown dtypes, unknown tensor flags, and unknown architecture operators are hard errors. Readers ignore only unknown optional metadata/extensions after verifying their indexed hashes.

Writers emit canonical record ordering, no duplicate fields, and the lowest supported minor version. They do not silently rewrite a newer package they cannot fully understand.

## Proposed MZX API surface

The supplied method-style sketch (`model.save(...)`, `model.predict(...)`) is not directly expressible by the current MZX ABI: Linker currently exports module functions and opaque tensor-handle maps, not native object methods. The compatible function-style API to review is:

```mozhi
let model = linker.model_create(architecture, named_parameters)
linker.model_save(model, "iris.linkm")
let restored = linker.model_load("iris.linkm")
let prediction = linker.model_predict(restored, input)
let restored_weight = linker.model_tensor(restored, "hidden.weight")
linker.tensor_free(restored_weight)
linker.model_free(restored)
linker.model_free(model)
```

Proposed additive exports are `model_create`, `model_save`, `model_load`, `model_predict`, `model_tensor`, and `model_free`. `model_create` accepts only the declarative v1 layer records and named live tensor handles; it snapshots/retains parameters with explicit ownership rules. `model_load` returns an opaque model handle. `model_predict` executes the whitelisted architecture with existing native kernels and returns a normal Linker tensor handle. `model_tensor` returns a retained tensor handle so tests and callers can verify restored values. `model_free` releases the model's owned references. Error values follow the existing MZX convention. Existing exports and ABI version remain unchanged.

No package method, import hook, dynamic module, or executable callback is added. A future MZ convenience wrapper may provide `model.save`-like syntax, but it must be ordinary Mozhi code over these supported exports, not an assumed MZX object feature.

The first `model_save(model, path)` call should refuse an existing destination rather than silently overwrite it. It writes every file to a uniquely created sibling staging directory, flushes and validates the complete staging package, then renames it to the requested `.linkm` path. Any error removes only the staging directory and leaves an existing destination untouched. An explicit replacement operation is deferred until portable, tested directory replacement semantics are available.

## Runtime precision constraint discovered in the source audit

The current `linker_tensor` C type and all current tensor constructors/operators store **float32 only**. The confirmed v1 target is exact F32/F64 file storage and round-trip, without silent conversion; the current engine cannot execute an F64 model. `model_load` may preserve an F64 model as an opaque typed model, but `model_predict` must return an explicit unsupported-dtype error for F64 until Linker adds and tests a double-precision tensor representation and required operators. The Iris acceptance example is F32 and can use the present native operations. F64 round-trip does not imply F64 training or inference.

## Implementation sequence and acceptance gates

1. **Approve/freeze this spec.** Keep it marked design-only until the exact record grammar, limits, F64 behavior, and overwrite policy are agreed.
2. **Implement the `.lmt` codec in native C.** Add strict F32/F64 header, endian, rank/shape, exact payload, SHA-256, size-bound and round-trip tests, including byte-exact F64 cases. No MZX API yet.
3. **Implement package manifest/architecture and integrity I/O.** Add valid-package fixtures plus truncation, bad magic/version, invalid dtype/rank/shape/name, wrong hash, traversal, symlink, extra-file, duplicate-name and overflow rejection tests. Verify safe atomic save and no partial destination on failure.
4. **Add additive opaque model MZX exports.** Test descriptor/arity, handle ownership, lifecycle, unknown operators, shape/type mismatch, save/load parity and corrupted-package errors without changing MZX ABI v1 or legacy exports.
5. **Integrate the Iris network.** Save trained F32 parameters; load a fresh model; compare every named parameter exactly; compare all predictions exactly on the same host; verify held-out accuracy before and after; assert no handle leaks.
6. **Complete the agreed F64 storage scope.** F64 serialization, integrity verification, load/save, and byte-exact round-trip are required in v1. `model_predict` must reject F64 explicitly until the separate double-precision tensor/operator work is complete; do not claim F64 training or inference.
7. Run `make test`, sanitizers where available, MZX package tests, documentation build, and hosted native/package/MZ tests on x86-64 and ARM64. Keep `MZXL/1` binary-only distribution and its SHA-256 release checks unchanged. Update this document from design to implemented specification only after every applicable test gate passes.
