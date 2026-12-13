# mz

A minimal, source-first Mozhi library package. It provides a small public API
and a starter layout for adding more modules, examples, and tests.

## Package layout

```text
.
├── mozhi.toml          # package metadata used by the Mozhi package manager
├── src/
│   └── main.mz         # public library functions
├── examples/
│   └── demo.mz         # runnable usage example
└── tests/
    └── mz.test.mz      # API tests
```

The package import name is `mz`, matching the package name in `mozhi.toml`.
The source API currently exports `version()` and `greet(name)`.

## Example

```mozhi
import mz

let result = mz.greet("Mozhi")
if result.ok == true {
    echo(result.message) # Hello, Mozhi!
}
```

`greet` returns `{ok: true, message: ...}` for a string and
`{ok: false, error: ...}` for invalid input.

## Reference structure analysis

This starter is based on the layout of
[`mozhi-cb/mz-http`](https://github.com/mozhi-cb/mz-http), but intentionally
keeps only the source-package essentials:

- `mozhi.toml` describes package identity and type.
- `src/` holds the Mozhi implementation.
- `examples/` demonstrates the public API.
- `tests/` keeps behavior checks separate from examples.

The reference `mz-http` repository is a larger native extension project. In
addition to those directories, it has `include/` and `sdk/` for its C/ABI
interfaces, `module/metadata.json` for native export metadata, `tools/` for
MZX container packaging, and CI/release configuration. Those pieces support
its compiled binary module and are not needed for this small pure-Mozhi
starter. They can be introduced later if `mz` gains a native or binary
release target.

## Development

Use the Mozhi CLI to run `examples/demo.mz` and the test file
`tests/mz.test.mz` in your environment. This repository starts source-only;
there is no native build step or generated binary artifact.
