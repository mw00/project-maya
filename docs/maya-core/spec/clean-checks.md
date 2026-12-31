# Source checks

Run `python tools/ci/check_clean.py` before each commit. Set `MAYA_CLEAN_CORPUS` to the
maintainer-supplied fingerprint file outside the checkout, or install it at
`~/.cache/maya/maya-clean.bin`. The guard verifies the entire file against the SHA-256
in the checker. An absent, damaged or different file is a configuration error (exit 2).
The checker does not fetch the sources. Use `--no-git` for an extracted archive.

For local structural checks without the external corpus, run
`python tools/ci/check_clean.py --structural-only`. The report calls out the missing
external comparison. This mode keeps the live source, licence, import, include,
build and copy checks. It does not establish production source provenance.
The unified engine implements built-in backends for `ds4`, `glm53`, `hy4`, `ik2`,
`nemochonk`, `qwen4moe`, `ling`, `mm3` and `qwen38`. Their names may appear in core
text. Includes from core into a module or from a module into core internals still
fail for every family. New module IDs remain subject to the name check.

Structural mode uses the pinned `tools/ci/structural_baseline.json` even in shallow
clones and source archives. It identifies files that predate the header rules by
path and whole-file SHA-256 with LF line endings. It also records specific imports
in existing integration tests and pairs of files sharing code with release tools.
The report lists these matches separately. A changed file loses its exemption,
as does either side of a changed pair. No entry exempts a module boundary or
licence mismatch. A full corpus run never reads the structural baseline.

For new files, put a comment with `Spec: docs/maya-core/spec/<topic>.md` in the first
4 KiB. Use a JSON `spec` field or a sibling with the suffix `.spec` for data. Specifications
are the roots of this chain. Cite equations, formats and expected behaviour in your own words.
Code needs a matching SPDX comment. See CONTRIBUTING.md for the licence boundary.

The guard examines the core, model modules, application, web client, CI tools, engine docs
and engine-specific support code. It checks includes, build dependencies, imports, wording,
module boundaries and source matches. The offline index covers deleted files as well as
external sources. It compares runs of eight significant lines, including consistent renaming,
token runs across line breaks, sequences of numeric constants and four-line excerpts in
specifications. A match reports the destination and the indexed source. Inspect the match
before changing the code. Inline comments cannot waive a frozen match.

The index also records existing matches in the starting checkout. Each entry binds a
path, a specific fingerprint and its occurrence count. The guard lists these separately.
Adding a second copy, moving one to another file or introducing another matching window
fails the check. The same rule applies to existing compatibility imports and old wire
names. New exceptions require review and a new pin. The fixed GGUF data file has its own
digest. The engine uses its own quant records. The guard rejects the old format header
and a bundled Qwen4 template.

The test suite runs with `python tests/maya-core/test_clean_guard.py`. CI uses the full
check when `$RUNNER_TEMP/maya-clean.bin` exists or an HTTPS download is configured through
`MAYA_CLEAN_CORPUS_URL`. A failed download or invalid index fails CI. Only an unconfigured
runner without an index uses structural mode. Keep the archive, external index and
download credentials outside Git.
