# Changelog

All notable changes to `leanann` are documented here. Format: Keep a Changelog; versioning: SemVer.

## [Unreleased]

### Added

- Unicode-aware tokenizer: accented Latin words no longer truncate at the accent (`café` stays `café`), and Cyrillic/Greek/Arabic/Hebrew/Devanagari corpora tokenize instead of silently indexing as empty documents. NFC-normalized (composed/decomposed spellings agree); CJK/Hangul unigrams unchanged. Rebuild existing indexes over non-ASCII corpora to pick this up.
- CLI strictness: unknown/typo'd flags are now usage errors (exit 2) instead of being silently ignored, and integer flags are validated from `leanann.config.json` too (`dims: "abc"` or `k: 9999` in config -> exit 2 with a clean message, not exit 3 with a stack). `--embed` values other than `hash|none` are likewise rejected as usage errors.

### Fixed

- Astral characters (emoji) no longer become CJK "unigram" tokens: the CJK class regex lacked the `u` flag, so UTF-16 high surrogates fell inside its widest range. Emoji are separators again.

## [0.1.0] - 2026-12-04

### Added

- Initial public release: Vector search that fits your RAM budget - hybrid BM25 + product-quantized ANN over a disk-paged HNSW graph. Zero dependencies.
- 135 tests covering the CLI, core logic, invalid input and cross-platform paths.
- CI matrix (Node 20/22/24), CONTRIBUTING.md, SECURITY.md with a direct security contact.
- Zero runtime dependencies; Node >= 20; Apache-2.0 licensed.
