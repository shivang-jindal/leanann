# Changelog

All notable changes to `leanann` are documented here. Format: Keep a Changelog; versioning: SemVer.

## [0.1.0] - 2026-12-04

### Added

- Initial public release: Vector search that fits your RAM budget - hybrid BM25 + product-quantized ANN over a disk-paged HNSW graph. Zero dependencies.
- 135 tests covering the CLI, core logic, invalid input and cross-platform paths.
- CI matrix (Node 20/22/24), CONTRIBUTING.md, SECURITY.md with a direct security contact.
- Zero runtime dependencies; Node >= 20; Apache-2.0 licensed.
