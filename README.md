# Fast Exact Myers Line Diff (WebAssembly SIMD128)

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/AdhityaSar/diff-speed-20261126-entry/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/AdhityaSar/diff-speed-20261126-entry/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

A dependency-free, byte-exact drop-in replacement for `makefun-diff 1.0.0` built for the [Diff two texts faster, 27 November 2026](https://make.fun/bounty/diff-speed-01-run-20261126) bounty on [make.fun](https://make.fun).

## Approach

- **WebAssembly SIMD128 engine** (`src/diff.c` compiled to `diff.wasm`) with zero-copy file I/O directly into WASM linear memory.
- **Fused SIMD128 JSON line scanning and 64-bit hashing** in a single pass with automatic fallback to `JSON.parse` + `solve.run()` for `\u` escapes or non-standard inputs.
- **Compact L2-resident read-only hash table** (4 bytes/slot, storing only old-text lines) for integer line interning.
- **Unique-line LIS anchor snake decomposition** (`>= 3` unique matching lines per anchor snake) combined with **exact forward Myers** (deletion-preferred tie-break, packed 32-bit trace) on each small gap.

## Run

```bash
node main.ts
```
