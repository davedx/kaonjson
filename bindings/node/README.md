# kaonjson

**Ultra-fast, strict RFC 8259 JSON parser, validator, query engine, and serializer for Node.js — powered by C11 + ARM64 NEON/PMULL and Node-API 10.**

Beats V8's built-in `JSON.parse` on **all 6/6 standard JSON corpora** (up to **8.1x faster** on eager `parse(buf)`) and runs **5x–53x faster** on validation, minification, on-demand path queries, TypedArray serialization, re-serialization, and NDJSON streaming — while passing **100% of `JSONTestSuite`** and **1.28M+** IEEE-754 float proofs.

## Install

```bash
npm install kaonjson
```

- **Apple Silicon macOS (`darwin-arm64`)**: automatically installs the prebuilt `@kaonjson/darwin-arm64` native binary (zero compile step).
- **Other platforms (Linux arm64/x64, Intel macOS)**: automatically compiles from the bundled standalone C11 sources during `npm install` (requires a C11 compiler like `clang` or `gcc` and Node headers).
- **Node.js requirement**: `>= 20.19.0` (Node 20 LTS, 22 LTS, 24+ with Node-API 10).

## Quick Start

Works with both **ESM** (`import`) and **CommonJS** (`require`), with built-in TypeScript types (`index.d.ts`).

```js
import kaon from "kaonjson";

const buf = Buffer.from('{"user":{"name":"ada"},"scores":[99.5,100.0]}');

// 1. Eager parse -> plain JS values (beats V8 JSON.parse on 6/6 standard corpora)
const obj = kaon.parse(buf);
const typed = kaon.parse(buf, { typedArrays: true }); // dense numeric arrays -> Float64Array

// 2. Zero-V8-heap validation, minification, & parallel NDJSON (8x–53x faster than V8)
kaon.validate(buf);           // true
kaon.minify(buf);             // Buffer
kaon.pretty(buf);             // Buffer (2-space indented)
kaon.validateNDJSON(ndBuf);   // parallel P-core NDJSON validation

// 3. One-shot on-demand queries & numeric flattening (5x–33x faster than V8)
const name = kaon.query(buf, "user", "name");      // "ada"
const flat = kaon.flattenFloat64(buf, "scores");   // Float64Array [99.5, 100]

// 4. Lazy native flat-tape document (10x–45x faster re-serialization)
const doc = kaon.parseLazy(buf);
doc.get("user", "name");      // "ada"
doc.toBuffer();               // Buffer (parallel tape -> JSON)
doc.stringify();              // string
doc.free();                   // deterministic release (or let GC finalize)

// 5. Async off-main-thread libuv workers (never blocks event loop)
const asyncDoc = await kaon.parseLazyAsync(buf);
const asyncMin = await kaon.minifyAsync(buf);

// 6. Parallel TypedArray -> JSON Buffer & Streaming Writer (up to 35x faster than V8)
const arrBuf = kaon.stringifyTyped(new Float64Array([1.25, -0.5, 3.5]));

const sw = new kaon.StreamWriter();
sw.beginObject()
  .key("ok").bool(true)
  .key("vec").float64Array(new Float64Array([0.5, -0.5]))
  .endObject();
const outBuf = sw.finish();
```

## Benchmarks vs V8 Native `JSON` (Node v24.13.0, Apple M1 Pro)

| Workload | V8 Native `JSON` | `kaonjson` | Speedup |
|---|---:|---:|---:|
| **Validation** (`validate(buf)`, 6 corpora) | 0.36 – 0.89 GB/s | **4.29 – 18.87 GB/s** | **8.3x – 33.6x** |
| **Minification** (`minify(buf)`, 6 corpora) | 0.13 – 0.35 GB/s | **1.52 – 8.66 GB/s** | **9.5x – 31.1x** |
| **On-Demand Query** (`twitter`, `citm`, `gsoc`) | 0.36 – 0.85 GB/s | **12.01 – 18.95 GB/s** | **22.3x – 33.8x** |
| **Re-Serialization** (`doc.toBuffer()`, 6 corpora) | 0.17 – 0.51 GB/s | **2.25 – 13.95 GB/s** | **10.7x – 45.2x** |
| **TypedArray Serialization** (`100K Float64Array`) | 0.19 GB/s | **6.58 GB/s** | **35.1x** |
| **16 MB NDJSON Validation** (47,580 lines) | 0.34 GB/s | **13.24 – 16.79 GB/s** | **39.5x – 53.4x** |
| **Eager `parse(buf)` — `canada.json`** | 0.39 GB/s | **3.20 GB/s** | **8.18x** |
| **Eager `parse(buf)` — `mesh.json`** | 0.50 GB/s | **1.83 – 2.26 GB/s** | **3.66x – 4.50x** |
| **Eager `parse(buf)` — `apache_builds.json`** | 0.70 GB/s | **1.62 – 1.98 GB/s** | **2.31x – 2.85x** |
| **Eager `parse(buf)` — `gsoc-2018.json`** | 0.91 GB/s | **1.37 – 1.40 GB/s** | **1.51x – 1.54x** |
| **Eager `parse(buf)` — `citm_catalog.json`** | 0.49 GB/s | **0.66 GB/s** | **1.36x** |
| **Eager `parse(buf)` — `twitter.json`** | 0.36 GB/s | **0.48 GB/s** | **1.35x** |

## Strict Compliance & Security

- **RFC 8259 + RFC 3629 UTF-8**: Rejects invalid numbers, trailing commas, unescaped control characters, lone surrogates, and malformed UTF-8.
- **`__proto__` safe**: Always defines `"__proto__"` as an own data property (identical to `JSON.parse`, never mutating `Object.prototype`).
- **CSP compatible**: Automatically falls back gracefully when launched with `--disallow-code-generation-from-strings`.

## License

MIT — see [LICENSE](./LICENSE). Source repository: https://github.com/davedx/kaonjson
