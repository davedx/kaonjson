# kaonjson

[![npm](https://img.shields.io/npm/v/kaonjson?label=npm&color=cb3837)](https://www.npmjs.com/package/kaonjson)
[![PyPI](https://img.shields.io/pypi/v/kaonjson?label=PyPI&color=3775a9)](https://pypi.org/project/kaonjson/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

**Ultra-fast, strict RFC 8259 multi-architecture JSON serialization and deserialization (ARM64 & x86_64, with dedicated Apple Silicon NEON/PMULL acceleration) — portable C11 core, native Swift bindings, a [Node.js npm package](https://www.npmjs.com/package/kaonjson), and a [Python PyPI package](https://pypi.org/project/kaonjson/).**

- **Node.js (npm)**: [`kaonjson`](https://www.npmjs.com/package/kaonjson) (`npm install kaonjson`)
- **Python (PyPI)**: [`kaonjson`](https://pypi.org/project/kaonjson/) (`pip install kaonjson`)
- **Swift (SPM)** & **C/C++ (CMake)**: directly from this repository

---

## What is this?

`kaonjson` is a multi-architecture, high-throughput JSON parser and serializer written in portable C11 — with dedicated ARM64 NEON/PMULL SIMD kernels on Apple Silicon & Linux ARM64, a portable SWAR + multi-core C11 backend on x86_64 (Intel macOS & Linux), thin Swift bindings, a zero-dependency Node-API 10 addon, and a GIL-released CPython C-API extension. It is built from first principles to push JSON **reading, writing, and streaming** **2x–11x faster** than state-of-the-art C/C++ libraries (`yyjson` and `simdjson`), up to **53x faster than V8's native `JSON`** in Node.js, and up to **110x faster than stdlib `json`** in Python — without relaxing correctness:

- **Multi-Architecture Support (ARM64 & x86_64)**: Runs out of the box on Apple Silicon (M-series Macs & A-series iPhones/iPads), Linux ARM64, Intel macOS, and Linux x86_64. ARM64 gets full NEON/PMULL SIMD acceleration; x86_64 runs the portable C11 SWAR, 1-multiply Schubfach, and multi-core work-stealing engine (with dedicated AVX2/AVX-512 SIMD kernels next on the roadmap).
- **Synchronous Read & Write**: Parses JSON into a compact, 8-byte pre-order flat tape DOM and serializes back to minified or pretty JSON at up to **19.9 GB/s read** and **36.3 GB/s write** on Apple Silicon (M1 Pro).
- **Streaming Read & Write**: Incremental chunked pull parser (resilient down to 1-byte chunk splits), parallel NDJSON stream parser (**14.9 GB/s**), and a buffered / zero-copy parallel sink writer (**up to 54 GB/s**).
- **Zero-compromise Compliance**: Passes 100% of `JSONTestSuite` (sync and 3-byte chunked streaming), full RFC 3629 UTF-8 validation, and **1.28M+** independent-oracle IEEE-754 shortest round-trip float proofs.

---

## Who is this for?

- **Node.js & Python developers** across macOS and Linux (ARM64 and x86_64) who want faster JSON parsing, validation, minification, path queries, NumPy/TypedArray serialization, or NDJSON streaming.
- **macOS & iOS engineers** bottlenecked by `JSONSerialization` / `Codable` (or even `yyjson` / `simdjson`) on large API payloads, GeoJSON/map tiles, ML embeddings, telemetry logs, or local caches.
- **C/C++ and systems developers** building high-throughput data pipelines, proxies, log/NDJSON processors, or LLM/agent streaming services on ARM64 or x86_64 workstations and servers.
- **Anyone who needs fast JSON *writing* as well as *reading*** — most SIMD libraries only accelerate parsing, while `kaonjson` applies SIMD/SWAR, stateless pre-order tapes, and 1-multiply Schubfach formatting to serialization and streaming output too.

---

## How to use it

### Option 1: Swift Package Manager (macOS & iOS)

Add `kaonjson` to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/davedx/kaonjson.git", branch: "main")
]
```

Then import `KaonJSON` in Swift:

```swift
import Foundation
import KaonJSON

// 1. Synchronous Read & Write
let raw = #"{"city":"Montréal","coords":[-73.5673,45.5017],"count":42}"#
let doc = try KJDocument(string: raw)

let city   = doc.root["city"]?.stringValue       // "Montréal"
let count  = doc.root["count"]?.int64Value       // 42
let coords = doc.root["coords"]?.arrayElements() // [-73.5673, 45.5017]

let compactData = try doc.serialize()            // Minified JSON Data
let prettyData  = try doc.serialize(pretty: true)

// 2. Streaming Write (buffered 64 KB SIMD sink)
var output = Data()
let writer = KJStreamWriter { chunk in
    output.append(contentsOf: chunk)
    return true
}
try writer.beginObject()
try writer.key("embedding")
try writer.writeDoubleArray([0.125, -0.5, 0.875])
try writer.endObject()
try writer.flush()
```

### Option 2: C / C++ via CMake

```cmake
add_subdirectory(kaonjson)
target_link_libraries(my_app PRIVATE kaonjson)
```

#### Synchronous Read & Write (C11)

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kaonjson/kj.h"

int main(void) {
    const char* json = "{\"user\":\"ada\",\"scores\":[99.5,100.0]}";

    // Parse (reusable kj_parser_t avoids allocations across repeated calls)
    kj_parser_t* parser = kj_parser_create();
    kj_result_t res;
    kj_doc_t* doc = kj_parse(parser, json, strlen(json), NULL, &res);
    if (!doc) {
        fprintf(stderr, "Parse error %d at byte %zu: %s\n", res.err, res.pos, res.msg);
        kj_parser_destroy(parser);
        return 1;
    }

    // Read DOM values in O(1)
    kj_val_t root = kj_doc_root(doc);
    kj_val_t user;
    if (kj_obj_get(root, "user", 4, &user)) {
        kj_str_t s = kj_val_get_str(user);
        printf("user = %.*s\n", (int)s.len, s.ptr);
    }

    // Serialize back to JSON (or kj_write_to_buf for zero-allocation output)
    size_t out_len = 0;
    char* out = kj_write(doc, NULL, &out_len, NULL);
    printf("serialized = %s\n", out);

    free(out);
    kj_parser_destroy(parser);
    return 0;
}
```

#### Streaming Read (Chunked Pull & NDJSON)

```c
#include "kaonjson/kj.h"

// Incremental chunked pull (feed arbitrary 1B .. multi-MB chunks from a socket or file)
kj_stream_reader_t* sr = kj_sr_create(KJ_READ_DEFAULT);
kj_token_t batch[256];
size_t count = 0;

kj_sr_feed(sr, chunk_ptr, chunk_len, is_eof);
while (kj_sr_next_batch(sr, batch, 256, &count) == KJ_OK) {
    for (size_t i = 0; i < count; i++) {
        // Handle batch[i].kind (KJ_TOK_KEY, KJ_TOK_STRING, KJ_TOK_DOUBLE, ...)
    }
}
kj_sr_destroy(sr);
```

For NDJSON streams, call `kj_parse_ndjson(data, len, opts, callback, ctx)` — automatically parallelized across Apple Silicon P-cores for large streams.

### Option 3: Node.js ([npm: `kaonjson`](https://www.npmjs.com/package/kaonjson), Node-API 10)

Published on npm as [`kaonjson`](https://www.npmjs.com/package/kaonjson) (with prebuilt Apple Silicon binary [`kaonjson-darwin-arm64`](https://www.npmjs.com/package/kaonjson-darwin-arm64) via `optionalDependencies`, automatic bundled-C11 source-compile fallback on other platforms, CJS + ESM + TypeScript declarations):

```bash
npm install kaonjson
```

```js
import kaon from "kaonjson";

const buf = Buffer.from('{"user":{"name":"ada"},"scores":[99.5,100.0]}');

// 1. Eager parse (beats V8 JSON.parse(buf.toString()) on ALL 6/6 standard corpora — up to 8.1x!)
const obj = kaon.parse(buf);
const withTyped = kaon.parse(buf, { typedArrays: true }); // numeric arrays -> Float64Array

// 2. Zero-V8-heap validation, minification, & NDJSON streaming (6x–23x faster than V8)
kaon.validate(buf);        // true
kaon.minify(buf);          // Buffer
kaon.validateNDJSON(ndBuf); // parallel P-core NDJSON validation

// 3. On-demand queries & native tape document (10x–41x faster than V8)
const name = kaon.query(buf, 'user', 'name');       // "ada" (zero full-tree allocation)
const flat = kaon.flattenFloat64(buf, 'scores');    // Float64Array [99.5, 100]

const doc = kaon.parseLazy(buf);                    // stays on native flat tape
const out = doc.toBuffer();                         // parallel tape -> Buffer
doc.free();

// 4. Parallel TypedArray -> JSON Buffer (up to 30x faster than V8 JSON.stringify)
const jsonBuf = kaon.stringifyTyped(new Float64Array([1.25, -0.5, 3.5]));
```

### Option 4: Python ([PyPI: `kaonjson`](https://pypi.org/project/kaonjson/), CPython C-API)

Published on PyPI as [`kaonjson`](https://pypi.org/project/kaonjson/) (`bindings/python/`, PEP 561 typed, GIL-released parallel parsing & serialization, parallel NumPy/buffer serialization):

```bash
pip install kaonjson
```

```python
import kaonjson

raw = b'{"user":{"name":"ada"},"scores":[99.5,100.0]}'

obj  = kaonjson.loads(raw)                      # 1.9x–5.8x faster than stdlib json.loads (releases GIL)
utf8 = kaonjson.dumps_bytes(obj)                # 3.2x–14.3x faster than stdlib json.dumps
name = kaonjson.query(raw, "user", "name")      # 22x faster on-demand extraction
flat = kaonjson.flatten_float64(raw, "scores")  # 24x faster packed float64 bytes (zero-copy NumPy)

with kaonjson.parse_lazy(raw) as doc:
    out = doc.to_bytes()                        # up to 105x faster parallel tape re-serialization
```

---

## Performance Benchmarks (Apple M1 Pro, `-O3 -flto=thin -arch arm64`)

Measured against state-of-the-art C/C++ baselines (`yyjson` insitu / pre-allocated pool and `simdjson` DOM / `parse_many`):

### 1. Synchronous Read (GB/s)
| Dataset | Size | `yyjson` (insitu) | `simdjson` (DOM) | `kaonjson` | Speedup vs Fastest Baseline |
|---|---:|---:|---:|---:|---:|
| `twitter.json` | 617 KB | 3.56 | 3.36 | **8.98** | **2.52x** |
| `citm_catalog.json` | 1.69 MB | 3.67 | 3.94 | **14.79** | **3.75x** |
| `canada.json` | 2.20 MB | 1.51 | 1.19 | **5.76** | **3.82x** (`4.84x` vs `simdjson`) |
| `gsoc-2018.json` | 3.25 MB | 3.48 | 4.24 | **19.93** | **4.71x** |
| `mesh.json` | 707 KB | 1.29 | 1.20 | **4.30** | **3.33x** |
| `apache_builds.json` | 124 KB | 2.38 | 3.74 | **6.47** | **1.73x** (`2.72x` vs `yyjson`) |

### 2. Synchronous Write (GB/s)
| Dataset | Output | `yyjson` (pool) | `kaonjson` | `kaonjson` (full re-escape check) | Speedup vs `yyjson` |
|---|---:|---:|---:|---:|---:|
| `twitter.json` | 456 KB | 4.51 | **16.29** | **15.18** | **3.61x** |
| `citm_catalog.json` | 489 KB | 2.98 | **11.27** | **11.45** | **3.84x** |
| `canada.json` | 2.04 MB | 1.19 | **6.03** | **5.99** | **5.06x** |
| `gsoc-2018.json` | 3.00 MB | 4.61 | **36.28** | **30.30** | **7.88x** |
| `apache_builds.json` | 92 KB | 4.79 | **11.77** | **9.59** | **2.46x** |
| `mesh.json` | 635 KB | 1.39 | **3.82** | **3.79** | **2.74x** |

### 3. Streaming Write — Zero-Copy Parallel Sink (GB/s)
| Dataset | `yyjson` | `kaonjson` Stream Write | Speedup |
|---|---:|---:|---:|
| `twitter.json` | 4.51 | **26.94** | **5.97x** |
| `citm_catalog.json` | 2.98 | **15.24** | **5.11x** |
| `canada.json` | 1.19 | **6.39** | **5.36x** |
| `gsoc-2018.json` | 4.61 | **42.81 – 54.06** | **9.29x – 11.74x** |
| `apache_builds.json` | 4.79 | **15.14** | **3.16x** |
| `mesh.json` | 1.39 | **3.96** | **2.85x** |

### 4. Streaming Read — 16 MB NDJSON Stream (47,580 documents)
| Engine | Throughput | Speedup |
|---|---:|---:|
| `simdjson::parse_many` | 2.73 GB/s | 1.00x |
| **`kaonjson` (`kj_parse_ndjson`)** | **14.87 GB/s** | **5.44x** |

### 5. Node.js (Node-API 10) vs V8 Native `JSON` (Node v24.13.0, Apple M1 Pro)

Run `node bindings/node/bench_v8.mjs` to reproduce:

| Category / Workload | V8 Native `JSON` | `kaonjson` (Node-API 10) | Speedup |
|---|---:|---:|---:|
| **Validation** (`validate(buf)` across 6 corpora) | 0.36 – 0.89 GB/s | **4.29 – 18.87 GB/s** | **8.3x – 33.6x** |
| **Minification** (`minify(buf)` across 6 corpora) | 0.13 – 0.35 GB/s | **1.52 – 8.66 GB/s** | **9.5x – 31.1x** |
| **On-Demand Query** (`twitter`, `citm`, `gsoc`) | 0.36 – 0.85 GB/s | **12.01 – 18.95 GB/s** | **22.3x – 33.8x** |
| **Numeric Flatten** (`canada.json` 111K coords -> `Float64Array`) | 0.33 GB/s | **1.79 GB/s** | **5.43x** |
| **Re-Serialization** (`doc.toBuffer()` across 6 corpora) | 0.17 – 0.51 GB/s | **2.25 – 13.95 GB/s** | **10.7x – 45.2x** |
| **TypedArray Serialization** (`100K Float64Array -> Buffer`) | 0.19 GB/s | **6.58 GB/s** | **35.1x** |
| **16 MB NDJSON Validation** (47,580 lines) | 0.34 GB/s | **13.24 – 16.79 GB/s** | **39.5x – 53.4x** |
| **Eager `parse(buf)` — `canada.json`** | 0.39 GB/s *(0.44 Str)* | **3.20 GB/s** | **8.18x** *(7.3x vs Str)* |
| **Eager `parse(buf)` — `mesh.json`** | 0.50 GB/s *(0.56 Str)* | **1.83 GB/s** *(2.26 Typed)* | **3.66x – 4.50x** *(4.0x vs Str)* |
| **Eager `parse(buf)` — `apache_builds.json`** | 0.70 GB/s *(0.73 Str)* | **1.62 – 1.98 GB/s** | **2.31x – 2.85x** *(2.7x vs Str)* |
| **Eager `parse(buf)` — `gsoc-2018.json`** | 0.91 GB/s *(1.01 Str)* | **1.37 – 1.40 GB/s** | **1.51x – 1.54x** *(1.39x vs Str)* |
| **Eager `parse(buf)` — `citm_catalog.json`** | 0.49 GB/s | **0.66 GB/s** | **1.36x** |
| **Eager `parse(buf)` — `twitter.json`** | 0.36 GB/s | **0.48 GB/s** | **1.35x** |

> **How eager `parse(buf)` beats V8 `JSON.parse` on ALL 6 of 6 corpora:** `kaonjson` uses a **Hybrid Shared-Tape TurboFan Materializer**: C11/NEON/PMULL parses & validates JSON at 5–20 GB/s into reusable shared `Int32Array` + `Float64Array` + single-call Latin-1/UTF-8 string slabs with super-instructions for homogeneous numeric arrays, 2D coordinate pairs, and repeated-shape object arrays — letting V8 TurboFan allocate `PACKED_DOUBLE_ELEMENTS` arrays and in-object HiddenClass literals directly in NewSpace with zero per-node N-API crossings (automatically falling back to direct single-copy 64-batched C materialization for multi-MB prose-string documents like `gsoc-2018.json`, and gracefully respecting `--disallow-code-generation-from-strings`).

### 6. Python (CPython C-API) vs Stdlib `json` (Python 3.15.2, Apple M1 Pro)

Run `python3 bindings/python/benchmarks/bench_python.py` to reproduce:

| Workload | stdlib `json` | `kaonjson` (PyPI) | Speedup |
|---|---:|---:|---:|
| **Eager `loads(bytes)`** (6 corpora) | 0.08 – 0.52 GB/s | **0.49 – 1.57 GB/s** | **1.86x – 5.77x** |
| **Eager `dumps_bytes(obj)`** (6 corpora) | 0.05 – 0.47 GB/s | **0.57 – 1.79 GB/s** | **3.18x – 14.30x** |
| **Validation** (`validate`, 6 corpora) | 0.08 – 0.52 GB/s | **3.01 – 17.04 GB/s** | **18.9x – 68.0x** |
| **Minification** (`minify`, 6 corpora) | 0.03 – 0.24 GB/s | **1.50 – 7.80 GB/s** | **18.6x – 85.4x** |
| **Tape Re-Serialization** (`doc.to_bytes`, 6 corpora) | 0.05 – 0.46 GB/s | **2.19 – 13.95 GB/s** | **18.4x – 105.1x** |
| **On-Demand Query** (`twitter.json`) | 0.22 GB/s | **4.93 GB/s** | **22.3x** |
| **Numeric Flatten** (`canada.json` 111K floats) | 0.08 GB/s | **1.79 GB/s** | **23.8x** |
| **100K NumPy `float64` -> JSON bytes** | 0.05 GB/s | **5.82 GB/s** | **110.3x** |

---

## Verification & Conformance

- **Strict RFC 8259 + UTF-8**: `JSONTestSuite` **95/95 `y_`**, **188/188 `n_`**, **35 `i_`** (zero crashes) in both synchronous mode and adversarial 3-byte chunked streaming mode (`tests/test_conformance.cpp`).
- **Independent-Oracle IEEE-754 Float Proof** (`tests/test_floats.cpp` + `tests/gen_float_adversarial.py`):
  - **1,288,463 doubles** verified against `strtod` (bit-exact round-trip), mathematical shortest-length proof (neither 1-digit-shorter neighbor round-trips), and exact `(significand, exp10)` tie-breaking parity with `yyjson` (Dragonbox/Schubfach) — covering all 2,046 powers of 2 ±3 ULPs, 60,000 subnormals, all 633 powers of 10 ±3 ULPs, 50,028 continued-fraction worst-case doubles, all floats in `canada.json` & `mesh.json`, and 1,000,000 random bit patterns (**0 errors**).
  - **502,645 decimal strings** verified bit-exact against `strtod` — including 58,172 continued-fraction worst-case 16–19 digit decimals (hitting 1,838 Eisel-Lemire ambiguity fallbacks and 8,324 128-bit `p5_lo` carry propagations) and 954 exact & ±1-at-digit-780 perturbed halfway midpoints up to 768+ digits (**0 errors**).

---

## Key Architectural Innovations

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design blueprint:

1. **Stateless 64-Bit Pre-Order Flat Tape**: Compact 8-byte words (60-bit inline integers, zero-copy strings with pre-verified cleanliness bit, O(1) subtree skip offsets). Comma/colon placement depends solely on `(prev_tag, curr_tag)` — requiring zero stack, zero recursion, and enabling embarrassingly parallel serialization and zero-copy streaming sinks.
2. **Algebraic Parallel Monoid Single-Document Parser**: 2-phase ARM64 NEON + `vmull_p64` (PMULL) quote-parity prefix-XOR + Dyck-monoid cross-chunk bracket/grammar stitching over Apple Silicon's shared L2 cache with 128-byte cache-line-isolated reusable worker arenas (zero per-call `malloc`/`mmap`).
3. **Pure-GPR 8-Byte SWAR + 64-Byte NEON Hybrid Kernels**: Avoids Apple Silicon's 7–10 cycle NEON↔GPR domain-crossing stall on short keys/strings and 1–19 digit floats, while engaging 4-wide NEON + `vqtbl1q` + `vmull_p64` on 64-byte blocks and long strings.
4. **1-Multiply Schubfach Double Formatter**: Derives interval bounds `vbl`/`vbr` via 128-bit bit-shift + add/sub from a single `UMULH` product, eliminating 66% of 128-bit multiplications while guaranteeing shortest bit-exact IEEE-754 round-trips.

---

## Building & Running Tests

### CMake (C/C++ Library & Full Test Suite)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Swift Package (macOS & iOS)
```bash
swift build -c release
swift run -c release KaonJSONSmoke
```

### Node.js Package (Build, Test, & Pack Standalone Tarballs)
```bash
cd bindings/node
npm run build         # stages native C11 sources & compiles prebuilds/<triple>/kaonjson.node
npm test              # unit tests, edge cases, & full corpus deepStrictEqual vs V8
npm run bench         # head-to-head benchmark suite vs V8 native JSON
npm run pack:release  # creates standalone dist/kaonjson-*.tgz & dist/kaonjson-darwin-arm64-*.tgz
```

### Python Package (Build Wheel/sdist, Test, & Benchmark)
```bash
cd bindings/python
python3 -m build                      # produces standalone dist/kaonjson-0.1.0.tar.gz & .whl
pip install dist/kaonjson-*.whl
python3 tests/test_kaonjson.py        # unit tests, NumPy, GIL-release, 6 corpora & JSONTestSuite
python3 benchmarks/bench_python.py    # head-to-head benchmark suite vs stdlib json
```
