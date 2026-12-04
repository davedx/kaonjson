# kaonjson (Python)

**Ultra-fast, strict RFC 8259 JSON parser, serializer, and streaming engine for Python — powered by C11 + ARM64 NEON/PMULL with GIL-released parallel execution.**

- **1.9x – 5.8x faster** than stdlib `json.loads` on full Python object materialization (and releases the GIL during native parsing).
- **3.2x – 14.3x faster** than stdlib `json.dumps` on arbitrary Python dicts/lists (SIMD string escaping + 1-multiply Schubfach float formatting).
- **18x – 105x faster** on validation, minification, on-demand path queries, and flat-tape re-serialization.
- **110x faster** on 1D NumPy `float64` / `array.array` serialization (**5.82 GB/s** parallel across Apple Silicon P-cores).
- **Zero-compromise compliance**: 100% RFC 8259 + UTF-8 validation, `JSONTestSuite` verified, and PEP 561 typed (`py.typed` + `__init__.pyi`).

## Install

```bash
pip install kaonjson
```

## Quick Start

```python
import kaonjson

raw = b'{"user":{"name":"ada"},"scores":[99.5,100.0]}'

# 1. Drop-in loads / dumps (releases GIL during C parse!)
obj  = kaonjson.loads(raw)
text = kaonjson.dumps(obj)            # str
utf8 = kaonjson.dumps_bytes(obj)      # bytes

# 2. Zero-Python-object validation, minification, pretty, & parallel NDJSON
kaonjson.validate(raw)                # True
kaonjson.minify(raw)                  # b'{"user":{"name":"ada"},"scores":[99.5,100.0]}'
kaonjson.pretty(raw)                  # 2-space indented UTF-8 bytes
kaonjson.validate_ndjson(nd_bytes)    # parallel P-core validation -> doc count

# 3. One-shot on-demand path queries & numeric flattening
name = kaonjson.query(raw, "user", "name")       # "ada"
arr  = kaonjson.flatten_array(raw, "scores")     # array('d', [99.5, 100.0])
# Zero-copy into NumPy: np.frombuffer(kaonjson.flatten_float64(raw, "scores"), dtype=np.float64)

# 4. Lazy flat-tape document (up to 105x faster re-serialization + O(1) queries)
with kaonjson.parse_lazy(raw) as doc:
    print(doc.get("user", "name"))
    out_bytes = doc.to_bytes()

# 5. Parallel NumPy / array.array serialization (110x faster than json.dumps(arr.tolist()))
import numpy as np
vec = np.linspace(-100.0, 100.0, 100_000, dtype=np.float64)
json_bytes = kaonjson.dumps_bytes(vec)
```

## Benchmarks vs Stdlib `json` (Python 3.15.2, Apple M1 Pro)

| Workload | stdlib `json` | `kaonjson` | Speedup |
|---|---:|---:|---:|
| **Eager `loads(bytes)`** (6 corpora) | 0.08 – 0.52 GB/s | **0.49 – 1.57 GB/s** | **1.86x – 5.77x** |
| **Eager `dumps_bytes(obj)`** (6 corpora) | 0.05 – 0.47 GB/s | **0.57 – 1.79 GB/s** | **3.18x – 14.30x** |
| **Validation** (`validate`, 6 corpora) | 0.08 – 0.52 GB/s | **3.01 – 17.04 GB/s** | **18.9x – 68.0x** |
| **Minification** (`minify`, 6 corpora) | 0.03 – 0.24 GB/s | **1.50 – 7.80 GB/s** | **18.6x – 85.4x** |
| **Tape Re-Serialization** (`doc.to_bytes`, 6 corpora) | 0.05 – 0.46 GB/s | **2.19 – 13.95 GB/s** | **18.4x – 105.1x** |
| **On-Demand Query** (`twitter.json`) | 0.22 GB/s | **4.93 GB/s** | **22.3x** |
| **Numeric Flatten** (`canada.json` 111K floats) | 0.08 GB/s | **1.79 GB/s** | **23.8x** |
| **100K NumPy `float64` -> JSON bytes** | 0.05 GB/s | **5.82 GB/s** | **110.3x** |

## License

MIT — https://github.com/davedx/kaonjson
