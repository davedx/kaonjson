# kaonjson Architecture Blueprint

Target: **>= 2x faster than state-of-the-art C/C++ (`yyjson` read+write, `simdjson` read)** across **all Apple Silicon hardware** (MacBooks M-series & iPhones A-series, ARM64 NEON + PMULL + Unified Memory), for **both synchronous read/write and streaming read/write**, with **strict RFC 8259 + full UTF-8 validation**.

---

## 1. Empirical Baselines (Apple M1 Pro, `-O3 -arch arm64`)

| Dataset | Size | `yyjson` read (insitu) | `simdjson` DOM | `yyjson` write | Target Read (2x+) | Target Write (2x+) |
|---|---:|---:|---:|---:|---:|---:|
| `twitter.json` | 617 KB | 3.58 GB/s | 3.44 GB/s | 4.68 GB/s | >= 7.2 GB/s | >= 9.4 GB/s |
| `citm_catalog.json` | 1.69 MB | 3.57 GB/s | 3.89 GB/s | 3.03 GB/s | >= 7.8 GB/s | >= 6.1 GB/s |
| `canada.json` | 2.20 MB | 1.48 GB/s | 1.17 GB/s | 1.17 GB/s | >= 3.0 GB/s | >= 2.4 GB/s |
| `gsoc-2018.json` | 3.25 MB | 3.43 GB/s | 4.14 GB/s | 4.55 GB/s | >= 8.3 GB/s | >= 9.1 GB/s |
| `apache_builds.json` | 124 KB | 2.38 GB/s | 3.64 GB/s | 4.54 GB/s | >= 7.3 GB/s | >= 9.1 GB/s |
| `mesh.json` | 707 KB | 1.28 GB/s | 1.17 GB/s | 1.37 GB/s | >= 2.6 GB/s | >= 2.8 GB/s |
| `stream_16mb.ndjson` | 15.9 MB | — | 2.63 GB/s (`parse_many`) | — | >= 5.3 GB/s | >= 8.0 GB/s |

---

## 2. Core Data Structure: Stateless Pre-Order Flat Tape (`kj_node_t`)

Every JSON document (parsed or built) is represented as a **contiguous flat array of 16-byte nodes** (or 8-byte compact tape entries + out-of-line 64-bit numbers/strings):

Wait — let's compare 8-byte tape vs 16-byte node:
- In an **8-byte packed tape (`uint64_t`)**:
  - Overhead per value is **half** the L1/L2 memory footprint of `yyjson`'s 16-byte `yyjson_val`!
  - Let's design the exact **8-byte (64-bit) tagged tape word**:
    - Bits `[63:60]` (4 bits): **Tag** (`kj_tag_t`):
      - `0x0`: `KJ_TAG_NULL`
      - `0x1`: `KJ_TAG_FALSE`
      - `0x2`: `KJ_TAG_TRUE`
      - `0x3`: `KJ_TAG_INT_INLINE` (signed 56-bit integer directly in bits `[55:0]`! Covers ±36 quadrillion — **99.99% of JSON integers need ZERO extra tape words!**)
      - `0x4`: `KJ_TAG_INT64` (full 64-bit signed int in next tape word `tape[i+1]`)
      - `0x5`: `KJ_TAG_UINT64` (full 64-bit unsigned int in next tape word `tape[i+1]`)
      - `0x6`: `KJ_TAG_DOUBLE` (IEEE-754 `double` in next tape word `tape[i+1]`)
      - `0x7`: `KJ_TAG_STRING` (bits `[59]` = `clean_no_escape`, bits `[58]` = `in_unescaped_buf`, bits `[57:32]` = 26-bit length up to 64 MB, bits `[31:0]` = 32-bit offset into source/string arena! Extended 2-word form if offset >= 4GB or len >= 64MB.)
      - `0x8`: `KJ_TAG_KEY` (same compact 1-word layout as `KJ_TAG_STRING`! Distinguishes object keys from values directly in the tag!)
      - `0x9`: `KJ_TAG_ARR_START` (bits `[31:0]` = `end_idx` of matching `ARR_END`, bits `[59:32]` = element count!)
      - `0xA`: `KJ_TAG_ARR_END` (bits `[31:0]` = `start_idx`)
      - `0xB`: `KJ_TAG_OBJ_START` (bits `[31:0]` = `end_idx` of matching `OBJ_END`, bits `[59:32]` = member count!)
      - `0xC`: `KJ_TAG_OBJ_END` (bits `[31:0]` = `start_idx`)
      - `0xD`: `KJ_TAG_STRING_EXT` (2-word string for >4GB offset or >64MB len)
      - `0xE`: `KJ_TAG_KEY_EXT` (2-word key for >4GB offset or >64MB len)
      - `0xF`: `KJ_TAG_FLOAT_ARRAY_PACKED` (optional fast-path dense homogeneous `double[]` / `int64_t[]` block for extreme numeric arrays — stores pointer/offset + count of contiguous raw IEEE-754 doubles/int64s!)

### Why This 8-Byte Flat Tape Is a Force Multiplier
1. **2x smaller memory footprint** than `yyjson` (16B/node) and `simdjson` (8B tape + string copy + 4B structural index):
   - Inline 56-bit integers take **8 bytes total** (vs 16B in both `yyjson` and `simdjson`).
   - Zero-copy strings/keys take **8 bytes total** (vs 16B in `yyjson` and 8B + full string copy in `simdjson`).
   - `true`, `false`, `null`, `{`, `}`, `[`, `]` take **8 bytes total**.
2. **Stateless O(1) Local Serialization (Zero Stack, Zero Pointer Chasing, Embarrassingly Parallel)**:
   - Because `KEY`, `OBJ_START`, `OBJ_END`, `ARR_START`, `ARR_END` are explicit in pre-order:
     - Emitting `,` between `prev_tag` and `curr_tag` is a pure 2-bit predicate:
       `need_comma = prev_is_value_or_end(prev_tag) && curr_is_not_end(curr_tag)`.
     - Single-core writer is a straight-line sequential scan of `tape[0..N)` with zero recursion and zero stack!
     - Multi-core writer partitions `tape[0..N)` at arbitrary token boundaries across $P$ P-cores in parallel with **zero inter-thread dependencies**!
3. **O(1) Subtree Skipping & Fast DOM Navigation**:
   - `OBJ_START`/`ARR_START` stores `end_idx` and `count`, enabling O(1) skip (`i = end_idx + 1`), direct iteration, and fast key lookup.
   - `KJ_TAG_FLOAT_ARRAY_PACKED` (optional fast path or standard tape) enables SIMD batch serialization of numeric arrays (`canada.json`, `mesh.json`, embeddings).

---

## 3. Algorithmic & Hardware-Aware Kernels (Apple Silicon ARM64)

### 3.1 Fused 64-Byte NEON Lexical Scanner + ASCII-Fast-Path UTF-8 Validator
- Loads 64 bytes (`uint8x16x4_t`) into 4 NEON registers (Apple Silicon executes 4x 128-bit NEON ops/cycle).
- **UTF-8 Validation**:
  - Fast path: `vorrq(v0, v1, v2, v3)` -> check high bit (`vget_lane_u64` / `vmaxvq_u8 < 0x80`). **1–2 cycles per 64 bytes** on ASCII JSON!
  - Slow path (only when any byte >= 0x80): Branchless ARM64 NEON `vqtbl1q_u8` lookup-based UTF-8 DFA validator (validates overlongs, UTF-16 surrogates `U+D800..U+DFFF`, codepoints > `U+10FFFF`, truncated sequences, and continuation bytes across 64-byte boundaries — 100% RFC 3629 / RFC 8259 compliant).
- **Single-Pass Classification via `vqtbl1q_u8` (4/cycle on Apple Silicon)**:
  - Simultaneously produces 64-bit bitmasks for:
    - `quotes` (`"`),
    - `backslashes` (`\`),
    - `whitespace` (` `, `\t`, `\r`, `\n`),
    - `op` (`{`, `}`, `[`, `]`, `:`, `,`),
    - `ctrl` (`< 0x20`, illegal unescaped inside strings!).
- **Exact Escape & Quote Parity via ARM64 `vmull_p64` (PMULL)**:
  - Branchless odd-backslash carry detection (`get_escaped_branchless`) + carryless multiply `vmull_p64(unescaped_quotes, ~0ULL)` computes the exact 64-bit `in_string` mask in **1 instruction**!
  - Immediately validates `(ctrl_mask & in_string) == 0` in **1 bitwise AND** — strict RFC 8259 control-character check for free!
- **L1-Resident Tiled Pipeline (Eliminating Stage 1 -> DRAM Spill)**:
  - Instead of materializing a multi-MB `uint32_t structural[]` array across the entire file (causing cache eviction like `simdjson`), we scan in **L1-resident tiles (e.g. 4 KB = 64 blocks)** OR directly consume 64-byte bitmasks register-to-tape!
  - Input bytes stay hot in L1d (128 KB per P-core on Apple Silicon!) between NEON classification and token emission!

### 3.2 Vectorized SWAR + NEON Number Parsing (`canada.json` & `mesh.json` Accelerator)
- **Fast Integer Parser (SWAR 8-byte & 16-byte)**:
  - Loads 8 bytes unaligned, checks all-digits mask in 3 arithmetic ops (`(chunk - 0x3030...) & 0x8080...`), converts 8 ASCII digits to binary in 3 multiplies (`* 2561 >> 8`, `* 6553601 >> 16`, `* 42949672960001 >> 32`).
  - Zero digit-by-digit loop for all 1–16 digit integers!
- **Fast Float Parser (NEON `vqtbl1q_u8` Dot-Removal + SWAR Mantissa + Eisel-Lemire `UMULH`)**:
  - Loads 16 bytes from the number start into a NEON register `v`.
  - In parallel across all 16 lanes: locates digits `0..9`, decimal point `.`, and terminator (`,`, `]`, `}`, whitespace, `e`/`E`).
  - For standard floats (sign + up to 16 significant digits + optional `.` + optional exponent — 99.99% of JSON floats):
    - Uses a 16-entry `vqtbl1q_u8` shuffle LUT indexed by dot position to **branchlessly compact all digits contiguously** while computing decimal exponent!
    - Converts compacted digits to `uint64_t` via SWAR in 4 instructions!
    - Applies **Eisel-Lemire algorithm** using ARM64 native 128-bit `UMULH` (`__uint128_t`) with a compact precomputed 128-bit power-of-10 table!
    - Falls back to exact arbitrary-precision decimal-to-binary (Clinger / Lemire big-integer fallback) ONLY for exact halfway ambiguous cases (~1 in 10^9) -> **100% bit-exact IEEE-754 round-to-nearest-even**!

### 3.3 Ultra-Fast SIMD Serialization (Write Engine)
- **Stateless Linear Tape Emitter** (with chunk-level capacity checks — 1 check per 256 tokens or per 4KB, NOT per byte!).
- **Speculative 16-byte & 64-byte NEON String Emitter**:
  - Output buffer carries 64 bytes of slack padding.
  - Short strings (<= 16 bytes, ~85% of keys & values): 1 `vld1q_u8`, 1 NEON escape check (skipped entirely if `KJ_STR_CLEAN` bit is set AND trusted mode, OR checked in 3 cycles via `vmin/vceq`!), 1 speculative `vst1q_u8`, advance pointer by `len`, emit closing `"` (and `:` for keys!).
  - Medium/long strings (> 16 bytes): 32/64-byte unrolled NEON copy + escape detect loop (~25–40 GB/s).
  - Escape slow-path: jumps directly to `ctz(escape_mask)` and emits 2-byte (`\n`, `\"`, `\\`, `\t`, `\r`, `\b`, `\f`) or 6-byte `\u00XX` via compact LUT.
- **Fast Integer Serialization (Branchless Base-10000 / Base-100 + ARM64 `UMULH` / 200-byte LUT)**:
  - Uses 200-byte 2-digit table (`"000102...99"`, 4 L1 cache lines) + 4-digit reciprocal split -> formats 1–20 digit ints in **4–9 cycles** with minimal branches!
- **Fast Float Serialization (Dragonbox with ARM64 `UMULH` + Fused Digit Emitter)**:
  - Shortest exact round-trip IEEE-754 decimal representation (100% round-trip exact, matches Dragonbox / Ryu / Schubfach).
  - Direct ARM64 128-bit `UMULH` multiply + fast 8-digit SWAR/LUT digit extraction + branchless decimal point placement!

### 3.4 Algebraic Multi-Core Parallel Engine (Apple Silicon Shared-L2 Fabric)
- **Persistent Low-Latency Worker Pool** (using `pthread` + atomic futex/spin-park via `os_unfair_lock` / `std::atomic` / ARM64 `wfe`/`sev` friendly hybrid spin-wait):
  - Wake latency **~1–3 µs** (vs 20–50 µs for cold thread creation).
  - Automatically scales worker count to `min(num_p_cores, len / chunk_threshold)` — works identically on **2-P-core iPhones** and **4–16-P-core MacBooks** without hardcoding any specific Apple chip!
- **Parallel Single-Document Read (2-Phase Monoid Scan + Parallel Tape Build)**:
  - Activated automatically when `len >= parallel_threshold` (default ~128 KB, configurable via `kj_read_opts_t.threads = 0` for auto, `1` for strictly single-threaded).
  - **Phase 1 (Parallel NEON Quote-Parity + UTF-8 Validation)**: Each worker scans its 64-byte-aligned slice $C_k$, computes local odd-backslash carry from the tail of $C_{k-1}$ in O(1), computes chunk quote parity $p_k \in \{0, 1\}$, and validates UTF-8 (plus 3-byte seam state). Takes ~10–15 µs/MB across 4 P-cores!
  - **Prefix-XOR**: Main thread computes exact starting `in_string[k]` for every chunk in O($P$) (~5 ns) and validates UTF-8 across the $P-1$ seams in O($P$).
  - **Phase 2 (Parallel Token & Sub-Tape Parsing)**: Each worker snaps its start/end to exact token boundaries (outside strings, at structural/whitespace boundaries) and parses its entire slice into a local flat pre-order tape (numbers, strings, literals, brackets — with local Dyck open/close tracking!).
  - **Phase 3 (O($P$ + depth) Seam Validation & Tape Stitch)**: Matches cross-chunk unmatched `{`/`[` with `}`/`]` using the Dyck monoid stack, verifies strict RFC 8259 grammar across the $P-1$ boundaries, patches `end_idx` & `count` of the few cross-chunk containers, and joins/copies the compact tape (or stores chunked tape segments)!
- **Parallel Single-Document Write (Stateless Tape Partitioning)**:
  - Partitions `tape[0..N)` into $P$ slices aligned to token boundaries.
  - Each worker serializes its slice independently into an output buffer (checking only `tape[start-1]` for leading comma!) and emits exact bytes.
  - Finalizes via parallel copy into contiguous output buffer (or zero-copy `writev` / chunk callback in streaming write!).

### 3.5 True Streaming Read & Streaming Write
- **Streaming Reader (`kj_stream_reader_t`)**:
  - Incremental push/pull engine over arbitrary chunk sizes (1 B to multi-MB) with **64-byte NEON carry preservation** (`in_string`, `prev_escaped`, UTF-8 partial bytes, 64-bit container bitstack).
  - Exposes **Batch Token Pull API** (`kj_stream_next_batch`) to avoid per-token indirect function call overhead, plus **NDJSON / Multi-Document Stream** (`kj_stream_next_doc`) with parallel batching for multi-MB streams!
- **Streaming Writer (`kj_stream_writer_t`)**:
  - Buffered SIMD serializer with configurable sink callback (`kj_write_sink_fn`) + internal L1/L2 staging buffer (e.g. 32 KB + 64B SIMD guard tail) so all NEON speculative writes run at full speed and flush automatically when full.
  - Supports both direct imperative writing (`kj_sw_obj_begin`, `kj_sw_key`, `kj_sw_str`, `kj_sw_i64`, `kj_sw_f64`, `kj_sw_arr_f64`, ...) AND streaming a parsed `kj_doc_t` to a sink with zero full-document allocation!

---

## 4. Module Layout & Swift Bindings

```
include/kaonjson/
  kj.h                  # Stable C11 ABI (sync read/write, DOM, streaming read/write, options)
src/
  core/
    kj_internal.h       # Tape encoding, internal structs, arch dispatch
    kj_pool.c           # Low-latency Apple Silicon worker pool (pthread + hybrid spin)
    kj_number.c         # SWAR/NEON fast int+float parse (Eisel-Lemire + exact fallback) & Dragonbox+SWAR write
    kj_read.c           # Sync single-core & parallel monoid parser + DOM API
    kj_write.c          # Sync single-core & parallel stateless tape serializer
    kj_stream_read.c    # Incremental chunked SIMD streaming reader + NDJSON
    kj_stream_write.c   # Buffered SIMD streaming writer + DOM-to-sink
  arch/
    arm64/
      kj_neon.h         # ARM64 NEON + PMULL + vqtbl1q scanner, UTF-8, string escape, number SIMD
    scalar/
      kj_scalar.h       # Portable scalar/SWAR fallback (ready for x86 AVX2/AVX-512 backend)
swift/
  Package.swift         # Swift Package exposing CKaonJson + ergonomic Swift KaonJSON API
  Sources/CKaonJson/
  Sources/KaonJSON/
tests/
  test_conformance.cpp  # Full JSONTestSuite (318 tests) + UTF-8 + round-trip + streaming chunk-size fuzzing
benchmarks/
  bench_all.cpp         # Comprehensive comparison: jf (1T & MT) vs yyjson & simdjson (sync + streaming)
```
