"""Head-to-head benchmark: kaonjson vs Python stdlib json (and numpy if installed)."""

import json
import pathlib
import sys
import time

import kaonjson

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"

FILES = [
    "twitter.json",
    "citm_catalog.json",
    "canada.json",
    "gsoc-2018.json",
    "apache_builds.json",
    "mesh.json",
]


def bench_gbs(nbytes: int, fn, warmup: int = 3, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        if dt < best:
            best = dt
    return nbytes / (best * 1e9)


def main():
    inf = kaonjson.info()
    print("=" * 95)
    print(f"  KAONJSON (Python C-API) vs STDLIB JSON | Python {sys.version.split()[0]} | {inf['arch']} ({inf['p_cores']} P-cores)")
    print("=" * 95)

    print("\n1. EAGER LOADS (bytes -> Python dict/list, GB/s)")
    print(f"{'Dataset':<20} {'Size':>7} | {'stdlib json':>11} | {'kaonjson.loads':>14} | {'Speedup':>8}")
    print("-" * 74)
    for fn in FILES:
        raw = (DATA_DIR / fn).read_bytes()
        sz = len(raw)
        it = 25 if sz < 300_000 else 10
        py_r = bench_gbs(sz, lambda: json.loads(raw), 2, it)
        kj_r = bench_gbs(sz, lambda: kaonjson.loads(raw), 3, it)
        print(f"{fn:<20} {sz/1024:>6.1f}K | {py_r:>9.2f}   | {kj_r:>12.2f}   | {kj_r/py_r:>7.2f}x")

    print("\n2. EAGER DUMPS (Python dict/list -> JSON, GB/s)")
    print(f"{'Dataset':<20} {'Out':>7} | {'stdlib json':>11} | {'kj.dumps_bytes':>14} | {'kj.dumps(str)':>13} | {'Speedup':>8}")
    print("-" * 88)
    for fn in FILES:
        raw = (DATA_DIR / fn).read_bytes()
        obj = kaonjson.loads(raw)
        out_len = len(kaonjson.dumps_bytes(obj))
        it = 25 if out_len < 300_000 else 8
        py_w = bench_gbs(out_len, lambda: json.dumps(obj, separators=(",", ":")), 2, it)
        kj_b = bench_gbs(out_len, lambda: kaonjson.dumps_bytes(obj), 3, it)
        kj_s = bench_gbs(out_len, lambda: kaonjson.dumps(obj), 3, it)
        print(f"{fn:<20} {out_len/1024:>6.1f}K | {py_w:>9.2f}   | {kj_b:>12.2f}   | {kj_s:>11.2f}   | {kj_b/py_w:>7.2f}x")

    print("\n3. VALIDATION, MINIFICATION, & TAPE RE-SERIALIZATION (GB/s)")
    print(f"{'Dataset':<20} | {'kj.validate (vs json)':>22} | {'kj.minify (vs json)':>21} | {'doc.to_bytes (vs json)':>22}")
    print("-" * 95)
    for fn in FILES:
        raw = (DATA_DIR / fn).read_bytes()
        sz = len(raw)
        it = 25 if sz < 300_000 else 10
        py_r = bench_gbs(sz, lambda: json.loads(raw), 2, it)
        py_min = bench_gbs(sz, lambda: json.dumps(json.loads(raw), separators=(",", ":")).encode("utf-8"), 2, max(4, it // 2))
        kj_v = bench_gbs(sz, lambda: kaonjson.validate(raw), 3, it * 2)
        kj_m = bench_gbs(sz, lambda: kaonjson.minify(raw), 3, it)
        doc = kaonjson.parse_lazy(raw)
        out_len = len(doc.to_bytes())
        obj = kaonjson.loads(raw)
        py_w = bench_gbs(out_len, lambda: json.dumps(obj, separators=(",", ":")).encode("utf-8"), 2, max(4, it // 2))
        kj_d = bench_gbs(out_len, lambda: doc.to_bytes(), 3, it * 2)
        doc.close()
        print(
            f"{fn:<20} | {kj_v:>10.2f} ({kj_v/py_r:>6.1f}x)   | "
            f"{kj_m:>9.2f} ({kj_m/py_min:>6.1f}x)   | "
            f"{kj_d:>10.2f} ({kj_d/py_w:>6.1f}x)"
        )

    print("\n4. ON-DEMAND QUERY, FLATTEN, NUMPY, & 16 MB NDJSON (GB/s)")
    print("-" * 80)
    tw = (DATA_DIR / "twitter.json").read_bytes()
    py_q = bench_gbs(len(tw), lambda: json.loads(tw)["statuses"][0]["user"]["screen_name"], 2, 10)
    kj_q = bench_gbs(len(tw), lambda: kaonjson.query(tw, "statuses", 0, "user", "screen_name"), 3, 25)
    print(f"twitter.json -> user.screen_name : json={py_q:6.2f} GB/s | kaon={kj_q:6.2f} GB/s ({kj_q/py_q:5.1f}x)")

    ca = (DATA_DIR / "canada.json").read_bytes()
    py_f = bench_gbs(len(ca), lambda: [x for f in json.loads(ca)["features"] for poly in f["geometry"]["coordinates"] for pt in poly for x in pt], 2, 6)
    kj_f = bench_gbs(len(ca), lambda: kaonjson.flatten_float64(ca), 3, 20)
    print(f"canada.json  -> flatten 111K f64 : json={py_f:6.2f} GB/s | kaon={kj_f:6.2f} GB/s ({kj_f/py_f:5.1f}x)")

    try:
        import numpy as np
        vec = np.linspace(-1000.0, 1000.0, 100_000, dtype=np.float64)
        out_sz = len(kaonjson.dumps_bytes(vec))
        py_np = bench_gbs(out_sz, lambda: json.dumps(vec.tolist(), separators=(",", ":")).encode("utf-8"), 2, 6)
        kj_np = bench_gbs(out_sz, lambda: kaonjson.dumps_bytes(vec), 3, 20)
        print(f"100K NumPy float64 -> JSON bytes : json={py_np:6.2f} GB/s | kaon={kj_np:6.2f} GB/s ({kj_np/py_np:5.1f}x)")
    except ImportError:
        pass

    nd_path = DATA_DIR / "ndjson_16mb.ndjson"
    if nd_path.is_file():
        nd = nd_path.read_bytes()
        py_nd = bench_gbs(len(nd), lambda: sum(1 for line in nd.splitlines() if line and json.loads(line) is not None), 1, 3)
        kj_nd = bench_gbs(len(nd), lambda: kaonjson.validate_ndjson(nd), 2, 8)
        print(f"16 MB NDJSON (47,580 docs)       : json={py_nd:6.2f} GB/s | kaon={kj_nd:6.2f} GB/s ({kj_nd/py_nd:5.1f}x)")


if __name__ == "__main__":
    main()
