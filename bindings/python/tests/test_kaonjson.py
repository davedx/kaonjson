import array
import io
import json
import math
import pathlib
import threading
import unittest

import kaonjson

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
JTS_DIR = REPO_ROOT / "third_party" / "JSONTestSuite" / "test_parsing"


class TestKaonJSON(unittest.TestCase):
    def test_info(self):
        inf = kaonjson.info()
        self.assertIn("arch", inf)
        self.assertGreaterEqual(inf["p_cores"], 1)

    def test_loads_dumps_roundtrip(self):
        sample = {
            "name": "Montréal 🚀",
            "arabic": "مرحبا",
            "cjk": "日本語",
            "empty": "",
            "long_ascii": "x" * 256,
            "nums": [0, 1, -42, 3.141592653589793, 9007199254740991, -9007199254740991, 10**25],
            "flags": [True, False, None],
            "nested": {"a": {"b": {"c": 'escaped\n"quote"\\slash\t\b\f\r'}}},
        }
        dumped = kaonjson.dumps(sample)
        dumped_bytes = kaonjson.dumps_bytes(sample)
        self.assertEqual(dumped.encode("utf-8"), dumped_bytes)
        self.assertEqual(json.loads(dumped), sample)
        # Note: ints > UINT64_MAX decode as float in kaonjson core (matching orjson/simdjson)
        sample_64 = dict(sample)
        sample_64["nums"] = [0, 1, -42, 3.141592653589793, 9007199254740991, -9007199254740991]
        raw = kaonjson.dumps_bytes(sample_64)
        self.assertEqual(kaonjson.loads(raw), sample_64)
        self.assertEqual(kaonjson.loads(raw.decode("utf-8")), sample_64)
        self.assertEqual(kaonjson.loads(bytearray(raw)), sample_64)
        self.assertEqual(kaonjson.loads(memoryview(raw)), sample_64)

    def test_ensure_ascii_and_pretty(self):
        obj = {"emoji": "🚀", "accent": "é", "arr": [1, 2]}
        asc = kaonjson.dumps(obj, ensure_ascii=True)
        self.assertTrue(asc.isascii())
        self.assertEqual(json.loads(asc), obj)

        pr = kaonjson.dumps(obj, pretty=True)
        self.assertIn("\n  ", pr)
        self.assertEqual(json.loads(pr), obj)

    def test_strict_errors_and_nan(self):
        self.assertTrue(kaonjson.validate(b'{"a":[1,2,3]}'))
        self.assertFalse(kaonjson.validate(b"[01]"))
        self.assertFalse(kaonjson.validate(b'{"a":1,}'))
        with self.assertRaises(kaonjson.JSONDecodeError) as cm:
            kaonjson.loads(b'{"a":1,}')
        self.assertIsInstance(cm.exception, ValueError)
        self.assertIsInstance(cm.exception.pos, int)

        with self.assertRaises(ValueError):
            kaonjson.dumps(float("nan"))
        with self.assertRaises(ValueError):
            kaonjson.dumps(float("inf"))
        self.assertEqual(kaonjson.dumps(float("nan"), allow_nan=True), "NaN")

        # Circular reference guard
        cyc = []
        cyc.append(cyc)
        with self.assertRaises(RecursionError):
            kaonjson.dumps(cyc)

        # Negative zero preservation
        z = kaonjson.loads(b"-0.0")
        self.assertTrue(math.copysign(1.0, z) < 0)

    def test_query_flatten_lazy_and_file_io(self):
        raw = b'{"statuses":[{"user":{"screen_name":"ada","id":7}}],"pts":[[-1.5,2.5],[3.5,-4.5]]}'
        self.assertEqual(kaonjson.query(raw, "statuses", 0, "user", "screen_name"), "ada")
        self.assertEqual(kaonjson.query(raw, "statuses", 0, "user", "id"), 7)
        self.assertIsNone(kaonjson.query(raw, "missing"))

        arr = kaonjson.flatten_array(raw, "pts")
        self.assertEqual(list(arr), [-1.5, 2.5, 3.5, -4.5])

        with kaonjson.parse_lazy(raw) as doc:
            self.assertGreater(doc.token_count, 0)
            self.assertEqual(doc.get("statuses", 0, "user", "screen_name"), "ada")
            self.assertEqual(doc["pts"], [[-1.5, 2.5], [3.5, -4.5]])
            self.assertEqual(doc.to_bytes(), raw)
            self.assertEqual(doc.dumps(), raw.decode("utf-8"))

        # load / dump file-like objects
        buf = io.StringIO()
        kaonjson.dump({"k": [1, 2, 3]}, buf)
        buf.seek(0)
        self.assertEqual(kaonjson.load(buf), {"k": [1, 2, 3]})

    def test_minify_pretty_stream_writer_and_buffers(self):
        self.assertEqual(kaonjson.minify(b' { "a" : 1 , "b" : [ 2 , 3 ] } '), b'{"a":1,"b":[2,3]}')
        self.assertEqual(json.loads(kaonjson.pretty(b'{"a":[1,2]}')), {"a": [1, 2]})

        # array.array('d') direct parallel serialization
        a = array.array("d", [1.5, -2.25, 0.0, 42.125])
        self.assertEqual(json.loads(kaonjson.dumps_bytes(a)), [1.5, -2.25, 0.0, 42.125])

        # Large array (hits parallel P-core path >= 4096)
        big = array.array("d", [i * 0.25 for i in range(8192)])
        self.assertEqual(json.loads(kaonjson.dumps_bytes(big)), list(big))

        # StreamWriter
        sw = kaonjson.StreamWriter()
        sw.begin_object().key("msg").string('hi\n"world"').key("vec").float64_buffer(a).key("ok").boolean(True).key("none").null().end_object()
        out = sw.finish()
        self.assertEqual(out, b'{"msg":"hi\\n\\"world\\"","vec":[1.5,-2.25,0.0,42.125],"ok":true,"none":null}')

        # NDJSON validation
        nd = b'{"a":1}\n{"b":[true,false]}\n{"c":"ok"}\n'
        self.assertEqual(kaonjson.validate_ndjson(nd), 3)

    def test_numpy_if_available(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        vec = np.array([-1.5, 0.0, 3.25, 100.5], dtype=np.float64)
        self.assertEqual(json.loads(kaonjson.dumps_bytes(vec)), vec.tolist())
        big = np.linspace(-50.0, 50.0, 10_000, dtype=np.float64)
        rt = np.array(kaonjson.loads(kaonjson.dumps_bytes(big)), dtype=np.float64)
        self.assertTrue(np.array_equal(big, rt))

    def test_multithreaded_gil_release(self):
        payload = json.dumps({"items": [{"id": i, "v": i * 0.5} for i in range(500)]}).encode("utf-8")
        errors = []

        def worker():
            try:
                for _ in range(10):
                    obj = kaonjson.loads(payload)
                    assert len(obj["items"]) == 500
                    assert kaonjson.validate(payload)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_full_corpora_and_json_test_suite(self):
        for fn in ["twitter.json", "citm_catalog.json", "canada.json", "gsoc-2018.json", "apache_builds.json", "mesh.json"]:
            p = DATA_DIR / fn
            if not p.is_file():
                continue
            raw = p.read_bytes()
            ref = json.loads(raw)
            got = kaonjson.loads(raw)
            self.assertEqual(got, ref, f"Mismatch on {fn}")
            self.assertTrue(kaonjson.validate(raw))
            # Round-trip dumps_bytes -> loads
            rt = kaonjson.loads(kaonjson.dumps_bytes(got))
            self.assertEqual(rt, ref, f"dumps_bytes roundtrip mismatch on {fn}")

        if JTS_DIR.is_dir():
            y_files = sorted(JTS_DIR.glob("y_*.json"))
            for yf in y_files:
                raw = yf.read_bytes()
                got = kaonjson.loads(raw)
                ref = json.loads(raw)
                if yf.name == "y_number_double_huge_neg_exp.json":
                    self.assertEqual(got, ref)
                else:
                    # Handle very large integer > uint64 edge case if any
                    if isinstance(ref, list) and len(ref) == 1 and isinstance(ref[0], int) and abs(ref[0]) > (1 << 64):
                        continue
                    self.assertEqual(got, ref, f"JTS mismatch on {yf.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
