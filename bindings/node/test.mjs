import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import kaon from "./index.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const dataDir = path.resolve(here, "../../benchmarks/data");

console.log("kaonjson Node addon info:", kaon.info());

// 1. Eager parse exact deep equality against V8 JSON.parse
{
  const sample = JSON.stringify({
    name: "Montréal 🚀",
    longAscii: "x".repeat(256),
    nums: [0, 1, -42, 3.141592653589793, 9007199254740991],
    flags: [true, false, null],
    nested: { a: { b: { c: "escaped\n\"quote\"\\slash" } } },
  });
  const gotStr = kaon.parse(sample);
  const gotBuf = kaon.parse(Buffer.from(sample));
  assert.deepStrictEqual(gotStr, JSON.parse(sample));
  assert.deepStrictEqual(gotBuf, JSON.parse(sample));
}

// 2. TypedArray parse mode + one-shot query & flattenFloat64
{
  const raw = Buffer.from('{"coords":[-73.5673,45.5017,12.5,1,2,3,4,5],"mixed":[1,"a"]}');
  const parsed = kaon.parse(raw, { typedArrays: true });
  assert.ok(parsed.coords instanceof Float64Array);
  assert.deepStrictEqual(Array.from(parsed.coords), [-73.5673, 45.5017, 12.5, 1, 2, 3, 4, 5]);
  assert.ok(Array.isArray(parsed.mixed));
  assert.deepStrictEqual(parsed.mixed, [1, "a"]);
  assert.strictEqual(kaon.query(raw, "mixed", 1), "a");
  assert.deepStrictEqual(Array.from(kaon.flattenFloat64(raw, "coords")), [-73.5673, 45.5017, 12.5, 1, 2, 3, 4, 5]);
}

// 3. Lazy / On-Demand KaonDoc path navigation, flattenFloat64, and toBuffer
{
  const raw = Buffer.from('{"statuses":[{"user":{"screen_name":"ada","id":7}}],"pts":[[-1.5,2.5],[3.5,-4.5]]}');
  const doc = kaon.parseLazy(raw);
  assert.ok(doc.tokenCount > 0);
  assert.strictEqual(doc.get("statuses", 0, "user", "screen_name"), "ada");
  assert.strictEqual(doc.get("statuses", 0, "user", "id"), 7);
  assert.strictEqual(doc.get("missing", "key"), undefined);

  const flat = doc.flattenFloat64("pts");
  assert.ok(flat instanceof Float64Array);
  assert.deepStrictEqual(Array.from(flat), [-1.5, 2.5, 3.5, -4.5]);
  assert.strictEqual(doc.toBuffer().toString("utf8"), raw.toString("utf8"));
  doc.free();
}

// 4. Validate, minify, pretty, strict rejection
{
  assert.strictEqual(kaon.validate(Buffer.from('{"a": [1, 2, 3]}')), true);
  assert.strictEqual(kaon.validate(Buffer.from('[01]')), false);
  assert.strictEqual(kaon.validate(Buffer.from('{"a": 1,}')), false);
  assert.strictEqual(kaon.minify(Buffer.from(' { "a" : 1 , "b" : [ 2 , 3 ] } ')).toString(), '{"a":1,"b":[2,3]}');
  const p = kaon.pretty(Buffer.from('{"a":[1,2]}')).toString();
  assert.deepStrictEqual(JSON.parse(p), { a: [1, 2] });
}

// 5. TypedArray serialization & StreamWriter
{
  const f64 = new Float64Array([1.5, -2.25, 0.0, 42.125]);
  const out = kaon.stringifyTyped(f64).toString();
  assert.deepStrictEqual(JSON.parse(out), [1.5, -2.25, 0, 42.125]);

  const sw = new kaon.StreamWriter();
  sw.beginObject()
    .key("msg").string('hi\n"world"')
    .key("vec").float64Array(new Float64Array([0.5, -0.5]))
    .key("ok").bool(true)
    .key("none").null()
    .endObject();
  const s = sw.finish().toString();
  assert.strictEqual(s, '{"msg":"hi\\n\\"world\\"","vec":[0.5,-0.5],"ok":true,"none":null}');
}

// 6. Async off-main-thread parse & minify
{
  const raw = Buffer.from('  { "async" : true , "n" : 123 }  ');
  const doc = await kaon.parseLazyAsync(raw);
  assert.strictEqual(doc.get("async"), true);
  assert.strictEqual(doc.get("n"), 123);
  doc.free();

  const min = await kaon.minifyAsync(raw);
  assert.strictEqual(min.toString(), '{"async":true,"n":123}');
}

// 7. Edge cases: __proto__ safety, duplicate keys, astral UTF-8/emoji, -0, large int64, homo arrays
{
  // __proto__ must be an own data property (never mutate Object.prototype) across all object paths
  const protoCases = [
    '{"__proto__":"polluted","a":"1"}',
    '{"a":"1","b":"2","c":"3","d":"4","e":"5","f":"6","g":"7","h":"8","__proto__":"9"}',
    JSON.stringify(Array.from({ length: 24 }, (_, i) => ({ a: String(i), b: "x" }))).replace(/"b"/g, '"__proto__"'),
  ];
  for (const s of protoCases) {
    const got = kaon.parse(Buffer.from(s));
    const ref = JSON.parse(s);
    const target = Array.isArray(got) ? got[0] : got;
    assert.strictEqual(Object.getPrototypeOf(target), Object.prototype);
    assert.strictEqual(Object.getOwnPropertyDescriptor(target, "__proto__")?.enumerable, true);
    assert.deepStrictEqual(got, ref);
  }

  // Duplicate keys (including inside homogeneous object arrays >= 16)
  const dupRows = "[" + Array.from({ length: 20 }, (_, i) => `{"a":"${i}","a":"final${i}"}`).join(",") + "]";
  assert.deepStrictEqual(kaon.parse(Buffer.from(dupRows)), JSON.parse(dupRows));

  // Astral UTF-8 / emoji / surrogate pairs / escaped unicode / empty strings mixed with ASCII
  const unicodePayload = JSON.stringify({
    emoji: "🚀🔥👨‍👩‍👧‍👦",
    arabic: "مرحبا بالعالم",
    cjk: "日本語テスト",
    empty: "",
    mixed: ["a", "🚀", "", "é", "𝄞", "ascii", "𐐷𐐷"],
    pairs: [[-0.0, 1.5], [9007199254740991, -9007199254740991]],
  });
  const uGot = kaon.parse(Buffer.from(unicodePayload));
  const uRef = JSON.parse(unicodePayload);
  assert.deepStrictEqual(uGot, uRef);
  assert.ok(Object.is(kaon.parse(Buffer.from("-0")), -0));
  assert.ok(Object.is(kaon.parse(Buffer.from("[-0, 1.5, 2.5]"))[0], -0));
  assert.ok(Object.is(kaon.parse(Buffer.from("[[-0, 1.5], [2.5, -0]]"))[0][0], -0));
  assert.ok(Object.is(kaon.parse(Buffer.from("[[-0, 1.5], [2.5, -0]]"))[1][1], -0));
}

// 8. Full corpus deepStrictEqual against V8 JSON.parse (if benchmark data exists)
for (const fn of ["twitter.json", "citm_catalog.json", "canada.json", "gsoc-2018.json", "apache_builds.json", "mesh.json"]) {
  const full = path.join(dataDir, fn);
  if (!fs.existsSync(full)) continue;
  const buf = fs.readFileSync(full);
  const v8Obj = JSON.parse(buf.toString("utf8"));
  const kjObj = kaon.parse(buf);
  assert.deepStrictEqual(kjObj, v8Obj, `Deep equality mismatch on ${fn}`);
  assert.strictEqual(kaon.validate(buf), true);
}

console.log("ALL NODE-API TESTS PASSED (including edge cases & full corpus deepStrictEqual vs V8 JSON.parse)!");
