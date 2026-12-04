import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import kaon from "./index.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const dataDir = path.resolve(here, "../../benchmarks/data");

function benchGBs(bytes, fn, warmup = 5, iters = 20) {
  for (let i = 0; i < warmup; i++) fn();
  let bestMs = Infinity;
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    fn();
    const dt = performance.now() - t0;
    if (dt < bestMs) bestMs = dt;
  }
  return bytes / (bestMs * 1e6); // GB/s
}

const files = [
  "twitter.json",
  "citm_catalog.json",
  "canada.json",
  "gsoc-2018.json",
  "apache_builds.json",
  "mesh.json",
];

const info = kaon.info();
console.log("===========================================================================================");
console.log(`  KAONJSON (Node-API 10) vs V8 NATIVE JSON | Node ${process.version} | ${info.arch} (${info.pCores} P-cores)`);
console.log("===========================================================================================\n");

// 1. Validate & Minify (Buffer -> boolean / Buffer)
console.log("1. VALIDATION & MINIFICATION (Buffer in -> bool / Buffer out, GB/s)");
console.log("Dataset              Size | V8 parse | kj.validate  (vs V8) | V8 min  | kj.minify    (vs V8)");
console.log("-------------------------------------------------------------------------------------------");
for (const fn of files) {
  const buf = fs.readFileSync(path.join(dataDir, fn));
  const sz = buf.length;
  const iters = sz < 300_000 ? 40 : 12;

  const v8Parse = benchGBs(sz, () => JSON.parse(buf.toString("utf8")), 3, iters);
  const kjVal   = benchGBs(sz, () => kaon.validate(buf), 5, iters * 2);
  const v8Min   = benchGBs(sz, () => Buffer.from(JSON.stringify(JSON.parse(buf.toString("utf8")))), 3, Math.max(5, iters >> 1));
  const kjMin   = benchGBs(sz, () => kaon.minify(buf), 5, iters);

  console.log(
    `${fn.padEnd(18)} ${(sz / 1024).toFixed(1).padStart(6)}K | ` +
    `${v8Parse.toFixed(2).padStart(8)} | ` +
    `${kjVal.toFixed(2).padStart(11)} (${(kjVal / v8Parse).toFixed(1).padStart(4)}x) | ` +
    `${v8Min.toFixed(2).padStart(7)} | ` +
    `${kjMin.toFixed(2).padStart(10)} (${(kjMin / v8Min).toFixed(1).padStart(4)}x)`
  );
}

// 2. On-Demand Path Extraction (API / Webhook / GeoJSON Field Lookup)
console.log("\n2. ON-DEMAND QUERY / FIELD EXTRACTION (Buffer in -> extracted field, GB/s)");
console.log("Workload                         | V8 JSON.parse | kj.query/flat | Speedup");
console.log("-------------------------------------------------------------------------------");
{
  const gsocKey = Object.keys(JSON.parse(fs.readFileSync(path.join(dataDir, "gsoc-2018.json"), "utf8")))[0];
  const queries = [
    ["twitter.json -> user.screen_name", "twitter.json",
      (o) => o.statuses[0].user.screen_name,
      (buf) => kaon.query(buf, "statuses", 0, "user", "screen_name")],
    ["citm_catalog.json -> areaNames", "citm_catalog.json",
      (o) => o.areaNames["205706005"],
      (buf) => kaon.query(buf, "areaNames", "205706005")],
    ["gsoc-2018.json -> author.name", "gsoc-2018.json",
      (o) => o[gsocKey].author.name,
      (buf) => kaon.query(buf, gsocKey, "author", "name")],
    ["canada.json -> flatten 111K coords", "canada.json",
      (o) => {
        const out = [];
        for (const f of o.features)
          for (const poly of f.geometry.coordinates)
            for (const pt of poly) { out.push(pt[0], pt[1]); }
        return new Float64Array(out);
      },
      (buf) => kaon.flattenFloat64(buf)],
  ];

  for (const [label, fn, v8Fn, kjFn] of queries) {
    const buf = fs.readFileSync(path.join(dataDir, fn));
    const v8R = benchGBs(buf.length, () => v8Fn(JSON.parse(buf.toString("utf8"))), 3, 10);
    const kjR = benchGBs(buf.length, () => kjFn(buf), 5, 25);
    console.log(
      `${label.padEnd(32)} | ${v8R.toFixed(2).padStart(8)} GB/s | ${kjR.toFixed(2).padStart(8)} GB/s | ${(kjR / v8R).toFixed(2).padStart(6)}x`
    );
  }
}

// 3. Serialization: Re-serializing parsed doc & TypedArray serialization
console.log("\n3. SERIALIZATION (to Buffer, GB/s)");
console.log("Workload                         | V8 JSON.stringify | kaonjson     | Speedup");
console.log("-------------------------------------------------------------------------------");
for (const fn of files) {
  const buf = fs.readFileSync(path.join(dataDir, fn));
  const v8Obj = JSON.parse(buf.toString("utf8"));
  const doc = kaon.parseLazy(buf);
  const outLen = doc.toBuffer().length;

  const v8W = benchGBs(outLen, () => Buffer.from(JSON.stringify(v8Obj)), 3, 12);
  const kjW = benchGBs(outLen, () => doc.toBuffer(), 5, 20);
  doc.free();

  console.log(
    `${("doc -> Buffer (" + fn + ")").padEnd(32)} | ${v8W.toFixed(2).padStart(12)} GB/s | ${kjW.toFixed(2).padStart(7)} GB/s | ${(kjW / v8W).toFixed(2).padStart(6)}x`
  );
}
{
  const f64 = new Float64Array(100_000);
  for (let i = 0; i < f64.length; i++) f64[i] = Math.sin(i * 0.01) * 100.123456;
  const jsArr = Array.from(f64);
  const outLen = kaon.stringifyTyped(f64).length;

  const v8F = benchGBs(outLen, () => Buffer.from(JSON.stringify(jsArr)), 3, 10);
  const kjF = benchGBs(outLen, () => kaon.stringifyTyped(f64), 5, 20);
  console.log(
    `${"100K Float64Array -> JSON Buffer".padEnd(32)} | ${v8F.toFixed(2).padStart(12)} GB/s | ${kjF.toFixed(2).padStart(7)} GB/s | ${(kjF / v8F).toFixed(2).padStart(6)}x`
  );
}

// 4. 16 MB NDJSON Stream Processing
{
  const ndPath = path.join(dataDir, "stream_16mb.ndjson");
  if (fs.existsSync(ndPath)) {
    const buf = fs.readFileSync(ndPath);
    console.log("\n4. 16 MB NDJSON STREAM VALIDATION (47,580 JSON lines, GB/s)");
    const v8Nd = benchGBs(buf.length, () => {
      const lines = buf.toString("utf8").split("\n");
      let ok = 0;
      for (let i = 0; i < lines.length; i++) {
        if (lines[i].length > 0) { JSON.parse(lines[i]); ok++; }
      }
      return ok;
    }, 1, 3);
    const kjNd = benchGBs(buf.length, () => kaon.validateNDJSON(buf), 2, 8);
    console.log(`  V8 split + JSON.parse : ${v8Nd.toFixed(2)} GB/s`);
    console.log(`  kaon.validateNDJSON   : ${kjNd.toFixed(2)} GB/s (${(kjNd / v8Nd).toFixed(2)}x)`);
  }
}

// 5. Eager Full JS Object Materialization (kaon.parse vs V8 JSON.parse)
console.log("\n5. EAGER FULL JS-OBJECT MATERIALIZATION (Buffer -> full JS object tree, GB/s)");
console.log("Dataset              Size | V8(Buf) | V8(Str) | kj.parse | kj(typedArr) | vs V8(Buf)");
console.log("------------------------------------------------------------------------------------------");
for (const fn of files) {
  const buf = fs.readFileSync(path.join(dataDir, fn));
  const str = buf.toString("utf8");
  const sz = buf.length;
  const iters = sz < 300_000 ? 30 : 8;

  const v8Buf = benchGBs(sz, () => JSON.parse(buf.toString("utf8")), 3, iters);
  const v8Str = benchGBs(sz, () => JSON.parse(str), 3, iters);
  const kjEag = benchGBs(sz, () => kaon.parse(buf), 3, iters);
  const kjTyp = benchGBs(sz, () => kaon.parse(buf, { typedArrays: true }), 3, iters);

  console.log(
    `${fn.padEnd(18)} ${(sz / 1024).toFixed(1).padStart(6)}K | ` +
    `${v8Buf.toFixed(2).padStart(7)} | ${v8Str.toFixed(2).padStart(7)} | ` +
    `${kjEag.toFixed(2).padStart(8)} | ${kjTyp.toFixed(2).padStart(12)} | ` +
    `${(Math.max(kjEag, kjTyp) / v8Buf).toFixed(2).padStart(6)}x`
  );
}
