"use strict";

const path = require("node:path");
const fs = require("node:fs");

function loadNative() {
  if (process.env.KAONJSON_BINARY_PATH) {
    return require(process.env.KAONJSON_BINARY_PATH);
  }

  const triple = `${process.platform}-${process.arch}`;
  const pkgName = `@kaonjson/${triple}`;

  // 1. Try platform optionalDependency package (production npm Option 1)
  try {
    return require(pkgName);
  } catch {}

  // 2. Try bundled / locally built prebuild
  const localPrebuild = path.join(__dirname, "prebuilds", triple, "kaonjson.node");
  if (fs.existsSync(localPrebuild)) {
    return require(localPrebuild);
  }

  // 3. Try node-gyp build output
  const gypRelease = path.join(__dirname, "build", "Release", "kaonjson.node");
  if (fs.existsSync(gypRelease)) {
    return require(gypRelease);
  }

  throw new Error(
    `kaonjson native binary not found for ${triple}. ` +
    `Ensure ${pkgName} is installed or run "npm run build" inside the kaonjson package.`
  );
}

const native = loadNative();
const parseToTape = native._parseToTape;

/* ============================================================================
 * Shared-Tape TurboFan JS Materializer
 * Small, monomorphic helpers ensure V8 OSR/TurboFan tiers up hot loops on
 * call #1, allocating PACKED_DOUBLE_ELEMENTS arrays and in-object hidden-class
 * literals directly in NewSpace with ZERO per-node N-API crossings.
 * ============================================================================ */

let opsBuf = new Int32Array(262144);
let f64Buf = new Float64Array(131072);
const meta = [null, null, null, null, null, 0];

let _ops = opsBuf;
let _f64 = f64Buf;
let _op = 0;
let _fp = 0;
let _slab = "";
let _keys = null;
let _u8Slab = "";
let _typed = false;
let _minTyped = 8;
let _hasProto = false;

function readI32Arr(ops, p, cnt) {
  if (cnt === 2) return [ops[p], ops[p + 1]];
  if (cnt === 3) return [ops[p], ops[p + 1], ops[p + 2]];
  const arr = new Array(cnt);
  for (let i = 0; i < cnt; i++) arr[i] = ops[p + i];
  return arr;
}

function readF64Arr(f64, fp, cnt) {
  if (_typed && cnt >= _minTyped) return f64.slice(fp, fp + cnt);
  if (cnt === 2) return [f64[fp], f64[fp + 1]];
  if (cnt === 3) return [f64[fp], f64[fp + 1], f64[fp + 2]];
  const arr = new Array(cnt);
  for (let i = 0; i < cnt; i++) arr[i] = f64[fp + i];
  return arr;
}

function readF64Pairs(f64, fp, cnt) {
  const arr = new Array(cnt);
  for (let i = 0; i < cnt; i++) {
    arr[i] = [f64[fp], f64[fp + 1]];
    fp += 2;
  }
  return arr;
}

let canCodegen = true;
const homoShapeCache = new Map();

function getHomoStrFactory(ops, p, nk, keys) {
  if (!canCodegen || _hasProto) return null;
  let sig = "";
  for (let j = 0; j < nk; j++) {
    const k = keys[ops[p + j]];
    if (k === "__proto__") return null;
    sig += (j ? "\0" : "") + k;
  }
  let fn = homoShapeCache.get(sig);
  if (fn !== undefined) return fn;

  // Reject duplicate keys in the same row object so literal semantics stay identical
  for (let i = 0; i < nk; i++) {
    const ki = keys[ops[p + i]];
    for (let j = i + 1; j < nk; j++) {
      if (ki === keys[ops[p + j]]) return null;
    }
  }

  let fields = "";
  for (let j = 0; j < nk; j++) {
    const kLit = JSON.stringify(keys[ops[p + j]]);
    const o0 = j * 2;
    const o1 = o0 + 1;
    fields += `${kLit}:s.slice(ops[p${o0 ? "+" + o0 : ""}],ops[p+${o1}]),`;
  }
  const stride = nk * 2;
  const body = `const a=new Array(c);for(let i=0;i<c;i++){a[i]={${fields}};p+=${stride};}return a;`;
  try {
    fn = new Function("ops", "p", "c", "s", body);
  } catch {
    canCodegen = false;
    return null;
  }
  if (homoShapeCache.size >= 64) homoShapeCache.clear();
  homoShapeCache.set(sig, fn);
  return fn;
}

function readHomoStr1(ops, p, cnt, keys, s) {
  const k0 = keys[ops[p++]];
  const arr = new Array(cnt);
  for (let i = 0; i < cnt; i++) {
    arr[i] = { [k0]: s.slice(ops[p], ops[p + 1]) };
    p += 2;
  }
  return arr;
}

function readHomoStr2(ops, p, cnt, keys, s) {
  const k0 = keys[ops[p]], k1 = keys[ops[p + 1]];
  p += 2;
  const arr = new Array(cnt);
  for (let i = 0; i < cnt; i++) {
    arr[i] = {
      [k0]: s.slice(ops[p], ops[p + 1]),
      [k1]: s.slice(ops[p + 2], ops[p + 3]),
    };
    p += 4;
  }
  return arr;
}

function readHomoStr3(ops, p, cnt, keys, s) {
  const k0 = keys[ops[p]], k1 = keys[ops[p + 1]], k2 = keys[ops[p + 2]];
  p += 3;
  const arr = new Array(cnt);
  for (let i = 0; i < cnt; i++) {
    arr[i] = {
      [k0]: s.slice(ops[p], ops[p + 1]),
      [k1]: s.slice(ops[p + 2], ops[p + 3]),
      [k2]: s.slice(ops[p + 4], ops[p + 5]),
    };
    p += 6;
  }
  return arr;
}

function readHomoStr4(ops, p, cnt, keys, s) {
  const k0 = keys[ops[p]], k1 = keys[ops[p + 1]], k2 = keys[ops[p + 2]], k3 = keys[ops[p + 3]];
  p += 4;
  const arr = new Array(cnt);
  for (let i = 0; i < cnt; i++) {
    arr[i] = {
      [k0]: s.slice(ops[p], ops[p + 1]),
      [k1]: s.slice(ops[p + 2], ops[p + 3]),
      [k2]: s.slice(ops[p + 4], ops[p + 5]),
      [k3]: s.slice(ops[p + 6], ops[p + 7]),
    };
    p += 8;
  }
  return arr;
}

function readHomoStr5(ops, p, cnt, keys, s) {
  const k0 = keys[ops[p]], k1 = keys[ops[p + 1]], k2 = keys[ops[p + 2]], k3 = keys[ops[p + 3]], k4 = keys[ops[p + 4]];
  p += 5;
  const arr = new Array(cnt);
  for (let i = 0; i < cnt; i++) {
    arr[i] = {
      [k0]: s.slice(ops[p], ops[p + 1]),
      [k1]: s.slice(ops[p + 2], ops[p + 3]),
      [k2]: s.slice(ops[p + 4], ops[p + 5]),
      [k3]: s.slice(ops[p + 6], ops[p + 7]),
      [k4]: s.slice(ops[p + 8], ops[p + 9]),
    };
    p += 10;
  }
  return arr;
}

function readHomoStrN(ops, p, cnt, nk, keys, s) {
  const ks = new Array(nk);
  for (let j = 0; j < nk; j++) ks[j] = keys[ops[p++]];
  const arr = new Array(cnt);
  const proto = _hasProto;
  for (let i = 0; i < cnt; i++) {
    const obj = {};
    for (let j = 0; j < nk; j++) {
      const k = ks[j];
      const v = s.slice(ops[p], ops[p + 1]);
      p += 2;
      if (proto && k === "__proto__") {
        Object.defineProperty(obj, k, { value: v, writable: true, enumerable: true, configurable: true });
      } else {
        obj[k] = v;
      }
    }
    arr[i] = obj;
  }
  return arr;
}

function readFlatStrObj(ops, p, cnt, keys, s) {
  switch (cnt) {
    case 2:
      return {
        [keys[ops[p]]]: s.slice(ops[p + 1], ops[p + 2]),
        [keys[ops[p + 3]]]: s.slice(ops[p + 4], ops[p + 5]),
      };
    case 3:
      return {
        [keys[ops[p]]]: s.slice(ops[p + 1], ops[p + 2]),
        [keys[ops[p + 3]]]: s.slice(ops[p + 4], ops[p + 5]),
        [keys[ops[p + 6]]]: s.slice(ops[p + 7], ops[p + 8]),
      };
    case 4:
      return {
        [keys[ops[p]]]: s.slice(ops[p + 1], ops[p + 2]),
        [keys[ops[p + 3]]]: s.slice(ops[p + 4], ops[p + 5]),
        [keys[ops[p + 6]]]: s.slice(ops[p + 7], ops[p + 8]),
        [keys[ops[p + 9]]]: s.slice(ops[p + 10], ops[p + 11]),
      };
    case 5:
      return {
        [keys[ops[p]]]: s.slice(ops[p + 1], ops[p + 2]),
        [keys[ops[p + 3]]]: s.slice(ops[p + 4], ops[p + 5]),
        [keys[ops[p + 6]]]: s.slice(ops[p + 7], ops[p + 8]),
        [keys[ops[p + 9]]]: s.slice(ops[p + 10], ops[p + 11]),
        [keys[ops[p + 12]]]: s.slice(ops[p + 13], ops[p + 14]),
      };
    case 6:
      return {
        [keys[ops[p]]]: s.slice(ops[p + 1], ops[p + 2]),
        [keys[ops[p + 3]]]: s.slice(ops[p + 4], ops[p + 5]),
        [keys[ops[p + 6]]]: s.slice(ops[p + 7], ops[p + 8]),
        [keys[ops[p + 9]]]: s.slice(ops[p + 10], ops[p + 11]),
        [keys[ops[p + 12]]]: s.slice(ops[p + 13], ops[p + 14]),
        [keys[ops[p + 15]]]: s.slice(ops[p + 16], ops[p + 17]),
      };
    default: {
      const obj = {};
      const proto = _hasProto;
      for (let i = 0; i < cnt; i++) {
        const k = keys[ops[p]];
        const v = s.slice(ops[p + 1], ops[p + 2]);
        p += 3;
        if (proto && k === "__proto__") {
          Object.defineProperty(obj, k, { value: v, writable: true, enumerable: true, configurable: true });
        } else {
          obj[k] = v;
        }
      }
      return obj;
    }
  }
}

function readLargeObj(cnt) {
  const obj = {};
  const ops = _ops;
  const keys = _keys;
  if (_hasProto) {
    for (let i = 0; i < cnt; i++) {
      const k = keys[ops[_op++]];
      const v = readVal();
      if (k === "__proto__") {
        Object.defineProperty(obj, k, { value: v, writable: true, enumerable: true, configurable: true });
      } else {
        obj[k] = v;
      }
    }
  } else {
    for (let i = 0; i < cnt; i++) {
      const k = keys[ops[_op++]];
      obj[k] = readVal();
    }
  }
  return obj;
}

function readObj(cnt) {
  const ops = _ops;
  const keys = _keys;
  switch (cnt) {
    case 0: return {};
    case 1: {
      const k0 = keys[ops[_op++]];
      return { [k0]: readVal() };
    }
    case 2: {
      const k0 = keys[ops[_op++]]; const v0 = readVal();
      const k1 = keys[ops[_op++]]; const v1 = readVal();
      return { [k0]: v0, [k1]: v1 };
    }
    case 3: {
      const k0 = keys[ops[_op++]]; const v0 = readVal();
      const k1 = keys[ops[_op++]]; const v1 = readVal();
      const k2 = keys[ops[_op++]]; const v2 = readVal();
      return { [k0]: v0, [k1]: v1, [k2]: v2 };
    }
    case 4: {
      const k0 = keys[ops[_op++]]; const v0 = readVal();
      const k1 = keys[ops[_op++]]; const v1 = readVal();
      const k2 = keys[ops[_op++]]; const v2 = readVal();
      const k3 = keys[ops[_op++]]; const v3 = readVal();
      return { [k0]: v0, [k1]: v1, [k2]: v2, [k3]: v3 };
    }
    case 5: {
      const k0 = keys[ops[_op++]]; const v0 = readVal();
      const k1 = keys[ops[_op++]]; const v1 = readVal();
      const k2 = keys[ops[_op++]]; const v2 = readVal();
      const k3 = keys[ops[_op++]]; const v3 = readVal();
      const k4 = keys[ops[_op++]]; const v4 = readVal();
      return { [k0]: v0, [k1]: v1, [k2]: v2, [k3]: v3, [k4]: v4 };
    }
    case 6: {
      const k0 = keys[ops[_op++]]; const v0 = readVal();
      const k1 = keys[ops[_op++]]; const v1 = readVal();
      const k2 = keys[ops[_op++]]; const v2 = readVal();
      const k3 = keys[ops[_op++]]; const v3 = readVal();
      const k4 = keys[ops[_op++]]; const v4 = readVal();
      const k5 = keys[ops[_op++]]; const v5 = readVal();
      return { [k0]: v0, [k1]: v1, [k2]: v2, [k3]: v3, [k4]: v4, [k5]: v5 };
    }
    case 7: {
      const k0 = keys[ops[_op++]]; const v0 = readVal();
      const k1 = keys[ops[_op++]]; const v1 = readVal();
      const k2 = keys[ops[_op++]]; const v2 = readVal();
      const k3 = keys[ops[_op++]]; const v3 = readVal();
      const k4 = keys[ops[_op++]]; const v4 = readVal();
      const k5 = keys[ops[_op++]]; const v5 = readVal();
      const k6 = keys[ops[_op++]]; const v6 = readVal();
      return { [k0]: v0, [k1]: v1, [k2]: v2, [k3]: v3, [k4]: v4, [k5]: v5, [k6]: v6 };
    }
    case 8: {
      const k0 = keys[ops[_op++]]; const v0 = readVal();
      const k1 = keys[ops[_op++]]; const v1 = readVal();
      const k2 = keys[ops[_op++]]; const v2 = readVal();
      const k3 = keys[ops[_op++]]; const v3 = readVal();
      const k4 = keys[ops[_op++]]; const v4 = readVal();
      const k5 = keys[ops[_op++]]; const v5 = readVal();
      const k6 = keys[ops[_op++]]; const v6 = readVal();
      const k7 = keys[ops[_op++]]; const v7 = readVal();
      return { [k0]: v0, [k1]: v1, [k2]: v2, [k3]: v3, [k4]: v4, [k5]: v5, [k6]: v6, [k7]: v7 };
    }
    default:
      return readLargeObj(cnt);
  }
}

function readVal() {
  const ops = _ops;
  const op = ops[_op++];
  switch (op) {
    case 0: return null;
    case 1: return true;
    case 2: return false;
    case 3: return ops[_op++];
    case 4: return _f64[_fp++];
    case 5: return "";
    case 6: {
      const s = ops[_op];
      const e = ops[_op + 1];
      _op += 2;
      return _slab.slice(s, e);
    }
    case 7: {
      const s = ops[_op];
      const e = ops[_op + 1];
      _op += 2;
      return _u8Slab.slice(s, e);
    }
    case 8: {
      const cnt = ops[_op++];
      if (cnt === 0) return [];
      if (cnt === 1) return [readVal()];
      if (cnt === 2) {
        const a0 = readVal();
        return [a0, readVal()];
      }
      const arr = new Array(cnt);
      for (let i = 0; i < cnt; i++) arr[i] = readVal();
      return arr;
    }
    case 9: {
      const cnt = ops[_op++];
      const p = _op;
      _op = p + cnt;
      return readI32Arr(ops, p, cnt);
    }
    case 10: {
      const cnt = ops[_op++];
      const fp = _fp;
      _fp = fp + cnt;
      return readF64Arr(_f64, fp, cnt);
    }
    case 11: {
      const cnt = ops[_op++];
      const fp = _fp;
      _fp = fp + (cnt << 1);
      return readF64Pairs(_f64, fp, cnt);
    }
    case 12:
      return readObj(ops[_op++]);
    case 13: {
      const cnt = ops[_op++];
      const p = _op;
      _op = p + cnt * 3;
      return readFlatStrObj(ops, p, cnt, _keys, _slab);
    }
    case 14: {
      const cnt = ops[_op++];
      const nk = ops[_op++];
      const p = _op;
      _op = p + nk + cnt * nk * 2;
      if (cnt >= 16) {
        const factory = getHomoStrFactory(ops, p, nk, _keys);
        if (factory !== null) return factory(ops, p + nk, cnt, _slab);
      }
      switch (nk) {
        case 3: return readHomoStr3(ops, p, cnt, _keys, _slab);
        case 2: return readHomoStr2(ops, p, cnt, _keys, _slab);
        case 4: return readHomoStr4(ops, p, cnt, _keys, _slab);
        case 1: return readHomoStr1(ops, p, cnt, _keys, _slab);
        case 5: return readHomoStr5(ops, p, cnt, _keys, _slab);
        default: return readHomoStrN(ops, p, cnt, nk, _keys, _slab);
      }
    }
    default:
      return null;
  }
}

function parse(input, opts) {
  let typed = false;
  let minTyped = 8;
  if (opts !== undefined && opts !== null) {
    if (opts.typedArrays) typed = true;
    if (opts.minTypedArrayLength >= 2) minTyped = opts.minTypedArrayLength | 0;
  }

  const flags = parseToTape(input, opsBuf, f64Buf, typed, minTyped, meta);
  if (flags === -1) {
    const direct = meta[0];
    meta[0] = null;
    return direct;
  }
  if (flags & 8) {
    opsBuf = meta[3];
    meta[3] = null;
  }
  if (flags & 16) {
    f64Buf = meta[4];
    meta[4] = null;
  }

  _ops = opsBuf;
  _f64 = f64Buf;
  _op = 0;
  _fp = 0;
  _slab = (flags & 1) ? meta[0] : "";
  _keys = (flags & 2) ? meta[1] : null;
  _u8Slab = (flags & 4) ? meta[2] : "";
  _typed = typed;
  _minTyped = minTyped;
  _hasProto = (flags & 32) !== 0;

  const result = readVal();

  // Release references so V8 can GC temporary slab/keys/u8Slab immediately
  _slab = "";
  _keys = null;
  _u8Slab = "";
  meta[0] = null;
  meta[1] = null;
  meta[2] = null;

  return result;
}

module.exports = {
  parse,
  query: native.query,
  flattenFloat64: native.flattenFloat64,
  parseLazy: native.parseLazy,
  parseLazyAsync: native.parseLazyAsync,
  validate: native.validate,
  minify: native.minify,
  minifyAsync: native.minifyAsync,
  pretty: native.pretty,
  validateNDJSON: native.validateNDJSON,
  stringifyTyped: native.stringifyTyped,
  info: native.info,
  KaonDoc: native.KaonDoc,
  StreamWriter: native.StreamWriter,
};
