#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const triple = `${process.platform}-${process.arch}`;
const outDir = join(here, "prebuilds", triple);
mkdirSync(outDir, { recursive: true });
const outFile = join(outDir, "kaonjson.node");

function resolveNativeRoot() {
  // 1. Standalone tarball layout (./native/include & ./native/src)
  const localNative = join(here, "native");
  if (existsSync(join(localNative, "src", "core", "kj_read.c"))) {
    return localNative;
  }
  // 2. Monorepo dev layout (../../include & ../../src)
  const repoRoot = resolve(here, "../..");
  if (existsSync(join(repoRoot, "src", "core", "kj_read.c"))) {
    return repoRoot;
  }
  throw new Error("kaonjson C11 core sources not found in ./native/src or ../../src.");
}

function findNodeIncludeDir() {
  const ver = process.version.replace(/^v/, "");
  const home = homedir();
  const candidates = [
    process.env.NODE_INCLUDE_DIR,
    resolve(dirname(process.execPath), "../include/node"),
    join(home, "Library/Caches/node-gyp", ver, "include/node"),
    join(home, ".cache/node-gyp", ver, "include/node"),
    "/opt/homebrew/include/node",
    "/usr/local/include/node",
    "/usr/include/node",
    "/usr/include/nodejs/src",
  ].filter(Boolean);

  for (const dir of candidates) {
    if (existsSync(join(dir, "node_api.h"))) {
      return dir;
    }
  }
  throw new Error(
    `node_api.h not found. Checked:\n  ${candidates.join("\n  ")}\n` +
    `Install Node headers (e.g. via nvm/Homebrew/nodejs-dev) or set NODE_INCLUDE_DIR.`
  );
}

function findCompiler() {
  const candidates = [process.env.CC, "clang", "cc", "gcc"].filter(Boolean);
  for (const cc of candidates) {
    try {
      const ver = execFileSync(cc, ["--version"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
      return { cc, isClang: /clang/i.test(ver) };
    } catch {}
  }
  throw new Error("No C11 compiler found (tried CC, clang, cc, gcc).");
}

const nativeRoot = resolveNativeRoot();
const nodeInclude = findNodeIncludeDir();
const { cc, isClang } = findCompiler();
const napiVer = Number(process.versions.napi || 9) >= 10 ? 10 : 9;

const sources = [
  join(here, "src/kaonjson_napi.c"),
  join(nativeRoot, "src/core/kj_pool.c"),
  join(nativeRoot, "src/core/kj_number.c"),
  join(nativeRoot, "src/core/kj_str.c"),
  join(nativeRoot, "src/core/kj_read.c"),
  join(nativeRoot, "src/core/kj_write.c"),
  join(nativeRoot, "src/core/kj_stream_read.c"),
  join(nativeRoot, "src/core/kj_stream_write.c"),
];

const args = [
  "-O3",
  "-std=c11",
  "-Wall",
  "-Wextra",
  "-Wno-unused-function",
  "-fPIC",
  `-DNAPI_VERSION=${napiVer}`,
  "-DNODE_GYP_MODULE_NAME=kaonjson",
  `-I${nodeInclude}`,
  `-I${join(nativeRoot, "include")}`,
  `-I${join(nativeRoot, "src/core")}`,
];

if (isClang) {
  args.push("-flto=thin");
}

if (process.platform === "darwin") {
  args.push("-arch", process.arch, "-bundle", "-undefined", "dynamic_lookup");
} else {
  args.push("-shared");
}

args.push(...sources, "-lpthread", "-lm", "-o", outFile);

console.log(`Building ${outFile} (${cc}, Node ${process.version}, N-API ${napiVer})...`);
execFileSync(cc, args, { stdio: "inherit" });
console.log("Build complete!");
