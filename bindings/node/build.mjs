#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import { mkdirSync, existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "../..");
const nodeInclude = resolve(dirname(process.execPath), "../include/node");
const outDir = join(here, "prebuilds", `${process.platform}-${process.arch}`);
mkdirSync(outDir, { recursive: true });
const outFile = join(outDir, "kaonjson.node");

if (!existsSync(join(nodeInclude, "node_api.h"))) {
  throw new Error(`node_api.h not found in ${nodeInclude}`);
}

const sources = [
  join(here, "src/kaonjson_napi.c"),
  join(root, "src/core/kj_pool.c"),
  join(root, "src/core/kj_number.c"),
  join(root, "src/core/kj_str.c"),
  join(root, "src/core/kj_read.c"),
  join(root, "src/core/kj_write.c"),
  join(root, "src/core/kj_stream_read.c"),
  join(root, "src/core/kj_stream_write.c"),
];

const args = [
  "-O3",
  "-flto=thin",
  "-std=c11",
  "-Wall",
  "-Wextra",
  "-Wno-unused-function",
  "-fPIC",
  "-DNODE_GYP_MODULE_NAME=kaonjson",
  `-I${nodeInclude}`,
  `-I${join(root, "include")}`,
  `-I${join(root, "src/core")}`,
];

if (process.platform === "darwin") {
  args.push("-arch", process.arch, "-bundle", "-undefined", "dynamic_lookup");
} else {
  args.push("-shared");
}

args.push(...sources, "-lpthread", "-lm", "-o", outFile);

console.log(`Building ${outFile} (Node ${process.version}, N-API ${process.versions.napi})...`);
execFileSync("clang", args, { stdio: "inherit" });
console.log("Build complete!");
