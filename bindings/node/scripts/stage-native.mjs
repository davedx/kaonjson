#!/usr/bin/env node
/**
 * Copies the C11 core sources (include/ and src/) from the monorepo root into
 * bindings/node/native/ so that `npm pack` / `npm publish` produces a 100%
 * standalone tarball capable of building from source on any platform.
 *
 * When executed inside an already-packed tarball (where ../../src/core does
 * not exist), this script is a safe no-op if ./native/ already exists.
 */
import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const pkgDir = resolve(here, "..");
const repoRoot = resolve(pkgDir, "../..");
const destDir = join(pkgDir, "native");

const srcInclude = join(repoRoot, "include");
const srcCore = join(repoRoot, "src");

if (existsSync(join(srcInclude, "kaonjson", "kj.h")) && existsSync(join(srcCore, "core", "kj_read.c"))) {
  rmSync(destDir, { recursive: true, force: true });
  mkdirSync(destDir, { recursive: true });
  cpSync(srcInclude, join(destDir, "include"), { recursive: true });
  cpSync(srcCore, join(destDir, "src"), { recursive: true });
  console.log(`Staged standalone native C11 sources into ${destDir}`);
} else if (existsSync(join(destDir, "include", "kaonjson", "kj.h"))) {
  // Already running inside a packed standalone tarball
} else {
  console.error("Error: kaonjson C11 sources not found in ../../src or ./native.");
  process.exit(1);
}
