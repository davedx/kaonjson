#!/usr/bin/env node
/**
 * npm `install` hook for kaonjson:
 *   1. If the prebuilt platform optionalDependency (@kaonjson/<platform>-<arch>)
 *      or a local prebuild already loads cleanly, exit 0 immediately (<10ms).
 *   2. Otherwise, compile the bundled C11/NEON sources in ./native/ locally via
 *      build.mjs so unsupported platforms or --omit=optional installs still work.
 */
import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

if (process.env.KAONJSON_SKIP_INSTALL === "1") {
  process.exit(0);
}

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const triple = `${process.platform}-${process.arch}`;
const pkgName = `@kaonjson/${triple}`;

// 1. Prebuilt optionalDependency installed & loadable? Done!
try {
  const mod = require(pkgName);
  if (mod && typeof mod.parse === "function") {
    process.exit(0);
  }
} catch {}

// 2. Local prebuild already present & loadable? Done!
const localPrebuild = join(here, "prebuilds", triple, "kaonjson.node");
if (existsSync(localPrebuild)) {
  try {
    const mod = require(localPrebuild);
    if (mod && typeof mod.parse === "function") {
      process.exit(0);
    }
  } catch {}
}

// 3. Fallback: build from bundled standalone C11 sources
console.log(`kaonjson: no prebuilt binary found for ${triple}; building from bundled C11 sources...`);
execFileSync(process.execPath, [join(here, "build.mjs")], { stdio: "inherit" });
