#!/usr/bin/env node
/**
 * Builds the native Node-API addon, stages standalone C sources into ./native/,
 * copies the compiled binary into the matching platform package (npm/<triple>/),
 * and packs both tarballs into ./dist/ ready for `npm publish` or offline install.
 */
import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const pkgDir = resolve(here, "..");
const distDir = join(pkgDir, "dist");
const triple = `${process.platform}-${process.arch}`;

mkdirSync(distDir, { recursive: true });

// 1. Stage standalone C11 sources into ./native/
execFileSync(process.execPath, [join(here, "stage-native.mjs")], { stdio: "inherit" });

// 2. Build the native binary into ./prebuilds/<triple>/kaonjson.node
execFileSync(process.execPath, [join(pkgDir, "build.mjs")], { stdio: "inherit" });

const builtBin = join(pkgDir, "prebuilds", triple, "kaonjson.node");
if (!existsSync(builtBin)) {
  throw new Error(`Expected built addon at ${builtBin}`);
}

// 3. Populate platform package npm/<triple>/ and pack it
const platDir = join(pkgDir, "npm", triple);
if (existsSync(join(platDir, "package.json"))) {
  copyFileSync(builtBin, join(platDir, "kaonjson.node"));
  const platPkg = JSON.parse(readFileSync(join(platDir, "package.json"), "utf8"));
  console.log(`\nPacking platform package ${platPkg.name}@${platPkg.version}...`);
  execFileSync("npm", ["pack", "--pack-destination", distDir], {
    cwd: platDir,
    stdio: "inherit",
  });
}

// 4. Pack main standalone kaonjson package
const mainPkg = JSON.parse(readFileSync(join(pkgDir, "package.json"), "utf8"));
console.log(`\nPacking main standalone package ${mainPkg.name}@${mainPkg.version}...`);
execFileSync("npm", ["pack", "--pack-destination", distDir], {
  cwd: pkgDir,
  stdio: "inherit",
});

console.log(`\nRelease tarballs created in ${distDir}`);
