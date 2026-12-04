"use strict";

const path = require("node:path");
const fs = require("node:fs");

function loadNative() {
  const triple = `${process.platform}-${process.arch}`;
  const pkgName = `@kaonjson/${triple}`;

  // 1. Try platform optionalDependency package (production npm Option 1)
  try {
    return require(pkgName);
  } catch {}

  // 2. Try bundled local prebuild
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
    `kaonjson native binary not found for ${triple}. Run "npm run build" in bindings/node or install ${pkgName}.`
  );
}

module.exports = loadNative();
