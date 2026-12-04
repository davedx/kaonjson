import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const native = require("./index.js");

export const {
  parse,
  query,
  flattenFloat64,
  parseLazy,
  parseLazyAsync,
  validate,
  minify,
  minifyAsync,
  pretty,
  validateNDJSON,
  stringifyTyped,
  info,
  KaonDoc,
  StreamWriter,
} = native;

export default native;
