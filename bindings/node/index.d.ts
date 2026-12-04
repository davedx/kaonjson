export type JsonInput = Buffer | Uint8Array | string;

export interface ParseOptions {
  /** Convert homogeneous numeric arrays directly to zero-copy Float64Array. */
  typedArrays?: boolean;
  /** Minimum array length to convert to Float64Array when typedArrays is true (default: 8). */
  minTypedArrayLength?: number;
}

export interface ToBufferOptions {
  pretty?: boolean;
}

export interface HardwareInfo {
  arch: string;
  pCores: number;
}

export declare class KaonDoc {
  readonly tokenCount: number;
  /** Navigate directly over the 8-byte C tape and materialize only the requested subtree or leaf. */
  get(...path: Array<string | number>): unknown;
  /** Flatten all numbers inside a subtree directly into a zero-copy Float64Array. */
  flattenFloat64(...path: Array<string | number>): Float64Array | undefined;
  /** Serialize back to a UTF-8 Buffer using kaonjson's parallel SIMD tape serializer. */
  toBuffer(options?: ToBufferOptions): Buffer;
  /** Serialize back to a minified JS string. */
  stringify(): string;
  /** Explicitly release native tape memory (also freed automatically by GC). */
  free(): void;
}

export declare class StreamWriter {
  constructor();
  beginObject(): this;
  endObject(): this;
  beginArray(): this;
  endArray(): this;
  key(name: string): this;
  string(value: string): this;
  number(value: number): this;
  float64Array(values: Float64Array): this;
  bool(value: boolean): this;
  null(): this;
  finish(): Buffer;
}

export declare function parse(input: JsonInput, options?: ParseOptions): unknown;
/** Zero-allocation one-shot path extraction (reuses internal parser, materializes only the target). */
export declare function query(input: JsonInput, ...path: Array<string | number>): unknown;
/** Zero-allocation one-shot numeric flattening into a zero-copy Float64Array. */
export declare function flattenFloat64(input: JsonInput, ...path: Array<string | number>): Float64Array | undefined;
export declare function parseLazy(input: JsonInput): KaonDoc;
export declare function parseLazyAsync(input: JsonInput): Promise<KaonDoc>;
export declare function validate(input: JsonInput): boolean;
export declare function minify(input: JsonInput): Buffer;
export declare function minifyAsync(input: JsonInput): Promise<Buffer>;
export declare function pretty(input: JsonInput): Buffer;
export declare function validateNDJSON(input: JsonInput): boolean;
export declare function stringifyTyped(
  arr: Float64Array | Float32Array | Int32Array | BigInt64Array
): Buffer;
export declare function info(): HardwareInfo;
