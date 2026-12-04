import Foundation
import CKaonJson

public enum KJError: Error, Equatable {
    case empty
    case syntax(position: Int)
    case invalidUTF8(position: Int)
    case invalidNumber(position: Int)
    case invalidString(position: Int)
    case invalidEscape(position: Int)
    case maxDepthExceeded(position: Int)
    case trailingData(position: Int)
    case outOfMemory
    case bufferTooSmall
    case ioError
    case invalidArgument
    case unknown(code: UInt32, position: Int)

    internal init(code: kj_err_t, position: Int = 0) {
        switch code {
        case KJ_ERR_EMPTY: self = .empty
        case KJ_ERR_SYNTAX: self = .syntax(position: position)
        case KJ_ERR_UTF8: self = .invalidUTF8(position: position)
        case KJ_ERR_NUMBER: self = .invalidNumber(position: position)
        case KJ_ERR_STRING: self = .invalidString(position: position)
        case KJ_ERR_ESCAPE: self = .invalidEscape(position: position)
        case KJ_ERR_DEPTH: self = .maxDepthExceeded(position: position)
        case KJ_ERR_TRAILING: self = .trailingData(position: position)
        case KJ_ERR_OOM: self = .outOfMemory
        case KJ_ERR_BUFFER_TOO_SMALL: self = .bufferTooSmall
        case KJ_ERR_IO: self = .ioError
        case KJ_ERR_INVALID_ARG: self = .invalidArgument
        default: self = .unknown(code: code.rawValue, position: position)
        }
    }
}

public enum KJValueType {
    case null, bool, int, uint, double, string, array, object
}

/// Lightweight handle to a value inside a `KJDocument`.
public struct KJValue {
    internal let raw: kj_val_t

    public var type: KJValueType {
        switch kj_val_type(raw) {
        case KJ_TYPE_NULL:   return .null
        case KJ_TYPE_BOOL:   return .bool
        case KJ_TYPE_INT:    return .int
        case KJ_TYPE_UINT:   return .uint
        case KJ_TYPE_DOUBLE: return .double
        case KJ_TYPE_STRING: return .string
        case KJ_TYPE_ARRAY:  return .array
        case KJ_TYPE_OBJECT: return .object
        default:             return .null
        }
    }

    public var isNull: Bool { kj_val_is_null(raw) }
    public var boolValue: Bool { kj_val_get_bool(raw) }
    public var int64Value: Int64 { kj_val_get_i64(raw) }
    public var uint64Value: UInt64 { kj_val_get_u64(raw) }
    public var doubleValue: Double { kj_val_get_f64(raw) }
    public var count: Int { Int(kj_val_len(raw)) }

    public var stringValue: String? {
        let s = kj_val_get_str(raw)
        guard let ptr = s.ptr else { return nil }
        return String(decoding: UnsafeBufferPointer(start: UnsafeRawPointer(ptr).assumingMemoryBound(to: UInt8.self), count: s.len), as: UTF8.self)
    }

    public subscript(key: String) -> KJValue? {
        var out = kj_val_t()
        let found = key.utf8.withContiguousStorageIfAvailable { buf -> Bool in
            buf.baseAddress!.withMemoryRebound(to: CChar.self, capacity: buf.count) { cptr in
                kj_obj_get(raw, cptr, buf.count, &out)
            }
        } ?? key.withCString { cstr in
            kj_obj_get(raw, cstr, strlen(cstr), &out)
        }
        return found ? KJValue(raw: out) : nil
    }

    public func arrayElements() -> [KJValue] {
        var iter = kj_arr_iter_begin(raw)
        var res: [KJValue] = []
        res.reserveCapacity(count)
        var v = kj_val_t()
        while kj_arr_iter_next(&iter, &v) {
            res.append(KJValue(raw: v))
        }
        return res
    }
}

/// Owned parsed JSON document backed by a flat pre-order SIMD tape.
public final class KJDocument {
    internal let ptr: OpaquePointer

    public init(data: Data, singleThreaded: Bool = false) throws {
        var opts = kj_read_opts_t(
            flags: singleThreaded ? KJ_READ_SINGLE_THREADED : KJ_READ_DEFAULT,
            threads: singleThreaded ? 1 : 0,
            max_depth: 0,
            parallel_threshold: 0
        )
        var res = kj_result_t()
        let docPtr: OpaquePointer? = data.withUnsafeBytes { rawBuf in
            let base = rawBuf.baseAddress?.assumingMemoryBound(to: CChar.self)
            return kj_read(base, rawBuf.count, &opts, &res)
        }
        guard let valid = docPtr else {
            throw KJError(code: res.err, position: res.pos)
        }
        self.ptr = valid
    }

    public convenience init(string: String, singleThreaded: Bool = false) throws {
        try self.init(data: Data(string.utf8), singleThreaded: singleThreaded)
    }

    deinit {
        kj_doc_free(ptr)
    }

    public var root: KJValue {
        KJValue(raw: kj_doc_root(ptr))
    }

    public func serialize(pretty: Bool = false, singleThreaded: Bool = false) throws -> Data {
        var flags: UInt32 = 0
        if pretty { flags |= KJ_WRITE_PRETTY }
        if singleThreaded { flags |= KJ_WRITE_SINGLE_THREADED }
        var opts = kj_write_opts_t(flags: flags, threads: singleThreaded ? 1 : 0, parallel_threshold: 0)
        var outLen: Int = 0
        var res = kj_result_t()
        guard let cbuf = kj_write(ptr, &opts, &outLen, &res) else {
            throw KJError(code: res.err, position: res.pos)
        }
        return Data(bytesNoCopy: cbuf, count: outLen, deallocator: .free)
    }
}

/// High-throughput buffered SIMD streaming JSON writer.
public final class KJStreamWriter {
    private let ptr: OpaquePointer
    private let box: SinkBox

    private final class SinkBox {
        let handler: (UnsafeBufferPointer<UInt8>) -> Bool
        init(_ h: @escaping (UnsafeBufferPointer<UInt8>) -> Bool) { self.handler = h }
    }

    public init(bufferSize: Int = 65536, onChunk: @escaping (UnsafeBufferPointer<UInt8>) -> Bool) {
        self.box = SinkBox(onChunk)
        let ctx = Unmanaged.passUnretained(box).toOpaque()
        let cSink: kj_write_sink_fn = { rawCtx, data, len in
            guard let rawCtx, let data else { return KJ_ERR_INVALID_ARG }
            let b = Unmanaged<SinkBox>.fromOpaque(rawCtx).takeUnretainedValue()
            let u8 = UnsafeRawPointer(data).assumingMemoryBound(to: UInt8.self)
            return b.handler(UnsafeBufferPointer(start: u8, count: len)) ? KJ_OK : KJ_ERR_IO
        }
        self.ptr = kj_sw_create(cSink, ctx, bufferSize, KJ_WRITE_DEFAULT)!
    }

    deinit { kj_sw_destroy(ptr) }

    public func beginObject() throws { try check(kj_sw_obj_begin(ptr)) }
    public func endObject() throws { try check(kj_sw_obj_end(ptr)) }
    public func beginArray() throws { try check(kj_sw_arr_begin(ptr)) }
    public func endArray() throws { try check(kj_sw_arr_end(ptr)) }

    public func key(_ k: String) throws {
        let e = k.withCString { kj_sw_key(ptr, $0, strlen($0)) }
        try check(e)
    }

    public func string(_ s: String) throws {
        let e = s.withCString { kj_sw_str(ptr, $0, strlen($0)) }
        try check(e)
    }

    public func int64(_ v: Int64) throws { try check(kj_sw_i64(ptr, v)) }
    public func double(_ v: Double) throws { try check(kj_sw_f64(ptr, v)) }
    public func bool(_ v: Bool) throws { try check(kj_sw_bool(ptr, v)) }
    public func null() throws { try check(kj_sw_null(ptr)) }

    public func writeDoubleArray(_ values: [Double]) throws {
        let e = values.withUnsafeBufferPointer { buf in
            kj_sw_f64_array(ptr, buf.baseAddress, buf.count)
        }
        try check(e)
    }

    public func writeDocument(_ doc: KJDocument) throws {
        try check(kj_sw_write_doc(ptr, doc.ptr))
    }

    public func flush() throws { try check(kj_sw_flush(ptr)) }

    private func check(_ err: kj_err_t) throws {
        if err != KJ_OK { throw KJError(code: err) }
    }
}

public enum KaonJSONInfo {
    public static var architecture: String { String(cString: kj_arch_name()) }
    public static var performanceCoreCount: Int { Int(kj_hw_pcore_count()) }
}
