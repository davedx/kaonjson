#ifndef KAONJSON_KJ_H
#define KAONJSON_KJ_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Error Codes
 * ============================================================================ */

typedef enum kj_err {
    KJ_OK = 0,
    KJ_ERR_EMPTY = 1,
    KJ_ERR_SYNTAX = 2,
    KJ_ERR_UTF8 = 3,
    KJ_ERR_NUMBER = 4,
    KJ_ERR_STRING = 5,
    KJ_ERR_ESCAPE = 6,
    KJ_ERR_DEPTH = 7,
    KJ_ERR_TRAILING = 8,
    KJ_ERR_OOM = 9,
    KJ_ERR_BUFFER_TOO_SMALL = 10,
    KJ_ERR_IO = 11,
    KJ_ERR_INVALID_ARG = 12,
    KJ_ERR_NEED_MORE_INPUT = 13,
    KJ_ERR_EOF = 14
} kj_err_t;

typedef struct kj_result {
    kj_err_t err;
    size_t   pos;     /* Byte offset where error occurred (or bytes consumed) */
    const char* msg;
} kj_result_t;

/* ============================================================================
 * Value Types
 * ============================================================================ */

typedef enum kj_type {
    KJ_TYPE_NULL   = 0,
    KJ_TYPE_BOOL   = 1,
    KJ_TYPE_INT    = 2,
    KJ_TYPE_UINT   = 3,
    KJ_TYPE_DOUBLE = 4,
    KJ_TYPE_STRING = 5,
    KJ_TYPE_ARRAY  = 6,
    KJ_TYPE_OBJECT = 7
} kj_type_t;

/* ============================================================================
 * Options
 * ============================================================================ */

#define KJ_READ_DEFAULT          0u
#define KJ_READ_INSITU           (1u << 0) /* Allow mutating input buffer for zero-copy unescaping */
#define KJ_READ_STOP_WHEN_DONE   (1u << 1) /* Allow trailing data (for NDJSON/streams) */
#define KJ_READ_SINGLE_THREADED  (1u << 2) /* Force 1 thread (disable auto parallel) */
#define KJ_READ_PARALLEL         (1u << 3) /* Force parallel engine when >= threshold */

#define KJ_WRITE_DEFAULT         0u
#define KJ_WRITE_PRETTY          (1u << 0) /* 2-space indented pretty output */
#define KJ_WRITE_ESCAPE_SLASH    (1u << 1) /* Escape '/' as '\/' */
#define KJ_WRITE_SINGLE_THREADED (1u << 2) /* Force 1 thread */
#define KJ_WRITE_PARALLEL        (1u << 3) /* Enable parallel tape serialization */
#define KJ_WRITE_VERIFY_STRINGS  (1u << 4) /* Always re-scan strings even if marked clean */

typedef struct kj_read_opts {
    uint32_t flags;
    uint32_t threads;            /* 0 = auto (Apple Silicon P-cores), 1 = single-threaded */
    uint32_t max_depth;          /* 0 = default (1024) */
    size_t   parallel_threshold; /* 0 = default (128 KB) */
} kj_read_opts_t;

typedef struct kj_write_opts {
    uint32_t flags;
    uint32_t threads;            /* 0 = auto, 1 = single-threaded */
    size_t   parallel_threshold; /* 0 = default (128 KB tape/tokens) */
} kj_write_opts_t;

/* ============================================================================
 * Opaque Handles & DOM Types
 * ============================================================================ */

typedef struct kj_doc kj_doc_t;
typedef struct kj_parser kj_parser_t;

/* Lightweight value handle pointing into a kj_doc_t flat pre-order tape */
typedef struct kj_val {
    const kj_doc_t* doc;
    uint32_t        idx;
} kj_val_t;

typedef struct kj_str {
    const char* ptr;
    size_t      len;
} kj_str_t;

/* ============================================================================
 * Reusable Parser (Zero-Allocation Steady-State Parsing)
 * ============================================================================ */

kj_parser_t* kj_parser_create(void);
void         kj_parser_destroy(kj_parser_t* parser);

/* Parse JSON buffer into a kj_doc_t owned by the parser (valid until next parse or destroy).
 * Input buffer does NOT need null termination; however providing >= 64 bytes of readable
 * padding after `len` avoids an internal tail copy on the final 64-byte SIMD block. */
kj_doc_t* kj_parse(kj_parser_t* parser, const char* data, size_t len,
                   const kj_read_opts_t* opts, kj_result_t* out_res);

/* Convenience one-shot parse (caller frees with kj_doc_free) */
kj_doc_t* kj_read(const char* data, size_t len,
                  const kj_read_opts_t* opts, kj_result_t* out_res);
void      kj_doc_free(kj_doc_t* doc);

/* ============================================================================
 * DOM Read & Traversal API (Flat Pre-Order Tape)
 * ============================================================================ */

kj_val_t  kj_doc_root(const kj_doc_t* doc);
size_t    kj_doc_token_count(const kj_doc_t* doc);

kj_type_t kj_val_type(kj_val_t v);
bool      kj_val_is_null(kj_val_t v);
bool      kj_val_get_bool(kj_val_t v);
int64_t   kj_val_get_i64(kj_val_t v);
uint64_t  kj_val_get_u64(kj_val_t v);
double    kj_val_get_f64(kj_val_t v);
kj_str_t  kj_val_get_str(kj_val_t v);

/* Array / Object size (direct child count) */
size_t    kj_val_len(kj_val_t v);

/* Array iteration */
typedef struct kj_arr_iter {
    const kj_doc_t* doc;
    uint32_t        cur;
    uint32_t        end;
} kj_arr_iter_t;

kj_arr_iter_t kj_arr_iter_begin(kj_val_t arr);
bool          kj_arr_iter_next(kj_arr_iter_t* it, kj_val_t* out_val);

/* Object iteration */
typedef struct kj_obj_iter {
    const kj_doc_t* doc;
    uint32_t        cur;
    uint32_t        end;
} kj_obj_iter_t;

kj_obj_iter_t kj_obj_iter_begin(kj_val_t obj);
bool          kj_obj_iter_next(kj_obj_iter_t* it, kj_str_t* out_key, kj_val_t* out_val);

/* Object key lookup (linear SIMD scan for small objects) */
bool          kj_obj_get(kj_val_t obj, const char* key, size_t key_len, kj_val_t* out_val);

/* ============================================================================
 * Synchronous Write API (Stateless SIMD Tape Serializer)
 * ============================================================================ */

/* Allocate and write JSON string (null-terminated). Caller frees with free(). */
char* kj_write(const kj_doc_t* doc, const kj_write_opts_t* opts,
               size_t* out_len, kj_result_t* out_res);

/* Write JSON directly into caller-provided buffer (zero allocation).
 * Recommended buffer capacity: at least worst-case or re-try on KJ_ERR_BUFFER_TOO_SMALL. */
kj_err_t kj_write_to_buf(const kj_doc_t* doc, char* buf, size_t buf_cap,
                         const kj_write_opts_t* opts, size_t* out_len);

/* ============================================================================
 * Streaming Read API (Incremental Chunked SIMD Parser + NDJSON)
 * ============================================================================ */

typedef enum kj_token_kind {
    KJ_TOK_OBJ_START = 1,
    KJ_TOK_OBJ_END   = 2,
    KJ_TOK_ARR_START = 3,
    KJ_TOK_ARR_END   = 4,
    KJ_TOK_KEY       = 5,
    KJ_TOK_STRING    = 6,
    KJ_TOK_INT       = 7,
    KJ_TOK_UINT      = 8,
    KJ_TOK_DOUBLE    = 9,
    KJ_TOK_BOOL      = 10,
    KJ_TOK_NULL      = 11,
    KJ_TOK_DOC_END   = 12
} kj_token_kind_t;

typedef struct kj_token {
    uint8_t  kind;
    uint8_t  flags;
    uint16_t reserved;
    uint32_t len;     /* String/key length */
    union {
        const char* str;
        int64_t     i64;
        uint64_t    u64;
        double      f64;
        bool        b;
    } v;
} kj_token_t;

typedef struct kj_stream_reader kj_stream_reader_t;

kj_stream_reader_t* kj_sr_create(uint32_t flags);
void                kj_sr_destroy(kj_stream_reader_t* sr);
void                kj_sr_reset(kj_stream_reader_t* sr);

/* Feed an arbitrary chunk of bytes (1 byte to multi-MB). Set is_final=true on EOF. */
kj_err_t kj_sr_feed(kj_stream_reader_t* sr, const char* data, size_t len, bool is_final);

/* Pull a batch of parsed tokens (zero per-token callback overhead).
 * Returns KJ_OK (out_count > 0), KJ_ERR_NEED_MORE_INPUT, KJ_ERR_EOF, or a parse error. */
kj_err_t kj_sr_next_batch(kj_stream_reader_t* sr, kj_token_t* out_tokens,
                          size_t max_tokens, size_t* out_count);

/* NDJSON / Multi-Document Stream Callback */
typedef bool (*kj_ndjson_cb_t)(void* ctx, const kj_doc_t* doc, size_t doc_index);

/* High-throughput streaming NDJSON parser (supports chunked or full buffer, single or parallel).
 * Calls cb for each parsed JSON document (return false from cb to stop early). */
kj_result_t kj_parse_ndjson(const char* data, size_t len,
                            const kj_read_opts_t* opts,
                            kj_ndjson_cb_t cb, void* ctx);

/* ============================================================================
 * Streaming Write API (Buffered SIMD Serializer)
 * ============================================================================ */

typedef kj_err_t (*kj_write_sink_fn)(void* ctx, const char* data, size_t len);

typedef struct kj_stream_writer kj_stream_writer_t;

/* Create streaming writer with internal SIMD staging buffer (buf_size=0 -> 64 KB default). */
kj_stream_writer_t* kj_sw_create(kj_write_sink_fn sink, void* ctx,
                                 size_t buf_size, uint32_t flags);
void                kj_sw_destroy(kj_stream_writer_t* sw);
void                kj_sw_reset(kj_stream_writer_t* sw);

/* Imperative streaming JSON emission (SIMD string escaping + fast int/float formatting) */
kj_err_t kj_sw_obj_begin(kj_stream_writer_t* sw);
kj_err_t kj_sw_obj_end(kj_stream_writer_t* sw);
kj_err_t kj_sw_arr_begin(kj_stream_writer_t* sw);
kj_err_t kj_sw_arr_end(kj_stream_writer_t* sw);
kj_err_t kj_sw_key(kj_stream_writer_t* sw, const char* key, size_t len);
kj_err_t kj_sw_str(kj_stream_writer_t* sw, const char* str, size_t len);
kj_err_t kj_sw_str_clean(kj_stream_writer_t* sw, const char* str, size_t len); /* Known escape-free */
kj_err_t kj_sw_i64(kj_stream_writer_t* sw, int64_t val);
kj_err_t kj_sw_u64(kj_stream_writer_t* sw, uint64_t val);
kj_err_t kj_sw_f64(kj_stream_writer_t* sw, double val);
kj_err_t kj_sw_bool(kj_stream_writer_t* sw, bool val);
kj_err_t kj_sw_null(kj_stream_writer_t* sw);

/* Batch numeric array writers (vectorized fast paths) */
kj_err_t kj_sw_f64_array(kj_stream_writer_t* sw, const double* vals, size_t count);
kj_err_t kj_sw_i64_array(kj_stream_writer_t* sw, const int64_t* vals, size_t count);

/* Stream an entire parsed kj_doc_t directly to the sink with bounded memory */
kj_err_t kj_sw_write_doc(kj_stream_writer_t* sw, const kj_doc_t* doc);

/* Flush any buffered bytes to sink */
kj_err_t kj_sw_flush(kj_stream_writer_t* sw);

/* ============================================================================
 * Runtime / Hardware Info
 * ============================================================================ */

uint32_t    kj_hw_pcore_count(void);
const char* kj_arch_name(void);

#ifdef __cplusplus
}
#endif

#endif /* KAONJSON_KJ_H */
