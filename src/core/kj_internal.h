#ifndef KAONJSON_INTERNAL_H
#define KAONJSON_INTERNAL_H

#include "kaonjson/kj.h"
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
  #define KJ_ARCH_ARM64 1
#else
  #define KJ_ARCH_ARM64 0
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define KJ_INLINE       static inline __attribute__((always_inline))
  #define KJ_NOINLINE     __attribute__((noinline))
  #define KJ_LIKELY(x)    __builtin_expect(!!(x), 1)
  #define KJ_UNLIKELY(x)  __builtin_expect(!!(x), 0)
  #define KJ_RESTRICT     __restrict__
#else
  #define KJ_INLINE       static inline
  #define KJ_NOINLINE
  #define KJ_LIKELY(x)    (x)
  #define KJ_UNLIKELY(x)  (x)
  #define KJ_RESTRICT
#endif

/* ============================================================================
 * 64-Bit Stateless Pre-Order Flat Tape Encoding
 * ============================================================================ */

enum kj_tape_tag {
    KJ_TAG_NULL       = 0x0u,
    KJ_TAG_FALSE      = 0x1u,
    KJ_TAG_TRUE       = 0x2u,
    KJ_TAG_INT_INLINE = 0x3u, /* 60-bit signed int in bits [59:0] */
    KJ_TAG_INT64      = 0x4u, /* +1 payload word: int64_t */
    KJ_TAG_UINT64     = 0x5u, /* +1 payload word: uint64_t */
    KJ_TAG_DOUBLE     = 0x6u, /* +1 payload word: IEEE-754 double bits */
    KJ_TAG_STRING     = 0x7u, /* bit59=clean, bit58=unesc_buf, [57:32]=len(26b), [31:0]=off(32b) */
    KJ_TAG_KEY        = 0x8u, /* same layout as KJ_TAG_STRING */
    KJ_TAG_ARR_START  = 0x9u, /* [59:32]=count(28b), [31:0]=end_idx */
    KJ_TAG_ARR_END    = 0xAu, /* [31:0]=start_idx */
    KJ_TAG_OBJ_START  = 0xBu, /* [59:32]=pair_count(28b), [31:0]=end_idx */
    KJ_TAG_OBJ_END    = 0xCu, /* [31:0]=start_idx */
    KJ_TAG_STRING_EXT = 0xDu, /* +2 payload words: offset, len */
    KJ_TAG_KEY_EXT    = 0xEu  /* +2 payload words: offset, len */
};

#define KJ_TAG_SHIFT            60u
#define KJ_STR_CLEAN_BIT        (1ULL << 59)
#define KJ_STR_UNESC_BIT        (1ULL << 58)
#define KJ_STR_LEN_MASK         ((1ULL << 26) - 1ULL)
#define KJ_STR_LEN_SHIFT        32u
#define KJ_STR_OFF_MASK         0xFFFFFFFFULL
#define KJ_CNT_MASK             ((1ULL << 28) - 1ULL)
#define KJ_CNT_SHIFT            32u

#define KJ_INLINE_INT_MIN       (-(1LL << 59))
#define KJ_INLINE_INT_MAX       ((1LL << 59) - 1LL)

/* Stateless O(1) comma predicates */
#define KJ_PREV_NEEDS_COMMA_MASK  0x34FFu /* bits 0..7, 10, 12, 13 */
#define KJ_CURR_ACCEPTS_COMMA_MASK 0xEBFFu /* all except 10 (ARR_END) and 12 (OBJ_END) */

KJ_INLINE uint32_t kj_tape_tag(uint64_t w) {
    return (uint32_t)(w >> KJ_TAG_SHIFT);
}

KJ_INLINE uint64_t kj_make_tag(uint32_t tag, uint64_t payload) {
    return ((uint64_t)tag << KJ_TAG_SHIFT) | (payload & ((1ULL << 60) - 1ULL));
}

KJ_INLINE uint64_t kj_make_inline_int(int64_t v) {
    return ((uint64_t)KJ_TAG_INT_INLINE << KJ_TAG_SHIFT) |
           ((uint64_t)v & ((1ULL << 60) - 1ULL));
}

KJ_INLINE int64_t kj_decode_inline_int(uint64_t w) {
    return ((int64_t)(w << 4)) >> 4;
}

KJ_INLINE uint64_t kj_make_str_word(uint32_t tag, uint32_t off, uint32_t len,
                                    bool clean, bool in_unesc) {
    return ((uint64_t)tag << KJ_TAG_SHIFT) |
           (clean ? KJ_STR_CLEAN_BIT : 0ULL) |
           (in_unesc ? KJ_STR_UNESC_BIT : 0ULL) |
           ((uint64_t)len << KJ_STR_LEN_SHIFT) |
           (uint64_t)off;
}

KJ_INLINE uint32_t kj_tape_word_step(uint32_t tag) {
    if (tag == KJ_TAG_INT64 || tag == KJ_TAG_UINT64 || tag == KJ_TAG_DOUBLE) return 2u;
    if (tag == KJ_TAG_STRING_EXT || tag == KJ_TAG_KEY_EXT) return 3u;
    return 1u;
}

/* ============================================================================
 * Document & Parser Structs
 * ============================================================================ */

#define KJ_CHECKPOINT_STRIDE 512u
#define KJ_SIMD_PAD          64u
#define KJ_DEFAULT_MAX_DEPTH 1024u

struct kj_doc {
    uint64_t*   tape;
    uint32_t    tape_len;       /* Number of 64-bit words in tape */
    uint32_t    tape_cap;

    const char* src_buf;        /* Original input buffer (or owned copy if not insitu) */
    size_t      src_len;
    bool        owns_src;       /* True if doc malloc'd src_buf */

    char*       unesc_buf;      /* Arena for unescaped strings (only populated for escaped strings) */
    size_t      unesc_len;
    size_t      unesc_cap;

    /* Valid tag index checkpoints for O(1) parallel tape partitioning:
     * bits [63:60] = prev_tag (0xF = none/start), bits [31:0] = tape word index */
    uint64_t*   checkpoints;
    uint32_t    checkpoint_cnt;
    uint32_t    checkpoint_cap;

    bool        owned_by_parser;
};

struct kj_parser {
    struct kj_doc doc;
    /* Scratchpad for padded input copy when caller doesn't provide 64B tail padding */
    char*         pad_buf;
    size_t        pad_cap;
    /* Structural index buffer (L1/L2 tile or full-doc) */
    uint32_t*     struct_idx;
    size_t        struct_cap;
    /* Open container stack */
    uint32_t*     open_stack;
    uint32_t*     count_stack;
    uint8_t*      kind_stack;   /* 0 = array, 1 = object */
    uint32_t      stack_cap;
};

/* ============================================================================
 * Low-Latency Apple Silicon Worker Pool (src/core/kj_pool.c)
 * ============================================================================ */

typedef void (*kj_pool_task_fn)(void* ctx, uint32_t worker_id, uint32_t num_workers);

void     kj_pool_run(uint32_t num_workers, kj_pool_task_fn fn, void* ctx);
uint32_t kj_detect_pcores(void);

/* Reusable 128-byte-aligned per-worker scratch buffers (eliminates malloc/mmap in parallel read & write!) */
char*        kj_pool_get_scratch(uint32_t worker_id, size_t min_bytes, size_t* out_cap);
kj_parser_t* kj_pool_get_parser(uint32_t worker_id);

/* ============================================================================
 * Number Parsing & Formatting Kernels (src/core/kj_number.c)
 * ============================================================================ */

/* Parse JSON number starting at p (p < end, with >= 16 bytes readable padding if possible).
 * Sets *out_end to first byte after the number.
 * Returns tag: KJ_TAG_INT_INLINE, KJ_TAG_INT64, KJ_TAG_UINT64, KJ_TAG_DOUBLE, or 0xFF on error. */
uint32_t kj_parse_number(const char* p, const char* end,
                         const char** out_end, uint64_t* out_val);

/* Format signed/unsigned 64-bit integer to out (requires >= 24 bytes capacity). Returns end ptr. */
char* kj_write_u64(char* out, uint64_t v);
char* kj_write_i64(char* out, int64_t v);

/* Format IEEE-754 double using Dragonbox + fast digit emitter (requires >= 32 bytes capacity). */
char* kj_write_f64(char* out, double d);

/* Fast UTF-8 validation (NEON ASCII fast-path + branchless lookup DFA) */
bool kj_validate_utf8(const uint8_t* data, size_t len);

/* Unescape JSON string body [src, src+raw_len) into dst (must have >= raw_len + 16 bytes).
 * Validates all RFC 8259 escape sequences and UTF-16 surrogate pairs.
 * Returns unescaped byte length, or (size_t)-1 on invalid escape. */
size_t kj_unescape_string(const char* src, size_t raw_len, char* dst);

/* Internal string serialization helper (returns new out pointer) */
char* kj_emit_escaped_string(char* dst, const char* src, size_t len, bool escape_slash);

/* Zero-copy parallel sink streamer for kj_sw_write_doc (implemented in kj_write.c) */
bool kj_write_doc_parallel_sink(const kj_doc_t* doc, uint32_t flags, uint32_t threads,
                                kj_write_sink_fn sink, void* ctx, kj_err_t* out_err);

#endif /* KAONJSON_INTERNAL_H */
