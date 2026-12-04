#include "kj_internal.h"

#if KJ_ARCH_ARM64
#include "../arch/arm64/kj_neon.h"
#endif

/* ============================================================================
 * Buffer Growth Helper
 * ============================================================================ */

typedef struct kj_wbuf {
    char*  data;
    size_t len;
    size_t cap;
    bool   fixed;
    bool   oom;
} kj_wbuf_t;

static KJ_NOINLINE bool kj_wbuf_grow(kj_wbuf_t* b, size_t need) {
    if (b->fixed) {
        b->oom = true;
        return false;
    }
    size_t req = b->len + need + 128u;
    size_t ncap = b->cap ? b->cap * 2u : 4096u;
    while (ncap < req) ncap *= 2u;
    char* nd = (char*)realloc(b->data, ncap);
    if (!nd) {
        b->oom = true;
        return false;
    }
    b->data = nd;
    b->cap = ncap;
    return true;
}

KJ_INLINE bool kj_wbuf_ensure(kj_wbuf_t* b, char** pout, size_t need) {
    size_t used = (size_t)(*pout - b->data);
    if (KJ_LIKELY(used + need + 64u <= b->cap)) return true;
    b->len = used;
    if (!kj_wbuf_grow(b, need)) return false;
    *pout = b->data + b->len;
    return true;
}

/* ============================================================================
 * Pure-GPR 8-Byte SWAR Escape Check + Speculative Copy (Zero NEON Crossing!)
 * ============================================================================
 * Checks 8 bytes for ANY character needing JSON escaping (`c < 0x20`, `"`, `\`).
 * UTF-8 bytes >= 0x80 do NOT need escaping and return 0! */

KJ_INLINE uint64_t kj_swar_needs_escape_8(uint64_t w) {
    uint64_t ctrl = (w - 0x2020202020202020ULL) & ~w & 0x8080808080808080ULL;
    uint64_t xq   = w ^ 0x2222222222222222ULL;
    uint64_t mq   = (xq - 0x0101010101010101ULL) & ~xq & 0x8080808080808080ULL;
    uint64_t xb   = w ^ 0x5C5C5C5C5C5C5C5CULL;
    uint64_t mb   = (xb - 0x0101010101010101ULL) & ~xb & 0x8080808080808080ULL;
    return ctrl | mq | mb;
}

/* Inline fast string emitter with GPR SWAR for <= 16 bytes (fixes KJ_WRITE_VERIFY_STRINGS!) */
KJ_INLINE char* kj_emit_str_fast(char* out, const char* s, uint32_t len,
                                 bool clean, bool escape_slash,
                                 bool can_overread16) {
    if (KJ_LIKELY(clean)) {
        if (KJ_LIKELY(len <= 16u && can_overread16)) {
#if KJ_ARCH_ARM64
            vst1q_u8((uint8_t*)out, vld1q_u8((const uint8_t*)s));
#else
            memcpy(out, s, 16);
#endif
            return out + len;
        }
        memcpy(out, s, len);
        return out + len;
    }

    if (KJ_LIKELY(!escape_slash && len <= 16u && can_overread16)) {
        if (len == 0) return out;
        if (len <= 8u) {
            uint64_t w;
            memcpy(&w, s, 8);
            uint64_t m = kj_swar_needs_escape_8(w);
            /* Mask out bytes >= len (high bytes in little-endian) */
            uint64_t valid_mask = (~0ULL) >> ((8u - len) * 8u);
            if (KJ_LIKELY((m & valid_mask) == 0)) {
                memcpy(out, &w, 8);
                return out + len;
            }
        } else {
            uint64_t w0, w1;
            memcpy(&w0, s, 8);
            memcpy(&w1, s + 8, 8);
            uint64_t m0 = kj_swar_needs_escape_8(w0);
            uint64_t m1 = kj_swar_needs_escape_8(w1);
            uint64_t valid_mask1 = (~0ULL) >> ((16u - len) * 8u);
            if (KJ_LIKELY((m0 | (m1 & valid_mask1)) == 0)) {
                memcpy(out, &w0, 8);
                memcpy(out + 8, &w1, 8);
                return out + len;
            }
        }
    }
    return kj_emit_escaped_string(out, s, len, escape_slash);
}

/* ============================================================================
 * Stateless Minified Tape Slice Serializer (ZERO Stack, Tight Numeric Loops!)
 * ============================================================================ */

static bool kj_serialize_slice_minified(const kj_doc_t* doc,
                                        uint32_t start_idx, uint32_t end_idx,
                                        uint32_t prev_tag,
                                        uint32_t flags,
                                        kj_wbuf_t* b) {
    const uint64_t* const tape = doc->tape;
    const char* const src_buf  = doc->src_buf;
    const char* const src_end  = src_buf + doc->src_len;
    const char* const unesc_buf = doc->unesc_buf;
    const bool verify_strings = (flags & KJ_WRITE_VERIFY_STRINGS) != 0;
    const bool escape_slash   = (flags & KJ_WRITE_ESCAPE_SLASH) != 0;

    char* out = b->data + b->len;
    char* safe_end = b->data + (b->cap > 128u ? b->cap - 128u : 0u);

    uint32_t i = start_idx;
    while (i < end_idx) {
        if (KJ_UNLIKELY(out >= safe_end)) {
            if (!kj_wbuf_ensure(b, &out, 256u)) return false;
            safe_end = b->data + b->cap - 128u;
        }

        uint64_t w = tape[i];
        uint32_t tag = kj_tape_tag(w);

        if (((KJ_PREV_NEEDS_COMMA_MASK >> prev_tag) & (KJ_CURR_ACCEPTS_COMMA_MASK >> tag) & 1u) != 0) {
            *out++ = ',';
        }

        switch (tag) {
            case KJ_TAG_KEY: {
                uint32_t off = (uint32_t)w;
                uint32_t len = (uint32_t)((w >> KJ_STR_LEN_SHIFT) & KJ_STR_LEN_MASK);
                bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
                bool clean = ((w & KJ_STR_CLEAN_BIT) != 0) && !verify_strings && !escape_slash;
                const char* s = (in_unesc ? unesc_buf : src_buf) + off;

                if (KJ_UNLIKELY(out + len * 6u + 64u > b->data + b->cap)) {
                    size_t need = clean ? (len + 64u) : (len * 6u + 64u);
                    if (!kj_wbuf_ensure(b, &out, need)) return false;
                    safe_end = b->data + b->cap - 128u;
                }

                *out++ = '"';
                out = kj_emit_str_fast(out, s, len, clean, escape_slash, !in_unesc && (s + 16 <= src_end));
                out[0] = '"';
                out[1] = ':';
                out += 2;
                prev_tag = KJ_TAG_KEY;
                i++;
                break;
            }

            case KJ_TAG_STRING: {
                uint32_t off = (uint32_t)w;
                uint32_t len = (uint32_t)((w >> KJ_STR_LEN_SHIFT) & KJ_STR_LEN_MASK);
                bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
                bool clean = ((w & KJ_STR_CLEAN_BIT) != 0) && !verify_strings && !escape_slash;
                const char* s = (in_unesc ? unesc_buf : src_buf) + off;

                if (KJ_UNLIKELY(out + len * 6u + 64u > b->data + b->cap)) {
                    size_t need = clean ? (len + 64u) : (len * 6u + 64u);
                    if (!kj_wbuf_ensure(b, &out, need)) return false;
                    safe_end = b->data + b->cap - 128u;
                }

                *out++ = '"';
                out = kj_emit_str_fast(out, s, len, clean, escape_slash, !in_unesc && (s + 16 <= src_end));
                *out++ = '"';
                prev_tag = KJ_TAG_STRING;
                i++;
                break;
            }

            case KJ_TAG_INT_INLINE: {
                out = kj_write_i64(out, kj_decode_inline_int(w));
                i++;
                /* Tight fast loop for consecutive inline ints (mesh.json!) */
                while (i < end_idx && out < safe_end && kj_tape_tag(tape[i]) == KJ_TAG_INT_INLINE) {
                    *out++ = ',';
                    out = kj_write_i64(out, kj_decode_inline_int(tape[i]));
                    i++;
                }
                prev_tag = KJ_TAG_INT_INLINE;
                break;
            }

            case KJ_TAG_DOUBLE: {
                double dv;
                memcpy(&dv, &tape[i + 1], 8);
                out = kj_write_f64(out, dv);
                i += 2;
                /* Tight fast loop for consecutive doubles (canada.json & mesh.json!) */
                while (i < end_idx && out < safe_end && kj_tape_tag(tape[i]) == KJ_TAG_DOUBLE) {
                    *out++ = ',';
                    memcpy(&dv, &tape[i + 1], 8);
                    out = kj_write_f64(out, dv);
                    i += 2;
                }
                prev_tag = KJ_TAG_DOUBLE;
                break;
            }

            case KJ_TAG_OBJ_START:
                *out++ = '{';
                prev_tag = KJ_TAG_OBJ_START;
                i++;
                break;

            case KJ_TAG_OBJ_END:
                *out++ = '}';
                prev_tag = KJ_TAG_OBJ_END;
                i++;
                break;

            case KJ_TAG_ARR_START:
                *out++ = '[';
                prev_tag = KJ_TAG_ARR_START;
                i++;
                break;

            case KJ_TAG_ARR_END:
                *out++ = ']';
                prev_tag = KJ_TAG_ARR_END;
                i++;
                break;

            case KJ_TAG_NULL:
                memcpy(out, "null", 4);
                out += 4;
                prev_tag = KJ_TAG_NULL;
                i++;
                break;

            case KJ_TAG_TRUE:
                memcpy(out, "true", 4);
                out += 4;
                prev_tag = KJ_TAG_TRUE;
                i++;
                break;

            case KJ_TAG_FALSE:
                memcpy(out, "false", 5);
                out += 5;
                prev_tag = KJ_TAG_FALSE;
                i++;
                break;

            case KJ_TAG_INT64:
                out = kj_write_i64(out, (int64_t)tape[i + 1]);
                prev_tag = KJ_TAG_INT64;
                i += 2;
                break;

            case KJ_TAG_UINT64:
                out = kj_write_u64(out, tape[i + 1]);
                prev_tag = KJ_TAG_UINT64;
                i += 2;
                break;

            case KJ_TAG_STRING_EXT:
            case KJ_TAG_KEY_EXT: {
                uint64_t off = tape[i + 1];
                uint64_t len = tape[i + 2];
                bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
                bool clean = ((w & KJ_STR_CLEAN_BIT) != 0) && !verify_strings && !escape_slash;
                const char* s = (in_unesc ? unesc_buf : src_buf) + off;
                size_t need = clean ? ((size_t)len + 64u) : ((size_t)len * 6u + 64u);
                if (!kj_wbuf_ensure(b, &out, need)) return false;
                safe_end = b->data + b->cap - 128u;
                *out++ = '"';
                if (clean) { memcpy(out, s, (size_t)len); out += len; }
                else { out = kj_emit_escaped_string(out, s, (size_t)len, escape_slash); }
                *out++ = '"';
                if (tag == KJ_TAG_KEY_EXT) *out++ = ':';
                prev_tag = tag;
                i += 3;
                break;
            }

            default:
                i++;
                break;
        }
    }

    b->len = (size_t)(out - b->data);
    return true;
}

/* Pretty-printed single-threaded serializer (2-space indent) */
static bool kj_serialize_pretty(const kj_doc_t* doc, uint32_t flags, kj_wbuf_t* b) {
    const uint64_t* const tape = doc->tape;
    const uint32_t end_idx = doc->tape_len;
    const bool verify_strings = (flags & KJ_WRITE_VERIFY_STRINGS) != 0;
    const bool escape_slash   = (flags & KJ_WRITE_ESCAPE_SLASH) != 0;

    char* out = b->data + b->len;
    uint32_t prev_tag = KJ_TAG_OBJ_START;
    uint32_t depth = 0;

    uint32_t i = 0;
    while (i < end_idx) {
        if (!kj_wbuf_ensure(b, &out, depth * 2u + 128u)) return false;
        uint64_t w = tape[i];
        uint32_t tag = kj_tape_tag(w);

        bool need_comma = (((KJ_PREV_NEEDS_COMMA_MASK >> prev_tag) & (KJ_CURR_ACCEPTS_COMMA_MASK >> tag) & 1u) != 0);
        if (need_comma) {
            *out++ = ',';
            *out++ = '\n';
            if (depth > 0) { memset(out, ' ', depth * 2u); out += depth * 2u; }
        } else if ((prev_tag == KJ_TAG_OBJ_START && tag != KJ_TAG_OBJ_END) ||
                   (prev_tag == KJ_TAG_ARR_START && tag != KJ_TAG_ARR_END)) {
            if (i > 0) {
                *out++ = '\n';
                if (depth > 0) { memset(out, ' ', depth * 2u); out += depth * 2u; }
            }
        }

        switch (tag) {
            case KJ_TAG_OBJ_START:
                *out++ = '{'; depth++; prev_tag = tag; i++; break;
            case KJ_TAG_OBJ_END:
                if (depth > 0) depth--;
                if (prev_tag != KJ_TAG_OBJ_START) {
                    *out++ = '\n';
                    if (depth > 0) { memset(out, ' ', depth * 2u); out += depth * 2u; }
                }
                *out++ = '}'; prev_tag = tag; i++; break;
            case KJ_TAG_ARR_START:
                *out++ = '['; depth++; prev_tag = tag; i++; break;
            case KJ_TAG_ARR_END:
                if (depth > 0) depth--;
                if (prev_tag != KJ_TAG_ARR_START) {
                    *out++ = '\n';
                    if (depth > 0) { memset(out, ' ', depth * 2u); out += depth * 2u; }
                }
                *out++ = ']'; prev_tag = tag; i++; break;
            case KJ_TAG_KEY:
            case KJ_TAG_STRING: {
                uint32_t off = (uint32_t)w;
                uint32_t len = (uint32_t)((w >> KJ_STR_LEN_SHIFT) & KJ_STR_LEN_MASK);
                bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
                bool clean = ((w & KJ_STR_CLEAN_BIT) != 0) && !verify_strings && !escape_slash;
                const char* s = (in_unesc ? doc->unesc_buf : doc->src_buf) + off;
                size_t need = clean ? (len + 64u) : (len * 6u + 64u);
                if (!kj_wbuf_ensure(b, &out, need)) return false;
                *out++ = '"';
                if (clean) { memcpy(out, s, len); out += len; }
                else { out = kj_emit_escaped_string(out, s, len, escape_slash); }
                *out++ = '"';
                if (tag == KJ_TAG_KEY) { *out++ = ':'; *out++ = ' '; }
                prev_tag = tag; i++; break;
            }
            case KJ_TAG_INT_INLINE: out = kj_write_i64(out, kj_decode_inline_int(w)); prev_tag = tag; i++; break;
            case KJ_TAG_INT64:      out = kj_write_i64(out, (int64_t)tape[i + 1]); prev_tag = tag; i += 2; break;
            case KJ_TAG_UINT64:     out = kj_write_u64(out, tape[i + 1]); prev_tag = tag; i += 2; break;
            case KJ_TAG_DOUBLE: {
                double dv; memcpy(&dv, &tape[i + 1], 8);
                out = kj_write_f64(out, dv);
                prev_tag = tag; i += 2; break;
            }
            case KJ_TAG_NULL:  memcpy(out, "null", 4); out += 4; prev_tag = tag; i++; break;
            case KJ_TAG_TRUE:  memcpy(out, "true", 4); out += 4; prev_tag = tag; i++; break;
            case KJ_TAG_FALSE: memcpy(out, "false", 5); out += 5; prev_tag = tag; i++; break;
            default: i++; break;
        }
    }
    b->len = (size_t)(out - b->data);
    return true;
}

/* ============================================================================
 * Zero-Malloc, 128-Byte-Aligned Parallel Stateless Tape Serializer
 * ============================================================================ */

#define KJ_PW_MAX_CHUNKS 16

typedef struct __attribute__((aligned(128))) kj_pw_slice {
    uint32_t  start_idx;
    uint32_t  end_idx;
    uint32_t  prev_tag;
    kj_wbuf_t buf;
    bool      used_pool_scratch;
    size_t    out_offset;
    bool      ok;
} kj_pw_slice_t;

typedef struct kj_pw_ctx {
    const kj_doc_t* doc;
    uint32_t        flags;
    uint32_t        num_slices;
    char*           final_out;
    kj_pw_slice_t   slices[KJ_PW_MAX_CHUNKS];
} kj_pw_ctx_t;

static void kj_pw_emit_worker(void* vctx, uint32_t wid, uint32_t nw) {
    kj_pw_ctx_t* ctx = (kj_pw_ctx_t*)vctx;
    kj_pw_slice_t* sl = &ctx->slices[wid];
    (void)nw;

    size_t est = (size_t)(sl->end_idx - sl->start_idx) * 24u + 4096u;
    if (ctx->doc->src_len > 0 && ctx->num_slices > 0) {
        size_t src_share = (ctx->doc->src_len / ctx->num_slices) * 2u + 8192u;
        if (src_share > est) est = src_share;
    }

    size_t cap = 0;
    char* scratch = kj_pool_get_scratch(wid, est, &cap);
    if (KJ_UNLIKELY(!scratch)) {
        sl->ok = false;
        return;
    }

    /* Try zero-malloc fixed write into pre-warmed 128B-aligned worker scratchpad! */
    sl->buf.data  = scratch;
    sl->buf.len   = 0;
    sl->buf.cap   = cap;
    sl->buf.fixed = true;
    sl->buf.oom   = false;
    sl->used_pool_scratch = true;

    if (kj_serialize_slice_minified(ctx->doc, sl->start_idx, sl->end_idx,
                                    sl->prev_tag, ctx->flags, &sl->buf)) {
        sl->ok = true;
        return;
    }

    /* Rare fallback if slice expanded >2x (e.g. extreme escaping): grow via dynamic buf */
    size_t dyn_cap = cap * 2u;
    sl->buf.data  = (char*)malloc(dyn_cap);
    sl->buf.len   = 0;
    sl->buf.cap   = sl->buf.data ? dyn_cap : 0;
    sl->buf.fixed = false;
    sl->buf.oom   = !sl->buf.data;
    sl->used_pool_scratch = false;
    if (!sl->buf.data) { sl->ok = false; return; }
    sl->ok = kj_serialize_slice_minified(ctx->doc, sl->start_idx, sl->end_idx,
                                         sl->prev_tag, ctx->flags, &sl->buf);
}

static void kj_pw_copy_worker(void* vctx, uint32_t wid, uint32_t nw) {
    kj_pw_ctx_t* ctx = (kj_pw_ctx_t*)vctx;
    kj_pw_slice_t* sl = &ctx->slices[wid];
    (void)nw;
    if (sl->buf.len > 0) {
        memcpy(ctx->final_out + sl->out_offset, sl->buf.data, sl->buf.len);
    }
}

static bool kj_write_parallel(const kj_doc_t* doc, uint32_t flags, uint32_t threads,
                              char* caller_buf, size_t caller_cap,
                              char** out_alloc, size_t* out_len, kj_err_t* out_err) {
    if (threads > KJ_PW_MAX_CHUNKS) threads = KJ_PW_MAX_CHUNKS;
    if (doc->checkpoint_cnt == 0 || threads < 2) {
        return false;
    }

    kj_pw_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.doc = doc;
    ctx.flags = flags;

    uint32_t num_slices = 0;
    uint32_t cur_start = 0;
    uint32_t cur_prev  = KJ_TAG_OBJ_START;
    uint32_t total_words = doc->tape_len;

    for (uint32_t k = 1; k < threads; k++) {
        uint32_t target = (uint32_t)(((uint64_t)total_words * k) / threads);
        uint32_t lo = 0, hi = doc->checkpoint_cnt;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if ((uint32_t)doc->checkpoints[mid] < target) lo = mid + 1;
            else hi = mid;
        }
        if (lo < doc->checkpoint_cnt) {
            uint64_t cp = doc->checkpoints[lo];
            uint32_t cp_idx = (uint32_t)cp;
            uint32_t cp_prev = (uint32_t)(cp >> 60);
            if (cp_idx > cur_start && cp_idx < total_words) {
                ctx.slices[num_slices].start_idx = cur_start;
                ctx.slices[num_slices].end_idx   = cp_idx;
                ctx.slices[num_slices].prev_tag  = cur_prev;
                num_slices++;
                cur_start = cp_idx;
                cur_prev  = cp_prev;
            }
        }
    }
    ctx.slices[num_slices].start_idx = cur_start;
    ctx.slices[num_slices].end_idx   = total_words;
    ctx.slices[num_slices].prev_tag  = cur_prev;
    num_slices++;

    if (num_slices < 2) return false;
    ctx.num_slices = num_slices;

    kj_pool_run(num_slices, kj_pw_emit_worker, &ctx);

    size_t total_bytes = 0;
    bool ok = true;
    for (uint32_t k = 0; k < num_slices; k++) {
        if (!ctx.slices[k].ok) ok = false;
        ctx.slices[k].out_offset = total_bytes;
        total_bytes += ctx.slices[k].buf.len;
    }

    if (!ok) {
        for (uint32_t k = 0; k < num_slices; k++)
            if (!ctx.slices[k].used_pool_scratch) free(ctx.slices[k].buf.data);
        *out_err = KJ_ERR_OOM;
        return true;
    }

    char* dst = NULL;
    if (caller_buf) {
        if (total_bytes + 1 > caller_cap) {
            for (uint32_t k = 0; k < num_slices; k++)
                if (!ctx.slices[k].used_pool_scratch) free(ctx.slices[k].buf.data);
            *out_err = KJ_ERR_BUFFER_TOO_SMALL;
            *out_len = total_bytes;
            return true;
        }
        dst = caller_buf;
    } else {
        dst = (char*)malloc(total_bytes + 1);
        if (!dst) {
            for (uint32_t k = 0; k < num_slices; k++)
                if (!ctx.slices[k].used_pool_scratch) free(ctx.slices[k].buf.data);
            *out_err = KJ_ERR_OOM;
            return true;
        }
    }

    ctx.final_out = dst;
    if (total_bytes < 160u * 1024u) {
        /* Very small output (< 160 KB): direct single-thread memcpy (~2us) avoids 2nd pool barrier */
        for (uint32_t k = 0; k < num_slices; k++) {
            if (ctx.slices[k].buf.len > 0) {
                memcpy(dst + ctx.slices[k].out_offset, ctx.slices[k].buf.data, ctx.slices[k].buf.len);
            }
        }
    } else {
        kj_pool_run(num_slices, kj_pw_copy_worker, &ctx);
    }
    dst[total_bytes] = '\0';

    for (uint32_t k = 0; k < num_slices; k++)
        if (!ctx.slices[k].used_pool_scratch) free(ctx.slices[k].buf.data);

    if (out_alloc) *out_alloc = dst;
    if (out_len) *out_len = total_bytes;
    *out_err = KJ_OK;
    return true;
}

/* Zero-Copy Parallel Streaming Sink Writer:
 * Serializes tape slices in parallel into 128B worker scratchpads, then streams
 * each slice directly to the user's sink(ctx, ptr, len) with ZERO final memcpy! */
bool kj_write_doc_parallel_sink(const kj_doc_t* doc, uint32_t flags, uint32_t threads,
                                kj_write_sink_fn sink, void* ctx, kj_err_t* out_err) {
    if (threads > KJ_PW_MAX_CHUNKS) threads = KJ_PW_MAX_CHUNKS;
    if (!doc || doc->checkpoint_cnt == 0 || threads < 2) return false;

    kj_pw_ctx_t pctx;
    memset(&pctx, 0, sizeof(pctx));
    pctx.doc = doc;
    pctx.flags = flags;

    uint32_t num_slices = 0;
    uint32_t cur_start = 0;
    uint32_t cur_prev  = KJ_TAG_OBJ_START;
    uint32_t total_words = doc->tape_len;

    for (uint32_t k = 1; k < threads; k++) {
        uint32_t target = (uint32_t)(((uint64_t)total_words * k) / threads);
        uint32_t lo = 0, hi = doc->checkpoint_cnt;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if ((uint32_t)doc->checkpoints[mid] < target) lo = mid + 1;
            else hi = mid;
        }
        if (lo < doc->checkpoint_cnt) {
            uint64_t cp = doc->checkpoints[lo];
            uint32_t cp_idx = (uint32_t)cp;
            uint32_t cp_prev = (uint32_t)(cp >> 60);
            if (cp_idx > cur_start && cp_idx < total_words) {
                pctx.slices[num_slices].start_idx = cur_start;
                pctx.slices[num_slices].end_idx   = cp_idx;
                pctx.slices[num_slices].prev_tag  = cur_prev;
                num_slices++;
                cur_start = cp_idx;
                cur_prev  = cp_prev;
            }
        }
    }
    pctx.slices[num_slices].start_idx = cur_start;
    pctx.slices[num_slices].end_idx   = total_words;
    pctx.slices[num_slices].prev_tag  = cur_prev;
    num_slices++;

    if (num_slices < 2) return false;
    pctx.num_slices = num_slices;

    kj_pool_run(num_slices, kj_pw_emit_worker, &pctx);

    kj_err_t err = KJ_OK;
    for (uint32_t k = 0; k < num_slices; k++) {
        if (!pctx.slices[k].ok) { err = KJ_ERR_OOM; break; }
        if (pctx.slices[k].buf.len > 0) {
            err = sink(ctx, pctx.slices[k].buf.data, pctx.slices[k].buf.len);
            if (err != KJ_OK) break;
        }
    }
    for (uint32_t k = 0; k < num_slices; k++) {
        if (!pctx.slices[k].used_pool_scratch) free(pctx.slices[k].buf.data);
    }
    *out_err = err;
    return true;
}

/* ============================================================================
 * Public Synchronous Write API
 * ============================================================================ */

char* kj_write(const kj_doc_t* doc, const kj_write_opts_t* opts,
               size_t* out_len, kj_result_t* out_res) {
    if (!doc || doc->tape_len == 0) {
        if (out_res) *out_res = (kj_result_t){ KJ_ERR_INVALID_ARG, 0, "empty doc" };
        return NULL;
    }
    uint32_t flags   = opts ? opts->flags : KJ_WRITE_DEFAULT;
    uint32_t threads = opts ? opts->threads : 0;
    size_t   thresh  = (opts && opts->parallel_threshold) ? opts->parallel_threshold : (48u * 1024u);

    bool pretty = (flags & KJ_WRITE_PRETTY) != 0;
    if (!pretty && !(flags & KJ_WRITE_SINGLE_THREADED)) {
        if (threads == 0) threads = kj_detect_pcores();
        size_t est_size = doc->src_len ? doc->src_len : ((size_t)doc->tape_len * 10u);
        if (threads > 1 && est_size >= thresh && doc->checkpoint_cnt >= 1) {
            char* alloc_out = NULL;
            size_t len = 0;
            kj_err_t err = KJ_OK;
            if (kj_write_parallel(doc, flags, threads, NULL, 0, &alloc_out, &len, &err)) {
                if (out_len) *out_len = len;
                if (out_res) *out_res = (kj_result_t){ err, len, err == KJ_OK ? NULL : "write error" };
                return (err == KJ_OK) ? alloc_out : NULL;
            }
        }
    }

    size_t est_cap = (doc->src_len > 0 ? doc->src_len + 256u : (size_t)doc->tape_len * 16u + 256u);
    if (pretty) est_cap *= 2u;
    kj_wbuf_t b = { (char*)malloc(est_cap), 0, est_cap, false, false };
    if (!b.data) {
        if (out_res) *out_res = (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
        return NULL;
    }

    bool ok = pretty
        ? kj_serialize_pretty(doc, flags, &b)
        : kj_serialize_slice_minified(doc, 0, doc->tape_len, KJ_TAG_OBJ_START, flags, &b);

    if (!ok) {
        free(b.data);
        if (out_res) *out_res = (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
        return NULL;
    }
    if (b.len >= b.cap) {
        if (!kj_wbuf_grow(&b, 1)) {
            free(b.data);
            if (out_res) *out_res = (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
            return NULL;
        }
    }
    b.data[b.len] = '\0';
    if (out_len) *out_len = b.len;
    if (out_res) *out_res = (kj_result_t){ KJ_OK, b.len, NULL };
    return b.data;
}

kj_err_t kj_write_to_buf(const kj_doc_t* doc, char* buf, size_t buf_cap,
                         const kj_write_opts_t* opts, size_t* out_len) {
    if (!doc || !buf || buf_cap < 16 || doc->tape_len == 0) return KJ_ERR_INVALID_ARG;

    uint32_t flags   = opts ? opts->flags : KJ_WRITE_DEFAULT;
    uint32_t threads = opts ? opts->threads : 0;
    size_t   thresh  = (opts && opts->parallel_threshold) ? opts->parallel_threshold : (48u * 1024u);
    bool pretty = (flags & KJ_WRITE_PRETTY) != 0;

    if (!pretty && !(flags & KJ_WRITE_SINGLE_THREADED)) {
        if (threads == 0) threads = kj_detect_pcores();
        size_t est_size = doc->src_len ? doc->src_len : ((size_t)doc->tape_len * 10u);
        if (threads > 1 && est_size >= thresh && doc->checkpoint_cnt >= 1) {
            size_t len = 0;
            kj_err_t err = KJ_OK;
            if (kj_write_parallel(doc, flags, threads, buf, buf_cap, NULL, &len, &err)) {
                if (out_len) *out_len = len;
                return err;
            }
        }
    }

    kj_wbuf_t b = { buf, 0, buf_cap, true, false };
    bool ok = pretty
        ? kj_serialize_pretty(doc, flags, &b)
        : kj_serialize_slice_minified(doc, 0, doc->tape_len, KJ_TAG_OBJ_START, flags, &b);
    if (!ok || b.len >= buf_cap) return KJ_ERR_BUFFER_TOO_SMALL;
    buf[b.len] = '\0';
    if (out_len) *out_len = b.len;
    return KJ_OK;
}
