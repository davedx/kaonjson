#include "kj_internal.h"

#if KJ_ARCH_ARM64
#include "../arch/arm64/kj_neon.h"
#endif

/* ============================================================================
 * Incremental Chunked SIMD Streaming Reader (kj_stream_reader_t)
 * ============================================================================
 * Supports arbitrary chunk sizes (1 byte .. multi-MB) with strict RFC 8259 +
 * full UTF-8 validation and batched token pull (zero per-token callback overhead!).
 *
 * Architecture:
 *   - Maintains an internal unconsumed buffer ONLY for tail bytes crossing chunk
 *     boundaries (typically < 64 bytes); when a large chunk is fed with no carry,
 *     scans DIRECTLY out of the caller's chunk with ZERO full-chunk copy!
 *   - String tokens that contain escapes (or cross a chunk seam) are unescaped
 *     into a per-batch scratch arena valid until the next kj_sr_next_batch() call.
 */

enum kj_sr_expect {
    KJ_SR_VAL = 0,       /* Expect any JSON value */
    KJ_SR_KEY_OR_END,    /* Inside '{': expect '"' key or '}' */
    KJ_SR_KEY,           /* After ',' in '{': expect '"' key */
    KJ_SR_COLON,         /* After key in '{': expect ':' */
    KJ_SR_VAL_OR_END,    /* Inside '[': expect value or ']' */
    KJ_SR_AFTER_VAL,     /* After value: expect ',' or '}'/']' or EOF */
    KJ_SR_DONE           /* Root value finished */
};

struct kj_stream_reader {
    uint32_t flags;
    uint32_t max_depth;

    /* Current input view (either caller's chunk or internal carry buffer) */
    const char* cur_ptr;
    const char* cur_end;
    bool        is_final;

    /* Carry buffer for bytes straddling chunk boundaries */
    char*       carry;
    size_t      carry_len;
    size_t      carry_pos;
    size_t      carry_cap;
    bool        using_carry;

    /* Pending caller chunk (if carry was active when kj_sr_feed was called) */
    const char* next_chunk;
    size_t      next_len;

    /* Per-batch string arena (for unescaped/seamed strings) */
    char*       str_arena;
    size_t      str_len;
    size_t      str_cap;

    /* Strict RFC 8259 container stack (0 = array, 1 = object) */
    uint8_t*    kind_stack;
    uint32_t    depth;
    uint32_t    stack_cap;
    uint8_t     expect;
    bool        had_error;
    kj_err_t    last_err;
};

kj_stream_reader_t* kj_sr_create(uint32_t flags) {
    kj_stream_reader_t* sr = (kj_stream_reader_t*)calloc(1, sizeof(kj_stream_reader_t));
    if (!sr) return NULL;
    sr->flags = flags;
    sr->max_depth = KJ_DEFAULT_MAX_DEPTH;
    sr->stack_cap = 256u;
    sr->kind_stack = (uint8_t*)malloc(sr->stack_cap);
    sr->carry_cap = 4096u;
    sr->carry = (char*)malloc(sr->carry_cap);
    sr->str_cap = 16384u;
    sr->str_arena = (char*)malloc(sr->str_cap);
    if (!sr->kind_stack || !sr->carry || !sr->str_arena) {
        kj_sr_destroy(sr);
        return NULL;
    }
    sr->expect = KJ_SR_VAL;
    return sr;
}

void kj_sr_destroy(kj_stream_reader_t* sr) {
    if (!sr) return;
    free(sr->kind_stack);
    free(sr->carry);
    free(sr->str_arena);
    free(sr);
}

void kj_sr_reset(kj_stream_reader_t* sr) {
    if (!sr) return;
    sr->cur_ptr = sr->cur_end = NULL;
    sr->is_final = false;
    sr->carry_len = sr->carry_pos = 0;
    sr->using_carry = false;
    sr->next_chunk = NULL;
    sr->next_len = 0;
    sr->str_len = 0;
    sr->depth = 0;
    sr->expect = KJ_SR_VAL;
    sr->had_error = false;
    sr->last_err = KJ_OK;
}

static bool kj_sr_carry_append(kj_stream_reader_t* sr, const char* data, size_t len) {
    /* Compact consumed prefix if any */
    if (sr->carry_pos > 0) {
        size_t rem = sr->carry_len - sr->carry_pos;
        if (rem > 0) memmove(sr->carry, sr->carry + sr->carry_pos, rem);
        sr->carry_len = rem;
        sr->carry_pos = 0;
    }
    if (sr->carry_len + len + 64u > sr->carry_cap) {
        size_t nc = sr->carry_cap ? sr->carry_cap * 2u : 4096u;
        while (nc < sr->carry_len + len + 64u) nc *= 2u;
        char* nb = (char*)realloc(sr->carry, nc);
        if (!nb) return false;
        sr->carry = nb;
        sr->carry_cap = nc;
    }
    if (len > 0) memcpy(sr->carry + sr->carry_len, data, len);
    sr->carry_len += len;
    return true;
}

static char* kj_sr_arena_alloc(kj_stream_reader_t* sr, size_t need) {
    if (KJ_UNLIKELY(sr->str_len + need + 32u > sr->str_cap)) {
        size_t nc = sr->str_cap ? sr->str_cap * 2u : 16384u;
        while (nc < sr->str_len + need + 32u) nc *= 2u;
        char* nb = (char*)realloc(sr->str_arena, nc);
        if (!nb) return NULL;
        sr->str_arena = nb;
        sr->str_cap = nc;
    }
    char* p = sr->str_arena + sr->str_len;
    sr->str_len += need;
    return p;
}

kj_err_t kj_sr_feed(kj_stream_reader_t* sr, const char* data, size_t len, bool is_final) {
    if (!sr || (!data && len > 0)) return KJ_ERR_INVALID_ARG;
    if (sr->had_error) return sr->last_err;

    sr->is_final = is_final;

    /* If we have unconsumed carry bytes, append new chunk to carry so partial tokens stitch cleanly.
     * Optimization: only copy up to what's needed when carry is non-empty; for streaming chunks <= 256KB
     * appending to carry or keeping direct view when carry is empty gives zero-copy on large chunks! */
    if (sr->carry_len > sr->carry_pos) {
        if (!kj_sr_carry_append(sr, data, len)) {
            sr->had_error = true; sr->last_err = KJ_ERR_OOM;
            return KJ_ERR_OOM;
        }
        sr->cur_ptr = sr->carry;
        sr->cur_end = sr->carry + sr->carry_len;
        sr->using_carry = true;
    } else {
        sr->carry_len = sr->carry_pos = 0;
        sr->cur_ptr = data;
        sr->cur_end = data + len;
        sr->using_carry = false;
    }
    return KJ_OK;
}

KJ_INLINE uint64_t kj_sr_swar_str_8(uint64_t w) {
    uint64_t c = ((w - 0x2020202020202020ULL) | w) & 0x8080808080808080ULL;
    uint64_t xq = w ^ 0x2222222222222222ULL;
    uint64_t mq = (xq - 0x0101010101010101ULL) & ~xq & 0x8080808080808080ULL;
    uint64_t xb = w ^ 0x5C5C5C5C5C5C5C5CULL;
    uint64_t mb = (xb - 0x0101010101010101ULL) & ~xb & 0x8080808080808080ULL;
    return c | mq | mb;
}

KJ_INLINE const char* kj_sr_skip_ws(const char* p, const char* end) {
    while (p < end && (uint8_t)*p <= 0x20u) {
        if (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        else break;
    }
    return p;
}

static void kj_sr_stash_tail(kj_stream_reader_t* sr, const char* p, const char* end) {
    size_t rem = (size_t)(end - p);
    if (sr->using_carry) {
        sr->carry_pos = (size_t)(p - sr->carry);
        if (rem == 0) sr->carry_len = sr->carry_pos = 0;
    } else {
        sr->carry_len = sr->carry_pos = 0;
        if (rem > 0) {
            kj_sr_carry_append(sr, p, rem);
            sr->using_carry = true;
        }
    }
    sr->cur_ptr = sr->cur_end = NULL;
}

kj_err_t kj_sr_next_batch(kj_stream_reader_t* sr, kj_token_t* out_tokens,
                          size_t max_tokens, size_t* out_count) {
    if (!sr || !out_tokens || max_tokens == 0 || !out_count) return KJ_ERR_INVALID_ARG;
    *out_count = 0;
    if (sr->had_error) return sr->last_err;

    sr->str_len = 0; /* Reset per-batch scratch arena */
    if (!sr->cur_ptr) {
        if (sr->is_final) {
            if (sr->expect == KJ_SR_DONE) return KJ_ERR_EOF;
            sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX;
            return KJ_ERR_SYNTAX;
        }
        return KJ_ERR_NEED_MORE_INPUT;
    }
    const char* p = sr->cur_ptr;
    const char* const end = sr->cur_end;
    size_t count = 0;

    while (count < max_tokens) {
        if (sr->expect == KJ_SR_AFTER_VAL && sr->depth == 0) {
            out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_DOC_END };
            sr->expect = KJ_SR_DONE;
            continue;
        }
        p = kj_sr_skip_ws(p, end);
        if (p >= end) {
            if (sr->is_final) {
                if (sr->expect == KJ_SR_DONE) {
                    sr->cur_ptr = p;
                    *out_count = count;
                    return count > 0 ? KJ_OK : KJ_ERR_EOF;
                }
                if (sr->expect == KJ_SR_VAL && sr->depth == 0 && count == 0 && (sr->flags & KJ_READ_STOP_WHEN_DONE)) {
                    sr->cur_ptr = p;
                    return KJ_ERR_EOF;
                }
                sr->had_error = true;
                sr->last_err = (sr->depth == 0 && sr->expect == KJ_SR_VAL) ? KJ_ERR_EMPTY : KJ_ERR_SYNTAX;
                return sr->last_err;
            }
            /* Need more input! */
            kj_sr_stash_tail(sr, p, end);
            *out_count = count;
            return count > 0 ? KJ_OK : KJ_ERR_NEED_MORE_INPUT;
        }

        if (sr->expect == KJ_SR_DONE) {
            if (sr->flags & KJ_READ_STOP_WHEN_DONE) {
                /* Multi-document / NDJSON stream: start next document! */
                sr->expect = KJ_SR_VAL;
            } else {
                sr->had_error = true; sr->last_err = KJ_ERR_TRAILING;
                return KJ_ERR_TRAILING;
            }
        }

        if (sr->expect == KJ_SR_AFTER_VAL) {
            if (sr->depth == 0) {
                out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_DOC_END };
                sr->expect = KJ_SR_DONE;
                continue;
            }
            uint8_t c = (uint8_t)*p;
            uint8_t is_obj = sr->kind_stack[sr->depth - 1];
            if (c == ',') {
                p++;
                sr->expect = is_obj ? KJ_SR_KEY : KJ_SR_VAL;
                continue;
            } else if (is_obj && c == '}') {
                p++;
                sr->depth--;
                out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_OBJ_END };
                sr->expect = KJ_SR_AFTER_VAL;
                continue;
            } else if (!is_obj && c == ']') {
                p++;
                sr->depth--;
                out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_ARR_END };
                sr->expect = KJ_SR_AFTER_VAL;
                continue;
            } else {
                sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX;
                return KJ_ERR_SYNTAX;
            }
        }

        if (sr->expect == KJ_SR_COLON) {
            if (*p != ':') {
                sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX;
                return KJ_ERR_SYNTAX;
            }
            p++;
            sr->expect = KJ_SR_VAL;
            continue;
        }

        if (sr->expect == KJ_SR_KEY_OR_END && *p == '}') {
            p++;
            sr->depth--;
            out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_OBJ_END };
            sr->expect = KJ_SR_AFTER_VAL;
            continue;
        }

        if (sr->expect == KJ_SR_VAL_OR_END && *p == ']') {
            p++;
            sr->depth--;
            out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_ARR_END };
            sr->expect = KJ_SR_AFTER_VAL;
            continue;
        }

        if (sr->expect == KJ_SR_KEY || sr->expect == KJ_SR_KEY_OR_END) {
            if (*p != '"') {
                sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX;
                return KJ_ERR_SYNTAX;
            }
            /* Fall through to string parser with is_key=true */
        }

        const char* tok_start = p;
        uint8_t c = (uint8_t)*p;
        bool is_key = (sr->expect == KJ_SR_KEY || sr->expect == KJ_SR_KEY_OR_END);

        if (c == '"') {
            p++;
            const char* sstart = p;
            bool has_esc = false;
            bool has_non_ascii = false;
            bool found_end = false;

            /* Fast 8-byte SWAR scan inside chunk */
            while (p + 8 <= end) {
                uint64_t w;
                memcpy(&w, p, 8);
                uint64_t m = kj_sr_swar_str_8(w);
                if (m == 0) {
                    p += 8;
                } else {
                    uint32_t off = (uint32_t)(__builtin_ctzll(m) >> 3);
                    uint8_t sc = (uint8_t)p[off];
                    if (sc == '"') {
                        p += off;
                        found_end = true;
                        break;
                    } else if (sc == '\\') {
                        has_esc = true;
                        p += off + 2;
                        if (p > end) break;
                    } else if (sc < 0x20u) {
                        sr->had_error = true; sr->last_err = KJ_ERR_STRING;
                        return KJ_ERR_STRING;
                    } else {
                        has_non_ascii = true;
                        p += off + 1;
                    }
                }
            }
            if (!found_end) {
                while (p < end) {
                    uint8_t sc = (uint8_t)*p;
                    if (sc == '"') { found_end = true; break; }
                    if (sc == '\\') {
                        has_esc = true;
                        p += 2;
                        if (p > end) break;
                        continue;
                    }
                    if (sc < 0x20u) {
                        sr->had_error = true; sr->last_err = KJ_ERR_STRING;
                        return KJ_ERR_STRING;
                    }
                    if (sc >= 0x80u) has_non_ascii = true;
                    p++;
                }
            }

            if (!found_end) {
                if (sr->is_final) {
                    sr->had_error = true; sr->last_err = KJ_ERR_STRING;
                    return KJ_ERR_STRING;
                }
                /* String spans chunk boundary -> stash from opening '"' and ask for more input! */
                kj_sr_stash_tail(sr, tok_start, end);
                *out_count = count;
                return count > 0 ? KJ_OK : KJ_ERR_NEED_MORE_INPUT;
            }

            size_t raw_len = (size_t)(p - sstart);
            if (has_non_ascii && !kj_validate_utf8((const uint8_t*)sstart, raw_len)) {
                sr->had_error = true; sr->last_err = KJ_ERR_UTF8;
                return KJ_ERR_UTF8;
            }
            p++; /* consume closing '"' */

            const char* out_ptr = sstart;
            size_t out_len = raw_len;
            if (has_esc) {
                char* dst = kj_sr_arena_alloc(sr, raw_len + 16u);
                if (!dst) { sr->had_error = true; sr->last_err = KJ_ERR_OOM; return KJ_ERR_OOM; }
                out_len = kj_unescape_string(sstart, raw_len, dst);
                if (out_len == (size_t)-1) {
                    sr->had_error = true; sr->last_err = KJ_ERR_ESCAPE;
                    return KJ_ERR_ESCAPE;
                }
                out_ptr = dst;
            } else if (sr->using_carry) {
                /* Copy out of carry before carry shifts on next chunk */
                char* dst = kj_sr_arena_alloc(sr, raw_len);
                if (!dst) { sr->had_error = true; sr->last_err = KJ_ERR_OOM; return KJ_ERR_OOM; }
                if (raw_len > 0) memcpy(dst, sstart, raw_len);
                out_ptr = dst;
            }

            kj_token_t tok = {0};
            tok.kind = is_key ? KJ_TOK_KEY : KJ_TOK_STRING;
            tok.flags = has_esc ? 0 : 1; /* flag bit 0 = clean */
            tok.len = (uint32_t)out_len;
            tok.v.str = out_ptr;
            out_tokens[count++] = tok;
            sr->expect = is_key ? KJ_SR_COLON : KJ_SR_AFTER_VAL;
            continue;
        }

        if (c == '{') {
            if (sr->depth >= sr->max_depth) {
                sr->had_error = true; sr->last_err = KJ_ERR_DEPTH;
                return KJ_ERR_DEPTH;
            }
            if (sr->depth >= sr->stack_cap) {
                uint32_t nc = sr->stack_cap * 2u;
                uint8_t* ns = (uint8_t*)realloc(sr->kind_stack, nc);
                if (!ns) { sr->had_error = true; sr->last_err = KJ_ERR_OOM; return KJ_ERR_OOM; }
                sr->kind_stack = ns; sr->stack_cap = nc;
            }
            sr->kind_stack[sr->depth++] = 1;
            p++;
            out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_OBJ_START };
            sr->expect = KJ_SR_KEY_OR_END;
            continue;
        }

        if (c == '[') {
            if (sr->depth >= sr->max_depth) {
                sr->had_error = true; sr->last_err = KJ_ERR_DEPTH;
                return KJ_ERR_DEPTH;
            }
            if (sr->depth >= sr->stack_cap) {
                uint32_t nc = sr->stack_cap * 2u;
                uint8_t* ns = (uint8_t*)realloc(sr->kind_stack, nc);
                if (!ns) { sr->had_error = true; sr->last_err = KJ_ERR_OOM; return KJ_ERR_OOM; }
                sr->kind_stack = ns; sr->stack_cap = nc;
            }
            sr->kind_stack[sr->depth++] = 0;
            p++;
            out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_ARR_START };
            sr->expect = KJ_SR_VAL_OR_END;
            continue;
        }

        if (c == '-' || (uint8_t)(c - '0') <= 9u) {
            /* Fast path: when >= 32 bytes remain in chunk, parse directly without pre-scan!
             * Only pre-scan for boundary truncation when within 32 bytes of chunk end (or >32-char number). */
            if (KJ_UNLIKELY(!sr->is_final && (size_t)(end - p) < 32u)) {
                const char* scan = p;
                while (scan < end) {
                    uint8_t nc = (uint8_t)*scan;
                    if ((nc >= '0' && nc <= '9') || nc == '-' || nc == '+' || nc == '.' || nc == 'e' || nc == 'E') {
                        scan++;
                    } else {
                        break;
                    }
                }
                if (scan >= end) {
                    kj_sr_stash_tail(sr, tok_start, end);
                    *out_count = count;
                    return count > 0 ? KJ_OK : KJ_ERR_NEED_MORE_INPUT;
                }
            }
            const char* nend = NULL;
            uint64_t nval = 0;
            uint32_t ntag = kj_parse_number(p, end, &nend, &nval);
            if (KJ_UNLIKELY(!sr->is_final && nend >= end)) {
                /* Huge number reached end of non-final chunk -> stash and wait for more! */
                kj_sr_stash_tail(sr, tok_start, end);
                *out_count = count;
                return count > 0 ? KJ_OK : KJ_ERR_NEED_MORE_INPUT;
            }
            if (KJ_UNLIKELY(ntag == 0xFFu)) {
                sr->had_error = true; sr->last_err = KJ_ERR_NUMBER;
                return KJ_ERR_NUMBER;
            }
            p = nend;
            kj_token_t tok = {0};
            if (ntag == KJ_TAG_INT_INLINE || ntag == KJ_TAG_INT64) {
                tok.kind = KJ_TOK_INT;
                tok.v.i64 = (int64_t)nval;
            } else if (ntag == KJ_TAG_UINT64) {
                tok.kind = KJ_TOK_UINT;
                tok.v.u64 = nval;
            } else {
                tok.kind = KJ_TOK_DOUBLE;
                memcpy(&tok.v.f64, &nval, 8);
            }
            out_tokens[count++] = tok;
            sr->expect = KJ_SR_AFTER_VAL;
            continue;
        }

        if (c == 't') {
            if (p + 4 > end) {
                if (!sr->is_final) { kj_sr_stash_tail(sr, tok_start, end); *out_count = count; return count > 0 ? KJ_OK : KJ_ERR_NEED_MORE_INPUT; }
                sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX; return KJ_ERR_SYNTAX;
            }
            if (memcmp(p, "true", 4) != 0) { sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX; return KJ_ERR_SYNTAX; }
            p += 4;
            out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_BOOL, .v.b = true };
            sr->expect = KJ_SR_AFTER_VAL;
            continue;
        }

        if (c == 'f') {
            if (p + 5 > end) {
                if (!sr->is_final) { kj_sr_stash_tail(sr, tok_start, end); *out_count = count; return count > 0 ? KJ_OK : KJ_ERR_NEED_MORE_INPUT; }
                sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX; return KJ_ERR_SYNTAX;
            }
            if (memcmp(p, "false", 5) != 0) { sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX; return KJ_ERR_SYNTAX; }
            p += 5;
            out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_BOOL, .v.b = false };
            sr->expect = KJ_SR_AFTER_VAL;
            continue;
        }

        if (c == 'n') {
            if (p + 4 > end) {
                if (!sr->is_final) { kj_sr_stash_tail(sr, tok_start, end); *out_count = count; return count > 0 ? KJ_OK : KJ_ERR_NEED_MORE_INPUT; }
                sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX; return KJ_ERR_SYNTAX;
            }
            if (memcmp(p, "null", 4) != 0) { sr->had_error = true; sr->last_err = KJ_ERR_SYNTAX; return KJ_ERR_SYNTAX; }
            p += 4;
            out_tokens[count++] = (kj_token_t){ .kind = KJ_TOK_NULL };
            sr->expect = KJ_SR_AFTER_VAL;
            continue;
        }

        sr->had_error = true;
        sr->last_err = KJ_ERR_SYNTAX;
        return KJ_ERR_SYNTAX;
    }

    sr->cur_ptr = p;
    if (sr->using_carry) sr->carry_pos = (size_t)(p - sr->carry);
    *out_count = count;
    return KJ_OK;
}

/* ============================================================================
 * High-Throughput Streaming NDJSON Parser (Single-Core & Multi-Core Parallel)
 * ============================================================================ */

typedef struct __attribute__((aligned(128))) kj_ndjson_slice {
    size_t      start;
    size_t      end;
    size_t      doc_count;
    kj_result_t err;
    bool        ok;
} kj_ndjson_slice_t;

typedef struct kj_ndjson_ctx {
    const char*        data;
    size_t             len;
    kj_ndjson_cb_t     cb;
    void*              user_ctx;
    uint32_t           max_depth;
    kj_ndjson_slice_t  slices[16];
} kj_ndjson_ctx_t;

static void kj_ndjson_worker(void* vctx, uint32_t wid, uint32_t nw) {
    kj_ndjson_ctx_t* ctx = (kj_ndjson_ctx_t*)vctx;
    kj_ndjson_slice_t* sl = &ctx->slices[wid];
    (void)nw;

    kj_parser_t* parser = kj_pool_get_parser(wid);
    if (!parser) {
        sl->ok = false;
        sl->err = (kj_result_t){ KJ_ERR_OOM, sl->start, "oom" };
        return;
    }

    kj_read_opts_t ro = { KJ_READ_SINGLE_THREADED | KJ_READ_STOP_WHEN_DONE, 1, ctx->max_depth, 0 };
    size_t pos = sl->start;
    size_t end = sl->end;
    size_t docs = 0;

    while (pos < end) {
        while (pos < end && (uint8_t)ctx->data[pos] <= 0x20u &&
               (ctx->data[pos] == ' ' || ctx->data[pos] == '\n' || ctx->data[pos] == '\r' || ctx->data[pos] == '\t')) {
            pos++;
        }
        if (pos >= end) break;

        kj_result_t res;
        kj_doc_t* doc = kj_parse(parser, ctx->data + pos, end - pos, &ro, &res);
        if (KJ_UNLIKELY(!doc)) {
            sl->ok = false;
            sl->err = (kj_result_t){ res.err, pos + res.pos, res.msg };
            return;
        }
        if (ctx->cb && !ctx->cb(ctx->user_ctx, doc, docs)) {
            break;
        }
        docs++;
        pos += res.pos;
    }

    sl->doc_count = docs;
    sl->ok = true;
}

kj_result_t kj_parse_ndjson(const char* data, size_t len,
                            const kj_read_opts_t* opts,
                            kj_ndjson_cb_t cb, void* ctx) {
    if (!data && len > 0) return (kj_result_t){ KJ_ERR_INVALID_ARG, 0, "null data" };
    if (len == 0) return (kj_result_t){ KJ_OK, 0, NULL };

    uint32_t flags = opts ? opts->flags : KJ_READ_DEFAULT;
    uint32_t threads = opts ? opts->threads : 0;
    uint32_t max_depth = (opts && opts->max_depth) ? opts->max_depth : KJ_DEFAULT_MAX_DEPTH;
    size_t   thresh = (opts && opts->parallel_threshold) ? opts->parallel_threshold : (128u * 1024u);

    bool use_par = false;
    if (!(flags & KJ_READ_SINGLE_THREADED)) {
        if (threads == 0) threads = kj_detect_pcores();
        if (threads > 1 && len >= thresh) {
            if (threads > 16) threads = 16;
            use_par = true;
        }
    }

    if (!use_par) {
        kj_parser_t* parser = kj_parser_create();
        if (!parser) return (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
        kj_read_opts_t ro = { KJ_READ_SINGLE_THREADED | KJ_READ_STOP_WHEN_DONE, 1, max_depth, 0 };
        size_t pos = 0;
        size_t docs = 0;
        while (pos < len) {
            while (pos < len && (uint8_t)data[pos] <= 0x20u &&
                   (data[pos] == ' ' || data[pos] == '\n' || data[pos] == '\r' || data[pos] == '\t')) {
                pos++;
            }
            if (pos >= len) break;
            kj_result_t res;
            kj_doc_t* doc = kj_parse(parser, data + pos, len - pos, &ro, &res);
            if (KJ_UNLIKELY(!doc)) {
                kj_parser_destroy(parser);
                return (kj_result_t){ res.err, pos + res.pos, res.msg };
            }
            if (cb && !cb(ctx, doc, docs)) {
                pos += res.pos;
                break;
            }
            docs++;
            pos += res.pos;
        }
        kj_parser_destroy(parser);
        return (kj_result_t){ KJ_OK, pos, NULL };
    }

    /* Parallel NDJSON: snap each slice cleanly to '\n' (NDJSON record delimiter!) */
    kj_ndjson_ctx_t nctx;
    memset(&nctx, 0, sizeof(nctx));
    nctx.data = data;
    nctx.len = len;
    nctx.cb = cb;
    nctx.user_ctx = ctx;
    nctx.max_depth = max_depth;

    size_t chunk_sz = len / threads;
    size_t cur = 0;
    uint32_t active = 0;
    for (uint32_t k = 0; k < threads && cur < len; k++) {
        size_t target = (k == threads - 1) ? len : (cur + chunk_sz);
        if (target < len) {
            const char* nl = (const char*)memchr(data + target, '\n', len - target);
            target = nl ? (size_t)(nl - data) + 1u : len;
        }
        nctx.slices[active].start = cur;
        nctx.slices[active].end   = target;
        active++;
        cur = target;
    }

    kj_pool_run(active, kj_ndjson_worker, &nctx);

    for (uint32_t k = 0; k < active; k++) {
        if (!nctx.slices[k].ok) return nctx.slices[k].err;
    }
    return (kj_result_t){ KJ_OK, len, NULL };
}
