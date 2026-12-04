#include "kj_internal.h"

#if KJ_ARCH_ARM64
#include "../arch/arm64/kj_neon.h"
#endif

/* ============================================================================
 * Buffered SIMD Streaming Writer (kj_stream_writer_t)
 * ============================================================================
 * Staging buffer layout: [0 .. flush_limit .. buf_cap] with 128B SIMD guard tail.
 * Flushes to user sink ONLY when buffer fills -> zero per-token I/O overhead!
 */

struct kj_stream_writer {
    kj_write_sink_fn sink;
    void*            ctx;
    uint32_t         flags;

    char*            buf;
    size_t           cap;
    size_t           flush_limit;
    char*            out;

    uint32_t         prev_tag;
    kj_err_t         err;
};

kj_stream_writer_t* kj_sw_create(kj_write_sink_fn sink, void* ctx,
                                 size_t buf_size, uint32_t flags) {
    if (!sink) return NULL;
    if (buf_size < 4096u) buf_size = 65536u;
    kj_stream_writer_t* sw = (kj_stream_writer_t*)calloc(1, sizeof(kj_stream_writer_t));
    if (!sw) return NULL;
    sw->buf = (char*)malloc(buf_size + 256u);
    if (!sw->buf) { free(sw); return NULL; }
    sw->sink        = sink;
    sw->ctx         = ctx;
    sw->flags       = flags;
    sw->cap         = buf_size + 256u;
    sw->flush_limit = buf_size;
    sw->out         = sw->buf;
    sw->prev_tag    = KJ_TAG_OBJ_START;
    sw->err         = KJ_OK;
    return sw;
}

void kj_sw_destroy(kj_stream_writer_t* sw) {
    if (!sw) return;
    free(sw->buf);
    free(sw);
}

void kj_sw_reset(kj_stream_writer_t* sw) {
    if (!sw) return;
    sw->out      = sw->buf;
    sw->prev_tag = KJ_TAG_OBJ_START;
    sw->err      = KJ_OK;
}

kj_err_t kj_sw_flush(kj_stream_writer_t* sw) {
    if (!sw) return KJ_ERR_INVALID_ARG;
    if (sw->err != KJ_OK) return sw->err;
    size_t n = (size_t)(sw->out - sw->buf);
    if (n > 0) {
        kj_err_t e = sw->sink(sw->ctx, sw->buf, n);
        sw->out = sw->buf;
        if (e != KJ_OK) { sw->err = e; return e; }
    }
    return KJ_OK;
}

static KJ_NOINLINE kj_err_t kj_sw_flush_and_ensure(kj_stream_writer_t* sw, size_t need) {
    kj_err_t e = kj_sw_flush(sw);
    if (e != KJ_OK) return e;
    if (need + 256u > sw->cap) {
        size_t ncap = need + 4096u;
        char* nb = (char*)realloc(sw->buf, ncap);
        if (!nb) { sw->err = KJ_ERR_OOM; return KJ_ERR_OOM; }
        sw->buf = nb;
        sw->out = nb;
        sw->cap = ncap;
        sw->flush_limit = ncap - 256u;
    }
    return KJ_OK;
}

KJ_INLINE kj_err_t kj_sw_ensure(kj_stream_writer_t* sw, size_t need) {
    if (KJ_LIKELY((size_t)(sw->out - sw->buf) + need < sw->flush_limit)) return KJ_OK;
    return kj_sw_flush_and_ensure(sw, need);
}

KJ_INLINE void kj_sw_maybe_comma(kj_stream_writer_t* sw, uint32_t curr_tag) {
    if (((KJ_PREV_NEEDS_COMMA_MASK >> sw->prev_tag) & (KJ_CURR_ACCEPTS_COMMA_MASK >> curr_tag) & 1u) != 0) {
        *sw->out++ = ',';
    }
}

kj_err_t kj_sw_obj_begin(kj_stream_writer_t* sw) {
    kj_err_t e = kj_sw_ensure(sw, 4u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_OBJ_START);
    *sw->out++ = '{';
    sw->prev_tag = KJ_TAG_OBJ_START;
    return KJ_OK;
}

kj_err_t kj_sw_obj_end(kj_stream_writer_t* sw) {
    kj_err_t e = kj_sw_ensure(sw, 4u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    *sw->out++ = '}';
    sw->prev_tag = KJ_TAG_OBJ_END;
    return KJ_OK;
}

kj_err_t kj_sw_arr_begin(kj_stream_writer_t* sw) {
    kj_err_t e = kj_sw_ensure(sw, 4u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_ARR_START);
    *sw->out++ = '[';
    sw->prev_tag = KJ_TAG_ARR_START;
    return KJ_OK;
}

kj_err_t kj_sw_arr_end(kj_stream_writer_t* sw) {
    kj_err_t e = kj_sw_ensure(sw, 4u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    *sw->out++ = ']';
    sw->prev_tag = KJ_TAG_ARR_END;
    return KJ_OK;
}

kj_err_t kj_sw_key(kj_stream_writer_t* sw, const char* key, size_t len) {
    kj_err_t e = kj_sw_ensure(sw, len * 6u + 16u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_KEY);
    *sw->out++ = '"';
    sw->out = kj_emit_escaped_string(sw->out, key, len, (sw->flags & KJ_WRITE_ESCAPE_SLASH) != 0);
    sw->out[0] = '"';
    sw->out[1] = ':';
    sw->out += 2;
    sw->prev_tag = KJ_TAG_KEY;
    return KJ_OK;
}

kj_err_t kj_sw_str(kj_stream_writer_t* sw, const char* str, size_t len) {
    kj_err_t e = kj_sw_ensure(sw, len * 6u + 16u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_STRING);
    *sw->out++ = '"';
    sw->out = kj_emit_escaped_string(sw->out, str, len, (sw->flags & KJ_WRITE_ESCAPE_SLASH) != 0);
    *sw->out++ = '"';
    sw->prev_tag = KJ_TAG_STRING;
    return KJ_OK;
}

kj_err_t kj_sw_str_clean(kj_stream_writer_t* sw, const char* str, size_t len) {
    kj_err_t e = kj_sw_ensure(sw, len + 16u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_STRING);
    *sw->out++ = '"';
    memcpy(sw->out, str, len);
    sw->out += len;
    *sw->out++ = '"';
    sw->prev_tag = KJ_TAG_STRING;
    return KJ_OK;
}

kj_err_t kj_sw_i64(kj_stream_writer_t* sw, int64_t val) {
    kj_err_t e = kj_sw_ensure(sw, 32u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_INT_INLINE);
    sw->out = kj_write_i64(sw->out, val);
    sw->prev_tag = KJ_TAG_INT_INLINE;
    return KJ_OK;
}

kj_err_t kj_sw_u64(kj_stream_writer_t* sw, uint64_t val) {
    kj_err_t e = kj_sw_ensure(sw, 32u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_UINT64);
    sw->out = kj_write_u64(sw->out, val);
    sw->prev_tag = KJ_TAG_UINT64;
    return KJ_OK;
}

kj_err_t kj_sw_f64(kj_stream_writer_t* sw, double val) {
    kj_err_t e = kj_sw_ensure(sw, 40u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_DOUBLE);
    sw->out = kj_write_f64(sw->out, val);
    sw->prev_tag = KJ_TAG_DOUBLE;
    return KJ_OK;
}

kj_err_t kj_sw_bool(kj_stream_writer_t* sw, bool val) {
    kj_err_t e = kj_sw_ensure(sw, 8u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, val ? KJ_TAG_TRUE : KJ_TAG_FALSE);
    if (val) { memcpy(sw->out, "true", 4); sw->out += 4; sw->prev_tag = KJ_TAG_TRUE; }
    else     { memcpy(sw->out, "false", 5); sw->out += 5; sw->prev_tag = KJ_TAG_FALSE; }
    return KJ_OK;
}

kj_err_t kj_sw_null(kj_stream_writer_t* sw) {
    kj_err_t e = kj_sw_ensure(sw, 8u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_NULL);
    memcpy(sw->out, "null", 4);
    sw->out += 4;
    sw->prev_tag = KJ_TAG_NULL;
    return KJ_OK;
}

/* Vectorized batch numeric array streaming writers */
kj_err_t kj_sw_f64_array(kj_stream_writer_t* sw, const double* vals, size_t count) {
    kj_err_t e = kj_sw_ensure(sw, 8u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_ARR_START);
    *sw->out++ = '[';
    char* out = sw->out;
    char* lim = sw->buf + sw->flush_limit - 64u;
    for (size_t i = 0; i < count; i++) {
        if (KJ_UNLIKELY(out >= lim)) {
            sw->out = out;
            e = kj_sw_flush(sw);
            if (e != KJ_OK) return e;
            out = sw->out;
        }
        if (i > 0) *out++ = ',';
        out = kj_write_f64(out, vals[i]);
    }
    *out++ = ']';
    sw->out = out;
    sw->prev_tag = KJ_TAG_ARR_END;
    return KJ_OK;
}

kj_err_t kj_sw_i64_array(kj_stream_writer_t* sw, const int64_t* vals, size_t count) {
    kj_err_t e = kj_sw_ensure(sw, 8u);
    if (KJ_UNLIKELY(e != KJ_OK)) return e;
    kj_sw_maybe_comma(sw, KJ_TAG_ARR_START);
    *sw->out++ = '[';
    char* out = sw->out;
    char* lim = sw->buf + sw->flush_limit - 64u;
    for (size_t i = 0; i < count; i++) {
        if (KJ_UNLIKELY(out >= lim)) {
            sw->out = out;
            e = kj_sw_flush(sw);
            if (e != KJ_OK) return e;
            out = sw->out;
        }
        if (i > 0) *out++ = ',';
        out = kj_write_i64(out, vals[i]);
    }
    *out++ = ']';
    sw->out = out;
    sw->prev_tag = KJ_TAG_ARR_END;
    return KJ_OK;
}

/* Stream an entire kj_doc_t directly to sink with bounded memory (zero full-doc output alloc!) */
kj_err_t kj_sw_write_doc(kj_stream_writer_t* sw, const kj_doc_t* doc) {
    if (!sw || !doc || doc->tape_len == 0) return KJ_ERR_INVALID_ARG;

    /* Zero-Copy Parallel Sink Fast Path for root-level doc streaming on Apple Silicon! */
    if (!(sw->flags & KJ_WRITE_SINGLE_THREADED) && !(sw->flags & KJ_WRITE_PRETTY) &&
        sw->prev_tag == KJ_TAG_OBJ_START && doc->checkpoint_cnt >= 1) {
        size_t est = doc->src_len ? doc->src_len : ((size_t)doc->tape_len * 10u);
        uint32_t threads = kj_detect_pcores();
        if (threads > 1 && est >= 48u * 1024u) {
            kj_err_t fe = kj_sw_flush(sw);
            if (fe != KJ_OK) return fe;
            kj_err_t pe = KJ_OK;
            if (kj_write_doc_parallel_sink(doc, sw->flags, threads, sw->sink, sw->ctx, &pe)) {
                sw->prev_tag = KJ_TAG_OBJ_END;
                return pe;
            }
        }
    }

    const uint64_t* const tape = doc->tape;
    const uint32_t end_idx = doc->tape_len;
    const char* const src_buf = doc->src_buf;
    const char* const src_end = src_buf + doc->src_len;
    (void)src_end;
    const char* const unesc_buf = doc->unesc_buf;
    const bool verify_strings = (sw->flags & KJ_WRITE_VERIFY_STRINGS) != 0;
    const bool escape_slash   = (sw->flags & KJ_WRITE_ESCAPE_SLASH) != 0;

    char* out = sw->out;
    char* lim = sw->buf + sw->flush_limit - 128u;
    uint32_t prev_tag = sw->prev_tag;

    uint32_t i = 0;
    while (i < end_idx) {
        if (KJ_UNLIKELY(out >= lim)) {
            sw->out = out;
            kj_err_t e = kj_sw_flush(sw);
            if (e != KJ_OK) return e;
            out = sw->out;
        }

        uint64_t w = tape[i];
        uint32_t tag = kj_tape_tag(w);

        if (((KJ_PREV_NEEDS_COMMA_MASK >> prev_tag) & (KJ_CURR_ACCEPTS_COMMA_MASK >> tag) & 1u) != 0) {
            *out++ = ',';
        }

        switch (tag) {
            case KJ_TAG_KEY:
            case KJ_TAG_STRING: {
                uint32_t off = (uint32_t)w;
                uint32_t len = (uint32_t)((w >> KJ_STR_LEN_SHIFT) & KJ_STR_LEN_MASK);
                bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
                bool clean = ((w & KJ_STR_CLEAN_BIT) != 0) && !verify_strings && !escape_slash;
                const char* s = (in_unesc ? unesc_buf : src_buf) + off;
                size_t need = clean ? (len + 16u) : (len * 6u + 16u);
                if (KJ_UNLIKELY((size_t)(out - sw->buf) + need >= sw->flush_limit)) {
                    sw->out = out;
                    kj_err_t e = kj_sw_flush_and_ensure(sw, need);
                    if (e != KJ_OK) return e;
                    out = sw->out;
                    lim = sw->buf + sw->flush_limit - 128u;
                }
                *out++ = '"';
                if (KJ_LIKELY(clean)) {
#if KJ_ARCH_ARM64
                    if (KJ_LIKELY(len <= 16u && !in_unesc && s + 16 <= src_end)) {
                        vst1q_u8((uint8_t*)out, vld1q_u8((const uint8_t*)s));
                        out += len;
                    } else
#endif
                    {
                        memcpy(out, s, len);
                        out += len;
                    }
                } else {
                    out = kj_emit_escaped_string(out, s, len, escape_slash);
                }
                *out++ = '"';
                if (tag == KJ_TAG_KEY) *out++ = ':';
                prev_tag = tag;
                i++;
                break;
            }
            case KJ_TAG_INT_INLINE:
                out = kj_write_i64(out, kj_decode_inline_int(w));
                i++;
                while (i < end_idx && out < lim && kj_tape_tag(tape[i]) == KJ_TAG_INT_INLINE) {
                    *out++ = ',';
                    out = kj_write_i64(out, kj_decode_inline_int(tape[i]));
                    i++;
                }
                prev_tag = KJ_TAG_INT_INLINE;
                break;
            case KJ_TAG_DOUBLE: {
                double dv;
                memcpy(&dv, &tape[i + 1], 8);
                out = kj_write_f64(out, dv);
                i += 2;
                while (i < end_idx && out < lim && kj_tape_tag(tape[i]) == KJ_TAG_DOUBLE) {
                    *out++ = ',';
                    memcpy(&dv, &tape[i + 1], 8);
                    out = kj_write_f64(out, dv);
                    i += 2;
                }
                prev_tag = KJ_TAG_DOUBLE;
                break;
            }
            case KJ_TAG_OBJ_START: *out++ = '{'; prev_tag = tag; i++; break;
            case KJ_TAG_OBJ_END:   *out++ = '}'; prev_tag = tag; i++; break;
            case KJ_TAG_ARR_START: *out++ = '['; prev_tag = tag; i++; break;
            case KJ_TAG_ARR_END:   *out++ = ']'; prev_tag = tag; i++; break;
            case KJ_TAG_NULL:      memcpy(out, "null", 4); out += 4; prev_tag = tag; i++; break;
            case KJ_TAG_TRUE:      memcpy(out, "true", 4); out += 4; prev_tag = tag; i++; break;
            case KJ_TAG_FALSE:     memcpy(out, "false", 5); out += 5; prev_tag = tag; i++; break;
            case KJ_TAG_INT64:     out = kj_write_i64(out, (int64_t)tape[i + 1]); prev_tag = tag; i += 2; break;
            case KJ_TAG_UINT64:    out = kj_write_u64(out, tape[i + 1]); prev_tag = tag; i += 2; break;
            case KJ_TAG_STRING_EXT:
            case KJ_TAG_KEY_EXT: {
                uint64_t off = tape[i + 1];
                uint64_t len = tape[i + 2];
                bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
                bool clean = ((w & KJ_STR_CLEAN_BIT) != 0) && !verify_strings && !escape_slash;
                const char* s = (in_unesc ? unesc_buf : src_buf) + off;
                size_t need = clean ? ((size_t)len + 16u) : ((size_t)len * 6u + 16u);
                sw->out = out;
                kj_err_t e = kj_sw_flush_and_ensure(sw, need);
                if (e != KJ_OK) return e;
                out = sw->out;
                lim = sw->buf + sw->flush_limit - 128u;
                *out++ = '"';
                if (clean) { memcpy(out, s, (size_t)len); out += len; }
                else { out = kj_emit_escaped_string(out, s, (size_t)len, escape_slash); }
                *out++ = '"';
                if (tag == KJ_TAG_KEY_EXT) *out++ = ':';
                prev_tag = tag;
                i += 3;
                break;
            }
            default: i++; break;
        }
    }

    sw->out = out;
    sw->prev_tag = prev_tag;
    return KJ_OK;
}
