#include "kj_internal.h"

#if KJ_ARCH_ARM64
#include "../arch/arm64/kj_neon.h"
#endif

/* ============================================================================
 * Ultra-Fast 1-Compare Whitespace Skipper (Zero LUT Load on Hot Path!)
 * ============================================================================ */

static const uint8_t KJ_WS_LUT[256] = {
    0,0,0,0,0,0,0,0,0,1,1,0,0,1,0,0, /* \t(9), \n(10), \r(13) */
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, /* ' '(32) */
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
};

static KJ_NOINLINE const char* kj_skip_ws_slow(const char* p, const char* end) {
    while (p < end && KJ_WS_LUT[(uint8_t)*p]) {
        p++;
        /* Fast 8-byte pure-spaces skip for pretty-printed JSON (citm_catalog.json!) */
        if (p + 8 <= end) {
            uint64_t w;
            memcpy(&w, p, 8);
            uint64_t diff = w ^ 0x2020202020202020ULL;
            if (diff == 0) {
                p += 8;
                while (p + 8 <= end) {
                    memcpy(&w, p, 8);
                    diff = w ^ 0x2020202020202020ULL;
                    if (diff != 0) {
                        p += (__builtin_ctzll(diff) >> 3);
                        break;
                    }
                    p += 8;
                }
            } else {
                p += (__builtin_ctzll(diff) >> 3);
            }
        }
    }
    return p;
}

/* Single-cycle hot path: every non-whitespace valid JSON token has byte > 0x20! */
KJ_INLINE const char* kj_skip_ws(const char* p, const char* end) {
    if (KJ_UNLIKELY(p >= end)) return p;
    if (KJ_LIKELY((uint8_t)*p > 0x20u)) return p;
    if (KJ_LIKELY(*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) {
        p++;
        if (KJ_LIKELY(p < end && (uint8_t)*p > 0x20u)) return p;
        return kj_skip_ws_slow(p, end);
    }
    return p;
}

/* ============================================================================
 * Arena / Tape Buffer Helpers
 * ============================================================================ */

static bool kj_doc_reserve_tape(kj_doc_t* doc, uint32_t need) {
    if (KJ_LIKELY(doc->tape_len + need <= doc->tape_cap)) return true;
    uint32_t new_cap = doc->tape_cap ? doc->tape_cap * 2u : 1024u;
    while (new_cap < doc->tape_len + need) {
        if (new_cap > (1u << 30)) return false;
        new_cap *= 2u;
    }
    uint64_t* nt = (uint64_t*)realloc(doc->tape, (size_t)new_cap * sizeof(uint64_t));
    if (!nt) return false;
    doc->tape = nt;
    doc->tape_cap = new_cap;
    return true;
}

static bool kj_doc_reserve_unesc(kj_doc_t* doc, size_t need) {
    if (KJ_LIKELY(doc->unesc_len + need + 32 <= doc->unesc_cap)) return true;
    size_t new_cap = doc->unesc_cap ? doc->unesc_cap * 2u : 4096u;
    while (new_cap < doc->unesc_len + need + 32) new_cap *= 2u;
    char* nb = (char*)realloc(doc->unesc_buf, new_cap);
    if (!nb) return false;
    doc->unesc_buf = nb;
    doc->unesc_cap = new_cap;
    return true;
}

static bool kj_doc_push_checkpoint(kj_doc_t* doc, uint32_t tape_idx, uint32_t prev_tag) {
    if (KJ_UNLIKELY(doc->checkpoint_cnt >= doc->checkpoint_cap)) {
        uint32_t nc = doc->checkpoint_cap ? doc->checkpoint_cap * 2u : 256u;
        uint64_t* p = (uint64_t*)realloc(doc->checkpoints, (size_t)nc * sizeof(uint64_t));
        if (!p) return false;
        doc->checkpoints = p;
        doc->checkpoint_cap = nc;
    }
    doc->checkpoints[doc->checkpoint_cnt++] = ((uint64_t)(prev_tag & 0xFu) << 60) | (uint64_t)tape_idx;
    return true;
}

/* ============================================================================
 * Pure-GPR 8-Byte SWAR + 64-Byte NEON String Scanner
 * ============================================================================
 * Zero NEON<->GPR domain-crossing stalls on short strings (<= 16 bytes, ~85% of JSON!).
 * Drops seamlessly into 64-byte NEON for long strings (>= 16 bytes, ~40 GB/s!). */

/* Detect any byte in 8-byte word `w` that is '"', '\\', < 0x20, or >= 0x80 (non-ASCII).
 * Exact first-special position = __builtin_ctzll(mask) >> 3. */
KJ_INLINE uint64_t kj_swar_str_special_8(uint64_t w) {
    uint64_t ctrl_or_nonascii = ((w - 0x2020202020202020ULL) | w) & 0x8080808080808080ULL;
    uint64_t xq = w ^ 0x2222222222222222ULL;
    uint64_t mq = (xq - 0x0101010101010101ULL) & ~xq & 0x8080808080808080ULL;
    uint64_t xb = w ^ 0x5C5C5C5C5C5C5C5CULL;
    uint64_t mb = (xb - 0x0101010101010101ULL) & ~xb & 0x8080808080808080ULL;
    return ctrl_or_nonascii | mq | mb;
}

/* Slow path for strings > 16 bytes, or containing escapes / non-ASCII UTF-8 / near EOF */
static KJ_NOINLINE kj_err_t kj_parse_string_slow(kj_doc_t* doc, const char* base,
                                                 const char* str_start,
                                                 const char** pp, const char* end,
                                                 uint32_t tag, bool skip_utf8_check,
                                                 uint64_t** ptp, uint64_t** ptp_end) {
    const char* p = *pp;
    bool has_escape = false;
    bool has_non_ascii = false;

#if KJ_ARCH_ARM64
    const uint8x16_t v_0x20  = vdupq_n_u8(0x20u);
    const uint8x16_t v_quote = vdupq_n_u8('"');
    const uint8x16_t v_bs    = vdupq_n_u8('\\');
    uint8x16_t ascii_acc = vdupq_n_u8(0);

    for (;;) {
        while (p + 64 <= end) {
            uint8x16_t v0 = vld1q_u8((const uint8_t*)p);
            uint8x16_t v1 = vld1q_u8((const uint8_t*)p + 16);
            uint8x16_t v2 = vld1q_u8((const uint8_t*)p + 32);
            uint8x16_t v3 = vld1q_u8((const uint8_t*)p + 48);

            uint8x16_t m0 = vorrq_u8(vcltq_u8(v0, v_0x20), vorrq_u8(vceqq_u8(v0, v_quote), vceqq_u8(v0, v_bs)));
            uint8x16_t m1 = vorrq_u8(vcltq_u8(v1, v_0x20), vorrq_u8(vceqq_u8(v1, v_quote), vceqq_u8(v1, v_bs)));
            uint8x16_t m2 = vorrq_u8(vcltq_u8(v2, v_0x20), vorrq_u8(vceqq_u8(v2, v_quote), vceqq_u8(v2, v_bs)));
            uint8x16_t m3 = vorrq_u8(vcltq_u8(v3, v_0x20), vorrq_u8(vceqq_u8(v3, v_quote), vceqq_u8(v3, v_bs)));

            uint8x16_t m_all = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
            if (KJ_LIKELY(vmaxvq_u8(m_all) == 0)) {
                ascii_acc = vorrq_u8(ascii_acc, vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)));
                p += 64;
            } else {
                break;
            }
        }

        while (p + 16 <= end) {
            uint8x16_t v = vld1q_u8((const uint8_t*)p);
            uint64_t m = kj_neon_str_scan_16(v);
            if (m == 0) {
                ascii_acc = vorrq_u8(ascii_acc, v);
                p += 16;
            } else {
                uint32_t off = (uint32_t)(__builtin_ctzll(m) >> 2);
                uint8_t c = (uint8_t)p[off];
                if (!skip_utf8_check && vmaxvq_u8(v) >= 0x80u) has_non_ascii = true;
                if (c == '"') {
                    p += off;
                    goto string_done;
                } else if (c == '\\') {
                    has_escape = true;
                    p += off + 2;
                    if (KJ_UNLIKELY(p > end)) return KJ_ERR_STRING;
                    goto continue_scan;
                } else {
                    *pp = p + off;
                    return KJ_ERR_STRING;
                }
            }
        }
        break;
continue_scan:;
    }
    if (!skip_utf8_check && vmaxvq_u8(ascii_acc) >= 0x80u) has_non_ascii = true;
#endif

    while (p < end) {
        uint8_t c = (uint8_t)*p;
        if (c == '"') goto string_done;
        if (c == '\\') {
            has_escape = true;
            p += 2;
            if (KJ_UNLIKELY(p > end)) return KJ_ERR_STRING;
            continue;
        }
        if (KJ_UNLIKELY(c < 0x20u)) {
            *pp = p;
            return KJ_ERR_STRING;
        }
        if (c >= 0x80u) has_non_ascii = true;
        p++;
    }
    *pp = p;
    return KJ_ERR_STRING;

string_done:;
    size_t raw_len = (size_t)(p - str_start);
    if (!skip_utf8_check && has_non_ascii) {
        if (!kj_validate_utf8((const uint8_t*)str_start, raw_len)) {
            *pp = str_start;
            return KJ_ERR_UTF8;
        }
    }
    *pp = p + 1;

    /* Sync register tape pointer before possible realloc */
    doc->tape_len = (uint32_t)(*ptp - doc->tape);
    if (KJ_UNLIKELY(doc->tape_len + 4 > doc->tape_cap)) {
        if (!kj_doc_reserve_tape(doc, 4)) return KJ_ERR_OOM;
        *ptp = doc->tape + doc->tape_len;
        *ptp_end = doc->tape + doc->tape_cap - 4;
    }

    if (KJ_LIKELY(!has_escape)) {
        size_t src_off = (size_t)(str_start - base);
        if (KJ_LIKELY(src_off <= KJ_STR_OFF_MASK && raw_len <= KJ_STR_LEN_MASK)) {
            *(*ptp)++ = kj_make_str_word(tag, (uint32_t)src_off, (uint32_t)raw_len, true, false);
        } else {
            uint32_t ext_tag = (tag == KJ_TAG_KEY) ? KJ_TAG_KEY_EXT : KJ_TAG_STRING_EXT;
            *(*ptp)++ = ((uint64_t)ext_tag << KJ_TAG_SHIFT) | KJ_STR_CLEAN_BIT;
            *(*ptp)++ = (uint64_t)src_off;
            *(*ptp)++ = (uint64_t)raw_len;
        }
        return KJ_OK;
    }

    if (!kj_doc_reserve_unesc(doc, raw_len)) return KJ_ERR_OOM;
    size_t unesc_off = doc->unesc_len;
    size_t unesc_len = kj_unescape_string(str_start, raw_len, doc->unesc_buf + unesc_off);
    if (KJ_UNLIKELY(unesc_len == (size_t)-1)) {
        *pp = str_start;
        return KJ_ERR_ESCAPE;
    }
    doc->unesc_len += unesc_len;
    if (KJ_LIKELY(unesc_off <= KJ_STR_OFF_MASK && unesc_len <= KJ_STR_LEN_MASK)) {
        *(*ptp)++ = kj_make_str_word(tag, (uint32_t)unesc_off, (uint32_t)unesc_len, false, true);
    } else {
        uint32_t ext_tag = (tag == KJ_TAG_KEY) ? KJ_TAG_KEY_EXT : KJ_TAG_STRING_EXT;
        *(*ptp)++ = ((uint64_t)ext_tag << KJ_TAG_SHIFT) | KJ_STR_UNESC_BIT;
        *(*ptp)++ = (uint64_t)unesc_off;
        *(*ptp)++ = (uint64_t)unesc_len;
    }
    return KJ_OK;
}

/* Inline Pure-GPR 16-Byte Short String Fast Path (Zero NEON Crossing, ~5 cycles!) */
KJ_INLINE kj_err_t kj_parse_string_fast(kj_doc_t* doc, const char* base,
                                        const char** pp, const char* end,
                                        uint32_t tag, bool skip_utf8_check,
                                        uint64_t** ptp, uint64_t** ptp_end) {
    const char* p = *pp;
    const char* const str_start = p;

    if (KJ_LIKELY(p + 16 <= end)) {
        uint64_t w0;
        memcpy(&w0, p, 8);
        uint64_t m0 = kj_swar_str_special_8(w0);
        if (m0 != 0) {
            uint32_t off = (uint32_t)(__builtin_ctzll(m0) >> 3);
            if (KJ_LIKELY((uint8_t)p[off] == '"')) {
                /* 0..7 byte clean ASCII string! */
                *pp = p + off + 1;
                size_t src_off = (size_t)(str_start - base);
                if (KJ_LIKELY(src_off <= KJ_STR_OFF_MASK)) {
                    *(*ptp)++ = kj_make_str_word(tag, (uint32_t)src_off, off, true, false);
                    return KJ_OK;
                }
                *pp = p; /* fallback for >4GB offset */
            }
        } else {
            uint64_t w1;
            memcpy(&w1, p + 8, 8);
            uint64_t m1 = kj_swar_str_special_8(w1);
            if (m1 != 0) {
                uint32_t off = 8u + (uint32_t)(__builtin_ctzll(m1) >> 3);
                if (KJ_LIKELY((uint8_t)p[off] == '"')) {
                    /* 8..15 byte clean ASCII string! */
                    *pp = p + off + 1;
                    size_t src_off = (size_t)(str_start - base);
                    if (KJ_LIKELY(src_off <= KJ_STR_OFF_MASK)) {
                        *(*ptp)++ = kj_make_str_word(tag, (uint32_t)src_off, off, true, false);
                        return KJ_OK;
                    }
                    *pp = p;
                } else {
                    *pp = p + 8;
                }
            } else {
                *pp = p + 16;
            }
        }
    }
    return kj_parse_string_slow(doc, base, str_start, pp, end, tag, skip_utf8_check, ptp, ptp_end);
}

/* ============================================================================
 * Core Register-Resident Single-Pass Parser
 * ============================================================================ */

static KJ_NOINLINE bool kj_grow_tape_reg(kj_doc_t* doc, uint64_t** ptp, uint64_t** ptp_end) {
    doc->tape_len = (uint32_t)(*ptp - doc->tape);
    if (!kj_doc_reserve_tape(doc, 64u)) return false;
    *ptp = doc->tape + doc->tape_len;
    *ptp_end = doc->tape + doc->tape_cap - 4u;
    return true;
}

#define KJ_ENSURE_TAPE(doc, tp, tp_end) \
    if (KJ_UNLIKELY((tp) >= (tp_end))) { \
        if (!kj_grow_tape_reg((doc), &(tp), &(tp_end))) { \
            (doc)->tape_len = (uint32_t)((tp) - (doc)->tape); \
            return (kj_result_t){ KJ_ERR_OOM, (size_t)(p - data), "oom" }; \
        } \
    }

static kj_result_t kj_parse_single_core(kj_parser_t* parser,
                                        const char* data, size_t len,
                                        uint32_t flags, uint32_t max_depth,
                                        bool skip_utf8) {
    kj_doc_t* doc = &parser->doc;
    doc->tape_len = 0;
    doc->unesc_len = 0;
    doc->checkpoint_cnt = 0;
    doc->src_buf = data;
    doc->src_len = len;
    doc->owns_src = false;

    uint32_t est_words = (uint32_t)(len / 3 + 128);
    if (est_words > doc->tape_cap) {
        if (!kj_doc_reserve_tape(doc, est_words)) {
            return (kj_result_t){ KJ_ERR_OOM, 0, "out of memory" };
        }
    }

    if (max_depth == 0) max_depth = KJ_DEFAULT_MAX_DEPTH;
    if (parser->stack_cap < max_depth + 4) {
        uint32_t ncap = max_depth + 4;
        uint32_t* os = (uint32_t*)realloc(parser->open_stack, ncap * sizeof(uint32_t));
        uint32_t* cs = (uint32_t*)realloc(parser->count_stack, ncap * sizeof(uint32_t));
        uint8_t*  ks = (uint8_t*)realloc(parser->kind_stack, ncap * sizeof(uint8_t));
        if (!os || !cs || !ks) {
            if (os) parser->open_stack = os;
            if (cs) parser->count_stack = cs;
            if (ks) parser->kind_stack = ks;
            return (kj_result_t){ KJ_ERR_OOM, 0, "out of memory" };
        }
        parser->open_stack = os;
        parser->count_stack = cs;
        parser->kind_stack = ks;
        parser->stack_cap = ncap;
    }

    uint32_t* const open_stack  = parser->open_stack;
    uint32_t* const count_stack = parser->count_stack;
    uint8_t*  const kind_stack  = parser->kind_stack;
    uint32_t  depth = 0;

    /* Register-resident hot pointers! */
    uint64_t* tp     = doc->tape;
    uint64_t* tp_end = doc->tape + doc->tape_cap - 4u;
    uint64_t* next_cp_ptr = doc->tape + KJ_CHECKPOINT_STRIDE;

    const char* p = data;
    const char* const end = data + len;

    p = kj_skip_ws(p, end);
    if (KJ_UNLIKELY(p >= end)) {
        return (kj_result_t){ KJ_ERR_EMPTY, 0, "empty input" };
    }

parse_value:;
    KJ_ENSURE_TAPE(doc, tp, tp_end);
    if (KJ_UNLIKELY(tp >= next_cp_ptr)) {
        uint32_t idx = (uint32_t)(tp - doc->tape);
        uint32_t ptag = KJ_TAG_OBJ_START;
        if (depth > 0) {
            if (kind_stack[depth - 1] == 1) ptag = KJ_TAG_KEY;
            else ptag = (count_stack[depth - 1] == 0) ? KJ_TAG_ARR_START : KJ_TAG_NULL;
        }
        kj_doc_push_checkpoint(doc, idx, ptag);
        next_cp_ptr = tp + KJ_CHECKPOINT_STRIDE;
    }

    uint8_t c = (uint8_t)*p;
    if (c == '"') {
        p++;
        kj_err_t e = kj_parse_string_fast(doc, data, &p, end, KJ_TAG_STRING, skip_utf8, &tp, &tp_end);
        if (KJ_UNLIKELY(e != KJ_OK)) return (kj_result_t){ e, (size_t)(p - data), "invalid string" };
    } else if (c == '{') {
        if (KJ_UNLIKELY(depth >= max_depth)) return (kj_result_t){ KJ_ERR_DEPTH, (size_t)(p - data), "depth" };
        p++;
        uint32_t start_idx = (uint32_t)(tp - doc->tape);
        *tp++ = ((uint64_t)KJ_TAG_OBJ_START << KJ_TAG_SHIFT);
        p = kj_skip_ws(p, end);
        if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "unclosed object" };
        if (*p == '}') {
            p++;
            uint32_t end_idx = (uint32_t)(tp - doc->tape);
            doc->tape[start_idx] = ((uint64_t)KJ_TAG_OBJ_START << KJ_TAG_SHIFT) | (uint64_t)end_idx;
            *tp++ = ((uint64_t)KJ_TAG_OBJ_END << KJ_TAG_SHIFT) | (uint64_t)start_idx;
            goto after_value;
        }
        open_stack[depth]  = start_idx;
        count_stack[depth] = 0;
        kind_stack[depth]  = 1;
        depth++;
        goto parse_obj_key;
    } else if (c == '[') {
        if (KJ_UNLIKELY(depth >= max_depth)) return (kj_result_t){ KJ_ERR_DEPTH, (size_t)(p - data), "depth" };
        p++;
        uint32_t start_idx = (uint32_t)(tp - doc->tape);
        *tp++ = ((uint64_t)KJ_TAG_ARR_START << KJ_TAG_SHIFT);
        p = kj_skip_ws(p, end);
        if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "unclosed array" };
        if (*p == ']') {
            p++;
            uint32_t end_idx = (uint32_t)(tp - doc->tape);
            doc->tape[start_idx] = ((uint64_t)KJ_TAG_ARR_START << KJ_TAG_SHIFT) | (uint64_t)end_idx;
            *tp++ = ((uint64_t)KJ_TAG_ARR_END << KJ_TAG_SHIFT) | (uint64_t)start_idx;
            goto after_value;
        }
        open_stack[depth]  = start_idx;
        count_stack[depth] = 0;
        kind_stack[depth]  = 0;
        depth++;

        /* FAST PATH: Tight numeric array loop (canada.json & mesh.json) */
        if (KJ_LIKELY(*p == '-' || ((uint8_t)(*p - '0') <= 9u))) {
            uint32_t cnt = 0;
            for (;;) {
                KJ_ENSURE_TAPE(doc, tp, tp_end);
                uint64_t nval = 0;
                const char* nend = NULL;
                uint32_t ntag = kj_parse_number(p, end, &nend, &nval);
                if (KJ_UNLIKELY(ntag == 0xFFu)) {
                    return (kj_result_t){ KJ_ERR_NUMBER, (size_t)(p - data), "invalid number" };
                }
                if (ntag == KJ_TAG_INT_INLINE) {
                    *tp++ = kj_make_inline_int((int64_t)nval);
                } else {
                    tp[0] = ((uint64_t)ntag << KJ_TAG_SHIFT);
                    tp[1] = nval;
                    tp += 2;
                }
                p = nend;
                cnt++;
                if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "unclosed array" };
                if (KJ_UNLIKELY((uint8_t)*p <= 0x20u)) {
                    p = kj_skip_ws(p, end);
                    if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "unclosed array" };
                }
                if (*p == ',') {
                    p++;
                    if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "trailing comma" };
                    if (*p == ' ') p++;
                    if (KJ_UNLIKELY(p < end && (uint8_t)*p <= 0x20u)) p = kj_skip_ws(p, end);
                    if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "trailing comma" };
                    if (KJ_UNLIKELY(tp >= next_cp_ptr)) {
                        kj_doc_push_checkpoint(doc, (uint32_t)(tp - doc->tape), KJ_TAG_NULL);
                        next_cp_ptr = tp + KJ_CHECKPOINT_STRIDE;
                    }
                    if (KJ_LIKELY(*p == '-' || ((uint8_t)(*p - '0') <= 9u))) continue;
                    count_stack[depth - 1] = cnt;
                    goto parse_value;
                } else if (*p == ']') {
                    p++;
                    depth--;
                    uint32_t s_idx = open_stack[depth];
                    uint32_t e_idx = (uint32_t)(tp - doc->tape);
                    doc->tape[s_idx] = ((uint64_t)KJ_TAG_ARR_START << KJ_TAG_SHIFT) |
                                       (((uint64_t)cnt & KJ_CNT_MASK) << KJ_CNT_SHIFT) |
                                       (uint64_t)e_idx;
                    *tp++ = ((uint64_t)KJ_TAG_ARR_END << KJ_TAG_SHIFT) | (uint64_t)s_idx;
                    goto after_value;
                } else {
                    return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "expected ',' or ']'" };
                }
            }
        }
        goto parse_value;
    } else if (c == '-' || (uint8_t)(c - '0') <= 9u) {
        uint64_t nval = 0;
        const char* nend = NULL;
        uint32_t ntag = kj_parse_number(p, end, &nend, &nval);
        if (KJ_UNLIKELY(ntag == 0xFFu)) return (kj_result_t){ KJ_ERR_NUMBER, (size_t)(p - data), "invalid number" };
        if (ntag == KJ_TAG_INT_INLINE) {
            *tp++ = kj_make_inline_int((int64_t)nval);
        } else {
            tp[0] = ((uint64_t)ntag << KJ_TAG_SHIFT);
            tp[1] = nval;
            tp += 2;
        }
        p = nend;
    } else if (c == 't') {
        if (KJ_UNLIKELY(p + 4 > end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "lit" };
        uint32_t w; memcpy(&w, p, 4);
        if (KJ_UNLIKELY(w != 0x65757274u)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "lit" };
        p += 4;
        *tp++ = ((uint64_t)KJ_TAG_TRUE << KJ_TAG_SHIFT);
    } else if (c == 'f') {
        if (KJ_UNLIKELY(p + 5 > end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "lit" };
        uint32_t w; memcpy(&w, p, 4);
        if (KJ_UNLIKELY(w != 0x736C6166u || p[4] != 'e')) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "lit" };
        p += 5;
        *tp++ = ((uint64_t)KJ_TAG_FALSE << KJ_TAG_SHIFT);
    } else if (c == 'n') {
        if (KJ_UNLIKELY(p + 4 > end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "lit" };
        uint32_t w; memcpy(&w, p, 4);
        if (KJ_UNLIKELY(w != 0x6C6C756Eu)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "lit" };
        p += 4;
        *tp++ = ((uint64_t)KJ_TAG_NULL << KJ_TAG_SHIFT);
    } else {
        return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "unexpected character" };
    }

after_value:;
    if (KJ_UNLIKELY(depth == 0)) {
        doc->tape_len = (uint32_t)(tp - doc->tape);
        if (flags & KJ_READ_STOP_WHEN_DONE) {
            return (kj_result_t){ KJ_OK, (size_t)(p - data), NULL };
        }
        p = kj_skip_ws(p, end);
        if (KJ_UNLIKELY(p != end)) {
            return (kj_result_t){ KJ_ERR_TRAILING, (size_t)(p - data), "trailing characters" };
        }
        return (kj_result_t){ KJ_OK, (size_t)(p - data), NULL };
    }

    count_stack[depth - 1]++;
    if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "unexpected EOF" };
    if (KJ_UNLIKELY((uint8_t)*p <= 0x20u)) {
        p = kj_skip_ws(p, end);
        if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "unexpected EOF" };
    }

    if (kind_stack[depth - 1] == 1) {
        if (*p == ',') {
            p++;
            if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "eof" };
            if (KJ_UNLIKELY(*p != '"')) {
                p = kj_skip_ws(p, end);
                if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "eof" };
            }
parse_obj_key:;
            if (KJ_UNLIKELY(*p != '"')) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "expected key" };
            KJ_ENSURE_TAPE(doc, tp, tp_end);
            if (KJ_UNLIKELY(tp >= next_cp_ptr)) {
                uint32_t idx = (uint32_t)(tp - doc->tape);
                kj_doc_push_checkpoint(doc, idx, (count_stack[depth - 1] == 0) ? KJ_TAG_OBJ_START : KJ_TAG_NULL);
                next_cp_ptr = tp + KJ_CHECKPOINT_STRIDE;
            }
            p++;
            kj_err_t e = kj_parse_string_fast(doc, data, &p, end, KJ_TAG_KEY, skip_utf8, &tp, &tp_end);
            if (KJ_UNLIKELY(e != KJ_OK)) return (kj_result_t){ e, (size_t)(p - data), "invalid key" };
            /* Fast inline colon check without ws call! */
            if (KJ_LIKELY(p < end && *p == ':')) {
                p++;
            } else {
                p = kj_skip_ws(p, end);
                if (KJ_UNLIKELY(p >= end || *p != ':')) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "expected ':'" };
                p++;
            }
            if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "expected value" };
            if (KJ_UNLIKELY((uint8_t)*p <= 0x20u)) {
                p = kj_skip_ws(p, end);
                if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "expected value" };
            }
            goto parse_value;
        } else if (*p == '}') {
            p++;
            depth--;
            KJ_ENSURE_TAPE(doc, tp, tp_end);
            uint32_t s_idx = open_stack[depth];
            uint32_t cnt   = count_stack[depth];
            uint32_t e_idx = (uint32_t)(tp - doc->tape);
            doc->tape[s_idx] = ((uint64_t)KJ_TAG_OBJ_START << KJ_TAG_SHIFT) |
                               (((uint64_t)cnt & KJ_CNT_MASK) << KJ_CNT_SHIFT) |
                               (uint64_t)e_idx;
            *tp++ = ((uint64_t)KJ_TAG_OBJ_END << KJ_TAG_SHIFT) | (uint64_t)s_idx;
            goto after_value;
        } else {
            return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "expected ',' or '}'" };
        }
    } else {
        if (*p == ',') {
            p++;
            if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "eof" };
            if (KJ_UNLIKELY((uint8_t)*p <= 0x20u)) {
                p = kj_skip_ws(p, end);
                if (KJ_UNLIKELY(p >= end)) return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "eof" };
            }
            goto parse_value;
        } else if (*p == ']') {
            p++;
            depth--;
            KJ_ENSURE_TAPE(doc, tp, tp_end);
            uint32_t s_idx = open_stack[depth];
            uint32_t cnt   = count_stack[depth];
            uint32_t e_idx = (uint32_t)(tp - doc->tape);
            doc->tape[s_idx] = ((uint64_t)KJ_TAG_ARR_START << KJ_TAG_SHIFT) |
                               (((uint64_t)cnt & KJ_CNT_MASK) << KJ_CNT_SHIFT) |
                               (uint64_t)e_idx;
            *tp++ = ((uint64_t)KJ_TAG_ARR_END << KJ_TAG_SHIFT) | (uint64_t)s_idx;
            goto after_value;
        } else {
            return (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - data), "expected ',' or ']'" };
        }
    }
}

/* ============================================================================
 * Zero-Malloc, 128-Byte-Cache-Line-Aligned Algebraic Parallel Monoid Parser
 * ============================================================================ */

#define KJ_PAR_MAX_CHUNKS 16

typedef struct __attribute__((aligned(128))) kj_par_chunk {
    size_t   raw_start;
    size_t   raw_end;
    uint8_t  quote_parity;
    bool     utf8_ok;
    bool     all_ascii;

    size_t   tok_start;
    size_t   tok_end;
    bool     in_string_at_raw_start;

    /* Reusable persistent worker buffers (owned by static pool arena: ZERO malloc/free!) */
    kj_doc_t local_doc;
    uint32_t base_tape_idx;
    size_t   base_unesc_off;

    uint32_t* unm_close_idx;
    uint8_t*  unm_close_kind;
    uint32_t* unm_close_add;
    uint32_t  unm_close_cnt;
    uint32_t  unm_close_cap;

    uint32_t* unm_open_idx;
    uint8_t*  unm_open_kind;
    uint32_t* unm_open_cnts;
    uint32_t  unm_open_cnt;
    uint32_t  unm_open_cap;

    uint8_t   top_req_kind;
    uint32_t  top_items_added;
    bool      parse_ok;
    bool      need_fallback;
    kj_result_t err;
} kj_par_chunk_t;

/* Reusable per-worker persistent memory (128B aligned, zero malloc/mmap in steady state!) */
typedef struct __attribute__((aligned(128))) kj_par_worker_mem {
    uint64_t* tape;
    uint32_t  tape_cap;
    char*     unesc;
    size_t    unesc_cap;
    uint32_t* open_stack;
    uint32_t* count_stack;
    uint8_t*  kind_stack;
    uint32_t  stack_cap;
    uint32_t* unm_close_idx;
    uint8_t*  unm_close_kind;
    uint32_t* unm_close_add;
    uint32_t  unm_close_cap;
    uint32_t* unm_open_idx;
    uint8_t*  unm_open_kind;
    uint32_t* unm_open_cnts;
    uint32_t  unm_open_cap;
} kj_par_worker_mem_t;

static kj_par_worker_mem_t g_par_mem[KJ_PAR_MAX_CHUNKS];

typedef struct kj_par_ctx {
    const char*     data;
    size_t          len;
    uint32_t        max_depth;
    uint32_t        num_chunks;
    kj_doc_t*       out_doc;
    kj_par_chunk_t  chunks[KJ_PAR_MAX_CHUNKS];
} kj_par_ctx_t;

KJ_INLINE uint64_t kj_trailing_bs_parity(const char* data, size_t pos) {
    size_t k = 0;
    while (pos > k && data[pos - 1 - k] == '\\') k++;
    return (uint64_t)(k & 1u);
}

static void kj_par_phase1_worker(void* vctx, uint32_t wid, uint32_t nw) {
    kj_par_ctx_t* ctx = (kj_par_ctx_t*)vctx;
    kj_par_chunk_t* ch = &ctx->chunks[wid];
    const uint8_t* data = (const uint8_t*)ctx->data;
    size_t start = ch->raw_start;
    size_t end   = ch->raw_end;
    (void)nw;

    uint64_t prev_escaped = kj_trailing_bs_parity(ctx->data, start);
    uint64_t parity = 0;
    bool non_ascii = false;

#if KJ_ARCH_ARM64
    size_t i = start;
    for (; i + 64 <= end; i += 64) {
        uint64_t q, bs;
        bool na;
        uint8x16_t v0, v1, v2, v3;
        kj_neon_scan_quotes_64(data + i, &q, &bs, &na, &v0, &v1, &v2, &v3);
        if (na) non_ascii = true;
        uint64_t escaped = kj_compute_escaped(bs, &prev_escaped);
        uint64_t unesc_q = q & ~escaped;
        parity ^= (uint64_t)(__builtin_popcountll(unesc_q) & 1);
    }
    for (; i < end; i++) {
        uint8_t c = data[i];
        if (c >= 0x80u) non_ascii = true;
        if (c == '\\') prev_escaped ^= 1ULL;
        else {
            if (c == '"' && !prev_escaped) parity ^= 1ULL;
            prev_escaped = 0ULL;
        }
    }
#else
    for (size_t i = start; i < end; i++) {
        uint8_t c = data[i];
        if (c >= 0x80u) non_ascii = true;
        if (c == '\\') prev_escaped ^= 1ULL;
        else {
            if (c == '"' && !prev_escaped) parity ^= 1ULL;
            prev_escaped = 0ULL;
        }
    }
#endif

    ch->quote_parity = (uint8_t)(parity & 1ULL);
    ch->all_ascii = !non_ascii;

    if (!non_ascii) {
        ch->utf8_ok = true;
    } else {
        size_t ustart = start;
        if (wid > 0) {
            size_t lim = (start + 3 < end) ? start + 3 : end;
            while (ustart < lim && (data[ustart] & 0xC0u) == 0x80u) ustart++;
        }
        size_t uend = end;
        if (uend < ctx->len) {
            size_t lim = (end + 3 < ctx->len) ? end + 3 : ctx->len;
            while (uend < lim && (data[uend] & 0xC0u) == 0x80u) uend++;
        }
        ch->utf8_ok = kj_validate_utf8(data + ustart, uend - ustart);
    }
}

static size_t kj_find_clean_comma_split(const char* data, size_t start, size_t end,
                                        bool in_str) {
    size_t i = start;
    uint64_t prev_esc = kj_trailing_bs_parity(data, start);
    if (in_str) {
        while (i < end) {
            uint8_t c = (uint8_t)data[i++];
            if (c == '\\') prev_esc ^= 1ULL;
            else {
                if (c == '"' && !prev_esc) { in_str = false; break; }
                prev_esc = 0ULL;
            }
        }
        if (in_str) return end;
    }
    while (i < end) {
        uint8_t c = (uint8_t)data[i++];
        if (c == '"') {
            prev_esc = 0;
            while (i < end) {
                uint8_t sc = (uint8_t)data[i++];
                if (sc == '\\') prev_esc ^= 1ULL;
                else {
                    if (sc == '"' && !prev_esc) break;
                    prev_esc = 0;
                }
            }
        } else if (c == ',') {
            return i;
        }
    }
    return end;
}

static bool kj_par_push_unm_close(kj_par_chunk_t* ch, kj_par_worker_mem_t* wm,
                                  uint32_t idx, uint8_t kind, uint32_t add) {
    if (KJ_UNLIKELY(ch->unm_close_cnt >= wm->unm_close_cap)) {
        uint32_t nc = wm->unm_close_cap ? wm->unm_close_cap * 2u : 64u;
        uint32_t* a = (uint32_t*)realloc(wm->unm_close_idx, nc * sizeof(uint32_t));
        uint8_t*  b = (uint8_t*)realloc(wm->unm_close_kind, nc * sizeof(uint8_t));
        uint32_t* c = (uint32_t*)realloc(wm->unm_close_add, nc * sizeof(uint32_t));
        if (!a || !b || !c) return false;
        wm->unm_close_idx = a; wm->unm_close_kind = b; wm->unm_close_add = c;
        wm->unm_close_cap = nc;
        ch->unm_close_idx = a; ch->unm_close_kind = b; ch->unm_close_add = c;
    }
    uint32_t k = ch->unm_close_cnt++;
    ch->unm_close_idx[k]  = idx;
    ch->unm_close_kind[k] = kind;
    ch->unm_close_add[k]  = add;
    return true;
}

static void kj_par_phase2_worker(void* vctx, uint32_t wid, uint32_t nw) {
    kj_par_ctx_t* ctx = (kj_par_ctx_t*)vctx;
    kj_par_chunk_t* ch = &ctx->chunks[wid];
    kj_par_worker_mem_t* wm = &g_par_mem[wid];
    ch->parse_ok = false;
    ch->need_fallback = false;
    ch->unm_close_cnt = 0;
    ch->unm_open_cnt  = 0;

    size_t start = ch->tok_start;
    size_t end   = ch->tok_end;
    if (start >= end) {
        ch->local_doc.tape_len = 0;
        ch->local_doc.unesc_len = 0;
        ch->parse_ok = true;
        return;
    }

    const char* const base = ctx->data;
    const char* p = base + start;
    const char* const pend = base + end;
    const bool is_first = (wid == 0);
    const bool is_last  = (wid == nw - 1);

    /* Attach persistent zero-malloc worker buffers! */
    uint32_t est = (uint32_t)((end - start) / 3 + 128);
    if (KJ_UNLIKELY(wm->tape_cap < est)) {
        uint32_t nc = wm->tape_cap ? wm->tape_cap * 2u : 4096u;
        while (nc < est) nc *= 2u;
        uint64_t* nt = (uint64_t*)realloc(wm->tape, (size_t)nc * sizeof(uint64_t));
        if (!nt) { ch->err = (kj_result_t){ KJ_ERR_OOM, start, "oom" }; return; }
        wm->tape = nt;
        wm->tape_cap = nc;
    }

    kj_doc_t* doc = &ch->local_doc;
    doc->tape = wm->tape;
    doc->tape_cap = wm->tape_cap;
    doc->tape_len = 0;
    doc->unesc_buf = wm->unesc;
    doc->unesc_cap = wm->unesc_cap;
    doc->unesc_len = 0;
    doc->checkpoints = NULL;
    doc->checkpoint_cnt = 0;
    doc->checkpoint_cap = 0;

    uint32_t max_d = ctx->max_depth ? ctx->max_depth : KJ_DEFAULT_MAX_DEPTH;
    if (KJ_UNLIKELY(wm->stack_cap < max_d + 4)) {
        uint32_t nc = max_d + 4;
        uint32_t* os = (uint32_t*)realloc(wm->open_stack, nc * sizeof(uint32_t));
        uint32_t* cs = (uint32_t*)realloc(wm->count_stack, nc * sizeof(uint32_t));
        uint8_t*  ks = (uint8_t*)realloc(wm->kind_stack, nc * sizeof(uint8_t));
        if (!os || !cs || !ks) { ch->err = (kj_result_t){ KJ_ERR_OOM, start, "oom" }; return; }
        wm->open_stack = os; wm->count_stack = cs; wm->kind_stack = ks;
        wm->stack_cap = nc;
    }

    ch->unm_close_idx  = wm->unm_close_idx;
    ch->unm_close_kind = wm->unm_close_kind;
    ch->unm_close_add  = wm->unm_close_add;

    uint32_t* const open_stack  = wm->open_stack;
    uint32_t* const count_stack = wm->count_stack;
    uint8_t*  const kind_stack  = wm->kind_stack;
    uint32_t  depth = 0;
    uint32_t  depth0_items = 0;
    uint8_t   depth0_req = 0;

    uint64_t* tp     = doc->tape;
    uint64_t* tp_end = doc->tape + doc->tape_cap - 4u;

#define KJ_PAR_ENSURE() \
    if (KJ_UNLIKELY(tp >= tp_end)) { \
        if (!kj_grow_tape_reg(doc, &tp, &tp_end)) { \
            ch->err = (kj_result_t){ KJ_ERR_OOM, (size_t)(p - base), "oom" }; \
            goto sync_back; \
        } \
    }

    p = kj_skip_ws(p, pend);
    if (p >= pend) { ch->need_fallback = true; goto sync_back; }

    if (!is_first) goto parse_depth0_item;

parse_value:;
    KJ_PAR_ENSURE();
    uint8_t c = (uint8_t)*p;
    if (c == '"') {
        p++;
        kj_err_t e = kj_parse_string_fast(doc, base, &p, pend, KJ_TAG_STRING, true, &tp, &tp_end);
        if (KJ_UNLIKELY(e != KJ_OK)) { ch->err = (kj_result_t){ e, (size_t)(p - base), "str" }; goto sync_back; }
    } else if (c == '{') {
        if (KJ_UNLIKELY(depth >= max_d)) { ch->err = (kj_result_t){ KJ_ERR_DEPTH, (size_t)(p - base), "depth" }; goto sync_back; }
        p++;
        uint32_t s_idx = (uint32_t)(tp - doc->tape);
        *tp++ = ((uint64_t)KJ_TAG_OBJ_START << KJ_TAG_SHIFT);
        p = kj_skip_ws(p, pend);
        if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
        if (*p == '}') {
            p++;
            uint32_t e_idx = (uint32_t)(tp - doc->tape);
            doc->tape[s_idx] = ((uint64_t)KJ_TAG_OBJ_START << KJ_TAG_SHIFT) | (uint64_t)e_idx;
            *tp++ = ((uint64_t)KJ_TAG_OBJ_END << KJ_TAG_SHIFT) | (uint64_t)s_idx;
            goto after_value;
        }
        open_stack[depth]  = s_idx;
        count_stack[depth] = 0;
        kind_stack[depth]  = 1;
        depth++;
        goto parse_obj_key;
    } else if (c == '[') {
        if (KJ_UNLIKELY(depth >= max_d)) { ch->err = (kj_result_t){ KJ_ERR_DEPTH, (size_t)(p - base), "depth" }; goto sync_back; }
        p++;
        uint32_t s_idx = (uint32_t)(tp - doc->tape);
        *tp++ = ((uint64_t)KJ_TAG_ARR_START << KJ_TAG_SHIFT);
        p = kj_skip_ws(p, pend);
        if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
        if (*p == ']') {
            p++;
            uint32_t e_idx = (uint32_t)(tp - doc->tape);
            doc->tape[s_idx] = ((uint64_t)KJ_TAG_ARR_START << KJ_TAG_SHIFT) | (uint64_t)e_idx;
            *tp++ = ((uint64_t)KJ_TAG_ARR_END << KJ_TAG_SHIFT) | (uint64_t)s_idx;
            goto after_value;
        }
        open_stack[depth]  = s_idx;
        count_stack[depth] = 0;
        kind_stack[depth]  = 0;
        depth++;

        if (KJ_LIKELY(*p == '-' || ((uint8_t)(*p - '0') <= 9u))) {
            uint32_t cnt = 0;
            for (;;) {
                KJ_PAR_ENSURE();
                uint64_t nval = 0;
                const char* nend = NULL;
                uint32_t ntag = kj_parse_number(p, pend, &nend, &nval);
                if (KJ_UNLIKELY(ntag == 0xFFu)) { ch->err = (kj_result_t){ KJ_ERR_NUMBER, (size_t)(p - base), "num" }; goto sync_back; }
                if (ntag == KJ_TAG_INT_INLINE) {
                    *tp++ = kj_make_inline_int((int64_t)nval);
                } else {
                    tp[0] = ((uint64_t)ntag << KJ_TAG_SHIFT);
                    tp[1] = nval;
                    tp += 2;
                }
                p = nend;
                cnt++;
                if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
                if (KJ_UNLIKELY((uint8_t)*p <= 0x20u)) {
                    p = kj_skip_ws(p, pend);
                    if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
                }
                if (*p == ',') {
                    p++;
                    if (p == pend && !is_last) { count_stack[depth - 1] = cnt; goto chunk_finished; }
                    if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "comma" }; goto sync_back; }
                    if (*p == ' ') p++;
                    if (KJ_UNLIKELY(p < pend && (uint8_t)*p <= 0x20u)) p = kj_skip_ws(p, pend);
                    if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "comma" }; goto sync_back; }
                    if (KJ_LIKELY(*p == '-' || ((uint8_t)(*p - '0') <= 9u))) continue;
                    count_stack[depth - 1] = cnt;
                    goto parse_value;
                } else if (*p == ']') {
                    p++;
                    depth--;
                    uint32_t os_idx = open_stack[depth];
                    uint32_t e_idx = (uint32_t)(tp - doc->tape);
                    doc->tape[os_idx] = ((uint64_t)KJ_TAG_ARR_START << KJ_TAG_SHIFT) |
                                        (((uint64_t)cnt & KJ_CNT_MASK) << KJ_CNT_SHIFT) |
                                        (uint64_t)e_idx;
                    *tp++ = ((uint64_t)KJ_TAG_ARR_END << KJ_TAG_SHIFT) | (uint64_t)os_idx;
                    goto after_value;
                } else {
                    ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "arr" };
                    goto sync_back;
                }
            }
        }
        goto parse_value;
    } else if (c == '-' || (uint8_t)(c - '0') <= 9u) {
        uint64_t nval = 0;
        const char* nend = NULL;
        uint32_t ntag = kj_parse_number(p, pend, &nend, &nval);
        if (KJ_UNLIKELY(ntag == 0xFFu)) { ch->err = (kj_result_t){ KJ_ERR_NUMBER, (size_t)(p - base), "num" }; goto sync_back; }
        if (ntag == KJ_TAG_INT_INLINE) {
            *tp++ = kj_make_inline_int((int64_t)nval);
        } else {
            tp[0] = ((uint64_t)ntag << KJ_TAG_SHIFT);
            tp[1] = nval;
            tp += 2;
        }
        p = nend;
    } else if (c == 't') {
        if (KJ_UNLIKELY(p + 4 > pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "lit" }; goto sync_back; }
        uint32_t w; memcpy(&w, p, 4);
        if (KJ_UNLIKELY(w != 0x65757274u)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "lit" }; goto sync_back; }
        p += 4; *tp++ = ((uint64_t)KJ_TAG_TRUE << KJ_TAG_SHIFT);
    } else if (c == 'f') {
        if (KJ_UNLIKELY(p + 5 > pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "lit" }; goto sync_back; }
        uint32_t w; memcpy(&w, p, 4);
        if (KJ_UNLIKELY(w != 0x736C6166u || p[4] != 'e')) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "lit" }; goto sync_back; }
        p += 5; *tp++ = ((uint64_t)KJ_TAG_FALSE << KJ_TAG_SHIFT);
    } else if (c == 'n') {
        if (KJ_UNLIKELY(p + 4 > pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "lit" }; goto sync_back; }
        uint32_t w; memcpy(&w, p, 4);
        if (KJ_UNLIKELY(w != 0x6C6C756Eu)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "lit" }; goto sync_back; }
        p += 4; *tp++ = ((uint64_t)KJ_TAG_NULL << KJ_TAG_SHIFT);
    } else {
        ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "char" };
        goto sync_back;
    }

after_value:;
    if (KJ_UNLIKELY(depth == 0)) {
        depth0_items++;
        p = kj_skip_ws(p, pend);
        if (is_last && p == pend) goto chunk_finished;
        if (p >= pend) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
        if (*p == ',') {
            p++;
            if (p == pend && !is_last) goto chunk_finished;
            p = kj_skip_ws(p, pend);
            if (p >= pend) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "comma" }; goto sync_back; }
parse_depth0_item:;
            KJ_PAR_ENSURE();
            if (*p == '"') {
                uint32_t str_tape_idx = (uint32_t)(tp - doc->tape);
                p++;
                kj_err_t e = kj_parse_string_fast(doc, base, &p, pend, KJ_TAG_STRING, true, &tp, &tp_end);
                if (KJ_UNLIKELY(e != KJ_OK)) { ch->err = (kj_result_t){ e, (size_t)(p - base), "str" }; goto sync_back; }
                p = kj_skip_ws(p, pend);
                if (p < pend && *p == ':') {
                    uint64_t w = doc->tape[str_tape_idx];
                    uint32_t t = kj_tape_tag(w);
                    uint32_t kt = (t == KJ_TAG_STRING) ? KJ_TAG_KEY : KJ_TAG_KEY_EXT;
                    doc->tape[str_tape_idx] = ((uint64_t)kt << KJ_TAG_SHIFT) | (w & ((1ULL << 60) - 1ULL));
                    if (ch->unm_close_cnt == 0) {
                        if (depth0_req == 1) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "key" }; goto sync_back; }
                        depth0_req = 2;
                    }
                    p++;
                    p = kj_skip_ws(p, pend);
                    if (p >= pend) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "val" }; goto sync_back; }
                    goto parse_value;
                } else {
                    if (ch->unm_close_cnt == 0) {
                        if (depth0_req == 2) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "colon" }; goto sync_back; }
                        depth0_req = 1;
                    }
                    goto after_value;
                }
            } else {
                if (ch->unm_close_cnt == 0) {
                    if (depth0_req == 2) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "key" }; goto sync_back; }
                    depth0_req = 1;
                }
                goto parse_value;
            }
        } else if (*p == '}' || *p == ']') {
            uint8_t ckind = (*p == '}') ? 1 : 0;
            if (ch->unm_close_cnt == 0) {
                if ((depth0_req == 1 && ckind == 1) || (depth0_req == 2 && ckind == 0)) {
                    ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "mismatch" };
                    goto sync_back;
                }
                ch->top_req_kind = depth0_req;
                ch->top_items_added = depth0_items;
            }
            p++;
            KJ_PAR_ENSURE();
            uint32_t e_idx = (uint32_t)(tp - doc->tape);
            uint32_t etag = ckind ? KJ_TAG_OBJ_END : KJ_TAG_ARR_END;
            *tp++ = ((uint64_t)etag << KJ_TAG_SHIFT);
            if (!kj_par_push_unm_close(ch, wm, e_idx, ckind, depth0_items)) {
                ch->err = (kj_result_t){ KJ_ERR_OOM, (size_t)(p - base), "oom" };
                goto sync_back;
            }
            depth0_items = 0;
            depth0_req = 0;
            goto after_value;
        } else {
            ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "trailing" };
            goto sync_back;
        }
    }

    count_stack[depth - 1]++;
    if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
    if (KJ_UNLIKELY((uint8_t)*p <= 0x20u)) {
        p = kj_skip_ws(p, pend);
        if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
    }

    if (kind_stack[depth - 1] == 1) {
        if (*p == ',') {
            p++;
            if (p == pend && !is_last) goto chunk_finished;
            if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
            if (KJ_UNLIKELY(*p != '"')) {
                p = kj_skip_ws(p, pend);
                if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
            }
parse_obj_key:;
            if (KJ_UNLIKELY(*p != '"')) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "key" }; goto sync_back; }
            KJ_PAR_ENSURE();
            p++;
            kj_err_t e = kj_parse_string_fast(doc, base, &p, pend, KJ_TAG_KEY, true, &tp, &tp_end);
            if (KJ_UNLIKELY(e != KJ_OK)) { ch->err = (kj_result_t){ e, (size_t)(p - base), "key" }; goto sync_back; }
            if (KJ_LIKELY(p < pend && *p == ':')) {
                p++;
            } else {
                p = kj_skip_ws(p, pend);
                if (KJ_UNLIKELY(p >= pend || *p != ':')) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "colon" }; goto sync_back; }
                p++;
            }
            if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
            if (KJ_UNLIKELY((uint8_t)*p <= 0x20u)) {
                p = kj_skip_ws(p, pend);
                if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
            }
            goto parse_value;
        } else if (*p == '}') {
            p++;
            depth--;
            KJ_PAR_ENSURE();
            uint32_t s_idx = open_stack[depth];
            uint32_t cnt   = count_stack[depth];
            uint32_t e_idx = (uint32_t)(tp - doc->tape);
            doc->tape[s_idx] = ((uint64_t)KJ_TAG_OBJ_START << KJ_TAG_SHIFT) |
                               (((uint64_t)cnt & KJ_CNT_MASK) << KJ_CNT_SHIFT) |
                               (uint64_t)e_idx;
            *tp++ = ((uint64_t)KJ_TAG_OBJ_END << KJ_TAG_SHIFT) | (uint64_t)s_idx;
            goto after_value;
        } else {
            ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "obj" };
            goto sync_back;
        }
    } else {
        if (*p == ',') {
            p++;
            if (p == pend && !is_last) goto chunk_finished;
            if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
            if (KJ_UNLIKELY((uint8_t)*p <= 0x20u)) {
                p = kj_skip_ws(p, pend);
                if (KJ_UNLIKELY(p >= pend)) { ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "eof" }; goto sync_back; }
            }
            goto parse_value;
        } else if (*p == ']') {
            p++;
            depth--;
            KJ_PAR_ENSURE();
            uint32_t s_idx = open_stack[depth];
            uint32_t cnt   = count_stack[depth];
            uint32_t e_idx = (uint32_t)(tp - doc->tape);
            doc->tape[s_idx] = ((uint64_t)KJ_TAG_ARR_START << KJ_TAG_SHIFT) |
                               (((uint64_t)cnt & KJ_CNT_MASK) << KJ_CNT_SHIFT) |
                               (uint64_t)e_idx;
            *tp++ = ((uint64_t)KJ_TAG_ARR_END << KJ_TAG_SHIFT) | (uint64_t)s_idx;
            goto after_value;
        } else {
            ch->err = (kj_result_t){ KJ_ERR_SYNTAX, (size_t)(p - base), "arr" };
            goto sync_back;
        }
    }

chunk_finished:;
    if (ch->unm_close_cnt == 0) ch->top_req_kind = depth0_req;
    ch->top_items_added = depth0_items;
    ch->unm_open_cnt = depth;
    if (depth > 0) {
        if (KJ_UNLIKELY(wm->unm_open_cap < depth)) {
            uint32_t nc = depth + 32u;
            uint32_t* a = (uint32_t*)realloc(wm->unm_open_idx, nc * sizeof(uint32_t));
            uint8_t*  b = (uint8_t*)realloc(wm->unm_open_kind, nc * sizeof(uint8_t));
            uint32_t* c = (uint32_t*)realloc(wm->unm_open_cnts, nc * sizeof(uint32_t));
            if (!a || !b || !c) { ch->err = (kj_result_t){ KJ_ERR_OOM, 0, "oom" }; goto sync_back; }
            wm->unm_open_idx = a; wm->unm_open_kind = b; wm->unm_open_cnts = c;
            wm->unm_open_cap = nc;
        }
        ch->unm_open_idx  = wm->unm_open_idx;
        ch->unm_open_kind = wm->unm_open_kind;
        ch->unm_open_cnts = wm->unm_open_cnts;
        memcpy(ch->unm_open_idx, open_stack, depth * sizeof(uint32_t));
        memcpy(ch->unm_open_kind, kind_stack, depth * sizeof(uint8_t));
        memcpy(ch->unm_open_cnts, count_stack, depth * sizeof(uint32_t));
    }
    ch->parse_ok = true;

sync_back:
    doc->tape_len = (uint32_t)(tp - doc->tape);
    /* Persist grown pointers back into static worker arena */
    wm->tape      = doc->tape;
    wm->tape_cap  = doc->tape_cap;
    wm->unesc     = doc->unesc_buf;
    wm->unesc_cap = doc->unesc_cap;
}

static void kj_par_phase3_copy_worker(void* vctx, uint32_t wid, uint32_t nw) {
    kj_par_ctx_t* ctx = (kj_par_ctx_t*)vctx;
    kj_par_chunk_t* ch = &ctx->chunks[wid];
    (void)nw;

    uint32_t n = ch->local_doc.tape_len;
    if (n == 0) return;

    uint64_t* dst = ctx->out_doc->tape + ch->base_tape_idx;
    const uint64_t* src = ch->local_doc.tape;
    uint32_t base_idx = ch->base_tape_idx;
    size_t unesc_base = ch->base_unesc_off;

    if (ch->local_doc.unesc_len > 0) {
        memcpy(ctx->out_doc->unesc_buf + unesc_base, ch->local_doc.unesc_buf, ch->local_doc.unesc_len);
    }

    if (base_idx == 0 && unesc_base == 0) {
        memcpy(dst, src, (size_t)n * sizeof(uint64_t));
        return;
    }

    uint32_t i = 0;
    while (i < n) {
        uint64_t w = src[i];
        uint32_t tag = kj_tape_tag(w);
        if (tag == KJ_TAG_ARR_START || tag == KJ_TAG_OBJ_START ||
            tag == KJ_TAG_ARR_END || tag == KJ_TAG_OBJ_END) {
            uint32_t old_idx = (uint32_t)w;
            dst[i] = (w & 0xFFFFFFFF00000000ULL) | (uint64_t)(old_idx + base_idx);
            i++;
        } else if ((tag == KJ_TAG_STRING || tag == KJ_TAG_KEY) && (w & KJ_STR_UNESC_BIT)) {
            uint32_t old_off = (uint32_t)w;
            dst[i] = (w & 0xFFFFFFFF00000000ULL) | (uint64_t)(old_off + (uint32_t)unesc_base);
            i++;
        } else if (tag == KJ_TAG_INT64 || tag == KJ_TAG_UINT64 || tag == KJ_TAG_DOUBLE) {
            dst[i]     = w;
            dst[i + 1] = src[i + 1];
            i += 2;
        } else if (tag == KJ_TAG_STRING_EXT || tag == KJ_TAG_KEY_EXT) {
            dst[i]     = w;
            dst[i + 1] = (w & KJ_STR_UNESC_BIT) ? (src[i + 1] + unesc_base) : src[i + 1];
            dst[i + 2] = src[i + 2];
            i += 3;
        } else {
            dst[i] = w;
            i++;
        }
    }
}

static kj_result_t kj_parse_parallel(kj_parser_t* parser,
                                     const char* data, size_t len,
                                     uint32_t flags, uint32_t max_depth,
                                     uint32_t num_threads) {
    if (num_threads > KJ_PAR_MAX_CHUNKS) num_threads = KJ_PAR_MAX_CHUNKS;
    if (num_threads < 2) {
        return kj_parse_single_core(parser, data, len, flags, max_depth, false);
    }

    kj_par_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.data = data;
    ctx.len = len;
    ctx.max_depth = max_depth ? max_depth : KJ_DEFAULT_MAX_DEPTH;
    ctx.num_chunks = num_threads;
    ctx.out_doc = &parser->doc;

    size_t chunk_sz = ((len / num_threads) + 63u) & ~63u;
    for (uint32_t k = 0; k < num_threads; k++) {
        size_t s = (size_t)k * chunk_sz;
        size_t e = (k == num_threads - 1) ? len : (s + chunk_sz);
        if (s > len) s = len;
        if (e > len) e = len;
        ctx.chunks[k].raw_start = s;
        ctx.chunks[k].raw_end   = e;
    }

    kj_pool_run(num_threads, kj_par_phase1_worker, &ctx);

    uint8_t cur_in_str = 0;
    for (uint32_t k = 0; k < num_threads; k++) {
        if (KJ_UNLIKELY(!ctx.chunks[k].utf8_ok)) {
            return (kj_result_t){ KJ_ERR_UTF8, ctx.chunks[k].raw_start, "invalid UTF-8" };
        }
        ctx.chunks[k].in_string_at_raw_start = (cur_in_str != 0);
        cur_in_str ^= ctx.chunks[k].quote_parity;
    }
    if (KJ_UNLIKELY(cur_in_str != 0)) {
        return (kj_result_t){ KJ_ERR_STRING, len, "unterminated string" };
    }

    ctx.chunks[0].tok_start = 0;
    for (uint32_t k = 1; k < num_threads; k++) {
        size_t sp = kj_find_clean_comma_split(data, ctx.chunks[k].raw_start, len,
                                              ctx.chunks[k].in_string_at_raw_start);
        if (sp <= ctx.chunks[k - 1].tok_start) sp = ctx.chunks[k - 1].tok_start;
        ctx.chunks[k - 1].tok_end = sp;
        ctx.chunks[k].tok_start   = sp;
    }
    ctx.chunks[num_threads - 1].tok_end = len;

    uint32_t active = 0;
    for (uint32_t k = 0; k < num_threads; k++) {
        if (ctx.chunks[k].tok_start < ctx.chunks[k].tok_end) {
            if (active != k) {
                ctx.chunks[active] = ctx.chunks[k];
                memset(&ctx.chunks[k], 0, sizeof(ctx.chunks[k]));
            }
            active++;
        }
    }
    ctx.num_chunks = active;
    if (active <= 1) {
        return kj_parse_single_core(parser, data, len, flags, max_depth, true);
    }

    kj_pool_run(active, kj_par_phase2_worker, &ctx);

    for (uint32_t k = 0; k < active; k++) {
        if (KJ_UNLIKELY(!ctx.chunks[k].parse_ok)) {
            if (ctx.chunks[k].need_fallback) {
                return kj_parse_single_core(parser, data, len, flags, max_depth, true);
            }
            return ctx.chunks[k].err;
        }
    }

    uint32_t total_tape = 0;
    size_t   total_unesc = 0;
    for (uint32_t k = 0; k < active; k++) {
        ctx.chunks[k].base_tape_idx  = total_tape;
        ctx.chunks[k].base_unesc_off = total_unesc;
        total_tape  += ctx.chunks[k].local_doc.tape_len;
        total_unesc += ctx.chunks[k].local_doc.unesc_len;
    }

    kj_doc_t* doc = &parser->doc;
    doc->tape_len = 0;
    doc->unesc_len = 0;
    doc->checkpoint_cnt = 0;
    doc->src_buf = data;
    doc->src_len = len;
    doc->owns_src = false;

    if (!kj_doc_reserve_tape(doc, total_tape)) {
        return (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
    }
    if (total_unesc > 0 && !kj_doc_reserve_unesc(doc, total_unesc)) {
        return (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
    }
    doc->tape_len  = total_tape;
    doc->unesc_len = total_unesc;

    for (uint32_t k = 1; k < active; k++) {
        kj_doc_push_checkpoint(doc, ctx.chunks[k].base_tape_idx, KJ_TAG_NULL);
    }

    /* Parallel relocate keeps each worker reading its own L1-hot local tape! */
    kj_pool_run(active, kj_par_phase3_copy_worker, &ctx);

    /* Phase 3b: Dyck-Monoid Seam Validation using parser's pre-allocated stack (ZERO malloc!) */
    uint32_t max_d = ctx.max_depth;
    if (parser->stack_cap < max_d + 4) {
        uint32_t ncap = max_d + 4;
        uint32_t* os = (uint32_t*)realloc(parser->open_stack, ncap * sizeof(uint32_t));
        uint32_t* cs = (uint32_t*)realloc(parser->count_stack, ncap * sizeof(uint32_t));
        uint8_t*  ks = (uint8_t*)realloc(parser->kind_stack, ncap * sizeof(uint8_t));
        if (!os || !cs || !ks) return (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
        parser->open_stack = os; parser->count_stack = cs; parser->kind_stack = ks;
        parser->stack_cap = ncap;
    }
    uint32_t* g_open_idx  = parser->open_stack;
    uint32_t* g_open_cnt  = parser->count_stack;
    uint8_t*  g_open_kind = parser->kind_stack;

    uint32_t g_depth = 0;
    for (uint32_t k = 0; k < active; k++) {
        kj_par_chunk_t* ch = &ctx.chunks[k];
        uint32_t b = ch->base_tape_idx;

        if (k > 0) {
            if (g_depth == 0) return (kj_result_t){ KJ_ERR_SYNTAX, ch->tok_start, "comma at root" };
            if (ch->top_req_kind == 1 && g_open_kind[g_depth - 1] != 0)
                return (kj_result_t){ KJ_ERR_SYNTAX, ch->tok_start, "expected object key" };
            if (ch->top_req_kind == 2 && g_open_kind[g_depth - 1] != 1)
                return (kj_result_t){ KJ_ERR_SYNTAX, ch->tok_start, "key in array" };
        }

        for (uint32_t u = 0; u < ch->unm_close_cnt; u++) {
            if (g_depth == 0) return (kj_result_t){ KJ_ERR_SYNTAX, ch->tok_start, "unmatched close" };
            uint8_t want_kind = ch->unm_close_kind[u];
            if (g_open_kind[g_depth - 1] != want_kind)
                return (kj_result_t){ KJ_ERR_SYNTAX, ch->tok_start, "mismatched bracket" };
            g_depth--;
            uint32_t s_global = g_open_idx[g_depth];
            uint32_t e_global = b + ch->unm_close_idx[u];
            uint32_t total_cnt = g_open_cnt[g_depth] + ch->unm_close_add[u];
            uint32_t stag = want_kind ? KJ_TAG_OBJ_START : KJ_TAG_ARR_START;
            uint32_t etag = want_kind ? KJ_TAG_OBJ_END   : KJ_TAG_ARR_END;
            doc->tape[s_global] = ((uint64_t)stag << KJ_TAG_SHIFT) |
                                  (((uint64_t)total_cnt & KJ_CNT_MASK) << KJ_CNT_SHIFT) |
                                  (uint64_t)e_global;
            doc->tape[e_global] = ((uint64_t)etag << KJ_TAG_SHIFT) | (uint64_t)s_global;
        }

        if (ch->top_items_added > 0 && g_depth > 0) {
            g_open_cnt[g_depth - 1] += ch->top_items_added;
        }

        for (uint32_t u = 0; u < ch->unm_open_cnt; u++) {
            if (g_depth >= max_d) return (kj_result_t){ KJ_ERR_DEPTH, ch->tok_end, "depth" };
            g_open_idx[g_depth]  = b + ch->unm_open_idx[u];
            g_open_kind[g_depth] = ch->unm_open_kind[u];
            g_open_cnt[g_depth]  = ch->unm_open_cnts[u];
            g_depth++;
        }
    }

    if (g_depth != 0) {
        return (kj_result_t){ KJ_ERR_SYNTAX, len, "unclosed container" };
    }
    return (kj_result_t){ KJ_OK, len, NULL };
}

/* ============================================================================
 * Public Parser & Document Lifecycle API
 * ============================================================================ */

kj_parser_t* kj_parser_create(void) {
    kj_parser_t* p = (kj_parser_t*)calloc(1, sizeof(kj_parser_t));
    if (!p) return NULL;
    p->doc.owned_by_parser = true;
    return p;
}

void kj_parser_destroy(kj_parser_t* parser) {
    if (!parser) return;
    free(parser->doc.tape);
    if (parser->doc.owns_src) free((void*)parser->doc.src_buf);
    free(parser->doc.unesc_buf);
    free(parser->doc.checkpoints);
    free(parser->pad_buf);
    free(parser->struct_idx);
    free(parser->open_stack);
    free(parser->count_stack);
    free(parser->kind_stack);
    free(parser);
}

kj_doc_t* kj_parse(kj_parser_t* parser, const char* data, size_t len,
                   const kj_read_opts_t* opts, kj_result_t* out_res) {
    kj_result_t res = { KJ_OK, 0, NULL };
    if (KJ_UNLIKELY(!parser || (!data && len > 0))) {
        res = (kj_result_t){ KJ_ERR_INVALID_ARG, 0, "invalid argument" };
        if (out_res) *out_res = res;
        return NULL;
    }

    uint32_t flags = opts ? opts->flags : KJ_READ_DEFAULT;
    uint32_t max_depth = (opts && opts->max_depth) ? opts->max_depth : KJ_DEFAULT_MAX_DEPTH;
    uint32_t threads = opts ? opts->threads : 0;
    size_t   par_thresh = (opts && opts->parallel_threshold) ? opts->parallel_threshold : (48u * 1024u);

    bool use_parallel = false;
    if (!(flags & KJ_READ_SINGLE_THREADED) && !(flags & KJ_READ_STOP_WHEN_DONE)) {
        if (threads == 0) threads = kj_detect_pcores();
        if (threads > 1 && len >= par_thresh) {
            uint32_t max_useful = (uint32_t)(len / (24u * 1024u));
            if (max_useful < 2) max_useful = 2;
            if (threads > max_useful) threads = max_useful;
            use_parallel = true;
        }
    }

    if (use_parallel) {
        res = kj_parse_parallel(parser, data, len, flags, max_depth, threads);
    } else {
        res = kj_parse_single_core(parser, data, len, flags, max_depth, false);
    }

    if (out_res) *out_res = res;
    if (res.err != KJ_OK) return NULL;
    return &parser->doc;
}

kj_doc_t* kj_read(const char* data, size_t len,
                  const kj_read_opts_t* opts, kj_result_t* out_res) {
    kj_parser_t* parser = kj_parser_create();
    if (!parser) {
        if (out_res) *out_res = (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
        return NULL;
    }
    char* src_copy = (char*)malloc(len + KJ_SIMD_PAD);
    if (!src_copy) {
        kj_parser_destroy(parser);
        if (out_res) *out_res = (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
        return NULL;
    }
    if (len > 0) memcpy(src_copy, data, len);
    memset(src_copy + len, 0, KJ_SIMD_PAD);

    kj_doc_t* parsed = kj_parse(parser, src_copy, len, opts, out_res);
    if (!parsed) {
        free(src_copy);
        kj_parser_destroy(parser);
        return NULL;
    }

    kj_doc_t* doc = (kj_doc_t*)calloc(1, sizeof(kj_doc_t));
    if (!doc) {
        free(src_copy);
        kj_parser_destroy(parser);
        if (out_res) *out_res = (kj_result_t){ KJ_ERR_OOM, 0, "oom" };
        return NULL;
    }
    *doc = parser->doc;
    doc->owned_by_parser = false;
    doc->src_buf = src_copy;
    doc->owns_src = true;

    parser->doc.tape = NULL;
    parser->doc.unesc_buf = NULL;
    parser->doc.checkpoints = NULL;
    parser->doc.src_buf = NULL;
    kj_parser_destroy(parser);
    return doc;
}

void kj_doc_free(kj_doc_t* doc) {
    if (!doc || doc->owned_by_parser) return;
    free(doc->tape);
    if (doc->owns_src) free((void*)doc->src_buf);
    free(doc->unesc_buf);
    free(doc->checkpoints);
    free(doc);
}

/* ============================================================================
 * DOM Navigation & Accessors
 * ============================================================================ */

kj_val_t kj_doc_root(const kj_doc_t* doc) {
    return (kj_val_t){ doc, 0 };
}

size_t kj_doc_token_count(const kj_doc_t* doc) {
    return doc ? (size_t)doc->tape_len : 0;
}

kj_type_t kj_val_type(kj_val_t v) {
    if (!v.doc || v.idx >= v.doc->tape_len) return KJ_TYPE_NULL;
    uint32_t tag = kj_tape_tag(v.doc->tape[v.idx]);
    switch (tag) {
        case KJ_TAG_NULL:       return KJ_TYPE_NULL;
        case KJ_TAG_FALSE:
        case KJ_TAG_TRUE:       return KJ_TYPE_BOOL;
        case KJ_TAG_INT_INLINE:
        case KJ_TAG_INT64:      return KJ_TYPE_INT;
        case KJ_TAG_UINT64:     return KJ_TYPE_UINT;
        case KJ_TAG_DOUBLE:     return KJ_TYPE_DOUBLE;
        case KJ_TAG_STRING:
        case KJ_TAG_STRING_EXT:
        case KJ_TAG_KEY:
        case KJ_TAG_KEY_EXT:    return KJ_TYPE_STRING;
        case KJ_TAG_ARR_START:  return KJ_TYPE_ARRAY;
        case KJ_TAG_OBJ_START:  return KJ_TYPE_OBJECT;
        default:                return KJ_TYPE_NULL;
    }
}

bool kj_val_is_null(kj_val_t v) { return kj_val_type(v) == KJ_TYPE_NULL; }

bool kj_val_get_bool(kj_val_t v) {
    if (!v.doc || v.idx >= v.doc->tape_len) return false;
    return kj_tape_tag(v.doc->tape[v.idx]) == KJ_TAG_TRUE;
}

int64_t kj_val_get_i64(kj_val_t v) {
    if (!v.doc || v.idx >= v.doc->tape_len) return 0;
    uint64_t w = v.doc->tape[v.idx];
    uint32_t tag = kj_tape_tag(w);
    if (tag == KJ_TAG_INT_INLINE) return kj_decode_inline_int(w);
    if (tag == KJ_TAG_INT64)      return (int64_t)v.doc->tape[v.idx + 1];
    if (tag == KJ_TAG_UINT64)     return (int64_t)v.doc->tape[v.idx + 1];
    if (tag == KJ_TAG_DOUBLE) {
        double d; memcpy(&d, &v.doc->tape[v.idx + 1], 8);
        return (int64_t)d;
    }
    return 0;
}

uint64_t kj_val_get_u64(kj_val_t v) {
    if (!v.doc || v.idx >= v.doc->tape_len) return 0;
    uint64_t w = v.doc->tape[v.idx];
    uint32_t tag = kj_tape_tag(w);
    if (tag == KJ_TAG_INT_INLINE) return (uint64_t)kj_decode_inline_int(w);
    if (tag == KJ_TAG_UINT64 || tag == KJ_TAG_INT64) return v.doc->tape[v.idx + 1];
    return 0;
}

double kj_val_get_f64(kj_val_t v) {
    if (!v.doc || v.idx >= v.doc->tape_len) return 0.0;
    uint64_t w = v.doc->tape[v.idx];
    uint32_t tag = kj_tape_tag(w);
    if (tag == KJ_TAG_DOUBLE) {
        double d; memcpy(&d, &v.doc->tape[v.idx + 1], 8);
        return d;
    }
    if (tag == KJ_TAG_INT_INLINE) return (double)kj_decode_inline_int(w);
    if (tag == KJ_TAG_INT64)      return (double)(int64_t)v.doc->tape[v.idx + 1];
    if (tag == KJ_TAG_UINT64)     return (double)v.doc->tape[v.idx + 1];
    return 0.0;
}

kj_str_t kj_val_get_str(kj_val_t v) {
    if (!v.doc || v.idx >= v.doc->tape_len) return (kj_str_t){ NULL, 0 };
    uint64_t w = v.doc->tape[v.idx];
    uint32_t tag = kj_tape_tag(w);
    const char* base = (w & KJ_STR_UNESC_BIT) ? v.doc->unesc_buf : v.doc->src_buf;
    if (tag == KJ_TAG_STRING || tag == KJ_TAG_KEY) {
        uint32_t off = (uint32_t)w;
        uint32_t len = (uint32_t)((w >> KJ_STR_LEN_SHIFT) & KJ_STR_LEN_MASK);
        return (kj_str_t){ base + off, len };
    }
    if (tag == KJ_TAG_STRING_EXT || tag == KJ_TAG_KEY_EXT) {
        uint64_t off = v.doc->tape[v.idx + 1];
        uint64_t len = v.doc->tape[v.idx + 2];
        return (kj_str_t){ base + off, (size_t)len };
    }
    return (kj_str_t){ NULL, 0 };
}

size_t kj_val_len(kj_val_t v) {
    if (!v.doc || v.idx >= v.doc->tape_len) return 0;
    uint64_t w = v.doc->tape[v.idx];
    uint32_t tag = kj_tape_tag(w);
    if (tag == KJ_TAG_ARR_START || tag == KJ_TAG_OBJ_START) {
        return (size_t)((w >> KJ_CNT_SHIFT) & KJ_CNT_MASK);
    }
    return 0;
}

KJ_INLINE uint32_t kj_skip_value(const kj_doc_t* doc, uint32_t idx) {
    uint64_t w = doc->tape[idx];
    uint32_t tag = kj_tape_tag(w);
    if (tag == KJ_TAG_ARR_START || tag == KJ_TAG_OBJ_START) {
        return (uint32_t)w + 1u;
    }
    return idx + kj_tape_word_step(tag);
}

kj_arr_iter_t kj_arr_iter_begin(kj_val_t arr) {
    if (!arr.doc || arr.idx >= arr.doc->tape_len ||
        kj_tape_tag(arr.doc->tape[arr.idx]) != KJ_TAG_ARR_START) {
        return (kj_arr_iter_t){ NULL, 0, 0 };
    }
    uint32_t end_idx = (uint32_t)arr.doc->tape[arr.idx];
    return (kj_arr_iter_t){ arr.doc, arr.idx + 1u, end_idx };
}

bool kj_arr_iter_next(kj_arr_iter_t* it, kj_val_t* out_val) {
    if (!it || !it->doc || it->cur >= it->end) return false;
    *out_val = (kj_val_t){ it->doc, it->cur };
    it->cur = kj_skip_value(it->doc, it->cur);
    return true;
}

kj_obj_iter_t kj_obj_iter_begin(kj_val_t obj) {
    if (!obj.doc || obj.idx >= obj.doc->tape_len ||
        kj_tape_tag(obj.doc->tape[obj.idx]) != KJ_TAG_OBJ_START) {
        return (kj_obj_iter_t){ NULL, 0, 0 };
    }
    uint32_t end_idx = (uint32_t)obj.doc->tape[obj.idx];
    return (kj_obj_iter_t){ obj.doc, obj.idx + 1u, end_idx };
}

bool kj_obj_iter_next(kj_obj_iter_t* it, kj_str_t* out_key, kj_val_t* out_val) {
    if (!it || !it->doc || it->cur >= it->end) return false;
    kj_val_t kv = { it->doc, it->cur };
    *out_key = kj_val_get_str(kv);
    uint32_t val_idx = it->cur + kj_tape_word_step(kj_tape_tag(it->doc->tape[it->cur]));
    *out_val = (kj_val_t){ it->doc, val_idx };
    it->cur = kj_skip_value(it->doc, val_idx);
    return true;
}

bool kj_obj_get(kj_val_t obj, const char* key, size_t key_len, kj_val_t* out_val) {
    kj_obj_iter_t it = kj_obj_iter_begin(obj);
    kj_str_t k;
    kj_val_t v;
    while (kj_obj_iter_next(&it, &k, &v)) {
        if (k.len == key_len && memcmp(k.ptr, key, key_len) == 0) {
            *out_val = v;
            return true;
        }
    }
    return false;
}
