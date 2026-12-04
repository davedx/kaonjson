#include "kj_internal.h"

#if KJ_ARCH_ARM64
#include "../arch/arm64/kj_neon.h"
#endif

/* ============================================================================
 * Fast Standalone UTF-8 Validation (NEON ASCII Fast-Path + Keiser-Lemire DFA)
 * ============================================================================ */

static bool kj_validate_utf8_scalar(const uint8_t* s, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t c = s[i];
        if (KJ_LIKELY(c < 0x80u)) {
            i++;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1 >= len || (s[i + 1] & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 2 >= len) return false;
            uint8_t c1 = s[i + 1], c2 = s[i + 2];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            if (c == 0xE0u && c1 < 0xA0u) return false; /* Overlong */
            if (c == 0xEDu && c1 >= 0xA0u) return false; /* Surrogate */
            i += 3;
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 3 >= len) return false;
            uint8_t c1 = s[i + 1], c2 = s[i + 2], c3 = s[i + 3];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
            if (c == 0xF0u && c1 < 0x90u) return false; /* Overlong */
            if (c == 0xF4u && c1 >= 0x90u) return false; /* > U+10FFFF */
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

bool kj_validate_utf8(const uint8_t* data, size_t len) {
#if KJ_ARCH_ARM64
    if (len >= 64) {
        kj_utf8_state_t st;
        kj_utf8_init(&st);
        size_t i = 0;
        for (; i + 64 <= len; i += 64) {
            uint8x16_t v0 = vld1q_u8(data + i);
            uint8x16_t v1 = vld1q_u8(data + i + 16);
            uint8x16_t v2 = vld1q_u8(data + i + 32);
            uint8x16_t v3 = vld1q_u8(data + i + 48);
            uint8x16_t or_all = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
            bool non_ascii = (vmaxvq_u8(or_all) >= 0x80u);
            kj_utf8_check_64(&st, v0, v1, v2, v3, non_ascii);
        }
        /* Handle remaining tail (0..63 bytes) padded with zeros */
        if (i < len) {
            uint8_t tail[64];
            memset(tail, 0, sizeof(tail));
            size_t rem = len - i;
            memcpy(tail, data + i, rem);
            for (size_t j = 0; j < rem; j += 16) {
                kj_utf8_check_16(&st, vld1q_u8(tail + j));
            }
        }
        return kj_utf8_finish(&st);
    }
#endif
    return kj_validate_utf8_scalar(data, len);
}

/* ============================================================================
 * Fast JSON String Unescaping (RFC 8259 + Full UTF-16 Surrogate Pair Support)
 * ============================================================================ */

static const uint8_t KJ_HEX_LUT[256] = {
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
      0,  1,  2,  3,  4,  5,  6,  7,  8,  9,255,255,255,255,255,255,
    255, 10, 11, 12, 13, 14, 15,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255, 10, 11, 12, 13, 14, 15,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255
};

KJ_INLINE int32_t kj_parse_hex4(const uint8_t* p) {
    uint8_t h0 = KJ_HEX_LUT[p[0]];
    uint8_t h1 = KJ_HEX_LUT[p[1]];
    uint8_t h2 = KJ_HEX_LUT[p[2]];
    uint8_t h3 = KJ_HEX_LUT[p[3]];
    if (KJ_UNLIKELY((h0 | h1 | h2 | h3) == 255u)) return -1;
    return ((int32_t)h0 << 12) | ((int32_t)h1 << 8) | ((int32_t)h2 << 4) | (int32_t)h3;
}

KJ_INLINE char* kj_encode_utf8(char* out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        *out++ = (char)cp;
    } else if (cp <= 0x7FFu) {
        *out++ = (char)(0xC0u | (cp >> 6));
        *out++ = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0xFFFFu) {
        *out++ = (char)(0xE0u | (cp >> 12));
        *out++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *out++ = (char)(0x80u | (cp & 0x3Fu));
    } else {
        *out++ = (char)(0xF0u | (cp >> 18));
        *out++ = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        *out++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *out++ = (char)(0x80u | (cp & 0x3Fu));
    }
    return out;
}

size_t kj_unescape_string(const char* src, size_t raw_len, char* dst) {
    const uint8_t* p = (const uint8_t*)src;
    const uint8_t* end = p + raw_len;
    char* out = dst;

    while (p < end) {
#if KJ_ARCH_ARM64
        /* Copy 16 bytes at a time until backslash or control char */
        while (p + 16 <= end) {
            uint8x16_t v = vld1q_u8(p);
            uint8x16_t m = vorrq_u8(vceqq_u8(v, vdupq_n_u8('\\')),
                                    vcltq_u8(v, vdupq_n_u8(0x20u)));
            uint64_t bits = kj_neon_nibble_mask_16(m);
            vst1q_u8((uint8_t*)out, v);
            if (KJ_LIKELY(bits == 0)) {
                p += 16;
                out += 16;
            } else {
                uint32_t off = (uint32_t)(__builtin_ctzll(bits) >> 2);
                p += off;
                out += off;
                goto handle_special;
            }
        }
#endif
        while (p < end && *p != '\\') {
            if (KJ_UNLIKELY(*p < 0x20u)) return (size_t)-1;
            *out++ = (char)*p++;
        }
        if (p >= end) break;

#if KJ_ARCH_ARM64
handle_special:
#endif
        if (KJ_UNLIKELY(*p < 0x20u)) return (size_t)-1;
        /* *p == '\\' */
        p++;
        if (KJ_UNLIKELY(p >= end)) return (size_t)-1;
        uint8_t esc = *p++;
        switch (esc) {
            case '"':  *out++ = '"';  break;
            case '\\': *out++ = '\\'; break;
            case '/':  *out++ = '/';  break;
            case 'b':  *out++ = '\b'; break;
            case 'f':  *out++ = '\f'; break;
            case 'n':  *out++ = '\n'; break;
            case 'r':  *out++ = '\r'; break;
            case 't':  *out++ = '\t'; break;
            case 'u': {
                if (KJ_UNLIKELY(p + 4 > end)) return (size_t)-1;
                int32_t cp = kj_parse_hex4(p);
                if (KJ_UNLIKELY(cp < 0)) return (size_t)-1;
                p += 4;
                if (KJ_UNLIKELY(cp >= 0xD800 && cp <= 0xDFFF)) {
                    /* Must be a valid high surrogate followed by \uDC00..\uDFFF */
                    if (cp >= 0xDC00) return (size_t)-1; /* Unpaired low surrogate */
                    if (p + 6 > end || p[0] != '\\' || p[1] != 'u') return (size_t)-1;
                    int32_t low = kj_parse_hex4(p + 2);
                    if (low < 0xDC00 || low > 0xDFFF) return (size_t)-1;
                    p += 6;
                    uint32_t full = 0x10000u + (((uint32_t)(cp - 0xD800) << 10) | (uint32_t)(low - 0xDC00));
                    out = kj_encode_utf8(out, full);
                } else {
                    out = kj_encode_utf8(out, (uint32_t)cp);
                }
                break;
            }
            default:
                return (size_t)-1;
        }
    }
    return (size_t)(out - dst);
}

/* ============================================================================
 * Ultra-Fast NEON JSON String Escaping Emitter (for Serialization!)
 * ============================================================================ */

static const char KJ_HEX_UPPER[16] = "0123456789ABCDEF";

KJ_INLINE char* kj_emit_one_escape(char* dst, uint8_t c) {
    switch (c) {
        case '"':  dst[0] = '\\'; dst[1] = '"';  return dst + 2;
        case '\\': dst[0] = '\\'; dst[1] = '\\'; return dst + 2;
        case '/':  dst[0] = '\\'; dst[1] = '/';  return dst + 2;
        case '\b': dst[0] = '\\'; dst[1] = 'b';  return dst + 2;
        case '\f': dst[0] = '\\'; dst[1] = 'f';  return dst + 2;
        case '\n': dst[0] = '\\'; dst[1] = 'n';  return dst + 2;
        case '\r': dst[0] = '\\'; dst[1] = 'r';  return dst + 2;
        case '\t': dst[0] = '\\'; dst[1] = 't';  return dst + 2;
        default:
            dst[0] = '\\';
            dst[1] = 'u';
            dst[2] = '0';
            dst[3] = '0';
            dst[4] = KJ_HEX_UPPER[c >> 4];
            dst[5] = KJ_HEX_UPPER[c & 0x0Fu];
            return dst + 6;
    }
}

char* kj_emit_escaped_string(char* dst, const char* src, size_t len, bool escape_slash) {
    const uint8_t* p = (const uint8_t*)src;
    const uint8_t* end = p + len;

#if KJ_ARCH_ARM64
    /* 64-byte unrolled NEON fast path for long strings (gsoc-2018.json, etc.) */
    if (len >= 64 && !escape_slash) {
        const uint8x16_t v_0x20  = vdupq_n_u8(0x20u);
        const uint8x16_t v_quote = vdupq_n_u8('"');
        const uint8x16_t v_bs    = vdupq_n_u8('\\');
        while (p + 64 <= end) {
            uint8x16_t v0 = vld1q_u8(p);
            uint8x16_t v1 = vld1q_u8(p + 16);
            uint8x16_t v2 = vld1q_u8(p + 32);
            uint8x16_t v3 = vld1q_u8(p + 48);

            uint8x16_t m0 = vorrq_u8(vcltq_u8(v0, v_0x20), vorrq_u8(vceqq_u8(v0, v_quote), vceqq_u8(v0, v_bs)));
            uint8x16_t m1 = vorrq_u8(vcltq_u8(v1, v_0x20), vorrq_u8(vceqq_u8(v1, v_quote), vceqq_u8(v1, v_bs)));
            uint8x16_t m2 = vorrq_u8(vcltq_u8(v2, v_0x20), vorrq_u8(vceqq_u8(v2, v_quote), vceqq_u8(v2, v_bs)));
            uint8x16_t m3 = vorrq_u8(vcltq_u8(v3, v_0x20), vorrq_u8(vceqq_u8(v3, v_quote), vceqq_u8(v3, v_bs)));

            uint8x16_t m_all = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
            if (KJ_LIKELY(vmaxvq_u8(m_all) == 0)) {
                vst1q_u8((uint8_t*)dst, v0);
                vst1q_u8((uint8_t*)dst + 16, v1);
                vst1q_u8((uint8_t*)dst + 32, v2);
                vst1q_u8((uint8_t*)dst + 48, v3);
                p += 64;
                dst += 64;
            } else {
                break;
            }
        }
    }

    /* 16-byte NEON loop */
    while (p + 16 <= end) {
        uint8x16_t v = vld1q_u8(p);
        uint64_t mask = kj_neon_escape_mask_16(v, escape_slash);
        vst1q_u8((uint8_t*)dst, v);
        if (KJ_LIKELY(mask == 0)) {
            p += 16;
            dst += 16;
        } else {
            uint32_t off = (uint32_t)(__builtin_ctzll(mask) >> 2);
            dst += off;
            p += off;
            dst = kj_emit_one_escape(dst, *p++);
        }
    }
#endif

    /* Scalar tail (< 16 bytes) */
    while (p < end) {
        uint8_t c = *p++;
        if (KJ_UNLIKELY(c < 0x20u || c == '"' || c == '\\' || (escape_slash && c == '/'))) {
            dst = kj_emit_one_escape(dst, c);
        } else {
            *dst++ = (char)c;
        }
    }
    return dst;
}
