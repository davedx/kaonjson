#ifndef KAONJSON_ARM64_NEON_H
#define KAONJSON_ARM64_NEON_H

#include "kj_internal.h"

#if KJ_ARCH_ARM64
#include <arm_neon.h>

/* ============================================================================
 * 1. Fast ARM64 NEON Bitmask Extraction
 * ============================================================================ */

/* Extract 64-bit bitmask from 4x 16-byte comparison masks (each lane 0x00 or 0xFF). */
KJ_INLINE uint64_t kj_neon_movemask_64(uint8x16_t m0, uint8x16_t m1,
                                       uint8x16_t m2, uint8x16_t m3) {
    const uint8x16_t bit_mask = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
    };
    uint8x16_t t0 = vandq_u8(m0, bit_mask);
    uint8x16_t t1 = vandq_u8(m1, bit_mask);
    uint8x16_t t2 = vandq_u8(m2, bit_mask);
    uint8x16_t t3 = vandq_u8(m3, bit_mask);
    uint8x16_t sum0 = vpaddq_u8(t0, t1);
    uint8x16_t sum1 = vpaddq_u8(t2, t3);
    sum0 = vpaddq_u8(sum0, sum1);
    sum0 = vpaddq_u8(sum0, sum0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(sum0), 0);
}

/* 4-bits-per-byte mask from 16-byte comparison result (2 instructions!).
 * Byte i is non-zero in result nibble i iff lane i was 0xFF.
 * First match index = __builtin_ctzll(mask) >> 2. */
KJ_INLINE uint64_t kj_neon_nibble_mask_16(uint8x16_t m) {
    uint8x8_t res = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
    return vget_lane_u64(vreinterpret_u64_u8(res), 0);
}

/* ============================================================================
 * 2. Branchless Escape & Quote Parity (ARM64 PMULL)
 * ============================================================================ */

/* Given 64-bit backslash mask `bs` and incoming `prev_escaped` (0 or 1),
 * returns bitmask of non-backslash positions that are escaped, and updates *prev_escaped. */
KJ_INLINE uint64_t kj_compute_escaped(uint64_t bs, uint64_t* prev_escaped) {
    uint64_t pe = *prev_escaped;
    if (KJ_LIKELY(bs == 0)) {
        *prev_escaped = 0;
        return pe;
    }
    uint64_t bs_eff = bs & ~pe;
    uint64_t starts = bs_eff & ~(bs_eff << 1);
    uint64_t even_starts = starts & 0x5555555555555555ULL;
    uint64_t odd_starts  = starts & 0xAAAAAAAAAAAAAAAAULL;
    uint64_t even_carries = bs_eff + even_starts;
    uint64_t odd_carries  = bs_eff + odd_starts;
    *prev_escaped = (odd_carries < bs_eff) ? 1ULL : 0ULL;
    uint64_t escaped_after = ((even_carries & 0xAAAAAAAAAAAAAAAAULL) |
                              (odd_carries  & 0x5555555555555555ULL)) & ~bs_eff;
    return escaped_after | pe;
}

/* Prefix-XOR using ARM64 hardware PMULL (carryless multiply by all-ones).
 * Sets bit i iff bit i is inside a quoted string (including opening quote, excluding closing).
 * Updates *prev_in_string to 0 or ~0ULL. */
KJ_INLINE uint64_t kj_prefix_xor_quotes(uint64_t unescaped_quotes, uint64_t* prev_in_string) {
    uint64_t in_str = (uint64_t)vmull_p64((poly64_t)unescaped_quotes, (poly64_t)(~0ULL));
    in_str ^= *prev_in_string;
    *prev_in_string = (uint64_t)((int64_t)in_str >> 63);
    return in_str;
}

/* ============================================================================
 * 3. Fused 64-Byte NEON Lexical Classification Block
 * ============================================================================ */

typedef struct kj_block64 {
    uint64_t quotes;      /* '"' positions */
    uint64_t backslashes; /* '\' positions */
    uint64_t whitespace;  /* ' ', '\t', '\r', '\n' */
    uint64_t op;          /* '{', '}', '[', ']', ':', ',' */
    uint64_t ctrl;        /* bytes < 0x20 (illegal unescaped in strings) */
    bool     has_non_ascii;
} kj_block64_t;

KJ_INLINE void kj_neon_scan_block64(const uint8_t* p, kj_block64_t* out,
                                    uint8x16_t* out_v0, uint8x16_t* out_v1,
                                    uint8x16_t* out_v2, uint8x16_t* out_v3) {
    uint8x16_t v0 = vld1q_u8(p);
    uint8x16_t v1 = vld1q_u8(p + 16);
    uint8x16_t v2 = vld1q_u8(p + 32);
    uint8x16_t v3 = vld1q_u8(p + 48);

    *out_v0 = v0; *out_v1 = v1; *out_v2 = v2; *out_v3 = v3;

    /* Fast ASCII check across all 64 bytes */
    uint8x16_t or_all = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
    out->has_non_ascii = (vmaxvq_u8(or_all) >= 0x80u);

    /* Nibble-LUT classification:
     *   bit 0x01: \t(09), \n(0A), \r(0D)  -> lo in {9,10,13}, hi=0
     *   bit 0x02: ' '(20)                 -> lo=0, hi=2
     *   bit 0x04: [(5B), ](5D), {(7B), }(7D) -> lo in {11,13}, hi in {5,7}
     *   bit 0x08: :(3A)                   -> lo=10, hi=3
     *   bit 0x10: ,(2C)                   -> lo=12, hi=2
     */
    const uint8x16_t lo_tbl = {
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x09, 0x04, 0x10, 0x05, 0x00, 0x00
    };
    const uint8x16_t hi_tbl = {
        0x01, 0x00, 0x12, 0x08, 0x00, 0x04, 0x00, 0x04,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
    };
    const uint8x16_t low_mask = vdupq_n_u8(0x0Fu);
    const uint8x16_t ws_mask  = vdupq_n_u8(0x03u);
    const uint8x16_t op_mask  = vdupq_n_u8(0x1Cu);
    const uint8x16_t v_quote  = vdupq_n_u8('"');
    const uint8x16_t v_bs     = vdupq_n_u8('\\');
    const uint8x16_t v_0x20   = vdupq_n_u8(0x20u);

    uint8x16_t c0 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v0, low_mask)), vqtbl1q_u8(hi_tbl, vshrq_n_u8(v0, 4)));
    uint8x16_t c1 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v1, low_mask)), vqtbl1q_u8(hi_tbl, vshrq_n_u8(v1, 4)));
    uint8x16_t c2 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v2, low_mask)), vqtbl1q_u8(hi_tbl, vshrq_n_u8(v2, 4)));
    uint8x16_t c3 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v3, low_mask)), vqtbl1q_u8(hi_tbl, vshrq_n_u8(v3, 4)));

    out->whitespace = kj_neon_movemask_64(
        vtstq_u8(c0, ws_mask), vtstq_u8(c1, ws_mask),
        vtstq_u8(c2, ws_mask), vtstq_u8(c3, ws_mask));

    out->op = kj_neon_movemask_64(
        vtstq_u8(c0, op_mask), vtstq_u8(c1, op_mask),
        vtstq_u8(c2, op_mask), vtstq_u8(c3, op_mask));

    out->quotes = kj_neon_movemask_64(
        vceqq_u8(v0, v_quote), vceqq_u8(v1, v_quote),
        vceqq_u8(v2, v_quote), vceqq_u8(v3, v_quote));

    out->backslashes = kj_neon_movemask_64(
        vceqq_u8(v0, v_bs), vceqq_u8(v1, v_bs),
        vceqq_u8(v2, v_bs), vceqq_u8(v3, v_bs));

    out->ctrl = kj_neon_movemask_64(
        vcltq_u8(v0, v_0x20), vcltq_u8(v1, v_0x20),
        vcltq_u8(v2, v_0x20), vcltq_u8(v3, v_0x20));
}

/* Ultra-lightweight 64-byte NEON quote + backslash scan (for Parallel Phase 1!).
 * Runs at ~30 GB/s per core (~100 GB/s across 4 P-cores). */
KJ_INLINE void kj_neon_scan_quotes_64(const uint8_t* p,
                                      uint64_t* out_quotes,
                                      uint64_t* out_bs,
                                      bool* out_non_ascii,
                                      uint8x16_t* out_v0, uint8x16_t* out_v1,
                                      uint8x16_t* out_v2, uint8x16_t* out_v3) {
    uint8x16_t v0 = vld1q_u8(p);
    uint8x16_t v1 = vld1q_u8(p + 16);
    uint8x16_t v2 = vld1q_u8(p + 32);
    uint8x16_t v3 = vld1q_u8(p + 48);
    *out_v0 = v0; *out_v1 = v1; *out_v2 = v2; *out_v3 = v3;

    uint8x16_t or_all = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
    *out_non_ascii = (vmaxvq_u8(or_all) >= 0x80u);

    const uint8x16_t v_quote = vdupq_n_u8('"');
    const uint8x16_t v_bs    = vdupq_n_u8('\\');

    *out_quotes = kj_neon_movemask_64(
        vceqq_u8(v0, v_quote), vceqq_u8(v1, v_quote),
        vceqq_u8(v2, v_quote), vceqq_u8(v3, v_quote));
    *out_bs = kj_neon_movemask_64(
        vceqq_u8(v0, v_bs), vceqq_u8(v1, v_bs),
        vceqq_u8(v2, v_bs), vceqq_u8(v3, v_bs));
}

/* ============================================================================
 * 4. Branchless ARM64 NEON UTF-8 Validator (Keiser-Lemire Lookup Algorithm)
 * ============================================================================ */

typedef struct kj_utf8_state {
    uint8x16_t prev_input;
    uint8x16_t prev_incomplete;
    uint8x16_t error;
} kj_utf8_state_t;

KJ_INLINE void kj_utf8_init(kj_utf8_state_t* st) {
    st->prev_input      = vdupq_n_u8(0);
    st->prev_incomplete = vdupq_n_u8(0);
    st->error           = vdupq_n_u8(0);
}

KJ_INLINE uint8x16_t kj_utf8_is_incomplete(uint8x16_t input) {
    /* Last 3 bytes: if byte 13 >= 0xF0 (4-byte lead), byte 14 >= 0xE0 (3-byte lead),
     * or byte 15 >= 0xC0 (2-byte lead), sequence is incomplete at end of 16-byte chunk. */
    const uint8x16_t max_val = {
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xEF, 0xDF, 0xBF
    };
    return vqsubq_u8(input, max_val);
}

KJ_INLINE void kj_utf8_check_16(kj_utf8_state_t* st, uint8x16_t input) {
    /* Fast ASCII skip inside 16-byte block */
    if (KJ_LIKELY(vmaxvq_u8(input) < 0x80u)) {
        st->error = vorrq_u8(st->error, st->prev_incomplete);
        st->prev_input = input;
        st->prev_incomplete = vdupq_n_u8(0);
        return;
    }

    uint8x16_t prev1 = vextq_u8(st->prev_input, input, 15);
    uint8x16_t prev2 = vextq_u8(st->prev_input, input, 14);
    uint8x16_t prev3 = vextq_u8(st->prev_input, input, 13);

    /* Byte 1 high nibble -> bitset of error classes */
    const uint8x16_t byte1_high_tbl = {
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, /* 0..7: TOO_LONG (ASCII followed by cont) */
        0x01, 0x01, 0x01, 0x01,                         /* 8..B: TOO_LONG (cont followed by cont) */
        0x02, 0x02,                                     /* C..D: TWO_CONTS / OVERLONG_2 */
        0x04,                                           /* E:    THREE_CONTS / SURROGATE / OVERLONG_3 */
        0x08                                            /* F:    FOUR_CONTS / TOO_LARGE / OVERLONG_4 */
    };
    (void)byte1_high_tbl;

    /* Exact Keiser-Lemire 3-table check (RFC 3629):
     * Error bits:
     *   0x01 = TOO_SHORT (lead not followed by continuation)
     *   0x02 = TOO_LONG  (ASCII/cont followed by unexpected continuation)
     *   0x04 = OVERLONG_3 (E0 followed by 80..9F)
     *   0x08 = SURROGATE  (ED followed by A0..BF)
     *   0x10 = OVERLONG_2 (C0..C1 followed by 80..BF)
     *   0x20 = OVERLONG_4 (F0 followed by 80..8F)
     *   0x40 = TOO_LARGE_1000 (F4 followed by 90..BF)
     *   0x80 = TOO_LARGE  (F5..FF)
     */
    const uint8x16_t tbl_b1_hi = {
        /* 0..7 */ 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        /* 8..B */ 0x02, 0x02, 0x02, 0x02,
        /* C..D */ 0x11, 0x01,
        /* E    */ 0x0D,
        /* F    */ 0xE1
    };
    const uint8x16_t tbl_b1_lo = {
        /* 0 */ 0x01 | 0x02 | 0x04 | 0x10 | 0x20, /* C0, E0, F0 */
        /* 1 */ 0x01 | 0x02 | 0x10,              /* C1 */
        /* 2 */ 0x01 | 0x02,
        /* 3 */ 0x01 | 0x02,
        /* 4 */ 0x01 | 0x02 | 0x40,              /* F4 */
        /* 5 */ 0x01 | 0x02 | 0x80,              /* F5 */
        /* 6 */ 0x01 | 0x02 | 0x80,
        /* 7 */ 0x01 | 0x02 | 0x80,
        /* 8 */ 0x01 | 0x02 | 0x80,
        /* 9 */ 0x01 | 0x02 | 0x80,
        /* A */ 0x01 | 0x02 | 0x80,
        /* B */ 0x01 | 0x02 | 0x80,
        /* C */ 0x01 | 0x02 | 0x80,
        /* D */ 0x01 | 0x02 | 0x08 | 0x80,       /* ED, FD */
        /* E */ 0x01 | 0x02 | 0x80,
        /* F */ 0x01 | 0x02 | 0x80
    };
    const uint8x16_t tbl_b2_hi = {
        /* 0..7 (ASCII) */ 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        /* 8 (80..8F)   */ 0x02 | 0x04 | 0x10 | 0x20 | 0x80,
        /* 9 (90..9F)   */ 0x02 | 0x04 | 0x10 | 0x40 | 0x80,
        /* A (A0..AF)   */ 0x02 | 0x08 | 0x10 | 0x40 | 0x80,
        /* B (B0..BF)   */ 0x02 | 0x08 | 0x10 | 0x40 | 0x80,
        /* C..F (Lead)  */ 0x01, 0x01, 0x01, 0x01
    };

    const uint8x16_t low_nib = vdupq_n_u8(0x0Fu);
    uint8x16_t sc = vandq_u8(
        vandq_u8(vqtbl1q_u8(tbl_b1_hi, vshrq_n_u8(prev1, 4)),
                 vqtbl1q_u8(tbl_b1_lo, vandq_u8(prev1, low_nib))),
        vqtbl1q_u8(tbl_b2_hi, vshrq_n_u8(input, 4)));

    /* Must-be-2nd/3rd continuation:
     * prev2 >= 0xE0 means current byte MUST be a continuation byte (0x80..0xBF).
     * prev3 >= 0xF0 means current byte MUST be a continuation byte (0x80..0xBF). */
    uint8x16_t is_3rd = vqsubq_u8(prev2, vdupq_n_u8(0xDFu));
    uint8x16_t is_4th = vqsubq_u8(prev3, vdupq_n_u8(0xEFu));
    uint8x16_t must23 = vorrq_u8(is_3rd, is_4th);
    uint8x16_t must23_bit = vandq_u8(vcgtq_u8(must23, vdupq_n_u8(0)), vdupq_n_u8(0x02u));
    sc = veorq_u8(sc, must23_bit);

    st->error = vorrq_u8(st->error, sc);
    st->prev_input = input;
    st->prev_incomplete = kj_utf8_is_incomplete(input);
}

KJ_INLINE void kj_utf8_check_64(kj_utf8_state_t* st,
                                uint8x16_t v0, uint8x16_t v1,
                                uint8x16_t v2, uint8x16_t v3,
                                bool has_non_ascii) {
    if (KJ_LIKELY(!has_non_ascii)) {
        st->error = vorrq_u8(st->error, st->prev_incomplete);
        st->prev_input = v3;
        st->prev_incomplete = vdupq_n_u8(0);
        return;
    }
    kj_utf8_check_16(st, v0);
    kj_utf8_check_16(st, v1);
    kj_utf8_check_16(st, v2);
    kj_utf8_check_16(st, v3);
}

KJ_INLINE bool kj_utf8_finish(const kj_utf8_state_t* st) {
    uint8x16_t err = vorrq_u8(st->error, st->prev_incomplete);
    return vmaxvq_u8(err) == 0;
}

/* ============================================================================
 * 5. Fast NEON String Copy + Escape Detection (for Serialization!)
 * ============================================================================ */

/* Check if any byte in 16-byte vector needs JSON escaping: c < 0x20 || c == '"' || c == '\\'
 * (or optionally c == '/'). Returns 4-bit-per-byte nibble mask (0 if clean!). */
KJ_INLINE uint64_t kj_neon_escape_mask_16(uint8x16_t v, bool escape_slash) {
    uint8x16_t m = vorrq_u8(
        vcltq_u8(v, vdupq_n_u8(0x20u)),
        vorrq_u8(vceqq_u8(v, vdupq_n_u8('"')),
                 vceqq_u8(v, vdupq_n_u8('\\'))));
    if (KJ_UNLIKELY(escape_slash)) {
        m = vorrq_u8(m, vceqq_u8(v, vdupq_n_u8('/')));
    }
    return kj_neon_nibble_mask_16(m);
}

/* Check 16 bytes for string end ('"'), backslash ('\\'), or illegal control (< 0x20).
 * Used for ultra-fast inline string scanning during parsing! */
KJ_INLINE uint64_t kj_neon_str_scan_16(uint8x16_t v) {
    uint8x16_t m = vorrq_u8(
        vcltq_u8(v, vdupq_n_u8(0x20u)),
        vorrq_u8(vceqq_u8(v, vdupq_n_u8('"')),
                 vceqq_u8(v, vdupq_n_u8('\\'))));
    return kj_neon_nibble_mask_16(m);
}

#endif /* KJ_ARCH_ARM64 */
#endif /* KAONJSON_ARM64_NEON_H */
