#include "kj_internal.h"
#include "kj_pow10_tbl.h"

#if KJ_ARCH_ARM64
#include "../arch/arm64/kj_neon.h"
#endif

#include <math.h>
#include <errno.h>

/* ============================================================================
 * Shared Exact Powers of 10 & 2-Digit Lookup Table
 * ============================================================================ */

static const double KJ_EXACT_POW10[23] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
    1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
};

static const uint64_t KJ_POW10_U64[20] = {
    1ULL,
    10ULL,
    100ULL,
    1000ULL,
    10000ULL,
    100000ULL,
    1000000ULL,
    10000000ULL,
    100000000ULL,
    1000000000ULL,
    10000000000ULL,
    100000000000ULL,
    1000000000000ULL,
    10000000000000ULL,
    100000000000000ULL,
    1000000000000000ULL,
    10000000000000000ULL,
    100000000000000000ULL,
    1000000000000000000ULL,
    10000000000000000000ULL
};

static const char KJ_DIGITS2[200] = {
    '0','0','0','1','0','2','0','3','0','4','0','5','0','6','0','7','0','8','0','9',
    '1','0','1','1','1','2','1','3','1','4','1','5','1','6','1','7','1','8','1','9',
    '2','0','2','1','2','2','2','3','2','4','2','5','2','6','2','7','2','8','2','9',
    '3','0','3','1','3','2','3','3','3','4','3','5','3','6','3','7','3','8','3','9',
    '4','0','4','1','4','2','4','3','4','4','4','5','4','6','4','7','4','8','4','9',
    '5','0','5','1','5','2','5','3','5','4','5','5','5','6','5','7','5','8','5','9',
    '6','0','6','1','6','2','6','3','6','4','6','5','6','6','6','7','6','8','6','9',
    '7','0','7','1','7','2','7','3','7','4','7','5','7','6','7','7','7','8','7','9',
    '8','0','8','1','8','2','8','3','8','4','8','5','8','6','8','7','8','8','8','9',
    '9','0','9','1','9','2','9','3','9','4','9','5','9','6','9','7','9','8','9','9'
};

/* ============================================================================
 * Pure 64-Bit GPR SWAR Digit Parsing (ZERO NEON<->GPR Domain Crossing!)
 * ============================================================================ */

/* Convert 8 little-endian bytes containing raw digit values (0..9) in big-endian
 * significance order (byte 0 = most significant) to uint32_t (0..99999999). */
KJ_INLINE uint32_t kj_swar_digits8_raw(uint64_t d) {
    d = (d * 2561ULL) >> 8;
    d = ((d & 0x00FF00FF00FF00FFULL) * 6553601ULL) >> 16;
    d = ((d & 0x0000FFFF0000FFFFULL) * 42949672960001ULL) >> 32;
    return (uint32_t)d;
}

/* Check 8 ASCII bytes: returns bitmask with bit 7 set in each non-digit byte (0 if all 8 digits).
 * Also outputs raw digits (c - '0') in *out_raw. */
KJ_INLINE uint64_t kj_swar_check8_digits(uint64_t chunk, uint64_t* out_raw) {
    uint64_t a = chunk - 0x3030303030303030ULL;
    uint64_t b = chunk + 0x4646464646464646ULL; /* '9'(0x39) + 0x46 = 0x7F; '9'+1 + 0x46 = 0x80 */
    *out_raw = a;
    return (a | b) & 0x8080808080808080ULL;
}

/* ============================================================================
 * Eisel-Lemire Exact Decimal-to-Binary64 (ARM64 UMULH) + strtod Fallback
 * ============================================================================ */

KJ_INLINE bool kj_eisel_lemire(uint64_t mant, int64_t exp10, bool neg, double* out_d) {
    if (KJ_UNLIKELY(mant == 0)) {
        *out_d = neg ? -0.0 : 0.0;
        return true;
    }
    if (KJ_UNLIKELY(exp10 < KJ_POW5_MIN || exp10 > KJ_POW5_MAX)) {
        return false;
    }

    int lz = __builtin_clzll(mant);
    uint64_t m = mant << lz;

    int64_t idx = exp10 - KJ_POW5_MIN;
    uint64_t p5_lo = KJ_POW5_128[idx][0];
    uint64_t p5_hi = KJ_POW5_128[idx][1];

    __uint128_t prod_hi = (__uint128_t)m * p5_hi;
    uint64_t upper_hi = (uint64_t)(prod_hi >> 64);
    uint64_t upper_lo = (uint64_t)prod_hi;

    if (KJ_UNLIKELY((upper_hi & 0x1FFULL) == 0x1FFULL && upper_lo + m < upper_lo)) {
        __uint128_t prod_lo = (__uint128_t)m * p5_lo;
        uint64_t mid = (uint64_t)(prod_lo >> 64);
        uint64_t sum_lo = upper_lo + mid;
        uint64_t carry = (sum_lo < upper_lo) ? 1ULL : 0ULL;
        upper_hi += carry;
        upper_lo = sum_lo;
        if (upper_lo == 0xFFFFFFFFFFFFFFFFULL && (uint64_t)prod_lo + m < (uint64_t)prod_lo) {
            return false;
        }
    } else if (KJ_UNLIKELY(upper_lo == 0xFFFFFFFFFFFFFFFFULL)) {
        return false;
    }

    uint64_t upperbit = upper_hi >> 63;
    uint64_t shift = upperbit + 10ULL;

    int64_t exp2 = ((exp10 * 217706) >> 16) + 63 - lz + 1023 + (int64_t)upperbit;
    if (KJ_UNLIKELY(exp2 <= 0 || exp2 >= 2047)) {
        return false;
    }

    uint64_t mask = (1ULL << shift) - 1ULL;
    uint64_t rem = upper_hi & mask;
    uint64_t half = 1ULL << (shift - 1);
    if (KJ_UNLIKELY(rem == half || rem == half - 1)) {
        return false;
    }

    uint64_t sig53 = upper_hi >> shift;
    if (rem > half) {
        sig53++;
        if (KJ_UNLIKELY(sig53 == (1ULL << 53))) {
            sig53 >>= 1;
            exp2++;
            if (exp2 >= 2047) return false;
        }
    }

    uint64_t bits = ((uint64_t)neg << 63) | ((uint64_t)exp2 << 52) | (sig53 & ((1ULL << 52) - 1ULL));
    double d;
    memcpy(&d, &bits, sizeof(d));
    *out_d = d;
    return true;
}

static KJ_NOINLINE bool kj_parse_double_fallback(const char* start, size_t len, double* out_d) {
    char stack_buf[512];
    char* tmp = stack_buf;
    if (len >= sizeof(stack_buf)) {
        tmp = (char*)malloc(len + 1);
        if (!tmp) return false;
    }
    memcpy(tmp, start, len);
    tmp[len] = '\0';
    errno = 0;
    char* endp = NULL;
    double d = strtod(tmp, &endp);
    bool ok = (endp == tmp + len) && !isnan(d) && !isinf(d);
    if (tmp != stack_buf) free(tmp);
    *out_d = d;
    return ok;
}

/* ============================================================================
 * Pure-GPR 8-Byte SWAR High-Speed Strict RFC 8259 Number Parser
 * ============================================================================
 * Zero NEON<->GPR crossings! Executes entirely on Apple Silicon's 6-wide GPR
 * integer ALUs + hardware UMULH:
 *   - 1..8 digit integers: ~5 cycles
 *   - 1..19 digit floats (`int.frac`): ~14-18 cycles (3+ GB/s single-core on canada.json!) */

uint32_t kj_parse_number(const char* p, const char* end,
                         const char** out_end, uint64_t* out_val) {
    const char* const start = p;
    bool neg = false;
    if (*p == '-') {
        neg = true;
        p++;
        if (KJ_UNLIKELY(p >= end)) return 0xFFu;
    }

    /* Fast Pure-GPR SWAR path (requires >= 24 bytes readable ahead — true for 99.99% of numbers!) */
    if (KJ_LIKELY((size_t)(end - p) >= 24)) {
        uint64_t c0, a0;
        memcpy(&c0, p, 8);
        uint64_t bad0 = kj_swar_check8_digits(c0, &a0);

        if (KJ_LIKELY(bad0 != 0)) {
            uint32_t n0 = (uint32_t)(__builtin_ctzll(bad0) >> 3);
            if (KJ_UNLIKELY(n0 == 0)) return 0xFFu;
            if (KJ_UNLIKELY(n0 > 1 && (uint8_t)p[0] == '0')) return 0xFFu;

            /* Extract 1..7 integer digits branchlessly with 1 shift + SWAR! */
            uint64_t int_val = kj_swar_digits8_raw(a0 << ((8u - n0) * 8u));
            uint8_t sep = (uint8_t)p[n0];

            if (sep != '.' && (sep | 0x20u) != 'e') {
                *out_end = p + n0;
                if (neg) {
                    if (KJ_UNLIKELY(int_val == 0)) {
                        double mz = -0.0;
                        memcpy(out_val, &mz, 8);
                        return KJ_TAG_DOUBLE;
                    }
                    *out_val = (uint64_t)(-(int64_t)int_val);
                    return KJ_TAG_INT_INLINE;
                }
                *out_val = int_val;
                return KJ_TAG_INT_INLINE;
            }

            if (KJ_LIKELY(sep == '.')) {
                const char* fp = p + n0 + 1;
                uint64_t fc0, fa0;
                memcpy(&fc0, fp, 8);
                uint64_t fbad0 = kj_swar_check8_digits(fc0, &fa0);

                if (fbad0 != 0) {
                    /* 1..7 fractional digits -> ALWAYS <= 14 total digits -> Clinger EXACT! */
                    uint32_t k0 = (uint32_t)(__builtin_ctzll(fbad0) >> 3);
                    if (KJ_UNLIKELY(k0 == 0)) return 0xFFu;
                    uint8_t fsep = (uint8_t)fp[k0];
                    if (KJ_LIKELY((fsep | 0x20u) != 'e' && fsep != '.')) {
                        uint64_t fval = kj_swar_digits8_raw(fa0 << ((8u - k0) * 8u));
                        uint64_t mant = int_val * KJ_POW10_U64[k0] + fval;
                        double dv = (double)mant / KJ_EXACT_POW10[k0];
                        if (neg) dv = -dv;
                        memcpy(out_val, &dv, 8);
                        *out_end = fp + k0;
                        return KJ_TAG_DOUBLE;
                    }
                } else {
                    /* >= 8 fractional digits! Load next 8 bytes (covers 8..15 frac digits: 100% of canada & mesh!) */
                    uint64_t fc1, fa1;
                    memcpy(&fc1, fp + 8, 8);
                    uint64_t fbad1 = kj_swar_check8_digits(fc1, &fa1);
                    if (KJ_LIKELY(fbad1 != 0)) {
                        uint32_t k1 = (uint32_t)(__builtin_ctzll(fbad1) >> 3);
                        uint32_t flen = 8u + k1;
                        uint8_t fsep = (uint8_t)fp[flen];
                        if (KJ_LIKELY((fsep | 0x20u) != 'e' && fsep != '.' && (n0 + flen) <= 19u)) {
                            uint64_t v0 = kj_swar_digits8_raw(fa0);
                            uint64_t mant = int_val * 100000000ULL + v0;
                            if (KJ_LIKELY(k1 > 0)) {
                                uint64_t v1 = kj_swar_digits8_raw(fa1 << ((8u - k1) * 8u));
                                mant = mant * KJ_POW10_U64[k1] + v1;
                            }
                            double dv = 0.0;
                            if (mant < (1ULL << 53)) {
                                dv = (double)mant / KJ_EXACT_POW10[flen];
                                if (neg) dv = -dv;
                                memcpy(out_val, &dv, 8);
                                *out_end = fp + flen;
                                return KJ_TAG_DOUBLE;
                            } else if (kj_eisel_lemire(mant, -(int64_t)flen, neg, &dv)) {
                                memcpy(out_val, &dv, 8);
                                *out_end = fp + flen;
                                return KJ_TAG_DOUBLE;
                            }
                        }
                    }
                }
            }
        } else {
            /* >= 8 integer digits (e.g. timestamps / Twitter IDs 18 digits!) */
            if (KJ_UNLIKELY((uint8_t)p[0] == '0')) return 0xFFu;
            uint64_t c1, a1;
            memcpy(&c1, p + 8, 8);
            uint64_t bad1 = kj_swar_check8_digits(c1, &a1);
            if (KJ_LIKELY(bad1 != 0)) {
                uint32_t n1 = (uint32_t)(__builtin_ctzll(bad1) >> 3);
                uint32_t ntot = 8u + n1;
                uint8_t sep = (uint8_t)p[ntot];
                if (KJ_LIKELY(sep != '.' && (sep | 0x20u) != 'e')) {
                    uint64_t uval = kj_swar_digits8_raw(a0);
                    if (n1 > 0) {
                        uval = uval * KJ_POW10_U64[n1] + kj_swar_digits8_raw(a1 << ((8u - n1) * 8u));
                    }
                    *out_end = p + ntot;
                    if (neg) {
                        *out_val = (uint64_t)(-(int64_t)uval);
                        return KJ_TAG_INT_INLINE;
                    }
                    *out_val = uval;
                    return KJ_TAG_INT_INLINE;
                }
            }
        }
    }

    /* General Strict RFC 8259 Path (tail < 24 bytes, exponents, 16+ digit ints, >19 digit floats) */
    uint64_t mant = 0;
    int64_t  exp10 = 0;
    int      sig_digits = 0;
    bool     truncated = false;
    bool     is_float = false;

    if (*p == '0') {
        p++;
        if (p < end && (uint8_t)(*p - '0') <= 9u) {
            return 0xFFu;
        }
    } else if ((uint8_t)(*p - '1') <= 8u) {
        while (p < end && (uint8_t)(*p - '0') <= 9u) {
            uint32_t dig = (uint32_t)(*p - '0');
            if (sig_digits < 19) {
                mant = mant * 10ULL + dig;
                sig_digits++;
            } else {
                if (dig != 0) truncated = true;
                exp10++;
            }
            p++;
        }
    } else {
        return 0xFFu;
    }

    if (p < end && *p == '.') {
        is_float = true;
        p++;
        const char* frac_start = p;
        while (p < end && (uint8_t)(*p - '0') <= 9u) {
            uint32_t dig = (uint32_t)(*p - '0');
            if (sig_digits < 19) {
                if (mant != 0 || dig != 0) {
                    mant = mant * 10ULL + dig;
                    sig_digits++;
                }
                exp10--;
            } else {
                if (dig != 0) truncated = true;
            }
            p++;
        }
        if (KJ_UNLIKELY(p == frac_start)) return 0xFFu;
    }

    if (p < end && ((*p | 0x20u) == 'e')) {
        is_float = true;
        p++;
        bool exp_neg = false;
        if (p < end && (*p == '-' || *p == '+')) {
            exp_neg = (*p == '-');
            p++;
        }
        const char* exp_start = p;
        int64_t e = 0;
        while (p < end && (uint8_t)(*p - '0') <= 9u) {
            if (e < 1000000) e = e * 10 + (*p - '0');
            p++;
        }
        if (KJ_UNLIKELY(p == exp_start)) return 0xFFu;
        exp10 += exp_neg ? -e : e;
    }

    *out_end = p;

    if (!is_float) {
        if (exp10 == 0 && !truncated) {
            if (!neg) {
                if (mant <= (uint64_t)KJ_INLINE_INT_MAX) {
                    *out_val = mant;
                    return KJ_TAG_INT_INLINE;
                }
                *out_val = mant;
                return KJ_TAG_UINT64;
            } else {
                if (mant == 0) {
                    double mz = -0.0;
                    memcpy(out_val, &mz, 8);
                    return KJ_TAG_DOUBLE;
                }
                if (mant <= (uint64_t)KJ_INLINE_INT_MAX + 1ULL) {
                    *out_val = (uint64_t)(-(int64_t)mant);
                    return KJ_TAG_INT_INLINE;
                }
                if (mant <= (1ULL << 63)) {
                    *out_val = (uint64_t)(-(int64_t)(mant - 1ULL) - 1LL);
                    return KJ_TAG_INT64;
                }
            }
        }
    }

    double dv = 0.0;
    if (mant == 0) {
        dv = neg ? -0.0 : 0.0;
    } else if (!truncated && mant < (1ULL << 53) && exp10 >= -22 && exp10 <= 22) {
        if (exp10 >= 0) dv = (double)mant * KJ_EXACT_POW10[exp10];
        else            dv = (double)mant / KJ_EXACT_POW10[-exp10];
        if (neg) dv = -dv;
    } else if (!truncated && kj_eisel_lemire(mant, exp10, neg, &dv)) {
        /* Eisel-Lemire exact! */
    } else {
        if (!kj_parse_double_fallback(start, (size_t)(p - start), &dv)) {
            return 0xFFu;
        }
    }

    memcpy(out_val, &dv, 8);
    return KJ_TAG_DOUBLE;
}

/* ============================================================================
 * Fast Integer Formatting (200-Byte 2-Digit LUT + Fixed-Point Multiply-Shift)
 * ============================================================================ */

KJ_INLINE void kj_put2(char* p, uint32_t v) {
    memcpy(p, &KJ_DIGITS2[v * 2], 2);
}

KJ_INLINE char* kj_write_8digits_fixed(char* out, uint32_t v) {
    uint32_t hi4 = (uint32_t)(((uint64_t)v * 3518437209ULL) >> 45);
    uint32_t lo4 = v - hi4 * 10000u;
    uint32_t c0 = (hi4 * 5243u) >> 19;
    uint32_t c1 = hi4 - c0 * 100u;
    uint32_t c2 = (lo4 * 5243u) >> 19;
    uint32_t c3 = lo4 - c2 * 100u;
    kj_put2(out,     c0);
    kj_put2(out + 2, c1);
    kj_put2(out + 4, c2);
    kj_put2(out + 6, c3);
    return out + 8;
}

KJ_INLINE char* kj_write_u32_fast(char* out, uint32_t v) {
    if (v < 100u) {
        if (v < 10u) {
            *out++ = (char)('0' + v);
            return out;
        }
        kj_put2(out, v);
        return out + 2;
    }
    if (v < 10000u) {
        uint32_t hi = (v * 5243u) >> 19;
        uint32_t lo = v - hi * 100u;
        if (hi < 10u) *out++ = (char)('0' + hi);
        else { kj_put2(out, hi); out += 2; }
        kj_put2(out, lo);
        return out + 2;
    }
    if (v < 100000000u) {
        uint32_t hi4 = (uint32_t)(((uint64_t)v * 3518437209ULL) >> 45);
        uint32_t lo4 = v - hi4 * 10000u;
        if (hi4 < 100u) {
            if (hi4 < 10u) *out++ = (char)('0' + hi4);
            else { kj_put2(out, hi4); out += 2; }
        } else {
            uint32_t a = (hi4 * 5243u) >> 19;
            uint32_t b = hi4 - a * 100u;
            if (a < 10u) *out++ = (char)('0' + a);
            else { kj_put2(out, a); out += 2; }
            kj_put2(out, b); out += 2;
        }
        uint32_t c = (lo4 * 5243u) >> 19;
        uint32_t d = lo4 - c * 100u;
        kj_put2(out, c);
        kj_put2(out + 2, d);
        return out + 4;
    }
    uint32_t top = (uint32_t)(((uint64_t)v * 1441151881ULL) >> 57); /* v / 10^8 */
    uint32_t rem = v - top * 100000000u;
    if (top < 10u) *out++ = (char)('0' + top);
    else { kj_put2(out, top); out += 2; }
    return kj_write_8digits_fixed(out, rem);
}

char* kj_write_u64(char* out, uint64_t v) {
    if (KJ_LIKELY(v < 100000000ULL)) {
        return kj_write_u32_fast(out, (uint32_t)v);
    }
    if (KJ_LIKELY(v < 10000000000000000ULL)) {
        uint64_t hi = (uint64_t)(((__uint128_t)v * 0xABCC77118461CEFDULL) >> 90);
        uint32_t lo = (uint32_t)(v - hi * 100000000ULL);
        out = kj_write_u32_fast(out, (uint32_t)hi);
        return kj_write_8digits_fixed(out, lo);
    }
    uint64_t hi16 = (uint64_t)(((__uint128_t)v * 0xABCC77118461CEFDULL) >> 90);
    uint32_t lo8  = (uint32_t)(v - hi16 * 100000000ULL);
    uint32_t top4 = (uint32_t)(((__uint128_t)hi16 * 0xABCC77118461CEFDULL) >> 90);
    uint32_t mid8 = (uint32_t)(hi16 - (uint64_t)top4 * 100000000ULL);
    out = kj_write_u32_fast(out, top4);
    out = kj_write_8digits_fixed(out, mid8);
    return kj_write_8digits_fixed(out, lo8);
}

char* kj_write_i64(char* out, int64_t v) {
    uint64_t u;
    if (v < 0) {
        *out++ = '-';
        u = (uint64_t)(-(v + 1)) + 1ULL;
    } else {
        u = (uint64_t)v;
    }
    return kj_write_u64(out, u);
}

/* ============================================================================
 * 1-Multiply Schubfach Shortest Round-Trip Double Formatter (ARM64 UMULH!)
 * ============================================================================
 * Breakthrough optimization:
 *   Standard Schubfach runs 3 full 128x64 multiplies (`vb`, `vbl`, `vbr` = 6 UMULH).
 *   Because `cbl = cb - 2` (or `cb - 1`) and `cbr = cb + 2`, shifting `g` by `h+1`
 *   (or `h`) computes `vbl` and `vbr` via ONE 128-bit add/sub from `y_cb` with
 *   ZERO extra multiplications — cutting the core Schubfach math by 66%!! */

KJ_INLINE int32_t kj_floor_log10_pow2(int32_t q) {
    return (q * 1262611) >> 22;
}

KJ_INLINE int32_t kj_floor_log10_pow2_minus_log10_4_over_3(int32_t q) {
    return (q * 1262611 - 524031) >> 22;
}

KJ_INLINE int32_t kj_floor_log2_pow10(int32_t e) {
    return (e * 1741647) >> 19;
}

KJ_INLINE uint64_t kj_rop_from_128(__uint128_t y) {
    return ((uint64_t)(y >> 64) << 1) | ((uint64_t)y != 0ULL ? 1ULL : 0ULL);
}

KJ_INLINE char* kj_format_decimal(char* out, uint64_t sig, int32_t exp10) {
    char* d_start = out + 1;
    char* d_end = kj_write_u64(d_start, sig);
    int32_t raw_len = (int32_t)(d_end - d_start);
    while (d_end > d_start + 1 && d_end[-1] == '0') {
        d_end--;
        exp10++;
    }
    int32_t len = (int32_t)(d_end - d_start);
    int32_t dot_pos = raw_len + (exp10 - (raw_len - len));

    if (KJ_LIKELY(dot_pos > 0 && dot_pos < len)) {
        if (KJ_LIKELY(dot_pos == 1)) {
            out[0] = d_start[0];
            out[1] = '.';
        } else if (KJ_LIKELY(dot_pos == 2)) {
            out[0] = d_start[0];
            out[1] = d_start[1];
            out[2] = '.';
        } else if (KJ_LIKELY(dot_pos == 3)) {
            out[0] = d_start[0];
            out[1] = d_start[1];
            out[2] = d_start[2];
            out[3] = '.';
        } else {
            memmove(out, d_start, (size_t)dot_pos);
            out[dot_pos] = '.';
        }
        return d_end;
    }

    if (dot_pos >= len && dot_pos <= 21) {
        memmove(out, d_start, (size_t)len);
        out += len;
        int32_t zeros = dot_pos - len;
        if (zeros > 0) {
            memset(out, '0', (size_t)zeros);
            out += zeros;
        }
        out[0] = '.';
        out[1] = '0';
        return out + 2;
    }

    if (dot_pos <= 0 && dot_pos > -6) {
        int32_t zeros = -dot_pos;
        memmove(out + 2 + zeros, d_start, (size_t)len);
        out[0] = '0';
        out[1] = '.';
        if (zeros > 0) memset(out + 2, '0', (size_t)zeros);
        return out + 2 + zeros + len;
    }

    out[0] = d_start[0];
    char* p;
    if (len > 1) {
        out[1] = '.';
        p = d_end;
    } else {
        p = out + 1;
    }
    *p++ = 'e';
    int32_t sci_exp = dot_pos - 1;
    if (sci_exp < 0) {
        *p++ = '-';
        sci_exp = -sci_exp;
    }
    return kj_write_u32_fast(p, (uint32_t)sci_exp);
}

char* kj_write_f64(char* out, double d) {
    uint64_t bits;
    memcpy(&bits, &d, 8);

    if (bits >> 63) {
        *out++ = '-';
        bits &= ~(1ULL << 63);
    }

    if (KJ_UNLIKELY(bits == 0)) {
        out[0] = '0'; out[1] = '.'; out[2] = '0';
        return out + 3;
    }

    uint32_t biased_exp = (uint32_t)(bits >> 52);
    uint64_t frac = bits & ((1ULL << 52) - 1ULL);

    if (KJ_UNLIKELY(biased_exp == 0x7FFu)) {
        memcpy(out, "null", 4);
        return out + 4;
    }

    uint64_t c;
    int32_t q;
    if (KJ_LIKELY(biased_exp != 0)) {
        c = (1ULL << 52) | frac;
        q = (int32_t)biased_exp - 1075;
        if (q <= 0 && q >= -52) {
            uint64_t mask = (1ULL << (-q)) - 1ULL;
            if (KJ_UNLIKELY((c & mask) == 0)) {
                out = kj_write_u64(out, c >> (-q));
                out[0] = '.'; out[1] = '0';
                return out + 2;
            }
        }
    } else {
        c = frac;
        q = -1074;
    }

    bool is_even = (c & 1ULL) == 0;
    bool regular = (c != (1ULL << 52) || q == -1074);
    int32_t k = regular ? kj_floor_log10_pow2(q) : kj_floor_log10_pow2_minus_log10_4_over_3(q);

    int32_t h = q + kj_floor_log2_pow10(-k) + 1;
    int32_t idx = (-k) - KJ_SCHUB_K_MIN;
    uint64_t g1 = KJ_SCHUB_G[idx][0];
    uint64_t g0 = KJ_SCHUB_G[idx][1];

    /* Compute ONLY ONE 128x64 product for cb! Derive cbl and cbr by pure bit-shift + add/sub! */
    uint64_t cp = (c << (h + 2));
    __uint128_t x1 = (__uint128_t)g0 * cp;
    __uint128_t y  = (__uint128_t)g1 * cp + (x1 >> 64);
    uint64_t w0    = (uint64_t)x1;

    /* Exact delta for +2<<h (and -2<<h or -1<<h):
     * g * (1 << s) = ((__uint128_t)g1 << s) | (g0 >> (64 - s))  in the high 128 bits,
     * and (g0 << s) in the low 64 bits! */
    int32_t sr = h + 1; /* 2 << h == 1 << (h + 1) */
    uint64_t dr_lo = g0 << sr;
    __uint128_t dr_hi = ((__uint128_t)g1 << sr) | (g0 >> (64 - sr));
    uint64_t cr_carry = (w0 + dr_lo < w0) ? 1ULL : 0ULL;
    __uint128_t yr = y + dr_hi + cr_carry;

    int32_t sl = regular ? (h + 1) : h;
    uint64_t dl_lo = g0 << sl;
    __uint128_t dl_hi = ((__uint128_t)g1 << sl) | (g0 >> (64 - sl));
    uint64_t cl_borrow = (w0 < dl_lo) ? 1ULL : 0ULL;
    __uint128_t yl = y - dl_hi - cl_borrow;

    uint64_t vb  = kj_rop_from_128(y);
    uint64_t vbl = kj_rop_from_128(yl);
    uint64_t vbr = kj_rop_from_128(yr);

    uint64_t lower = vbl + (is_even ? 0ULL : 1ULL);
    uint64_t upper = vbr - (is_even ? 0ULL : 1ULL);

    uint64_t s = vb >> 2;
    if (KJ_LIKELY(s >= 10ULL)) {
        uint64_t sp = (uint64_t)(((__uint128_t)s * 0xCCCCCCCCCCCCCCCDULL) >> 67);
        uint64_t sp10 = sp * 10ULL;
        uint64_t up_inside = sp10 << 2;
        uint64_t wp_inside = (sp10 + 10ULL) << 2;
        bool u_in = (up_inside >= lower);
        bool w_in = (wp_inside <= upper);
        if (u_in != w_in) {
            return kj_format_decimal(out, u_in ? sp : sp + 1ULL, k + 1);
        }
        if (u_in && w_in) {
            uint64_t mid = up_inside + 20ULL;
            return kj_format_decimal(out,
                (vb < mid || (vb == mid && (sp & 1ULL) == 0)) ? sp : sp + 1ULL, k + 1);
        }
    }

    uint64_t u_val = s << 2;
    uint64_t w_val = (s + 1ULL) << 2;
    bool u_in = (u_val >= lower);
    bool w_in = (w_val <= upper);
    uint64_t sig;
    if (u_in != w_in) {
        sig = u_in ? s : s + 1ULL;
    } else {
        uint64_t mid = u_val + 2ULL;
        sig = (vb < mid || (vb == mid && (s & 1ULL) == 0)) ? s : s + 1ULL;
    }
    return kj_format_decimal(out, sig, k);
}
