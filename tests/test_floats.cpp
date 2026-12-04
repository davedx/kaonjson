#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <cfloat>
#include <string>
#include <vector>
#include <fstream>
#include <regex>

extern "C" {
#include "kj_internal.h"
}
#include "yyjson.h"
#include "float_adversarial_vectors.h"

static uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

static uint64_t d2bits(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }
static double bits2d(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }

/* Extract canonical (significand_digits, exp10) from a JSON float string */
static bool extract_decimal(const char* s, std::string& digits, int& exp10) {
    digits.clear();
    exp10 = 0;
    const char* p = s;
    if (*p == '-') p++;
    bool seen_dot = false;
    int frac_digits = 0;
    while (*p && *p != 'e' && *p != 'E') {
        if (*p == '.') { seen_dot = true; p++; continue; }
        if (*p < '0' || *p > '9') return false;
        digits.push_back(*p);
        if (seen_dot) frac_digits++;
        p++;
    }
    int e = 0;
    if (*p == 'e' || *p == 'E') {
        p++;
        bool eneg = false;
        if (*p == '-') { eneg = true; p++; }
        else if (*p == '+') p++;
        while (*p >= '0' && *p <= '9') { e = e * 10 + (*p - '0'); p++; }
        if (eneg) e = -e;
    }
    if (*p != '\0') return false;
    exp10 = e - frac_digits;
    /* Strip leading zeros */
    size_t first_nz = digits.find_first_not_of('0');
    if (first_nz == std::string::npos) {
        digits = "0";
        exp10 = 0;
        return true;
    }
    digits.erase(0, first_nz);
    /* Strip trailing zeros */
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
        exp10++;
    }
    return true;
}

/* Format yyjson's reference output for a single double */
static std::string yy_format_double(double d) {
    yyjson_mut_doc* doc = yyjson_mut_doc_new(nullptr);
    yyjson_mut_val* v = yyjson_mut_real(doc, d);
    yyjson_mut_doc_set_root(doc, v);
    size_t len = 0;
    char* s = yyjson_mut_write(doc, 0, &len);
    std::string out(s, len);
    free(s);
    yyjson_mut_doc_free(doc);
    return out;
}

struct Stats {
    size_t tested = 0;
    size_t rt_strtod_fail = 0;
    size_t rt_jfparse_fail = 0;
    size_t not_shortest_fail = 0;
    size_t yy_len_mismatch = 0;
    size_t yy_exact_sig_mismatch = 0;
    size_t printed_errors = 0;
};

static void verify_one_double(double d, Stats& st, bool check_yy = true) {
    uint64_t b = d2bits(d);
    if (((b >> 52) & 0x7FFu) == 0x7FFu) return; /* skip NaN/Inf */
    st.tested++;

    char buf[64];
    char* end = kj_write_f64(buf, d);
    size_t slen = (size_t)(end - buf);
    *end = '\0';

    /* 1. Independent strtod roundtrip check (bit-exact including -0.0!) */
    char* std_end = nullptr;
    double d_std = strtod(buf, &std_end);
    if (std_end != end || d2bits(d_std) != b) {
        st.rt_strtod_fail++;
        if (st.printed_errors++ < 15) {
            printf("FAIL [strtod RT]: bits=%016llx (%.17g) -> jf='%s' -> strtod=%016llx\n",
                   (unsigned long long)b, d, buf, (unsigned long long)d2bits(d_std));
        }
        return;
    }

    /* 2. kj_parse_number roundtrip check (with 24B safe trailing padding) */
    char pbuf[96];
    memcpy(pbuf, buf, slen);
    memset(pbuf + slen, ' ', 32);
    const char* kj_end = nullptr;
    uint64_t kj_v = 0;
    uint32_t tag = kj_parse_number(pbuf, pbuf + slen + 24, &kj_end, &kj_v);
    double d_jf = 0.0;
    if (tag == KJ_TAG_DOUBLE) d_jf = bits2d(kj_v);
    else if (tag == KJ_TAG_INT_INLINE) d_jf = (double)(int64_t)kj_v;
    else if (tag == KJ_TAG_INT64) d_jf = (double)(int64_t)kj_v;
    else if (tag == KJ_TAG_UINT64) d_jf = (double)kj_v;
    if (kj_end != pbuf + slen || d2bits(d_jf) != b) {
        st.rt_jfparse_fail++;
        if (st.printed_errors++ < 15) {
            printf("FAIL [kj_parse RT]: bits=%016llx -> jf='%s' -> tag=%u parsed=%016llx\n",
                   (unsigned long long)b, buf, tag, (unsigned long long)d2bits(d_jf));
        }
        return;
    }

    /* 3. Mathematical Shortest-ness Proof:
     * Extract canonical significant digits D (len L). If L > 1, neither floor(D/10) nor ceil(D/10)
     * may round-trip back to `d` under strtod! */
    std::string digs;
    int exp10 = 0;
    if (!extract_decimal(buf, digs, exp10)) {
        st.rt_strtod_fail++;
        if (st.printed_errors++ < 15) printf("FAIL [grammar]: '%s'\n", buf);
        return;
    }

    if (digs.size() > 1) {
        uint64_t sig = strtoull(digs.c_str(), nullptr, 10);
        uint64_t lo = sig / 10ULL;
        uint64_t hi = lo + 1ULL;
        char c_lo[64], c_hi[64];
        const char* sgn = (b >> 63) ? "-" : "";
        snprintf(c_lo, sizeof(c_lo), "%s%llue%d", sgn, (unsigned long long)lo, exp10 + 1);
        snprintf(c_hi, sizeof(c_hi), "%s%llue%d", sgn, (unsigned long long)hi, exp10 + 1);
        if (d2bits(strtod(c_lo, nullptr)) == b || d2bits(strtod(c_hi, nullptr)) == b) {
            st.not_shortest_fail++;
            if (st.printed_errors++ < 15) {
                std::string yys = yy_format_double(d);
                printf("FAIL [NOT SHORTEST]: bits=%016llx -> jf='%s' (L=%zu) | shorter='%s' or '%s' also RT! | yy='%s'\n",
                       (unsigned long long)b, buf, digs.size(), c_lo, c_hi, yys.c_str());
            }
        }
    }

    /* 4. Independent Oracle check against yyjson's Dragonbox/Schubfach:
     *    Compare BOTH exact digit count AND exact canonical (digits, exp10) tie-breaking! */
    if (check_yy) {
        std::string yys = yy_format_double(d);
        std::string ydigs;
        int yexp = 0;
        if (extract_decimal(yys.c_str(), ydigs, yexp)) {
            if (ydigs.size() != digs.size()) {
                st.yy_len_mismatch++;
                if (st.printed_errors++ < 15) {
                    printf("FAIL [yy sig-len diff]: bits=%016llx -> jf='%s' (L=%zu) vs yy='%s' (L=%zu)\n",
                           (unsigned long long)b, buf, digs.size(), yys.c_str(), ydigs.size());
                }
            } else if (ydigs != digs || yexp != exp10) {
                st.yy_exact_sig_mismatch++;
                if (st.printed_errors++ < 15) {
                    printf("NOTE [yy tie-break diff]: bits=%016llx -> jf='%s' (%se%d) vs yy='%s' (%se%d)\n",
                           (unsigned long long)b, buf, digs.c_str(), exp10, yys.c_str(), ydigs.c_str(), yexp);
                }
            }
        }
    }
}

/* Also independently verify kj_parse_number vs strtod on arbitrary decimal strings */
static size_t verify_parse_strings() {
    size_t errs = 0;
    size_t checked = 0;

    auto check_str = [&](const std::string& s) {
        checked++;
        double d_std = strtod(s.c_str(), nullptr);
        if (std::isinf(d_std) || std::isnan(d_std)) return;
        std::string pad = s + "                        ";
        const char* endp = nullptr;
        uint64_t v = 0;
        uint32_t tag = kj_parse_number(pad.data(), pad.data() + pad.size(), &endp, &v);
        double d_jf = 0.0;
        if (tag == KJ_TAG_DOUBLE) d_jf = bits2d(v);
        else if (tag == KJ_TAG_INT_INLINE) d_jf = (double)(int64_t)v;
        else if (tag == KJ_TAG_INT64) d_jf = (double)(int64_t)v;
        else if (tag == KJ_TAG_UINT64) d_jf = (double)v;
        else {
            if (errs++ < 15) printf("FAIL [parse err]: '%s' tag=%u\n", s.c_str(), tag);
            return;
        }
        if (endp != pad.data() + s.size() || d2bits(d_jf) != d2bits(d_std)) {
            if (errs++ < 15) {
                printf("FAIL [parse != strtod]: '%s' -> jf=%016llx (%.17g) vs strtod=%016llx (%.17g)\n",
                       s.c_str(), (unsigned long long)d2bits(d_jf), d_jf,
                       (unsigned long long)d2bits(d_std), d_std);
            }
        }
    };

    /* A. All floats in canada.json and mesh.json! */
    std::regex num_re(R"(-?\d+\.\d+(?:[eE][+-]?\d+)?)");
    for (const char* path : {"benchmarks/data/canada.json", "benchmarks/data/mesh.json"}) {
        std::ifstream ifs(path);
        std::string text((std::istreambuf_iterator<char>(ifs)), {});
        auto begin = std::sregex_iterator(text.begin(), text.end(), num_re);
        auto end   = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            check_str(it->str());
        }
    }

    /* B. Hard halfway ties & boundary decimal strings (exact 5^k midpoints!) */
    const char* hard_strs[] = {
        "0.0", "-0.0", "1e-324", "2.4703282292062327e-324", "2.4703282292062328e-324",
        "4.9406564584124654e-324", "2.225073858507201e-308", "2.2250738585072014e-308",
        "2.22507385850720113605740979670913197593481954635164564e-308",
        "1.7976931348623157e308", "1.797693134862315807937289714053e308",
        "9007199254740991.5", "9007199254740992.5", "9007199254740993.5",
        "9007199254740992.5000000000000001", "9007199254740992.4999999999999999",
        "18014398509481983.0", "18014398509481984.0", "18014398509481985.0",
        "1e22", "1e23", "1e24", "1e-22", "1e-23", "1e-24",
        "0.5", "0.25", "0.125", "0.1", "0.2", "0.3",
        "72057594037927936.0", "72057594037927944.0",
        "1.00000000000000011102230246251565404236316680908203125", /* exact 1 + 0.5 ULP */
        "1.00000000000000011102230246251565404236316680908203126", /* just above */
        "1.00000000000000033306690738754696212708950042724609375", /* exact 1 + 1.5 ULP (odd -> round up!) */
        "2.0000000000000002220446049250313080847263336181640625",
        "0.000000000000000000000000000000000000000000000000000012345678901234567",
        "123456789012345678901234567890.123456789"
    };
    for (const char* hs : hard_strs) check_str(hs);

    /* B2. Synthesized Continued-Fraction Worst-Case 16..19 Digit Decimals (29,086 cases!) */
    size_t cf_p_count = sizeof(KJ_CF_HARD_PARSE_STRS) / sizeof(KJ_CF_HARD_PARSE_STRS[0]);
    for (size_t i = 0; i < cf_p_count; i++) {
        check_str(KJ_CF_HARD_PARSE_STRS[i]);
        check_str(std::string("-") + KJ_CF_HARD_PARSE_STRS[i]);
    }

    /* B3. Exact & +-1-at-digit-780 Perturbed Binary64 Halfway Midpoints (477 cases!) */
    size_t hw_count = sizeof(KJ_EXACT_HALFWAY_STRS) / sizeof(KJ_EXACT_HALFWAY_STRS[0]);
    for (size_t i = 0; i < hw_count; i++) {
        check_str(KJ_EXACT_HALFWAY_STRS[i]);
        check_str(std::string("-") + KJ_EXACT_HALFWAY_STRS[i]);
    }

    /* C. 300,000 random decimal strings (1..19 digits + random dot + random exponent) */
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < 300000; i++) {
        uint64_t r = xorshift64(&rng);
        int ndig = (int)(r % 19) + 1;
        int dot = (int)((r >> 8) % (ndig + 1));
        int exp = (int)((int64_t)((r >> 16) % 610) - 305);
        bool neg = (r >> 32) & 1;
        std::string s;
        if (neg) s.push_back('-');
        for (int j = 0; j < ndig; j++) {
            if (j == dot && dot > 0) s.push_back('.');
            uint64_t dr = xorshift64(&rng);
            char c = (char)('0' + (dr % 10));
            if (j == 0 && c == '0' && (dot == 0 || dot > 1)) c = (char)('1' + (dr % 9));
            s.push_back(c);
        }
        if (dot == 0 && ndig > 1 && s[neg ? 1 : 0] == '0') s[neg ? 1 : 0] = '1';
        if ((r >> 33) & 1) {
            s.push_back('e');
            s += std::to_string(exp);
        }
        check_str(s);
    }

    printf("Parse Oracle (canada+mesh+hard+300K random vs strtod): %zu checked, %zu errors\n",
           checked, errs);
    return errs;
}

int main() {
    Stats st;

    /* 1. ALL 2046 powers of 2 and +-3 ULPs around every single one (both signs!) */
    for (uint64_t be = 0; be <= 2046; be++) {
        uint64_t base = be << 52;
        for (int64_t delta = -3; delta <= 3; delta++) {
            if ((int64_t)base + delta < 0) continue;
            uint64_t b = (uint64_t)((int64_t)base + delta);
            if (((b >> 52) & 0x7FFu) == 0x7FFu) continue;
            verify_one_double(bits2d(b), st, true);
            verify_one_double(bits2d(b | (1ULL << 63)), st, true);
        }
    }

    /* 2. Exhaustive Subnormal Zones (1..50000 and top 10000 subnormals!) */
    for (uint64_t c = 0; c <= 50000; c++) {
        verify_one_double(bits2d(c), st, true);
    }
    for (uint64_t c = (1ULL << 52) - 10000; c < (1ULL << 52); c++) {
        verify_one_double(bits2d(c), st, true);
    }

    /* 3. ALL 633 powers of 10 and +-3 ULPs around each */
    for (int k = -324; k <= 308; k++) {
        char tmp[32];
        snprintf(tmp, sizeof(tmp), "1e%d", k);
        double d = strtod(tmp, nullptr);
        uint64_t b = d2bits(d);
        for (int64_t delta = -3; delta <= 3; delta++) {
            if ((int64_t)b + delta < 0) continue;
            uint64_t b2 = (uint64_t)((int64_t)b + delta);
            if (((b2 >> 52) & 0x7FFu) == 0x7FFu) continue;
            verify_one_double(bits2d(b2), st, true);
        }
    }

    /* 4. Exact small integers & 2^52..2^53 boundaries */
    for (int64_t i = -1000; i <= 1000; i++) verify_one_double((double)i, st, true);
    for (uint64_t m = 1; m <= 10000; m *= 10) {
        for (int64_t d = -2; d <= 2; d++) verify_one_double((double)m + (double)d, st, true);
    }

    /* 4b. Famous Ryu / Dragonbox / Gay / Paxson worst-case continued-fraction & tie doubles */
    const uint64_t dragonbox_hard_bits[] = {
        0x0000000000000001ULL, /* 5e-324 */
        0x0000000000000002ULL, /* 1e-323 */
        0x000000000000000aULL, /* 5e-323 */
        0x0000000000000010ULL, /* 8e-323 */
        0x000fffffffffffffULL, /* max subnormal */
        0x0010000000000000ULL, /* min normal */
        0x0010000000000001ULL,
        0x7fefffffffffffffULL, /* DBL_MAX */
        0x3fefffffffffffffULL, /* 1 - 0.5 ULP */
        0x3ff0000000000000ULL, /* 1.0 */
        0x3ff0000000000001ULL, /* 1 + 1 ULP */
        0x4330000000000000ULL, /* 2^52 */
        0x433fffffffffffffULL, /* 2^53 - 1 */
        0x4340000000000000ULL, /* 2^53 */
        0x44b52d02c7e14af6ULL, /* 1e23 */
        0x44b52d02c7e14af7ULL, /* nextafter(1e23, +inf) */
        0x44b52d02c7e14af5ULL, /* nextafter(1e23, -inf) */
        0x3fb999999999999aULL, /* 0.1 */
        0x3fc999999999999aULL, /* 0.2 */
        0x3fd3333333333333ULL, /* 0.3 */
        0x43e0000000000000ULL, /* 2^63 */
        0x43f0000000000000ULL, /* 2^64 */
        0x5f313e9c8c4a0877ULL, /* Ryu worst-case */
        0x1cd2920660b3413dULL, /* Dragonbox worst-case continued fraction */
        0x22687e51d245d9b6ULL, /* Dragonbox worst-case */
        0x59030255d87e2299ULL, /* Dragonbox worst-case */
        0x3ff199999999999aULL, /* 1.1 */
        0x3ff3333333333333ULL, /* 1.2 */
        0x4024000000000000ULL, /* 10.0 */
        0x41cdcd6500000000ULL, /* 1e9 */
        0x430c6bf526340000ULL, /* 1e15 */
        0x4341c37937e08000ULL, /* 1e16 */
        0x4480f0cf064dd592ULL, /* 1e22 */
        0x7fd0000000000000ULL, /* 2^1022 */
        0x7fe0000000000000ULL  /* 2^1023 */
    };
    for (uint64_t hb : dragonbox_hard_bits) {
        for (int64_t d = -2; d <= 2; d++) {
            uint64_t b = (uint64_t)((int64_t)hb + d);
            if (((b >> 52) & 0x7FFu) == 0x7FFu) continue;
            verify_one_double(bits2d(b), st, true);
            verify_one_double(bits2d(b | (1ULL << 63)), st, true);
        }
    }

    /* 4c. 25,014 Continued-Fraction Worst-Case Format Doubles (+ and -) */
    size_t cf_f_count = sizeof(KJ_CF_HARD_FORMAT_BITS) / sizeof(KJ_CF_HARD_FORMAT_BITS[0]);
    for (size_t i = 0; i < cf_f_count; i++) {
        uint64_t b = KJ_CF_HARD_FORMAT_BITS[i];
        verify_one_double(bits2d(b), st, true);
        verify_one_double(bits2d(b | (1ULL << 63)), st, true);
    }

    /* 5. All floats from canada.json & mesh.json */
    std::regex num_re(R"(-?\d+\.\d+(?:[eE][+-]?\d+)?)");
    for (const char* path : {"benchmarks/data/canada.json", "benchmarks/data/mesh.json"}) {
        std::ifstream ifs(path);
        std::string text((std::istreambuf_iterator<char>(ifs)), {});
        auto begin = std::sregex_iterator(text.begin(), text.end(), num_re);
        auto end   = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            double d = strtod(it->str().c_str(), nullptr);
            verify_one_double(d, st, true);
        }
    }

    /* 6. 1,000,000 random IEEE-754 bit patterns across all exponent classes */
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 1000000; i++) {
        uint64_t b = xorshift64(&rng);
        verify_one_double(bits2d(b), st, (i < 100000)); /* yyjson cross-check on 100K + all structured cases */
    }

    printf("Float Format Verification (%zu doubles tested):\n", st.tested);
    printf("  strtod round-trip failures : %zu\n", st.rt_strtod_fail);
    printf("  kj_parse round-trip fails  : %zu\n", st.rt_jfparse_fail);
    printf("  NOT shortest failures      : %zu\n", st.not_shortest_fail);
    printf("  yyjson sig-len mismatches  : %zu\n", st.yy_len_mismatch);
    printf("  yyjson exact-sig diffs     : %zu\n", st.yy_exact_sig_mismatch);

    size_t parse_errs = verify_parse_strings();

    size_t total_err = st.rt_strtod_fail + st.rt_jfparse_fail + st.not_shortest_fail + st.yy_len_mismatch + st.yy_exact_sig_mismatch + parse_errs;
    if (total_err == 0) {
        printf("\nALL %zu FLOAT FORMAT + PARSE ORACLE CHECKS PASSED WITH ZERO ERRORS!\n", st.tested);
        return 0;
    } else {
        printf("\nFLOAT VERIFICATION FOUND %zu ERRORS!\n", total_err);
        return 1;
    }
}
