#!/usr/bin/env python3
"""
Synthesizes mathematically adversarial IEEE-754 binary64 test vectors via
continued-fraction convergents (Paxson 1991 / Gay 1990 / Lemire 2021 /
Giulietti 2020 / Jeon 2020):

  1. Continued-fraction worst-case doubles for Schubfach/Dragonbox formatting:
     maximally close to decimal multiples of 10^k across all 2,046 binary exponents.
  2. Continued-fraction worst-case 16..19 digit decimals for Eisel-Lemire parsing:
     explicitly triggers thousands of exact `rem in {half-1, half}` ambiguity
     fallbacks and 128-bit `p5_lo` carry propagations across all decimal exponents.
  3. Exact binary64 halfway midpoints `(2c + 1) * 2^(q - 1)` (up to 768+ digits,
     including subnormals `2^-1075`) plus +-1-ulp-at-digit-780 perturbations to
     verify strict IEEE-754 ties-to-even and sticky-bit truncation.
"""

import math
import sys


def cf_convergents(num: int, den: int, max_den: int):
    a, b = num, den
    p0, p1 = 0, 1
    q0, q1 = 1, 0
    while b != 0:
        k = a // b
        p2 = k * p1 + p0
        q2 = k * q1 + q0
        if q2 > max_den:
            if q1 > 0:
                m = (max_den - q0) // q1
                if m > 0:
                    yield (m * p1 + p0, m * q1 + q0)
            break
        yield (p2, q2)
        p0, p1 = p1, p2
        q0, q1 = q1, q2
        a, b = b, a - k * b


def generate(out_path: str):
    # 1. Continued-fraction worst-case format doubles
    hard_format_bits = set()
    for exp2 in range(-1074, 972):
        k = math.floor(exp2 * math.log10(2))
        for dk in (0, 1, -1):
            kk = k + dk
            p5 = kk
            p2 = kk - exp2
            num = (5 ** p5 if p5 >= 0 else 1) * (1 << p2 if p2 >= 0 else 1)
            den = (5 ** (-p5) if p5 < 0 else 1) * (1 << (-p2) if p2 < 0 else 1)
            for p, _ in cf_convergents(num, den, 1 << 55):
                if p == 0:
                    continue
                bl = p.bit_length()
                if bl <= 53:
                    c = p << (53 - bl) if bl < 53 else p
                    for dc in (-2, -1, 0, 1, 2):
                        cc = c + dc
                        if (1 << 52) <= cc < (1 << 53):
                            be = exp2 + 1075
                            if 1 <= be <= 2046:
                                hard_format_bits.add((be << 52) | (cc & ((1 << 52) - 1)))
                        elif exp2 == -1074 and 1 <= cc < (1 << 52):
                            hard_format_bits.add(cc)

    # 2. Continued-fraction worst-case 16..19 digit parse strings (Eisel-Lemire stress)
    hard_parse_strs = set()
    for exp10 in range(-325, 309):
        e_center = math.floor((exp10 + 18) * math.log2(10)) - 52
        for de in (-1, 0, 1):
            e = e_center + de
            if e < -1074 or e > 971:
                continue
            p5 = exp10
            p2 = exp10 - (e - 1)
            num = (5 ** p5 if p5 >= 0 else 1) * (1 << p2 if p2 >= 0 else 1)
            den = (5 ** (-p5) if p5 < 0 else 1) * (1 << (-p2) if p2 < 0 else 1)
            for _, q in cf_convergents(num, den, 10 ** 19 - 1):
                if q == 0:
                    continue
                if 10 ** 15 <= q < 10 ** 19:
                    for dq in (-1, 0, 1):
                        m = q + dq
                        if 1 <= m < 10 ** 19:
                            hard_parse_strs.add(f"{m}e{exp10}")
                elif q < 10 ** 15:
                    mult = (5 * 10 ** 17) // q
                    if mult % 2 == 0:
                        mult += 1
                    m = q * mult
                    if 10 ** 15 <= m < 10 ** 19:
                        for dq in (-1, 0, 1):
                            hard_parse_strs.add(f"{m + dq}e{exp10}")

    # 3. Exact & perturbed binary64 halfway midpoints (up to 768+ digits)
    exact_halfway_strs = []
    halfway_exps = list(range(-60, 0, 3)) + [-100, -150, -200, -300, -500, -1022, -1070, -1074]
    for q in halfway_exps:
        cs = [
            (1 << 52) + 0, (1 << 52) + 1,
            (1 << 52) + 123456789012344, (1 << 52) + 123456789012345,
            (1 << 53) - 2, (1 << 53) - 1,
        ]
        for c in cs:
            p5 = 1 - q
            if p5 > 400 and c not in ((1 << 52), (1 << 52) + 1):
                continue
            exact_int = (2 * c + 1) * (5 ** p5)
            s = str(exact_int)
            exp10 = q - 1
            exact_halfway_strs.append(f"{s}e{exp10}")
            exact_halfway_strs.append(f"{s}000000000000000000001e{exp10 - 21}")
            exact_halfway_strs.append(f"{exact_int - 1}999999999999999999999e{exp10 - 21}")

    for c in (0, 1, 2, 3, 15, 16, (1 << 52) - 1):
        exact_int = (2 * c + 1) * (5 ** 1075)
        s = str(exact_int)
        exact_halfway_strs.append(f"{s}e-1075")
        exact_halfway_strs.append(f"{s}0000000001e-1085")
        exact_halfway_strs.append(f"{exact_int - 1}9999999999e-1085")

    hard_format_list = sorted(hard_format_bits)
    if len(hard_format_list) > 25000:
        hard_format_list = hard_format_list[:: len(hard_format_list) // 25000]

    hard_parse_list = sorted(hard_parse_strs)
    if len(hard_parse_list) > 25000:
        hard_parse_list = hard_parse_list[:: len(hard_parse_list) // 25000]

    with open(out_path, "w") as f:
        f.write("#ifndef KJ_FLOAT_ADVERSARIAL_VECTORS_H\n#define KJ_FLOAT_ADVERSARIAL_VECTORS_H\n")
        f.write("#include <stdint.h>\n#include <stddef.h>\n\n")
        f.write(f"static const uint64_t KJ_CF_HARD_FORMAT_BITS[{len(hard_format_list)}] = {{\n")
        for i, b in enumerate(hard_format_list):
            f.write(f"    0x{b:016x}ULL," + ("\n" if (i + 1) % 4 == 0 else ""))
        f.write("\n};\n\n")

        f.write(f"static const char* const KJ_CF_HARD_PARSE_STRS[{len(hard_parse_list)}] = {{\n")
        for i, s in enumerate(hard_parse_list):
            f.write(f'    "{s}",' + ("\n" if (i + 1) % 4 == 0 else ""))
        f.write("\n};\n\n")

        f.write(f"static const char* const KJ_EXACT_HALFWAY_STRS[{len(exact_halfway_strs)}] = {{\n")
        for s in exact_halfway_strs:
            f.write(f'    "{s}",\n')
        f.write("};\n\n#endif\n")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "tests/float_adversarial_vectors.h"
    generate(out)
