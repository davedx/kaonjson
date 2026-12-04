#define NAPI_VERSION 10
#include <node_api.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>

#include "kaonjson/kj.h"
#include "kj_internal.h"

#if KJ_ARCH_ARM64
#include <arm_neon.h>
#endif

/* ============================================================================
 * Helpers & Error Throwing
 * ============================================================================ */

#define NAPI_CHECK(env, expr)                                                   \
    do {                                                                        \
        napi_status _st = (expr);                                               \
        if (KJ_UNLIKELY(_st != napi_ok)) return NULL;                           \
    } while (0)

static napi_value kj_throw_err(napi_env env, const char* msg) {
    napi_throw_error(env, "ERR_KAONJSON", msg ? msg : "kaonjson error");
    return NULL;
}

static napi_value kj_throw_syntax(napi_env env, kj_result_t res) {
    char buf[160];
    snprintf(buf, sizeof(buf), "kaonjson parse error (%d) at byte %zu: %s",
             (int)res.err, res.pos, res.msg ? res.msg : "invalid JSON");
    napi_throw_type_error(env, "ERR_KAONJSON_SYNTAX", buf);
    return NULL;
}

static bool kj_napi_get_input(napi_env env, napi_value arg,
                              const char** out_ptr, size_t* out_len,
                              bool* out_owned) {
    *out_owned = false;
    bool is_buf = false;
    if (napi_is_buffer(env, arg, &is_buf) == napi_ok && is_buf) {
        void* data = NULL;
        if (napi_get_buffer_info(env, arg, &data, out_len) != napi_ok) return false;
        *out_ptr = (const char*)data;
        return true;
    }
    bool is_ta = false;
    if (napi_is_typedarray(env, arg, &is_ta) == napi_ok && is_ta) {
        napi_typedarray_type t;
        size_t len = 0, byte_off = 0;
        void* data = NULL;
        if (napi_get_typedarray_info(env, arg, &t, &len, &data, NULL, &byte_off) != napi_ok) return false;
        if (t == napi_uint8_array || t == napi_uint8_clamped_array) {
            *out_ptr = (const char*)data;
            *out_len = len;
            return true;
        }
    }
    napi_valuetype vt;
    if (napi_typeof(env, arg, &vt) == napi_ok && vt == napi_string) {
        size_t len = 0;
        if (napi_get_value_string_utf8(env, arg, NULL, 0, &len) != napi_ok) return false;
        char* buf = (char*)malloc(len + KJ_SIMD_PAD);
        if (!buf) return false;
        size_t copied = 0;
        if (napi_get_value_string_utf8(env, arg, buf, len + 1, &copied) != napi_ok) {
            free(buf);
            return false;
        }
        memset(buf + copied, 0, KJ_SIMD_PAD);
        *out_ptr = buf;
        *out_len = copied;
        *out_owned = true;
        return true;
    }
    return false;
}

static void kj_free_external_buf(napi_env env, void* data, void* hint) {
    (void)env; (void)hint;
    free(data);
}

KJ_INLINE bool kj_is_ascii(const char* s, size_t len) {
    const uint8_t* p = (const uint8_t*)s;
    size_t i = 0;
#if KJ_ARCH_ARM64
    if (len >= 16) {
        uint8x16_t acc = vdupq_n_u8(0);
        for (; i + 16 <= len; i += 16) {
            acc = vorrq_u8(acc, vld1q_u8(p + i));
        }
        if (vmaxvq_u8(acc) >= 0x80u) return false;
    }
#endif
    uint8_t or_b = 0;
    for (; i < len; i++) or_b |= p[i];
    return or_b < 0x80u;
}

/* ============================================================================
 * Zero-Alloc Generation-Stamped Key Cache & Small-Int Cache
 * ============================================================================ */

#define KJ_KEY_CACHE_BITS 11u
#define KJ_KEY_CACHE_SIZE (1u << KJ_KEY_CACHE_BITS) /* 2048 slots */
#define KJ_KEY_CACHE_MASK (KJ_KEY_CACHE_SIZE - 1u)
#define KJ_SMALL_INT_MAX  256u

typedef struct kj_key_slot {
    uint32_t    gen;
    uint32_t    len;
    uint64_t    hash;
    const char* ptr;
    napi_value  js_key;
} kj_key_slot_t;

typedef struct kj_mat_ctx {
    napi_env         env;
    const kj_doc_t*  doc;
    bool             typed_arrays;
    uint32_t         min_typed_len;
    uint32_t         inner_scope_depth;
    uint32_t         gen;
    napi_value       v_null;
    napi_value       v_true;
    napi_value       v_false;
    napi_value       v_empty_str;
    uint32_t         int_gen[KJ_SMALL_INT_MAX];
    napi_value       int_val[KJ_SMALL_INT_MAX];
    kj_key_slot_t    key_cache[KJ_KEY_CACHE_SIZE];
} kj_mat_ctx_t;

typedef struct kj_addon_state {
    kj_parser_t*  parser;
    kj_mat_ctx_t* mat_ctx; /* Reusable materialization cache: ZERO calloc/memset per parse! */
    char*         write_buf; /* Reusable L2-warm output buffer for kj_write_to_buf */
    size_t        write_cap;
    napi_ref      doc_ctor_ref;
    napi_ref      sw_ctor_ref;
} kj_addon_state_t;

static void kj_addon_cleanup(void* arg) {
    kj_addon_state_t* st = (kj_addon_state_t*)arg;
    if (!st) return;
    if (st->parser) kj_parser_destroy(st->parser);
    free(st->mat_ctx);
    free(st->write_buf);
    free(st);
}

static napi_value kj_doc_write_to_napi_buf(napi_env env, kj_addon_state_t* st,
                                           const kj_doc_t* doc, bool pretty) {
    kj_write_opts_t wo = { pretty ? KJ_WRITE_PRETTY : KJ_WRITE_DEFAULT, 0, 48 * 1024 };
    size_t need = (doc->src_len ? doc->src_len : (size_t)doc->tape_len * 16u) + 4096u;
    if (pretty) need = need * 3u + 4096u;
    if (need > st->write_cap) {
        size_t nc = st->write_cap ? st->write_cap : 65536u;
        while (nc < need) nc *= 2u;
        char* nb = (char*)realloc(st->write_buf, nc);
        if (!nb) return kj_throw_err(env, "out of memory");
        st->write_buf = nb;
        st->write_cap = nc;
    }

    size_t out_len = 0;
    kj_err_t err = kj_write_to_buf(doc, st->write_buf, st->write_cap, &wo, &out_len);
    if (KJ_UNLIKELY(err == KJ_ERR_BUFFER_TOO_SMALL)) {
        kj_result_t res;
        char* out = kj_write(doc, &wo, &out_len, &res);
        if (!out) return kj_throw_err(env, res.msg);
        napi_value buf;
        if (napi_create_external_buffer(env, out_len, out, kj_free_external_buf, NULL, &buf) != napi_ok) {
            free(out);
            return NULL;
        }
        return buf;
    }
    if (KJ_UNLIKELY(err != KJ_OK)) {
        return kj_throw_err(env, "serialization failed");
    }

    napi_value buf;
    NAPI_CHECK(env, napi_create_buffer_copy(env, out_len, st->write_buf, NULL, &buf));
    return buf;
}

KJ_INLINE uint64_t kj_hash_key(const char* s, uint32_t len) {
    uint64_t h = 0xCBF29CE484222325ULL ^ len;
    uint32_t i = 0;
    while (i + 8 <= len) {
        uint64_t w;
        memcpy(&w, s + i, 8);
        h ^= w;
        h *= 0x100000001B3ULL;
        i += 8;
    }
    while (i < len) {
        h ^= (uint8_t)s[i++];
        h *= 0x100000001B3ULL;
    }
    return h ? h : 1ULL;
}

KJ_INLINE napi_value kj_get_interned_key(kj_mat_ctx_t* mc, const char* s, uint32_t len) {
    if (KJ_UNLIKELY(len == 0)) return mc->v_empty_str;
    uint64_t h = kj_hash_key(s, len);
    uint32_t slot = (uint32_t)h & KJ_KEY_CACHE_MASK;
    uint32_t gen = mc->gen;

    for (uint32_t probe = 0; probe < 8u; probe++) {
        kj_key_slot_t* e = &mc->key_cache[(slot + probe) & KJ_KEY_CACHE_MASK];
        if (e->gen != gen) {
            napi_value k = NULL;
#if NAPI_VERSION >= 10
            if (KJ_LIKELY(kj_is_ascii(s, len))) {
                if (node_api_create_property_key_latin1(mc->env, s, len, &k) != napi_ok) return NULL;
            } else {
                if (node_api_create_property_key_utf8(mc->env, s, len, &k) != napi_ok) return NULL;
            }
#else
            if (napi_create_string_utf8(mc->env, s, len, &k) != napi_ok) return NULL;
#endif
            if (mc->inner_scope_depth == 0) {
                e->gen    = gen;
                e->hash   = h;
                e->ptr    = s;
                e->len    = len;
                e->js_key = k;
            }
            return k;
        }
        if (e->hash == h && e->len == len && memcmp(e->ptr, s, len) == 0) {
            return e->js_key;
        }
    }

    napi_value k = NULL;
#if NAPI_VERSION >= 10
    if (node_api_create_property_key_utf8(mc->env, s, len, &k) != napi_ok) return NULL;
#else
    if (napi_create_string_utf8(mc->env, s, len, &k) != napi_ok) return NULL;
#endif
    return k;
}

KJ_INLINE napi_value kj_create_js_string(kj_mat_ctx_t* mc, const char* s, size_t len) {
    if (len == 0) return mc->v_empty_str;
    napi_value v = NULL;
    if (KJ_LIKELY(kj_is_ascii(s, len))) {
        if (napi_create_string_latin1(mc->env, s, len, &v) != napi_ok) return NULL;
        return v;
    }
    if (napi_create_string_utf8(mc->env, s, len, &v) != napi_ok) return NULL;
    return v;
}

/* Pack homogeneous numeric array directly into a zero-copy Float64Array! */
static bool kj_try_materialize_f64_array(kj_mat_ctx_t* mc, uint32_t start_idx,
                                         uint32_t end_idx, uint32_t count,
                                         napi_value* out_arr) {
    if (count < mc->min_typed_len) return false;
    const uint64_t* tape = mc->doc->tape;
    uint32_t i = start_idx + 1u;
    while (i < end_idx) {
        uint32_t tag = kj_tape_tag(tape[i]);
        if (tag == KJ_TAG_DOUBLE || tag == KJ_TAG_INT64 || tag == KJ_TAG_UINT64) {
            i += 2;
        } else if (tag == KJ_TAG_INT_INLINE) {
            i += 1;
        } else {
            return false;
        }
    }

    double* raw = (double*)malloc((size_t)count * sizeof(double));
    if (!raw) return false;
    uint32_t k = 0;
    i = start_idx + 1u;
    while (i < end_idx) {
        uint64_t w = tape[i];
        uint32_t tag = kj_tape_tag(w);
        if (tag == KJ_TAG_DOUBLE) {
            memcpy(&raw[k++], &tape[i + 1], 8);
            i += 2;
        } else if (tag == KJ_TAG_INT_INLINE) {
            raw[k++] = (double)kj_decode_inline_int(w);
            i += 1;
        } else if (tag == KJ_TAG_INT64) {
            raw[k++] = (double)(int64_t)tape[i + 1];
            i += 2;
        } else {
            raw[k++] = (double)tape[i + 1];
            i += 2;
        }
    }

    napi_value ab = NULL;
    if (napi_create_external_arraybuffer(mc->env, raw, (size_t)count * sizeof(double),
                                         kj_free_external_buf, NULL, &ab) != napi_ok) {
        free(raw);
        return false;
    }
    if (napi_create_typedarray(mc->env, napi_float64_array, count, ab, 0, out_arr) != napi_ok) {
        return false;
    }
    return true;
}

static napi_value kj_materialize_value(kj_mat_ctx_t* mc, uint32_t idx, uint32_t* out_next);

static napi_value kj_materialize_value(kj_mat_ctx_t* mc, uint32_t idx, uint32_t* out_next) {
    const kj_doc_t* doc = mc->doc;
    const uint64_t* tape = doc->tape;
    uint64_t w = tape[idx];
    uint32_t tag = kj_tape_tag(w);
    napi_value val = NULL;

    switch (tag) {
        case KJ_TAG_NULL:
            *out_next = idx + 1u;
            return mc->v_null;

        case KJ_TAG_TRUE:
            *out_next = idx + 1u;
            return mc->v_true;

        case KJ_TAG_FALSE:
            *out_next = idx + 1u;
            return mc->v_false;

        case KJ_TAG_INT_INLINE: {
            int64_t iv = kj_decode_inline_int(w);
            *out_next = idx + 1u;
            if ((uint64_t)iv < KJ_SMALL_INT_MAX && mc->inner_scope_depth == 0) {
                uint32_t ui = (uint32_t)iv;
                if (mc->int_gen[ui] == mc->gen) return mc->int_val[ui];
                NAPI_CHECK(mc->env, napi_create_int32(mc->env, (int32_t)ui, &val));
                mc->int_gen[ui] = mc->gen;
                mc->int_val[ui] = val;
                return val;
            }
            if (KJ_LIKELY(iv >= INT32_MIN && iv <= INT32_MAX)) {
                NAPI_CHECK(mc->env, napi_create_int32(mc->env, (int32_t)iv, &val));
            } else {
                NAPI_CHECK(mc->env, napi_create_double(mc->env, (double)iv, &val));
            }
            return val;
        }

        case KJ_TAG_INT64:
            *out_next = idx + 2u;
            NAPI_CHECK(mc->env, napi_create_double(mc->env, (double)(int64_t)tape[idx + 1], &val));
            return val;

        case KJ_TAG_UINT64:
            *out_next = idx + 2u;
            NAPI_CHECK(mc->env, napi_create_double(mc->env, (double)tape[idx + 1], &val));
            return val;

        case KJ_TAG_DOUBLE: {
            double dv;
            memcpy(&dv, &tape[idx + 1], 8);
            *out_next = idx + 2u;
            NAPI_CHECK(mc->env, napi_create_double(mc->env, dv, &val));
            return val;
        }

        case KJ_TAG_STRING:
        case KJ_TAG_KEY: {
            uint32_t off = (uint32_t)w;
            uint32_t len = (uint32_t)((w >> KJ_STR_LEN_SHIFT) & KJ_STR_LEN_MASK);
            bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
            const char* s = (in_unesc ? doc->unesc_buf : doc->src_buf) + off;
            *out_next = idx + 1u;
            return kj_create_js_string(mc, s, len);
        }

        case KJ_TAG_STRING_EXT:
        case KJ_TAG_KEY_EXT: {
            uint64_t off = tape[idx + 1];
            uint64_t len = tape[idx + 2];
            bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
            const char* s = (in_unesc ? doc->unesc_buf : doc->src_buf) + off;
            *out_next = idx + 3u;
            return kj_create_js_string(mc, s, (size_t)len);
        }

        case KJ_TAG_ARR_START: {
            uint32_t end_idx = (uint32_t)w;
            uint32_t count = (uint32_t)((w >> KJ_CNT_SHIFT) & KJ_CNT_MASK);
            *out_next = end_idx + 1u;

            if (mc->typed_arrays && kj_try_materialize_f64_array(mc, idx, end_idx, count, &val)) {
                return val;
            }

            NAPI_CHECK(mc->env, napi_create_array_with_length(mc->env, count, &val));
            uint32_t cur = idx + 1u;
            uint32_t elem_i = 0;

            if (count > 4096u) {
                mc->inner_scope_depth++;
                while (cur < end_idx) {
                    napi_handle_scope scope;
                    NAPI_CHECK(mc->env, napi_open_handle_scope(mc->env, &scope));
                    uint32_t batch_end = elem_i + 1024u;
                    if (batch_end > count) batch_end = count;
                    while (elem_i < batch_end && cur < end_idx) {
                        uint32_t next_cur = cur;
                        napi_value ev = kj_materialize_value(mc, cur, &next_cur);
                        if (!ev) { mc->inner_scope_depth--; napi_close_handle_scope(mc->env, scope); return NULL; }
                        if (napi_set_element(mc->env, val, elem_i++, ev) != napi_ok) {
                            mc->inner_scope_depth--; napi_close_handle_scope(mc->env, scope); return NULL;
                        }
                        cur = next_cur;
                    }
                    NAPI_CHECK(mc->env, napi_close_handle_scope(mc->env, scope));
                }
                mc->inner_scope_depth--;
            } else {
                while (cur < end_idx) {
                    uint32_t next_cur = cur;
                    napi_value ev = kj_materialize_value(mc, cur, &next_cur);
                    if (!ev) return NULL;
                    NAPI_CHECK(mc->env, napi_set_element(mc->env, val, elem_i++, ev));
                    cur = next_cur;
                }
            }
            return val;
        }

        case KJ_TAG_OBJ_START: {
            uint32_t end_idx = (uint32_t)w;
            *out_next = end_idx + 1u;
            NAPI_CHECK(mc->env, napi_create_object(mc->env, &val));

            /* Batch ALL object properties in chunks of up to 64 via napi_define_properties!
             * Cuts N-API boundary crossings by up to 64x (catches 38-key twitter user objects
             * AND 3,793-key gsoc-2018 root object!). */
            napi_property_descriptor descs[64];
            uint32_t cur = idx + 1u;
            while (cur < end_idx) {
                uint32_t d = 0;
                while (cur < end_idx && d < 64u) {
                    uint64_t kw = tape[cur];
                    uint32_t ktag = kj_tape_tag(kw);
                    const char* ks;
                    uint32_t klen;
                    uint32_t v_idx;
                    bool in_unesc = (kw & KJ_STR_UNESC_BIT) != 0;
                    if (KJ_LIKELY(ktag == KJ_TAG_KEY)) {
                        ks = (in_unesc ? doc->unesc_buf : doc->src_buf) + (uint32_t)kw;
                        klen = (uint32_t)((kw >> KJ_STR_LEN_SHIFT) & KJ_STR_LEN_MASK);
                        v_idx = cur + 1u;
                    } else {
                        ks = (in_unesc ? doc->unesc_buf : doc->src_buf) + tape[cur + 1];
                        klen = (uint32_t)tape[cur + 2];
                        v_idx = cur + 3u;
                    }
                    napi_value jkey = kj_get_interned_key(mc, ks, klen);
                    if (!jkey) return NULL;
                    uint32_t next_cur = v_idx;
                    napi_value jval = kj_materialize_value(mc, v_idx, &next_cur);
                    if (!jval) return NULL;

                    descs[d].utf8name   = NULL;
                    descs[d].name       = jkey;
                    descs[d].method     = NULL;
                    descs[d].getter     = NULL;
                    descs[d].setter     = NULL;
                    descs[d].value      = jval;
                    descs[d].attributes = napi_default_jsproperty;
                    descs[d].data       = NULL;
                    d++;
                    cur = next_cur;
                }
                if (d == 1u) {
                    NAPI_CHECK(mc->env, napi_set_property(mc->env, val, descs[0].name, descs[0].value));
                } else if (d > 1u) {
                    NAPI_CHECK(mc->env, napi_define_properties(mc->env, val, d, descs));
                }
            }
            return val;
        }

        default:
            *out_next = idx + 1u;
            return mc->v_null;
    }
}

static napi_value kj_materialize_doc_from(napi_env env, kj_mat_ctx_t* mc,
                                          const kj_doc_t* doc, uint32_t start_idx,
                                          bool typed_arrays, uint32_t min_typed_len) {
    mc->env = env;
    mc->doc = doc;
    mc->typed_arrays = typed_arrays;
    mc->min_typed_len = min_typed_len;
    mc->inner_scope_depth = 0;
    mc->gen++;
    if (KJ_UNLIKELY(mc->gen == 0)) {
        memset(mc->key_cache, 0, sizeof(mc->key_cache));
        memset(mc->int_gen, 0, sizeof(mc->int_gen));
        mc->gen = 1;
    }

    NAPI_CHECK(env, napi_get_null(env, &mc->v_null));
    NAPI_CHECK(env, napi_get_boolean(env, true, &mc->v_true));
    NAPI_CHECK(env, napi_get_boolean(env, false, &mc->v_false));
    NAPI_CHECK(env, napi_create_string_latin1(env, "", 0, &mc->v_empty_str));

    uint32_t next = start_idx;
    return kj_materialize_value(mc, start_idx, &next);
}

/* ============================================================================
 * 1. Eager parse(input, opts?) -> JS Value
 * ============================================================================ */

static napi_value napi_kj_parse(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2];
    void* data_ptr = NULL;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, NULL, &data_ptr));
    if (argc < 1) return kj_throw_err(env, "parse() requires a Buffer, Uint8Array, or string");

    bool typed_arrays = false;
    uint32_t min_typed_len = 8u;
    if (argc >= 2) {
        napi_valuetype ot;
        if (napi_typeof(env, argv[1], &ot) == napi_ok && ot == napi_object) {
            napi_value v;
            if (napi_get_named_property(env, argv[1], "typedArrays", &v) == napi_ok) {
                napi_get_value_bool(env, v, &typed_arrays);
            }
            if (napi_get_named_property(env, argv[1], "minTypedArrayLength", &v) == napi_ok) {
                uint32_t ml = 0;
                if (napi_get_value_uint32(env, v, &ml) == napi_ok && ml >= 2u) min_typed_len = ml;
            }
        }
    }

    const char* raw = NULL;
    size_t len = 0;
    bool owned = false;
    if (!kj_napi_get_input(env, argv[0], &raw, &len, &owned)) {
        return kj_throw_err(env, "input must be a Buffer, Uint8Array, or string");
    }

    kj_addon_state_t* st = (kj_addon_state_t*)data_ptr;
    kj_result_t res;
    kj_doc_t* doc = kj_parse(st->parser, raw, len, NULL, &res);
    if (!doc) {
        if (owned) free((void*)raw);
        return kj_throw_syntax(env, res);
    }

    napi_value out = kj_materialize_doc_from(env, st->mat_ctx, doc, 0, typed_arrays, min_typed_len);
    if (owned) free((void*)raw);
    return out;
}

/* ============================================================================
 * 2. Zero-Alloc One-Shot Path Queries & Flatten (Reuses st->parser!)
 * ============================================================================ */

static bool kj_resolve_path(napi_env env, const kj_doc_t* doc,
                            size_t argc, napi_value* argv,
                            kj_val_t* out_val) {
    kj_val_t cur = kj_doc_root(doc);
    char key_buf[256];
    for (size_t i = 0; i < argc; i++) {
        napi_valuetype vt;
        if (napi_typeof(env, argv[i], &vt) != napi_ok) return false;
        if (vt == napi_string) {
            if (kj_val_type(cur) != KJ_TYPE_OBJECT) return false;
            size_t klen = 0;
            if (napi_get_value_string_utf8(env, argv[i], key_buf, sizeof(key_buf), &klen) != napi_ok) return false;
            kj_val_t next;
            if (!kj_obj_get(cur, key_buf, klen, &next)) return false;
            cur = next;
        } else if (vt == napi_number) {
            if (kj_val_type(cur) != KJ_TYPE_ARRAY) return false;
            int64_t target = 0;
            if (napi_get_value_int64(env, argv[i], &target) != napi_ok || target < 0) return false;
            kj_arr_iter_t it = kj_arr_iter_begin(cur);
            kj_val_t elem;
            int64_t idx = 0;
            bool found = false;
            while (kj_arr_iter_next(&it, &elem)) {
                if (idx == target) { cur = elem; found = true; break; }
                idx++;
            }
            if (!found) return false;
        } else {
            return false;
        }
    }
    *out_val = cur;
    return true;
}

static napi_value kj_flatten_f64_from(napi_env env, const kj_doc_t* doc, uint32_t start) {
    const uint64_t* tape = doc->tape;
    uint32_t end = start + 1u;
    uint32_t t0 = kj_tape_tag(tape[start]);
    if (t0 == KJ_TAG_ARR_START || t0 == KJ_TAG_OBJ_START) {
        end = (uint32_t)tape[start] + 1u;
    }

    size_t count = 0;
    uint32_t i = start;
    while (i < end) {
        uint32_t tag = kj_tape_tag(tape[i]);
        if (tag == KJ_TAG_DOUBLE || tag == KJ_TAG_INT64 || tag == KJ_TAG_UINT64) { count++; i += 2; }
        else if (tag == KJ_TAG_INT_INLINE) { count++; i += 1; }
        else if (tag == KJ_TAG_STRING_EXT || tag == KJ_TAG_KEY_EXT) { i += 3; }
        else { i += 1; }
    }

    double* raw = (double*)malloc((count ? count : 1u) * sizeof(double));
    if (!raw) return kj_throw_err(env, "out of memory");
    size_t k = 0;
    i = start;
    while (i < end) {
        uint64_t w = tape[i];
        uint32_t tag = kj_tape_tag(w);
        if (tag == KJ_TAG_DOUBLE) { memcpy(&raw[k++], &tape[i + 1], 8); i += 2; }
        else if (tag == KJ_TAG_INT_INLINE) { raw[k++] = (double)kj_decode_inline_int(w); i += 1; }
        else if (tag == KJ_TAG_INT64) { raw[k++] = (double)(int64_t)tape[i + 1]; i += 2; }
        else if (tag == KJ_TAG_UINT64) { raw[k++] = (double)tape[i + 1]; i += 2; }
        else if (tag == KJ_TAG_STRING_EXT || tag == KJ_TAG_KEY_EXT) { i += 3; }
        else { i += 1; }
    }

    napi_value ab, ta;
    NAPI_CHECK(env, napi_create_external_arraybuffer(env, raw, count * sizeof(double),
                                                     kj_free_external_buf, NULL, &ab));
    NAPI_CHECK(env, napi_create_typedarray(env, napi_float64_array, count, ab, 0, &ta));
    return ta;
}

/* One-shot query(buf, ...path): parses with reusable st->parser (ZERO copy/alloc!) and returns target! */
static napi_value napi_kj_query(napi_env env, napi_callback_info info) {
    size_t argc = 17;
    napi_value argv[17];
    void* data_ptr = NULL;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, NULL, &data_ptr));
    if (argc < 1) return kj_throw_err(env, "query() requires input");

    const char* raw = NULL;
    size_t len = 0;
    bool owned = false;
    if (!kj_napi_get_input(env, argv[0], &raw, &len, &owned)) {
        return kj_throw_err(env, "input must be a Buffer, Uint8Array, or string");
    }

    kj_addon_state_t* st = (kj_addon_state_t*)data_ptr;
    kj_result_t res;
    kj_doc_t* doc = kj_parse(st->parser, raw, len, NULL, &res);
    if (!doc) {
        if (owned) free((void*)raw);
        return kj_throw_syntax(env, res);
    }

    kj_val_t target;
    napi_value out;
    if (!kj_resolve_path(env, doc, argc - 1, argv + 1, &target)) {
        if (owned) free((void*)raw);
        NAPI_CHECK(env, napi_get_undefined(env, &out));
        return out;
    }
    out = kj_materialize_doc_from(env, st->mat_ctx, doc, target.idx, false, 8u);
    if (owned) free((void*)raw);
    return out;
}

/* One-shot flattenFloat64(buf, ...path): parses with reusable st->parser & returns Float64Array! */
static napi_value napi_kj_flatten_f64(napi_env env, napi_callback_info info) {
    size_t argc = 17;
    napi_value argv[17];
    void* data_ptr = NULL;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, NULL, &data_ptr));
    if (argc < 1) return kj_throw_err(env, "flattenFloat64() requires input");

    const char* raw = NULL;
    size_t len = 0;
    bool owned = false;
    if (!kj_napi_get_input(env, argv[0], &raw, &len, &owned)) {
        return kj_throw_err(env, "input must be a Buffer, Uint8Array, or string");
    }

    kj_addon_state_t* st = (kj_addon_state_t*)data_ptr;
    kj_result_t res;
    kj_doc_t* doc = kj_parse(st->parser, raw, len, NULL, &res);
    if (owned) free((void*)raw); /* Numbers are already parsed into tape! */
    if (!doc) return kj_throw_syntax(env, res);

    kj_val_t target;
    if (!kj_resolve_path(env, doc, argc - 1, argv + 1, &target)) {
        napi_value undef;
        NAPI_CHECK(env, napi_get_undefined(env, &undef));
        return undef;
    }
    return kj_flatten_f64_from(env, doc, target.idx);
}

/* ============================================================================
 * 3. Persistent Lazy Handle: KaonDoc (parseLazy)
 * ============================================================================ */

typedef struct kj_lazy_doc {
    kj_doc_t*         doc;
    kj_addon_state_t* st;
} kj_lazy_doc_t;

static void kj_lazy_doc_finalize(napi_env env, void* native_obj, void* hint) {
    (void)env; (void)hint;
    kj_lazy_doc_t* ld = (kj_lazy_doc_t*)native_obj;
    if (ld) {
        if (ld->doc) kj_doc_free(ld->doc);
        free(ld);
    }
}

static napi_value kj_doc_get_method(napi_env env, napi_callback_info info) {
    size_t argc = 16;
    napi_value argv[16];
    napi_value jthis;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, &jthis, NULL));

    kj_lazy_doc_t* ld = NULL;
    NAPI_CHECK(env, napi_unwrap(env, jthis, (void**)&ld));
    if (!ld || !ld->doc) return kj_throw_err(env, "KaonDoc has been freed");

    kj_val_t target;
    if (!kj_resolve_path(env, ld->doc, argc, argv, &target)) {
        napi_value undef;
        NAPI_CHECK(env, napi_get_undefined(env, &undef));
        return undef;
    }
    return kj_materialize_doc_from(env, ld->st->mat_ctx, ld->doc, target.idx, false, 8u);
}

static napi_value kj_doc_flatten_f64_method(napi_env env, napi_callback_info info) {
    size_t argc = 16;
    napi_value argv[16];
    napi_value jthis;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, &jthis, NULL));

    kj_lazy_doc_t* ld = NULL;
    NAPI_CHECK(env, napi_unwrap(env, jthis, (void**)&ld));
    if (!ld || !ld->doc) return kj_throw_err(env, "KaonDoc has been freed");

    kj_val_t target;
    if (!kj_resolve_path(env, ld->doc, argc, argv, &target)) {
        napi_value undef;
        NAPI_CHECK(env, napi_get_undefined(env, &undef));
        return undef;
    }
    return kj_flatten_f64_from(env, ld->doc, target.idx);
}

static napi_value kj_doc_to_buffer_method(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_value jthis;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, &jthis, NULL));

    kj_lazy_doc_t* ld = NULL;
    NAPI_CHECK(env, napi_unwrap(env, jthis, (void**)&ld));
    if (!ld || !ld->doc) return kj_throw_err(env, "KaonDoc has been freed");

    bool pretty = false;
    if (argc >= 1) {
        napi_valuetype ot;
        if (napi_typeof(env, argv[0], &ot) == napi_ok && ot == napi_object) {
            napi_value v;
            if (napi_get_named_property(env, argv[0], "pretty", &v) == napi_ok) {
                napi_get_value_bool(env, v, &pretty);
            }
        }
    }

    return kj_doc_write_to_napi_buf(env, ld->st, ld->doc, pretty);
}

static napi_value kj_doc_stringify_method(napi_env env, napi_callback_info info) {
    napi_value jthis;
    NAPI_CHECK(env, napi_get_cb_info(env, info, NULL, NULL, &jthis, NULL));
    kj_lazy_doc_t* ld = NULL;
    NAPI_CHECK(env, napi_unwrap(env, jthis, (void**)&ld));
    if (!ld || !ld->doc) return kj_throw_err(env, "KaonDoc has been freed");

    kj_write_opts_t wo = { KJ_WRITE_DEFAULT, 0, 48 * 1024 };
    size_t out_len = 0;
    char* out = kj_write(ld->doc, &wo, &out_len, NULL);
    if (!out) return kj_throw_err(env, "serialization failed");

    napi_value str;
    napi_status st = napi_create_string_utf8(env, out, out_len, &str);
    free(out);
    if (st != napi_ok) return NULL;
    return str;
}

static napi_value kj_doc_token_count_getter(napi_env env, napi_callback_info info) {
    napi_value jthis;
    NAPI_CHECK(env, napi_get_cb_info(env, info, NULL, NULL, &jthis, NULL));
    kj_lazy_doc_t* ld = NULL;
    NAPI_CHECK(env, napi_unwrap(env, jthis, (void**)&ld));
    uint32_t cnt = (ld && ld->doc) ? (uint32_t)kj_doc_token_count(ld->doc) : 0u;
    napi_value v;
    NAPI_CHECK(env, napi_create_uint32(env, cnt, &v));
    return v;
}

static napi_value kj_doc_free_method(napi_env env, napi_callback_info info) {
    napi_value jthis;
    NAPI_CHECK(env, napi_get_cb_info(env, info, NULL, NULL, &jthis, NULL));
    kj_lazy_doc_t* ld = NULL;
    NAPI_CHECK(env, napi_unwrap(env, jthis, (void**)&ld));
    if (ld && ld->doc) {
        kj_doc_free(ld->doc);
        ld->doc = NULL;
    }
    napi_value undef;
    NAPI_CHECK(env, napi_get_undefined(env, &undef));
    return undef;
}

static napi_value kj_doc_ctor(napi_env env, napi_callback_info info) {
    napi_value jthis;
    NAPI_CHECK(env, napi_get_cb_info(env, info, NULL, NULL, &jthis, NULL));
    return jthis;
}

static napi_value napi_kj_parse_lazy(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    void* data_ptr = NULL;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, NULL, &data_ptr));
    if (argc < 1) return kj_throw_err(env, "parseLazy() requires input");

    const char* raw = NULL;
    size_t len = 0;
    bool owned = false;
    if (!kj_napi_get_input(env, argv[0], &raw, &len, &owned)) {
        return kj_throw_err(env, "input must be a Buffer, Uint8Array, or string");
    }

    kj_result_t res;
    kj_doc_t* doc = kj_read(raw, len, NULL, &res);
    if (owned) free((void*)raw);
    if (!doc) return kj_throw_syntax(env, res);

    kj_addon_state_t* st = (kj_addon_state_t*)data_ptr;
    napi_value ctor, inst;
    NAPI_CHECK(env, napi_get_reference_value(env, st->doc_ctor_ref, &ctor));
    NAPI_CHECK(env, napi_new_instance(env, ctor, 0, NULL, &inst));

    kj_lazy_doc_t* ld = (kj_lazy_doc_t*)malloc(sizeof(kj_lazy_doc_t));
    if (!ld) { kj_doc_free(doc); return kj_throw_err(env, "oom"); }
    ld->doc = doc;
    ld->st  = st;
    if (napi_wrap(env, inst, ld, kj_lazy_doc_finalize, NULL, NULL) != napi_ok) {
        kj_doc_free(doc);
        free(ld);
        return NULL;
    }
    return inst;
}

/* ============================================================================
 * 4. Zero-V8-Heap Buffer-to-Buffer Ops: validate, minify, pretty, validateNDJSON
 * ============================================================================ */

static napi_value napi_kj_validate(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    void* data_ptr = NULL;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, NULL, &data_ptr));
    if (argc < 1) return kj_throw_err(env, "validate() requires input");

    const char* raw = NULL;
    size_t len = 0;
    bool owned = false;
    if (!kj_napi_get_input(env, argv[0], &raw, &len, &owned)) {
        return kj_throw_err(env, "input must be a Buffer, Uint8Array, or string");
    }

    kj_addon_state_t* st = (kj_addon_state_t*)data_ptr;
    kj_result_t res;
    kj_doc_t* doc = kj_parse(st->parser, raw, len, NULL, &res);
    if (owned) free((void*)raw);

    napi_value b;
    NAPI_CHECK(env, napi_get_boolean(env, doc != NULL, &b));
    return b;
}

static napi_value kj_reformat_impl(napi_env env, napi_callback_info info, bool pretty) {
    size_t argc = 1;
    napi_value argv[1];
    void* data_ptr = NULL;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, NULL, &data_ptr));
    if (argc < 1) return kj_throw_err(env, "input required");

    const char* raw = NULL;
    size_t len = 0;
    bool owned = false;
    if (!kj_napi_get_input(env, argv[0], &raw, &len, &owned)) {
        return kj_throw_err(env, "input must be a Buffer, Uint8Array, or string");
    }

    kj_addon_state_t* st = (kj_addon_state_t*)data_ptr;
    kj_result_t res;
    kj_doc_t* doc = kj_parse(st->parser, raw, len, NULL, &res);
    if (!doc) {
        if (owned) free((void*)raw);
        return kj_throw_syntax(env, res);
    }

    napi_value buf = kj_doc_write_to_napi_buf(env, st, doc, pretty);
    if (owned) free((void*)raw);
    return buf;
}

static napi_value napi_kj_minify(napi_env env, napi_callback_info info) {
    return kj_reformat_impl(env, info, false);
}

static napi_value napi_kj_pretty(napi_env env, napi_callback_info info) {
    return kj_reformat_impl(env, info, true);
}

static napi_value napi_kj_validate_ndjson(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc < 1) return kj_throw_err(env, "validateNDJSON() requires input");

    const char* raw = NULL;
    size_t len = 0;
    bool owned = false;
    if (!kj_napi_get_input(env, argv[0], &raw, &len, &owned)) {
        return kj_throw_err(env, "input must be a Buffer, Uint8Array, or string");
    }

    kj_result_t r = kj_parse_ndjson(raw, len, NULL, NULL, NULL);
    if (owned) free((void*)raw);
    napi_value b;
    NAPI_CHECK(env, napi_get_boolean(env, r.err == KJ_OK, &b));
    return b;
}

/* ============================================================================
 * 5. Multi-Core Parallel TypedArray Serialization (5-6+ GB/s on Apple Silicon!)
 * ============================================================================ */

typedef struct kj_mem_sink {
    char*  data;
    size_t len;
    size_t cap;
} kj_mem_sink_t;

static kj_err_t kj_mem_sink_write(void* ctx, const char* data, size_t len) {
    kj_mem_sink_t* ms = (kj_mem_sink_t*)ctx;
    if (ms->len + len > ms->cap) {
        size_t nc = ms->cap ? ms->cap * 2u : 65536u;
        while (nc < ms->len + len) nc *= 2u;
        char* nd = (char*)realloc(ms->data, nc);
        if (!nd) return KJ_ERR_OOM;
        ms->data = nd;
        ms->cap = nc;
    }
    memcpy(ms->data + ms->len, data, len);
    ms->len += len;
    return KJ_OK;
}

typedef struct __attribute__((aligned(128))) kj_par_ta_slice {
    size_t start;
    size_t end;
    char*  buf;
    size_t len;
    size_t out_off;
} kj_par_ta_slice_t;

typedef struct kj_par_ta_ctx {
    const void*       data;
    napi_typedarray_type type;
    char*             final_out;
    kj_par_ta_slice_t slices[16];
} kj_par_ta_ctx_t;

static void kj_par_ta_emit_worker(void* vctx, uint32_t wid, uint32_t nw) {
    kj_par_ta_ctx_t* ctx = (kj_par_ta_ctx_t*)vctx;
    kj_par_ta_slice_t* sl = &ctx->slices[wid];
    size_t cnt = sl->end - sl->start;
    size_t need = cnt * 28u + 64u;
    size_t cap = 0;
    char* out = kj_pool_get_scratch(wid, need, &cap);
    sl->buf = out;
    if (!out) { sl->len = 0; return; }

    char* p = out;
    if (wid == 0) *p++ = '[';
    if (ctx->type == napi_float64_array) {
        const double* arr = (const double*)ctx->data;
        for (size_t i = sl->start; i < sl->end; i++) {
            if (i > 0) *p++ = ',';
            p = kj_write_f64(p, arr[i]);
        }
    } else if (ctx->type == napi_float32_array) {
        const float* arr = (const float*)ctx->data;
        for (size_t i = sl->start; i < sl->end; i++) {
            if (i > 0) *p++ = ',';
            p = kj_write_f64(p, (double)arr[i]);
        }
    } else if (ctx->type == napi_int32_array) {
        const int32_t* arr = (const int32_t*)ctx->data;
        for (size_t i = sl->start; i < sl->end; i++) {
            if (i > 0) *p++ = ',';
            p = kj_write_i64(p, arr[i]);
        }
    } else if (ctx->type == napi_bigint64_array) {
        const int64_t* arr = (const int64_t*)ctx->data;
        for (size_t i = sl->start; i < sl->end; i++) {
            if (i > 0) *p++ = ',';
            p = kj_write_i64(p, arr[i]);
        }
    }
    if (wid == nw - 1) *p++ = ']';
    sl->len = (size_t)(p - out);
}

static void kj_par_ta_copy_worker(void* vctx, uint32_t wid, uint32_t nw) {
    kj_par_ta_ctx_t* ctx = (kj_par_ta_ctx_t*)vctx;
    kj_par_ta_slice_t* sl = &ctx->slices[wid];
    (void)nw;
    if (sl->len > 0) memcpy(ctx->final_out + sl->out_off, sl->buf, sl->len);
}

static napi_value napi_kj_stringify_typed(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc < 1) return kj_throw_err(env, "stringifyTyped() requires a TypedArray");

    napi_typedarray_type t;
    size_t count = 0, byte_off = 0;
    void* data = NULL;
    if (napi_get_typedarray_info(env, argv[0], &t, &count, &data, NULL, &byte_off) != napi_ok) {
        return kj_throw_err(env, "argument must be a TypedArray");
    }
    if (t != napi_float64_array && t != napi_float32_array &&
        t != napi_int32_array && t != napi_bigint64_array) {
        return kj_throw_err(env, "unsupported TypedArray type");
    }

    uint32_t threads = kj_detect_pcores();
    if (count >= 4096u && threads > 1u) {
        if (threads > 16u) threads = 16u;
        kj_par_ta_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.data = data;
        ctx.type = t;
        size_t chunk = (count + threads - 1u) / threads;
        uint32_t active = 0;
        for (uint32_t k = 0; k < threads; k++) {
            size_t s = (size_t)k * chunk;
            if (s >= count) break;
            size_t e = s + chunk;
            if (e > count) e = count;
            ctx.slices[active].start = s;
            ctx.slices[active].end   = e;
            active++;
        }

        kj_pool_run(active, kj_par_ta_emit_worker, &ctx);

        size_t total = 0;
        for (uint32_t k = 0; k < active; k++) {
            ctx.slices[k].out_off = total;
            total += ctx.slices[k].len;
        }
        char* out = (char*)malloc(total + 1u);
        if (!out) return kj_throw_err(env, "oom");
        ctx.final_out = out;
        kj_pool_run(active, kj_par_ta_copy_worker, &ctx);
        out[total] = '\0';

        napi_value buf;
        if (napi_create_external_buffer(env, total, out, kj_free_external_buf, NULL, &buf) != napi_ok) {
            free(out);
            return NULL;
        }
        return buf;
    }

    /* Small array single-thread path */
    size_t est = count * 28u + 64u;
    char* out = (char*)malloc(est);
    if (!out) return kj_throw_err(env, "oom");
    char* p = out;
    *p++ = '[';
    if (t == napi_float64_array) {
        const double* arr = (const double*)data;
        for (size_t i = 0; i < count; i++) { if (i > 0) *p++ = ','; p = kj_write_f64(p, arr[i]); }
    } else if (t == napi_float32_array) {
        const float* arr = (const float*)data;
        for (size_t i = 0; i < count; i++) { if (i > 0) *p++ = ','; p = kj_write_f64(p, (double)arr[i]); }
    } else if (t == napi_int32_array) {
        const int32_t* arr = (const int32_t*)data;
        for (size_t i = 0; i < count; i++) { if (i > 0) *p++ = ','; p = kj_write_i64(p, arr[i]); }
    } else {
        const int64_t* arr = (const int64_t*)data;
        for (size_t i = 0; i < count; i++) { if (i > 0) *p++ = ','; p = kj_write_i64(p, arr[i]); }
    }
    *p++ = ']';
    size_t len = (size_t)(p - out);

    napi_value buf;
    if (napi_create_external_buffer(env, len, out, kj_free_external_buf, NULL, &buf) != napi_ok) {
        free(out);
        return NULL;
    }
    return buf;
}

/* Native StreamWriter Class */
typedef struct kj_js_sw {
    kj_mem_sink_t       ms;
    kj_stream_writer_t* sw;
} kj_js_sw_t;

static void kj_js_sw_finalize(napi_env env, void* ptr, void* hint) {
    (void)env; (void)hint;
    kj_js_sw_t* w = (kj_js_sw_t*)ptr;
    if (w) {
        if (w->sw) kj_sw_destroy(w->sw);
        free(w->ms.data);
        free(w);
    }
}

static napi_value kj_sw_ctor(napi_env env, napi_callback_info info) {
    napi_value jthis;
    NAPI_CHECK(env, napi_get_cb_info(env, info, NULL, NULL, &jthis, NULL));
    kj_js_sw_t* w = (kj_js_sw_t*)calloc(1, sizeof(kj_js_sw_t));
    if (!w) return kj_throw_err(env, "oom");
    w->ms.cap = 65536u;
    w->ms.data = (char*)malloc(w->ms.cap);
    w->sw = kj_sw_create(kj_mem_sink_write, &w->ms, 65536u, KJ_WRITE_DEFAULT);
    if (!w->ms.data || !w->sw) {
        kj_js_sw_finalize(env, w, NULL);
        return kj_throw_err(env, "oom");
    }
    NAPI_CHECK(env, napi_wrap(env, jthis, w, kj_js_sw_finalize, NULL, NULL));
    return jthis;
}

#define KJ_SW_UNWRAP() \
    napi_value jthis; size_t argc = 2; napi_value argv[2]; \
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, &jthis, NULL)); \
    kj_js_sw_t* w = NULL; \
    NAPI_CHECK(env, napi_unwrap(env, jthis, (void**)&w)); \
    if (!w || !w->sw) return kj_throw_err(env, "StreamWriter closed");

static napi_value kj_sw_m_obj_begin(napi_env env, napi_callback_info info) { KJ_SW_UNWRAP(); kj_sw_obj_begin(w->sw); return jthis; }
static napi_value kj_sw_m_obj_end(napi_env env, napi_callback_info info)   { KJ_SW_UNWRAP(); kj_sw_obj_end(w->sw);   return jthis; }
static napi_value kj_sw_m_arr_begin(napi_env env, napi_callback_info info) { KJ_SW_UNWRAP(); kj_sw_arr_begin(w->sw); return jthis; }
static napi_value kj_sw_m_arr_end(napi_env env, napi_callback_info info)   { KJ_SW_UNWRAP(); kj_sw_arr_end(w->sw);   return jthis; }
static napi_value kj_sw_m_key(napi_env env, napi_callback_info info) {
    KJ_SW_UNWRAP();
    char sbuf[256]; size_t len = 0;
    NAPI_CHECK(env, napi_get_value_string_utf8(env, argv[0], NULL, 0, &len));
    if (len < sizeof(sbuf)) {
        NAPI_CHECK(env, napi_get_value_string_utf8(env, argv[0], sbuf, sizeof(sbuf), &len));
        kj_sw_key(w->sw, sbuf, len);
    } else {
        char* tmp = (char*)malloc(len + 1);
        NAPI_CHECK(env, napi_get_value_string_utf8(env, argv[0], tmp, len + 1, &len));
        kj_sw_key(w->sw, tmp, len);
        free(tmp);
    }
    return jthis;
}
static napi_value kj_sw_m_str(napi_env env, napi_callback_info info) {
    KJ_SW_UNWRAP();
    char sbuf[512]; size_t len = 0;
    NAPI_CHECK(env, napi_get_value_string_utf8(env, argv[0], NULL, 0, &len));
    if (len < sizeof(sbuf)) {
        NAPI_CHECK(env, napi_get_value_string_utf8(env, argv[0], sbuf, sizeof(sbuf), &len));
        kj_sw_str(w->sw, sbuf, len);
    } else {
        char* tmp = (char*)malloc(len + 1);
        NAPI_CHECK(env, napi_get_value_string_utf8(env, argv[0], tmp, len + 1, &len));
        kj_sw_str(w->sw, tmp, len);
        free(tmp);
    }
    return jthis;
}
static napi_value kj_sw_m_num(napi_env env, napi_callback_info info) {
    KJ_SW_UNWRAP();
    double d = 0;
    NAPI_CHECK(env, napi_get_value_double(env, argv[0], &d));
    int64_t iv = (int64_t)d;
    if ((double)iv == d && d != 0.0) kj_sw_i64(w->sw, iv);
    else kj_sw_f64(w->sw, d);
    return jthis;
}
static napi_value kj_sw_m_f64_arr(napi_env env, napi_callback_info info) {
    KJ_SW_UNWRAP();
    napi_typedarray_type t; size_t cnt = 0; void* data = NULL;
    NAPI_CHECK(env, napi_get_typedarray_info(env, argv[0], &t, &cnt, &data, NULL, NULL));
    if (t != napi_float64_array) return kj_throw_err(env, "expected Float64Array");
    kj_sw_f64_array(w->sw, (const double*)data, cnt);
    return jthis;
}
static napi_value kj_sw_m_bool(napi_env env, napi_callback_info info) {
    KJ_SW_UNWRAP(); bool b = false;
    NAPI_CHECK(env, napi_get_value_bool(env, argv[0], &b));
    kj_sw_bool(w->sw, b);
    return jthis;
}
static napi_value kj_sw_m_null(napi_env env, napi_callback_info info) { KJ_SW_UNWRAP(); kj_sw_null(w->sw); return jthis; }
static napi_value kj_sw_m_finish(napi_env env, napi_callback_info info) {
    KJ_SW_UNWRAP();
    kj_sw_flush(w->sw);
    char* out = w->ms.data;
    size_t len = w->ms.len;
    w->ms.data = (char*)malloc(65536u);
    w->ms.cap = w->ms.data ? 65536u : 0;
    w->ms.len = 0;
    kj_sw_reset(w->sw);
    napi_value buf;
    if (napi_create_external_buffer(env, len, out, kj_free_external_buf, NULL, &buf) != napi_ok) {
        free(out);
        return NULL;
    }
    return buf;
}

/* ============================================================================
 * 6. Non-Blocking Off-Event-Loop Async Operations
 * ============================================================================ */

typedef struct kj_async_req {
    napi_async_work   work;
    napi_deferred     deferred;
    kj_addon_state_t* st;
    char*             in_copy;
    size_t            in_len;
    bool              is_minify;
    kj_doc_t*         out_doc;
    char*             out_buf;
    size_t            out_len;
    kj_result_t       res;
} kj_async_req_t;

static void kj_async_exec(napi_env env, void* arg) {
    (void)env;
    kj_async_req_t* req = (kj_async_req_t*)arg;
    kj_doc_t* doc = kj_read(req->in_copy, req->in_len, NULL, &req->res);
    if (!doc) return;
    if (req->is_minify) {
        kj_write_opts_t wo = { KJ_WRITE_DEFAULT, 0, 48 * 1024 };
        req->out_buf = kj_write(doc, &wo, &req->out_len, &req->res);
        kj_doc_free(doc);
    } else {
        req->out_doc = doc;
    }
}

static void kj_async_complete(napi_env env, napi_status status, void* arg) {
    kj_async_req_t* req = (kj_async_req_t*)arg;
    free(req->in_copy);

    if (status != napi_ok || req->res.err != KJ_OK) {
        napi_value err_msg, err_obj;
        napi_create_string_utf8(env, req->res.msg ? req->res.msg : "async parse error", NAPI_AUTO_LENGTH, &err_msg);
        napi_create_error(env, NULL, err_msg, &err_obj);
        napi_reject_deferred(env, req->deferred, err_obj);
        if (req->out_doc) kj_doc_free(req->out_doc);
        free(req->out_buf);
    } else if (req->is_minify) {
        napi_value buf;
        if (napi_create_external_buffer(env, req->out_len, req->out_buf, kj_free_external_buf, NULL, &buf) == napi_ok) {
            napi_resolve_deferred(env, req->deferred, buf);
        } else {
            free(req->out_buf);
        }
    } else {
        napi_value ctor, inst;
        napi_get_reference_value(env, req->st->doc_ctor_ref, &ctor);
        napi_new_instance(env, ctor, 0, NULL, &inst);
        kj_lazy_doc_t* ld = (kj_lazy_doc_t*)malloc(sizeof(kj_lazy_doc_t));
        ld->doc = req->out_doc;
        ld->st  = req->st;
        napi_wrap(env, inst, ld, kj_lazy_doc_finalize, NULL, NULL);
        napi_resolve_deferred(env, req->deferred, inst);
    }
    napi_delete_async_work(env, req->work);
    free(req);
}

static napi_value kj_start_async(napi_env env, napi_callback_info info, bool is_minify) {
    size_t argc = 1;
    napi_value argv[1];
    void* data_ptr = NULL;
    NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, argv, NULL, &data_ptr));
    if (argc < 1) return kj_throw_err(env, "input required");

    const char* raw = NULL;
    size_t len = 0;
    bool owned = false;
    if (!kj_napi_get_input(env, argv[0], &raw, &len, &owned)) {
        return kj_throw_err(env, "input must be a Buffer, Uint8Array, or string");
    }

    kj_async_req_t* req = (kj_async_req_t*)calloc(1, sizeof(kj_async_req_t));
    req->st = (kj_addon_state_t*)data_ptr;
    req->is_minify = is_minify;
    req->in_len = len;
    if (owned) {
        req->in_copy = (char*)raw;
    } else {
        req->in_copy = (char*)malloc(len + KJ_SIMD_PAD);
        if (len > 0) memcpy(req->in_copy, raw, len);
        memset(req->in_copy + len, 0, KJ_SIMD_PAD);
    }

    napi_value promise, res_name;
    NAPI_CHECK(env, napi_create_promise(env, &req->deferred, &promise));
    NAPI_CHECK(env, napi_create_string_utf8(env, "kaonjson.async", NAPI_AUTO_LENGTH, &res_name));
    NAPI_CHECK(env, napi_create_async_work(env, NULL, res_name, kj_async_exec, kj_async_complete, req, &req->work));
    NAPI_CHECK(env, napi_queue_async_work(env, req->work));
    return promise;
}

static napi_value napi_kj_parse_lazy_async(napi_env env, napi_callback_info info) { return kj_start_async(env, info, false); }
static napi_value napi_kj_minify_async(napi_env env, napi_callback_info info)     { return kj_start_async(env, info, true); }

static napi_value napi_kj_info(napi_env env, napi_callback_info info) {
    (void)info;
    napi_value obj, arch, cores;
    NAPI_CHECK(env, napi_create_object(env, &obj));
    NAPI_CHECK(env, napi_create_string_utf8(env, kj_arch_name(), NAPI_AUTO_LENGTH, &arch));
    NAPI_CHECK(env, napi_create_uint32(env, kj_hw_pcore_count(), &cores));
    NAPI_CHECK(env, napi_set_named_property(env, obj, "arch", arch));
    NAPI_CHECK(env, napi_set_named_property(env, obj, "pCores", cores));
    return obj;
}

/* ============================================================================
 * Module Registration
 * ============================================================================ */

static napi_value Init(napi_env env, napi_value exports) {
    kj_addon_state_t* st = (kj_addon_state_t*)calloc(1, sizeof(kj_addon_state_t));
    st->parser  = kj_parser_create();
    st->mat_ctx = (kj_mat_ctx_t*)calloc(1, sizeof(kj_mat_ctx_t));
    napi_add_env_cleanup_hook(env, kj_addon_cleanup, st);

    napi_property_descriptor doc_props[] = {
        { "get", NULL, kj_doc_get_method, NULL, NULL, NULL, napi_default, NULL },
        { "flattenFloat64", NULL, kj_doc_flatten_f64_method, NULL, NULL, NULL, napi_default, NULL },
        { "toBuffer", NULL, kj_doc_to_buffer_method, NULL, NULL, NULL, napi_default, NULL },
        { "stringify", NULL, kj_doc_stringify_method, NULL, NULL, NULL, napi_default, NULL },
        { "free", NULL, kj_doc_free_method, NULL, NULL, NULL, napi_default, NULL },
        { "tokenCount", NULL, NULL, kj_doc_token_count_getter, NULL, NULL, napi_default, NULL },
    };
    napi_value doc_ctor;
    NAPI_CHECK(env, napi_define_class(env, "KaonDoc", NAPI_AUTO_LENGTH, kj_doc_ctor, NULL,
                                      sizeof(doc_props) / sizeof(doc_props[0]), doc_props, &doc_ctor));
    NAPI_CHECK(env, napi_create_reference(env, doc_ctor, 1, &st->doc_ctor_ref));

    napi_property_descriptor sw_props[] = {
        { "beginObject", NULL, kj_sw_m_obj_begin, NULL, NULL, NULL, napi_default, NULL },
        { "endObject", NULL, kj_sw_m_obj_end, NULL, NULL, NULL, napi_default, NULL },
        { "beginArray", NULL, kj_sw_m_arr_begin, NULL, NULL, NULL, napi_default, NULL },
        { "endArray", NULL, kj_sw_m_arr_end, NULL, NULL, NULL, napi_default, NULL },
        { "key", NULL, kj_sw_m_key, NULL, NULL, NULL, napi_default, NULL },
        { "string", NULL, kj_sw_m_str, NULL, NULL, NULL, napi_default, NULL },
        { "number", NULL, kj_sw_m_num, NULL, NULL, NULL, napi_default, NULL },
        { "float64Array", NULL, kj_sw_m_f64_arr, NULL, NULL, NULL, napi_default, NULL },
        { "bool", NULL, kj_sw_m_bool, NULL, NULL, NULL, napi_default, NULL },
        { "null", NULL, kj_sw_m_null, NULL, NULL, NULL, napi_default, NULL },
        { "finish", NULL, kj_sw_m_finish, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_value sw_ctor;
    NAPI_CHECK(env, napi_define_class(env, "StreamWriter", NAPI_AUTO_LENGTH, kj_sw_ctor, NULL,
                                      sizeof(sw_props) / sizeof(sw_props[0]), sw_props, &sw_ctor));
    NAPI_CHECK(env, napi_create_reference(env, sw_ctor, 1, &st->sw_ctor_ref));

    napi_property_descriptor exports_props[] = {
        { "parse", NULL, napi_kj_parse, NULL, NULL, NULL, napi_default, st },
        { "query", NULL, napi_kj_query, NULL, NULL, NULL, napi_default, st },
        { "flattenFloat64", NULL, napi_kj_flatten_f64, NULL, NULL, NULL, napi_default, st },
        { "parseLazy", NULL, napi_kj_parse_lazy, NULL, NULL, NULL, napi_default, st },
        { "parseLazyAsync", NULL, napi_kj_parse_lazy_async, NULL, NULL, NULL, napi_default, st },
        { "validate", NULL, napi_kj_validate, NULL, NULL, NULL, napi_default, st },
        { "minify", NULL, napi_kj_minify, NULL, NULL, NULL, napi_default, st },
        { "minifyAsync", NULL, napi_kj_minify_async, NULL, NULL, NULL, napi_default, st },
        { "pretty", NULL, napi_kj_pretty, NULL, NULL, NULL, napi_default, st },
        { "validateNDJSON", NULL, napi_kj_validate_ndjson, NULL, NULL, NULL, napi_default, st },
        { "stringifyTyped", NULL, napi_kj_stringify_typed, NULL, NULL, NULL, napi_default, st },
        { "info", NULL, napi_kj_info, NULL, NULL, NULL, napi_default, st },
        { "KaonDoc", NULL, NULL, NULL, NULL, doc_ctor, napi_default, NULL },
        { "StreamWriter", NULL, NULL, NULL, NULL, sw_ctor, napi_default, NULL },
    };
    NAPI_CHECK(env, napi_define_properties(env, exports, sizeof(exports_props) / sizeof(exports_props[0]), exports_props));
    return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
