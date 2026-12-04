#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kaonjson/kj.h"
#include "kj_internal.h"

#if KJ_ARCH_ARM64
#include <arm_neon.h>
#endif

/* Compat macros for Python 3.9 */
#if PY_VERSION_HEX < 0x030A0000
static inline int Py_IsNone(PyObject* x) { return x == Py_None; }
static inline int Py_IsTrue(PyObject* x) { return x == Py_True; }
static inline int Py_IsFalse(PyObject* x) { return x == Py_False; }
#endif

/* ============================================================================
 * Custom JSONDecodeError (subclass of ValueError, with .pos and .code)
 * ============================================================================ */

static PyObject* g_decode_error = NULL;

static void kj_py_set_decode_error(kj_result_t res) {
    char msg[192];
    snprintf(msg, sizeof(msg), "kaonjson parse error (%d) at byte %zu: %s",
             (int)res.err, res.pos, res.msg ? res.msg : "invalid JSON");
    PyObject* py_msg = PyUnicode_FromString(msg);
    if (!py_msg) return;
    PyObject* exc = PyObject_CallOneArg(g_decode_error ? g_decode_error : PyExc_ValueError, py_msg);
    Py_DECREF(py_msg);
    if (!exc) return;
    PyObject* py_pos  = PyLong_FromSize_t(res.pos);
    PyObject* py_code = PyLong_FromLong((long)res.err);
    if (py_pos)  { PyObject_SetAttrString(exc, "pos", py_pos);   Py_DECREF(py_pos); }
    if (py_code) { PyObject_SetAttrString(exc, "code", py_code); Py_DECREF(py_code); }
    PyErr_SetObject(g_decode_error ? g_decode_error : PyExc_ValueError, exc);
    Py_DECREF(exc);
}

/* ============================================================================
 * Lock-Free Reusable Parser & Scratch Buffer Pool (100% Thread/GIL-Release Safe)
 * ============================================================================ */

static _Atomic(kj_parser_t*) g_cached_parser = NULL;

static kj_parser_t* kj_py_borrow_parser(void) {
    kj_parser_t* p = atomic_exchange_explicit(&g_cached_parser, NULL, memory_order_acq_rel);
    return p ? p : kj_parser_create();
}

static void kj_py_return_parser(kj_parser_t* p) {
    if (!p) return;
    kj_parser_t* prev = atomic_exchange_explicit(&g_cached_parser, p, memory_order_acq_rel);
    if (prev) kj_parser_destroy(prev);
}

typedef struct kj_py_buf {
    char*  data;
    size_t len;
    size_t cap;
} kj_py_buf_t;

static _Atomic(kj_py_buf_t*) g_cached_wbuf = NULL;

static kj_py_buf_t* kj_py_borrow_wbuf(size_t init_cap) {
    kj_py_buf_t* b = atomic_exchange_explicit(&g_cached_wbuf, NULL, memory_order_acq_rel);
    if (!b) {
        b = (kj_py_buf_t*)calloc(1, sizeof(kj_py_buf_t));
        if (!b) return NULL;
    }
    b->len = 0;
    if (b->cap < init_cap) {
        size_t nc = b->cap ? b->cap : 65536u;
        while (nc < init_cap) nc *= 2u;
        char* nb = (char*)realloc(b->data, nc);
        if (!nb) return NULL;
        b->data = nb;
        b->cap = nc;
    }
    return b;
}

static void kj_py_return_wbuf(kj_py_buf_t* b) {
    if (!b) return;
    /* Cap retained scratch at 16 MB so one giant serialize doesn't pin RAM forever */
    if (b->cap > 16u * 1024u * 1024u) {
        free(b->data);
        free(b);
        return;
    }
    kj_py_buf_t* prev = atomic_exchange_explicit(&g_cached_wbuf, b, memory_order_acq_rel);
    if (prev) {
        free(prev->data);
        free(prev);
    }
}

KJ_INLINE bool kj_py_buf_ensure(kj_py_buf_t* b, size_t extra) {
    if (KJ_LIKELY(b->len + extra <= b->cap)) return true;
    size_t nc = b->cap ? b->cap * 2u : 65536u;
    while (nc < b->len + extra) nc *= 2u;
    char* nb = (char*)realloc(b->data, nc);
    if (!nb) {
        PyErr_NoMemory();
        return false;
    }
    b->data = nb;
    b->cap = nc;
    return true;
}

/* ============================================================================
 * Zero-Copy Input Extraction (bytes, bytearray, memoryview, str)
 * ============================================================================ */

typedef struct kj_py_input {
    const char* ptr;
    size_t      len;
    Py_buffer   view;
    bool        has_view;
} kj_py_input_t;

static bool kj_py_get_input(PyObject* obj, kj_py_input_t* inp) {
    inp->ptr = NULL;
    inp->len = 0;
    inp->has_view = false;

    if (PyBytes_Check(obj)) {
        char* p = NULL;
        Py_ssize_t n = 0;
        if (PyBytes_AsStringAndSize(obj, &p, &n) < 0) return false;
        inp->ptr = p;
        inp->len = (size_t)n;
        return true;
    }
    if (PyUnicode_Check(obj)) {
        Py_ssize_t n = 0;
        const char* p = PyUnicode_AsUTF8AndSize(obj, &n);
        if (!p) return false;
        inp->ptr = p;
        inp->len = (size_t)n;
        return true;
    }
    if (PyObject_GetBuffer(obj, &inp->view, PyBUF_SIMPLE) == 0) {
        inp->has_view = true;
        inp->ptr = (const char*)inp->view.buf;
        inp->len = (size_t)inp->view.len;
        return true;
    }
    PyErr_SetString(PyExc_TypeError, "input must be bytes, bytearray, memoryview, or str");
    return false;
}

static void kj_py_release_input(kj_py_input_t* inp) {
    if (inp->has_view) {
        PyBuffer_Release(&inp->view);
        inp->has_view = false;
    }
}

/* ============================================================================
 * NEON ASCII Helper & Persistent L1 Key-Interning Cache (GIL-Protected)
 * ============================================================================ */

KJ_INLINE bool kj_py_is_ascii(const char* s, size_t len) {
    const uint8_t* p = (const uint8_t*)s;
    size_t i = 0;
#if KJ_ARCH_ARM64
    if (len >= 16) {
        uint8x16_t acc = vdupq_n_u8(0);
        for (; i + 16 <= len; i += 16) {
            acc = vorrq_u8(acc, vld1q_u8(p + i));
        }
        if (vmaxvq_u8(acc) & 0x80u) return false;
    }
#endif
    uint8_t tail = 0;
    for (; i < len; i++) tail |= p[i];
    return (tail & 0x80u) == 0;
}

KJ_INLINE uint64_t kj_py_hash_bytes(const char* s, uint32_t len) {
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

/* Persistent 4096-slot L1 key cache: caches short interned PyUnicodeObject keys
 * (len <= 64) across calls with pre-computed Python hash! */
#define KJ_PY_KEY_CACHE_SIZE 4096u
#define KJ_PY_KEY_CACHE_MASK (KJ_PY_KEY_CACHE_SIZE - 1u)
#define KJ_PY_MAX_CACHED_KEY 64u

typedef struct kj_py_key_slot {
    uint64_t  hash;
    PyObject* py_key; /* owned ref, ASCII interned */
    uint32_t  len;
    char      bytes[KJ_PY_MAX_CACHED_KEY];
} kj_py_key_slot_t;

static kj_py_key_slot_t g_key_cache[KJ_PY_KEY_CACHE_SIZE];
static PyObject* g_empty_str = NULL;

KJ_INLINE PyObject* kj_py_create_str(const char* s, size_t len) {
    if (len == 0) {
        Py_INCREF(g_empty_str);
        return g_empty_str;
    }
    if (KJ_LIKELY(kj_py_is_ascii(s, len))) {
        PyObject* u = PyUnicode_New((Py_ssize_t)len, 127);
        if (KJ_UNLIKELY(!u)) return NULL;
        memcpy(PyUnicode_1BYTE_DATA(u), s, len);
        return u;
    }
    return PyUnicode_FromStringAndSize(s, (Py_ssize_t)len);
}

/* Returns a NEW reference (caller must Py_DECREF). Safe across arbitrary recursive evictions! */
KJ_INLINE PyObject* kj_py_get_key(const char* s, size_t len) {
    if (KJ_UNLIKELY(len == 0)) {
        Py_INCREF(g_empty_str);
        return g_empty_str;
    }
    if (KJ_LIKELY(len <= KJ_PY_MAX_CACHED_KEY)) {
        uint64_t h = kj_py_hash_bytes(s, (uint32_t)len);
        uint32_t slot = (uint32_t)h & KJ_PY_KEY_CACHE_MASK;
        kj_py_key_slot_t* e = &g_key_cache[slot];
        if (KJ_LIKELY(e->hash == h && e->len == (uint32_t)len && memcmp(e->bytes, s, len) == 0)) {
            Py_INCREF(e->py_key);
            return e->py_key;
        }
        PyObject* k = kj_py_create_str(s, len);
        if (KJ_UNLIKELY(!k)) return NULL;
        PyUnicode_InternInPlace(&k);
        if (PyObject_Hash(k) == -1) {
            Py_DECREF(k);
            return NULL;
        }
        Py_XDECREF(e->py_key);
        e->hash   = h;
        e->len    = (uint32_t)len;
        e->py_key = k; /* cache owns this ref */
        memcpy(e->bytes, s, len);
        Py_INCREF(k);  /* caller owns this ref */
        return k;
    }
    return kj_py_create_str(s, len);
}

/* ============================================================================
 * Direct CPython Heap Materializer (Flat Tape -> PyObject*)
 * ============================================================================ */

static PyObject* kj_py_materialize(const kj_doc_t* doc, uint32_t idx, uint32_t* out_next);

static PyObject* kj_py_materialize(const kj_doc_t* doc, uint32_t idx, uint32_t* out_next) {
    const uint64_t* tape = doc->tape;
    uint64_t w = tape[idx];
    uint32_t tag = kj_tape_tag(w);

    switch (tag) {
        case KJ_TAG_NULL:
            *out_next = idx + 1u;
            Py_RETURN_NONE;

        case KJ_TAG_TRUE:
            *out_next = idx + 1u;
            Py_RETURN_TRUE;

        case KJ_TAG_FALSE:
            *out_next = idx + 1u;
            Py_RETURN_FALSE;

        case KJ_TAG_INT_INLINE:
            *out_next = idx + 1u;
            return PyLong_FromLongLong((long long)kj_decode_inline_int(w));

        case KJ_TAG_INT64:
            *out_next = idx + 2u;
            return PyLong_FromLongLong((long long)(int64_t)tape[idx + 1]);

        case KJ_TAG_UINT64:
            *out_next = idx + 2u;
            return PyLong_FromUnsignedLongLong((unsigned long long)tape[idx + 1]);

        case KJ_TAG_DOUBLE: {
            double dv;
            memcpy(&dv, &tape[idx + 1], 8);
            *out_next = idx + 2u;
            return PyFloat_FromDouble(dv);
        }

        case KJ_TAG_STRING:
        case KJ_TAG_KEY: {
            uint32_t off = (uint32_t)w;
            uint32_t len = (uint32_t)((w >> KJ_STR_LEN_SHIFT) & KJ_STR_LEN_MASK);
            bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
            const char* s = (in_unesc ? doc->unesc_buf : doc->src_buf) + off;
            *out_next = idx + 1u;
            return kj_py_create_str(s, len);
        }

        case KJ_TAG_STRING_EXT:
        case KJ_TAG_KEY_EXT: {
            uint64_t off = tape[idx + 1];
            uint64_t len = tape[idx + 2];
            bool in_unesc = (w & KJ_STR_UNESC_BIT) != 0;
            const char* s = (in_unesc ? doc->unesc_buf : doc->src_buf) + off;
            *out_next = idx + 3u;
            return kj_py_create_str(s, (size_t)len);
        }

        case KJ_TAG_ARR_START: {
            uint32_t end_idx = (uint32_t)w;
            uint32_t count = (uint32_t)((w >> KJ_CNT_SHIFT) & KJ_CNT_MASK);
            *out_next = end_idx + 1u;

            PyObject* list = PyList_New((Py_ssize_t)count);
            if (KJ_UNLIKELY(!list)) return NULL;

            uint32_t cur = idx + 1u;
            Py_ssize_t i = 0;

            /* Fast path for homogeneous float arrays (e.g. canada.json [lon, lat] & mesh.json):
             * skips switch dispatch overhead inside dense numeric arrays! */
            while (cur < end_idx) {
                uint64_t ew = tape[cur];
                uint32_t et = kj_tape_tag(ew);
                PyObject* item;
                if (et == KJ_TAG_DOUBLE) {
                    double dv;
                    memcpy(&dv, &tape[cur + 1], 8);
                    item = PyFloat_FromDouble(dv);
                    cur += 2u;
                } else if (et == KJ_TAG_INT_INLINE) {
                    item = PyLong_FromLongLong((long long)kj_decode_inline_int(ew));
                    cur += 1u;
                } else {
                    item = kj_py_materialize(doc, cur, &cur);
                }
                if (KJ_UNLIKELY(!item)) {
                    Py_DECREF(list);
                    return NULL;
                }
                PyList_SET_ITEM(list, i++, item); /* steals ref */
            }
            return list;
        }

        case KJ_TAG_OBJ_START: {
            uint32_t end_idx = (uint32_t)w;
            uint32_t count = (uint32_t)((w >> KJ_CNT_SHIFT) & KJ_CNT_MASK);
            *out_next = end_idx + 1u;

            PyObject* dict = (count > 0) ? _PyDict_NewPresized((Py_ssize_t)count) : PyDict_New();
            if (KJ_UNLIKELY(!dict)) return NULL;

            uint32_t cur = idx + 1u;
            while (cur < end_idx) {
                uint64_t kw = tape[cur];
                uint32_t ktag = kj_tape_tag(kw);
                const char* ks;
                size_t klen;
                uint32_t v_idx;
                bool in_unesc = (kw & KJ_STR_UNESC_BIT) != 0;
                if (KJ_LIKELY(ktag == KJ_TAG_KEY)) {
                    ks = (in_unesc ? doc->unesc_buf : doc->src_buf) + (uint32_t)kw;
                    klen = (size_t)((kw >> KJ_STR_LEN_SHIFT) & KJ_STR_LEN_MASK);
                    v_idx = cur + 1u;
                } else {
                    ks = (in_unesc ? doc->unesc_buf : doc->src_buf) + tape[cur + 1];
                    klen = (size_t)tape[cur + 2];
                    v_idx = cur + 3u;
                }
                PyObject* py_key = kj_py_get_key(ks, klen);
                if (KJ_UNLIKELY(!py_key)) {
                    Py_DECREF(dict);
                    return NULL;
                }
                PyObject* py_val = kj_py_materialize(doc, v_idx, &cur);
                if (KJ_UNLIKELY(!py_val)) {
                    Py_DECREF(py_key);
                    Py_DECREF(dict);
                    return NULL;
                }
                int rc = PyDict_SetItem(dict, py_key, py_val);
                Py_DECREF(py_val);
                Py_DECREF(py_key);
                if (KJ_UNLIKELY(rc < 0)) {
                    Py_DECREF(dict);
                    return NULL;
                }
            }
            return dict;
        }

        default:
            *out_next = idx + 1u;
            Py_RETURN_NONE;
    }
}

/* ============================================================================
 * Path Navigation & Numeric Flattening Helpers
 * ============================================================================ */

static bool kj_py_resolve_path(const kj_doc_t* doc, PyObject* const* args,
                               Py_ssize_t nargs, kj_val_t* out_val) {
    kj_val_t cur = kj_doc_root(doc);
    for (Py_ssize_t i = 0; i < nargs; i++) {
        PyObject* seg = args[i];
        if (PyUnicode_Check(seg)) {
            if (kj_val_type(cur) != KJ_TYPE_OBJECT) return false;
            Py_ssize_t klen = 0;
            const char* ks = PyUnicode_AsUTF8AndSize(seg, &klen);
            if (!ks) return false;
            kj_val_t next;
            if (!kj_obj_get(cur, ks, (size_t)klen, &next)) return false;
            cur = next;
        } else if (PyLong_Check(seg)) {
            if (kj_val_type(cur) != KJ_TYPE_ARRAY) return false;
            Py_ssize_t target = PyLong_AsSsize_t(seg);
            if (target < 0) return false;
            kj_arr_iter_t it = kj_arr_iter_begin(cur);
            kj_val_t elem;
            Py_ssize_t idx = 0;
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

static PyObject* kj_py_flatten_f64_from(const kj_doc_t* doc, uint32_t start) {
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

    PyObject* out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * sizeof(double)));
    if (!out) return NULL;
    double* dst = (double*)PyBytes_AS_STRING(out);

    size_t k = 0;
    i = start;
    while (i < end) {
        uint64_t w = tape[i];
        uint32_t tag = kj_tape_tag(w);
        if (tag == KJ_TAG_DOUBLE) { memcpy(&dst[k++], &tape[i + 1], 8); i += 2; }
        else if (tag == KJ_TAG_INT_INLINE) { dst[k++] = (double)kj_decode_inline_int(w); i += 1; }
        else if (tag == KJ_TAG_INT64) { dst[k++] = (double)(int64_t)tape[i + 1]; i += 2; }
        else if (tag == KJ_TAG_UINT64) { dst[k++] = (double)tape[i + 1]; i += 2; }
        else if (tag == KJ_TAG_STRING_EXT || tag == KJ_TAG_KEY_EXT) { i += 3; }
        else { i += 1; }
    }
    return out;
}

/* ============================================================================
 * Direct CPython Object -> JSON Serializer (SIMD String + 1-Mul Schubfach + Parallel Buffers!)
 * ============================================================================ */

static const char KJ_HEX_DIGITS[16] = "0123456789abcdef";

static bool kj_py_emit_json_str(kj_py_buf_t* b, const char* s, size_t len, bool ensure_ascii) {
    if (!kj_py_buf_ensure(b, len * 6u + 4u)) return false;
    char* out = b->data + b->len;
    *out++ = '"';

    const uint8_t* p = (const uint8_t*)s;
    size_t i = 0;

    if (!ensure_ascii) {
#if KJ_ARCH_ARM64
        uint8x16_t v_quote = vdupq_n_u8('"');
        uint8x16_t v_bs    = vdupq_n_u8('\\');
        uint8x16_t v_ctrl  = vdupq_n_u8(0x20u);
        while (i + 16 <= len) {
            uint8x16_t v = vld1q_u8(p + i);
            uint8x16_t bad = vorrq_u8(vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bs)),
                                      vcltq_u8(v, v_ctrl));
            if (KJ_LIKELY(vmaxvq_u8(bad) == 0)) {
                vst1q_u8((uint8_t*)out, v);
                out += 16;
                i += 16;
            } else {
                break;
            }
        }
#endif
        for (; i < len; i++) {
            uint8_t c = p[i];
            if (KJ_LIKELY(c >= 0x20u && c != '"' && c != '\\')) {
                *out++ = (char)c;
            } else if (c == '"')  { *out++ = '\\'; *out++ = '"'; }
              else if (c == '\\') { *out++ = '\\'; *out++ = '\\'; }
              else if (c == '\n') { *out++ = '\\'; *out++ = 'n'; }
              else if (c == '\r') { *out++ = '\\'; *out++ = 'r'; }
              else if (c == '\t') { *out++ = '\\'; *out++ = 't'; }
              else if (c == '\b') { *out++ = '\\'; *out++ = 'b'; }
              else if (c == '\f') { *out++ = '\\'; *out++ = 'f'; }
              else {
                out[0] = '\\'; out[1] = 'u'; out[2] = '0'; out[3] = '0';
                out[4] = KJ_HEX_DIGITS[c >> 4];
                out[5] = KJ_HEX_DIGITS[c & 15u];
                out += 6;
              }
        }
    } else {
        /* ensure_ascii=True: escape all non-ASCII UTF-8 codepoints as \uXXXX (or surrogate pair) */
        while (i < len) {
            uint8_t c = p[i];
            if (KJ_LIKELY(c >= 0x20u && c < 0x80u && c != '"' && c != '\\')) {
                *out++ = (char)c;
                i++;
            } else if (c < 0x80u) {
                i++;
                if (c == '"')       { *out++ = '\\'; *out++ = '"'; }
                else if (c == '\\') { *out++ = '\\'; *out++ = '\\'; }
                else if (c == '\n') { *out++ = '\\'; *out++ = 'n'; }
                else if (c == '\r') { *out++ = '\\'; *out++ = 'r'; }
                else if (c == '\t') { *out++ = '\\'; *out++ = 't'; }
                else if (c == '\b') { *out++ = '\\'; *out++ = 'b'; }
                else if (c == '\f') { *out++ = '\\'; *out++ = 'f'; }
                else {
                    out[0] = '\\'; out[1] = 'u'; out[2] = '0'; out[3] = '0';
                    out[4] = KJ_HEX_DIGITS[c >> 4];
                    out[5] = KJ_HEX_DIGITS[c & 15u];
                    out += 6;
                }
            } else {
                uint32_t cp = 0;
                if ((c & 0xE0u) == 0xC0u && i + 1 < len) {
                    cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(p[i + 1] & 0x3Fu);
                    i += 2;
                } else if ((c & 0xF0u) == 0xE0u && i + 2 < len) {
                    cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(p[i + 1] & 0x3Fu) << 6) | (uint32_t)(p[i + 2] & 0x3Fu);
                    i += 3;
                } else if ((c & 0xF8u) == 0xF0u && i + 3 < len) {
                    cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(p[i + 1] & 0x3Fu) << 12) |
                         ((uint32_t)(p[i + 2] & 0x3Fu) << 6) | (uint32_t)(p[i + 3] & 0x3Fu);
                    i += 4;
                } else {
                    i++;
                    continue;
                }
                if (cp <= 0xFFFFu) {
                    out[0] = '\\'; out[1] = 'u';
                    out[2] = KJ_HEX_DIGITS[(cp >> 12) & 15u];
                    out[3] = KJ_HEX_DIGITS[(cp >> 8) & 15u];
                    out[4] = KJ_HEX_DIGITS[(cp >> 4) & 15u];
                    out[5] = KJ_HEX_DIGITS[cp & 15u];
                    out += 6;
                } else {
                    uint32_t u = cp - 0x10000u;
                    uint32_t hi = 0xD800u | (u >> 10);
                    uint32_t lo = 0xDC00u | (u & 0x3FFu);
                    out[0] = '\\'; out[1] = 'u';
                    out[2] = KJ_HEX_DIGITS[(hi >> 12) & 15u];
                    out[3] = KJ_HEX_DIGITS[(hi >> 8) & 15u];
                    out[4] = KJ_HEX_DIGITS[(hi >> 4) & 15u];
                    out[5] = KJ_HEX_DIGITS[hi & 15u];
                    out[6] = '\\'; out[7] = 'u';
                    out[8] = KJ_HEX_DIGITS[(lo >> 12) & 15u];
                    out[9] = KJ_HEX_DIGITS[(lo >> 8) & 15u];
                    out[10] = KJ_HEX_DIGITS[(lo >> 4) & 15u];
                    out[11] = KJ_HEX_DIGITS[lo & 15u];
                    out += 12;
                }
            }
        }
    }

    *out++ = '"';
    b->len = (size_t)(out - b->data);
    return true;
}

static bool kj_py_emit_indent(kj_py_buf_t* b, int depth) {
    size_t n = 1u + (size_t)depth * 2u;
    if (!kj_py_buf_ensure(b, n)) return false;
    char* out = b->data + b->len;
    *out++ = '\n';
    memset(out, ' ', (size_t)depth * 2u);
    b->len += n;
    return true;
}

/* Parallel 1D buffer serializer for numpy.ndarray / array.array / memoryview */
typedef struct {
    const void* src;
    size_t      count;
    char        fmt; /* 'd'=f64, 'f'=f32, 'i'=i32, 'q'=i64 */
    uint32_t    slices;
    char*       slice_ptrs[16];
    size_t      slice_lens[16];
    size_t      slice_offs[16];
    char*       final_out;
    bool        had_nan;
} kj_py_par_buf_ctx_t;

static void kj_py_par_buf_emit(void* vctx, uint32_t wid, uint32_t nw) {
    kj_py_par_buf_ctx_t* c = (kj_py_par_buf_ctx_t*)vctx;
    size_t lo = (c->count * wid) / nw;
    size_t hi = (c->count * (wid + 1u)) / nw;
    size_t need = (hi - lo) * 28u + 64u;
    size_t cap = 0;
    char* out = kj_pool_get_scratch(wid, need, &cap);
    char* p = out;
    if (wid == 0) *p++ = '[';
    for (size_t i = lo; i < hi; i++) {
        if (i > 0) *p++ = ',';
        if (c->fmt == 'd') {
            double v = ((const double*)c->src)[i];
            if (KJ_UNLIKELY(!isfinite(v))) { c->had_nan = true; return; }
            p = kj_write_f64(p, v);
        } else if (c->fmt == 'f') {
            double v = (double)((const float*)c->src)[i];
            if (KJ_UNLIKELY(!isfinite(v))) { c->had_nan = true; return; }
            p = kj_write_f64(p, v);
        } else if (c->fmt == 'i') {
            p = kj_write_i64(p, (int64_t)((const int32_t*)c->src)[i]);
        } else {
            p = kj_write_i64(p, ((const int64_t*)c->src)[i]);
        }
    }
    if (wid + 1u == nw) *p++ = ']';
    c->slice_ptrs[wid] = out;
    c->slice_lens[wid] = (size_t)(p - out);
}

static void kj_py_par_buf_copy(void* vctx, uint32_t wid, uint32_t nw) {
    (void)nw;
    kj_py_par_buf_ctx_t* c = (kj_py_par_buf_ctx_t*)vctx;
    memcpy(c->final_out + c->slice_offs[wid], c->slice_ptrs[wid], c->slice_lens[wid]);
}

static bool kj_py_emit_numeric_buffer(kj_py_buf_t* b, const Py_buffer* view) {
    if (view->ndim != 1 || !PyBuffer_IsContiguous(view, 'C') || !view->format) return false;
    const char* f = view->format;
    if (f[0] == '@' || f[0] == '=' || f[0] == '<') f++;
    char fmt = 0;
    if (f[0] == 'd' && f[1] == '\0' && view->itemsize == 8) fmt = 'd';
    else if (f[0] == 'f' && f[1] == '\0' && view->itemsize == 4) fmt = 'f';
    else if (f[0] == 'i' && f[1] == '\0' && view->itemsize == 4) fmt = 'i';
    else if ((f[0] == 'q' || f[0] == 'l') && f[1] == '\0' && view->itemsize == 8) fmt = 'q';
    else return false;

    size_t count = (size_t)(view->len / view->itemsize);
    if (count == 0) {
        if (!kj_py_buf_ensure(b, 2)) return false;
        b->data[b->len++] = '[';
        b->data[b->len++] = ']';
        return true;
    }

    uint32_t pcores = kj_detect_pcores();
    if (pcores > 1 && count >= 4096u) {
        kj_py_par_buf_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.src = view->buf;
        ctx.count = count;
        ctx.fmt = fmt;
        ctx.slices = pcores > 16 ? 16 : pcores;

        Py_BEGIN_ALLOW_THREADS
        kj_pool_run(ctx.slices, kj_py_par_buf_emit, &ctx);
        Py_END_ALLOW_THREADS

        if (ctx.had_nan) {
            PyErr_SetString(PyExc_ValueError, "Out of range float values (NaN/Infinity) are not JSON compliant");
            return false;
        }
        size_t total = 0;
        for (uint32_t i = 0; i < ctx.slices; i++) {
            ctx.slice_offs[i] = total;
            total += ctx.slice_lens[i];
        }
        if (!kj_py_buf_ensure(b, total)) return false;
        ctx.final_out = b->data + b->len;

        Py_BEGIN_ALLOW_THREADS
        kj_pool_run(ctx.slices, kj_py_par_buf_copy, &ctx);
        Py_END_ALLOW_THREADS

        b->len += total;
        return true;
    }

    if (!kj_py_buf_ensure(b, count * 28u + 4u)) return false;
    char* p = b->data + b->len;
    *p++ = '[';
    for (size_t i = 0; i < count; i++) {
        if (i > 0) *p++ = ',';
        if (fmt == 'd') {
            double v = ((const double*)view->buf)[i];
            if (KJ_UNLIKELY(!isfinite(v))) {
                PyErr_SetString(PyExc_ValueError, "Out of range float values (NaN/Infinity) are not JSON compliant");
                return false;
            }
            p = kj_write_f64(p, v);
        } else if (fmt == 'f') {
            double v = (double)((const float*)view->buf)[i];
            if (KJ_UNLIKELY(!isfinite(v))) {
                PyErr_SetString(PyExc_ValueError, "Out of range float values (NaN/Infinity) are not JSON compliant");
                return false;
            }
            p = kj_write_f64(p, v);
        } else if (fmt == 'i') {
            p = kj_write_i64(p, (int64_t)((const int32_t*)view->buf)[i]);
        } else {
            p = kj_write_i64(p, ((const int64_t*)view->buf)[i]);
        }
    }
    *p++ = ']';
    b->len = (size_t)(p - b->data);
    return true;
}

typedef struct kj_py_dump_opts {
    bool pretty;
    bool ensure_ascii;
    bool allow_nan;
    int  max_depth;
} kj_py_dump_opts_t;

static bool kj_py_dump_obj(kj_py_buf_t* b, PyObject* obj, const kj_py_dump_opts_t* opts, int depth) {
    if (KJ_UNLIKELY(depth > opts->max_depth)) {
        PyErr_SetString(PyExc_RecursionError, "Circular reference or max JSON depth exceeded");
        return false;
    }

    if (Py_IsNone(obj)) {
        if (!kj_py_buf_ensure(b, 4)) return false;
        memcpy(b->data + b->len, "null", 4);
        b->len += 4;
        return true;
    }
    if (Py_IsTrue(obj)) {
        if (!kj_py_buf_ensure(b, 4)) return false;
        memcpy(b->data + b->len, "true", 4);
        b->len += 4;
        return true;
    }
    if (Py_IsFalse(obj)) {
        if (!kj_py_buf_ensure(b, 5)) return false;
        memcpy(b->data + b->len, "false", 5);
        b->len += 5;
        return true;
    }
    if (PyUnicode_CheckExact(obj) || PyUnicode_Check(obj)) {
        Py_ssize_t slen = 0;
        const char* s = PyUnicode_AsUTF8AndSize(obj, &slen);
        if (!s) return false;
        return kj_py_emit_json_str(b, s, (size_t)slen, opts->ensure_ascii);
    }
    if (PyFloat_CheckExact(obj) || PyFloat_Check(obj)) {
        double dv = PyFloat_AS_DOUBLE(obj);
        if (KJ_UNLIKELY(!isfinite(dv))) {
            if (!opts->allow_nan) {
                PyErr_SetString(PyExc_ValueError, "Out of range float values (NaN/Infinity) are not JSON compliant");
                return false;
            }
            if (!kj_py_buf_ensure(b, 10)) return false;
            if (isnan(dv)) { memcpy(b->data + b->len, "NaN", 3); b->len += 3; }
            else if (dv > 0) { memcpy(b->data + b->len, "Infinity", 8); b->len += 8; }
            else { memcpy(b->data + b->len, "-Infinity", 9); b->len += 9; }
            return true;
        }
        if (!kj_py_buf_ensure(b, 32)) return false;
        char* end = kj_write_f64(b->data + b->len, dv);
        b->len = (size_t)(end - b->data);
        return true;
    }
    if (PyLong_CheckExact(obj) || PyLong_Check(obj)) {
        if (PyBool_Check(obj)) {
            bool bv = (obj == Py_True);
            if (!kj_py_buf_ensure(b, 5)) return false;
            memcpy(b->data + b->len, bv ? "true" : "false", bv ? 4 : 5);
            b->len += bv ? 4 : 5;
            return true;
        }
        int overflow = 0;
        long long iv = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (KJ_LIKELY(overflow == 0)) {
            if (!kj_py_buf_ensure(b, 24)) return false;
            char* end = kj_write_i64(b->data + b->len, (int64_t)iv);
            b->len = (size_t)(end - b->data);
            return true;
        }
        if (overflow > 0) {
            unsigned long long uv = PyLong_AsUnsignedLongLong(obj);
            if (uv != (unsigned long long)-1 || !PyErr_Occurred()) {
                if (!kj_py_buf_ensure(b, 24)) return false;
                char* end = kj_write_u64(b->data + b->len, (uint64_t)uv);
                b->len = (size_t)(end - b->data);
                return true;
            }
            PyErr_Clear();
        }
        /* Arbitrary-precision Python bigint fallback */
        PyObject* s_obj = PyObject_Str(obj);
        if (!s_obj) return false;
        Py_ssize_t slen = 0;
        const char* s = PyUnicode_AsUTF8AndSize(s_obj, &slen);
        if (!s || !kj_py_buf_ensure(b, (size_t)slen)) {
            Py_DECREF(s_obj);
            return false;
        }
        memcpy(b->data + b->len, s, (size_t)slen);
        b->len += (size_t)slen;
        Py_DECREF(s_obj);
        return true;
    }
    if (PyList_CheckExact(obj) || PyList_Check(obj)) {
        Py_ssize_t n = PyList_GET_SIZE(obj);
        if (n == 0) {
            if (!kj_py_buf_ensure(b, 2)) return false;
            b->data[b->len++] = '[';
            b->data[b->len++] = ']';
            return true;
        }
        if (!kj_py_buf_ensure(b, 1)) return false;
        b->data[b->len++] = '[';
        for (Py_ssize_t i = 0; i < n; i++) {
            if (i > 0) {
                if (!kj_py_buf_ensure(b, 1)) return false;
                b->data[b->len++] = ',';
            }
            if (opts->pretty && !kj_py_emit_indent(b, depth + 1)) return false;
            if (!kj_py_dump_obj(b, PyList_GET_ITEM(obj, i), opts, depth + 1)) return false;
        }
        if (opts->pretty && !kj_py_emit_indent(b, depth)) return false;
        if (!kj_py_buf_ensure(b, 1)) return false;
        b->data[b->len++] = ']';
        return true;
    }
    if (PyTuple_CheckExact(obj) || PyTuple_Check(obj)) {
        Py_ssize_t n = PyTuple_GET_SIZE(obj);
        if (n == 0) {
            if (!kj_py_buf_ensure(b, 2)) return false;
            b->data[b->len++] = '[';
            b->data[b->len++] = ']';
            return true;
        }
        if (!kj_py_buf_ensure(b, 1)) return false;
        b->data[b->len++] = '[';
        for (Py_ssize_t i = 0; i < n; i++) {
            if (i > 0) {
                if (!kj_py_buf_ensure(b, 1)) return false;
                b->data[b->len++] = ',';
            }
            if (opts->pretty && !kj_py_emit_indent(b, depth + 1)) return false;
            if (!kj_py_dump_obj(b, PyTuple_GET_ITEM(obj, i), opts, depth + 1)) return false;
        }
        if (opts->pretty && !kj_py_emit_indent(b, depth)) return false;
        if (!kj_py_buf_ensure(b, 1)) return false;
        b->data[b->len++] = ']';
        return true;
    }
    if (PyDict_CheckExact(obj) || PyDict_Check(obj)) {
        Py_ssize_t n = PyDict_Size(obj);
        if (n == 0) {
            if (!kj_py_buf_ensure(b, 2)) return false;
            b->data[b->len++] = '{';
            b->data[b->len++] = '}';
            return true;
        }
        if (!kj_py_buf_ensure(b, 1)) return false;
        b->data[b->len++] = '{';
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        bool first = true;
        while (PyDict_Next(obj, &pos, &k, &v)) {
            if (!first) {
                if (!kj_py_buf_ensure(b, 1)) return false;
                b->data[b->len++] = ',';
            }
            first = false;
            if (opts->pretty && !kj_py_emit_indent(b, depth + 1)) return false;
            if (KJ_LIKELY(PyUnicode_Check(k))) {
                Py_ssize_t klen = 0;
                const char* ks = PyUnicode_AsUTF8AndSize(k, &klen);
                if (!ks || !kj_py_emit_json_str(b, ks, (size_t)klen, opts->ensure_ascii)) return false;
            } else {
                PyErr_SetString(PyExc_TypeError, "dict keys must be str for JSON serialization");
                return false;
            }
            if (!kj_py_buf_ensure(b, 2)) return false;
            b->data[b->len++] = ':';
            if (opts->pretty) b->data[b->len++] = ' ';
            if (!kj_py_dump_obj(b, v, opts, depth + 1)) return false;
        }
        if (opts->pretty && !kj_py_emit_indent(b, depth)) return false;
        if (!kj_py_buf_ensure(b, 1)) return false;
        b->data[b->len++] = '}';
        return true;
    }

    /* Fast path for NumPy 1D ndarray / array.array / memoryview numeric buffers! */
    if (!opts->pretty && PyObject_CheckBuffer(obj) && !PyBytes_Check(obj) && !PyByteArray_Check(obj)) {
        Py_buffer view;
        if (PyObject_GetBuffer(obj, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0) {
            bool ok = kj_py_emit_numeric_buffer(b, &view);
            PyBuffer_Release(&view);
            if (ok) return true;
            if (PyErr_Occurred()) return false;
        } else {
            PyErr_Clear();
        }
    }

    PyErr_Format(PyExc_TypeError, "Object of type %.100s is not JSON serializable", Py_TYPE(obj)->tp_name);
    return false;
}

/* ============================================================================
 * KaonDoc Lazy Flat-Tape Document Type
 * ============================================================================ */

typedef struct {
    PyObject_HEAD
    kj_doc_t* doc;
} KaonDocObject;

static void KaonDoc_dealloc(KaonDocObject* self) {
    if (self->doc) {
        kj_doc_free(self->doc);
        self->doc = NULL;
    }
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static PyObject* KaonDoc_close(KaonDocObject* self, PyObject* Py_UNUSED(ignored)) {
    if (self->doc) {
        kj_doc_free(self->doc);
        self->doc = NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* KaonDoc_enter(KaonDocObject* self, PyObject* Py_UNUSED(ignored)) {
    Py_INCREF(self);
    return (PyObject*)self;
}

static PyObject* KaonDoc_exit(KaonDocObject* self, PyObject* const* args, Py_ssize_t nargs) {
    (void)args; (void)nargs;
    if (self->doc) {
        kj_doc_free(self->doc);
        self->doc = NULL;
    }
    Py_RETURN_FALSE;
}

static PyObject* KaonDoc_get(KaonDocObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (!self->doc) {
        PyErr_SetString(PyExc_ValueError, "KaonDoc has been closed");
        return NULL;
    }
    kj_val_t target;
    if (!kj_py_resolve_path(self->doc, args, nargs, &target)) {
        Py_RETURN_NONE;
    }
    uint32_t next = target.idx;
    return kj_py_materialize(self->doc, target.idx, &next);
}

static PyObject* KaonDoc_subscript(KaonDocObject* self, PyObject* key) {
    if (!self->doc) {
        PyErr_SetString(PyExc_ValueError, "KaonDoc has been closed");
        return NULL;
    }
    kj_val_t target;
    if (!kj_py_resolve_path(self->doc, &key, 1, &target)) {
        PyErr_SetObject(PyExc_KeyError, key);
        return NULL;
    }
    uint32_t next = target.idx;
    return kj_py_materialize(self->doc, target.idx, &next);
}

static PyObject* KaonDoc_flatten_float64(KaonDocObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (!self->doc) {
        PyErr_SetString(PyExc_ValueError, "KaonDoc has been closed");
        return NULL;
    }
    kj_val_t target;
    if (!kj_py_resolve_path(self->doc, args, nargs, &target)) {
        return PyBytes_FromStringAndSize("", 0);
    }
    return kj_py_flatten_f64_from(self->doc, target.idx);
}

static PyObject* kj_py_doc_write_impl(const kj_doc_t* doc, bool pretty, bool as_str) {
    kj_write_opts_t wo = { pretty ? KJ_WRITE_PRETTY : KJ_WRITE_DEFAULT, 0, 48 * 1024 };
    size_t need = (doc->src_len ? doc->src_len : (size_t)doc->tape_len * 16u) + 4096u;
    if (pretty) need = need * 3u + 4096u;

    kj_py_buf_t* wb = kj_py_borrow_wbuf(need);
    if (!wb) return PyErr_NoMemory();

    size_t out_len = 0;
    kj_err_t err = KJ_OK;
    char* fallback_out = NULL;

    Py_BEGIN_ALLOW_THREADS
    err = kj_write_to_buf(doc, wb->data, wb->cap, &wo, &out_len);
    if (err == KJ_ERR_BUFFER_TOO_SMALL) {
        kj_result_t r;
        fallback_out = kj_write(doc, &wo, &out_len, &r);
        err = fallback_out ? KJ_OK : r.err;
    }
    Py_END_ALLOW_THREADS

    if (err != KJ_OK) {
        kj_py_return_wbuf(wb);
        free(fallback_out);
        PyErr_SetString(PyExc_RuntimeError, "kaonjson serialization failed");
        return NULL;
    }

    const char* src = fallback_out ? fallback_out : wb->data;
    PyObject* res = as_str
        ? PyUnicode_FromStringAndSize(src, (Py_ssize_t)out_len)
        : PyBytes_FromStringAndSize(src, (Py_ssize_t)out_len);
    kj_py_return_wbuf(wb);
    free(fallback_out);
    return res;
}

static PyObject* KaonDoc_to_bytes(KaonDocObject* self, PyObject* args, PyObject* kwds) {
    if (!self->doc) {
        PyErr_SetString(PyExc_ValueError, "KaonDoc has been closed");
        return NULL;
    }
    static char* kwlist[] = { "pretty", NULL };
    int pretty = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|p", kwlist, &pretty)) return NULL;
    return kj_py_doc_write_impl(self->doc, pretty != 0, false);
}

static PyObject* KaonDoc_dumps(KaonDocObject* self, PyObject* args, PyObject* kwds) {
    if (!self->doc) {
        PyErr_SetString(PyExc_ValueError, "KaonDoc has been closed");
        return NULL;
    }
    static char* kwlist[] = { "pretty", NULL };
    int pretty = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|p", kwlist, &pretty)) return NULL;
    return kj_py_doc_write_impl(self->doc, pretty != 0, true);
}

static PyObject* KaonDoc_token_count(KaonDocObject* self, void* closure) {
    (void)closure;
    return PyLong_FromSize_t(self->doc ? kj_doc_token_count(self->doc) : 0u);
}

static PyMappingMethods KaonDoc_as_mapping = {
    .mp_subscript = (binaryfunc)KaonDoc_subscript,
};

static PyMethodDef KaonDoc_methods[] = {
    { "get",             (PyCFunction)(void(*)(void))KaonDoc_get,             METH_FASTCALL, "Navigate path and materialize value." },
    { "flatten_float64", (PyCFunction)(void(*)(void))KaonDoc_flatten_float64, METH_FASTCALL, "Flatten subtree numbers into little-endian float64 bytes." },
    { "to_bytes",        (PyCFunction)(void(*)(void))KaonDoc_to_bytes,        METH_VARARGS | METH_KEYWORDS, "Serialize document to UTF-8 JSON bytes." },
    { "dumps",           (PyCFunction)(void(*)(void))KaonDoc_dumps,           METH_VARARGS | METH_KEYWORDS, "Serialize document to JSON str." },
    { "close",           (PyCFunction)KaonDoc_close,                          METH_NOARGS,   "Free underlying native tape immediately." },
    { "__enter__",       (PyCFunction)KaonDoc_enter,                          METH_NOARGS,   NULL },
    { "__exit__",        (PyCFunction)(void(*)(void))KaonDoc_exit,            METH_FASTCALL, NULL },
    { NULL, NULL, 0, NULL }
};

static PyGetSetDef KaonDoc_getset[] = {
    { "token_count", (getter)KaonDoc_token_count, NULL, "Number of 64-bit words in the flat tape.", NULL },
    { NULL, NULL, NULL, NULL, NULL }
};

static PyTypeObject KaonDocType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "kaonjson.KaonDoc",
    .tp_basicsize = sizeof(KaonDocObject),
    .tp_dealloc = (destructor)KaonDoc_dealloc,
    .tp_as_mapping = &KaonDoc_as_mapping,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Lazy parsed JSON document backed by kaonjson's 8-byte pre-order flat tape.",
    .tp_methods = KaonDoc_methods,
    .tp_getset = KaonDoc_getset,
};

/* ============================================================================
 * StreamWriter Type (Buffered 64 KB SIMD Streaming Writer)
 * ============================================================================ */

typedef struct {
    PyObject_HEAD
    kj_stream_writer_t* sw;
    kj_py_buf_t         out;
} StreamWriterObject;

static kj_err_t kj_py_sw_sink(void* ctx, const char* data, size_t len) {
    kj_py_buf_t* b = (kj_py_buf_t*)ctx;
    if (b->len + len > b->cap) {
        size_t nc = b->cap ? b->cap * 2u : 65536u;
        while (nc < b->len + len) nc *= 2u;
        char* nb = (char*)realloc(b->data, nc);
        if (!nb) return KJ_ERR_OOM;
        b->data = nb;
        b->cap = nc;
    }
    memcpy(b->data + b->len, data, len);
    b->len += len;
    return KJ_OK;
}

static int StreamWriter_init(StreamWriterObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = { "pretty", NULL };
    int pretty = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|p", kwlist, &pretty)) return -1;
    self->out.data = NULL;
    self->out.len = 0;
    self->out.cap = 0;
    self->sw = kj_sw_create(kj_py_sw_sink, &self->out, 65536u, pretty ? KJ_WRITE_PRETTY : KJ_WRITE_DEFAULT);
    if (!self->sw) {
        PyErr_NoMemory();
        return -1;
    }
    return 0;
}

static void StreamWriter_dealloc(StreamWriterObject* self) {
    if (self->sw) kj_sw_destroy(self->sw);
    free(self->out.data);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

#define SW_CHECK(self) do { if (!(self)->sw) { PyErr_SetString(PyExc_ValueError, "StreamWriter already finished"); return NULL; } } while (0)

static PyObject* StreamWriter_begin_object(StreamWriterObject* self, PyObject* Py_UNUSED(i)) {
    SW_CHECK(self); kj_sw_obj_begin(self->sw); Py_INCREF(self); return (PyObject*)self;
}
static PyObject* StreamWriter_end_object(StreamWriterObject* self, PyObject* Py_UNUSED(i)) {
    SW_CHECK(self); kj_sw_obj_end(self->sw); Py_INCREF(self); return (PyObject*)self;
}
static PyObject* StreamWriter_begin_array(StreamWriterObject* self, PyObject* Py_UNUSED(i)) {
    SW_CHECK(self); kj_sw_arr_begin(self->sw); Py_INCREF(self); return (PyObject*)self;
}
static PyObject* StreamWriter_end_array(StreamWriterObject* self, PyObject* Py_UNUSED(i)) {
    SW_CHECK(self); kj_sw_arr_end(self->sw); Py_INCREF(self); return (PyObject*)self;
}
static PyObject* StreamWriter_key(StreamWriterObject* self, PyObject* arg) {
    SW_CHECK(self);
    Py_ssize_t len = 0;
    const char* s = PyUnicode_AsUTF8AndSize(arg, &len);
    if (!s) return NULL;
    kj_sw_key(self->sw, s, (size_t)len);
    Py_INCREF(self);
    return (PyObject*)self;
}
static PyObject* StreamWriter_string(StreamWriterObject* self, PyObject* arg) {
    SW_CHECK(self);
    Py_ssize_t len = 0;
    const char* s = PyUnicode_AsUTF8AndSize(arg, &len);
    if (!s) return NULL;
    kj_sw_str(self->sw, s, (size_t)len);
    Py_INCREF(self);
    return (PyObject*)self;
}
static PyObject* StreamWriter_number(StreamWriterObject* self, PyObject* arg) {
    SW_CHECK(self);
    if (PyLong_Check(arg) && !PyBool_Check(arg)) {
        int ov = 0;
        long long iv = PyLong_AsLongLongAndOverflow(arg, &ov);
        if (ov == 0) {
            kj_sw_i64(self->sw, (int64_t)iv);
            Py_INCREF(self);
            return (PyObject*)self;
        }
    }
    double dv = PyFloat_AsDouble(arg);
    if (dv == -1.0 && PyErr_Occurred()) return NULL;
    if (!isfinite(dv)) {
        PyErr_SetString(PyExc_ValueError, "NaN/Infinity not allowed in JSON");
        return NULL;
    }
    kj_sw_f64(self->sw, dv);
    Py_INCREF(self);
    return (PyObject*)self;
}
static PyObject* StreamWriter_float64_buffer(StreamWriterObject* self, PyObject* arg) {
    SW_CHECK(self);
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) return NULL;
    if (view.len % (Py_ssize_t)sizeof(double) != 0) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "buffer byte length must be a multiple of 8");
        return NULL;
    }
    kj_sw_f64_array(self->sw, (const double*)view.buf, (size_t)view.len / sizeof(double));
    PyBuffer_Release(&view);
    Py_INCREF(self);
    return (PyObject*)self;
}
static PyObject* StreamWriter_boolean(StreamWriterObject* self, PyObject* arg) {
    SW_CHECK(self);
    int truth = PyObject_IsTrue(arg);
    if (truth < 0) return NULL;
    kj_sw_bool(self->sw, truth != 0);
    Py_INCREF(self);
    return (PyObject*)self;
}
static PyObject* StreamWriter_null(StreamWriterObject* self, PyObject* Py_UNUSED(i)) {
    SW_CHECK(self); kj_sw_null(self->sw); Py_INCREF(self); return (PyObject*)self;
}
static PyObject* StreamWriter_finish(StreamWriterObject* self, PyObject* Py_UNUSED(i)) {
    SW_CHECK(self);
    kj_err_t err = kj_sw_flush(self->sw);
    kj_sw_destroy(self->sw);
    self->sw = NULL;
    if (err != KJ_OK) {
        PyErr_SetString(PyExc_RuntimeError, "StreamWriter flush failed");
        return NULL;
    }
    PyObject* res = PyBytes_FromStringAndSize(self->out.data ? self->out.data : "", (Py_ssize_t)self->out.len);
    free(self->out.data);
    self->out.data = NULL;
    self->out.len = 0;
    self->out.cap = 0;
    return res;
}

static PyMethodDef StreamWriter_methods[] = {
    { "begin_object",   (PyCFunction)StreamWriter_begin_object,   METH_NOARGS, NULL },
    { "end_object",     (PyCFunction)StreamWriter_end_object,     METH_NOARGS, NULL },
    { "begin_array",    (PyCFunction)StreamWriter_begin_array,    METH_NOARGS, NULL },
    { "end_array",      (PyCFunction)StreamWriter_end_array,      METH_NOARGS, NULL },
    { "key",            (PyCFunction)StreamWriter_key,            METH_O,      NULL },
    { "string",         (PyCFunction)StreamWriter_string,         METH_O,      NULL },
    { "number",         (PyCFunction)StreamWriter_number,         METH_O,      NULL },
    { "float64_buffer", (PyCFunction)StreamWriter_float64_buffer, METH_O,      NULL },
    { "boolean",        (PyCFunction)StreamWriter_boolean,        METH_O,      NULL },
    { "null",           (PyCFunction)StreamWriter_null,           METH_NOARGS, NULL },
    { "finish",         (PyCFunction)StreamWriter_finish,         METH_NOARGS, NULL },
    { NULL, NULL, 0, NULL }
};

static PyTypeObject StreamWriterType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "kaonjson.StreamWriter",
    .tp_basicsize = sizeof(StreamWriterObject),
    .tp_dealloc = (destructor)StreamWriter_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Buffered 64 KB SIMD streaming JSON writer.",
    .tp_methods = StreamWriter_methods,
    .tp_init = (initproc)StreamWriter_init,
    .tp_new = PyType_GenericNew,
};

/* ============================================================================
 * Module Functions
 * ============================================================================ */

static PyObject* py_kj_loads(PyObject* self, PyObject* arg) {
    (void)self;
    kj_py_input_t inp;
    if (!kj_py_get_input(arg, &inp)) return NULL;

    kj_parser_t* parser = kj_py_borrow_parser();
    if (!parser) {
        kj_py_release_input(&inp);
        return PyErr_NoMemory();
    }

    kj_result_t res;
    kj_doc_t* doc = NULL;

    Py_BEGIN_ALLOW_THREADS
    doc = kj_parse(parser, inp.ptr, inp.len, NULL, &res);
    Py_END_ALLOW_THREADS

    if (!doc) {
        kj_py_return_parser(parser);
        kj_py_release_input(&inp);
        kj_py_set_decode_error(res);
        return NULL;
    }

    uint32_t next = 0;
    PyObject* out = kj_py_materialize(doc, 0, &next);
    kj_py_return_parser(parser);
    kj_py_release_input(&inp);
    return out;
}

static PyObject* py_kj_dumps_common(PyObject* args, PyObject* kwds, bool as_str) {
    static char* kwlist[] = { "obj", "pretty", "ensure_ascii", "allow_nan", NULL };
    PyObject* obj = NULL;
    int pretty = 0;
    int ensure_ascii = 0;
    int allow_nan = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|ppp", kwlist,
                                     &obj, &pretty, &ensure_ascii, &allow_nan)) {
        return NULL;
    }

    kj_py_buf_t* wb = kj_py_borrow_wbuf(65536u);
    if (!wb) return PyErr_NoMemory();

    kj_py_dump_opts_t opts = {
        .pretty = pretty != 0,
        .ensure_ascii = ensure_ascii != 0,
        .allow_nan = allow_nan != 0,
        .max_depth = 512,
    };

    if (!kj_py_dump_obj(wb, obj, &opts, 0)) {
        kj_py_return_wbuf(wb);
        return NULL;
    }

    PyObject* res = as_str
        ? PyUnicode_FromStringAndSize(wb->data, (Py_ssize_t)wb->len)
        : PyBytes_FromStringAndSize(wb->data, (Py_ssize_t)wb->len);
    kj_py_return_wbuf(wb);
    return res;
}

static PyObject* py_kj_dumps(PyObject* self, PyObject* args, PyObject* kwds) {
    (void)self;
    return py_kj_dumps_common(args, kwds, true);
}

static PyObject* py_kj_dumps_bytes(PyObject* self, PyObject* args, PyObject* kwds) {
    (void)self;
    return py_kj_dumps_common(args, kwds, false);
}

static PyObject* py_kj_validate(PyObject* self, PyObject* arg) {
    (void)self;
    kj_py_input_t inp;
    if (!kj_py_get_input(arg, &inp)) return NULL;

    kj_parser_t* parser = kj_py_borrow_parser();
    if (!parser) {
        kj_py_release_input(&inp);
        return PyErr_NoMemory();
    }

    kj_result_t res;
    kj_doc_t* doc = NULL;

    Py_BEGIN_ALLOW_THREADS
    doc = kj_parse(parser, inp.ptr, inp.len, NULL, &res);
    Py_END_ALLOW_THREADS

    bool ok = (doc != NULL);
    kj_py_return_parser(parser);
    kj_py_release_input(&inp);
    return PyBool_FromLong(ok ? 1 : 0);
}

static PyObject* py_kj_reformat(PyObject* arg, bool pretty) {
    kj_py_input_t inp;
    if (!kj_py_get_input(arg, &inp)) return NULL;

    kj_parser_t* parser = kj_py_borrow_parser();
    if (!parser) {
        kj_py_release_input(&inp);
        return PyErr_NoMemory();
    }

    kj_result_t res;
    kj_doc_t* doc = NULL;

    Py_BEGIN_ALLOW_THREADS
    doc = kj_parse(parser, inp.ptr, inp.len, NULL, &res);
    Py_END_ALLOW_THREADS

    if (!doc) {
        kj_py_return_parser(parser);
        kj_py_release_input(&inp);
        kj_py_set_decode_error(res);
        return NULL;
    }

    PyObject* out = kj_py_doc_write_impl(doc, pretty, false);
    kj_py_return_parser(parser);
    kj_py_release_input(&inp);
    return out;
}

static PyObject* py_kj_minify(PyObject* self, PyObject* arg) { (void)self; return py_kj_reformat(arg, false); }
static PyObject* py_kj_pretty(PyObject* self, PyObject* arg) { (void)self; return py_kj_reformat(arg, true); }

static PyObject* py_kj_parse_lazy(PyObject* self, PyObject* arg) {
    (void)self;
    kj_py_input_t inp;
    if (!kj_py_get_input(arg, &inp)) return NULL;

    kj_result_t res;
    kj_doc_t* doc = NULL;

    Py_BEGIN_ALLOW_THREADS
    doc = kj_read(inp.ptr, inp.len, NULL, &res);
    Py_END_ALLOW_THREADS

    kj_py_release_input(&inp);
    if (!doc) {
        kj_py_set_decode_error(res);
        return NULL;
    }

    KaonDocObject* obj = PyObject_New(KaonDocObject, &KaonDocType);
    if (!obj) {
        kj_doc_free(doc);
        return NULL;
    }
    obj->doc = doc;
    return (PyObject*)obj;
}

static PyObject* py_kj_query(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    (void)self;
    if (nargs < 1) {
        PyErr_SetString(PyExc_TypeError, "query() requires at least 1 argument (data, *path)");
        return NULL;
    }
    kj_py_input_t inp;
    if (!kj_py_get_input(args[0], &inp)) return NULL;

    kj_parser_t* parser = kj_py_borrow_parser();
    if (!parser) {
        kj_py_release_input(&inp);
        return PyErr_NoMemory();
    }

    kj_result_t res;
    kj_doc_t* doc = NULL;
    Py_BEGIN_ALLOW_THREADS
    doc = kj_parse(parser, inp.ptr, inp.len, NULL, &res);
    Py_END_ALLOW_THREADS

    if (!doc) {
        kj_py_return_parser(parser);
        kj_py_release_input(&inp);
        kj_py_set_decode_error(res);
        return NULL;
    }

    kj_val_t target;
    PyObject* out = NULL;
    if (!kj_py_resolve_path(doc, args + 1, nargs - 1, &target)) {
        Py_INCREF(Py_None);
        out = Py_None;
    } else {
        uint32_t next = target.idx;
        out = kj_py_materialize(doc, target.idx, &next);
    }
    kj_py_return_parser(parser);
    kj_py_release_input(&inp);
    return out;
}

static PyObject* py_kj_flatten_float64(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    (void)self;
    if (nargs < 1) {
        PyErr_SetString(PyExc_TypeError, "flatten_float64() requires at least 1 argument (data, *path)");
        return NULL;
    }
    kj_py_input_t inp;
    if (!kj_py_get_input(args[0], &inp)) return NULL;

    kj_parser_t* parser = kj_py_borrow_parser();
    if (!parser) {
        kj_py_release_input(&inp);
        return PyErr_NoMemory();
    }

    kj_result_t res;
    kj_doc_t* doc = NULL;
    Py_BEGIN_ALLOW_THREADS
    doc = kj_parse(parser, inp.ptr, inp.len, NULL, &res);
    Py_END_ALLOW_THREADS

    if (!doc) {
        kj_py_return_parser(parser);
        kj_py_release_input(&inp);
        kj_py_set_decode_error(res);
        return NULL;
    }

    kj_val_t target;
    PyObject* out = NULL;
    if (!kj_py_resolve_path(doc, args + 1, nargs - 1, &target)) {
        out = PyBytes_FromStringAndSize("", 0);
    } else {
        out = kj_py_flatten_f64_from(doc, target.idx);
    }
    kj_py_return_parser(parser);
    kj_py_release_input(&inp);
    return out;
}

static bool kj_py_ndjson_cb(void* ctx, const kj_doc_t* doc, size_t line_index) {
    (void)doc; (void)line_index;
    _Atomic uint64_t* cnt = (_Atomic uint64_t*)ctx;
    atomic_fetch_add_explicit(cnt, 1ULL, memory_order_relaxed);
    return true;
}

static PyObject* py_kj_validate_ndjson(PyObject* self, PyObject* arg) {
    (void)self;
    kj_py_input_t inp;
    if (!kj_py_get_input(arg, &inp)) return NULL;

    _Atomic uint64_t count = 0;
    kj_result_t res;

    Py_BEGIN_ALLOW_THREADS
    res = kj_parse_ndjson(inp.ptr, inp.len, NULL, kj_py_ndjson_cb, &count);
    Py_END_ALLOW_THREADS

    kj_py_release_input(&inp);
    if (res.err != KJ_OK) {
        kj_py_set_decode_error(res);
        return NULL;
    }
    return PyLong_FromUnsignedLongLong((unsigned long long)atomic_load(&count));
}

static PyObject* py_kj_info(PyObject* self, PyObject* Py_UNUSED(ignored)) {
    (void)self;
    PyObject* d = PyDict_New();
    if (!d) return NULL;
    PyObject* arch = PyUnicode_FromString(kj_arch_name());
    PyObject* cores = PyLong_FromUnsignedLong((unsigned long)kj_hw_pcore_count());
    if (!arch || !cores ||
        PyDict_SetItemString(d, "arch", arch) < 0 ||
        PyDict_SetItemString(d, "p_cores", cores) < 0) {
        Py_XDECREF(arch);
        Py_XDECREF(cores);
        Py_DECREF(d);
        return NULL;
    }
    Py_DECREF(arch);
    Py_DECREF(cores);
    return d;
}

/* ============================================================================
 * Module Registration & Cleanup
 * ============================================================================ */

static void kj_py_module_free(void* m) {
    (void)m;
    kj_parser_t* p = atomic_exchange(&g_cached_parser, NULL);
    if (p) kj_parser_destroy(p);
    kj_py_buf_t* b = atomic_exchange(&g_cached_wbuf, NULL);
    if (b) { free(b->data); free(b); }
    for (uint32_t i = 0; i < KJ_PY_KEY_CACHE_SIZE; i++) {
        Py_CLEAR(g_key_cache[i].py_key);
        g_key_cache[i].hash = 0;
    }
    Py_CLEAR(g_empty_str);
    Py_CLEAR(g_decode_error);
}

static PyMethodDef kaonjson_methods[] = {
    { "loads",           (PyCFunction)py_kj_loads,                          METH_O,        "Parse JSON bytes/str into Python objects (releases GIL during C parse)." },
    { "dumps",           (PyCFunction)(void(*)(void))py_kj_dumps,           METH_VARARGS | METH_KEYWORDS, "Serialize Python object (or 1D NumPy/array buffer) to JSON str." },
    { "dumps_bytes",     (PyCFunction)(void(*)(void))py_kj_dumps_bytes,     METH_VARARGS | METH_KEYWORDS, "Serialize Python object (or 1D NumPy/array buffer) to UTF-8 JSON bytes." },
    { "validate",        (PyCFunction)py_kj_validate,                       METH_O,        "Strictly validate RFC 8259 JSON + UTF-8 without allocating Python objects." },
    { "minify",          (PyCFunction)py_kj_minify,                         METH_O,        "Validate and minify JSON into UTF-8 bytes without allocating Python objects." },
    { "pretty",          (PyCFunction)py_kj_pretty,                         METH_O,        "Validate and pretty-print JSON (2-space indent) into UTF-8 bytes." },
    { "parse_lazy",      (PyCFunction)py_kj_parse_lazy,                     METH_O,        "Parse JSON into a native flat-tape KaonDoc for O(1) queries & fast re-serialization." },
    { "query",           (PyCFunction)(void(*)(void))py_kj_query,           METH_FASTCALL, "One-shot parse & path extraction without materializing the full document." },
    { "flatten_float64", (PyCFunction)(void(*)(void))py_kj_flatten_float64, METH_FASTCALL, "Flatten all numeric values in a JSON subtree to packed little-endian float64 bytes." },
    { "validate_ndjson", (PyCFunction)py_kj_validate_ndjson,                METH_O,        "Parallel P-core NDJSON validation returning document count." },
    { "info",            (PyCFunction)py_kj_info,                           METH_NOARGS,   "Return detected hardware acceleration info (arch, p_cores)." },
    { NULL, NULL, 0, NULL }
};

static struct PyModuleDef kaonjson_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_kaonjson",
    .m_doc = "kaonjson C11 + ARM64 NEON/PMULL native JSON engine for Python",
    .m_size = -1,
    .m_methods = kaonjson_methods,
    .m_free = kj_py_module_free,
};

PyMODINIT_FUNC PyInit__kaonjson(void) {
    if (PyType_Ready(&KaonDocType) < 0) return NULL;
    if (PyType_Ready(&StreamWriterType) < 0) return NULL;

    PyObject* m = PyModule_Create(&kaonjson_module);
    if (!m) return NULL;

    g_empty_str = PyUnicode_FromStringAndSize("", 0);
    if (!g_empty_str) { Py_DECREF(m); return NULL; }

    g_decode_error = PyErr_NewException("kaonjson.JSONDecodeError", PyExc_ValueError, NULL);
    if (!g_decode_error) { Py_DECREF(m); return NULL; }

    Py_INCREF(g_decode_error);
    if (PyModule_AddObject(m, "JSONDecodeError", g_decode_error) < 0) {
        Py_DECREF(g_decode_error);
        Py_DECREF(m);
        return NULL;
    }

    Py_INCREF(&KaonDocType);
    if (PyModule_AddObject(m, "KaonDoc", (PyObject*)&KaonDocType) < 0) {
        Py_DECREF(&KaonDocType);
        Py_DECREF(m);
        return NULL;
    }

    Py_INCREF(&StreamWriterType);
    if (PyModule_AddObject(m, "StreamWriter", (PyObject*)&StreamWriterType) < 0) {
        Py_DECREF(&StreamWriterType);
        Py_DECREF(m);
        return NULL;
    }

    return m;
}
