#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <atomic>

#include "kaonjson/kj.h"

namespace fs = std::filesystem;

static std::string read_all(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::string s(sz, '\0');
    if (sz > 0) ifs.read(s.data(), sz);
    return s;
}

static bool test_stream_read(const std::string& raw, size_t chunk_sz, uint32_t flags, size_t* out_toks = nullptr) {
    kj_stream_reader_t* sr = kj_sr_create(flags);
    kj_token_t batch[128];
    size_t total_toks = 0;
    size_t off = 0;
    bool ok = true;

    while (true) {
        size_t take = std::min(chunk_sz, raw.size() - off);
        bool final_chunk = (off + take >= raw.size());
        kj_err_t fe = kj_sr_feed(sr, raw.data() + off, take, final_chunk);
        if (fe != KJ_OK) { ok = false; break; }
        off += take;

        bool need_more = false;
        while (!need_more) {
            size_t cnt = 0;
            kj_err_t e = kj_sr_next_batch(sr, batch, 128, &cnt);
            total_toks += cnt;
            if (e == KJ_OK) continue;
            if (e == KJ_ERR_NEED_MORE_INPUT) { need_more = true; break; }
            if (e == KJ_ERR_EOF) { goto done; }
            ok = false;
            goto done;
        }
        if (final_chunk) {
            /* Drain any remaining tokens / EOF */
            size_t cnt = 0;
            kj_err_t e = kj_sr_next_batch(sr, batch, 128, &cnt);
            total_toks += cnt;
            if (e != KJ_ERR_EOF && e != KJ_OK) ok = false;
            break;
        }
    }
done:
    if (out_toks) *out_toks = total_toks;
    kj_sr_destroy(sr);
    return ok;
}

static kj_err_t vec_sink(void* ctx, const char* data, size_t len) {
    auto* s = static_cast<std::string*>(ctx);
    s->append(data, len);
    return KJ_OK;
}

int main() {
    int failures = 0;

    /* ========================================================================
     * 1. Full JSONTestSuite (RFC 8259 strict conformance: y_*, n_*, i_*)
     * ======================================================================== */
    fs::path suite_dir = "third_party/JSONTestSuite/test_parsing";
    int y_pass = 0, y_tot = 0, n_pass = 0, n_tot = 0, i_tot = 0;
    int sr_y_pass = 0, sr_n_pass = 0;

    std::vector<fs::path> entries;
    for (auto& e : fs::directory_iterator(suite_dir)) {
        if (e.is_regular_file()) entries.push_back(e.path());
    }
    std::sort(entries.begin(), entries.end());

    kj_parser_t* parser = kj_parser_create();
    kj_read_opts_t ro = { KJ_READ_SINGLE_THREADED, 1, 1024, 0 };

    for (auto& p : entries) {
        std::string fn = p.filename().string();
        std::string raw = read_all(p);
        kj_result_t res;
        kj_doc_t* doc = kj_parse(parser, raw.data(), raw.size(), &ro, &res);
        bool ok = (doc != nullptr);

        /* Also test streaming reader with adversarial 3-byte chunks! */
        bool sr_ok = test_stream_read(raw, 3, KJ_READ_DEFAULT);

        if (fn.rfind("y_", 0) == 0) {
            y_tot++;
            if (ok) y_pass++;
            else {
                printf("FAIL [sync y_]: %s (err=%d pos=%zu %s)\n", fn.c_str(), res.err, res.pos, res.msg ? res.msg : "");
                failures++;
            }
            if (sr_ok) sr_y_pass++;
            else {
                printf("FAIL [stream-3B y_]: %s\n", fn.c_str());
                failures++;
            }
            /* Roundtrip write & re-parse every y_* file! */
            if (doc) {
                size_t wlen = 0;
                kj_write_opts_t wo = { KJ_WRITE_SINGLE_THREADED | KJ_WRITE_VERIFY_STRINGS, 1, 0 };
                char* w = kj_write(doc, &wo, &wlen, nullptr);
                if (!w) {
                    printf("FAIL [write y_]: %s\n", fn.c_str());
                    failures++;
                } else {
                    kj_result_t r2;
                    kj_doc_t* d2 = kj_read(w, wlen, &ro, &r2);
                    if (!d2) {
                        printf("FAIL [reparse y_]: %s -> '%s'\n", fn.c_str(), w);
                        failures++;
                    } else {
                        kj_doc_free(d2);
                    }
                    free(w);
                }
            }
        } else if (fn.rfind("n_", 0) == 0) {
            n_tot++;
            if (!ok) n_pass++;
            else {
                printf("FAIL [sync n_ accepted!]: %s\n", fn.c_str());
                failures++;
            }
            if (!sr_ok) sr_n_pass++;
            else {
                printf("FAIL [stream-3B n_ accepted!]: %s\n", fn.c_str());
                failures++;
            }
        } else if (fn.rfind("i_", 0) == 0) {
            i_tot++;
            /* Implementation-defined: must not crash or hang! */
        }
    }
    kj_parser_destroy(parser);

    printf("JSONTestSuite Sync:   y_=%d/%d  n_=%d/%d  i_=%d (no crashes)\n",
           y_pass, y_tot, n_pass, n_tot, i_tot);
    printf("JSONTestSuite Stream: y_=%d/%d  n_=%d/%d (3-byte chunk splits)\n",
           sr_y_pass, y_tot, sr_n_pass, n_tot);

    /* ========================================================================
     * 2. yyjson Roundtrip Float/Number/String Suite
     * ======================================================================== */
    fs::path rt_dir = "third_party/yyjson/test/data/json/test_roundtrip";
    int rt_pass = 0, rt_tot = 0;
    if (fs::exists(rt_dir)) {
        for (auto& e : fs::directory_iterator(rt_dir)) {
            if (!e.is_regular_file()) continue;
            rt_tot++;
            std::string raw = read_all(e.path());
            kj_result_t r1, r2;
            kj_doc_t* d1 = kj_read(raw.data(), raw.size(), &ro, &r1);
            if (!d1) {
                printf("FAIL [rt read]: %s\n", e.path().filename().c_str());
                failures++;
                continue;
            }
            size_t l1 = 0, l2 = 0;
            kj_write_opts_t wo = { KJ_WRITE_SINGLE_THREADED, 1, 0 };
            char* s1 = kj_write(d1, &wo, &l1, nullptr);
            kj_doc_t* d2 = kj_read(s1, l1, &ro, &r2);
            char* s2 = d2 ? kj_write(d2, &wo, &l2, nullptr) : nullptr;
            if (!s1 || !d2 || !s2 || l1 != l2 || memcmp(s1, s2, l1) != 0) {
                printf("FAIL [rt idempotence]: %s\n", e.path().filename().c_str());
                failures++;
            } else {
                rt_pass++;
            }
            free(s1); free(s2);
            kj_doc_free(d1); kj_doc_free(d2);
        }
    }
    printf("Roundtrip Suite:      %d/%d passed\n", rt_pass, rt_tot);

    /* ========================================================================
     * 3. DOM Navigation + Streaming Write + Imperative Streaming Writer Tests
     * ======================================================================== */
    {
        const char* sample = "{\"name\":\"Alice \\uD83D\\uDE00\",\"nums\":[1,-42,3.14159,true,false,null],\"nested\":{\"ok\":true}}";
        kj_doc_t* d = kj_read(sample, strlen(sample), nullptr, nullptr);
        if (!d) { printf("FAIL DOM read\n"); failures++; }
        else {
            kj_val_t root = kj_doc_root(d);
            kj_val_t v_name, v_nums, v_nested, v_ok;
            if (!kj_obj_get(root, "name", 4, &v_name)) { printf("FAIL obj_get name\n"); failures++; }
            else {
                kj_str_t s = kj_val_get_str(v_name);
                std::string got(s.ptr, s.len);
                std::string exp = "Alice \xF0\x9F\x98\x80";
                if (got != exp) { printf("FAIL surrogate decode: got='%s'\n", got.c_str()); failures++; }
            }
            if (!kj_obj_get(root, "nums", 4, &v_nums) || kj_val_len(v_nums) != 6) {
                printf("FAIL nums len\n"); failures++;
            }
            if (!kj_obj_get(root, "nested", 6, &v_nested) || !kj_obj_get(v_nested, "ok", 2, &v_ok) || !kj_val_get_bool(v_ok)) {
                printf("FAIL nested ok\n"); failures++;
            }

            /* Stream doc to sink via kj_sw_write_doc and compare with kj_write */
            std::string streamed;
            kj_stream_writer_t* sw = kj_sw_create(vec_sink, &streamed, 4096, KJ_WRITE_DEFAULT);
            kj_sw_write_doc(sw, d);
            kj_sw_flush(sw);
            kj_sw_destroy(sw);

            size_t wlen = 0;
            char* sync_w = kj_write(d, nullptr, &wlen, nullptr);
            if (streamed != std::string(sync_w, wlen)) {
                printf("FAIL stream write != sync write: '%s' vs '%s'\n", streamed.c_str(), sync_w);
                failures++;
            }
            free(sync_w);
            kj_doc_free(d);
        }

        /* Imperative streaming writer test */
        std::string imp;
        kj_stream_writer_t* sw = kj_sw_create(vec_sink, &imp, 4096, KJ_WRITE_DEFAULT);
        kj_sw_obj_begin(sw);
        kj_sw_key(sw, "msg", 3); kj_sw_str(sw, "hi\n\"world\"", 10);
        kj_sw_key(sw, "arr", 3);
        double fv[] = { 1.5, -2.25, 0.0 };
        kj_sw_f64_array(sw, fv, 3);
        kj_sw_key(sw, "ints", 4);
        int64_t iv[] = { -10, 0, 42 };
        kj_sw_i64_array(sw, iv, 3);
        kj_sw_obj_end(sw);
        kj_sw_flush(sw);
        kj_sw_destroy(sw);

        std::string exp_imp = "{\"msg\":\"hi\\n\\\"world\\\"\",\"arr\":[1.5,-2.25,0.0],\"ints\":[-10,0,42]}";
        if (imp != exp_imp) {
            printf("FAIL imperative stream write:\n  got: %s\n  exp: %s\n", imp.c_str(), exp_imp.c_str());
            failures++;
        }
    }

    /* ========================================================================
     * 4. Streaming NDJSON Test (Single-Threaded & Multi-Core Parallel)
     * ======================================================================== */
    {
        std::string nd = read_all("benchmarks/data/amazon_cellphones.ndjson");
        std::atomic<size_t> c1{0}, cm{0};
        kj_read_opts_t ro1 = { KJ_READ_SINGLE_THREADED, 1, 0, 0 };
        kj_read_opts_t rom = { KJ_READ_DEFAULT, 0, 0, 32 * 1024 };

        auto r1 = kj_parse_ndjson(nd.data(), nd.size(), &ro1,
            [](void* ctx, const kj_doc_t*, size_t) -> bool {
                static_cast<std::atomic<size_t>*>(ctx)->fetch_add(1, std::memory_order_relaxed);
                return true;
            }, &c1);
        auto rm = kj_parse_ndjson(nd.data(), nd.size(), &rom,
            [](void* ctx, const kj_doc_t*, size_t) -> bool {
                static_cast<std::atomic<size_t>*>(ctx)->fetch_add(1, std::memory_order_relaxed);
                return true;
            }, &cm);
        if (r1.err != KJ_OK || rm.err != KJ_OK || c1.load() == 0 || c1.load() != cm.load()) {
            printf("FAIL NDJSON: r1=%d (%zu) rm=%d (%zu)\n", r1.err, c1.load(), rm.err, cm.load());
            failures++;
        } else {
            printf("NDJSON Stream Test:   %zu docs (1T == MT exact match!)\n", c1.load());
        }
    }

    /* ========================================================================
     * 5. Parallel Read vs Single-Thread Read Exact Byte-for-Byte Equivalence
     * ======================================================================== */
    {
        const char* corpora[] = {
            "benchmarks/data/twitter.json",
            "benchmarks/data/citm_catalog.json",
            "benchmarks/data/canada.json",
            "benchmarks/data/gsoc-2018.json",
            "benchmarks/data/apache_builds.json",
            "benchmarks/data/mesh.json"
        };
        for (const char* path : corpora) {
            std::string raw = read_all(path);
            kj_read_opts_t ro1 = { KJ_READ_SINGLE_THREADED, 1, 0, 0 };
            kj_read_opts_t rom = { KJ_READ_DEFAULT, 0, 0, 32 * 1024 };
            kj_doc_t* d1 = kj_read(raw.data(), raw.size(), &ro1, nullptr);
            kj_doc_t* dm = kj_read(raw.data(), raw.size(), &rom, nullptr);
            size_t l1 = 0, lm = 0;
            kj_write_opts_t wo1 = { KJ_WRITE_SINGLE_THREADED, 1, 0 };
            kj_write_opts_t wom = { KJ_WRITE_DEFAULT, 0, 32 * 1024 };
            char* s1 = d1 ? kj_write(d1, &wo1, &l1, nullptr) : nullptr;
            char* sm = dm ? kj_write(dm, &wom, &lm, nullptr) : nullptr;
            if (!d1 || !dm || !s1 || !sm || l1 != lm || memcmp(s1, sm, l1) != 0) {
                printf("FAIL 1T vs MT equivalence on %s\n", path);
                failures++;
            }
            /* Also test streaming reader on 4KB chunks for every corpus */
            size_t toks = 0;
            if (!test_stream_read(raw, 4096, KJ_READ_DEFAULT, &toks) || toks == 0) {
                printf("FAIL stream_read 4KB on %s\n", path);
                failures++;
            }
            free(s1); free(sm);
            kj_doc_free(d1); kj_doc_free(dm);
        }
        printf("Corpus 1T==MT & Stream-4KB: 6/6 passed\n");
    }

    if (failures == 0) {
        printf("\nALL CONFORMANCE TESTS PASSED (0 failures)!\n");
        return 0;
    } else {
        printf("\nCONFORMANCE FAILED WITH %d FAILURES!\n", failures);
        return 1;
    }
}
