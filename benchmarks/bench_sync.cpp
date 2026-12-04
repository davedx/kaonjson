#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include <string>
#include <fstream>

#include "kaonjson/kj.h"
#include "yyjson.h"
#include "simdjson.h"

static std::string load_file(const char* path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::string buf(sz, '\0');
    ifs.read(buf.data(), sz);
    return buf;
}

template <typename Fn>
static double bench_gbs(size_t bytes, Fn&& fn, int warmup = 5, int min_iters = 20) {
    for (int i = 0; i < warmup; i++) fn();
    double best_s = 1e30;
    int iters = min_iters;
    if (bytes < 300000) iters = 100;
    else if (bytes > 5000000) iters = 10;
    for (int i = 0; i < iters; i++) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        if (dt < best_s) best_s = dt;
    }
    return (double)bytes / best_s / 1e9;
}

int main() {
    printf("Arch: %s | Apple Silicon P-cores: %u\n\n", kj_arch_name(), kj_hw_pcore_count());

    const char* files[] = {
        "benchmarks/data/twitter.json",
        "benchmarks/data/citm_catalog.json",
        "benchmarks/data/canada.json",
        "benchmarks/data/gsoc-2018.json",
        "benchmarks/data/apache_builds.json",
        "benchmarks/data/mesh.json"
    };

    printf("=== SYNCHRONOUS READ (GB/s) ===\n");
    printf("%-18s %7s | %7s %7s | %7s %7s | %6s %6s\n",
           "Dataset", "Size", "yy_ins", "sj_dom", "kj_1t", "kj_mt", "1T/max", "MT/max");
    printf("--------------------------------------------------------------------------------\n");

    simdjson::dom::parser sj_parser;
    kj_parser_t* kj_p = kj_parser_create();

    struct WRow {
        std::string name;
        size_t out_len;
        double yy_w, kj_w1, kj_w1_v, kj_wmt, kj_wmt_v;
    };
    std::vector<WRow> wrows;

    for (const char* path : files) {
        std::string raw = load_file(path);
        size_t len = raw.size();
        const char* name = strrchr(path, '/') + 1;

        simdjson::padded_string padded(raw.data(), len);
        std::vector<char> insitu_buf(len + 64);
        size_t alc_size = yyjson_read_max_memory_usage(len, 0) + 1024 * 1024;
        std::vector<char> alc_mem(alc_size);
        yyjson_alc alc;

        double yy_ins = bench_gbs(len, [&]() {
            memcpy(insitu_buf.data(), raw.data(), len);
            insitu_buf[len] = '\0';
            yyjson_alc_pool_init(&alc, alc_mem.data(), alc_mem.size());
            yyjson_doc* d = yyjson_read_opts(insitu_buf.data(), len, YYJSON_READ_INSITU, &alc, nullptr);
            yyjson_doc_free(d);
        });

        double sj_dom = bench_gbs(len, [&]() {
            simdjson::dom::element el;
            auto err = sj_parser.parse(padded).get(el);
            if (err) { fprintf(stderr, "sj err\n"); exit(1); }
        });

        kj_read_opts_t ro_1t = { KJ_READ_SINGLE_THREADED, 1, 0, 0 };
        kj_read_opts_t ro_mt = { KJ_READ_DEFAULT, 0, 0, 64 * 1024 };

        // Verify 1T and MT parse cleanly AND produce valid JSON matching yyjson!
        kj_result_t r1, rm;
        kj_doc_t* d1 = kj_parse(kj_p, raw.data(), len, &ro_1t, &r1);
        if (!d1) { fprintf(stderr, "kj_1t FAIL on %s: err=%d pos=%zu (%s)\n", name, r1.err, r1.pos, r1.msg); exit(1); }
        size_t w1_len = 0;
        kj_write_opts_t wo_1t = { KJ_WRITE_SINGLE_THREADED, 1, 0 };
        char* s1 = kj_write(d1, &wo_1t, &w1_len, nullptr);
        if (!s1) { fprintf(stderr, "kj_write 1t FAIL on %s\n", name); exit(1); }
        // Verify s1 parses with simdjson!
        {
            simdjson::padded_string ps(s1, w1_len);
            simdjson::dom::element el;
            if (sj_parser.parse(ps).get(el) != simdjson::SUCCESS) {
                fprintf(stderr, "kj_write 1t INVALID JSON on %s!\n", name);
                exit(1);
            }
        }

        kj_doc_t* dm = kj_parse(kj_p, raw.data(), len, &ro_mt, &rm);
        if (!dm) { fprintf(stderr, "kj_mt FAIL on %s: err=%d pos=%zu (%s)\n", name, rm.err, rm.pos, rm.msg); exit(1); }
        size_t wm_len = 0;
        kj_write_opts_t wo_mt = { KJ_WRITE_DEFAULT, 0, 64 * 1024 };
        char* sm = kj_write(dm, &wo_mt, &wm_len, nullptr);
        if (!sm || wm_len != w1_len || memcmp(s1, sm, w1_len) != 0) {
            fprintf(stderr, "MISMATCH between 1T (%zu) and MT (%zu) on %s!\n", w1_len, wm_len, name);
            if (sm && s1) {
                for (size_t k = 0; k < std::min(w1_len, wm_len); k++) {
                    if (s1[k] != sm[k]) {
                        fprintf(stderr, "First diff at %zu: 1T='%.30s' vs MT='%.30s'\n", k, s1+k, sm+k);
                        break;
                    }
                }
            }
            exit(1);
        }
        free(s1);
        free(sm);

        double kj_1t = bench_gbs(len, [&]() {
            kj_result_t r;
            kj_doc_t* d = kj_parse(kj_p, raw.data(), len, &ro_1t, &r);
            if (!d) exit(1);
        });

        double kj_mt = bench_gbs(len, [&]() {
            kj_result_t r;
            kj_doc_t* d = kj_parse(kj_p, raw.data(), len, &ro_mt, &r);
            if (!d) exit(1);
        });

        double best_base = std::max(yy_ins, sj_dom);
        printf("%-18s %6.1fK | %7.2f %7.2f | %7.2f %7.2f | %5.2fx %5.2fx\n",
               name, (double)len / 1024.0, yy_ins, sj_dom, kj_1t, kj_mt,
               kj_1t / best_base, kj_mt / best_base);

        // Write benchmarks (using pre-allocated output buffers for fair apples-to-apples!)
        yyjson_doc* ydoc = yyjson_read(raw.data(), len, 0);
        size_t yy_out_len = 0;
        char* ytmp = yyjson_write(ydoc, 0, &yy_out_len);
        free(ytmp);

        std::vector<char> wbuf(yy_out_len * 2 + 1024 * 1024);
        double yy_w = bench_gbs(yy_out_len, [&]() {
            yyjson_alc walc;
            yyjson_alc_pool_init(&walc, wbuf.data(), wbuf.size());
            size_t l = 0;
            char* s = yyjson_write_opts(ydoc, 0, &walc, &l, nullptr);
            (void)s;
        });
        yyjson_doc_free(ydoc);

        // Parse once with kj_p (1T has dense checkpoints every 512 words)
        kj_doc_t* jdoc = kj_parse(kj_p, raw.data(), len, &ro_1t, &r1);
        kj_write_opts_t wo_1t_v = { KJ_WRITE_SINGLE_THREADED | KJ_WRITE_VERIFY_STRINGS, 1, 0 };
        kj_write_opts_t wo_mt_v = { KJ_WRITE_VERIFY_STRINGS, 0, 64 * 1024 };

        double kj_w1 = bench_gbs(w1_len, [&]() {
            size_t l = 0;
            kj_write_to_buf(jdoc, wbuf.data(), wbuf.size(), &wo_1t, &l);
        });
        double kj_w1_v = bench_gbs(w1_len, [&]() {
            size_t l = 0;
            kj_write_to_buf(jdoc, wbuf.data(), wbuf.size(), &wo_1t_v, &l);
        });
        double kj_wmt = bench_gbs(w1_len, [&]() {
            size_t l = 0;
            kj_write_to_buf(jdoc, wbuf.data(), wbuf.size(), &wo_mt, &l);
        });
        double kj_wmt_v = bench_gbs(w1_len, [&]() {
            size_t l = 0;
            kj_write_to_buf(jdoc, wbuf.data(), wbuf.size(), &wo_mt_v, &l);
        });

        wrows.push_back({ name, w1_len, yy_w, kj_w1, kj_w1_v, kj_wmt, kj_wmt_v });
    }

    printf("\n=== SYNCHRONOUS WRITE (GB/s) ===\n");
    printf("%-18s %7s | %7s | %7s %7s | %7s %7s | %6s %6s\n",
           "Dataset", "OutSz", "yy_wbuf", "kj_1t", "kj_1tV", "kj_mt", "kj_mtV", "1T/yy", "MT/yy");
    printf("-----------------------------------------------------------------------------------------\n");
    for (auto& r : wrows) {
        printf("%-18s %6.1fK | %7.2f | %7.2f %7.2f | %7.2f %7.2f | %5.2fx %5.2fx\n",
               r.name.c_str(), (double)r.out_len / 1024.0, r.yy_w,
               r.kj_w1, r.kj_w1_v, r.kj_wmt, r.kj_wmt_v,
               r.kj_w1 / r.yy_w, r.kj_wmt / r.yy_w);
    }

    kj_parser_destroy(kj_p);
    return 0;
}
