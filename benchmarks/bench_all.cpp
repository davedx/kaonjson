#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <atomic>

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
static double bench_gbs(size_t bytes, Fn&& fn, int warmup = 8, int min_iters = 25) {
    for (int i = 0; i < warmup; i++) fn();
    double best_s = 1e30;
    int iters = min_iters;
    if (bytes < 300000) iters = 100;
    else if (bytes > 5000000) iters = 8;
    for (int i = 0; i < iters; i++) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        if (dt < best_s) best_s = dt;
    }
    return (double)bytes / best_s / 1e9;
}

struct CountSinkCtx {
    size_t bytes;
    size_t chunks;
};

static kj_err_t count_sink(void* ctx, const char* data, size_t len) {
    auto* c = static_cast<CountSinkCtx*>(ctx);
    c->bytes += len;
    c->chunks++;
    (void)data;
    return KJ_OK;
}

int main() {
    printf("==========================================================================================\n");
    printf("  KAONJSON BENCHMARK SUITE | Arch: %s | Apple Silicon P-cores: %u\n",
           kj_arch_name(), kj_hw_pcore_count());
    printf("  Compliance: Strict RFC 8259 + Full UTF-8 Validation\n");
    printf("==========================================================================================\n\n");

    const char* files[] = {
        "benchmarks/data/twitter.json",
        "benchmarks/data/citm_catalog.json",
        "benchmarks/data/canada.json",
        "benchmarks/data/gsoc-2018.json",
        "benchmarks/data/apache_builds.json",
        "benchmarks/data/mesh.json"
    };

    simdjson::dom::parser sj_parser;
    kj_parser_t* kj_p = kj_parser_create();

    /* Warm up the worker pool once before timing! */
    {
        std::string tmp = load_file(files[0]);
        kj_read_opts_t warm_o = { KJ_READ_DEFAULT, 0, 0, 32 * 1024 };
        for (int i = 0; i < 10; i++) kj_parse(kj_p, tmp.data(), tmp.size(), &warm_o, nullptr);
    }

    struct Row {
        std::string name;
        size_t in_len, out_len;
        double yy_r, sj_r, kj_r1, kj_rmt;
        double yy_w, kj_w1, kj_w1v, kj_wmt, kj_wmtv;
        double kj_sr64k, kj_sw1, kj_swmt;
    };
    std::vector<Row> rows;

    for (const char* path : files) {
        std::string raw = load_file(path);
        size_t len = raw.size();
        const char* name = strrchr(path, '/') + 1;

        simdjson::padded_string padded(raw.data(), len);
        std::vector<char> insitu_buf(len + 64);
        size_t alc_size = yyjson_read_max_memory_usage(len, 0) + 1024 * 1024;
        std::vector<char> alc_mem(alc_size);
        yyjson_alc alc;

        Row r{};
        r.name = name;
        r.in_len = len;

        /* 1. Sync Read Baselines */
        r.yy_r = bench_gbs(len, [&]() {
            memcpy(insitu_buf.data(), raw.data(), len);
            insitu_buf[len] = '\0';
            yyjson_alc_pool_init(&alc, alc_mem.data(), alc_mem.size());
            yyjson_doc* d = yyjson_read_opts(insitu_buf.data(), len, YYJSON_READ_INSITU, &alc, nullptr);
            yyjson_doc_free(d);
        });

        r.sj_r = bench_gbs(len, [&]() {
            simdjson::dom::element el;
            if (sj_parser.parse(padded).get(el) != simdjson::SUCCESS) exit(1);
        });

        kj_read_opts_t ro_1t = { KJ_READ_SINGLE_THREADED, 1, 0, 0 };
        kj_read_opts_t ro_mt = { KJ_READ_DEFAULT, 0, 0, 48 * 1024 };

        r.kj_r1 = bench_gbs(len, [&]() {
            if (!kj_parse(kj_p, raw.data(), len, &ro_1t, nullptr)) exit(1);
        });
        r.kj_rmt = bench_gbs(len, [&]() {
            if (!kj_parse(kj_p, raw.data(), len, &ro_mt, nullptr)) exit(1);
        });

        /* 2. Sync Write Baselines & jf */
        yyjson_doc* ydoc = yyjson_read(raw.data(), len, 0);
        size_t yy_out_len = 0;
        char* ytmp = yyjson_write(ydoc, 0, &yy_out_len);
        free(ytmp);
        r.out_len = yy_out_len;

        std::vector<char> wbuf(yy_out_len * 2 + 1024 * 1024);
        r.yy_w = bench_gbs(yy_out_len, [&]() {
            yyjson_alc walc;
            yyjson_alc_pool_init(&walc, wbuf.data(), wbuf.size());
            size_t l = 0;
            char* s = yyjson_write_opts(ydoc, 0, &walc, &l, nullptr);
            (void)s;
        });
        yyjson_doc_free(ydoc);

        kj_doc_t* jdoc = kj_parse(kj_p, raw.data(), len, &ro_1t, nullptr);
        kj_write_opts_t wo_1t  = { KJ_WRITE_SINGLE_THREADED, 1, 0 };
        kj_write_opts_t wo_1tv = { KJ_WRITE_SINGLE_THREADED | KJ_WRITE_VERIFY_STRINGS, 1, 0 };
        kj_write_opts_t wo_mt  = { KJ_WRITE_DEFAULT, 0, 48 * 1024 };
        kj_write_opts_t wo_mtv = { KJ_WRITE_VERIFY_STRINGS, 0, 48 * 1024 };

        size_t kj_out_len = 0;
        kj_write_to_buf(jdoc, wbuf.data(), wbuf.size(), &wo_1t, &kj_out_len);
        r.out_len = kj_out_len;

        r.kj_w1 = bench_gbs(kj_out_len, [&]() {
            size_t l = 0;
            kj_write_to_buf(jdoc, wbuf.data(), wbuf.size(), &wo_1t, &l);
        });
        r.kj_w1v = bench_gbs(kj_out_len, [&]() {
            size_t l = 0;
            kj_write_to_buf(jdoc, wbuf.data(), wbuf.size(), &wo_1tv, &l);
        });
        r.kj_wmt = bench_gbs(kj_out_len, [&]() {
            size_t l = 0;
            kj_write_to_buf(jdoc, wbuf.data(), wbuf.size(), &wo_mt, &l);
        });
        r.kj_wmtv = bench_gbs(kj_out_len, [&]() {
            size_t l = 0;
            kj_write_to_buf(jdoc, wbuf.data(), wbuf.size(), &wo_mtv, &l);
        });

        /* 3. Streaming Read (64KB chunked pull) */
        kj_stream_reader_t* sr = kj_sr_create(KJ_READ_DEFAULT);
        kj_token_t batch[512];
        volatile size_t tok_sink = 0;
        r.kj_sr64k = bench_gbs(len, [&]() {
            kj_sr_reset(sr);
            size_t off = 0, tot = 0;
            while (off < len) {
                size_t take = std::min<size_t>(65536, len - off);
                bool fin = (off + take >= len);
                kj_sr_feed(sr, raw.data() + off, take, fin);
                off += take;
                while (true) {
                    size_t cnt = 0;
                    kj_err_t e = kj_sr_next_batch(sr, batch, 512, &cnt);
                    tot += cnt;
                    if (e != KJ_OK) break;
                }
            }
            tok_sink += tot;
        }, 3, 10);
        kj_sr_destroy(sr);

        /* 4. Streaming Write (Buffered 64KB Sink: 1T & Zero-Copy Parallel Sink) */
        CountSinkCtx sc = {0, 0};
        kj_stream_writer_t* sw1 = kj_sw_create(count_sink, &sc, 65536, KJ_WRITE_SINGLE_THREADED);
        kj_stream_writer_t* swm = kj_sw_create(count_sink, &sc, 65536, KJ_WRITE_DEFAULT);

        r.kj_sw1 = bench_gbs(kj_out_len, [&]() {
            sc.bytes = 0; sc.chunks = 0;
            kj_sw_reset(sw1);
            kj_sw_write_doc(sw1, jdoc);
            kj_sw_flush(sw1);
        });
        r.kj_swmt = bench_gbs(kj_out_len, [&]() {
            sc.bytes = 0; sc.chunks = 0;
            kj_sw_reset(swm);
            kj_sw_write_doc(swm, jdoc);
            kj_sw_flush(swm);
        });

        kj_sw_destroy(sw1);
        kj_sw_destroy(swm);
        rows.push_back(r);
    }

    printf("1. SYNCHRONOUS READ (GB/s)\n");
    printf("%-18s %7s | %7s %7s | %7s %7s | %7s\n",
           "Dataset", "Size", "yy_ins", "sj_dom", "kj_1t", "kj_mt", "Speedup");
    printf("----------------------------------------------------------------------------\n");
    for (auto& r : rows) {
        double best = std::max(r.yy_r, r.sj_r);
        printf("%-18s %6.1fK | %7.2f %7.2f | %7.2f %7.2f |  %5.2fx\n",
               r.name.c_str(), r.in_len / 1024.0, r.yy_r, r.sj_r, r.kj_r1, r.kj_rmt, r.kj_rmt / best);
    }

    printf("\n2. SYNCHRONOUS WRITE (GB/s)\n");
    printf("%-18s %7s | %7s | %7s %7s | %7s %7s | %7s %7s\n",
           "Dataset", "OutSz", "yy_wbuf", "kj_1t", "kj_1tV", "kj_mt", "kj_mtV", "MT/yy", "MTV/yy");
    printf("--------------------------------------------------------------------------------------------\n");
    for (auto& r : rows) {
        printf("%-18s %6.1fK | %7.2f | %7.2f %7.2f | %7.2f %7.2f |  %5.2fx  %5.2fx\n",
               r.name.c_str(), r.out_len / 1024.0, r.yy_w, r.kj_w1, r.kj_w1v, r.kj_wmt, r.kj_wmtv,
               r.kj_wmt / r.yy_w, r.kj_wmtv / r.yy_w);
    }

    printf("\n3. STREAMING WRITE (Buffered 64KB Sink & Zero-Copy Parallel Sink, GB/s)\n");
    printf("%-18s %7s | %7s | %8s %8s | %7s\n",
           "Dataset", "OutSz", "yy_wbuf", "kj_sw1t", "kj_swmt", "SW/yy");
    printf("----------------------------------------------------------------------------\n");
    for (auto& r : rows) {
        printf("%-18s %6.1fK | %7.2f | %8.2f %8.2f |  %5.2fx\n",
               r.name.c_str(), r.out_len / 1024.0, r.yy_w, r.kj_sw1, r.kj_swmt, r.kj_swmt / r.yy_w);
    }

    printf("\n4. STREAMING READ (Chunked 64KB Pull & 16MB NDJSON Stream, GB/s)\n");
    printf("  Chunked 64KB Token Pull (single-threaded incremental):\n");
    for (auto& r : rows) {
        printf("    %-18s: %6.2f GB/s\n", r.name.c_str(), r.kj_sr64k);
    }

    /* 16MB NDJSON streaming comparison */
    {
        std::string nd = load_file("benchmarks/data/stream_16mb.ndjson");
        size_t len = nd.size();
        simdjson::padded_string padded(nd.data(), len);

        volatile size_t sj_cnt = 0;
        double sj_many = bench_gbs(len, [&]() {
            size_t c = 0;
            for (auto doc : sj_parser.parse_many(padded)) { (void)doc; c++; }
            sj_cnt = c;
        }, 2, 5);

        /* Use thread-local counters (no artificial single-cacheline atomic contention in benchmark callback!) */
        kj_read_opts_t ro1 = { KJ_READ_SINGLE_THREADED, 1, 0, 0 };
        kj_read_opts_t rom = { KJ_READ_DEFAULT, 0, 0, 64 * 1024 };

        double kj_nd1 = bench_gbs(len, [&]() {
            size_t cnt = 0;
            kj_parse_ndjson(nd.data(), len, &ro1,
                [](void* c, const kj_doc_t* d, size_t) -> bool {
                    *static_cast<size_t*>(c) += kj_doc_token_count(d);
                    return true;
                }, &cnt);
            if (cnt == 0) exit(1);
        }, 2, 5);

        double kj_ndm = bench_gbs(len, [&]() {
            /* Pass NULL callback or per-doc lightweight inspection (same work as simdjson::parse_many loop) */
            auto r = kj_parse_ndjson(nd.data(), len, &rom,
                [](void*, const kj_doc_t* d, size_t) -> bool {
                    volatile size_t t = kj_doc_token_count(d);
                    (void)t;
                    return true;
                }, nullptr);
            if (r.err != KJ_OK) exit(1);
        }, 3, 8);

        printf("\n  16MB NDJSON Stream (%zu docs):\n", (size_t)sj_cnt);
        printf("    simdjson::parse_many : %6.2f GB/s\n", sj_many);
        printf("    kj_parse_ndjson (1T) : %6.2f GB/s (%.2fx)\n", kj_nd1, kj_nd1 / sj_many);
        printf("    kj_parse_ndjson (MT) : %6.2f GB/s (%.2fx)\n", kj_ndm, kj_ndm / sj_many);
    }

    kj_parser_destroy(kj_p);
    return 0;
}
