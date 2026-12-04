#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>

#include "yyjson.h"
#include "simdjson.h"

static std::string load_file(const char* path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        fprintf(stderr, "Failed to open %s\n", path);
        exit(1);
    }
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

static size_t walk_ondemand(simdjson::ondemand::value val) {
    size_t count = 1;
    switch (val.type()) {
        case simdjson::ondemand::json_type::array: {
            for (auto elem : val.get_array()) {
                count += walk_ondemand(elem.value());
            }
            break;
        }
        case simdjson::ondemand::json_type::object: {
            for (auto field : val.get_object()) {
                auto k = field.unescaped_key();
                (void)k;
                count += walk_ondemand(field.value());
            }
            break;
        }
        case simdjson::ondemand::json_type::number: {
            auto n = val.get_double();
            (void)n;
            break;
        }
        case simdjson::ondemand::json_type::string: {
            auto s = val.get_string();
            (void)s;
            break;
        }
        case simdjson::ondemand::json_type::boolean: {
            auto b = val.get_bool();
            (void)b;
            break;
        }
        case simdjson::ondemand::json_type::null:
            break;
        default:
            break;
    }
    return count;
}

int main() {
    const char* files[] = {
        "benchmarks/data/twitter.json",
        "benchmarks/data/citm_catalog.json",
        "benchmarks/data/canada.json",
        "benchmarks/data/gsoc-2018.json",
        "benchmarks/data/apache_builds.json",
        "benchmarks/data/mesh.json"
    };

    printf("%-20s %8s | %9s %9s | %9s %9s | %9s %9s\n",
           "Dataset", "Size",
           "yy_read", "yy_insitu",
           "sj_dom", "sj_ondem",
           "yy_write", "yy_w_buf");
    printf("-----------------------------------------------------------------------------------------------\n");

    simdjson::dom::parser sj_dom_parser;
    simdjson::ondemand::parser sj_od_parser;

    for (const char* path : files) {
        std::string raw = load_file(path);
        size_t len = raw.size();
        const char* name = strrchr(path, '/') + 1;

        // Padded buffer for simdjson
        simdjson::padded_string padded(raw.data(), len);
        std::vector<char> insitu_buf(len + 64);

        // Preallocated yyjson pool
        size_t alc_size = yyjson_read_max_memory_usage(len, 0) + 1024 * 1024;
        std::vector<char> alc_mem(alc_size);
        yyjson_alc alc;
        yyjson_alc_pool_init(&alc, alc_mem.data(), alc_mem.size());

        // 1. yyjson read (pool, copy)
        double yy_read = bench_gbs(len, [&]() {
            yyjson_alc_pool_init(&alc, alc_mem.data(), alc_mem.size());
            yyjson_doc* doc = yyjson_read_opts(const_cast<char*>(raw.data()), len, 0, &alc, nullptr);
            if (!doc) { fprintf(stderr, "yyjson fail %s\n", name); exit(1); }
            yyjson_doc_free(doc);
        });

        // 2. yyjson read insitu (pool)
        double yy_insitu = bench_gbs(len, [&]() {
            memcpy(insitu_buf.data(), raw.data(), len);
            insitu_buf[len] = '\0';
            yyjson_alc_pool_init(&alc, alc_mem.data(), alc_mem.size());
            yyjson_doc* doc = yyjson_read_opts(insitu_buf.data(), len, YYJSON_READ_INSITU, &alc, nullptr);
            if (!doc) { fprintf(stderr, "yyjson insitu fail %s\n", name); exit(1); }
            yyjson_doc_free(doc);
        });

        // 3. simdjson DOM
        double sj_dom = bench_gbs(len, [&]() {
            simdjson::dom::element el;
            auto err = sj_dom_parser.parse(padded).get(el);
            if (err) { fprintf(stderr, "sj_dom fail %s\n", name); exit(1); }
        });

        // 4. simdjson On-Demand (full traversal)
        volatile size_t od_sink = 0;
        double sj_od = bench_gbs(len, [&]() {
            auto doc = sj_od_parser.iterate(padded);
            simdjson::ondemand::value root;
            if (doc.get_value().get(root) == simdjson::SUCCESS) {
                od_sink += walk_ondemand(root);
            }
        });

        // 5. yyjson write (default & pre-allocated pool)
        yyjson_doc* doc = yyjson_read(raw.data(), len, 0);
        size_t out_len = 0;
        char* out = yyjson_write(doc, 0, &out_len);
        free(out);

        double yy_write = bench_gbs(out_len, [&]() {
            size_t l = 0;
            char* s = yyjson_write(doc, 0, &l);
            free(s);
        });

        std::vector<char> w_mem(out_len * 2 + 1024 * 1024);
        double yy_w_buf = bench_gbs(out_len, [&]() {
            yyjson_alc walc;
            yyjson_alc_pool_init(&walc, w_mem.data(), w_mem.size());
            size_t l = 0;
            char* s = yyjson_write_opts(doc, 0, &walc, &l, nullptr);
            (void)s;
        });

        yyjson_doc_free(doc);

        printf("%-20s %7.1fK | %7.2f GB/s %7.2f GB/s | %7.2f GB/s %7.2f GB/s | %7.2f GB/s %7.2f GB/s\n",
               name, (double)len / 1024.0,
               yy_read, yy_insitu, sj_dom, sj_od, yy_write, yy_w_buf);
    }

    // NDJSON streaming benchmark (stream_16mb.ndjson)
    {
        std::string raw = load_file("benchmarks/data/stream_16mb.ndjson");
        size_t len = raw.size();
        simdjson::padded_string padded(raw.data(), len);
        volatile size_t docs = 0;
        double sj_many = bench_gbs(len, [&]() {
            size_t c = 0;
            for (auto doc : sj_dom_parser.parse_many(padded)) {
                (void)doc;
                c++;
            }
            docs = c;
        }, 2, 5);
        printf("\nStreaming NDJSON (stream_16mb.ndjson, %.1f MB, %zu docs):\n",
               (double)len / (1024.0 * 1024.0), (size_t)docs);
        printf("  simdjson parse_many: %.2f GB/s\n", sj_many);
    }

    return 0;
}
