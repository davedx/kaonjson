{
  "targets": [
    {
      "target_name": "kaonjson",
      "sources": [
        "src/kaonjson_napi.c",
        "../../src/core/kj_pool.c",
        "../../src/core/kj_number.c",
        "../../src/core/kj_str.c",
        "../../src/core/kj_read.c",
        "../../src/core/kj_write.c",
        "../../src/core/kj_stream_read.c",
        "../../src/core/kj_stream_write.c"
      ],
      "include_dirs": [
        "../../include",
        "../../src/core"
      ],
      "cflags": [
        "-O3",
        "-std=c11"
      ],
      "xcode_settings": {
        "OTHER_CFLAGS": [
          "-O3",
          "-std=c11",
          "-flto=thin"
        ]
      }
    }
  ]
}
