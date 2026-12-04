{
  "targets": [
    {
      "target_name": "kaonjson",
      "sources": [
        "src/kaonjson_napi.c",
        "native/src/core/kj_pool.c",
        "native/src/core/kj_number.c",
        "native/src/core/kj_str.c",
        "native/src/core/kj_read.c",
        "native/src/core/kj_write.c",
        "native/src/core/kj_stream_read.c",
        "native/src/core/kj_stream_write.c"
      ],
      "include_dirs": [
        "native/include",
        "native/src/core"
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
