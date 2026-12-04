from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path
from setuptools import Extension, setup

HERE = Path(__file__).resolve().parent
NATIVE_DIR = HERE / "native"
REPO_ROOT = HERE.parent.parent


def stage_native_sources() -> Path:
    """Copy ../../include and ../../src into ./native when building in the monorepo
    so that sdist tarballs are 100% standalone. When already inside an extracted sdist,
    use the bundled ./native directory directly."""
    repo_inc = REPO_ROOT / "include"
    repo_src = REPO_ROOT / "src"
    if (repo_inc / "kaonjson" / "kj.h").is_file() and (repo_src / "core" / "kj_read.c").is_file():
        if NATIVE_DIR.exists():
            shutil.rmtree(NATIVE_DIR)
        shutil.copytree(repo_inc, NATIVE_DIR / "include")
        shutil.copytree(repo_src, NATIVE_DIR / "src")
        return NATIVE_DIR
    if (NATIVE_DIR / "include" / "kaonjson" / "kj.h").is_file():
        return NATIVE_DIR
    raise RuntimeError("kaonjson C11 core sources not found in ./native or ../../src")


native_root = stage_native_sources()

sources = [
    "src/kaonjson_py.c",
    "native/src/core/kj_pool.c",
    "native/src/core/kj_number.c",
    "native/src/core/kj_str.c",
    "native/src/core/kj_read.c",
    "native/src/core/kj_write.c",
    "native/src/core/kj_stream_read.c",
    "native/src/core/kj_stream_write.c",
]

include_dirs = [
    str(native_root / "include"),
    str(native_root / "src" / "core"),
]

extra_compile_args = ["-O3", "-std=c11", "-Wall", "-Wextra", "-Wno-unused-function"]
extra_link_args: list[str] = []

if sys.platform == "darwin":
    extra_compile_args.append("-flto=thin")
    extra_link_args.append("-flto=thin")
elif sys.platform.startswith("linux"):
    extra_link_args.extend(["-lpthread", "-lm"])

ext = Extension(
    name="kaonjson._kaonjson",
    sources=sources,
    include_dirs=include_dirs,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)

setup(ext_modules=[ext])
