"""kaonjson: Ultra-fast strict RFC 8259 JSON engine for Python (C11 + ARM64 NEON/PMULL)."""

from __future__ import annotations

from array import array
from typing import Any, IO, Union

from ._kaonjson import (
    JSONDecodeError,
    KaonDoc,
    StreamWriter,
    dumps,
    dumps_bytes,
    flatten_float64,
    info,
    loads,
    minify,
    parse_lazy,
    pretty,
    query,
    validate,
    validate_ndjson,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "JSONDecodeError",
    "KaonDoc",
    "StreamWriter",
    "loads",
    "load",
    "dumps",
    "dumps_bytes",
    "dump",
    "validate",
    "minify",
    "pretty",
    "parse_lazy",
    "query",
    "flatten_float64",
    "flatten_array",
    "validate_ndjson",
    "info",
]


def load(fp: IO[Union[bytes, str]]) -> Any:
    """Deserialize JSON from a file-like object supporting `.read()`."""
    return loads(fp.read())


def dump(
    obj: Any,
    fp: IO[Any],
    *,
    pretty: bool = False,
    ensure_ascii: bool = False,
    allow_nan: bool = False,
) -> None:
    """Serialize `obj` as JSON to a text or binary file-like object."""
    out = dumps(obj, pretty=pretty, ensure_ascii=ensure_ascii, allow_nan=allow_nan)
    try:
        fp.write(out)
    except TypeError:
        fp.write(out.encode("utf-8"))


def flatten_array(data: Union[bytes, bytearray, memoryview, str], *path: Union[str, int]) -> array:
    """Flatten all numbers in a JSON subtree directly into an `array.array('d')`."""
    raw = flatten_float64(data, *path)
    arr = array("d")
    arr.frombytes(raw)
    return arr
