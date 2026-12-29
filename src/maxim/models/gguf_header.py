"""The metadata in a GGUF model file's header, read in pure Python before anything loads the model.

Moved out of ``models/language/closed_local.py`` (#2071), which reads the trained context with it; the server spawn
path reads the model's own chat template (``runtime/server_chat_format.py``). Every length in the file is bounded, so
a hostile or damaged header raises :class:`~maxim.exceptions.GGUFHeaderError`.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Collection
from typing import Any, BinaryIO

from maxim.exceptions import GGUFHeaderError

_GGUF_MAGIC = b"GGUF"
# GGUF scalar value types: (struct format, byte size). 8 (string) and 9 (array) are variable-length.
_GGUF_SCALARS = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_GGUF_STRING, _GGUF_ARRAY = 8, 9
# Bounds a hostile header cannot get past: a real model's metadata is a few hundred keys.
_GGUF_MAX_KV = 1 << 16
_GGUF_MAX_STRING = 1 << 24


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GGUFHeaderError("the GGUF header ends early")
    return data


def _read_u(fh: BinaryIO, fmt: str, size: int) -> Any:
    return struct.unpack(fmt, _read_exact(fh, size))[0]


def _read_string(fh: BinaryIO) -> bytes:
    n = _read_u(fh, "<Q", 8)
    if n > _GGUF_MAX_STRING:
        raise GGUFHeaderError(f"a GGUF string of {n} bytes: not a model header")
    return _read_exact(fh, n)


def _skip(fh: BinaryIO, n: int) -> None:
    """Move past ``n`` bytes, never past the end of the file (``seek`` alone would allow it, or overflow)."""
    if n > os.fstat(fh.fileno()).st_size - fh.tell():
        raise GGUFHeaderError("a GGUF length runs past the end of the file")
    fh.seek(n, os.SEEK_CUR)


def _read_value(fh: BinaryIO, vtype: int, *, keep_strings: bool = False) -> Any:
    if vtype in _GGUF_SCALARS:
        fmt, size = _GGUF_SCALARS[vtype]
        return _read_u(fh, fmt, size)
    if vtype == _GGUF_STRING:
        return _read_string(fh)
    if vtype == _GGUF_ARRAY:
        item_type = _read_u(fh, "<I", 4)
        count = _read_u(fh, "<Q", 8)
        if item_type in _GGUF_SCALARS:  # skip a fixed-size array without reading it
            _skip(fh, count * _GGUF_SCALARS[item_type][1])
        elif item_type == _GGUF_STRING and keep_strings:
            return [_read_string(fh) for _ in range(count)]
        elif item_type == _GGUF_STRING:
            for _ in range(count):
                _skip(fh, _read_u(fh, "<Q", 8))
        else:
            raise GGUFHeaderError(f"a GGUF array of type {item_type}")
        return None
    raise GGUFHeaderError(f"an unknown GGUF value type {vtype}")


def read_gguf_metadata(path: str | os.PathLike[str], *, string_arrays: Collection[str] = ()) -> dict[bytes, Any]:
    """Every metadata key of the GGUF at ``path``. Strings are ``bytes``; an array reads as ``None`` unless it is a
    string array named in ``string_arrays`` (a tokenizer's token list is large, so the caller asks for it).

    Raises ``GGUFHeaderError`` for a file that is not a GGUF or whose header runs past its bounds."""
    path = os.fspath(path)
    keep = {name.encode("utf-8") for name in string_arrays}
    with open(path, "rb") as fh:
        if _read_exact(fh, 4) != _GGUF_MAGIC:
            raise GGUFHeaderError(f"not a GGUF file: {path!r}")
        version = _read_u(fh, "<I", 4)
        if version < 2:
            raise GGUFHeaderError(f"GGUF version {version} is not supported")
        _read_u(fh, "<Q", 8)  # tensor count
        kv_count = _read_u(fh, "<Q", 8)
        if kv_count > _GGUF_MAX_KV:
            raise GGUFHeaderError(f"a GGUF header with {kv_count} keys: not a model header")
        values: dict[bytes, Any] = {}
        for _ in range(kv_count):
            key = _read_string(fh)
            values[key] = _read_value(fh, _read_u(fh, "<I", 4), keep_strings=key in keep)
    return values
