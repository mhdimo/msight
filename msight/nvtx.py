"""NVTX-like CPU range & marker instrumentation for Python workloads.

Usage:
    import msight

    with msight.range("prefill", category="llm"):
        ...
    msight.mark("first_token", meta="len=128")
"""

from __future__ import annotations

import contextlib
import ctypes
from typing import Iterator

_lib: ctypes.CDLL | None = None
_checked = False


def _get_lib() -> ctypes.CDLL | None:
    global _lib, _checked
    if _checked:
        return _lib
    _checked = True
    try:
        # Look up symbols already loaded into the process via DYLD_INSERT_LIBRARIES
        proc = ctypes.CDLL(None)
        if hasattr(proc, "msight_range_push") and hasattr(proc, "msight_range_pop"):
            proc.msight_range_push.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            proc.msight_range_pop.argtypes = []
            proc.msight_mark.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            proc.msight_set_capture_enabled.argtypes = [ctypes.c_int]
            _lib = proc
    except Exception:
        _lib = None
    return _lib


@contextlib.contextmanager
def range(name: str, category: str = "python") -> Iterator[None]:
    """Push/pop a named CPU timeline range (like nvtx.annotate)."""
    lib = _get_lib()
    if lib is not None:
        lib.msight_range_push(name.encode("utf-8"), category.encode("utf-8"))
    try:
        yield
    finally:
        if lib is not None:
            lib.msight_range_pop()


def mark(name: str, meta: str | None = None) -> None:
    """Emit a point-in-time marker event on the timeline."""
    lib = _get_lib()
    if lib is not None:
        lib.msight_mark(
            name.encode("utf-8"),
            meta.encode("utf-8") if meta is not None else None,
        )


def set_capture_enabled(enabled: bool) -> None:
    """Programmatically start or pause Metal tracing in this process."""
    lib = _get_lib()
    if lib is not None:
        lib.msight_set_capture_enabled(1 if enabled else 0)
