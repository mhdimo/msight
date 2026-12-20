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
import json
from typing import Any, Iterator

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
            if hasattr(proc, "msight_range_push_ex"):
                proc.msight_range_push_ex.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_uint64,
                    ctypes.c_char_p,
                ]
                proc.msight_range_push_ex.restype = ctypes.c_uint64
            if hasattr(proc, "msight_set_context"):
                proc.msight_set_context.argtypes = [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_char_p]
                proc.msight_clear_context.argtypes = []
                proc.msight_current_corr_id.argtypes = []
                proc.msight_current_corr_id.restype = ctypes.c_uint64
            if hasattr(proc, "msight_emit_event"):
                proc.msight_emit_event.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            _lib = proc
    except Exception:
        _lib = None
    return _lib


@contextlib.contextmanager
def range(
    name: str,
    category: str = "python",
    parent_corr_id: int = 0,
    meta: dict[str, Any] | str | None = None,
) -> Iterator[int]:
    """Push/pop a named CPU timeline range (like nvtx.annotate), yielding its correlation ID."""
    lib = _get_lib()
    corr_id = 0
    if lib is not None:
        if hasattr(lib, "msight_range_push_ex"):
            meta_bytes: bytes | None = None
            if isinstance(meta, dict):
                meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
            elif isinstance(meta, str):
                meta_bytes = meta.encode("utf-8")
            corr_id = int(
                lib.msight_range_push_ex(
                    name.encode("utf-8"),
                    category.encode("utf-8"),
                    int(parent_corr_id),
                    meta_bytes,
                )
            )
        else:
            lib.msight_range_push(name.encode("utf-8"), category.encode("utf-8"))
    try:
        yield corr_id
    finally:
        if lib is not None:
            lib.msight_range_pop()


def set_context(corr_id: int, req_id: str | None = None, op_name: str | None = None) -> None:
    """Bind an explicit execution context on the calling thread for async worker propagation."""
    lib = _get_lib()
    if lib is not None and hasattr(lib, "msight_set_context"):
        lib.msight_set_context(
            int(corr_id),
            req_id.encode("utf-8") if req_id is not None else None,
            op_name.encode("utf-8") if op_name is not None else None,
        )


def clear_context() -> None:
    """Clear the thread-local execution context."""
    lib = _get_lib()
    if lib is not None and hasattr(lib, "msight_clear_context"):
        lib.msight_clear_context()


def current_corr_id() -> int:
    """Return the active correlation ID on the calling thread (0 if none)."""
    lib = _get_lib()
    if lib is not None and hasattr(lib, "msight_current_corr_id"):
        return int(lib.msight_current_corr_id())
    return 0


def emit_event(kind: str, payload: dict[str, Any] | str) -> None:
    """Emit a structured framework/inference event linked to the active correlation ID."""
    lib = _get_lib()
    if lib is not None and hasattr(lib, "msight_emit_event"):
        data_str = json.dumps(payload, separators=(",", ":")) if isinstance(payload, dict) else str(payload)
        lib.msight_emit_event(kind.encode("utf-8"), data_str.encode("utf-8"))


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
