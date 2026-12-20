"""Optional MLX inference adapter for msight.

Instruments:
- `mlx.core.eval` / `mlx.core.async_eval`: lazy graph evaluation boundaries, tensor shapes & dtypes.
- Optional `mlx.nn.Module` layer wrapping via `wrap_mlx_layers`.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any

from ..inference import layer_scope
from ..nvtx import emit_event, range as msight_range

_INSTALLED = False


def _summarize_mlx_args(args: tuple[Any, ...]) -> dict[str, Any]:
    shapes: list[list[int]] = []
    dtypes: list[str] = []
    total_elems = 0
    for a in args[:8]:
        sh = getattr(a, "shape", None)
        dt = getattr(a, "dtype", None)
        if sh is not None:
            slist = [int(x) for x in sh]
            shapes.append(slist)
            prod = 1
            for x in slist:
                prod *= x
            total_elems += prod
        if dt is not None:
            dtypes.append(str(dt))
    return {"array_count": len(args), "shapes": shapes, "dtypes": dtypes[:8], "total_elems": total_elems}


def install_mlx_adapter() -> bool:
    """Wrap `mlx.core.eval` and `mlx.core.async_eval` with msight ranges and tensor shape metadata."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        mx = importlib.import_module("mlx.core")
    except Exception:
        return False

    orig_eval = getattr(mx, "eval", None)
    if callable(orig_eval):
        @functools.wraps(orig_eval)
        def wrapped_eval(*args: Any, **kwargs: Any) -> Any:
            meta = _summarize_mlx_args(args)
            with msight_range("mlx.eval", category="mlx.eval", meta=meta):
                return orig_eval(*args, **kwargs)
        mx.eval = wrapped_eval

    orig_async = getattr(mx, "async_eval", None)
    if callable(orig_async):
        @functools.wraps(orig_async)
        def wrapped_async_eval(*args: Any, **kwargs: Any) -> Any:
            meta = _summarize_mlx_args(args)
            emit_event("mlx_async_eval", meta)
            return orig_async(*args, **kwargs)
        mx.async_eval = wrapped_async_eval

    _INSTALLED = True
    return True


def wrap_mlx_layers(layers: Any, layer_type: str = "mlx_layer") -> int:
    wrapped = 0
    for idx, layer in enumerate(layers):
        if getattr(layer, "_msight_layer_wrapped", False):
            continue
        cls_call = getattr(layer, "__call__", None)
        if not callable(cls_call):
            continue

        def _make(fn: Any, i: int) -> Any:
            @functools.wraps(fn)
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                with layer_scope(i, layer_type=layer_type):
                    return fn(*args, **kwargs)
            return _wrapped

        layer.__call__ = _make(cls_call, idx)
        layer._msight_layer_wrapped = True
        wrapped += 1
    return wrapped
