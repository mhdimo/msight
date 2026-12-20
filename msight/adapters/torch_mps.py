"""Optional PyTorch MPS inference adapter for msight.

Instruments:
- `torch.mps.synchronize`: explicit host-GPU synchronization boundary ranges.
- Optional `torch.nn.Module` forward hooks recording operator names, input/output shapes & dtypes.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any

from ..inference import layer_scope, op_scope
from ..nvtx import range as msight_range

_INSTALLED = False


def install_torch_mps_adapter() -> bool:
    """Wrap `torch.mps.synchronize` with msight ranges. Returns False if PyTorch MPS is absent."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return False

    mps = getattr(torch, "mps", None)
    if mps is None or not hasattr(mps, "synchronize"):
        return False

    orig_sync = mps.synchronize

    @functools.wraps(orig_sync)
    def wrapped_sync() -> Any:
        with msight_range("torch.mps.synchronize", category="mps.sync"):
            return orig_sync()

    mps.synchronize = wrapped_sync
    _INSTALLED = True
    return True


def attach_torch_module_hooks(model: Any, max_layers: int = 128) -> list[Any]:
    """Attach forward pre/post hooks onto Linear & Transformer modules to emit shape-driven roofline metadata."""
    handles: list[Any] = []
    active_ctx: dict[int, Any] = {}
    layer_idx = [0]

    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if cls_name == "Linear":
            def _pre(m: Any, inp: tuple[Any, ...], _name: str = name) -> None:
                if not inp:
                    return
                x = inp[0]
                sh = getattr(x, "shape", None)
                w = getattr(m, "weight", None)
                if sh is not None and w is not None and len(sh) >= 2:
                    m_dim = 1
                    for d in sh[:-1]:
                        m_dim *= int(d)
                    k_dim = int(sh[-1])
                    n_dim = int(w.shape[0])
                    dt = str(getattr(w, "dtype", "float16")).replace("torch.", "")
                    ctx = op_scope(_name or "linear", op_type="gemm" if m_dim > 1 else "gemv", m=m_dim, n=n_dim, k=k_dim, act_dtype=dt, quant_format=dt)
                    ctx.__enter__()
                    active_ctx[id(m)] = ctx

            def _post(m: Any, _inp: Any, _out: Any) -> None:
                ctx = active_ctx.pop(id(m), None)
                if ctx is not None:
                    ctx.__exit__(None, None, None)

            handles.append(mod.register_forward_pre_hook(_pre))
            handles.append(mod.register_forward_hook(_post))
        elif "DecoderLayer" in cls_name or "TransformerBlock" in cls_name:
            if layer_idx[0] >= max_layers:
                continue
            li = layer_idx[0]
            layer_idx[0] += 1

            def _lpre(m: Any, _inp: Any, _li: int = li, _nm: str = name) -> None:
                ctx = layer_scope(_li, layer_type="transformer", name=_nm or f"layer.{_li}")
                ctx.__enter__()
                active_ctx[id(m)] = ctx

            def _lpost(m: Any, _inp: Any, _out: Any) -> None:
                ctx = active_ctx.pop(id(m), None)
                if ctx is not None:
                    ctx.__exit__(None, None, None)

            handles.append(mod.register_forward_pre_hook(_lpre))
            handles.append(mod.register_forward_hook(_lpost))
    return handles
