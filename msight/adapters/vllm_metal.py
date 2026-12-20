"""Optional vLLM Metal inference adapter for msight.

Instruments:
- `MetalModelRunner.execute_model`: prefill/decode/mixed phase, batch size, active requests,
  scheduled token counts, and KV cache block utilization.
- Transformer decoder layers (`layers` ModuleList): per-layer causal correlation ranges.
- Optional speculative decoding acceptance metrics when present in model runner output.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any

from ..inference import layer_scope, record_kv_cache, record_speculative_step, step_scope

_INSTALLED = False


def _extract_scheduler_meta(scheduler_output: Any) -> dict[str, Any]:
    prefill_toks = 0
    decode_toks = 0
    active_reqs: list[str] = []
    if scheduler_output is None:
        return {"phase": "decode", "batch_size": 1, "prefill_tokens": 0, "decode_tokens": 1, "active_reqs": []}

    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or []
    cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)
    num_sched = getattr(scheduler_output, "num_scheduled_tokens", None) or {}

    for r in new_reqs:
        rid = str(getattr(r, "req_id", ""))
        if rid:
            active_reqs.append(rid)
        prefill_toks += int(num_sched.get(rid, len(getattr(r, "prompt_token_ids", ()) or ())))

    if cached_reqs is not None:
        req_ids = getattr(cached_reqs, "req_ids", None) or (cached_reqs if isinstance(cached_reqs, (list, tuple)) else [])
        for item in req_ids:
            rid = str(getattr(item, "req_id", item))
            if rid and rid not in active_reqs:
                active_reqs.append(rid)
            toks = int(num_sched.get(rid, 1))
            if toks > 1:
                prefill_toks += toks
            else:
                decode_toks += toks

    total_toks = int(getattr(scheduler_output, "total_num_scheduled_tokens", prefill_toks + decode_toks) or 0)
    if prefill_toks == 0 and decode_toks == 0 and total_toks > 0:
        if total_toks > max(1, len(active_reqs)):
            prefill_toks = total_toks
        else:
            decode_toks = total_toks

    if prefill_toks > 0 and decode_toks > 0:
        phase = "mixed"
    elif prefill_toks > 0:
        phase = "prefill"
    else:
        phase = "decode"

    batch_size = max(1, len(active_reqs) or len(num_sched))
    return {
        "phase": phase,
        "batch_size": batch_size,
        "prefill_tokens": prefill_toks,
        "decode_tokens": decode_toks,
        "active_reqs": active_reqs[:16],
    }


def install_vllm_metal_adapter() -> bool:
    """Monkey-patch vLLM Metal ModelRunner with low-overhead msight scopes.

    Returns True if installed, False if `vllm_metal` is not available.
    """
    global _INSTALLED
    if _INSTALLED:
        return True

    try:
        mr_mod = importlib.import_module("vllm_metal.v1.model_runner")
    except Exception:
        return False

    runner_cls = getattr(mr_mod, "MetalModelRunner", None)
    if runner_cls is None or not hasattr(runner_cls, "execute_model"):
        return False

    orig_exec = runner_cls.execute_model
    step_counter = [0]

    @functools.wraps(orig_exec)
    def wrapped_execute_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        meta = _extract_scheduler_meta(scheduler_output)
        idx = step_counter[0]
        step_counter[0] += 1

        # Optional KV-cache telemetry if cache policy exposes block counts
        cp = getattr(self, "_cache_policy", None)
        if cp is not None:
            tot = int(getattr(cp, "num_gpu_blocks", 0) or 0)
            used = int(getattr(cp, "num_used_blocks", 0) or 0)
            if tot > 0:
                record_kv_cache(used_blocks=used, total_blocks=tot, active_reqs=meta["batch_size"], label="vllm_metal_kv")

        with step_scope(
            phase=meta["phase"],
            step_idx=idx,
            batch_size=meta["batch_size"],
            prefill_tokens=meta["prefill_tokens"],
            decode_tokens=meta["decode_tokens"],
            active_reqs=meta["active_reqs"],
        ):
            out = orig_exec(self, scheduler_output, *args, **kwargs)

        # Optional speculative decode acceptance metrics if present
        num_draft = getattr(out, "num_draft_tokens", None)
        num_acc = getattr(out, "num_accepted_tokens", None)
        if isinstance(num_draft, int) and isinstance(num_acc, int) and num_draft > 0:
            record_speculative_step(draft_tokens=num_draft, accepted_tokens=num_acc)
        return out

    runner_cls.execute_model = wrapped_execute_model
    _INSTALLED = True
    return True


def wrap_transformer_layers(layers: Any, layer_type: str = "transformer") -> int:
    """Wrap a sequence of nn.Module / MLX layers with explicit `layer_scope(idx)` hooks."""
    wrapped = 0
    for idx, layer in enumerate(layers):
        orig_call = getattr(layer, "__call__", None)
        if orig_call is None or getattr(layer, "_msight_layer_wrapped", False):
            continue

        def _make_wrapper(fn: Any, i: int) -> Any:
            @functools.wraps(fn)
            def _call(*args: Any, **kwargs: Any) -> Any:
                with layer_scope(i, layer_type=layer_type):
                    return fn(*args, **kwargs)
            return _call

        layer.__call__ = _make_wrapper(orig_call, idx)
        layer._msight_layer_wrapped = True
        wrapped += 1
    return wrapped
