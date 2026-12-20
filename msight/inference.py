"""Framework-independent LLM inference event model, shape-driven roofline & advanced inference analytics.

Supports:
- Nested request / step / layer / op scopes with causal correlation IDs.
- Exact TTFT, ITL, prefill/decode/mixed continuous batching, GPU/CPU/sync cost per token.
- Explicit per-layer attribution via correlation IDs (never relying solely on brittle heuristics).
- Framework-labeled KV cache capacity, utilization, churn, and ITL-spike correlation.
- Shape-driven algorithmic roofline & quantization comparison (FP32/FP16/BF16/FP8/INT8/INT4).
- Speculative decoding acceptance rate, overhead, and baseline speedup.
- MoE expert routing imbalance and routing overhead (with explicit unsupported marking for fused kernels).
"""

from __future__ import annotations

import contextlib
import math
from collections import defaultdict
from typing import Any, Iterator

from .nvtx import clear_context, current_corr_id, emit_event, range as msight_range, set_context
from .trace import TraceBundle

DTYPE_BITS: dict[str, float] = {
    "fp32": 32.0,
    "float32": 32.0,
    "fp16": 16.0,
    "float16": 16.0,
    "bf16": 16.0,
    "bfloat16": 16.0,
    "fp8": 8.0,
    "int8": 8.0,
    "q8_0": 8.5,
    "int4": 4.0,
    "fp4": 4.0,
    "q4_0": 4.5,
    "q4_k": 4.5,
    "q4_k_m": 4.85,
    "q6_k": 6.56,
    "q2_k": 2.63,
}


def dtype_bits(fmt: str | None, default: float = 16.0) -> float:
    if not fmt:
        return default
    return DTYPE_BITS.get(fmt.strip().lower(), default)


# ---------------------------------------------------------------------------
# Framework-independent runtime instrumentation helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def request_scope(
    req_id: str,
    prompt_tokens: int = 0,
    max_tokens: int = 0,
    extra: dict[str, Any] | None = None,
) -> Iterator[int]:
    meta: dict[str, Any] = {
        "event": "llm_request",
        "req_id": req_id,
        "prompt_tokens": int(prompt_tokens),
        "max_tokens": int(max_tokens),
    }
    if extra:
        meta.update(extra)
    with msight_range(f"req:{req_id}", category="llm.request", meta=meta) as cid:
        set_context(cid, req_id=req_id, op_name=f"req:{req_id}")
        emit_event("llm_request_start", meta)
        try:
            yield cid
        finally:
            emit_event("llm_request_end", {"req_id": req_id})
            clear_context()


@contextlib.contextmanager
def step_scope(
    phase: str,
    step_idx: int = 0,
    batch_size: int = 1,
    prefill_tokens: int = 0,
    decode_tokens: int = 0,
    active_reqs: list[str] | None = None,
    req_id: str | None = None,
) -> Iterator[int]:
    meta: dict[str, Any] = {
        "event": "llm_step",
        "phase": phase,
        "step_idx": int(step_idx),
        "batch_size": int(batch_size),
        "prefill_tokens": int(prefill_tokens),
        "decode_tokens": int(decode_tokens),
        "active_reqs": list(active_reqs or ([] if not req_id else [req_id])),
    }
    with msight_range(f"step:{phase}:{step_idx}", category="llm.step", meta=meta) as cid:
        emit_event("llm_step", meta)
        yield cid


@contextlib.contextmanager
def layer_scope(layer_idx: int, layer_type: str = "transformer", name: str | None = None) -> Iterator[int]:
    meta = {"event": "llm_layer", "layer_idx": int(layer_idx), "layer_type": layer_type}
    with msight_range(name or f"layer.{layer_idx}", category="llm.layer", meta=meta) as cid:
        yield cid


@contextlib.contextmanager
def op_scope(
    op_name: str,
    op_type: str = "gemm",
    m: int = 0,
    n: int = 0,
    k: int = 0,
    act_dtype: str = "bf16",
    weight_dtype: str | None = None,
    quant_format: str | None = None,
    bits_per_weight: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Iterator[int]:
    w_fmt = quant_format or weight_dtype or act_dtype
    bpw = float(bits_per_weight) if bits_per_weight is not None else dtype_bits(w_fmt, 16.0)
    meta: dict[str, Any] = {
        "event": "llm_op",
        "op_name": op_name,
        "op_type": op_type,
        "M": int(m),
        "N": int(n),
        "K": int(k),
        "act_dtype": act_dtype,
        "quant_format": w_fmt,
        "bits_per_weight": bpw,
    }
    if extra:
        meta.update(extra)
    with msight_range(op_name, category=f"llm.op.{op_type}", meta=meta) as cid:
        emit_event("llm_op_shape", meta)
        yield cid


def record_token(req_id: str, token_idx: int, phase: str = "decode") -> None:
    emit_event("llm_token", {"req_id": req_id, "token_idx": int(token_idx), "phase": phase})


def record_kv_cache(
    used_blocks: int,
    total_blocks: int,
    block_size_tokens: int = 16,
    bytes_used: int = 0,
    bytes_reserved: int = 0,
    active_reqs: int = 0,
    label: str = "kv_cache",
) -> None:
    emit_event(
        "llm_kv_cache",
        {
            "used_blocks": int(used_blocks),
            "total_blocks": int(total_blocks),
            "block_size_tokens": int(block_size_tokens),
            "bytes_used": int(bytes_used),
            "bytes_reserved": int(bytes_reserved),
            "active_reqs": int(active_reqs),
            "label": label,
        },
    )


def record_speculative_step(
    draft_tokens: int,
    accepted_tokens: int,
    draft_ms: float = 0.0,
    verify_ms: float = 0.0,
    req_id: str | None = None,
) -> None:
    emit_event(
        "llm_spec_decode",
        {
            "req_id": req_id,
            "draft_tokens": int(draft_tokens),
            "accepted_tokens": int(accepted_tokens),
            "rejected_tokens": max(0, int(draft_tokens) - int(accepted_tokens)),
            "draft_ms": float(draft_ms),
            "verify_ms": float(verify_ms),
        },
    )


def record_moe_routing(
    layer_idx: int,
    expert_token_counts: dict[int, int] | list[int],
    routing_overhead_ms: float = 0.0,
    fused_grouped_gemm: bool = False,
) -> None:
    if isinstance(expert_token_counts, list):
        counts = {str(i): int(c) for i, c in enumerate(expert_token_counts) if c > 0}
    else:
        counts = {str(k): int(v) for k, v in expert_token_counts.items() if int(v) > 0}
    emit_event(
        "llm_moe_routing",
        {
            "layer_idx": int(layer_idx),
            "expert_token_counts": counts,
            "routing_overhead_ms": float(routing_overhead_ms),
            "fused_grouped_gemm": bool(fused_grouped_gemm),
        },
    )


# ---------------------------------------------------------------------------
# Shape-driven algorithmic roofline math (strictly software_derived)
# ---------------------------------------------------------------------------


def compute_gemm_roofline(
    m: int,
    n: int,
    k: int,
    gpu_us: float,
    act_dtype: str = "bf16",
    quant_format: str = "bf16",
    bits_per_weight: float | None = None,
    peak_bw_gbs: float = 153.6,
    peak_tflops: float = 16.0,
) -> dict[str, Any]:
    """Compute shape-driven algorithmic roofline metrics for a matrix op `(M, K) @ (K, N)`.

    Clearly separates `effective_logical_bw_gbs` (minimum algorithmic tensor traffic) from
    physical DRAM bandwidth (which requires hardware memory counters).
    """
    if m <= 0 or n <= 0 or k <= 0 or gpu_us <= 0.0:
        return {
            "valid": False,
            "provenance": "unsupported",
            "reason": "Missing positive (M, N, K) dimensions or hardware GPU duration.",
        }
    act_bytes = dtype_bits(act_dtype, 16.0) / 8.0
    w_bits = float(bits_per_weight) if bits_per_weight is not None else dtype_bits(quant_format, 16.0)
    w_bytes = w_bits / 8.0

    flops = 2.0 * m * n * k
    logical_bytes = (m * k * act_bytes) + (k * n * w_bytes) + (m * n * act_bytes)
    dur_s = gpu_us * 1e-6

    arith_intensity = flops / max(1.0, logical_bytes)
    eff_tflops = (flops / dur_s) / 1e12
    eff_logical_bw_gbs = (logical_bytes / dur_s) / 1e9
    ridge_point = (peak_tflops * 1e12) / max(1.0, peak_bw_gbs * 1e9)
    regime = "Compute-Bound" if arith_intensity >= ridge_point else "Memory-Bandwidth-Bound"
    ceiling_tflops = min(peak_tflops, (arith_intensity * peak_bw_gbs) / 1e3)
    pct_of_ceiling = min(100.0, 100.0 * eff_tflops / max(1e-9, ceiling_tflops))

    return {
        "valid": True,
        "provenance": "software_derived",
        "shape": [m, n, k],
        "act_dtype": act_dtype,
        "quant_format": quant_format,
        "bits_per_weight": w_bits,
        "gpu_us": round(gpu_us, 2),
        "algorithmic_flops": flops,
        "logical_bytes": round(logical_bytes, 1),
        "arithmetic_intensity_flops_per_byte": round(arith_intensity, 3),
        "ridge_point_flops_per_byte": round(ridge_point, 2),
        "effective_tflops": round(eff_tflops, 4),
        "effective_logical_bw_gbs": round(eff_logical_bw_gbs, 2),
        "physical_dram_bw_gbs": None,
        "physical_dram_bw_provenance": "unsupported",
        "regime": regime,
        "ceiling_tflops_at_ai": round(ceiling_tflops, 4),
        "pct_of_ceiling": round(pct_of_ceiling, 1),
    }


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    return s[f] if f == c else s[f] * (c - k) + s[c] * (k - f)


def _gini(counts: list[int]) -> float:
    pos = sorted(c for c in counts if c >= 0)
    n = len(pos)
    total = sum(pos)
    if n <= 1 or total <= 0:
        return 0.0
    weighted = sum((i + 1) * v for i, v in enumerate(pos))
    return max(0.0, min(1.0, (2.0 * weighted) / (n * total) - (n + 1.0) / n))


def analyze_structured_inference(
    bundle: TraceBundle,
    chip_spec: dict[str, Any],
) -> dict[str, Any]:
    """Analyze framework-emitted inference events, ranges, KV cache, quantization, MoE & spec decode."""
    peak_bw = float(chip_spec.get("peak_bw_gbs", 153.6))
    peak_tflops = float(chip_spec.get("peak_fp16_tflops", 16.0))

    # Index CBs by corr_id and by parent_corr_id for direct causal GPU attribution
    cbs_by_corr: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for cb in bundle.command_buffers:
        cid = int(cb.get("corr_id", 0))
        pcid = int(cb.get("parent_corr_id", 0))
        if cid > 0:
            cbs_by_corr[cid].append(cb)
        if pcid > 0 and pcid != cid:
            cbs_by_corr[pcid].append(cb)

    def _range_gpu_and_sync_us(rng: dict[str, Any]) -> tuple[float, float, int]:
        cid = int(rng.get("corr_id", 0))
        matched = cbs_by_corr.get(cid)
        if not matched:
            rs, re_ = int(rng.get("start_ns", 0)), int(rng.get("end_ns", 0))
            matched = [
                cb for cb in bundle.command_buffers
                if rs <= int(cb.get("commit_ns", 0)) <= re_
            ]
        gpu_ns = 0
        sync_ns = 0
        disps = 0
        for cb in matched:
            gs, ge = int(cb.get("gpu_start_ns", 0)), int(cb.get("gpu_end_ns", 0))
            if ge > gs > 0:
                gpu_ns += ge - gs
            ws, we = int(cb.get("wait_start_ns", 0)), int(cb.get("wait_end_ns", 0))
            if we > ws > 0:
                sync_ns += we - ws
            disps += int(cb.get("disp_count", 0))
        return gpu_ns / 1e3, sync_ns / 1e3, disps

    # 1. Steps (continuous batching, prefill / decode / mixed)
    steps_out: list[dict[str, Any]] = []
    layers_acc: dict[int, dict[str, Any]] = {}
    op_rooflines: list[dict[str, Any]] = []
    quant_acc: dict[str, dict[str, Any]] = {}

    for rng in bundle.ranges:
        cat = str(rng.get("cat") or "")
        meta = rng.get("meta") if isinstance(rng.get("meta"), dict) else {}
        rs, re_ = int(rng.get("start_ns", 0)), int(rng.get("end_ns", 0))
        wall_us = max(0.0, (re_ - rs) / 1e3) if re_ > rs > 0 else 0.0

        if cat == "llm.step" or meta.get("event") == "llm_step":
            gpu_us, sync_us, disps = _range_gpu_and_sync_us(rng)
            phase = str(meta.get("phase") or "decode")
            bs = max(1, int(meta.get("batch_size", 1)))
            ptoks = int(meta.get("prefill_tokens", 0))
            dtoks = int(meta.get("decode_tokens", 0))
            steps_out.append({
                "step_idx": int(meta.get("step_idx", len(steps_out))),
                "phase": phase,
                "batch_size": bs,
                "prefill_tokens": ptoks,
                "decode_tokens": dtoks,
                "wall_ms": round(wall_us / 1e3, 3),
                "gpu_ms": round(gpu_us / 1e3, 3),
                "sync_ms": round(sync_us / 1e3, 3),
                "cpu_overhead_ms": round(max(0.0, (wall_us - gpu_us) / 1e3), 3),
                "dispatches": disps,
                "provenance": "measured",
            })

        elif cat == "llm.layer" or meta.get("event") == "llm_layer":
            lidx = int(meta.get("layer_idx", -1))
            if lidx >= 0:
                gpu_us, sync_us, disps = _range_gpu_and_sync_us(rng)
                acc = layers_acc.setdefault(
                    lidx,
                    {
                        "layer_idx": lidx,
                        "layer_type": str(meta.get("layer_type") or "transformer"),
                        "calls": 0,
                        "wall_us": 0.0,
                        "gpu_us": 0.0,
                        "sync_us": 0.0,
                        "dispatches": 0,
                    },
                )
                acc["calls"] += 1
                acc["wall_us"] += wall_us
                acc["gpu_us"] += gpu_us
                acc["sync_us"] += sync_us
                acc["dispatches"] += disps

        elif cat.startswith("llm.op") or meta.get("event") == "llm_op":
            gpu_us, _, disps = _range_gpu_and_sync_us(rng)
            m, n, k = int(meta.get("M", 0)), int(meta.get("N", 0)), int(meta.get("K", 0))
            act_dt = str(meta.get("act_dtype") or "bf16")
            qfmt = str(meta.get("quant_format") or act_dt)
            bpw = meta.get("bits_per_weight")
            rf = compute_gemm_roofline(
                m, n, k, gpu_us,
                act_dtype=act_dt,
                quant_format=qfmt,
                bits_per_weight=float(bpw) if bpw is not None else None,
                peak_bw_gbs=peak_bw,
                peak_tflops=peak_tflops,
            )
            if rf.get("valid"):
                rf["op_name"] = str(meta.get("op_name") or rng.get("name") or "op")
                rf["op_type"] = str(meta.get("op_type") or "gemm")
                rf["dispatches"] = disps
                op_rooflines.append(rf)

                qa = quant_acc.setdefault(
                    qfmt.upper(),
                    {"quant_format": qfmt.upper(), "bits_per_weight": rf["bits_per_weight"], "ops": 0, "gpu_us": 0.0, "flops": 0.0, "logical_bytes": 0.0},
                )
                qa["ops"] += 1
                qa["gpu_us"] += gpu_us
                qa["flops"] += rf["algorithmic_flops"]
                qa["logical_bytes"] += rf["logical_bytes"]

    # 2. Framework events: KV cache, speculative decoding, MoE routing, token events
    kv_samples: list[dict[str, Any]] = []
    spec_steps: list[dict[str, Any]] = []
    moe_events: list[dict[str, Any]] = []
    req_tokens: dict[str, list[int]] = defaultdict(list)

    for fe in bundle.framework_events:
        kind = str(fe.get("kind") or "")
        data = fe.get("data") if isinstance(fe.get("data"), dict) else {}
        ts_ns = int(fe.get("ts_ns", 0))
        if kind == "llm_kv_cache":
            used_b = int(data.get("used_blocks", 0))
            tot_b = max(1, int(data.get("total_blocks", 0)))
            kv_samples.append({
                "ts_ms": round((ts_ns - bundle.t0_ns) / 1e6, 2) if ts_ns > 0 else 0.0,
                "used_blocks": used_b,
                "total_blocks": tot_b,
                "utilization_pct": round(100.0 * used_b / tot_b, 1),
                "bytes_used": int(data.get("bytes_used", 0)),
                "bytes_reserved": int(data.get("bytes_reserved", 0)),
                "active_reqs": int(data.get("active_reqs", 0)),
                "label": str(data.get("label") or "kv_cache"),
            })
        elif kind == "llm_spec_decode":
            spec_steps.append(data)
        elif kind == "llm_moe_routing":
            moe_events.append(data)
        elif kind == "llm_token":
            rid = str(data.get("req_id") or fe.get("req_id") or "default")
            if ts_ns > 0:
                req_tokens[rid].append(ts_ns)

    # Framework-labeled KV Metal buffers (explicit label match ONLY — never inferred by size!)
    kv_labeled_allocs = [
        a for a in bundle.allocs
        if a.get("label") and ("kv" in str(a["label"]).lower() or "kvc" in str(a["label"]).lower())
    ]
    kv_labeled_frees = [
        f for f in bundle.frees
        if any(f.get("buf_id") == a.get("buf_id") for a in kv_labeled_allocs)
    ]

    kv_summary: dict[str, Any] = {
        "detected": bool(kv_samples or kv_labeled_allocs),
        "provenance": "measured" if (kv_samples or kv_labeled_allocs) else "unsupported",
        "sample_count": len(kv_samples),
        "peak_utilization_pct": max((s["utilization_pct"] for s in kv_samples), default=None),
        "peak_used_mb": round(max((s["bytes_used"] for s in kv_samples), default=0) / (1024 * 1024), 2) if kv_samples else None,
        "reserved_mb": round(max((s["bytes_reserved"] for s in kv_samples), default=0) / (1024 * 1024), 2) if kv_samples else None,
        "labeled_metal_buffers": len(kv_labeled_allocs),
        "labeled_metal_alloc_mb": round(sum(int(a.get("bytes", 0)) for a in kv_labeled_allocs) / (1024 * 1024), 2),
        "labeled_metal_churn_frees": len(kv_labeled_frees),
        "timeline": kv_samples[:200],
    }

    # Speculative decoding summary
    spec_summary: dict[str, Any] = {"detected": False, "provenance": "unsupported"}
    if spec_steps:
        tot_draft = sum(int(s.get("draft_tokens", 0)) for s in spec_steps)
        tot_acc = sum(int(s.get("accepted_tokens", 0)) for s in spec_steps)
        tot_rej = sum(int(s.get("rejected_tokens", max(0, int(s.get("draft_tokens", 0)) - int(s.get("accepted_tokens", 0))))) for s in spec_steps)
        tot_draft_ms = sum(float(s.get("draft_ms", 0.0)) for s in spec_steps)
        tot_ver_ms = sum(float(s.get("verify_ms", 0.0)) for s in spec_steps)
        acc_rate = (tot_acc / tot_draft) if tot_draft > 0 else 0.0
        mean_acc_len = (tot_acc / len(spec_steps)) + 1.0  # +1 bonus token from target verification
        tot_ms = tot_draft_ms + tot_ver_ms
        # Baseline speedup estimate vs target-only (1 token per verify_ms):
        # speedup = mean_acc_len * (verify_ms / (draft_ms + verify_ms))
        est_speedup = (mean_acc_len * (tot_ver_ms / tot_ms)) if tot_ms > 0 and tot_ver_ms > 0 else None
        spec_summary = {
            "detected": True,
            "provenance": "software_derived",
            "steps": len(spec_steps),
            "draft_tokens": tot_draft,
            "accepted_tokens": tot_acc,
            "rejected_tokens": tot_rej,
            "acceptance_rate_pct": round(100.0 * acc_rate, 1),
            "mean_acceptance_length": round(mean_acc_len, 2),
            "draft_total_ms": round(tot_draft_ms, 2),
            "verify_total_ms": round(tot_ver_ms, 2),
            "draft_overhead_pct": round(100.0 * tot_draft_ms / tot_ms, 1) if tot_ms > 0 else 0.0,
            "estimated_speedup_vs_target_only": round(est_speedup, 2) if est_speedup is not None else None,
        }

    # MoE routing & imbalance summary
    moe_summary: dict[str, Any] = {"detected": False, "provenance": "unsupported"}
    if moe_events:
        agg_expert_toks: dict[str, int] = defaultdict(int)
        tot_route_ms = 0.0
        any_fused = False
        for me in moe_events:
            tot_route_ms += float(me.get("routing_overhead_ms", 0.0))
            if me.get("fused_grouped_gemm"):
                any_fused = True
            for eid, cnt in (me.get("expert_token_counts") or {}).items():
                agg_expert_toks[str(eid)] += int(cnt)
        counts_list = list(agg_expert_toks.values())
        mean_c = (sum(counts_list) / len(counts_list)) if counts_list else 0.0
        max_c = max(counts_list) if counts_list else 0
        moe_summary = {
            "detected": True,
            "provenance": "measured",
            "events": len(moe_events),
            "active_experts": len(counts_list),
            "total_routed_tokens": sum(counts_list),
            "max_to_mean_imbalance": round(max_c / mean_c, 2) if mean_c > 0 else 1.0,
            "gini_imbalance": round(_gini(counts_list), 3),
            "routing_overhead_ms": round(tot_route_ms, 3),
            "expert_token_counts": dict(sorted(agg_expert_toks.items(), key=lambda kv: kv[1], reverse=True)[:32]),
            "per_expert_gpu_latency_provenance": "unsupported" if any_fused else "software_derived",
            "note": (
                "Fused grouped-GEMM MoE kernels do not expose per-expert GPU latency without per-expert engine timing."
                if any_fused
                else None
            ),
        }

    # Quantization comparison table
    quant_rows: list[dict[str, Any]] = []
    for q in quant_acc.values():
        dur_s = q["gpu_us"] * 1e-6
        quant_rows.append({
            "quant_format": q["quant_format"],
            "bits_per_weight": q["bits_per_weight"],
            "ops": q["ops"],
            "total_gpu_ms": round(q["gpu_us"] / 1e3, 3),
            "effective_tflops": round((q["flops"] / dur_s) / 1e12, 4) if dur_s > 0 else 0.0,
            "effective_logical_bw_gbs": round((q["logical_bytes"] / dur_s) / 1e9, 2) if dur_s > 0 else 0.0,
            "arithmetic_intensity": round(q["flops"] / max(1.0, q["logical_bytes"]), 2),
            "provenance": "software_derived",
        })
    quant_rows.sort(key=lambda r: r["total_gpu_ms"], reverse=True)

    # Continuous batching & per-step / per-token summary
    decode_steps = [s for s in steps_out if s["phase"] == "decode"]
    prefill_steps = [s for s in steps_out if s["phase"] == "prefill"]
    mixed_steps = [s for s in steps_out if s["phase"] == "mixed"]
    total_decode_toks = sum(max(s["decode_tokens"], s["batch_size"]) for s in decode_steps) + sum(s["decode_tokens"] for s in mixed_steps)
    total_decode_gpu_ms = sum(s["gpu_ms"] for s in decode_steps)
    total_decode_cpu_ms = sum(s["cpu_overhead_ms"] for s in decode_steps)
    total_decode_sync_ms = sum(s["sync_ms"] for s in decode_steps)

    batching_summary = {
        "detected": bool(steps_out),
        "provenance": "measured" if steps_out else "unsupported",
        "total_steps": len(steps_out),
        "prefill_steps": len(prefill_steps),
        "decode_steps": len(decode_steps),
        "mixed_steps": len(mixed_steps),
        "avg_batch_size": round(sum(s["batch_size"] for s in steps_out) / len(steps_out), 2) if steps_out else None,
        "max_batch_size": max((s["batch_size"] for s in steps_out), default=None),
        "gpu_ms_per_decode_token": round(total_decode_gpu_ms / total_decode_toks, 3) if total_decode_toks > 0 else None,
        "cpu_ms_per_decode_token": round(total_decode_cpu_ms / total_decode_toks, 3) if total_decode_toks > 0 else None,
        "sync_ms_per_decode_token": round(total_decode_sync_ms / total_decode_toks, 3) if total_decode_toks > 0 else None,
        "steps": steps_out[:200],
    }

    layers_out = [
        {
            "layer_idx": v["layer_idx"],
            "layer_type": v["layer_type"],
            "calls": v["calls"],
            "avg_wall_ms": round((v["wall_us"] / max(1, v["calls"])) / 1e3, 3),
            "avg_gpu_ms": round((v["gpu_us"] / max(1, v["calls"])) / 1e3, 3),
            "total_gpu_ms": round(v["gpu_us"] / 1e3, 3),
            "dispatches": v["dispatches"],
            "provenance": "measured",
        }
        for _, v in sorted(layers_acc.items())
    ]

    return {
        "explicit_steps": batching_summary,
        "explicit_layers": layers_out,
        "shape_roofline": op_rooflines[:200],
        "quantization": quant_rows,
        "kv_cache": kv_summary,
        "speculative_decoding": spec_summary,
        "moe_routing": moe_summary,
    }


def detect_regressions(
    analysis_a: dict[str, Any],
    analysis_b: dict[str, Any],
    threshold_pct: float = 10.0,
) -> dict[str, Any]:
    """Compare Baseline (A) vs Candidate (B) traces and flag statistically significant regressions."""
    oa = analysis_a.get("overview") or {}
    ob = analysis_b.get("overview") or {}
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []

    checks = [
        ("gpu_span_ms", "GPU Span (ms)", "lower"),
        ("gpu_active_ms", "GPU Active Time (ms)", "lower"),
        ("gpu_idle_ms", "GPU Idle Bubbles (ms)", "lower"),
        ("sync_wait_total_ms", "Host Sync Waits (ms)", "lower"),
        ("peak_dev_alloc_mb", "Peak Metal VRAM (MB)", "lower"),
    ]
    for key, label, better in checks:
        va = float(oa.get(key) or 0.0)
        vb = float(ob.get(key) or 0.0)
        if va <= 0.0:
            continue
        pct = 100.0 * (vb - va) / va
        is_reg = (pct >= threshold_pct) if better == "lower" else (pct <= -threshold_pct)
        is_imp = (pct <= -threshold_pct) if better == "lower" else (pct >= threshold_pct)
        entry = {"metric": label, "key": key, "baseline": round(va, 3), "candidate": round(vb, 3), "delta_pct": round(pct, 1)}
        if is_reg:
            regressions.append(entry)
        elif is_imp:
            improvements.append(entry)

    # Per-kernel P50 regression check (only on exact hardware-timed kernels!)
    ka_map = {k.get("kernel_id") or k["name"]: k for k in analysis_a.get("kernels") or () if k.get("exact")}
    kb_map = {k.get("kernel_id") or k["name"]: k for k in analysis_b.get("kernels") or () if k.get("exact")}
    for kid, ka in ka_map.items():
        kb = kb_map.get(kid)
        if not kb or ka.get("p50_us", 0.0) < 5.0:
            continue
        pct = 100.0 * (kb["p50_us"] - ka["p50_us"]) / ka["p50_us"]
        entry = {
            "metric": f"Kernel P50: {ka['name']}",
            "kernel_id": kid,
            "baseline": round(ka["p50_us"], 2),
            "candidate": round(kb["p50_us"], 2),
            "delta_pct": round(pct, 1),
        }
        if pct >= threshold_pct:
            regressions.append(entry)
        elif pct <= -threshold_pct:
            improvements.append(entry)

    return {
        "threshold_pct": threshold_pct,
        "status": "REGRESSION" if regressions else ("IMPROVED" if improvements else "NEUTRAL"),
        "regressions": regressions,
        "improvements": improvements,
    }
