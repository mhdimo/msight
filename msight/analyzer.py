"""Nsight-style Metal GPU performance analysis, bubble-stack correlation, VRAM, telemetry, and diff engine."""

from __future__ import annotations

import bisect
import math
import re
from collections import Counter, defaultdict
from typing import Any

from .inference import analyze_structured_inference, detect_regressions
from .shader_static import analyze_msl_source as _analyze_msl_source
from .trace import TraceBundle

CATEGORY_COLORS: dict[str, str] = {
    "GEMM / Linear": "#64d2ff",
    "Quantized MatMul": "#30d158",
    "MoE / Experts": "#ff6b35",
    "Attention / KV": "#bf5af2",
    "Norm (RMS/Layer)": "#ffd60a",
    "RoPE / PosEmb": "#ff375f",
    "Activation": "#5ac8fa",
    "Softmax / Sample": "#ff9f0a",
    "Reduction": "#66d4cf",
    "Memory / Copy": "#ff453a",
    "Quant / Cast": "#a8e05f",
    "Elementwise": "#8e8e93",
    "Blit / DMA": "#ff6961",
    "Other / RNG": "#636366",
}

# Published Apple Silicon unified memory bandwidth (GB/s) & FP16 compute (TFLOPS)
APPLE_SILICON_SPECS: list[tuple[str, float, float]] = [
    ("M5 Ultra", 1228.0, 120.0),
    ("M5 Max", 614.0, 60.0),
    ("M5 Pro", 307.0, 30.0),
    ("M5", 153.6, 16.0),
    ("M4 Ultra", 819.0, 64.0),
    ("M4 Max", 546.0, 32.0),
    ("M4 Pro", 273.0, 18.0),
    ("M4", 120.0, 9.2),
    ("M3 Ultra", 800.0, 54.0),
    ("M3 Max", 400.0, 28.0),
    ("M3 Pro", 150.0, 13.0),
    ("M3", 100.0, 7.1),
    ("M2 Ultra", 800.0, 27.2),
    ("M2 Max", 400.0, 13.6),
    ("M2 Pro", 200.0, 6.8),
    ("M2", 100.0, 3.6),
    ("M1 Ultra", 800.0, 21.0),
    ("M1 Max", 400.0, 10.4),
    ("M1 Pro", 200.0, 5.2),
    ("M1", 68.25, 2.6),
]


def detect_chip_spec(device_name: str) -> dict[str, Any]:
    name = device_name or ""
    for model, bw, tflops in APPLE_SILICON_SPECS:
        if model.lower() in name.lower():
            return {"chip": f"Apple {model}", "peak_bw_gbs": bw, "peak_fp16_tflops": tflops}
    return {"chip": name or "Apple Silicon", "peak_bw_gbs": 150.0, "peak_fp16_tflops": 12.0}


_CATEGORY_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "MoE / Experts",
        re.compile(
            r"(gather_?qmm|gather_?mm|segmented_?mm|moe_|switch_?linear|expert_?gemm|router|top_?k_?gat|grouped_?gemm|grouped_?mm)",
            re.I,
        ),
    ),
    (
        "Attention / KV",
        re.compile(
            r"(paged_?att|flash_?att|sdpa|attention|reshape_and_cache|copy_blocks|swap_blocks|kv_?cache|cache_?update|mla_)",
            re.I,
        ),
    ),
    (
        "Quantized MatMul",
        re.compile(
            r"(qmm|qmv|quantized_?matmul|affine_?q|fp4_?gemm|mxfp|nvfp|int4_?gemm|q4_|q8_|dequant_?mm|mul_mv_q|mul_mm_q)",
            re.I,
        ),
    ),
    (
        "GEMM / Linear",
        re.compile(
            r"(steel_?gemm|gemm|gemv|matmul|na_?gemm|nax_|mul_mv|mul_mm|linear|bmm|sgemm|hgemm|bf16_?mm|mtl4_ml_network)",
            re.I,
        ),
    ),
    (
        "Norm (RMS/Layer)",
        re.compile(r"(rms_?norm|layer_?norm|group_?norm|rmsnorm|layernorm|^rms(?:float|bfloat|half|vjp|_))", re.I),
    ),
    (
        "RoPE / PosEmb",
        re.compile(r"(rope|rotary|pos_?emb)", re.I),
    ),
    (
        "Softmax / Sample",
        re.compile(r"(softmax|logsumexp|topk|topp|argmax|argmin|multinomial|categorical|sample|gumbel)", re.I),
    ),
    (
        "Activation",
        re.compile(r"(silu|gelu|swiglu|geglu|relu|sigmoid|tanh|softplus|mish|elu)", re.I),
    ),
    (
        "Reduction",
        re.compile(r"(reduce|all_?reduce|col_?reduce|row_?reduce|scan|cumsum|cumprod)", re.I),
    ),
    (
        "Quant / Cast",
        re.compile(r"(quantize|dequant|cast|astype|convert|pack_?bits|unpack)", re.I),
    ),
    (
        "Memory / Copy",
        re.compile(
            r"(copy|transpose|permute|concat|cat_|slice|gather|scatter|take|put|pad|reshape|contiguous|stride|index|arange|fill|broadcast|repeat|tile|split|chunk|embedding)",
            re.I,
        ),
    ),
    (
        "Elementwise",
        re.compile(
            r"(add|sub|mul|div|fma|pow|exp|log|sqrt|rsqrt|sin|cos|minimum|maximum|clip|clamp|where|equal|less|greater|erf|abs|neg|square|reciprocal|binary|unary|ternary)",
            re.I,
        ),
    ),
]


def classify_kernel(name: str, kind: str = "compute") -> str:
    if kind == "blit":
        return "Blit / DMA"
    if not name:
        return "Other / RNG"
    for cat, pat in _CATEGORY_RULES:
        if pat.search(name):
            return cat
    return "Other / RNG"


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    valid = sorted((s, e) for s, e in intervals if e > s > 0)
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _ts_in_intervals(ts: int, starts: list[int], intervals: list[tuple[int, int]]) -> int:
    """Return index of interval containing ts, or -1."""
    if not intervals:
        return -1
    idx = bisect.bisect_right(starts, ts) - 1
    if idx >= 0 and intervals[idx][0] <= ts <= intervals[idx][1]:
        return idx
    return -1


VALID_PROVENANCES: frozenset[str] = frozenset({
    "hardware",
    "measured",
    "compiler",
    "apple_tooling",
    "software_derived",
    "static_analysis",
    "estimated",
    "unsupported",
})


def _metric(
    value: Any,
    unit: str,
    provenance: str,
    scope: str = "dispatch",
    confidence: str = "high",
    note: str | None = None,
    perturbation: str = "none",
) -> dict[str, Any]:
    """Normalized metric envelope enforcing explicit provenance, unit, scope, confidence & perturbation."""
    if provenance not in VALID_PROVENANCES:
        raise ValueError(f"Invalid metric provenance: {provenance}")
    out: dict[str, Any] = {
        "value": value,
        "unit": unit,
        "provenance": provenance,
        "scope": scope,
        "confidence": confidence,
        "perturbation": perturbation,
    }
    if note:
        out["note"] = note
    return out


def analyze_trace(bundle: TraceBundle, bubble_threshold_us: float = 20.0) -> dict[str, Any]:
    """Compute full Nsight Systems + Nsight Compute metrics, bubble stacks, VRAM, and telemetry."""
    t0 = bundle.t0_ns
    t_end = bundle.t_end_ns
    wall_ns = max(0, t_end - t0)

    cb_gpu_intervals: list[tuple[int, int]] = []
    cb_valid: list[dict[str, Any]] = []
    mtl4_cb_count = 0
    for cb in bundle.command_buffers:
        if cb.get("mtl4"):
            mtl4_cb_count += 1
        gs, ge = int(cb.get("gpu_start_ns", 0)), int(cb.get("gpu_end_ns", 0))
        if ge > gs > 0:
            cb_gpu_intervals.append((gs, ge))
            cb_valid.append(cb)

    merged_gpu = _merge_intervals(cb_gpu_intervals)
    gpu_active_ns = sum(e - s for s, e in merged_gpu)

    gpu_window_start_ns = merged_gpu[0][0] if merged_gpu else t0
    gpu_window_end_ns = merged_gpu[-1][1] if merged_gpu else t_end
    gpu_span_ns = max(0, gpu_window_end_ns - gpu_window_start_ns)
    gpu_idle_ns = max(0, gpu_span_ns - gpu_active_ns)

    gpu_util_span_pct = (100.0 * gpu_active_ns / gpu_span_ns) if gpu_span_ns > 0 else 0.0
    gpu_util_wall_pct = (100.0 * gpu_active_ns / wall_ns) if wall_ns > 0 else 0.0

    # Compute GPU idle bubbles between merged active intervals
    cb_by_gpu_start = sorted(cb_valid, key=lambda c: int(c.get("gpu_start_ns", 0)))
    bubbles_raw: list[dict[str, Any]] = []
    idle_intervals_ns: list[tuple[int, int]] = []
    cpu_starved_ns = 0
    driver_gap_ns = 0
    threshold_ns = int(bubble_threshold_us * 1000)

    cb_idx = 0
    for i in range(len(merged_gpu) - 1):
        gap_s = merged_gpu[i][1]
        gap_e = merged_gpu[i + 1][0]
        gap_ns = gap_e - gap_s
        if gap_ns <= 0:
            continue

        while cb_idx < len(cb_by_gpu_start) and int(cb_by_gpu_start[cb_idx].get("gpu_start_ns", 0)) < gap_e:
            cb_idx += 1
        next_cb = cb_by_gpu_start[cb_idx] if cb_idx < len(cb_by_gpu_start) else None
        prev_cb = cb_by_gpu_start[cb_idx - 1] if cb_idx > 0 else None

        next_commit = int(next_cb.get("commit_ns", 0)) if next_cb else 0
        if next_commit > gap_s:
            cause = "cpu_starved"
            cpu_delay_ns = min(gap_ns, next_commit - gap_s)
            cpu_starved_ns += cpu_delay_ns
            driver_gap_ns += max(0, gap_ns - cpu_delay_ns)
        else:
            cause = "driver_queue"
            cpu_delay_ns = 0
            driver_gap_ns += gap_ns

        if gap_ns >= threshold_ns:
            idle_intervals_ns.append((gap_s, gap_e))
            bubbles_raw.append({
                "start_ns": gap_s,
                "end_ns": gap_e,
                "start_ms": (gap_s - t0) / 1e6,
                "end_ms": (gap_e - t0) / 1e6,
                "dur_us": gap_ns / 1e3,
                "cause": cause,
                "cpu_delay_us": cpu_delay_ns / 1e3,
                "prev_cb_id": prev_cb.get("id") if prev_cb else None,
                "next_cb_id": next_cb.get("id") if next_cb else None,
                "next_native_stack": next_cb.get("native_stack") if next_cb else None,
                "prev_wait_us": (
                    (int(prev_cb.get("wait_end_ns", 0)) - int(prev_cb.get("wait_start_ns", 0))) / 1e3
                    if prev_cb and prev_cb.get("wait_end_ns", 0) > prev_cb.get("wait_start_ns", 0)
                    else 0.0
                ),
                "py_stacks": [],
                "native_stacks": [],
            })

    # Correlate Python & Native CPU call-stack samples against GPU idle bubbles!
    idle_starts = [s for s, _ in idle_intervals_ns]
    active_starts = [s for s, _ in merged_gpu]

    bubble_leaf_counts: Counter[str] = Counter()
    bubble_incl_counts: Counter[str] = Counter()
    all_leaf_counts: Counter[str] = Counter()
    all_incl_counts: Counter[str] = Counter()
    bubble_stack_samples = 0
    active_stack_samples = 0
    total_stack_samples = 0

    for s in bundle.pystacks:
        ts = int(s.get("ts_ns", 0))
        frames = s.get("frames") or []
        if not frames or ts <= 0:
            continue
        total_stack_samples += 1
        leaf = frames[0]
        all_leaf_counts[leaf] += 1
        for f in set(frames):
            all_incl_counts[f] += 1

        b_idx = _ts_in_intervals(ts, idle_starts, idle_intervals_ns)
        if b_idx >= 0:
            bubble_stack_samples += 1
            bubble_leaf_counts[leaf] += 1
            for f in set(frames):
                bubble_incl_counts[f] += 1
            if len(bubbles_raw[b_idx]["py_stacks"]) < 8:
                bubbles_raw[b_idx]["py_stacks"].append(frames[:8])
        elif _ts_in_intervals(ts, active_starts, merged_gpu) >= 0:
            active_stack_samples += 1

    # Continuous native CPU stacks (SIGPROF on-CPU + Mach wall-clock on-CPU & off-CPU blocked stacks)
    nat_bubble_leaf_counts: Counter[str] = Counter()
    nat_bubble_incl_counts: Counter[str] = Counter()
    nat_all_leaf_counts: Counter[str] = Counter()
    nat_all_incl_counts: Counter[str] = Counter()
    off_cpu_leaf_counts: Counter[str] = Counter()
    off_cpu_incl_counts: Counter[str] = Counter()
    thread_state_acc: dict[tuple[int, int], dict[str, Any]] = {}
    nat_bubble_samples = 0
    nat_active_samples = 0
    nat_total_samples = 0
    off_cpu_total_samples = 0

    for s in bundle.natstacks:
        ts = int(s.get("ts_ns", 0))
        frames = s.get("frames") or []
        if not frames or ts <= 0:
            continue
        skind = str(s.get("sample_kind") or "sigprof")
        tstate = str(s.get("thread_state") or "running")
        pid_s = int(s.get("pid", 0))
        tid_s = int(s.get("tid", 0))
        if skind.startswith("wall_"):
            trec = thread_state_acc.setdefault(
                (pid_s, tid_s),
                {"pid": pid_s, "tid": tid_s, "samples": 0, "running": 0, "waiting": 0, "cpu_pct_sum": 0.0},
            )
            trec["samples"] += 1
            if tstate == "running":
                trec["running"] += 1
            else:
                trec["waiting"] += 1
            trec["cpu_pct_sum"] += float(s.get("cpu_pct", 0.0))

        leaf = frames[0]
        if skind == "wall_off_cpu":
            off_cpu_total_samples += 1
            off_cpu_leaf_counts[leaf] += 1
            for f in set(frames):
                off_cpu_incl_counts[f] += 1

        nat_total_samples += 1
        nat_all_leaf_counts[leaf] += 1
        for f in set(frames):
            nat_all_incl_counts[f] += 1

        b_idx = _ts_in_intervals(ts, idle_starts, idle_intervals_ns)
        if b_idx >= 0:
            nat_bubble_samples += 1
            nat_bubble_leaf_counts[leaf] += 1
            for f in set(frames):
                nat_bubble_incl_counts[f] += 1
            if len(bubbles_raw[b_idx]["native_stacks"]) < 8:
                bubbles_raw[b_idx]["native_stacks"].append(frames[:8])
        elif _ts_in_intervals(ts, active_starts, merged_gpu) >= 0:
            nat_active_samples += 1

    # Also include native commit-callsite stacks captured after CPU-starved gaps
    native_bubble_counts: Counter[str] = Counter()
    for b in bubbles_raw:
        ns = b.get("next_native_stack")
        if ns:
            native_bubble_counts[ns[0]] += 1

    def _format_hotspots(leaf_c: Counter[str], incl_c: Counter[str], denom: int, limit: int = 20) -> list[dict[str, Any]]:
        if denom <= 0:
            return []
        rows = []
        for fn, cnt in leaf_c.most_common(limit):
            rows.append({
                "frame": fn,
                "self_samples": cnt,
                "self_pct": 100.0 * cnt / denom,
                "incl_samples": incl_c.get(fn, cnt),
                "incl_pct": 100.0 * incl_c.get(fn, cnt) / denom,
            })
        return rows

    bubble_hotspots = _format_hotspots(bubble_leaf_counts, bubble_incl_counts, bubble_stack_samples, limit=20)
    cpu_hotspots = _format_hotspots(all_leaf_counts, all_incl_counts, total_stack_samples, limit=20)
    native_bubble_hotspots = _format_hotspots(nat_bubble_leaf_counts, nat_bubble_incl_counts, nat_bubble_samples, limit=20)
    native_cpu_hotspots = _format_hotspots(nat_all_leaf_counts, nat_all_incl_counts, nat_total_samples, limit=20)
    off_cpu_hotspots = _format_hotspots(off_cpu_leaf_counts, off_cpu_incl_counts, off_cpu_total_samples, limit=20)
    thread_summary = sorted(
        [
            {
                "pid": r["pid"],
                "tid": r["tid"],
                "samples": r["samples"],
                "on_cpu_pct": round(100.0 * r["running"] / max(1, r["samples"]), 1),
                "off_cpu_pct": round(100.0 * r["waiting"] / max(1, r["samples"]), 1),
                "avg_mach_cpu_pct": round(r["cpu_pct_sum"] / max(1, r["samples"]), 1),
            }
            for r in thread_state_acc.values()
        ],
        key=lambda x: x["samples"],
        reverse=True,
    )[:32]
    native_hotspots = [
        {"frame": fn, "count": cnt, "pct": 100.0 * cnt / max(1, sum(native_bubble_counts.values()))}
        for fn, cnt in native_bubble_counts.most_common(15)
    ]

    # Sort bubbles largest first, strip internal ns keys for clean output
    bubbles = []
    for b in sorted(bubbles_raw, key=lambda x: x["dur_us"], reverse=True):
        bubbles.append({
            "start_ms": b["start_ms"],
            "end_ms": b["end_ms"],
            "dur_us": b["dur_us"],
            "cause": b["cause"],
            "cpu_delay_us": b["cpu_delay_us"],
            "prev_cb_id": b["prev_cb_id"],
            "next_cb_id": b["next_cb_id"],
            "prev_wait_us": b["prev_wait_us"],
            "py_stacks": b["py_stacks"][:4],
            "native_stacks": b["native_stacks"][:4],
            "native_stack": b["next_native_stack"],
        })
    bubble_durs = sorted(b["dur_us"] for b in bubbles)

    # Command buffer stats & CPU sync waits
    cb_durs_us: list[float] = []
    queue_lat_us: list[float] = []
    commit_to_sched_us: list[float] = []
    sched_to_gpu_us: list[float] = []
    encode_durs_us: list[float] = []
    wait_durs_us: list[float] = []
    disps_per_cb: list[int] = []
    total_wait_ns = 0
    sync_cb_count = 0
    cb_error_count = 0
    cb_log_count = 0

    for cb in bundle.command_buffers:
        gs, ge = int(cb.get("gpu_start_ns", 0)), int(cb.get("gpu_end_ns", 0))
        cs, cm = int(cb.get("created_ns", 0)), int(cb.get("commit_ns", 0))
        sc = int(cb.get("scheduled_ns", 0))
        ws, we = int(cb.get("wait_start_ns", 0)), int(cb.get("wait_end_ns", 0))
        if cb.get("error") or int(cb.get("status", 4)) == 5:
            cb_error_count += 1
        cb_log_count += int(cb.get("log_count", 0))
        if ge > gs > 0:
            cb_durs_us.append((ge - gs) / 1e3)
            if cm > 0 and gs >= cm:
                queue_lat_us.append((gs - cm) / 1e3)
            if sc > 0 and cm > 0 and sc >= cm:
                commit_to_sched_us.append((sc - cm) / 1e3)
            if sc > 0 and gs >= sc:
                sched_to_gpu_us.append((gs - sc) / 1e3)
        if cm > cs > 0:
            encode_durs_us.append((cm - cs) / 1e3)
        if we > ws > 0:
            total_wait_ns += we - ws
            wait_durs_us.append((we - ws) / 1e3)
            sync_cb_count += 1
        disps_per_cb.append(int(cb.get("disp_count", 0)))

    cb_durs_us.sort()
    queue_lat_us.sort()
    commit_to_sched_us.sort()
    sched_to_gpu_us.sort()
    encode_durs_us.sort()
    wait_durs_us.sort()

    # Per-kernel & per-category breakdown (Nsight Compute view)
    kernel_stats: dict[str, dict[str, Any]] = {}
    cat_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"gpu_us": 0.0, "calls": 0, "exact_calls": 0, "bytes": 0, "color": "#64748b"}
    )

    total_dispatches = 0
    exact_timed_dispatches = 0
    micro_kernels_lt20us = 0
    tiny_thread_dispatches = 0
    low_simd_dispatches = 0
    total_blit_ops = 0
    total_blit_bytes = 0
    total_blit_gpu_us = 0.0
    total_enc_gpu_us = 0.0

    for enc in bundle.encoders:
        kind = enc.get("kind", "compute")
        egs, ege = int(enc.get("gpu_start_ns", 0)), int(enc.get("gpu_end_ns", 0))
        enc_dur_us = (ege - egs) / 1e3 if ege > egs > 0 else 0.0
        total_enc_gpu_us += enc_dur_us

        if kind == "blit":
            blits = enc.get("blits") or []
            b_bytes = sum(int(b.get("bytes", 0)) for b in blits)
            total_blit_ops += len(blits) if blits else 1
            total_blit_bytes += b_bytes
            total_blit_gpu_us += enc_dur_us
            cs = cat_stats["Blit / DMA"]
            cs["gpu_us"] += enc_dur_us
            cs["calls"] += len(blits) if blits else 1
            cs["exact_calls"] += 1 if enc_dur_us > 0 else 0
            cs["bytes"] += b_bytes
            cs["color"] = CATEGORY_COLORS["Blit / DMA"]
            continue

        dispatches = enc.get("dispatches") or []
        n_disp = len(dispatches)
        if n_disp == 0:
            continue

        is_exact = (
            (n_disp == 1)
            and (enc_dur_us > 0)
            and not enc.get("estimated_gpu_time", False)
            and enc.get("timing_scope") not in ("unsupported_unmeasured", "unmeasured", "cb_bounded_single_encoder")
        )
        enc_unmeasured = (enc_dur_us <= 0) or (enc.get("timing_scope") in ("unsupported_unmeasured", "unmeasured"))
        enc_perturbation = str(enc.get("perturbation") or ("encoder_split_serial" if enc.get("split") else "none"))
        per_disp_us = (enc_dur_us / n_disp) if (n_disp > 0 and not enc_unmeasured) else 0.0

        for d in dispatches:
            total_dispatches += 1
            if is_exact:
                exact_timed_dispatches += 1
                if per_disp_us < 20.0:
                    micro_kernels_lt20us += 1

            kname = str(d.get("k") or "unknown_kernel")
            # Deterministic kernel identity: distinct pipeline configurations / function constants stay separate
            kkey = str(d.get("kernel_id") or kname)
            fn_const_hash = d.get("fn_const_hash")
            persistent_tg_hint = int(d.get("persistent_tg_hint", 0))
            cat = classify_kernel(kname, "compute")
            threads = int(d.get("threads", 0))
            tg = d.get("tg") or [1, 1, 1]
            tg_size = max(1, int(tg[0]) * int(tg[1]) * int(tg[2]))
            simd = max(1, int(d.get("simd", 32)))
            max_tg = max(1, int(d.get("max_tg", 1024)))
            bound_bytes = int(d.get("bytes", 0))
            tg_mem = int(d.get("tg_mem", 0))
            texs = int(d.get("texs", 0))
            samplers = int(d.get("samplers", 0))
            arg_cnt = int(d.get("args", 0))
            is_indirect = bool(d.get("indirect", False))
            is_icb = bool(d.get("icb", False))

            if threads > 0 and threads < simd:
                tiny_thread_dispatches += 1
            simd_groups = math.ceil(tg_size / simd)
            simd_eff = min(1.0, tg_size / (simd_groups * simd))
            if threads > 0 and threads < simd:
                simd_eff = threads / simd
            if simd_eff < 0.5:
                low_simd_dispatches += 1

            ks = kernel_stats.get(kkey)
            if ks is None:
                ks = {
                    "kernel_id": kkey,
                    "name": kname,
                    "fn_const_hash": fn_const_hash,
                    "persistent_tg_hint": persistent_tg_hint,
                    "category": cat,
                    "color": CATEGORY_COLORS.get(cat, "#64748b"),
                    "calls": 0,
                    "exact_calls": 0,
                    "timed_calls": 0,
                    "total_gpu_us": 0.0,
                    "durs_us": [],
                    "perturbations": set(),
                    "total_threads_sum": 0,
                    "tg_size_sum": 0,
                    "simd_eff_sum": 0.0,
                    "bound_bytes_sum": 0,
                    "tg_mem_max": 0,
                    "texs_max": 0,
                    "samplers_max": 0,
                    "args_max": 0,
                    "indirect_calls": 0,
                    "icb_calls": 0,
                    "simd_width": simd,
                    "max_tg": max_tg,
                    "sample_grid": d.get("grid"),
                    "sample_tg": tg,
                }
                kernel_stats[kkey] = ks

            ks["calls"] += 1
            if is_exact:
                ks["exact_calls"] += 1
            if not enc_unmeasured:
                ks["timed_calls"] += 1
                ks["total_gpu_us"] += per_disp_us
                ks["durs_us"].append(per_disp_us)
            ks["perturbations"].add(enc_perturbation)
            ks["total_threads_sum"] += threads
            ks["tg_size_sum"] += tg_size
            ks["simd_eff_sum"] += simd_eff
            ks["bound_bytes_sum"] += bound_bytes
            if tg_mem > ks["tg_mem_max"]:
                ks["tg_mem_max"] = tg_mem
            if texs > ks["texs_max"]:
                ks["texs_max"] = texs
            if samplers > ks["samplers_max"]:
                ks["samplers_max"] = samplers
            if arg_cnt > ks["args_max"]:
                ks["args_max"] = arg_cnt
            if is_indirect:
                ks["indirect_calls"] += 1
            if is_icb:
                ks["icb_calls"] += 1
            if persistent_tg_hint > ks["persistent_tg_hint"]:
                ks["persistent_tg_hint"] = persistent_tg_hint
            if 0 < max_tg < ks["max_tg"]:
                ks["max_tg"] = max_tg

            cs = cat_stats[cat]
            cs["gpu_us"] += per_disp_us
            cs["calls"] += 1
            if is_exact:
                cs["exact_calls"] += 1
            cs["bytes"] += bound_bytes
            cs["color"] = CATEGORY_COLORS.get(cat, "#64748b")

    chip_spec = detect_chip_spec(bundle.device)
    peak_bw_gbs = chip_spec["peak_bw_gbs"]

    denom_gpu_us = max(1e-6, total_enc_gpu_us if total_enc_gpu_us > 0 else gpu_active_ns / 1e3)
    kernels_out: list[dict[str, Any]] = []
    for ks in kernel_stats.values():
        durs = sorted(ks["durs_us"])
        calls = ks["calls"]
        timed_calls = ks["timed_calls"]
        avg_us = (ks["total_gpu_us"] / timed_calls) if timed_calls else 0.0
        avg_bytes = ks["bound_bytes_sum"] / calls if calls else 0.0
        non_none_perts = sorted(p for p in ks["perturbations"] if p != "none")
        kernel_perturbation = non_none_perts[0] if len(non_none_perts) == 1 else (
            ",".join(non_none_perts) if non_none_perts else "none"
        )
        est_bw_gbs = (
            (avg_bytes / (avg_us * 1e-6)) / 1e9
            if (ks["exact_calls"] > 0 and avg_us > 0.1 and avg_bytes > 0)
            else None
        )
        bw_eff_pct = (
            min(100.0, 100.0 * est_bw_gbs / peak_bw_gbs)
            if (est_bw_gbs is not None and peak_bw_gbs > 0)
            else None
        )
        if ks["exact_calls"] > 0 and avg_us < 20.0:
            bound_type = "Latency-Bound"
        elif bw_eff_pct is not None and bw_eff_pct >= 35.0:
            bound_type = "Bandwidth-Bound"
        elif ks["category"] in ("GEMM / Linear", "Quantized MatMul", "MoE / Experts", "Attention / KV"):
            bound_type = "Compute / Under-Util"
        else:
            bound_type = "Memory / Overhead"

        avg_tg_size = ks["tg_size_sum"] / calls if calls else 0.0
        max_tg_val = max(1, int(ks["max_tg"]))
        reg_occupancy_pct = min(100.0, 100.0 * max_tg_val / 1024.0)
        if max_tg_val >= 1024:
            reg_pressure = "Low"
        elif max_tg_val >= 640:
            reg_pressure = "Moderate"
        elif max_tg_val >= 384:
            reg_pressure = "High"
        else:
            reg_pressure = "Severe"

        tg_mem_val = int(ks["tg_mem_max"])
        if tg_mem_val <= 8192:
            tg_mem_occupancy_pct = 100.0
        elif tg_mem_val <= 12288:
            tg_mem_occupancy_pct = 75.0
        elif tg_mem_val <= 16384:
            tg_mem_occupancy_pct = 50.0
        else:
            tg_mem_occupancy_pct = 25.0

        est_occupancy_pct = min(reg_occupancy_pct, tg_mem_occupancy_pct)
        launch_tg_fill_pct = min(100.0, 100.0 * avg_tg_size / max_tg_val)
        if reg_occupancy_pct < 100.0 and reg_occupancy_pct <= tg_mem_occupancy_pct:
            occupancy_limiter = "Registers"
        elif tg_mem_occupancy_pct < 100.0:
            occupancy_limiter = "Threadgroup Mem"
        elif 0 < avg_tg_size < 64:
            occupancy_limiter = "Small TG"
        else:
            occupancy_limiter = "Balanced"

        # Build per-kernel actionable recommendations (Nsight Compute Kernel Details view)
        k_recs: list[str] = []
        if max_tg_val <= 512:
            k_recs.append(
                f"High register pressure caps threads/TG at {max_tg_val}/1024 ({reg_occupancy_pct:.0f}% static occupancy). "
                "Reduce live accumulators or unroll depth to raise SIMDgroup residency."
            )
        if tg_mem_val > 12288:
            k_recs.append(
                f"Uses {tg_mem_val:,} B threadgroup SRAM (32 KB Apple GPU core limit -> {tg_mem_occupancy_pct:.0f}% concurrency cap). "
                "Shrink shared-memory tiles or use simdgroup_matrix/shuffle to allow more concurrent TGs."
            )
        if ks["exact_calls"] > 0 and avg_us < 20.0:
            k_recs.append(
                f"Micro-kernel ({avg_us:.1f} µs avg across {calls} launches): command-encoding & launch latency dominates. "
                "Fuse with adjacent norm/elementwise/activation pass."
            )
        simd_eff_pct_val = 100.0 * ks["simd_eff_sum"] / calls if calls else 0.0
        if simd_eff_pct_val < 75.0:
            k_recs.append(
                f"Sub-optimal SIMD lane fill ({simd_eff_pct_val:.0f}% of 32-lane SIMDgroup). "
                "Pad threadgroup size to a multiple of 32 threads."
            )
        if bw_eff_pct is not None and bw_eff_pct >= 55.0:
            k_recs.append(
                f"Estimated {est_bw_gbs:.1f} GB/s ({bw_eff_pct:.0f}% of {peak_bw_gbs:.0f} GB/s ceiling) — memory-bandwidth limited. "
                "Focus on weight quantization, kernel fusion, or higher batch reuse."
            )
        if not k_recs:
            k_recs.append("Launch geometry and compiler limits look healthy. Capture with `--gputrace` for Xcode AGX ALU/cache counters.")

        is_exact_k = ks["exact_calls"] == calls and calls > 0
        is_unmeasured_k = timed_calls == 0
        src_code = bundle.shader_sources.get(ks["kernel_id"]) or bundle.shader_sources.get(ks["name"])
        static_msl = _analyze_msl_source(src_code)
        refl_info = bundle.pso_reflections.get(ks["kernel_id"]) or bundle.pso_reflections.get(ks["name"])
        bw_exceeds_dram = bool(est_bw_gbs is not None and est_bw_gbs > peak_bw_gbs * 1.15)
        bw_note = (
            "Exceeds DRAM ceiling: bound buffer length > actual slice transferred or L2-resident."
            if bw_exceeds_dram
            else "Upper bound from total bound MTLBuffer.length / GPU time (not hardware DRAM byte counter)."
        )

        norm_metrics = {
            "gpu_duration_ns": _metric(
                round(avg_us * 1000.0, 1) if not is_unmeasured_k else None,
                "ns",
                "unsupported" if is_unmeasured_k else ("hardware" if is_exact_k else "estimated"),
                scope="unmeasured" if is_unmeasured_k else ("dispatch" if is_exact_k else "encoder_averaged"),
                confidence="none" if is_unmeasured_k else ("high" if is_exact_k else "low"),
                note=(
                    "No per-encoder hardware timestamp counters were available for this dispatch."
                    if is_unmeasured_k
                    else (None if is_exact_k else "Encoder-level pass duration divided equally across batched dispatches.")
                ),
                perturbation=kernel_perturbation,
            ),
            "theoretical_occupancy": _metric(
                round(est_occupancy_pct, 1),
                "%",
                "compiler",
                scope="pipeline",
                confidence="medium",
                note=f"Static ceiling from maxTotalThreadsPerThreadgroup={max_tg_val}/1024 and {tg_mem_val} B TG SRAM.",
            ),
            "achieved_occupancy": _metric(
                None, "%", "unsupported", scope="dispatch", confidence="none",
                note="Apple Silicon public Metal APIs do not expose dynamic achieved occupancy.",
            ),
            "register_pressure": _metric(
                reg_pressure, "tier", "compiler", scope="pipeline", confidence="medium",
                note=f"Inferred from compiler-capped maxTotalThreadsPerThreadgroup={max_tg_val}.",
            ),
            "launch_simd_fill": _metric(
                round(simd_eff_pct_val, 1), "%", "estimated", scope="dispatch", confidence="medium",
                note="Launch geometry fill vs 32-lane threadExecutionWidth; runtime branch divergence is unsupported.",
            ),
            "logical_bound_mb": _metric(
                round(avg_bytes / (1024 * 1024), 4), "MB", "measured", scope="dispatch", confidence="high",
                note="Sum of bound MTLBuffer lengths; not equal to actual bytes transferred.",
            ),
            "upper_bound_bw_gbs": _metric(
                round(est_bw_gbs, 2) if est_bw_gbs is not None else None,
                "GB/s",
                "estimated" if est_bw_gbs is not None else "unsupported",
                scope="dispatch",
                confidence="low" if bw_exceeds_dram else ("medium" if est_bw_gbs is not None else "none"),
                note=bw_note,
                perturbation=kernel_perturbation,
            ),
            "dram_bytes_transferred": _metric(
                None, "B", "unsupported", scope="dispatch", confidence="none",
                note="Use `--gputrace` in Xcode Metal Debugger or `msight attach-xctrace`.",
            ),
            "l1_l2_cache_hit_rate": _metric(
                None, "%", "unsupported",
                scope="dispatch", confidence="none",
                note="Per-dispatch L1/L2 cache counters are not exposed via public Metal APIs; device-wide time-series available via xctrace.",
            ),
            "alu_utilization": _metric(
                None, "%", "unsupported",
                scope="dispatch", confidence="none",
                note="Per-dispatch ALU utilization is not exposed via public Metal APIs; device-wide time-series available via xctrace.",
            ),
            "compute_flops": _metric(
                None, "FLOPs", "unsupported", scope="dispatch", confidence="none",
                note="Hardware FLOP counters are not exposed via public Metal APIs; framework shape annotations enable software-derived FLOPs.",
            ),
        }

        kernels_out.append({
            "kernel_id": ks["kernel_id"],
            "name": ks["name"],
            "fn_const_hash": ks["fn_const_hash"],
            "persistent_tg_hint": ks["persistent_tg_hint"] or (refl_info.get("persistent_tg_hint", 0) if refl_info else 0),
            "icb_calls": ks["icb_calls"],
            "category": ks["category"],
            "color": ks["color"],
            "calls": calls,
            "exact": is_exact_k,
            "timing_scope": "unmeasured" if is_unmeasured_k else ("dispatch_hw" if is_exact_k else "encoder_averaged"),
            "perturbation": kernel_perturbation,
            "total_ms": ks["total_gpu_us"] / 1e3,
            "pct_gpu": 100.0 * ks["total_gpu_us"] / denom_gpu_us,
            "avg_us": avg_us,
            "min_us": durs[0] if durs else 0.0,
            "p50_us": _percentile(durs, 50),
            "p95_us": _percentile(durs, 95),
            "p99_us": _percentile(durs, 99),
            "max_us": durs[-1] if durs else 0.0,
            "avg_threads": ks["total_threads_sum"] / calls if calls else 0.0,
            "avg_tg_size": avg_tg_size,
            "max_tg": max_tg_val,
            "reg_occupancy_pct": round(reg_occupancy_pct, 1),
            "tg_mem_occupancy_pct": round(tg_mem_occupancy_pct, 1),
            "est_occupancy_pct": round(est_occupancy_pct, 1),
            "launch_tg_fill_pct": round(launch_tg_fill_pct, 1),
            "reg_pressure": reg_pressure,
            "occupancy_limiter": occupancy_limiter,
            "simd_eff_pct": simd_eff_pct_val,
            "avg_bound_mb": avg_bytes / (1024 * 1024),
            "est_bw_gbs": est_bw_gbs,
            "bw_exceeds_dram": bw_exceeds_dram,
            "bw_eff_pct": bw_eff_pct,
            "bound_type": bound_type,
            "tg_mem_bytes": tg_mem_val,
            "texs_max": ks["texs_max"],
            "samplers_max": ks["samplers_max"],
            "args_max": ks["args_max"],
            "indirect_calls": ks["indirect_calls"],
            "sample_grid": ks["sample_grid"],
            "sample_tg": ks["sample_tg"],
            "shader_source": src_code,
            "static_msl": static_msl,
            "reflection": refl_info,
            "metrics": norm_metrics,
            "recommendations": k_recs,
            "provenance": {
                "timing": "unsupported" if is_unmeasured_k else ("hardware" if is_exact_k else "estimated"),
                "launch_config": "measured",
                "occupancy": "compiler",
                "register_pressure": "compiler",
                "simd_eff": "estimated",
                "bandwidth": "estimated",
                "cache_stalls": "apple_tooling" if bundle.hw_counters else "unsupported",
            },
        })
    kernels_out.sort(key=lambda r: (r["total_ms"], r["calls"]), reverse=True)

    categories_out: list[dict[str, Any]] = []
    for cname, cs in cat_stats.items():
        categories_out.append({
            "category": cname,
            "color": cs["color"],
            "calls": cs["calls"],
            "total_ms": cs["gpu_us"] / 1e3,
            "pct_gpu": 100.0 * cs["gpu_us"] / denom_gpu_us,
            "pct_calls": 100.0 * cs["calls"] / max(1, total_dispatches + total_blit_ops),
            "bound_gb": cs["bytes"] / (1024 ** 3),
        })
    categories_out.sort(key=lambda c: c["total_ms"], reverse=True)

    # Live Metal VRAM, alloc/free churn & process RSS analysis
    alloc_count = len(bundle.allocs)
    free_count = len(bundle.frees)
    alloc_total_bytes = sum(int(a.get("bytes", 0)) for a in bundle.allocs)
    free_total_bytes = sum(int(f.get("bytes", 0)) for f in bundle.frees)
    net_retained_bytes = max(0, alloc_total_bytes - free_total_bytes)

    dev_alloc_vals: list[int] = []
    for a in bundle.allocs:
        if a.get("dev_alloc_bytes", 0) > 0:
            dev_alloc_vals.append(int(a["dev_alloc_bytes"]))
    for f in bundle.frees:
        if f.get("dev_alloc_bytes", 0) > 0:
            dev_alloc_vals.append(int(f["dev_alloc_bytes"]))
    for m in bundle.mem_samples:
        if m.get("dev_alloc_bytes", 0) > 0:
            dev_alloc_vals.append(int(m["dev_alloc_bytes"]))
    for cb in bundle.command_buffers:
        if cb.get("dev_alloc_bytes", 0) > 0:
            dev_alloc_vals.append(int(cb["dev_alloc_bytes"]))

    peak_dev_alloc_mb = (max(dev_alloc_vals) / (1024 * 1024)) if dev_alloc_vals else 0.0
    rss_vals = [int(m.get("rss_bytes", 0)) for m in bundle.mem_samples if m.get("rss_bytes", 0) > 0]
    rss_vals += [int(tm.get("rss_bytes", 0)) for tm in bundle.telemetry if tm.get("rss_bytes", 0) > 0]
    peak_rss_mb = (max(rss_vals) / (1024 * 1024)) if rss_vals else 0.0

    # Hardware IOAccelerator telemetry summary
    dev_utils = [int(tm["dev_util_pct"]) for tm in bundle.telemetry if int(tm.get("dev_util_pct", -1)) >= 0]
    ren_utils = [int(tm["ren_util_pct"]) for tm in bundle.telemetry if int(tm.get("ren_util_pct", -1)) >= 0]
    sys_vram_vals = [int(tm["sys_in_use_bytes"]) for tm in bundle.telemetry if int(tm.get("sys_in_use_bytes", 0)) > 0]

    hw_dev_util_avg = (sum(dev_utils) / len(dev_utils)) if dev_utils else None
    hw_dev_util_peak = max(dev_utils) if dev_utils else None
    hw_ren_util_avg = (sum(ren_utils) / len(ren_utils)) if ren_utils else None
    hw_sys_vram_peak_mb = (max(sys_vram_vals) / (1024 * 1024)) if sys_vram_vals else None

    # Imported Xcode xctrace GPU hardware counter summary (Shader/ALU/Limiter/Bandwidth)
    hw_cnt_acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    for rec in bundle.hw_counters:
        schema = str(rec.get("schema") or "xctrace")
        metrics_map = rec.get("metrics") or {}
        for mname, val in metrics_map.items():
            try:
                fval = float(val)
                if math.isfinite(fval):
                    hw_cnt_acc[(schema, str(mname))].append(fval)
            except (TypeError, ValueError):
                pass

    hw_counter_summary: list[dict[str, Any]] = []
    for (schema, mname), vals in hw_cnt_acc.items():
        if not vals:
            continue
        hw_counter_summary.append({
            "schema": schema,
            "metric": mname,
            "samples": len(vals),
            "avg": round(sum(vals) / len(vals), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        })

    def _hw_priority(row: dict[str, Any]) -> tuple[int, str]:
        ml = row["metric"].lower()
        for rank, key in enumerate(("util", "limiter", "bandwidth", "bw", "occupancy", "alu", "shader", "cache")):
            if key in ml:
                return (rank, row["metric"])
        return (99, row["metric"])

    hw_counter_summary.sort(key=_hw_priority)

    heap_suballoc_count = sum(1 for a in bundle.allocs if a.get("kind") == "heap_buf")
    heap_suballoc_bytes = sum(int(a.get("bytes", 0)) for a in bundle.allocs if a.get("kind") == "heap_buf")
    heap_count = sum(1 for a in bundle.allocs if a.get("kind") == "heap")
    heap_arena_bytes = sum(int(a.get("bytes", 0)) for a in bundle.allocs if a.get("kind") == "heap")
    tex_alloc_count = sum(1 for a in bundle.allocs if str(a.get("kind", "")).startswith(("texture", "heap_tex")))
    tex_alloc_bytes = sum(int(a.get("bytes", 0)) for a in bundle.allocs if str(a.get("kind", "")).startswith(("texture", "heap_tex")))
    small_allocs = sum(1 for a in bundle.allocs if int(a.get("bytes", 0)) < 65536)
    small_alloc_pct = (100.0 * small_allocs / alloc_count) if alloc_count > 0 else 0.0
    measured_blit_bw_gbs = (
        (total_blit_bytes / (total_blit_gpu_us * 1e-6)) / 1e9
        if (total_blit_bytes > 0 and total_blit_gpu_us > 0.1)
        else None
    )

    # System Telemetry v2 Summary (Thermal, VM Pressure, CPU Util, Context Switches, Footprints)
    _THERMAL_NAMES = {0: "Nominal", 1: "Fair", 2: "Serious", 3: "Critical"}
    _VM_NAMES = {1: "Normal", 2: "Warn", 4: "Critical"}
    thermal_vals = [int(tm["thermal_state"]) for tm in bundle.telemetry if "thermal_state" in tm and int(tm["thermal_state"]) >= 0]
    vm_vals = [int(tm["vm_pressure_level"]) for tm in bundle.telemetry if "vm_pressure_level" in tm and int(tm["vm_pressure_level"]) >= 0]
    cpu_pcts = [float(tm["cpu_util_pct"]) for tm in bundle.telemetry if "cpu_util_pct" in tm]
    csw_rates = [float(tm["csw_per_sec"]) for tm in bundle.telemetry if "csw_per_sec" in tm]
    fp_vals = [int(tm["phys_footprint_bytes"]) for tm in bundle.telemetry if int(tm.get("phys_footprint_bytes", 0)) > 0]
    wired_vals = [int(tm["wired_bytes"]) for tm in bundle.telemetry if int(tm.get("wired_bytes", 0)) > 0]
    th_vals = [int(tm["thread_count"]) for tm in bundle.telemetry if int(tm.get("thread_count", 0)) > 0]
    pf_vals = [int(tm["page_faults"]) for tm in bundle.telemetry if "page_faults" in tm]
    pi_vals = [int(tm["pageins"]) for tm in bundle.telemetry if "pageins" in tm]
    recov_vals = [int(tm["gpu_recovery_count"]) for tm in bundle.telemetry if "gpu_recovery_count" in tm]

    peak_thermal = max(thermal_vals) if thermal_vals else None
    peak_vm = max(vm_vals) if vm_vals else None
    peak_phys_fp_mb = (max(fp_vals) / (1024 * 1024)) if fp_vals else None
    system_telemetry = {
        "thermal_state_code": peak_thermal,
        "thermal_state_peak": _THERMAL_NAMES.get(peak_thermal, "Unknown") if peak_thermal is not None else None,
        "vm_pressure_code": peak_vm,
        "vm_pressure_peak": _VM_NAMES.get(peak_vm, f"Level {peak_vm}") if peak_vm is not None else None,
        "cpu_util_avg_pct": round(sum(cpu_pcts) / len(cpu_pcts), 1) if cpu_pcts else None,
        "cpu_util_peak_pct": round(max(cpu_pcts), 1) if cpu_pcts else None,
        "csw_per_sec_avg": round(sum(csw_rates) / len(csw_rates), 1) if csw_rates else None,
        "page_faults_delta": (max(pf_vals) - min(pf_vals)) if len(pf_vals) >= 2 else 0,
        "pageins_delta": (max(pi_vals) - min(pi_vals)) if len(pi_vals) >= 2 else 0,
        "phys_footprint_peak_mb": round(peak_phys_fp_mb, 1) if peak_phys_fp_mb is not None else None,
        "wired_peak_mb": round(max(wired_vals) / (1024 * 1024), 1) if wired_vals else None,
        "thread_count_peak": max(th_vals) if th_vals else None,
        "gpu_recovery_count": max(recov_vals) if recov_vals else 0,
    }

    memory_summary = {
        "allocated_total_mb": round(alloc_total_bytes / (1024 * 1024), 2),
        "freed_total_mb": round(free_total_bytes / (1024 * 1024), 2),
        "net_live_mb": round(net_retained_bytes / (1024 * 1024), 2),
        "peak_resident_metal_mb": round(peak_dev_alloc_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "peak_phys_footprint_mb": round(peak_phys_fp_mb, 2) if peak_phys_fp_mb is not None else None,
        "heap_count": heap_count,
        "heap_arena_mb": round(heap_arena_bytes / (1024 * 1024), 2),
        "heap_suballoc_count": heap_suballoc_count,
        "heap_suballoc_mb": round(heap_suballoc_bytes / (1024 * 1024), 2),
        "texture_alloc_count": tex_alloc_count,
        "texture_alloc_mb": round(tex_alloc_bytes / (1024 * 1024), 2),
        "residency_commits": len(bundle.residency_events),
        "small_alloc_lt64kb_pct": round(small_alloc_pct, 1),
        "measured_blit_bw_gbs": round(measured_blit_bw_gbs, 2) if measured_blit_bw_gbs is not None else None,
    }

    # CPU/GPU Dependency, Queue Depth & Event/Fence Synchronization Analytics
    q_depths = [
        int(cb["inflight_at_commit"])
        for cb in bundle.command_buffers
        if "inflight_at_commit" in cb and int(cb["inflight_at_commit"]) >= 0
    ]
    avg_queue_depth = (sum(q_depths) / len(q_depths)) if q_depths else 0.0
    max_queue_depth = max(q_depths) if q_depths else 0
    empty_queue_commits = sum(1 for d in q_depths if d == 0)
    empty_queue_commits_pct = (100.0 * empty_queue_commits / len(q_depths)) if q_depths else 0.0

    event_signals = 0
    event_waits = 0
    for cb in bundle.command_buffers:
        for ev in cb.get("events") or ():
            if ev.get("op") == "signal":
                event_signals += 1
            elif ev.get("op") == "wait":
                event_waits += 1

    fence_updates = 0
    fence_waits = 0
    for enc in bundle.encoders:
        for fo in enc.get("fences") or ():
            if fo.get("op") == "update":
                fence_updates += 1
            elif fo.get("op") == "wait":
                fence_waits += 1

    idle_pct_val = max(0.0, 100.0 - gpu_util_span_pct)
    sync_frac = (total_wait_ns / max(1, gpu_span_ns)) if gpu_span_ns > 0 else 0.0
    if idle_pct_val < 15.0:
        bottleneck_class = "GPU-Bound (Well Pipelined)"
    elif sync_frac >= 0.35 and sync_cb_count >= 4:
        bottleneck_class = "Sync-Bound (Host waitUntilCompleted)"
    elif cpu_starved_ns >= driver_gap_ns:
        bottleneck_class = "CPU-Bound (Host Submission Starved)"
    else:
        bottleneck_class = "Driver / Queue-Latency Bound"

    for qe in bundle.queue_events:
        if qe.get("op") == "signal":
            event_signals += 1
        elif qe.get("op") == "wait":
            event_waits += 1

    # Build explicit CPU -> Metal CB -> Encoder -> Dispatch causal graph + MTLEvent/MTLFence dependency edges
    range_by_corr: dict[int, dict[str, Any]] = {}
    for r in bundle.ranges:
        cid = int(r.get("corr_id", 0))
        if cid > 0:
            range_by_corr[cid] = r

    causal_edges: list[dict[str, Any]] = []
    event_signal_map: dict[tuple[int, int, int], dict[str, Any]] = {}
    for cb in bundle.command_buffers:
        pid = int(cb.get("pid", 0))
        cb_id = int(cb.get("id", 0))
        cid = int(cb.get("corr_id", 0))
        if cid > 0:
            rng = range_by_corr.get(cid)
            causal_edges.append({
                "kind": "range_to_cb",
                "corr_id": cid,
                "parent_corr_id": int(cb.get("parent_corr_id", 0)) or (int(rng.get("parent_corr_id", 0)) if rng else 0),
                "range_name": cb.get("active_range") or (rng.get("name") if rng else None),
                "req_id": cb.get("req_id"),
                "pid": pid,
                "cb_id": cb_id,
                "qid": int(cb.get("qid", 1)),
                "gpu_us": round(max(0, int(cb.get("gpu_end_ns", 0)) - int(cb.get("gpu_start_ns", 0))) / 1e3, 2),
            })
        for ev in cb.get("events") or ():
            ev_id = int(ev.get("ev_id", 0))
            ev_val = int(ev.get("val", 0))
            if ev.get("op") == "signal":
                event_signal_map[(pid, ev_id, ev_val)] = {"cb_id": cb_id, "qid": int(cb.get("qid", 1))}
            elif ev.get("op") == "wait":
                src = event_signal_map.get((pid, ev_id, ev_val))
                if src:
                    causal_edges.append({
                        "kind": "event_dep",
                        "ev_id": ev_id,
                        "val": ev_val,
                        "pid": pid,
                        "src_cb_id": src["cb_id"],
                        "src_qid": src["qid"],
                        "dst_cb_id": cb_id,
                        "dst_qid": int(cb.get("qid", 1)),
                        "cross_queue": src["qid"] != int(cb.get("qid", 1)),
                    })

    # Scheduling & multi-factor bottleneck classification
    small_cbs = sum(
        1 for cb in bundle.command_buffers
        if (int(cb.get("gpu_end_ns", 0)) - int(cb.get("gpu_start_ns", 0))) < 300_000
        and int(cb.get("disp_count", 0)) < 4
    )
    cb_frag_pct = (100.0 * small_cbs / len(bundle.command_buffers)) if bundle.command_buffers else 0.0
    encode_total_us = sum(encode_durs_us)
    span_us = max(1.0, (gpu_span_ns if gpu_span_ns > 0 else wall_ns) / 1e3)
    cpu_sub_pct = min(100.0, 100.0 * encode_total_us / span_us)
    sync_ovh_pct = min(100.0, 100.0 * (total_wait_ns / 1e3) / span_us)
    starve_pct = min(100.0, 100.0 * (cpu_starved_ns / 1e3) / span_us)
    cross_q_edges = sum(1 for e in causal_edges if e.get("kind") == "event_dep" and e.get("cross_queue"))

    scheduling = {
        "commit_to_sched_p50_us": round(_percentile(commit_to_sched_us, 50), 2) if commit_to_sched_us else None,
        "commit_to_sched_p95_us": round(_percentile(commit_to_sched_us, 95), 2) if commit_to_sched_us else None,
        "sched_to_gpu_p50_us": round(_percentile(sched_to_gpu_us, 50), 2) if sched_to_gpu_us else None,
        "sched_to_gpu_p95_us": round(_percentile(sched_to_gpu_us, 95), 2) if sched_to_gpu_us else None,
        "cb_fragmentation_pct": round(cb_frag_pct, 1),
        "cpu_submission_overhead_pct": round(cpu_sub_pct, 1),
        "sync_overhead_pct": round(sync_ovh_pct, 1),
        "queue_starvation_pct": round(starve_pct, 1),
        "correlated_cb_count": sum(1 for c in bundle.command_buffers if int(c.get("corr_id", 0)) > 0),
        "cross_queue_event_edges": cross_q_edges,
        "bottleneck": {
            "class": bottleneck_class,
            "confidence": "high" if len(bundle.command_buffers) >= 4 else "medium",
            "evidence": (
                f"GPU active {gpu_util_span_pct:.1f}%, CPU-starved {starve_pct:.1f}%, "
                f"sync waits {sync_ovh_pct:.1f}% ({sync_cb_count}x), "
                f"empty-queue commits {empty_queue_commits_pct:.0f}%, CB fragmentation {cb_frag_pct:.0f}%."
            ),
        },
    }

    dependencies = {
        "bottleneck_class": bottleneck_class,
        "avg_queue_depth": round(avg_queue_depth, 2),
        "max_queue_depth": max_queue_depth,
        "empty_queue_commits": empty_queue_commits,
        "empty_queue_commits_pct": round(empty_queue_commits_pct, 1),
        "event_signals": event_signals,
        "event_waits": event_waits,
        "shared_event_ops": len(bundle.shared_events),
        "mtl4_queue_events": len(bundle.queue_events),
        "fence_updates": fence_updates,
        "fence_waits": fence_waits,
        "sync_wait_count": sync_cb_count,
        "sync_wait_total_ms": round(total_wait_ns / 1e6, 3),
        "commit_to_sched_avg_us": round(sum(commit_to_sched_us) / len(commit_to_sched_us), 2) if commit_to_sched_us else None,
        "sched_to_gpu_avg_us": round(sum(sched_to_gpu_us) / len(sched_to_gpu_us), 2) if sched_to_gpu_us else None,
        "cb_error_count": cb_error_count,
        "cb_log_count": cb_log_count,
        "causal_edge_count": len(causal_edges),
    }

    # Instrumentation health & hardware capability discovery
    counter_sets: list[str] = []
    counter_details: list[dict[str, Any]] = []
    supports_stage = False
    supports_draw = False
    supports_dispatch = False
    supports_blit = False
    mtl4_counter_heap = False
    for m in bundle.metas:
        for cs in m.get("counter_sets") or ():
            if str(cs) not in counter_sets:
                counter_sets.append(str(cs))
        if m.get("counter_details") and not counter_details:
            counter_details = list(m["counter_details"])
        if m.get("supports_stage_boundary"):
            supports_stage = True
        if m.get("supports_draw_boundary"):
            supports_draw = True
        if m.get("supports_dispatch_boundary"):
            supports_dispatch = True
        if m.get("supports_blit_boundary"):
            supports_blit = True
        if m.get("mtl4_counter_heap"):
            mtl4_counter_heap = True

    nat_dropped = sum(int(s.get("nat_dropped", 0)) for s in bundle.stats)
    cnt_failures = sum(int(s.get("counter_alloc_failures", 0)) for s in bundle.stats)
    drifts = [abs(int(s.get("clock_drift_ns", 0))) for s in bundle.stats if "clock_drift_ns" in s]
    max_drift_us = (max(drifts) / 1e3) if drifts else 0.0
    gpu_ts_freqs = [int(m.get("gpu_timestamp_freq_hz", 0)) for m in bundle.metas if int(m.get("gpu_timestamp_freq_hz", 0)) > 0]
    gpu_ts_freq_hz = gpu_ts_freqs[0] if gpu_ts_freqs else None
    pert_modes = sorted({
        str(e.get("perturbation") or ("encoder_split_serial" if e.get("split") else "none"))
        for e in bundle.encoders
    } - {"none"})
    concurrent_split_cnt = sum(1 for e in bundle.encoders if e.get("perturbation") == "encoder_split_concurrent")
    unattrib_batch_cbs = sum(1 for c in bundle.command_buffers if c.get("timing_scope") == "commit_batch_unattributed")

    health = {
        "supported_counter_sets": counter_sets,
        "counter_details": counter_details,
        "supports_stage_boundary": supports_stage,
        "supports_draw_boundary": supports_draw,
        "supports_dispatch_boundary": supports_dispatch,
        "supports_blit_boundary": supports_blit,
        "mtl4_counter_heap": mtl4_counter_heap,
        "gpu_timestamp_freq_hz": gpu_ts_freq_hz,
        "clock_anchors_count": len(bundle.clock_anchors),
        "perturbation_modes": pert_modes,
        "concurrent_encoders_split": concurrent_split_cnt,
        "unattributed_batch_cbs": unattrib_batch_cbs,
        "nat_dropped_samples": nat_dropped,
        "counter_alloc_failures": cnt_failures,
        "clock_drift_us": round(max_drift_us, 2),
        "shader_sources_captured": len(bundle.shader_sources),
        "pso_reflections_captured": len(bundle.pso_reflections),
        "stats_present": len(bundle.stats) > 0,
    }

    provenance = {
        "gpu_timestamps": "hardware" if bundle.has_hw_timestamps else "unsupported",
        "kernel_timing": "hardware" if (total_dispatches > 0 and exact_timed_dispatches == total_dispatches) else ("estimated" if total_enc_gpu_us > 0 else "unsupported"),
        "sync_waits": "measured",
        "queue_depth": "measured",
        "iokit_gpu_util": "hardware" if dev_utils else "unsupported",
        "cpu_stacks": "measured",
        "memory_allocs": "measured",
        "occupancy": "compiler",
        "register_pressure": "compiler",
        "simd_efficiency": "estimated",
        "kernel_bandwidth": "estimated",
        "hw_counters": "apple_tooling" if bundle.hw_counters else "unsupported",
        "cache_stalls": "apple_tooling" if bundle.hw_counters else "unsupported",
    }

    alloc_by_mode: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "bytes": 0})
    for a in bundle.allocs:
        m = str(a.get("mode", "shared"))
        alloc_by_mode[m]["count"] += 1
        alloc_by_mode[m]["bytes"] += int(a.get("bytes", 0))
    span_sec = max(1e-6, (gpu_span_ns if gpu_span_ns > 0 else wall_ns) / 1e9)

    overview = {
        "name": bundle.name,
        "path": bundle.path,
        "device": bundle.device,
        "per_dispatch_mode": bundle.per_dispatch,
        "has_hw_timestamps": bundle.has_hw_timestamps,
        "mtl4_cb_count": mtl4_cb_count,
        "timing_precision": (
            "exact_per_dispatch"
            if (total_dispatches > 0 and exact_timed_dispatches == total_dispatches)
            else ("mixed" if exact_timed_dispatches > 0 else "per_pass_estimated")
        ),
        "wall_ms": wall_ns / 1e6,
        "gpu_span_ms": gpu_span_ns / 1e6,
        "gpu_active_ms": gpu_active_ns / 1e6,
        "gpu_idle_ms": gpu_idle_ns / 1e6,
        "gpu_util_span_pct": gpu_util_span_pct,
        "gpu_util_wall_pct": gpu_util_wall_pct,
        "cpu_starved_ms": cpu_starved_ns / 1e6,
        "driver_gap_ms": driver_gap_ns / 1e6,
        "cb_count": len(bundle.command_buffers),
        "encoder_count": len(bundle.encoders),
        "dispatch_count": total_dispatches,
        "dispatches_per_cb": (total_dispatches / len(bundle.command_buffers)) if bundle.command_buffers else 0.0,
        "dispatches_per_sec": total_dispatches / span_sec,
        "cb_avg_us": (sum(cb_durs_us) / len(cb_durs_us)) if cb_durs_us else 0.0,
        "cb_p50_us": _percentile(cb_durs_us, 50),
        "cb_p95_us": _percentile(cb_durs_us, 95),
        "queue_lat_avg_us": (sum(queue_lat_us) / len(queue_lat_us)) if queue_lat_us else 0.0,
        "queue_lat_p95_us": _percentile(queue_lat_us, 95),
        "encode_avg_us": (sum(encode_durs_us) / len(encode_durs_us)) if encode_durs_us else 0.0,
        "sync_wait_count": sync_cb_count,
        "sync_wait_total_ms": total_wait_ns / 1e6,
        "sync_wait_avg_us": (sum(wait_durs_us) / len(wait_durs_us)) if wait_durs_us else 0.0,
        "bubble_count": len(bubbles),
        "bubble_p50_us": _percentile(bubble_durs, 50),
        "bubble_p95_us": _percentile(bubble_durs, 95),
        "bubble_max_us": bubble_durs[-1] if bubble_durs else 0.0,
        "micro_kernels_lt20us": micro_kernels_lt20us,
        "micro_kernels_pct": (
            100.0 * micro_kernels_lt20us / exact_timed_dispatches if exact_timed_dispatches > 0 else 0.0
        ),
        "tiny_thread_dispatches": tiny_thread_dispatches,
        "tiny_thread_pct": (100.0 * tiny_thread_dispatches / max(1, total_dispatches)),
        "low_simd_dispatches": low_simd_dispatches,
        "low_simd_pct": (100.0 * low_simd_dispatches / max(1, total_dispatches)),
        "blit_ops": total_blit_ops,
        "blit_mb": total_blit_bytes / (1024 * 1024),
        "blit_gpu_ms": total_blit_gpu_us / 1e3,
        "alloc_count": alloc_count,
        "free_count": free_count,
        "alloc_mb": alloc_total_bytes / (1024 * 1024),
        "free_mb": free_total_bytes / (1024 * 1024),
        "net_retained_mb": net_retained_bytes / (1024 * 1024),
        "peak_dev_alloc_mb": peak_dev_alloc_mb,
        "peak_rss_mb": peak_rss_mb,
        "allocs_per_sec": alloc_count / span_sec,
        "alloc_mb_per_sec": (alloc_total_bytes / (1024 * 1024)) / span_sec,
        "alloc_by_mode": dict(alloc_by_mode),
        "hw_dev_util_avg_pct": hw_dev_util_avg,
        "hw_dev_util_peak_pct": hw_dev_util_peak,
        "hw_ren_util_avg_pct": hw_ren_util_avg,
        "hw_sys_vram_peak_mb": hw_sys_vram_peak_mb,
        "pystack_samples": total_stack_samples,
        "pystack_bubble_samples": bubble_stack_samples,
        "pystack_active_samples": active_stack_samples,
        "natstack_samples": nat_total_samples,
        "natstack_bubble_samples": nat_bubble_samples,
        "natstack_active_samples": nat_active_samples,
        "heap_suballoc_count": heap_suballoc_count,
        "hw_counter_samples": len(bundle.hw_counters),
        "process_count": len({int(m.get("pid", 0)) for m in bundle.metas} or {0}),
    }

    diagnostics = _generate_diagnostics(
        overview, categories_out, kernels_out, bubbles, bubble_hotspots, native_bubble_hotspots, system_telemetry
    )
    llm_analysis = _analyze_llm_inference(
        bundle=bundle,
        overview=overview,
        merged_gpu=merged_gpu,
        cb_by_gpu_start=cb_by_gpu_start,
        categories=categories_out,
        kernels=kernels_out,
        chip_spec=chip_spec,
    )

    # Add inference-specific evidence-backed diagnostics (spec decode, MoE imbalance, host overhead/token)
    spec_s = llm_analysis.get("speculative_decoding") or {}
    if spec_s.get("detected") and spec_s.get("acceptance_rate_pct", 100.0) < 40.0:
        diagnostics.append({
            "severity": "warning",
            "code": "LOW_SPEC_ACCEPTANCE",
            "title": f"Low Speculative Decoding Acceptance ({spec_s['acceptance_rate_pct']:.1f}%)",
            "metric": f"{spec_s['accepted_tokens']}/{spec_s['draft_tokens']} accepted (est speedup {spec_s.get('estimated_speedup_vs_target_only')}x)",
            "observed_metric": f"{spec_s['acceptance_rate_pct']:.1f}% acceptance rate",
            "detail": "Low draft-token acceptance causes wasted draft compute and target verification bandwidth.",
            "evidence": f"Accepted {spec_s['accepted_tokens']} of {spec_s['draft_tokens']} drafted tokens across {spec_s['steps']} steps (draft overhead {spec_s['draft_overhead_pct']:.1f}%).",
            "confidence": "high",
            "possible_cause": "Draft model distribution diverges from target model or draft length K is too aggressive.",
            "suggested_optimization": "Reduce draft length K, switch to a closer draft model / Eagle head, or disable spec decode on high-entropy prompts.",
            "assumptions": "Reported directly from framework-emitted speculative decoding events.",
        })
    moe_s = llm_analysis.get("moe_routing") or {}
    if moe_s.get("detected") and moe_s.get("max_to_mean_imbalance", 1.0) >= 2.5:
        diagnostics.append({
            "severity": "warning",
            "code": "MOE_EXPERT_IMBALANCE",
            "title": f"MoE Expert Load Imbalance ({moe_s['max_to_mean_imbalance']:.1f}x max/mean)",
            "metric": f"Gini={moe_s['gini_imbalance']:.2f}, {moe_s['active_experts']} active experts",
            "observed_metric": f"{moe_s['max_to_mean_imbalance']:.2f}x max/mean token skew",
            "detail": "Token routing skew concentrates work on hot experts while under-utilizing grouped GEMM tiles.",
            "evidence": f"{moe_s['total_routed_tokens']} tokens routed across {moe_s['active_experts']} experts (Gini {moe_s['gini_imbalance']:.3f}).",
            "confidence": "high",
            "possible_cause": "Skewed prompt distribution or router collapse toward a small subset of experts.",
            "suggested_optimization": "Use dynamic grouped-GEMM tiling for skewed batch sizes and inspect per-expert token histograms.",
            "assumptions": "Derived from framework-emitted router counts; per-expert GPU latency inside fused kernels is unsupported.",
        })
    es = llm_analysis.get("explicit_steps") or {}
    if es.get("detected") and es.get("cpu_ms_per_decode_token") and es.get("gpu_ms_per_decode_token"):
        cpu_t = float(es["cpu_ms_per_decode_token"])
        gpu_t = float(es["gpu_ms_per_decode_token"])
        if cpu_t > gpu_t * 0.4 and cpu_t >= 1.5:
            diagnostics.append({
                "severity": "warning",
                "code": "HIGH_HOST_OVERHEAD_PER_TOKEN",
                "title": f"Excessive Host Overhead per Decode Token ({cpu_t:.2f} ms CPU vs {gpu_t:.2f} ms GPU)",
                "metric": f"{cpu_t:.2f} ms/tok CPU overhead",
                "observed_metric": f"{cpu_t:.2f} ms host overhead vs {gpu_t:.2f} ms GPU active per token",
                "detail": "Host Python/scheduler/encoding overhead adds substantial latency on every decode token.",
                "evidence": f"Measured across {es['decode_steps']} decode steps (avg batch {es['avg_batch_size']}, sync {es.get('sync_ms_per_decode_token', 0):.2f} ms/tok).",
                "confidence": "high",
                "possible_cause": "Synchronous per-token sampling/readback, Python scheduler overhead, or fine-grained Metal CB commits.",
                "suggested_optimization": "Enable async token scheduling, pipeline next-step encoding, and inspect off-CPU wall stacks.",
                "assumptions": "Computed from framework step ranges correlated with hardware Metal GPU durations.",
            })

    return {
        "overview": overview,
        "categories": categories_out,
        "kernels": kernels_out,
        "top_bubbles": bubbles[:50],
        "bubble_hotspots": bubble_hotspots,
        "cpu_hotspots": cpu_hotspots,
        "native_bubble_hotspots": native_bubble_hotspots,
        "native_cpu_hotspots": native_cpu_hotspots,
        "off_cpu_hotspots": off_cpu_hotspots,
        "threads": thread_summary,
        "native_hotspots": native_hotspots,
        "hw_counters": hw_counter_summary,
        "dependencies": dependencies,
        "scheduling": scheduling,
        "causal_graph": causal_edges[:500],
        "system": system_telemetry,
        "memory_summary": memory_summary,
        "health": health,
        "provenance": provenance,
        "diagnostics": diagnostics,
        "llm": llm_analysis,
    }


def _interval_overlap_ns(a_s: int, a_e: int, intervals: list[tuple[int, int]]) -> int:
    """Total overlap in nanoseconds between [a_s, a_e] and sorted disjoint intervals."""
    if a_e <= a_s or not intervals:
        return 0
    starts = [x[0] for x in intervals]
    idx = max(0, bisect.bisect_right(starts, a_s) - 1)
    total = 0
    while idx < len(intervals):
        s, e = intervals[idx]
        if s >= a_e:
            break
        ov_s = max(a_s, s)
        ov_e = min(a_e, e)
        if ov_e > ov_s:
            total += ov_e - ov_s
        idx += 1
    return total


def _analyze_llm_inference(
    bundle: TraceBundle,
    overview: dict[str, Any],
    merged_gpu: list[tuple[int, int]],
    cb_by_gpu_start: list[dict[str, Any]],
    categories: list[dict[str, Any]],
    kernels: list[dict[str, Any]],
    chip_spec: dict[str, Any],
) -> dict[str, Any]:
    """LLM-specific analysis: Prefill vs Decode, Per-Token ITL Waterfall, Layer Folding, MoE/SpecDecode & Roofline."""
    t0 = bundle.t0_ns
    peak_bw = chip_spec["peak_bw_gbs"]

    # 1. Prefill vs Decode phase metrics (from bench_markers ranges if present)
    def _phase_stats(phase_cat: str) -> dict[str, Any] | None:
        raw = [
            (int(r["start_ns"]), int(r["end_ns"]))
            for r in bundle.ranges
            if r.get("cat") == phase_cat and int(r.get("end_ns", 0)) > int(r.get("start_ns", 0)) > 0
        ]
        merged_p = _merge_intervals(raw)
        if not merged_p:
            return None
        wall_p_ns = sum(e - s for s, e in merged_p)
        active_p_ns = sum(_interval_overlap_ns(s, e, merged_gpu) for s, e in merged_p)
        idle_p_ns = max(0, wall_p_ns - active_p_ns)
        cb_cnt = 0
        disp_cnt = 0
        for cb in cb_by_gpu_start:
            gs = int(cb.get("gpu_start_ns", 0))
            if any(s <= gs <= e for s, e in merged_p):
                cb_cnt += 1
                disp_cnt += int(cb.get("disp_count", 0))
        return {
            "wall_ms": wall_p_ns / 1e6,
            "gpu_active_ms": active_p_ns / 1e6,
            "gpu_idle_ms": idle_p_ns / 1e6,
            "gpu_util_pct": (100.0 * active_p_ns / wall_p_ns) if wall_p_ns > 0 else 0.0,
            "cb_count": cb_cnt,
            "dispatch_count": disp_cnt,
        }

    prefill_stats = _phase_stats("prefill")
    decode_stats = _phase_stats("decode")

    # 2. Per-Token / Per-Step Decode Waterfall
    steps: list[dict[str, Any]] = []
    step_source = "none"

    # Preferred: exact token timestamps from msight bench ("t":"tok") grouped per (run_id, req_idx)
    if len(bundle.tokens) >= 2:
        streams: list[list[int]] = []
        cur_by_key: dict[tuple[int, int], list[int]] = {}
        for tk in bundle.tokens:
            ts = int(tk.get("ts_ns", 0))
            if ts <= 0:
                continue
            key = (int(tk.get("run_id", 0)), int(tk.get("req_idx", 0)))
            tok_i = int(tk.get("tok_idx", 0))
            # Start a fresh stream whenever tok_idx resets to 0 (handles multi-bench traces cleanly)
            if tok_i == 0 or key not in cur_by_key:
                new_stream: list[int] = [ts]
                streams.append(new_stream)
                cur_by_key[key] = new_stream
            else:
                cur_by_key[key].append(ts)

        best_req = max(streams, key=len) if streams else []
        best_req.sort()
        if len(best_req) >= 2:
            step_source = "token_stream"
            for i in range(1, len(best_req)):
                s_ns, e_ns = best_req[i - 1], best_req[i]
                tot_ns = max(1, e_ns - s_ns)
                act_ns = _interval_overlap_ns(s_ns, e_ns, merged_gpu)
                idle_ns = max(0, tot_ns - act_ns)
                cbs_in = [
                    c for c in cb_by_gpu_start
                    if s_ns <= int(c.get("gpu_start_ns", 0)) <= e_ns
                ]
                steps.append({
                    "idx": i,
                    "start_ms": (s_ns - t0) / 1e6,
                    "end_ms": (e_ns - t0) / 1e6,
                    "total_ms": tot_ns / 1e6,
                    "gpu_ms": act_ns / 1e6,
                    "idle_ms": idle_ns / 1e6,
                    "cbs": len(cbs_in),
                    "dispatches": sum(int(c.get("disp_count", 0)) for c in cbs_in),
                })

    # Fallback: auto-segment GPU bursts separated by inter-CB idle gaps (works even without bench!)
    if not steps and len(cb_by_gpu_start) >= 2:
        step_source = "gpu_burst_auto"
        gaps = []
        for i in range(len(cb_by_gpu_start) - 1):
            g = int(cb_by_gpu_start[i + 1].get("gpu_start_ns", 0)) - int(cb_by_gpu_start[i].get("gpu_end_ns", 0))
            if g > 0:
                gaps.append(g)
        gaps.sort()
        med_gap = _percentile([float(x) for x in gaps], 50) if gaps else 100_000.0
        split_thresh_ns = max(250_000, int(med_gap * 2.2))

        groups: list[list[dict[str, Any]]] = [[cb_by_gpu_start[0]]]
        for cb in cb_by_gpu_start[1:]:
            prev_end = int(groups[-1][-1].get("gpu_end_ns", 0))
            cur_start = int(cb.get("gpu_start_ns", 0))
            if cur_start - prev_end >= split_thresh_ns:
                groups.append([cb])
            else:
                groups[-1].append(cb)

        # If everything was tightly pipelined into 1 burst, treat each CB as a step
        if len(groups) == 1 and len(cb_by_gpu_start) >= 4:
            groups = [[c] for c in cb_by_gpu_start]

        for idx, grp in enumerate(groups[:400]):
            s_ns = int(grp[0].get("gpu_start_ns", 0))
            e_ns = int(grp[-1].get("gpu_end_ns", 0))
            next_s = int(groups[idx + 1][0].get("gpu_start_ns", 0)) if idx + 1 < len(groups) else e_ns
            span_end = max(e_ns, next_s)
            tot_ns = max(1, span_end - s_ns)
            act_ns = _interval_overlap_ns(s_ns, span_end, merged_gpu)
            steps.append({
                "idx": idx + 1,
                "start_ms": (s_ns - t0) / 1e6,
                "end_ms": (span_end - t0) / 1e6,
                "total_ms": tot_ns / 1e6,
                "gpu_ms": act_ns / 1e6,
                "idle_ms": max(0, tot_ns - act_ns) / 1e6,
                "cbs": len(grp),
                "dispatches": sum(int(c.get("disp_count", 0)) for c in grp),
            })

    step_totals = sorted(st["total_ms"] for st in steps)
    step_gpus = sorted(st["gpu_ms"] for st in steps)
    p50_ms = _percentile(step_totals, 50)
    p95_ms = _percentile(step_totals, 95)
    p99_ms = _percentile(step_totals, 99)
    avg_step_ms = (sum(step_totals) / len(step_totals)) if step_totals else 0.0
    avg_gpu_ms = (sum(step_gpus) / len(step_gpus)) if step_gpus else 0.0
    outlier_count = sum(1 for st in steps if p50_ms > 0 and st["total_ms"] >= p50_ms * 2.0)

    # 3. Repeating Transformer Layer Folding (via Norm anchor stride detection)
    norm_positions: list[int] = []
    disp_idx = 0
    for enc in bundle.encoders:
        if enc.get("kind") != "compute":
            continue
        for d in enc.get("dispatches") or ():
            kname = str(d.get("k") or "")
            if classify_kernel(kname, "compute") == "Norm (RMS/Layer)":
                norm_positions.append(disp_idx)
            disp_idx += 1

    layer_folding: dict[str, Any] = {
        "detected": False,
        "norm_count": len(norm_positions),
        "dispatches_per_layer": 0.0,
        "estimated_layers_per_step": 0.0,
        "avg_layer_gpu_ms": 0.0,
    }
    if len(norm_positions) >= 4:
        strides = [norm_positions[i + 1] - norm_positions[i] for i in range(len(norm_positions) - 1)]
        # Typical transformer has 2 RMSNorms per layer (pre-attn + pre-MLP)
        med_stride = _percentile([float(x) for x in sorted(strides)], 50)
        disp_per_layer = max(1.0, med_stride * 2.0)
        est_layers_total = max(1.0, len(norm_positions) / 2.0)
        n_steps_est = max(1, len(steps))
        layers_per_step = est_layers_total / n_steps_est
        avg_layer_gpu_ms = overview["gpu_active_ms"] / est_layers_total
        layer_folding = {
            "detected": True,
            "norm_count": len(norm_positions),
            "dispatches_per_layer": round(disp_per_layer, 1),
            "estimated_layers_per_step": round(layers_per_step, 1),
            "avg_layer_gpu_ms": round(avg_layer_gpu_ms, 4),
        }

    # 4. MoE & Speculative Decoding Signals
    cat_map = {c["category"]: c for c in categories}
    moe_cat = cat_map.get("MoE / Experts", {"total_ms": 0.0, "pct_gpu": 0.0, "calls": 0})
    tokens_observed = len(bundle.tokens)
    gpu_steps_count = len(steps) if step_source == "gpu_burst_auto" else max(1, len(cb_by_gpu_start))
    toks_per_gpu_burst = (
        (tokens_observed / len(steps))
        if (tokens_observed > 0 and step_source == "gpu_burst_auto" and len(steps) > 0)
        else None
    )

    # 5. Apple Silicon Hardware Bandwidth Ceiling & Roofline Summary
    # Exclude sub-15us L2-resident/stale-slot outliers so DRAM bandwidth stays physically realistic
    bw_cap = peak_bw * 1.15
    dram_kernels = [
        k for k in kernels
        if k.get("est_bw_gbs") is not None
        and 0 < k["est_bw_gbs"] <= bw_cap
        and k.get("avg_us", 0.0) >= 15.0
    ]
    measured_bws = [k["est_bw_gbs"] for k in dram_kernels]
    weighted_bw_num = sum(k["est_bw_gbs"] * k["total_ms"] for k in dram_kernels)
    weighted_bw_den = sum(k["total_ms"] for k in dram_kernels)
    weighted_avg_bw = (weighted_bw_num / weighted_bw_den) if weighted_bw_den > 0 else None
    peak_measured_bw = max(measured_bws) if measured_bws else None

    # Theoretical dense decode ceiling based on resident Metal VRAM (peak_dev_alloc_mb)
    resident_gb = overview.get("peak_dev_alloc_mb", 0.0) / 1024.0
    theo_dense_ms_per_tok = (resident_gb / peak_bw * 1000.0) if (resident_gb > 0.1 and peak_bw > 0) else None
    theo_dense_toks_per_sec = (1000.0 / theo_dense_ms_per_tok) if (theo_dense_ms_per_tok and theo_dense_ms_per_tok > 0) else None

    bound_counts: Counter[str] = Counter(k.get("bound_type", "Memory / Overhead") for k in kernels)
    structured = analyze_structured_inference(bundle, chip_spec)

    return {
        "chip": chip_spec,
        "prefill": prefill_stats,
        "decode": decode_stats,
        "step_source": step_source,
        "step_count": len(steps),
        "steps": steps[:250],
        "itl_p50_ms": p50_ms,
        "itl_p95_ms": p95_ms,
        "itl_p99_ms": p99_ms,
        "itl_avg_ms": avg_step_ms,
        "step_gpu_avg_ms": avg_gpu_ms,
        "effective_toks_per_sec": (1000.0 / avg_step_ms) if avg_step_ms > 0 else 0.0,
        "jitter_ratio_p99_p50": (p99_ms / p50_ms) if p50_ms > 0 else 1.0,
        "outlier_steps": outlier_count,
        "layer_folding": layer_folding,
        "explicit_steps": structured["explicit_steps"],
        "explicit_layers": structured["explicit_layers"],
        "shape_roofline": structured["shape_roofline"],
        "quantization": structured["quantization"],
        "kv_cache": structured["kv_cache"],
        "speculative_decoding": structured["speculative_decoding"],
        "moe_routing": structured["moe_routing"],
        "moe": {
            "detected": moe_cat["calls"] > 0 or structured["moe_routing"]["detected"],
            "gpu_ms": moe_cat["total_ms"],
            "pct_gpu": moe_cat["pct_gpu"],
            "calls": moe_cat["calls"],
        },
        "spec_decode": {
            "tokens_observed": tokens_observed,
            "tokens_per_gpu_burst": toks_per_gpu_burst,
        },
        "roofline": {
            "peak_bw_gbs": peak_bw,
            "peak_fp16_tflops": chip_spec["peak_fp16_tflops"],
            "weighted_avg_bw_gbs": weighted_avg_bw,
            "peak_measured_bw_gbs": peak_measured_bw,
            "bw_efficiency_pct": (min(100.0, 100.0 * weighted_avg_bw / peak_bw) if weighted_avg_bw else None),
            "resident_vram_gb": resident_gb,
            "theo_dense_ms_per_tok": theo_dense_ms_per_tok,
            "theo_dense_toks_per_sec": theo_dense_toks_per_sec,
            "bound_breakdown": dict(bound_counts),
        },
    }


def _generate_diagnostics(
    ov: dict[str, Any],
    categories: list[dict[str, Any]],
    kernels: list[dict[str, Any]],
    bubbles: list[dict[str, Any]],
    bubble_hotspots: list[dict[str, Any]],
    native_bubble_hotspots: list[dict[str, Any]] | None = None,
    system_telemetry: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []

    if ov["cb_count"] == 0:
        findings.append({
            "severity": "warning",
            "code": "NO_GPU_WORK",
            "title": "No Metal command buffers captured",
            "metric": "0 CBs",
            "detail": (
                "No Metal command buffers were recorded. If the target binary is hardened-signed "
                "(macOS strips DYLD_INSERT_LIBRARIES), use `msight record --backend xctrace` instead."
            ),
            "observed_metric": "0 CBs",
            "evidence": "0 Metal command buffers recorded in trace.",
            "confidence": "high",
            "possible_cause": "Target binary is hardened-signed (DYLD stripped), uses CPU-only execution, or capture remained paused.",
            "suggested_optimization": "Re-run with `--backend xctrace` for hardened binaries or verify capture was unpaused.",
            "assumptions": "DYLD_INSERT_LIBRARIES requires adhoc or non-hardened binaries on macOS.",
        })
        return findings

    idle_pct = 100.0 - ov["gpu_util_span_pct"]
    cpu_starved_pct = (100.0 * ov["cpu_starved_ms"] / max(1e-6, ov["gpu_span_ms"])) if ov["gpu_span_ms"] > 0 else 0.0
    if idle_pct >= 25.0:
        sev = "critical" if idle_pct >= 45.0 else "warning"
        culprit_hint = ""
        if bubble_hotspots:
            top_fn = bubble_hotspots[0]
            culprit_hint = (
                f" Top CPU stack sampled inside idle bubbles: `{top_fn['frame']}` "
                f"({top_fn['self_pct']:.1f}% self / {top_fn['incl_pct']:.1f}% inclusive of idle samples)."
            )
        elif native_bubble_hotspots:
            top_fn = native_bubble_hotspots[0]
            culprit_hint = (
                f" Top native CPU frame sampled inside idle bubbles: `{top_fn['frame']}` "
                f"({top_fn['self_pct']:.1f}% self / {top_fn['incl_pct']:.1f}% inclusive of idle samples)."
            )
        findings.append({
            "severity": sev,
            "code": "GPU_STARVATION",
            "title": f"Severe GPU Idle Bubbles ({idle_pct:.1f}% of GPU span idle)",
            "metric": f"{ov['gpu_idle_ms']:.2f} ms idle ({ov['cpu_starved_ms']:.2f} ms CPU-starved)",
            "detail": (
                f"The Apple GPU was active only {ov['gpu_util_span_pct']:.1f}% of the inference window. "
                f"{cpu_starved_pct:.1f}% of the total span was spent waiting for the CPU to commit the next "
                f"command buffer (max bubble {ov['bubble_max_us']:.0f} µs, p95 {ov['bubble_p95_us']:.0f} µs)."
                f"{culprit_hint}"
            ),
        })
    elif idle_pct <= 12.0:
        findings.append({
            "severity": "info",
            "code": "GPU_SATURATED",
            "title": f"High GPU Pipeline Saturation ({ov['gpu_util_span_pct']:.1f}% active)",
            "metric": f"{ov['gpu_active_ms']:.2f} / {ov['gpu_span_ms']:.2f} ms",
            "detail": "The GPU stays well-fed with minimal host submission bubbles. Further gains require kernel fusion, quantization, or higher memory-bandwidth efficiency.",
        })

    if bubble_hotspots and ov["pystack_bubble_samples"] >= 3:
        top3 = ", ".join(f"{h['frame']} ({h['self_pct']:.0f}%)" for h in bubble_hotspots[:3])
        findings.append({
            "severity": "info",
            "code": "BUBBLE_STACK_CULPRIT",
            "title": "Bubble-Correlated Python Call Stacks Identified",
            "metric": f"{ov['pystack_bubble_samples']} idle-gap samples",
            "detail": f"Exact Python frames running while GPU sat idle: {top3}.",
        })

    if native_bubble_hotspots and ov.get("natstack_bubble_samples", 0) >= 3:
        top3 = ", ".join(f"{h['frame']} ({h['self_pct']:.0f}%)" for h in native_bubble_hotspots[:3])
        findings.append({
            "severity": "info",
            "code": "NATIVE_BUBBLE_STACK_CULPRIT",
            "title": "Bubble-Correlated Native CPU Stacks Identified",
            "metric": f"{ov['natstack_bubble_samples']} SIGPROF idle samples",
            "detail": f"Top native C/C++/Rust/ObjC frames active while GPU sat idle: {top3}.",
        })

    high_reg_kernels = [
        k for k in kernels
        if k.get("pct_gpu", 0.0) >= 10.0 and int(k.get("max_tg", 1024)) <= 512
    ]
    if high_reg_kernels:
        worst = high_reg_kernels[0]
        sev = "critical" if int(worst["max_tg"]) <= 256 else "warning"
        findings.append({
            "severity": sev,
            "code": "HIGH_REGISTER_PRESSURE",
            "title": f"High Register Pressure Caps Occupancy on `{worst['name']}`",
            "metric": f"max_tg={worst['max_tg']}/1024 ({worst['reg_occupancy_pct']:.0f}% occ, {worst['pct_gpu']:.1f}% GPU)",
            "detail": (
                f"Metal compiler capped `{worst['name']}` to {worst['max_tg']} threads/threadgroup "
                f"({worst['reg_pressure']} register pressure, static occupancy ceiling {worst['reg_occupancy_pct']:.0f}%). "
                "Reducing live accumulators, unroll factors, or per-thread register tiles can increase SIMDgroup residency and hide DRAM latency."
            ),
        })

    if ov["sync_wait_count"] > 0 and ov["sync_wait_total_ms"] > 0.2 * max(1e-6, ov["gpu_span_ms"]):
        findings.append({
            "severity": "warning",
            "code": "SYNC_STALLS",
            "title": "Frequent Host-GPU Synchronization Stalls",
            "metric": f"{ov['sync_wait_count']} waits ({ov['sync_wait_total_ms']:.2f} ms)",
            "detail": (
                "The CPU blocks synchronously on waitUntilCompleted/waitUntilScheduled, preventing double-buffering "
                "of the next decode step's command buffer while the GPU executes the current step."
            ),
        })

    if ov["per_dispatch_mode"] and ov["micro_kernels_pct"] >= 35.0:
        findings.append({
            "severity": "warning",
            "code": "MICRO_KERNELS",
            "title": f"Micro-Kernel Fragmentation ({ov['micro_kernels_pct']:.1f}% of dispatches < 20 µs)",
            "metric": f"{ov['micro_kernels_lt20us']} / {ov['dispatch_count']} dispatches",
            "detail": (
                "A high fraction of dispatches execute for under 20 µs each. Unfused elementwise/copy/scalar "
                "ops multiply Metal command-encoding and dispatch overhead and force extra unified-memory round trips."
            ),
        })

    if ov["tiny_thread_pct"] >= 10.0 and ov["tiny_thread_dispatches"] >= 5:
        findings.append({
            "severity": "warning",
            "code": "SCALAR_DISPATCHES",
            "title": f"Scalar / Sub-SIMD GPU Dispatches ({ov['tiny_thread_pct']:.1f}% have < 32 threads)",
            "metric": f"{ov['tiny_thread_dispatches']} dispatches",
            "detail": (
                "Apple GPUs execute in 32-lane SIMD groups. Launching kernels with 1–31 threads leaves >90% of "
                "the SIMD lanes and all other GPU cores idle."
            ),
        })

    cat_map = {c["category"]: c for c in categories}
    mem_pct = cat_map.get("Memory / Copy", {}).get("pct_gpu", 0.0) + cat_map.get("Blit / DMA", {}).get("pct_gpu", 0.0)
    elem_pct = cat_map.get("Elementwise", {}).get("pct_gpu", 0.0)
    gemm_pct = (
        cat_map.get("GEMM / Linear", {}).get("pct_gpu", 0.0)
        + cat_map.get("Quantized MatMul", {}).get("pct_gpu", 0.0)
    )
    if mem_pct >= 12.0:
        findings.append({
            "severity": "warning" if mem_pct < 25.0 else "critical",
            "code": "MEMORY_COPY_TAX",
            "title": f"High Copy / Layout / Blit Tax ({mem_pct:.1f}% of GPU time)",
            "metric": f"{mem_pct:.1f}% GPU time",
            "detail": (
                "Significant GPU time goes into copy/transpose/scatter/gather/blit kernels instead of matrix math. "
                "In paged-attention implementations on Metal, non-contiguous KV-cache block gathers and tensor copies "
                "can burn scarce unified memory bandwidth."
            ),
        })

    if elem_pct >= 20.0:
        findings.append({
            "severity": "warning",
            "code": "UNFUSED_ELEMENTWISE",
            "title": f"Unfused Elementwise Overhead ({elem_pct:.1f}% of GPU time)",
            "metric": f"{elem_pct:.1f}% GPU time",
            "detail": (
                "Memory-bound unfused elementwise kernels read and rewrite intermediate activation tensors to DRAM "
                "multiple times per layer. Fusing them into adjacent norm/GEMM/activation kernels cuts DRAM traffic."
            ),
        })

    if gemm_pct > 0 and gemm_pct < 50.0 and ov["dispatch_count"] >= 20:
        findings.append({
            "severity": "info",
            "code": "LOW_MATMUL_SHARE",
            "title": f"MatMul / Linear Share is only {gemm_pct:.1f}% of GPU time",
            "metric": f"{gemm_pct:.1f}% GEMM/QMM",
            "detail": (
                "In well-optimized LLM inference on Apple Silicon, quantized/dense MatMul + Attention typically "
                "account for 70–88% of GPU time. A lower share indicates overhead in norms, copies, sampling, or unfused ops."
            ),
        })

    if ov["alloc_count"] >= 25 and (ov["allocs_per_sec"] >= 200.0 or ov["alloc_mb_per_sec"] >= 1024.0):
        findings.append({
            "severity": "warning",
            "code": "ALLOC_CHURN",
            "title": f"High Metal Buffer Allocation Churn ({ov['allocs_per_sec']:.0f} allocs/s)",
            "metric": f"{ov['alloc_count']} allocs / {ov['free_count']} frees (Peak VRAM {ov['peak_dev_alloc_mb']:.1f} MB)",
            "detail": (
                "Frequent MTLDevice newBuffer calls trigger kernel-mode page-table updates and GPU TLB/heap pressure. "
                "Pre-planned static memory arenas (like Splash's memory planner) avoid runtime allocation churn."
            ),
        })

    if ov["cb_count"] >= 10 and ov["cb_avg_us"] < 300.0 and ov["dispatches_per_cb"] < 4.0:
        findings.append({
            "severity": "warning",
            "code": "SMALL_COMMAND_BUFFERS",
            "title": f"Fine-Grained Command Buffers (avg {ov['cb_avg_us']:.0f} µs, {ov['dispatches_per_cb']:.1f} dispatches/CB)",
            "metric": f"{ov['cb_count']} CBs",
            "detail": (
                "Committing tiny command buffers incurs repeated Metal kernel-driver submission overhead "
                f"(avg queue latency {ov['queue_lat_avg_us']:.0f} µs). Batching more layer dispatches per command buffer reduces submission tax."
            ),
        })

    if system_telemetry:
        th_code = system_telemetry.get("thermal_state_code")
        if th_code is not None and th_code >= 2:
            findings.append({
                "severity": "critical" if th_code >= 3 else "warning",
                "code": "THERMAL_THROTTLING",
                "title": f"Apple Silicon Thermal Throttling ({system_telemetry.get('thermal_state_peak')})",
                "metric": f"NSProcessInfo.thermalState = {th_code}",
                "detail": "macOS reported elevated thermal pressure during profiling; GPU/CPU clocks may be reduced, skewing latency and throughput.",
                "evidence": f"Peak thermal state: {system_telemetry.get('thermal_state_peak')} (measured via NSProcessInfo.thermalState).",
                "confidence": "high",
                "possible_cause": "Sustained high GPU/ANE load or restricted airflow causing macOS thermal management to downclock.",
                "suggested_optimization": "Allow cooldown between benchmark runs or validate thermal steadiness before A/B comparisons.",
                "assumptions": "Exact GPU clock frequency in MHz requires privileged powermetrics and is not sampled unprivileged.",
            })
        vm_code = system_telemetry.get("vm_pressure_code")
        if vm_code is not None and vm_code >= 2:
            findings.append({
                "severity": "critical" if vm_code >= 4 else "warning",
                "code": "VM_MEMORY_PRESSURE",
                "title": f"macOS Unified Memory Pressure ({system_telemetry.get('vm_pressure_peak')})",
                "metric": f"vm_pressure={vm_code}, pageins={system_telemetry.get('pageins_delta', 0)}",
                "detail": "macOS VM pressure reached warning/critical levels during GPU execution; unified memory paging severely degrades decode latency.",
                "evidence": f"sysctl kern.memorystatus_vm_pressure_level={vm_code}, pageins delta={system_telemetry.get('pageins_delta', 0)}.",
                "confidence": "high",
                "possible_cause": "Model weights + KV cache + host apps exceed physical unified RAM.",
                "suggested_optimization": "Lower KV cache budget, reduce max context/batch size, or use a more compact quantization.",
                "assumptions": "VM pressure reflects system-wide unified memory, including background applications.",
            })

    # Ensure every diagnostic carries structured 6-field evidence metadata
    _DEFAULT_CONF = {
        "GPU_STARVATION": ("high", "Host CPU submission delay or synchronous waits starve the Metal GPU queue.", "Pipeline next step encoding asynchronously before waiting on previous step.", "Measured via hardware GPU timestamps vs CPU commit timestamps."),
        "SYNC_STALLS": ("high", "Frequent waitUntilCompleted/waitUntilScheduled calls drain the GPU pipeline.", "Double-buffer command buffers and only synchronize at token/host-readback boundaries.", "Measured on CLOCK_UPTIME_RAW via post-wait sync records."),
        "HIGH_REGISTER_PRESSURE": ("medium", "High per-thread register usage causes the Metal compiler to cap threads/threadgroup.", "Reduce live accumulators, tile sizes, or loop unrolling to raise SIMDgroup residency.", "Derived from compiler maxTotalThreadsPerThreadgroup; actual hardware achieved occupancy is not exposed via public Metal."),
        "MICRO_KERNELS": ("high", "High ratio of short (<20 µs) kernels amplifies command-encoding and DRAM round-trip overhead.", "Fuse adjacent elementwise/norm/activation ops into single compute kernels.", "Measured via hardware per-dispatch timestamps."),
        "SCALAR_DISPATCHES": ("high", "Dispatches with <32 threads under-utilize Apple's 32-lane SIMD groups.", "Batch small scalar ops or keep tiny control updates on CPU/fused kernels.", "Derived from exact dispatch thread counts vs threadExecutionWidth=32."),
        "MEMORY_COPY_TAX": ("medium", "Non-compute copy/transpose/scatter/blit ops consume substantial GPU time.", "Use contiguous KV layouts, in-place projections, or zero-copy views.", "Based on kernel name classification and GPU execution time."),
        "ALLOC_CHURN": ("high", "Repeated runtime Metal buffer allocations incur page-table and allocator overhead.", "Pre-allocate static MTLHeap arenas or reuse scratch buffers across steps.", "Measured directly from hooked MTLDevice/MTLHeap buffer allocation calls."),
    }
    for f in findings:
        if "confidence" not in f:
            conf, cause, opt, assump = _DEFAULT_CONF.get(
                f.get("code", ""),
                ("medium", "Observed pipeline or kernel efficiency anomaly.", "Inspect Kernel Details and Timeline around top hotspots.", "See Metric Provenance tags for hardware vs estimated signals."),
            )
            f["observed_metric"] = f.get("metric", "")
            f["evidence"] = f.get("detail", "")
            f["confidence"] = conf
            f["possible_cause"] = cause
            f["suggested_optimization"] = opt
            f["assumptions"] = assump
        elif "observed_metric" not in f:
            f["observed_metric"] = f.get("metric", "")

    return findings


def diff_traces(analysis_a: dict[str, Any], analysis_b: dict[str, Any]) -> dict[str, Any]:
    """Compare Trace A (e.g. vllm-metal) vs Trace B (e.g. splash) head-to-head."""
    oa = analysis_a["overview"]
    ob = analysis_b["overview"]

    def ratio(a: float, b: float) -> float | None:
        if b == 0:
            return None
        return a / b

    metrics = [
        ("GPU Span (ms)", oa["gpu_span_ms"], ob["gpu_span_ms"], "lower"),
        ("GPU Active Time (ms)", oa["gpu_active_ms"], ob["gpu_active_ms"], "lower"),
        ("GPU Idle Bubble Time (ms)", oa["gpu_idle_ms"], ob["gpu_idle_ms"], "lower"),
        ("GPU Active Utilization (%)", oa["gpu_util_span_pct"], ob["gpu_util_span_pct"], "higher"),
        ("CPU-Starved Bubble Time (ms)", oa["cpu_starved_ms"], ob["cpu_starved_ms"], "lower"),
        ("Command Buffers", oa["cb_count"], ob["cb_count"], "neutral"),
        ("Total Kernel Dispatches", oa["dispatch_count"], ob["dispatch_count"], "lower"),
        ("Dispatches / Command Buffer", oa["dispatches_per_cb"], ob["dispatches_per_cb"], "higher"),
        ("Avg CB Duration (µs)", oa["cb_avg_us"], ob["cb_avg_us"], "neutral"),
        ("Avg Queue Latency (µs)", oa["queue_lat_avg_us"], ob["queue_lat_avg_us"], "lower"),
        ("Max GPU Bubble (µs)", oa["bubble_max_us"], ob["bubble_max_us"], "lower"),
        ("Sync Waits Total (ms)", oa["sync_wait_total_ms"], ob["sync_wait_total_ms"], "lower"),
        ("Peak Metal VRAM (MB)", oa["peak_dev_alloc_mb"], ob["peak_dev_alloc_mb"], "lower"),
        ("Buffer Allocations", oa["alloc_count"], ob["alloc_count"], "lower"),
        ("Allocated MB", oa["alloc_mb"], ob["alloc_mb"], "lower"),
        ("Blit Transfers (MB)", oa["blit_mb"], ob["blit_mb"], "lower"),
    ]
    if oa.get("hw_dev_util_avg_pct") is not None or ob.get("hw_dev_util_avg_pct") is not None:
        metrics.append((
            "HW GPU Device Util Avg (%)",
            float(oa.get("hw_dev_util_avg_pct") or 0.0),
            float(ob.get("hw_dev_util_avg_pct") or 0.0),
            "higher",
        ))

    metric_rows = []
    for label, va, vb, better in metrics:
        metric_rows.append({
            "metric": label,
            "a": va,
            "b": vb,
            "delta": va - vb,
            "ratio_a_over_b": ratio(va, vb),
            "better": better,
        })

    cat_a = {c["category"]: c for c in analysis_a["categories"]}
    cat_b = {c["category"]: c for c in analysis_b["categories"]}
    all_cats = sorted(
        set(cat_a.keys()) | set(cat_b.keys()),
        key=lambda k: max(cat_a.get(k, {}).get("total_ms", 0.0), cat_b.get(k, {}).get("total_ms", 0.0)),
        reverse=True,
    )
    category_rows = []
    for cat in all_cats:
        ca = cat_a.get(cat, {"total_ms": 0.0, "calls": 0, "pct_gpu": 0.0})
        cb = cat_b.get(cat, {"total_ms": 0.0, "calls": 0, "pct_gpu": 0.0})
        category_rows.append({
            "category": cat,
            "color": CATEGORY_COLORS.get(cat, "#64748b"),
            "a_ms": ca["total_ms"],
            "b_ms": cb["total_ms"],
            "delta_ms": ca["total_ms"] - cb["total_ms"],
            "a_calls": ca["calls"],
            "b_calls": cb["calls"],
            "a_pct": ca["pct_gpu"],
            "b_pct": cb["pct_gpu"],
        })

    takeaways: list[str] = []
    span_delta = oa["gpu_span_ms"] - ob["gpu_span_ms"]
    idle_delta = oa["gpu_idle_ms"] - ob["gpu_idle_ms"]
    active_delta = oa["gpu_active_ms"] - ob["gpu_active_ms"]

    if abs(span_delta) > 0.01:
        slower = oa["name"] if span_delta > 0 else ob["name"]
        faster = ob["name"] if span_delta > 0 else oa["name"]
        speedup = (
            (oa["gpu_span_ms"] / ob["gpu_span_ms"])
            if (span_delta > 0 and ob["gpu_span_ms"] > 0)
            else ((ob["gpu_span_ms"] / oa["gpu_span_ms"]) if oa["gpu_span_ms"] > 0 else 1.0)
        )
        takeaways.append(
            f"{faster} completes the GPU span {speedup:.2f}x faster than {slower} "
            f"({min(oa['gpu_span_ms'], ob['gpu_span_ms']):.2f} ms vs {max(oa['gpu_span_ms'], ob['gpu_span_ms']):.2f} ms)."
        )
        if abs(idle_delta) > abs(active_delta):
            takeaways.append(
                f"Primary bottleneck is GPU IDLE BUBBLES / HOST OVERHEAD: "
                f"{abs(idle_delta):.2f} ms of the {abs(span_delta):.2f} ms gap comes from GPU sitting idle "
                f"({oa['gpu_util_span_pct']:.1f}% vs {ob['gpu_util_span_pct']:.1f}% utilization), "
                f"compared to {abs(active_delta):.2f} ms from actual GPU compute time."
            )
        else:
            takeaways.append(
                f"Primary bottleneck is GPU KERNEL EFFICIENCY: "
                f"{abs(active_delta):.2f} ms of the {abs(span_delta):.2f} ms gap comes from active GPU execution time "
                f"({oa['gpu_active_ms']:.2f} ms vs {ob['gpu_active_ms']:.2f} ms), "
                f"while idle bubbles contribute {abs(idle_delta):.2f} ms."
            )

    if oa["dispatch_count"] > 0 and ob["dispatch_count"] > 0:
        d_ratio = oa["dispatch_count"] / ob["dispatch_count"]
        if d_ratio >= 1.5 or d_ratio <= 0.67:
            takeaways.append(
                f"Kernel fusion gap: {oa['name']} launches {oa['dispatch_count']} dispatches vs "
                f"{ob['name']}'s {ob['dispatch_count']} ({d_ratio:.2f}x)."
            )

    if category_rows:
        top_cat = max(category_rows, key=lambda r: abs(r["delta_ms"]))
        if abs(top_cat["delta_ms"]) > 0.05:
            takeaways.append(
                f"Largest operator-category delta is '{top_cat['category']}': "
                f"{top_cat['a_ms']:.2f} ms ({top_cat['a_calls']} calls) vs "
                f"{top_cat['b_ms']:.2f} ms ({top_cat['b_calls']} calls)."
            )

    if oa["peak_dev_alloc_mb"] > 0 or ob["peak_dev_alloc_mb"] > 0:
        takeaways.append(
            f"Peak Metal VRAM: {oa['name']} reached {oa['peak_dev_alloc_mb']:.1f} MB "
            f"({oa['alloc_count']} allocs / {oa['free_count']} frees) vs {ob['name']}'s "
            f"{ob['peak_dev_alloc_mb']:.1f} MB ({ob['alloc_count']} allocs / {ob['free_count']} frees)."
        )

    # Per-kernel comparison across captures (Trace A vs Trace B)
    ka_map = {k["name"]: k for k in analysis_a.get("kernels") or ()}
    kb_map = {k["name"]: k for k in analysis_b.get("kernels") or ()}
    all_knames = sorted(
        set(ka_map.keys()) | set(kb_map.keys()),
        key=lambda n: abs(ka_map.get(n, {}).get("total_ms", 0.0) - kb_map.get(n, {}).get("total_ms", 0.0)),
        reverse=True,
    )
    kernel_diffs: list[dict[str, Any]] = []
    for kname in all_knames[:60]:
        ka = ka_map.get(kname)
        kb = kb_map.get(kname)
        a_ms = ka["total_ms"] if ka else 0.0
        b_ms = kb["total_ms"] if kb else 0.0
        a_avg = ka["avg_us"] if ka else 0.0
        b_avg = kb["avg_us"] if kb else 0.0
        kernel_diffs.append({
            "name": kname,
            "category": (ka or kb)["category"],
            "a_ms": round(a_ms, 4),
            "b_ms": round(b_ms, 4),
            "delta_ms": round(a_ms - b_ms, 4),
            "a_calls": ka["calls"] if ka else 0,
            "b_calls": kb["calls"] if kb else 0,
            "a_avg_us": round(a_avg, 2),
            "b_avg_us": round(b_avg, 2),
            "speedup_b_over_a": round(a_avg / b_avg, 2) if (a_avg > 0 and b_avg > 0) else None,
        })

    regressions = detect_regressions(analysis_a, analysis_b)
    return {
        "name_a": oa["name"],
        "name_b": ob["name"],
        "metrics": metric_rows,
        "categories": category_rows,
        "kernel_diffs": kernel_diffs,
        "regressions": regressions,
        "takeaways": takeaways,
    }


def build_ui_payload(bundle: TraceBundle, analysis: dict[str, Any], max_timeline_items: int = 25000) -> dict[str, Any]:
    """Build compact JSON payload for the Nsight-style interactive HTML5 Canvas UI."""
    t0 = bundle.t0_ns
    t_end = bundle.t_end_ns
    span_ms = max(0.001, (t_end - t0) / 1e6)

    def ms(ns: int) -> float:
        return (ns - t0) / 1e6

    cb_bars = []
    for cb in bundle.command_buffers[:max_timeline_items]:
        gs, ge = int(cb.get("gpu_start_ns", 0)), int(cb.get("gpu_end_ns", 0))
        cs, cm = int(cb.get("created_ns", 0)), int(cb.get("commit_ns", 0))
        sc = int(cb.get("scheduled_ns", 0))
        ws, we = int(cb.get("wait_start_ns", 0)), int(cb.get("wait_end_ns", 0))
        cb_bars.append({
            "id": cb.get("id"),
            "pid": cb.get("pid"),
            "qid": cb.get("qid", 1),
            "mtl4": bool(cb.get("mtl4")),
            "label": cb.get("label") or f"CB #{cb.get('id')}",
            "enc_count": cb.get("enc_count", 0),
            "disp_count": cb.get("disp_count", 0),
            "gpu_s": ms(gs) if gs > 0 else None,
            "gpu_e": ms(ge) if ge > 0 else None,
            "cpu_s": ms(cs) if cs > 0 else None,
            "commit": ms(cm) if cm > 0 else None,
            "sched": ms(sc) if sc > 0 else None,
            "wait_s": ms(ws) if ws > 0 else None,
            "wait_e": ms(we) if we > 0 else None,
            "wait_kind": cb.get("wait_kind"),
            "inflight": cb.get("inflight_at_commit"),
            "timing_scope": cb.get("timing_scope"),
            "corr_id": cb.get("corr_id"),
            "active_range": cb.get("active_range"),
            "req_id": cb.get("req_id"),
            "error": cb.get("error"),
            "events": cb.get("events"),
            "native_stack": cb.get("native_stack"),
        })

    enc_bars = []
    for enc in bundle.encoders[:max_timeline_items]:
        gs, ge = int(enc.get("gpu_start_ns", 0)), int(enc.get("gpu_end_ns", 0))
        if not (ge > gs > 0):
            continue
        kind = enc.get("kind", "compute")
        dispatches = enc.get("dispatches") or []
        blits = enc.get("blits") or []
        max_tg_d = None
        tg_mem_d = 0
        texs_d = 0
        samplers_d = 0
        args_d = 0
        indirect_d = False
        if kind == "blit":
            cat = "Blit / DMA"
            b_bytes = sum(int(b.get("bytes", 0)) for b in blits)
            name = f"Blit ({len(blits)} ops, {b_bytes / (1024*1024):.2f} MB)"
            grid = tg = None
            threads = 0
            bound_bytes = b_bytes
            disp_list = []
        elif len(dispatches) == 1:
            d = dispatches[0]
            name = str(d.get("k") or "kernel")
            cat = classify_kernel(name, "compute")
            grid = d.get("grid")
            tg = d.get("tg")
            threads = d.get("threads", 0)
            bound_bytes = d.get("bytes", 0)
            max_tg_d = d.get("max_tg")
            tg_mem_d = int(d.get("tg_mem", 0))
            texs_d = int(d.get("texs", 0))
            samplers_d = int(d.get("samplers", 0))
            args_d = int(d.get("args", 0))
            indirect_d = bool(d.get("indirect", False))
            disp_list = [name]
        elif len(dispatches) > 1:
            cat_counts: dict[str, int] = defaultdict(int)
            for d in dispatches:
                cat_counts[classify_kernel(str(d.get("k") or ""), "compute")] += 1
            cat = max(cat_counts.items(), key=lambda kv: kv[1])[0]
            name = f"Pass ({len(dispatches)} kernels: {dispatches[0].get('k', '')})"
            grid = tg = None
            threads = sum(int(d.get("threads", 0)) for d in dispatches)
            bound_bytes = sum(int(d.get("bytes", 0)) for d in dispatches)
            disp_list = [str(d.get("k") or "") for d in dispatches[:30]]
        else:
            cat = "Other / RNG"
            name = enc.get("label") or f"Pass #{enc.get('enc_id')}"
            grid = tg = None
            threads = 0
            bound_bytes = 0
            disp_list = []

        enc_bars.append({
            "id": enc.get("enc_id"),
            "cb_id": enc.get("cb_id"),
            "pid": enc.get("pid"),
            "kind": kind,
            "name": name,
            "cat": cat,
            "color": CATEGORY_COLORS.get(cat, "#64748b"),
            "s": ms(gs),
            "e": ms(ge),
            "dur_us": (ge - gs) / 1e3,
            "n_disp": len(dispatches),
            "exact": len(dispatches) == 1 and not enc.get("estimated_gpu_time", False),
            "grid": grid,
            "tg": tg,
            "threads": threads,
            "bytes": bound_bytes,
            "max_tg": max_tg_d,
            "tg_mem": tg_mem_d,
            "texs": texs_d,
            "samplers": samplers_d,
            "args": args_d,
            "indirect": indirect_d,
            "perturbation": enc.get("perturbation") or ("encoder_split_serial" if enc.get("split") else "none"),
            "timing_scope": enc.get("timing_scope"),
            "fences": enc.get("fences"),
            "kernels": disp_list,
        })

    range_bars = [
        {
            "name": r.get("name", "range"),
            "cat": r.get("cat", "user"),
            "pid": r.get("pid", 0),
            "s": ms(int(r["start_ns"])),
            "e": ms(int(r["end_ns"])),
        }
        for r in bundle.ranges[:5000]
        if int(r.get("end_ns", 0)) > int(r.get("start_ns", 0)) > 0
    ]

    mark_pts = [
        {"name": m.get("name", "mark"), "meta": m.get("meta"), "t": ms(int(m["ts_ns"]))}
        for m in bundle.marks[:5000]
        if int(m.get("ts_ns", 0)) > 0
    ]

    # CPU Python stack samples tagged with whether they landed inside a GPU idle bubble
    merged_gpu = _merge_intervals([
        (int(cb.get("gpu_start_ns", 0)), int(cb.get("gpu_end_ns", 0)))
        for cb in bundle.command_buffers
        if int(cb.get("gpu_end_ns", 0)) > int(cb.get("gpu_start_ns", 0)) > 0
    ])
    active_starts = [s for s, _ in merged_gpu]
    gpu_s0 = merged_gpu[0][0] if merged_gpu else 0
    gpu_e0 = merged_gpu[-1][1] if merged_gpu else 0

    step_py = max(1, len(bundle.pystacks) // 4000)
    stack_pts = []
    for s in bundle.pystacks[::step_py]:
        ts = int(s.get("ts_ns", 0))
        frames = s.get("frames") or []
        if ts < t0 or ts > t_end or not frames:
            continue
        in_gpu_window = gpu_s0 <= ts <= gpu_e0
        in_active = _ts_in_intervals(ts, active_starts, merged_gpu) >= 0
        stack_pts.append({
            "t": ms(ts),
            "pid": s.get("pid", 0),
            "kind": "python",
            "in_bubble": bool(in_gpu_window and not in_active),
            "leaf": frames[0],
            "frames": frames[:10],
        })

    step_nat = max(1, len(bundle.natstacks) // 4000)
    for s in bundle.natstacks[::step_nat]:
        ts = int(s.get("ts_ns", 0))
        frames = s.get("frames") or []
        if ts < t0 or ts > t_end or not frames:
            continue
        in_gpu_window = gpu_s0 <= ts <= gpu_e0
        in_active = _ts_in_intervals(ts, active_starts, merged_gpu) >= 0
        stack_pts.append({
            "t": ms(ts),
            "pid": s.get("pid", 0),
            "kind": "native",
            "sample_kind": s.get("sample_kind") or "sigprof",
            "thread_state": s.get("thread_state") or "running",
            "in_bubble": bool(in_gpu_window and not in_active),
            "leaf": frames[0],
            "frames": frames[:10],
        })
    stack_pts.sort(key=lambda x: x["t"])

    # Live Metal VRAM time series (merge alloc, free, mem, cb dev_alloc_bytes points)
    vram_raw: list[tuple[int, float]] = []
    for ev in bundle.mem_samples:
        if ev.get("dev_alloc_bytes", 0) > 0:
            vram_raw.append((int(ev["ts_ns"]), ev["dev_alloc_bytes"] / (1024 * 1024)))
    for ev in bundle.allocs:
        if ev.get("dev_alloc_bytes", 0) > 0:
            vram_raw.append((int(ev["ts_ns"]), ev["dev_alloc_bytes"] / (1024 * 1024)))
    for ev in bundle.frees:
        if ev.get("dev_alloc_bytes", 0) > 0:
            vram_raw.append((int(ev["ts_ns"]), ev["dev_alloc_bytes"] / (1024 * 1024)))
    for cb in bundle.command_buffers:
        ts = int(cb.get("commit_ns") or cb.get("gpu_end_ns") or 0)
        if ts > 0 and cb.get("dev_alloc_bytes", 0) > 0:
            vram_raw.append((ts, cb["dev_alloc_bytes"] / (1024 * 1024)))
    vram_raw.sort(key=lambda x: x[0])
    step_v = max(1, len(vram_raw) // 600)
    vram_series = [
        {"t": ms(ts), "mb": round(mb, 2)}
        for ts, mb in vram_raw[::step_v]
        if t0 <= ts <= t_end
    ]

    # Hardware GPU telemetry time series
    step_tm = max(1, len(bundle.telemetry) // 600)
    telem_series = [
        {
            "t": ms(int(tm["ts_ns"])),
            "dev_util": max(0, int(tm.get("dev_util_pct", 0))),
            "ren_util": max(0, int(tm.get("ren_util_pct", 0))),
            "in_use_mb": round(int(tm.get("sys_in_use_bytes", 0)) / (1024 * 1024), 1),
            "rss_mb": round(int(tm.get("rss_bytes", 0)) / (1024 * 1024), 1),
        }
        for tm in bundle.telemetry[::step_tm]
        if t0 <= int(tm.get("ts_ns", 0)) <= t_end
    ]

    # Reconstruct 3D Memory & Acceleration Structure blocks (alloc <-> free paired by buf_id)
    free_by_buf: dict[tuple[int, int], int] = {}
    for fr in bundle.frees:
        bid = int(fr.get("buf_id", 0))
        if bid > 0:
            free_by_buf[(int(fr.get("pid", 0)), bid)] = int(fr.get("ts_ns", 0))

    raw_blocks: list[dict[str, Any]] = []
    for idx, al in enumerate(bundle.allocs):
        pid = int(al.get("pid", 0))
        bid = int(al.get("buf_id", 0)) or (idx + 1)
        ts_a = int(al.get("ts_ns", 0))
        if ts_a <= 0:
            continue
        ts_f = free_by_buf.get((pid, bid), 0)
        freed = ts_f > ts_a
        s_ms = max(0.0, ms(ts_a))
        e_ms = min(span_ms, ms(ts_f)) if freed else span_ms
        if e_ms < s_ms:
            e_ms = s_ms
        life_ms = max(0.0, e_ms - s_ms)
        b_bytes = int(al.get("bytes", 0))
        mb = b_bytes / (1024 * 1024)
        kind = str(al.get("kind", "empty"))
        mode = str(al.get("mode", "shared"))
        gpu_addr = int(al.get("gpu_addr", 0))
        preexisting = bool(al.get("preexisting", False))
        label = str(al.get("label") or "")

        if kind == "accel_struct":
            mcat = "Accel Structure"
        elif kind == "heap":
            mcat = "MTLHeap Arena"
        elif mb >= 16.0 or (preexisting and mb >= 4.0) or "weight" in label.lower():
            mcat = "Weights / Large"
        elif freed and life_ms < span_ms * 0.55 and not preexisting:
            mcat = "Scratch / Transient"
        elif mb >= 1.0 or "kv" in label.lower() or "cache" in label.lower():
            mcat = "KV / Medium"
        else:
            mcat = "Small / Fragmented"

        raw_blocks.append({
            "id": bid,
            "pid": pid,
            "gpu_addr": gpu_addr,
            "gpu_addr_hex": f"0x{gpu_addr:x}" if gpu_addr > 0 else "n/a",
            "bytes": b_bytes,
            "mb": round(mb, 4),
            "mode": mode,
            "kind": kind,
            "heap_backed": kind == "heap_buf",
            "cat": mcat,
            "label": label,
            "preexisting": preexisting,
            "start_ms": round(s_ms, 4),
            "end_ms": round(e_ms, 4),
            "lifetime_ms": round(life_ms, 4),
            "freed": freed,
        })

    # Keep top 1200 blocks (prioritizing accel structs, heaps, and largest allocations) for crisp 60fps 3D view
    if len(raw_blocks) > 1200:
        priority = sorted(
            raw_blocks,
            key=lambda b: (
                2 if b["cat"] == "Accel Structure" else (1 if b["cat"] == "MTLHeap Arena" else 0),
                b["bytes"],
            ),
            reverse=True,
        )
        memory_blocks = priority[:1200]
    else:
        memory_blocks = raw_blocks

    step_hwc = max(1, len(bundle.hw_counters) // 500)
    hw_counter_series = [
        {
            "t": ms(int(r.get("ts_ns", t0))) if int(r.get("ts_ns", 0)) >= t0 else 0.0,
            "schema": r.get("schema", "xctrace"),
            "metrics": r.get("metrics") or {},
        }
        for r in bundle.hw_counters[::step_hwc]
    ]

    return {
        "analysis": analysis,
        "timeline": {
            "span_ms": span_ms,
            "cb_bars": cb_bars,
            "enc_bars": enc_bars,
            "bubbles": analysis["top_bubbles"],
            "ranges": range_bars,
            "marks": mark_pts,
            "stack_pts": stack_pts,
            "vram_series": vram_series,
            "telem_series": telem_series,
            "hw_counter_series": hw_counter_series,
            "memory_blocks": memory_blocks,
            "truncated": len(bundle.command_buffers) > max_timeline_items or len(bundle.encoders) > max_timeline_items,
        },
        "category_colors": CATEGORY_COLORS,
    }
