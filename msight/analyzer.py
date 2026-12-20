"""Nsight-style Metal GPU performance analysis, bubble-stack correlation, VRAM, telemetry, and diff engine."""

from __future__ import annotations

import bisect
import math
import re
from collections import Counter, defaultdict
from typing import Any

from .trace import TraceBundle

CATEGORY_COLORS: dict[str, str] = {
    "GEMM / Linear": "#4f8cff",
    "Quantized MatMul": "#2dd4bf",
    "Attention / KV": "#a855f7",
    "Norm (RMS/Layer)": "#f59e0b",
    "RoPE / PosEmb": "#ec4899",
    "Activation": "#10b981",
    "Softmax / Sample": "#f97316",
    "Reduction": "#06b6d4",
    "Memory / Copy": "#ef4444",
    "Quant / Cast": "#84cc16",
    "Elementwise": "#6366f1",
    "Blit / DMA": "#f43f5e",
    "Other / RNG": "#64748b",
}

_CATEGORY_RULES: list[tuple[str, re.Pattern[str]]] = [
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
            "native_stack": b["next_native_stack"],
        })
    bubble_durs = sorted(b["dur_us"] for b in bubbles)

    # Command buffer stats & CPU sync waits
    cb_durs_us: list[float] = []
    queue_lat_us: list[float] = []
    encode_durs_us: list[float] = []
    wait_durs_us: list[float] = []
    disps_per_cb: list[int] = []
    total_wait_ns = 0
    sync_cb_count = 0

    for cb in bundle.command_buffers:
        gs, ge = int(cb.get("gpu_start_ns", 0)), int(cb.get("gpu_end_ns", 0))
        cs, cm = int(cb.get("created_ns", 0)), int(cb.get("commit_ns", 0))
        ws, we = int(cb.get("wait_start_ns", 0)), int(cb.get("wait_end_ns", 0))
        if ge > gs > 0:
            cb_durs_us.append((ge - gs) / 1e3)
            if cm > 0 and gs >= cm:
                queue_lat_us.append((gs - cm) / 1e3)
        if cm > cs > 0:
            encode_durs_us.append((cm - cs) / 1e3)
        if we > ws > 0:
            total_wait_ns += we - ws
            wait_durs_us.append((we - ws) / 1e3)
            sync_cb_count += 1
        disps_per_cb.append(int(cb.get("disp_count", 0)))

    cb_durs_us.sort()
    queue_lat_us.sort()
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

        is_exact = (n_disp == 1) and (enc_dur_us > 0) and not enc.get("estimated_gpu_time", False)
        per_disp_us = enc_dur_us / n_disp if n_disp > 0 else 0.0

        for d in dispatches:
            total_dispatches += 1
            if is_exact:
                exact_timed_dispatches += 1
                if per_disp_us < 20.0:
                    micro_kernels_lt20us += 1

            kname = str(d.get("k") or "unknown_kernel")
            cat = classify_kernel(kname, "compute")
            threads = int(d.get("threads", 0))
            tg = d.get("tg") or [1, 1, 1]
            tg_size = max(1, int(tg[0]) * int(tg[1]) * int(tg[2]))
            simd = max(1, int(d.get("simd", 32)))
            max_tg = max(1, int(d.get("max_tg", 1024)))
            bound_bytes = int(d.get("bytes", 0))
            tg_mem = int(d.get("tg_mem", 0))

            if threads > 0 and threads < simd:
                tiny_thread_dispatches += 1
            simd_groups = math.ceil(tg_size / simd)
            simd_eff = min(1.0, tg_size / (simd_groups * simd))
            if threads > 0 and threads < simd:
                simd_eff = threads / simd
            if simd_eff < 0.5:
                low_simd_dispatches += 1

            ks = kernel_stats.get(kname)
            if ks is None:
                ks = {
                    "name": kname,
                    "category": cat,
                    "color": CATEGORY_COLORS.get(cat, "#64748b"),
                    "calls": 0,
                    "exact_calls": 0,
                    "total_gpu_us": 0.0,
                    "durs_us": [],
                    "total_threads_sum": 0,
                    "tg_size_sum": 0,
                    "simd_eff_sum": 0.0,
                    "bound_bytes_sum": 0,
                    "tg_mem_max": 0,
                    "simd_width": simd,
                    "max_tg": max_tg,
                    "sample_grid": d.get("grid"),
                    "sample_tg": tg,
                }
                kernel_stats[kname] = ks

            ks["calls"] += 1
            if is_exact:
                ks["exact_calls"] += 1
            ks["total_gpu_us"] += per_disp_us
            ks["durs_us"].append(per_disp_us)
            ks["total_threads_sum"] += threads
            ks["tg_size_sum"] += tg_size
            ks["simd_eff_sum"] += simd_eff
            ks["bound_bytes_sum"] += bound_bytes
            if tg_mem > ks["tg_mem_max"]:
                ks["tg_mem_max"] = tg_mem

            cs = cat_stats[cat]
            cs["gpu_us"] += per_disp_us
            cs["calls"] += 1
            if is_exact:
                cs["exact_calls"] += 1
            cs["bytes"] += bound_bytes
            cs["color"] = CATEGORY_COLORS.get(cat, "#64748b")

    denom_gpu_us = max(1e-6, total_enc_gpu_us if total_enc_gpu_us > 0 else gpu_active_ns / 1e3)
    kernels_out: list[dict[str, Any]] = []
    for ks in kernel_stats.values():
        durs = sorted(ks["durs_us"])
        calls = ks["calls"]
        avg_us = ks["total_gpu_us"] / calls if calls else 0.0
        avg_bytes = ks["bound_bytes_sum"] / calls if calls else 0.0
        est_bw_gbs = (
            (avg_bytes / (avg_us * 1e-6)) / 1e9
            if (ks["exact_calls"] > 0 and avg_us > 0.1 and avg_bytes > 0)
            else None
        )
        kernels_out.append({
            "name": ks["name"],
            "category": ks["category"],
            "color": ks["color"],
            "calls": calls,
            "exact": ks["exact_calls"] == calls and calls > 0,
            "total_ms": ks["total_gpu_us"] / 1e3,
            "pct_gpu": 100.0 * ks["total_gpu_us"] / denom_gpu_us,
            "avg_us": avg_us,
            "min_us": durs[0] if durs else 0.0,
            "p50_us": _percentile(durs, 50),
            "p95_us": _percentile(durs, 95),
            "max_us": durs[-1] if durs else 0.0,
            "avg_threads": ks["total_threads_sum"] / calls if calls else 0.0,
            "avg_tg_size": ks["tg_size_sum"] / calls if calls else 0.0,
            "simd_eff_pct": 100.0 * ks["simd_eff_sum"] / calls if calls else 0.0,
            "avg_bound_mb": avg_bytes / (1024 * 1024),
            "est_bw_gbs": est_bw_gbs,
            "tg_mem_bytes": ks["tg_mem_max"],
            "sample_grid": ks["sample_grid"],
            "sample_tg": ks["sample_tg"],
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
        "process_count": len({int(m.get("pid", 0)) for m in bundle.metas} or {0}),
    }

    diagnostics = _generate_diagnostics(overview, categories_out, kernels_out, bubbles, bubble_hotspots)

    return {
        "overview": overview,
        "categories": categories_out,
        "kernels": kernels_out,
        "top_bubbles": bubbles[:50],
        "bubble_hotspots": bubble_hotspots,
        "cpu_hotspots": cpu_hotspots,
        "native_hotspots": native_hotspots,
        "diagnostics": diagnostics,
    }


def _generate_diagnostics(
    ov: dict[str, Any],
    categories: list[dict[str, Any]],
    kernels: list[dict[str, Any]],
    bubbles: list[dict[str, Any]],
    bubble_hotspots: list[dict[str, Any]],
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

    return {
        "name_a": oa["name"],
        "name_b": ob["name"],
        "metrics": metric_rows,
        "categories": category_rows,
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
            "wait_s": ms(ws) if ws > 0 else None,
            "wait_e": ms(we) if we > 0 else None,
            "wait_kind": cb.get("wait_kind"),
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
            "in_bubble": bool(in_gpu_window and not in_active),
            "leaf": frames[0],
            "frames": frames[:10],
        })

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
            "memory_blocks": memory_blocks,
            "truncated": len(bundle.command_buffers) > max_timeline_items or len(bundle.encoders) > max_timeline_items,
        },
        "category_colors": CATEGORY_COLORS,
    }
