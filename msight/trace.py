"""Trace loading, normalization, Perfetto export, and Xcode xctrace import."""

from __future__ import annotations

import bisect
import glob
import gzip
import io
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Iterator

try:
    from compression import zstd as _zstd  # Python 3.14+ stdlib
except Exception:
    _zstd = None

# Sentinel value matching Metal's MTLCounterErrorValue (~0ULL)
MTL_COUNTER_ERROR_VALUE = (1 << 64) - 1


def calibrate_gpu_tick(
    raw_tick: int,
    anchors: list[tuple[int, int, int]],
    default_freq_hz: int = 0,
    tick_domain: str = "mtl3_sample_ts",
) -> int:
    """Convert a Metal GPU timestamp into CLOCK_UPTIME_RAW nanoseconds via piecewise-linear calibration.

    Empirically verified on Apple Silicon (macOS 27.2 / M5):
    - `mtl3_sample_ts` (`MTLCounterSampleBuffer` & `sampleTimestamps:`): GPU counter values are in the
      `sampleTimestamps:` domain (1 GHz nanoseconds on Apple Silicon). Piecewise-linear interpolation
      between `(gpu_ts, cpu_ns)` anchors eliminates static offset and thermal/PLL drift.
    - `mtl4_raw_freq` (`MTL4CounterHeap`): raw hardware ticks running at `MTLDevice.queryTimestampFrequency`
      (24 MHz on Apple Silicon). Scaled by `1e9 / freq_hz` into GPU nanoseconds first, then mapped
      through the same piecewise-linear `(gpu_ts, cpu_ns)` anchors.
    """
    if raw_tick <= 0 or raw_tick >= MTL_COUNTER_ERROR_VALUE:
        return 0
    if not anchors:
        return 0

    if tick_domain == "mtl4_raw_freq":
        freq = anchors[0][2] or default_freq_hz
        if freq > 0:
            gpu_ns = (raw_tick * 1_000_000_000) // freq
        else:
            gpu_ns = raw_tick
    else:
        gpu_ns = raw_tick

    if len(anchors) == 1:
        g0, c0, _ = anchors[0]
        res = c0 + (gpu_ns - g0)
        return res if res > 0 else 0

    gpu_ticks = [a[0] for a in anchors]
    idx = bisect.bisect_right(gpu_ticks, gpu_ns) - 1
    if idx < 0:
        g0, c0, _ = anchors[0]
        g1, c1, _ = anchors[1]
    elif idx >= len(anchors) - 1:
        g0, c0, _ = anchors[-2]
        g1, c1, _ = anchors[-1]
    else:
        g0, c0, _ = anchors[idx]
        g1, c1, _ = anchors[idx + 1]

    dg = g1 - g0
    dc = c1 - c0
    if dg > 0 and dc > 0:
        res = c0 + ((gpu_ns - g0) * dc) // dg
        return res if res > 0 else 0

    res = c0 + (gpu_ns - g0)
    return res if res > 0 else 0


@dataclass
class TraceBundle:
    path: str
    name: str
    metas: list[dict[str, Any]] = field(default_factory=list)
    command_buffers: list[dict[str, Any]] = field(default_factory=list)
    encoders: list[dict[str, Any]] = field(default_factory=list)
    allocs: list[dict[str, Any]] = field(default_factory=list)
    frees: list[dict[str, Any]] = field(default_factory=list)
    mem_samples: list[dict[str, Any]] = field(default_factory=list)
    pystacks: list[dict[str, Any]] = field(default_factory=list)
    natstacks: list[dict[str, Any]] = field(default_factory=list)
    hw_counters: list[dict[str, Any]] = field(default_factory=list)
    telemetry: list[dict[str, Any]] = field(default_factory=list)
    ranges: list[dict[str, Any]] = field(default_factory=list)
    marks: list[dict[str, Any]] = field(default_factory=list)
    tokens: list[dict[str, Any]] = field(default_factory=list)
    stats: list[dict[str, Any]] = field(default_factory=list)
    clock_anchors: list[dict[str, Any]] = field(default_factory=list)
    residency_events: list[dict[str, Any]] = field(default_factory=list)
    shared_events: list[dict[str, Any]] = field(default_factory=list)
    queue_events: list[dict[str, Any]] = field(default_factory=list)
    framework_events: list[dict[str, Any]] = field(default_factory=list)
    shader_sources: dict[str, str] = field(default_factory=dict)
    pso_reflections: dict[str, dict[str, Any]] = field(default_factory=dict)
    t0_ns: int = 0
    t_end_ns: int = 0

    @property
    def device(self) -> str:
        for m in self.metas:
            if m.get("device"):
                return str(m["device"])
        return "Apple Silicon GPU"

    @property
    def per_dispatch(self) -> bool:
        return any(bool(m.get("per_dispatch")) for m in self.metas) or any(
            bool(e.get("split")) for e in self.encoders
        )

    @property
    def has_hw_timestamps(self) -> bool:
        return any(bool(m.get("has_hw_timestamps")) for m in self.metas) or any(
            (e.get("gpu_end_ns", 0) > e.get("gpu_start_ns", 0)) for e in self.encoders
        )


def _discover_jsonl_files(path: str) -> list[str]:
    if os.path.isdir(path):
        found: list[str] = []
        for pat in ("*.jsonl", "*.jsonl.zst", "*.jsonl.gz"):
            found.extend(glob.glob(os.path.join(path, pat)))
        return sorted(found)
    if os.path.isfile(path):
        return [path]
    raise FileNotFoundError(f"Trace path not found: {path}")


def _iter_trace_lines(fp: str) -> Iterator[str]:
    """Stream lines from raw .jsonl, .jsonl.gz, or .jsonl.zst without loading the whole file."""
    if fp.endswith(".gz"):
        with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                yield line
    elif fp.endswith(".zst"):
        if _zstd is None:
            raise RuntimeError(f"Cannot read {fp}: Python zstd support requires Python 3.14+ (compression.zstd).")
        with open(fp, "rb") as raw_f:
            with _zstd.ZstdFile(raw_f, "rb") as zf:
                with io.TextIOWrapper(zf, encoding="utf-8", errors="replace") as tf:
                    for line in tf:
                        yield line
    else:
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                yield line


def compress_trace_dir(trace_dir: str, codec: str = "zstd", remove_raw: bool = False) -> list[str]:
    """Compress raw .jsonl files inside a trace directory into .jsonl.zst (or .jsonl.gz)."""
    if codec == "zstd" and _zstd is None:
        codec = "gzip"
    out_files: list[str] = []
    for raw_path in sorted(glob.glob(os.path.join(trace_dir, "*.jsonl"))):
        if codec == "zstd":
            dst = raw_path + ".zst"
            with open(raw_path, "rb") as fin, open(dst, "wb") as fout:
                with _zstd.ZstdFile(fout, "wb") as zout:
                    while True:
                        chunk = fin.read(1024 * 1024)
                        if not chunk:
                            break
                        zout.write(chunk)
        else:
            dst = raw_path + ".gz"
            with open(raw_path, "rb") as fin, gzip.open(dst, "wb", compresslevel=6) as gout:
                while True:
                    chunk = fin.read(1024 * 1024)
                    if not chunk:
                        break
                    gout.write(chunk)
        out_files.append(dst)
        if remove_raw:
            os.remove(raw_path)
    return out_files


def _record_in_window(rec: dict[str, Any], start_ns: int | None, end_ns: int | None) -> bool:
    if start_ns is None and end_ns is None:
        return True
    t = rec.get("t")
    # Always retain structural headers, symbol/PSO tables, clock anchors & stats
    if t in ("meta", "sym", "src", "pso", "clk", "stats", "label"):
        return True
    ts_lo = int(rec.get("gpu_start_ns") or rec.get("start_ns") or rec.get("ts_ns") or rec.get("commit_ns") or rec.get("created_ns") or 0)
    ts_hi = int(rec.get("gpu_end_ns") or rec.get("end_ns") or rec.get("ts_ns") or ts_lo)
    if ts_lo == 0 and ts_hi == 0:
        return True
    if start_ns is not None and ts_hi < start_ns:
        return False
    if end_ns is not None and ts_lo > end_ns:
        return False
    return True


def load_trace(
    path: str,
    name: str | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> TraceBundle:
    """Load an msight trace directory or single JSONL(.zst/.gz) file into a normalized TraceBundle."""
    files = _discover_jsonl_files(path)
    if not files:
        raise ValueError(f"No .jsonl trace files found in {path}")

    bundle_name = name or os.path.basename(os.path.normpath(path))
    bundle = TraceBundle(path=os.path.abspath(path), name=bundle_name)
    sym_tables: dict[int, dict[int, str]] = {}
    sym_cfgs: dict[int, dict[int, str]] = {}
    sym_const_hashes: dict[int, dict[int, str]] = {}
    src_records: list[tuple[int, int, str]] = []
    pso_records: list[tuple[int, int, dict[str, Any]]] = []
    sync_events: list[dict[str, Any]] = []
    label_updates: list[dict[str, Any]] = []

    for fp in files:
        for line in _iter_trace_lines(fp):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not _record_in_window(rec, start_ns, end_ns):
                continue
            t = rec.get("t")
            if t == "sym":
                pid = int(rec.get("pid", 0))
                sid = int(rec.get("id", 0))
                sym_tables.setdefault(pid, {})[sid] = str(rec.get("k") or "unknown")
                if rec.get("cfg"):
                    sym_cfgs.setdefault(pid, {})[sid] = str(rec["cfg"])
                if rec.get("fn_const_hash"):
                    sym_const_hashes.setdefault(pid, {})[sid] = str(rec["fn_const_hash"])
            elif t == "src":
                code = rec.get("code")
                if isinstance(code, str) and code:
                    src_records.append((int(rec.get("pid", 0)), int(rec.get("id", 0)), code))
            elif t == "pso":
                pso_records.append((int(rec.get("pid", 0)), int(rec.get("id", 0)), rec))
            elif t == "stats":
                bundle.stats.append(rec)
            elif t == "clk":
                bundle.clock_anchors.append(rec)
            elif t == "label":
                label_updates.append(rec)
            elif t == "residency":
                bundle.residency_events.append(rec)
            elif t == "shared_ev":
                bundle.shared_events.append(rec)
            elif t == "q_ev":
                bundle.queue_events.append(rec)
            elif t == "fw_ev":
                bundle.framework_events.append(rec)
            elif t == "meta":
                bundle.metas.append(rec)
            elif t == "cb":
                bundle.command_buffers.append(rec)
            elif t == "sync":
                sync_events.append(rec)
            elif t == "enc":
                bundle.encoders.append(rec)
            elif t == "alloc":
                bundle.allocs.append(rec)
            elif t == "free":
                bundle.frees.append(rec)
            elif t == "mem":
                bundle.mem_samples.append(rec)
            elif t == "pystack":
                bundle.pystacks.append(rec)
            elif t == "natstack":
                bundle.natstacks.append(rec)
            elif t == "hwcnt":
                bundle.hw_counters.append(rec)
            elif t == "telem":
                bundle.telemetry.append(rec)
            elif t == "range":
                bundle.ranges.append(rec)
            elif t == "mark":
                bundle.marks.append(rec)
            elif t == "tok":
                bundle.tokens.append(rec)

    # Merge post-completion sync wait events onto their matching command buffers
    if sync_events:
        cb_lookup = {(int(c.get("pid", 0)), int(c.get("id", 0))): c for c in bundle.command_buffers}
        for sy in sync_events:
            cb = cb_lookup.get((int(sy.get("pid", 0)), int(sy.get("cb_id", 0))))
            if not cb:
                continue
            ws = int(sy.get("wait_start_ns", 0))
            we = int(sy.get("wait_end_ns", 0))
            if we <= ws:
                continue
            kind = sy.get("wait_kind") or "completed"
            prev_ws = int(cb.get("wait_start_ns", 0))
            prev_we = int(cb.get("wait_end_ns", 0))
            prev_kind = cb.get("wait_kind")
            if prev_we <= prev_ws or (kind == "completed" and prev_kind != "completed") or (we - ws) > (prev_we - prev_ws):
                cb["wait_start_ns"] = ws
                cb["wait_end_ns"] = we
                cb["wait_kind"] = kind

    # Apply post-creation MTLBuffer/MTLTexture setLabel: updates onto matching alloc records
    if label_updates and bundle.allocs:
        alloc_map = {(int(a.get("pid", 0)), int(a.get("buf_id", 0))): a for a in bundle.allocs}
        for lu in label_updates:
            a = alloc_map.get((int(lu.get("pid", 0)), int(lu.get("buf_id", 0))))
            if a and lu.get("label"):
                a["label"] = str(lu["label"])

    # Resolve interned integer kernel symbol IDs back to strings + deterministic kernel_id
    if sym_tables:
        for e in bundle.encoders:
            pid = int(e.get("pid", 0))
            pid_syms = sym_tables.get(pid)
            if not pid_syms:
                continue
            pid_cfgs = sym_cfgs.get(pid, {})
            pid_fch = sym_const_hashes.get(pid, {})
            for d in e.get("dispatches") or ():
                k = d.get("k")
                if isinstance(k, int):
                    kname = pid_syms.get(k, f"sym_{k}")
                    d["k"] = kname
                    if k in pid_cfgs:
                        d["kernel_id"] = pid_cfgs[k]
                    if k in pid_fch:
                        d["fn_const_hash"] = pid_fch[k]
        for pid, sid, code in src_records:
            kname = sym_tables.get(pid, {}).get(sid)
            kcfg = sym_cfgs.get(pid, {}).get(sid)
            if kname and kname not in bundle.shader_sources:
                bundle.shader_sources[kname] = code
            if kcfg and kcfg not in bundle.shader_sources:
                bundle.shader_sources[kcfg] = code
        for pid, sid, pso_rec in pso_records:
            kname = sym_tables.get(pid, {}).get(sid)
            kcfg = sym_cfgs.get(pid, {}).get(sid)
            info = {
                "max_tg": int(pso_rec.get("max_tg", 1024)),
                "simd": int(pso_rec.get("simd", 32)),
                "static_tg_mem": int(pso_rec.get("static_tg_mem", 0)),
                "persistent_tg_hint": int(pso_rec.get("persistent_tg_hint", 0)),
                "bindings": pso_rec.get("bindings") or [],
            }
            if kname and kname not in bundle.pso_reflections:
                bundle.pso_reflections[kname] = info
            if kcfg and kcfg not in bundle.pso_reflections:
                bundle.pso_reflections[kcfg] = info

    bundle.tokens.sort(key=lambda tk: tk.get("ts_ns", 0))

    bundle.command_buffers.sort(
        key=lambda c: (c.get("gpu_start_ns") or c.get("commit_ns") or c.get("created_ns") or 0)
    )
    bundle.encoders.sort(
        key=lambda e: (e.get("gpu_start_ns") or e.get("cpu_start_ns") or 0, e.get("enc_id", 0))
    )
    bundle.allocs.sort(key=lambda a: a.get("ts_ns", 0))
    bundle.frees.sort(key=lambda f: f.get("ts_ns", 0))
    bundle.mem_samples.sort(key=lambda m: m.get("ts_ns", 0))
    bundle.pystacks.sort(key=lambda s: s.get("ts_ns", 0))
    bundle.natstacks.sort(key=lambda s: s.get("ts_ns", 0))
    bundle.hw_counters.sort(key=lambda c: c.get("ts_ns", 0))
    bundle.telemetry.sort(key=lambda tm: tm.get("ts_ns", 0))
    bundle.ranges.sort(key=lambda r: r.get("start_ns", 0))
    bundle.marks.sort(key=lambda m: m.get("ts_ns", 0))
    bundle.framework_events.sort(key=lambda fe: fe.get("ts_ns", 0))
    bundle.clock_anchors.sort(key=lambda a: (int(a.get("pid", 0)), int(a.get("gpu_tick", 0)), int(a.get("cpu_ns", 0))))

    # Apply piecewise-linear GPU->CPU clock calibration to encoders carrying raw GPU counter ticks
    pid_anchors: dict[int, list[tuple[int, int, int]]] = {}
    pid_freq: dict[int, int] = {}
    for m in bundle.metas:
        pid = int(m.get("pid", 0))
        fq = int(m.get("gpu_timestamp_freq_hz", 0))
        if fq > 0:
            pid_freq[pid] = fq
    for ca in bundle.clock_anchors:
        pid = int(ca.get("pid", 0))
        gt = int(ca.get("gpu_tick", 0))
        ct = int(ca.get("cpu_ns", 0))
        fq = int(ca.get("freq_hz", 0)) or pid_freq.get(pid, 0)
        if gt > 0 and ct > 0:
            alist = pid_anchors.setdefault(pid, [])
            if not alist or gt > alist[-1][0]:
                alist.append((gt, ct, fq))

    if pid_anchors:
        recal_cb_bounds: dict[tuple[int, int], list[int]] = {}
        for e in bundle.encoders:
            pid = int(e.get("pid", 0))
            anchors = pid_anchors.get(pid)
            ts_tick = int(e.get("gpu_start_tick", 0))
            te_tick = int(e.get("gpu_end_tick", 0))
            tdom = str(e.get("tick_domain") or "mtl3_sample_ts")
            if anchors and ts_tick > 0 and te_tick >= ts_tick and te_tick < MTL_COUNTER_ERROR_VALUE:
                cs = calibrate_gpu_tick(ts_tick, anchors, default_freq_hz=pid_freq.get(pid, 0), tick_domain=tdom)
                ce = calibrate_gpu_tick(te_tick, anchors, default_freq_hz=pid_freq.get(pid, 0), tick_domain=tdom)
                if cs > 0 and ce >= cs:
                    e["gpu_start_ns"] = cs
                    e["gpu_end_ns"] = ce
                    e["clock_calibrated"] = "piecewise_linear" if len(anchors) >= 2 else "single_anchor_freq"
                    cb_key = (pid, int(e.get("cb_id", 0)))
                    b = recal_cb_bounds.get(cb_key)
                    if b is None:
                        recal_cb_bounds[cb_key] = [cs, ce]
                    else:
                        if cs < b[0]:
                            b[0] = cs
                        if ce > b[1]:
                            b[1] = ce
        for cb in bundle.command_buffers:
            if cb.get("timing_scope") == "counter_heap":
                b = recal_cb_bounds.get((int(cb.get("pid", 0)), int(cb.get("id", 0))))
                if b and b[1] >= b[0] > 0:
                    cb["gpu_start_ns"] = b[0]
                    cb["gpu_end_ns"] = b[1]

    # Enforce timestamp monotonicity on all CBs and encoders
    for cb in bundle.command_buffers:
        gs, ge = int(cb.get("gpu_start_ns", 0)), int(cb.get("gpu_end_ns", 0))
        if gs > 0 and ge < gs:
            cb["gpu_end_ns"] = gs
    for e in bundle.encoders:
        gs, ge = int(e.get("gpu_start_ns", 0)), int(e.get("gpu_end_ns", 0))
        if gs > 0 and ge < gs:
            e["gpu_end_ns"] = gs

    # Single-encoder CB-bounded fallback ONLY when exactly 1 encoder shares a single-CB timing window.
    # NEVER divide a CB's GPU duration equally across N > 1 unmeasured encoders (measurement integrity).
    enc_by_cb: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for e in bundle.encoders:
        key = (int(e.get("pid", 0)), int(e.get("cb_id", 0)))
        enc_by_cb.setdefault(key, []).append(e)

    cb_map = {(int(c.get("pid", 0)), int(c.get("id", 0))): c for c in bundle.command_buffers}
    for key, encs in enc_by_cb.items():
        cb = cb_map.get(key)
        if not cb or cb.get("timing_scope") == "commit_batch_unattributed":
            continue
        cb_gs = int(cb.get("gpu_start_ns", 0))
        cb_ge = int(cb.get("gpu_end_ns", 0))
        if cb_ge > cb_gs > 0:
            missing = [e for e in encs if not (int(e.get("gpu_end_ns", 0)) > int(e.get("gpu_start_ns", 0)) > 0)]
            if len(encs) == 1 and len(missing) == 1:
                e = encs[0]
                e["gpu_start_ns"] = cb_gs
                e["gpu_end_ns"] = cb_ge
                e["estimated_gpu_time"] = True
                e["timing_scope"] = "cb_bounded_single_encoder"
            elif missing:
                for e in missing:
                    if not e.get("timing_scope") or e.get("timing_scope") == "unmeasured":
                        e["timing_scope"] = "unsupported_unmeasured"

    starts: list[int] = []
    ends: list[int] = []
    for cb in bundle.command_buffers:
        for k in ("created_ns", "commit_ns", "gpu_start_ns"):
            v = cb.get(k, 0)
            if v > 0:
                starts.append(v)
        for k in ("gpu_end_ns", "wait_end_ns", "commit_ns"):
            v = cb.get(k, 0)
            if v > 0:
                ends.append(v)
    for e in bundle.encoders:
        if e.get("gpu_start_ns", 0) > 0:
            starts.append(e["gpu_start_ns"])
        if e.get("gpu_end_ns", 0) > 0:
            ends.append(e["gpu_end_ns"])
    for r in bundle.ranges:
        if r.get("start_ns", 0) > 0:
            starts.append(r["start_ns"])
        if r.get("end_ns", 0) > 0:
            ends.append(r["end_ns"])
    for m in bundle.marks:
        if m.get("ts_ns", 0) > 0:
            starts.append(m["ts_ns"])
            ends.append(m["ts_ns"])
    if not starts:
        for s in bundle.pystacks:
            if s.get("ts_ns", 0) > 0:
                starts.append(s["ts_ns"])
                ends.append(s["ts_ns"])
        for tm in bundle.telemetry:
            if tm.get("ts_ns", 0) > 0:
                starts.append(tm["ts_ns"])
                ends.append(tm["ts_ns"])

    if starts and ends:
        bundle.t0_ns = min(starts)
        bundle.t_end_ns = max(ends)

    return bundle


def export_perfetto(bundle: TraceBundle, out_path: str) -> None:
    """Export TraceBundle as Chrome Trace / Perfetto JSON format."""
    events: list[dict[str, Any]] = []
    t0 = bundle.t0_ns

    def us(ns: int) -> float:
        return (ns - t0) / 1000.0

    pids = sorted(
        {int(c.get("pid", 0)) for c in bundle.command_buffers}
        | {int(m.get("pid", 0)) for m in bundle.metas}
    )
    proc_names = {
        int(m.get("pid", 0)): m.get("tag") or m.get("process") or f"pid_{m.get('pid')}"
        for m in bundle.metas
    }

    for pid in pids:
        events.append({
            "name": "process_name",
            "ph": "M",
            "pid": pid,
            "args": {"name": f"{proc_names.get(pid, f'pid_{pid}')} (PID {pid})"},
        })
        events.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": 1, "args": {"name": "GPU Command Buffers"}})
        events.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": 2, "args": {"name": "GPU Compute / Blit Passes"}})
        events.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": 3, "args": {"name": "CPU Encode & Sync"}})
        events.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": 4, "args": {"name": "Python Stack Samples"}})

    for cb in bundle.command_buffers:
        pid = int(cb.get("pid", 0))
        gs, ge = cb.get("gpu_start_ns", 0), cb.get("gpu_end_ns", 0)
        if ge > gs > 0:
            events.append({
                "name": cb.get("label") or f"CB #{cb.get('id')} ({cb.get('disp_count', 0)} dispatches)",
                "cat": "gpu.cb",
                "ph": "X",
                "pid": pid,
                "tid": 1,
                "ts": us(gs),
                "dur": (ge - gs) / 1000.0,
                "args": {
                    "cb_id": cb.get("id"),
                    "queue_id": cb.get("qid"),
                    "mtl4": bool(cb.get("mtl4")),
                    "enc_count": cb.get("enc_count"),
                    "disp_count": cb.get("disp_count"),
                    "queue_wait_us": round((gs - cb.get("commit_ns", gs)) / 1000.0, 2) if cb.get("commit_ns") else 0,
                },
            })
        cs, ce = cb.get("created_ns", 0), cb.get("commit_ns", 0)
        if ce > cs > 0:
            events.append({
                "name": f"Encode CB #{cb.get('id')}",
                "cat": "cpu.encode",
                "ph": "X",
                "pid": pid,
                "tid": 3,
                "ts": us(cs),
                "dur": (ce - cs) / 1000.0,
            })
        ws, we = cb.get("wait_start_ns", 0), cb.get("wait_end_ns", 0)
        if we > ws > 0:
            events.append({
                "name": f"waitUntil{(cb.get('wait_kind') or 'completed').capitalize()} CB #{cb.get('id')}",
                "cat": "cpu.sync",
                "ph": "X",
                "pid": pid,
                "tid": 3,
                "ts": us(ws),
                "dur": (we - ws) / 1000.0,
            })

    for e in bundle.encoders:
        pid = int(e.get("pid", 0))
        gs, ge = e.get("gpu_start_ns", 0), e.get("gpu_end_ns", 0)
        if not (ge > gs > 0):
            continue
        dispatches = e.get("dispatches") or []
        blits = e.get("blits") or []
        if len(dispatches) == 1:
            d = dispatches[0]
            name = d.get("k", "kernel")
            args = {
                "grid": d.get("grid"),
                "tg": d.get("tg"),
                "threads": d.get("threads"),
                "bound_bytes": d.get("bytes"),
                "tg_mem": d.get("tg_mem"),
            }
        elif len(dispatches) > 1:
            name = f"ComputePass ({len(dispatches)} kernels: {dispatches[0].get('k', '')}...)"
            args = {"dispatch_count": len(dispatches), "kernels": [d.get("k") for d in dispatches[:20]]}
        elif blits:
            total_b = sum(b.get("bytes", 0) for b in blits)
            name = f"Blit ({len(blits)} ops, {total_b / (1024*1024):.2f} MB)"
            args = {"blits": blits}
        else:
            name = e.get("label") or f"{e.get('kind', 'compute')} pass #{e.get('enc_id')}"
            args = {}
        events.append({
            "name": name,
            "cat": f"gpu.{e.get('kind', 'compute')}",
            "ph": "X",
            "pid": pid,
            "tid": 2,
            "ts": us(gs),
            "dur": (ge - gs) / 1000.0,
            "args": args,
        })

    for s in bundle.pystacks:
        ts = s.get("ts_ns", 0)
        frames = s.get("frames") or []
        if ts > 0 and frames:
            events.append({
                "name": frames[0],
                "cat": "cpu.pystack",
                "ph": "i",
                "s": "t",
                "pid": int(s.get("pid", 0)),
                "tid": 4,
                "ts": us(ts),
                "args": {"stack": frames},
            })

    for tm in bundle.telemetry:
        ts = tm.get("ts_ns", 0)
        if ts > 0:
            events.append({
                "name": "HW GPU Utilization %",
                "cat": "telemetry",
                "ph": "C",
                "pid": int(tm.get("pid", 0)),
                "ts": us(ts),
                "args": {
                    "Device %": max(0, int(tm.get("dev_util_pct", 0))),
                    "Renderer %": max(0, int(tm.get("ren_util_pct", 0))),
                },
            })

    for m in bundle.mem_samples:
        ts = m.get("ts_ns", 0)
        if ts > 0:
            events.append({
                "name": "Metal VRAM (MB)",
                "cat": "memory",
                "ph": "C",
                "pid": int(m.get("pid", 0)),
                "ts": us(ts),
                "args": {
                    "Metal Allocated MB": round(m.get("dev_alloc_bytes", 0) / (1024 * 1024), 2),
                    "Process RSS MB": round(m.get("rss_bytes", 0) / (1024 * 1024), 2),
                },
            })

    for r in bundle.ranges:
        rs, re_ = r.get("start_ns", 0), r.get("end_ns", 0)
        if re_ > rs > 0:
            events.append({
                "name": r.get("name", "range"),
                "cat": r.get("cat", "user"),
                "ph": "X",
                "pid": int(r.get("pid", 0)),
                "tid": int(r.get("tid", 5)),
                "ts": us(rs),
                "dur": (re_ - rs) / 1000.0,
            })

    for m in bundle.marks:
        ts = m.get("ts_ns", 0)
        if ts > 0:
            events.append({
                "name": m.get("name", "mark"),
                "cat": "mark",
                "ph": "i",
                "s": "g",
                "pid": int(m.get("pid", 0)),
                "tid": int(m.get("tid", 0)),
                "ts": us(ts),
                "args": {"meta": m.get("meta")},
            })

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, f)


def import_xctrace(
    trace_bundle_path: str,
    out_dir: str,
    tag: str | None = None,
    counters_only: bool = False,
    align_offset_ns: int = 0,
) -> str:
    """Import an Xcode Instruments Metal System Trace / GPU Counters (.trace) into msight JSONL format.

    Extracts both GPU interval timelines and Apple Silicon GPU hardware counter channels
    (Shader Core Utilization, ALU/Memory Limiters, Bandwidth) whenever present in the .trace bundle.
    """
    os.makedirs(out_dir, exist_ok=True)

    toc_proc = subprocess.run(
        ["xcrun", "xctrace", "export", "--input", trace_bundle_path, "--toc"],
        capture_output=True,
        text=True,
        check=True,
    )
    toc_root = ET.fromstring(toc_proc.stdout)
    schemas: list[str] = []
    counter_schemas: list[str] = []
    for table in toc_root.iter("table"):
        schema = table.attrib.get("schema", "")
        sl = schema.lower()
        if "metal" in sl or "gpu" in sl:
            schemas.append(schema)
            if any(tok in sl for tok in ("counter", "stat", "bandwidth", "util", "limiter", "shader", "sample")):
                counter_schemas.append(schema)

    out_jsonl = os.path.join(out_dir, "xctrace_counters.jsonl" if counters_only else "xctrace_import.jsonl")
    records: list[dict[str, Any]] = []
    if not counters_only:
        records.append({
            "t": "meta",
            "pid": 0,
            "ppid": 0,
            "start_ns": 0,
            "device": "Apple Silicon GPU (xctrace)",
            "has_hw_timestamps": True,
            "per_dispatch": False,
            "process": os.path.basename(trace_bundle_path),
            "tag": tag or os.path.basename(trace_bundle_path),
            "cmdline": f"xctrace import {trace_bundle_path}",
            "xctrace_schemas": schemas,
        })

    def _export_schema(schema: str) -> ET.Element | None:
        xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
        exp = subprocess.run(
            ["xcrun", "xctrace", "export", "--input", trace_bundle_path, "--xpath", xpath],
            capture_output=True,
            text=True,
        )
        if exp.returncode != 0 or not exp.stdout.strip():
            return None
        try:
            return ET.fromstring(exp.stdout)
        except ET.ParseError:
            return None

    def _build_id_map(root: ET.Element) -> dict[str, ET.Element]:
        m: dict[str, ET.Element] = {}
        for elem in root.iter():
            eid = elem.attrib.get("id")
            if eid:
                m[eid] = elem
        return m

    # 1. GPU Interval tables (when importing full trace)
    if not counters_only:
        target_schemas = [s for s in schemas if "gpu" in s.lower() and "interval" in s.lower()]
        if not target_schemas:
            target_schemas = [s for s in schemas if s not in counter_schemas][:2]
        cb_id = 1
        for schema in target_schemas:
            root = _export_schema(schema)
            if root is None:
                continue
            id_map = _build_id_map(root)

            def resolve(el: ET.Element) -> ET.Element:
                ref = el.attrib.get("ref")
                return id_map.get(ref, el) if ref else el

            for row in root.iter("row"):
                start_ns = 0
                dur_ns = 0
                label = schema
                pid = 0
                for child in row:
                    r = resolve(child)
                    ctag = child.tag.lower()
                    text = (r.text or "").strip()
                    fmt = r.attrib.get("fmt", "")
                    if "start" in ctag and text.isdigit():
                        start_ns = int(text)
                    elif "duration" in ctag and text.isdigit():
                        dur_ns = int(text)
                    elif "process" in ctag and fmt:
                        label = fmt
                    elif "label" in ctag or "name" in ctag or "shader" in ctag or "encoder" in ctag:
                        if fmt or text:
                            label = fmt or text
                if dur_ns > 0:
                    records.append({
                        "t": "cb",
                        "pid": pid,
                        "tid": 0,
                        "id": cb_id,
                        "qid": 1,
                        "label": label,
                        "created_ns": start_ns,
                        "commit_ns": start_ns,
                        "wait_start_ns": 0,
                        "wait_end_ns": 0,
                        "wait_kind": None,
                        "kernel_start_ns": start_ns,
                        "kernel_end_ns": start_ns + dur_ns,
                        "gpu_start_ns": start_ns,
                        "gpu_end_ns": start_ns + dur_ns,
                        "status": 4,
                        "enc_count": 1,
                        "disp_count": 1,
                    })
                    records.append({
                        "t": "enc",
                        "pid": pid,
                        "cb_id": cb_id,
                        "enc_id": cb_id,
                        "kind": "compute",
                        "label": label,
                        "dispatch_type": 0,
                        "split": False,
                        "cpu_start_ns": start_ns,
                        "cpu_end_ns": start_ns,
                        "gpu_start_ns": start_ns,
                        "gpu_end_ns": start_ns + dur_ns,
                        "dispatches": [
                            {
                                "k": label,
                                "grid": [0, 0, 0],
                                "tg": [0, 0, 0],
                                "threads": 0,
                                "simd": 32,
                                "max_tg": 1024,
                                "tg_mem": 0,
                                "bufs": 0,
                                "bytes": 0,
                                "by_threads": False,
                                "indirect": False,
                            }
                        ],
                    })
                    cb_id += 1

    # 2. Apple Silicon GPU Hardware Counter / Limiter / Bandwidth tables
    for schema in counter_schemas[:6]:
        root = _export_schema(schema)
        if root is None:
            continue
        id_map = _build_id_map(root)

        def resolve_c(el: ET.Element) -> ET.Element:
            ref = el.attrib.get("ref")
            return id_map.get(ref, el) if ref else el

        # Capture column mnemonics from schema header if present
        col_names: list[str] = []
        for col in root.findall(".//schema/col"):
            m = col.findtext("mnemonic") or col.findtext("name") or ""
            col_names.append(m)

        for row in root.iter("row"):
            ts_ns = 0
            metrics: dict[str, float] = {}
            for idx, child in enumerate(row):
                r = resolve_c(child)
                cname = col_names[idx] if idx < len(col_names) and col_names[idx] else child.tag
                text = (r.text or "").strip()
                if ("time" in cname.lower() or "start" in cname.lower()) and text.isdigit() and ts_ns == 0:
                    ts_ns = int(text)
                    continue
                try:
                    val = float(text)
                    metrics[cname] = val
                except ValueError:
                    pass
            if metrics:
                records.append({
                    "t": "hwcnt",
                    "ts_ns": ts_ns + align_offset_ns if ts_ns > 0 else 0,
                    "schema": schema,
                    "scope": "device",
                    "provenance": "apple_tooling",
                    "metrics": metrics,
                })

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return out_dir
