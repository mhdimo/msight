"""Command-line interface for msight (Nsight-style profiler for Apple Silicon Metal)."""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from typing import Any

from .analyzer import analyze_trace, diff_traces
from .apple_tooling import discover_apple_tools, import_metalperftrace_overview, inspect_gputrace_cli
from .banner import print_banner, render_pipeline_bar
from .check import run_correctness_check
from .microbench import run_microbench
from .server import serve_ui
from .shader_static import analyze_metallib, analyze_msl_source
from .telemetry import TELEMETRY_DYLIB, TelemetrySampler
from .trace import compress_trace_dir, export_perfetto, import_xctrace, load_trace

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DYLIB_PATH = os.path.join(PROJECT_ROOT, "native", "libmsight.dylib")
DEMO_BIN_PATH = os.path.join(PROJECT_ROOT, "native", "msight_demo")
PY_INJECT_DIR = os.path.join(PROJECT_ROOT, "msight", "py_inject")

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.clock_gettime_nsec_np.argtypes = [ctypes.c_int]
_libc.clock_gettime_nsec_np.restype = ctypes.c_uint64
_CLOCK_UPTIME_RAW = 8


def clock_uptime_ns() -> int:
    return int(_libc.clock_gettime_nsec_np(_CLOCK_UPTIME_RAW))


def ensure_native_built(force: bool = False) -> str:
    src1 = os.path.join(PROJECT_ROOT, "native", "msight_interpose.m")
    src2 = os.path.join(PROJECT_ROOT, "native", "msight_telemetry.m")
    src3 = os.path.join(PROJECT_ROOT, "native", "msight_demo.m")
    needs = (
        force
        or not os.path.isfile(DYLIB_PATH)
        or not os.path.isfile(TELEMETRY_DYLIB)
        or not os.path.isfile(DEMO_BIN_PATH)
        or os.path.getmtime(src1) > os.path.getmtime(DYLIB_PATH)
        or os.path.getmtime(src2) > os.path.getmtime(TELEMETRY_DYLIB)
        or os.path.getmtime(src3) > os.path.getmtime(DEMO_BIN_PATH)
    )
    if needs:
        print("[msight] Building native Metal interposer, telemetry & demo binaries...", file=sys.stderr)
        subprocess.run(["make", "-C", PROJECT_ROOT], check=True)
    return DYLIB_PATH


def _control_file_for_trace(trace_dir: str) -> str:
    return os.path.join(os.path.abspath(trace_dir), ".msight_control")


def _pid_file_for_trace(trace_dir: str) -> str:
    return os.path.join(os.path.abspath(trace_dir), ".msight_pid")


def _check_active_recorder(out_dir: str) -> int | None:
    pf = _pid_file_for_trace(out_dir)
    if not os.path.isfile(pf):
        return None
    try:
        pid = int(open(pf, "r", encoding="utf-8").read().strip())
        if pid > 0 and pid != os.getpid():
            os.kill(pid, 0)
            return pid
    except (ValueError, ProcessLookupError, PermissionError, OSError):
        pass
    return None


def cmd_build(args: argparse.Namespace) -> int:
    path = ensure_native_built(force=True)
    print(f"[msight] Built {path} and {TELEMETRY_DYLIB}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    dylib = ensure_native_built()
    print("[msight check] Running P0 Metal measurement correctness & hardware self-validation...", file=sys.stderr)
    all_ok, checks = run_correctness_check(dylib)
    print("=" * 94)
    print(" msight P0 Measurement Correctness & Self-Validation Report")
    print("=" * 94)
    for c in checks:
        badge = "PASS" if c["ok"] else "FAIL"
        print(f"  [{badge}] {c['name']:<52} — {c['detail']}")
    print("=" * 94)
    print("  Result:", "ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 1


def cmd_microbench(args: argparse.Namespace) -> int:
    dylib = ensure_native_built()
    print(f"[msight microbench] Compiling & running deterministic Apple Silicon Metal microbenchmarks ({args.iters} iters)...", file=sys.stderr)
    res = run_microbench(dylib, iters=args.iters)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    chip = res["chip"]
    print("=" * 94)
    print(f" msight Deterministic Metal Microbenchmarks — {res['device']} (Spec: {chip['peak_bw_gbs']:.1f} GB/s · {chip['peak_fp16_tflops']:.1f} FP16 TFLOPS)")
    print("=" * 94)
    print(f"  {'Benchmark':<32} {'P50 (µs)':>10} {'P95 (µs)':>10} {'Measured':>12} {'Unit':<12} {'MaxTG':>6}")
    print("  " + "-" * 86)
    for r in res["benchmarks"]:
        mtg = str(r["max_tg"]) if r["max_tg"] else "n/a"
        print(f"  {r['label']:<32} {r['p50_us']:10.1f} {r['p95_us']:10.1f} {r['rate']:12.2f} {r['unit']:<12} {mtg:>6}")
    print("\n[Instrumentation Overhead & System Floor]")
    print(f"  Baseline vs msight Wall : {res['baseline_wall_ms']:.2f} ms vs {res['instrumented_wall_ms']:.2f} ms ({res['overhead_pct']:+.2f}% overhead)")
    print(f"  Avg Queue Latency       : {res['avg_queue_lat_us']:.1f} µs   |   Avg Sync Wait: {res['avg_sync_wait_us']:.1f} µs   |   Clock Drift: {res['clock_drift_us']:.2f} µs")
    print("")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: no target command provided after `--`.", file=sys.stderr)
        return 2

    out_dir = os.path.abspath(args.output)
    active_pid = _check_active_recorder(out_dir)
    if active_pid is not None:
        print(
            f"[msight] Error: another `msight record` process (PID {active_pid}) is already recording to {out_dir}.\n"
            f"         Stop it first (`kill {active_pid}` or Ctrl+C its terminal) or pass a different `-o <dir>`.",
            file=sys.stderr,
        )
        return 1

    if os.path.exists(out_dir) and not args.append:
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(_pid_file_for_trace(out_dir), "w", encoding="utf-8") as f:
        f.write(f"{os.getpid()}\n")

    if args.backend == "xctrace":
        trace_file = os.path.join(out_dir, "capture.trace")
        xc_cmd = [
            "xcrun",
            "xctrace",
            "record",
            "--template",
            "Metal System Trace",
            "--output",
            trace_file,
        ]
        if args.duration:
            xc_cmd += ["--time-limit", f"{int(args.duration)}s"]
        xc_cmd += ["--launch", "--"] + cmd
        print(f"[msight] Recording via xctrace Metal System Trace -> {out_dir}", file=sys.stderr)
        proc = subprocess.run(xc_cmd)
        if os.path.exists(trace_file):
            import_xctrace(trace_file, out_dir, tag=args.tag)
            print(f"[msight] Imported xctrace capture into {out_dir}", file=sys.stderr)
        return proc.returncode

    dylib = ensure_native_built()
    ctrl_file = _control_file_for_trace(out_dir)
    with open(ctrl_file, "w", encoding="utf-8") as f:
        f.write("0\n" if args.paused else "1\n")

    env = os.environ.copy()
    existing_dyld = env.get("DYLD_INSERT_LIBRARIES", "")
    env["DYLD_INSERT_LIBRARIES"] = f"{dylib}:{existing_dyld}" if existing_dyld else dylib
    env["MSIGHT_OUT_DIR"] = out_dir
    env["MSIGHT_CONTROL_FILE"] = ctrl_file
    env["MSIGHT_START_PAUSED"] = "1" if args.paused else "0"
    env["MSIGHT_PER_DISPATCH"] = "1" if args.per_dispatch else "0"
    env["MSIGHT_TRACK_BUFFERS"] = "0" if args.no_buffers else "1"
    env["MSIGHT_NATIVE_STACKS"] = "1" if args.native_stacks else "0"
    if args.native_stacks:
        env["MSIGHT_NATIVE_HZ"] = str(int(args.native_hz))
    env["MSIGHT_WALL_STACKS"] = "1" if getattr(args, "wall_stacks", False) else "0"
    if getattr(args, "wall_stacks", False):
        env["MSIGHT_WALL_HZ"] = str(int(args.wall_hz))
    if args.tag:
        env["MSIGHT_PROCESS_TAG"] = args.tag
    if getattr(args, "adapter", None):
        env["MSIGHT_ADAPTERS"] = args.adapter

    # Synchronized Python CPU call-stack sampler (for GPU idle bubble attribution!)
    if not args.no_py_stacks:
        env["MSIGHT_PY_STACKS"] = "1"
        env["MSIGHT_STACK_HZ"] = str(args.stack_hz)
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PY_INJECT_DIR}:{existing_py}" if existing_py else PY_INJECT_DIR

    # One-command Xcode .gputrace capture via MTLCaptureManager
    if args.gputrace:
        gt_path = os.path.abspath(args.gputrace)
        if not gt_path.endswith(".gputrace"):
            gt_path += ".gputrace"
        if os.path.exists(gt_path):
            shutil.rmtree(gt_path) if os.path.isdir(gt_path) else os.remove(gt_path)
        env["METAL_CAPTURE_ENABLED"] = "1"
        env["MSIGHT_GPUTRACE_OUT"] = gt_path
        env["MSIGHT_GPUTRACE_SKIP_CBS"] = str(args.gputrace_skip)
        env["MSIGHT_GPUTRACE_COUNT_CBS"] = str(args.gputrace_count)

    mode_str = "per-dispatch (Nsight Compute)" if args.per_dispatch else "timeline (Nsight Systems)"
    extras = []
    if not args.no_py_stacks:
        extras.append(f"py-stacks@{int(args.stack_hz)}Hz")
    if args.native_stacks:
        extras.append(f"native-stacks@{int(args.native_hz)}Hz")
    if getattr(args, "wall_stacks", False):
        extras.append(f"wall-stacks@{int(args.wall_hz)}Hz")
    if not args.no_telemetry:
        extras.append("hw-telemetry")
    if args.gputrace:
        extras.append(f"gputrace={os.path.basename(args.gputrace)}")
    extra_str = f" + [{', '.join(extras)}]" if extras else ""

    print(f"[msight] Recording [{mode_str}]{extra_str} -> {out_dir}", file=sys.stderr)
    if args.paused:
        print(
            f"[msight] Capture started PAUSED. Use `msight start {out_dir}` / `msight stop {out_dir}` "
            f"or `msight bench --trace {out_dir} ...` to capture only the inference window.",
            file=sys.stderr,
        )

    proc = subprocess.Popen(cmd, env=env)

    telem: TelemetrySampler | None = None
    if not args.no_telemetry:
        telem = TelemetrySampler(
            out_dir=out_dir,
            target_pid=proc.pid,
            ctrl_file=ctrl_file,
            start_paused=args.paused,
            hz=20.0,
        )
        telem.start()

    def forward_sig(signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            proc.send_signal(signum)

    signal.signal(signal.SIGINT, forward_sig)
    signal.signal(signal.SIGTERM, forward_sig)

    try:
        if args.duration:
            try:
                rc = proc.wait(timeout=args.duration)
            except subprocess.TimeoutExpired:
                print(f"[msight] Duration {args.duration}s reached; stopping target...", file=sys.stderr)
                proc.send_signal(signal.SIGINT)
                try:
                    rc = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    rc = proc.wait(timeout=5)
        else:
            rc = proc.wait()
    except KeyboardInterrupt:
        rc = proc.wait()
    finally:
        if telem is not None:
            telem.stop()
        try:
            pf = _pid_file_for_trace(out_dir)
            if os.path.isfile(pf):
                os.remove(pf)
        except OSError:
            pass

    print(f"[msight] Trace saved to {out_dir}", file=sys.stderr)
    if args.summary:
        try:
            _print_summary(out_dir, top_k=15)
        except Exception as exc:
            print(f"[msight] Could not summarize trace: {exc}", file=sys.stderr)
    return rc


def cmd_start(args: argparse.Namespace) -> int:
    cf = _control_file_for_trace(args.trace)
    os.makedirs(os.path.dirname(cf), exist_ok=True)
    with open(cf, "w", encoding="utf-8") as f:
        f.write("1\n")
    print(f"[msight] Capture ENABLED for {args.trace}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    cf = _control_file_for_trace(args.trace)
    os.makedirs(os.path.dirname(cf), exist_ok=True)
    with open(cf, "w", encoding="utf-8") as f:
        f.write("0\n")
    print(f"[msight] Capture PAUSED for {args.trace}")
    return 0


def _print_summary(trace_path: str, top_k: int = 20, as_json: bool = False) -> int:
    bundle = load_trace(trace_path)
    res = analyze_trace(bundle)
    if as_json:
        print(json.dumps(res, indent=2))
        return 0

    ov = res["overview"]
    mtl_ver = "Metal 4 + Metal 3" if ov.get("mtl4_cb_count", 0) > 0 else "Metal 3"
    cpu_starved_pct = (100.0 * ov["cpu_starved_ms"] / ov["gpu_span_ms"]) if ov["gpu_span_ms"] > 0 else 0.0
    drv_gap_pct = max(0.0, 100.0 - ov["gpu_util_span_pct"] - cpu_starved_pct)
    print("=" * 90)
    print(f" msight Metal GPU Profile: {ov['name']}  ({ov['device']} | {mtl_ver})")
    print(f" Mode: {'Per-Dispatch Hardware Timing' if ov['per_dispatch_mode'] else 'Timeline Pass Timing'} | "
          f"HW Timestamps: {ov['has_hw_timestamps']} | Timing: {ov['timing_precision']}")
    print("=" * 90)
    print(render_pipeline_bar(ov["gpu_util_span_pct"], cpu_starved_pct, drv_gap_pct, stream=sys.stdout))

    print("\n[1] GPU Utilization, Memory & Hardware Telemetry")
    print(f"  GPU Span (first->last) : {ov['gpu_span_ms']:9.2f} ms   (Wall: {ov['wall_ms']:.2f} ms)")
    print(f"  GPU Active Time        : {ov['gpu_active_ms']:9.2f} ms   ({ov['gpu_util_span_pct']:5.1f}% of GPU span)")
    print(f"  GPU Idle Bubbles       : {ov['gpu_idle_ms']:9.2f} ms   ({100.0 - ov['gpu_util_span_pct']:5.1f}% idle)")
    print(f"    ├─ CPU-Starved Gaps  : {ov['cpu_starved_ms']:9.2f} ms   (GPU idle waiting for next CPU commit)")
    print(f"    └─ Driver/Queue Gaps : {ov['driver_gap_ms']:9.2f} ms   (committed in time, scheduler/switch gap)")
    if ov.get("hw_dev_util_avg_pct") is not None:
        print(f"  HW GPU Util (IOKit)    : avg {ov['hw_dev_util_avg_pct']:4.1f}% | peak {ov['hw_dev_util_peak_pct']:3d}% "
              f"(Renderer avg {ov['hw_ren_util_avg_pct']:4.1f}%)")
    print(f"  Command Buffers        : {ov['cb_count']:9d}      (avg {ov['cb_avg_us']:.1f} µs, p50 {ov['cb_p50_us']:.1f} µs, p95 {ov['cb_p95_us']:.1f} µs)")
    print(f"  Kernel Dispatches      : {ov['dispatch_count']:9d}      ({ov['dispatches_per_cb']:.1f} dispatches/CB, {ov['dispatches_per_sec']:.0f} disp/s)")
    print(f"  Submit->GPU Queue Lat  : {ov['queue_lat_avg_us']:9.1f} µs   (p95 {ov['queue_lat_p95_us']:.1f} µs)")
    print(f"  Sync Waits (CPU block) : {ov['sync_wait_count']:9d}      ({ov['sync_wait_total_ms']:.2f} ms total, avg {ov['sync_wait_avg_us']:.1f} µs)")
    deps = res.get("dependencies") or {}
    sched = res.get("scheduling") or {}
    if deps:
        print(f"  Queue Depth (in-flight): avg {deps['avg_queue_depth']:4.2f} | max {deps['max_queue_depth']:2d} CBs "
              f"({deps['empty_queue_commits_pct']:.0f}% empty-queue commits · {deps['bottleneck_class']})")
        if deps.get("commit_to_sched_avg_us") is not None:
            print(f"  Scheduling Breakdown   : commit->sched {deps['commit_to_sched_avg_us']:.1f} µs | "
                  f"sched->gpu {deps.get('sched_to_gpu_avg_us') or 0.0:.1f} µs | "
                  f"CB frag {sched.get('cb_fragmentation_pct', 0.0):.0f}% | corr CBs {sched.get('correlated_cb_count', 0)}")
        if deps.get("event_signals") or deps.get("fence_updates") or deps.get("shared_event_ops"):
            print(f"  GPU Sync Primitives    : MTLEvent {deps['event_signals']} sig / {deps['event_waits']} wait | "
                  f"SharedEv {deps.get('shared_event_ops', 0)} cpu | "
                  f"MTLFence {deps['fence_updates']} upd / {deps['fence_waits']} wait")
    print(f"  Idle Bubbles (>20 µs)  : {ov['bubble_count']:9d}      (p50 {ov['bubble_p50_us']:.1f} µs, p95 {ov['bubble_p95_us']:.1f} µs, max {ov['bubble_max_us']:.1f} µs)")
    print(f"  Live Metal VRAM Peak   : {ov['peak_dev_alloc_mb']:9.1f} MB   (Process RSS peak: {ov['peak_rss_mb']:.1f} MB)")
    print(f"  Buffer Alloc / Free    : {ov['alloc_count']:5d} / {ov['free_count']:<5d} ({ov['alloc_mb']:.1f} MB alloc, {ov['free_mb']:.1f} MB freed, {ov['allocs_per_sec']:.0f} allocs/s)")
    print(f"  Blit Transfers         : {ov['blit_ops']:9d}      ({ov['blit_mb']:.2f} MB, {ov['blit_gpu_ms']:.2f} ms GPU)")

    print("\n[2] Operator Category Breakdown")
    print(f"  {'Category':<20} {'GPU ms':>10} {'% GPU':>8} {'Calls':>9} {'% Calls':>8} {'Bound GB':>10}")
    print("  " + "-" * 71)
    for c in res["categories"]:
        print(
            f"  {c['category']:<20} {c['total_ms']:10.3f} {c['pct_gpu']:7.1f}% "
            f"{c['calls']:9d} {c['pct_calls']:7.1f}% {c['bound_gb']:10.2f}"
        )

    print(f"\n[3] Top {min(top_k, len(res['kernels']))} Hot Metal Kernels")
    print(f"  {'Kernel':<34} {'Calls':>6} {'Total ms':>9} {'%GPU':>6} {'Avg µs':>8} {'SIMD%':>5} {'Occ%':>5} {'Reg':>4} {'BW GB/s':>8}")
    print("  " + "-" * 100)
    for k in res["kernels"][:top_k]:
        kname = k["name"] if len(k["name"]) <= 34 else k["name"][:31] + "..."
        bw = f"{k['est_bw_gbs']:7.1f}" if k["est_bw_gbs"] is not None else "    n/a"
        est_flag = "" if k["exact"] else "*"
        occ = k.get("est_occupancy_pct", 100.0)
        reg = {"Low": "Low", "Moderate": "Mod", "High": "High", "Severe": "Sev!"}.get(k.get("reg_pressure", "Low"), "Low")
        print(
            f"  {kname:<34} {k['calls']:6d} {k['total_ms']:8.3f}{est_flag:1s} {k['pct_gpu']:5.1f}% "
            f"{k['avg_us']:8.1f} {k['simd_eff_pct']:4.0f}% {occ:4.0f}% {reg:>4} {bw:>8}"
        )
    if any(not k["exact"] for k in res["kernels"][:top_k]):
        print("  (* estimated from multi-dispatch encoder pass; re-run with `--per-dispatch` for exact per-kernel hardware timing)")

    if res.get("bubble_hotspots"):
        print(f"\n[4] Python Call Stacks Inside GPU Idle Bubbles ({ov['pystack_bubble_samples']} idle samples / {ov['pystack_samples']} total)")
        print(f"  {'Self %':>7} {'Incl %':>7} {'Samples':>8}  {'Python Frame (file:line func)'}")
        print("  " + "-" * 84)
        for h in res["bubble_hotspots"][:12]:
            print(f"  {h['self_pct']:6.1f}% {h['incl_pct']:6.1f}% {h['self_samples']:8d}  {h['frame']}")

    if res.get("native_bubble_hotspots"):
        print(f"\n[4b] Continuous Native CPU Stacks Inside GPU Idle Bubbles ({ov.get('natstack_bubble_samples', 0)} idle / {ov.get('natstack_samples', 0)} total)")
        print(f"  {'Self %':>7} {'Incl %':>7} {'Samples':>8}  {'Native Frame (image:symbol)'}")
        print("  " + "-" * 84)
        for h in res["native_bubble_hotspots"][:12]:
            print(f"  {h['self_pct']:6.1f}% {h['incl_pct']:6.1f}% {h['self_samples']:8d}  {h['frame']}")

    if res.get("native_hotspots"):
        print("\n[4c] Native Commit Callsites After CPU-Starved Gaps")
        for h in res["native_hotspots"][:8]:
            print(f"  {h['pct']:6.1f}% ({h['count']:4d}x)  {h['frame']}")

    if res.get("off_cpu_hotspots"):
        print("\n[4d] Off-CPU Blocked Native Stacks (Mach Wall-Clock: waitUntilCompleted / Locks / GIL)")
        print(f"  {'Self %':>7} {'Incl %':>7} {'Samples':>8}  {'Blocked Native Frame (image:symbol)'}")
        print("  " + "-" * 84)
        for h in res["off_cpu_hotspots"][:10]:
            print(f"  {h['self_pct']:6.1f}% {h['incl_pct']:6.1f}% {h['self_samples']:8d}  {h['frame']}")

    llm = res.get("llm") or {}
    if llm:
        rf = llm.get("roofline") or {}
        lf = llm.get("layer_folding") or {}
        print(f"\n[5] LLM Inference Analysis ({llm.get('chip', {}).get('chip', ov['device'])} · Peak BW {rf.get('peak_bw_gbs', 0):.1f} GB/s)")
        if llm.get("prefill"):
            pf = llm["prefill"]
            print(f"  Prefill Phase          : {pf['wall_ms']:8.2f} ms wall | {pf['gpu_active_ms']:8.2f} ms GPU ({pf['gpu_util_pct']:5.1f}% util, {pf['dispatch_count']} dispatches)")
        if llm.get("decode"):
            dc = llm["decode"]
            print(f"  Decode Phase           : {dc['wall_ms']:8.2f} ms wall | {dc['gpu_active_ms']:8.2f} ms GPU ({dc['gpu_util_pct']:5.1f}% util, {dc['dispatch_count']} dispatches)")
        if llm.get("step_count", 0) > 0:
            print(f"  Decode Step Latency    : avg {llm['itl_avg_ms']:.2f} ms | p50 {llm['itl_p50_ms']:.2f} ms | p95 {llm['itl_p95_ms']:.2f} ms | p99 {llm['itl_p99_ms']:.2f} ms "
                  f"({llm['effective_toks_per_sec']:.1f} steps/s, jitter {llm['jitter_ratio_p99_p50']:.2f}x, {llm['outlier_steps']} outliers)")
        if lf.get("detected"):
            print(f"  Transformer Layer Fold : ~{lf['estimated_layers_per_step']:.0f} layers/step | ~{lf['dispatches_per_layer']:.1f} dispatches/layer | avg {lf['avg_layer_gpu_ms']:.3f} ms/layer")
        if llm.get("moe", {}).get("detected"):
            moe = llm["moe"]
            print(f"  MoE / Expert Kernels   : {moe['gpu_ms']:.3f} ms ({moe['pct_gpu']:.1f}% GPU, {moe['calls']} dispatches)")
        if rf.get("weighted_avg_bw_gbs") is not None:
            print(f"  Bound-Buffer BW (Est.) : weighted avg {rf['weighted_avg_bw_gbs']:.1f} GB/s ({rf['bw_efficiency_pct']:.1f}% of {rf['peak_bw_gbs']:.0f} GB/s ceiling, peak {rf['peak_measured_bw_gbs']:.1f} GB/s · NOT DRAM counter)")
        if rf.get("theo_dense_toks_per_sec") is not None and rf.get("resident_vram_gb", 0) >= 0.5:
            print(f"  Dense BW Ceiling (ref) : {rf['resident_vram_gb']:.2f} GB VRAM / {rf['peak_bw_gbs']:.0f} GB/s = {rf['theo_dense_ms_per_tok']:.1f} ms/tok ({rf['theo_dense_toks_per_sec']:.1f} tok/s max dense)")
        kv_s = llm.get("kv_cache") or {}
        if kv_s.get("detected"):
            print(f"  KV Cache Diagnostics   : peak util {kv_s.get('peak_utilization_pct')}% | labeled Metal KV bufs={kv_s.get('labeled_metal_buffers')} ({kv_s.get('labeled_metal_alloc_mb')} MB)")
        sd_s = llm.get("speculative_decoding") or {}
        if sd_s.get("detected"):
            print(f"  Speculative Decoding   : acceptance {sd_s['acceptance_rate_pct']:.1f}% ({sd_s['accepted_tokens']}/{sd_s['draft_tokens']}) | mean len {sd_s['mean_acceptance_length']} | est speedup {sd_s.get('estimated_speedup_vs_target_only')}x")
        mr_s = llm.get("moe_routing") or {}
        if mr_s.get("detected"):
            print(f"  MoE Expert Routing     : {mr_s['active_experts']} experts | max/mean imbalance {mr_s['max_to_mean_imbalance']}x (Gini {mr_s['gini_imbalance']})")
        for qrow in (llm.get("quantization") or [])[:4]:
            print(f"  Quant Roofline ({qrow['quant_format']:<5}) : {qrow['total_gpu_ms']:.2f} ms | {qrow['effective_logical_bw_gbs']:.1f} GB/s logical | {qrow['effective_tflops']:.3f} TFLOPS ({qrow['ops']} ops)")

    if res.get("hw_counters"):
        print(f"\n[5b] Imported Xcode GPU Hardware Counters ({ov.get('hw_counter_samples', 0)} rows)")
        print(f"  {'Counter Channel':<38} {'Schema':<26} {'Avg':>10} {'Peak':>10} {'N':>6}")
        print("  " + "-" * 94)
        for hc in res["hw_counters"][:16]:
            mname = hc["metric"] if len(hc["metric"]) <= 38 else hc["metric"][:35] + "..."
            sname = hc["schema"] if len(hc["schema"]) <= 26 else hc["schema"][:23] + "..."
            print(f"  {mname:<38} {sname:<26} {hc['avg']:10.2f} {hc['max']:10.2f} {hc['samples']:6d}")

    print("\n[6] Automated Bottleneck Diagnostics")
    for d in res["diagnostics"]:
        tag = {"critical": "CRIT", "warning": "WARN", "info": "INFO"}.get(d["severity"], "INFO")
        print(f"  [{tag}] {d['title']}  —  {d['metric']}")
        print(f"         {d['detail']}")

    health = res.get("health") or {}
    if health:
        cs_str = ", ".join(health.get("supported_counter_sets") or []) or "timestamp"
        freq_mhz = f"{health['gpu_timestamp_freq_hz'] / 1e6:.0f} MHz" if health.get("gpu_timestamp_freq_hz") else "1 GHz"
        pert_str = ", ".join(health.get("perturbation_modes") or []) or "none"
        print(f"\n[7] Instrumentation Health & Provenance")
        print(f"  Exposed MTLCounterSets : {cs_str}  (stage_boundary={health.get('supports_stage_boundary')}, dispatch_boundary={health.get('supports_dispatch_boundary')}, mtl4_heap={health.get('mtl4_counter_heap')})")
        print(f"  Clock / Perturbation   : freq={freq_mhz} | anchors={health.get('clock_anchors_count', 0)} | drift={health.get('clock_drift_us', 0):.2f} µs | perturbation={pert_str}")
        print(f"  Drops / Artifacts      : dropped_nat={health.get('nat_dropped_samples', 0)} | counter_err={health.get('counter_alloc_failures', 0)} | MSL_sources={health.get('shader_sources_captured', 0)} | PSO_refl={health.get('pso_reflections_captured', 0)}")
        print("  Metric Provenance      : GPU timing/Blit=hardware · Sync/Queue/Allocs=measured · Occ/Reg=compiler · BoundBW/SIMD=estimated · L1/L2/ALU=apple_tooling|unsupported")

    print("")
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    return _print_summary(args.trace, top_k=args.top, as_json=args.json)


def cmd_diff(args: argparse.Namespace) -> int:
    ba = load_trace(args.trace_a)
    bb = load_trace(args.trace_b)
    aa = analyze_trace(ba)
    ab = analyze_trace(bb)
    diff = diff_traces(aa, ab)
    from .inference import detect_regressions
    thresh = float(getattr(args, "threshold", 10.0))
    diff["regressions"] = detect_regressions(aa, ab, threshold_pct=thresh)

    if args.json:
        print(json.dumps({"a": aa["overview"], "b": ab["overview"], "diff": diff}, indent=2))
        if getattr(args, "fail_on_regression", False) and diff["regressions"]["status"] == "REGRESSION":
            return 2
        return 0

    na, nb = diff["name_a"], diff["name_b"]
    print("=" * 94)
    print(f" msight Head-to-Head Diff:  A = {na}   vs   B = {nb}")
    print("=" * 94)

    print(f"\n  {'Metric':<32} {na[:16]:>16} {nb[:16]:>16} {'Delta (A-B)':>14} {'A / B':>10}")
    print("  " + "-" * 90)
    for m in diff["metrics"]:
        r = f"{m['ratio_a_over_b']:.2f}x" if m["ratio_a_over_b"] is not None else "n/a"
        print(f"  {m['metric']:<32} {m['a']:16.2f} {m['b']:16.2f} {m['delta']:+14.2f} {r:>10}")

    print(f"\n  {'Category':<20} {'A ms':>10} {'B ms':>10} {'Delta ms':>10} {'A calls':>9} {'B calls':>9}")
    print("  " + "-" * 74)
    for c in diff["categories"]:
        print(
            f"  {c['category']:<20} {c['a_ms']:10.3f} {c['b_ms']:10.3f} {c['delta_ms']:+10.3f} "
            f"{c['a_calls']:9d} {c['b_calls']:9d}"
        )

    reg = diff["regressions"]
    print(f"\n[Regression Check: {reg['status']} (threshold ±{reg['threshold_pct']:.0f}%)]")
    for r in reg.get("regressions") or ():
        print(f"  [REGR] {r['metric']:<36} {r['baseline']} -> {r['candidate']} ({r['delta_pct']:+.1f}%)")
    for imp in reg.get("improvements") or ():
        print(f"  [IMPR] {imp['metric']:<36} {imp['baseline']} -> {imp['candidate']} ({imp['delta_pct']:+.1f}%)")

    print("\n[Root-Cause Summary]")
    for t in diff["takeaways"]:
        print(f"  • {t}")
    print("")
    if getattr(args, "fail_on_regression", False) and reg["status"] == "REGRESSION":
        return 2
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    bundle = load_trace(args.trace)
    export_perfetto(bundle, args.output)
    print(f"[msight] Exported Perfetto / Chrome Trace JSON -> {args.output}")
    return 0


def cmd_import_xctrace(args: argparse.Namespace) -> int:
    out = import_xctrace(args.input, args.output, tag=args.tag)
    print(f"[msight] Imported xctrace trace -> {out}")
    return 0


def cmd_attach_xctrace(args: argparse.Namespace) -> int:
    out = import_xctrace(args.input, args.trace, counters_only=True)
    print(f"[msight] Attached Xcode GPU hardware counters from {args.input} -> {out}/xctrace_counters.jsonl")
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    serve_ui(
        trace_a_path=args.trace_a,
        trace_b_path=args.trace_b,
        host=args.host,
        port=args.port,
        open_browser=not args.no_open,
        start_ms=getattr(args, "start_ms", None),
        end_ms=getattr(args, "end_ms", None),
    )
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Run built-in native Metal A/B transformer-block demo (naive vs fused/pipelined)."""
    ensure_native_built()
    base_dir = os.path.abspath(args.output)
    trace_a = os.path.join(base_dir, "demo_naive_unfused")
    trace_b = os.path.join(base_dir, "demo_fused_pipelined")

    print("[msight demo] Step 1/2: Profiling naive unfused + host-synced Metal decode loop...", file=sys.stderr)
    rec_a = build_parser().parse_args([
        "--no-banner",
        "record",
        "--per-dispatch",
        "--no-py-stacks",
        "--native-stacks",
        "--tag",
        "naive_unfused",
        "-o",
        trace_a,
        "--",
        DEMO_BIN_PATH,
        "--steps",
        str(args.steps),
    ])
    cmd_record(rec_a)

    print("[msight demo] Step 2/2: Profiling fused + pipelined Metal decode loop...", file=sys.stderr)
    rec_b = build_parser().parse_args([
        "--no-banner",
        "record",
        "--per-dispatch",
        "--no-py-stacks",
        "--tag",
        "fused_pipelined",
        "-o",
        trace_b,
        "--",
        DEMO_BIN_PATH,
        "--pipelined",
        "--steps",
        str(args.steps),
    ])
    cmd_record(rec_b)

    diff_args = build_parser().parse_args(["--no-banner", "diff", trace_a, trace_b])
    cmd_diff(diff_args)

    if args.ui:
        serve_ui(trace_a, trace_b, host="127.0.0.1", port=args.port, open_browser=True)
    else:
        print(f"[msight demo] Launch interactive Nsight UI with:\n  ./bin/msight ui {trace_a} {trace_b}")
    return 0


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _send_streaming_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    req_idx: int,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )

    t_start = clock_uptime_ns()
    t_first: int | None = None
    tok_timestamps: list[int] = []
    tokens = 0
    with _NO_PROXY_OPENER.open(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or delta.get("reasoning_content")
                if content:
                    now_t = clock_uptime_ns()
                    if t_first is None:
                        t_first = now_t
                    tok_timestamps.append(now_t)
                    tokens += 1
    t_end = clock_uptime_ns()
    return {
        "req_idx": req_idx,
        "start_ns": t_start,
        "first_ns": t_first or t_end,
        "end_ns": t_end,
        "tokens": tokens,
        "tok_timestamps": tok_timestamps,
    }


def _discover_model(base_url: str, wait_sec: float = 180.0) -> str:
    url = base_url.rstrip("/") + "/v1/models"
    deadline = time.monotonic() + max(1.0, wait_sec)
    printed_wait = False
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with _NO_PROXY_OPENER.open(url, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data") or []
            if not models:
                raise RuntimeError(f"No models reported by {url}; specify --model explicitly.")
            return str(models[0]["id"])
        except Exception as exc:
            last_err = exc
            if not printed_wait:
                print(f"[msight bench] Waiting for {url} to become ready (up to {int(wait_sec)}s)...", file=sys.stderr)
                printed_wait = True
            time.sleep(1.5)
    raise RuntimeError(f"Timed out waiting for {url} after {int(wait_sec)}s (last error: {last_err})")


def cmd_bench(args: argparse.Namespace) -> int:
    model = args.model or _discover_model(args.url)
    prompt = args.prompt
    if args.prompt_tokens and args.prompt_tokens > 0:
        unit = "Explain how Apple Silicon unified memory and Metal compute shaders accelerate LLM inference. "
        repeats = max(1, (args.prompt_tokens // 14))
        prompt = (unit * repeats).strip()

    print(f"[msight bench] Target: {args.url} | Model: {model} | Concurrency: {args.concurrency} | Max tokens: {args.max_tokens}")

    if not args.no_warmup:
        print("[msight bench] Running 1 warmup request (excluded from capture)...")
        _send_streaming_completion(args.url, model, "Say hi.", 8, -1)

    ctrl_file = _control_file_for_trace(args.trace) if args.trace else None
    pre_trace_bytes = 0
    if args.trace and os.path.isdir(args.trace):
        for fn in os.listdir(args.trace):
            if fn.startswith("pid_") and fn.endswith(".jsonl"):
                pre_trace_bytes += os.path.getsize(os.path.join(args.trace, fn))

    if ctrl_file:
        with open(ctrl_file, "w", encoding="utf-8") as f:
            f.write("1\n")
        time.sleep(0.08)

    bench_start = clock_uptime_ns()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(_send_streaming_completion, args.url, model, prompt, args.max_tokens, i)
            for i in range(args.requests)
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    bench_end = clock_uptime_ns()

    if ctrl_file:
        time.sleep(0.12)
        with open(ctrl_file, "w", encoding="utf-8") as f:
            f.write("0\n")

        marker_file = os.path.join(os.path.abspath(args.trace), "bench_markers.jsonl")
        with open(marker_file, "a", encoding="utf-8") as mf:
            mf.write(json.dumps({
                "t": "range",
                "pid": 0,
                "tid": 0,
                "run_id": bench_start,
                "name": f"bench ({args.requests} reqs, c={args.concurrency})",
                "cat": "bench",
                "start_ns": bench_start,
                "end_ns": bench_end,
            }) + "\n")
            for r in results:
                mf.write(json.dumps({
                    "t": "range",
                    "pid": 0,
                    "tid": r["req_idx"] + 1,
                    "run_id": bench_start,
                    "name": f"req#{r['req_idx']} prefill (TTFT)",
                    "cat": "prefill",
                    "start_ns": r["start_ns"],
                    "end_ns": r["first_ns"],
                }) + "\n")
                mf.write(json.dumps({
                    "t": "range",
                    "pid": 0,
                    "tid": r["req_idx"] + 1,
                    "run_id": bench_start,
                    "name": f"req#{r['req_idx']} decode ({r['tokens']} chunks)",
                    "cat": "decode",
                    "start_ns": r["first_ns"],
                    "end_ns": r["end_ns"],
                }) + "\n")
                for ti, ts_tok in enumerate(r.get("tok_timestamps") or ()):
                    mf.write(json.dumps({
                        "t": "tok",
                        "run_id": bench_start,
                        "req_idx": r["req_idx"],
                        "tok_idx": ti,
                        "ts_ns": ts_tok,
                    }) + "\n")

        post_trace_bytes = 0
        for fn in os.listdir(args.trace):
            if fn.startswith("pid_") and fn.endswith(".jsonl"):
                post_trace_bytes += os.path.getsize(os.path.join(args.trace, fn))
        if post_trace_bytes <= pre_trace_bytes:
            print(
                f"\n[msight bench] WARNING: 0 new GPU trace bytes were written to {args.trace}!\n"
                f"  The server answering {args.url} is likely NOT the process launched with `msight record -o {args.trace}`\n"
                f"  (e.g., an older server is still bound to that port, or the binary is hardened-signed — use `--backend xctrace`).",
                file=sys.stderr,
            )

    total_sec = (bench_end - bench_start) / 1e9
    total_toks = sum(r["tokens"] for r in results)
    ttfts_ms = [(r["first_ns"] - r["start_ns"]) / 1e6 for r in results]
    decode_ms = [(r["end_ns"] - r["first_ns"]) / 1e6 for r in results]
    avg_ttft = sum(ttfts_ms) / max(1, len(ttfts_ms))
    avg_tpot = (sum(decode_ms) / max(1, total_toks - len(results))) if total_toks > len(results) else 0.0

    print("\n[msight bench] Results")
    print(f"  Wall Time        : {total_sec:.3f} s")
    print(f"  Total Chunks     : {total_toks}")
    print(f"  Aggregate Speed  : {total_toks / max(1e-6, total_sec):.2f} tok/s")
    print(f"  Avg TTFT         : {avg_ttft:.1f} ms")
    print(f"  Avg TPOT / ITL   : {avg_tpot:.2f} ms/tok")
    if args.trace:
        print(f"  Trace Markers    : saved to {args.trace}/bench_markers.jsonl")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    """Run a (context_length x concurrency) scaling sweep against any OpenAI-compatible server."""
    model = args.model or _discover_model(args.url)
    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    concs = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]

    print(f"[msight sweep] Target: {args.url} | Model: {model}")
    print(f"[msight sweep] Contexts: {contexts} | Concurrency: {concs} | Max tokens: {args.max_tokens}")

    if not args.no_warmup:
        print("[msight sweep] Running warmup request...")
        _send_streaming_completion(args.url, model, "Hello.", 8, -1)

    rows: list[dict[str, Any]] = []
    unit = "Analyze Metal compute shaders, unified memory bandwidth, continuous batching, and paged KV caches on Apple Silicon GPUs. "

    for ctx_len in contexts:
        prompt = (unit * max(1, ctx_len // 16)).strip()
        for conc in concs:
            n_reqs = max(conc, args.requests)
            t0 = clock_uptime_ns()
            results: list[dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [
                    pool.submit(_send_streaming_completion, args.url, model, prompt, args.max_tokens, i)
                    for i in range(n_reqs)
                ]
                for fut in concurrent.futures.as_completed(futs):
                    results.append(fut.result())
            t1 = clock_uptime_ns()

            wall_s = max(1e-6, (t1 - t0) / 1e9)
            total_toks = sum(r["tokens"] for r in results)
            ttfts = [(r["first_ns"] - r["start_ns"]) / 1e6 for r in results]
            dec_ms = [(r["end_ns"] - r["first_ns"]) / 1e6 for r in results]
            avg_ttft = sum(ttfts) / max(1, len(ttfts))
            prefill_tps = (ctx_len / (avg_ttft / 1000.0)) if avg_ttft > 0 else 0.0
            agg_tps = total_toks / wall_s
            per_req_tps = (
                sum((r["tokens"] / max(1e-6, (r["end_ns"] - r["first_ns"]) / 1e9)) for r in results)
                / max(1, len(results))
            )
            row = {
                "context_tokens": ctx_len,
                "concurrency": conc,
                "requests": n_reqs,
                "avg_ttft_ms": round(avg_ttft, 2),
                "prefill_tok_s": round(prefill_tps, 1),
                "decode_per_req_tok_s": round(per_req_tps, 2),
                "aggregate_tok_s": round(agg_tps, 2),
                "avg_decode_ms": round(sum(dec_ms) / max(1, len(dec_ms)), 1),
            }
            rows.append(row)
            print(
                f"  ctx={ctx_len:5d}  c={conc:2d}  |  TTFT={avg_ttft:7.1f} ms  "
                f"Prefill={prefill_tps:6.0f} tok/s  Decode/req={per_req_tps:5.1f} tok/s  Agg={agg_tps:6.1f} tok/s"
            )

    print("\n" + "=" * 88)
    print(f" msight Scaling Sweep Summary — {model}")
    print("=" * 88)
    print(f"  {'Ctx':>6} {'Conc':>5} {'TTFT (ms)':>11} {'Prefill tok/s':>14} {'Decode/req':>12} {'Agg tok/s':>11}")
    print("  " + "-" * 65)
    for r in rows:
        print(
            f"  {r['context_tokens']:6d} {r['concurrency']:5d} {r['avg_ttft_ms']:11.1f} "
            f"{r['prefill_tok_s']:14.1f} {r['decode_per_req_tok_s']:12.2f} {r['aggregate_tok_s']:11.2f}"
        )

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"url": args.url, "model": model, "rows": rows}, f, indent=2)
        print(f"\n[msight sweep] Saved scaling results -> {args.output}")
    return 0


def cmd_inspect_shader(args: argparse.Namespace) -> int:
    path = os.path.abspath(args.path)
    if path.endswith(".metallib"):
        res = analyze_metallib(path)
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            res = analyze_msl_source(f.read()) or {}
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    if path.endswith(".metallib"):
        print(f"[msight inspect-shader] {res['path']} (triple={res.get('target_triple')}, symbols={res['symbol_count']}, provenance=static_analysis)")
        for kname, km in list(res.get("kernels", {}).items())[:30]:
            print(
                f"  {kname:<36} insts={km['air_instruction_count']:4d}  fma={km['fma_ops']:3d}  "
                f"dev_ld/st={km['device_loads']}/{km['device_stores']}  tg_ld/st={km['threadgroup_loads']}/{km['threadgroup_stores']}  "
                f"bar={km['barriers']}  simd={km['simd_collective_ops']}  mat={km['simdgroup_matrix_ops']}"
            )
    else:
        print(json.dumps(res, indent=2))
    return 0


def cmd_compress(args: argparse.Namespace) -> int:
    out_files = compress_trace_dir(args.trace, codec=args.codec, remove_raw=args.remove_raw)
    print(f"[msight compress] Compressed {len(out_files)} file(s) using {args.codec}:")
    for p in out_files:
        sz_kb = os.path.getsize(p) / 1024.0
        print(f"  {p} ({sz_kb:.1f} KB)")
    return 0


def cmd_apple_tools(args: argparse.Namespace) -> int:
    if args.gputrace:
        res = inspect_gputrace_cli(args.gputrace)
    elif args.atrc:
        res = import_metalperftrace_overview(args.atrc)
    else:
        res = discover_apple_tools()
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="msight",
        description="Nsight-style GPU Systems & Compute Profiler for Apple Silicon Metal",
    )
    p.add_argument("--no-banner", action="store_true", help="Suppress ASCII GPU banner")
    sub = p.add_subparsers(dest="subcmd", required=True)

    sp = sub.add_parser("build", help="Compile native Metal interposer & telemetry libraries")
    sp.set_defaults(func=cmd_build)

    sp = sub.add_parser("check", help="Run P0 measurement correctness & hardware self-validation suite on your GPU")
    sp.set_defaults(func=cmd_check)

    sp = sub.add_parser("microbench", help="Run deterministic Metal GPU bandwidth, FLOPS, GEMM, GEMV & overhead microbenchmarks")
    sp.add_argument("--iters", type=int, default=8, help="Iterations per microbenchmark (default 8)")
    sp.add_argument("--json", action="store_true", help="Output raw JSON")
    sp.set_defaults(func=cmd_microbench)

    sp = sub.add_parser("record", help="Profile a Metal process (or server) via DYLD interposition or xctrace")
    sp.add_argument("-o", "--output", required=True, help="Output trace directory (e.g. traces/vllm)")
    sp.add_argument("--per-dispatch", action="store_true", help="Nsight Compute mode: exact hardware GPU timing per kernel dispatch")
    sp.add_argument("--paused", action="store_true", help="Start capture paused (skip model loading; enable via `msight start` or `msight bench`)")
    sp.add_argument("--duration", type=float, default=None, help="Auto-stop target after N seconds")
    sp.add_argument("--tag", default=None, help="Label for this engine/run (e.g. vllm-metal or splash)")
    sp.add_argument("--no-buffers", action="store_true", help="Disable MTLBuffer allocation/free tracking")
    sp.add_argument("--no-py-stacks", action="store_true", help="Disable synchronized Python call-stack sampling")
    sp.add_argument("--stack-hz", type=float, default=250.0, help="Python stack sampling frequency in Hz (default 250)")
    sp.add_argument("--native-stacks", action="store_true", help="Enable continuous SIGPROF native C/C++/Rust/Swift CPU stack sampling + commit callsites")
    sp.add_argument("--native-hz", type=int, default=100, help="Continuous native stack sampling frequency in Hz (default 100, range 10-500)")
    sp.add_argument("--wall-stacks", action="store_true", help="Enable safe Mach wall-clock sampler to capture off-CPU blocked stacks (waitUntilCompleted, locks, GIL)")
    sp.add_argument("--wall-hz", type=int, default=50, help="Mach wall-clock sampling frequency in Hz (default 50, range 5-200)")
    sp.add_argument("--adapter", default=None, help="Comma-separated optional framework adapters (vllm_metal,mlx,torch_mps)")
    sp.add_argument("--no-telemetry", action="store_true", help="Disable unprivileged IOKit IOAccelerator GPU telemetry")
    sp.add_argument("--gputrace", default=None, help="Trigger an Xcode .gputrace capture for private shader ALU/memory/occupancy counters")
    sp.add_argument("--gputrace-skip", type=int, default=0, help="Skip N command buffers before starting .gputrace capture")
    sp.add_argument("--gputrace-count", type=int, default=2, help="Number of command buffers to capture into .gputrace (default 2)")
    sp.add_argument("--append", action="store_true", help="Append into existing output directory")
    sp.add_argument("--backend", choices=["dyld", "xctrace"], default="dyld", help="Capture backend (dyld default; xctrace fallback for hardened binaries)")
    sp.add_argument("--summary", action="store_true", help="Print summary automatically when target exits")
    sp.add_argument("command", nargs=argparse.REMAINDER, help="Target command after `--`")
    sp.set_defaults(func=cmd_record)

    sp = sub.add_parser("start", help="Resume live capture for a paused `msight record` server")
    sp.add_argument("trace", help="Trace directory passed to `msight record -o`")
    sp.set_defaults(func=cmd_start)

    sp = sub.add_parser("stop", help="Pause live capture for a running `msight record` server")
    sp.add_argument("trace", help="Trace directory passed to `msight record -o`")
    sp.set_defaults(func=cmd_stop)

    sp = sub.add_parser("summary", help="Print Nsight-style GPU utilization, VRAM, bubble stacks, kernel table & diagnostics")
    sp.add_argument("trace", help="Trace directory or .jsonl file")
    sp.add_argument("--top", type=int, default=20, help="Number of hot kernels to display")
    sp.add_argument("--json", action="store_true", help="Output raw JSON")
    sp.set_defaults(func=cmd_summary)

    sp = sub.add_parser("diff", help="Head-to-head comparison of two Metal traces (e.g. vllm-metal vs splash)")
    sp.add_argument("trace_a", help="First trace (baseline)")
    sp.add_argument("trace_b", help="Second trace (candidate)")
    sp.add_argument("--threshold", type=float, default=10.0, help="Regression/improvement threshold %% (default 10)")
    sp.add_argument("--fail-on-regression", action="store_true", help="Exit with status 2 if regressions are detected (for CI)")
    sp.add_argument("--json", action="store_true", help="Output raw JSON")
    sp.set_defaults(func=cmd_diff)

    sp = sub.add_parser("bench", help="Benchmark an OpenAI-compatible server while auto-capturing a clean GPU trace window")
    sp.add_argument("--url", default="http://127.0.0.1:8000", help="Server base URL")
    sp.add_argument("--model", default=None, help="Model ID (auto-detected via /v1/models if omitted)")
    sp.add_argument("--trace", default=None, help="Trace directory to auto-start/stop capture and annotate with TTFT/decode ranges & token timestamps")
    sp.add_argument("-c", "--concurrency", type=int, default=1, help="Concurrent requests")
    sp.add_argument("-n", "--requests", type=int, default=1, help="Total requests to send")
    sp.add_argument("--max-tokens", type=int, default=128, help="Max output tokens per request")
    sp.add_argument("--prompt", default="Write a detailed explanation of continuous batching and paged attention on Apple Silicon GPUs.", help="Prompt text")
    sp.add_argument("--prompt-tokens", type=int, default=0, help="Approximate prompt length in tokens (overrides --prompt)")
    sp.add_argument("--no-warmup", action="store_true", help="Skip warmup request")
    sp.set_defaults(func=cmd_bench)

    sp = sub.add_parser("sweep", help="Sweep context length x concurrency to profile prefill/decode scaling & continuous batching")
    sp.add_argument("--url", default="http://127.0.0.1:8000", help="Server base URL")
    sp.add_argument("--model", default=None, help="Model ID (auto-detected via /v1/models if omitted)")
    sp.add_argument("--contexts", default="256,1024,4096", help="Comma-separated prompt token lengths")
    sp.add_argument("--concurrency", default="1,4", help="Comma-separated concurrency levels")
    sp.add_argument("-n", "--requests", type=int, default=1, help="Min requests per cell")
    sp.add_argument("--max-tokens", type=int, default=64, help="Max output tokens per request")
    sp.add_argument("--no-warmup", action="store_true", help="Skip warmup request")
    sp.add_argument("-o", "--output", default=None, help="Optional JSON output file for sweep matrix")
    sp.set_defaults(func=cmd_sweep)

    sp = sub.add_parser("export", help="Export trace to Perfetto / Chrome Trace JSON")
    sp.add_argument("trace", help="Input trace directory or .jsonl file")
    sp.add_argument("-o", "--output", required=True, help="Output .json path")
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("import-xctrace", help="Import an Xcode Instruments Metal System Trace (.trace) bundle")
    sp.add_argument("input", help="Path to .trace bundle")
    sp.add_argument("-o", "--output", required=True, help="Output msight trace directory")
    sp.add_argument("--tag", default=None, help="Label for trace")
    sp.set_defaults(func=cmd_import_xctrace)

    sp = sub.add_parser("attach-xctrace", help="Attach Xcode Instruments GPU hardware counters (.trace) onto an existing msight trace")
    sp.add_argument("trace", help="Existing msight trace directory")
    sp.add_argument("input", help="Path to Xcode Instruments .trace bundle")
    sp.set_defaults(func=cmd_attach_xctrace)

    sp = sub.add_parser("ui", help="Open interactive Nsight-style Web UI (single trace or side-by-side diff)")
    sp.add_argument("trace_a", help="Primary trace directory")
    sp.add_argument("trace_b", nargs="?", default=None, help="Optional second trace for side-by-side comparison")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--start-ms", type=float, default=None, help="Load only events at or after offset ms from trace start")
    sp.add_argument("--end-ms", type=float, default=None, help="Load only events at or before offset ms from trace start")
    sp.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    sp.set_defaults(func=cmd_ui)

    sp = sub.add_parser("inspect-shader", help="Offline static AIR / MSL inspection of a .metallib or .metal shader (provenance: static_analysis)")
    sp.add_argument("path", help="Path to .metallib or .metal file")
    sp.add_argument("--json", action="store_true", help="Output JSON")
    sp.set_defaults(func=cmd_inspect_shader)

    sp = sub.add_parser("compress", help="Compress trace .jsonl files using zstd (Python 3.14+) or gzip")
    sp.add_argument("trace", help="Trace directory")
    sp.add_argument("--codec", choices=["zstd", "gzip"], default="zstd")
    sp.add_argument("--remove-raw", action="store_true", help="Remove raw .jsonl after compression")
    sp.set_defaults(func=cmd_compress)

    sp = sub.add_parser("apple-tools", help="Discover available Apple CLI tooling or inspect .gputrace/.atrc via official CLI")
    sp.add_argument("--gputrace", default=None, help="Inspect a .gputrace via Apple gpudebug CLI")
    sp.add_argument("--atrc", default=None, help="Import a metalperftrace .atrc overview via official JSON CLI")
    sp.set_defaults(func=cmd_apple_tools)

    sp = sub.add_parser("demo", help="Run built-in native Metal A/B benchmark (naive vs fused/pipelined) with zero model downloads")
    sp.add_argument("-o", "--output", default="traces/demo", help="Output directory for demo traces")
    sp.add_argument("--steps", type=int, default=16, help="Decode steps per run (default 16)")
    sp.add_argument("--ui", action="store_true", help="Automatically launch the interactive Nsight Web UI after demo completes")
    sp.add_argument("--port", type=int, default=8765)
    sp.set_defaults(func=cmd_demo)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "no_banner", False) and not getattr(args, "json", False):
        print_banner(stream=sys.stderr)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
