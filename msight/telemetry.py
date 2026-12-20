"""Unprivileged Apple Silicon GPU hardware telemetry, thermal, VM pressure & process metrics sampler."""

from __future__ import annotations

import ctypes
import json
import os
import threading
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TELEMETRY_DYLIB = os.path.join(PROJECT_ROOT, "native", "libmsight_telemetry.dylib")


class _TelemetrySampleV2(ctypes.Structure):
    _fields_ = [
        ("ts_ns", ctypes.c_uint64),
        ("dev_util_pct", ctypes.c_int32),
        ("ren_util_pct", ctypes.c_int32),
        ("tiler_util_pct", ctypes.c_int32),
        ("thermal_state", ctypes.c_int32),
        ("vm_pressure_level", ctypes.c_int32),
        ("thread_count", ctypes.c_int32),
        ("gpu_recovery_count", ctypes.c_int32),
        ("sys_in_use_bytes", ctypes.c_uint64),
        ("sys_alloc_bytes", ctypes.c_uint64),
        ("alloc_pb_bytes", ctypes.c_uint64),
        ("rss_bytes", ctypes.c_uint64),
        ("phys_footprint_bytes", ctypes.c_uint64),
        ("wired_bytes", ctypes.c_uint64),
        ("cpu_user_ns", ctypes.c_uint64),
        ("cpu_sys_ns", ctypes.c_uint64),
        ("context_switches", ctypes.c_uint64),
        ("page_faults", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
    ]


class TelemetrySampler:
    """Polls IOAccelerator PerformanceStatistics, thermal/VM pressure & target process metrics at ~20 Hz."""

    def __init__(
        self,
        out_dir: str,
        target_pid: int,
        ctrl_file: str | None = None,
        start_paused: bool = False,
        hz: float = 20.0,
    ) -> None:
        self.out_dir = out_dir
        self.target_pid = target_pid
        self.ctrl_file = ctrl_file
        self.interval = 1.0 / max(2.0, min(100.0, hz))
        self._enabled = not start_paused
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lib: ctypes.CDLL | None = None
        self._has_v2 = False

        if os.path.isfile(TELEMETRY_DYLIB):
            lib = ctypes.CDLL(TELEMETRY_DYLIB)
            if hasattr(lib, "msight_sample_gpu_telemetry_v2"):
                lib.msight_sample_gpu_telemetry_v2.argtypes = [
                    ctypes.c_int,
                    ctypes.POINTER(_TelemetrySampleV2),
                ]
                lib.msight_sample_gpu_telemetry_v2.restype = ctypes.c_int
                self._has_v2 = True
            self._lib = lib

    def _is_capturing(self) -> bool:
        if self.ctrl_file:
            try:
                with open(self.ctrl_file, "r", encoding="utf-8") as f:
                    ch = f.read(1)
                if ch in ("1", "t", "T"):
                    self._enabled = True
                elif ch in ("0", "f", "F"):
                    self._enabled = False
            except OSError:
                pass
        return self._enabled

    def _run(self) -> None:
        if self._lib is None or not self._has_v2:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "telemetry.jsonl")
        sample = _TelemetrySampleV2()
        prev_ts = 0
        prev_cpu = 0
        prev_csw = 0

        with open(path, "a", encoding="utf-8", buffering=32768) as fp:
            n = 0
            while not self._stop.is_set():
                t0 = time.monotonic()
                if self._is_capturing():
                    rc = self._lib.msight_sample_gpu_telemetry_v2(self.target_pid, ctypes.byref(sample))
                    if rc == 0:
                        ts = int(sample.ts_ns)
                        cpu_tot = int(sample.cpu_user_ns) + int(sample.cpu_sys_ns)
                        csw = int(sample.context_switches)
                        cpu_pct = 0.0
                        csw_rate = 0.0
                        if prev_ts > 0 and ts > prev_ts:
                            dt_ns = ts - prev_ts
                            if cpu_tot >= prev_cpu:
                                cpu_pct = round(100.0 * (cpu_tot - prev_cpu) / dt_ns, 1)
                            if csw >= prev_csw:
                                csw_rate = round((csw - prev_csw) * 1e9 / dt_ns, 1)
                        prev_ts = ts
                        prev_cpu = cpu_tot
                        prev_csw = csw

                        fp.write(
                            json.dumps(
                                {
                                    "t": "telem",
                                    "pid": self.target_pid,
                                    "ts_ns": ts,
                                    "dev_util_pct": int(sample.dev_util_pct),
                                    "ren_util_pct": int(sample.ren_util_pct),
                                    "tiler_util_pct": int(sample.tiler_util_pct),
                                    "thermal_state": int(sample.thermal_state),
                                    "vm_pressure_level": int(sample.vm_pressure_level),
                                    "thread_count": int(sample.thread_count),
                                    "gpu_recovery_count": int(sample.gpu_recovery_count),
                                    "sys_in_use_bytes": int(sample.sys_in_use_bytes),
                                    "sys_alloc_bytes": int(sample.sys_alloc_bytes),
                                    "alloc_pb_bytes": int(sample.alloc_pb_bytes),
                                    "rss_bytes": int(sample.rss_bytes),
                                    "phys_footprint_bytes": int(sample.phys_footprint_bytes),
                                    "wired_bytes": int(sample.wired_bytes),
                                    "cpu_util_pct": cpu_pct,
                                    "csw_per_sec": csw_rate,
                                    "context_switches": csw,
                                    "page_faults": int(sample.page_faults),
                                    "pageins": int(sample.pageins),
                                },
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        n += 1
                        if n >= 16:
                            fp.flush()
                            n = 0
                dt = time.monotonic() - t0
                rem = self.interval - dt
                if rem > 0:
                    self._stop.wait(rem)
            fp.flush()

    def start(self) -> None:
        if self._lib is None or not self._has_v2:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="msight-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)
