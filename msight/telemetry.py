"""Unprivileged Apple Silicon GPU hardware telemetry & process RSS sampler."""

from __future__ import annotations

import ctypes
import json
import os
import threading
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TELEMETRY_DYLIB = os.path.join(PROJECT_ROOT, "native", "libmsight_telemetry.dylib")


class TelemetrySampler:
    """Polls IOAccelerator PerformanceStatistics + target RSS at ~20 Hz on CLOCK_UPTIME_RAW."""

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

        if os.path.isfile(TELEMETRY_DYLIB):
            lib = ctypes.CDLL(TELEMETRY_DYLIB)
            lib.msight_sample_gpu_telemetry.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.msight_sample_gpu_telemetry.restype = ctypes.c_int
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
        if self._lib is None:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "telemetry.jsonl")
        ts = ctypes.c_uint64()
        dev_u = ctypes.c_int()
        ren_u = ctypes.c_int()
        til_u = ctypes.c_int()
        in_use = ctypes.c_uint64()
        alloc_b = ctypes.c_uint64()
        rss_b = ctypes.c_uint64()

        with open(path, "a", encoding="utf-8", buffering=32768) as fp:
            n = 0
            while not self._stop.is_set():
                t0 = time.monotonic()
                if self._is_capturing():
                    rc = self._lib.msight_sample_gpu_telemetry(
                        self.target_pid,
                        ctypes.byref(ts),
                        ctypes.byref(dev_u),
                        ctypes.byref(ren_u),
                        ctypes.byref(til_u),
                        ctypes.byref(in_use),
                        ctypes.byref(alloc_b),
                        ctypes.byref(rss_b),
                    )
                    if rc == 0:
                        fp.write(
                            json.dumps(
                                {
                                    "t": "telem",
                                    "pid": self.target_pid,
                                    "ts_ns": int(ts.value),
                                    "dev_util_pct": int(dev_u.value),
                                    "ren_util_pct": int(ren_u.value),
                                    "tiler_util_pct": int(til_u.value),
                                    "sys_in_use_bytes": int(in_use.value),
                                    "sys_alloc_bytes": int(alloc_b.value),
                                    "rss_bytes": int(rss_b.value),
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
        if self._lib is None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="msight-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)
