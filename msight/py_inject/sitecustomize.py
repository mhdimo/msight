"""Zero-modification Python call-stack sampler injected via PYTHONPATH by `msight record`.

Samples all Python threads at configurable frequency on the exact same CLOCK_UPTIME_RAW
monotonic clock used by libmsight.dylib GPU hardware timestamps, enabling exact
Python call-stack attribution for every GPU idle bubble.
"""

from __future__ import annotations

import atexit
import ctypes
import importlib.util
import json
import os
import sys
import threading
import time


def _chain_other_sitecustomize() -> None:
    this_dir = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        if not entry or os.path.abspath(entry) == this_dir:
            continue
        cand = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(cand):
            try:
                spec = importlib.util.spec_from_file_location("_msight_chained_sitecustomize", cand)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
            except Exception:
                pass
            break


_chain_other_sitecustomize()


def _shorten_path(filename: str) -> str:
    if not filename:
        return "<unknown>"
    for marker in ("/site-packages/", "/dist-packages/", "/lib/python"):
        idx = filename.find(marker)
        if idx != -1:
            return filename[idx + len(marker) :]
    parts = filename.replace("\\", "/").split("/")
    if len(parts) >= 3:
        return "/".join(parts[-3:])
    return filename


class _PyStackSampler:
    def __init__(self, out_dir: str, ctrl_file: str | None, hz: float) -> None:
        self.out_dir = out_dir
        self.ctrl_file = ctrl_file
        self.interval = 1.0 / max(10.0, min(1000.0, hz))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fp = None
        self._last_ctrl_t = 0.0
        self._enabled = os.environ.get("MSIGHT_START_PAUSED", "0") not in ("1", "t", "T", "true")

        self._libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        self._libc.clock_gettime_nsec_np.argtypes = [ctypes.c_int]
        self._libc.clock_gettime_nsec_np.restype = ctypes.c_uint64
        self._CLOCK_UPTIME_RAW = 8

        self._native_is_enabled = None
        try:
            proc = ctypes.CDLL(None)
            if hasattr(proc, "msight_is_capture_enabled"):
                proc.msight_is_capture_enabled.argtypes = []
                proc.msight_is_capture_enabled.restype = ctypes.c_int
                self._native_is_enabled = proc.msight_is_capture_enabled
        except Exception:
            pass

    def _now_ns(self) -> int:
        return int(self._libc.clock_gettime_nsec_np(self._CLOCK_UPTIME_RAW))

    def _is_capturing(self) -> bool:
        if self._native_is_enabled is not None:
            try:
                return bool(self._native_is_enabled())
            except Exception:
                pass
        if self.ctrl_file:
            now = time.monotonic()
            if now - self._last_ctrl_t >= 0.05:
                self._last_ctrl_t = now
                try:
                    with open(self.ctrl_file, "r", encoding="utf-8") as cf:
                        ch = cf.read(1)
                    if ch in ("1", "t", "T"):
                        self._enabled = True
                    elif ch in ("0", "f", "F"):
                        self._enabled = False
                except OSError:
                    pass
        return self._enabled

    def _ensure_fp(self):
        if self._fp is None:
            os.makedirs(self.out_dir, exist_ok=True)
            path = os.path.join(self.out_dir, f"pystacks_{os.getpid()}.jsonl")
            self._fp = open(path, "a", encoding="utf-8", buffering=65536)
        return self._fp

    def _run(self) -> None:
        self_ident = threading.get_ident()
        pid = os.getpid()
        count = 0
        while not self._stop.is_set():
            t0 = time.monotonic()
            if self._is_capturing():
                ts_ns = self._now_ns()
                try:
                    frames = sys._current_frames()
                except Exception:
                    frames = {}
                fp = self._ensure_fp()
                for tid, frame in frames.items():
                    if tid == self_ident:
                        continue
                    stack = []
                    f = frame
                    depth = 0
                    while f is not None and depth < 24:
                        co = f.f_code
                        stack.append(f"{_shorten_path(co.co_filename)}:{f.f_lineno} {co.co_name}")
                        f = f.f_back
                        depth += 1
                    if stack:
                        # Skip idle background event-loop/wait threads when sampling main work?
                        # Keep all stacks, tag whether leaf is waiting on lock/poll/sleep/eval
                        fp.write(
                            json.dumps(
                                {
                                    "t": "pystack",
                                    "pid": pid,
                                    "tid": tid,
                                    "ts_ns": ts_ns,
                                    "frames": stack,
                                },
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        count += 1
                if count >= 64:
                    fp.flush()
                    count = 0
            elapsed = time.monotonic() - t0
            sleep_for = self.interval - elapsed
            if sleep_for > 0:
                self._stop.wait(sleep_for)

    def start(self) -> None:
        self._stop.clear()
        self._fp = None
        self._thread = threading.Thread(target=self._run, name="msight-pystack", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.3)
        if self._fp is not None:
            try:
                self._fp.flush()
                self._fp.close()
            except Exception:
                pass
            self._fp = None


def _bootstrap() -> None:
    if os.environ.get("MSIGHT_PY_STACKS") != "1":
        return
    out_dir = os.environ.get("MSIGHT_OUT_DIR", "")
    if not out_dir:
        return
    ctrl_file = os.environ.get("MSIGHT_CONTROL_FILE") or None
    try:
        hz = float(os.environ.get("MSIGHT_STACK_HZ", "250"))
    except ValueError:
        hz = 250.0

    # Reduce GIL switch interval slightly so pure-Python CPU loops inside GPU bubbles
    # are sampled accurately instead of only when C extensions release the GIL.
    try:
        if sys.getswitchinterval() > 0.001:
            sys.setswitchinterval(0.001)
    except Exception:
        pass

    sampler = _PyStackSampler(out_dir=out_dir, ctrl_file=ctrl_file, hz=hz)
    sampler.start()
    atexit.register(sampler.stop)

    if hasattr(os, "register_at_fork"):
        def _after_fork() -> None:
            sampler.start()
        os.register_at_fork(after_in_child=_after_fork)

    # Optional zero-code framework adapters enabled via `msight record --adapter vllm_metal,mlx,torch_mps`
    adapters_env = os.environ.get("MSIGHT_ADAPTERS", "").strip()
    if adapters_env:
        msight_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if msight_root not in sys.path:
            sys.path.append(msight_root)
        for name in [x.strip().lower() for x in adapters_env.split(",") if x.strip()]:
            try:
                if name in ("vllm", "vllm_metal", "vllm-metal"):
                    from msight.adapters.vllm_metal import install_vllm_metal_adapter
                    install_vllm_metal_adapter()
                elif name == "mlx":
                    from msight.adapters.mlx_adapter import install_mlx_adapter
                    install_mlx_adapter()
                elif name in ("torch", "mps", "torch_mps", "torch-mps"):
                    from msight.adapters.torch_mps import install_torch_mps_adapter
                    install_torch_mps_adapter()
            except Exception:
                pass


_bootstrap()
