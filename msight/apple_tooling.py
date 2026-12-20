"""Optional Apple profiling tooling integration (`xctrace`, `metalperftrace`, `gpudebug`).

Strict engineering rules:
- Only automate verified official CLI interfaces.
- Never reverse-engineer `.gputrace` binary archives as a core dependency.
- Always tag imported metrics with `provenance: "apple_tooling"` and preserve exact scope
  (`device` for `xctrace` time-series counters vs `replay_dispatch` for `.gputrace`).
"""

from __future__ import annotations

import json
import os
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Any


def discover_apple_tools() -> dict[str, Any]:
    """Probe which official Apple Metal/Xcode CLI tools are available on this macOS host."""
    tools = ("xctrace", "gpudebug", "gpucapture", "metalperftrace", "metal-objdump", "metal-nm", "metallib")
    found: dict[str, str | None] = {}
    for t in tools:
        p = subprocess.run(["xcrun", "-f", t], capture_output=True, text=True)
        found[t] = p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None
    return {
        "tools": found,
        "xctrace_available": bool(found.get("xctrace")),
        "metallib_static_available": bool(found.get("metal-objdump") and found.get("metal-nm")),
        "metalperftrace_available": bool(found.get("metalperftrace")),
        "gpudebug_available": bool(found.get("gpudebug")),
    }


def run_xctrace_capture(
    command: list[str],
    output_trace: str,
    template: str = "Metal System Trace",
    time_limit_s: float | None = None,
) -> int:
    """Run an automated `xcrun xctrace record` capture for a Metal workload."""
    xc_cmd = [
        "xcrun",
        "xctrace",
        "record",
        "--template",
        template,
        "--output",
        output_trace,
    ]
    if time_limit_s and time_limit_s > 0:
        xc_cmd += ["--time-limit", f"{int(time_limit_s)}s"]
    xc_cmd += ["--launch", "--"] + list(command)
    proc = subprocess.run(xc_cmd)
    return int(proc.returncode)


def parse_xctrace_cross_process_gpu(trace_bundle_path: str) -> dict[str, Any]:
    """Extract cross-process GPU activity summary from an Instruments `.trace` bundle.

    Preserves `provenance: "apple_tooling"` and `scope: "system_cross_process"`.
    """
    toc = subprocess.run(
        ["xcrun", "xctrace", "export", "--input", trace_bundle_path, "--toc"],
        capture_output=True,
        text=True,
    )
    if toc.returncode != 0:
        return {"ok": False, "error": toc.stderr.strip()[:240], "provenance": "apple_tooling", "processes": []}

    root_toc = ET.fromstring(toc.stdout)
    gpu_schemas = [
        t.attrib.get("schema", "")
        for t in root_toc.iter("table")
        if "gpu" in t.attrib.get("schema", "").lower() and "interval" in t.attrib.get("schema", "").lower()
    ]
    proc_ns: dict[str, int] = defaultdict(int)
    proc_cnt: dict[str, int] = defaultdict(int)

    for schema in gpu_schemas[:3]:
        xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
        exp = subprocess.run(
            ["xcrun", "xctrace", "export", "--input", trace_bundle_path, "--xpath", xpath],
            capture_output=True,
            text=True,
        )
        if exp.returncode != 0 or not exp.stdout.strip():
            continue
        try:
            root = ET.fromstring(exp.stdout)
        except ET.ParseError:
            continue
        id_map = {el.attrib["id"]: el for el in root.iter() if "id" in el.attrib}

        def _res(el: ET.Element) -> ET.Element:
            ref = el.attrib.get("ref")
            return id_map.get(ref, el) if ref else el

        for row in root.iter("row"):
            dur = 0
            pname = None
            for ch in row:
                r = _res(ch)
                tag = ch.tag.lower()
                txt = (r.text or "").strip()
                fmt = r.attrib.get("fmt", "")
                if "duration" in tag and txt.isdigit():
                    dur = int(txt)
                elif "process" in tag and (fmt or txt):
                    pname = fmt or txt
            if dur > 0 and pname:
                proc_ns[pname] += dur
                proc_cnt[pname] += 1

    total_ns = sum(proc_ns.values())
    rows = [
        {
            "process": p,
            "gpu_ms": round(ns / 1e6, 3),
            "pct_system_gpu": round(100.0 * ns / max(1, total_ns), 1),
            "intervals": proc_cnt[p],
            "provenance": "apple_tooling",
            "scope": "system_cross_process",
        }
        for p, ns in sorted(proc_ns.items(), key=lambda kv: kv[1], reverse=True)
    ]
    return {"ok": True, "provenance": "apple_tooling", "schemas": gpu_schemas, "processes": rows}


def import_metalperftrace_overview(atrc_path: str, predicate: str | None = None) -> dict[str, Any]:
    """Import structured JSON overview from Apple's verified `metalperftrace overview --json` CLI."""
    abs_path = os.path.abspath(atrc_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"metalperftrace archive not found: {abs_path}")
    cmd = ["metalperftrace", "overview", "--json"]
    if predicate:
        cmd += ["--predicate", predicate]
    cmd.append(abs_path)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {
            "ok": False,
            "provenance": "apple_tooling",
            "error": proc.stderr.strip()[:300] or f"metalperftrace exited with {proc.returncode}",
        }
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {"ok": False, "provenance": "apple_tooling", "error": f"Invalid JSON from metalperftrace: {exc}"}
    return {
        "ok": True,
        "provenance": "apple_tooling",
        "scope": "process_layer",
        "source": abs_path,
        "data": parsed,
    }


def inspect_gputrace_cli(gputrace_path: str, timeout_s: int = 30) -> dict[str, Any]:
    """Query Apple's verified `gpudebug` CLI (`--oneshot --json --quiet`) on a `.gputrace` bundle.

    Isolated helper: never parses undocumented `.gputrace` binary files directly.
    """
    abs_path = os.path.abspath(gputrace_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f".gputrace not found: {abs_path}")
    probe = subprocess.run(["xcrun", "-f", "gpudebug"], capture_output=True, text=True)
    if probe.returncode != 0:
        return {
            "ok": False,
            "provenance": "apple_tooling",
            "error": "gpudebug CLI not available on this host; open .gputrace in Xcode Metal Debugger.",
        }
    try:
        proc = subprocess.run(
            ["gpudebug", "-t", abs_path, "--oneshot", "--json", "--quiet"],
            input="list\n",
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "provenance": "apple_tooling", "error": f"gpudebug timed out after {timeout_s}s"}
    if proc.returncode != 0:
        return {
            "ok": False,
            "provenance": "apple_tooling",
            "error": proc.stderr.strip()[:300] or f"gpudebug exited with {proc.returncode}",
        }
    out = proc.stdout.strip()
    parsed: Any = out
    try:
        parsed = json.loads(out)
    except json.JSONDecodeError:
        pass
    return {
        "ok": True,
        "provenance": "apple_tooling",
        "scope": "replay_dispatch",
        "source": abs_path,
        "output": parsed,
        "note": "Extracted via Apple's gpudebug CLI; open .gputrace in Xcode Metal Debugger for interactive per-line Shader Profiler heatmaps.",
    }
