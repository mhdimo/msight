"""Offline static shader analyzer for Metal Shading Language (MSL) and precompiled .metallib AIR bitcode.

All metrics emitted by this module carry `provenance: "static_analysis"` and represent static
instruction/operation categories in MSL source or LLVM AIR bitcode — NEVER executed hardware
instruction counts, dynamic branch divergence, or final AGX machine-code register allocation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from typing import Any

_MEM_CACHE: dict[str, dict[str, Any]] = {}


def _cache_dir() -> str:
    base = os.environ.get("MSIGHT_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "msight")
    return os.path.join(base, "shader_static")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def analyze_msl_source(code: str | None) -> dict[str, Any] | None:
    """Static analysis of captured runtime MSL source (provenance: static_analysis)."""
    if not code:
        return None
    h = _sha256_bytes(code.encode("utf-8", errors="replace"))
    cached = _MEM_CACHE.get(f"msl:{h}")
    if cached is not None:
        return cached

    res = {
        "provenance": "static_analysis",
        "artifact_kind": "msl_source",
        "sha256": h[:16],
        "lines": code.count("\n") + 1,
        "fma_ops": len(re.findall(r"\bfma\s*\(", code)),
        "simdgroup_matrix_ops": len(re.findall(r"\bsimdgroup_(?:matrix|load|store|multiply_accumulate)\b", code)),
        "simd_collective_ops": len(re.findall(r"\bsimd_(?:sum|max|min|shuffle|broadcast|prefix|ballot|and|or|xor)\w*\b", code)),
        "barriers": len(re.findall(r"\b(?:threadgroup_barrier|simdgroup_barrier)\b", code)),
        "atomics": len(re.findall(r"\batomic_\w+", code)),
        "texture_ops": len(re.findall(r"\.(?:sample|read|write|gather)\s*\(", code)),
        "device_mem_decls": len(re.findall(r"\bdevice\b", code)),
        "threadgroup_decls": len(re.findall(r"\bthreadgroup\b", code)),
        "uses_fp16_bf16": bool(re.search(r"\b(?:half|bfloat)\d*\b", code)),
        "uses_fp32": bool(re.search(r"\bfloat\d*\b", code)),
        "uses_int8_int4": bool(re.search(r"\b(?:char|uchar|int8_t|uint8_t)\d*\b", code)),
        "note": "Static MSL token counts; not executed instruction counts or AGX machine ISA.",
    }
    _MEM_CACHE[f"msl:{h}"] = res
    return res


def _parse_air_function_body(name: str, body: str) -> dict[str, Any]:
    """Parse one LLVM AIR function body disassembled by `xcrun metal-objdump --disassemble`."""
    # Extract only instructions inside `define ... { ... }` so `declare` prototypes are excluded
    m_def = re.search(r"define\b[^{]+\{(.*?)\n\}", body, re.S)
    ir = m_def.group(1) if m_def else body

    dev_loads = len(re.findall(r"\bload\b[^\n]*addrspace\(1\)", ir))
    dev_stores = len(re.findall(r"\bstore\b[^\n]*addrspace\(1\)", ir))
    const_loads = len(re.findall(r"\bload\b[^\n]*addrspace\(2\)", ir))
    tg_loads = len(re.findall(r"\bload\b[^\n]*addrspace\(3\)", ir))
    tg_stores = len(re.findall(r"\bstore\b[^\n]*addrspace\(3\)", ir))
    fma_ops = len(re.findall(r"@air\.fma\.|@llvm\.fma\.|@llvm\.fmuladd\.", ir))
    fp_arith = len(re.findall(r"\b(?:fmul|fadd|fsub|fdiv)\b", ir))
    simd_mat = len(re.findall(r"@air\.simdgroup_matrix", ir))
    simd_coll = len(re.findall(r"@air\.simd_(?:sum|max|min|shuffle|broadcast|prefix|ballot|and|or|xor)", ir))
    barriers = len(re.findall(r"@air\.(?:wg|simdgroup)\.barrier", ir))
    atomics = len(re.findall(r"\b(?:atomicrmw|cmpxchg)\b|@air\.atomic\.", ir))
    tex_ops = len(re.findall(r"@air\.(?:sample|read|write|gather)_texture", ir))

    tg_globals = re.findall(r"addrspace\(3\)\s+global\s+\[(\d+)\s+x\s+(\w+)\]", body)
    elem_sizes = {"i8": 1, "i16": 2, "half": 2, "bfloat": 2, "i32": 4, "float": 4, "i64": 8, "double": 8}
    static_tg_bytes = sum(int(cnt) * elem_sizes.get(ty, 4) for cnt, ty in tg_globals)

    inst_lines = [ln for ln in ir.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    return {
        "kernel": name,
        "provenance": "static_analysis",
        "artifact_kind": "metallib_air",
        "air_instruction_count": len(inst_lines),
        "fma_ops": fma_ops,
        "fp_arith_ops": fp_arith,
        "simdgroup_matrix_ops": simd_mat,
        "simd_collective_ops": simd_coll,
        "device_loads": dev_loads,
        "device_stores": dev_stores,
        "constant_loads": const_loads,
        "threadgroup_loads": tg_loads,
        "threadgroup_stores": tg_stores,
        "static_threadgroup_bytes_est": static_tg_bytes,
        "barriers": barriers,
        "atomics": atomics,
        "texture_ops": tex_ops,
        "uses_fp16": bool(re.search(r"\bhalf\b", ir)),
        "uses_bf16": bool(re.search(r"\bbfloat\b", ir)),
        "uses_fp32": bool(re.search(r"\bfloat\b", ir)),
        "note": "Static LLVM AIR bitcode categories via metal-objdump; not AGX hardware ISA or runtime execution counts.",
    }


def analyze_metallib(path: str, use_disk_cache: bool = True) -> dict[str, Any]:
    """Inspect a precompiled `.metallib` file via `xcrun metal-nm` & `xcrun metal-objdump --disassemble`."""
    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"metallib not found: {abs_path}")

    with open(abs_path, "rb") as f:
        digest = _sha256_bytes(f.read())

    cache_key = f"metallib:{digest}"
    if cache_key in _MEM_CACHE:
        return _MEM_CACHE[cache_key]

    disk_path = os.path.join(_cache_dir(), f"{digest[:24]}.json")
    if use_disk_cache and os.path.isfile(disk_path):
        try:
            with open(disk_path, "r", encoding="utf-8") as cf:
                loaded = json.load(cf)
            _MEM_CACHE[cache_key] = loaded
            return loaded
        except Exception:
            pass

    nm_proc = subprocess.run(["xcrun", "metal-nm", abs_path], capture_output=True, text=True)
    symbols: list[str] = []
    if nm_proc.returncode == 0:
        for ln in nm_proc.stdout.splitlines():
            parts = ln.strip().split()
            if len(parts) >= 3:
                symbols.append(parts[-1])

    obj_proc = subprocess.run(["xcrun", "metal-objdump", "--disassemble", abs_path], capture_output=True, text=True)
    kernels: dict[str, dict[str, Any]] = {}
    target_triple = None
    if obj_proc.returncode == 0:
        out = obj_proc.stdout
        m_triple = re.search(r'target triple\s*=\s*"([^"]+)"', out)
        if m_triple:
            target_triple = m_triple.group(1)
        sections = re.split(r"(?m)^0x[0-9a-fA-F]+\s+--\s+([^\s:]+):\s*$", out)
        # sections = [preamble, name1, body1, name2, body2, ...]
        for i in range(1, len(sections) - 1, 2):
            kname = sections[i].strip()
            kbody = sections[i + 1]
            kernels[kname] = _parse_air_function_body(kname, kbody)

    result = {
        "path": abs_path,
        "sha256": digest[:16],
        "provenance": "static_analysis",
        "artifact_kind": "metallib_air",
        "target_triple": target_triple,
        "symbol_count": len(symbols) or len(kernels),
        "symbols": symbols[:256],
        "kernels": kernels,
        "tool_ok": obj_proc.returncode == 0,
        "tool_error": obj_proc.stderr.strip()[:240] if obj_proc.returncode != 0 else None,
    }
    _MEM_CACHE[cache_key] = result
    if use_disk_cache:
        try:
            os.makedirs(_cache_dir(), exist_ok=True)
            with open(disk_path, "w", encoding="utf-8") as cf:
                json.dump(result, cf)
        except OSError:
            pass
    return result
