"""Milestone 5 tests: static .metallib AIR analysis, Apple tooling discovery, and compressed/windowed traces."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest

from msight.apple_tooling import discover_apple_tools
from msight.shader_static import analyze_metallib, analyze_msl_source
from msight.trace import compress_trace_dir, load_trace


class TestStaticShaderAndAppleTools(unittest.TestCase):
    def test_compile_and_analyze_real_metallib_air(self) -> None:
        tools = discover_apple_tools()
        self.assertTrue(tools["xctrace_available"])
        if not tools["metallib_static_available"]:
            self.skipTest("metal-objdump / metal-nm unavailable")

        src = """#include <metal_stdlib>
using namespace metal;
kernel void air_test_kernel(
    device const half *a [[buffer(0)]],
    device half *b [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    threadgroup half sm[64];
    sm[i & 63] = a[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    half v = fma(sm[i & 63], half(1.5h), half(0.25h));
    b[i] = simd_sum(v);
}
"""
        msl_res = analyze_msl_source(src)
        assert msl_res is not None
        self.assertEqual(msl_res["provenance"], "static_analysis")
        self.assertEqual(msl_res["fma_ops"], 1)
        self.assertEqual(msl_res["barriers"], 1)
        self.assertTrue(msl_res["uses_fp16_bf16"])

        with tempfile.TemporaryDirectory(prefix="msight_air_") as td:
            m_path = os.path.join(td, "k.metal")
            air_path = os.path.join(td, "k.air")
            lib_path = os.path.join(td, "k.metallib")
            with open(m_path, "w", encoding="utf-8") as f:
                f.write(src)
            subprocess.run(["xcrun", "metal", "-c", m_path, "-o", air_path], check=True)
            subprocess.run(["xcrun", "metallib", air_path, "-o", lib_path], check=True)

            res = analyze_metallib(lib_path, use_disk_cache=False)
            self.assertTrue(res["tool_ok"])
            self.assertEqual(res["provenance"], "static_analysis")
            self.assertIn("air_test_kernel", res["kernels"])
            km = res["kernels"]["air_test_kernel"]
            self.assertGreaterEqual(km["fma_ops"], 1)
            self.assertGreaterEqual(km["barriers"], 1)
            self.assertGreaterEqual(km["simd_collective_ops"], 1)
            self.assertGreaterEqual(km["device_loads"], 1)
            self.assertGreaterEqual(km["device_stores"], 1)
            self.assertGreaterEqual(km["threadgroup_loads"], 1)
            self.assertGreaterEqual(km["threadgroup_stores"], 1)
            self.assertTrue(km["uses_fp16"])


class TestCompressedAndWindowedTraceLoading(unittest.TestCase):
    def test_zstd_and_gzip_compression_plus_time_windowed_load(self) -> None:
        with tempfile.TemporaryDirectory(prefix="msight_stream_") as td:
            raw = os.path.join(td, "pid_1.jsonl")
            with open(raw, "w", encoding="utf-8") as f:
                f.write(json.dumps({"t": "meta", "pid": 1, "device": "Apple M5", "has_hw_timestamps": True}) + "\n")
                f.write(json.dumps({"t": "sym", "pid": 1, "id": 1, "k": "k_stream"}) + "\n")
                for i in range(1, 501):
                    ts = i * 1_000_000
                    f.write(json.dumps({
                        "t": "cb", "pid": 1, "tid": 1, "id": i, "qid": 1, "mtl4": False,
                        "created_ns": ts, "commit_ns": ts + 10_000,
                        "gpu_start_ns": ts + 20_000, "gpu_end_ns": ts + 200_000,
                        "status": 4, "enc_count": 1, "disp_count": 1,
                    }) + "\n")

            # Compress with zstd (removes raw .jsonl) and reload full + windowed slice
            out = compress_trace_dir(td, codec="zstd", remove_raw=True)
            self.assertEqual(len(out), 1)
            self.assertTrue(out[0].endswith(".jsonl.zst") or out[0].endswith(".jsonl.gz"))

            full_b = load_trace(td)
            self.assertEqual(len(full_b.command_buffers), 500)

            # Incremental time window: only CBs in [100ms .. 200ms]
            win_b = load_trace(td, start_ns=100_000_000, end_ns=200_000_000)
            self.assertGreaterEqual(len(win_b.command_buffers), 100)
            self.assertLessEqual(len(win_b.command_buffers), 102)


if __name__ == "__main__":
    unittest.main()
