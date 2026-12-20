"""Milestone 1 unit tests: clock calibration, drift, Metal 4 timing, concurrent fidelity & provenance."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from msight.analyzer import VALID_PROVENANCES, analyze_trace
from msight.trace import MTL_COUNTER_ERROR_VALUE, calibrate_gpu_tick, load_trace


class TestClockCalibration(unittest.TestCase):
    def test_single_anchor_non_1ghz_frequency(self) -> None:
        # Metal 4 MTL4CounterHeap raw ticks at 24 MHz: 24,000,000 ticks == 1,000,000,000 ns
        # Anchors from sampleTimestamps: are in GPU ns (1 GHz)
        anchors = [(1_000_000_000, 5_000_000_000, 24_000_000)]
        # Raw tick 24,024,000 at 24 MHz == 1,001,000,000 GPU ns -> +1,000,000 ns from anchor -> 5,001,000,000 CPU ns
        got = calibrate_gpu_tick(24_024_000, anchors, tick_domain="mtl4_raw_freq")
        self.assertEqual(got, 5_001_000_000)
        # Raw tick 23,988,000 at 24 MHz == 999,500,000 GPU ns -> -500,000 ns from anchor -> 4,999,500,000 CPU ns
        got_before = calibrate_gpu_tick(23_988_000, anchors, tick_domain="mtl4_raw_freq")
        self.assertEqual(got_before, 4_999_500_000)

    def test_piecewise_linear_clock_drift(self) -> None:
        # Simulate slight PLL drift between anchor 0->1 (1.000 ns/tick) and anchor 1->2 (1.002 ns/tick)
        anchors = [
            (1_000_000, 10_000_000, 1_000_000_000),
            (2_000_000, 11_000_000, 1_000_000_000),
            (3_000_000, 12_002_000, 1_000_000_000),
        ]
        # Midpoint in segment 0->1
        self.assertEqual(calibrate_gpu_tick(1_500_000, anchors), 10_500_000)
        # Midpoint in segment 1->2 (drift absorbed linearly: +501,000 ns)
        self.assertEqual(calibrate_gpu_tick(2_500_000, anchors), 11_501_000)
        # Extrapolation after last anchor uses final segment slope
        self.assertEqual(calibrate_gpu_tick(3_500_000, anchors), 12_503_000)

    def test_missing_and_error_timestamps_return_zero(self) -> None:
        anchors = [(1_000, 2_000, 1_000_000_000)]
        self.assertEqual(calibrate_gpu_tick(0, anchors), 0)
        self.assertEqual(calibrate_gpu_tick(MTL_COUNTER_ERROR_VALUE, anchors), 0)
        self.assertEqual(calibrate_gpu_tick(1_500, []), 0)


class TestNonFabricationAndProvenance(unittest.TestCase):
    def _write_trace(self, records: list[dict]) -> str:
        td = tempfile.mkdtemp(prefix="msight_m1_test_")
        p = os.path.join(td, "pid_1.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        return td

    def test_multi_encoder_unmeasured_not_equally_split(self) -> None:
        td = self._write_trace([
            {"t": "meta", "pid": 1, "device": "Apple M5", "has_hw_timestamps": False, "gpu_timestamp_freq_hz": 1_000_000_000},
            {"t": "sym", "pid": 1, "id": 1, "k": "kernel_a"},
            {"t": "sym", "pid": 1, "id": 2, "k": "kernel_b"},
            {
                "t": "cb", "pid": 1, "tid": 1, "id": 1, "qid": 1, "mtl4": False,
                "created_ns": 1000, "commit_ns": 2000, "gpu_start_ns": 3000, "gpu_end_ns": 13000,
                "timing_scope": "command_buffer", "status": 4, "enc_count": 2, "disp_count": 2,
            },
            {
                "t": "enc", "pid": 1, "cb_id": 1, "enc_id": 1, "kind": "compute",
                "dispatch_type": 0, "split": False, "cpu_start_ns": 1100, "cpu_end_ns": 1400,
                "gpu_start_ns": 0, "gpu_end_ns": 0,
                "dispatches": [{"k": 1, "grid": [1, 1, 1], "tg": [32, 1, 1], "threads": 32, "simd": 32, "max_tg": 1024, "bufs": 1, "bytes": 4096}],
            },
            {
                "t": "enc", "pid": 1, "cb_id": 1, "enc_id": 2, "kind": "compute",
                "dispatch_type": 0, "split": False, "cpu_start_ns": 1500, "cpu_end_ns": 1800,
                "gpu_start_ns": 0, "gpu_end_ns": 0,
                "dispatches": [{"k": 2, "grid": [1, 1, 1], "tg": [32, 1, 1], "threads": 32, "simd": 32, "max_tg": 1024, "bufs": 1, "bytes": 4096}],
            },
        ])
        b = load_trace(td)
        # Must NOT divide 10,000 ns into two fake 5,000 ns encoders
        for e in b.encoders:
            self.assertEqual(e["gpu_start_ns"], 0)
            self.assertEqual(e["gpu_end_ns"], 0)
            self.assertEqual(e["timing_scope"], "unsupported_unmeasured")

        a = analyze_trace(b)
        for k in a["kernels"]:
            self.assertEqual(k["timing_scope"], "unmeasured")
            self.assertIsNone(k["metrics"]["gpu_duration_ns"]["value"])
            self.assertEqual(k["metrics"]["gpu_duration_ns"]["provenance"], "unsupported")

    def test_metal4_batch_commit_uses_counter_heap_or_marks_unattributed(self) -> None:
        td = self._write_trace([
            {"t": "meta", "pid": 1, "device": "Apple M5", "has_hw_timestamps": True, "gpu_timestamp_freq_hz": 24_000_000, "mtl4_counter_heap": True},
            {"t": "clk", "pid": 1, "cpu_ns": 1_000_000_000, "gpu_tick": 1_000_000_000, "freq_hz": 24_000_000},
            {"t": "clk", "pid": 1, "cpu_ns": 2_000_000_000, "gpu_tick": 2_000_000_000, "freq_hz": 24_000_000},
            {"t": "sym", "pid": 1, "id": 1, "k": "mtl4_gemm"},
            {
                "t": "cb", "pid": 1, "tid": 1, "id": 1, "qid": 1, "mtl4": True,
                "created_ns": 1_000_000_000, "commit_ns": 1_000_050_000,
                "gpu_start_ns": 0, "gpu_end_ns": 0,
                "timing_scope": "counter_heap", "batch_cb_count": 2,
                "batch_gpu_start_ns": 1_000_100_000, "batch_gpu_end_ns": 1_001_000_000,
                "status": 4, "enc_count": 1, "disp_count": 1,
            },
            {
                "t": "enc", "pid": 1, "cb_id": 1, "enc_id": 1, "kind": "compute",
                "dispatch_type": 0, "split": False, "perturbation": "mtl4_precise_timestamp",
                "cpu_start_ns": 1_000_010_000, "cpu_end_ns": 1_000_020_000,
                "gpu_start_ns": 1, "gpu_end_ns": 2,
                "gpu_start_tick": 24_002_400, "gpu_end_tick": 24_007_200, "tick_domain": "mtl4_raw_freq",  # +100 us to +300 us (200 us dur)
                "dispatches": [{"k": 1, "grid": [8, 1, 1], "tg": [32, 1, 1], "threads": 256, "simd": 32, "max_tg": 1024, "bufs": 2, "bytes": 8192}],
            },
            {
                "t": "cb", "pid": 1, "tid": 1, "id": 2, "qid": 1, "mtl4": True,
                "created_ns": 1_000_030_000, "commit_ns": 1_000_050_000,
                "gpu_start_ns": 0, "gpu_end_ns": 0,
                "timing_scope": "commit_batch_unattributed", "batch_cb_count": 2,
                "batch_gpu_start_ns": 1_000_100_000, "batch_gpu_end_ns": 1_001_000_000,
                "status": 4, "enc_count": 0, "disp_count": 0,
            },
        ])
        b = load_trace(td)
        cb1 = [c for c in b.command_buffers if c["id"] == 1][0]
        cb2 = [c for c in b.command_buffers if c["id"] == 2][0]
        # CB1 recalibrated from 24 MHz ticks via piecewise-linear anchors -> exact 200 us
        self.assertEqual(cb1["gpu_end_ns"] - cb1["gpu_start_ns"], 200_000)
        # CB2 remains unattributed (0), NOT fabricated
        self.assertEqual(cb2["gpu_start_ns"], 0)
        self.assertEqual(cb2["gpu_end_ns"], 0)

        a = analyze_trace(b)
        self.assertEqual(a["health"]["unattributed_batch_cbs"], 1)
        self.assertIn("mtl4_precise_timestamp", a["health"]["perturbation_modes"])
        k = a["kernels"][0]
        self.assertEqual(k["perturbation"], "mtl4_precise_timestamp")
        for m in k["metrics"].values():
            self.assertIn(m["provenance"], VALID_PROVENANCES)
            self.assertIn("perturbation", m)


if __name__ == "__main__":
    unittest.main()
