"""Milestone 2 unit tests: deterministic kernel identity, label updates, residency, shared events & scheduling."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from msight.analyzer import analyze_trace
from msight.trace import load_trace


class TestMilestone2Instrumentation(unittest.TestCase):
    def _write_trace(self, records: list[dict]) -> str:
        td = tempfile.mkdtemp(prefix="msight_m2_test_")
        with open(os.path.join(td, "pid_1.jsonl"), "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        return td

    def test_deterministic_kernel_identity_separates_function_constants(self) -> None:
        td = self._write_trace([
            {"t": "meta", "pid": 1, "device": "Apple M5", "has_hw_timestamps": True},
            {"t": "sym", "pid": 1, "id": 1, "k": "gemm_f16", "cfg": "gemm_f16#fc=11111111#mtg=512#tgm=8192#sw=32", "fn_const_hash": "0000000011111111"},
            {"t": "sym", "pid": 1, "id": 2, "k": "gemm_f16", "cfg": "gemm_f16#fc=22222222#mtg=1024#tgm=16384#sw=32", "fn_const_hash": "0000000022222222"},
            {
                "t": "cb", "pid": 1, "tid": 1, "id": 1, "qid": 1, "mtl4": False,
                "created_ns": 1000, "commit_ns": 2000, "scheduled_ns": 2500,
                "gpu_start_ns": 3000, "gpu_end_ns": 13000, "status": 4, "enc_count": 2, "disp_count": 2,
            },
            {
                "t": "enc", "pid": 1, "cb_id": 1, "enc_id": 1, "kind": "compute",
                "dispatch_type": 0, "split": False, "gpu_start_ns": 3000, "gpu_end_ns": 6000,
                "dispatches": [{"k": 1, "grid": [8, 1, 1], "tg": [128, 1, 1], "threads": 1024, "simd": 32, "max_tg": 512, "bufs": 3, "bytes": 4096, "persistent_tg_hint": 40}],
            },
            {
                "t": "enc", "pid": 1, "cb_id": 1, "enc_id": 2, "kind": "compute",
                "dispatch_type": 0, "split": False, "gpu_start_ns": 6000, "gpu_end_ns": 13000,
                "dispatches": [{"k": 2, "grid": [8, 1, 1], "tg": [256, 1, 1], "threads": 2048, "simd": 32, "max_tg": 1024, "bufs": 3, "bytes": 4096}],
            },
        ])
        a = analyze_trace(load_trace(td))
        # Both specializations share name "gemm_f16" but MUST NOT be merged!
        self.assertEqual(len(a["kernels"]), 2)
        kids = {k["kernel_id"] for k in a["kernels"]}
        self.assertEqual(len(kids), 2)
        self.assertEqual(a["dependencies"]["commit_to_sched_avg_us"], 0.5)
        self.assertEqual(a["dependencies"]["sched_to_gpu_avg_us"], 0.5)

    def test_late_label_texture_residency_and_shared_events(self) -> None:
        td = self._write_trace([
            {"t": "meta", "pid": 1, "device": "Apple M5", "has_hw_timestamps": True},
            {"t": "alloc", "pid": 1, "buf_id": 10, "gpu_addr": 4096, "ts_ns": 1000, "bytes": 1048576, "mode": "shared", "kind": "empty", "label": None},
            {"t": "label", "pid": 1, "buf_id": 10, "ts_ns": 1100, "label": "kv_cache_block_pool"},
            {"t": "alloc", "pid": 1, "buf_id": 11, "gpu_addr": 0, "ts_ns": 1200, "bytes": 524288, "mode": "private", "kind": "texture", "label": "rotary_tex"},
            {"t": "residency", "pid": 1, "res_set_id": 1, "ts_ns": 1300, "alloc_count": 2, "allocated_bytes": 1572864, "label": "inference_rs"},
            {"t": "shared_ev", "pid": 1, "ev_id": 1, "op": "cpu_signal", "val": 1, "ts_ns": 1400},
            {"t": "q_ev", "pid": 1, "qid": 1, "mtl4": True, "op": "wait", "ev_id": 1, "val": 1, "ts_ns": 1500},
        ])
        b = load_trace(td)
        self.assertEqual(b.allocs[0]["label"], "kv_cache_block_pool")
        a = analyze_trace(b)
        self.assertEqual(a["memory_summary"]["texture_alloc_count"], 1)
        self.assertEqual(a["memory_summary"]["residency_commits"], 1)
        self.assertEqual(a["dependencies"]["shared_event_ops"], 1)
        self.assertEqual(a["dependencies"]["mtl4_queue_events"], 1)


if __name__ == "__main__":
    unittest.main()
