"""Milestone 4 & 6 tests: LLM inference model, shape-driven roofline, KV/MoE/spec/quant & adapters."""

from __future__ import annotations

import json
import os
import tempfile
import types
import unittest

from msight.adapters.llamacpp import llamacpp_c_integration_snippet
from msight.adapters.vllm_metal import _extract_scheduler_meta
from msight.analyzer import analyze_trace, diff_traces
from msight.inference import compute_gemm_roofline, detect_regressions
from msight.trace import load_trace


class TestShapeDrivenRoofline(unittest.TestCase):
    def test_decode_gemv_q4_vs_fp16_roofline(self) -> None:
        # Decode GEMV (M=1, N=4096, K=4096) in FP16 vs Q4_K (4.5 bits/weight)
        fp16 = compute_gemm_roofline(1, 4096, 4096, gpu_us=300.0, act_dtype="fp16", quant_format="fp16", peak_bw_gbs=153.6, peak_tflops=16.0)
        q4 = compute_gemm_roofline(1, 4096, 4096, gpu_us=100.0, act_dtype="fp16", quant_format="q4_k", peak_bw_gbs=153.6, peak_tflops=16.0)

        self.assertTrue(fp16["valid"])
        self.assertTrue(q4["valid"])
        self.assertEqual(fp16["provenance"], "software_derived")
        self.assertEqual(fp16["algorithmic_flops"], 2.0 * 1 * 4096 * 4096)
        # Logical bytes for Q4_K (~9.44 MB) must be ~3.5x smaller than FP16 (~33.57 MB)
        self.assertLess(q4["logical_bytes"], fp16["logical_bytes"] * 0.35)
        self.assertEqual(fp16["regime"], "Memory-Bandwidth-Bound")
        self.assertEqual(q4["regime"], "Memory-Bandwidth-Bound")
        # Physical DRAM BW MUST remain None / unsupported
        self.assertIsNone(fp16["physical_dram_bw_gbs"])
        self.assertEqual(fp16["physical_dram_bw_provenance"], "unsupported")

    def test_prefill_gemm_compute_bound_regime(self) -> None:
        # Large prefill GEMM (M=1024, N=4096, K=4096) has high arithmetic intensity (~455 FLOPs/B > ridge ~104)
        pf = compute_gemm_roofline(1024, 4096, 4096, gpu_us=2500.0, act_dtype="bf16", quant_format="bf16", peak_bw_gbs=153.6, peak_tflops=16.0)
        self.assertEqual(pf["regime"], "Compute-Bound")
        self.assertGreater(pf["arithmetic_intensity_flops_per_byte"], pf["ridge_point_flops_per_byte"])


class TestStructuredInferenceAndRegressions(unittest.TestCase):
    def _write_trace(self, records: list[dict]) -> str:
        td = tempfile.mkdtemp(prefix="msight_m4_test_")
        with open(os.path.join(td, "pid_1.jsonl"), "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        return td

    def test_end_to_end_inference_analytics_kv_moe_spec_quant(self) -> None:
        td = self._write_trace([
            {"t": "meta", "pid": 1, "device": "Apple M5", "has_hw_timestamps": True},
            {"t": "sym", "pid": 1, "id": 1, "k": "q4_gemv"},
            {"t": "alloc", "pid": 1, "buf_id": 1, "gpu_addr": 4096, "ts_ns": 1000, "bytes": 64 * 1024 * 1024, "mode": "shared", "kind": "empty", "label": "vllm_kv_cache_pool"},
            # Decode step range (corr_id=10) + layer 0 (corr_id=11) + op (corr_id=12)
            {"t": "range", "pid": 1, "tid": 1, "corr_id": 10, "parent_corr_id": 0, "name": "step:decode:0", "cat": "llm.step",
             "meta": {"event": "llm_step", "phase": "decode", "step_idx": 0, "batch_size": 4, "prefill_tokens": 0, "decode_tokens": 4},
             "start_ns": 1_000_000, "end_ns": 12_000_000},
            {"t": "range", "pid": 1, "tid": 1, "corr_id": 11, "parent_corr_id": 10, "name": "layer.0", "cat": "llm.layer",
             "meta": {"event": "llm_layer", "layer_idx": 0, "layer_type": "moe"},
             "start_ns": 1_100_000, "end_ns": 4_100_000},
            {"t": "range", "pid": 1, "tid": 1, "corr_id": 12, "parent_corr_id": 11, "name": "q_proj", "cat": "llm.op.gemv",
             "meta": {"event": "llm_op", "op_name": "q_proj", "op_type": "gemv", "M": 4, "N": 4096, "K": 4096, "act_dtype": "bf16", "quant_format": "q4_k", "bits_per_weight": 4.5},
             "start_ns": 1_200_000, "end_ns": 1_700_000},
            {"t": "cb", "pid": 1, "tid": 1, "id": 1, "qid": 1, "mtl4": False, "corr_id": 12, "parent_corr_id": 11,
             "created_ns": 1_200_000, "commit_ns": 1_250_000, "gpu_start_ns": 1_300_000, "gpu_end_ns": 1_600_000,
             "wait_start_ns": 1_500_000, "wait_end_ns": 1_650_000, "status": 4, "enc_count": 1, "disp_count": 1},
            {"t": "enc", "pid": 1, "cb_id": 1, "enc_id": 1, "kind": "compute", "dispatch_type": 0, "split": False,
             "gpu_start_ns": 1_300_000, "gpu_end_ns": 1_600_000,
             "dispatches": [{"k": 1, "grid": [128, 1, 1], "tg": [32, 1, 1], "threads": 4096, "simd": 32, "max_tg": 1024, "bufs": 3, "bytes": 10_000_000}]},
            # Framework telemetry events
            {"t": "fw_ev", "pid": 1, "tid": 1, "ts_ns": 1_100_000, "kind": "llm_kv_cache",
             "data": {"used_blocks": 64, "total_blocks": 256, "block_size_tokens": 16, "bytes_used": 16 * 1024 * 1024, "bytes_reserved": 64 * 1024 * 1024, "active_reqs": 4, "label": "vllm_kv_cache_pool"}},
            {"t": "fw_ev", "pid": 1, "tid": 1, "ts_ns": 2_000_000, "kind": "llm_spec_decode",
             "data": {"draft_tokens": 5, "accepted_tokens": 1, "rejected_tokens": 4, "draft_ms": 3.0, "verify_ms": 7.0}},
            {"t": "fw_ev", "pid": 1, "tid": 1, "ts_ns": 2_500_000, "kind": "llm_moe_routing",
             "data": {"layer_idx": 0, "expert_token_counts": {"0": 20, "1": 2, "2": 1, "3": 1}, "routing_overhead_ms": 0.4, "fused_grouped_gemm": True}},
        ])
        a = analyze_trace(load_trace(td))
        llm = a["llm"]

        # Explicit steps, layers, shape roofline, quantization
        self.assertTrue(llm["explicit_steps"]["detected"])
        self.assertEqual(llm["explicit_steps"]["avg_batch_size"], 4.0)
        self.assertEqual(len(llm["explicit_layers"]), 1)
        self.assertEqual(llm["explicit_layers"][0]["layer_idx"], 0)
        self.assertEqual(len(llm["shape_roofline"]), 1)
        self.assertEqual(llm["shape_roofline"][0]["quant_format"], "q4_k")
        self.assertEqual(llm["quantization"][0]["quant_format"], "Q4_K")

        # KV cache (explicitly labeled + fw_ev)
        self.assertTrue(llm["kv_cache"]["detected"])
        self.assertEqual(llm["kv_cache"]["peak_utilization_pct"], 25.0)
        self.assertEqual(llm["kv_cache"]["labeled_metal_buffers"], 1)

        # Speculative decoding & MoE imbalance + automated diagnostics fired!
        self.assertTrue(llm["speculative_decoding"]["detected"])
        self.assertEqual(llm["speculative_decoding"]["acceptance_rate_pct"], 20.0)
        self.assertTrue(llm["moe_routing"]["detected"])
        self.assertGreater(llm["moe_routing"]["max_to_mean_imbalance"], 3.0)
        self.assertEqual(llm["moe_routing"]["per_expert_gpu_latency_provenance"], "unsupported")

        diag_codes = {d["code"] for d in a["diagnostics"]}
        self.assertIn("LOW_SPEC_ACCEPTANCE", diag_codes)
        self.assertIn("MOE_EXPERT_IMBALANCE", diag_codes)

    def test_vllm_scheduler_meta_and_regression_detection(self) -> None:
        sched = types.SimpleNamespace(
            scheduled_new_reqs=[types.SimpleNamespace(req_id="r1", prompt_token_ids=[1, 2, 3, 4])],
            scheduled_cached_reqs=types.SimpleNamespace(req_ids=["r2"]),
            num_scheduled_tokens={"r1": 4, "r2": 1},
            total_num_scheduled_tokens=5,
        )
        m = _extract_scheduler_meta(sched)
        self.assertEqual(m["phase"], "mixed")
        self.assertEqual(m["batch_size"], 2)
        self.assertEqual(m["prefill_tokens"], 4)
        self.assertEqual(m["decode_tokens"], 1)
        self.assertIn("msight_range_push_ex", llamacpp_c_integration_snippet())

        # Regression detection: candidate B is 50% slower than baseline A
        reg = detect_regressions(
            {"overview": {"gpu_span_ms": 10.0, "gpu_active_ms": 8.0}, "kernels": [{"name": "k1", "exact": True, "p50_us": 100.0}]},
            {"overview": {"gpu_span_ms": 15.0, "gpu_active_ms": 12.0}, "kernels": [{"name": "k1", "exact": True, "p50_us": 140.0}]},
            threshold_pct=10.0,
        )
        self.assertEqual(reg["status"], "REGRESSION")
        self.assertGreaterEqual(len(reg["regressions"]), 3)


if __name__ == "__main__":
    unittest.main()
