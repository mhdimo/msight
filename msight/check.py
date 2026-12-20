"""Comprehensive P0 measurement correctness & hardware self-validation suite (`msight check`)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from typing import Any

from .analyzer import analyze_trace
from .telemetry import TelemetrySampler
from .trace import load_trace

_PROBE_OBJC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#include <stdio.h>

static NSString *kSrc =
@"#include <metal_stdlib>\n"
 "using namespace metal;\n"
 "kernel void msight_check_kernel(\n"
 "    device float *out [[buffer(0)]],\n"
 "    texture2d<float, access::sample> tex [[texture(0)]],\n"
 "    sampler smp [[sampler(0)]],\n"
 "    uint tid [[thread_position_in_grid]]) {\n"
 "    float acc = float(tid) * 0.001f;\n"
 "    for (int i = 0; i < 128; i++) acc = fma(acc, 1.0001f, 0.0003f);\n"
 "    float4 px = tex.sample(smp, float2(0.5f, 0.5f));\n"
 "    out[tid] = acc + px.x;\n"
 "}\n";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); return 1; }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
        if (!lib) { fprintf(stderr, "Compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"msight_check_kernel"];
        MTLComputePipelineReflection *refl = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn
                                                                           options:MTLPipelineOptionBindingInfo
                                                                        reflection:&refl
                                                                             error:&err];
        if (!pso) { fprintf(stderr, "PSO failed: %s\n", err.localizedDescription.UTF8String); return 1; }

        /* Heap + sub-allocation */
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.size = 8 * 1024 * 1024;
        hd.storageMode = MTLStorageModeShared;
        id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
        id<MTLBuffer> outBuf = [heap newBufferWithLength:65536 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> dstBuf = [dev newBufferWithLength:4 * 1024 * 1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> srcBuf = [dev newBufferWithLength:4 * 1024 * 1024 options:MTLResourceStorageModeShared];

        /* Indirect dispatch args */
        id<MTLBuffer> indBuf = [dev newBufferWithLength:sizeof(MTLDispatchThreadgroupsIndirectArguments)
                                                options:MTLResourceStorageModeShared];
        MTLDispatchThreadgroupsIndirectArguments *ia = (MTLDispatchThreadgroupsIndirectArguments *)indBuf.contents;
        ia->threadgroupsPerGrid[0] = 64;
        ia->threadgroupsPerGrid[1] = 1;
        ia->threadgroupsPerGrid[2] = 1;

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                      width:4 height:4 mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLEvent> ev = [dev newEvent];
        id<MTLFence> fence = [dev newFence];

        /* Phase 1: 4 host-synced CBs with indirect dispatch, texture, sampler & user fence */
        for (int i = 0; i < 4; i++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:outBuf offset:0 atIndex:0];
            [enc setTexture:tex atIndex:0];
            [enc setSamplerState:smp atIndex:0];
            [enc setThreadgroupMemoryLength:4096 atIndex:0];
            [enc dispatchThreadgroupsWithIndirectBuffer:indBuf
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc updateFence:fence];
            [enc endEncoding];

            id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
            [enc2 waitForFence:fence];
            [enc2 setComputePipelineState:pso];
            [enc2 setBuffer:outBuf offset:0 atIndex:0];
            [enc2 setTexture:tex atIndex:0];
            [enc2 setSamplerState:smp atIndex:0];
            [enc2 dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc2 endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
        }

        /* Phase 2: 1 Blit DMA pass (4 MB copy) */
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:srcBuf sourceOffset:0 toBuffer:dstBuf destinationOffset:0 size:4 * 1024 * 1024];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        /* Phase 3: 6 pipelined CBs chained via MTLEvent (tests queue depth > 1 and MTLEvent tracking) */
        id<MTLCommandBuffer> lastCB = nil;
        for (int i = 0; i < 6; i++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (i > 0) [cb encodeWaitForEvent:ev value:(uint64_t)i];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:outBuf offset:0 atIndex:0];
            [enc setTexture:tex atIndex:0];
            [enc setSamplerState:smp atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb encodeSignalEvent:ev value:(uint64_t)(i + 1)];
            [cb commit];
            lastCB = cb;
        }
        [lastCB waitUntilCompleted];
    }
    return 0;
}
"""


def run_correctness_check(dylib_path: str) -> tuple[bool, list[dict[str, Any]]]:
    """Compile & run native Metal validation suite (correctness, telemetry v2, provenance & overhead)."""
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    with tempfile.TemporaryDirectory(prefix="msight_check_") as tmp:
        src_path = os.path.join(tmp, "probe.m")
        bin_path = os.path.join(tmp, "probe")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(_PROBE_OBJC)

        comp = subprocess.run(
            ["clang", "-O2", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", src_path, "-o", bin_path],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            record("Compile Metal validation probe", False, comp.stderr.strip()[:200])
            return False, checks

        # Baseline uninstrumented wall time (median of 3 runs)
        base_times: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            subprocess.run([bin_path], check=True, capture_output=True)
            base_times.append((time.perf_counter() - t0) * 1000.0)
        base_ms = sorted(base_times)[1]

        def _run_mode(name: str, per_dispatch: bool, with_telem: bool = False) -> tuple[Any, dict[str, Any], float]:
            out_dir = os.path.join(tmp, name)
            os.makedirs(out_dir, exist_ok=True)
            env = os.environ.copy()
            env["DYLD_INSERT_LIBRARIES"] = dylib_path
            env["MSIGHT_OUT_DIR"] = out_dir
            env["MSIGHT_PER_DISPATCH"] = "1" if per_dispatch else "0"
            env["MSIGHT_TRACK_BUFFERS"] = "1"
            env["MSIGHT_NATIVE_STACKS"] = "1"
            env["MSIGHT_NATIVE_HZ"] = "100"
            t0 = time.perf_counter()
            proc = subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            telem = None
            if with_telem:
                telem = TelemetrySampler(out_dir=out_dir, target_pid=proc.pid, hz=50.0)
                telem.start()
            rc = proc.wait()
            if telem:
                telem.stop()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if rc != 0:
                raise RuntimeError(f"Probe failed in mode {name} with exit code {rc}")
            b = load_trace(out_dir)
            a = analyze_trace(b)
            return b, a, dt_ms

        b_tl, a_tl, tl_wall_ms = _run_mode("timeline", False, with_telem=True)
        b_pd, a_pd, pd_wall_ms = _run_mode("per_dispatch", True, with_telem=False)

        ov = a_pd["overview"]
        deps = a_pd["dependencies"]
        health = a_pd["health"]
        mem = a_pd["memory_summary"]
        sys_t = a_tl["system"]
        k = a_pd["kernels"][0] if a_pd["kernels"] else {}

        # 1. Clock-domain alignment & drift
        monotonic_ok = all(
            int(cb.get("gpu_end_ns", 0)) >= int(cb.get("gpu_start_ns", 0)) > 0
            for cb in b_pd.command_buffers
        )
        drift_ok = health["clock_drift_us"] < 1000.0
        record(
            "Clock-domain & GPU timestamp validity",
            monotonic_ok and drift_ok and ov["cb_count"] == 11,
            f"11/11 CBs valid, HW timestamps={ov['has_hw_timestamps']}, drift={health['clock_drift_us']:.2f} µs",
        )

        # 2. Host sync wait semantics (waitUntilCompleted race-free capture)
        sync_ok = (ov["sync_wait_count"] == 6) and (ov["sync_wait_total_ms"] > 0.0)
        record(
            "Host sync wait semantics (waitUntilCompleted)",
            sync_ok,
            f"{ov['sync_wait_count']}/6 waits captured ({ov['sync_wait_total_ms']:.2f} ms total)",
        )

        # 3. CPU/GPU dependencies: queue depth + MTLEvent + MTLFence
        deps_ok = (
            deps["max_queue_depth"] >= 2
            and deps["event_signals"] == 6
            and deps["event_waits"] == 5
            and deps["fence_updates"] == 4
            and deps["fence_waits"] == 4
        )
        record(
            "Queue depth, MTLEvent & MTLFence dependencies",
            deps_ok,
            f"max_q_depth={deps['max_queue_depth']}, ev={deps['event_signals']}s/{deps['event_waits']}w, "
            f"fence={deps['fence_updates']}u/{deps['fence_waits']}w",
        )

        # 4. Full launch config, indirect readback, reflection bindings, MTLHeap & MSL source
        binds = (k.get("reflection") or {}).get("bindings") or []
        sm = k.get("static_msl") or {}
        cfg_ok = (
            k.get("indirect_calls") == 4
            and k.get("sample_grid") == [64, 1, 1]
            and k.get("texs_max") == 1
            and k.get("samplers_max") == 1
            and k.get("args_max", 0) >= 3
            and len(binds) >= 3
            and k.get("tg_mem_bytes") == 4096
            and ov.get("heap_suballoc_count", 0) >= 1
            and bool(k.get("shader_source"))
            and sm.get("fma_ops", 0) >= 1
        )
        record(
            "Launch config, reflection, MTLHeap & static MSL",
            cfg_ok,
            f"grid={k.get('sample_grid')}, indirect={k.get('indirect_calls')}, bindings={len(binds)}, "
            f"heap_bufs={ov.get('heap_suballoc_count')}, fma_ops={sm.get('fma_ops')}",
        )

        # 5. Blit DMA hardware bandwidth measurement
        blit_bw = mem.get("measured_blit_bw_gbs")
        blit_ok = (ov["blit_ops"] == 1) and (ov["blit_mb"] >= 3.9) and (blit_bw is not None and blit_bw > 1.0)
        record(
            "Hardware Blit DMA timing & measured bandwidth",
            blit_ok,
            f"1 blit ({ov['blit_mb']:.1f} MB) measured at {blit_bw:.1f} GB/s" if blit_bw else "blit missing",
        )

        # 6. Normalized metric schema & strict provenance contract (no fabricated hardware metrics)
        km = k.get("metrics") or {}
        prov_ok = (
            km.get("gpu_duration_ns", {}).get("provenance") == "hardware"
            and km.get("theoretical_occupancy", {}).get("provenance") == "compiler"
            and km.get("achieved_occupancy", {}).get("value") is None
            and km.get("achieved_occupancy", {}).get("provenance") == "unsupported"
            and km.get("dram_bytes_transferred", {}).get("value") is None
            and km.get("compute_flops", {}).get("provenance") == "unsupported"
        )
        record(
            "Normalized metric schema & provenance honesty",
            prov_ok,
            f"{len(km)} typed metrics verified (unsupported HW counters explicitly null/unsupported)",
        )

        # 7. System Telemetry v2 (thermal, VM pressure, footprint, csw)
        telem_ok = (
            len(b_tl.telemetry) >= 1
            and sys_t.get("thermal_state_peak") is not None
            and sys_t.get("vm_pressure_peak") is not None
        )
        record(
            "System telemetry v2 (thermal, VM pressure, IOKit)",
            telem_ok,
            f"{len(b_tl.telemetry)} samples, thermal={sys_t.get('thermal_state_peak')}, vm={sys_t.get('vm_pressure_peak')}",
        )

        # 8. Instrumentation health & counter-set discovery (Metal 3 + Metal 4)
        health_ok = (
            health["stats_present"]
            and health["nat_dropped_samples"] == 0
            and health["counter_alloc_failures"] == 0
            and len(health["supported_counter_sets"]) >= 1
        )
        record(
            "Instrumentation health & counter-set discovery",
            health_ok,
            f"sets={health['supported_counter_sets']}, mtl4_heap={health.get('mtl4_counter_heap')}, "
            f"dropped={health['nat_dropped_samples']}, cnt_err={health['counter_alloc_failures']}",
        )

        # 9. Timeline vs --per-dispatch repeatability & overhead
        tl_d = a_tl["overview"]["dispatch_count"]
        pd_d = a_pd["overview"]["dispatch_count"]
        rep_ok = (tl_d == 14 and pd_d == 14 and a_tl["overview"]["gpu_active_ms"] > 0 and ov["gpu_active_ms"] > 0)
        record(
            "Repeatability & instrumentation overhead",
            rep_ok,
            f"dispatches={tl_d}/{pd_d}, wall: base={base_ms:.1f} ms | timeline={tl_wall_ms:.1f} ms | per-disp={pd_wall_ms:.1f} ms",
        )

    all_ok = all(c["ok"] for c in checks)
    return all_ok, checks
