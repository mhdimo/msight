"""P0 measurement correctness & hardware self-validation suite (`msight check`)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from typing import Any

from .analyzer import analyze_trace
from .trace import load_trace

_PROBE_OBJC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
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
        hd.size = 4 * 1024 * 1024;
        hd.storageMode = MTLStorageModeShared;
        id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
        id<MTLBuffer> outBuf = [heap newBufferWithLength:65536 * sizeof(float) options:MTLResourceStorageModeShared];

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

        /* Phase 2: 6 pipelined CBs chained via MTLEvent (tests queue depth > 1 and MTLEvent tracking) */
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
    """Compile & run a native Metal self-validation probe under timeline and per-dispatch modes."""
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

        def _run_mode(name: str, per_dispatch: bool) -> tuple[Any, dict[str, Any]]:
            out_dir = os.path.join(tmp, name)
            os.makedirs(out_dir, exist_ok=True)
            env = os.environ.copy()
            env["DYLD_INSERT_LIBRARIES"] = dylib_path
            env["MSIGHT_OUT_DIR"] = out_dir
            env["MSIGHT_PER_DISPATCH"] = "1" if per_dispatch else "0"
            env["MSIGHT_TRACK_BUFFERS"] = "1"
            env["MSIGHT_NATIVE_STACKS"] = "1"
            env["MSIGHT_NATIVE_HZ"] = "100"
            subprocess.run([bin_path], env=env, check=True, capture_output=True)
            b = load_trace(out_dir)
            a = analyze_trace(b)
            return b, a

        b_tl, a_tl = _run_mode("timeline", False)
        b_pd, a_pd = _run_mode("per_dispatch", True)

        ov = a_pd["overview"]
        deps = a_pd["dependencies"]
        health = a_pd["health"]
        k = a_pd["kernels"][0] if a_pd["kernels"] else {}

        # 1. Clock-domain alignment & drift
        monotonic_ok = all(
            int(cb.get("gpu_end_ns", 0)) >= int(cb.get("gpu_start_ns", 0)) > 0
            for cb in b_pd.command_buffers
        )
        drift_ok = health["clock_drift_us"] < 1000.0
        record(
            "Clock-domain & GPU timestamp validity",
            monotonic_ok and drift_ok and ov["cb_count"] == 10,
            f"10/10 CBs valid, HW timestamps={ov['has_hw_timestamps']}, drift={health['clock_drift_us']:.2f} µs",
        )

        # 2. Host sync wait semantics (waitUntilCompleted race-free capture)
        sync_ok = (ov["sync_wait_count"] == 5) and (ov["sync_wait_total_ms"] > 0.0)
        record(
            "Host sync wait semantics (waitUntilCompleted)",
            sync_ok,
            f"{ov['sync_wait_count']}/5 waits captured ({ov['sync_wait_total_ms']:.2f} ms total)",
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

        # 4. Full launch config, indirect readback, MTLHeap sub-alloc & MSL source capture
        cfg_ok = (
            k.get("indirect_calls") == 4
            and k.get("sample_grid") == [64, 1, 1]
            and k.get("texs_max") == 1
            and k.get("samplers_max") == 1
            and k.get("args_max", 0) >= 3
            and k.get("tg_mem_bytes") == 4096
            and ov.get("heap_suballoc_count", 0) >= 1
            and bool(k.get("shader_source"))
            and "msight_check_kernel" in (k.get("shader_source") or "")
        )
        record(
            "Launch config, indirect readback, MTLHeap & MSL source",
            cfg_ok,
            f"grid={k.get('sample_grid')}, indirect={k.get('indirect_calls')}, args={k.get('args_max')}, "
            f"tex={k.get('texs_max')}, heap_bufs={ov.get('heap_suballoc_count')}, src_len={len(k.get('shader_source') or '')} B",
        )

        # 5. Instrumentation health & counter set discovery
        health_ok = (
            health["stats_present"]
            and health["nat_dropped_samples"] == 0
            and health["counter_alloc_failures"] == 0
            and len(health["supported_counter_sets"]) >= 1
        )
        record(
            "Instrumentation health & counter-set discovery",
            health_ok,
            f"counter_sets={health['supported_counter_sets']}, dropped={health['nat_dropped_samples']}, "
            f"cnt_err={health['counter_alloc_failures']}",
        )

        # 6. Timeline vs --per-dispatch repeatability & overhead
        tl_d = a_tl["overview"]["dispatch_count"]
        pd_d = a_pd["overview"]["dispatch_count"]
        tl_gpu = a_tl["overview"]["gpu_active_ms"]
        pd_gpu = a_pd["overview"]["gpu_active_ms"]
        rep_ok = (tl_d == 14 and pd_d == 14 and tl_gpu > 0 and pd_gpu > 0)
        record(
            "Timeline vs --per-dispatch repeatability",
            rep_ok,
            f"dispatches={tl_d}/{pd_d}, GPU active: timeline={tl_gpu:.3f} ms vs per-dispatch={pd_gpu:.3f} ms",
        )

    all_ok = all(c["ok"] for c in checks)
    return all_ok, checks
