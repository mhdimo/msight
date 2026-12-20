"""Deterministic Apple Silicon Metal microbenchmark suite (`msight microbench`).

Benchmarks memory bandwidth, FP32/FP16 compute throughput, tiled GEMM, decode-style GEMV,
parallel reduction, elementwise activation, blit DMA, host sync latency, and command submission floor,
and compares uninstrumented wall execution against msight instrumentation overhead.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Any

from .analyzer import analyze_trace, detect_chip_spec
from .trace import load_trace

_MICROBENCH_OBJC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

static NSString *kKernels =
@"#include <metal_stdlib>\n"
 "using namespace metal;\n"
 "kernel void mb_dram_stream(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
 "    dst[gid] = src[gid] * 1.0001f + 0.5f;\n"
 "}\n"
 "kernel void mb_fp32_fma(device float *out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
 "    float a = float(gid & 255) * 0.001f, b = 1.0001f, c = 0.0003f, d = 0.5f;\n"
 "    for (int i = 0; i < 2048; i++) {\n"
 "        a = fma(a, b, c); d = fma(d, b, a); a = fma(a, b, d); d = fma(d, b, c);\n"
 "    }\n"
 "    out[gid] = a + d;\n"
 "}\n"
 "kernel void mb_fp16_fma(device half *out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
 "    half4 a = half4(half(gid & 63) * 0.01h), b = half4(1.0005h), c = half4(0.001h), d = half4(0.5h);\n"
 "    for (int i = 0; i < 2048; i++) {\n"
 "        a = fma(a, b, c); d = fma(d, b, a); a = fma(a, b, d); d = fma(d, b, c);\n"
 "    }\n"
 "    out[gid] = a.x + d.x;\n"
 "}\n"
 "kernel void mb_tiled_gemm(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]], device float *C [[buffer(2)]], constant uint &N [[buffer(3)]], uint2 gid [[thread_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]]) {\n"
 "    threadgroup float As[16][16];\n"
 "    threadgroup float Bs[16][16];\n"
 "    float acc = 0.0f;\n"
 "    for (uint t = 0; t < N; t += 16) {\n"
 "        As[lid.y][lid.x] = A[gid.y * N + (t + lid.x)];\n"
 "        Bs[lid.y][lid.x] = B[(t + lid.y) * N + gid.x];\n"
 "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
 "        for (uint k = 0; k < 16; k++) acc = fma(As[lid.y][k], Bs[k][lid.x], acc);\n"
 "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
 "    }\n"
 "    C[gid.y * N + gid.x] = acc;\n"
 "}\n"
 "kernel void mb_decode_gemv(device const float4 *W [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]], constant uint &K4 [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint tgSz [[threads_per_threadgroup]]) {\n"
 "    float acc = 0.0f;\n"
 "    uint base = row * K4;\n"
 "    for (uint i = lid; i < K4; i += tgSz) acc += dot(W[base + i], x[i]);\n"
 "    acc = simd_sum(acc);\n"
 "    if (lid == 0) y[row] = acc;\n"
 "}\n"
 "kernel void mb_reduce(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], uint gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
 "    threadgroup float sm[256];\n"
 "    sm[lid] = in[gid];\n"
 "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
 "    for (uint s = 128; s > 0; s >>= 1) {\n"
 "        if (lid < s) sm[lid] += sm[lid + s];\n"
 "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
 "    }\n"
 "    if (lid == 0) out[tgid] = sm[0];\n"
 "}\n"
 "kernel void mb_silu(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
 "    float4 v = x[gid];\n"
 "    y[gid] = v / (1.0f + exp(-v));\n"
 "}\n";

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    MTLComputePipelineReflection *refl = nil;
    return [dev newComputePipelineStateWithFunction:fn options:MTLPipelineOptionBindingInfo reflection:&refl error:&err];
}

int main(int argc, char **argv) {
    int iters = (argc > 1) ? atoi(argv[1]) : 8;
    if (iters < 2) iters = 2;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kKernels options:nil error:&err];
        if (!lib) { fprintf(stderr, "Compile err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        id<MTLComputePipelineState> pStream = make_pso(dev, lib, @"mb_dram_stream");
        id<MTLComputePipelineState> pFP32   = make_pso(dev, lib, @"mb_fp32_fma");
        id<MTLComputePipelineState> pFP16   = make_pso(dev, lib, @"mb_fp16_fma");
        id<MTLComputePipelineState> pGemm   = make_pso(dev, lib, @"mb_tiled_gemm");
        id<MTLComputePipelineState> pGemv   = make_pso(dev, lib, @"mb_decode_gemv");
        id<MTLComputePipelineState> pRed    = make_pso(dev, lib, @"mb_reduce");
        id<MTLComputePipelineState> pSilu   = make_pso(dev, lib, @"mb_silu");

        /* Buffers */
        const NSUInteger streamBytes = 64ULL * 1024 * 1024; /* 64 MB R + 64 MB W = 128 MB */
        id<MTLBuffer> bA = [dev newBufferWithLength:streamBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithLength:streamBytes options:MTLResourceStorageModeShared];
        const NSUInteger fmaN = 512 * 1024;
        id<MTLBuffer> bOutF = [dev newBufferWithLength:fmaN * sizeof(float) options:MTLResourceStorageModeShared];
        const uint32_t gemmN = 512;
        id<MTLBuffer> bGA = [dev newBufferWithLength:(NSUInteger)gemmN * gemmN * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGB = [dev newBufferWithLength:(NSUInteger)gemmN * gemmN * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGC = [dev newBufferWithLength:(NSUInteger)gemmN * gemmN * 4 options:MTLResourceStorageModeShared];
        const uint32_t gemvRows = 4096, gemvK = 4096, gemvK4 = gemvK / 4; /* 64 MB weight read */
        id<MTLBuffer> bW = [dev newBufferWithLength:(NSUInteger)gemvRows * gemvK * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [dev newBufferWithLength:(NSUInteger)gemvK * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY = [dev newBufferWithLength:(NSUInteger)gemvRows * 4 options:MTLResourceStorageModeShared];
        const NSUInteger redN = 16 * 1024 * 1024; /* 64 MB read */
        id<MTLBuffer> bRedOut = [dev newBufferWithLength:(redN / 256) * 4 options:MTLResourceStorageModeShared];

        uint64_t tStart = now_ns();
        for (int it = 0; it < iters; it++) {
            /* 1. DRAM Stream (128 MB) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pStream];
                [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bB offset:0 atIndex:1];
                [e dispatchThreads:MTLSizeMake(streamBytes / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            /* 2. FP32 FMA (512K * 2048 * 4 * 2 = 8.59 GFLOPs) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pFP32];
                [e setBuffer:bOutF offset:0 atIndex:0];
                [e dispatchThreads:MTLSizeMake(fmaN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            /* 3. FP16 FMA (512K * 2048 * 4 * 4 * 2 = 34.36 GFLOPs) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pFP16];
                [e setBuffer:bOutF offset:0 atIndex:0];
                [e dispatchThreads:MTLSizeMake(fmaN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            /* 4. Tiled GEMM 512x512x512 (0.268 GFLOPs) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pGemm];
                [e setBuffer:bGA offset:0 atIndex:0]; [e setBuffer:bGB offset:0 atIndex:1];
                [e setBuffer:bGC offset:0 atIndex:2]; [e setBytes:&gemmN length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(gemmN / 16, gemmN / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            /* 5. Decode GEMV 4096x4096 (67.1 MB) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pGemv];
                [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
                [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&gemvK4 length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(gemvRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            /* 6. Parallel Reduction (67.1 MB) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pRed];
                [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bRedOut offset:0 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(redN / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            /* 7. Elementwise SiLU (128 MB) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pSilu];
                [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bB offset:0 atIndex:1];
                [e dispatchThreads:MTLSizeMake(streamBytes / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            /* 8. Blit DMA Copy (64 MB R + 64 MB W = 128 MB effective, 64 MB copy size) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                [be copyFromBuffer:bA sourceOffset:0 toBuffer:bB destinationOffset:0 size:streamBytes];
                [be endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
        }
        uint64_t tEnd = now_ns();
        printf("WALL_MS=%.3f\n", (tEnd - tStart) / 1e6);
    }
    return 0;
}
"""


def run_microbench(dylib_path: str, iters: int = 8) -> dict[str, Any]:
    """Run deterministic Apple Silicon Metal microbenchmarks & measure msight overhead."""
    with tempfile.TemporaryDirectory(prefix="msight_mb_") as tmp:
        src = os.path.join(tmp, "microbench.m")
        bin_p = os.path.join(tmp, "microbench")
        with open(src, "w", encoding="utf-8") as f:
            f.write(_MICROBENCH_OBJC)
        subprocess.run(
            ["clang", "-O2", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", src, "-o", bin_p],
            check=True,
        )

        # 1. Baseline uninstrumented run
        r_base = subprocess.run([bin_p, str(iters)], check=True, capture_output=True, text=True)
        base_wall_ms = 0.0
        for line in r_base.stdout.splitlines():
            if line.startswith("WALL_MS="):
                base_wall_ms = float(line.split("=", 1)[1])

        # 2. Instrumented run (timeline pass-level HW timestamps — 1 dispatch per encoder = exact!)
        tdir = os.path.join(tmp, "trace")
        os.makedirs(tdir, exist_ok=True)
        env = os.environ.copy()
        env["DYLD_INSERT_LIBRARIES"] = dylib_path
        env["MSIGHT_OUT_DIR"] = tdir
        env["MSIGHT_PER_DISPATCH"] = "0"
        env["MSIGHT_TRACK_BUFFERS"] = "1"
        r_inst = subprocess.run([bin_p, str(iters)], env=env, check=True, capture_output=True, text=True)
        inst_wall_ms = 0.0
        for line in r_inst.stdout.splitlines():
            if line.startswith("WALL_MS="):
                inst_wall_ms = float(line.split("=", 1)[1])

        bundle = load_trace(tdir)
        analysis = analyze_trace(bundle)
        chip = detect_chip_spec(bundle.device)
        kmap = {k["name"]: k for k in analysis["kernels"]}

        # Exact known work sizes for each deterministic microbenchmark
        work_defs: list[tuple[str, str, str, float]] = [
            ("mb_dram_stream", "DRAM Stream (64MB R+W)", "GB/s", 128.0 * 1024 * 1024 / 1e9),
            ("mb_decode_gemv", "Decode GEMV (4096×4096)", "GB/s", (4096 * 4096 * 4) / 1e9),
            ("mb_reduce", "Parallel Reduction (64MB)", "GB/s", (16 * 1024 * 1024 * 4) / 1e9),
            ("mb_silu", "Elementwise SiLU (64MB R+W)", "GB/s", 128.0 * 1024 * 1024 / 1e9),
            ("mb_fp32_fma", "FP32 FMA Compute", "TFLOPS", (512 * 1024 * 2048 * 4 * 2) / 1e12),
            ("mb_fp16_fma", "FP16 FMA Compute", "TFLOPS", (512 * 1024 * 2048 * 4 * 4 * 2) / 1e12),
            ("mb_tiled_gemm", "Tiled GEMM (512³ SGEMM)", "TFLOPS", (2.0 * 512 * 512 * 512) / 1e12),
        ]

        rows: list[dict[str, Any]] = []
        for kname, label, unit, work_amt in work_defs:
            k = kmap.get(kname)
            if not k or k["p50_us"] <= 0:
                continue
            rate = work_amt / (k["p50_us"] * 1e-6)
            rows.append({
                "kernel": kname,
                "label": label,
                "p50_us": round(k["p50_us"], 1),
                "p95_us": round(k["p95_us"], 1),
                "rate": round(rate, 2),
                "unit": unit,
                "max_tg": k["max_tg"],
                "provenance": "hardware_known_work",
            })

        # Add Blit DMA row
        blit_bw = analysis["memory_summary"].get("measured_blit_bw_gbs")
        if blit_bw:
            rows.append({
                "kernel": "blit_copy",
                "label": "Blit DMA Copy (64MB)",
                "p50_us": round((analysis["overview"]["blit_gpu_ms"] * 1000.0) / max(1, iters), 1),
                "p95_us": round((analysis["overview"]["blit_gpu_ms"] * 1000.0) / max(1, iters), 1),
                "rate": round(blit_bw * 2.0, 2),  # R+W unified memory traffic
                "unit": "GB/s (R+W)",
                "max_tg": 0,
                "provenance": "hardware_known_work",
            })

        overhead_pct = ((inst_wall_ms - base_wall_ms) / max(1e-6, base_wall_ms)) * 100.0
        return {
            "device": bundle.device,
            "chip": chip,
            "iters": iters,
            "baseline_wall_ms": round(base_wall_ms, 2),
            "instrumented_wall_ms": round(inst_wall_ms, 2),
            "overhead_pct": round(overhead_pct, 2),
            "avg_queue_lat_us": round(analysis["overview"]["queue_lat_avg_us"], 1),
            "avg_sync_wait_us": round(analysis["overview"]["sync_wait_avg_us"], 1),
            "clock_drift_us": analysis["health"]["clock_drift_us"],
            "benchmarks": rows,
        }
