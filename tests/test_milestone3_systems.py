"""Milestone 3 tests: causal correlation IDs, Mach wall-clock off-CPU sampler, and scheduling graph."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest

from msight.analyzer import analyze_trace
from msight.trace import load_trace

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DYLIB_PATH = os.path.join(PROJECT_ROOT, "native", "libmsight.dylib")

_CAUSAL_WALL_OBJC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#include <stdio.h>
#include <unistd.h>

typedef uint64_t (*fn_push_ex)(const char *, const char *, uint64_t, const char *);
typedef void (*fn_pop)(void);
typedef void (*fn_set_ctx)(uint64_t, const char *, const char *);
typedef void (*fn_clear_ctx)(void);
typedef void (*fn_emit)(const char *, const char *);

static NSString *kSrc = @"#include <metal_stdlib>\nusing namespace metal;\n"
    "kernel void k_work(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
    " float a = float(i); for (int j=0;j<256;j++) a = fma(a, 1.0001f, 0.001f); o[i] = a; }\n";

int main(void) {
    @autoreleasepool {
        fn_push_ex push_ex = (fn_push_ex)dlsym(RTLD_DEFAULT, "msight_range_push_ex");
        fn_pop pop = (fn_pop)dlsym(RTLD_DEFAULT, "msight_range_pop");
        fn_set_ctx set_ctx = (fn_set_ctx)dlsym(RTLD_DEFAULT, "msight_set_context");
        fn_clear_ctx clear_ctx = (fn_clear_ctx)dlsym(RTLD_DEFAULT, "msight_clear_context");
        fn_emit emit = (fn_emit)dlsym(RTLD_DEFAULT, "msight_emit_event");

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"k_work"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        id<MTLBuffer> buf = [dev newBufferWithLength:65536*4 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q1 = [dev newCommandQueue];
        id<MTLCommandQueue> q2 = [dev newCommandQueue];
        id<MTLEvent> ev = [dev newEvent];

        if (set_ctx) set_ctx(0, "req_42", "decode_step");
        uint64_t cid = push_ex ? push_ex("layer_0_attn", "llm", 0, "{\"layer\":0}") : 0;
        if (emit) emit("llm_step", "{\"phase\":\"decode\",\"batch_size\":2}");

        id<MTLCommandBuffer> cb1 = [q1 commandBuffer];
        id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
        [e1 setComputePipelineState:pso]; [e1 setBuffer:buf offset:0 atIndex:0];
        [e1 dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e1 endEncoding];
        [cb1 encodeSignalEvent:ev value:1];
        [cb1 commit];

        /* Cross-queue event wait on q2 */
        id<MTLCommandBuffer> cb2 = [q2 commandBuffer];
        [cb2 encodeWaitForEvent:ev value:1];
        id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
        [e2 setComputePipelineState:pso]; [e2 setBuffer:buf offset:0 atIndex:0];
        [e2 dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];

        /* Intentional blocked sleep so Mach wall-clock sampler captures off-CPU waiting state */
        usleep(60000);

        if (pop) pop();
        if (clear_ctx) clear_ctx();
        (void)cid;
    }
    return 0;
}
"""


class TestMilestone3SystemsProfiling(unittest.TestCase):
    def test_live_causal_correlation_cross_queue_and_off_cpu_wall_sampler(self) -> None:
        if not os.path.isfile(DYLIB_PATH):
            self.skipTest("libmsight.dylib not built")
        with tempfile.TemporaryDirectory(prefix="msight_m3_live_") as tmp:
            src = os.path.join(tmp, "m3.m")
            bin_p = os.path.join(tmp, "m3")
            out_dir = os.path.join(tmp, "trace")
            os.makedirs(out_dir, exist_ok=True)
            with open(src, "w", encoding="utf-8") as f:
                f.write(_CAUSAL_WALL_OBJC)
            subprocess.run(
                ["clang", "-O2", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", src, "-o", bin_p],
                check=True,
            )
            env = os.environ.copy()
            env["DYLD_INSERT_LIBRARIES"] = DYLIB_PATH
            env["MSIGHT_OUT_DIR"] = out_dir
            env["MSIGHT_WALL_STACKS"] = "1"
            env["MSIGHT_WALL_HZ"] = "50"
            subprocess.run([bin_p], env=env, check=True)

            b = load_trace(out_dir)
            a = analyze_trace(b)

            # 1. Causal correlation IDs stamped onto CBs and range_to_cb edges created
            self.assertEqual(a["scheduling"]["correlated_cb_count"], 2)
            self.assertGreaterEqual(a["scheduling"]["cross_queue_event_edges"], 1)
            r2cb = [e for e in a["causal_graph"] if e["kind"] == "range_to_cb"]
            self.assertEqual(len(r2cb), 2)
            self.assertEqual(r2cb[0]["range_name"], "layer_0_attn")
            self.assertEqual(r2cb[0]["req_id"], "req_42")

            # 2. Framework event emitted via msight_emit_event
            self.assertEqual(len(b.framework_events), 1)
            self.assertEqual(b.framework_events[0]["kind"], "llm_step")
            self.assertEqual(b.framework_events[0]["data"]["batch_size"], 2)

            # 3. Mach wall-clock sampler captured off-CPU waiting samples safely!
            self.assertGreaterEqual(len(a["off_cpu_hotspots"]), 1)
            self.assertGreaterEqual(len(a["threads"]), 1)


if __name__ == "__main__":
    unittest.main()
