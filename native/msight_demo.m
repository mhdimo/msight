#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static NSString *const kShaderSource = @"\
#include <metal_stdlib>\n\
using namespace metal;\n\
\n\
kernel void rms_norm_fp32(device const float *x [[buffer(0)]],\n\
                          device float *out [[buffer(1)]],\n\
                          constant uint &dim [[buffer(2)]],\n\
                          uint gid [[thread_position_in_grid]]) {\n\
    float v = x[gid];\n\
    out[gid] = v * rsqrt(v * v + 1e-5f);\n\
}\n\
\n\
kernel void qmv_linear_proj(device const float *x [[buffer(0)]],\n\
                            device const float *w [[buffer(1)]],\n\
                            device float *y [[buffer(2)]],\n\
                            constant uint &K [[buffer(3)]],\n\
                            uint row [[thread_position_in_grid]]) {\n\
    float acc = 0.0f;\n\
    uint base = row * K;\n\
    for (uint k = 0; k < K; k += 4) {\n\
        acc += x[k] * w[base + k] + x[k+1] * w[base + k + 1]\n\
             + x[k+2] * w[base + k + 2] + x[k+3] * w[base + k + 3];\n\
    }\n\
    y[row] = acc;\n\
}\n\
\n\
kernel void silu_activation(device float *x [[buffer(0)]],\n\
                            uint gid [[thread_position_in_grid]]) {\n\
    float v = x[gid];\n\
    x[gid] = v / (1.0f + exp(-v));\n\
}\n\
\n\
kernel void kv_cache_copy(device const float *src [[buffer(0)]],\n\
                          device float *dst [[buffer(1)]],\n\
                          uint gid [[thread_position_in_grid]]) {\n\
    dst[gid] = src[gid];\n\
}\n\
\n\
kernel void fused_norm_qmv_silu(device const float *x [[buffer(0)]],\n\
                                device const float *w [[buffer(1)]],\n\
                                device float *y [[buffer(2)]],\n\
                                constant uint &K [[buffer(3)]],\n\
                                uint row [[thread_position_in_grid]]) {\n\
    float acc = 0.0f;\n\
    uint base = row * K;\n\
    for (uint k = 0; k < K; k += 4) {\n\
        float4 xv = float4(x[k], x[k+1], x[k+2], x[k+3]);\n\
        xv *= rsqrt(xv * xv + 1e-5f);\n\
        float4 wv = float4(w[base+k], w[base+k+1], w[base+k+2], w[base+k+3]);\n\
        acc += dot(xv, wv);\n\
    }\n\
    y[row] = acc / (1.0f + exp(-acc));\n\
}\n";

int main(int argc, const char **argv) {
    int pipelined = 0;
    int steps = 16;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--pipelined") == 0) pipelined = 1;
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal device found.\n");
            return 1;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kShaderSource options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "Shader compile error: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        id<MTLComputePipelineState> psoNorm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rms_norm_fp32"] error:&err];
        id<MTLComputePipelineState> psoQmv  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qmv_linear_proj"] error:&err];
        id<MTLComputePipelineState> psoSilu = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"silu_activation"] error:&err];
        id<MTLComputePipelineState> psoCopy = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kv_cache_copy"] error:&err];
        id<MTLComputePipelineState> psoFused = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fused_norm_qmv_silu"] error:&err];

        uint32_t K = 2048;
        uint32_t M = 2048;
        /* Realistic LLM memory layout: Weight tensor (32 MB), MTLHeap arena (8 MB), KV cache (4 MB), activations */
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.size = 8 * 1024 * 1024;
        hd.storageMode = MTLStorageModeShared;
        id<MTLHeap> kvHeap = [dev newHeapWithDescriptor:hd];
        kvHeap.label = @"kv_cache_heap";

        id<MTLBuffer> bufW = [dev newBufferWithLength:(size_t)M * K * 2 * sizeof(float) options:MTLResourceStorageModeShared];
        bufW.label = @"layer_weights_fp32";
        id<MTLBuffer> bufKV = [dev newBufferWithLength:4 * 1024 * 1024 options:MTLResourceStorageModeShared];
        bufKV.label = @"kv_cache_blocks";
        id<MTLBuffer> bufX = [dev newBufferWithLength:K * sizeof(float) options:MTLResourceStorageModeShared];
        bufX.label = @"hidden_state";
        id<MTLBuffer> bufNorm = [dev newBufferWithLength:K * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufY = [dev newBufferWithLength:M * sizeof(float) options:MTLResourceStorageModeShared];

        float *px = (float *)bufX.contents;
        for (uint32_t i = 0; i < K; i++) px[i] = 0.01f * (float)(i % 31);

        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLSize tg = MTLSizeMake(256, 1, 1);

        if (!pipelined) {
            /* Naive / unfused / host-synced decode loop with per-step transient scratch alloc churn */
            for (int s = 0; s < steps; s++) {
                usleep(1200); /* 1.2 ms host scheduler overhead between decode steps */
                @autoreleasepool {
                    id<MTLBuffer> scratch = [dev newBufferWithLength:512 * 1024 options:MTLResourceStorageModeShared];
                    scratch.label = @"step_scratch_tmp";
                    for (int layer = 0; layer < 4; layer++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        cb.label = [NSString stringWithFormat:@"naive_step_%d_layer_%d", s, layer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                        [enc setComputePipelineState:psoNorm];
                        [enc setBuffer:bufX offset:0 atIndex:0];
                        [enc setBuffer:bufNorm offset:0 atIndex:1];
                        [enc setBytes:&K length:sizeof(K) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:tg];

                        [enc setComputePipelineState:psoQmv];
                        [enc setBuffer:bufNorm offset:0 atIndex:0];
                        [enc setBuffer:bufW offset:0 atIndex:1];
                        [enc setBuffer:bufY offset:0 atIndex:2];
                        [enc setBytes:&K length:sizeof(K) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:tg];

                        [enc setComputePipelineState:psoSilu];
                        [enc setBuffer:bufY offset:0 atIndex:0];
                        [enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:tg];

                        [enc setComputePipelineState:psoCopy];
                        [enc setBuffer:bufY offset:0 atIndex:0];
                        [enc setBuffer:scratch offset:0 atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:tg];

                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    (void)kvHeap;
                    (void)bufKV;
                }
            }
        } else {
            /* Pipelined & fused decode loop (models tight native Metal engine) */
            id<MTLCommandBuffer> lastCB = nil;
            for (int s = 0; s < steps; s++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                cb.label = [NSString stringWithFormat:@"fused_step_%d", s];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int layer = 0; layer < 4; layer++) {
                    [enc setComputePipelineState:psoFused];
                    [enc setBuffer:bufX offset:0 atIndex:0];
                    [enc setBuffer:bufW offset:0 atIndex:1];
                    [enc setBuffer:bufY offset:0 atIndex:2];
                    [enc setBytes:&K length:sizeof(K) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:tg];
                }
                [enc endEncoding];
                [cb commit];
                lastCB = cb;
            }
            [lastCB waitUntilCompleted];
        }
    }
    return 0;
}
