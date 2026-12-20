```
███╗   ███╗███████╗██╗ ██████╗ ██╗  ██╗████████╗
████╗ ████║██╔════╝██║██╔════╝ ██║  ██║╚══██╔══╝
██╔████╔██║███████╗██║██║  ███╗███████║   ██║
██║╚██╔╝██║╚════██║██║██║   ██║██╔══██║   ██║
██║ ╚═╝ ██║███████║██║╚██████╔╝██║  ██║   ██║
╚═╝     ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝
Metal GPU Systems & Compute Profiler  v0.5.0
```

# msight — Nsight-Style Metal GPU Systems & Compute Profiler

**msight** is a full-featured Metal GPU profiler for Apple Silicon (M1–M5), modeled after **NVIDIA Nsight Systems (`nsys`) + Nsight Compute (`ncu`)**. It works with any Metal / MLX / PyTorch MPS / llama.cpp / vllm-metal / Swift / Rust inference engine on macOS.

## Instant Demo (Zero Model Downloads)

```bash
chmod +x bin/msight
./bin/msight demo --ui
```
Compiles the native Metal interposer + built-in transformer-block Metal benchmark (`naive_unfused` vs `fused_pipelined`), records exact per-dispatch hardware GPU timestamps on your Apple Silicon GPU, prints the head-to-head diff, and opens the Nsight-style Web UI.

## Complete Feature Set

- **LLM Inference Analytics (`LLM Inference` tab & `msight sweep`)**:
  - **Per-Token Latency (ITL) Waterfall**: Segments prefill vs decode steps (from `msight bench` per-token timestamps or automatic GPU burst detection), computes P50 / P95 / P99 ITL and jitter spikes, and folds repeating transformer layers (`dispatches/layer`, `ms/layer`).
  - **Apple Silicon Hardware Roofline & Bandwidth Ceiling**: Auto-detects M1–M5 peak unified memory bandwidth (GB/s), classifies kernels as `Bandwidth-Bound`, `Latency-Bound`, or `Compute / Under-Util`, and compares actual decode speed against theoretical memory-bandwidth limits.
  - **MoE & Speculative Decoding Signals**: First-class `MoE / Experts` kernel category (`gather_qmm`, `segmented_mm`, `moe_`, `router`) and streamed tokens-per-step tracking.
  - **Context × Concurrency Sweeps (`msight sweep`)**: Measures TTFT, prefill tok/s, per-request decode tok/s, and aggregate continuous-batching throughput across prompt lengths and concurrency levels.
- **3D Unified Memory & Acceleration Structure View**: Interactive 3D perspective viewer plotting live Metal buffers, pre-existing resident weights, `MTLHeap` arenas, and `MTLAccelerationStructure`s across real Apple Silicon GPU virtual addresses (`buffer.gpuAddress`), allocation size, and residency lifetime.
- **Compact Interned Traces**: Interns unique kernel names once per process (`"t":"sym"`) for 5×–10× smaller trace files and faster loading on long 30B+ LLM runs.
- **Metal 3 & Metal 4 (`MTL4*`) Interposition**: Zero-code-change interposition via `DYLD_INSERT_LIBRARIES` supporting both Metal 3 (`MTLCommandBuffer`, `MTLComputeCommandEncoder`, `MTLBlitCommandEncoder`) and Metal 4 (`MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4MachineLearningCommandEncoder`) with multi-process `fork` support.
- **Hardware GPU Timestamps (`MTLCounterSampleBuffer` / `GPUTimestamp`)**:
  - **Timeline Mode (default, Nsight Systems style)**: Near-zero perturbation pass-level hardware timestamps + full command buffer & dispatch metadata.
  - **Per-Dispatch Mode (`--per-dispatch`, Nsight Compute style)**: Transparently isolates batched dispatches with hardware timestamps + `MTLFence` synchronization for exact nanosecond GPU duration per kernel.
- **Metal 4 `MTL4CounterHeap` Timestamps + Full Compiler Reflection + Static MSL Analysis (`v0.5.0`)**:
  - Uses `MTL4CounterHeap` (`MTL4CounterHeapTypeTimestamp`, `Relaxed`/`Precise`) for hardware-timed Metal 4 compute passes, captures full `MTLComputePipelineReflection` bindings (`{"t":"pso"}`), and runs static MSL op profiling (`fma`, `simdgroup_matrix`, `simd_*`, barriers, atomics, precision) inside **Kernel Details**.
- **Normalized Metric Provenance Schema & Evidence-Based Diagnostics (`v0.5.0`)**:
  - Every kernel metric carries `{value, unit, provenance, scope, confidence}` (`hardware`, `measured`, `compiler`, `static_source`, `estimated`, `imported`, `unsupported`) — never fabricating unsupported AGX hardware counters — and every diagnostic reports observed metric, evidence, confidence, cause, optimization, and assumptions.
- **Unprivileged System Telemetry v2 (`v0.5.0`)**:
  - Extends 20 Hz IOKit `IOAccelerator` GPU telemetry with `NSProcessInfo.thermalState`, macOS VM memory pressure (`kern.memorystatus_vm_pressure_level`), process CPU %, context switches/s, page faults/pageins, physical footprint, and wired bytes — zero `sudo`.
- **Per-Kernel Regression Diff & Deterministic Microbenchmarks (`./bin/msight microbench`, `v0.5.0`)**:
  - Compares individual kernels across captures in `msight diff` / Web UI and includes a deterministic Apple Silicon microbenchmark suite (DRAM streaming, FP32/FP16 FMA, Tiled GEMM, Decode GEMV, Reduction, SiLU, Blit DMA, and msight instrumentation overhead %). See [docs/AUDIT.md](docs/AUDIT.md) and [docs/HARDWARE_CAPABILITIES.md](docs/HARDWARE_CAPABILITIES.md).
- **Dedicated `Kernel Details` View & Metric Provenance Badges (`v0.4.0`)**:
  - Clicking any kernel in `Compute Kernels` opens an Nsight Compute-style inspector panel (`Overview`, `Launch & Occ`, `Shader Source`, `Guidance`) with explicit provenance tags (`HW Measured`, `Compiler`, `Estimated`, `xctrace`, `Unsupported`) on every metric.
- **Runtime Metal Shader Source Capture (`v0.4.0`)**:
  - Hooks `newLibraryWithSource:options:error:` and `MTLLibrary.newFunctionWithName:` so JIT-compiled Metal kernels (MLX, PyTorch MPS, custom shaders) display their exact MSL source code inside `Kernel Details → Shader Source`.
- **CPU/GPU Dependency Graph, Queue Depth & `MTLEvent`/`MTLFence` Tracking (`v0.4.0`)**:
  - Measures live in-flight GPU queue depth at every `commit`, empty-queue commit rate, `encodeSignalEvent:`/`encodeWaitForEvent:`, and `updateFence:`/`waitForFence:` to classify CPU-bound vs Sync-bound vs GPU-bound execution.
- **P0 Measurement Correctness Self-Validation (`./bin/msight check`, `v0.4.0`)**:
  - Runs an automated Metal hardware validation suite verifying clock-domain alignment & drift, `waitUntilCompleted` sync semantics, queue depth, `MTLEvent`/`MTLFence`, indirect dispatch readback, `MTLHeap` sub-allocations, MSL source capture, counter-set discovery, and zero dropped events.
- **Compiler-Derived Kernel Occupancy & Register-Pressure Analysis (`v0.3.0`)**:
  - Reads `MTLComputePipelineState.maxTotalThreadsPerThreadgroup` vs Apple's 1024-thread hardware limit and 32 KB threadgroup SRAM limit to estimate static occupancy (`Occ%`), classify register pressure (`Low` / `Mod` / `High` / `Severe`), identify occupancy limiters (`Registers`, `Threadgroup Mem`, `Small TG`), and automatically flag hot register-spilling kernels.
- **Full Kernel Launch Configuration & `MTLHeap` Sub-Allocations (`v0.3.0`)**:
  - Tracks bound buffers, textures, samplers, `MTLComputePipelineReflection` argument counts, `MTLHeap` sub-allocations (`heap.newBufferWithLength:`), and resolves `MTLDispatchThreadgroupsIndirectArguments` post-GPU completion for indirect dispatches.
- **Continuous Native C/C++/Rust/Swift CPU Stack Sampling (`v0.3.0`)**:
  - `--native-stacks --native-hz 100` runs a lock-free `SIGPROF` + `ITIMER_PROF` ring-buffer sampler on `CLOCK_UPTIME_RAW` (plus commit-callsite backtraces) and correlates native frames directly against GPU idle bubbles alongside Python stacks (`--stack-hz 250`).
- **Xcode `xctrace` GPU Hardware Counter Import (`v0.3.0`)**:
  - `msight attach-xctrace <trace_dir> <capture.trace>` (and `import-xctrace`) extracts Xcode Instruments GPU hardware counter, limiter, and bandwidth channels directly into msight's CLI summary and Web UI.
- **Race-Free Host Sync Wait Capture (`v0.3.0`)**:
  - Captures `waitUntilCompleted` / `waitUntilScheduled` host stalls cleanly via post-wait `sync` records so completion handlers firing before `waitUntilCompleted` returns never zero out wait durations.
- **Live Metal VRAM Curve & Buffer Lifecycle (`alloc` + `free` + `currentAllocatedSize`)**:
  - Tracks exact peak Metal VRAM, live working-set curve, process RSS, and buffer allocation/deallocation churn.
- **Unprivileged Apple Silicon Hardware GPU Telemetry (`IOAccelerator`)**:
  - Samples Device Utilization %, Renderer Utilization %, Tiler Utilization %, System In-Use VRAM, and Process RSS at 20 Hz with zero `sudo`.
- **One-Command Xcode `.gputrace` Shader-Counter Capture (`--gputrace`)**:
  - Programmatically triggers Apple's `MTLCaptureManager` (`MTLCaptureDestinationGPUTraceDocument`) on an exact inference step so you can open that step in Xcode's Metal Debugger for Apple's private AGX shader counters (ALU/FP16/memory limiters, occupancy, register spills, DRAM bytes, source-line cost).
- **Live Server Capture Control (`--paused` + `msight bench`)**: Skip model weight loading and capture only the exact prefill + decode window with TTFT & decode annotations.
- **Hardened-Binary Fallback (`--backend xctrace`)**: Uses Xcode `xctrace` Metal System Trace if a binary strips `DYLD_INSERT_LIBRARIES`.

## Quick Start

```bash
chmod +x bin/msight
./bin/msight build
```

## Comparing `vllm-metal` vs `splash` Head-to-Head

### 1. Profile `vllm-metal` (skipping model load)

Terminal 1 — start `vllm-metal` paused under `msight`:
```bash
./bin/msight record --paused --tag vllm-metal -o traces/vllm -- \
  vllm serve <your-model> --port 8000
```
Optional flags:
- `--per-dispatch` — exact hardware GPU timing for every single kernel dispatch
- `--native-stacks` — capture C/C++/Rust commit callsites on CPU-starved gaps
- `--gputrace traces/vllm_step.gputrace --gputrace-skip 20 --gputrace-count 3` — also save a 3-CB `.gputrace` bundle to open in Xcode for Apple's private shader hardware counters

Terminal 2 — warm up, enable capture, run streaming benchmark, pause capture:
```bash
./bin/msight bench --url http://127.0.0.1:8000 --trace traces/vllm -c 1 -n 3 --max-tokens 128
```

### 2. Profile `splash` with the exact same workload

Terminal 1:
```bash
./bin/msight record --paused --native-stacks --tag splash -o traces/splash -- \
  splash serve --model <your-model> --port 8001
```
*(If a Homebrew-distributed binary is hardened-signed and produces 0 DYLD command buffers, run with `--backend xctrace --duration 30` instead.)*

Terminal 2:
```bash
./bin/msight bench --url http://127.0.0.1:8001 --trace traces/splash -c 1 -n 3 --max-tokens 128
```

### 3. Diagnose the Performance Gap

```bash
./bin/msight summary traces/vllm
./bin/msight diff traces/vllm traces/splash
./bin/msight ui traces/vllm traces/splash
./bin/msight export traces/vllm -o traces/vllm.perfetto.json
```

To inspect Apple's private AGX shader hardware counters on a captured step:
```bash
open traces/vllm_step.gputrace
```
