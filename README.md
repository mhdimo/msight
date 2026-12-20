```
    ┌─────────────────┐   ███╗   ███╗███████╗██╗ ██████╗ ██╗  ██╗████████╗
    │ ╔═════════════╗ │   ████╗ ████║██╔════╝██║██╔════╝ ██║  ██║╚══██╔══╝
   ═┤ ║ ▓▓ APPLE ▓▓ ║ ├─═ ██╔████╔██║███████╗██║██║  ███╗███████║   ██║
   ═┤ ║ ▒▒ METAL ▒▒ ║ ├─═ ██║╚██╔╝██║╚════██║██║██║   ██║██╔══██║   ██║
   ═┤ ║ ░░  GPU  ░░ ║ ├─═ ██║ ╚═╝ ██║███████║██║╚██████╔╝██║  ██║   ██║
    │ ╚═════════════╝ │   ╚═╝     ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝
    └─┬─┬─┬─┬─┬─┬─┬─┬─┘   Metal GPU Systems & Compute Profiler  v0.1.0
```

# msight — Nsight-Style Metal GPU Systems & Compute Profiler

**msight** is a full-featured Metal GPU profiler for Apple Silicon (M1–M5), modeled after **NVIDIA Nsight Systems (`nsys`) + Nsight Compute (`ncu`)**. It is built specifically to diagnose why one Apple Silicon LLM inference engine (such as `vllm-metal`) lags behind another (such as [`incoai/splash`](https://github.com/incoai/splash)).

## Instant Demo (Zero Model Downloads)

```bash
chmod +x bin/msight
./bin/msight demo --ui
```
Compiles the native Metal interposer + built-in transformer-block Metal benchmark (`naive_unfused` vs `fused_pipelined`), records exact per-dispatch hardware GPU timestamps on your Apple Silicon GPU, prints the head-to-head diff, and opens the Nsight-style Web UI.

## Complete Feature Set

- **Metal 3 & Metal 4 (`MTL4*`) Interposition**: Zero-code-change interposition via `DYLD_INSERT_LIBRARIES` supporting both Metal 3 (`MTLCommandBuffer`, `MTLComputeCommandEncoder`, `MTLBlitCommandEncoder`) and Metal 4 (`MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4MachineLearningCommandEncoder`) with multi-process `fork` support.
- **Hardware GPU Timestamps (`MTLCounterSampleBuffer` / `GPUTimestamp`)**:
  - **Timeline Mode (default, Nsight Systems style)**: Near-zero perturbation pass-level hardware timestamps + full command buffer & dispatch metadata.
  - **Per-Dispatch Mode (`--per-dispatch`, Nsight Compute style)**: Transparently isolates batched dispatches with hardware timestamps + `MTLFence` synchronization for exact nanosecond GPU duration per kernel.
- **Bubble-Correlated Python & Native CPU Call-Stack Sampling**:
  - Automatically samples all Python threads (`--stack-hz 250`) on the exact same `CLOCK_UPTIME_RAW` clock and attributes every GPU idle bubble to the exact `file:line function()` starving the GPU.
  - Optional `--native-stacks` captures C/C++/Rust/Swift commit-callsite backtraces after CPU-starved gaps.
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
