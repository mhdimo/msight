```
███╗   ███╗███████╗██╗ ██████╗ ██╗  ██╗████████╗
████╗ ████║██╔════╝██║██╔════╝ ██║  ██║╚══██╔══╝
██╔████╔██║███████╗██║██║  ███╗███████║   ██║
██║╚██╔╝██║╚════██║██║██║   ██║██╔══██║   ██║
██║ ╚═╝ ██║███████║██║╚██████╔╝██║  ██║   ██║
╚═╝     ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝
GPU Systems & Inference Profiler for Apple Silicon  ·  v0.6.0
```

# msight — GPU Systems & Inference Profiler for Apple Silicon

**msight** is an open-source Metal GPU systems and LLM inference profiler for Apple Silicon (M1–M5+), built to answer one question rigorously:

> *"Why is my Apple Silicon inference engine not using the GPU efficiently, and what exactly should I optimize?"*

It combines Nsight Systems-style CPU/GPU timelines, Metal 3 & Metal 4 instrumentation, safe off-CPU Mach wall-clock profiling, offline `.metallib` AIR static analysis, Apple tooling bridges (`xctrace`, `metalperftrace`, `gpudebug`, `.gputrace`), and specialized LLM inference profiling (`vllm-metal`, `MLX`, `PyTorch MPS`, `llama.cpp`) under a strict **measurement-integrity contract** that never fabricates unavailable hardware counters.

---

## Quick Start & Instant Demo

```bash
chmod +x bin/msight
./bin/msight build
./bin/msight check                 # 11-point Metal 3 & Metal 4 hardware self-validation
./bin/msight microbench            # Real Apple Silicon UMA bandwidth, FLOPS & overhead %
./bin/msight demo --ui             # Zero-download A/B Metal benchmark + interactive Web UI
```

---

## Core Capabilities (`v0.6.0`)

### 1. GPU Systems Profiling (Nsight Systems Style)
- **Full Metal 3 & Metal 4 (`MTL4*`) Interposition**: Dynamic Obj-C runtime hooks covering `MTLCommandBuffer`, `MTLComputeCommandEncoder`, `MTLBlitCommandEncoder`, `MTLIndirectCommandBuffer`, `MTLResidencySet`, `MTLSharedEvent`, `MTLEvent`/`MTLFence`, `MTLHeap`, `MTLTexture` & `MTLBuffer` lifecycles (including late `setLabel:`), plus Metal 4 `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable` (with safe GPU VA sub-range lookup), `MTL4Compiler`, and `MTL4MachineLearningCommandEncoder`.
- **Dual-Domain Clock Calibration**: Properly separates host uptime seconds (`CB.GPUStartTime`), Metal 3 `MTLCounterSampleBuffer` (1 GHz ns), and Metal 4 `MTL4CounterHeap` (raw ticks scaled via `-[MTLDevice queryTimestampFrequency]`, 24 MHz on Apple Silicon) with piecewise-linear `"t":"clk"` drift alignment.
- **Causal CPU → GPU Correlation & Scheduling**: Stamped `corr_id`/`parent_corr_id`/`req_id` edges (`msight_range_push_ex`, `msight_set_context`, `msight_emit_event`), `commit → scheduled` vs `scheduled → gpu_start` breakdown, in-flight queue depth, CB fragmentation, and cross-queue event dependency graphs.
- **On-CPU & Off-CPU Stack Profiling**: Synchronized 250 Hz Python stacks + lock-free `SIGPROF` native stacks (`--native-stacks`) + optional safe **Mach wall-clock sampler** (`--wall-stacks`) capturing off-CPU blocked threads (`waitUntilCompleted`, mutexes, Python GIL, I/O) and per-thread CPU utilization.
- **Unprivileged Hardware Telemetry v2**: 20 Hz `IOAccelerator` utilization/VRAM, `NSProcessInfo.thermalState`, macOS VM memory pressure (`kern.memorystatus_vm_pressure_level`), physical footprint, wired bytes, context switches, and page-ins — zero `sudo`.

### 2. GPU Kernel & Static Shader Analysis
- **Deterministic Kernel Identity**: Separates distinct `MTLFunctionConstantValues` and pipeline configurations (`max_tg`, `static_tg_mem`, `simd_width`) so specialized variants are never merged.
- **Offline `.metallib` AIR & MSL Static Analysis (`msight inspect-shader`)**: Uses Apple's official `xcrun metal-objdump --disassemble` & `metal-nm` with SHA-256 caching to extract static AIR instruction categories (`fma`, `simdgroup_matrix`, `simd_*`, device/constant/threadgroup loads & stores, barriers, atomics, precision) — explicitly tagged `static_analysis`.
- **Honest Occupancy & Perturbation Tracking**: Compiler-derived theoretical occupancy (`maxTotalThreadsPerThreadgroup`, 32 KB TG SRAM, macOS 27+ `recommendedPersistentThreadgroupsPerGrid...`) explicitly separated from unsupported achieved occupancy; `--per-dispatch` encoder splits and Metal 4 `Precise` timestamps carry explicit `perturbation` metadata.

### 3. LLM Inference Profiling & Framework Adapters
- **Framework-Independent Inference Model (`msight/inference.py`)**: Nested `request_scope`, `step_scope`, `layer_scope`, `op_scope`, plus `record_kv_cache`, `record_speculative_step`, and `record_moe_routing`.
- **Optional Zero-Core-Change Adapters (`--adapter vllm_metal,mlx,torch_mps`)**: Lightweight adapters under `msight/adapters/` for **vLLM Metal**, **MLX**, **PyTorch MPS**, and **llama.cpp**.
- **Shape-Driven Algorithmic Roofline & Quantization Analysis**: Computes exact `2·M·N·K` FLOPs, logical tensor traffic, arithmetic intensity, and effective logical bandwidth across `FP32`/`FP16`/`BF16`/`FP8`/`INT8`/`INT4`/`Q4_K`, explicitly kept separate from physical DRAM bandwidth.
- **KV Cache, MoE, Speculative Decoding & CI Regressions**: Tracks framework-labeled KV buffers and block utilization, MoE expert routing imbalance (Gini & max/mean), speculative acceptance rate & speedup, and automated regression gating (`msight diff --fail-on-regression`).

### 4. Apple Tooling Integration & Scalable Traces
- **Verified Apple CLI Bridges (`msight apple-tools`, `import-xctrace`, `attach-xctrace`, `--gputrace`)**: Automates `xcrun xctrace` Metal System Trace (`scope: device`, `provenance: apple_tooling`), `metalperftrace overview --json`, `gpudebug --oneshot --json`, and programmatic `MTLCaptureManager` `.gputrace` capture for Xcode Metal Debugger's private AGX counters.
- **Compressed & Windowed Traces (`msight compress`, `msight ui --start-ms --end-ms`)**: Native `.jsonl.zst` (Python 3.14 stdlib `compression.zstd`) and `.jsonl.gz` streaming plus time-windowed loading for large traces.

---

## Measurement Integrity & Provenance

Every normalized metric carries `{value, unit, scope, provenance, confidence, perturbation}` using strictly defined provenance classes:
`hardware` · `measured` · `compiler` · `apple_tooling` · `software_derived` · `static_analysis` · `estimated` · `unsupported`.

Unsupported public-Metal metrics (per-kernel ALU util, L1/L2 cache hit rates, physical DRAM bytes, register counts/spills, achieved occupancy, GPU stall reasons) are **never fabricated or coerced to zero** — see [docs/HARDWARE_CAPABILITIES.md](docs/HARDWARE_CAPABILITIES.md) and [docs/AUDIT.md](docs/AUDIT.md).

---

## Common Commands

```bash
# 1. Profile vLLM Metal (skipping model load, with off-CPU wall stacks + vLLM adapter)
./bin/msight record --paused --wall-stacks --adapter vllm_metal --tag vllm -o traces/vllm -- \
  vllm serve <model> --port 8000

# 2. Benchmark & auto-capture the inference window with TTFT / ITL markers
./bin/msight bench --url http://127.0.0.1:8000 --trace traces/vllm -c 1 -n 3 --max-tokens 128

# 3. Analyze, compare with CI regression gating, inspect UI, or compress
./bin/msight summary traces/vllm
./bin/msight diff traces/baseline traces/candidate --threshold 10 --fail-on-regression
./bin/msight ui traces/vllm --start-ms 0 --end-ms 5000
./bin/msight compress traces/vllm --codec zstd --remove-raw

# 4. Offline static shader AIR analysis & Apple CLI tooling discovery
./bin/msight inspect-shader path/to/kernels.metallib
./bin/msight apple-tools
```
