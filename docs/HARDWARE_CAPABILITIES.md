# Apple Silicon Hardware & Metal API Capability Matrix

> Ground truth verified via direct runtime probing (`MTLDevice`, `MTL4CounterHeap`, `MTLDevice.queryTimestampFrequency`, `IOAccelerator`, `libproc`, `sysctl`, Mach `thread_info`, Xcode/Metal toolchain) on **Apple M5 (10-core GPU, 32 GB unified memory, macOS 27.2)**.

## 1. Empirically Verified Clock Domains (Apple M5, macOS 27.2)

| Clock Source | Unit Returned | Conversion Required | Verified Finding |
|---|---|---|---|
| `MTLCommandBuffer.GPUStartTime` / `GPUEndTime` & `MTL4CommitFeedback` | `CFTimeInterval` (host uptime seconds, `CLOCK_UPTIME_RAW`) | `× 1e9` directly (NO counter offset) | Matches `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` directly |
| `-[MTLDevice sampleTimestamps:gpuTimestamp:]` | Both `cpu` and `gpu` in **1 GHz nanoseconds** | Piecewise-linear `(gpu_ns, cpu_ns)` anchors | `d_gpu / d_cpu = 1.000000` on Apple M5 |
| Metal 3 `MTLCounterSampleBuffer` (`MTLCounterResultTimestamp`) | **1 GHz nanoseconds** (`mtl3_sample_ts`) | Piecewise-linear `(gpu_ns, cpu_ns)` anchors | Matches `CB.GPUEndTime - CB.GPUStartTime` to sub-µs |
| Metal 4 `MTL4CounterHeap` (`MTL4TimestampHeapEntry`) | **Raw hardware ticks at `queryTimestampFrequency` = 24,000,000 Hz (24 MHz)** (`mtl4_raw_freq`) | `(raw_tick * 1e9) / queryTimestampFrequency` -> piecewise-linear anchors | Without 24 MHz scaling, durations are understated by **41.67×** |

## 2. Public Metal Counter & Sampling Point Support

| Capability | Apple M1–M4 (Metal 3) | Apple M5 (Metal 3) | Apple M5 (Metal 4) | Provenance in `msight` |
|---|---|---|---|---|
| `MTLCommonCounterSetTimestamp` (`GPUTimestamp`) | Supported | **Supported** | **Supported** (`MTL4CounterHeapTypeTimestamp`) | `hardware` |
| `MTLCommonCounterSetStageUtilization` | Unsupported | Unsupported | N/A | Auto-discovered if present; else `unsupported` |
| `MTLCommonCounterSetStatistic` | Unsupported | Unsupported | N/A | Auto-discovered if present; else `unsupported` |
| `MTLCounterSamplingPointAtStageBoundary` | Supported | **Supported** | **Supported** (`Relaxed`) | `hardware` |
| `MTLCounterSamplingPointAtDispatchBoundary` | Unsupported | Unsupported | **Supported** (`Precise` via `MTL4ComputeCommandEncoder`) | `hardware` (Metal 3 uses `--per-dispatch` fence split) |
| `MTLCounterSamplingPointAtDrawBoundary` | Unsupported | Unsupported | Render `afterStage:` | `unsupported` (compute focus) |
| `MTLCounterSamplingPointAtBlitBoundary` | Unsupported | Unsupported | Unified compute/blit encoder | `hardware` (via stage boundary) |

## 2. Per-Kernel Execution Metrics & Provenance

| Metric | Public Metal API | Xcode `.gputrace` / `xctrace` | `msight` Status & Provenance |
|---|---|---|---|
| Kernel GPU duration (ns) | `MTLCounterSampleBuffer` (M3) / `MTL4CounterHeap` (M4 @ 24 MHz) | Yes | **Collected** (`hardware` when isolated; `estimated` when encoder-averaged; `unsupported` when unmeasured — never fabricated) |
| Launch geometry (grid, TG, indirect readback, ICB) | Encoder hooks + post-completion indirect readback | Yes | **Collected** (`measured`) |
| Compiler reflection & persistent-TG hint | `MTLComputePipelineReflection` + `recommendedPersistentThreadgroupsPerGrid...` (macOS 27+) | Yes | **Collected** (`compiler`) |
| Runtime MSL source & precompiled `.metallib` AIR | `newLibraryWithSource:` + `xcrun metal-objdump` / `metal-nm` | Yes | **Collected** (`static_analysis` — LLVM AIR bitcode, NOT AGX machine ISA) |
| Theoretical occupancy & register pressure tier | `maxTotalThreadsPerThreadgroup` + 32 KB TG SRAM | Yes | **Derived** (`compiler`) — never labelled as achieved occupancy |
| Launch-geometry SIMD fill % | `tg_size` vs `threadExecutionWidth` (32) | Yes | **Estimated** (`estimated`) — runtime branch divergence is `unsupported` |
| Shape-driven algorithmic FLOPs & logical bandwidth | Framework `(M, N, K, dtype, quant_bits)` annotations | N/A | **Derived** (`software_derived` — explicitly separate from physical DRAM traffic) |
| Logical bound buffer bytes / upper-bound BW proxy | Bound `MTLBuffer.length` / `MTL4ArgumentTable` safe VA subrange | N/A | **Estimated** (`estimated` — explicitly distinguished from DRAM bytes) |
| Blit DMA bandwidth (GB/s) | Exact `copyFromBuffer`/`fillBuffer` size / HW pass time | Yes | **Measured** (`hardware`) |
| Achieved occupancy / ALU util / L1 & L2 cache / DRAM R/W bytes / Stall reasons | **Not exposed in public Metal** | **Yes** | **`unsupported` natively**; **`apple_tooling`** (`scope: device`) via `xctrace` or bridged via `--gputrace` |
| AGX ISA instruction-level profiling & register counts | **Not exposed in public Metal** | **Yes (Xcode Debugger)** | **`unsupported` natively**; bridged via `--gputrace` / `gpudebug` CLI |

## 3. Verified Apple CLI Tooling (`msight apple-tools`)
- `xcrun xctrace`: Automated Metal System Trace & Time Profiler capture + XML export (`scope: device` / `system_cross_process`, `provenance: apple_tooling`).
- `xcrun metal-objdump` / `metal-nm`: Verified offline `.metallib` LLVM AIR disassembly & symbol analysis (`msight inspect-shader`, `provenance: static_analysis`).
- `metalperftrace overview --json`: Verified official JSON summary import for `.atrc` archives (`provenance: apple_tooling`).
- `gpudebug --oneshot --json`: Verified official CLI session runner for `.gputrace` inspection (isolated helper; interactive per-line Shader Profiler heatmaps remain in Xcode Metal Debugger).

## 4. System, Memory & CPU Telemetry (Unprivileged, Zero `sudo`)

| Metric | Source API | Provenance |
|---|---|---|
| Device / Renderer / Tiler GPU Utilization (%) | `IOAccelerator` `PerformanceStatistics` | `hardware` |
| System GPU In-Use / Allocated / PB Memory | `IOAccelerator` `PerformanceStatistics` | `hardware` |
| Metal Process Allocated VRAM & Buffer Lifecycle | `MTLDevice.currentAllocatedSize` + `MTLBuffer`/`MTLHeap` hooks | `measured` |
| Process RSS, Physical Footprint, Wired Size | `proc_pidinfo(PROC_PIDTASKINFO)` + `proc_pid_rusage(RUSAGE_INFO_V6)` | `measured` |
| Process CPU User/System Time, Threads, Context Switches, Page Faults | `proc_pidinfo` + `proc_pid_rusage` | `measured` |
| Thermal Throttling State (`nominal`/`fair`/`serious`/`critical`) | `NSProcessInfo.thermalState` | `measured` |
| macOS Unified Memory Pressure (`normal`/`warn`/`critical`) | `sysctlbyname("kern.memorystatus_vm_pressure_level")` | `measured` |
| GPU/CPU Clock Synchronization & Drift | `MTLDevice.sampleTimestamps:gpuTimestamp:` vs `CLOCK_UPTIME_RAW` | `hardware` |
| Python + Native On-CPU (`SIGPROF`) & Off-CPU (`Mach` Wall-Clock) Call Stacks | `sys._current_frames()` + `ITIMER_PROF` + safe Mach `thread_info`/`thread_get_state` | `measured` |
| GPU Frequency / Watts Power Consumption | Requires privileged `powermetrics` / private `IOReport` | `unsupported` (unprivileged) |
