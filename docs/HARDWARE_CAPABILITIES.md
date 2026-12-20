# Apple Silicon Hardware & Metal API Capability Matrix

> Ground truth verified via direct runtime probing (`MTLDevice`, `MTL4CounterHeap`, `IOAccelerator`, `libproc`, `sysctl`, Xcode toolchain) on **Apple M5 (10-core GPU, 32 GB unified memory, macOS 27.2)**.

## 1. Public Metal Counter & Sampling Point Support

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
| Kernel GPU duration (ns) | `MTLCounterSampleBuffer` / `MTL4CounterHeap` | Yes | **Collected** (`hardware` when isolated; `estimated` when encoder-averaged) |
| Launch geometry (grid, TG, indirect readback) | Encoder hooks + post-completion indirect readback | Yes | **Collected** (`hardware` / `measured`) |
| Compiler reflection (bindings, types, access, sizes) | `MTLComputePipelineReflection.bindings` | Yes | **Collected** (`compiler`) |
| Runtime MSL shader source | `newLibraryWithSource:` hook | Yes | **Collected** (`measured` for JIT shaders; `unsupported` for precompiled `.metallib`) |
| Static MSL op profile (`simdgroup_matrix`, `fma`, barriers) | Static source parse | N/A | **Collected** (`static_source`) |
| Theoretical occupancy & register pressure tier | `maxTotalThreadsPerThreadgroup` + 32 KB TG SRAM | Yes | **Derived** (`compiler`) — never labelled as achieved occupancy |
| Launch-geometry SIMD fill % | `tg_size` vs `threadExecutionWidth` (32) | Yes | **Estimated** (`estimated`) — runtime divergence is `unsupported` |
| Logical bound buffer bytes / upper-bound BW | Bound `MTLBuffer.length` / GPU duration | N/A | **Estimated** (`estimated` — explicitly distinguished from DRAM bytes) |
| Blit DMA bandwidth (GB/s) | Exact `copyFromBuffer`/`fillBuffer` size / HW pass time | Yes | **Measured** (`hardware`) |
| Achieved occupancy / ALU util / L1 & L2 cache / DRAM R/W bytes / Stall reasons | **Not exposed in public Metal** | **Yes** | **`unsupported` natively**; **`imported`** via `msight attach-xctrace` or bridged via `--gputrace` |
| AGX ISA instruction-level profiling | **Not exposed in public Metal** | **Yes (Xcode Debugger)** | **`unsupported` natively**; bridged via `--gputrace` |

## 3. System, Memory & CPU Telemetry (Unprivileged, Zero `sudo`)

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
| Python + Native C/C++/Rust/Swift CPU Call Stacks | `sys._current_frames()` + lock-free `SIGPROF` ring buffer | `measured` |
| GPU Frequency / Watts Power Consumption | Requires privileged `powermetrics` / private `IOReport` | `unsupported` (unprivileged) |
