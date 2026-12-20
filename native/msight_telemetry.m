#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <libproc.h>
#include <stdint.h>
#include <sys/sysctl.h>
#include <time.h>

static int64_t dict_int64(NSDictionary *dict, NSString *key) {
    id val = dict[key];
    if ([val isKindOfClass:[NSNumber class]]) {
        return [(NSNumber *)val longLongValue];
    }
    return -1;
}

typedef struct {
    uint64_t ts_ns;
    int32_t dev_util_pct;
    int32_t ren_util_pct;
    int32_t tiler_util_pct;
    int32_t thermal_state;      /* 0=nominal, 1=fair, 2=serious, 3=critical */
    int32_t vm_pressure_level;  /* 1=normal, 2=warn, 4=critical, -1=unknown */
    int32_t thread_count;
    int32_t gpu_recovery_count;
    uint64_t sys_in_use_bytes;
    uint64_t sys_alloc_bytes;
    uint64_t alloc_pb_bytes;
    uint64_t rss_bytes;
    uint64_t phys_footprint_bytes;
    uint64_t wired_bytes;
    uint64_t cpu_user_ns;
    uint64_t cpu_sys_ns;
    uint64_t context_switches;
    uint64_t page_faults;
    uint64_t pageins;
} MSightTelemetrySampleV2;

/**
 * Extended unprivileged Apple Silicon GPU + System + Process telemetry sampler (v2).
 * Uses strictly public macOS APIs: IOAccelerator PerformanceStatistics, NSProcessInfo.thermalState,
 * sysctl kern.memorystatus_vm_pressure_level, proc_pidinfo(PROC_PIDTASKINFO), and proc_pid_rusage(RUSAGE_INFO_V6).
 */
int msight_sample_gpu_telemetry_v2(int target_pid, MSightTelemetrySampleV2 *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->ts_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    out->dev_util_pct = -1;
    out->ren_util_pct = -1;
    out->tiler_util_pct = -1;
    out->thermal_state = (int32_t)[[NSProcessInfo processInfo] thermalState];
    out->vm_pressure_level = -1;

    int vmPress = -1;
    size_t vmSz = sizeof(vmPress);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &vmPress, &vmSz, NULL, 0) == 0) {
        out->vm_pressure_level = (int32_t)vmPress;
    }

    if (target_pid > 0) {
        struct proc_taskinfo pti;
        if (proc_pidinfo(target_pid, PROC_PIDTASKINFO, 0, &pti, sizeof(pti)) == (int)sizeof(pti)) {
            out->rss_bytes = (uint64_t)pti.pti_resident_size;
            out->thread_count = (int32_t)pti.pti_threadnum;
            out->context_switches = (uint64_t)pti.pti_csw;
            out->page_faults = (uint64_t)pti.pti_faults;
        }
        struct rusage_info_v6 ru;
        if (proc_pid_rusage(target_pid, RUSAGE_INFO_V6, (rusage_info_t *)&ru) == 0) {
            out->phys_footprint_bytes = (uint64_t)ru.ri_phys_footprint;
            out->wired_bytes = (uint64_t)ru.ri_wired_size;
            out->cpu_user_ns = (uint64_t)ru.ri_user_time;
            out->cpu_sys_ns = (uint64_t)ru.ri_system_time;
            out->pageins = (uint64_t)ru.ri_pageins;
        }
    }

    @autoreleasepool {
        io_iterator_t iter = IO_OBJECT_NULL;
        CFMutableDictionaryRef match = IOServiceMatching("IOAccelerator");
        if (!match) return -1;
        kern_return_t kr = IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter);
        if (kr != KERN_SUCCESS || iter == IO_OBJECT_NULL) return -1;

        io_service_t svc = IO_OBJECT_NULL;
        int found = 0;
        while ((svc = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
            CFTypeRef statsRef = IORegistryEntryCreateCFProperty(
                svc, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
            IOObjectRelease(svc);
            if (!statsRef) continue;
            if (CFGetTypeID(statsRef) == CFDictionaryGetTypeID()) {
                NSDictionary *stats = (__bridge_transfer NSDictionary *)statsRef;
                int64_t devU = dict_int64(stats, @"Device Utilization %");
                int64_t renU = dict_int64(stats, @"Renderer Utilization %");
                int64_t tilU = dict_int64(stats, @"Tiler Utilization %");
                int64_t inUse = dict_int64(stats, @"In use system memory");
                int64_t alloc = dict_int64(stats, @"Alloc system memory");
                int64_t pbSz = dict_int64(stats, @"Allocated PB Size");
                int64_t recov = dict_int64(stats, @"recoveryCount");
                if (devU >= 0) out->dev_util_pct = (int32_t)devU;
                if (renU >= 0) out->ren_util_pct = (int32_t)renU;
                if (tilU >= 0) out->tiler_util_pct = (int32_t)tilU;
                if (inUse >= 0) out->sys_in_use_bytes = (uint64_t)inUse;
                if (alloc >= 0) out->sys_alloc_bytes = (uint64_t)alloc;
                if (pbSz >= 0) out->alloc_pb_bytes = (uint64_t)pbSz;
                if (recov >= 0) out->gpu_recovery_count = (int32_t)recov;
                found = 1;
                break;
            } else {
                CFRelease(statsRef);
            }
        }
        IOObjectRelease(iter);
        return found ? 0 : -1;
    }
}

/**
 * Backward-compatible v1 wrapper.
 */
int msight_sample_gpu_telemetry(int target_pid,
                                uint64_t *out_ts_ns,
                                int *out_dev_util,
                                int *out_ren_util,
                                int *out_tiler_util,
                                uint64_t *out_in_use_bytes,
                                uint64_t *out_alloc_bytes,
                                uint64_t *out_rss_bytes) {
    MSightTelemetrySampleV2 s;
    int rc = msight_sample_gpu_telemetry_v2(target_pid, &s);
    if (out_ts_ns) *out_ts_ns = s.ts_ns;
    if (out_dev_util) *out_dev_util = s.dev_util_pct;
    if (out_ren_util) *out_ren_util = s.ren_util_pct;
    if (out_tiler_util) *out_tiler_util = s.tiler_util_pct;
    if (out_in_use_bytes) *out_in_use_bytes = s.sys_in_use_bytes;
    if (out_alloc_bytes) *out_alloc_bytes = s.sys_alloc_bytes;
    if (out_rss_bytes) *out_rss_bytes = s.rss_bytes;
    return rc;
}
