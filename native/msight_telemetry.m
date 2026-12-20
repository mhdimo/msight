#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <libproc.h>
#include <stdint.h>
#include <time.h>

static int64_t dict_int64(NSDictionary *dict, NSString *key) {
    id val = dict[key];
    if ([val isKindOfClass:[NSNumber class]]) {
        return [(NSNumber *)val longLongValue];
    }
    return -1;
}

/**
 * Unprivileged Apple Silicon GPU hardware telemetry + target process RSS sampler.
 * Reads IOKit IOAccelerator PerformanceStatistics and libproc PROC_PIDTASKINFO.
 */
int msight_sample_gpu_telemetry(int target_pid,
                                uint64_t *out_ts_ns,
                                int *out_dev_util,
                                int *out_ren_util,
                                int *out_tiler_util,
                                uint64_t *out_in_use_bytes,
                                uint64_t *out_alloc_bytes,
                                uint64_t *out_rss_bytes) {
    if (out_ts_ns) *out_ts_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (out_dev_util) *out_dev_util = -1;
    if (out_ren_util) *out_ren_util = -1;
    if (out_tiler_util) *out_tiler_util = -1;
    if (out_in_use_bytes) *out_in_use_bytes = 0;
    if (out_alloc_bytes) *out_alloc_bytes = 0;
    if (out_rss_bytes) *out_rss_bytes = 0;

    if (target_pid > 0 && out_rss_bytes) {
        struct proc_taskinfo pti;
        int ret = proc_pidinfo(target_pid, PROC_PIDTASKINFO, 0, &pti, sizeof(pti));
        if (ret == (int)sizeof(pti)) {
            *out_rss_bytes = (uint64_t)pti.pti_resident_size;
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
                if (out_dev_util && devU >= 0) *out_dev_util = (int)devU;
                if (out_ren_util && renU >= 0) *out_ren_util = (int)renU;
                if (out_tiler_util && tilU >= 0) *out_tiler_util = (int)tilU;
                if (out_in_use_bytes && inUse >= 0) *out_in_use_bytes = (uint64_t)inUse;
                if (out_alloc_bytes && alloc >= 0) *out_alloc_bytes = (uint64_t)alloc;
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
