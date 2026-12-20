#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#import <execinfo.h>
#import <mach/mach.h>
#import <mach/mach_vm.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <os/lock.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "msight_api.h"

/* ============================================================================
 * Utilities, Timing & Native Backtrace
 * ============================================================================ */

static inline uint64_t now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint64_t current_tid(void) {
    uint64_t tid = 0;
    pthread_threadid_np(NULL, &tid);
    return tid;
}

static uint64_t process_rss_bytes(void) {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (uint64_t)info.resident_size;
    }
    return 0;
}

static void json_write_escaped(FILE *fp, const char *s) {
    if (!s) {
        fputs("null", fp);
        return;
    }
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        switch (c) {
            case '"':  fputs("\\\"", fp); break;
            case '\\': fputs("\\\\", fp); break;
            case '\b': fputs("\\b", fp); break;
            case '\f': fputs("\\f", fp); break;
            case '\n': fputs("\\n", fp); break;
            case '\r': fputs("\\r", fp); break;
            case '\t': fputs("\\t", fp); break;
            default:
                if (c < 0x20) {
                    fprintf(fp, "\\u%04x", c);
                } else {
                    fputc(c, fp);
                }
                break;
        }
    }
    fputc('"', fp);
}

static NSArray<NSString *> *capture_native_stack(int maxFrames) {
    void *addrs[32];
    int n = backtrace(addrs, maxFrames < 32 ? maxFrames : 32);
    NSMutableArray<NSString *> *frames = [NSMutableArray array];
    for (int i = 2; i < n; i++) {
        Dl_info dl;
        if (dladdr(addrs[i], &dl) && dl.dli_sname) {
            /* Skip internal libmsight frames */
            if (dl.dli_fname && strstr(dl.dli_fname, "libmsight.dylib")) continue;
            const char *img = dl.dli_fname ? strrchr(dl.dli_fname, '/') : NULL;
            img = img ? img + 1 : (dl.dli_fname ?: "?");
            [frames addObject:[NSString stringWithFormat:@"%s:%s", img, dl.dli_sname]];
            if ((int)frames.count >= 10) break;
        }
    }
    return frames;
}

/* ============================================================================
 * Global State & Trace Writer
 * ============================================================================ */

static os_unfair_lock g_write_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock g_swizzle_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock g_counter_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock g_gputrace_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock g_live_buf_lock = OS_UNFAIR_LOCK_INIT;

static FILE *g_trace_fp = NULL;
static char g_out_dir[1024] = {0};
static char g_control_file[1024] = {0};
static char g_process_tag[256] = {0};
static char g_gputrace_out[1024] = {0};

static atomic_bool g_initialized = false;
static atomic_bool g_capture_enabled = true;
static atomic_bool g_per_dispatch = false;
static atomic_bool g_track_buffers = true;
static atomic_bool g_native_stacks = false;
static atomic_bool g_wall_stacks = false;
static atomic_bool g_shutdown = false;
static atomic_bool g_in_forked_child = false;

static _Thread_local int tl_internal_depth = 0;

static atomic_uint_fast64_t g_next_queue_id = 1;
static atomic_uint_fast64_t g_next_cb_id = 1;
static atomic_uint_fast64_t g_next_enc_id = 1;
static atomic_uint_fast64_t g_next_buf_id = 1;
static atomic_uint_fast64_t g_next_sym_id = 1;
static atomic_uint_fast64_t g_next_ev_id = 1;
static atomic_uint_fast64_t g_next_fence_id = 1;
static atomic_uint_fast64_t g_next_pso_id = 1;
static atomic_uint_fast64_t g_next_res_set_id = 1;
static atomic_uint_fast64_t g_next_corr_id = 1;
static atomic_uint_fast64_t g_events_written = 0;
static atomic_int_fast64_t g_inflight_cbs = 0;
static atomic_uint_fast64_t g_cb_completed_count = 0;
static atomic_uint_fast64_t g_nat_dropped_samples = 0;
static atomic_uint_fast64_t g_counter_alloc_failures = 0;

static NSMutableDictionary<NSString *, NSNumber *> *g_sym_table = nil;
static NSMutableSet<NSNumber *> *g_src_emitted = nil;
static NSMutableSet<NSNumber *> *g_pso_emitted = nil;
static atomic_int_fast64_t g_live_buf_bytes = 0;
static atomic_int_fast64_t g_live_buf_count = 0;
static atomic_uint_fast64_t g_last_cb_gpu_end_ns = 0;
static atomic_uint_fast64_t g_last_mem_sample_ns = 0;
static atomic_bool g_resident_dumped = false;

typedef struct LiveBufEntry {
    uint64_t buf_id;
    uint64_t gpu_addr;
    uint64_t bytes;
    uint64_t alloc_ns;
    char mode[16];
    char kind[24];
    char label[64];
    bool emitted;
    struct LiveBufEntry *next;
} LiveBufEntry;

#define LIVE_BUF_BUCKETS 1024
static LiveBufEntry *g_live_buckets[LIVE_BUF_BUCKETS] = {0};

static void live_buf_insert(uint64_t buf_id, uint64_t gpu_addr, uint64_t bytes,
                            const char *mode, const char *kind, const char *label, bool emitted) {
    LiveBufEntry *e = (LiveBufEntry *)calloc(1, sizeof(LiveBufEntry));
    if (!e) return;
    e->buf_id = buf_id;
    e->gpu_addr = gpu_addr;
    e->bytes = bytes;
    e->alloc_ns = now_ns();
    snprintf(e->mode, sizeof(e->mode), "%s", mode ?: "shared");
    snprintf(e->kind, sizeof(e->kind), "%s", kind ?: "empty");
    if (label && label[0]) snprintf(e->label, sizeof(e->label), "%s", label);
    e->emitted = emitted;

    size_t b = (size_t)(buf_id % LIVE_BUF_BUCKETS);
    os_unfair_lock_lock(&g_live_buf_lock);
    e->next = g_live_buckets[b];
    g_live_buckets[b] = e;
    os_unfair_lock_unlock(&g_live_buf_lock);
}

static void live_buf_remove(uint64_t buf_id) {
    size_t b = (size_t)(buf_id % LIVE_BUF_BUCKETS);
    os_unfair_lock_lock(&g_live_buf_lock);
    LiveBufEntry **pp = &g_live_buckets[b];
    while (*pp) {
        if ((*pp)->buf_id == buf_id) {
            LiveBufEntry *dead = *pp;
            *pp = dead->next;
            free(dead);
            break;
        }
        pp = &(*pp)->next;
    }
    os_unfair_lock_unlock(&g_live_buf_lock);
}

static void live_buf_update_label(uint64_t buf_id, const char *label) {
    if (!buf_id || !label) return;
    size_t b = (size_t)(buf_id % LIVE_BUF_BUCKETS);
    os_unfair_lock_lock(&g_live_buf_lock);
    for (LiveBufEntry *e = g_live_buckets[b]; e; e = e->next) {
        if (e->buf_id == buf_id) {
            snprintf(e->label, sizeof(e->label), "%s", label);
            break;
        }
    }
    os_unfair_lock_unlock(&g_live_buf_lock);
}

typedef struct {
    bool found;
    uint64_t buf_id;
    uint64_t base_addr;
    uint64_t total_bytes;
    uint64_t offset;
    uint64_t remaining_bytes;
} AddrLookupResult;

/* Safe GPU virtual-address range lookup for Metal 4 MTL4ArgumentTable bindings.
 * Matches the smallest tracked allocation [gpu_addr, gpu_addr + bytes) containing `addr`
 * and reports offset + remaining_bytes rather than assuming addr == whole allocation. */
static AddrLookupResult live_buf_lookup_addr(uint64_t addr) {
    AddrLookupResult res;
    memset(&res, 0, sizeof(res));
    if (addr == 0) return res;
    os_unfair_lock_lock(&g_live_buf_lock);
    for (size_t b = 0; b < LIVE_BUF_BUCKETS; b++) {
        for (LiveBufEntry *e = g_live_buckets[b]; e; e = e->next) {
            if (e->gpu_addr == 0 || e->bytes == 0) continue;
            if (addr >= e->gpu_addr && (addr - e->gpu_addr) < e->bytes) {
                /* Prefer tighter sub-allocation (e.g., heap_buf over containing heap) */
                if (!res.found || e->bytes < res.total_bytes) {
                    res.found = true;
                    res.buf_id = e->buf_id;
                    res.base_addr = e->gpu_addr;
                    res.total_bytes = e->bytes;
                    res.offset = addr - e->gpu_addr;
                    res.remaining_bytes = e->bytes - res.offset;
                }
            }
        }
    }
    os_unfair_lock_unlock(&g_live_buf_lock);
    return res;
}

static void dump_preexisting_live_buffers(void);
static void start_native_stack_sampler(void);
static void start_wall_stack_sampler(void);
static void stop_wall_stack_sampler(void);
static void snapshot_causal_context(uint64_t *outCorrId, uint64_t *outParentCorrId,
                                    NSString *__strong *outRange, NSString *__strong *outReqId);

/* Programmatic Xcode .gputrace capture state */
static int g_gputrace_skip_cbs = 0;
static int g_gputrace_count_cbs = 2;
static int g_gputrace_seen_cbs = 0;
static int g_gputrace_state = 0; /* 0=idle/disabled, 1=armed, 2=capturing, 3=done */

static id<MTLDevice> g_primary_device = nil;
static int64_t g_gpu_to_cpu_offset_ns = 0;
static uint64_t g_gpu_ts_freq_hz = 0;
static uint64_t g_clk_cpu_anchor_ns = 0;
static uint64_t g_clk_gpu_anchor_tick = 0;
static atomic_uint_fast64_t g_last_clk_sample_ns = 0;
static os_unfair_lock g_clk_lock = OS_UNFAIR_LOCK_INIT;
static uint64_t g_last_ctrl_check_ns = 0;
static bool g_has_timestamp_counters = false;

static uint64_t query_device_timestamp_freq(id<MTLDevice> dev) {
    if (!dev) return 0;
    SEL selFreq = NSSelectorFromString(@"queryTimestampFrequency");
    if ([dev respondsToSelector:selFreq]) {
        uint64_t f = ((uint64_t(*)(id, SEL))(void *)objc_msgSend)(dev, selFreq);
        if (f > 0) return f;
    }
    return 0;
}

static uint64_t mtl3_gpu_ts_to_cpu_ns(uint64_t raw_gpu_ts) {
    if (raw_gpu_ts == 0 || raw_gpu_ts == MTLCounterErrorValue) return 0;
    os_unfair_lock_lock(&g_clk_lock);
    int64_t off = g_gpu_to_cpu_offset_ns;
    os_unfair_lock_unlock(&g_clk_lock);
    int64_t res = (int64_t)raw_gpu_ts + off;
    return res > 0 ? (uint64_t)res : 0;
}

static uint64_t mtl4_raw_tick_to_cpu_ns(uint64_t raw_tick) {
    if (raw_tick == 0 || raw_tick == MTLCounterErrorValue) return 0;
    os_unfair_lock_lock(&g_clk_lock);
    uint64_t freq = g_gpu_ts_freq_hz;
    int64_t off = g_gpu_to_cpu_offset_ns;
    os_unfair_lock_unlock(&g_clk_lock);

    if (freq > 0) {
        /* MTL4CounterHeap resolves raw hardware ticks at queryTimestampFrequency (e.g., 24 MHz on Apple Silicon).
         * Convert to nanoseconds first, then apply the GPU->CPU domain offset (0 on Apple Silicon unified clock). */
        __int128 ns = ((__int128)raw_tick * (__int128)1000000000LL) / (__int128)freq;
        __int128 res = ns + (__int128)off;
        return res > 0 ? (uint64_t)res : 0;
    }
    int64_t res = (int64_t)raw_tick + off;
    return res > 0 ? (uint64_t)res : 0;
}

static void maybe_emit_clock_anchor(id<MTLDevice> dev, bool force);

static id<MTLCounterSet> g_timestamp_counter_set = nil;
static id<MTLCounterSampleBuffer> g_active_sample_buf = nil;
static NSUInteger g_active_sample_cursor = 0;
static const NSUInteger kSampleChunkSize = 4096;

/* Metal 4 Counter Heap (MTL4CounterHeapTypeTimestamp) state */
static id g_mtl4_active_heap = nil;
static NSUInteger g_mtl4_heap_cursor = 0;
static bool g_has_mtl4_counter_heap = false;

/* Associated object keys */
static char kMSightQueueKey;
static char kMSightCBKey;
static char kMSightEncKey;
static char kMSightPSOKey;
static char kMSightBufWatcherKey;
static char kMSightLibSrcKey;
static char kMSightFnSrcKey;
static char kMSightFnConstHashKey;
static char kMSightEvIdKey;
static char kMSightFenceIdKey;
static char kMSightArgTableKey;
static char kMSightResSetIdKey;
static char kMSightResSetCountKey;

static void check_control_file_if_needed(void) {
    if (g_control_file[0] == '\0') return;
    uint64_t t = now_ns();
    if (t - g_last_ctrl_check_ns < 50000000ULL) return; /* 50 ms throttle */
    g_last_ctrl_check_ns = t;

    FILE *cf = fopen(g_control_file, "r");
    if (!cf) return;
    int ch = fgetc(cf);
    fclose(cf);
    if (ch == '1' || ch == 't' || ch == 'T') {
        atomic_store_explicit(&g_capture_enabled, true, memory_order_relaxed);
    } else if (ch == '0' || ch == 'f' || ch == 'F') {
        atomic_store_explicit(&g_capture_enabled, false, memory_order_relaxed);
    }
}

static inline bool is_capturing(void) {
    if (tl_internal_depth > 0) return false;
    if (atomic_load_explicit(&g_shutdown, memory_order_relaxed)) return false;
    if (g_control_file[0] != '\0') {
        check_control_file_if_needed();
    }
    bool en = atomic_load_explicit(&g_capture_enabled, memory_order_relaxed);
    if (en) {
        if (!atomic_load_explicit(&g_resident_dumped, memory_order_relaxed)) {
            if (!atomic_exchange(&g_resident_dumped, true)) {
                dump_preexisting_live_buffers();
            }
        }
        if (atomic_load_explicit(&g_native_stacks, memory_order_relaxed)) {
            start_native_stack_sampler();
        }
        if (atomic_load_explicit(&g_wall_stacks, memory_order_relaxed)) {
            start_wall_stack_sampler();
        }
    }
    return en;
}

static bool alloc_timestamp_pair(id<MTLDevice> dev,
                                 id<MTLCounterSampleBuffer> __strong *outBuf,
                                 NSUInteger *outStart,
                                 NSUInteger *outEnd) {
    if (!g_has_timestamp_counters || !g_timestamp_counter_set || !dev) return false;
    os_unfair_lock_lock(&g_counter_lock);
    if (!g_active_sample_buf || (g_active_sample_cursor + 2 > kSampleChunkSize)) {
        tl_internal_depth++;
        MTLCounterSampleBufferDescriptor *desc = [MTLCounterSampleBufferDescriptor new];
        desc.counterSet = g_timestamp_counter_set;
        desc.sampleCount = kSampleChunkSize;
        desc.storageMode = MTLStorageModeShared;
        NSError *err = nil;
        g_active_sample_buf = [dev newCounterSampleBufferWithDescriptor:desc error:&err];
        g_active_sample_cursor = 0;
        tl_internal_depth--;
        if (!g_active_sample_buf) {
            atomic_fetch_add_explicit(&g_counter_alloc_failures, 1, memory_order_relaxed);
            os_unfair_lock_unlock(&g_counter_lock);
            return false;
        }
    }
    *outBuf = g_active_sample_buf;
    *outStart = g_active_sample_cursor;
    *outEnd = g_active_sample_cursor + 1;
    g_active_sample_cursor += 2;
    os_unfair_lock_unlock(&g_counter_lock);
    return true;
}

static bool alloc_mtl4_timestamp_pair(id<MTLDevice> dev,
                                      id __strong *outHeap,
                                      NSUInteger *outStart,
                                      NSUInteger *outEnd) {
    if (!g_has_mtl4_counter_heap || !dev) return false;
    os_unfair_lock_lock(&g_counter_lock);
    if (!g_mtl4_active_heap || (g_mtl4_heap_cursor + 2 > kSampleChunkSize)) {
        Class descCls = NSClassFromString(@"MTL4CounterHeapDescriptor");
        SEL selNewHeap = NSSelectorFromString(@"newCounterHeapWithDescriptor:error:");
        if (!descCls || ![dev respondsToSelector:selNewHeap]) {
            os_unfair_lock_unlock(&g_counter_lock);
            return false;
        }
        tl_internal_depth++;
        id desc = [descCls new];
        /* MTL4CounterHeapTypeTimestamp == 1 */
        ((void(*)(id, SEL, NSInteger))(void *)objc_msgSend)(desc, NSSelectorFromString(@"setType:"), 1);
        ((void(*)(id, SEL, NSUInteger))(void *)objc_msgSend)(desc, NSSelectorFromString(@"setCount:"), kSampleChunkSize);
        NSError *err = nil;
        g_mtl4_active_heap = ((id(*)(id, SEL, id, NSError **))(void *)objc_msgSend)(dev, selNewHeap, desc, &err);
        g_mtl4_heap_cursor = 0;
        tl_internal_depth--;
        if (!g_mtl4_active_heap) {
            atomic_fetch_add_explicit(&g_counter_alloc_failures, 1, memory_order_relaxed);
            os_unfair_lock_unlock(&g_counter_lock);
            return false;
        }
    }
    *outHeap = g_mtl4_active_heap;
    *outStart = g_mtl4_heap_cursor;
    *outEnd = g_mtl4_heap_cursor + 1;
    g_mtl4_heap_cursor += 2;
    os_unfair_lock_unlock(&g_counter_lock);
    return true;
}

static void ensure_trace_file_locked(void) {
    if (g_trace_fp) return;
    if (g_out_dir[0] == '\0') return;
    mkdir(g_out_dir, 0755);
    char path[1280];
    snprintf(path, sizeof(path), "%s/pid_%d.jsonl", g_out_dir, (int)getpid());
    g_trace_fp = fopen(path, "a");
    if (g_trace_fp) {
        setvbuf(g_trace_fp, NULL, _IOFBF, 256 * 1024);
    }
}

static void write_raw_line(const char *line) {
    if (!line || atomic_load_explicit(&g_shutdown, memory_order_relaxed)) return;
    os_unfair_lock_lock(&g_write_lock);
    ensure_trace_file_locked();
    if (g_trace_fp) {
        fputs(line, g_trace_fp);
        fputc('\n', g_trace_fp);
        uint64_t n = atomic_fetch_add_explicit(&g_events_written, 1, memory_order_relaxed) + 1;
        if ((n & 0xFF) == 0) {
            fflush(g_trace_fp);
        }
    }
    os_unfair_lock_unlock(&g_write_lock);
}

static void dump_preexisting_live_buffers(void) {
    if (!atomic_load_explicit(&g_track_buffers, memory_order_relaxed)) return;
    uint64_t snapTs = now_ns();
    uint64_t devAlloc = g_primary_device ? (uint64_t)g_primary_device.currentAllocatedSize : 0;
    int pid = (int)getpid();

    os_unfair_lock_lock(&g_live_buf_lock);
    os_unfair_lock_lock(&g_write_lock);
    ensure_trace_file_locked();
    if (g_trace_fp) {
        for (size_t b = 0; b < LIVE_BUF_BUCKETS; b++) {
            for (LiveBufEntry *e = g_live_buckets[b]; e; e = e->next) {
                if (e->emitted) continue;
                e->emitted = true;
                fprintf(g_trace_fp,
                        "{\"t\":\"alloc\",\"pid\":%d,\"tid\":0,\"buf_id\":%llu,\"gpu_addr\":%llu,"
                        "\"ts_ns\":%llu,\"bytes\":%llu,\"mode\":\"%s\",\"kind\":\"%s\","
                        "\"preexisting\":true,\"dev_alloc_bytes\":%llu,\"label\":",
                        pid, e->buf_id, e->gpu_addr, snapTs, e->bytes, e->mode, e->kind, devAlloc);
                json_write_escaped(g_trace_fp, e->label[0] ? e->label : NULL);
                fputs("}\n", g_trace_fp);
            }
        }
        fflush(g_trace_fp);
    }
    os_unfair_lock_unlock(&g_write_lock);
    os_unfair_lock_unlock(&g_live_buf_lock);
}

static void maybe_emit_clock_anchor(id<MTLDevice> dev, bool force) {
    id<MTLDevice> d = dev ?: g_primary_device;
    if (!d || atomic_load_explicit(&g_in_forked_child, memory_order_relaxed)) return;
    uint64_t t = now_ns();
    uint64_t prev = atomic_load_explicit(&g_last_clk_sample_ns, memory_order_relaxed);
    if (!force && (t - prev < 500000000ULL)) return; /* 500 ms throttle */
    if (!force && !atomic_compare_exchange_strong(&g_last_clk_sample_ns, &prev, t)) return;
    if (force) atomic_store_explicit(&g_last_clk_sample_ns, t, memory_order_relaxed);

    MTLTimestamp cpuTs = 0, gpuTs = 0;
    [d sampleTimestamps:&cpuTs gpuTimestamp:&gpuTs];
    if (cpuTs == 0 || gpuTs == 0) return;

    os_unfair_lock_lock(&g_clk_lock);
    uint64_t freq = g_gpu_ts_freq_hz;
    if (freq == 0) {
        freq = query_device_timestamp_freq(d);
        if (freq > 0) g_gpu_ts_freq_hz = freq;
    }
    g_clk_cpu_anchor_ns = (uint64_t)cpuTs;
    g_clk_gpu_anchor_tick = (uint64_t)gpuTs;
    g_gpu_to_cpu_offset_ns = (int64_t)cpuTs - (int64_t)gpuTs;
    os_unfair_lock_unlock(&g_clk_lock);

    char buf[256];
    snprintf(buf, sizeof(buf),
             "{\"t\":\"clk\",\"pid\":%d,\"cpu_ns\":%llu,\"gpu_tick\":%llu,\"freq_hz\":%llu}",
             (int)getpid(), (unsigned long long)cpuTs, (unsigned long long)gpuTs, (unsigned long long)freq);
    write_raw_line(buf);
}

static void maybe_emit_mem_snapshot(id<MTLDevice> dev, bool force) {
    if (!is_capturing()) return;
    uint64_t t = now_ns();
    uint64_t prev = atomic_load_explicit(&g_last_mem_sample_ns, memory_order_relaxed);
    if (!force && (t - prev < 5000000ULL)) return; /* 5 ms throttle */
    atomic_store_explicit(&g_last_mem_sample_ns, t, memory_order_relaxed);

    id<MTLDevice> d = dev ?: g_primary_device;
    uint64_t devAlloc = d ? (uint64_t)d.currentAllocatedSize : 0;
    int64_t liveBytes = atomic_load_explicit(&g_live_buf_bytes, memory_order_relaxed);
    int64_t liveCnt = atomic_load_explicit(&g_live_buf_count, memory_order_relaxed);
    uint64_t rss = process_rss_bytes();

    char buf[256];
    snprintf(buf, sizeof(buf),
             "{\"t\":\"mem\",\"pid\":%d,\"ts_ns\":%llu,\"dev_alloc_bytes\":%llu,"
             "\"live_buf_bytes\":%lld,\"live_buf_count\":%lld,\"rss_bytes\":%llu}",
             (int)getpid(), t, devAlloc,
             (long long)(liveBytes > 0 ? liveBytes : 0),
             (long long)(liveCnt > 0 ? liveCnt : 0),
             rss);
    write_raw_line(buf);
}

/* ============================================================================
 * Programmatic Xcode .gputrace Capture (MTLCaptureManager)
 * ============================================================================ */

static void gputrace_before_cb_create(id<MTLDevice> dev) {
    if (g_gputrace_state != 1) return;
    if (!is_capturing()) return;

    os_unfair_lock_lock(&g_gputrace_lock);
    if (g_gputrace_state == 1) {
        if (g_gputrace_seen_cbs >= g_gputrace_skip_cbs) {
            MTLCaptureManager *mgr = [MTLCaptureManager sharedCaptureManager];
            if ([mgr supportsDestination:MTLCaptureDestinationGPUTraceDocument] && !mgr.isCapturing) {
                MTLCaptureDescriptor *cd = [MTLCaptureDescriptor new];
                cd.captureObject = dev ?: g_primary_device;
                cd.destination = MTLCaptureDestinationGPUTraceDocument;
                cd.outputURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:g_gputrace_out]];
                NSError *err = nil;
                tl_internal_depth++;
                BOOL ok = [mgr startCaptureWithDescriptor:cd error:&err];
                tl_internal_depth--;
                if (ok) {
                    g_gputrace_state = 2;
                    g_gputrace_seen_cbs = 0;
                    os_unfair_lock_unlock(&g_gputrace_lock);
                    msight_mark("gputrace_start", g_gputrace_out);
                    fprintf(stderr, "[msight] Started Xcode .gputrace capture -> %s\n", g_gputrace_out);
                    return;
                } else {
                    g_gputrace_state = 3;
                    fprintf(stderr, "[msight] Warning: MTLCaptureManager failed: %s\n",
                            err ? err.localizedDescription.UTF8String : "unknown (is METAL_CAPTURE_ENABLED=1?)");
                }
            } else {
                g_gputrace_state = 3;
                fprintf(stderr, "[msight] Warning: MTLCaptureDestinationGPUTraceDocument unsupported (set METAL_CAPTURE_ENABLED=1)\n");
            }
        } else {
            g_gputrace_seen_cbs++;
        }
    }
    os_unfair_lock_unlock(&g_gputrace_lock);
}

static void gputrace_after_cb_commit(void) {
    if (g_gputrace_state != 2) return;
    os_unfair_lock_lock(&g_gputrace_lock);
    if (g_gputrace_state == 2) {
        g_gputrace_seen_cbs++;
        if (g_gputrace_seen_cbs >= g_gputrace_count_cbs) {
            MTLCaptureManager *mgr = [MTLCaptureManager sharedCaptureManager];
            if (mgr.isCapturing) {
                tl_internal_depth++;
                [mgr stopCapture];
                tl_internal_depth--;
            }
            g_gputrace_state = 3;
            os_unfair_lock_unlock(&g_gputrace_lock);
            msight_mark("gputrace_end", g_gputrace_out);
            fprintf(stderr, "[msight] Saved Xcode .gputrace (%d CBs) -> %s\n",
                    g_gputrace_count_cbs, g_gputrace_out);
            return;
        }
    }
    os_unfair_lock_unlock(&g_gputrace_lock);
}

/* ============================================================================
 * Metadata Records & Buffer Lifecycle Watcher
 * ============================================================================ */

@interface MSightBufWatcher : NSObject
@property (nonatomic, assign) uint64_t bufId;
@property (nonatomic, assign) uint64_t bytes;
@end

@implementation MSightBufWatcher
- (void)dealloc {
    live_buf_remove(_bufId);
    atomic_fetch_sub_explicit(&g_live_buf_bytes, (int64_t)_bytes, memory_order_relaxed);
    atomic_fetch_sub_explicit(&g_live_buf_count, 1, memory_order_relaxed);
    if (atomic_load_explicit(&g_track_buffers, memory_order_relaxed) && is_capturing()) {
        uint64_t devAlloc = g_primary_device ? (uint64_t)g_primary_device.currentAllocatedSize : 0;
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "{\"t\":\"free\",\"pid\":%d,\"buf_id\":%llu,\"ts_ns\":%llu,\"bytes\":%llu,\"dev_alloc_bytes\":%llu}",
                 (int)getpid(), _bufId, now_ns(), _bytes, devAlloc);
        write_raw_line(buf);
    }
}
@end

@interface MSightPSOInfo : NSObject
@property (nonatomic, assign) uint64_t psoId;
@property (nonatomic, copy) NSString *name;
@property (nonatomic, copy) NSString *label;
@property (nonatomic, copy) NSString *configSig;
@property (nonatomic, assign) uint64_t fnConstHash;
@property (nonatomic, assign) NSUInteger maxThreadsPerTG;
@property (nonatomic, assign) NSUInteger simdWidth;
@property (nonatomic, assign) NSUInteger staticTGMem;
@property (nonatomic, assign) NSUInteger reqTGW, reqTGH, reqTGD;
@property (nonatomic, assign) NSUInteger persistentTGHint;
@property (nonatomic, assign) NSUInteger argCount;
@property (nonatomic, copy) NSString *shaderSource;
@property (nonatomic, copy) NSString *reflectionJSON;
@end
@implementation MSightPSOInfo @end

@interface MSightArgTableState : NSObject {
@public
    uint64_t _bufAddrs[32];
    BOOL _bufBound[32];
    BOOL _resBound[32];
    BOOL _texBound[128];
    BOOL _samplerBound[16];
}
@property (nonatomic, assign) NSUInteger maxBufs;
@property (nonatomic, assign) NSUInteger maxTexs;
@property (nonatomic, assign) NSUInteger maxSamplers;
@end
@implementation MSightArgTableState @end

@interface MSightEventOp : NSObject
@property (nonatomic, copy) NSString *op; /* "signal" or "wait" */
@property (nonatomic, assign) uint64_t evId;
@property (nonatomic, assign) uint64_t value;
@property (nonatomic, assign) uint64_t tsNs;
@end
@implementation MSightEventOp @end

@interface MSightFenceOp : NSObject
@property (nonatomic, copy) NSString *op; /* "update" or "wait" */
@property (nonatomic, assign) uint64_t fenceId;
@end
@implementation MSightFenceOp @end

@interface MSightDispatchRec : NSObject
@property (nonatomic, copy) NSString *kernelName;
@property (nonatomic, copy) NSString *configSig;
@property (nonatomic, assign) uint64_t psoId;
@property (nonatomic, assign) uint64_t fnConstHash;
@property (nonatomic, assign) NSUInteger persistentTGHint;
@property (nonatomic, assign) NSUInteger gx, gy, gz;
@property (nonatomic, assign) NSUInteger tx, ty, tz;
@property (nonatomic, assign) NSUInteger totalThreads;
@property (nonatomic, assign) NSUInteger simdWidth;
@property (nonatomic, assign) NSUInteger maxThreadsPerTG;
@property (nonatomic, assign) NSUInteger tgMemBytes;
@property (nonatomic, assign) NSUInteger boundBufCount;
@property (nonatomic, assign) NSUInteger boundTexCount;
@property (nonatomic, assign) NSUInteger boundSamplerCount;
@property (nonatomic, assign) NSUInteger argCount;
@property (nonatomic, assign) uint64_t boundBytes;
@property (nonatomic, assign) NSUInteger untrackedAddrCount;
@property (nonatomic, assign) BOOL byThreads;
@property (nonatomic, assign) BOOL indirect;
@property (nonatomic, assign) BOOL isICB;
@property (nonatomic, assign) NSUInteger icbLoc;
@property (nonatomic, assign) NSUInteger icbLen;
@property (nonatomic, copy) NSString *shaderSource;
@property (nonatomic, copy) NSString *reflectionJSON;
@property (nonatomic, strong) id<MTLBuffer> indirectBuf;
@property (nonatomic, assign) NSUInteger indirectOffset;
@end
@implementation MSightDispatchRec @end

@interface MSightBlitRec : NSObject
@property (nonatomic, copy) NSString *op;
@property (nonatomic, assign) uint64_t bytes;
@end
@implementation MSightBlitRec @end

@interface MSightEncoderRec : NSObject {
@public
    uint64_t _bufSizes[32];
    BOOL _bufBound[32];
    NSUInteger _tgMemByIdx[32];
    BOOL _texBound[32];
    BOOL _samplerBound[16];
}
@property (nonatomic, assign) uint64_t encId;
@property (nonatomic, assign) uint64_t cbId;
@property (nonatomic, copy) NSString *kind; /* "compute", "blit", "mtl4_compute", "mtl4_ml" */
@property (nonatomic, copy) NSString *label;
@property (nonatomic, assign) NSUInteger dispatchType;
@property (nonatomic, assign) BOOL splitMode;
@property (nonatomic, copy) NSString *perturbation;
@property (nonatomic, assign) uint64_t cpuStartNs;
@property (nonatomic, assign) uint64_t cpuEndNs;
@property (nonatomic, strong) id<MTLCounterSampleBuffer> sampleBuffer;
@property (nonatomic, strong) id mtl4CounterHeap;
@property (nonatomic, assign) NSUInteger startSampleIdx;
@property (nonatomic, assign) NSUInteger endSampleIdx;
@property (nonatomic, assign) BOOL hasCounterSamples;
@property (nonatomic, strong) NSMutableArray<MSightDispatchRec *> *dispatches;
@property (nonatomic, strong) NSMutableArray<MSightBlitRec *> *blits;
@property (nonatomic, strong) NSMutableArray<MSightFenceOp *> *fenceOps;
@property (nonatomic, strong) MSightPSOInfo *currentPSO;
@property (nonatomic, strong) MSightArgTableState *currentArgTable;
@property (nonatomic, copy) NSString *mlPipelineName;
@property (nonatomic, assign) uint64_t mlIntermediatesBytes;
@end

@implementation MSightEncoderRec
- (instancetype)init {
    self = [super init];
    if (self) {
        _dispatches = [NSMutableArray array];
        _blits = [NSMutableArray array];
        _fenceOps = [NSMutableArray array];
    }
    return self;
}
- (NSUInteger)totalBoundBufCount {
    NSUInteger c = 0;
    for (int i = 0; i < 32; i++) if (_bufBound[i]) c++;
    return c;
}
- (uint64_t)totalBoundBytes {
    uint64_t b = 0;
    for (int i = 0; i < 32; i++) if (_bufBound[i]) b += _bufSizes[i];
    return b;
}
- (NSUInteger)totalTGMemBytes {
    NSUInteger s = 0;
    for (int i = 0; i < 32; i++) s += _tgMemByIdx[i];
    return s;
}
- (NSUInteger)totalBoundTexCount {
    NSUInteger c = 0;
    for (int i = 0; i < 32; i++) if (_texBound[i]) c++;
    return c;
}
- (NSUInteger)totalBoundSamplerCount {
    NSUInteger c = 0;
    for (int i = 0; i < 16; i++) if (_samplerBound[i]) c++;
    return c;
}
@end

@interface MSightCBRec : NSObject
@property (nonatomic, assign) uint64_t cbId;
@property (nonatomic, assign) uint64_t queueId;
@property (nonatomic, assign) uint64_t tid;
@property (nonatomic, copy) NSString *label;
@property (nonatomic, assign) BOOL isMetal4;
@property (nonatomic, assign) uint64_t createdNs;
@property (nonatomic, assign) uint64_t commitNs;
@property (nonatomic, assign) uint64_t scheduledNs;
@property (nonatomic, assign) uint64_t waitStartNs;
@property (nonatomic, assign) uint64_t waitEndNs;
@property (nonatomic, copy) NSString *waitKind;
@property (nonatomic, copy) NSString *cbError;
@property (nonatomic, assign) NSUInteger logCount;
@property (nonatomic, assign) BOOL completedHandlerInstalled;
@property (nonatomic, assign) BOOL captured;
@property (nonatomic, assign) int64_t inflightAtCommit;
@property (nonatomic, copy) NSString *timingScope;
@property (nonatomic, assign) uint64_t batchGpuStartNs;
@property (nonatomic, assign) uint64_t batchGpuEndNs;
@property (nonatomic, assign) NSUInteger batchCbCount;
@property (nonatomic, assign) uint64_t corrId;
@property (nonatomic, assign) uint64_t parentCorrId;
@property (nonatomic, copy) NSString *activeRange;
@property (nonatomic, copy) NSString *reqId;
@property (nonatomic, strong) NSArray<NSString *> *nativeStack;
@property (nonatomic, strong) NSMutableArray<MSightEncoderRec *> *encoders;
@property (nonatomic, strong) NSMutableArray<MSightEventOp *> *eventOps;
@property (nonatomic, strong) NSMutableArray *retainedFences;
@end

@implementation MSightCBRec
- (instancetype)init {
    self = [super init];
    if (self) {
        _encoders = [NSMutableArray array];
        _eventOps = [NSMutableArray array];
        _retainedFences = [NSMutableArray array];
    }
    return self;
}
@end

/* ============================================================================
 * Dynamic Swizzle Table Infrastructure
 * ============================================================================ */

typedef struct {
    Class cls;
    IMP orig_imp;
} SwizzleEntry;

#define MAX_SWIZZLE_CLASSES 32

typedef struct {
    SwizzleEntry entries[MAX_SWIZZLE_CLASSES];
    int count;
} MethodTable;

static IMP table_get(MethodTable *tbl, Class cls) {
    Class c = cls;
    while (c) {
        for (int i = 0; i < tbl->count; i++) {
            if (tbl->entries[i].cls == c) return tbl->entries[i].orig_imp;
        }
        c = class_getSuperclass(c);
    }
    return tbl->count > 0 ? tbl->entries[0].orig_imp : NULL;
}

static bool table_has_exact(MethodTable *tbl, Class cls) {
    for (int i = 0; i < tbl->count; i++) {
        if (tbl->entries[i].cls == cls) return true;
    }
    return false;
}

static void swizzle_method(Class cls, SEL sel, IMP replacement, MethodTable *tbl) {
    if (!cls) return;
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return;

    Class definingCls = cls;
    while (class_getSuperclass(definingCls)) {
        Method superM = class_getInstanceMethod(class_getSuperclass(definingCls), sel);
        if (superM != m) break;
        definingCls = class_getSuperclass(definingCls);
    }

    if (table_has_exact(tbl, definingCls)) return;
    if (tbl->count >= MAX_SWIZZLE_CLASSES) return;

    IMP orig = method_setImplementation(m, replacement);
    if (orig == replacement) return;
    tbl->entries[tbl->count].cls = definingCls;
    tbl->entries[tbl->count].orig_imp = orig;
    tbl->count++;
}

/* Metal 3 Method Tables */
static MethodTable tbl_dev_newQueue;
static MethodTable tbl_dev_newQueueMax;
static MethodTable tbl_dev_newPSO_fn_err;
static MethodTable tbl_dev_newPSO_fn_opt_refl_err;
static MethodTable tbl_dev_newPSO_desc_opt_refl_err;
static MethodTable tbl_dev_newPSO_fn_ch;
static MethodTable tbl_dev_newPSO_fn_opt_ch;
static MethodTable tbl_dev_newPSO_desc_opt_ch;
static MethodTable tbl_dev_newBuf_len;
static MethodTable tbl_dev_newBuf_bytes;
static MethodTable tbl_dev_newBuf_nocopy;
static MethodTable tbl_dev_newTex_desc;
static MethodTable tbl_dev_newTex_iosurf;
static MethodTable tbl_dev_newHeap;
static MethodTable tbl_dev_newAccelSize;
static MethodTable tbl_dev_newAccelDesc;
static MethodTable tbl_dev_newLibSrc;
static MethodTable tbl_dev_newLibSrcCH;
static MethodTable tbl_dev_newSharedEv;
static MethodTable tbl_dev_newResSet;
static MethodTable tbl_buf_setLabel;
static MethodTable tbl_resSet_addAlloc;
static MethodTable tbl_resSet_addAllocs;
static MethodTable tbl_resSet_commit;
static MethodTable tbl_sharedEv_setSigVal;
static MethodTable tbl_sharedEv_notify;
static MethodTable tbl_lib_newFn;
static MethodTable tbl_lib_newFnConst;

static MethodTable tbl_q_cb;
static MethodTable tbl_q_cbUnretained;
static MethodTable tbl_q_cbDesc;

static MethodTable tbl_cb_computeEnc;
static MethodTable tbl_cb_computeEncDisp;
static MethodTable tbl_cb_computeEncDesc;
static MethodTable tbl_cb_blitEnc;
static MethodTable tbl_cb_blitEncDesc;
static MethodTable tbl_cb_commit;
static MethodTable tbl_cb_waitCompleted;
static MethodTable tbl_cb_waitScheduled;
static MethodTable tbl_cb_signalEv;
static MethodTable tbl_cb_waitEv;

static MethodTable tbl_enc_setPSO;
static MethodTable tbl_enc_setBuf;
static MethodTable tbl_enc_setBufs;
static MethodTable tbl_enc_setBytes;
static MethodTable tbl_enc_setTGMem;
static MethodTable tbl_enc_setTex;
static MethodTable tbl_enc_setTexs;
static MethodTable tbl_enc_setSampler;
static MethodTable tbl_enc_updateFence;
static MethodTable tbl_enc_waitFence;
static MethodTable tbl_enc_dispatchTG;
static MethodTable tbl_enc_dispatchT;
static MethodTable tbl_enc_dispatchIndirect;
static MethodTable tbl_enc_execICB;
static MethodTable tbl_enc_endEncoding;

static MethodTable tbl_heap_newBuf;
static MethodTable tbl_heap_newBufOff;
static MethodTable tbl_heap_newTex;

static MethodTable tbl_blit_copyBuf;
static MethodTable tbl_blit_fillBuf;
static MethodTable tbl_blit_endEncoding;

/* Metal 4 (MTL4*) Method Tables */
static MethodTable tbl_dev_newMTL4Queue;
static MethodTable tbl_dev_newMTL4QueueDesc;
static MethodTable tbl_dev_newMTL4CB;
static MethodTable tbl_dev_newMTL4ArgTable;
static MethodTable tbl_dev_newMTL4Compiler;
static MethodTable tbl_mtl4q_commit;
static MethodTable tbl_mtl4q_commitOpts;
static MethodTable tbl_mtl4q_waitEv;
static MethodTable tbl_mtl4q_signalEv;
static MethodTable tbl_mtl4cb_begin;
static MethodTable tbl_mtl4cb_beginOpts;
static MethodTable tbl_mtl4cb_end;
static MethodTable tbl_mtl4cb_computeEnc;
static MethodTable tbl_mtl4cb_mlEnc;
static MethodTable tbl_mtl4enc_setPSO;
static MethodTable tbl_mtl4enc_setArgTable;
static MethodTable tbl_mtl4enc_setTGMem;
static MethodTable tbl_mtl4enc_dispatchTG;
static MethodTable tbl_mtl4enc_dispatchT;
static MethodTable tbl_mtl4enc_dispatchIndTG;
static MethodTable tbl_mtl4enc_dispatchIndT;
static MethodTable tbl_mtl4enc_execICB;
static MethodTable tbl_mtl4enc_execICBInd;
static MethodTable tbl_mtl4enc_copyBuf;
static MethodTable tbl_mtl4enc_fillBuf;
static MethodTable tbl_mtl4enc_end;
static MethodTable tbl_mtl4at_setAddr;
static MethodTable tbl_mtl4at_setAddrStride;
static MethodTable tbl_mtl4at_setRes;
static MethodTable tbl_mtl4at_setTex;
static MethodTable tbl_mtl4at_setSampler;
static MethodTable tbl_mtl4comp_newPSO;
static MethodTable tbl_mtl4comp_newPSODyn;
static MethodTable tbl_mtl4ml_setPSO;
static MethodTable tbl_mtl4ml_setArgTable;
static MethodTable tbl_mtl4ml_dispatch;
static MethodTable tbl_mtl4ml_end;

static void hook_device_class(Class cls);
static void hook_queue_class(Class cls);
static void hook_cb_class(Class cls);
static void hook_compute_enc_class(Class cls);
static void hook_blit_enc_class(Class cls);
static void hook_heap_class(Class cls);
static void hook_library_class(Class cls);
static void hook_buffer_class(Class cls);
static void hook_residency_set_class(Class cls);
static void hook_shared_event_class(Class cls);
static void hook_mtl4_queue_class(Class cls);
static void hook_mtl4_cb_class(Class cls);
static void hook_mtl4_compute_enc_class(Class cls);
static void hook_mtl4_arg_table_class(Class cls);
static void hook_mtl4_compiler_class(Class cls);
static void hook_mtl4_ml_enc_class(Class cls);

/* ============================================================================
 * Trace Serialization (Completed Metal 3 & Metal 4 Command Buffers)
 * ============================================================================ */

/* Intern deterministic pipeline/kernel identity under g_write_lock;
 * emits {"t":"sym"}, optional {"t":"src"}, and optional {"t":"pso"} once per unique pipeline config.
 * Distinct function constants or pipeline constraints (max_tg, static_tg_mem) get separate symbol IDs. */
static uint64_t intern_kernel_symbol_locked(MSightDispatchRec *d) {
    NSString *name = d ? d.kernelName : nil;
    NSString *shaderSource = d ? d.shaderSource : nil;
    NSString *reflJSON = d ? d.reflectionJSON : nil;
    NSString *baseName = (name && name.length > 0) ? name : @"unknown";
    NSString *key = (d && d.configSig && d.configSig.length > 0) ? d.configSig : baseName;
    if (!g_sym_table) {
        g_sym_table = [NSMutableDictionary dictionary];
    }
    if (!g_src_emitted) {
        g_src_emitted = [NSMutableSet set];
    }
    if (!g_pso_emitted) {
        g_pso_emitted = [NSMutableSet set];
    }
    NSNumber *existing = g_sym_table[key];
    uint64_t sid = 0;
    if (existing) {
        sid = existing.unsignedLongLongValue;
    } else {
        sid = atomic_fetch_add_explicit(&g_next_sym_id, 1, memory_order_relaxed);
        g_sym_table[key] = @(sid);
        if (g_trace_fp) {
            fprintf(g_trace_fp, "{\"t\":\"sym\",\"pid\":%d,\"id\":%llu,\"k\":", (int)getpid(), sid);
            json_write_escaped(g_trace_fp, baseName.UTF8String);
            if (d && d.configSig && d.configSig.length > 0) {
                fputs(",\"cfg\":", g_trace_fp);
                json_write_escaped(g_trace_fp, d.configSig.UTF8String);
            }
            if (d && d.fnConstHash != 0) {
                fprintf(g_trace_fp, ",\"fn_const_hash\":\"%016llx\"", (unsigned long long)d.fnConstHash);
            }
            fputs("}\n", g_trace_fp);
        }
    }
    if (shaderSource && shaderSource.length > 0 && g_trace_fp && ![g_src_emitted containsObject:@(sid)]) {
        [g_src_emitted addObject:@(sid)];
        NSString *clipped = shaderSource.length > 16384 ? [shaderSource substringToIndex:16384] : shaderSource;
        fprintf(g_trace_fp, "{\"t\":\"src\",\"pid\":%d,\"id\":%llu,\"code\":", (int)getpid(), sid);
        json_write_escaped(g_trace_fp, clipped.UTF8String);
        fputs("}\n", g_trace_fp);
    }
    if (g_trace_fp && ![g_pso_emitted containsObject:@(sid)] && (reflJSON.length > 0 || (d && d.persistentTGHint > 0))) {
        [g_pso_emitted addObject:@(sid)];
        fprintf(g_trace_fp,
                "{\"t\":\"pso\",\"pid\":%d,\"id\":%llu,\"max_tg\":%lu,\"simd\":%lu,\"static_tg_mem\":%lu,"
                "\"persistent_tg_hint\":%lu,\"bindings\":%s}\n",
                (int)getpid(), sid,
                (unsigned long)d.maxThreadsPerTG,
                (unsigned long)d.simdWidth,
                (unsigned long)d.tgMemBytes,
                (unsigned long)d.persistentTGHint,
                (reflJSON && reflJSON.length > 0) ? reflJSON.UTF8String : "[]");
    }
    return sid;
}

static void emit_completed_cb_values(MSightCBRec *rec,
                                     NSString *cbLabel,
                                     uint64_t gpuStart,
                                     uint64_t gpuEnd,
                                     uint64_t kStart,
                                     uint64_t kEnd,
                                     NSUInteger status,
                                     id<MTLDevice> dev) {
    if (!rec || !rec.captured) return;
    if (atomic_load_explicit(&g_shutdown, memory_order_relaxed)) return;

    /* Note: MTLCommandBuffer.GPUStartTime / GPUEndTime and MTL4CommitFeedback.GPUStartTime / GPUEndTime
     * are CFTimeInterval values already in the host monotonic uptime clock domain (CLOCK_UPTIME_RAW).
     * Do NOT add g_gpu_to_cpu_offset_ns to them! Only raw GPU counter ticks require tick->CPU conversion. */
    if (gpuEnd < gpuStart) {
        gpuEnd = gpuStart;
    }

    NSUInteger nEncs = rec.encoders.count;
    uint64_t stackEncS[64], stackEncE[64], stackTickS[64], stackTickE[64];
    uint8_t stackTickDom[64];
    uint64_t *encGpuStarts = (nEncs <= 64) ? stackEncS : (uint64_t *)calloc(nEncs, sizeof(uint64_t));
    uint64_t *encGpuEnds   = (nEncs <= 64) ? stackEncE : (uint64_t *)calloc(nEncs, sizeof(uint64_t));
    uint64_t *encTickStarts = (nEncs <= 64) ? stackTickS : (uint64_t *)calloc(nEncs, sizeof(uint64_t));
    uint64_t *encTickEnds   = (nEncs <= 64) ? stackTickE : (uint64_t *)calloc(nEncs, sizeof(uint64_t));
    uint8_t *encTickDom     = (nEncs <= 64) ? stackTickDom : (uint8_t *)calloc(nEncs, sizeof(uint8_t));
    if (nEncs <= 64) {
        memset(stackEncS, 0, sizeof(stackEncS));
        memset(stackEncE, 0, sizeof(stackEncE));
        memset(stackTickS, 0, sizeof(stackTickS));
        memset(stackTickE, 0, sizeof(stackTickE));
        memset(stackTickDom, 0, sizeof(stackTickDom));
    }

    uint64_t minEncGpuS = UINT64_MAX;
    uint64_t maxEncGpuE = 0;
    NSUInteger totalDispatches = 0;

    for (NSUInteger ei = 0; ei < nEncs; ei++) {
        MSightEncoderRec *e = rec.encoders[ei];
        totalDispatches += e.dispatches.count;
        uint64_t rawS = 0, rawE = 0;
        uint8_t dom = 0; /* 1 = mtl3_sample_ts (ns), 2 = mtl4_raw_freq (queryTimestampFrequency ticks) */
        if (e.hasCounterSamples && e.sampleBuffer) {
            tl_internal_depth++;
            NSData *resolved = [e.sampleBuffer resolveCounterRange:NSMakeRange(e.startSampleIdx, 2)];
            tl_internal_depth--;
            if (resolved && resolved.length >= 2 * sizeof(MTLCounterResultTimestamp)) {
                const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)resolved.bytes;
                uint64_t s = ts[0].timestamp;
                uint64_t f = ts[1].timestamp;
                if (s > 0 && s != MTLCounterErrorValue && f != MTLCounterErrorValue && f >= s) {
                    rawS = s;
                    rawE = f;
                    dom = 1;
                }
            }
            e.sampleBuffer = nil;
        } else if (e.hasCounterSamples && e.mtl4CounterHeap) {
            SEL selRes = NSSelectorFromString(@"resolveCounterRange:");
            if ([e.mtl4CounterHeap respondsToSelector:selRes]) {
                tl_internal_depth++;
                NSData *resolved = ((NSData *(*)(id, SEL, NSRange))(void *)objc_msgSend)(
                    e.mtl4CounterHeap, selRes, NSMakeRange(e.startSampleIdx, 2));
                tl_internal_depth--;
                if (resolved && resolved.length >= 2 * sizeof(uint64_t)) {
                    const uint64_t *ts = (const uint64_t *)resolved.bytes;
                    uint64_t s = ts[0];
                    uint64_t f = ts[1];
                    if (s > 0 && f >= s && s != MTLCounterErrorValue && f != MTLCounterErrorValue) {
                        rawS = s;
                        rawE = f;
                        dom = 2;
                    }
                }
            }
            e.mtl4CounterHeap = nil;
        }
        if (rawS > 0 && rawE >= rawS && dom > 0) {
            uint64_t gs = (dom == 2) ? mtl4_raw_tick_to_cpu_ns(rawS) : mtl3_gpu_ts_to_cpu_ns(rawS);
            uint64_t ge = (dom == 2) ? mtl4_raw_tick_to_cpu_ns(rawE) : mtl3_gpu_ts_to_cpu_ns(rawE);
            if (ge < gs) ge = gs;
            encTickStarts[ei] = rawS;
            encTickEnds[ei] = rawE;
            encTickDom[ei] = dom;
            encGpuStarts[ei] = gs;
            encGpuEnds[ei] = ge;
            if (gs > 0 && gs < minEncGpuS) minEncGpuS = gs;
            if (ge > maxEncGpuE) maxEncGpuE = ge;
        }
    }

    /* For Metal 4 multi-CB batch commits, never fabricate equal splits:
     * derive per-CB bounds from its own MTL4CounterHeap encoder timestamps when available. */
    NSString *timingScope = rec.timingScope;
    if (gpuStart == 0 && rec.isMetal4 && rec.batchCbCount > 1) {
        if (minEncGpuS < UINT64_MAX && maxEncGpuE >= minEncGpuS) {
            gpuStart = minEncGpuS;
            gpuEnd = maxEncGpuE;
            timingScope = @"counter_heap";
        } else {
            timingScope = @"commit_batch_unattributed";
        }
    } else if (!timingScope) {
        timingScope = (gpuEnd > gpuStart && gpuStart > 0) ? @"command_buffer" : @"unmeasured";
    }

    if (gpuEnd > 0) {
        uint64_t cur = atomic_load_explicit(&g_last_cb_gpu_end_ns, memory_order_relaxed);
        if (gpuEnd > cur) {
            atomic_store_explicit(&g_last_cb_gpu_end_ns, gpuEnd, memory_order_relaxed);
        }
    }

    uint64_t devAlloc = dev ? (uint64_t)dev.currentAllocatedSize : 0;

    os_unfair_lock_lock(&g_write_lock);
    ensure_trace_file_locked();
    if (!g_trace_fp) {
        os_unfair_lock_unlock(&g_write_lock);
        if (nEncs > 64) {
            free(encGpuStarts); free(encGpuEnds); free(encTickStarts); free(encTickEnds); free(encTickDom);
        }
        return;
    }

    fprintf(g_trace_fp,
            "{\"t\":\"cb\",\"pid\":%d,\"tid\":%llu,\"id\":%llu,\"qid\":%llu,\"mtl4\":%s,\"label\":",
            (int)getpid(), rec.tid, rec.cbId, rec.queueId, rec.isMetal4 ? "true" : "false");
    json_write_escaped(g_trace_fp, cbLabel ? cbLabel.UTF8String : NULL);
    fprintf(g_trace_fp,
            ",\"created_ns\":%llu,\"commit_ns\":%llu,\"scheduled_ns\":%llu,\"wait_start_ns\":%llu,\"wait_end_ns\":%llu,\"wait_kind\":",
            rec.createdNs, rec.commitNs, rec.scheduledNs, rec.waitStartNs, rec.waitEndNs);
    json_write_escaped(g_trace_fp, rec.waitKind ? rec.waitKind.UTF8String : NULL);
    fprintf(g_trace_fp,
            ",\"kernel_start_ns\":%llu,\"kernel_end_ns\":%llu,\"gpu_start_ns\":%llu,\"gpu_end_ns\":%llu,"
            "\"timing_scope\":\"%s\",\"status\":%lu,\"enc_count\":%lu,\"disp_count\":%lu,"
            "\"inflight_at_commit\":%lld,\"dev_alloc_bytes\":%llu",
            kStart, kEnd, gpuStart, gpuEnd,
            timingScope.UTF8String,
            (unsigned long)status,
            (unsigned long)nEncs,
            (unsigned long)totalDispatches,
            (long long)rec.inflightAtCommit,
            devAlloc);
    if (rec.cbError) {
        fputs(",\"error\":", g_trace_fp);
        json_write_escaped(g_trace_fp, rec.cbError.UTF8String);
    }
    if (rec.logCount > 0) {
        fprintf(g_trace_fp, ",\"log_count\":%lu", (unsigned long)rec.logCount);
    }
    if (rec.batchCbCount > 1) {
        fprintf(g_trace_fp, ",\"batch_cb_count\":%lu,\"batch_gpu_start_ns\":%llu,\"batch_gpu_end_ns\":%llu",
                (unsigned long)rec.batchCbCount, rec.batchGpuStartNs, rec.batchGpuEndNs);
    }
    if (rec.corrId > 0) {
        fprintf(g_trace_fp, ",\"corr_id\":%llu", rec.corrId);
    }
    if (rec.parentCorrId > 0) {
        fprintf(g_trace_fp, ",\"parent_corr_id\":%llu", rec.parentCorrId);
    }
    if (rec.activeRange) {
        fputs(",\"active_range\":", g_trace_fp);
        json_write_escaped(g_trace_fp, rec.activeRange.UTF8String);
    }
    if (rec.reqId) {
        fputs(",\"req_id\":", g_trace_fp);
        json_write_escaped(g_trace_fp, rec.reqId.UTF8String);
    }

    if (rec.eventOps && rec.eventOps.count > 0) {
        fputs(",\"events\":[", g_trace_fp);
        for (NSUInteger i = 0; i < rec.eventOps.count; i++) {
            MSightEventOp *ev = rec.eventOps[i];
            if (i > 0) fputc(',', g_trace_fp);
            fprintf(g_trace_fp, "{\"op\":\"%s\",\"ev_id\":%llu,\"val\":%llu,\"ts_ns\":%llu}",
                    ev.op.UTF8String, ev.evId, ev.value, ev.tsNs);
        }
        fputc(']', g_trace_fp);
    }

    if (rec.nativeStack && rec.nativeStack.count > 0) {
        fputs(",\"native_stack\":[", g_trace_fp);
        for (NSUInteger i = 0; i < rec.nativeStack.count; i++) {
            if (i > 0) fputc(',', g_trace_fp);
            json_write_escaped(g_trace_fp, rec.nativeStack[i].UTF8String);
        }
        fputc(']', g_trace_fp);
    }
    fputs("}\n", g_trace_fp);

    for (NSUInteger ei = 0; ei < nEncs; ei++) {
        MSightEncoderRec *e = rec.encoders[ei];
        uint64_t eGpuStart = encGpuStarts[ei];
        uint64_t eGpuEnd = encGpuEnds[ei];
        uint64_t eTickStart = encTickStarts[ei];
        uint64_t eTickEnd = encTickEnds[ei];
        const char *pert = e.perturbation ? e.perturbation.UTF8String : "none";
        const char *encScope = (eGpuEnd > eGpuStart && eGpuStart > 0)
            ? (e.dispatches.count == 1 ? "dispatch_hw" : "encoder_hw")
            : "unmeasured";

        if (e.dispatches.count > 0) {
            /* Pre-intern all kernel symbols in this encoder so sym/src/pso records precede enc */
            NSUInteger nd = e.dispatches.count;
            uint64_t stackSyms[256];
            uint64_t *symIds = (nd <= 256) ? stackSyms : (uint64_t *)malloc(nd * sizeof(uint64_t));
            for (NSUInteger i = 0; i < nd; i++) {
                symIds[i] = intern_kernel_symbol_locked(e.dispatches[i]);
            }

            fprintf(g_trace_fp,
                    "{\"t\":\"enc\",\"pid\":%d,\"cb_id\":%llu,\"enc_id\":%llu,\"kind\":",
                    (int)getpid(), rec.cbId, e.encId);
            json_write_escaped(g_trace_fp, e.kind ? e.kind.UTF8String : "compute");
            if (e.label) {
                fputs(",\"label\":", g_trace_fp);
                json_write_escaped(g_trace_fp, e.label.UTF8String);
            }
            fprintf(g_trace_fp,
                    ",\"dispatch_type\":%lu,\"split\":%s,\"perturbation\":\"%s\",\"timing_scope\":\"%s\","
                    "\"cpu_start_ns\":%llu,\"cpu_end_ns\":%llu,\"gpu_start_ns\":%llu,\"gpu_end_ns\":%llu",
                    (unsigned long)e.dispatchType,
                    e.splitMode ? "true" : "false",
                    pert, encScope,
                    e.cpuStartNs, e.cpuEndNs, eGpuStart, eGpuEnd);
            if (eTickStart > 0 && eTickEnd >= eTickStart) {
                fprintf(g_trace_fp, ",\"gpu_start_tick\":%llu,\"gpu_end_tick\":%llu,\"tick_domain\":\"%s\"",
                        eTickStart, eTickEnd, encTickDom[ei] == 2 ? "mtl4_raw_freq" : "mtl3_sample_ts");
            }
            fputs(",\"dispatches\":[", g_trace_fp);
            for (NSUInteger i = 0; i < nd; i++) {
                MSightDispatchRec *d = e.dispatches[i];
                /* Resolve indirect dispatch threadgroup grid dimensions post-GPU completion */
                if (d.indirect && d.indirectBuf) {
                    if (d.indirectBuf.storageMode != MTLStorageModePrivate &&
                        d.indirectBuf.contents != NULL &&
                        d.indirectOffset + sizeof(MTLDispatchThreadgroupsIndirectArguments) <= d.indirectBuf.length) {
                        const MTLDispatchThreadgroupsIndirectArguments *ia =
                            (const MTLDispatchThreadgroupsIndirectArguments *)((const uint8_t *)d.indirectBuf.contents + d.indirectOffset);
                        d.gx = ia->threadgroupsPerGrid[0];
                        d.gy = ia->threadgroupsPerGrid[1];
                        d.gz = ia->threadgroupsPerGrid[2];
                        d.totalThreads = (d.gx * d.gy * d.gz) * (d.tx * d.ty * d.tz);
                    }
                    d.indirectBuf = nil;
                }
                if (i > 0) fputc(',', g_trace_fp);
                fprintf(g_trace_fp,
                        "{\"k\":%llu,\"grid\":[%lu,%lu,%lu],\"tg\":[%lu,%lu,%lu],\"threads\":%lu,"
                        "\"simd\":%lu,\"max_tg\":%lu,\"bufs\":%lu,\"bytes\":%llu",
                        symIds[i],
                        (unsigned long)d.gx, (unsigned long)d.gy, (unsigned long)d.gz,
                        (unsigned long)d.tx, (unsigned long)d.ty, (unsigned long)d.tz,
                        (unsigned long)d.totalThreads,
                        (unsigned long)d.simdWidth,
                        (unsigned long)d.maxThreadsPerTG,
                        (unsigned long)d.boundBufCount,
                        d.boundBytes);
                if (d.tgMemBytes > 0) fprintf(g_trace_fp, ",\"tg_mem\":%lu", (unsigned long)d.tgMemBytes);
                if (d.boundTexCount > 0) fprintf(g_trace_fp, ",\"texs\":%lu", (unsigned long)d.boundTexCount);
                if (d.boundSamplerCount > 0) fprintf(g_trace_fp, ",\"samplers\":%lu", (unsigned long)d.boundSamplerCount);
                if (d.argCount > 0) fprintf(g_trace_fp, ",\"args\":%lu", (unsigned long)d.argCount);
                if (d.byThreads) fputs(",\"by_threads\":true", g_trace_fp);
                if (d.indirect) fputs(",\"indirect\":true", g_trace_fp);
                if (d.isICB) fprintf(g_trace_fp, ",\"icb\":true,\"icb_range\":[%lu,%lu]", (unsigned long)d.icbLoc, (unsigned long)d.icbLen);
                if (d.untrackedAddrCount > 0) fprintf(g_trace_fp, ",\"untracked_addrs\":%lu", (unsigned long)d.untrackedAddrCount);
                if (d.persistentTGHint > 0) fprintf(g_trace_fp, ",\"persistent_tg_hint\":%lu", (unsigned long)d.persistentTGHint);
                fputc('}', g_trace_fp);
            }
            fputc(']', g_trace_fp);
            if (symIds != stackSyms) free(symIds);
        } else {
            fprintf(g_trace_fp,
                    "{\"t\":\"enc\",\"pid\":%d,\"cb_id\":%llu,\"enc_id\":%llu,\"kind\":",
                    (int)getpid(), rec.cbId, e.encId);
            json_write_escaped(g_trace_fp, e.kind ? e.kind.UTF8String : "compute");
            if (e.label) {
                fputs(",\"label\":", g_trace_fp);
                json_write_escaped(g_trace_fp, e.label.UTF8String);
            }
            fprintf(g_trace_fp,
                    ",\"dispatch_type\":%lu,\"split\":%s,\"perturbation\":\"%s\",\"timing_scope\":\"%s\","
                    "\"cpu_start_ns\":%llu,\"cpu_end_ns\":%llu,\"gpu_start_ns\":%llu,\"gpu_end_ns\":%llu",
                    (unsigned long)e.dispatchType,
                    e.splitMode ? "true" : "false",
                    pert, encScope,
                    e.cpuStartNs, e.cpuEndNs, eGpuStart, eGpuEnd);
            if (eTickStart > 0 && eTickEnd >= eTickStart) {
                fprintf(g_trace_fp, ",\"gpu_start_tick\":%llu,\"gpu_end_tick\":%llu,\"tick_domain\":\"%s\"",
                        eTickStart, eTickEnd, encTickDom[ei] == 2 ? "mtl4_raw_freq" : "mtl3_sample_ts");
            }
        }

        if (e.blits.count > 0) {
            fputs(",\"blits\":[", g_trace_fp);
            for (NSUInteger i = 0; i < e.blits.count; i++) {
                MSightBlitRec *b = e.blits[i];
                if (i > 0) fputc(',', g_trace_fp);
                fputs("{\"op\":", g_trace_fp);
                json_write_escaped(g_trace_fp, b.op ? b.op.UTF8String : "blit");
                fprintf(g_trace_fp, ",\"bytes\":%llu}", b.bytes);
            }
            fputc(']', g_trace_fp);
        }

        if (e.fenceOps.count > 0) {
            fputs(",\"fences\":[", g_trace_fp);
            for (NSUInteger i = 0; i < e.fenceOps.count; i++) {
                MSightFenceOp *fo = e.fenceOps[i];
                if (i > 0) fputc(',', g_trace_fp);
                fprintf(g_trace_fp, "{\"op\":\"%s\",\"id\":%llu}", fo.op.UTF8String, fo.fenceId);
            }
            fputc(']', g_trace_fp);
        }

        fputs("}\n", g_trace_fp);
    }

    uint64_t n = atomic_fetch_add_explicit(&g_events_written, 1 + nEncs, memory_order_relaxed);
    if ((n & 0x7F) == 0) {
        fflush(g_trace_fp);
    }
    os_unfair_lock_unlock(&g_write_lock);

    if (nEncs > 64) {
        free(encGpuStarts); free(encGpuEnds); free(encTickStarts); free(encTickEnds); free(encTickDom);
    }

    @synchronized(rec) {
        [rec.retainedFences removeAllObjects];
    }
}

static uint64_t get_or_assign_fence_id(id<MTLFence> fence) {
    if (!fence) return 0;
    NSNumber *n = objc_getAssociatedObject(fence, &kMSightFenceIdKey);
    if (n) return n.unsignedLongLongValue;
    uint64_t fid = atomic_fetch_add_explicit(&g_next_fence_id, 1, memory_order_relaxed);
    objc_setAssociatedObject(fence, &kMSightFenceIdKey, @(fid), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return fid;
}

static uint64_t get_or_assign_event_id(id<MTLEvent> ev) {
    if (!ev) return 0;
    NSNumber *n = objc_getAssociatedObject(ev, &kMSightEvIdKey);
    if (n) return n.unsignedLongLongValue;
    uint64_t eid = atomic_fetch_add_explicit(&g_next_ev_id, 1, memory_order_relaxed);
    objc_setAssociatedObject(ev, &kMSightEvIdKey, @(eid), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return eid;
}

static void emit_completed_cb(id<MTLCommandBuffer> cb, MSightCBRec *rec) {
    atomic_fetch_add_explicit(&g_cb_completed_count, 1, memory_order_relaxed);
    int64_t prev = atomic_fetch_sub_explicit(&g_inflight_cbs, 1, memory_order_relaxed);
    if (prev <= 0) atomic_store_explicit(&g_inflight_cbs, 0, memory_order_relaxed);
    if (cb.error) {
        rec.cbError = [NSString stringWithFormat:@"%@(%ld): %@",
                       cb.error.domain ?: @"MTL", (long)cb.error.code,
                       cb.error.localizedDescription ?: @"error"];
    }
    if ([cb respondsToSelector:@selector(logs)]) {
        id<MTLLogContainer> logs = cb.logs;
        if (logs) {
            NSUInteger lc = 0;
            for (id _unused in logs) { (void)_unused; lc++; }
            rec.logCount = lc;
        }
    }
    uint64_t gpuStart = (cb.GPUStartTime > 0.0) ? (uint64_t)(cb.GPUStartTime * 1e9) : 0;
    uint64_t gpuEnd   = (cb.GPUEndTime > 0.0)   ? (uint64_t)(cb.GPUEndTime * 1e9)   : 0;
    uint64_t kStart   = (cb.kernelStartTime > 0.0) ? (uint64_t)(cb.kernelStartTime * 1e9) : 0;
    uint64_t kEnd     = (cb.kernelEndTime > 0.0)   ? (uint64_t)(cb.kernelEndTime * 1e9)   : 0;
    emit_completed_cb_values(rec, cb.label ?: rec.label, gpuStart, gpuEnd, kStart, kEnd, cb.status, cb.device);
}

/* ============================================================================
 * Per-Dispatch Hardware-Timed Encoder Proxy (Active ONLY when --per-dispatch)
 * ============================================================================ */

@interface MSightUsedResource : NSObject
@property (nonatomic, strong) id<MTLResource> resource;
@property (nonatomic, assign) MTLResourceUsage usage;
@end
@implementation MSightUsedResource @end

@interface MSightComputeEncoderProxy : NSObject
@property (nonatomic, strong) id<MTLComputeCommandEncoder> realEncoder;
@property (nonatomic, strong) id<MTLCommandBuffer> parentCB;
@property (nonatomic, strong) MSightCBRec *cbRec;
@property (nonatomic, strong) MSightEncoderRec *currentEncRec;
@property (nonatomic, assign) MTLDispatchType dispatchType;
@property (nonatomic, assign) NSUInteger dispatchCount;
@property (nonatomic, copy) NSString *encoderLabel;

@property (nonatomic, strong) id<MTLComputePipelineState> pso;
@property (nonatomic, strong) MSightPSOInfo *psoInfo;
@property (nonatomic, strong) NSMutableArray<MSightUsedResource *> *usedResources;
@property (nonatomic, strong) NSMutableArray<id<MTLHeap>> *usedHeaps;
@end

@implementation MSightComputeEncoderProxy {
    id<MTLBuffer> _buffers[32];
    NSUInteger _bufOffsets[32];
    BOOL _hasBuf[32];
    NSData *_inlineBytes[32];
    NSUInteger _tgMem[32];
    BOOL _hasTgMem[32];
    id<MTLTexture> _textures[32];
    BOOL _hasTex[32];
    id<MTLSamplerState> _samplers[16];
    BOOL _hasSampler[16];
    BOOL _ended;
}

- (instancetype)initWithRealEncoder:(id<MTLComputeCommandEncoder>)enc
                           parentCB:(id<MTLCommandBuffer>)cb
                              cbRec:(MSightCBRec *)cbRec
                             encRec:(MSightEncoderRec *)encRec
                       dispatchType:(MTLDispatchType)dtype {
    self = [super init];
    if (self) {
        _realEncoder = enc;
        _parentCB = cb;
        _cbRec = cbRec;
        _currentEncRec = encRec;
        _dispatchType = dtype;
        _usedResources = [NSMutableArray array];
        _usedHeaps = [NSMutableArray array];
    }
    return self;
}

- (BOOL)conformsToProtocol:(Protocol *)aProtocol {
    return [_realEncoder conformsToProtocol:aProtocol] || [super conformsToProtocol:aProtocol];
}

- (BOOL)respondsToSelector:(SEL)aSelector {
    return [super respondsToSelector:aSelector] || [_realEncoder respondsToSelector:aSelector];
}

- (id)forwardingTargetForSelector:(SEL)aSelector {
    return _realEncoder;
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector {
    return [(NSObject *)_realEncoder methodSignatureForSelector:aSelector];
}

- (void)forwardInvocation:(NSInvocation *)anInvocation {
    [anInvocation invokeWithTarget:_realEncoder];
}

- (void)setLabel:(NSString *)label {
    _encoderLabel = [label copy];
    _currentEncRec.label = _encoderLabel;
    _realEncoder.label = label;
}

- (NSString *)label {
    return _realEncoder.label;
}

- (id<MTLDevice>)device {
    return _realEncoder.device;
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    _pso = state;
    _psoInfo = state ? objc_getAssociatedObject(state, &kMSightPSOKey) : nil;
    tl_internal_depth++;
    [_realEncoder setComputePipelineState:state];
    tl_internal_depth--;
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        _buffers[index] = buffer;
        _bufOffsets[index] = offset;
        _hasBuf[index] = (buffer != nil);
        _inlineBytes[index] = nil;
    }
    tl_internal_depth++;
    [_realEncoder setBuffer:buffer offset:offset atIndex:index];
    tl_internal_depth--;
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) _bufOffsets[index] = offset;
    tl_internal_depth++;
    [_realEncoder setBufferOffset:offset atIndex:index];
    tl_internal_depth--;
}

- (void)setBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) {
        NSUInteger idx = range.location + i;
        if (idx < 32) {
            _buffers[idx] = buffers[i];
            _bufOffsets[idx] = offsets[i];
            _hasBuf[idx] = (buffers[i] != nil);
            _inlineBytes[idx] = nil;
        }
    }
    tl_internal_depth++;
    [_realEncoder setBuffers:buffers offsets:offsets withRange:range];
    tl_internal_depth--;
}

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index < 32) {
        _buffers[index] = nil;
        _hasBuf[index] = NO;
        _inlineBytes[index] = (bytes && length > 0) ? [NSData dataWithBytes:bytes length:length] : nil;
    }
    tl_internal_depth++;
    [_realEncoder setBytes:bytes length:length atIndex:index];
    tl_internal_depth--;
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index < 32) {
        _tgMem[index] = length;
        _hasTgMem[index] = YES;
    }
    tl_internal_depth++;
    [_realEncoder setThreadgroupMemoryLength:length atIndex:index];
    tl_internal_depth--;
}

- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < 32) {
        _textures[index] = texture;
        _hasTex[index] = (texture != nil);
    }
    tl_internal_depth++;
    [_realEncoder setTexture:texture atIndex:index];
    tl_internal_depth--;
}

- (void)setTextures:(const id<MTLTexture> *)textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) {
        NSUInteger idx = range.location + i;
        if (idx < 32) {
            _textures[idx] = textures[i];
            _hasTex[idx] = (textures[i] != nil);
        }
    }
    tl_internal_depth++;
    [_realEncoder setTextures:textures withRange:range];
    tl_internal_depth--;
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < 16) {
        _samplers[index] = sampler;
        _hasSampler[index] = (sampler != nil);
    }
    tl_internal_depth++;
    [_realEncoder setSamplerState:sampler atIndex:index];
    tl_internal_depth--;
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if (resource) {
        MSightUsedResource *ur = [MSightUsedResource new];
        ur.resource = resource;
        ur.usage = usage;
        [_usedResources addObject:ur];
    }
    tl_internal_depth++;
    [_realEncoder useResource:resource usage:usage];
    tl_internal_depth--;
}

- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    for (NSUInteger i = 0; i < count; i++) {
        if (resources[i]) {
            MSightUsedResource *ur = [MSightUsedResource new];
            ur.resource = resources[i];
            ur.usage = usage;
            [_usedResources addObject:ur];
        }
    }
    tl_internal_depth++;
    [_realEncoder useResources:resources count:count usage:usage];
    tl_internal_depth--;
}

- (void)useHeap:(id<MTLHeap>)heap {
    if (heap) [_usedHeaps addObject:heap];
    tl_internal_depth++;
    [_realEncoder useHeap:heap];
    tl_internal_depth--;
}

- (void)updateFence:(id<MTLFence>)fence {
    if (fence && _currentEncRec) {
        MSightFenceOp *fo = [MSightFenceOp new];
        fo.op = @"update";
        fo.fenceId = get_or_assign_fence_id(fence);
        [_currentEncRec.fenceOps addObject:fo];
    }
    tl_internal_depth++;
    [_realEncoder updateFence:fence];
    tl_internal_depth--;
}

- (void)waitForFence:(id<MTLFence>)fence {
    if (fence && _currentEncRec) {
        MSightFenceOp *fo = [MSightFenceOp new];
        fo.op = @"wait";
        fo.fenceId = get_or_assign_fence_id(fence);
        [_currentEncRec.fenceOps addObject:fo];
    }
    tl_internal_depth++;
    [_realEncoder waitForFence:fence];
    tl_internal_depth--;
}

- (void)splitForNextDispatch {
    uint64_t t = now_ns();
    _currentEncRec.cpuEndNs = t;
    NSString *pertStr = (_dispatchType == MTLDispatchTypeConcurrent)
        ? @"encoder_split_concurrent"
        : @"encoder_split_serial";
    _currentEncRec.perturbation = pertStr;

    tl_internal_depth++;
    /* Only inject a serializing fence when the original encoder was serial.
     * For MTLDispatchTypeConcurrent encoders, avoid adding extra fences and preserve dispatchType,
     * while explicitly recording perturbation="encoder_split_concurrent" because Metal 3 pass
     * boundaries still alter overlap & cache locality. */
    id<MTLFence> fence = nil;
    if (_dispatchType != MTLDispatchTypeConcurrent) {
        fence = [_parentCB.device newFence];
        if (fence) {
            @synchronized(_cbRec) {
                [_cbRec.retainedFences addObject:fence];
            }
            [_realEncoder updateFence:fence];
        }
    }
    [_realEncoder endEncoding];

    id<MTLCounterSampleBuffer> sb = nil;
    NSUInteger sIdx = 0, eIdx = 0;
    BOOL hasSamples = alloc_timestamp_pair(_parentCB.device, &sb, &sIdx, &eIdx);

    MTLComputePassDescriptor *desc = [MTLComputePassDescriptor computePassDescriptor];
    desc.dispatchType = _dispatchType;
    if (hasSamples) {
        desc.sampleBufferAttachments[0].sampleBuffer = sb;
        desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = sIdx;
        desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = eIdx;
    }

    IMP origDesc = table_get(&tbl_cb_computeEncDesc, object_getClass(_parentCB));
    id<MTLComputeCommandEncoder> nextEnc = NULL;
    if (origDesc) {
        nextEnc = ((id(*)(id, SEL, MTLComputePassDescriptor *))origDesc)(
            _parentCB, @selector(computeCommandEncoderWithDescriptor:), desc);
    } else {
        nextEnc = [_parentCB computeCommandEncoderWithDescriptor:desc];
    }

    if (fence) [nextEnc waitForFence:fence];
    if (_encoderLabel) nextEnc.label = _encoderLabel;

    if (_pso) [nextEnc setComputePipelineState:_pso];
    for (int i = 0; i < 32; i++) {
        if (_hasBuf[i] && _buffers[i]) {
            [nextEnc setBuffer:_buffers[i] offset:_bufOffsets[i] atIndex:i];
        } else if (_inlineBytes[i]) {
            [nextEnc setBytes:_inlineBytes[i].bytes length:_inlineBytes[i].length atIndex:i];
        }
        if (_hasTgMem[i]) [nextEnc setThreadgroupMemoryLength:_tgMem[i] atIndex:i];
        if (_hasTex[i] && _textures[i]) [nextEnc setTexture:_textures[i] atIndex:i];
    }
    for (int i = 0; i < 16; i++) {
        if (_hasSampler[i] && _samplers[i]) [nextEnc setSamplerState:_samplers[i] atIndex:i];
    }
    for (MSightUsedResource *ur in _usedResources) [nextEnc useResource:ur.resource usage:ur.usage];
    for (id<MTLHeap> h in _usedHeaps) [nextEnc useHeap:h];
    tl_internal_depth--;

    _realEncoder = nextEnc;

    MSightEncoderRec *newRec = [MSightEncoderRec new];
    newRec.encId = atomic_fetch_add_explicit(&g_next_enc_id, 1, memory_order_relaxed);
    newRec.cbId = _cbRec.cbId;
    newRec.kind = @"compute";
    newRec.label = _encoderLabel;
    newRec.dispatchType = _dispatchType;
    newRec.splitMode = YES;
    newRec.perturbation = pertStr;
    newRec.cpuStartNs = t;
    newRec.sampleBuffer = sb;
    newRec.startSampleIdx = sIdx;
    newRec.endSampleIdx = eIdx;
    newRec.hasCounterSamples = hasSamples;

    @synchronized(_cbRec) {
        [_cbRec.encoders addObject:newRec];
    }
    _currentEncRec = newRec;
}

- (MSightDispatchRec *)makeDispatchRecGrid:(MTLSize)g tg:(MTLSize)tg byThreads:(BOOL)byThreads indirect:(BOOL)indirect {
    MSightDispatchRec *d = [MSightDispatchRec new];
    d.kernelName = _psoInfo.name ?: (_pso.label ?: @"unknown_kernel");
    d.configSig = _psoInfo ? _psoInfo.configSig : nil;
    d.psoId = _psoInfo ? _psoInfo.psoId : 0;
    d.fnConstHash = _psoInfo ? _psoInfo.fnConstHash : 0;
    d.persistentTGHint = _psoInfo ? _psoInfo.persistentTGHint : 0;
    d.gx = g.width; d.gy = g.height; d.gz = g.depth;
    d.tx = tg.width; d.ty = tg.height; d.tz = tg.depth;
    if (byThreads) {
        d.totalThreads = g.width * g.height * g.depth;
    } else {
        d.totalThreads = (g.width * g.height * g.depth) * (tg.width * tg.height * tg.depth);
    }
    d.simdWidth = _psoInfo ? _psoInfo.simdWidth : (_pso ? _pso.threadExecutionWidth : 32);
    d.maxThreadsPerTG = _psoInfo ? _psoInfo.maxThreadsPerTG : (_pso ? _pso.maxTotalThreadsPerThreadgroup : 1024);
    NSUInteger tgMem = _psoInfo ? _psoInfo.staticTGMem : 0;
    NSUInteger bufs = 0;
    NSUInteger texs = 0;
    NSUInteger samplers = 0;
    uint64_t bytes = 0;
    for (int i = 0; i < 32; i++) {
        if (_hasTgMem[i]) tgMem += _tgMem[i];
        if (_hasBuf[i] && _buffers[i]) {
            bufs++;
            bytes += _buffers[i].length;
        }
        if (_hasTex[i] && _textures[i]) texs++;
    }
    for (int i = 0; i < 16; i++) {
        if (_hasSampler[i] && _samplers[i]) samplers++;
    }
    d.tgMemBytes = tgMem;
    d.boundBufCount = bufs;
    d.boundTexCount = texs;
    d.boundSamplerCount = samplers;
    d.argCount = _psoInfo ? _psoInfo.argCount : 0;
    d.shaderSource = _psoInfo ? _psoInfo.shaderSource : nil;
    d.reflectionJSON = _psoInfo ? _psoInfo.reflectionJSON : nil;
    d.boundBytes = bytes;
    d.byThreads = byThreads;
    d.indirect = indirect;
    return d;
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_dispatchCount > 0) [self splitForNextDispatch];
    _dispatchCount++;
    [_currentEncRec.dispatches addObject:[self makeDispatchRecGrid:threadgroupsPerGrid tg:threadsPerThreadgroup byThreads:NO indirect:NO]];
    tl_internal_depth++;
    [_realEncoder dispatchThreadgroups:threadgroupsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
    tl_internal_depth--;
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_dispatchCount > 0) [self splitForNextDispatch];
    _dispatchCount++;
    [_currentEncRec.dispatches addObject:[self makeDispatchRecGrid:threadsPerGrid tg:threadsPerThreadgroup byThreads:YES indirect:NO]];
    tl_internal_depth++;
    [_realEncoder dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
    tl_internal_depth--;
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_dispatchCount > 0) [self splitForNextDispatch];
    _dispatchCount++;
    MSightDispatchRec *dr = [self makeDispatchRecGrid:MTLSizeMake(0, 0, 0) tg:threadsPerThreadgroup byThreads:NO indirect:YES];
    dr.indirectBuf = indirectBuffer;
    dr.indirectOffset = indirectBufferOffset;
    [_currentEncRec.dispatches addObject:dr];
    tl_internal_depth++;
    [_realEncoder dispatchThreadgroupsWithIndirectBuffer:indirectBuffer
                                    indirectBufferOffset:indirectBufferOffset
                                   threadsPerThreadgroup:threadsPerThreadgroup];
    tl_internal_depth--;
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)range {
    if (_dispatchCount > 0) [self splitForNextDispatch];
    _dispatchCount++;
    MSightDispatchRec *dr = [self makeDispatchRecGrid:MTLSizeMake(range.length, 1, 1) tg:MTLSizeMake(1, 1, 1) byThreads:NO indirect:YES];
    dr.kernelName = _psoInfo.name ?: (icb.label ?: @"indirect_command_buffer");
    dr.isICB = YES;
    dr.icbLoc = range.location;
    dr.icbLen = range.length;
    [_currentEncRec.dispatches addObject:dr];
    tl_internal_depth++;
    [_realEncoder executeCommandsInBuffer:icb withRange:range];
    tl_internal_depth--;
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    _currentEncRec.cpuEndNs = now_ns();
    tl_internal_depth++;
    [_realEncoder endEncoding];
    tl_internal_depth--;
    for (int i = 0; i < 32; i++) {
        _buffers[i] = nil;
        _inlineBytes[i] = nil;
        _textures[i] = nil;
    }
    for (int i = 0; i < 16; i++) _samplers[i] = nil;
    [_usedResources removeAllObjects];
    [_usedHeaps removeAllObjects];
    _pso = nil;
    _realEncoder = nil;
}

@end

/* ============================================================================
 * Hooked Device Methods (Metal 3 + Metal 4 + Live Buffer Lifecycle)
 * ============================================================================ */

static NSString *extract_kernel_snippet(NSString *fullSrc, NSString *fnName) {
    if (!fullSrc || fullSrc.length == 0) return nil;
    if (!fnName || fnName.length == 0 || fullSrc.length <= 4096) return fullSrc;
    NSRange r = [fullSrc rangeOfString:fnName];
    if (r.location == NSNotFound) {
        return [fullSrc substringToIndex:MIN((NSUInteger)4096, fullSrc.length)];
    }
    NSUInteger start = (r.location > 256) ? (r.location - 256) : 0;
    NSRange nl = [fullSrc rangeOfString:@"\n" options:NSBackwardsSearch range:NSMakeRange(0, start)];
    if (nl.location != NSNotFound) start = nl.location + 1;
    NSUInteger len = MIN((NSUInteger)8192, fullSrc.length - start);
    return [fullSrc substringWithRange:NSMakeRange(start, len)];
}

static NSString *serialize_reflection_bindings(MTLComputePipelineReflection *refl) {
    if (!refl || ![refl respondsToSelector:@selector(bindings)]) return nil;
    NSArray<id<MTLBinding>> *bindings = refl.bindings;
    if (!bindings || bindings.count == 0) return nil;
    NSMutableArray *arr = [NSMutableArray arrayWithCapacity:bindings.count];
    for (id<MTLBinding> b in bindings) {
        NSString *typeStr = @"other";
        switch (b.type) {
            case MTLBindingTypeBuffer: typeStr = @"buffer"; break;
            case MTLBindingTypeThreadgroupMemory: typeStr = @"threadgroup"; break;
            case MTLBindingTypeTexture: typeStr = @"texture"; break;
            case MTLBindingTypeSampler: typeStr = @"sampler"; break;
            default: break;
        }
        NSString *accStr = @"read";
        if (b.access == MTLBindingAccessWriteOnly) accStr = @"write";
        else if (b.access == MTLBindingAccessReadWrite) accStr = @"rw";

        NSMutableDictionary *item = [NSMutableDictionary dictionaryWithDictionary:@{
            @"name": b.name ?: @"",
            @"index": @(b.index),
            @"type": typeStr,
            @"access": accStr,
            @"used": @(b.isUsed),
        }];
        if (b.type == MTLBindingTypeBuffer && [b conformsToProtocol:@protocol(MTLBufferBinding)]) {
            id<MTLBufferBinding> bb = (id<MTLBufferBinding>)b;
            item[@"data_size"] = @(bb.bufferDataSize);
            item[@"alignment"] = @(bb.bufferAlignment);
        } else if (b.type == MTLBindingTypeThreadgroupMemory && [b conformsToProtocol:@protocol(MTLThreadgroupBinding)]) {
            id<MTLThreadgroupBinding> tb = (id<MTLThreadgroupBinding>)b;
            item[@"data_size"] = @(tb.threadgroupMemoryDataSize);
            item[@"alignment"] = @(tb.threadgroupMemoryAlignment);
        }
        [arr addObject:item];
    }
    NSError *jerr = nil;
    NSData *jd = [NSJSONSerialization dataWithJSONObject:arr options:0 error:&jerr];
    if (!jd) return nil;
    return [[NSString alloc] initWithData:jd encoding:NSUTF8StringEncoding];
}

static uint64_t fnv1a_hash_nsstring(NSString *s) {
    if (!s || s.length == 0) return 0;
    const unsigned char *p = (const unsigned char *)s.UTF8String;
    if (!p) return 0;
    uint64_t h = 14695981039346656037ULL;
    while (*p) {
        h ^= (uint64_t)(*p++);
        h *= 1099511628211ULL;
    }
    return h;
}

static void tag_pso(id<MTLComputePipelineState> pso, id<MTLFunction> fn, NSString *fnName, NSString *label, MTLComputePipelineReflection *refl) {
    if (!pso) return;
    MSightPSOInfo *info = [MSightPSOInfo new];
    info.psoId = atomic_fetch_add_explicit(&g_next_pso_id, 1, memory_order_relaxed);
    info.name = fnName ?: (label ?: (pso.label ?: @"unknown_kernel"));
    info.label = label ?: pso.label;
    info.maxThreadsPerTG = pso.maxTotalThreadsPerThreadgroup;
    info.simdWidth = pso.threadExecutionWidth;
    info.staticTGMem = pso.staticThreadgroupMemoryLength;

    /* macOS 26+: MTLComputePipelineState.reflection (especially for MTL4Compiler PSOs) */
    MTLComputePipelineReflection *effectiveRefl = refl;
    if (!effectiveRefl && [pso respondsToSelector:@selector(reflection)]) {
        effectiveRefl = ((MTLComputePipelineReflection *(*)(id, SEL))(void *)objc_msgSend)(pso, @selector(reflection));
    }
    if (effectiveRefl && [effectiveRefl respondsToSelector:@selector(bindings)]) {
        info.argCount = effectiveRefl.bindings.count;
        info.reflectionJSON = serialize_reflection_bindings(effectiveRefl);
    }

    /* macOS 27+: recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup: */
    SEL selPersist = NSSelectorFromString(@"recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:");
    if ([pso respondsToSelector:selPersist]) {
        NSUInteger probeTG = info.maxThreadsPerTG >= 256 ? 256 : (info.simdWidth > 0 ? info.simdWidth : 32);
        info.persistentTGHint = ((NSUInteger(*)(id, SEL, MTLSize))(void *)objc_msgSend)(
            pso, selPersist, MTLSizeMake(probeTG, 1, 1));
    }

    if (fn) {
        NSString *src = objc_getAssociatedObject(fn, &kMSightFnSrcKey);
        if (src) info.shaderSource = src;
        NSNumber *fch = objc_getAssociatedObject(fn, &kMSightFnConstHashKey);
        if (fch) info.fnConstHash = fch.unsignedLongLongValue;
    }
    /* Deterministic kernel identity tuple separating distinct specializations/constants/TG constraints */
    info.configSig = [NSString stringWithFormat:@"%@#fc=%08llx#mtg=%lu#tgm=%lu#sw=%lu",
                      info.name,
                      (unsigned long long)(info.fnConstHash & 0xffffffffULL),
                      (unsigned long)info.maxThreadsPerTG,
                      (unsigned long)info.staticTGMem,
                      (unsigned long)info.simdWidth];
    objc_setAssociatedObject(pso, &kMSightPSOKey, info, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static void track_buffer_alloc(id<MTLDevice> dev, id bufObj, uint64_t bytes, MTLResourceOptions opts, const char *kind) {
    if (!bufObj) return;
    uint64_t bufId = atomic_fetch_add_explicit(&g_next_buf_id, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_live_buf_bytes, (int64_t)bytes, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_live_buf_count, 1, memory_order_relaxed);

    MSightBufWatcher *w = [MSightBufWatcher new];
    w.bufId = bufId;
    w.bytes = bytes;
    objc_setAssociatedObject(bufObj, &kMSightBufWatcherKey, w, OBJC_ASSOCIATION_RETAIN_NONATOMIC);

    if (!atomic_load_explicit(&g_track_buffers, memory_order_relaxed)) return;

    const char *mode = "shared";
    MTLStorageMode sm = (opts & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift;
    if (sm == MTLStorageModePrivate) mode = "private";
    else if ((NSUInteger)sm == 1) mode = "managed";
    else if (sm == MTLStorageModeMemoryless) mode = "memoryless";

    uint64_t gpuAddr = 0;
    if ([bufObj respondsToSelector:@selector(gpuAddress)]) {
        gpuAddr = ((uint64_t(*)(id, SEL))(void *)objc_msgSend)(bufObj, @selector(gpuAddress));
    }
    const char *lblStr = NULL;
    if ([bufObj respondsToSelector:@selector(label)]) {
        NSString *lbl = ((NSString *(*)(id, SEL))(void *)objc_msgSend)(bufObj, @selector(label));
        if (lbl) lblStr = lbl.UTF8String;
    }

    bool capNow = is_capturing();
    live_buf_insert(bufId, gpuAddr, bytes, mode, kind, lblStr, capNow);
    if (!capNow) return;

    uint64_t devAlloc = dev ? (uint64_t)dev.currentAllocatedSize : 0;
    os_unfair_lock_lock(&g_write_lock);
    ensure_trace_file_locked();
    if (g_trace_fp) {
        fprintf(g_trace_fp,
                "{\"t\":\"alloc\",\"pid\":%d,\"tid\":%llu,\"buf_id\":%llu,\"gpu_addr\":%llu,"
                "\"ts_ns\":%llu,\"bytes\":%llu,\"mode\":\"%s\",\"kind\":\"%s\","
                "\"preexisting\":false,\"dev_alloc_bytes\":%llu,\"label\":",
                (int)getpid(), current_tid(), bufId, gpuAddr, now_ns(), bytes, mode, kind, devAlloc);
        json_write_escaped(g_trace_fp, lblStr);
        fputs("}\n", g_trace_fp);
    }
    os_unfair_lock_unlock(&g_write_lock);
}

static id my_dev_newQueue(id self, SEL _cmd) {
    IMP orig = table_get(&tbl_dev_newQueue, object_getClass(self));
    id q = ((id(*)(id, SEL))orig)(self, _cmd);
    if (q && tl_internal_depth == 0) {
        hook_queue_class(object_getClass(q));
        uint64_t qid = atomic_fetch_add_explicit(&g_next_queue_id, 1, memory_order_relaxed);
        objc_setAssociatedObject(q, &kMSightQueueKey, @(qid), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return q;
}

static id my_dev_newQueueMax(id self, SEL _cmd, NSUInteger maxCount) {
    IMP orig = table_get(&tbl_dev_newQueueMax, object_getClass(self));
    id q = ((id(*)(id, SEL, NSUInteger))orig)(self, _cmd, maxCount);
    if (q && tl_internal_depth == 0) {
        hook_queue_class(object_getClass(q));
        uint64_t qid = atomic_fetch_add_explicit(&g_next_queue_id, 1, memory_order_relaxed);
        objc_setAssociatedObject(q, &kMSightQueueKey, @(qid), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return q;
}

static id my_dev_newPSO_fn_err(id self, SEL _cmd, id<MTLFunction> fn, NSError **err) {
    IMP orig = table_get(&tbl_dev_newPSO_fn_err, object_getClass(self));
    id<MTLComputePipelineState> pso = ((id(*)(id, SEL, id, NSError **))orig)(self, _cmd, fn, err);
    if (pso) tag_pso(pso, fn, fn.name, fn.label, nil);
    return pso;
}

static id my_dev_newPSO_fn_opt_refl_err(id self, SEL _cmd, id<MTLFunction> fn,
                                        MTLPipelineOption opt, MTLComputePipelineReflection **refl, NSError **err) {
    IMP orig = table_get(&tbl_dev_newPSO_fn_opt_refl_err, object_getClass(self));
    id<MTLComputePipelineState> pso = ((id(*)(id, SEL, id, MTLPipelineOption, MTLComputePipelineReflection **, NSError **))orig)(
        self, _cmd, fn, opt, refl, err);
    if (pso) tag_pso(pso, fn, fn.name, fn.label, refl ? *refl : nil);
    return pso;
}

static id my_dev_newPSO_desc_opt_refl_err(id self, SEL _cmd, MTLComputePipelineDescriptor *desc,
                                          MTLPipelineOption opt, MTLComputePipelineReflection **refl, NSError **err) {
    IMP orig = table_get(&tbl_dev_newPSO_desc_opt_refl_err, object_getClass(self));
    id<MTLComputePipelineState> pso = ((id(*)(id, SEL, id, MTLPipelineOption, MTLComputePipelineReflection **, NSError **))orig)(
        self, _cmd, desc, opt, refl, err);
    if (pso) tag_pso(pso, desc.computeFunction, desc.computeFunction.name, desc.label, refl ? *refl : nil);
    return pso;
}

static void my_dev_newPSO_fn_ch(id self, SEL _cmd, id<MTLFunction> fn, MTLNewComputePipelineStateCompletionHandler ch) {
    IMP orig = table_get(&tbl_dev_newPSO_fn_ch, object_getClass(self));
    NSString *fnName = [fn.name copy];
    NSString *fnLabel = [fn.label copy];
    MTLNewComputePipelineStateCompletionHandler wrapped = ^(id<MTLComputePipelineState> pso, NSError *err) {
        if (pso) tag_pso(pso, fn, fnName, fnLabel, nil);
        if (ch) ch(pso, err);
    };
    ((void(*)(id, SEL, id, id))orig)(self, _cmd, fn, wrapped);
}

static void my_dev_newPSO_fn_opt_ch(id self, SEL _cmd, id<MTLFunction> fn, MTLPipelineOption opt,
                                    MTLNewComputePipelineStateWithReflectionCompletionHandler ch) {
    IMP orig = table_get(&tbl_dev_newPSO_fn_opt_ch, object_getClass(self));
    NSString *fnName = [fn.name copy];
    NSString *fnLabel = [fn.label copy];
    MTLNewComputePipelineStateWithReflectionCompletionHandler wrapped =
        ^(id<MTLComputePipelineState> pso, MTLComputePipelineReflection *refl, NSError *err) {
            if (pso) tag_pso(pso, fn, fnName, fnLabel, refl);
            if (ch) ch(pso, refl, err);
        };
    ((void(*)(id, SEL, id, MTLPipelineOption, id))orig)(self, _cmd, fn, opt, wrapped);
}

static void my_dev_newPSO_desc_opt_ch(id self, SEL _cmd, MTLComputePipelineDescriptor *desc, MTLPipelineOption opt,
                                      MTLNewComputePipelineStateWithReflectionCompletionHandler ch) {
    IMP orig = table_get(&tbl_dev_newPSO_desc_opt_ch, object_getClass(self));
    id<MTLFunction> fn = desc.computeFunction;
    NSString *fnName = [fn.name copy];
    NSString *dLabel = [desc.label copy];
    MTLNewComputePipelineStateWithReflectionCompletionHandler wrapped =
        ^(id<MTLComputePipelineState> pso, MTLComputePipelineReflection *refl, NSError *err) {
            if (pso) tag_pso(pso, fn, fnName, dLabel, refl);
            if (ch) ch(pso, refl, err);
        };
    ((void(*)(id, SEL, id, MTLPipelineOption, id))orig)(self, _cmd, desc, opt, wrapped);
}

static id my_dev_newLibSrc(id self, SEL _cmd, NSString *source, MTLCompileOptions *opts, NSError **err) {
    IMP orig = table_get(&tbl_dev_newLibSrc, object_getClass(self));
    id<MTLLibrary> lib = ((id(*)(id, SEL, id, id, NSError **))orig)(self, _cmd, source, opts, err);
    if (lib && source && tl_internal_depth == 0) {
        hook_library_class(object_getClass(lib));
        objc_setAssociatedObject(lib, &kMSightLibSrcKey, [source copy], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return lib;
}

static void my_dev_newLibSrcCH(id self, SEL _cmd, NSString *source, MTLCompileOptions *opts, MTLNewLibraryCompletionHandler ch) {
    IMP orig = table_get(&tbl_dev_newLibSrcCH, object_getClass(self));
    NSString *srcCopy = [source copy];
    MTLNewLibraryCompletionHandler wrapped = ^(id<MTLLibrary> lib, NSError *err) {
        if (lib && srcCopy) {
            hook_library_class(object_getClass(lib));
            objc_setAssociatedObject(lib, &kMSightLibSrcKey, srcCopy, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        if (ch) ch(lib, err);
    };
    ((void(*)(id, SEL, id, id, id))orig)(self, _cmd, source, opts, wrapped);
}

static id my_lib_newFn(id self, SEL _cmd, NSString *name) {
    IMP orig = table_get(&tbl_lib_newFn, object_getClass(self));
    id<MTLFunction> fn = ((id(*)(id, SEL, id))orig)(self, _cmd, name);
    if (fn && tl_internal_depth == 0) {
        NSString *libSrc = objc_getAssociatedObject(self, &kMSightLibSrcKey);
        if (libSrc) {
            NSString *snip = extract_kernel_snippet(libSrc, name);
            if (snip) objc_setAssociatedObject(fn, &kMSightFnSrcKey, snip, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
    }
    return fn;
}

static id my_lib_newFnConst(id self, SEL _cmd, NSString *name, MTLFunctionConstantValues *vals, NSError **err) {
    IMP orig = table_get(&tbl_lib_newFnConst, object_getClass(self));
    id<MTLFunction> fn = ((id(*)(id, SEL, id, id, NSError **))orig)(self, _cmd, name, vals, err);
    if (fn && tl_internal_depth == 0) {
        NSString *libSrc = objc_getAssociatedObject(self, &kMSightLibSrcKey);
        if (libSrc) {
            NSString *snip = extract_kernel_snippet(libSrc, name);
            if (snip) objc_setAssociatedObject(fn, &kMSightFnSrcKey, snip, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        if (vals) {
            uint64_t ch = fnv1a_hash_nsstring([vals description]);
            if (ch == 0) ch = (uint64_t)(uintptr_t)vals;
            objc_setAssociatedObject(fn, &kMSightFnConstHashKey, @(ch), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
    }
    return fn;
}

static void my_buf_setLabel(id self, SEL _cmd, NSString *label) {
    IMP orig = table_get(&tbl_buf_setLabel, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, label);
    if (tl_internal_depth == 0 && label && label.length > 0) {
        MSightBufWatcher *w = objc_getAssociatedObject(self, &kMSightBufWatcherKey);
        if (w && w.bufId > 0) {
            live_buf_update_label(w.bufId, label.UTF8String);
            if (is_capturing()) {
                os_unfair_lock_lock(&g_write_lock);
                ensure_trace_file_locked();
                if (g_trace_fp) {
                    fprintf(g_trace_fp, "{\"t\":\"label\",\"pid\":%d,\"buf_id\":%llu,\"ts_ns\":%llu,\"label\":",
                            (int)getpid(), w.bufId, now_ns());
                    json_write_escaped(g_trace_fp, label.UTF8String);
                    fputs("}\n", g_trace_fp);
                }
                os_unfair_lock_unlock(&g_write_lock);
            }
        }
    }
}

static void track_texture_alloc(id<MTLDevice> dev, id<MTLTexture> tex, const char *kind) {
    if (!tex) return;
    uint64_t bytes = [tex respondsToSelector:@selector(allocatedSize)] ? (uint64_t)tex.allocatedSize : 0;
    MTLResourceOptions opts = (MTLResourceOptions)(((NSUInteger)tex.storageMode) << MTLResourceStorageModeShift);
    track_buffer_alloc(dev, tex, bytes, opts, kind);
    hook_buffer_class(object_getClass(tex));
}

static id my_dev_newTex_desc(id self, SEL _cmd, MTLTextureDescriptor *desc) {
    IMP orig = table_get(&tbl_dev_newTex_desc, object_getClass(self));
    id<MTLTexture> tex = ((id(*)(id, SEL, id))orig)(self, _cmd, desc);
    if (tex && tl_internal_depth == 0) track_texture_alloc(self, tex, "texture");
    return tex;
}

static id my_dev_newTex_iosurf(id self, SEL _cmd, MTLTextureDescriptor *desc, IOSurfaceRef surf, NSUInteger plane) {
    IMP orig = table_get(&tbl_dev_newTex_iosurf, object_getClass(self));
    id<MTLTexture> tex = ((id(*)(id, SEL, id, IOSurfaceRef, NSUInteger))orig)(self, _cmd, desc, surf, plane);
    if (tex && tl_internal_depth == 0) track_texture_alloc(self, tex, "texture_iosurf");
    return tex;
}

static id my_heap_newTex(id self, SEL _cmd, MTLTextureDescriptor *desc) {
    IMP orig = table_get(&tbl_heap_newTex, object_getClass(self));
    id<MTLTexture> tex = ((id(*)(id, SEL, id))orig)(self, _cmd, desc);
    if (tex && tl_internal_depth == 0) track_texture_alloc([(id<MTLHeap>)self device], tex, "heap_tex");
    return tex;
}

/* MTLResidencySet hooks */
static void my_resSet_addAlloc(id self, SEL _cmd, id allocObj) {
    IMP orig = table_get(&tbl_resSet_addAlloc, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, allocObj);
    if (tl_internal_depth == 0 && allocObj) {
        NSNumber *cnt = objc_getAssociatedObject(self, &kMSightResSetCountKey);
        objc_setAssociatedObject(self, &kMSightResSetCountKey, @(cnt.unsignedLongLongValue + 1), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
}

static void my_resSet_addAllocs(id self, SEL _cmd, const id *allocs, NSUInteger count) {
    IMP orig = table_get(&tbl_resSet_addAllocs, object_getClass(self));
    ((void(*)(id, SEL, const id *, NSUInteger))orig)(self, _cmd, allocs, count);
    if (tl_internal_depth == 0 && count > 0) {
        NSNumber *cnt = objc_getAssociatedObject(self, &kMSightResSetCountKey);
        objc_setAssociatedObject(self, &kMSightResSetCountKey, @(cnt.unsignedLongLongValue + count), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
}

static void my_resSet_commit(id self, SEL _cmd) {
    IMP orig = table_get(&tbl_resSet_commit, object_getClass(self));
    ((void(*)(id, SEL))orig)(self, _cmd);
    if (tl_internal_depth == 0 && is_capturing()) {
        NSNumber *rid = objc_getAssociatedObject(self, &kMSightResSetIdKey);
        NSNumber *cnt = objc_getAssociatedObject(self, &kMSightResSetCountKey);
        uint64_t allocBytes = [self respondsToSelector:@selector(allocatedSize)]
            ? ((uint64_t(*)(id, SEL))(void *)objc_msgSend)(self, @selector(allocatedSize)) : 0;
        NSString *lbl = [self respondsToSelector:@selector(label)] ? [self performSelector:@selector(label)] : nil;
        os_unfair_lock_lock(&g_write_lock);
        ensure_trace_file_locked();
        if (g_trace_fp) {
            fprintf(g_trace_fp,
                    "{\"t\":\"residency\",\"pid\":%d,\"tid\":%llu,\"res_set_id\":%llu,\"ts_ns\":%llu,"
                    "\"alloc_count\":%llu,\"allocated_bytes\":%llu,\"label\":",
                    (int)getpid(), current_tid(),
                    rid ? rid.unsignedLongLongValue : 0ULL,
                    now_ns(),
                    cnt ? cnt.unsignedLongLongValue : 0ULL,
                    allocBytes);
            json_write_escaped(g_trace_fp, lbl ? lbl.UTF8String : NULL);
            fputs("}\n", g_trace_fp);
        }
        os_unfair_lock_unlock(&g_write_lock);
    }
}

static id my_dev_newResSet(id self, SEL _cmd, id desc, NSError **err) {
    IMP orig = table_get(&tbl_dev_newResSet, object_getClass(self));
    id rs = ((id(*)(id, SEL, id, NSError **))orig)(self, _cmd, desc, err);
    if (rs && tl_internal_depth == 0) {
        hook_residency_set_class(object_getClass(rs));
        uint64_t rid = atomic_fetch_add_explicit(&g_next_res_set_id, 1, memory_order_relaxed);
        objc_setAssociatedObject(rs, &kMSightResSetIdKey, @(rid), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return rs;
}

/* MTLSharedEvent CPU-side hooks */
static void my_sharedEv_setSigVal(id self, SEL _cmd, uint64_t val) {
    IMP orig = table_get(&tbl_sharedEv_setSigVal, object_getClass(self));
    ((void(*)(id, SEL, uint64_t))orig)(self, _cmd, val);
    if (tl_internal_depth == 0 && is_capturing()) {
        uint64_t eid = get_or_assign_event_id(self);
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "{\"t\":\"shared_ev\",\"pid\":%d,\"tid\":%llu,\"ev_id\":%llu,\"op\":\"cpu_signal\",\"val\":%llu,\"ts_ns\":%llu}",
                 (int)getpid(), current_tid(), eid, (unsigned long long)val, now_ns());
        write_raw_line(buf);
    }
}

static void my_sharedEv_notify(id self, SEL _cmd, id listener, uint64_t val, MTLSharedEventNotificationBlock blk) {
    IMP orig = table_get(&tbl_sharedEv_notify, object_getClass(self));
    if (tl_internal_depth == 0 && is_capturing()) {
        uint64_t eid = get_or_assign_event_id(self);
        uint64_t regNs = now_ns();
        MTLSharedEventNotificationBlock wrapped = ^(id<MTLSharedEvent> ev, uint64_t firedVal) {
            if (is_capturing()) {
                char buf[256];
                snprintf(buf, sizeof(buf),
                         "{\"t\":\"shared_ev\",\"pid\":%d,\"tid\":%llu,\"ev_id\":%llu,\"op\":\"cpu_notify\","
                         "\"val\":%llu,\"reg_ns\":%llu,\"ts_ns\":%llu}",
                         (int)getpid(), current_tid(), eid, (unsigned long long)firedVal, regNs, now_ns());
                write_raw_line(buf);
            }
            if (blk) blk(ev, firedVal);
        };
        ((void(*)(id, SEL, id, uint64_t, id))orig)(self, _cmd, listener, val, wrapped);
        return;
    }
    ((void(*)(id, SEL, id, uint64_t, id))orig)(self, _cmd, listener, val, blk);
}

static id my_dev_newSharedEv(id self, SEL _cmd) {
    IMP orig = table_get(&tbl_dev_newSharedEv, object_getClass(self));
    id ev = ((id(*)(id, SEL))orig)(self, _cmd);
    if (ev && tl_internal_depth == 0) {
        hook_shared_event_class(object_getClass(ev));
    }
    return ev;
}

static id my_dev_newBuf_len(id self, SEL _cmd, NSUInteger length, MTLResourceOptions opts) {
    IMP orig = table_get(&tbl_dev_newBuf_len, object_getClass(self));
    id b = ((id(*)(id, SEL, NSUInteger, MTLResourceOptions))orig)(self, _cmd, length, opts);
    if (b) {
        if (tl_internal_depth == 0) hook_buffer_class(object_getClass(b));
        track_buffer_alloc(self, b, length, opts, "empty");
    }
    return b;
}

static id my_dev_newBuf_bytes(id self, SEL _cmd, const void *ptr, NSUInteger length, MTLResourceOptions opts) {
    IMP orig = table_get(&tbl_dev_newBuf_bytes, object_getClass(self));
    id b = ((id(*)(id, SEL, const void *, NSUInteger, MTLResourceOptions))orig)(self, _cmd, ptr, length, opts);
    if (b) {
        if (tl_internal_depth == 0) hook_buffer_class(object_getClass(b));
        track_buffer_alloc(self, b, length, opts, "bytes");
    }
    return b;
}

static id my_dev_newBuf_nocopy(id self, SEL _cmd, void *ptr, NSUInteger length, MTLResourceOptions opts,
                               void (^dealloc)(void *, NSUInteger)) {
    IMP orig = table_get(&tbl_dev_newBuf_nocopy, object_getClass(self));
    id b = ((id(*)(id, SEL, void *, NSUInteger, MTLResourceOptions, id))orig)(self, _cmd, ptr, length, opts, dealloc);
    if (b) {
        if (tl_internal_depth == 0) hook_buffer_class(object_getClass(b));
        track_buffer_alloc(self, b, length, opts, "nocopy");
    }
    return b;
}

static id my_heap_newBuf(id self, SEL _cmd, NSUInteger length, MTLResourceOptions opts) {
    IMP orig = table_get(&tbl_heap_newBuf, object_getClass(self));
    id b = ((id(*)(id, SEL, NSUInteger, MTLResourceOptions))orig)(self, _cmd, length, opts);
    if (b && tl_internal_depth == 0) {
        hook_buffer_class(object_getClass(b));
        id<MTLDevice> dev = [(id<MTLHeap>)self device];
        track_buffer_alloc(dev, b, length, opts, "heap_buf");
    }
    return b;
}

static id my_heap_newBufOff(id self, SEL _cmd, NSUInteger length, MTLResourceOptions opts, NSUInteger offset) {
    IMP orig = table_get(&tbl_heap_newBufOff, object_getClass(self));
    id b = ((id(*)(id, SEL, NSUInteger, MTLResourceOptions, NSUInteger))orig)(self, _cmd, length, opts, offset);
    if (b && tl_internal_depth == 0) {
        hook_buffer_class(object_getClass(b));
        id<MTLDevice> dev = [(id<MTLHeap>)self device];
        track_buffer_alloc(dev, b, length, opts, "heap_buf");
    }
    return b;
}

static id my_dev_newHeap(id self, SEL _cmd, MTLHeapDescriptor *desc) {
    IMP orig = table_get(&tbl_dev_newHeap, object_getClass(self));
    id h = ((id(*)(id, SEL, id))orig)(self, _cmd, desc);
    if (h) {
        if (tl_internal_depth == 0) hook_heap_class(object_getClass(h));
        if (desc) track_buffer_alloc(self, h, desc.size, desc.resourceOptions, "heap");
    }
    return h;
}

static id my_dev_newAccelSize(id self, SEL _cmd, NSUInteger size) {
    IMP orig = table_get(&tbl_dev_newAccelSize, object_getClass(self));
    id a = ((id(*)(id, SEL, NSUInteger))orig)(self, _cmd, size);
    if (a) track_buffer_alloc(self, a, size, MTLResourceStorageModePrivate, "accel_struct");
    return a;
}

static id my_dev_newAccelDesc(id self, SEL _cmd, MTLAccelerationStructureDescriptor *desc) {
    IMP orig = table_get(&tbl_dev_newAccelDesc, object_getClass(self));
    id a = ((id(*)(id, SEL, id))orig)(self, _cmd, desc);
    if (a) {
        NSUInteger sz = [a respondsToSelector:@selector(size)]
            ? ((NSUInteger(*)(id, SEL))(void *)objc_msgSend)(a, @selector(size))
            : 0;
        track_buffer_alloc(self, a, sz, MTLResourceStorageModePrivate, "accel_struct");
    }
    return a;
}

/* Metal 4 Device Hooks */
static id my_dev_newMTL4Queue(id self, SEL _cmd) {
    IMP orig = table_get(&tbl_dev_newMTL4Queue, object_getClass(self));
    id q = ((id(*)(id, SEL))orig)(self, _cmd);
    if (q && tl_internal_depth == 0) {
        hook_mtl4_queue_class(object_getClass(q));
        uint64_t qid = atomic_fetch_add_explicit(&g_next_queue_id, 1, memory_order_relaxed);
        objc_setAssociatedObject(q, &kMSightQueueKey, @(qid), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return q;
}

static id my_dev_newMTL4QueueDesc(id self, SEL _cmd, id desc, NSError **err) {
    IMP orig = table_get(&tbl_dev_newMTL4QueueDesc, object_getClass(self));
    id q = ((id(*)(id, SEL, id, NSError **))orig)(self, _cmd, desc, err);
    if (q && tl_internal_depth == 0) {
        hook_mtl4_queue_class(object_getClass(q));
        uint64_t qid = atomic_fetch_add_explicit(&g_next_queue_id, 1, memory_order_relaxed);
        objc_setAssociatedObject(q, &kMSightQueueKey, @(qid), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return q;
}

static id my_dev_newMTL4CB(id self, SEL _cmd) {
    IMP orig = table_get(&tbl_dev_newMTL4CB, object_getClass(self));
    id cb = ((id(*)(id, SEL))orig)(self, _cmd);
    if (cb && tl_internal_depth == 0) {
        hook_mtl4_cb_class(object_getClass(cb));
    }
    return cb;
}

static id my_dev_newMTL4ArgTable(id self, SEL _cmd, id desc, NSError **err) {
    IMP orig = table_get(&tbl_dev_newMTL4ArgTable, object_getClass(self));
    id at = ((id(*)(id, SEL, id, NSError **))orig)(self, _cmd, desc, err);
    if (at && tl_internal_depth == 0) {
        hook_mtl4_arg_table_class(object_getClass(at));
        MSightArgTableState *st = [MSightArgTableState new];
        st.maxBufs = 31;
        st.maxTexs = 128;
        st.maxSamplers = 16;
        objc_setAssociatedObject(at, &kMSightArgTableKey, st, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return at;
}

static id my_dev_newMTL4Compiler(id self, SEL _cmd, id desc, NSError **err) {
    IMP orig = table_get(&tbl_dev_newMTL4Compiler, object_getClass(self));
    id comp = ((id(*)(id, SEL, id, NSError **))orig)(self, _cmd, desc, err);
    if (comp && tl_internal_depth == 0) {
        hook_mtl4_compiler_class(object_getClass(comp));
    }
    return comp;
}

/* ============================================================================
 * Hooked Metal 3 CommandQueue & CommandBuffer Methods
 * ============================================================================ */

static void attach_cb_rec(id<MTLCommandQueue> q, id<MTLCommandBuffer> cb) {
    if (!cb || tl_internal_depth > 0) return;
    hook_cb_class(object_getClass(cb));

    NSNumber *qNum = objc_getAssociatedObject(q, &kMSightQueueKey);
    uint64_t qid = qNum ? qNum.unsignedLongLongValue : 0;
    if (qid == 0) {
        qid = atomic_fetch_add_explicit(&g_next_queue_id, 1, memory_order_relaxed);
        objc_setAssociatedObject(q, &kMSightQueueKey, @(qid), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }

    MSightCBRec *rec = [MSightCBRec new];
    rec.cbId = atomic_fetch_add_explicit(&g_next_cb_id, 1, memory_order_relaxed);
    rec.queueId = qid;
    rec.tid = current_tid();
    rec.createdNs = now_ns();
    rec.captured = NO;
    {
        uint64_t cid = 0, pcid = 0;
        NSString *ar = nil, *rq = nil;
        snapshot_causal_context(&cid, &pcid, &ar, &rq);
        rec.corrId = cid;
        rec.parentCorrId = pcid;
        rec.activeRange = ar;
        rec.reqId = rq;
    }
    objc_setAssociatedObject(cb, &kMSightCBKey, rec, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static id my_q_cb(id self, SEL _cmd) {
    if (tl_internal_depth == 0) gputrace_before_cb_create([(id<MTLCommandQueue>)self device]);
    IMP orig = table_get(&tbl_q_cb, object_getClass(self));
    id<MTLCommandBuffer> cb = ((id(*)(id, SEL))orig)(self, _cmd);
    attach_cb_rec(self, cb);
    return cb;
}

static id my_q_cbUnretained(id self, SEL _cmd) {
    if (tl_internal_depth == 0) gputrace_before_cb_create([(id<MTLCommandQueue>)self device]);
    IMP orig = table_get(&tbl_q_cbUnretained, object_getClass(self));
    id<MTLCommandBuffer> cb = ((id(*)(id, SEL))orig)(self, _cmd);
    attach_cb_rec(self, cb);
    return cb;
}

static id my_q_cbDesc(id self, SEL _cmd, MTLCommandBufferDescriptor *desc) {
    if (tl_internal_depth == 0) gputrace_before_cb_create([(id<MTLCommandQueue>)self device]);
    IMP orig = table_get(&tbl_q_cbDesc, object_getClass(self));
    id<MTLCommandBuffer> cb = ((id(*)(id, SEL, id))orig)(self, _cmd, desc);
    attach_cb_rec(self, cb);
    return cb;
}

static id create_instrumented_compute_encoder(id<MTLCommandBuffer> cb,
                                              MTLComputePassDescriptor *userDesc,
                                              MTLDispatchType dispatchType) {
    MSightCBRec *cbRec = objc_getAssociatedObject(cb, &kMSightCBKey);
    BOOL capture = (cbRec && tl_internal_depth == 0 && (cbRec.captured || is_capturing()));
    if (capture && !cbRec.captured) {
        cbRec.captured = YES;
        cbRec.createdNs = now_ns();
    }

    id<MTLCounterSampleBuffer> sb = nil;
    NSUInteger sIdx = 0, eIdx = 0;
    BOOL hasSamples = NO;

    MTLComputePassDescriptor *desc = userDesc;
    if (capture) {
        if (!desc) {
            desc = [MTLComputePassDescriptor computePassDescriptor];
            desc.dispatchType = dispatchType;
        }
        if (desc.sampleBufferAttachments[0].sampleBuffer == nil) {
            hasSamples = alloc_timestamp_pair(cb.device, &sb, &sIdx, &eIdx);
            if (hasSamples) {
                desc.sampleBufferAttachments[0].sampleBuffer = sb;
                desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = sIdx;
                desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = eIdx;
            }
        }
    }

    id<MTLComputeCommandEncoder> enc = nil;
    IMP origDesc = table_get(&tbl_cb_computeEncDesc, object_getClass(cb));
    if (desc && origDesc) {
        tl_internal_depth++;
        enc = ((id(*)(id, SEL, id))origDesc)(cb, @selector(computeCommandEncoderWithDescriptor:), desc);
        tl_internal_depth--;
    } else {
        IMP origPlain = table_get(&tbl_cb_computeEncDisp, object_getClass(cb));
        tl_internal_depth++;
        enc = ((id(*)(id, SEL, MTLDispatchType))origPlain)(cb, @selector(computeCommandEncoderWithDispatchType:), dispatchType);
        tl_internal_depth--;
    }

    if (!enc) return nil;
    hook_compute_enc_class(object_getClass(enc));

    if (!capture) return enc;

    MSightEncoderRec *encRec = [MSightEncoderRec new];
    encRec.encId = atomic_fetch_add_explicit(&g_next_enc_id, 1, memory_order_relaxed);
    encRec.cbId = cbRec.cbId;
    encRec.kind = @"compute";
    encRec.dispatchType = desc ? desc.dispatchType : dispatchType;
    encRec.cpuStartNs = now_ns();
    encRec.sampleBuffer = sb;
    encRec.startSampleIdx = sIdx;
    encRec.endSampleIdx = eIdx;
    encRec.hasCounterSamples = hasSamples;
    encRec.splitMode = atomic_load_explicit(&g_per_dispatch, memory_order_relaxed);

    @synchronized(cbRec) {
        [cbRec.encoders addObject:encRec];
    }

    if (encRec.splitMode) {
        return [[MSightComputeEncoderProxy alloc] initWithRealEncoder:enc
                                                             parentCB:cb
                                                                cbRec:cbRec
                                                               encRec:encRec
                                                         dispatchType:encRec.dispatchType];
    } else {
        objc_setAssociatedObject(enc, &kMSightEncKey, encRec, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        return enc;
    }
}

static id my_cb_computeEnc(id self, SEL _cmd) {
    if (tl_internal_depth > 0) {
        IMP orig = table_get(&tbl_cb_computeEnc, object_getClass(self));
        return ((id(*)(id, SEL))orig)(self, _cmd);
    }
    return create_instrumented_compute_encoder(self, nil, MTLDispatchTypeSerial);
}

static id my_cb_computeEncDisp(id self, SEL _cmd, MTLDispatchType dtype) {
    if (tl_internal_depth > 0) {
        IMP orig = table_get(&tbl_cb_computeEncDisp, object_getClass(self));
        return ((id(*)(id, SEL, MTLDispatchType))orig)(self, _cmd, dtype);
    }
    return create_instrumented_compute_encoder(self, nil, dtype);
}

static id my_cb_computeEncDesc(id self, SEL _cmd, MTLComputePassDescriptor *desc) {
    if (tl_internal_depth > 0) {
        IMP orig = table_get(&tbl_cb_computeEncDesc, object_getClass(self));
        return ((id(*)(id, SEL, id))orig)(self, _cmd, desc);
    }
    MTLComputePassDescriptor *copy = desc ? [desc copy] : nil;
    return create_instrumented_compute_encoder(self, copy, desc ? desc.dispatchType : MTLDispatchTypeSerial);
}

static id create_instrumented_blit_encoder(id<MTLCommandBuffer> cb, MTLBlitPassDescriptor *userDesc) {
    MSightCBRec *cbRec = objc_getAssociatedObject(cb, &kMSightCBKey);
    BOOL capture = (cbRec && tl_internal_depth == 0 && (cbRec.captured || is_capturing()));
    if (capture && !cbRec.captured) {
        cbRec.captured = YES;
        cbRec.createdNs = now_ns();
    }

    id<MTLCounterSampleBuffer> sb = nil;
    NSUInteger sIdx = 0, eIdx = 0;
    BOOL hasSamples = NO;
    MTLBlitPassDescriptor *desc = userDesc;

    if (capture) {
        if (!desc) desc = [MTLBlitPassDescriptor blitPassDescriptor];
        if (desc.sampleBufferAttachments[0].sampleBuffer == nil) {
            hasSamples = alloc_timestamp_pair(cb.device, &sb, &sIdx, &eIdx);
            if (hasSamples) {
                desc.sampleBufferAttachments[0].sampleBuffer = sb;
                desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = sIdx;
                desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = eIdx;
            }
        }
    }

    id<MTLBlitCommandEncoder> enc = nil;
    IMP origDesc = table_get(&tbl_cb_blitEncDesc, object_getClass(cb));
    if (desc && origDesc) {
        tl_internal_depth++;
        enc = ((id(*)(id, SEL, id))origDesc)(cb, @selector(blitCommandEncoderWithDescriptor:), desc);
        tl_internal_depth--;
    } else {
        IMP origPlain = table_get(&tbl_cb_blitEnc, object_getClass(cb));
        tl_internal_depth++;
        enc = ((id(*)(id, SEL))origPlain)(cb, @selector(blitCommandEncoder));
        tl_internal_depth--;
    }

    if (!enc) return nil;
    hook_blit_enc_class(object_getClass(enc));

    if (capture) {
        MSightEncoderRec *encRec = [MSightEncoderRec new];
        encRec.encId = atomic_fetch_add_explicit(&g_next_enc_id, 1, memory_order_relaxed);
        encRec.cbId = cbRec.cbId;
        encRec.kind = @"blit";
        encRec.cpuStartNs = now_ns();
        encRec.sampleBuffer = sb;
        encRec.startSampleIdx = sIdx;
        encRec.endSampleIdx = eIdx;
        encRec.hasCounterSamples = hasSamples;
        @synchronized(cbRec) {
            [cbRec.encoders addObject:encRec];
        }
        objc_setAssociatedObject(enc, &kMSightEncKey, encRec, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return enc;
}

static id my_cb_blitEnc(id self, SEL _cmd) {
    if (tl_internal_depth > 0) {
        IMP orig = table_get(&tbl_cb_blitEnc, object_getClass(self));
        return ((id(*)(id, SEL))orig)(self, _cmd);
    }
    return create_instrumented_blit_encoder(self, nil);
}

static id my_cb_blitEncDesc(id self, SEL _cmd, MTLBlitPassDescriptor *desc) {
    if (tl_internal_depth > 0) {
        IMP orig = table_get(&tbl_cb_blitEncDesc, object_getClass(self));
        return ((id(*)(id, SEL, id))orig)(self, _cmd, desc);
    }
    MTLBlitPassDescriptor *copy = desc ? [desc copy] : nil;
    return create_instrumented_blit_encoder(self, copy);
}

static void my_cb_commit(id self, SEL _cmd) {
    MSightCBRec *rec = (tl_internal_depth == 0) ? objc_getAssociatedObject(self, &kMSightCBKey) : nil;
    if (rec && rec.captured) {
        uint64_t t = now_ns();
        rec.commitNs = t;
        rec.inflightAtCommit = atomic_fetch_add_explicit(&g_inflight_cbs, 1, memory_order_relaxed);
        if (rec.corrId == 0) {
            uint64_t cid = 0, pcid = 0;
            NSString *ar = nil, *rq = nil;
            snapshot_causal_context(&cid, &pcid, &ar, &rq);
            rec.corrId = cid;
            rec.parentCorrId = pcid;
            rec.activeRange = ar;
            rec.reqId = rq;
        }
        if (atomic_load_explicit(&g_native_stacks, memory_order_relaxed)) {
            uint64_t lastEnd = atomic_load_explicit(&g_last_cb_gpu_end_ns, memory_order_relaxed);
            if (lastEnd == 0 || (t > lastEnd && (t - lastEnd) > 200000ULL)) {
                rec.nativeStack = capture_native_stack(16);
            }
        }
        maybe_emit_mem_snapshot([(id<MTLCommandBuffer>)self device], false);
        maybe_emit_clock_anchor([(id<MTLCommandBuffer>)self device], false);
        if (!rec.completedHandlerInstalled) {
            rec.completedHandlerInstalled = YES;
            id<MTLCommandBuffer> cb = self;
            tl_internal_depth++;
            [cb addScheduledHandler:^(id<MTLCommandBuffer> scheduledCB) {
                (void)scheduledCB;
                rec.scheduledNs = now_ns();
            }];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> completedCB) {
                emit_completed_cb(completedCB, rec);
            }];
            tl_internal_depth--;
        }
    }
    IMP orig = table_get(&tbl_cb_commit, object_getClass(self));
    ((void(*)(id, SEL))orig)(self, _cmd);
    if (tl_internal_depth == 0) gputrace_after_cb_commit();
}

static void my_cb_waitCompleted(id self, SEL _cmd) {
    MSightCBRec *rec = (tl_internal_depth == 0) ? objc_getAssociatedObject(self, &kMSightCBKey) : nil;
    uint64_t t0 = rec ? now_ns() : 0;
    IMP orig = table_get(&tbl_cb_waitCompleted, object_getClass(self));
    ((void(*)(id, SEL))orig)(self, _cmd);
    if (rec && rec.captured) {
        uint64_t t1 = now_ns();
        rec.waitStartNs = t0;
        rec.waitEndNs = t1;
        rec.waitKind = @"completed";
        /* Emit a dedicated sync event because Metal fires addCompletedHandler:
         * before waitUntilCompleted returns, so the CB record is already serialized. */
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "{\"t\":\"sync\",\"pid\":%d,\"tid\":%llu,\"cb_id\":%llu,"
                 "\"wait_start_ns\":%llu,\"wait_end_ns\":%llu,\"wait_kind\":\"completed\"}",
                 (int)getpid(), current_tid(), rec.cbId, t0, t1);
        write_raw_line(buf);
    }
}

static void my_cb_waitScheduled(id self, SEL _cmd) {
    MSightCBRec *rec = (tl_internal_depth == 0) ? objc_getAssociatedObject(self, &kMSightCBKey) : nil;
    uint64_t t0 = rec ? now_ns() : 0;
    IMP orig = table_get(&tbl_cb_waitScheduled, object_getClass(self));
    ((void(*)(id, SEL))orig)(self, _cmd);
    if (rec && rec.captured) {
        uint64_t t1 = now_ns();
        if (rec.waitStartNs == 0) {
            rec.waitStartNs = t0;
            rec.waitEndNs = t1;
            rec.waitKind = @"scheduled";
        }
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "{\"t\":\"sync\",\"pid\":%d,\"tid\":%llu,\"cb_id\":%llu,"
                 "\"wait_start_ns\":%llu,\"wait_end_ns\":%llu,\"wait_kind\":\"scheduled\"}",
                 (int)getpid(), current_tid(), rec.cbId, t0, t1);
        write_raw_line(buf);
    }
}

/* ============================================================================
 * Hooked Metal 3 Compute & Blit Encoder Methods
 * ============================================================================ */

static void my_enc_setPSO(id self, SEL _cmd, id<MTLComputePipelineState> pso) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightPSOInfo *info = pso ? objc_getAssociatedObject(pso, &kMSightPSOKey) : nil;
            if (!info && pso) {
                info = [MSightPSOInfo new];
                info.name = pso.label ?: @"unknown_kernel";
                info.maxThreadsPerTG = pso.maxTotalThreadsPerThreadgroup;
                info.simdWidth = pso.threadExecutionWidth;
                info.staticTGMem = pso.staticThreadgroupMemoryLength;
            }
            rec.currentPSO = info;
        }
    }
    IMP orig = table_get(&tbl_enc_setPSO, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, pso);
}

static void my_enc_setBuf(id self, SEL _cmd, id<MTLBuffer> buf, NSUInteger offset, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 32) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            rec->_bufBound[idx] = (buf != nil);
            rec->_bufSizes[idx] = buf ? buf.length : 0;
        }
    }
    IMP orig = table_get(&tbl_enc_setBuf, object_getClass(self));
    ((void(*)(id, SEL, id, NSUInteger, NSUInteger))orig)(self, _cmd, buf, offset, idx);
}

static void my_enc_setBufs(id self, SEL _cmd, const id<MTLBuffer> *bufs, const NSUInteger *offsets, NSRange range) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            for (NSUInteger i = 0; i < range.length; i++) {
                NSUInteger idx = range.location + i;
                if (idx < 32) {
                    rec->_bufBound[idx] = (bufs[i] != nil);
                    rec->_bufSizes[idx] = bufs[i] ? bufs[i].length : 0;
                }
            }
        }
    }
    IMP orig = table_get(&tbl_enc_setBufs, object_getClass(self));
    ((void(*)(id, SEL, const id *, const NSUInteger *, NSRange))orig)(self, _cmd, bufs, offsets, range);
}

static void my_enc_setBytes(id self, SEL _cmd, const void *bytes, NSUInteger len, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 32) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            rec->_bufBound[idx] = NO;
            rec->_bufSizes[idx] = 0;
        }
    }
    IMP orig = table_get(&tbl_enc_setBytes, object_getClass(self));
    ((void(*)(id, SEL, const void *, NSUInteger, NSUInteger))orig)(self, _cmd, bytes, len, idx);
}

static void my_enc_setTGMem(id self, SEL _cmd, NSUInteger len, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 32) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) rec->_tgMemByIdx[idx] = len;
    }
    IMP orig = table_get(&tbl_enc_setTGMem, object_getClass(self));
    ((void(*)(id, SEL, NSUInteger, NSUInteger))orig)(self, _cmd, len, idx);
}

static void my_enc_setTex(id self, SEL _cmd, id<MTLTexture> tex, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 32) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) rec->_texBound[idx] = (tex != nil);
    }
    IMP orig = table_get(&tbl_enc_setTex, object_getClass(self));
    ((void(*)(id, SEL, id, NSUInteger))orig)(self, _cmd, tex, idx);
}

static void my_enc_setTexs(id self, SEL _cmd, const id<MTLTexture> *texs, NSRange range) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            for (NSUInteger i = 0; i < range.length; i++) {
                NSUInteger idx = range.location + i;
                if (idx < 32) rec->_texBound[idx] = (texs[i] != nil);
            }
        }
    }
    IMP orig = table_get(&tbl_enc_setTexs, object_getClass(self));
    ((void(*)(id, SEL, const id *, NSRange))orig)(self, _cmd, texs, range);
}

static void my_enc_setSampler(id self, SEL _cmd, id<MTLSamplerState> smp, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 16) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) rec->_samplerBound[idx] = (smp != nil);
    }
    IMP orig = table_get(&tbl_enc_setSampler, object_getClass(self));
    ((void(*)(id, SEL, id, NSUInteger))orig)(self, _cmd, smp, idx);
}

static void my_cb_signalEv(id self, SEL _cmd, id<MTLEvent> ev, uint64_t val) {
    if (tl_internal_depth == 0 && ev) {
        MSightCBRec *rec = objc_getAssociatedObject(self, &kMSightCBKey);
        if (rec) {
            MSightEventOp *op = [MSightEventOp new];
            op.op = @"signal";
            op.evId = get_or_assign_event_id(ev);
            op.value = val;
            op.tsNs = now_ns();
            @synchronized(rec) { [rec.eventOps addObject:op]; }
        }
    }
    IMP orig = table_get(&tbl_cb_signalEv, object_getClass(self));
    ((void(*)(id, SEL, id, uint64_t))orig)(self, _cmd, ev, val);
}

static void my_cb_waitEv(id self, SEL _cmd, id<MTLEvent> ev, uint64_t val) {
    if (tl_internal_depth == 0 && ev) {
        MSightCBRec *rec = objc_getAssociatedObject(self, &kMSightCBKey);
        if (rec) {
            MSightEventOp *op = [MSightEventOp new];
            op.op = @"wait";
            op.evId = get_or_assign_event_id(ev);
            op.value = val;
            op.tsNs = now_ns();
            @synchronized(rec) { [rec.eventOps addObject:op]; }
        }
    }
    IMP orig = table_get(&tbl_cb_waitEv, object_getClass(self));
    ((void(*)(id, SEL, id, uint64_t))orig)(self, _cmd, ev, val);
}

static void my_enc_updateFence(id self, SEL _cmd, id<MTLFence> fence) {
    if (tl_internal_depth == 0 && fence) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightFenceOp *fo = [MSightFenceOp new];
            fo.op = @"update";
            fo.fenceId = get_or_assign_fence_id(fence);
            [rec.fenceOps addObject:fo];
        }
    }
    IMP orig = table_get(&tbl_enc_updateFence, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, fence);
}

static void my_enc_waitFence(id self, SEL _cmd, id<MTLFence> fence) {
    if (tl_internal_depth == 0 && fence) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightFenceOp *fo = [MSightFenceOp new];
            fo.op = @"wait";
            fo.fenceId = get_or_assign_fence_id(fence);
            [rec.fenceOps addObject:fo];
        }
    }
    IMP orig = table_get(&tbl_enc_waitFence, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, fence);
}

static MSightDispatchRec *log_dispatch_on_rec(MSightEncoderRec *rec, MTLSize g, MTLSize tg, BOOL byThreads, BOOL indirect) {
    MSightDispatchRec *d = [MSightDispatchRec new];
    MSightPSOInfo *info = rec.currentPSO;
    d.kernelName = info.name ?: @"unknown_kernel";
    d.configSig = info ? info.configSig : nil;
    d.psoId = info ? info.psoId : 0;
    d.fnConstHash = info ? info.fnConstHash : 0;
    d.persistentTGHint = info ? info.persistentTGHint : 0;
    d.gx = g.width; d.gy = g.height; d.gz = g.depth;
    d.tx = tg.width; d.ty = tg.height; d.tz = tg.depth;
    d.totalThreads = byThreads
        ? (g.width * g.height * g.depth)
        : (g.width * g.height * g.depth) * (tg.width * tg.height * tg.depth);
    d.simdWidth = info ? info.simdWidth : 32;
    d.maxThreadsPerTG = info ? info.maxThreadsPerTG : 1024;
    d.tgMemBytes = (info ? info.staticTGMem : 0) + [rec totalTGMemBytes];
    if (rec.currentArgTable) {
        /* Metal 4 MTL4ArgumentTable bindings: resolve tracked GPU address ranges safely */
        MSightArgTableState *st = rec.currentArgTable;
        NSUInteger bufs = 0, texs = 0, smps = 0, untracked = 0;
        uint64_t bytes = 0;
        for (int i = 0; i < 32; i++) {
            if (st->_bufBound[i]) {
                bufs++;
                AddrLookupResult lr = live_buf_lookup_addr(st->_bufAddrs[i]);
                if (lr.found) {
                    bytes += lr.remaining_bytes;
                } else {
                    untracked++;
                }
            } else if (st->_resBound[i]) {
                bufs++;
            }
        }
        for (int i = 0; i < 128; i++) if (st->_texBound[i]) texs++;
        for (int i = 0; i < 16; i++) if (st->_samplerBound[i]) smps++;
        d.boundBufCount = bufs;
        d.boundTexCount = texs;
        d.boundSamplerCount = smps;
        d.boundBytes = bytes;
        d.untrackedAddrCount = untracked;
    } else {
        d.boundBufCount = [rec totalBoundBufCount];
        d.boundTexCount = [rec totalBoundTexCount];
        d.boundSamplerCount = [rec totalBoundSamplerCount];
        d.boundBytes = [rec totalBoundBytes];
    }
    d.argCount = info ? info.argCount : 0;
    d.shaderSource = info ? info.shaderSource : nil;
    d.reflectionJSON = info ? info.reflectionJSON : nil;
    d.byThreads = byThreads;
    d.indirect = indirect;
    [rec.dispatches addObject:d];
    return d;
}

static void my_enc_dispatchTG(id self, SEL _cmd, MTLSize g, MTLSize tg) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) log_dispatch_on_rec(rec, g, tg, NO, NO);
    }
    IMP orig = table_get(&tbl_enc_dispatchTG, object_getClass(self));
    ((void(*)(id, SEL, MTLSize, MTLSize))orig)(self, _cmd, g, tg);
}

static void my_enc_dispatchT(id self, SEL _cmd, MTLSize t, MTLSize tg) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) log_dispatch_on_rec(rec, t, tg, YES, NO);
    }
    IMP orig = table_get(&tbl_enc_dispatchT, object_getClass(self));
    ((void(*)(id, SEL, MTLSize, MTLSize))orig)(self, _cmd, t, tg);
}

static void my_enc_dispatchIndirect(id self, SEL _cmd, id<MTLBuffer> ib, NSUInteger off, MTLSize tg) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightDispatchRec *dr = log_dispatch_on_rec(rec, MTLSizeMake(0, 0, 0), tg, NO, YES);
            dr.indirectBuf = ib;
            dr.indirectOffset = off;
        }
    }
    IMP orig = table_get(&tbl_enc_dispatchIndirect, object_getClass(self));
    ((void(*)(id, SEL, id, NSUInteger, MTLSize))orig)(self, _cmd, ib, off, tg);
}

static void my_enc_execICB(id self, SEL _cmd, id<MTLIndirectCommandBuffer> icb, NSRange range) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightDispatchRec *dr = log_dispatch_on_rec(rec, MTLSizeMake(range.length, 1, 1), MTLSizeMake(1, 1, 1), NO, YES);
            if (!rec.currentPSO && icb.label) dr.kernelName = icb.label;
            else if (!rec.currentPSO) dr.kernelName = @"indirect_command_buffer";
            dr.isICB = YES;
            dr.icbLoc = range.location;
            dr.icbLen = range.length;
        }
    }
    IMP orig = table_get(&tbl_enc_execICB, object_getClass(self));
    ((void(*)(id, SEL, id, NSRange))orig)(self, _cmd, icb, range);
}

static void my_enc_endEncoding(id self, SEL _cmd) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            rec.cpuEndNs = now_ns();
            if (!rec.label) rec.label = [(id<MTLCommandEncoder>)self label];
        }
    }
    IMP orig = table_get(&tbl_enc_endEncoding, object_getClass(self));
    ((void(*)(id, SEL))orig)(self, _cmd);
}

static void my_blit_copyBuf(id self, SEL _cmd, id<MTLBuffer> src, NSUInteger srcOff,
                            id<MTLBuffer> dst, NSUInteger dstOff, NSUInteger size) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightBlitRec *b = [MSightBlitRec new];
            b.op = @"copyBuffer";
            b.bytes = size;
            [rec.blits addObject:b];
        }
    }
    IMP orig = table_get(&tbl_blit_copyBuf, object_getClass(self));
    ((void(*)(id, SEL, id, NSUInteger, id, NSUInteger, NSUInteger))orig)(self, _cmd, src, srcOff, dst, dstOff, size);
}

static void my_blit_fillBuf(id self, SEL _cmd, id<MTLBuffer> buf, NSRange range, uint8_t val) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightBlitRec *b = [MSightBlitRec new];
            b.op = @"fillBuffer";
            b.bytes = range.length;
            [rec.blits addObject:b];
        }
    }
    IMP orig = table_get(&tbl_blit_fillBuf, object_getClass(self));
    ((void(*)(id, SEL, id, NSRange, uint8_t))orig)(self, _cmd, buf, range, val);
}

static void my_blit_endEncoding(id self, SEL _cmd) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            rec.cpuEndNs = now_ns();
            if (!rec.label) rec.label = [(id<MTLCommandEncoder>)self label];
        }
    }
    IMP orig = table_get(&tbl_blit_endEncoding, object_getClass(self));
    ((void(*)(id, SEL))orig)(self, _cmd);
}

/* ============================================================================
 * Hooked Metal 4 (MTL4*) CommandQueue, CommandBuffer & ComputeEncoder
 * ============================================================================ */

static void mtl4_begin_common(id cb) {
    if (!cb || tl_internal_depth > 0) return;
    MSightCBRec *rec = [MSightCBRec new];
    rec.cbId = atomic_fetch_add_explicit(&g_next_cb_id, 1, memory_order_relaxed);
    rec.queueId = 0;
    rec.tid = current_tid();
    rec.isMetal4 = YES;
    rec.createdNs = now_ns();
    rec.captured = is_capturing();
    {
        uint64_t cid = 0, pcid = 0;
        NSString *ar = nil, *rq = nil;
        snapshot_causal_context(&cid, &pcid, &ar, &rq);
        rec.corrId = cid;
        rec.parentCorrId = pcid;
        rec.activeRange = ar;
        rec.reqId = rq;
    }
    objc_setAssociatedObject(cb, &kMSightCBKey, rec, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static void my_mtl4cb_begin(id self, SEL _cmd, id allocator) {
    IMP orig = table_get(&tbl_mtl4cb_begin, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, allocator);
    mtl4_begin_common(self);
}

static void my_mtl4cb_beginOpts(id self, SEL _cmd, id allocator, id opts) {
    IMP orig = table_get(&tbl_mtl4cb_beginOpts, object_getClass(self));
    ((void(*)(id, SEL, id, id))orig)(self, _cmd, allocator, opts);
    mtl4_begin_common(self);
}

static void my_mtl4cb_end(id self, SEL _cmd) {
    IMP orig = table_get(&tbl_mtl4cb_end, object_getClass(self));
    ((void(*)(id, SEL))orig)(self, _cmd);
}

static id my_mtl4cb_computeEnc(id self, SEL _cmd) {
    IMP orig = table_get(&tbl_mtl4cb_computeEnc, object_getClass(self));
    id enc = ((id(*)(id, SEL))orig)(self, _cmd);
    if (!enc || tl_internal_depth > 0) return enc;
    hook_mtl4_compute_enc_class(object_getClass(enc));

    MSightCBRec *cbRec = objc_getAssociatedObject(self, &kMSightCBKey);
    if (cbRec && (cbRec.captured || is_capturing())) {
        cbRec.captured = YES;
        MSightEncoderRec *encRec = [MSightEncoderRec new];
        encRec.encId = atomic_fetch_add_explicit(&g_next_enc_id, 1, memory_order_relaxed);
        encRec.cbId = cbRec.cbId;
        encRec.kind = @"compute";
        encRec.cpuStartNs = now_ns();
        encRec.splitMode = atomic_load_explicit(&g_per_dispatch, memory_order_relaxed);
        encRec.perturbation = encRec.splitMode ? @"mtl4_precise_timestamp" : @"none";

        /* Write hardware GPU start timestamp into MTL4CounterHeap if supported */
        SEL selWriteTS = NSSelectorFromString(@"writeTimestampWithGranularity:intoHeap:atIndex:");
        if (g_has_mtl4_counter_heap && [enc respondsToSelector:selWriteTS]) {
            id<MTLDevice> dev = [self respondsToSelector:@selector(device)] ? [self performSelector:@selector(device)] : g_primary_device;
            id heap = nil;
            NSUInteger sIdx = 0, eIdx = 0;
            if (alloc_mtl4_timestamp_pair(dev, &heap, &sIdx, &eIdx)) {
                NSInteger gran = encRec.splitMode ? 1 : 0; /* 1=Precise, 0=Relaxed */
                tl_internal_depth++;
                ((void(*)(id, SEL, NSInteger, id, NSUInteger))(void *)objc_msgSend)(
                    enc, selWriteTS, gran, heap, sIdx);
                tl_internal_depth--;
                encRec.mtl4CounterHeap = heap;
                encRec.startSampleIdx = sIdx;
                encRec.endSampleIdx = eIdx;
                encRec.hasCounterSamples = YES;
            }
        }

        @synchronized(cbRec) {
            [cbRec.encoders addObject:encRec];
        }
        objc_setAssociatedObject(enc, &kMSightEncKey, encRec, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return enc;
}

static id my_mtl4cb_mlEnc(id self, SEL _cmd) {
    IMP orig = table_get(&tbl_mtl4cb_mlEnc, object_getClass(self));
    id enc = ((id(*)(id, SEL))orig)(self, _cmd);
    if (!enc || tl_internal_depth > 0) return enc;
    hook_mtl4_ml_enc_class(object_getClass(enc));

    MSightCBRec *cbRec = objc_getAssociatedObject(self, &kMSightCBKey);
    if (cbRec && (cbRec.captured || is_capturing())) {
        cbRec.captured = YES;
        MSightEncoderRec *encRec = [MSightEncoderRec new];
        encRec.encId = atomic_fetch_add_explicit(&g_next_enc_id, 1, memory_order_relaxed);
        encRec.cbId = cbRec.cbId;
        encRec.kind = @"mtl4_ml";
        encRec.label = @"MTL4MachineLearningEncoder";
        encRec.cpuStartNs = now_ns();
        encRec.perturbation = @"none";
        @synchronized(cbRec) {
            [cbRec.encoders addObject:encRec];
        }
        objc_setAssociatedObject(enc, &kMSightEncKey, encRec, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return enc;
}

static void my_mtl4ml_setPSO(id self, SEL _cmd, id pso) {
    if (tl_internal_depth == 0 && pso) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            NSString *lbl = [pso respondsToSelector:@selector(label)] ? [pso performSelector:@selector(label)] : nil;
            rec.mlPipelineName = lbl ?: @"mtl4_ml_network";
            SEL selHeapSz = NSSelectorFromString(@"intermediatesHeapSize");
            if ([pso respondsToSelector:selHeapSz]) {
                rec.mlIntermediatesBytes = ((NSUInteger(*)(id, SEL))(void *)objc_msgSend)(pso, selHeapSz);
            }
        }
    }
    IMP orig = table_get(&tbl_mtl4ml_setPSO, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, pso);
}

static void my_mtl4ml_setArgTable(id self, SEL _cmd, id at) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            rec.currentArgTable = at ? objc_getAssociatedObject(at, &kMSightArgTableKey) : nil;
        }
    }
    IMP orig = table_get(&tbl_mtl4ml_setArgTable, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, at);
}

static void my_mtl4ml_dispatch(id self, SEL _cmd, id<MTLHeap> heap) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightDispatchRec *d = log_dispatch_on_rec(rec, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1), NO, NO);
            d.kernelName = rec.mlPipelineName ?: @"mtl4_ml_network";
            if (heap && heap.size > 0) d.boundBytes += heap.size;
            else if (rec.mlIntermediatesBytes > 0) d.boundBytes += rec.mlIntermediatesBytes;
        }
    }
    IMP orig = table_get(&tbl_mtl4ml_dispatch, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, heap);
}

static void my_mtl4ml_end(id self, SEL _cmd) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) rec.cpuEndNs = now_ns();
    }
    IMP orig = table_get(&tbl_mtl4ml_end, object_getClass(self));
    ((void(*)(id, SEL))orig)(self, _cmd);
}

/* MTL4ArgumentTable Hooks */
static void my_mtl4at_setAddr(id self, SEL _cmd, uint64_t addr, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 32) {
        MSightArgTableState *st = objc_getAssociatedObject(self, &kMSightArgTableKey);
        if (st) {
            st->_bufAddrs[idx] = addr;
            st->_bufBound[idx] = (addr != 0);
            st->_resBound[idx] = NO;
        }
    }
    IMP orig = table_get(&tbl_mtl4at_setAddr, object_getClass(self));
    ((void(*)(id, SEL, uint64_t, NSUInteger))orig)(self, _cmd, addr, idx);
}

static void my_mtl4at_setAddrStride(id self, SEL _cmd, uint64_t addr, NSUInteger stride, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 32) {
        MSightArgTableState *st = objc_getAssociatedObject(self, &kMSightArgTableKey);
        if (st) {
            st->_bufAddrs[idx] = addr;
            st->_bufBound[idx] = (addr != 0);
            st->_resBound[idx] = NO;
        }
    }
    IMP orig = table_get(&tbl_mtl4at_setAddrStride, object_getClass(self));
    ((void(*)(id, SEL, uint64_t, NSUInteger, NSUInteger))orig)(self, _cmd, addr, stride, idx);
}

static void my_mtl4at_setRes(id self, SEL _cmd, MTLResourceID resID, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 32) {
        MSightArgTableState *st = objc_getAssociatedObject(self, &kMSightArgTableKey);
        if (st) {
            st->_resBound[idx] = (resID._impl != 0);
            st->_bufBound[idx] = NO;
        }
    }
    IMP orig = table_get(&tbl_mtl4at_setRes, object_getClass(self));
    ((void(*)(id, SEL, MTLResourceID, NSUInteger))orig)(self, _cmd, resID, idx);
}

static void my_mtl4at_setTex(id self, SEL _cmd, MTLResourceID resID, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 128) {
        MSightArgTableState *st = objc_getAssociatedObject(self, &kMSightArgTableKey);
        if (st) st->_texBound[idx] = (resID._impl != 0);
    }
    IMP orig = table_get(&tbl_mtl4at_setTex, object_getClass(self));
    ((void(*)(id, SEL, MTLResourceID, NSUInteger))orig)(self, _cmd, resID, idx);
}

static void my_mtl4at_setSampler(id self, SEL _cmd, MTLResourceID resID, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 16) {
        MSightArgTableState *st = objc_getAssociatedObject(self, &kMSightArgTableKey);
        if (st) st->_samplerBound[idx] = (resID._impl != 0);
    }
    IMP orig = table_get(&tbl_mtl4at_setSampler, object_getClass(self));
    ((void(*)(id, SEL, MTLResourceID, NSUInteger))orig)(self, _cmd, resID, idx);
}

/* MTL4Compiler Hooks */
static void tag_mtl4_pso_from_desc(id<MTLComputePipelineState> pso, id desc) {
    if (!pso) return;
    NSString *lbl = [desc respondsToSelector:@selector(label)] ? [desc performSelector:@selector(label)] : nil;
    NSString *fnName = nil;
    SEL selFnDesc = NSSelectorFromString(@"computeFunctionDescriptor");
    if (desc && [desc respondsToSelector:selFnDesc]) {
        id fdesc = ((id(*)(id, SEL))(void *)objc_msgSend)(desc, selFnDesc);
        if (fdesc && [fdesc respondsToSelector:@selector(name)]) {
            fnName = [fdesc performSelector:@selector(name)];
        }
    }
    tag_pso(pso, nil, fnName ?: lbl, lbl, nil);
}

static id my_mtl4comp_newPSO(id self, SEL _cmd, id desc, id opts, NSError **err) {
    IMP orig = table_get(&tbl_mtl4comp_newPSO, object_getClass(self));
    id pso = ((id(*)(id, SEL, id, id, NSError **))orig)(self, _cmd, desc, opts, err);
    if (pso && tl_internal_depth == 0 && [pso conformsToProtocol:@protocol(MTLComputePipelineState)]) {
        tag_mtl4_pso_from_desc(pso, desc);
    }
    return pso;
}

static id my_mtl4comp_newPSODyn(id self, SEL _cmd, id desc, id dynDesc, id opts, NSError **err) {
    IMP orig = table_get(&tbl_mtl4comp_newPSODyn, object_getClass(self));
    id pso = ((id(*)(id, SEL, id, id, id, NSError **))orig)(self, _cmd, desc, dynDesc, opts, err);
    if (pso && tl_internal_depth == 0 && [pso conformsToProtocol:@protocol(MTLComputePipelineState)]) {
        tag_mtl4_pso_from_desc(pso, desc);
    }
    return pso;
}

/* MTL4CommandQueue Event Hooks */
static void my_mtl4q_waitEv(id self, SEL _cmd, id<MTLEvent> ev, uint64_t val) {
    if (tl_internal_depth == 0 && ev && is_capturing()) {
        NSNumber *qNum = objc_getAssociatedObject(self, &kMSightQueueKey);
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "{\"t\":\"q_ev\",\"pid\":%d,\"tid\":%llu,\"qid\":%llu,\"mtl4\":true,"
                 "\"op\":\"wait\",\"ev_id\":%llu,\"val\":%llu,\"ts_ns\":%llu}",
                 (int)getpid(), current_tid(), qNum ? qNum.unsignedLongLongValue : 1ULL,
                 get_or_assign_event_id(ev), (unsigned long long)val, now_ns());
        write_raw_line(buf);
    }
    IMP orig = table_get(&tbl_mtl4q_waitEv, object_getClass(self));
    ((void(*)(id, SEL, id, uint64_t))orig)(self, _cmd, ev, val);
}

static void my_mtl4q_signalEv(id self, SEL _cmd, id<MTLEvent> ev, uint64_t val) {
    if (tl_internal_depth == 0 && ev && is_capturing()) {
        NSNumber *qNum = objc_getAssociatedObject(self, &kMSightQueueKey);
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "{\"t\":\"q_ev\",\"pid\":%d,\"tid\":%llu,\"qid\":%llu,\"mtl4\":true,"
                 "\"op\":\"signal\",\"ev_id\":%llu,\"val\":%llu,\"ts_ns\":%llu}",
                 (int)getpid(), current_tid(), qNum ? qNum.unsignedLongLongValue : 1ULL,
                 get_or_assign_event_id(ev), (unsigned long long)val, now_ns());
        write_raw_line(buf);
    }
    IMP orig = table_get(&tbl_mtl4q_signalEv, object_getClass(self));
    ((void(*)(id, SEL, id, uint64_t))orig)(self, _cmd, ev, val);
}

static void mtl4_commit_with_feedback(id queue, const id *cbs, NSUInteger count, id userOpts) {
    uint64_t commitTs = now_ns();
    NSNumber *qNum = objc_getAssociatedObject(queue, &kMSightQueueKey);
    uint64_t qid = qNum ? qNum.unsignedLongLongValue : 1;

    NSMutableArray<MSightCBRec *> *capturedRecs = [NSMutableArray array];
    NSMutableArray<NSString *> *capturedLabels = [NSMutableArray array];
    for (NSUInteger i = 0; i < count; i++) {
        id cb = cbs[i];
        MSightCBRec *rec = objc_getAssociatedObject(cb, &kMSightCBKey);
        if (rec && rec.captured) {
            rec.queueId = qid;
            rec.commitNs = commitTs;
            rec.inflightAtCommit = atomic_fetch_add_explicit(&g_inflight_cbs, 1, memory_order_relaxed);
            [capturedRecs addObject:rec];
            NSString *lbl = nil;
            if ([cb respondsToSelector:@selector(label)]) {
                lbl = [cb performSelector:@selector(label)];
            }
            [capturedLabels addObject:lbl ?: @""];
            /* Clear association since MTL4CommandBuffer objects are reused after reset */
            objc_setAssociatedObject(cb, &kMSightCBKey, nil, OBJC_ASSOCIATION_ASSIGN);
        }
    }

    id opts = userOpts;
    if (capturedRecs.count > 0) {
        Class optsCls = NSClassFromString(@"MTL4CommitOptions");
        if (!opts && optsCls) {
            opts = [optsCls new];
        }
        if (opts && [opts respondsToSelector:@selector(addFeedbackHandler:)]) {
            id<MTLDevice> dev = [queue respondsToSelector:@selector(device)] ? [queue performSelector:@selector(device)] : g_primary_device;
            void (^fbHandler)(id) = ^(id fb) {
                double gs = 0.0, ge = 0.0;
                if ([fb respondsToSelector:@selector(GPUStartTime)]) {
                    gs = ((double(*)(id, SEL))(void *)objc_msgSend)(fb, @selector(GPUStartTime));
                }
                if ([fb respondsToSelector:@selector(GPUEndTime)]) {
                    ge = ((double(*)(id, SEL))(void *)objc_msgSend)(fb, @selector(GPUEndTime));
                }
                uint64_t gStart = gs > 0.0 ? (uint64_t)(gs * 1e9) : 0;
                uint64_t gEnd   = ge > 0.0 ? (uint64_t)(ge * 1e9) : 0;
                NSUInteger n = capturedRecs.count;
                for (NSUInteger i = 0; i < n; i++) {
                    atomic_fetch_add_explicit(&g_cb_completed_count, 1, memory_order_relaxed);
                    int64_t prev = atomic_fetch_sub_explicit(&g_inflight_cbs, 1, memory_order_relaxed);
                    if (prev <= 0) atomic_store_explicit(&g_inflight_cbs, 0, memory_order_relaxed);
                    MSightCBRec *crec = capturedRecs[i];
                    NSString *lbl = capturedLabels[i].length > 0 ? capturedLabels[i] : nil;
                    if (n == 1) {
                        crec.timingScope = @"command_buffer";
                        emit_completed_cb_values(crec, lbl, gStart, gEnd, gStart, gEnd, 4, dev);
                    } else {
                        /* Never divide batch-level commit feedback equally across CBs!
                         * emit_completed_cb_values will use per-CB MTL4CounterHeap bounds if present,
                         * or leave gpu_start_ns=0 with timing_scope="commit_batch_unattributed". */
                        crec.batchCbCount = n;
                        crec.batchGpuStartNs = gStart;
                        crec.batchGpuEndNs = gEnd;
                        emit_completed_cb_values(crec, lbl, 0, 0, 0, 0, 4, dev);
                    }
                }
            };
            ((void(*)(id, SEL, id))(void *)objc_msgSend)(opts, @selector(addFeedbackHandler:), fbHandler);
        }
    }

    if (opts) {
        IMP origOpts = table_get(&tbl_mtl4q_commitOpts, object_getClass(queue));
        if (origOpts) {
            ((void(*)(id, SEL, const id *, NSUInteger, id))origOpts)(
                queue, @selector(commit:count:options:), cbs, count, opts);
            return;
        }
    }
    IMP origPlain = table_get(&tbl_mtl4q_commit, object_getClass(queue));
    if (origPlain) {
        ((void(*)(id, SEL, const id *, NSUInteger))origPlain)(queue, @selector(commit:count:), cbs, count);
    }
}

static void my_mtl4q_commit(id self, SEL _cmd, const id *cbs, NSUInteger count) {
    if (tl_internal_depth > 0) {
        IMP orig = table_get(&tbl_mtl4q_commit, object_getClass(self));
        ((void(*)(id, SEL, const id *, NSUInteger))orig)(self, _cmd, cbs, count);
        return;
    }
    mtl4_commit_with_feedback(self, cbs, count, nil);
}

static void my_mtl4q_commitOpts(id self, SEL _cmd, const id *cbs, NSUInteger count, id opts) {
    if (tl_internal_depth > 0) {
        IMP orig = table_get(&tbl_mtl4q_commitOpts, object_getClass(self));
        ((void(*)(id, SEL, const id *, NSUInteger, id))orig)(self, _cmd, cbs, count, opts);
        return;
    }
    mtl4_commit_with_feedback(self, cbs, count, opts);
}

static void my_mtl4enc_setPSO(id self, SEL _cmd, id<MTLComputePipelineState> pso) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightPSOInfo *info = pso ? objc_getAssociatedObject(pso, &kMSightPSOKey) : nil;
            if (!info && pso) {
                info = [MSightPSOInfo new];
                info.name = pso.label ?: @"mtl4_kernel";
                info.maxThreadsPerTG = pso.maxTotalThreadsPerThreadgroup;
                info.simdWidth = pso.threadExecutionWidth;
                info.staticTGMem = pso.staticThreadgroupMemoryLength;
            }
            rec.currentPSO = info;
        }
    }
    IMP orig = table_get(&tbl_mtl4enc_setPSO, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, pso);
}

static void my_mtl4enc_setArgTable(id self, SEL _cmd, id at) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            rec.currentArgTable = at ? objc_getAssociatedObject(at, &kMSightArgTableKey) : nil;
        }
    }
    IMP orig = table_get(&tbl_mtl4enc_setArgTable, object_getClass(self));
    ((void(*)(id, SEL, id))orig)(self, _cmd, at);
}

static void my_mtl4enc_execICB(id self, SEL _cmd, id<MTLIndirectCommandBuffer> icb, NSRange range) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightDispatchRec *dr = log_dispatch_on_rec(rec, MTLSizeMake(range.length, 1, 1), MTLSizeMake(1, 1, 1), NO, YES);
            if (!rec.currentPSO) dr.kernelName = icb.label ?: @"mtl4_indirect_command_buffer";
            dr.isICB = YES;
            dr.icbLoc = range.location;
            dr.icbLen = range.length;
        }
    }
    IMP orig = table_get(&tbl_mtl4enc_execICB, object_getClass(self));
    ((void(*)(id, SEL, id, NSRange))orig)(self, _cmd, icb, range);
}

static void my_mtl4enc_execICBInd(id self, SEL _cmd, id<MTLIndirectCommandBuffer> icb, uint64_t rangeAddr) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightDispatchRec *dr = log_dispatch_on_rec(rec, MTLSizeMake(0, 0, 0), MTLSizeMake(1, 1, 1), NO, YES);
            if (!rec.currentPSO) dr.kernelName = icb.label ?: @"mtl4_indirect_command_buffer";
            dr.isICB = YES;
        }
    }
    IMP orig = table_get(&tbl_mtl4enc_execICBInd, object_getClass(self));
    ((void(*)(id, SEL, id, uint64_t))orig)(self, _cmd, icb, rangeAddr);
}

static void my_mtl4enc_setTGMem(id self, SEL _cmd, NSUInteger len, NSUInteger idx) {
    if (tl_internal_depth == 0 && idx < 32) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) rec->_tgMemByIdx[idx] = len;
    }
    IMP orig = table_get(&tbl_mtl4enc_setTGMem, object_getClass(self));
    ((void(*)(id, SEL, NSUInteger, NSUInteger))orig)(self, _cmd, len, idx);
}

static void my_mtl4enc_dispatchTG(id self, SEL _cmd, MTLSize g, MTLSize tg) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) log_dispatch_on_rec(rec, g, tg, NO, NO);
    }
    IMP orig = table_get(&tbl_mtl4enc_dispatchTG, object_getClass(self));
    ((void(*)(id, SEL, MTLSize, MTLSize))orig)(self, _cmd, g, tg);
}

static void my_mtl4enc_dispatchT(id self, SEL _cmd, MTLSize t, MTLSize tg) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) log_dispatch_on_rec(rec, t, tg, YES, NO);
    }
    IMP orig = table_get(&tbl_mtl4enc_dispatchT, object_getClass(self));
    ((void(*)(id, SEL, MTLSize, MTLSize))orig)(self, _cmd, t, tg);
}

static void my_mtl4enc_dispatchIndTG(id self, SEL _cmd, uint64_t addr, MTLSize tg) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) log_dispatch_on_rec(rec, MTLSizeMake(0, 0, 0), tg, NO, YES);
    }
    IMP orig = table_get(&tbl_mtl4enc_dispatchIndTG, object_getClass(self));
    ((void(*)(id, SEL, uint64_t, MTLSize))orig)(self, _cmd, addr, tg);
}

static void my_mtl4enc_dispatchIndT(id self, SEL _cmd, uint64_t addr) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) log_dispatch_on_rec(rec, MTLSizeMake(0, 0, 0), MTLSizeMake(0, 0, 0), YES, YES);
    }
    IMP orig = table_get(&tbl_mtl4enc_dispatchIndT, object_getClass(self));
    ((void(*)(id, SEL, uint64_t))orig)(self, _cmd, addr);
}

static void my_mtl4enc_copyBuf(id self, SEL _cmd, id<MTLBuffer> src, NSUInteger srcOff,
                               id<MTLBuffer> dst, NSUInteger dstOff, NSUInteger size) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightBlitRec *b = [MSightBlitRec new];
            b.op = @"mtl4_copyBuffer";
            b.bytes = size;
            [rec.blits addObject:b];
        }
    }
    IMP orig = table_get(&tbl_mtl4enc_copyBuf, object_getClass(self));
    ((void(*)(id, SEL, id, NSUInteger, id, NSUInteger, NSUInteger))orig)(self, _cmd, src, srcOff, dst, dstOff, size);
}

static void my_mtl4enc_fillBuf(id self, SEL _cmd, id<MTLBuffer> buf, NSRange range, uint8_t val) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            MSightBlitRec *b = [MSightBlitRec new];
            b.op = @"mtl4_fillBuffer";
            b.bytes = range.length;
            [rec.blits addObject:b];
        }
    }
    IMP orig = table_get(&tbl_mtl4enc_fillBuf, object_getClass(self));
    ((void(*)(id, SEL, id, NSRange, uint8_t))orig)(self, _cmd, buf, range, val);
}

static void my_mtl4enc_end(id self, SEL _cmd) {
    if (tl_internal_depth == 0) {
        MSightEncoderRec *rec = objc_getAssociatedObject(self, &kMSightEncKey);
        if (rec) {
            rec.cpuEndNs = now_ns();
            if (rec.hasCounterSamples && rec.mtl4CounterHeap) {
                SEL selWriteTS = NSSelectorFromString(@"writeTimestampWithGranularity:intoHeap:atIndex:");
                if ([self respondsToSelector:selWriteTS]) {
                    NSInteger gran = rec.splitMode ? 1 : 0;
                    tl_internal_depth++;
                    ((void(*)(id, SEL, NSInteger, id, NSUInteger))(void *)objc_msgSend)(
                        self, selWriteTS, gran, rec.mtl4CounterHeap, rec.endSampleIdx);
                    tl_internal_depth--;
                }
            }
        }
    }
    IMP orig = table_get(&tbl_mtl4enc_end, object_getClass(self));
    ((void(*)(id, SEL))orig)(self, _cmd);
}

/* ============================================================================
 * Dynamic Class Hooking (Metal 3 + Metal 4)
 * ============================================================================ */

static void hook_device_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(newCommandQueue), (IMP)my_dev_newQueue, &tbl_dev_newQueue);
    swizzle_method(cls, @selector(newCommandQueueWithMaxCommandBufferCount:), (IMP)my_dev_newQueueMax, &tbl_dev_newQueueMax);
    swizzle_method(cls, @selector(newComputePipelineStateWithFunction:error:), (IMP)my_dev_newPSO_fn_err, &tbl_dev_newPSO_fn_err);
    swizzle_method(cls, @selector(newComputePipelineStateWithFunction:options:reflection:error:), (IMP)my_dev_newPSO_fn_opt_refl_err, &tbl_dev_newPSO_fn_opt_refl_err);
    swizzle_method(cls, @selector(newComputePipelineStateWithDescriptor:options:reflection:error:), (IMP)my_dev_newPSO_desc_opt_refl_err, &tbl_dev_newPSO_desc_opt_refl_err);
    swizzle_method(cls, @selector(newComputePipelineStateWithFunction:completionHandler:), (IMP)my_dev_newPSO_fn_ch, &tbl_dev_newPSO_fn_ch);
    swizzle_method(cls, @selector(newComputePipelineStateWithFunction:options:completionHandler:), (IMP)my_dev_newPSO_fn_opt_ch, &tbl_dev_newPSO_fn_opt_ch);
    swizzle_method(cls, @selector(newComputePipelineStateWithDescriptor:options:completionHandler:), (IMP)my_dev_newPSO_desc_opt_ch, &tbl_dev_newPSO_desc_opt_ch);
    swizzle_method(cls, @selector(newBufferWithLength:options:), (IMP)my_dev_newBuf_len, &tbl_dev_newBuf_len);
    swizzle_method(cls, @selector(newBufferWithBytes:length:options:), (IMP)my_dev_newBuf_bytes, &tbl_dev_newBuf_bytes);
    swizzle_method(cls, @selector(newBufferWithBytesNoCopy:length:options:deallocator:), (IMP)my_dev_newBuf_nocopy, &tbl_dev_newBuf_nocopy);
    swizzle_method(cls, @selector(newTextureWithDescriptor:), (IMP)my_dev_newTex_desc, &tbl_dev_newTex_desc);
    swizzle_method(cls, @selector(newTextureWithDescriptor:iosurface:plane:), (IMP)my_dev_newTex_iosurf, &tbl_dev_newTex_iosurf);
    swizzle_method(cls, @selector(newHeapWithDescriptor:), (IMP)my_dev_newHeap, &tbl_dev_newHeap);
    swizzle_method(cls, @selector(newAccelerationStructureWithSize:), (IMP)my_dev_newAccelSize, &tbl_dev_newAccelSize);
    swizzle_method(cls, @selector(newAccelerationStructureWithDescriptor:), (IMP)my_dev_newAccelDesc, &tbl_dev_newAccelDesc);
    swizzle_method(cls, @selector(newLibraryWithSource:options:error:), (IMP)my_dev_newLibSrc, &tbl_dev_newLibSrc);
    swizzle_method(cls, @selector(newLibraryWithSource:options:completionHandler:), (IMP)my_dev_newLibSrcCH, &tbl_dev_newLibSrcCH);
    swizzle_method(cls, @selector(newSharedEvent), (IMP)my_dev_newSharedEv, &tbl_dev_newSharedEv);
    swizzle_method(cls, NSSelectorFromString(@"newResidencySetWithDescriptor:error:"), (IMP)my_dev_newResSet, &tbl_dev_newResSet);
    /* Metal 4 device factories (silently skipped on macOS < 26) */
    swizzle_method(cls, NSSelectorFromString(@"newMTL4CommandQueue"), (IMP)my_dev_newMTL4Queue, &tbl_dev_newMTL4Queue);
    swizzle_method(cls, NSSelectorFromString(@"newMTL4CommandQueueWithDescriptor:error:"), (IMP)my_dev_newMTL4QueueDesc, &tbl_dev_newMTL4QueueDesc);
    swizzle_method(cls, NSSelectorFromString(@"newCommandBuffer"), (IMP)my_dev_newMTL4CB, &tbl_dev_newMTL4CB);
    swizzle_method(cls, NSSelectorFromString(@"newArgumentTableWithDescriptor:error:"), (IMP)my_dev_newMTL4ArgTable, &tbl_dev_newMTL4ArgTable);
    swizzle_method(cls, NSSelectorFromString(@"newCompilerWithDescriptor:error:"), (IMP)my_dev_newMTL4Compiler, &tbl_dev_newMTL4Compiler);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_queue_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(commandBuffer), (IMP)my_q_cb, &tbl_q_cb);
    swizzle_method(cls, @selector(commandBufferWithUnretainedReferences), (IMP)my_q_cbUnretained, &tbl_q_cbUnretained);
    swizzle_method(cls, @selector(commandBufferWithDescriptor:), (IMP)my_q_cbDesc, &tbl_q_cbDesc);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_cb_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(computeCommandEncoder), (IMP)my_cb_computeEnc, &tbl_cb_computeEnc);
    swizzle_method(cls, @selector(computeCommandEncoderWithDispatchType:), (IMP)my_cb_computeEncDisp, &tbl_cb_computeEncDisp);
    swizzle_method(cls, @selector(computeCommandEncoderWithDescriptor:), (IMP)my_cb_computeEncDesc, &tbl_cb_computeEncDesc);
    swizzle_method(cls, @selector(blitCommandEncoder), (IMP)my_cb_blitEnc, &tbl_cb_blitEnc);
    swizzle_method(cls, @selector(blitCommandEncoderWithDescriptor:), (IMP)my_cb_blitEncDesc, &tbl_cb_blitEncDesc);
    swizzle_method(cls, @selector(commit), (IMP)my_cb_commit, &tbl_cb_commit);
    swizzle_method(cls, @selector(waitUntilCompleted), (IMP)my_cb_waitCompleted, &tbl_cb_waitCompleted);
    swizzle_method(cls, @selector(waitUntilScheduled), (IMP)my_cb_waitScheduled, &tbl_cb_waitScheduled);
    swizzle_method(cls, @selector(encodeSignalEvent:value:), (IMP)my_cb_signalEv, &tbl_cb_signalEv);
    swizzle_method(cls, @selector(encodeWaitForEvent:value:), (IMP)my_cb_waitEv, &tbl_cb_waitEv);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_compute_enc_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(setComputePipelineState:), (IMP)my_enc_setPSO, &tbl_enc_setPSO);
    swizzle_method(cls, @selector(setBuffer:offset:atIndex:), (IMP)my_enc_setBuf, &tbl_enc_setBuf);
    swizzle_method(cls, @selector(setBuffers:offsets:withRange:), (IMP)my_enc_setBufs, &tbl_enc_setBufs);
    swizzle_method(cls, @selector(setBytes:length:atIndex:), (IMP)my_enc_setBytes, &tbl_enc_setBytes);
    swizzle_method(cls, @selector(setThreadgroupMemoryLength:atIndex:), (IMP)my_enc_setTGMem, &tbl_enc_setTGMem);
    swizzle_method(cls, @selector(setTexture:atIndex:), (IMP)my_enc_setTex, &tbl_enc_setTex);
    swizzle_method(cls, @selector(setTextures:withRange:), (IMP)my_enc_setTexs, &tbl_enc_setTexs);
    swizzle_method(cls, @selector(setSamplerState:atIndex:), (IMP)my_enc_setSampler, &tbl_enc_setSampler);
    swizzle_method(cls, @selector(updateFence:), (IMP)my_enc_updateFence, &tbl_enc_updateFence);
    swizzle_method(cls, @selector(waitForFence:), (IMP)my_enc_waitFence, &tbl_enc_waitFence);
    swizzle_method(cls, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)my_enc_dispatchTG, &tbl_enc_dispatchTG);
    swizzle_method(cls, @selector(dispatchThreads:threadsPerThreadgroup:), (IMP)my_enc_dispatchT, &tbl_enc_dispatchT);
    swizzle_method(cls, @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:),
                   (IMP)my_enc_dispatchIndirect, &tbl_enc_dispatchIndirect);
    swizzle_method(cls, @selector(executeCommandsInBuffer:withRange:), (IMP)my_enc_execICB, &tbl_enc_execICB);
    swizzle_method(cls, @selector(endEncoding), (IMP)my_enc_endEncoding, &tbl_enc_endEncoding);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_library_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(newFunctionWithName:), (IMP)my_lib_newFn, &tbl_lib_newFn);
    swizzle_method(cls, @selector(newFunctionWithName:constantValues:error:), (IMP)my_lib_newFnConst, &tbl_lib_newFnConst);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_heap_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(newBufferWithLength:options:), (IMP)my_heap_newBuf, &tbl_heap_newBuf);
    swizzle_method(cls, @selector(newBufferWithLength:options:offset:), (IMP)my_heap_newBufOff, &tbl_heap_newBufOff);
    swizzle_method(cls, @selector(newTextureWithDescriptor:), (IMP)my_heap_newTex, &tbl_heap_newTex);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_buffer_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(setLabel:), (IMP)my_buf_setLabel, &tbl_buf_setLabel);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_residency_set_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, NSSelectorFromString(@"addAllocation:"), (IMP)my_resSet_addAlloc, &tbl_resSet_addAlloc);
    swizzle_method(cls, NSSelectorFromString(@"addAllocations:count:"), (IMP)my_resSet_addAllocs, &tbl_resSet_addAllocs);
    swizzle_method(cls, @selector(commit), (IMP)my_resSet_commit, &tbl_resSet_commit);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_shared_event_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(setSignaledValue:), (IMP)my_sharedEv_setSigVal, &tbl_sharedEv_setSigVal);
    swizzle_method(cls, @selector(notifyListener:atValue:block:), (IMP)my_sharedEv_notify, &tbl_sharedEv_notify);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_blit_enc_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:),
                   (IMP)my_blit_copyBuf, &tbl_blit_copyBuf);
    swizzle_method(cls, @selector(fillBuffer:range:value:), (IMP)my_blit_fillBuf, &tbl_blit_fillBuf);
    swizzle_method(cls, @selector(endEncoding), (IMP)my_blit_endEncoding, &tbl_blit_endEncoding);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_mtl4_queue_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, NSSelectorFromString(@"commit:count:"), (IMP)my_mtl4q_commit, &tbl_mtl4q_commit);
    swizzle_method(cls, NSSelectorFromString(@"commit:count:options:"), (IMP)my_mtl4q_commitOpts, &tbl_mtl4q_commitOpts);
    swizzle_method(cls, NSSelectorFromString(@"waitForEvent:value:"), (IMP)my_mtl4q_waitEv, &tbl_mtl4q_waitEv);
    swizzle_method(cls, NSSelectorFromString(@"signalEvent:value:"), (IMP)my_mtl4q_signalEv, &tbl_mtl4q_signalEv);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_mtl4_cb_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, NSSelectorFromString(@"beginCommandBufferWithAllocator:"), (IMP)my_mtl4cb_begin, &tbl_mtl4cb_begin);
    swizzle_method(cls, NSSelectorFromString(@"beginCommandBufferWithAllocator:options:"), (IMP)my_mtl4cb_beginOpts, &tbl_mtl4cb_beginOpts);
    swizzle_method(cls, NSSelectorFromString(@"endCommandBuffer"), (IMP)my_mtl4cb_end, &tbl_mtl4cb_end);
    swizzle_method(cls, @selector(computeCommandEncoder), (IMP)my_mtl4cb_computeEnc, &tbl_mtl4cb_computeEnc);
    swizzle_method(cls, NSSelectorFromString(@"machineLearningCommandEncoder"), (IMP)my_mtl4cb_mlEnc, &tbl_mtl4cb_mlEnc);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_mtl4_compute_enc_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(setComputePipelineState:), (IMP)my_mtl4enc_setPSO, &tbl_mtl4enc_setPSO);
    swizzle_method(cls, NSSelectorFromString(@"setArgumentTable:"), (IMP)my_mtl4enc_setArgTable, &tbl_mtl4enc_setArgTable);
    swizzle_method(cls, @selector(setThreadgroupMemoryLength:atIndex:), (IMP)my_mtl4enc_setTGMem, &tbl_mtl4enc_setTGMem);
    swizzle_method(cls, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)my_mtl4enc_dispatchTG, &tbl_mtl4enc_dispatchTG);
    swizzle_method(cls, @selector(dispatchThreads:threadsPerThreadgroup:), (IMP)my_mtl4enc_dispatchT, &tbl_mtl4enc_dispatchT);
    swizzle_method(cls, NSSelectorFromString(@"dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:"),
                   (IMP)my_mtl4enc_dispatchIndTG, &tbl_mtl4enc_dispatchIndTG);
    swizzle_method(cls, NSSelectorFromString(@"dispatchThreadsWithIndirectBuffer:"),
                   (IMP)my_mtl4enc_dispatchIndT, &tbl_mtl4enc_dispatchIndT);
    swizzle_method(cls, @selector(executeCommandsInBuffer:withRange:), (IMP)my_mtl4enc_execICB, &tbl_mtl4enc_execICB);
    swizzle_method(cls, NSSelectorFromString(@"executeCommandsInBuffer:indirectBuffer:"), (IMP)my_mtl4enc_execICBInd, &tbl_mtl4enc_execICBInd);
    swizzle_method(cls, @selector(copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:),
                   (IMP)my_mtl4enc_copyBuf, &tbl_mtl4enc_copyBuf);
    swizzle_method(cls, @selector(fillBuffer:range:value:), (IMP)my_mtl4enc_fillBuf, &tbl_mtl4enc_fillBuf);
    swizzle_method(cls, @selector(endEncoding), (IMP)my_mtl4enc_end, &tbl_mtl4enc_end);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_mtl4_arg_table_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, NSSelectorFromString(@"setAddress:atIndex:"), (IMP)my_mtl4at_setAddr, &tbl_mtl4at_setAddr);
    swizzle_method(cls, NSSelectorFromString(@"setAddress:attributeStride:atIndex:"), (IMP)my_mtl4at_setAddrStride, &tbl_mtl4at_setAddrStride);
    swizzle_method(cls, NSSelectorFromString(@"setResource:atBufferIndex:"), (IMP)my_mtl4at_setRes, &tbl_mtl4at_setRes);
    swizzle_method(cls, NSSelectorFromString(@"setTexture:atIndex:"), (IMP)my_mtl4at_setTex, &tbl_mtl4at_setTex);
    swizzle_method(cls, NSSelectorFromString(@"setSamplerState:atIndex:"), (IMP)my_mtl4at_setSampler, &tbl_mtl4at_setSampler);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_mtl4_compiler_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, NSSelectorFromString(@"newComputePipelineStateWithDescriptor:compilerTaskOptions:error:"),
                   (IMP)my_mtl4comp_newPSO, &tbl_mtl4comp_newPSO);
    swizzle_method(cls, NSSelectorFromString(@"newComputePipelineStateWithDescriptor:dynamicLinkingDescriptor:compilerTaskOptions:error:"),
                   (IMP)my_mtl4comp_newPSODyn, &tbl_mtl4comp_newPSODyn);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

static void hook_mtl4_ml_enc_class(Class cls) {
    if (!cls) return;
    os_unfair_lock_lock(&g_swizzle_lock);
    swizzle_method(cls, @selector(setPipelineState:), (IMP)my_mtl4ml_setPSO, &tbl_mtl4ml_setPSO);
    swizzle_method(cls, NSSelectorFromString(@"setArgumentTable:"), (IMP)my_mtl4ml_setArgTable, &tbl_mtl4ml_setArgTable);
    swizzle_method(cls, NSSelectorFromString(@"dispatchNetworkWithIntermediatesHeap:"), (IMP)my_mtl4ml_dispatch, &tbl_mtl4ml_dispatch);
    swizzle_method(cls, @selector(endEncoding), (IMP)my_mtl4ml_end, &tbl_mtl4ml_end);
    os_unfair_lock_unlock(&g_swizzle_lock);
}

/* ============================================================================
 * Public NVTX-Like C API & Causal Correlation Context
 * ============================================================================ */

typedef struct {
    char name[192];
    char cat[64];
    char meta[512];
    uint64_t corr_id;
    uint64_t parent_corr_id;
    uint64_t start_ns;
} RangeFrame;

#define MAX_RANGE_DEPTH 64
static _Thread_local RangeFrame tl_ranges[MAX_RANGE_DEPTH];
static _Thread_local int tl_range_depth = 0;

static _Thread_local uint64_t tl_ctx_corr_id = 0;
static _Thread_local char tl_ctx_req_id[128] = {0};
static _Thread_local char tl_ctx_op_name[192] = {0};

static void snapshot_causal_context(uint64_t *outCorrId, uint64_t *outParentCorrId,
                                    NSString *__strong *outRange, NSString *__strong *outReqId) {
    uint64_t cid = 0, pcid = 0;
    const char *rng = NULL;
    if (tl_range_depth > 0) {
        RangeFrame *top = &tl_ranges[tl_range_depth - 1];
        cid = top->corr_id;
        pcid = top->parent_corr_id;
        rng = top->name;
    } else if (tl_ctx_corr_id > 0) {
        cid = tl_ctx_corr_id;
        if (tl_ctx_op_name[0]) rng = tl_ctx_op_name;
    }
    if (outCorrId) *outCorrId = cid;
    if (outParentCorrId) *outParentCorrId = pcid;
    if (outRange && rng) *outRange = [NSString stringWithUTF8String:rng];
    if (outReqId && tl_ctx_req_id[0]) *outReqId = [NSString stringWithUTF8String:tl_ctx_req_id];
}

uint64_t msight_range_push_ex(const char *name, const char *category, uint64_t parent_corr_id, const char *meta_json) {
    if (tl_range_depth >= MAX_RANGE_DEPTH) return 0;
    uint64_t parent = parent_corr_id;
    if (parent == 0) {
        if (tl_range_depth > 0) parent = tl_ranges[tl_range_depth - 1].corr_id;
        else if (tl_ctx_corr_id > 0) parent = tl_ctx_corr_id;
    }
    uint64_t cid = atomic_fetch_add_explicit(&g_next_corr_id, 1, memory_order_relaxed);
    RangeFrame *f = &tl_ranges[tl_range_depth++];
    snprintf(f->name, sizeof(f->name), "%s", name ? name : "range");
    snprintf(f->cat, sizeof(f->cat), "%s", category ? category : "user");
    if (meta_json && meta_json[0]) {
        snprintf(f->meta, sizeof(f->meta), "%s", meta_json);
    } else {
        f->meta[0] = '\0';
    }
    f->corr_id = cid;
    f->parent_corr_id = parent;
    f->start_ns = now_ns();
    return cid;
}

void msight_range_push(const char *name, const char *category) {
    (void)msight_range_push_ex(name, category, 0, NULL);
}

void msight_range_pop(void) {
    if (tl_range_depth <= 0) return;
    RangeFrame *f = &tl_ranges[--tl_range_depth];
    uint64_t end_ns = now_ns();
    if (!is_capturing()) return;

    os_unfair_lock_lock(&g_write_lock);
    ensure_trace_file_locked();
    if (g_trace_fp) {
        fprintf(g_trace_fp,
                "{\"t\":\"range\",\"pid\":%d,\"tid\":%llu,\"corr_id\":%llu,\"parent_corr_id\":%llu,\"name\":",
                (int)getpid(), current_tid(), f->corr_id, f->parent_corr_id);
        json_write_escaped(g_trace_fp, f->name);
        fputs(",\"cat\":", g_trace_fp);
        json_write_escaped(g_trace_fp, f->cat);
        if (tl_ctx_req_id[0]) {
            fputs(",\"req_id\":", g_trace_fp);
            json_write_escaped(g_trace_fp, tl_ctx_req_id);
        }
        if (f->meta[0]) {
            fputs(",\"meta\":", g_trace_fp);
            if (f->meta[0] == '{' || f->meta[0] == '[') {
                fputs(f->meta, g_trace_fp);
            } else {
                json_write_escaped(g_trace_fp, f->meta);
            }
        }
        fprintf(g_trace_fp, ",\"start_ns\":%llu,\"end_ns\":%llu}\n", f->start_ns, end_ns);
    }
    os_unfair_lock_unlock(&g_write_lock);
}

void msight_set_context(uint64_t corr_id, const char *req_id, const char *op_name) {
    tl_ctx_corr_id = corr_id;
    if (req_id) snprintf(tl_ctx_req_id, sizeof(tl_ctx_req_id), "%s", req_id);
    else tl_ctx_req_id[0] = '\0';
    if (op_name) snprintf(tl_ctx_op_name, sizeof(tl_ctx_op_name), "%s", op_name);
    else tl_ctx_op_name[0] = '\0';
}

void msight_clear_context(void) {
    tl_ctx_corr_id = 0;
    tl_ctx_req_id[0] = '\0';
    tl_ctx_op_name[0] = '\0';
}

uint64_t msight_current_corr_id(void) {
    if (tl_range_depth > 0) return tl_ranges[tl_range_depth - 1].corr_id;
    return tl_ctx_corr_id;
}

void msight_mark(const char *name, const char *meta) {
    if (!is_capturing()) return;
    uint64_t ts = now_ns();
    uint64_t cid = msight_current_corr_id();
    os_unfair_lock_lock(&g_write_lock);
    ensure_trace_file_locked();
    if (g_trace_fp) {
        fprintf(g_trace_fp, "{\"t\":\"mark\",\"pid\":%d,\"tid\":%llu,\"ts_ns\":%llu",
                (int)getpid(), current_tid(), ts);
        if (cid > 0) fprintf(g_trace_fp, ",\"corr_id\":%llu", cid);
        if (tl_ctx_req_id[0]) {
            fputs(",\"req_id\":", g_trace_fp);
            json_write_escaped(g_trace_fp, tl_ctx_req_id);
        }
        fputs(",\"name\":", g_trace_fp);
        json_write_escaped(g_trace_fp, name ? name : "mark");
        fputs(",\"meta\":", g_trace_fp);
        json_write_escaped(g_trace_fp, meta);
        fputs("}\n", g_trace_fp);
    }
    os_unfair_lock_unlock(&g_write_lock);
}

void msight_emit_event(const char *kind, const char *json_payload) {
    if (!kind || !is_capturing()) return;
    uint64_t ts = now_ns();
    uint64_t cid = msight_current_corr_id();
    os_unfair_lock_lock(&g_write_lock);
    ensure_trace_file_locked();
    if (g_trace_fp) {
        fprintf(g_trace_fp, "{\"t\":\"fw_ev\",\"pid\":%d,\"tid\":%llu,\"ts_ns\":%llu",
                (int)getpid(), current_tid(), ts);
        if (cid > 0) fprintf(g_trace_fp, ",\"corr_id\":%llu", cid);
        if (tl_ctx_req_id[0]) {
            fputs(",\"req_id\":", g_trace_fp);
            json_write_escaped(g_trace_fp, tl_ctx_req_id);
        }
        fputs(",\"kind\":", g_trace_fp);
        json_write_escaped(g_trace_fp, kind);
        fputs(",\"data\":", g_trace_fp);
        if (json_payload && (json_payload[0] == '{' || json_payload[0] == '[')) {
            fputs(json_payload, g_trace_fp);
        } else {
            json_write_escaped(g_trace_fp, json_payload);
        }
        fputs("}\n", g_trace_fp);
    }
    os_unfair_lock_unlock(&g_write_lock);
}

void msight_set_capture_enabled(int enabled) {
    atomic_store_explicit(&g_capture_enabled, enabled != 0, memory_order_relaxed);
}

int msight_is_capture_enabled(void) {
    return is_capturing() ? 1 : 0;
}

void msight_flush(void) {
    os_unfair_lock_lock(&g_write_lock);
    if (g_trace_fp) fflush(g_trace_fp);
    os_unfair_lock_unlock(&g_write_lock);
}

/* ============================================================================
 * Continuous Lock-Free Native Stack Sampler (SIGPROF + ITIMER_PROF)
 * ============================================================================ */

#define NAT_RING_CAP 2048
#define NAT_MAX_FRAMES 16

typedef struct {
    atomic_uint ready; /* 0=empty, 1=writing, 2=ready */
    uint64_t ts_ns;
    uint64_t tid;
    int depth;
    void *frames[NAT_MAX_FRAMES];
} NatStackSlot;

static NatStackSlot g_nat_ring[NAT_RING_CAP];
static atomic_uint g_nat_write_idx = 0;
static atomic_uint g_nat_read_idx = 0;
static pthread_t g_nat_thread;
static atomic_bool g_nat_sampler_running = false;
static int g_nat_hz = 100;

static void handle_sigprof(int sig) {
    (void)sig;
    if (atomic_load_explicit(&g_shutdown, memory_order_relaxed)) return;
    if (!atomic_load_explicit(&g_capture_enabled, memory_order_relaxed)) return;

    unsigned int w = atomic_load_explicit(&g_nat_write_idx, memory_order_relaxed);
    for (;;) {
        unsigned int r = atomic_load_explicit(&g_nat_read_idx, memory_order_acquire);
        if ((w - r) >= (NAT_RING_CAP - 1)) {
            atomic_fetch_add_explicit(&g_nat_dropped_samples, 1, memory_order_relaxed);
            return; /* ring full — drop sample safely without advancing write index */
        }
        if (atomic_compare_exchange_weak_explicit(
                &g_nat_write_idx, &w, w + 1, memory_order_acq_rel, memory_order_relaxed)) {
            break;
        }
    }
    NatStackSlot *slot = &g_nat_ring[w & (NAT_RING_CAP - 1)];
    atomic_store_explicit(&slot->ready, 1, memory_order_relaxed);
    slot->ts_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t tid = 0;
    pthread_threadid_np(NULL, &tid);
    slot->tid = tid;
    slot->depth = backtrace(slot->frames, NAT_MAX_FRAMES);
    atomic_store_explicit(&slot->ready, 2, memory_order_release);
}

static void drain_native_stack_ring(void) {
    int drained = 0;
    while (drained < 512) {
        unsigned int ridx = atomic_load_explicit(&g_nat_read_idx, memory_order_relaxed);
        unsigned int widx = atomic_load_explicit(&g_nat_write_idx, memory_order_relaxed);
        if (ridx == widx) break;

        NatStackSlot *slot = &g_nat_ring[ridx & (NAT_RING_CAP - 1)];
        if (atomic_load_explicit(&slot->ready, memory_order_acquire) != 2) break;

        int pid = (int)getpid();
        os_unfair_lock_lock(&g_write_lock);
        ensure_trace_file_locked();
        if (g_trace_fp) {
            int emitted = 0;
            char frameBuf[12][256];
            for (int i = 2; i < slot->depth && emitted < 12; i++) {
                Dl_info dl;
                if (dladdr(slot->frames[i], &dl) && dl.dli_sname) {
                    if (dl.dli_fname && strstr(dl.dli_fname, "libmsight.dylib")) continue;
                    const char *img = dl.dli_fname ? strrchr(dl.dli_fname, '/') : NULL;
                    img = img ? img + 1 : (dl.dli_fname ?: "?");
                    snprintf(frameBuf[emitted], sizeof(frameBuf[emitted]), "%s:%s", img, dl.dli_sname);
                    emitted++;
                }
            }
            if (emitted > 0) {
                fprintf(g_trace_fp, "{\"t\":\"natstack\",\"pid\":%d,\"tid\":%llu,\"ts_ns\":%llu,\"frames\":[",
                        pid, slot->tid, slot->ts_ns);
                for (int i = 0; i < emitted; i++) {
                    if (i > 0) fputc(',', g_trace_fp);
                    json_write_escaped(g_trace_fp, frameBuf[i]);
                }
                fputs("]}\n", g_trace_fp);
            }
        }
        os_unfair_lock_unlock(&g_write_lock);

        atomic_store_explicit(&slot->ready, 0, memory_order_release);
        atomic_store_explicit(&g_nat_read_idx, ridx + 1, memory_order_relaxed);
        drained++;
    }
}

static void arm_prof_timer(bool enable) {
    struct itimerval it;
    memset(&it, 0, sizeof(it));
    if (enable) {
        int usec = 1000000 / (g_nat_hz > 10 ? g_nat_hz : 100);
        it.it_interval.tv_usec = usec;
        it.it_value.tv_usec = usec;
    }
    setitimer(ITIMER_PROF, &it, NULL);
}

static void *native_stack_consumer_main(void *arg) {
    (void)arg;
    /* Block SIGPROF on the consumer thread itself so it doesn't sample itself */
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGPROF);
    pthread_sigmask(SIG_BLOCK, &set, NULL);

    bool timerArmed = true;
    while (!atomic_load_explicit(&g_shutdown, memory_order_relaxed)) {
        bool want = atomic_load_explicit(&g_capture_enabled, memory_order_relaxed);
        if (want != timerArmed) {
            arm_prof_timer(want);
            timerArmed = want;
        }
        drain_native_stack_ring();
        usleep(20000); /* 20 ms */
    }
    arm_prof_timer(false);
    drain_native_stack_ring();
    return NULL;
}

static void start_native_stack_sampler(void) {
    if (atomic_load_explicit(&g_nat_sampler_running, memory_order_relaxed)) return;
    if (atomic_exchange(&g_nat_sampler_running, true)) return;
    for (int i = 0; i < NAT_RING_CAP; i++) {
        atomic_store_explicit(&g_nat_ring[i].ready, 0, memory_order_relaxed);
    }
    atomic_store_explicit(&g_nat_write_idx, 0, memory_order_relaxed);
    atomic_store_explicit(&g_nat_read_idx, 0, memory_order_relaxed);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sigprof;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGPROF, &sa, NULL);

    pthread_create(&g_nat_thread, NULL, native_stack_consumer_main, NULL);
    arm_prof_timer(true);
}

static void stop_native_stack_sampler(void) {
    if (!atomic_exchange(&g_nat_sampler_running, false)) return;
    arm_prof_timer(false);
    pthread_join(g_nat_thread, NULL);
}

/* ============================================================================
 * Optional Safe Mach Wall-Clock Thread Sampler (Captures Off-CPU Blocked Stacks)
 * ============================================================================
 * Unlike SIGPROF (which only fires on CPU time), this out-of-band sampler uses
 * Mach thread_info(THREAD_BASIC_INFO) + arm64 frame-pointer walk via
 * mach_vm_read_overwrite so blocked/sleeping threads (waitUntilCompleted,
 * pthread_mutex_lock, Python GIL waits, kevent/I/O) are captured safely.
 * No locks, mallocs, or Obj-C calls are EVER made while a thread is suspended.
 */

static pthread_t g_wall_thread;
static atomic_bool g_wall_sampler_running = false;
static int g_wall_hz = 50;

typedef struct {
    uint64_t tid;
    int run_state;
    int cpu_usage; /* Mach TH_USAGE_SCALE = 1000 */
    int depth;
    void *pcs[NAT_MAX_FRAMES];
} WallThreadSnap;

static const char *mach_run_state_name(int st) {
    switch (st) {
        case TH_STATE_RUNNING: return "running";
        case TH_STATE_STOPPED: return "stopped";
        case TH_STATE_WAITING: return "waiting";
        case TH_STATE_UNINTERRUPTIBLE: return "uninterruptible";
        case TH_STATE_HALTED: return "halted";
        default: return "unknown";
    }
}

static void *wall_stack_sampler_main(void *arg) {
    (void)arg;
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGPROF);
    pthread_sigmask(SIG_BLOCK, &set, NULL);

    mach_port_t self_task = mach_task_self();
    mach_port_t self_th = mach_thread_self();
    int usec = 1000000 / (g_wall_hz >= 5 ? g_wall_hz : 50);

    while (!atomic_load_explicit(&g_shutdown, memory_order_relaxed)) {
        if (atomic_load_explicit(&g_capture_enabled, memory_order_relaxed) &&
            !atomic_load_explicit(&g_in_forked_child, memory_order_relaxed)) {
            thread_act_array_t th_list = NULL;
            mach_msg_type_number_t th_count = 0;
            if (task_threads(self_task, &th_list, &th_count) == KERN_SUCCESS && th_list) {
                uint64_t ts = now_ns();
                WallThreadSnap snaps[32];
                int nsnaps = 0;

                for (mach_msg_type_number_t i = 0; i < th_count && nsnaps < 32; i++) {
                    thread_act_t th = th_list[i];
                    if (th == self_th) continue;

                    thread_basic_info_data_t bi;
                    mach_msg_type_number_t bi_cnt = THREAD_BASIC_INFO_COUNT;
                    if (thread_info(th, THREAD_BASIC_INFO, (thread_info_t)&bi, &bi_cnt) != KERN_SUCCESS) {
                        continue;
                    }
                    thread_identifier_info_data_t ii;
                    mach_msg_type_number_t ii_cnt = THREAD_IDENTIFIER_INFO_COUNT;
                    uint64_t tid = (uint64_t)th;
                    if (thread_info(th, THREAD_IDENTIFIER_INFO, (thread_info_t)&ii, &ii_cnt) == KERN_SUCCESS) {
                        tid = ii.thread_id;
                    }

                    WallThreadSnap *sn = &snaps[nsnaps];
                    sn->tid = tid;
                    sn->run_state = bi.run_state;
                    sn->cpu_usage = bi.cpu_usage;
                    sn->depth = 0;

#if defined(__arm64__)
                    /* Brief, lock-free suspend -> read registers + safe FP walk -> immediate resume */
                    if (thread_suspend(th) == KERN_SUCCESS) {
                        arm_thread_state64_t st;
                        mach_msg_type_number_t st_cnt = ARM_THREAD_STATE64_COUNT;
                        if (thread_get_state(th, ARM_THREAD_STATE64, (thread_state_t)&st, &st_cnt) == KERN_SUCCESS) {
                            uint64_t pc = (uint64_t)arm_thread_state64_get_pc(st);
                            uint64_t lr = (uint64_t)arm_thread_state64_get_lr(st);
                            uint64_t fp = (uint64_t)arm_thread_state64_get_fp(st);
                            if (pc) sn->pcs[sn->depth++] = (void *)(uintptr_t)pc;
                            if (lr && lr != pc && sn->depth < NAT_MAX_FRAMES) {
                                sn->pcs[sn->depth++] = (void *)(uintptr_t)lr;
                            }
                            uint64_t prev_fp = 0;
                            while (fp >= 0x10000ULL && (fp & 0x7ULL) == 0 && fp > prev_fp && sn->depth < NAT_MAX_FRAMES) {
                                uint64_t frame_pair[2] = {0, 0};
                                mach_vm_size_t out_sz = 0;
                                if (mach_vm_read_overwrite(self_task, (mach_vm_address_t)fp,
                                                           sizeof(frame_pair),
                                                           (mach_vm_address_t)frame_pair,
                                                           &out_sz) != KERN_SUCCESS ||
                                    out_sz != sizeof(frame_pair)) {
                                    break;
                                }
                                prev_fp = fp;
                                fp = frame_pair[0];
                                uint64_t ret_pc = frame_pair[1];
                                if (ret_pc == 0) break;
                                /* Strip arm64 PAC pointer authentication bits if present */
                                ret_pc &= 0x00007fffffffffffULL;
                                if (ret_pc < 0x10000ULL) break;
                                sn->pcs[sn->depth++] = (void *)(uintptr_t)ret_pc;
                            }
                        }
                        thread_resume(th);
                    }
#endif
                    if (sn->depth > 0) nsnaps++;
                }

                for (mach_msg_type_number_t i = 0; i < th_count; i++) {
                    mach_port_deallocate(self_task, th_list[i]);
                }
                vm_deallocate(self_task, (vm_address_t)th_list, th_count * sizeof(thread_t));

                /* Symbolicate & write AFTER all threads have been resumed */
                if (nsnaps > 0) {
                    int pid = (int)getpid();
                    for (int s = 0; s < nsnaps; s++) {
                        WallThreadSnap *sn = &snaps[s];
                        char frameBuf[12][256];
                        int emitted = 0;
                        bool skipSampler = false;
                        for (int j = 0; j < sn->depth && emitted < 12; j++) {
                            Dl_info dl;
                            if (dladdr(sn->pcs[j], &dl) && dl.dli_sname) {
                                if (strstr(dl.dli_sname, "native_stack_consumer_main") ||
                                    strstr(dl.dli_sname, "wall_stack_sampler_main")) {
                                    skipSampler = true;
                                    break;
                                }
                                if (dl.dli_fname && strstr(dl.dli_fname, "libmsight.dylib")) continue;
                                const char *img = dl.dli_fname ? strrchr(dl.dli_fname, '/') : NULL;
                                img = img ? img + 1 : (dl.dli_fname ?: "?");
                                snprintf(frameBuf[emitted], sizeof(frameBuf[emitted]), "%s:%s", img, dl.dli_sname);
                                emitted++;
                            }
                        }
                        if (skipSampler || emitted == 0) continue;
                        const char *stName = mach_run_state_name(sn->run_state);
                        const char *kind = (sn->run_state == TH_STATE_RUNNING) ? "wall_on_cpu" : "wall_off_cpu";
                        double cpuPct = (double)sn->cpu_usage / 10.0;

                        os_unfair_lock_lock(&g_write_lock);
                        ensure_trace_file_locked();
                        if (g_trace_fp) {
                            fprintf(g_trace_fp,
                                    "{\"t\":\"natstack\",\"pid\":%d,\"tid\":%llu,\"ts_ns\":%llu,"
                                    "\"sample_kind\":\"%s\",\"thread_state\":\"%s\",\"cpu_pct\":%.1f,\"frames\":[",
                                    pid, (unsigned long long)sn->tid, (unsigned long long)ts,
                                    kind, stName, cpuPct);
                            for (int j = 0; j < emitted; j++) {
                                if (j > 0) fputc(',', g_trace_fp);
                                json_write_escaped(g_trace_fp, frameBuf[j]);
                            }
                            fputs("]}\n", g_trace_fp);
                        }
                        os_unfair_lock_unlock(&g_write_lock);
                    }
                }
            }
        }
        usleep((useconds_t)usec);
    }
    mach_port_deallocate(self_task, self_th);
    return NULL;
}

static void start_wall_stack_sampler(void) {
    if (atomic_load_explicit(&g_wall_sampler_running, memory_order_relaxed)) return;
    if (atomic_exchange(&g_wall_sampler_running, true)) return;
    pthread_create(&g_wall_thread, NULL, wall_stack_sampler_main, NULL);
}

static void stop_wall_stack_sampler(void) {
    if (!atomic_exchange(&g_wall_sampler_running, false)) return;
    pthread_join(g_wall_thread, NULL);
}

/* ============================================================================
 * Lifecycle: Constructor, Fork Handler, Signals, Destructor
 * ============================================================================ */

static void handle_sigusr1(int sig) {
    (void)sig;
    atomic_store_explicit(&g_capture_enabled, true, memory_order_relaxed);
}

static void handle_sigusr2(int sig) {
    (void)sig;
    atomic_store_explicit(&g_capture_enabled, false, memory_order_relaxed);
}

static void before_fork(void) {
    /* Disarm ITIMER_PROF before fork so forked/exec'd children never inherit an armed SIGPROF timer */
    if (atomic_load_explicit(&g_nat_sampler_running, memory_order_relaxed)) {
        arm_prof_timer(false);
    }
}

static void after_fork_parent(void) {
    if (atomic_load_explicit(&g_nat_sampler_running, memory_order_relaxed) &&
        atomic_load_explicit(&g_capture_enabled, memory_order_relaxed)) {
        arm_prof_timer(true);
    }
}

static void after_fork_child(void) {
    /* Pure async-signal-safe C only — NO Obj-C / ARC calls allowed in a forked child before exec! */
    arm_prof_timer(false);
    g_trace_fp = NULL;
    atomic_store_explicit(&g_in_forked_child, true, memory_order_relaxed);
    atomic_store_explicit(&g_next_sym_id, 1, memory_order_relaxed);
    atomic_store_explicit(&g_inflight_cbs, 0, memory_order_relaxed);
    atomic_store_explicit(&g_resident_dumped, false, memory_order_relaxed);
    atomic_store_explicit(&g_nat_sampler_running, false, memory_order_relaxed);
    atomic_store_explicit(&g_wall_sampler_running, false, memory_order_relaxed);
}

static void write_metadata_header(id<MTLDevice> dev) {
    os_unfair_lock_lock(&g_write_lock);
    ensure_trace_file_locked();
    if (g_trace_fp) {
        NSProcessInfo *pi = [NSProcessInfo processInfo];
        NSString *procName = pi.processName ?: @"unknown";
        NSString *cmdLine = [pi.arguments componentsJoinedByString:@" "] ?: @"";

        fprintf(g_trace_fp, "{\"t\":\"meta\",\"pid\":%d,\"ppid\":%d,\"start_ns\":%llu,\"device\":",
                (int)getpid(), (int)getppid(), now_ns());
        json_write_escaped(g_trace_fp, dev.name.UTF8String);
        fprintf(g_trace_fp, ",\"recommended_max_working_set\":%llu,\"unified_memory\":%s,"
                            "\"has_hw_timestamps\":%s,\"per_dispatch\":%s,\"gpu_offset_ns\":%lld,"
                            "\"gpu_timestamp_freq_hz\":%llu,"
                            "\"supports_stage_boundary\":%s,\"supports_draw_boundary\":%s,"
                            "\"supports_dispatch_boundary\":%s,\"supports_blit_boundary\":%s,"
                            "\"mtl4_supported\":%s,\"mtl4_counter_heap\":%s,\"counter_sets\":[",
                (unsigned long long)dev.recommendedMaxWorkingSetSize,
                dev.hasUnifiedMemory ? "true" : "false",
                g_has_timestamp_counters ? "true" : "false",
                atomic_load_explicit(&g_per_dispatch, memory_order_relaxed) ? "true" : "false",
                (long long)g_gpu_to_cpu_offset_ns,
                (unsigned long long)g_gpu_ts_freq_hz,
                [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary] ? "true" : "false",
                [dev supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary] ? "true" : "false",
                [dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary] ? "true" : "false",
                [dev supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary] ? "true" : "false",
                [dev respondsToSelector:NSSelectorFromString(@"newMTL4CommandQueue")] ? "true" : "false",
                g_has_mtl4_counter_heap ? "true" : "false");
        BOOL firstCS = YES;
        for (id<MTLCounterSet> cs in dev.counterSets) {
            if (!firstCS) fputc(',', g_trace_fp);
            firstCS = NO;
            json_write_escaped(g_trace_fp, cs.name.UTF8String);
        }
        fputs("],\"counter_details\":[", g_trace_fp);
        BOOL firstCD = YES;
        for (id<MTLCounterSet> cs in dev.counterSets) {
            if (!firstCD) fputc(',', g_trace_fp);
            firstCD = NO;
            fputs("{\"set\":", g_trace_fp);
            json_write_escaped(g_trace_fp, cs.name.UTF8String);
            fputs(",\"counters\":[", g_trace_fp);
            BOOL firstC = YES;
            for (id<MTLCounter> c in cs.counters) {
                if (!firstC) fputc(',', g_trace_fp);
                firstC = NO;
                json_write_escaped(g_trace_fp, c.name.UTF8String);
            }
            fputs("]}", g_trace_fp);
        }
        fputs("],\"process\":", g_trace_fp);
        json_write_escaped(g_trace_fp, procName.UTF8String);
        fputs(",\"tag\":", g_trace_fp);
        json_write_escaped(g_trace_fp, g_process_tag[0] ? g_process_tag : NULL);
        fputs(",\"cmdline\":", g_trace_fp);
        json_write_escaped(g_trace_fp, cmdLine.UTF8String);
        fputs("}\n", g_trace_fp);
        fflush(g_trace_fp);
    }
    os_unfair_lock_unlock(&g_write_lock);
}

__attribute__((constructor))
static void msight_init(void) {
    if (atomic_exchange(&g_initialized, true)) return;

    const char *outDir = getenv("MSIGHT_OUT_DIR");
    if (!outDir || outDir[0] == '\0') {
        atomic_store(&g_capture_enabled, false);
        return;
    }
    snprintf(g_out_dir, sizeof(g_out_dir), "%s", outDir);

    const char *ctrlFile = getenv("MSIGHT_CONTROL_FILE");
    if (ctrlFile && ctrlFile[0] != '\0') {
        snprintf(g_control_file, sizeof(g_control_file), "%s", ctrlFile);
    }

    const char *tag = getenv("MSIGHT_PROCESS_TAG");
    if (tag && tag[0] != '\0') {
        snprintf(g_process_tag, sizeof(g_process_tag), "%s", tag);
    }

    const char *paused = getenv("MSIGHT_START_PAUSED");
    if (paused && (paused[0] == '1' || paused[0] == 't' || paused[0] == 'T')) {
        atomic_store(&g_capture_enabled, false);
    }

    const char *perDisp = getenv("MSIGHT_PER_DISPATCH");
    if (perDisp && (perDisp[0] == '1' || perDisp[0] == 't' || perDisp[0] == 'T')) {
        atomic_store(&g_per_dispatch, true);
    }

    const char *trackBufs = getenv("MSIGHT_TRACK_BUFFERS");
    if (trackBufs && trackBufs[0] == '0') {
        atomic_store(&g_track_buffers, false);
    }

    const char *natStacks = getenv("MSIGHT_NATIVE_STACKS");
    if (natStacks && (natStacks[0] == '1' || natStacks[0] == 't' || natStacks[0] == 'T')) {
        atomic_store(&g_native_stacks, true);
        const char *natHz = getenv("MSIGHT_NATIVE_HZ");
        if (natHz) {
            int hz = atoi(natHz);
            if (hz >= 10 && hz <= 500) g_nat_hz = hz;
        }
    }

    const char *wallStacks = getenv("MSIGHT_WALL_STACKS");
    if (wallStacks && (wallStacks[0] == '1' || wallStacks[0] == 't' || wallStacks[0] == 'T')) {
        atomic_store(&g_wall_stacks, true);
        const char *wallHz = getenv("MSIGHT_WALL_HZ");
        if (wallHz) {
            int hz = atoi(wallHz);
            if (hz >= 5 && hz <= 200) g_wall_hz = hz;
        }
    }

    const char *gpuTraceOut = getenv("MSIGHT_GPUTRACE_OUT");
    if (gpuTraceOut && gpuTraceOut[0] != '\0') {
        snprintf(g_gputrace_out, sizeof(g_gputrace_out), "%s", gpuTraceOut);
        const char *skipStr = getenv("MSIGHT_GPUTRACE_SKIP_CBS");
        const char *cntStr = getenv("MSIGHT_GPUTRACE_COUNT_CBS");
        if (skipStr) g_gputrace_skip_cbs = atoi(skipStr);
        if (cntStr) {
            int c = atoi(cntStr);
            if (c > 0) g_gputrace_count_cbs = c;
        }
        g_gputrace_state = 1;
    }

    pthread_atfork(before_fork, after_fork_parent, after_fork_child);
    signal(SIGUSR1, handle_sigusr1);
    signal(SIGUSR2, handle_sigusr2);

    @autoreleasepool {
        tl_internal_depth++;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev) {
            g_primary_device = dev;

            g_gpu_ts_freq_hz = query_device_timestamp_freq(dev);
            MTLTimestamp cpuTs = 0, gpuTs = 0;
            [dev sampleTimestamps:&cpuTs gpuTimestamp:&gpuTs];
            if (cpuTs > 0 && gpuTs > 0) {
                g_clk_cpu_anchor_ns = (uint64_t)cpuTs;
                g_clk_gpu_anchor_tick = (uint64_t)gpuTs;
                g_gpu_to_cpu_offset_ns = (int64_t)cpuTs - (int64_t)gpuTs;
            }

            if ([dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
                for (id<MTLCounterSet> cs in dev.counterSets) {
                    if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                        g_timestamp_counter_set = cs;
                        g_has_timestamp_counters = true;
                        break;
                    }
                }
            }

            hook_device_class(object_getClass(dev));

            /* Discover & hook Metal 3 concrete classes */
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q) {
                hook_queue_class(object_getClass(q));
                id<MTLCommandBuffer> cb1 = [q commandBuffer];
                if (cb1) {
                    hook_cb_class(object_getClass(cb1));
                    id<MTLComputeCommandEncoder> ce = [cb1 computeCommandEncoder];
                    if (ce) {
                        hook_compute_enc_class(object_getClass(ce));
                        [ce endEncoding];
                    }
                    id<MTLBlitCommandEncoder> be = [cb1 blitCommandEncoder];
                    if (be) {
                        hook_blit_enc_class(object_getClass(be));
                        [be endEncoding];
                    }
                }
                id<MTLCommandBuffer> cb2 = [q commandBufferWithUnretainedReferences];
                if (cb2) hook_cb_class(object_getClass(cb2));
            }

            /* Discover & hook Metal 4 concrete classes & MTL4CounterHeap if available on this OS/GPU */
            SEL selNew4Heap = NSSelectorFromString(@"newCounterHeapWithDescriptor:error:");
            if (NSClassFromString(@"MTL4CounterHeapDescriptor") && [dev respondsToSelector:selNew4Heap]) {
                g_has_mtl4_counter_heap = true;
            }
            SEL selNew4Q = NSSelectorFromString(@"newMTL4CommandQueue");
            SEL selNew4CB = NSSelectorFromString(@"newCommandBuffer");
            if ([dev respondsToSelector:selNew4Q] && [dev respondsToSelector:selNew4CB]) {
                id q4 = ((id(*)(id, SEL))(void *)objc_msgSend)(dev, selNew4Q);
                if (q4) hook_mtl4_queue_class(object_getClass(q4));
                id cb4 = ((id(*)(id, SEL))(void *)objc_msgSend)(dev, selNew4CB);
                if (cb4) hook_mtl4_cb_class(object_getClass(cb4));
            }

            write_metadata_header(dev);
            maybe_emit_clock_anchor(dev, true);
        }
        tl_internal_depth--;
    }

    if (atomic_load_explicit(&g_native_stacks, memory_order_relaxed) &&
        atomic_load_explicit(&g_capture_enabled, memory_order_relaxed)) {
        start_native_stack_sampler();
    }
    if (atomic_load_explicit(&g_wall_stacks, memory_order_relaxed) &&
        atomic_load_explicit(&g_capture_enabled, memory_order_relaxed)) {
        start_wall_stack_sampler();
    }
}

__attribute__((destructor))
static void msight_fini(void) {
    atomic_store(&g_shutdown, true);
    stop_native_stack_sampler();
    stop_wall_stack_sampler();

    int64_t driftNs = 0;
    if (g_primary_device && !atomic_load_explicit(&g_in_forked_child, memory_order_relaxed)) {
        MTLTimestamp cpu2 = 0, gpu2 = 0;
        [g_primary_device sampleTimestamps:&cpu2 gpuTimestamp:&gpu2];
        if (cpu2 > 0 && gpu2 > 0) {
            uint64_t predCpu = mtl3_gpu_ts_to_cpu_ns((uint64_t)gpu2);
            if (predCpu > 0) {
                driftNs = (int64_t)cpu2 - (int64_t)predCpu;
            }
            /* Emit final clock anchor before closing trace */
            os_unfair_lock_lock(&g_write_lock);
            if (g_trace_fp) {
                fprintf(g_trace_fp,
                        "{\"t\":\"clk\",\"pid\":%d,\"cpu_ns\":%llu,\"gpu_tick\":%llu,\"freq_hz\":%llu}\n",
                        (int)getpid(), (unsigned long long)cpu2, (unsigned long long)gpu2,
                        (unsigned long long)g_gpu_ts_freq_hz);
            }
            os_unfair_lock_unlock(&g_write_lock);
        }
    }

    os_unfair_lock_lock(&g_write_lock);
    if (g_trace_fp) {
        fprintf(g_trace_fp,
                "{\"t\":\"stats\",\"pid\":%d,\"events_written\":%llu,\"cbs_completed\":%llu,"
                "\"nat_dropped\":%llu,\"counter_alloc_failures\":%llu,\"clock_drift_ns\":%lld}\n",
                (int)getpid(),
                (unsigned long long)atomic_load_explicit(&g_events_written, memory_order_relaxed),
                (unsigned long long)atomic_load_explicit(&g_cb_completed_count, memory_order_relaxed),
                (unsigned long long)atomic_load_explicit(&g_nat_dropped_samples, memory_order_relaxed),
                (unsigned long long)atomic_load_explicit(&g_counter_alloc_failures, memory_order_relaxed),
                (long long)driftNs);
        fflush(g_trace_fp);
        fclose(g_trace_fp);
        g_trace_fp = NULL;
    }
    os_unfair_lock_unlock(&g_write_lock);
}
