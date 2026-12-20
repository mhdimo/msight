#ifndef MSIGHT_API_H
#define MSIGHT_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Push a named CPU timeline range (analogous to nvtxRangePushA).
 * Recorded in the active msight trace if libmsight.dylib is loaded.
 */
void msight_range_push(const char *name, const char *category);

/**
 * Pop the most recent CPU timeline range on the calling thread.
 */
void msight_range_pop(void);

/**
 * Emit a point-in-time marker event (e.g., "token_generated", "request_start").
 */
void msight_mark(const char *name, const char *meta);

/**
 * Programmatically enable (1) or pause (0) capture in the current process.
 */
void msight_set_capture_enabled(int enabled);

/**
 * Returns 1 if msight capture is currently active, 0 otherwise.
 */
int msight_is_capture_enabled(void);

/**
 * Flush trace output buffers to disk.
 */
void msight_flush(void);

#ifdef __cplusplus
}
#endif

#endif /* MSIGHT_API_H */
