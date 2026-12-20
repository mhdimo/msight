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
 * Push a named CPU timeline range with explicit parent correlation ID and optional JSON metadata.
 * Returns the newly assigned correlation ID (0 if depth exceeded).
 */
uint64_t msight_range_push_ex(const char *name, const char *category, uint64_t parent_corr_id, const char *meta_json);

/**
 * Pop the most recent CPU timeline range on the calling thread.
 */
void msight_range_pop(void);

/**
 * Bind an explicit execution context (correlation ID, request ID, framework op) on the calling thread.
 * Enables async worker-thread context propagation into Metal command buffers.
 */
void msight_set_context(uint64_t corr_id, const char *req_id, const char *op_name);

/**
 * Clear the explicit thread-local execution context.
 */
void msight_clear_context(void);

/**
 * Return the active correlation ID on the calling thread (active range or explicit context, 0 if none).
 */
uint64_t msight_current_corr_id(void);

/**
 * Emit a point-in-time marker event (e.g., "token_generated", "request_start").
 */
void msight_mark(const char *name, const char *meta);

/**
 * Emit a structured JSON event record (e.g., LLM inference, shape, KV-cache, MoE, or spec-decode metadata).
 * Payload must be a valid JSON object string (e.g., "{\"req_id\":\"r1\",\"step\":4}").
 */
void msight_emit_event(const char *kind, const char *json_payload);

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
