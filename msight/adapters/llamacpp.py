"""Optional llama.cpp / ggml-metal integration helpers for msight.

Provides both Python-side helpers (for llama-cpp-python bindings) and a zero-dependency C/C++
snippet using `native/msight_api.h` (`dlsym(RTLD_DEFAULT, ...)`) for native `llama-cli`/`llama-server`.
"""

from __future__ import annotations

from ..inference import record_kv_cache, step_scope


def emit_llamacpp_decode_step(
    step_idx: int,
    n_tokens: int,
    n_past: int,
    kv_used_cells: int = 0,
    kv_total_cells: int = 0,
    kv_bytes_used: int = 0,
    kv_bytes_reserved: int = 0,
):
    """Return a context manager annotating a llama_decode() step + optional KV cache occupancy."""
    phase = "prefill" if n_tokens > 1 else "decode"
    if kv_total_cells > 0:
        record_kv_cache(
            used_blocks=kv_used_cells,
            total_blocks=kv_total_cells,
            block_size_tokens=1,
            bytes_used=kv_bytes_used,
            bytes_reserved=kv_bytes_reserved,
            label="llamacpp_kv",
        )
    return step_scope(
        phase=phase,
        step_idx=step_idx,
        batch_size=1,
        prefill_tokens=n_tokens if phase == "prefill" else 0,
        decode_tokens=n_tokens if phase == "decode" else 0,
    )


def llamacpp_c_integration_snippet() -> str:
    """Return a drop-in C++ snippet for instrumenting `llama_decode` / `ggml_metal_graph_compute`."""
    return r"""
// Drop-in zero-link msight instrumentation for llama.cpp (resolved dynamically when libmsight.dylib is loaded):
#include <dlfcn.h>
#include <stdio.h>
static uint64_t (*ms_push)(const char*, const char*, uint64_t, const char*) = nullptr;
static void (*ms_pop)(void) = nullptr;
static void msight_resolve_once() {
    static bool done = false;
    if (!done) {
        done = true;
        ms_push = (decltype(ms_push))dlsym(RTLD_DEFAULT, "msight_range_push_ex");
        ms_pop  = (decltype(ms_pop))dlsym(RTLD_DEFAULT, "msight_range_pop");
    }
}
// Around llama_decode(ctx, batch):
//   msight_resolve_once();
//   char meta[128]; snprintf(meta, sizeof(meta), "{\"event\":\"llm_step\",\"phase\":\"%s\",\"batch_size\":1,\"decode_tokens\":%d}", batch.n_tokens > 1 ? "prefill" : "decode", batch.n_tokens);
//   if (ms_push) ms_push("llama_decode", "llm.step", 0, meta);
//   int rc = llama_decode(ctx, batch);
//   if (ms_pop) ms_pop();
""".strip()
