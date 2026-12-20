"""msight: GPU Systems & Inference Profiler for Apple Silicon."""

from .nvtx import clear_context, current_corr_id, emit_event, mark, range, set_capture_enabled, set_context

__version__ = "0.6.0"
__all__ = [
    "range",
    "mark",
    "set_capture_enabled",
    "set_context",
    "clear_context",
    "current_corr_id",
    "emit_event",
    "__version__",
]
