"""msight: Nsight-style GPU Systems & Compute Profiler for Apple Silicon Metal."""

from .nvtx import mark, range, set_capture_enabled

__version__ = "0.1.0"
__all__ = ["range", "mark", "set_capture_enabled", "__version__"]
