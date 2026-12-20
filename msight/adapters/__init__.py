"""Optional lightweight LLM framework adapters built on msight_api.

Adapters require zero changes to libmsight.dylib and degrade to no-ops if the target
framework is not installed in the current Python environment.
"""

from .llamacpp import emit_llamacpp_decode_step, llamacpp_c_integration_snippet
from .mlx_adapter import install_mlx_adapter
from .torch_mps import install_torch_mps_adapter
from .vllm_metal import install_vllm_metal_adapter

__all__ = [
    "install_vllm_metal_adapter",
    "install_mlx_adapter",
    "install_torch_mps_adapter",
    "emit_llamacpp_decode_step",
    "llamacpp_c_integration_snippet",
]
