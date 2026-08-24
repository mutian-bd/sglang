import importlib
from functools import lru_cache
from typing import Callable, Optional


@lru_cache(maxsize=1)
def get_copy_mamba_slots() -> Optional[Callable]:
    """Return the optional fused state-copy API from sgl-kernel-npu."""
    try:
        module = importlib.import_module(
            "sgl_kernel_npu.mamba.mamba_state_update_triton"
        )
    except ImportError:
        return None

    fn = getattr(module, "copy_mamba_slots", None)
    return fn if callable(fn) else None
