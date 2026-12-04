"""Configure attention for GPU preparation and single-object editing."""

import os


def configure_backend():
    """Select attention before importing TRELLIS or its sparse modules."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("the demo requires a CUDA GPU and a compatible TRELLIS environment")
    backend = "flash_attn" if torch.cuda.get_device_capability()[0] >= 8 else "xformers"
    os.environ.setdefault("ATTN_BACKEND", backend)
    os.environ.setdefault("SPARSE_ATTN_BACKEND", os.environ["ATTN_BACKEND"])
    print(f"[init] Attention backends: dense={os.environ['ATTN_BACKEND']}, "
          f"sparse={os.environ['SPARSE_ATTN_BACKEND']}")
    os.environ.setdefault("SPCONV_ALGO", "native")
