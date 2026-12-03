"""AITER MHA v4 Sol^3 (mode 4): Sol-Attn with a third, token level of routing.

Sol^3 computes the KV blocks its routing marks Full exactly, then, inside the
blocks it marks Mixed, the single keys that score above a threshold. Each other
block contributes through its pooled K/V, weighted by the keys of it not
computed. Two rows on gfx950: BF16, and F6F6, MXFP6 Q/K/V as in the F6F6 Sol
recipe, whose gathered keys take V from an FP8 copy.
"""

from xfuser.core.attention.constraints import (
    BF16,
    HEAD_DIM,
    NO_DROPOUT,
    NON_CAUSAL,
    TRAILING_PAD_KEYS,
)
from xfuser.core.attention.requirements import ARCH, NEVER, SYMBOL
from xfuser.core.attention.spec import AttentionBackendType, Impl, Sparsity, Spec

CALLS = NO_DROPOUT & NON_CAUSAL & BF16 & HEAD_DIM(128) & TRAILING_PAD_KEYS

# AITER_<name>_SOL3 and the qkv_format mha_v4_sol3 takes for it.
RECIPES = {"BF16": "BF16", "F6F6": "MXFP6"}

SPECS = [
    Spec(
        AttentionBackendType[f"AITER_{name}_SOL3"],
        impl=Impl("kernel:sol3", {"qkv_format": qkv_format}),
        # Routing thresholds are taken over the blocks one rank holds.
        ring=NEVER,
        sparsity=Sparsity.SOL,
        low_precision=qkv_format != "BF16",
        accepts=CALLS,
        requires=SYMBOL("aiter.ops.mha_v4:mha_v4_sol3") & ARCH("gfx950"),
    )
    for name, qkv_format in RECIPES.items()
]
