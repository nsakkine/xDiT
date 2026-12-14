"""AITER MHA v4 Sol^3 (mode 4): Sol-Attn with a third, token level of routing.

Sol^3 computes the KV blocks its routing marks Full exactly, then, inside the
blocks it marks Mixed, the single keys that score above a threshold. Each other
block contributes through its pooled K/V, weighted by the keys of it not
computed. Seven rows on gfx950, each with the Q/K/V of the Sol recipe of its
name: BF16, BF16FP8, I8FP8, FP8, MXFP8, F6F6 and MXFP4. F6F6's and MXFP4's
gathered keys take V from an FP8 copy, since their packed V cannot be read by
key. gfx942 has the BF16, BF16FP8, I8FP8 and FP8 rows.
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

MXFP8_SCALES = {
    "q_scale_mode": "E8M0_PER_1X32",
    "k_scale_mode": "E8M0_PER_1X32",
    "v_scale_mode": "F32_PER_TENSOR",
}
# AITER_<name>_SOL3 and the recipe mha_v4_sol3 runs for it: a qkv_format, a v_format where V's
# differs, and for MXFP8 the scale modes that select it from FP8. "native" is the GPU's FP8 E4M3.
RECIPES = {
    "BF16": {"qkv_format": "BF16"},
    "BF16FP8": {"qkv_format": "BF16", "v_format": "native"},
    "I8FP8": {"qkv_format": "INT8", "v_format": "native"},
    "FP8": {"qkv_format": "native"},
    "MXFP8": {"qkv_format": "native", **MXFP8_SCALES},
    "F6F6": {"qkv_format": "MXFP6"},
    "MXFP4": {"qkv_format": "MXFP4"},
}
GFX950 = ARCH("gfx950")
GFX950_OR_GFX942 = ARCH("gfx950", "gfx942")
ARCHS = {
    "BF16": GFX950_OR_GFX942,
    "BF16FP8": GFX950_OR_GFX942,
    "I8FP8": GFX950_OR_GFX942,
    "FP8": GFX950_OR_GFX942,
}

SPECS = [
    Spec(
        AttentionBackendType[f"AITER_{name}_SOL3"],
        impl=Impl("kernel:sol3", recipe),
        # Routing thresholds are taken over the blocks one rank holds.
        ring=NEVER,
        sparsity=Sparsity.SOL,
        low_precision=recipe["qkv_format"] != "BF16",
        accepts=CALLS,
        requires=SYMBOL("aiter.ops.mha_v4:mha_v4_sol3") & ARCHS.get(name, GFX950),
    )
    for name, recipe in RECIPES.items()
]
