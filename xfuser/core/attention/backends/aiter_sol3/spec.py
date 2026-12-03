"""AITER MHA v4 Sol^3 (mode 4): Sol-Attn with a third, token level of routing.

Sol^3 computes the KV blocks its routing marks Full exactly, then, inside the
blocks it marks Mixed, the single keys that score above a threshold. Each other
block contributes through its pooled K/V, weighted by the keys of it not
computed. One BF16 row on gfx950.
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

SPECS = [
    Spec(
        AttentionBackendType.AITER_BF16_SOL3,
        impl=Impl("kernel:sol3", {}),
        # Routing thresholds are taken over the blocks one rank holds.
        ring=NEVER,
        sparsity=Sparsity.SOL,
        accepts=CALLS,
        requires=SYMBOL("aiter.ops.mha_v4:mha_v4_sol3") & ARCH("gfx950"),
    )
]
