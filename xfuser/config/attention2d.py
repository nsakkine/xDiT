"""--attention2d_degree: the size and grid of the attention2D sequence-parallel dimension.

attention2D (arXiv:2503.15758) splits the sequence over its ranks like ring attention, on a grid
of K/V groups x Q groups: each K/V group all-gathers K/V, each Q group exchanges Q chunks and
partial outputs, and each rank attends the Q chunks of its Q group to the K/V of its K/V group
(aiter's FusedGatherAttention). A K/V group is consecutive ranks on one host. The degree is
either a size N, whose K/V groups are the ranks of each host, or KV_GROUPxQ_GROUP, for example
8x2 on two hosts of 8; K/V groups smaller than a host emulate more hosts.
"""

import re
from typing import NamedTuple, Optional


class Attention2DDegree(NamedTuple):
    size: int
    # Ranks that all-gather K/V; None takes the ranks of each host.
    kv_group_size: Optional[int] = None


def parse_attention2d_degree(value) -> Attention2DDegree:
    if isinstance(value, Attention2DDegree):
        return value
    text = str(value).strip().lower()
    grid = re.fullmatch(r"(\d+)x(\d+)", text)
    if grid:
        kv_group, q_group = int(grid.group(1)), int(grid.group(2))
        if kv_group < 2 or q_group < 1:
            raise ValueError(
                f"--attention2d_degree {value!r}: the K/V group needs at least 2 ranks and the Q group at least 1"
            )
        return Attention2DDegree(kv_group * q_group, kv_group)
    if text.isdigit() and int(text) >= 1:
        return Attention2DDegree(int(text))
    raise ValueError(f"--attention2d_degree must be N or KV_GROUPxQ_GROUP (for example 8x2); got {value!r}")
