"""USP's K/V-split stage as attention2D (arXiv:2503.15758): the K/V all-gather fused with the MHA
v4 kernels on a grid of K/V groups x Q groups (ROCm, experimental).

Selected with --attention2d_degree N or KV_GROUPxQ_GROUP. attention2D is a sequence-parallel
dimension like ring: SP = ulysses x ring x attention2d, its group sits where the ring group would
(after Ulysses, which stays innermost), and it composes with Ulysses, CFG, PipeFusion and data
parallelism. USP runs the Ulysses all-to-all first; this stage then attends each rank's Q chunk
to the K/V chunks of the attention2D group. The op is aiter's FusedGatherAttention
(aiter.ops.fused_gather_attention, gfx950): within a K/V group each rank puts its K/V chunk to
every peer on SDMA copy engines while attention runs, the own chunk first and the remote chunks
with a kernel build whose workgroups wait for their head's chunks to land; within a Q group the
ranks exchange Q chunks and send the partial outputs back, which are merged by LSE.

* K/V groups: KV_GROUP consecutive ranks of the group, or the group's ranks on each host when the
  degree is a plain size; a K/V group must be on one host. The Q groups are the ranks with the
  same index in each K/V group.
* AITER_FUSED_GATHER_CROSS (optional, "sdma" / "rdma"): transport within a Q group. Default: SDMA
  when the Q group is on one host, RDMA (MORI GDA) otherwise.
* Precision follows the attention backend: AITER_BF16FP8, AITER_I8FP8, AITER_MXFP8, AITER_F8F6,
  AITER_MXFP6, AITER_F6F6, AITER_F6F4 and AITER_MXFP4 / AITER_F4F4 run the op's recipe of the
  same MHA v4 row, which quantizes Q, K and V per call and moves them quantized (the per-tensor
  and per-channel scales agreed by an all-reduce over the group); with MXFP6 or MXFP4 K or V the
  local sequence must be a multiple of 128, which models that pad by `pad_multiple` (Wan) make
  it. Other backends that do not quantize Q/K run it in
  bf16; other quantizing backends have no attention2D recipe.

MORI_ENABLE_SDMA=1 and HSA_ENABLE_IPC_MODE_LEGACY=1 must be set; XDIT_ATTENTION2D_CHECK=1 raises
when a peer's K/V misses the arrival timeout (at a host sync per call). Calls this path does not
cover run ring attention on the attention2D group instead (warning once per reason). The op is
opaque to torch.compile and tagged cudagraph_unsafe: every call advances host-side arrival
targets, which a CUDA graph replay would not.
"""

import functools
import importlib.util
import inspect
import math
import os
from typing import Optional

import torch

from xfuser.core.attention import registry as attention_registry
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.distributed import (
    get_attention2d_kv_group_size,
    get_attention2d_parallel_world_size,
    get_ulysses_parallel_world_size,
    model_parallel_is_initialized,
)
from xfuser.logger import init_logger, warn_once

logger = init_logger(__name__)

_UNFORWARDED_KWARGS = (
    "attn_mask",
    "pre_quantized",
    "q_descale",
    "k_descale",
    "v_descale",
    "seqlens_k",
    "return_lse",
    "indices_k",
)
_CUSTOM_OP_OPTIONS = (
    {"tags": (torch.Tag.cudagraph_unsafe,)}
    if hasattr(torch, "Tag") and "tags" in inspect.signature(torch.library.custom_op).parameters
    else {}
)
# The op's quantized recipes, by the MHA v4 backend whose dense row they run.
_RECIPES = {
    AttentionBackendType.AITER_BF16FP8: "bf16fp8",
    AttentionBackendType.AITER_I8FP8: "i8fp8",
    AttentionBackendType.AITER_MXFP8: "mxfp8",
    AttentionBackendType.AITER_F8F6: "f8f6",
    AttentionBackendType.AITER_MXFP6: "f6f8",
    AttentionBackendType.AITER_F6F6: "mxfp6",
    AttentionBackendType.AITER_F6F4: "f6f4",
    AttentionBackendType.AITER_MXFP4: "mxfp4",
    AttentionBackendType.AITER_F4F4: "mxfp4",
}
# Recipes with K or V laid out per 128-token tile, so a chunk must be whole tiles.
_TILED = ("f8f6", "f6f8", "mxfp6", "f6f4", "mxfp4")
_INSTANCES = {}
# Reading the timeout flag syncs the host on every call.
_CHECK_TIMEOUTS = os.environ.get("XDIT_ATTENTION2D_CHECK", "0") == "1"


def selected() -> bool:
    return model_parallel_is_initialized() and get_attention2d_parallel_world_size() > 1


@functools.cache
def _has_op() -> bool:
    try:
        return importlib.util.find_spec("aiter.ops.fused_gather_attention") is not None
    except ImportError:
        return False


@functools.cache
def _recipes() -> tuple:
    """The recipes the installed aiter's FusedGatherAttention takes."""
    from aiter.ops import fused_gather_attention as op

    if hasattr(op, "RECIPES"):
        return op.RECIPES
    if "recipe" in inspect.signature(op.FusedGatherAttention).parameters:
        return ("bf16", "fp8", "i8fp8", "mxfp8", "mxfp6", "mxfp4")
    return ("bf16",)


def recipe_for(backend) -> Optional[str]:
    """The op's recipe for `backend`, or None when the backend quantizes in a way it has none for."""
    if backend in _RECIPES:
        return _RECIPES[backend]
    spec = attention_registry.find(backend)
    return None if spec is not None and spec.low_precision else "bf16"


def pad_multiple(sp_world_size: int) -> int:
    """What a model pads its SP sequence to a multiple of: the SP world, or with a recipe laid out
    per 128-token tile, also a whole number of tiles per attention2D chunk."""
    if not selected():
        return sp_world_size
    from xfuser.core.distributed import get_runtime_state

    if recipe_for(get_runtime_state().attention_backend) not in _TILED:
        return sp_world_size
    return math.lcm(sp_world_size, get_attention2d_parallel_world_size() * 128)


def unsupported_reason(
    query,
    key,
    value,
    *,
    backend,
    joint: bool,
    is_causal: bool,
    dropout_p: float,
    fp8_comms,
    has_kv_cache: bool,
    head_balanced: bool,
    attention_kwargs,
    extra_inputs,
) -> Optional[str]:
    """Why the K/V-split stage of this USP call cannot run attention2D, or None if it can. query,
    key, value: the [b, H, s, d] inputs of the stage, after the Ulysses all-to-all."""
    if torch.version.hip is None:
        return "the SDMA transport needs ROCm"
    if not _has_op():
        return "the installed aiter has no FusedGatherAttention"
    if joint:
        return "joint attention tensors"
    if is_causal or dropout_p:
        return "causal attention or dropout"
    if fp8_comms is not None:
        return "FP8 communication"
    if has_kv_cache:
        return "PipeFusion KV cache"
    if head_balanced:
        return "head balancing"
    if extra_inputs:
        return "extra per-head inputs"
    spec = attention_registry.find(backend)
    if spec is not None and spec.sparsity is not None:
        return f"sparse backend {getattr(backend, 'name', backend)}"
    recipe = recipe_for(backend)
    if recipe is None:
        return f"backend {getattr(backend, 'name', backend)} quantizes in a way no attention2D recipe matches"
    if recipe not in _recipes():
        return f"the installed aiter's FusedGatherAttention has no {recipe} recipe"
    if recipe in _TILED and query.shape[2] % 128:
        return f"the {recipe} recipe needs a local sequence that is a multiple of 128, not {query.shape[2]}"
    kwargs = attention_kwargs or {}
    unforwarded = [k for k in _UNFORWARDED_KWARGS if kwargs.get(k) is not None]
    if unforwarded:
        return f"attention_kwargs {unforwarded}"
    if not (query.shape == key.shape == value.shape):
        return "Q and K/V of different shapes"
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        return f"dtype {query.dtype} (bf16 only)"
    if query.shape[3] != 128:
        return f"head dim {query.shape[3]} (128 only)"
    valid_kv_len = kwargs.get("valid_kv_len")
    world = get_attention2d_parallel_world_size()
    if valid_kv_len is not None and not 0 <= world * query.shape[2] - valid_kv_len < query.shape[2]:
        return f"valid_kv_len {valid_kv_len} leaves padding beyond the last rank's chunk"
    return None


def _instance(heads: int, local_seq: int, recipe: str = "bf16"):
    key = (heads, local_seq, recipe)
    if key not in _INSTANCES:
        from aiter.ops.fused_gather_attention import FusedGatherAttention
        from yunchang.globals import PROCESS_GROUP

        kv_group_size = get_attention2d_kv_group_size()
        logger.info(
            f"attention2D: {heads} heads x {local_seq} local tokens over "
            f"{get_attention2d_parallel_world_size()} ranks (K/V group {kv_group_size or 'ranks per host'}), "
            f"{recipe}."
        )
        kwargs = {} if recipe == "bf16" else {"recipe": recipe}
        _INSTANCES[key] = FusedGatherAttention(
            heads,
            local_seq,
            group=PROCESS_GROUP.RING_PG,
            node_size=kv_group_size,
            **kwargs,
        )
    return _INSTANCES[key]


def _check_timeouts(fga):
    if _CHECK_TIMEOUTS and fga.timed_out():
        raise RuntimeError("attention2D: a peer's K/V did not arrive within the timeout")


def _valid_kv_len(attention_kwargs) -> Optional[int]:
    valid_kv_len = (attention_kwargs or {}).get("valid_kv_len")
    return None if valid_kv_len is None else int(valid_kv_len)


@torch.library.custom_op("xfuser::attention2d", mutates_args=(), **_CUSTOM_OP_OPTIONS)
def _attention2d(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, valid_kv_len: Optional[int], recipe: str
) -> torch.Tensor:
    """[b, H, s, d] inputs -> contiguous [b, s, H, d] output."""
    b, h, s, d = query.shape
    fga = _instance(h, s, recipe)
    out = torch.empty((b, s, h, d), dtype=query.dtype, device=query.device)
    for i in range(b):
        q, k, v = (t[i] if t.stride(-1) == 1 else t[i].contiguous() for t in (query, key, value))
        fga(q, k, v, out[i], valid_kv_len=valid_kv_len, token_major=True)
    _check_timeouts(fga)
    return out


@_attention2d.register_fake
def _(query, key, value, valid_kv_len, recipe):
    b, h, s, d = query.shape
    return query.new_empty((b, s, h, d))


@torch.library.custom_op("xfuser::attention2d_wan", mutates_args=(), **_CUSTOM_OP_OPTIONS)
def _attention2d_wan(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    norm_k_weight: torch.Tensor,
    norm_k_eps: float,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
    valid_kv_len: Optional[int],
) -> torch.Tensor:
    """Wan self-attention: query [b, s, H, d] already normed and rotated, key the raw [b, s, H*d]
    projection, value [b, s, H, d] -> contiguous [b, s, H, d]. K's RMSNorm + RoPE stores
    straight into the SDMA send buffer, head-major."""
    from xfuser.model_executor.layers.fused_qk_norm_rope_wan_flydsl import wan_norm_rope_head_major_into

    b, s, h, d = query.shape
    fga = _instance(h, s)
    out = torch.empty((b, s, h, d), dtype=query.dtype, device=query.device)
    for i in range(b):
        k_buf = fga.next_k()
        wan_norm_rope_head_major_into(
            key[i : i + 1], norm_k_weight, norm_k_eps, freqs_cos, freqs_sin, h, k_buf.view(-1), k_buf.stride(0)
        )
        fga(
            query[i].transpose(0, 1),
            None,
            value[i].transpose(0, 1),
            out[i],
            valid_kv_len=valid_kv_len,
            token_major=True,
        )
    _check_timeouts(fga)
    return out


@_attention2d_wan.register_fake
def _(query, key, value, norm_k_weight, norm_k_eps, freqs_cos, freqs_sin, valid_kv_len):
    return torch.empty_like(query, memory_format=torch.contiguous_format)


def run(query, key, value, **settings) -> Optional[torch.Tensor]:
    """The K/V-split stage of USP on attention2D for [b, H, s, d] inputs (returned as a
    [b, H, s, d] view of token-major storage), or None when the call takes ring attention on the
    attention2D group. `settings` are `unsupported_reason`'s keyword arguments."""
    reason = unsupported_reason(query, key, value, **settings)
    if reason is not None:
        warn_once(logger, f"attention2D: {reason}; using ring attention on the attention2D group.")
        return None
    out = _attention2d(query, key, value, _valid_kv_len(settings["attention_kwargs"]), recipe_for(settings["backend"]))
    return out.transpose(1, 2)


def wan_unsupported_reason(query, value, norm_k, heads: int, **settings) -> Optional[str]:
    """Why a Wan self-attention call cannot take `wan_attention`, or None if it can. query /
    value: the raw [b, s, H*d] projections. `settings` are `unsupported_reason`'s keyword
    arguments other than the tensors. Calls refused here go through USP, which may still run
    attention2D after its Ulysses all-to-all."""
    if get_ulysses_parallel_world_size() != 1:
        return "Ulysses parallelism (K must go through the all-to-all)"
    recipe = recipe_for(settings["backend"])
    if recipe not in (None, "bf16"):
        return f"the {recipe} recipe quantizes K itself"
    q = query.unflatten(2, (heads, -1)).transpose(1, 2)
    v = value.unflatten(2, (heads, -1)).transpose(1, 2)
    reason = unsupported_reason(q, q, v, **settings)
    if reason is None and (not isinstance(norm_k, torch.nn.RMSNorm) or norm_k.weight is None or norm_k.eps is None):
        reason = "a K norm other than an affine RMSNorm with explicit eps"
    return reason


def wan_attention(query, key, value, norm_k, rotary_emb, attention_kwargs) -> torch.Tensor:
    """Wan self-attention on this path (check `wan_unsupported_reason` first). query: [b, s, H, d]
    normed and rotated; key: the raw [b, s, H*d] projection, normed and rotated here into the
    send buffer; value: [b, s, H, d]. Returns [b, s, H, d]."""
    return _attention2d_wan(
        query,
        key,
        value,
        norm_k.weight,
        float(norm_k.eps),
        rotary_emb[0],
        rotary_emb[1],
        _valid_kv_len(attention_kwargs),
    )
