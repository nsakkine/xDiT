"""AITER Sol^3 launcher. Imported when one of the AITER_*_SOL3 backends is selected."""

from typing import Optional

from aiter.ops.mha_v4 import (
    AttentionFormat,
    AttentionScaleMode,
    mha_v4_sol3,
    native_fp8_format,
)

from xfuser.core.attention.spec import AttnCall

DEFAULT_BETAS = (1.9, 0.0, 1.125)


def _format(name):
    """An AttentionFormat by name, with "native" resolved against the active GPU."""
    return native_fp8_format() if name == "native" else AttentionFormat[name]


def sol3(
    query,
    key,
    value,
    call: AttnCall,
    *,
    qkv_format: str,
    v_format: Optional[str] = None,
    **scale_modes: str,
):
    """Sol^3 over BHSD bf16 tensors, quantized to `qkv_format` (V to `v_format` where given) under
    `scale_modes` (mha_v4_sol3's q/k/v_scale_mode, by name) inside the op. A declared trailing key
    pad is dropped by length."""
    kwargs = call.attention_kwargs
    beta1, beta2, beta3 = kwargs.get("sol3_betas") or DEFAULT_BETAS
    query = query.permute(0, 2, 1, 3).contiguous()
    key = key.permute(0, 2, 1, 3).contiguous()
    value = value.permute(0, 2, 1, 3).contiguous()
    if call.varlen is not None:
        valid = int(kwargs["valid_kv_len"])
        key, value = key[:, :valid].contiguous(), value[:, :valid].contiguous()
    out = mha_v4_sol3(
        query,
        key,
        value,
        beta1,
        beta2,
        beta3,
        qkv_format=_format(qkv_format),
        v_format=None if v_format is None else _format(v_format),
        **{name: AttentionScaleMode[mode] for name, mode in scale_modes.items()},
    )
    return out.permute(0, 2, 1, 3), None
