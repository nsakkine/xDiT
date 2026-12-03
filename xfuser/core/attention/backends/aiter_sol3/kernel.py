"""AITER Sol^3 launcher. Imported when AITER_BF16_SOL3 is selected."""

from aiter.ops.mha_v4 import mha_v4_sol3

from xfuser.core.attention.spec import AttnCall

DEFAULT_BETAS = (1.9, 0.0, 1.125)


def sol3(query, key, value, call: AttnCall):
    """Sol^3 over BHSD bf16 tensors. A declared trailing key pad is dropped by length."""
    kwargs = call.attention_kwargs
    beta1, beta2, beta3 = kwargs.get("sol3_betas") or DEFAULT_BETAS
    query = query.permute(0, 2, 1, 3).contiguous()
    key = key.permute(0, 2, 1, 3).contiguous()
    value = value.permute(0, 2, 1, 3).contiguous()
    if call.varlen is not None:
        valid = int(kwargs["valid_kv_len"])
        key, value = key[:, :valid].contiguous(), value[:, :valid].contiguous()
    out = mha_v4_sol3(query, key, value, beta1, beta2, beta3)
    return out.permute(0, 2, 1, 3), None
