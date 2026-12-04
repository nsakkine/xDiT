import pytest

from xfuser.core.attention.spec import AttentionBackendType as B
from xfuser.model_executor.layers.usp_attention2d import recipe_for


@pytest.mark.parametrize(
    "backend, recipe",
    [
        (B.AITER_BF16, "bf16"),
        (B.SDPA_FLASH, "bf16"),
        (B.AITER_BF16FP8, "bf16fp8"),
        (B.AITER_I8FP8, "i8fp8"),
        (B.AITER_MXFP8, "mxfp8"),
        (B.AITER_F8F6, "f8f6"),
        (B.AITER_MXFP6, "f6f8"),
        (B.AITER_F6F6, "mxfp6"),
        (B.AITER_F6F4, "f6f4"),
        (B.AITER_MXFP4, "mxfp4"),
        (B.AITER_F4F4, "mxfp4"),
    ],
)
def test_backend_selects_the_recipe_of_its_mha_v4_row(backend, recipe):
    assert recipe_for(backend) == recipe


@pytest.mark.parametrize("backend", [B.SAGE, B.AITER_F8F6_SPARGE])
def test_quantizing_backend_without_a_recipe_has_none(backend):
    # attention2D then leaves the call to ring attention with the backend itself.
    assert recipe_for(backend) is None
