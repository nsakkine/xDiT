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


@pytest.mark.parametrize(
    "selected, backend, degree, sp, multiple",
    [
        (False, B.AITER_F6F6, 8, 8, 8),
        (True, B.AITER_BF16, 8, 8, 8),
        (True, B.AITER_I8FP8, 8, 8, 8),
        (True, B.AITER_F6F6, 8, 8, 1024),
        (True, B.AITER_MXFP4, 4, 8, 512),
        (True, B.AITER_MXFP6, 2, 6, 768),
    ],
)
def test_tiled_recipe_pads_to_whole_tiles_per_chunk(monkeypatch, selected, backend, degree, sp, multiple):
    from types import SimpleNamespace

    from xfuser.core import distributed
    from xfuser.model_executor.layers import usp_attention2d

    monkeypatch.setattr(usp_attention2d, "selected", lambda: selected)
    monkeypatch.setattr(usp_attention2d, "get_attention2d_parallel_world_size", lambda: degree)
    monkeypatch.setattr(distributed, "get_runtime_state", lambda: SimpleNamespace(attention_backend=backend))
    assert usp_attention2d.pad_multiple(sp) == multiple
