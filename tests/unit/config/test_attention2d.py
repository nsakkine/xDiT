import pytest

from xfuser.cli import get_nproc_from_args
from xfuser.config.args import xFuserArgs
from xfuser.config.attention2d import Attention2DDegree, parse_attention2d_degree
from xfuser.config.config import SequenceParallelConfig


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, Attention2DDegree(1)),
        ("8", Attention2DDegree(8)),
        ("8x2", Attention2DDegree(16, 8)),
        (" 2X4 ", Attention2DDegree(8, 2)),
    ],
)
def test_degree_is_a_size_or_a_kv_by_q_grid(value, expected):
    assert parse_attention2d_degree(value) == expected


@pytest.mark.parametrize("value", ["0", "1x8", "4x0", "x2", "4x2x2", "-2", "four"])
def test_malformed_degree_is_rejected(value):
    with pytest.raises(ValueError, match="attention2d_degree"):
        parse_attention2d_degree(value)


def test_launcher_counts_the_attention2d_ranks():
    args = ["--use_cfg_parallel", "--ulysses_degree", "4", "--attention2d-degree", "4x2"]

    assert get_nproc_from_args(args) == 64
    assert get_nproc_from_args(["--attention2d_degree=8"]) == 8


def test_args_build_the_sequence_parallel_grid():
    args = xFuserArgs(model="test", ulysses_degree=2, attention2d_degree="2x2")

    assert args.attention2d == Attention2DDegree(4, 2)
    assert args.kv_split_degree == 4


def test_attention2d_and_ring_are_exclusive():
    with pytest.raises(ValueError, match="both split K/V"):
        xFuserArgs(model="test", ring_degree=2, attention2d_degree=2)
    with pytest.raises(ValueError, match="both split K/V"):
        SequenceParallelConfig(ring_degree=2, attention2d_degree=2)


def test_attention2d_is_part_of_the_sequence_parallel_degree():
    config = SequenceParallelConfig(ulysses_degree=4, attention2d_degree=4, attention2d_kv_group_size=2)

    assert config.sp_degree == 16
    with pytest.raises(ValueError, match="does not divide"):
        SequenceParallelConfig(attention2d_degree=6, attention2d_kv_group_size=4)
    with pytest.raises(ValueError, match="at least 2"):
        SequenceParallelConfig(attention2d_degree=4, attention2d_kv_group_size=1)
