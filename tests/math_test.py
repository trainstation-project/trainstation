import pytest

from trainstation.math import ceil_divide, divide_if_divisible, get_next_power_of_2


@pytest.mark.parametrize("x,y,expected", [(0, 4, 0), (1, 4, 1), (4, 4, 1), (5, 4, 2), (8, 4, 2), (9, 4, 3)])
def test_ceil_divide(x: int, y: int, expected: int) -> None:
    assert ceil_divide(x, y) == expected


def test_divide_if_divisible() -> None:
    assert divide_if_divisible(8, 4) == 2

    with pytest.raises(AssertionError, match="not a multiple"):
        divide_if_divisible(8, 3, "not a multiple")


@pytest.mark.parametrize("x,expected", [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (64, 64), (65, 128), (1000, 1024)])
def test_get_next_power_of_2(x: int, expected: int) -> None:
    assert get_next_power_of_2(x) == expected


def test_get_next_power_of_2_needs_a_positive_number() -> None:
    with pytest.raises(AssertionError, match="should be positive"):
        get_next_power_of_2(0)
