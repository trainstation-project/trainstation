def ceil_divide(x: int, y: int) -> int:
    return (x + y - 1) // y


def divide_if_divisible(dividend: int, divisor: int, msg: str = "") -> int:
    assert dividend % divisor == 0, msg
    return dividend // divisor


def get_next_power_of_2(x: int) -> int:
    """smallest power of 2 that is >= x (a Triton block size for x elements)"""

    assert x > 0, f"x should be positive, got ({x})"
    return 1 << (x - 1).bit_length()
