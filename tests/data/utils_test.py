from trainstation.data import custom_iterator, get_next_batch


def test_custom_iterator() -> None:
    assert custom_iterator(None, infinite=True) is None
    assert list(custom_iterator([1, 2], infinite=False)) == [1, 2]

    iterator = custom_iterator([1, 2], infinite=True)
    assert [next(iterator) for _ in range(5)] == [1, 2, 1, 2, 1]


def test_get_next_batch() -> None:
    assert get_next_batch(None) is None
    assert get_next_batch(iter([{"a": 1}])) == {"a": 1}
