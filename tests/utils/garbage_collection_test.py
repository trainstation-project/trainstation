import gc

from trainstation.utils import GarbageCollection


class _Cycle:
    def __init__(self) -> None:
        self.self_reference = self


def _count_cycles() -> int:
    return sum(type(obj) is _Cycle for obj in gc.get_objects())


def test_garbage_is_collected_only_at_the_interval() -> None:
    try:
        garbage_collection = GarbageCollection(interval=3)
        assert not gc.isenabled()
        # the objects alive at the start are frozen
        assert gc.get_freeze_count() > 0

        for global_step in [1, 2]:
            _Cycle()
            garbage_collection.step(global_step)

        # the automatic garbage collection is disabled, the cycles aren't collected till the interval
        assert _count_cycles() == 2

        garbage_collection.step(3)
        assert _count_cycles() == 0
    finally:
        gc.unfreeze()
        gc.enable()
