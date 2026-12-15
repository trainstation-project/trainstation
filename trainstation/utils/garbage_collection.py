import gc
import logging
import time

from trainstation.logging_utils import log_rank_0


class GarbageCollection:
    def __init__(self, interval: int) -> None:
        self.interval = interval

        gc.disable()
        self.collect("initial garbage collection", generation=2)

        # created after the model, the optimizer and the checkpoint are loaded, what survives the full collection is
        # long-lived (modules, parameters, optimizer states etc), freezing moves it to the permanent generation so the
        # later collections don't traverse it, it is frozen only once since an object frozen later (like an async
        # save's staged copy) is never collected if it ends up in a reference cycle
        gc.freeze()

    def step(self, global_step: int) -> None:
        if global_step % self.interval == 0:
            self.collect("periodic garbage collection")

    @staticmethod
    def collect(reason: str, generation: int = 1) -> None:
        start_time = time.perf_counter()
        gc.collect(generation)
        log_rank_0(logging.DEBUG, f"{reason} took {time.perf_counter() - start_time:.2f} seconds")
