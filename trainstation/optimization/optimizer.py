from trainstation.optimization.lr_scheduler import LRSchedulerContainer


class OptimizerContainer(LRSchedulerContainer):
    def zero_grad(self) -> None:
        for optimizer in self:
            optimizer.zero_grad()
