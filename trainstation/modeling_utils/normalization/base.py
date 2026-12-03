from trainstation.arguments.base import BuildableArgs


class Normalization:
    class Config(BuildableArgs):
        normalized_shape: int
        eps: float = 1e-5
