from trainstation.config_utils import BuildableArgs


class Normalization:
    class Config(BuildableArgs):
        normalized_shape: int
        eps: float = 1e-5
