from trainstation.config_utils import BuildableArgs


class PositionEmbedding:
    class Config(BuildableArgs):
        # positions of a learned embedding, or the positions the RoPE cos / sin are precomputed for (longer sequences
        # grow the cache)
        max_position_embeddings: int
