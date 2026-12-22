import numpy as np

def build_blending_indices(
    dataset_index: np.ndarray, dataset_sample_index: np.ndarray, weights: list[float], num_datasets: int, size: int
) -> None:
    """Assigns every sample to the dataset that is the most behind its weight and to the next sample of that dataset,
    in place. dataset_index is int16 and dataset_sample_index int64, both contiguous."""

def build_sample_idx(
    sizes: np.ndarray, doc_idx: np.ndarray, seq_length: int, num_epochs: int, tokens_per_epoch: int
) -> np.ndarray:
    """The (num_samples + 1, 2) int64 sample index of a GPT dataset: the position in doc_idx and the token offset in
    that document where every sample of seq_length + 1 tokens starts. sizes is int32 and doc_idx int64, both
    contiguous and aligned."""
