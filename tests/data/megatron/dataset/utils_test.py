import numpy as np
import pytest

from trainstation.data.megatron.dataset.utils import build_blending_indices, build_sample_idx


def _get_sample_idx(sizes: list[int], doc_idx: list[int], sequence_length: int, num_samples: int) -> list[list[int]]:
    """the start (position in doc_idx, offset in the document) of every sample of sequence_length + 1 tokens, the
    last token of a sample is the first of the next one, and where the last sample ends"""

    # the (position in doc_idx, offset) of every token of the concatenated documents
    tokens = [(position, offset) for position, doc_id in enumerate(doc_idx) for offset in range(sizes[doc_id])]
    return [list(tokens[sample * sequence_length]) for sample in range(num_samples + 1)]


@pytest.mark.parametrize("sequence_length", [2, 7, 64])
def test_build_sample_idx_cuts_the_documents_into_samples(sequence_length: int) -> None:
    rng = np.random.default_rng(sequence_length)
    # empty documents included
    sizes = rng.integers(0, 50, size=40).astype(np.int32)
    num_epochs = 2
    doc_idx = np.concatenate([rng.permutation(sizes.shape[0]) for _ in range(num_epochs)])
    tokens_per_epoch = int(sizes.sum())

    sample_idx = build_sample_idx(sizes, doc_idx, sequence_length, num_epochs, tokens_per_epoch)

    num_samples = (num_epochs * tokens_per_epoch - 1) // sequence_length
    assert sample_idx.dtype == np.int64
    assert sample_idx.tolist() == _get_sample_idx(sizes.tolist(), doc_idx.tolist(), sequence_length, num_samples)


def test_build_sample_idx_fails_on_a_document_out_of_range() -> None:
    sizes = np.array([10, 10], dtype=np.int32)
    doc_idx = np.array([0, 2], dtype=np.int64)

    with pytest.raises(ValueError, match="doc_idx"):
        build_sample_idx(sizes, doc_idx, 4, 1, 20)


@pytest.mark.parametrize("weights", [[1.0], [0.5, 0.5], [0.7, 0.2, 0.1], [0.05, 0.9, 0.05]])
def test_build_blending_indices_follows_the_weights(weights: list[float]) -> None:
    size = 1000
    dataset_index = np.zeros(size, dtype=np.int16)
    dataset_sample_index = np.zeros(size, dtype=np.int64)

    build_blending_indices(dataset_index, dataset_sample_index, weights, len(weights), size)

    for dataset, weight in enumerate(weights):
        samples = np.flatnonzero(dataset_index == dataset)
        # every dataset gets its share of the samples, in order
        assert abs(samples.shape[0] - weight * size) <= 1
        assert dataset_sample_index[samples].tolist() == list(range(samples.shape[0]))


def test_build_blending_indices_fails_without_a_weight_per_dataset() -> None:
    dataset_index = np.zeros(10, dtype=np.int16)
    dataset_sample_index = np.zeros(10, dtype=np.int64)

    with pytest.raises(ValueError, match="weight"):
        build_blending_indices(dataset_index, dataset_sample_index, [1.0], 2, 10)


def test_build_sample_idx_reads_misaligned_sizes() -> None:
    # the sizes of a memory mapped index start where its header ends, not always at a multiple of 4 bytes
    buffer = np.zeros(4 * 10 + 1, dtype=np.uint8)
    sizes = buffer[1:].view(np.int32)
    sizes[:] = 5
    assert not sizes.flags.aligned

    sample_idx = build_sample_idx(sizes, np.arange(10), 4, 1, 50)

    assert sample_idx.tolist() == _get_sample_idx([5] * 10, list(range(10)), 4, (50 - 1) // 4)
