import numpy as np
import pytest
import torch

from tools.merge_data import main
from trainstation.data.megatron import MMapIndexedDataset, MMapIndexedDatasetBuilder, get_bin_path, get_idx_path


def _write_dataset(path_prefix: str, documents: list[list[int]], dtype: type = np.int32) -> None:
    builder = MMapIndexedDatasetBuilder(get_bin_path(path_prefix), dtype=dtype)
    for document in documents:
        builder.add_item(torch.tensor(document))
        builder.end_document()
    builder.finalize(get_idx_path(path_prefix))


def _read_documents(path_prefix: str) -> list[list[int]]:
    dataset = MMapIndexedDataset(path_prefix)
    return [dataset[i].tolist() for i in range(len(dataset))]


def test_main_concatenates_the_documents_in_order(tmp_path) -> None:
    _write_dataset(f"{tmp_path}/a", [[1, 2, 3], [4]])
    _write_dataset(f"{tmp_path}/b", [[5, 6]])
    _write_dataset(f"{tmp_path}/c", [[7], [8, 9], [10]])

    # the output directory is created
    main(
        [
            "--input-prefixes",
            f"{tmp_path}/a",
            f"{tmp_path}/b",
            f"{tmp_path}/c",
            "--output-prefix",
            f"{tmp_path}/out/abc",
        ]
    )

    assert _read_documents(f"{tmp_path}/out/abc") == [[1, 2, 3], [4], [5, 6], [7], [8, 9], [10]]
    assert MMapIndexedDataset(f"{tmp_path}/out/abc").index.dtype == np.int32


def test_main_needs_inputs_of_the_same_dtype(tmp_path) -> None:
    _write_dataset(f"{tmp_path}/a", [[1]], dtype=np.int32)
    _write_dataset(f"{tmp_path}/b", [[2]], dtype=np.uint16)

    with pytest.raises(AssertionError):
        main(["--input-prefixes", f"{tmp_path}/a", f"{tmp_path}/b", "--output-prefix", f"{tmp_path}/out"])
