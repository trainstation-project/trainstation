import os
from argparse import ArgumentParser

from trainstation.data.megatron import MMapIndexedDataset, MMapIndexedDatasetBuilder, get_bin_path, get_idx_path


def merge_files(input_prefixes: list[str], output_prefix: str) -> None:
    """concatenates Megatron datasets (the .bin and .idx files of `tools.preprocess`) into one, the documents of every
    input in order

    Args:
        input_prefixes (list[str]): paths of the inputs without suffix
        output_prefix (str): path of the output without suffix
    """

    assert len(input_prefixes) > 0, "nothing to merge"

    # the token ids of the inputs are written as they are, so they all need the output's dtype
    dtype = MMapIndexedDataset(input_prefixes[0]).index.dtype
    builder = MMapIndexedDatasetBuilder(get_bin_path(output_prefix), dtype=dtype)

    for input_prefix in input_prefixes:
        builder.add_index(input_prefix)

    builder.finalize(get_idx_path(output_prefix))


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--input-prefixes", type=str, nargs="+", required=True, help="paths of the datasets without suffix, in order"
    )
    parser.add_argument("--output-prefix", type=str, required=True, help="path of the output files without suffix")
    args = parser.parse_args(argv)

    output_directory = os.path.dirname(args.output_prefix)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    merge_files(args.input_prefixes, args.output_prefix)


if __name__ == "__main__":
    main()
