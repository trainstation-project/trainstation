import gzip
import json
from argparse import ArgumentParser

import torch

from trainstation.data.megatron import MMapIndexedDatasetBuilder, get_bin_path, get_idx_path
from trainstation.data.megatron.dataset.dtype import DType
from trainstation.tokenizer import Tokenizer


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="path of the .jsonl or .jsonl.gz file")
    parser.add_argument("--json-keys", nargs="+", default=["text"], help="keys of the text to tokenize")
    parser.add_argument("--tokenizer", type=str, required=True, help="name or path of the tokenizer")
    parser.add_argument("--append-eod", action="store_true", help="append the EOS token to every document")
    parser.add_argument("--output-prefix", type=str, required=True, help="path of the output files without suffix")
    args = parser.parse_args(argv)

    tokenizer = Tokenizer.Config(name=args.tokenizer)()
    input_file = args.input
    output_prefix = args.output_prefix
    json_keys = args.json_keys
    append_eod = args.append_eod

    assert not append_eod or tokenizer.eos_token_id is not None, "the tokenizer has no EOS token to append"

    dtype = DType.optimal_dtype(len(tokenizer))
    builders = {
        key: MMapIndexedDatasetBuilder(get_bin_path(f"{output_prefix}_{key}"), dtype=dtype) for key in json_keys
    }

    with (gzip.open if input_file.endswith(".gz") else open)(input_file, "rt", encoding="utf-8") as f:
        for line in f:
            document = json.loads(line)

            for key in json_keys:
                token_ids = tokenizer.encode(document[key])
                if append_eod:
                    token_ids.append(tokenizer.eos_token_id)

                builders[key].add_item(torch.tensor(token_ids, dtype=torch.int64))
                builders[key].end_document()

    for key in json_keys:
        builders[key].finalize(get_idx_path(f"{output_prefix}_{key}"))


if __name__ == "__main__":
    main()
