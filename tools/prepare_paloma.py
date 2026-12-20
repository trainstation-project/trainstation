"""
tokenizes Paloma (https://huggingface.co/datasets/allenai/paloma) into the evaluation datasets:
    python -m tools.prepare_paloma --input data --tokenizer trainstation-project/kimi-k3-d1 --trust-remote-code

1. every file is tokenized separately (`tools.preprocess`):
    <input>/<subset>/<split>/<name>.jsonl.gz -> <tokenized>/<subset>/<split>/<name>_text.{bin,idx}
   an empty file (no documents) is skipped, a file already tokenized is kept, so an interrupted run resumes
2. the val and test splits are merged (`tools.merge_data`):
    a subset of --whole-subsets becomes a single dataset:   <output>/<subset>.{bin,idx}
    any other subset keeps a dataset per domain:            <output>/<subset>/<domain>.{bin,idx}
   (the val_<domain> and test_<domain> files of a domain, a domain with a single split keeps its one file)
"""

import gzip
from argparse import ArgumentParser
from multiprocessing import Pool
from pathlib import Path

from tools.merge_data import merge_files
from tools.preprocess import main as preprocess


# the subsets evaluated as a whole, their files are shards (or domains that aren't compared separately)
WHOLE_SUBSETS = [
    "4chan_meta_sep",
    "c4_100_domains",
    "c4_en",
    "dolma_100_subreddits",
    "falcon-refinedweb",
    "gab",
    "mc4",
    "ptb",
    "twitterAAE_HELM_fixed",
    "wikitext_103",
]

_SPLITS = ("val", "test")
_JSON_KEY = "text"


def _is_empty(path: Path) -> bool:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return not any(line.strip() for line in f)


def _tokenize(job: tuple[Path, Path, str, bool]) -> str:
    path, prefix, tokenizer, trust_remote_code = job

    if Path(f"{prefix}_{_JSON_KEY}.idx").exists():
        return "kept"

    if _is_empty(path):
        return "empty"

    prefix.parent.mkdir(parents=True, exist_ok=True)
    argv = ["--input", str(path), "--tokenizer", tokenizer, "--output-prefix", str(prefix), "--json-keys", _JSON_KEY]
    if trust_remote_code:
        argv.append("--trust-remote-code")

    preprocess(argv)
    return "tokenized"


def tokenize(
    input_directory: Path, tokenized_directory: Path, tokenizer: str, trust_remote_code: bool, workers: int
) -> None:
    """tokenizes every file of every split separately, `workers` files at a time"""

    jobs = [
        (path, tokenized_directory / path.relative_to(input_directory).parent / path.name.removesuffix(".jsonl.gz"))
        for split in _SPLITS
        for path in sorted(input_directory.glob(f"*/{split}/*.jsonl.gz"))
    ]
    assert len(jobs) > 0, f"no {_SPLITS} files in {input_directory}"

    counts = {}
    with Pool(workers) as pool:
        jobs = [(path, prefix, tokenizer, trust_remote_code) for path, prefix in jobs]
        for (path, _, _, _), status in zip(jobs, pool.imap(_tokenize, jobs)):
            counts[status] = counts.get(status, 0) + 1
            if status == "empty":
                print(f"skipped {path}, it has no documents")

    print(f"tokenized {len(jobs)} files: {counts}")


def _get_split_prefixes(tokenized_directory: Path, subset: str) -> dict[str, list[str]]:
    """the tokenized datasets of a subset by split, sorted"""

    return {
        split: [
            str(path.with_name(path.name.removesuffix(".idx")))
            for path in sorted((tokenized_directory / subset / split).glob(f"*_{_JSON_KEY}.idx"))
        ]
        for split in _SPLITS
    }


def get_merges(tokenized_directory: Path, output_directory: Path, whole_subsets: list[str]) -> dict[str, list[str]]:
    """the output prefix of every merged dataset and its inputs (the val datasets before the test ones)"""

    merges = {}

    for subset in sorted(path.name for path in tokenized_directory.iterdir() if path.is_dir()):
        prefixes = _get_split_prefixes(tokenized_directory, subset)

        if subset in whole_subsets:
            merges[str(output_directory / subset)] = [prefix for split in _SPLITS for prefix in prefixes[split]]
            continue

        # <split>_<domain>_text -> <domain>
        for split in _SPLITS:
            for prefix in prefixes[split]:
                name = Path(prefix).name.removesuffix(f"_{_JSON_KEY}")
                assert name.startswith(f"{split}_"), f"{prefix} isn't named {split}_<domain>"

                domain = name.removeprefix(f"{split}_")
                merges.setdefault(str(output_directory / subset / domain), []).append(prefix)

    return merges


def merge(tokenized_directory: Path, output_directory: Path, whole_subsets: list[str]) -> None:
    merges = get_merges(tokenized_directory, output_directory, whole_subsets)

    for output_prefix, input_prefixes in merges.items():
        Path(output_prefix).parent.mkdir(parents=True, exist_ok=True)
        merge_files(input_prefixes, output_prefix)

    print(f"merged into {len(merges)} datasets in {output_directory}")


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="the Paloma download, <subset>/<split>/*.jsonl.gz")
    parser.add_argument("--tokenized", type=Path, default=Path("data-tokenized"), help="the tokenized files")
    parser.add_argument("--output", type=Path, default=Path("data-merged"), help="the merged datasets")
    parser.add_argument("--tokenizer", type=str, required=True, help="name or path of the tokenizer")
    parser.add_argument(
        "--trust-remote-code", action="store_true", help="trust the remote code of the tokenizer on the hub"
    )
    parser.add_argument(
        "--whole-subsets", nargs="*", default=WHOLE_SUBSETS, help="the subsets merged into a single dataset"
    )
    parser.add_argument("--workers", type=int, default=8, help="files tokenized at a time")
    args = parser.parse_args(argv)

    tokenize(args.input, args.tokenized, args.tokenizer, args.trust_remote_code, args.workers)
    merge(args.tokenized, args.output, args.whole_subsets)


if __name__ == "__main__":
    main()
