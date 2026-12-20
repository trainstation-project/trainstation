from pathlib import Path

from tests.tools.preprocess_test import _read_documents, _save_tokenizer, _write_jsonl
from tools.prepare_paloma import main


# token ids of the toy tokenizer: <eos> 1, hello 2, world 3
def _write_paloma(path: Path) -> None:
    # a subset merged as a whole, its files are shards
    _write_jsonl(f"{path}/shards/val/val-00000000.jsonl.gz", [{"text": "hello"}])
    _write_jsonl(f"{path}/shards/val/val-00000001.jsonl.gz", [{"text": "world"}])
    _write_jsonl(f"{path}/shards/test/test-00000000.jsonl.gz", [{"text": "hello world"}])

    # a subset with a dataset per domain: `b` is only in val, the test file of `c` is empty
    _write_jsonl(f"{path}/domains/val/val_a.jsonl.gz", [{"text": "hello"}])
    _write_jsonl(f"{path}/domains/test/test_a.jsonl.gz", [{"text": "world"}, {"text": "world world"}])
    _write_jsonl(f"{path}/domains/val/val_b.jsonl.gz", [{"text": "world hello"}])
    _write_jsonl(f"{path}/domains/val/val_c.jsonl.gz", [{"text": "hello hello"}])
    _write_jsonl(f"{path}/domains/test/test_c.jsonl.gz", [])


def test_main_merges_the_whole_subsets_and_keeps_the_domains_of_the_others(tmp_path) -> None:
    _save_tokenizer(f"{tmp_path}/tokenizer")
    for split in ["val", "test"]:
        for subset in ["shards", "domains"]:
            Path(f"{tmp_path}/paloma/{subset}/{split}").mkdir(parents=True)
    _write_paloma(tmp_path / "paloma")

    argv = [
        "--input",
        f"{tmp_path}/paloma",
        "--tokenized",
        f"{tmp_path}/tokenized",
        "--output",
        f"{tmp_path}/merged",
        "--tokenizer",
        f"{tmp_path}/tokenizer",
        "--whole-subsets",
        "shards",
        "--workers",
        "2",
    ]
    main(argv)

    # every file is tokenized separately, but the empty one
    assert _read_documents(f"{tmp_path}/tokenized/shards/val/val-00000001_text") == [[3, 1]]
    assert not Path(f"{tmp_path}/tokenized/domains/test/test_c_text.idx").exists()

    # the val datasets before the test ones
    assert _read_documents(f"{tmp_path}/merged/shards") == [[2, 1], [3, 1], [2, 3, 1]]
    assert _read_documents(f"{tmp_path}/merged/domains/a") == [[2, 1], [3, 1], [3, 3, 1]]
    assert _read_documents(f"{tmp_path}/merged/domains/b") == [[3, 2, 1]]
    assert _read_documents(f"{tmp_path}/merged/domains/c") == [[2, 2, 1]]
    assert sorted(path.name for path in Path(f"{tmp_path}/merged/domains").glob("*.idx")) == [
        "a.idx",
        "b.idx",
        "c.idx",
    ]

    # a second run keeps the tokenized files and writes the same datasets
    main(argv)
    assert _read_documents(f"{tmp_path}/merged/domains/a") == [[2, 1], [3, 1], [3, 3, 1]]
