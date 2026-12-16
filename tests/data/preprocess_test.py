import gzip
import json

import pytest
from tokenizers import Tokenizer as RawTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from trainstation.data.megatron import MMapIndexedDataset
from trainstation.data.preprocess import main


_DOCUMENTS = ["hello world", "world", "hello hello world"]
_TOKEN_IDS = [[2, 3, 1], [3, 1], [2, 2, 3, 1]]


def _save_tokenizer(path: str, eos_token: str | None = "<eos>") -> None:
    tokenizer = RawTokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "hello": 2, "world": 3}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token=eos_token).save_pretrained(path)


def _write_jsonl(path: str, documents: list[dict]) -> None:
    with (gzip.open if path.endswith(".gz") else open)(path, "wt", encoding="utf-8") as f:
        for document in documents:
            f.write(json.dumps(document) + "\n")


def _read_documents(path_prefix: str) -> list[list[int]]:
    dataset = MMapIndexedDataset(path_prefix)
    return [dataset[i].tolist() for i in range(len(dataset))]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_main_writes_every_document_with_an_eos(tmp_path, suffix: str) -> None:
    _save_tokenizer(f"{tmp_path}/tokenizer")
    _write_jsonl(f"{tmp_path}/data{suffix}", [{"text": document} for document in _DOCUMENTS])

    main(
        [
            "--input",
            f"{tmp_path}/data{suffix}",
            "--tokenizer",
            f"{tmp_path}/tokenizer",
            "--output-prefix",
            f"{tmp_path}/out",
            "--append-eod",
        ]
    )

    assert _read_documents(f"{tmp_path}/out_text") == _TOKEN_IDS


def test_main_writes_a_dataset_per_json_key(tmp_path) -> None:
    _save_tokenizer(f"{tmp_path}/tokenizer")
    _write_jsonl(f"{tmp_path}/data.jsonl", [{"input": "hello", "output": "world world"}])

    main(
        [
            "--input",
            f"{tmp_path}/data.jsonl",
            "--tokenizer",
            f"{tmp_path}/tokenizer",
            "--output-prefix",
            f"{tmp_path}/out",
            "--json-keys",
            "input",
            "output",
        ]
    )

    assert _read_documents(f"{tmp_path}/out_input") == [[2]]
    assert _read_documents(f"{tmp_path}/out_output") == [[3, 3]]


def test_appending_the_eod_needs_an_eos_token(tmp_path) -> None:
    _save_tokenizer(f"{tmp_path}/tokenizer", eos_token=None)
    _write_jsonl(f"{tmp_path}/data.jsonl", [{"text": "hello"}])

    with pytest.raises(AssertionError, match="no EOS token"):
        main(
            [
                "--input",
                f"{tmp_path}/data.jsonl",
                "--tokenizer",
                f"{tmp_path}/tokenizer",
                "--output-prefix",
                f"{tmp_path}/out",
                "--append-eod",
            ]
        )
