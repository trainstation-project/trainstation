import pytest
from tokenizers import Tokenizer as RawTokenizer
from tokenizers import decoders, pre_tokenizers
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast

from trainstation.arguments import TrainingArgs
from trainstation.tokenizer import Tokenizer


def _save_tokenizer(path: str) -> None:
    # a tiny word level tokenizer, saved like a tokenizer on the hub
    tokenizer = RawTokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "hello": 2, "world": 3}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>").save_pretrained(path)


def test_tokenizer_is_built_by_its_config(tmp_path) -> None:
    _save_tokenizer(str(tmp_path))

    tokenizer = Tokenizer.Config(name=str(tmp_path), additional_special_tokens=["<fim_prefix>"])()

    assert isinstance(tokenizer, Tokenizer)
    assert tokenizer.encode("hello world") == [2, 3]
    assert tokenizer.decode([2, 3]) == "hello world"
    assert tokenizer.eos_token_id == 1
    assert tokenizer.unk_token_id == 0
    assert tokenizer.convert_tokens_to_ids("<fim_prefix>") == 4
    assert len(tokenizer) == 5


def test_training_args_parse_the_tokenizer_config() -> None:
    args = TrainingArgs(
        model_args={"pretrained_config": {"model_type": "gpt_base"}},
        optimizer_args={"param_groups": [{"name": "normal", "patterns": ["*"]}]},
        datasets=[{"class_name": "MegatronDataset", "class_args": {}}],
        save_args={"save_path": "checkpoints", "save_interval": 10},
        training_parameters={
            "num_training_steps": 10,
            "eval_interval": 5,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
        },
        tokenizer_args={"name": "some/tokenizer", "additional_special_tokens": ["<fim_prefix>"]},
    )

    assert args.tokenizer_args == Tokenizer.Config(name="some/tokenizer", additional_special_tokens=["<fim_prefix>"])


def test_token_byte_lengths_of_a_word_level_tokenizer(tmp_path) -> None:
    _save_tokenizer(str(tmp_path))

    tokenizer = Tokenizer.Config(name=str(tmp_path), additional_special_tokens=["<fim_prefix>"])()

    # <unk>, <eos> and <fim_prefix> are special tokens, they aren't text
    assert tokenizer.token_byte_lengths.tolist() == [0, 0, 5, 5, 0]


def _save_byte_level_tokenizer(path: str) -> None:
    # a byte-level BPE tokenizer (like GPT-2, Llama 3 and Qwen) with an added (not special) token
    tokenizer = RawTokenizer(BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        ["hello world, café naïve 你好"] * 10,
        BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False),
    )

    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>")
    tokenizer.add_tokens(["<|tool|>"])
    tokenizer.save_pretrained(path)


@pytest.mark.parametrize("text", ["hello world", "café naïve", "你好 world", "ünïcødé ✓ 🙂", "a<|tool|>b"])
def test_token_byte_lengths_add_up_to_the_bytes_of_the_text(tmp_path, text: str) -> None:
    _save_byte_level_tokenizer(str(tmp_path))
    tokenizer = Tokenizer.Config(name=str(tmp_path))()

    # unseen characters are split into single byte tokens, partial characters still count their bytes
    token_ids = tokenizer.encode(text)
    assert tokenizer.token_byte_lengths[token_ids].sum().item() == len(text.encode("utf-8"))

    assert tokenizer.token_byte_lengths[tokenizer.eos_token_id].item() == 0


def test_token_byte_lengths_of_a_sentencepiece_tokenizer(tmp_path) -> None:
    # a Metaspace BPE tokenizer with byte fallback (like Llama 2 and Mistral)
    vocab = {"<unk>": 0, "<0xE4>": 1, "<0xBD>": 2, "<0xA0>": 3, "▁": 4, "h": 5, "i": 6, "▁h": 7, "▁hi": 8}
    tokenizer = RawTokenizer(BPE(vocab, [("▁", "h"), ("▁h", "i")], unk_token="<unk>", byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0)]
    )
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>").save_pretrained(str(tmp_path))

    tokenizer = Tokenizer.Config(name=str(tmp_path))()

    # a byte fallback token is a byte, ▁ is a space
    assert tokenizer.token_byte_lengths.tolist() == [0, 1, 1, 1, 1, 1, 1, 2, 3]

    # 你 (unseen) falls back to its 3 bytes, the leading ▁ added by Metaspace is counted as a space
    token_ids = tokenizer.encode("hi 你")
    assert tokenizer.convert_tokens_to_ids("<0xE4>") in token_ids
    assert tokenizer.token_byte_lengths[token_ids].sum().item() == len(" hi 你".encode("utf-8"))
