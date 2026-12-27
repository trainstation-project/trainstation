import pytest
from tokenizers import Tokenizer as RawTokenizer
from tokenizers import decoders, pre_tokenizers
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

import trainstation.tokenizer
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
        optimizer_args={"name": "normal", "patterns": ["*"], "config": {"type": "AdamW", "lr": 1e-5}},
        dataset={"train_data_path": ["data_text"], "sequence_length": 8},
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


class _SlowTokenizer(PreTrainedTokenizer):
    """a slow (Python) tokenizer like the ones loaded with remote code, its tokens are bytes (tiktoken style) or
    byte-level characters (GPT-2 style, with a byte decoder)"""

    def __init__(self, tokens: list[bytes | str], byte_decoder: dict | None = None, **kwargs) -> None:
        self.vocab = {token: token_id for token_id, token in enumerate(tokens)}
        self.tokens = tokens
        if byte_decoder is not None:
            self.byte_decoder = byte_decoder
        super().__init__(**kwargs)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def get_vocab(self) -> dict:
        return {str(token): token_id for token, token_id in self.vocab.items()} | self.added_tokens_encoder

    def _tokenize(self, text: str) -> list:
        return list(text)

    def _convert_token_to_id(self, token) -> int:
        return self.vocab.get(token, 0)

    def _convert_id_to_token(self, index: int):
        return self.tokens[index]


def _build_with(monkeypatch, tokenizer: PreTrainedTokenizer) -> Tokenizer:
    monkeypatch.setattr(trainstation.tokenizer.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    return Tokenizer.Config(name="slow", trust_remote_code=True)()


def test_token_byte_lengths_of_a_slow_tokenizer_with_byte_tokens(monkeypatch) -> None:
    tokenizer = _build_with(monkeypatch, _SlowTokenizer([b"h", b"\xc3", b"\xa9", b" w"], eos_token="<eos>"))

    # the raw bytes of every token, the EOS token has none
    assert tokenizer.token_byte_lengths.tolist() == [1, 1, 1, 2, 0]


def test_token_byte_lengths_of_a_slow_byte_level_tokenizer(monkeypatch) -> None:
    # é is stored as Ã© and the space of " w" as Ġ, every character is a byte
    tokenizer = _build_with(
        monkeypatch, _SlowTokenizer(["h", "Ã©", "Ġw"], byte_decoder={"Ã": 0xC3, "©": 0xA9}, eos_token="<eos>")
    )

    assert tokenizer.token_byte_lengths.tolist() == [1, 2, 2, 0]


def test_token_byte_lengths_are_computed_when_first_used(monkeypatch) -> None:
    tokenizer = _build_with(monkeypatch, _SlowTokenizer([b"h"]))

    # tokenizing (preprocessing, FIM) never needs them
    assert "token_byte_lengths" not in vars(tokenizer)
    assert tokenizer.token_byte_lengths.tolist() == [1]
    assert "token_byte_lengths" in vars(tokenizer)
