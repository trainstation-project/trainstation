from __future__ import annotations

from trainstation.config_utils import Buildable, BuildableArgs
from trainstation.packages import is_transformers_available


if is_transformers_available():
    from transformers import AutoTokenizer


class Tokenizer(Buildable):
    """a HuggingFace tokenizer, built by calling its config (`Tokenizer.Config(name=...)()`)"""

    class Config(BuildableArgs):
        # name of the tokenizer on the HuggingFace hub, or the path of a saved tokenizer
        name: str
        # special tokens added to the tokenizer (e.g. the FIM tokens)
        additional_special_tokens: list[str] | None = None
        # trust remote code for tokenizers that are not directly supported by HuggingFace yet
        trust_remote_code: bool = False

    def __init__(self, config: Config) -> Tokenizer:
        assert is_transformers_available(), "the tokenizer needs transformers"

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.name, trust_remote_code=config.trust_remote_code)

        if config.additional_special_tokens is not None:
            self.tokenizer.add_special_tokens({"additional_special_tokens": config.additional_special_tokens})

    @property
    def eos_token_id(self) -> int | None:
        return self.tokenizer.eos_token_id

    @property
    def unk_token_id(self) -> int | None:
        return self.tokenizer.unk_token_id

    def __len__(self) -> int:
        return len(self.tokenizer)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids)

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.tokenizer.convert_tokens_to_ids(token)
