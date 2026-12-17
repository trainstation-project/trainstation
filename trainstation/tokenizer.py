from __future__ import annotations

import json
import re
from functools import cached_property

import torch

from trainstation.config_utils import Buildable, BuildableArgs
from trainstation.packages import is_transformers_available


if is_transformers_available():
    from transformers import AutoTokenizer


# a byte fallback token of a SentencePiece tokenizer (Llama 2, Mistral), a single raw byte
_BYTE_FALLBACK_TOKEN = re.compile(r"<0x[0-9A-Fa-f]{2}>")
# the SentencePiece (Metaspace) marker of a space
_METASPACE = "▁"


def _uses_byte_level_decoder(decoder: dict | None) -> bool:
    if decoder is None:
        return False

    if decoder["type"] == "Sequence":
        return any(_uses_byte_level_decoder(child) for child in decoder["decoders"])

    return decoder["type"] == "ByteLevel"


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

    def _is_byte_level(self) -> bool:
        if self.tokenizer.is_fast:
            return _uses_byte_level_decoder(json.loads(self.tokenizer.backend_tokenizer.to_str())["decoder"])

        # a slow (Python) byte-level BPE (GPT-2 style) maps every byte to a character with a byte decoder
        return hasattr(self.tokenizer, "byte_decoder")

    @cached_property
    def token_byte_lengths(self) -> torch.Tensor:
        """the number of UTF-8 bytes of the text of every token, to normalize the loss per byte (bits per byte),
        computed when first used, so a tokenizer that only tokenizes doesn't need it"""

        is_byte_level = self._is_byte_level()

        special_ids = set(self.tokenizer.all_special_ids)
        added_tokens = self.tokenizer.added_tokens_decoder

        byte_lengths = torch.zeros(len(self.tokenizer), dtype=torch.long)
        for token_id, token in enumerate(self.tokenizer.convert_ids_to_tokens(range(len(self.tokenizer)))):
            added_token = added_tokens.get(token_id)

            # an id without a token (a gap in the vocabulary) or a special token has no text
            if token is None or token_id in special_ids or (added_token is not None and added_token.special):
                continue

            if isinstance(token, bytes):
                # tiktoken style tokenizers (often loaded with remote code) store the raw bytes of a token
                byte_lengths[token_id] = len(token)
            elif added_token is not None:
                # added tokens are stored as their text, not in the encoding of the vocabulary
                byte_lengths[token_id] = len(token.encode("utf-8"))
            elif is_byte_level:
                # every character of a byte-level token stands for a single byte
                byte_lengths[token_id] = len(token)
            elif _BYTE_FALLBACK_TOKEN.fullmatch(token):
                byte_lengths[token_id] = 1
            else:
                byte_lengths[token_id] = len(token.replace(_METASPACE, " ").encode("utf-8"))

        return byte_lengths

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
