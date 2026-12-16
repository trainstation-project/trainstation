from tokenizers import Tokenizer as RawTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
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
