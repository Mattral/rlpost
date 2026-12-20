"""A tiny saved Hugging Face model, HH-format rows, and a YAML config, all local.

The ``--model`` / ``--dataset`` tests build these in ``tmp_path``. Nothing
here calls the Hub. The Llama config keeps ``attention_dropout`` at 0.5 in
the saved file, so a test that sees a first DPO loss of ln 2 also shows
that ``load_policy`` turned dropout off.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.tokenization_utils_tokenizers import PreTrainedTokenizerFast

from rlpost.config import HH_RLHF_DATASET

# Any 40-character lowercase hex string passes the pin check.
# ``from_pretrained`` does not check a revision against a local directory.
FAKE_SHA = "0123456789abcdef0123456789abcdef01234567"

TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] }} {{ message['content'] }} <turn> "
    "{% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)

VOCAB = {
    "<pad>": 0,
    "<eos>": 1,
    "<turn>": 2,
    "<unk>": 3,
    "user": 4,
    "assistant": 5,
    "ping": 6,
    "pong": 7,
    "yes": 8,
    "no": 9,
    "alpha": 10,
    "beta": 11,
    "gamma": 12,
    "delta": 13,
    "ok": 14,
    "stop": 15,
}


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    """Word-level tokenizer. The chat template ends a turn with ``<turn>``, id 2."""
    backend = Tokenizer(WordLevel(VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<pad>",
        additional_special_tokens=["<turn>"],
    )
    tokenizer.chat_template = TEMPLATE
    return tokenizer


def save_tiny_hf(directory: Path, *, attention_dropout: float = 0.5) -> Path:
    """Write a 2-layer Llama, vocab 16, and its tokenizer with ``save_pretrained``."""
    config = LlamaConfig(
        vocab_size=len(VOCAB),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        attention_dropout=attention_dropout,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    model.generation_config.eos_token_id = [1, 2]
    model.generation_config.pad_token_id = 0
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    tiny_tokenizer().save_pretrained(directory)
    return directory


def hh(turns: list[tuple[str, str]]) -> str:
    """One ``\\n\\nHuman: ... \\n\\nAssistant: ...`` transcript."""
    return "".join(f"\n\n{speaker}: {content}" for speaker, content in turns)


def hh_pair(prompt: list[tuple[str, str]], chosen: str, rejected: str) -> dict[str, str]:
    """Chosen and rejected transcripts that share ``prompt``."""
    return {
        "chosen": hh([*prompt, ("Assistant", chosen)]),
        "rejected": hh([*prompt, ("Assistant", rejected)]),
    }


# Eight usable pairs, one of them multi-turn, then one pair that is
# identical after ``str.strip`` and one that is past ``max_seq_length`` 64.
HH_ROWS: list[dict[str, str]] = [
    hh_pair([("Human", "ping")], "yes", "no"),
    hh_pair([("Human", "pong")], "alpha", "beta"),
    hh_pair([("Human", "gamma")], "ok", "stop"),
    hh_pair([("Human", "delta")], "yes alpha", "no"),
    hh_pair([("Human", "alpha")], "ok ok", "beta gamma"),
    hh_pair([("Human", "beta")], "stop", "yes no"),
    hh_pair(
        [("Human", "ping"), ("Assistant", "pong"), ("Human", "gamma")],
        "delta ok",
        "no",
    ),
    hh_pair([("Human", "stop")], "yes", "no ok"),
    hh_pair([("Human", "ping")], "yes", "yes "),
    hh_pair([("Human", "pong")], " ".join(["alpha"] * 80), "no"),
]


def write_hh_rows(directory: Path, rows: list[dict[str, str]] | None = None) -> Path:
    """``directory/train.jsonl``. ``load_dataset(directory, split="train")`` reads it."""
    directory.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row) for row in (HH_ROWS if rows is None else rows)]
    (directory / "train.jsonl").write_text("\n".join(lines) + "\n")
    return directory


def write_config(
    path: Path,
    *,
    model_id: str = "placeholder-model",
    dataset_name: str = HH_RLHF_DATASET,
    learning_rate: float = 1e-2,
    slice_size: int = 6,
    held_out_size: int = 2,
    batch_size: int = 2,
    max_seq_length: int = 64,
    seed: int = 7,
) -> Path:
    """A ``TrainingConfig`` YAML. ``--model`` and ``--dataset`` replace the two ids."""
    data = {
        "output_dir": "./outputs/unused",
        "seed": seed,
        "checkpoint_path": None,
        "log_to_wandb": False,
        "model": {
            "policy_model_id": model_id,
            "policy_model_revision": FAKE_SHA,
            "dtype": "float32",
        },
        "optimization": {
            "learning_rate": learning_rate,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
        },
        "dataset": {
            "dataset_name": dataset_name,
            "dataset_revision": FAKE_SHA,
            "dataset_split": "train",
            "slice_size": slice_size,
            "held_out_size": held_out_size,
            "batch_size": batch_size,
            "max_seq_length": max_seq_length,
            "preprocessing_num_workers": 0,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path
