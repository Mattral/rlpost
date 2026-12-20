"""Turn a list of rows into token batches for the SFT, reward, and DPO loops.

The loops take one of these collators and never tokenize on their own.
Each command picks the collator that matches its rows:

- ``--tiny`` rows are fixed string mappings. ``string_completions`` and
  ``string_pairs`` join ``prompt + completion`` and tokenize that string
  with ``collate_completions``.
- ``--model`` / ``--dataset`` rows are ``PreferenceRow`` objects from
  ``load_preferences``. ``chat_completions`` and ``chat_pairs`` build the
  prompt with the tokenizer's chat template, through
  ``collate_chat_completions``. SFT trains on the prompt plus the chosen
  completion.

Every batch has the same completion mask: 0 on the prompt prefix and on
padding. The loss keeps ``completion_mask[:, 1:]``. ``load_preferences``
already dropped every row longer than ``max_seq_length``, so the slice in
``collate_chat_completions`` does not cut a kept row.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch

from rlpost.dataset import PreferenceRow
from rlpost.dpo_engine import collate_completions, collate_preference_pairs
from rlpost.hf_load import collate_chat_completions

Batch = dict[str, torch.Tensor]
Collate = Callable[[Sequence[object]], Batch]


def _check(max_length: int, pad_token_id: int) -> None:
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError(f"max_length must be an int >= 1, got {max_length!r}")
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise TypeError(f"pad_token_id must be an int, got {pad_token_id!r}")


def _preference_rows(rows: Sequence[object]) -> list[PreferenceRow]:
    if len(rows) == 0:
        raise ValueError("rows is empty")
    kept: list[PreferenceRow] = []
    for row in rows:
        if not isinstance(row, PreferenceRow):
            raise TypeError(f"chat rows must be PreferenceRow, got {type(row).__name__}")
        kept.append(row)
    return kept


def _string_rows(rows: Sequence[object], keys: tuple[str, ...]) -> list[Mapping[str, str]]:
    if len(rows) == 0:
        raise ValueError("rows is empty")
    kept: list[Mapping[str, str]] = []
    for row in rows:
        if not isinstance(row, Mapping) or any(key not in row for key in keys):
            raise TypeError(f"string rows must be mappings with {keys}")
        kept.append(row)
    return kept


def string_completions(tokenizer: object, *, max_length: int, pad_token_id: int) -> Collate:
    """SFT batches from ``{"prompt", "completion"}`` strings.

    Returns ``input_ids``, ``attention_mask``, ``completion_mask``, and
    ``prompt_lengths``. ``prompt + completion`` is cut to ``max_length``.
    """
    _check(max_length, pad_token_id)

    def collate(rows: Sequence[object]) -> Batch:
        kept = _string_rows(rows, ("prompt", "completion"))
        return collate_completions(
            tokenizer,
            [str(row["prompt"]) for row in kept],
            [str(row["completion"]) for row in kept],
            max_length=max_length,
            pad_token_id=pad_token_id,
        )

    return collate


def chat_completions(tokenizer: object, *, max_length: int, pad_token_id: int) -> Collate:
    """SFT batches from ``PreferenceRow``: the chat-template prompt plus ``chosen``.

    The rejected completion is not read. Same keys as ``string_completions``.
    """
    _check(max_length, pad_token_id)

    def collate(rows: Sequence[object]) -> Batch:
        kept = _preference_rows(rows)
        return collate_chat_completions(
            tokenizer,
            [row.prompt_dicts() for row in kept],
            [row.chosen for row in kept],
            max_length=max_length,
            pad_token_id=pad_token_id,
        )

    return collate


def string_pairs(tokenizer: object, *, max_length: int, pad_token_id: int) -> Collate:
    """Reward and DPO batches from ``{"prompt", "chosen", "rejected"}`` strings.

    The keys are the ones ``collate_preference_pairs`` returns:
    ``chosen_ids``, ``chosen_attention_mask``, ``chosen_completion_mask``,
    ``chosen_prompt_lengths``, and the same four for ``rejected``.
    """
    _check(max_length, pad_token_id)

    def collate(rows: Sequence[object]) -> Batch:
        kept = _string_rows(rows, ("prompt", "chosen", "rejected"))
        return collate_preference_pairs(
            tokenizer,
            [str(row["prompt"]) for row in kept],
            [str(row["chosen"]) for row in kept],
            [str(row["rejected"]) for row in kept],
            max_length=max_length,
            pad_token_id=pad_token_id,
        )

    return collate


def chat_pairs(tokenizer: object, *, max_length: int, pad_token_id: int) -> Collate:
    """Reward and DPO batches from ``PreferenceRow``. Same keys as ``string_pairs``.

    Chosen and rejected are padded separately. Each side's prompt ids
    come from the chat template, so both sides share the prompt prefix.
    """
    _check(max_length, pad_token_id)

    def collate(rows: Sequence[object]) -> Batch:
        kept = _preference_rows(rows)
        prompts = [row.prompt_dicts() for row in kept]
        chosen = collate_chat_completions(
            tokenizer,
            prompts,
            [row.chosen for row in kept],
            max_length=max_length,
            pad_token_id=pad_token_id,
        )
        rejected = collate_chat_completions(
            tokenizer,
            prompts,
            [row.rejected for row in kept],
            max_length=max_length,
            pad_token_id=pad_token_id,
        )
        return {
            "chosen_ids": chosen["input_ids"],
            "chosen_attention_mask": chosen["attention_mask"],
            "chosen_completion_mask": chosen["completion_mask"],
            "chosen_prompt_lengths": chosen["prompt_lengths"],
            "rejected_ids": rejected["input_ids"],
            "rejected_attention_mask": rejected["attention_mask"],
            "rejected_completion_mask": rejected["completion_mask"],
            "rejected_prompt_lengths": rejected["prompt_lengths"],
        }

    return collate
