"""Greedy completions for evaluation.

Held-out win-rate prompts go through this function. PPO rollouts stay on
``RolloutGenerator.generate_rollout``, which forwards the whole prefix
at every new token and does not use the KV cache.

``pad_token_id`` and ``eos_token_id`` are the caller's values.
``load_policy`` resolves them: the pad is the id the tokenizer and the
generation config agreed on, and the eos is the chat template's turn
end, which can differ from ``tokenizer.eos_token_id``. This function
does not read either id off the tokenizer or the model config.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from rlpost.hf_load import chat_prompt_ids


@dataclass(frozen=True)
class Completion:
    """One greedy completion.

    ``token_ids`` includes the EOS token when the row stopped on EOS,
    and nothing after that token. A row that reaches ``max_new_tokens``
    without EOS keeps those tokens. ``text`` is ``tokenizer.decode`` of
    ``token_ids`` with special tokens left in.
    """

    token_ids: tuple[int, ...]
    text: str


def generate_completions(
    policy: torch.nn.Module,
    tokenizer: object,
    *,
    prompt_ids: Sequence[Sequence[int]] | None = None,
    messages: Sequence[Sequence[Mapping[str, str]]] | None = None,
    max_new_tokens: int,
    pad_token_id: int,
    eos_token_id: int,
) -> list[Completion]:
    """Greedy continuation of each prompt. Left-padded, KV cache on.

    Pass exactly one of ``prompt_ids`` or ``messages``. ``messages`` is
    a batch of chats. Each chat is rendered with ``chat_prompt_ids``
    (the tokenizer's template, generation prompt added).

    The call is Hugging Face ``generate`` with ``do_sample`` false,
    ``num_beams`` 1, ``use_cache`` true, and this function's
    ``attention_mask``. The mask is explicit because a missing mask is
    inferred from ``id != pad_token_id``, which hides a real prompt
    token whose id equals the pad. Rows are left-padded to one width.
    The last column of every row is its last real prompt token.

    A finished row is padded in the generated tensor. Those pad ids are
    not returned. Decoding stops at the row's own EOS, so a neighbour
    that is still generating does not add tokens to a finished row.

    The policy is set to ``eval`` for the call and restored afterwards.
    Dropout left on would make the cached scores and a full-prefix
    forward disagree.

    Args:
        policy: A causal LM with ``generate``. Parameters stay on their
            current device.
        tokenizer: Must provide ``decode``. ``messages`` also needs the
            chat template ``chat_prompt_ids`` reads.
        prompt_ids: Ragged token rows. Not pre-padded.
        messages: Ragged chats. Not used together with ``prompt_ids``.
        max_new_tokens: New tokens per row, at least 1. A row may stop
            sooner on EOS.
        pad_token_id: Left-pad id, and the id ``generate`` writes after
            EOS. Not equal to ``eos_token_id``.
        eos_token_id: Stop id. For a loaded policy this is
            ``LoadedPolicy.eos_token_id``, the turn end.

    Returns:
        One ``Completion`` per row, in the input order.
    """
    rows = _prompt_rows(tokenizer, prompt_ids=prompt_ids, messages=messages)
    _check_token_budget(max_new_tokens)
    _check_special_ids(pad_token_id, eos_token_id)
    device = _parameter_device(policy)
    input_ids, attention_mask = _left_pad(rows, pad_token_id, device)
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            sequences = policy.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                max_new_tokens=max_new_tokens,
                repetition_penalty=1.0,
            )
    finally:
        policy.train(was_training)
    if not isinstance(sequences, torch.Tensor) or sequences.ndim != 2:
        raise TypeError(
            "policy.generate must return a [batch, length] token tensor, "
            f"got {type(sequences).__name__}"
        )
    width = input_ids.shape[1]
    if sequences.shape[0] != len(rows) or sequences.shape[1] < width:
        raise RuntimeError(
            f"generate returned {tuple(sequences.shape)} for {len(rows)} prompts of width {width}"
        )
    completions: list[Completion] = []
    for index, new_tokens in enumerate(sequences[:, width:].detach().cpu().tolist()):
        kept = _until_eos([int(token) for token in new_tokens], eos_token_id)
        completions.append(Completion(token_ids=tuple(kept), text=_decode(tokenizer, kept)))
    return completions


def _prompt_rows(
    tokenizer: object,
    *,
    prompt_ids: Sequence[Sequence[int]] | None,
    messages: Sequence[Sequence[Mapping[str, str]]] | None,
) -> list[list[int]]:
    if (prompt_ids is None) == (messages is None):
        raise ValueError("pass exactly one of prompt_ids or messages")
    if messages is not None:
        if len(messages) == 0:
            raise ValueError("messages is empty")
        return [chat_prompt_ids(tokenizer, chat) for chat in messages]
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids is empty")
    rows: list[list[int]] = []
    for row in prompt_ids:
        ids = _id_row(row)
        if len(ids) == 0:
            raise ValueError("a prompt row is empty")
        rows.append(ids)
    return rows


def _id_row(row: Sequence[int]) -> list[int]:
    ids: list[int] = []
    for token in row:
        if isinstance(token, bool) or not isinstance(token, int):
            raise TypeError(f"prompt token ids must be ints, got {token!r}")
        ids.append(int(token))
    return ids


def _check_token_budget(max_new_tokens: int) -> None:
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        raise TypeError(f"max_new_tokens must be an int, got {max_new_tokens!r}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")


def _check_special_ids(pad_token_id: int, eos_token_id: int) -> None:
    for name, value in (("pad_token_id", pad_token_id), ("eos_token_id", eos_token_id)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, got {value!r}")
    if pad_token_id == eos_token_id:
        raise ValueError(f"pad_token_id and eos_token_id must differ, both are {pad_token_id}")


def _parameter_device(policy: torch.nn.Module) -> torch.device:
    try:
        return next(policy.parameters()).device
    except StopIteration as exc:
        raise ValueError("policy has no parameters") from exc


def _left_pad(
    rows: Sequence[Sequence[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad ragged rows. Returns ``input_ids`` and ``attention_mask``."""
    width = max(len(row) for row in rows)
    batch = len(rows)
    input_ids = torch.full((batch, width), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch, width), dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        start = width - len(row)
        input_ids[index, start:] = torch.tensor(row, dtype=torch.long, device=device)
        attention_mask[index, start:] = 1
    return input_ids, attention_mask


def _until_eos(token_ids: list[int], eos_token_id: int) -> list[int]:
    """Keep the EOS token and drop every id after it."""
    if eos_token_id in token_ids:
        return token_ids[: token_ids.index(eos_token_id) + 1]
    return token_ids


def _decode(tokenizer: object, token_ids: list[int]) -> str:
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        raise TypeError("tokenizer must provide decode")
    try:
        text = decode(token_ids, skip_special_tokens=False)
    except TypeError:
        text = decode(token_ids)
    if not isinstance(text, str):
        raise TypeError(f"tokenizer.decode must return a str, got {type(text).__name__}")
    return text
