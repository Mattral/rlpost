"""Greedy evaluation completions on tiny_lm.

CPU, fp32, torch 2.15, transformers 5.22. Nothing is downloaded.
``generate_completions`` calls Hugging Face ``generate`` with the KV
cache on. The comparison is ``RolloutGenerator.generate_rollout`` with
argmax in place of ``torch.multinomial``: temperature stays 1, nucleus
sampling stays off, and each step forwards the whole prefix. A mismatch
reports the top-1/top-2 logit margin at that step. The margin is not a
tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tests.hf_fixtures import tiny_tokenizer
from tests.tiny_lm import tiny_causal_lm
from torch import nn

from rlpost.alignment.rollout import RolloutGenerator
from rlpost.config import AlignmentConfig
from rlpost.generate import generate_completions
from rlpost.hf_load import chat_prompt_ids, resolve_eos_token_id, resolve_pad_token_id
from rlpost.ops import padding_attention

PAD = 0
EOS = 2
ROOT = Path(__file__).resolve().parents[1]


class _TextTokenizer:
    """Decode ids with ``chr``. Enough for the tiny vocab. No chat template."""

    def decode(self, token_ids, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(chr(int(token)) for token in token_ids)


class _Reward(nn.Module):
    def forward(self, input_ids, attention_mask=None, position_ids=None):
        del attention_mask, position_ids
        return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], 1, device=input_ids.device))


def _left_pad(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(row) for row in rows)
    ids = torch.full((len(rows), width), PAD, dtype=torch.long)
    lengths = torch.zeros(len(rows), dtype=torch.long)
    for index, row in enumerate(rows):
        ids[index, width - len(row) :] = torch.tensor(row, dtype=torch.long)
        lengths[index] = len(row)
    return ids, lengths


def _force_eos_after(policy: nn.Module, prompt_lengths: torch.Tensor, at_step: list[int]):
    """Make one row's next token EOS once that many new tokens already exist.

    ``at_step`` is the count of real response tokens already written.
    0 forces the first new token. A count past ``max_new_tokens`` does
    not fire. The hook reads ``attention_mask``, which both the cached
    generate path and the rollout path pass.
    """
    original = policy.forward
    steps = [int(step) for step in at_step]

    def forward(*args, **kwargs):
        out = original(*args, **kwargs)
        attention = kwargs.get("attention_mask")
        if attention is None:
            raise AssertionError("forward was called without attention_mask")
        so_far = attention.sum(dim=-1) - prompt_lengths.to(device=attention.device)
        logits = out.logits.clone()
        last = logits[:, -1, :].clone()
        for index, step in enumerate(steps):
            if int(so_far[index]) == step:
                last[index].fill_(-1.0e4)
                last[index, EOS] = 1.0e4
        logits[:, -1, :] = last
        out.logits = logits
        return out

    policy.forward = forward
    return original


def _rollout_argmax(
    policy: nn.Module, rows: list[list[int]], max_new_tokens: int
) -> list[tuple[int, ...]]:
    """No-cache greedy tokens from ``generate_rollout``.

    ``_sample_token`` is argmax of the next-token logits. Temperature
    scaling and the nucleus are not applied. The generator still builds
    ``padding_attention`` and forwards the whole prefix at every step.
    """
    query, lengths = _left_pad(rows)
    generator = RolloutGenerator(
        policy_model=policy,
        reference_model=tiny_causal_lm(1),
        reward_model=_Reward(),
        tokenizer=_TextTokenizer(),
        alignment_config=AlignmentConfig(temperature=1.0),
        max_response_length=max_new_tokens,
        top_p=1.0,
        eos_token_id=EOS,
        pad_token_id=PAD,
    )

    def argmax(logits, temperature=1.0, top_p=0.9):
        del temperature, top_p
        return logits.argmax(dim=-1, keepdim=True)

    generator._sample_token = argmax
    batch = generator.generate_rollout(query, lengths)
    return [
        tuple(int(token) for token in rollout.response_tokens.tolist())
        for rollout in batch.rollouts
    ]


def _margin_at_first_mismatch(
    policy: nn.Module,
    rows: list[list[int]],
    expected: list[tuple[int, ...]],
    actual: list[tuple[int, ...]],
) -> str:
    """Top-1 minus top-2 at the first token the two paths do not share."""
    query, lengths = _left_pad(rows)
    batch, prompt_width = query.shape
    current = query.clone()
    finished = torch.zeros(batch, dtype=torch.bool)
    resp = torch.zeros(batch, dtype=torch.long)
    longest = max(len(row) for row in expected + actual)
    for step in range(longest):
        attention_mask, position_ids = padding_attention(
            lengths,
            resp,
            int(current.shape[1]),
            "mixed",
            prompt_width=prompt_width,
        )
        logits = policy(
            input_ids=current,
            attention_mask=attention_mask,
            position_ids=position_ids,
        ).logits[:, -1, :]
        top = torch.topk(logits, 2, dim=-1)
        chosen = logits.argmax(dim=-1)
        for index in range(batch):
            if finished[index]:
                continue
            exp = expected[index][step] if step < len(expected[index]) else None
            got = actual[index][step] if step < len(actual[index]) else None
            if exp != got:
                margin = float(top.values[index, 0] - top.values[index, 1])
                return (
                    f"row {index} step {step}: cached {got} uncached {exp}, "
                    f"top-1/top-2 margin {margin:.16e}, "
                    f"top ids {int(top.indices[index, 0])} {int(top.indices[index, 1])}"
                )
        token = torch.where(finished, torch.full_like(chosen, PAD), chosen)
        resp = resp + (~finished).to(dtype=torch.long)
        finished = finished | (token == EOS)
        current = torch.cat([current, token.unsqueeze(1)], dim=1)
    return "no logit row was found for the mismatch"


def test_greedy_tokens_match_the_uncached_rollout_with_early_eos() -> None:
    """Mixed lengths, left padding, and an early EOS on two of the three rows.

    The model config's eos id is 1. The call passes 2, the tiny_lm eos
    and the turn id ``load_policy`` resolves for the word tokenizer.
    Stopping follows the argument.
    """
    policy = tiny_causal_lm(0).eval()
    policy.generation_config.eos_token_id = 1
    policy.config.eos_token_id = 1
    rows = [[4, 5, 6, 7, 8], [9, 10, 11], [12, 13, 14, 15, 16, 17, 18]]
    _lengths = torch.tensor([len(row) for row in rows], dtype=torch.long)
    restore = _force_eos_after(policy, _lengths, [0, 2, 99])
    try:
        assert policy.training is False
        policy.train()
        completions, _settings = generate_completions(
            policy,
            _TextTokenizer(),
            prompt_ids=rows,
            max_new_tokens=6,
            pad_token_id=PAD,
            eos_token_id=EOS,
        )
        assert policy.training is True
        policy.eval()
        rollout = _rollout_argmax(policy, rows, 6)
        got = [item.token_ids for item in completions]
        if got != rollout:
            margin = _margin_at_first_mismatch(policy, rows, rollout, got)
            raise AssertionError(f"greedy tokens {got} != rollout argmax {rollout}; {margin}")
    finally:
        policy.forward = restore
    assert got[0] == (EOS,)
    assert got[1][-1] == EOS and EOS not in got[1][:-1]
    assert len(got[1]) == 3
    assert EOS not in got[2]
    assert len(got[2]) == 6
    assert all(item.text == _TextTokenizer().decode(item.token_ids) for item in completions)
    # The same prompts with no forced EOS, eight steps. Tokens still match.
    plain = tiny_causal_lm(0).eval()
    free, _settings = generate_completions(
        plain,
        _TextTokenizer(),
        prompt_ids=rows,
        max_new_tokens=8,
        pad_token_id=PAD,
        eos_token_id=EOS,
    )
    free_rollout = _rollout_argmax(plain, rows, 8)
    free_got = [item.token_ids for item in free]
    if free_got != free_rollout:
        margin = _margin_at_first_mismatch(plain, rows, free_rollout, free_got)
        raise AssertionError(f"greedy tokens {free_got} != rollout argmax {free_rollout}; {margin}")


def test_tokens_after_eos_are_padding_and_are_dropped() -> None:
    policy = tiny_causal_lm(0).eval()
    rows = [[4, 5, 6, 7, 8], [9, 10, 11], [12, 13, 14, 15, 16, 17, 18]]
    lengths = torch.tensor([len(row) for row in rows], dtype=torch.long)
    restore = _force_eos_after(policy, lengths, [0, 2, 99])
    query, _ = _left_pad(rows)
    width = query.shape[1]
    mask = torch.zeros_like(query)
    for index, row in enumerate(rows):
        mask[index, width - len(row) :] = 1
    try:
        raw = policy.generate(
            input_ids=query,
            attention_mask=mask,
            pad_token_id=PAD,
            eos_token_id=EOS,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=6,
            repetition_penalty=1.0,
        )
        kept_on = policy.generate(
            input_ids=query,
            attention_mask=mask,
            pad_token_id=PAD,
            eos_token_id=1,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=6,
            repetition_penalty=1.0,
        )
        completions, _settings = generate_completions(
            policy,
            _TextTokenizer(),
            prompt_ids=rows,
            max_new_tokens=6,
            pad_token_id=PAD,
            eos_token_id=EOS,
        )
    finally:
        policy.forward = restore
    new = raw[:, width:]
    assert new[0, 0].item() == EOS
    assert torch.all(new[0, 1:] == PAD)
    assert new[1, 2].item() == EOS
    assert torch.all(new[1, 3:] == PAD)
    assert completions[0].token_ids == (EOS,)
    assert completions[1].token_ids[-1] == EOS
    assert PAD not in completions[1].token_ids
    assert completions[2].token_ids == tuple(int(token) for token in new[2].tolist())
    # eos 1 is the config id, not the turn id. The forced token is 2, so
    # the row does not pad out after it.
    assert kept_on[0, width].item() == EOS
    assert not torch.all(kept_on[0, width + 1 :] == PAD)


def test_one_prompt_matches_the_same_prompt_inside_a_differently_padded_batch() -> None:
    policy = tiny_causal_lm(1).eval()
    alone = [[4, 5, 6]]
    batched = [[4, 5, 6], [12, 13, 14, 15, 16, 17], [9]]
    tokenizer = _TextTokenizer()
    solo, _settings = generate_completions(
        policy,
        tokenizer,
        prompt_ids=alone,
        max_new_tokens=6,
        pad_token_id=PAD,
        eos_token_id=EOS,
    )
    group, _settings = generate_completions(
        policy,
        tokenizer,
        prompt_ids=batched,
        max_new_tokens=6,
        pad_token_id=PAD,
        eos_token_id=EOS,
    )
    assert solo[0].token_ids == group[0].token_ids
    assert len(alone[0]) < max(len(row) for row in batched)


def test_omitting_the_attention_mask_changes_the_tokens() -> None:
    """A real prompt token uses the pad id.

    ``generate`` without ``attention_mask`` infers a mask from
    ``id != pad_token_id`` and hides that token. The explicit mask
    keeps it. On this model the completions differ. Removing the mask
    from ``generate_completions`` makes them match, and this test fails.
    """
    policy = tiny_causal_lm(0).eval()
    rows = [[PAD, 7, 20, 21, 22], [9, 10, 11]]
    seen: dict[str, object] = {}
    original = policy.generate

    def generate(*args, **kwargs):
        seen["attention_mask"] = kwargs.get("attention_mask")
        seen["use_cache"] = kwargs.get("use_cache")
        seen["do_sample"] = kwargs.get("do_sample")
        seen["pad_token_id"] = kwargs.get("pad_token_id")
        seen["eos_token_id"] = kwargs.get("eos_token_id")
        return original(*args, **kwargs)

    policy.generate = generate
    policy.generation_config.pad_token_id = 4
    policy.generation_config.eos_token_id = 1
    completions, _settings = generate_completions(
        policy,
        _TextTokenizer(),
        prompt_ids=rows,
        max_new_tokens=3,
        pad_token_id=PAD,
        eos_token_id=EOS,
    )
    mask = seen["attention_mask"]
    assert isinstance(mask, torch.Tensor)
    assert int(mask[0, 0]) == 1
    assert tuple(int(token) for token in mask[0].tolist()) == (1, 1, 1, 1, 1)
    assert tuple(int(token) for token in mask[1].tolist()) == (0, 0, 1, 1, 1)
    assert seen["use_cache"] is True
    assert seen["do_sample"] is False
    assert seen["pad_token_id"] == PAD
    assert seen["eos_token_id"] == EOS
    query, _lengths = _left_pad(rows)
    bare = original(
        input_ids=query,
        pad_token_id=PAD,
        eos_token_id=EOS,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=3,
        repetition_penalty=1.0,
    )
    bare_new = [tuple(int(token) for token in row) for row in bare[:, query.shape[1] :].tolist()]
    assert [item.token_ids for item in completions] != bare_new


def test_checkpoint_generation_config_does_not_change_greedy_tokens() -> None:
    """A checkpoint that samples must not move the greedy tokens.

    ``generation_config`` sets repetition penalty 1.3, sampling on,
    temperature 0.7, top-p 0.8, and top-k 20. ``generate_completions``
    passes its own decoding settings. The tokens match the rollout
    argmax, and the returned dict is those settings.

    ``generate`` without those settings honours the config. Seed 0 on
    this model does not match the argmax path. Removing the settings
    from ``generate_completions`` makes the argmax equality fail.
    """
    policy = tiny_causal_lm(0).eval()
    policy.generation_config.repetition_penalty = 1.3
    policy.generation_config.do_sample = True
    policy.generation_config.temperature = 0.7
    policy.generation_config.top_p = 0.8
    policy.generation_config.top_k = 20
    rows = [[4, 5, 6, 7, 8], [9, 10, 11], [12, 13, 14, 15, 16, 17, 18]]
    seen: dict[str, object] = {}
    original = policy.generate

    def generate(*args, **kwargs):
        seen["kwargs"] = dict(kwargs)
        return original(*args, **kwargs)

    policy.generate = generate
    completions, settings = generate_completions(
        policy,
        _TextTokenizer(),
        prompt_ids=rows,
        max_new_tokens=6,
        pad_token_id=PAD,
        eos_token_id=EOS,
    )
    kwargs = seen["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["do_sample"] is False
    assert kwargs["repetition_penalty"] == 1.0
    assert kwargs["temperature"] == 1.0
    assert kwargs["top_p"] == 1.0
    assert "top_k" in kwargs and kwargs["top_k"] is None
    assert kwargs["num_beams"] == 1
    assert kwargs["use_cache"] is True
    assert kwargs["max_new_tokens"] == 6
    assert kwargs["pad_token_id"] == PAD
    assert kwargs["eos_token_id"] == EOS
    assert isinstance(kwargs["attention_mask"], torch.Tensor)
    assert settings == {
        "do_sample": False,
        "repetition_penalty": 1.0,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "num_beams": 1,
        "use_cache": True,
        "max_new_tokens": 6,
        "pad_token_id": PAD,
        "eos_token_id": EOS,
    }
    json.dumps(settings)
    rollout = _rollout_argmax(policy, rows, 6)
    got = [item.token_ids for item in completions]
    if got != rollout:
        margin = _margin_at_first_mismatch(policy, rows, rollout, got)
        raise AssertionError(f"greedy tokens {got} != rollout argmax {rollout}; {margin}")
    query, _lengths = _left_pad(rows)
    width = query.shape[1]
    mask = torch.zeros_like(query)
    for index, row in enumerate(rows):
        mask[index, width - len(row) :] = 1
    torch.manual_seed(0)
    honoured = original(
        input_ids=query,
        attention_mask=mask,
        pad_token_id=PAD,
        eos_token_id=EOS,
        use_cache=True,
        max_new_tokens=6,
    )
    honoured_rows = []
    for row in honoured[:, width:].tolist():
        ids = [int(token) for token in row]
        if EOS in ids:
            ids = ids[: ids.index(EOS) + 1]
        honoured_rows.append(tuple(ids))
    assert honoured_rows != rollout


def test_a_row_that_emits_eos_is_ended_with_eos() -> None:
    """EOS on the first step, and EOS on the last allowed step.

    A full-length row whose last token is EOS ended on EOS. The length
    alone does not mark it truncated.
    """
    policy = tiny_causal_lm(0).eval()
    rows = [[4, 5, 6, 7, 8], [9, 10, 11]]
    lengths = torch.tensor([len(row) for row in rows], dtype=torch.long)
    restore = _force_eos_after(policy, lengths, [0, 3])
    try:
        completions, _settings = generate_completions(
            policy,
            _TextTokenizer(),
            prompt_ids=rows,
            max_new_tokens=4,
            pad_token_id=PAD,
            eos_token_id=EOS,
        )
    finally:
        policy.forward = restore
    assert completions[0].stop == "ended_with_eos"
    assert completions[0].token_ids == (EOS,)
    assert completions[1].stop == "ended_with_eos"
    assert completions[1].token_ids[-1] == EOS
    assert len(completions[1].token_ids) == 4
    assert EOS not in completions[1].token_ids[:-1]


def test_a_row_without_eos_is_truncated_at_max_new_tokens() -> None:
    completions, _settings = generate_completions(
        tiny_causal_lm(0).eval(),
        _TextTokenizer(),
        prompt_ids=[[4, 5, 6, 7, 8]],
        max_new_tokens=4,
        pad_token_id=PAD,
        eos_token_id=EOS,
    )
    assert completions[0].stop == "truncated_at_max_new_tokens"
    assert len(completions[0].token_ids) == 4
    assert EOS not in completions[0].token_ids


def test_messages_use_the_turn_end_from_load_policy() -> None:
    tokenizer = tiny_tokenizer()
    # The saved tiny model stores eos [1, 2]. The turn token is 2, and
    # the tokenizer eos is 1. The call uses the resolved turn id.
    generation = SimpleNamespace(eos_token_id=[1, 2], pad_token_id=PAD)
    eos = resolve_eos_token_id(tokenizer, generation)
    pad = resolve_pad_token_id(tokenizer, generation)
    assert eos == EOS
    assert pad == PAD
    assert tokenizer.eos_token_id != eos
    messages = [
        [{"role": "user", "content": "ping"}],
        [{"role": "user", "content": "ping pong"}],
    ]
    prompt_ids = [chat_prompt_ids(tokenizer, chat) for chat in messages]
    policy = tiny_causal_lm(0).eval()
    from_messages, _settings = generate_completions(
        policy,
        tokenizer,
        messages=messages,
        max_new_tokens=4,
        pad_token_id=pad,
        eos_token_id=eos,
    )
    from_ids, _settings = generate_completions(
        policy,
        tokenizer,
        prompt_ids=prompt_ids,
        max_new_tokens=4,
        pad_token_id=pad,
        eos_token_id=eos,
    )
    assert [item.token_ids for item in from_messages] == [item.token_ids for item in from_ids]
    assert all(
        item.text == tokenizer.decode(list(item.token_ids), skip_special_tokens=False)
        for item in from_messages
    )
    assert len(prompt_ids[0]) != len(prompt_ids[1])


def test_generate_completions_rejects_a_missing_choice() -> None:
    policy = tiny_causal_lm(0)
    with pytest.raises(ValueError, match="exactly one"):
        generate_completions(
            policy,
            _TextTokenizer(),
            max_new_tokens=1,
            pad_token_id=PAD,
            eos_token_id=EOS,
        )
    with pytest.raises(ValueError, match="must differ"):
        generate_completions(
            policy,
            _TextTokenizer(),
            prompt_ids=[[4, 5]],
            max_new_tokens=1,
            pad_token_id=PAD,
            eos_token_id=PAD,
        )


def test_the_cli_does_not_call_generate_completions() -> None:
    source = (ROOT / "src" / "rlpost" / "cli.py").read_text()
    assert "generate_completions" not in source
