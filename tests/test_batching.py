"""Collators for the SFT, reward, and DPO loops, and the causal-LM reward head.

``chat_completions`` and ``chat_pairs`` take ``PreferenceRow`` objects
and build each prompt with the chat template. The completion mask is 0
on that prompt and on padding. ``CausalLMRewardModel`` scores the last
attended token, so right padding does not change a row's score.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from tests.hf_fixtures import VOCAB, save_tiny_hf, tiny_tokenizer

from rlpost.batching import chat_completions, chat_pairs, string_completions, string_pairs
from rlpost.dataset import PreferenceRow
from rlpost.hf_load import chat_completion_ids, chat_prompt_ids
from rlpost.repro import sample_batch_indices, seed_everything
from rlpost.reward_engine import CausalLMRewardModel
from rlpost.tiny_lm import TinyCharTokenizer

_TURN = VOCAB["<turn>"]

_ROWS = (
    PreferenceRow(prompt=(("user", "ping"),), chosen="yes alpha", rejected="no"),
    PreferenceRow(
        prompt=(("user", "ping"), ("assistant", "pong"), ("user", "gamma")),
        chosen="ok",
        rejected="stop stop stop",
    ),
)


def test_chat_completions_masks_the_prompt_and_trains_on_chosen() -> None:
    tokenizer = tiny_tokenizer()
    batch = chat_completions(tokenizer, max_length=64, pad_token_id=0)(_ROWS)
    for index, row in enumerate(_ROWS):
        prompt = chat_prompt_ids(tokenizer, row.prompt_dicts())
        full = chat_completion_ids(tokenizer, row.prompt_dicts(), row.chosen)
        width = len(full)
        assert batch["input_ids"][index, :width].tolist() == full
        assert int(batch["prompt_lengths"][index]) == len(prompt)
        mask = batch["completion_mask"][index].tolist()
        assert mask[: len(prompt)] == [0] * len(prompt)
        assert mask[len(prompt) : width] == [1] * (width - len(prompt))
        assert mask[width:] == [0] * (len(mask) - width)
        assert full[-1] == _TURN
    # The rejected completion is not in the SFT batch.
    rejected = chat_completion_ids(tokenizer, _ROWS[1].prompt_dicts(), _ROWS[1].rejected)
    assert batch["input_ids"].shape[1] < len(rejected)


def test_chat_pairs_has_the_string_pair_keys_and_both_sides() -> None:
    tokenizer = tiny_tokenizer()
    batch = chat_pairs(tokenizer, max_length=64, pad_token_id=0)(_ROWS)
    string = string_pairs(TinyCharTokenizer(), max_length=32, pad_token_id=0)(
        [{"prompt": "a", "chosen": "b", "rejected": "c"}]
    )
    assert set(batch) == set(string)
    for index, row in enumerate(_ROWS):
        for side, text in (("chosen", row.chosen), ("rejected", row.rejected)):
            full = chat_completion_ids(tokenizer, row.prompt_dicts(), text)
            assert batch[f"{side}_ids"][index, : len(full)].tolist() == full
            prompt = len(chat_prompt_ids(tokenizer, row.prompt_dicts()))
            assert int(batch[f"{side}_prompt_lengths"][index]) == prompt


def test_collators_reject_the_wrong_row_type() -> None:
    tokenizer = tiny_tokenizer()
    with pytest.raises(TypeError, match="PreferenceRow"):
        chat_completions(tokenizer, max_length=64, pad_token_id=0)(
            [{"prompt": "a", "completion": "b"}]
        )
    with pytest.raises(TypeError, match="mappings"):
        string_completions(TinyCharTokenizer(), max_length=32, pad_token_id=0)(_ROWS)
    with pytest.raises(ValueError, match="empty"):
        chat_pairs(tokenizer, max_length=64, pad_token_id=0)([])


def test_sample_batch_indices_follow_the_three_rngs() -> None:
    seed_everything(3)
    first = sample_batch_indices(6, 4)
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    second = sample_batch_indices(6, 4)
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    assert sample_batch_indices(6, 4) == second
    seed_everything(3)
    assert sample_batch_indices(6, 4) == first
    assert all(0 <= index < 6 for index in first)
    with pytest.raises(ValueError, match="count"):
        sample_batch_indices(0, 1)


class TestCausalLMRewardModel:
    def _model(self, tmp_path: Path, seed: int = 0) -> CausalLMRewardModel:
        from transformers import AutoModelForCausalLM

        directory = save_tiny_hf(tmp_path / "model", attention_dropout=0.0)
        backbone = AutoModelForCausalLM.from_pretrained(directory)
        return CausalLMRewardModel(backbone, seed)

    def test_right_padding_does_not_change_a_score(self, tmp_path: Path) -> None:
        model = self._model(tmp_path).eval()
        ids = torch.tensor([[4, 6, 2, 5, 8, 2]])
        alone = model(input_ids=ids, attention_mask=torch.ones_like(ids))
        padded = torch.cat([ids, torch.tensor([[0, 0, 0]])], dim=1)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0]])
        with_pad = model(input_ids=padded, attention_mask=mask)
        assert with_pad.shape == (1,)
        assert torch.allclose(alone, with_pad, atol=1e-6, rtol=0)
        other_pad = padded.clone()
        other_pad[0, 6:] = 9
        assert torch.equal(with_pad, model(input_ids=other_pad, attention_mask=mask))

    def test_score_reads_the_last_attended_token(self, tmp_path: Path) -> None:
        model = self._model(tmp_path).eval()
        ids = torch.tensor([[4, 6, 2, 5, 8, 2], [4, 6, 2, 5, 9, 2]])
        mask = torch.ones_like(ids)
        hidden = model.backbone.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
        expected = model.head(hidden[:, -1]).squeeze(-1)
        assert torch.equal(model(input_ids=ids, attention_mask=mask), expected)

    def test_head_is_seeded_and_leaves_the_global_rng(self, tmp_path: Path) -> None:
        torch.manual_seed(123)
        before = torch.get_rng_state()
        first = self._model(tmp_path / "a", seed=5)
        torch.set_rng_state(before)
        second = self._model(tmp_path / "b", seed=5)
        third = self._model(tmp_path / "c", seed=6)
        assert torch.equal(first.head.weight, second.head.weight)
        assert not torch.equal(first.head.weight, third.head.weight)
        assert torch.equal(first.head.bias, torch.zeros(1))
        torch.manual_seed(123)
        expected = torch.rand(1)
        torch.manual_seed(123)
        CausalLMRewardModel(first.backbone, 9)
        assert torch.equal(torch.rand(1), expected)
