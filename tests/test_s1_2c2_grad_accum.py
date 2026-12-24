"""Gradient accumulation for DPO. CPU, fp32, tiny_lm. Not marked slow.

``gradient_accumulation_steps`` is an int >= 1 on ``OptimizationConfig``.
``run-dpo`` splits one already-drawn optimizer batch into that many equal
row slices. ``train-sft``, ``train-reward``, and ``run-ppo`` raise when
the value is greater than 1. A value of 1 is the step those commands
already take.

The scale is ``micro_count / batch_count``. The clip runs once after the
micro-gradients add, then AdamW steps once. ``step_count``, the checkpoint,
and resume count that optimizer step. N=1 calls ``backward`` on the
unscaled loss. The index draw stays one ``sample_batch_indices`` call per
optimizer step, with the full batch size.

TRL 1.17.1 ``DPOTrainer.loss_is_scaled_for_ga`` is False, and
``compute_loss`` ignores ``num_items_in_batch``. This transformers release
divides the micro-batch mean by ``current_gradient_accumulation_steps``
inside ``Trainer.training_step``, then calls ``accelerator.backward``.
``current_gradient_accumulation_steps`` is the number of micro-batches in
the window, including a short last window. DPO batches have no ``labels``,
so ``num_items_in_batch`` stays None. ``create_accelerator_and_postprocess``
forces Accelerate's gradient accumulation to 1, so ``backward`` does not
divide again. For equal sizes, ``micro_count / batch_count`` is 1/N, the
same factor as that division. The logged ``loss`` sums those divided
micro-means over one optimizer step, which is the full-batch mean.

Ragged windows are not the same factor. TRL divides each micro-mean by
the micro-batch count. Ours weights each micro-mean by its pair count.
The two agree when every slice has the same number of pairs. They do not
agree for 3+3+2 or 5+3. This file records that gap and does not change
our scale to match it. The harness rejects a count that does not divide
the optimizer batch. The ragged measurement calls
``accumulate_micro_batch_gradients`` directly.

Tolerance 1e-6 on equal sizes: fp32 reduction of scaled micro-means
against one mean, and TRL re-pads each micro-batch on ``train()``.
Measured equal-size gaps on this CPU were under 2e-7. The ragged TRL
gradient gap is asserted above 1e-3, and the non-copy loss gap above
1e-4. Those are inequalities, not pinned measurements. A frozen copy
makes every pair loss ln 2, so the scalar loss cannot show the weighting
difference. The gradient still can.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset
from tests.hf_fixtures import tiny_tokenizer
from tests.test_s1_2a_dpo_trajectory import (
    BATCH,
    STEPS,
    _adamw,
    _dpo_config,
    _OrderedDPO,
    _our_step,
    _our_trainer,
    _pair,
    _prepare,
    _rows,
    _sequential_batches,
    _split,
    _weight_gap,
)
from trl.trainer.utils import add_fused_lm_head

from rlpost.batching import string_pairs
from rlpost.config import TrainingConfig
from rlpost.dpo_engine import (
    TINY_DPO_PAIRS,
    DPOTrainer,
    equal_micro_batch_sizes,
    run_dpo_training,
    tiny_dpo_config,
)
from rlpost.dpo_engine import repro as dpo_repro
from rlpost.ppo_engine import run_ppo_training
from rlpost.provenance import TINY_SOURCE
from rlpost.repro import frozen_reference_copy
from rlpost.reward_engine import run_reward_training
from rlpost.sft_engine import run_sft_training
from rlpost.tiny_lm import TinyCharTokenizer, tiny_causal_lm

# fp32 split reduction, plus TRL re-padding on train(). Measured maxima ~1e-7.
MATCH_ATOL = 1e-6
# TRL's 1/N weight is not the pair-weighted mean. These are floors.
TRL_GRAD_GAP = 1e-3
TRL_LOSS_GAP = 1e-4
PER_MICRO_CLIP_GAP = 1e-5


class _RecordingDPO(_OrderedDPO):
    """Records the scaling inputs ``training_step`` actually receives."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.seen_items: list[object] = []
        self.seen_window: list[int] = []
        self.seen_accel: list[int] = []
        self.seen_keys: list[set[str]] = []

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.seen_items.append(num_items_in_batch)
        self.seen_window.append(int(self.current_gradient_accumulation_steps))
        self.seen_accel.append(int(self.accelerator.gradient_accumulation_steps))
        self.seen_keys.append(set(inputs))
        return super().training_step(model, inputs, num_items_in_batch)


def _flat_grad(module: torch.nn.Module) -> torch.Tensor:
    pieces = []
    for param in module.parameters():
        assert param.grad is not None
        pieces.append(param.grad.detach().reshape(-1))
    return torch.cat(pieces)


def _grad_gap(left: torch.nn.Module, right: torch.nn.Module) -> float:
    return (_flat_grad(left) - _flat_grad(right)).abs().max().item()


def _grad_norm(module: torch.nn.Module) -> float:
    return float(_flat_grad(module).norm().item())


def _weight_snap(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def _snap_gap(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> float:
    assert left.keys() == right.keys()
    gap = 0.0
    for key in left:
        gap = max(gap, (left[key] - right[key]).abs().max().item())
    return gap


def _run_ours(batches: list[dict[str, torch.Tensor]], tokenizer: object, accum: int):
    policy, reference = _pair()
    trainer = _our_trainer(policy, reference, tokenizer)
    trainer.config.optimization.gradient_accumulation_steps = accum
    losses: list[float] = []
    first: tuple[torch.Tensor, dict[str, torch.Tensor]] | None = None
    for index, batch in enumerate(batches):
        losses.append(_our_step(trainer, batch))
        if index == 0:
            first = (_flat_grad(policy).clone(), _weight_snap(policy))
    assert first is not None
    last = (_flat_grad(policy).clone(), _weight_snap(policy))
    return trainer, losses, first, last


def _loss_gap(left: list[float], right: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def _tiny_collate(config: TrainingConfig):
    return string_pairs(
        TinyCharTokenizer(),
        max_length=config.dataset.max_seq_length,
        pad_token_id=0,
    )


def _fresh_dpo(config: TrainingConfig) -> DPOTrainer:
    return DPOTrainer(
        config,
        policy_model=tiny_causal_lm(config.seed),
        reference_model=tiny_causal_lm(config.seed + 1),
        tokenizer=TinyCharTokenizer(),
    )


def _rng_snapshot() -> tuple:
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return (
        random.getstate(),
        algorithm,
        keys.copy(),
        pos,
        has_gauss,
        cached,
        torch.get_rng_state().clone(),
    )


def _assert_same_rng(left: tuple, right: tuple) -> None:
    assert left[0] == right[0]
    assert left[1] == right[1]
    assert np.array_equal(left[2], right[2])
    assert left[3:6] == right[3:6]
    assert torch.equal(left[6], right[6])


def _assert_same_tree(left: object, right: object, slot: str) -> None:
    if torch.is_tensor(left):
        assert torch.is_tensor(right)
        assert torch.equal(left, right), slot
        return
    if isinstance(left, dict):
        assert isinstance(right, dict)
        assert left.keys() == right.keys()
        for key in left:
            _assert_same_tree(left[key], right[key], f"{slot}.{key}")
        return
    if isinstance(left, (list, tuple)):
        assert isinstance(right, (list, tuple))
        assert len(left) == len(right)
        for index, value in enumerate(left):
            _assert_same_tree(value, right[index], f"{slot}[{index}]")
        return
    assert left == right, slot


def test_non_dpo_commands_reject_accumulation_above_one() -> None:
    """The field is read. A value of 1 reaches the next check. Above 1 raises."""
    config = TrainingConfig.toy_mode()
    config.optimization.gradient_accumulation_steps = 2
    with pytest.raises(ValueError, match="train-sft"):
        run_sft_training(None, None, config, 1, [], lambda rows: {}, eval_rows=[], source={})
    with pytest.raises(ValueError, match="train-reward"):
        run_reward_training(None, None, config, 1, [], lambda rows: {}, eval_rows=[], source={})
    with pytest.raises(ValueError, match="run-ppo"):
        run_ppo_training(SimpleNamespace(config=config), 1, [], None)

    config.optimization.gradient_accumulation_steps = 1
    with pytest.raises(ValueError, match="rows is empty"):
        run_sft_training(None, None, config, 1, [], lambda rows: {}, eval_rows=[], source={})
    with pytest.raises(ValueError, match="rows is empty"):
        run_reward_training(None, None, config, 1, [], lambda rows: {}, eval_rows=[], source={})
    with pytest.raises(ValueError, match="max_response_length"):
        run_ppo_training(SimpleNamespace(config=config), 1, [], None, max_response_length=True)


def test_run_json_records_micro_batch_and_effective_batch(tmp_path: Path) -> None:
    for steps, micro in ((1, 4), (2, 2)):
        output = tmp_path / f"accum-{steps}"
        config = tiny_dpo_config(
            output_dir=str(output),
            seed=7,
            batch_size=4,
            checkpoint_path=None,
        )
        config.optimization.gradient_accumulation_steps = steps
        run = run_dpo_training(
            _fresh_dpo(config),
            1,
            TINY_DPO_PAIRS,
            _tiny_collate(config),
            source=TINY_SOURCE,
        )
        payload = json.loads(Path(run.output_path).read_text())
        assert payload["gradient_accumulation_steps"] == steps
        assert payload["micro_batch_size"] == micro
        assert payload["effective_batch_size"] == micro * steps
        assert payload["effective_batch_size"] == config.dataset.batch_size
        assert payload["step"] == 1


def test_harness_rejects_a_micro_batch_that_does_not_divide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equal slices only. 3 does not divide 8 or the registered batch of 32.

    Ragged sizes are not passed through ``run_dpo_training`` or
    ``train_token_step``. The rejected call does not seed and does not
    write ``run.json``.
    """

    assert equal_micro_batch_sizes(32, 4) == [8, 8, 8, 8]
    with pytest.raises(ValueError, match="divisible"):
        equal_micro_batch_sizes(32, 3)
    with pytest.raises(ValueError, match="divisible"):
        equal_micro_batch_sizes(8, 3)
    with pytest.raises(ValueError):
        equal_micro_batch_sizes(True, 1)
    with pytest.raises(ValueError):
        equal_micro_batch_sizes(4, True)

    calls: list[int] = []
    monkeypatch.setattr(dpo_repro, "seed_everything", lambda seed: calls.append(seed))
    config = tiny_dpo_config(
        output_dir=str(tmp_path),
        seed=7,
        batch_size=8,
        checkpoint_path=None,
    )
    config.optimization.gradient_accumulation_steps = 3
    trainer = _fresh_dpo(config)
    with pytest.raises(ValueError, match="divisible"):
        run_dpo_training(trainer, 1, TINY_DPO_PAIRS, _tiny_collate(config), source=TINY_SOURCE)
    assert calls == []
    assert not (tmp_path / "run.json").exists()

    ids = torch.zeros(8, 2, dtype=torch.long)
    ones = torch.ones_like(ids)
    with pytest.raises(ValueError, match="divisible"):
        trainer.train_token_step(ids, ones, ones, ids, ones, ones)


def test_accumulation_keeps_the_full_batch_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N=2 draws the same full-batch indexes as N=1, once per optimizer step."""
    draws: list[tuple[int, list[int]]] = []
    real = dpo_repro.sample_batch_indices

    def spy(count: int, batch_size: int) -> list[int]:
        indexes = real(count, batch_size)
        draws.append((batch_size, list(indexes)))
        return indexes

    monkeypatch.setattr(dpo_repro, "sample_batch_indices", spy)

    def once(accum: int, name: str) -> tuple:
        output = tmp_path / name
        config = tiny_dpo_config(
            output_dir=str(output),
            seed=7,
            batch_size=4,
            checkpoint_path=None,
        )
        config.optimization.gradient_accumulation_steps = accum
        draws.clear()
        run = run_dpo_training(
            _fresh_dpo(config),
            4,
            TINY_DPO_PAIRS,
            _tiny_collate(config),
            source=TINY_SOURCE,
        )
        return list(draws), _rng_snapshot(), run

    draws_one, rng_one, run_one = once(1, "one")
    draws_two, rng_two, run_two = once(2, "two")
    assert draws_one == draws_two
    assert len(draws_one) == 4
    assert all(batch_size == 4 for batch_size, _indexes in draws_one)
    _assert_same_rng(rng_one, rng_two)
    assert run_one.step == 4
    assert run_two.step == 4


def test_ours_matches_ours_at_accumulation_2_and_4(tmp_path: Path) -> None:
    """Gradients and weights after 1 optimizer step and after 32.

    The batches are the S1.2a ordered batches of 4 pairs. N=2 and N=4
    slice those same tensors. The tolerance is 1e-6 because the scaled
    micro-means reduce in fp32 against one mean.
    """

    tokenizer = tiny_tokenizer()
    holder = _prepare(tokenizer, str(tmp_path))
    batches = _sequential_batches(holder)
    base_trainer, base_losses, base_first, base_last = _run_ours(batches, tokenizer, 1)
    assert base_trainer.step_count == STEPS
    assert len(base_losses) == STEPS
    for accum in (2, 4):
        trainer, losses, first, last = _run_ours(batches, tokenizer, accum)
        assert trainer.step_count == STEPS
        assert _loss_gap(base_losses, losses) <= MATCH_ATOL
        assert (base_first[0] - first[0]).abs().max().item() <= MATCH_ATOL
        assert _snap_gap(base_first[1], first[1]) <= MATCH_ATOL
        assert (base_last[0] - last[0]).abs().max().item() <= MATCH_ATOL
        assert _snap_gap(base_last[1], last[1]) <= MATCH_ATOL


def _recording_trainer(output_dir: str, accum: int, steps: int) -> _RecordingDPO:
    policy, reference = _pair()
    add_fused_lm_head(policy, outputs=("log_probs", "entropy", "mean_logits", "is_top1"))
    add_fused_lm_head(reference)
    return _RecordingDPO(
        model=policy,
        ref_model=reference,
        args=_dpo_config(
            output_dir,
            per_device_train_batch_size=BATCH // accum,
            gradient_accumulation_steps=accum,
            max_steps=steps,
        ),
        train_dataset=Dataset.from_list(_rows()),
        processing_class=tiny_tokenizer(),
        optimizers=(_adamw(policy), None),
    )


def test_ours_matches_trl_logged_loss_and_weights_at_2_and_4(tmp_path: Path) -> None:
    """Equal micro-batches. Logged TRL loss and the weights, 32 steps.

    The recording is what this release does under ``train()``: the flag
    is False, Accelerate's accumulation stays 1, ``num_items_in_batch``
    is None, and every window length is N. DPO batch keys have no
    ``labels``.
    """

    tokenizer = tiny_tokenizer()
    holder = _prepare(tokenizer, str(tmp_path / "hold"))
    batches = _sequential_batches(holder)
    _ours, ours_losses, _first, ours_last = _run_ours(batches, tokenizer, 1)
    for accum in (2, 4):
        trainer = _recording_trainer(str(tmp_path / f"trl-{accum}"), accum, STEPS)
        trainer.train()
        logged = [row["loss"] for row in trainer.state.log_history if "loss" in row]
        assert trainer.loss_is_scaled_for_ga is False
        assert trainer.args.gradient_accumulation_steps == accum
        assert trainer.accelerator.gradient_accumulation_steps == 1
        assert trainer.state.global_step == STEPS
        assert len(logged) == STEPS
        assert trainer.seen_window == [accum] * (STEPS * accum)
        assert trainer.seen_items == [None] * (STEPS * accum)
        assert trainer.seen_accel == [1] * (STEPS * accum)
        assert "labels" not in trainer.seen_keys[0]
        assert _loss_gap(ours_losses, logged) <= MATCH_ATOL
        assert _weight_gap(_ours.policy_model, trainer.model) <= MATCH_ATOL
        assert _snap_gap(ours_last[1], _weight_snap(trainer.model)) <= MATCH_ATOL


def test_trl_short_window_divides_by_the_micro_batch_count(tmp_path: Path) -> None:
    """A last window shorter than N uses that shorter count, not the configured N.

    Eight rows, micro-batch 2, accumulation 3: four dataloader batches.
    The first window has three micro-batches and the last has one.
    ``current_gradient_accumulation_steps`` follows the window length.
    """

    policy, reference = _pair()
    add_fused_lm_head(policy, outputs=("log_probs", "entropy", "mean_logits", "is_top1"))
    add_fused_lm_head(reference)
    trainer = _RecordingDPO(
        model=policy,
        ref_model=reference,
        args=_dpo_config(
            str(tmp_path),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=3,
            max_steps=2,
        ),
        train_dataset=Dataset.from_list(_rows()),
        processing_class=tiny_tokenizer(),
        optimizers=(_adamw(policy), None),
    )
    trainer.train()
    assert trainer.loss_is_scaled_for_ga is False
    assert trainer.accelerator.gradient_accumulation_steps == 1
    assert trainer.args.gradient_accumulation_steps == 3
    assert trainer.seen_window == [3, 3, 3, 1]
    assert trainer.seen_items == [None, None, None, None]
    assert trainer.seen_accel == [1, 1, 1, 1]


def _reference(policy: torch.nn.Module, offset: int) -> torch.nn.Module:
    if offset == 0:
        return frozen_reference_copy(policy)
    reference = tiny_causal_lm(offset)
    reference.requires_grad_(False)
    reference.eval()
    return reference


def _slice_trl(batch: dict[str, torch.Tensor], indexes: list[int]) -> dict[str, torch.Tensor]:
    pair_count = batch["input_ids"].shape[0] // 2
    rows = list(indexes) + [pair_count + index for index in indexes]
    return {key: value[rows] for key, value in batch.items()}


def _ours_backward(batch: dict[str, torch.Tensor], sizes: list[int], offset: int):
    policy = tiny_causal_lm(0)
    reference = _reference(policy, offset)
    trainer = _our_trainer(policy, reference, tiny_tokenizer())
    parts = _split(batch)
    metrics = trainer.accumulate_micro_batch_gradients(
        parts["chosen_ids"],
        parts["chosen_attention_mask"],
        parts["chosen_completion_mask"],
        parts["rejected_ids"],
        parts["rejected_attention_mask"],
        parts["rejected_completion_mask"],
        sizes,
    )
    return trainer, metrics


def _trl_backward(trainer: _OrderedDPO, batch: dict[str, torch.Tensor], groups: list[list[int]]):
    model = trainer.model
    model.zero_grad()
    trainer.current_gradient_accumulation_steps = len(groups)
    returned: list[float] = []
    for index, rows in enumerate(groups):
        trainer.accelerator.gradient_state._set_sync_gradients(index == len(groups) - 1)
        loss = trainer.training_step(model, _slice_trl(batch, rows), num_items_in_batch=None)
        returned.append(float(loss.detach()))
    return returned


def _trl_ragged(output_dir: str, offset: int) -> _OrderedDPO:
    policy = tiny_causal_lm(0)
    reference = _reference(policy, offset)
    add_fused_lm_head(policy, outputs=("log_probs", "entropy", "mean_logits", "is_top1"))
    add_fused_lm_head(reference)
    return _OrderedDPO(
        model=policy,
        ref_model=reference,
        args=_dpo_config(output_dir, max_steps=1),
        train_dataset=Dataset.from_list(_rows()),
        processing_class=tiny_tokenizer(),
        optimizers=(_adamw(policy), None),
    )


def test_ragged_micro_batches_match_the_full_mean_and_trl_does_not(tmp_path: Path) -> None:
    """3+3+2 and 5+3 on slices of one collated 8-pair batch.

    Ours is the pair-weighted mean. TRL divides each micro-mean by the
    micro-batch count. Offset 0 is a frozen copy, so every pair loss is
    ln 2 and the scalar loss matches even when the gradient does not.
    Offset 10 is a different reference, so the scalar loss shows the
    gap too. The harness still rejects a count that does not divide.
    """

    with pytest.raises(ValueError, match="divisible"):
        equal_micro_batch_sizes(8, 3)
    holder = _trl_ragged(str(tmp_path / "hold"), 0)
    eight = holder.data_collator([holder.train_dataset[index] for index in range(8)])
    cases = (
        ([3, 3, 2], [[0, 1, 2], [3, 4, 5], [6, 7]]),
        ([5, 3], [[0, 1, 2, 3, 4], [5, 6, 7]]),
    )
    for offset in (0, 10):
        for sizes, groups in cases:
            full, full_metrics = _ours_backward(eight, [8], offset)
            ragged, ragged_metrics = _ours_backward(eight, sizes, offset)
            ours_loss = abs(ragged_metrics.dpo_loss - full_metrics.dpo_loss)
            ours_grad = _grad_gap(ragged.policy_model, full.policy_model)
            trl = _trl_ragged(str(tmp_path / f"trl-{offset}-{sizes[0]}"), offset)
            full_returned = _trl_backward(trl, eight, [list(range(8))])
            full_grad = _flat_grad(trl.model).clone()
            ragged_returned = _trl_backward(trl, eight, groups)
            trl_grad = (_flat_grad(trl.model) - full_grad).abs().max().item()
            trl_loss = abs(sum(ragged_returned) - sum(full_returned))
            assert ours_loss <= MATCH_ATOL
            assert ours_grad <= MATCH_ATOL
            assert trl_grad > TRL_GRAD_GAP
            if offset == 0:
                assert trl_loss <= MATCH_ATOL
            else:
                assert trl_loss > TRL_LOSS_GAP


def test_resume_at_accumulation_2_matches_the_uninterrupted_run(tmp_path: Path) -> None:
    """Two optimizer steps, resume, two more. Exact match of an uninterrupted four.

    Accumulation is 2, so each optimizer step is two micro-batches. The
    step counter is 2, then 4, not the micro-batch count.
    """

    def config_for(output: Path) -> TrainingConfig:
        config = tiny_dpo_config(
            output_dir=str(output),
            seed=7,
            batch_size=4,
            checkpoint_path=str(output / "ckpt.pt"),
        )
        config.optimization.gradient_accumulation_steps = 2
        return config

    full_dir = tmp_path / "full"
    half_dir = tmp_path / "half"
    full_config = config_for(full_dir)
    half_config = config_for(half_dir)
    full = run_dpo_training(
        _fresh_dpo(full_config),
        4,
        TINY_DPO_PAIRS,
        _tiny_collate(full_config),
        source=TINY_SOURCE,
    )
    first = run_dpo_training(
        _fresh_dpo(half_config),
        2,
        TINY_DPO_PAIRS,
        _tiny_collate(half_config),
        source=TINY_SOURCE,
    )
    second = run_dpo_training(
        _fresh_dpo(half_config),
        2,
        TINY_DPO_PAIRS,
        _tiny_collate(half_config),
        source=TINY_SOURCE,
        resume_from=half_config.checkpoint_path,
    )
    assert first.step == 2
    assert second.step == 4
    assert full.step == 4
    assert first.losses + second.losses == full.losses
    assert first.metrics + second.metrics == full.metrics
    payload = json.loads(Path(second.output_path).read_text())
    assert payload["gradient_accumulation_steps"] == 2
    assert payload["micro_batch_size"] == 2
    assert payload["effective_batch_size"] == 4
    assert payload["step"] == 4

    full_ckpt = torch.load(full.checkpoint_path, map_location="cpu", weights_only=True)
    resume_ckpt = torch.load(second.checkpoint_path, map_location="cpu", weights_only=True)
    assert full_ckpt["step"] == resume_ckpt["step"] == 4
    _assert_same_tree(full_ckpt["models"], resume_ckpt["models"], "models")
    _assert_same_tree(full_ckpt["optimizer"], resume_ckpt["optimizer"], "optimizer")
    _assert_same_tree(full_ckpt["rng"], resume_ckpt["rng"], "rng")


def test_clip_runs_once_after_accumulation(tmp_path: Path) -> None:
    """Clip after the sum matches N=1. Clipping inside the micro-batch loop does not.

    The threshold is half the measured unclipped norm of the first S1.2a
    batch, so the clip binds. The per-micro path is
    ``clip_each_micro_batch``. ``train_token_step`` does not pass it.
    """

    tokenizer = tiny_tokenizer()
    holder = _prepare(tokenizer, str(tmp_path))
    batch = _sequential_batches(holder)[0]
    policy, reference = _pair()
    probe = _our_trainer(policy, reference, tokenizer)
    parts = _split(batch)
    probe.accumulate_micro_batch_gradients(
        parts["chosen_ids"],
        parts["chosen_attention_mask"],
        parts["chosen_completion_mask"],
        parts["rejected_ids"],
        parts["rejected_attention_mask"],
        parts["rejected_completion_mask"],
        [BATCH],
    )
    measured = _grad_norm(policy)
    clip = measured / 2
    assert 0 < clip < measured

    def production(accum: int) -> DPOTrainer:
        policy, reference = _pair()
        trainer = _our_trainer(policy, reference, tokenizer, max_grad_norm=clip)
        trainer.config.optimization.gradient_accumulation_steps = accum
        _our_step(trainer, batch)
        return trainer

    def per_micro() -> DPOTrainer:
        policy, reference = _pair()
        trainer = _our_trainer(policy, reference, tokenizer, max_grad_norm=clip)
        parts = _split(batch)
        trainer.accumulate_micro_batch_gradients(
            parts["chosen_ids"],
            parts["chosen_attention_mask"],
            parts["chosen_completion_mask"],
            parts["rejected_ids"],
            parts["rejected_attention_mask"],
            parts["rejected_completion_mask"],
            [BATCH // 2, BATCH // 2],
            clip_each_micro_batch=True,
        )
        trainer.optimizer.step()
        return trainer

    once = production(1)
    accumulated = production(2)
    each = per_micro()
    assert _grad_gap(once.policy_model, accumulated.policy_model) <= MATCH_ATOL
    assert _weight_gap(once.policy_model, accumulated.policy_model) <= MATCH_ATOL
    assert _grad_norm(accumulated.policy_model) == pytest.approx(clip, rel=1e-5, abs=1e-5)
    assert _grad_gap(once.policy_model, each.policy_model) > TRL_GRAD_GAP
    assert _weight_gap(once.policy_model, each.policy_model) > PER_MICRO_CLIP_GAP
