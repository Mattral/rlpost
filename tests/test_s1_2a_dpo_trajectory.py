"""32-step DPO loss trajectory against TRL 1.17.1.

Pins: trl==1.17.1, transformers==5.22.0, torch==2.15.0+cpu, fp32.
The policy is ``tiny_causal_lm``. The reference is ``frozen_reference_copy``
of that policy, so step 0 is the sigmoid loss at a zero reward gap, ln 2.
The preference rows are local. The tokenizer is the word-level tokenizer in
``tests/hf_fixtures.py`` and it has a chat template. Nothing is downloaded.

Level 1 steps our ``train_token_step`` and TRL ``DPOTrainer._compute_loss``
on the same collated batches. Each side has its own ``torch.optim.AdamW``
on every policy parameter. Level 2 calls ``DPOTrainer.train()``. The
subclass below replaces ``_get_train_sampler`` with ``SequentialSampler``.
``train_sampling_strategy`` stays ``"random"`` and is not what orders the
rows. TRL 1.17.1 has no separate sampler argument on ``DPOTrainer``.

``DPOConfig`` names read back from the object, this release:

- ``loss_type`` (a string becomes ``["sigmoid"]``), ``label_smoothing``,
  ``beta``, ``f_divergence_type``, ``disable_dropout``,
  ``precompute_ref_log_probs``, ``gradient_checkpointing``, ``max_length``,
  ``truncation_mode``
- ``learning_rate``, ``weight_decay``, ``adam_beta1``, ``adam_beta2``,
  ``adam_epsilon``, ``optim``, ``max_grad_norm``
- ``per_device_train_batch_size``, ``gradient_accumulation_steps``
- ``lr_scheduler_type``, ``warmup_steps``, ``max_steps``, ``logging_steps``
- ``bf16``, ``fp16``, ``use_cpu``

The per-step scalar in ``Trainer.state.log_history`` is the key ``loss``.
That is the key this release writes. ``learning_rate`` is logged beside it.

Measured on this CPU on 2026-12-23, Python 3.12.3, torch 2.15.0+cpu,
transformers 5.22.0, trl 1.17.1. 32 steps, batch 4, fp32, learning rate
2e-5, AdamW betas (0.9, 0.999), eps 1e-8, weight decay 0.01,
``max_grad_norm`` 1.0, beta 0.1. Both levels:
max |our loss - TRL loss| = 1.1920928955078125e-07,
max relative gap = 1.74692994531410490906e-07,
and the max parameter gap after step 32 is 9.31322574615478515625e-09.
The absolute gap's maximum is the same in steps 0-15 and in steps 16-31.
Step 0 and step 31 match, so the gap does not grow with the step count.
The proposed margin is 1e-6 on the absolute loss, the relative loss, and
the parameter gap. That margin sits above those maxima.
``docs/PREREGISTRATION.md`` still says 1e-4, and that line stays
``PROPOSED, owner approves``.

The two levels print the same gaps because they are one trajectory.
On this CPU the 32 per-step losses are bitwise equal across the levels,
and the weights after step 32 are bitwise equal. Level 1 calls
``_compute_loss`` and then AdamW with ``clip_grad_norm_``. ``train()``
calls that same ``_compute_loss``. ``loss_is_scaled_for_ga`` is False, so
Trainer divides the loss by ``current_gradient_accumulation_steps``, and
``Accelerator.backward`` divides by ``gradient_accumulation_steps`` again.
Both values are 1 here, so the backward loss is the scalar DPO loss.
``Accelerator.clip_grad_norm_`` calls ``torch.nn.utils.clip_grad_norm_``
on this CPU run. The AdamW passed into ``DPOTrainer`` is the optimizer
that steps. ``_OrderedDPO`` feeds the same token batches the level-1
loop collates.

Step 0 loss is 6.93147182464599609375e-01 on both sides. Step 31 loss is
6.83543384075164794922e-01 on both sides. The max absolute weight
movement from initialization is 7.01669603586196899414e-04 on both sides.

Changing one TRL-side setting, both levels, against the 1e-6 margin:

- AdamW ``eps`` 1e-4: loss gap 6.12318515777587890625e-04, weight gap
  6.75992108881473541260e-04. Both over the margin.
- ``weight_decay`` 0: loss gap 3.5762786865234375e-07, under the margin,
  and weight gap 7.62939453125e-06, over the margin. The matched run
  asserts ``param_groups`` lr, betas, eps, and weight_decay, and the
  clip value, on both optimizers.
- ``max_grad_norm`` 1e-3: loss gap 1.20699405670166015625e-04, weight gap
  4.98186796903610229492e-04. Both over the margin. The perturbed clip
  is 1e-3, not 0. ``clip_grad_norm_(0)`` would zero the gradients, and
  our ``clip_gradients`` skips a 0.
"""

from __future__ import annotations

import math
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from tests.hf_fixtures import tiny_tokenizer
from torch.optim import AdamW
from torch.utils.data import SequentialSampler
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.dpo_trainer import DPOTrainer as TrlDPOTrainer
from trl.trainer.utils import add_fused_lm_head

from rlpost.config import TrainingConfig
from rlpost.dpo_engine import DPOTrainer
from rlpost.repro import frozen_reference_copy
from rlpost.tiny_lm import tiny_causal_lm

STEPS = 32
BATCH = 4
LR = 2e-5
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
BETA = 0.1
SEED = 0
# Margin over the measured maxima. Not a replacement for the prereg line.
LOSS_ATOL = 1e-6
REL_ATOL = 1e-6
WEIGHT_ATOL = 1e-6


def _rows() -> list[dict[str, list[dict[str, str]]]]:
    """Eight local pairs. Chosen and rejected token lengths differ."""
    text = [
        ("ping", "yes", "no alpha beta gamma"),
        ("pong", "ok ok stop", "no"),
        ("gamma", "alpha", "delta ok yes"),
        ("delta", "stop", "yes no alpha"),
        ("alpha", "ok", "beta gamma delta"),
        ("beta", "yes alpha", "no"),
        ("ok", "stop ok", "gamma"),
        ("yes", "pong", "alpha beta"),
    ]
    return [
        {
            "prompt": [{"role": "user", "content": user}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        }
        for user, chosen, rejected in text
    ]


def _pair() -> tuple[torch.nn.Module, torch.nn.Module]:
    policy = tiny_causal_lm(SEED).float()
    return policy, frozen_reference_copy(policy)


def _our_trainer(
    policy: torch.nn.Module,
    reference: torch.nn.Module,
    tokenizer: object,
    *,
    weight_decay: float = WEIGHT_DECAY,
    max_grad_norm: float = MAX_GRAD_NORM,
    lr: float = LR,
) -> DPOTrainer:
    config = TrainingConfig.toy_mode()
    config.model.policy_model_id = "tiny_lm"
    config.model.dtype = "float32"
    config.optimization.learning_rate = lr
    config.optimization.weight_decay = weight_decay
    config.optimization.max_grad_norm = max_grad_norm
    config.alignment.dpo_beta = BETA
    config.dataset.max_seq_length = 64
    return DPOTrainer(config, policy, reference, tokenizer)


def _adamw(
    policy: torch.nn.Module,
    *,
    eps: float = EPS,
    weight_decay: float = WEIGHT_DECAY,
    lr: float = LR,
) -> AdamW:
    return AdamW(
        policy.parameters(),
        lr=lr,
        betas=BETAS,
        eps=eps,
        weight_decay=weight_decay,
    )


def _dpo_config(
    output_dir: str,
    *,
    max_grad_norm: float = MAX_GRAD_NORM,
    lr: float = LR,
    per_device_train_batch_size: int = BATCH,
    gradient_accumulation_steps: int = 1,
    max_steps: int = STEPS,
) -> DPOConfig:
    return DPOConfig(
        output_dir=output_dir,
        learning_rate=lr,
        weight_decay=WEIGHT_DECAY,
        adam_beta1=BETAS[0],
        adam_beta2=BETAS[1],
        adam_epsilon=EPS,
        optim="adamw_torch",
        max_grad_norm=max_grad_norm,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        lr_scheduler_type="constant",
        warmup_steps=0,
        max_steps=max_steps,
        logging_steps=1,
        logging_strategy="steps",
        log_level="error",
        disable_tqdm=True,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        bf16=False,
        fp16=False,
        use_cpu=True,
        disable_dropout=True,
        loss_type="sigmoid",
        label_smoothing=0.0,
        beta=BETA,
        precompute_ref_log_probs=False,
        gradient_checkpointing=False,
        f_divergence_type="reverse_kl",
        truncation_mode="keep_start",
        max_length=64,
        seed=SEED,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
    )


class _OrderedDPO(TrlDPOTrainer):
    """TRL's default sampler is random. This test walks the rows in order."""

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        return SequentialSampler(dataset)


def _trl_loss(policy: torch.nn.Module, reference: torch.nn.Module, batch: dict) -> torch.Tensor:
    """``_compute_loss`` without ``DPOTrainer.__init__``.

    The real ``train()`` path is level 2. Level 1 only needs the loss
    function plus a matching AdamW step.
    """

    class _Accel:
        device = torch.device("cpu")

        def gather(self, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        def gather_for_metrics(self, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

    trainer = TrlDPOTrainer.__new__(TrlDPOTrainer)
    trainer.model = policy
    trainer.ref_model = reference
    trainer.accelerator = _Accel()
    trainer.ld_alpha = None
    trainer.precompute_ref_logps = False
    trainer.f_divergence_type = "reverse_kl"
    trainer.loss_types = ["sigmoid"]
    trainer.loss_weights = [1.0]
    trainer.beta = BETA
    trainer.use_weighting = False
    trainer.aux_loss_enabled = False
    trainer.label_smoothing = 0.0
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    trainer._total_train_tokens = 0
    trainer._tp_size = 1
    trainer.args = SimpleNamespace(gradient_checkpointing_kwargs=None, discopop_tau=0.05)
    return trainer._compute_loss(policy, batch, return_outputs=False)


def _split(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    half = batch["input_ids"].shape[0] // 2
    return {
        "chosen_ids": batch["input_ids"][:half],
        "chosen_attention_mask": batch["attention_mask"][:half],
        "chosen_completion_mask": batch["completion_mask"][:half],
        "rejected_ids": batch["input_ids"][half:],
        "rejected_attention_mask": batch["attention_mask"][half:],
        "rejected_completion_mask": batch["completion_mask"][half:],
    }


def _sequential_batches(trainer: _OrderedDPO) -> list[dict[str, torch.Tensor]]:
    prepared = trainer.train_dataset
    count = len(prepared)
    collator = trainer.data_collator
    batches = []
    cursor = 0
    while len(batches) < STEPS:
        chunk = [prepared[index] for index in range(cursor, cursor + BATCH)]
        cursor = (cursor + BATCH) % count
        batches.append(collator(chunk))
    return batches


def _prepare(tokenizer, output_dir: str) -> _OrderedDPO:
    policy, reference = _pair()
    return _OrderedDPO(
        model=policy,
        ref_model=reference,
        args=_dpo_config(output_dir),
        train_dataset=Dataset.from_list(_rows()),
        processing_class=tokenizer,
        optimizers=(_adamw(policy), None),
    )


def _loss_gaps(ours: list[float], theirs: list[float]) -> tuple[float, float]:
    absolute = [abs(left - right) for left, right in zip(ours, theirs, strict=True)]
    relative = [
        gap / max(abs(left), abs(right), 1e-12)
        for gap, left, right in zip(absolute, ours, theirs, strict=True)
    ]
    return max(absolute), max(relative)


def _weight_gap(left: torch.nn.Module, right: torch.nn.Module) -> float:
    gap = 0.0
    for ours, theirs in zip(left.parameters(), right.parameters(), strict=True):
        gap = max(gap, (ours.detach() - theirs.detach()).abs().max().item())
    return gap


def _clone_weights(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in module.named_parameters()}


def _weight_movement(initial: dict[str, torch.Tensor], module: torch.nn.Module) -> float:
    gap = 0.0
    for name, param in module.named_parameters():
        gap = max(gap, (param.detach() - initial[name]).abs().max().item())
    return gap


def _our_step(trainer: DPOTrainer, batch: dict[str, torch.Tensor]) -> float:
    parts = _split(batch)
    metrics = trainer.train_token_step(
        parts["chosen_ids"],
        parts["chosen_attention_mask"],
        parts["chosen_completion_mask"],
        parts["rejected_ids"],
        parts["rejected_attention_mask"],
        parts["rejected_completion_mask"],
    )
    return metrics.dpo_loss


def _level1(
    batches: list[dict[str, torch.Tensor]],
    tokenizer: object,
    *,
    trl_eps: float = EPS,
    trl_weight_decay: float = WEIGHT_DECAY,
    trl_clip: float = MAX_GRAD_NORM,
    lr: float = LR,
    ours_clip: float = MAX_GRAD_NORM,
) -> SimpleNamespace:
    ours_policy, ours_ref = _pair()
    trl_policy, trl_ref = _pair()
    add_fused_lm_head(trl_policy, outputs=("log_probs", "entropy", "mean_logits", "is_top1"))
    add_fused_lm_head(trl_ref)
    ours = _our_trainer(ours_policy, ours_ref, tokenizer, max_grad_norm=ours_clip, lr=lr)
    optimizer = _adamw(trl_policy, eps=trl_eps, weight_decay=trl_weight_decay, lr=lr)
    ours_init = _clone_weights(ours_policy)
    trl_init = _clone_weights(trl_policy)
    ours_losses: list[float] = []
    trl_losses: list[float] = []
    for batch in batches:
        ours_losses.append(_our_step(ours, batch))
        trl_policy.train()
        loss = _trl_loss(trl_policy, trl_ref, batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trl_policy.parameters(), trl_clip)
        optimizer.step()
        trl_losses.append(float(loss.detach()))
    return SimpleNamespace(
        ours_losses=ours_losses,
        trl_losses=trl_losses,
        ours_policy=ours_policy,
        trl_policy=trl_policy,
        ours_optimizer=ours.optimizer,
        trl_optimizer=optimizer,
        ours_clip=ours.config.optimization.max_grad_norm,
        trl_clip=trl_clip,
        ours_move=_weight_movement(ours_init, ours_policy),
        trl_move=_weight_movement(trl_init, trl_policy),
        ours_ref=ours_ref,
        trl_ref=trl_ref,
        trainer=None,
        held=None,
    )


def _level2(
    tokenizer: object,
    output_dir: str,
    *,
    trl_eps: float = EPS,
    trl_weight_decay: float = WEIGHT_DECAY,
    trl_clip: float = MAX_GRAD_NORM,
    lr: float = LR,
    ours_clip: float = MAX_GRAD_NORM,
) -> SimpleNamespace:
    """``DPOTrainer.train()`` on the ordered sampler.

    The returned policy is ``trainer.model`` after ``train()`` returns.
    ``DPOConfig.learning_rate`` matches the AdamW learning rate. The
    scheduler would otherwise overwrite it.
    """

    ours_policy, ours_ref = _pair()
    trl_policy, trl_ref = _pair()
    ours = _our_trainer(ours_policy, ours_ref, tokenizer, max_grad_norm=ours_clip, lr=lr)
    trainer = _OrderedDPO(
        model=trl_policy,
        ref_model=trl_ref,
        args=_dpo_config(output_dir, max_grad_norm=trl_clip, lr=lr),
        train_dataset=Dataset.from_list(_rows()),
        processing_class=tokenizer,
        optimizers=(_adamw(trl_policy, eps=trl_eps, weight_decay=trl_weight_decay, lr=lr), None),
    )
    ours_init = _clone_weights(ours_policy)
    trl_init = _clone_weights(trainer.model)
    ours_losses = [_our_step(ours, batch) for batch in _sequential_batches(trainer)]
    held = trainer.model
    trainer.train()
    logged = [row["loss"] for row in trainer.state.log_history if "loss" in row]
    return SimpleNamespace(
        ours_losses=ours_losses,
        trl_losses=logged,
        ours_policy=ours_policy,
        trl_policy=trainer.model,
        ours_optimizer=ours.optimizer,
        trl_optimizer=trainer.optimizer,
        ours_clip=ours.config.optimization.max_grad_norm,
        trl_clip=trainer.args.max_grad_norm,
        ours_move=_weight_movement(ours_init, ours_policy),
        trl_move=_weight_movement(trl_init, trainer.model),
        ours_ref=ours_ref,
        trl_ref=trl_ref,
        trainer=trainer,
        held=held,
    )


def test_trl_pin() -> None:
    import transformers
    import trl

    assert trl.__version__ == "1.17.1"
    assert transformers.__version__ == "5.22.0"


def test_config_fields_are_the_ones_this_release_stores(tmp_path) -> None:
    args = _dpo_config(str(tmp_path))
    assert args.loss_type == ["sigmoid"]
    assert args.label_smoothing == 0.0
    assert args.beta == BETA
    assert args.f_divergence_type == "reverse_kl"
    assert args.disable_dropout is True
    assert args.precompute_ref_log_probs is False
    assert args.gradient_checkpointing is False
    assert args.max_length == 64
    assert args.truncation_mode == "keep_start"
    assert args.learning_rate == LR
    assert args.weight_decay == WEIGHT_DECAY
    assert args.adam_beta1 == BETAS[0]
    assert args.adam_beta2 == BETAS[1]
    assert args.adam_epsilon == EPS
    assert args.optim == "adamw_torch"
    assert args.max_grad_norm == MAX_GRAD_NORM
    assert args.per_device_train_batch_size == BATCH
    assert args.gradient_accumulation_steps == 1
    assert args.lr_scheduler_type == "constant"
    assert args.warmup_steps == 0
    assert args.max_steps == STEPS
    assert args.logging_steps == 1
    assert args.bf16 is False
    assert args.fp16 is False
    assert args.use_cpu is True
    assert args.train_sampling_strategy == "random"


def test_local_rows_have_unequal_completion_lengths(tmp_path) -> None:
    tokenizer = tiny_tokenizer()
    assert tokenizer.chat_template
    trainer = _prepare(tokenizer, str(tmp_path))
    assert isinstance(trainer._get_train_sampler(), SequentialSampler)
    lengths = [
        (
            len(trainer.train_dataset[index]["chosen_ids"]),
            len(trainer.train_dataset[index]["rejected_ids"]),
        )
        for index in range(len(trainer.train_dataset))
    ]
    assert lengths
    assert any(chosen != rejected for chosen, rejected in lengths)
    batch = _sequential_batches(trainer)[0]
    half = batch["completion_mask"].shape[0] // 2
    chosen_counts = batch["completion_mask"][:half].sum(dim=1)
    rejected_counts = batch["completion_mask"][half:].sum(dim=1)
    assert not torch.equal(chosen_counts, rejected_counts)


def _assert_trajectory(
    ours: list[float],
    theirs: list[float],
    left: torch.nn.Module,
    right: torch.nn.Module,
) -> None:
    assert len(ours) == STEPS
    assert len(theirs) == STEPS
    assert ours[0] == pytest.approx(math.log(2), abs=LOSS_ATOL)
    assert theirs[0] == pytest.approx(math.log(2), abs=LOSS_ATOL)
    absolute, relative = _loss_gaps(ours, theirs)
    assert absolute <= LOSS_ATOL
    assert relative <= REL_ATOL
    assert _weight_gap(left, right) <= WEIGHT_ATOL
    half = STEPS // 2
    first, _ = _loss_gaps(ours[:half], theirs[:half])
    second, _ = _loss_gaps(ours[half:], theirs[half:])
    assert first <= LOSS_ATOL
    assert second <= LOSS_ATOL


def _assert_matched_hyperparameters(run: SimpleNamespace) -> None:
    """Lock the optimizer fields the weight-decay loss gap does not catch.

    Setting TRL ``weight_decay`` to 0 leaves the scalar-loss gap under
    1e-6. These fields are the matched run's, read from ``param_groups``.
    """

    for optimizer in (run.ours_optimizer, run.trl_optimizer):
        assert len(optimizer.param_groups) == 1
        group = optimizer.param_groups[0]
        assert group["lr"] == LR
        assert group["betas"] == BETAS
        assert group["eps"] == EPS
        assert group["weight_decay"] == WEIGHT_DECAY
    assert run.ours_clip == MAX_GRAD_NORM
    assert run.trl_clip == MAX_GRAD_NORM


def _assert_run_moves(run: SimpleNamespace) -> None:
    assert abs(run.ours_losses[STEPS - 1] - run.ours_losses[0]) > LOSS_ATOL
    assert abs(run.trl_losses[STEPS - 1] - run.trl_losses[0]) > LOSS_ATOL
    assert run.ours_move > 100 * WEIGHT_ATOL
    assert run.trl_move > 100 * WEIGHT_ATOL


def test_level1_and_level2_stay_inside_the_measured_margin(tmp_path) -> None:
    tokenizer = tiny_tokenizer()
    holder = _prepare(tokenizer, str(tmp_path / "hold"))
    level1 = _level1(_sequential_batches(holder), tokenizer)
    _assert_trajectory(level1.ours_losses, level1.trl_losses, level1.ours_policy, level1.trl_policy)
    _assert_matched_hyperparameters(level1)
    _assert_run_moves(level1)

    level2 = _level2(tokenizer, str(tmp_path / "train"))
    assert level2.trainer.model is level2.held
    assert level2.trl_policy is level2.trainer.model
    assert level2.trainer.state.global_step == STEPS
    logged = [row["loss"] for row in level2.trainer.state.log_history if "loss" in row]
    assert logged == level2.trl_losses
    assert len(logged) == STEPS
    assert sum("train_loss" in row for row in level2.trainer.state.log_history) == 1
    assert level2.trainer.loss_is_scaled_for_ga is False
    assert level2.trainer.args.gradient_accumulation_steps == 1
    assert level2.trainer.accelerator.gradient_accumulation_steps == 1
    rates = [row["learning_rate"] for row in level2.trainer.state.log_history if "loss" in row]
    assert rates
    assert all(rate == LR for rate in rates)
    assert "loss" in level2.trainer.state.log_history[0]
    _assert_trajectory(level2.ours_losses, level2.trl_losses, level2.ours_policy, level2.trl_policy)
    _assert_matched_hyperparameters(level2)
    _assert_run_moves(level2)
    assert level1.ours_losses == level2.ours_losses
    assert level1.trl_losses == level2.trl_losses
    assert _weight_gap(level1.ours_policy, level2.ours_policy) == 0.0
    assert _weight_gap(level1.trl_policy, level2.trl_policy) == 0.0
    assert all(not parameter.requires_grad for parameter in level2.trl_ref.parameters())
    assert all(not parameter.requires_grad for parameter in level2.ours_ref.parameters())


def _diverged(tmp_path, level: str, **kwargs: float) -> SimpleNamespace:
    tokenizer = tiny_tokenizer()
    if level == "level1":
        holder = _prepare(tokenizer, str(tmp_path))
        return _level1(_sequential_batches(holder), tokenizer, **kwargs)
    if level == "level2":
        return _level2(tokenizer, str(tmp_path), **kwargs)
    raise AssertionError(level)


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_a_different_adam_eps_exceeds_the_margin(tmp_path, level: str) -> None:
    run = _diverged(tmp_path, level, trl_eps=1e-4)
    assert abs(run.ours_losses[0] - run.trl_losses[0]) <= LOSS_ATOL
    absolute, _relative = _loss_gaps(run.ours_losses, run.trl_losses)
    assert absolute > LOSS_ATOL
    assert _weight_gap(run.ours_policy, run.trl_policy) > WEIGHT_ATOL
    assert run.trl_optimizer.param_groups[0]["eps"] == 1e-4
    assert run.ours_optimizer.param_groups[0]["eps"] == EPS


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_weight_decay_zero_stays_under_the_loss_margin(tmp_path, level: str) -> None:
    """The loss gap stays under 1e-6. The weight gap does not.

    ``test_level1_and_level2_stay_inside_the_measured_margin`` asserts the
    matched ``param_groups`` and the clip, because this loss gap does not.
    """

    run = _diverged(tmp_path, level, trl_weight_decay=0.0)
    assert abs(run.ours_losses[0] - run.trl_losses[0]) <= LOSS_ATOL
    absolute, _relative = _loss_gaps(run.ours_losses, run.trl_losses)
    assert absolute <= LOSS_ATOL
    assert _weight_gap(run.ours_policy, run.trl_policy) > WEIGHT_ATOL
    ours = run.ours_optimizer.param_groups[0]
    trl = run.trl_optimizer.param_groups[0]
    assert trl["weight_decay"] == 0.0
    assert ours["weight_decay"] == WEIGHT_DECAY
    assert ours["lr"] == trl["lr"] == LR
    assert ours["betas"] == trl["betas"] == BETAS
    assert ours["eps"] == trl["eps"] == EPS
    assert run.ours_clip == run.trl_clip == MAX_GRAD_NORM


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_a_tighter_max_grad_norm_exceeds_the_margin(tmp_path, level: str) -> None:
    run = _diverged(tmp_path, level, trl_clip=1e-3)
    assert abs(run.ours_losses[0] - run.trl_losses[0]) <= LOSS_ATOL
    absolute, _relative = _loss_gaps(run.ours_losses, run.trl_losses)
    assert absolute > LOSS_ATOL
    assert _weight_gap(run.ours_policy, run.trl_policy) > WEIGHT_ATOL
    assert run.trl_clip == 1e-3
    assert run.ours_clip == MAX_GRAD_NORM


def _first_batch_grad_norm(tokenizer: object, batch: dict[str, torch.Tensor]) -> float:
    """L2 norm of the full-batch gradient, before clipping and before the step."""
    policy, reference = _pair()
    trainer = _our_trainer(policy, reference, tokenizer)
    parts = _split(batch)
    trainer.accumulate_micro_batch_gradients(
        parts["chosen_ids"],
        parts["chosen_attention_mask"],
        parts["chosen_completion_mask"],
        parts["rejected_ids"],
        parts["rejected_attention_mask"],
        parts["rejected_completion_mask"],
        [BATCH],
    )
    grads = [
        param.grad.detach().reshape(-1) for param in policy.parameters() if param.grad is not None
    ]
    assert grads
    return float(torch.cat(grads).norm().item())


def test_binding_clip_matches_on_both_sides(tmp_path) -> None:
    """Both sides use a clip below the measured norm of the first batch.

    ``max_grad_norm`` 1.0 does not bind on that batch: the measured norm
    is smaller. Half of the measured norm does bind, and the weights then
    differ from the 1.0 run. ``_assert_matched_hyperparameters`` requires
    the clip to be 1.0, so this test checks the learning rate and the
    clip itself.
    """

    tokenizer = tiny_tokenizer()
    holder = _prepare(tokenizer, str(tmp_path / "hold"))
    batches = _sequential_batches(holder)
    measured = _first_batch_grad_norm(tokenizer, batches[0])
    clip = measured / 2
    assert measured < MAX_GRAD_NORM
    assert 0 < clip < measured

    tight = _level1(batches, tokenizer, trl_clip=clip, ours_clip=clip)
    _assert_trajectory(tight.ours_losses, tight.trl_losses, tight.ours_policy, tight.trl_policy)
    assert tight.ours_clip == clip
    assert tight.trl_clip == clip
    assert tight.ours_optimizer.param_groups[0]["lr"] == LR
    assert tight.trl_optimizer.param_groups[0]["lr"] == LR
    loose = _level1(batches, tokenizer)
    assert _weight_gap(tight.ours_policy, loose.ours_policy) > WEIGHT_ATOL
    assert _weight_gap(tight.trl_policy, loose.trl_policy) > WEIGHT_ATOL

    trained = _level2(tokenizer, str(tmp_path / "train"), trl_clip=clip, ours_clip=clip)
    assert trained.trainer.state.global_step == STEPS
    _assert_trajectory(
        trained.ours_losses, trained.trl_losses, trained.ours_policy, trained.trl_policy
    )
    assert trained.ours_clip == clip
    assert trained.trl_clip == clip
    assert _weight_gap(tight.ours_policy, trained.ours_policy) <= WEIGHT_ATOL
    assert _weight_gap(tight.trl_policy, trained.trl_policy) <= WEIGHT_ATOL


def test_higher_learning_rate_matches_and_moves_more(tmp_path) -> None:
    """Learning rate 1e-3 on both sides. The 2e-5 step-31 loss is the baseline.

    At 2e-5, step 0 is 6.93147182464599609375e-01 and step 31 is
    6.83543384075164794922e-01. Those two values are already recorded in
    this file. This test does not pin the 1e-3 losses. Each side's span
    from step 0 has to exceed that 2e-5 movement, and the two sides stay
    inside the 1e-6 margin. ``_assert_matched_hyperparameters`` requires
    learning rate 2e-5, so it is not called.
    """

    higher = 1e-3
    baseline = abs(6.93147182464599609375e-01 - 6.83543384075164794922e-01)
    tokenizer = tiny_tokenizer()
    holder = _prepare(tokenizer, str(tmp_path / "hold"))
    batches = _sequential_batches(holder)
    level1 = _level1(batches, tokenizer, lr=higher)
    assert all(math.isfinite(value) for value in level1.ours_losses)
    assert all(math.isfinite(value) for value in level1.trl_losses)
    _assert_trajectory(level1.ours_losses, level1.trl_losses, level1.ours_policy, level1.trl_policy)
    ours_span = max(abs(value - level1.ours_losses[0]) for value in level1.ours_losses)
    trl_span = max(abs(value - level1.trl_losses[0]) for value in level1.trl_losses)
    assert ours_span > baseline
    assert trl_span > baseline
    assert level1.ours_optimizer.param_groups[0]["lr"] == higher
    assert level1.trl_optimizer.param_groups[0]["lr"] == higher

    level2 = _level2(tokenizer, str(tmp_path / "train"), lr=higher)
    assert level2.trainer.state.global_step == STEPS
    assert all(math.isfinite(value) for value in level2.trl_losses)
    _assert_trajectory(level2.ours_losses, level2.trl_losses, level2.ours_policy, level2.trl_policy)
    assert level2.ours_optimizer.param_groups[0]["lr"] == higher
    assert level2.trl_optimizer.param_groups[0]["lr"] == higher
    rates = [row["learning_rate"] for row in level2.trainer.state.log_history if "loss" in row]
    assert rates
    assert all(rate == higher for rate in rates)
