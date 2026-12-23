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

Changing AdamW ``eps`` from 1e-8 to 1e-4 on the TRL side of level 1 leaves
step 0 unchanged. The loss gap then reaches 6.12318515777587890625e-04
and the parameter gap reaches 6.75992108881473541260e-04. That loss gap
is larger in the second half of the run than in the first. Setting
``weight_decay`` to 0 instead of 0.01 moved the scalar loss by
3.5762786865234375e-07, which stays under 1e-6, so the failure check
uses ``eps``.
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
) -> DPOTrainer:
    config = TrainingConfig.toy_mode()
    config.model.policy_model_id = "tiny_lm"
    config.model.dtype = "float32"
    config.optimization.learning_rate = LR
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
) -> AdamW:
    return AdamW(
        policy.parameters(),
        lr=LR,
        betas=BETAS,
        eps=eps,
        weight_decay=weight_decay,
    )


def _dpo_config(output_dir: str) -> DPOConfig:
    return DPOConfig(
        output_dir=output_dir,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        adam_beta1=BETAS[0],
        adam_beta2=BETAS[1],
        adam_epsilon=EPS,
        optim="adamw_torch",
        max_grad_norm=MAX_GRAD_NORM,
        per_device_train_batch_size=BATCH,
        gradient_accumulation_steps=1,
        lr_scheduler_type="constant",
        warmup_steps=0,
        max_steps=STEPS,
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


def _level1(
    batches: list[dict[str, torch.Tensor]],
    tokenizer: object,
    *,
    trl_eps: float = EPS,
) -> tuple[list[float], list[float], torch.nn.Module, torch.nn.Module]:
    ours_policy, ours_ref = _pair()
    trl_policy, trl_ref = _pair()
    add_fused_lm_head(trl_policy, outputs=("log_probs", "entropy", "mean_logits", "is_top1"))
    add_fused_lm_head(trl_ref)
    ours = _our_trainer(ours_policy, ours_ref, tokenizer)
    optimizer = _adamw(trl_policy, eps=trl_eps)
    ours_losses: list[float] = []
    trl_losses: list[float] = []
    for batch in batches:
        parts = _split(batch)
        metrics = ours.train_token_step(
            parts["chosen_ids"],
            parts["chosen_attention_mask"],
            parts["chosen_completion_mask"],
            parts["rejected_ids"],
            parts["rejected_attention_mask"],
            parts["rejected_completion_mask"],
        )
        ours_losses.append(metrics.dpo_loss)
        trl_policy.train()
        loss = _trl_loss(trl_policy, trl_ref, batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trl_policy.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        trl_losses.append(float(loss.detach()))
    return ours_losses, trl_losses, ours_policy, trl_policy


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


def test_level1_and_level2_stay_inside_the_measured_margin(tmp_path) -> None:
    tokenizer = tiny_tokenizer()
    holder = _prepare(tokenizer, str(tmp_path / "hold"))
    batches = _sequential_batches(holder)
    ours, theirs, left, right = _level1(batches, tokenizer)
    _assert_trajectory(ours, theirs, left, right)
    assert holder.optimizer.defaults["lr"] == LR
    assert holder.optimizer.defaults["betas"] == BETAS
    assert holder.optimizer.defaults["eps"] == EPS
    assert holder.optimizer.defaults["weight_decay"] == WEIGHT_DECAY
    assert len(holder.optimizer.param_groups) == 1

    ours_policy, ours_ref = _pair()
    trl_policy, trl_ref = _pair()
    trainer = _OrderedDPO(
        model=trl_policy,
        ref_model=trl_ref,
        args=_dpo_config(str(tmp_path / "train")),
        train_dataset=Dataset.from_list(_rows()),
        processing_class=tokenizer,
        optimizers=(_adamw(trl_policy), None),
    )
    ours_loop = _our_trainer(ours_policy, ours_ref, tokenizer)
    assert ours_loop.optimizer.defaults["betas"] == BETAS
    assert ours_loop.optimizer.defaults["eps"] == EPS
    assert len(ours_loop.optimizer.param_groups) == 1
    ours_losses = []
    for batch in _sequential_batches(trainer):
        parts = _split(batch)
        metrics = ours_loop.train_token_step(
            parts["chosen_ids"],
            parts["chosen_attention_mask"],
            parts["chosen_completion_mask"],
            parts["rejected_ids"],
            parts["rejected_attention_mask"],
            parts["rejected_completion_mask"],
        )
        ours_losses.append(metrics.dpo_loss)
    trainer.train()
    logged = [row["loss"] for row in trainer.state.log_history if "loss" in row]
    rates = [row["learning_rate"] for row in trainer.state.log_history if "loss" in row]
    assert rates
    assert all(rate == LR for rate in rates)
    assert "loss" in trainer.state.log_history[0]
    _assert_trajectory(ours_losses, logged, ours_policy, trainer.model)
    assert all(not parameter.requires_grad for parameter in trl_ref.parameters())
    assert all(not parameter.requires_grad for parameter in ours_ref.parameters())


def test_a_different_adam_eps_exceeds_the_margin(tmp_path) -> None:
    tokenizer = tiny_tokenizer()
    holder = _prepare(tokenizer, str(tmp_path))
    ours, theirs, left, right = _level1(_sequential_batches(holder), tokenizer, trl_eps=1e-4)
    assert abs(ours[0] - theirs[0]) <= LOSS_ATOL
    absolute, _ = _loss_gaps(ours, theirs)
    assert absolute > LOSS_ATOL
    assert _weight_gap(left, right) > WEIGHT_ATOL
