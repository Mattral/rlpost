"""``max_grad_norm`` is the clip threshold. ``0`` skips clipping.

``torch.nn.utils.clip_grad_norm_`` with max norm ``0`` multiplies every
gradient by ``0``. The trainers call ``clip_gradients``, which returns
before that call when the threshold is ``0``. A negative threshold is
rejected by ``OptimizationConfig`` and by ``clip_gradients``.

``log_to_wandb`` is the field on ``TrainingConfig``. ``False`` does not
log. ``True`` logs when wandb imported.
"""

from types import SimpleNamespace

import pytest
import torch

from rlpost.config import OptimizationConfig, TrainingConfig
from rlpost.dpo_engine import DPOTrainer
from rlpost.ops import clip_gradients
from rlpost.tiny_lm import TinyCharTokenizer, tiny_causal_lm


def test_max_grad_norm_zero_is_stored_and_a_negative_is_rejected() -> None:
    """0 is a legal threshold. A negative value is not."""
    config = OptimizationConfig(max_grad_norm=0)
    assert config.max_grad_norm == 0.0
    config.max_grad_norm = 0.5
    assert config.max_grad_norm == 0.5

    with pytest.raises(ValueError):
        OptimizationConfig(max_grad_norm=-0.1)
    config = OptimizationConfig()
    with pytest.raises(ValueError):
        config.max_grad_norm = -1.0


def test_clip_gradients_zero_leaves_the_gradient() -> None:
    """0 does not scale the gradient. A positive threshold does."""
    weight = torch.nn.Parameter(torch.zeros(3))
    weight.grad = torch.tensor([3.0, 4.0, 0.0])
    original = weight.grad.detach().clone()

    clip_gradients([weight], 0.0)
    assert torch.equal(weight.grad, original)
    assert torch.linalg.vector_norm(weight.grad).item() == pytest.approx(5.0)

    clip_gradients([weight], 1.0)
    assert torch.linalg.vector_norm(weight.grad).item() == pytest.approx(1.0)
    assert not torch.equal(weight.grad, original)


def test_clip_gradients_rejects_a_bool_and_a_negative() -> None:
    weight = torch.nn.Parameter(torch.zeros(1))
    weight.grad = torch.tensor([2.0])
    with pytest.raises(TypeError):
        clip_gradients([weight], True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        clip_gradients([weight], -1.0)
    assert torch.equal(weight.grad, torch.tensor([2.0]))


def _dpo_trainer(max_grad_norm: float, log_to_wandb: bool) -> DPOTrainer:
    config = TrainingConfig.toy_mode()
    config.log_to_wandb = log_to_wandb
    config.optimization.max_grad_norm = max_grad_norm
    config.optimization.learning_rate = 1e-2
    config.dataset.max_seq_length = 32
    policy = tiny_causal_lm(0)
    reference = tiny_causal_lm(1)
    return DPOTrainer(
        config,
        policy_model=policy,
        reference_model=reference,
        tokenizer=TinyCharTokenizer(),
    )


def _one_pair() -> dict[str, str]:
    return {"prompt": "ab", "chosen": "cd", "rejected": "e"}


def test_dpo_step_with_max_grad_norm_zero_does_not_call_clip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The old ``or 1.0`` would clip at 1.0 when the field is 0."""
    calls: list[float] = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(parameters, max_norm, *args, **kwargs):
        calls.append(float(max_norm))
        return real(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    trainer = _dpo_trainer(0.0, log_to_wandb=False)
    trainer.train_step(_one_pair())
    assert calls == []


def test_dpo_step_clips_at_the_configured_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[float] = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(parameters, max_norm, *args, **kwargs):
        calls.append(float(max_norm))
        return real(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    trainer = _dpo_trainer(0.5, log_to_wandb=False)
    trainer.train_step(_one_pair())
    assert calls == [0.5]


def test_log_to_wandb_false_does_not_log(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(
        "rlpost.dpo_engine.wandb",
        SimpleNamespace(log=lambda row: calls.append(row)),
    )
    trainer = _dpo_trainer(1.0, log_to_wandb=False)
    trainer.train_step(_one_pair())
    assert calls == []


def test_log_to_wandb_true_logs_the_dpo_step(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(
        "rlpost.dpo_engine.wandb",
        SimpleNamespace(log=lambda row: calls.append(dict(row))),
    )
    trainer = _dpo_trainer(1.0, log_to_wandb=True)
    trainer.train_step(_one_pair())
    assert len(calls) == 1
    assert set(calls[0]) == {
        "dpo/loss",
        "dpo/policy_diff_mean",
        "dpo/margin_mean",
        "dpo/accuracy",
        "dpo/global_step",
    }
    assert calls[0]["dpo/global_step"] == 1


def test_dpo_optimizer_keeps_weight_decay_zero() -> None:
    """AdamW's own default is 0.01. The config field is what the trainer uses."""
    config = TrainingConfig.toy_mode()
    config.log_to_wandb = False
    config.optimization.weight_decay = 0.0
    trainer = DPOTrainer(
        config,
        policy_model=tiny_causal_lm(0),
        reference_model=tiny_causal_lm(1),
        tokenizer=TinyCharTokenizer(),
    )
    assert trainer.optimizer.param_groups[0]["weight_decay"] == 0.0
