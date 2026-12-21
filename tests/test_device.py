"""Place SFT, reward, and DPO batches on the module device.

``--device`` defaults to ``cpu``. ``cuda`` is refused when
``torch.cuda.is_available()`` is false, including under a monkeypatch, so
this file's default tests never start a CUDA run. Tests marked ``gpu`` are
left out by the default pytest command.
"""

from __future__ import annotations

import inspect
import math
import re
from pathlib import Path

import pytest
import torch
import typer
from torch import nn
from torch.optim import AdamW

import rlpost.dpo_engine as dpo_engine
import rlpost.repro as repro
import rlpost.reward_engine as reward_engine
import rlpost.sft_engine as sft_engine
from rlpost.batching import string_completions, string_pairs
from rlpost.cli import _check_device, run_dpo, run_ppo, train_reward, train_sft
from rlpost.device import (
    align_optimizer_state,
    module_device,
    resolve_device,
    tensor_to_device,
    tensors_to_device,
)
from rlpost.dpo_engine import TINY_DPO_PAIRS, DPOTrainer, run_dpo_training, tiny_dpo_config
from rlpost.provenance import TINY_SOURCE
from rlpost.repro import frozen_reference_copy, load_checkpoint
from rlpost.reward_engine import TINY_REWARD_PAIRS, run_reward_training, tiny_reward_config
from rlpost.sft_engine import TINY_SFT_ROWS, run_sft_training, tiny_sft_config
from rlpost.tiny_lm import TinyCharTokenizer, tiny_causal_lm, tiny_reward_model


def test_cpu_and_meta_destinations_do_not_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse_pin(self: torch.Tensor) -> torch.Tensor:
        raise AssertionError("pin_memory")

    monkeypatch.setattr(torch.Tensor, "pin_memory", refuse_pin)
    cpu = torch.zeros(2)
    assert tensor_to_device(cpu, torch.device("cpu")) is cpu
    meta = tensor_to_device(cpu, torch.device("meta"))
    assert meta.device.type == "meta"
    batch = tensors_to_device(
        {"ids": torch.zeros(2, dtype=torch.long), "label": "keep"},
        torch.device("meta"),
    )
    assert isinstance(batch["ids"], torch.Tensor)
    assert batch["ids"].device.type == "meta"
    assert batch["label"] == "keep"


def test_resolve_device_rejects_cuda_when_it_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")
    assert resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="cpu or cuda"):
        resolve_device("mps")


def test_check_device_rejects_other_names() -> None:
    with pytest.raises(typer.BadParameter, match="cpu or cuda"):
        _check_device("mps")


def test_run_ppo_has_no_device_flag() -> None:
    assert "device" not in inspect.signature(run_ppo).parameters
    for command in (train_sft, train_reward, run_dpo):
        default = inspect.signature(command).parameters["device"].default
        assert default.default == "cpu"


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Rich text without colour codes or line breaks."""
    return " ".join(_ANSI.sub("", text).split())


def _refuse_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _tiny_call(output_dir: Path, device: str) -> dict[str, object]:
    """Arguments for one in-process ``--tiny`` call.

    A Typer command called as a function does not fill omitted options.
    Those parameters stay ``OptionInfo`` objects, so every flag is set here.
    """
    return {
        "output_dir": str(output_dir),
        "tiny": True,
        "model": None,
        "dataset": None,
        "config": None,
        "steps": 1,
        "batch_size": None,
        "seed": None,
        "checkpoint": None,
        "resume": False,
        "device": device,
        "verbose": False,
    }


def test_train_sft_cuda_without_cuda_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _refuse_cuda(monkeypatch)
    with pytest.raises(typer.Exit) as caught:
        train_sft(**_tiny_call(tmp_path, "cuda"))
    assert caught.value.exit_code == 1
    captured = capsys.readouterr()
    text = _plain(captured.out + captured.err)
    assert "CUDA was requested" in text
    assert "torch.cuda.is_available() is false" in text
    assert not (tmp_path / "run.json").exists()


def test_train_reward_cuda_without_cuda_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse_cuda(monkeypatch)
    with pytest.raises(typer.Exit) as caught:
        train_reward(**_tiny_call(tmp_path, "cuda"))
    assert caught.value.exit_code == 1


def test_run_dpo_cuda_without_cuda_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_cuda(monkeypatch)
    with pytest.raises(typer.Exit) as caught:
        run_dpo(**_tiny_call(tmp_path, "cuda"))
    assert caught.value.exit_code == 1


def test_train_sft_rejects_an_unknown_device(tmp_path: Path) -> None:
    with pytest.raises(typer.BadParameter, match="cpu or cuda"):
        train_sft(**_tiny_call(tmp_path, "mps"))


def _record_module_to(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    seen: list[object] = []
    real = nn.Module.to

    def spy(self: nn.Module, *args: object, **kwargs: object) -> nn.Module:
        if args:
            seen.append(args[0])
        elif "device" in kwargs:
            seen.append(kwargs["device"])
        return real(self, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "to", spy)
    return seen


def test_commands_place_the_module_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _record_module_to(monkeypatch)
    train_sft(**_tiny_call(tmp_path / "sft", "cpu"))
    train_reward(**_tiny_call(tmp_path / "reward", "cpu"))
    run_dpo(**_tiny_call(tmp_path / "dpo", "cpu"))
    assert seen.count(torch.device("cpu")) >= 4


class _MetaRecorder(nn.Module):
    """One meta parameter. Forward records the batch device and stops.

    Meta needs no CUDA and holds no data. The collator still builds CPU
    tensors. A loop that forwards those tensors unchanged records ``cpu``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.empty(1, device="meta"))
        self.seen: list[str] = []

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> None:
        del attention_mask
        self.seen.append(input_ids.device.type)
        raise RuntimeError("batch device recorded")


def test_sft_forwards_the_batch_on_the_parameter_device(tmp_path: Path) -> None:
    """The SFT loop forwards the collator batch on the parameter device.

    On main the loop passes the CPU batch straight to the model, so the
    recorded device is ``cpu`` and this assertion fails.
    """
    model = _MetaRecorder()
    config = tiny_sft_config(
        output_dir=str(tmp_path),
        seed=7,
        batch_size=2,
        checkpoint_path=None,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    collate = string_completions(
        TinyCharTokenizer(),
        max_length=config.dataset.max_seq_length,
        pad_token_id=TinyCharTokenizer.pad_token_id,
    )
    with pytest.raises(RuntimeError, match="batch device recorded"):
        run_sft_training(
            model,
            optimizer,
            config,
            1,
            TINY_SFT_ROWS,
            collate,
            eval_rows=TINY_SFT_ROWS,
            source=TINY_SOURCE,
        )
    assert model.seen
    assert model.seen == ["meta"]


def test_sft_moves_batches_onto_the_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[torch.device] = []
    real = sft_engine.tensors_to_device

    def spy(batch: object, device: torch.device) -> object:
        seen.append(device)
        return real(batch, device)

    monkeypatch.setattr(sft_engine, "tensors_to_device", spy)
    config = tiny_sft_config(
        output_dir=str(tmp_path),
        seed=7,
        batch_size=2,
        checkpoint_path=None,
    )
    model = tiny_causal_lm(7)
    optimizer = AdamW(
        model.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    collate = string_completions(
        TinyCharTokenizer(),
        max_length=config.dataset.max_seq_length,
        pad_token_id=TinyCharTokenizer.pad_token_id,
    )
    result = run_sft_training(
        model,
        optimizer,
        config,
        1,
        TINY_SFT_ROWS,
        collate,
        eval_rows=TINY_SFT_ROWS,
        source=TINY_SOURCE,
    )
    assert seen
    assert all(device == module_device(model) for device in seen)
    assert math.isfinite(result.losses[-1])


def test_reward_moves_batches_onto_the_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[torch.device] = []
    real = reward_engine.tensors_to_device

    def spy(batch: object, device: torch.device) -> object:
        seen.append(device)
        return real(batch, device)

    monkeypatch.setattr(reward_engine, "tensors_to_device", spy)
    config = tiny_reward_config(
        output_dir=str(tmp_path),
        seed=7,
        batch_size=2,
        checkpoint_path=None,
    )
    model = tiny_reward_model(7)
    optimizer = AdamW(
        model.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    collate = string_pairs(
        TinyCharTokenizer(),
        max_length=config.dataset.max_seq_length,
        pad_token_id=TinyCharTokenizer.pad_token_id,
    )
    result = run_reward_training(
        model,
        optimizer,
        config,
        1,
        TINY_REWARD_PAIRS,
        collate,
        eval_rows=TINY_REWARD_PAIRS,
        source=TINY_SOURCE,
    )
    assert seen
    assert all(device == module_device(model) for device in seen)
    assert math.isfinite(result.losses[-1])


def test_dpo_moves_the_six_tensors_onto_the_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[torch.device] = []
    real = dpo_engine.tensor_to_device

    def spy(value: torch.Tensor, device: torch.device) -> torch.Tensor:
        seen.append(device)
        return real(value, device)

    monkeypatch.setattr(dpo_engine, "tensor_to_device", spy)
    config = tiny_dpo_config(
        output_dir=str(tmp_path),
        seed=7,
        batch_size=2,
        checkpoint_path=None,
    )
    policy = tiny_causal_lm(7)
    reference = frozen_reference_copy(policy)
    trainer = DPOTrainer(config, policy, reference, TinyCharTokenizer())
    collate = string_pairs(
        TinyCharTokenizer(),
        max_length=config.dataset.max_seq_length,
        pad_token_id=TinyCharTokenizer.pad_token_id,
    )
    result = run_dpo_training(
        trainer,
        1,
        TINY_DPO_PAIRS,
        collate,
        source=TINY_SOURCE,
    )
    assert len(seen) == 6
    assert all(device == module_device(trainer.policy_model) for device in seen)
    assert math.isfinite(result.losses[-1])


def test_dpo_rejects_a_reference_on_another_device() -> None:
    policy = tiny_causal_lm(0)
    reference = frozen_reference_copy(policy).to("meta")
    config = tiny_dpo_config(
        output_dir="unused",
        seed=0,
        batch_size=1,
        checkpoint_path=None,
    )
    trainer = DPOTrainer(config, policy, reference, TinyCharTokenizer())
    ids = torch.zeros(1, 4, dtype=torch.long)
    mask = torch.ones(1, 4, dtype=torch.long)
    with pytest.raises(RuntimeError, match="reference parameters"):
        trainer.train_token_step(ids, mask, mask, ids, mask, mask)


def test_align_moves_moments_and_leaves_the_step_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    param = nn.Parameter(torch.zeros(4))
    optimizer = AdamW([param], lr=0.1)
    param.grad = torch.ones_like(param)
    optimizer.step()
    state = optimizer.state[param]
    state["exp_avg"] = torch.ones(4, device="meta")
    state["exp_avg_sq"] = torch.ones(4, device="meta")
    state["step"] = torch.zeros((), dtype=torch.int64, device="meta")
    real_to = torch.Tensor.to

    def to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if self.device.type == "meta":
            dest = args[0] if args else kwargs["device"]
            return torch.ones(self.shape, dtype=self.dtype, device=dest)
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    align_optimizer_state(optimizer)
    assert state["exp_avg"].device == param.device
    assert state["exp_avg_sq"].device == param.device
    assert torch.equal(state["exp_avg"], torch.ones(4))
    assert state["step"].device.type == "meta"
    kept = state["exp_avg"]
    align_optimizer_state(optimizer)
    assert state["exp_avg"] is kept


def test_load_checkpoint_aligns_optimizer_moments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tiny_sft_config(
        output_dir=str(tmp_path),
        seed=7,
        batch_size=2,
        checkpoint_path=str(tmp_path / "ckpt.pt"),
    )
    model = tiny_causal_lm(7)
    optimizer = AdamW(
        model.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    collate = string_completions(
        TinyCharTokenizer(),
        max_length=config.dataset.max_seq_length,
        pad_token_id=TinyCharTokenizer.pad_token_id,
    )
    run_sft_training(
        model,
        optimizer,
        config,
        1,
        TINY_SFT_ROWS,
        collate,
        eval_rows=TINY_SFT_ROWS,
        source=TINY_SOURCE,
    )
    calls: list[AdamW] = []
    real = repro.align_optimizer_state

    def spy(opt: AdamW) -> None:
        calls.append(opt)
        real(opt)

    monkeypatch.setattr(repro, "align_optimizer_state", spy)
    restored = tiny_causal_lm(1)
    restored_opt = AdamW(
        restored.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    load_checkpoint(
        config.checkpoint_path,
        models={"policy": restored},
        optimizer=restored_opt,
        config=config,
    )
    assert calls == [restored_opt]
    for param in restored_opt.param_groups[0]["params"]:
        moment = restored_opt.state[param]["exp_avg"]
        assert moment.device == param.device
        assert moment.dim() > 0


def _weights(module: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _assert_same_weights(module: nn.Module, saved: dict[str, torch.Tensor]) -> None:
    got = _weights(module)
    assert got.keys() == saved.keys()
    for key, value in saved.items():
        assert torch.equal(got[key], value)


def _assert_moments_on_parameters(optimizer: AdamW) -> None:
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state[param]
            assert state["exp_avg"].device == param.device
            assert state["exp_avg_sq"].device == param.device


@pytest.mark.gpu
def test_cpu_tensor_is_pinned_on_the_way_to_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    pinned: list[bool] = []
    real = torch.Tensor.pin_memory

    def spy(self: torch.Tensor) -> torch.Tensor:
        pinned.append(self.is_pinned())
        return real(self)

    monkeypatch.setattr(torch.Tensor, "pin_memory", spy)
    value = torch.arange(4, dtype=torch.float32)
    moved = tensor_to_device(value, torch.device("cuda"))
    torch.cuda.synchronize()
    assert pinned == [False]
    assert moved.device.type == "cuda"
    assert torch.equal(moved.cpu(), value)
    assert tensor_to_device(moved, moved.device) is moved


@pytest.mark.gpu
def test_one_sft_step_on_cuda(tmp_path: Path) -> None:
    config = tiny_sft_config(
        output_dir=str(tmp_path),
        seed=7,
        batch_size=2,
        checkpoint_path=None,
    )
    model = tiny_causal_lm(7).to("cuda")
    optimizer = AdamW(
        model.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    collate = string_completions(
        TinyCharTokenizer(),
        max_length=config.dataset.max_seq_length,
        pad_token_id=TinyCharTokenizer.pad_token_id,
    )
    result = run_sft_training(
        model,
        optimizer,
        config,
        1,
        TINY_SFT_ROWS,
        collate,
        eval_rows=TINY_SFT_ROWS,
        source=TINY_SOURCE,
    )
    assert math.isfinite(result.losses[-1])
    assert module_device(model).type == "cuda"


@pytest.mark.gpu
def test_checkpoint_round_trips_cuda_cpu_cuda(tmp_path: Path) -> None:
    config = tiny_sft_config(
        output_dir=str(tmp_path),
        seed=7,
        batch_size=2,
        checkpoint_path=str(tmp_path / "ckpt.pt"),
    )
    model = tiny_causal_lm(7).to("cuda")
    optimizer = AdamW(
        model.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    collate = string_completions(
        TinyCharTokenizer(),
        max_length=config.dataset.max_seq_length,
        pad_token_id=TinyCharTokenizer.pad_token_id,
    )
    run_sft_training(
        model,
        optimizer,
        config,
        1,
        TINY_SFT_ROWS,
        collate,
        eval_rows=TINY_SFT_ROWS,
        source=TINY_SOURCE,
    )
    saved = _weights(model)
    _assert_moments_on_parameters(optimizer)

    cpu_model = tiny_causal_lm(1)
    cpu_opt = AdamW(
        cpu_model.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    load_checkpoint(
        config.checkpoint_path,
        models={"policy": cpu_model},
        optimizer=cpu_opt,
        config=config,
    )
    _assert_same_weights(cpu_model, saved)
    assert module_device(cpu_model).type == "cpu"
    _assert_moments_on_parameters(cpu_opt)

    cuda_model = tiny_causal_lm(1).to("cuda")
    cuda_opt = AdamW(
        cuda_model.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    load_checkpoint(
        config.checkpoint_path,
        models={"policy": cuda_model},
        optimizer=cuda_opt,
        config=config,
    )
    _assert_same_weights(cuda_model, saved)
    assert module_device(cuda_model).type == "cuda"
    _assert_moments_on_parameters(cuda_opt)
