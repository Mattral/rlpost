"""Supervised fine-tuning.

The only training path is ``run_sft_training``. It trains a causal LM
the caller already built, on rows the caller passes with a collator from
``rlpost.batching``. ``train-sft --tiny`` passes fixed prompt and
completion strings. ``train-sft --model --dataset`` passes the HH-RLHF
train slice, and the collator builds the chat-template prompt plus the
chosen completion. The loss is the mean negative log-likelihood of the
completion tokens. Prompt tokens are not targets. Logits at index ``t``
score the token at index ``t + 1``, so the logit on the last prompt
position is kept: it predicts the first completion token.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn import Module
from torch.optim import AdamW

import rlpost.repro as repro
from rlpost.config import TrainingConfig, reject_gradient_accumulation
from rlpost.device import module_device, tensors_to_device
from rlpost.ops import clip_gradients
from rlpost.provenance import run_provenance

Collate = Callable[[Sequence[object]], dict[str, torch.Tensor]]


def completion_nll_sum(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed NLL of the completion tokens, and how many tokens were summed.

    Args:
        logits: ``[B, T, V]``. Index ``t`` scores ``input_ids`` at ``t + 1``.
        input_ids: ``[B, T]``, integer token ids.
        completion_mask: ``[B, T]``. 1 on a completion token, 0 on the
            prompt prefix and on padding.

    Returns:
        ``(sum, count)``. The kept targets are ``completion_mask[:, 1:]``.
        A prompt token is not a target. The logit on the last prompt
        position is kept when it predicts a completion token. ``count``
        can be 0. ``completion_cross_entropy`` rejects that.

    Raises:
        ValueError: The shapes disagree, ``T < 2``, or the ids are not integers.
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must be [B, T, V], got {tuple(logits.shape)}")
    if input_ids.ndim != 2 or completion_mask.ndim != 2:
        raise ValueError(
            "input_ids and completion_mask must be [B, T], got "
            f"{tuple(input_ids.shape)} and {tuple(completion_mask.shape)}"
        )
    if logits.shape[:2] != input_ids.shape or completion_mask.shape != input_ids.shape:
        raise ValueError(
            "logits, input_ids, and completion_mask must share [B, T], got "
            f"{tuple(logits.shape)}, {tuple(input_ids.shape)}, {tuple(completion_mask.shape)}"
        )
    if input_ids.shape[1] < 2:
        raise ValueError(f"T must be at least 2, got {input_ids.shape[1]}")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"input_ids must be int32 or int64, got {input_ids.dtype}")
    shift_logits = logits[:, :-1, :]
    shift_ids = input_ids[:, 1:].to(device=shift_logits.device)
    shift_mask = completion_mask[:, 1:].to(device=shift_logits.device, dtype=shift_logits.dtype)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    gathered = log_probs.gather(-1, shift_ids.unsqueeze(-1)).squeeze(-1)
    return -(gathered * shift_mask).sum(), shift_mask.sum()


def completion_cross_entropy(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean NLL of the completion tokens.

    Args:
        logits: ``[B, T, V]``. Index ``t`` scores ``input_ids`` at ``t + 1``.
        input_ids: ``[B, T]``, integer token ids.
        completion_mask: ``[B, T]``. 1 on a completion token, 0 on the
            prompt prefix and on padding.

    Returns:
        A scalar. ``completion_nll_sum`` divided by its token count.

    Raises:
        ValueError: The shapes disagree, ``T < 2``, the ids are not
            integers, or the shifted mask is empty.
    """
    total, kept = completion_nll_sum(logits, input_ids, completion_mask)
    if int(kept.item()) == 0:
        raise ValueError("completion mask selects no tokens")
    return total / kept


# Fixed strings for ``train-sft --tiny``. Lengths differ so the collator
# right-pads. Each step draws a batch with the RNGs the checkpoint saves.
TINY_SFT_ROWS: tuple[dict[str, str], ...] = (
    {"prompt": "Q: hi ", "completion": "yes"},
    {"prompt": "Q: two ", "completion": "ok now"},
    {"prompt": "Go ", "completion": "left"},
    {"prompt": "Say ", "completion": "cat"},
    {"prompt": "Ask ", "completion": "alpha"},
    {"prompt": "Item ", "completion": "the box"},
)


@dataclass
class SFTRunOutput:
    """What one call of ``run_sft_training`` did.

    ``data_loss_before`` is the completion-token NLL of every row in
    ``eval_rows`` before the updates in this call. ``data_loss_after`` is
    that NLL after them. It is summed over every completion token of
    those rows and divided by their count, in batches of
    ``dataset.batch_size``. A resumed call measures ``data_loss_before``
    on the loaded weights. ``eval_rows`` is the number of rows measured.
    """

    seed: int
    step: int
    losses: list[float]
    metrics: list[dict[str, float]]
    output_path: str
    checkpoint_path: str | None
    data_loss_before: float
    data_loss_after: float
    eval_rows: int


def tiny_sft_config(
    *,
    output_dir: str,
    seed: int,
    batch_size: int,
    checkpoint_path: str | None,
) -> TrainingConfig:
    """CPU config for ``train-sft --tiny``.

    Starts from ``TrainingConfig.toy_mode`` and then sets the fields this
    command uses. The learning rate is ``1e-2`` so a few CPU steps move
    this model. That is not a tuned rate.
    ``max_seq_length`` is 32. The policy id is the string ``tiny_lm`` and
    is not loaded. There is no reference model id.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
    config = TrainingConfig.toy_mode()
    config.seed = seed
    config.output_dir = output_dir
    config.checkpoint_path = checkpoint_path
    config.model.policy_model_id = "tiny_lm"
    config.optimization.learning_rate = 1e-2
    config.dataset.batch_size = batch_size
    config.dataset.max_seq_length = 32
    return config


def sft_data_loss(
    model: Module,
    rows: Sequence[object],
    collate: Collate,
    *,
    batch_size: int,
) -> float:
    """Completion-token NLL of every row, with no gradient.

    Rows are collated ``batch_size`` at a time. The summed NLL of every
    completion token is divided by how many there were, so the result
    does not depend on where the batches split.
    """
    if len(rows) == 0:
        raise ValueError("rows is empty")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
    model.eval()
    total = 0.0
    count = 0.0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = tensors_to_device(
                collate(rows[start : start + batch_size]), module_device(model)
            )
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            nll, kept = completion_nll_sum(logits, batch["input_ids"], batch["completion_mask"])
            total += float(nll.double())
            count += float(kept.double())
    if count == 0:
        raise ValueError("completion mask selects no tokens")
    return total / count


def run_sft_training(
    model: Module,
    optimizer: AdamW,
    config: TrainingConfig,
    n_steps: int,
    rows: Sequence[object],
    collate: Collate,
    *,
    eval_rows: Sequence[object],
    source: Mapping[str, object],
    resume_from: str | Path | None = None,
) -> SFTRunOutput:
    """Run ``n_steps`` completion-masked updates.

    Calls ``seed_everything`` once. A resumed call then loads the
    checkpoint over ``model`` and ``optimizer``. Each step draws
    ``dataset.batch_size`` row indexes with ``repro.sample_batch_indices``,
    collates those rows, and takes one gradient step on the
    completion-token NLL. ``optimization.max_grad_norm`` is the clip
    threshold. ``gradient_accumulation_steps`` above 1 raises.
    ``train-sft`` does not accumulate. When ``checkpoint_path`` is set,
    the checkpoint is written once, at the end of this call.
    ``trainer_state`` is empty.

    Args:
        model: Policy. ``train-sft --tiny`` passes ``tiny_causal_lm``.
            ``--model`` passes the policy from ``load_policy``.
        optimizer: AdamW built on ``model.parameters()``.
        config: Run config.
        n_steps: Updates in this call. At least 1.
        rows: Training rows. Their type is whatever ``collate`` reads.
        collate: From ``rlpost.batching``: ``string_completions`` for
            ``--tiny`` or ``chat_completions`` for ``--model``.
        eval_rows: Rows for ``data_loss_before`` and ``data_loss_after``.
            ``--tiny`` passes every tiny row. ``--model`` passes the
            held-out set.
        source: Written to ``run.json`` as ``source``.
            ``provenance.TINY_SOURCE`` or ``provenance.hf_source``.
        resume_from: Checkpoint to load before the updates. None starts
            from the model as constructed.

    Returns:
        Batch losses for this call, and the eval NLL before and after.
    """
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be an int >= 1, got {n_steps!r}")
    reject_gradient_accumulation(config, "train-sft")
    if len(rows) == 0:
        raise ValueError("rows is empty")
    repro.seed_everything(config.seed)
    models = {"policy": model}
    step = 0
    if resume_from is not None:
        loaded = repro.load_checkpoint(
            resume_from,
            models=models,
            optimizer=optimizer,
            config=config,
        )
        step = loaded.step
    batch_size = config.dataset.batch_size
    before = sft_data_loss(model, eval_rows, collate, batch_size=batch_size)
    losses: list[float] = []
    metrics: list[dict[str, float]] = []
    clip = config.optimization.max_grad_norm
    for _ in range(n_steps):
        indices = repro.sample_batch_indices(len(rows), batch_size)
        batch = tensors_to_device(
            collate([rows[index] for index in indices]),
            module_device(model),
        )
        model.train()
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        loss = completion_cross_entropy(logits, batch["input_ids"], batch["completion_mask"])
        value = float(loss.detach())
        optimizer.zero_grad()
        loss.backward()
        clip_gradients(model.parameters(), clip)
        optimizer.step()
        step += 1
        losses.append(value)
        metrics.append({"loss": value})
    after = sft_data_loss(model, eval_rows, collate, batch_size=batch_size)
    return _finish_sft_run(
        config,
        models=models,
        optimizer=optimizer,
        step=step,
        losses=losses,
        metrics=metrics,
        data_loss_before=before,
        data_loss_after=after,
        eval_rows=len(eval_rows),
        record={"provenance": run_provenance(model), "source": dict(source)},
    )


def _finish_sft_run(
    config: TrainingConfig,
    *,
    models: Mapping[str, Module],
    optimizer: AdamW,
    step: int,
    losses: list[float],
    metrics: list[dict[str, float]],
    data_loss_before: float,
    data_loss_after: float,
    eval_rows: int,
    record: Mapping[str, object],
) -> SFTRunOutput:
    """Write the checkpoint, if any, and ``run.json``.

    ``record`` holds ``provenance`` and ``source``. Its keys are added to
    ``run.json`` next to the losses.
    """
    checkpoint = config.checkpoint_path
    if checkpoint is not None:
        repro.save_checkpoint(
            checkpoint,
            models=models,
            optimizer=optimizer,
            step=step,
            config=config,
            trainer_state={},
        )
    output_path = Path(config.output_dir) / "run.json"
    output = SFTRunOutput(
        seed=config.seed,
        step=step,
        losses=losses,
        metrics=metrics,
        output_path=str(output_path),
        checkpoint_path=checkpoint,
        data_loss_before=data_loss_before,
        data_loss_after=data_loss_after,
        eval_rows=eval_rows,
    )
    _atomic_text(
        output_path,
        json.dumps(
            {
                "checkpoint_path": output.checkpoint_path,
                "config_hash": repro.config_hash(config),
                "data_loss_after": output.data_loss_after,
                "data_loss_before": output.data_loss_before,
                "eval_rows": output.eval_rows,
                "losses": output.losses,
                "metrics": output.metrics,
                "seed": output.seed,
                "step": output.step,
                **record,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    return output


def _atomic_text(path: Path, text: str) -> None:
    """Write ``text`` via a temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
