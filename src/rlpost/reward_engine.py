"""Reward-model training.

The only training path is ``run_reward_training``. It trains a scorer
the caller already built, on preference rows the caller passes with a
collator from ``rlpost.batching``. ``train-reward --tiny`` passes fixed
strings and ``tiny_reward_model``. ``train-reward --model --dataset``
passes the HH-RLHF train slice and ``CausalLMRewardModel`` on the loaded
policy. The loss is the Bradley-Terry term
``-log sigmoid(r_chosen - r_rejected)``, averaged over the batch.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Module
from torch.optim import AdamW

import rlpost.repro as repro
from rlpost.config import TrainingConfig, reject_gradient_accumulation
from rlpost.device import module_device, tensors_to_device
from rlpost.ops import clip_gradients
from rlpost.provenance import run_provenance

Collate = Callable[[Sequence[object]], dict[str, torch.Tensor]]


def bradley_terry_loss(
    chosen_scores: torch.Tensor,
    rejected_scores: torch.Tensor,
) -> torch.Tensor:
    """Mean of ``-log sigmoid(r_chosen - r_rejected)``.

    Both tensors are ``[B]``. Equal scores give ``ln 2``. This is the
    Bradley-Terry preference loss. It matches
    ``binary_cross_entropy_with_logits(chosen - rejected, 1)``.

    Raises:
        ValueError: The shapes differ, the rank is not 1, or the batch is empty.
    """
    if chosen_scores.shape != rejected_scores.shape:
        raise ValueError(
            "chosen and rejected scores must share a shape, got "
            f"{tuple(chosen_scores.shape)} and {tuple(rejected_scores.shape)}"
        )
    if chosen_scores.ndim != 1 or chosen_scores.numel() == 0:
        raise ValueError(f"scores must be a non-empty [B] tensor, got {tuple(chosen_scores.shape)}")
    return -F.logsigmoid(chosen_scores - rejected_scores).mean()


class CausalLMRewardModel(nn.Module):
    """A causal LM's transformer body with a linear head. One score per row.

    ``forward`` runs ``backbone.base_model``, the body without the LM
    head, so no ``[B, T, V]`` logits are built. The score is the head
    applied to the last hidden state at the last attended token of each
    row. Rows are right-padded, so that index is
    ``attention_mask.sum(1) - 1``. For a chat-template row that token is
    the turn ending the template wrote, because ``load_preferences``
    drops rows that would be cut. This is the pooling of a Hugging Face
    sequence-classification head.

    The head is ``hidden_size -> 1`` in the backbone's dtype. Its weight
    is drawn from ``N(0, 1 / hidden_size)`` with a ``torch.Generator``
    seeded by ``seed``, and its bias is 0. That draw does not touch the
    global torch RNG. A resumed run replaces the backbone and the head
    from the checkpoint.

    Returns ``[B]``.
    """

    def __init__(self, backbone: nn.Module, seed: int) -> None:
        super().__init__()
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be an int >= 0, got {seed!r}")
        config = getattr(backbone, "config", None)
        if config is None:
            raise TypeError("backbone must be a Hugging Face model with a config")
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        hidden = text_config.hidden_size
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
            raise ValueError(f"backbone hidden_size must be an int >= 1, got {hidden!r}")
        if getattr(backbone, "base_model", None) is None:
            raise TypeError("backbone must expose base_model")
        parameter = next(backbone.parameters())
        self.backbone = backbone
        # skip_init: nn.Linear's own init would draw from the global torch RNG.
        self.head = nn.utils.skip_init(
            nn.Linear, hidden, 1, device=parameter.device, dtype=parameter.dtype
        )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        weight = torch.randn(1, hidden, generator=generator, dtype=torch.float32)
        with torch.no_grad():
            self.head.weight.copy_(weight / math.sqrt(hidden))
            self.head.bias.zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError(
                "input_ids and attention_mask must both be [B, T], got "
                f"{tuple(input_ids.shape)} and {tuple(attention_mask.shape)}"
            )
        lengths = attention_mask.sum(dim=1)
        if bool((lengths < 1).any()):
            raise ValueError("every row needs at least one attended token")
        outputs = self.backbone.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        last = (lengths - 1).to(device=hidden.device)
        return self.head(hidden[rows, last]).squeeze(-1)


# Fixed pairs for ``train-reward --tiny``. Chosen and rejected use
# different characters so a bag-of-embeddings scorer can separate them.
# Each step draws a batch with the RNGs the checkpoint saves.
TINY_REWARD_PAIRS: tuple[dict[str, str], ...] = (
    {"prompt": "Rate ", "chosen": "aaa", "rejected": "zzz"},
    {"prompt": "Rate ", "chosen": "bbb", "rejected": "yyy"},
    {"prompt": "Pick ", "chosen": "ccc", "rejected": "xxx"},
    {"prompt": "Pick ", "chosen": "ddd", "rejected": "www"},
    {"prompt": "Mark ", "chosen": "eee", "rejected": "vvv"},
    {"prompt": "Mark ", "chosen": "fff", "rejected": "uuu"},
)


@dataclass
class RewardRunOutput:
    """What one call of ``run_reward_training`` did.

    ``margin_before`` is the mean of ``r_chosen - r_rejected`` on every
    row of ``eval_rows`` before the updates in this call. ``margin_after``
    is that mean after them. ``eval_rows`` is the number of rows scored.
    """

    seed: int
    step: int
    losses: list[float]
    metrics: list[dict[str, float]]
    output_path: str
    checkpoint_path: str | None
    margin_before: float
    margin_after: float
    eval_rows: int


def tiny_reward_config(
    *,
    output_dir: str,
    seed: int,
    batch_size: int,
    checkpoint_path: str | None,
) -> TrainingConfig:
    """CPU config for ``train-reward --tiny``.

    Starts from ``TrainingConfig.toy_mode`` and then sets the fields this
    command uses. The learning rate is ``1e-1`` so the tiny scorer can
    separate the fixed pairs in a few steps. That is not a tuned rate.
    ``max_seq_length`` is 32. The policy id
    is the string ``tiny_lm`` and is not loaded.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
    config = TrainingConfig.toy_mode()
    config.seed = seed
    config.output_dir = output_dir
    config.checkpoint_path = checkpoint_path
    config.model.policy_model_id = "tiny_lm"
    config.optimization.learning_rate = 1e-1
    config.dataset.batch_size = batch_size
    config.dataset.max_seq_length = 32
    return config


def score_preference_pairs(
    model: Module,
    rows: Sequence[object],
    collate: Collate,
    *,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score every row. Returns ``(chosen, rejected)``, each ``[len(rows)]``.

    Rows are collated ``batch_size`` at a time. No gradient. The model is
    left in eval mode.
    """
    if len(rows) == 0:
        raise ValueError("rows is empty")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
    model.eval()
    chosen_parts: list[torch.Tensor] = []
    rejected_parts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = tensors_to_device(
                collate(rows[start : start + batch_size]), module_device(model)
            )
            chosen, rejected = _score(model, batch)
            chosen_parts.append(chosen)
            rejected_parts.append(rejected)
    return torch.cat(chosen_parts), torch.cat(rejected_parts)


def _score(model: Module, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Chosen and rejected scores for one collated pair batch."""
    chosen = model(
        input_ids=batch["chosen_ids"],
        attention_mask=batch["chosen_attention_mask"],
    )
    rejected = model(
        input_ids=batch["rejected_ids"],
        attention_mask=batch["rejected_attention_mask"],
    )
    if not isinstance(chosen, torch.Tensor) or not isinstance(rejected, torch.Tensor):
        raise TypeError("the reward model must return a tensor of scores")
    return chosen, rejected


def run_reward_training(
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
) -> RewardRunOutput:
    """Run ``n_steps`` Bradley-Terry updates.

    Calls ``seed_everything`` once. A resumed call then loads the
    checkpoint over ``model`` and ``optimizer``. Each step draws
    ``dataset.batch_size`` row indexes with ``repro.sample_batch_indices``,
    collates them, scores chosen and rejected, and steps
    ``bradley_terry_loss``. ``optimization.max_grad_norm`` is the clip
    threshold. ``gradient_accumulation_steps`` above 1 raises.
    ``train-reward`` does not accumulate. When ``checkpoint_path`` is set,
    the checkpoint is written once, at the end. ``trainer_state`` is empty.

    Args:
        model: Scorer. ``forward(input_ids, attention_mask)`` returns
            ``[B]``. ``--tiny`` passes ``tiny_reward_model``. ``--model``
            passes ``CausalLMRewardModel`` on the loaded policy.
        optimizer: AdamW built on ``model.parameters()``.
        config: Run config.
        n_steps: Updates in this call. At least 1.
        rows: Training rows. Their type is whatever ``collate`` reads.
        collate: From ``rlpost.batching``: ``string_pairs`` for ``--tiny``
            or ``chat_pairs`` for ``--model``.
        eval_rows: Rows for ``margin_before`` and ``margin_after``.
            ``--tiny`` passes every tiny pair. ``--model`` passes the
            held-out set.
        source: Written to ``run.json`` as ``source``.
        resume_from: Checkpoint to load before the updates.

    Returns:
        Batch losses for this call, and the eval margin before and after.
    """
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be an int >= 1, got {n_steps!r}")
    reject_gradient_accumulation(config, "train-reward")
    if len(rows) == 0:
        raise ValueError("rows is empty")
    repro.seed_everything(config.seed)
    models = {"reward": model}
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
    before_chosen, before_rejected = score_preference_pairs(
        model, eval_rows, collate, batch_size=batch_size
    )
    margin_before = float((before_chosen - before_rejected).mean())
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
        chosen_scores, rejected_scores = _score(model, batch)
        loss = bradley_terry_loss(chosen_scores, rejected_scores)
        value = float(loss.detach())
        accuracy = float((chosen_scores > rejected_scores).detach().float().mean())
        margin = float((chosen_scores - rejected_scores).detach().mean())
        optimizer.zero_grad()
        loss.backward()
        clip_gradients(model.parameters(), clip)
        optimizer.step()
        step += 1
        losses.append(value)
        metrics.append({"accuracy": accuracy, "loss": value, "margin": margin})
    after_chosen, after_rejected = score_preference_pairs(
        model, eval_rows, collate, batch_size=batch_size
    )
    margin_after = float((after_chosen - after_rejected).mean())
    return _finish_reward_run(
        config,
        models=models,
        optimizer=optimizer,
        step=step,
        losses=losses,
        metrics=metrics,
        margin_before=margin_before,
        margin_after=margin_after,
        eval_rows=len(eval_rows),
        record={"provenance": run_provenance(model), "source": dict(source)},
    )


def _finish_reward_run(
    config: TrainingConfig,
    *,
    models: Mapping[str, Module],
    optimizer: AdamW,
    step: int,
    losses: list[float],
    metrics: list[dict[str, float]],
    margin_before: float,
    margin_after: float,
    eval_rows: int,
    record: Mapping[str, object],
) -> RewardRunOutput:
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
    output = RewardRunOutput(
        seed=config.seed,
        step=step,
        losses=losses,
        metrics=metrics,
        output_path=str(output_path),
        checkpoint_path=checkpoint,
        margin_before=margin_before,
        margin_after=margin_after,
        eval_rows=eval_rows,
    )
    _atomic_text(
        output_path,
        json.dumps(
            {
                "checkpoint_path": output.checkpoint_path,
                "config_hash": repro.config_hash(config),
                "eval_rows": output.eval_rows,
                "losses": output.losses,
                "margin_after": output.margin_after,
                "margin_before": output.margin_before,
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
