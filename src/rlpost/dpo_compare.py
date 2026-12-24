"""Train our DPO or TRL 1.17.1 DPO from one YAML spec.

The spec is the only input. ``trainer`` is ``ours`` or ``trl``. Both
sides load the same pinned model, keep a frozen copy as the reference,
turn dropout off, and walk the train slice in order. The learning rate
is constant.

TRL 1.17.1 tokenizes in ``DPOTrainer._prepare_dataset``. On a
conversational row it calls ``apply_chat_template`` with
``add_generation_prompt=True`` for the prompt and without it for
prompt-plus-completion, then cuts the completion at the common prefix
of those id lists. The shared prompt length is the shorter of the
chosen and rejected prefixes. A non-conversational row is plain text:
``extract_prompt`` splits the strings, and the trainer appends
``eos_token`` when the completion does not already end with it.
``_prepare_dataset`` does not skip a dataset that already has
``prompt_ids``. The collator reads those columns only after that
function has written them.

Local HH transcripts are strings. Fed to TRL as strings, the ids do
not match our chat-template ids. Parsed into the same role and content
messages our loader stores, they match token for token on the prompt,
the chosen completion, and the rejected completion. This runner feeds
TRL those messages. It does not change our tokenizer.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Literal

import torch
import yaml
from datasets import Dataset
from pydantic import field_validator, model_validator
from torch.optim import AdamW
from torch.utils.data import SequentialSampler
from trl.data_utils import _tokenize, common_prefix_length, extract_prompt
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.dpo_trainer import DPOTrainer as TrlDPOTrainer

import rlpost.repro as repro
from rlpost.batching import chat_pairs
from rlpost.config import (
    AlignmentConfig,
    BaseConfig,
    DatasetConfig,
    ModelConfig,
    OptimizationConfig,
    TrainingConfig,
)
from rlpost.dataset import PreferenceRow, dataset_run_record, load_preferences
from rlpost.device import resolve_device
from rlpost.dpo_engine import DPOTrainer, equal_micro_batch_sizes
from rlpost.generate import _decoding_settings
from rlpost.hf_load import chat_completion_ids, chat_prompt_ids, load_policy
from rlpost.provenance import run_provenance

# Same rule as hf_load._COMMIT and dataset._COMMIT.
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

_INT_MIN = {
    "slice_size": 1,
    "held_out_size": 1,
    "dev_size": 0,
    "seed": 0,
    "max_length": 1,
    "steps": 1,
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 1,
}


def require_micro_divides(batch_size: int, micro_batch_size: int) -> int:
    """Return the accumulation count. Raise when the micro-batch does not divide.

    The optimizer batch is the product of the two spec fields. This
    function is what the runner calls, and it is the check a caller
    hits with a batch that is not a multiple of the micro-batch size.
    """
    if (
        isinstance(micro_batch_size, bool)
        or not isinstance(micro_batch_size, int)
        or micro_batch_size < 1
    ):
        raise ValueError(f"micro_batch_size must be an int >= 1, got {micro_batch_size!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
    if batch_size % micro_batch_size != 0:
        raise ValueError(
            f"micro_batch_size {micro_batch_size} must divide the batch size {batch_size}."
        )
    steps = batch_size // micro_batch_size
    sizes = equal_micro_batch_sizes(batch_size, steps)
    if sizes != [micro_batch_size] * steps:
        raise ValueError(
            f"micro_batch_size {micro_batch_size} does not match the equal slices {sizes}."
        )
    return steps


def optimizer_batch_size(micro_batch_size: int, gradient_accumulation_steps: int) -> int:
    """Pairs in one optimizer step. The micro-batch size must divide it."""
    batch = micro_batch_size * gradient_accumulation_steps
    steps = require_micro_divides(batch, micro_batch_size)
    if steps != gradient_accumulation_steps:
        raise ValueError(
            f"gradient_accumulation_steps is {gradient_accumulation_steps} "
            f"and the batch {batch} implies {steps}."
        )
    return batch


class DPOCompareSpec(BaseConfig):
    """One DPO run, ours or TRL. Unknown keys raise.

    ``learning_rate`` is constant. ``betas`` are Adam ``(beta1, beta2)``.
    The optimizer batch is ``micro_batch_size * gradient_accumulation_steps``.
    ``slice_size`` must be a multiple of that batch so both trainers
    restart each epoch on the same row.
    """

    trainer: Literal["ours", "trl"]
    model_id: str
    model_revision: str
    dataset_id: str
    dataset_revision: str
    slice_size: int
    held_out_size: int
    dev_size: int
    seed: int
    max_length: int
    learning_rate: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    max_grad_norm: float
    beta: float
    steps: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    device: Literal["cpu", "cuda"]
    dtype: Literal["float32", "float16", "bfloat16"]
    output_dir: str
    checkpoint_dir: str

    @field_validator("model_id", "dataset_id", "output_dir", "checkpoint_dir")
    @classmethod
    def _non_empty(cls, value: object) -> object:
        if not isinstance(value, str) or value.strip() == "":
            raise ValueError(f"expected a non-empty string, got {value!r}")
        return value

    @field_validator("model_revision", "dataset_revision")
    @classmethod
    def _revision_is_a_sha(cls, value: object) -> object:
        if not isinstance(value, str) or _COMMIT.fullmatch(value) is None:
            raise ValueError(
                "revision must be a 40-character lowercase commit SHA. "
                f"Got {value!r}. A branch name such as 'main' is not a pin."
            )
        return value

    @field_validator(*_INT_MIN, mode="before")
    @classmethod
    def _ints(cls, value: object, info: object) -> object:
        minimum = _INT_MIN[info.field_name]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{info.field_name} must be an int >= {minimum}, got {value!r}")
        return value

    @field_validator("learning_rate", "eps", "beta", mode="before")
    @classmethod
    def _positive_floats(cls, value: object, info: object) -> object:
        return _real(value, info.field_name, positive=True)

    @field_validator("weight_decay", "max_grad_norm", mode="before")
    @classmethod
    def _non_negative_floats(cls, value: object, info: object) -> object:
        return _real(value, info.field_name, positive=False)

    @field_validator("betas", mode="before")
    @classmethod
    def _betas_are_a_pair(cls, value: object) -> object:
        if (
            isinstance(value, (str, bytes))
            or not isinstance(value, (list, tuple))
            or len(value) != 2
        ):
            raise ValueError(f"betas must be two floats in (0, 1), got {value!r}")
        pair = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"betas must be two floats in (0, 1), got {value!r}")
            number = float(item)
            if not 0.0 < number < 1.0:
                raise ValueError(f"betas must be two floats in (0, 1), got {value!r}")
            pair.append(number)
        return tuple(pair)

    @model_validator(mode="after")
    def _slice_matches_the_batch(self) -> DPOCompareSpec:
        batch = optimizer_batch_size(self.micro_batch_size, self.gradient_accumulation_steps)
        if self.slice_size % batch != 0:
            raise ValueError(
                f"slice_size {self.slice_size} must be divisible by the optimizer batch {batch}. "
                "The micro-batch size would not divide the slice the two trainers walk."
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> DPOCompareSpec:
        """Load a spec. An unknown key raises. An empty file raises."""
        file = Path(path)
        if not file.exists():
            raise FileNotFoundError(f"spec file not found: {file}")
        data = yaml.safe_load(file.read_text())
        if data is None:
            raise ValueError(f"YAML file is empty: {file}")
        if not isinstance(data, dict):
            raise ValueError(f"spec YAML must be a mapping, got {type(data).__name__}")
        return cls(**data)


def _real(value: object, name: str, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a float, got {value!r}")
    number = float(value)
    if positive and not number > 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if not positive and number < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return number


def spec_hash(spec: DPOCompareSpec) -> str:
    """SHA-256 of the canonical spec JSON. Every field is included."""
    if not isinstance(spec, DPOCompareSpec):
        raise TypeError(f"spec must be DPOCompareSpec, got {type(spec).__name__}")
    blob = json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def training_config_from_spec(spec: DPOCompareSpec) -> TrainingConfig:
    """The ``TrainingConfig`` the loader and our trainer read.

    ``dataset.batch_size`` is the optimizer batch. ``max_seq_length`` is
    the spec's ``max_length``. Hub loads use no extra workers.
    """
    batch = optimizer_batch_size(spec.micro_batch_size, spec.gradient_accumulation_steps)
    return TrainingConfig(
        output_dir=spec.output_dir,
        seed=spec.seed,
        checkpoint_path=None,
        model=ModelConfig(
            policy_model_id=spec.model_id,
            policy_model_revision=spec.model_revision,
            dtype=spec.dtype,
        ),
        optimization=OptimizationConfig(
            learning_rate=spec.learning_rate,
            weight_decay=spec.weight_decay,
            max_grad_norm=spec.max_grad_norm,
            gradient_accumulation_steps=spec.gradient_accumulation_steps,
        ),
        alignment=AlignmentConfig(dpo_beta=spec.beta),
        dataset=DatasetConfig(
            dataset_name=spec.dataset_id,
            dataset_revision=spec.dataset_revision,
            dataset_split="train",
            slice_size=spec.slice_size,
            dev_size=spec.dev_size,
            held_out_size=spec.held_out_size,
            batch_size=batch,
            max_seq_length=spec.max_length,
            preprocessing_num_workers=0,
        ),
    )


def optimizer_kwargs(spec: DPOCompareSpec) -> dict[str, object]:
    """AdamW arguments both trainers use. The learning rate is constant."""
    return {
        "lr": spec.learning_rate,
        "betas": (spec.betas[0], spec.betas[1]),
        "eps": spec.eps,
        "weight_decay": spec.weight_decay,
    }


def trl_config_from_spec(spec: DPOCompareSpec) -> DPOConfig:
    """TRL 1.17.1 ``DPOConfig`` for this spec.

    The scheduler is constant with no warmup. ``use_cpu`` follows
    ``device``. ``bf16`` and ``fp16`` follow ``dtype``. Dropout is
    disabled. The loss is sigmoid. ``per_device_train_batch_size`` is
    the micro-batch size.
    """
    optimizer_batch_size(spec.micro_batch_size, spec.gradient_accumulation_steps)
    return DPOConfig(
        output_dir=spec.output_dir,
        learning_rate=spec.learning_rate,
        weight_decay=spec.weight_decay,
        adam_beta1=spec.betas[0],
        adam_beta2=spec.betas[1],
        adam_epsilon=spec.eps,
        optim="adamw_torch",
        max_grad_norm=spec.max_grad_norm,
        per_device_train_batch_size=spec.micro_batch_size,
        gradient_accumulation_steps=spec.gradient_accumulation_steps,
        lr_scheduler_type="constant",
        warmup_steps=0,
        max_steps=spec.steps,
        logging_steps=1,
        logging_strategy="steps",
        log_level="error",
        disable_tqdm=True,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        bf16=spec.dtype == "bfloat16",
        fp16=spec.dtype == "float16",
        use_cpu=spec.device == "cpu",
        disable_dropout=True,
        loss_type="sigmoid",
        label_smoothing=0.0,
        beta=spec.beta,
        precompute_ref_log_probs=False,
        gradient_checkpointing=False,
        f_divergence_type="reverse_kl",
        truncation_mode="keep_start",
        max_length=spec.max_length,
        seed=spec.seed,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
    )


def sequential_row_indexes(n_rows: int, batch_size: int, step: int) -> list[int]:
    """One optimizer step of row indexes, in order, wrapping by epoch.

    ``n_rows`` must be a multiple of ``batch_size``, so a step never
    mixes the end of the slice with the start. Step 0 is rows
    ``0 .. batch_size``. The next epoch starts at 0 again.
    """
    if isinstance(n_rows, bool) or not isinstance(n_rows, int) or n_rows < 1:
        raise ValueError(f"n_rows must be an int >= 1, got {n_rows!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
    if n_rows % batch_size != 0:
        raise ValueError(
            f"slice length {n_rows} must be divisible by the optimizer batch {batch_size}."
        )
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be an int >= 0, got {step!r}")
    start = (step * batch_size) % n_rows
    return list(range(start, start + batch_size))


def _as_ids(value: object) -> list[int]:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1).tolist()
    return [int(token) for token in value]


def our_token_ids(tokenizer: object, row: PreferenceRow) -> dict[str, list[int]]:
    """Prompt, chosen, and rejected ids from our chat-template helpers.

    The prompt uses ``add_generation_prompt=True``. Each completion is
    the full row with that flag false, cut at the shared prefix. The
    two cuts are independent. Callers that compare with TRL also check
    the shared shorter prefix TRL stores.
    """
    prompt = row.prompt_dicts()
    prompt_ids = chat_prompt_ids(tokenizer, prompt)
    chosen_full = chat_completion_ids(tokenizer, prompt, row.chosen)
    rejected_full = chat_completion_ids(tokenizer, prompt, row.rejected)
    chosen_cut = _shared_prefix(prompt_ids, chosen_full)
    rejected_cut = _shared_prefix(prompt_ids, rejected_full)
    return {
        "prompt": list(prompt_ids),
        "chosen": chosen_full[chosen_cut:],
        "rejected": rejected_full[rejected_cut:],
        "chosen_cut": chosen_cut,
        "rejected_cut": rejected_cut,
    }


def trl_example(row: PreferenceRow) -> dict[str, list[dict[str, str]]]:
    """The conversational row TRL 1.17.1 tokenizes. Not the raw HH strings."""
    return {
        "prompt": row.prompt_dicts(),
        "chosen": [{"role": "assistant", "content": row.chosen}],
        "rejected": [{"role": "assistant", "content": row.rejected}],
    }


def trl_conversational_token_ids(tokenizer: object, row: PreferenceRow) -> dict[str, list[int]]:
    """Ids from the conversational branch of ``DPOTrainer._prepare_dataset``.

    ``add_generation_prompt`` is true only for the prompt. The stored
    prompt length is the shorter common prefix of the chosen and
    rejected full rows. Completions start there.
    """
    example = trl_example(row)
    prompt_ids = _as_ids(
        _tokenize(tokenizer, example["prompt"], add_generation_prompt=True)["input_ids"]
    )
    chosen_full = _as_ids(_tokenize(tokenizer, example["prompt"] + example["chosen"])["input_ids"])
    rejected_full = _as_ids(
        _tokenize(tokenizer, example["prompt"] + example["rejected"])["input_ids"]
    )
    prompt_len = min(
        common_prefix_length(prompt_ids, chosen_full),
        common_prefix_length(prompt_ids, rejected_full),
    )
    return {
        "prompt": prompt_ids[:prompt_len],
        "chosen": chosen_full[prompt_len:],
        "rejected": rejected_full[prompt_len:],
        "prompt_len": prompt_len,
    }


def trl_string_token_ids(
    tokenizer: object,
    chosen: str,
    rejected: str,
) -> dict[str, list[int]]:
    """Ids from the non-conversational branch, including the EOS append.

    This is what TRL does with raw HH ``chosen`` and ``rejected``
    strings. Those ids are not ours. The runner does not use this path.
    """
    extracted = extract_prompt({"chosen": chosen, "rejected": rejected})
    eos = tokenizer.eos_token
    if not isinstance(eos, str) or eos == "":
        raise ValueError("the tokenizer has no eos_token string for the TRL plain-text path")
    chosen_text = extracted["chosen"]
    rejected_text = extracted["rejected"]
    if not str(chosen_text).endswith(eos):
        chosen_text = str(chosen_text) + eos
    if not str(rejected_text).endswith(eos):
        rejected_text = str(rejected_text) + eos
    prompt_ids = _as_ids(_tokenize(tokenizer, extracted["prompt"])["input_ids"])
    chosen_full = _as_ids(_tokenize(tokenizer, extracted["prompt"] + chosen_text)["input_ids"])
    rejected_full = _as_ids(_tokenize(tokenizer, extracted["prompt"] + rejected_text)["input_ids"])
    prompt_len = min(
        common_prefix_length(prompt_ids, chosen_full),
        common_prefix_length(prompt_ids, rejected_full),
    )
    return {
        "prompt": prompt_ids[:prompt_len],
        "chosen": chosen_full[prompt_len:],
        "rejected": rejected_full[prompt_len:],
    }


def _shared_prefix(left: list[int], right: list[int]) -> int:
    length = 0
    for left_id, right_id in zip(left, right, strict=False):
        if left_id != right_id:
            break
        length += 1
    return length


def require_cuda0(device: str, parameter_device: str) -> None:
    """``device=cuda`` fails unless the parameters are on ``cuda:0``."""
    if device != "cuda":
        return
    if parameter_device != "cuda:0":
        raise RuntimeError(
            f"device is cuda and provenance.device is {parameter_device!r}. The run requires cuda:0."
        )


def generation_record(
    model: torch.nn.Module, pad_token_id: int, eos_token_id: int
) -> dict[str, object]:
    """Decoding settings from ``generate._decoding_settings``.

    This runner does not generate. ``max_new_tokens`` is the loaded
    generation config's value when that value is an int, and null when
    the config does not set one. The other keys are the greedy call.
    """
    config = getattr(model, "generation_config", None)
    raw = getattr(config, "max_new_tokens", None)
    if isinstance(raw, bool) or not isinstance(raw, int):
        settings = _decoding_settings(1, pad_token_id, eos_token_id)
        settings["max_new_tokens"] = None
        return settings
    return _decoding_settings(raw, pad_token_id, eos_token_id)


def _reject_prompt_that_fills_max_length(
    tokenizer: object,
    rows: tuple[PreferenceRow, ...] | list[PreferenceRow],
    max_length: int,
) -> None:
    """TRL ``keep_start`` drops a prompt that fills ``max_length``.

    Our loader drops a row only when a length is greater than
    ``max_length``. A prompt of exactly that length would stay in our
    slice and leave TRL's. Raise instead of training on two slices.
    """
    for row in rows:
        prompt_len = len(chat_prompt_ids(tokenizer, row.prompt_dicts()))
        if prompt_len >= max_length:
            raise ValueError(
                "TRL 1.17.1 drops a prompt that fills max_length. "
                f"A train row has prompt length {prompt_len} and max_length is {max_length}."
            )


class _OrderedDPO(TrlDPOTrainer):
    """Walk the rows in order. ``train_sampling_strategy`` stays ``random``."""

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        return SequentialSampler(dataset)


def _place(spec: DPOCompareSpec) -> torch.device:
    if spec.device == "cuda":
        resolve_device("cuda")
        return torch.device("cuda:0")
    return torch.device("cpu")


def _peak_memory(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return int(torch.cuda.max_memory_allocated(device))


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _train_ours(
    spec: DPOCompareSpec,
    policy: torch.nn.Module,
    reference: torch.nn.Module,
    tokenizer: object,
    rows: tuple[PreferenceRow, ...],
    pad_token_id: int,
    device: torch.device,
) -> tuple[list[float], float, int | None]:
    config = training_config_from_spec(spec)
    trainer = DPOTrainer(config, policy, reference, tokenizer)
    trainer.optimizer = AdamW(policy.parameters(), **optimizer_kwargs(spec))
    collate = chat_pairs(tokenizer, max_length=spec.max_length, pad_token_id=pad_token_id)
    batch = optimizer_batch_size(spec.micro_batch_size, spec.gradient_accumulation_steps)
    repro.seed_everything(spec.seed)
    losses: list[float] = []
    _reset_peak(device)
    started = time.perf_counter()
    for step in range(spec.steps):
        indexes = sequential_row_indexes(len(rows), batch, step)
        collated = collate([rows[index] for index in indexes])
        metrics = trainer.train_token_step(
            collated["chosen_ids"],
            collated["chosen_attention_mask"],
            collated["chosen_completion_mask"],
            collated["rejected_ids"],
            collated["rejected_attention_mask"],
            collated["rejected_completion_mask"],
        )
        losses.append(metrics.dpo_loss)
    elapsed = time.perf_counter() - started
    return losses, elapsed, _peak_memory(device)


def _train_trl(
    spec: DPOCompareSpec,
    policy: torch.nn.Module,
    reference: torch.nn.Module,
    tokenizer: object,
    rows: tuple[PreferenceRow, ...],
    device: torch.device,
) -> tuple[list[float], float, int | None]:
    dataset = Dataset.from_list([trl_example(row) for row in rows])
    optimizer = AdamW(policy.parameters(), **optimizer_kwargs(spec))
    trainer = _OrderedDPO(
        model=policy,
        ref_model=reference,
        args=trl_config_from_spec(spec),
        train_dataset=dataset,
        processing_class=tokenizer,
        optimizers=(optimizer, None),
    )
    repro.seed_everything(spec.seed)
    _reset_peak(device)
    started = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - started
    losses = [float(row["loss"]) for row in trainer.state.log_history if "loss" in row]
    if len(losses) != spec.steps:
        raise RuntimeError(f"TRL logged {len(losses)} losses, expected {spec.steps}.")
    return losses, elapsed, _peak_memory(device)


def _save_weights(policy: torch.nn.Module, tokenizer: object, checkpoint_dir: str) -> str:
    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def _run_record(
    spec: DPOCompareSpec,
    *,
    provenance: dict[str, object],
    generation: dict[str, object],
    dataset_record: dict[str, object],
    losses: list[float],
    weights_path: str,
    wall_clock_seconds: float,
    peak_cuda_memory_bytes: int | None,
    pad_token_id: int,
    eos_token_id: int,
) -> dict[str, object]:
    batch = optimizer_batch_size(spec.micro_batch_size, spec.gradient_accumulation_steps)
    return {
        "spec_hash": spec_hash(spec),
        "git_sha": provenance["git_sha"],
        "git_dirty": provenance["git_dirty"],
        "torch_version": provenance["torch_version"],
        "transformers_version": provenance["transformers_version"],
        "trl_version": provenance["trl_version"],
        "model_id": spec.model_id,
        "model_revision": spec.model_revision,
        "dataset_id": spec.dataset_id,
        "dataset_revision": spec.dataset_revision,
        "pad_token_id": pad_token_id,
        "eos_token_id": eos_token_id,
        "generation": generation,
        "losses": losses,
        "weights_path": weights_path,
        "wall_clock_seconds": wall_clock_seconds,
        "peak_cuda_memory_bytes": peak_cuda_memory_bytes,
        "provenance": provenance,
        "dataset": dataset_record,
        "trainer": spec.trainer,
        "micro_batch_size": spec.micro_batch_size,
        "gradient_accumulation_steps": spec.gradient_accumulation_steps,
        "effective_batch_size": batch,
    }


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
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


def run_dpo_compare(
    spec: DPOCompareSpec,
    *,
    rows: Dataset | None = None,
    local_files_only: bool = False,
) -> dict[str, object]:
    """Run one spec and write ``{output_dir}/run.json``.

    ``rows`` skips the Hub dataset download. The model id is loaded
    from disk when it is a directory, or when ``local_files_only`` is
    set. ``device=cuda`` places the modules on ``cuda:0`` and fails
    when they are somewhere else. The clock covers the optimizer loop
    only. Peak CUDA memory is null on CPU.
    """
    if not isinstance(spec, DPOCompareSpec):
        raise TypeError(f"spec must be DPOCompareSpec, got {type(spec).__name__}")
    device = _place(spec)
    config = training_config_from_spec(spec)
    local = local_files_only or Path(spec.model_id).is_dir()
    loaded = load_policy(config.model, local_files_only=local)
    policy = loaded.policy.to(device)
    reference = loaded.reference.to(device)
    provenance = run_provenance(policy)
    require_cuda0(spec.device, str(provenance["device"]))
    preferences = load_preferences(config, loaded.tokenizer, rows=rows)
    _reject_prompt_that_fills_max_length(loaded.tokenizer, preferences.train, spec.max_length)
    if spec.trainer == "ours":
        losses, elapsed, peak = _train_ours(
            spec,
            policy,
            reference,
            loaded.tokenizer,
            preferences.train,
            loaded.pad_token_id,
            device,
        )
    else:
        losses, elapsed, peak = _train_trl(
            spec,
            policy,
            reference,
            loaded.tokenizer,
            preferences.train,
            device,
        )
    weights_path = _save_weights(policy, loaded.tokenizer, spec.checkpoint_dir)
    payload = _run_record(
        spec,
        provenance=provenance,
        generation=generation_record(policy, loaded.pad_token_id, loaded.eos_token_id),
        dataset_record=dataset_run_record(preferences),
        losses=losses,
        weights_path=weights_path,
        wall_clock_seconds=elapsed,
        peak_cuda_memory_bytes=peak,
        pad_token_id=loaded.pad_token_id,
        eos_token_id=loaded.eos_token_id,
    )
    _atomic_json(Path(spec.output_dir) / "run.json", payload)
    return payload


def main(argv: list[str] | None = None) -> None:
    """``python -m rlpost.dpo_compare SPEC.yaml``."""
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("usage: python -m rlpost.dpo_compare SPEC.yaml")
    run_dpo_compare(DPOCompareSpec.from_yaml(args[0]))


if __name__ == "__main__":
    main()
