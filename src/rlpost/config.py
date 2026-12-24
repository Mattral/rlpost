"""
Configuration models for SFT, reward-model, PPO, and DPO training.

This module provides a strict, type-safe Pydantic v2 configuration layer that decouples
training hyperparameters, model paths, and optimization settings from code. All configurations
inherit from a base class and support both YAML loading and JSON serialization for reproducibility.

Example:
    Load default configuration from YAML:
    >>> config = TrainingConfig.from_yaml("configs/default.yaml")
    >>> config_json = config.model_dump_json(indent=2)

    Use toy configuration for local testing:
    >>> toy_config = TrainingConfig.toy_mode()
    >>> print(toy_config.model.policy_model_id)  # 'distilgpt2'
"""

import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class BaseConfig(BaseModel):
    """Abstract base configuration with common settings.

    All configuration subclasses inherit from this to ensure consistent
    model validation, serialization, and reproducibility. An unknown key
    raises. A removed field or a typo is not dropped.
    """

    model_config = {
        "extra": "forbid",
        "validate_assignment": True,
        "use_enum_values": True,
    }

    def to_json_str(self: "BaseConfig") -> str:
        """Serialize configuration to formatted JSON string.

        Returns:
            str: JSON representation of configuration with 2-space indentation.
        """
        return self.model_dump_json(indent=2)

    def to_json_file(self: "BaseConfig", path: str | Path) -> None:
        """Save configuration to JSON file.

        Args:
            path: File path where JSON configuration will be saved.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json_str())

    @classmethod
    def from_json_str(cls: type["BaseConfig"], json_str: str) -> "BaseConfig":
        """Load configuration from JSON string.

        Args:
            json_str: JSON string representation of configuration.

        Returns:
            Configuration instance with parsed values.
        """
        data = json.loads(json_str)
        return cls(**data)

    @classmethod
    def from_json_file(cls: type["BaseConfig"], path: str | Path) -> "BaseConfig":
        """Load configuration from JSON file.

        Args:
            path: Path to JSON configuration file.

        Returns:
            Configuration instance with loaded values.
        """
        path = Path(path)
        json_str = path.read_text()
        return cls.from_json_str(json_str)


class ModelConfig(BaseConfig):
    """Model ids the trainers load.

    ``load_policy`` reads ``policy_model_id``, ``policy_model_revision``, and
    ``dtype``. The revision is a 40-character commit SHA. An empty string is
    the stored default and is not a pin. There is no reference model id.
    The reference is a frozen copy of the loaded policy.

    Attributes:
        policy_model_id: Hugging Face model id or a local directory.
        policy_model_revision: Pinned revision of that model. Empty, or a
            40-character lowercase commit SHA.
        dtype: ``float32``, ``float16``, or ``bfloat16``. Passed to
            ``from_pretrained``.
    """

    policy_model_id: str = Field(
        default="gpt2",
        description="Hugging Face model id or local directory for the policy",
    )
    policy_model_revision: str = Field(
        default="",
        description=(
            "Pinned Hugging Face revision of the policy. A 40-character "
            "lowercase commit SHA. load_policy rejects any other string, "
            "including main. Empty is the stored default and is not a pin."
        ),
    )
    dtype: Literal["float32", "float16", "bfloat16"] = Field(
        default="float32",
        description=("dtype load_policy passes to from_pretrained. float32, float16, or bfloat16."),
    )


class OptimizationConfig(BaseConfig):
    """Learning rate, weight decay, the gradient clip, and DPO accumulation.

    The trainers build AdamW. The learning rate is constant.
    ``gradient_accumulation_steps`` is read by ``run-dpo``. ``train-sft``,
    ``train-reward``, and ``run-ppo`` raise when it is greater than 1.

    Attributes:
        learning_rate: Peak learning rate for policy training.
        weight_decay: L2 regularization coefficient. 0 is legal.
        max_grad_norm: L2 gradient clip. 0 skips clipping. Must be >= 0.
        gradient_accumulation_steps: Micro-batches per DPO optimizer step.
            An int >= 1. The default is 1.
    """

    learning_rate: float = Field(
        default=1e-5,
        gt=0.0,
        description="Peak learning rate for policy updates",
    )
    weight_decay: float = Field(
        default=0.01,
        ge=0.0,
        description="L2 regularization weight. 0 is legal.",
    )
    max_grad_norm: float = Field(
        default=1.0,
        ge=0.0,
        description=(
            "L2 gradient clip threshold. 0 skips clipping. "
            "clip_grad_norm_ with 0 would zero the gradients, so the trainers do not call it. "
            "Must be >= 0."
        ),
    )
    gradient_accumulation_steps: int = Field(
        default=1,
        ge=1,
        description=(
            "Micro-batches per DPO optimizer step. run-dpo splits one "
            "optimizer batch into this many row slices. train-sft, "
            "train-reward, and run-ppo raise when the value is greater than 1."
        ),
    )

    @field_validator("gradient_accumulation_steps", mode="before")
    @classmethod
    def _accumulation_steps_are_an_int(cls, value: object) -> object:
        """Reject a bool. ``True`` is an ``int`` subclass and is not a step count."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"gradient_accumulation_steps must be an int >= 1, got {value!r}")
        return value


# Raised by AlignmentConfig and again by PPOTrainer.compute_kl_divergence.
# k1's value is unbiased and per_token_kl still returns it. As a loss term
# its expected gradient w.r.t. the policy logits is 0.
K1_LOSS_REJECTED = (
    "k1 cannot be the PPO loss term. Under samples from the policy "
    "the expected gradient of mean(k1) w.r.t. the policy logits is 0. "
    "k1 belongs in the reward, as reward minus beta * k1 (InstructGPT). "
    "This trainer does not implement that. Use kl_estimator k2 for "
    "KL(policy || reference)."
)


class AlignmentConfig(BaseConfig):
    """RLHF/DPO alignment hyperparameters.

    Controls reward modeling, policy constraints, and advantage computation.

    Attributes:
        ppo_epsilon: PPO clipping ratio.
        target_kl: Target KL divergence between policy and reference (soft constraint).
        kl_coefficient: Initial coefficient for the PPO KL penalty.
        kl_estimator: Which per-token KL estimator the PPO loss adds. Default k2.
        dpo_beta: DPO temperature. Scales the implicit reward. Not the PPO KL coefficient.
        gamma: Discount factor for advantage estimation.
        gae_lambda: Smoothing parameter for GAE (lambda in GAE-lambda).
        entropy_coefficient: Weight of entropy regularization in policy loss.
        value_loss_coefficient: Weight of value function loss.
        value_clip: Clip radius for the value loss. None keeps the half square error.
        temperature: The only sampling and PPO log-prob temperature.
        advantage_normalization: Normalize advantages to zero-mean, unit-variance.
    """

    ppo_epsilon: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="PPO clipping ratio (epsilon in clipped surrogate objective)",
    )
    target_kl: float = Field(
        default=0.1,
        gt=0.0,
        description="Target KL divergence (policy vs. reference). Stop early if exceeded.",
    )
    kl_coefficient: float = Field(
        default=0.1,
        ge=0.0,
        description="Initial coefficient for the PPO KL penalty. Not used by DPO.",
    )
    kl_estimator: Literal["k1", "k2", "k3"] = Field(
        default="k2",
        description=(
            "Per-token KL estimator on sampled tokens. lr = log p_ref - log p_policy. "
            "k1 = -lr: unbiased value, expected loss gradient 0. Config validation rejects it. "
            "It belongs in the reward (reward minus beta * k1), which is not implemented. "
            "k2 = 0.5 * lr^2: biased value, gradient of KL(policy || reference). Default. "
            "k3 = exp(lr) - 1 - lr: unbiased nonnegative value, gradient of "
            "KL(reference || policy), the reverse direction GRPO uses."
        ),
    )

    @field_validator("kl_estimator")
    @classmethod
    def reject_k1_loss_estimator(cls, value: str) -> str:
        """k1 is a legal name and an illegal loss term. Same message as the trainer."""
        if value == "k1":
            raise ValueError(K1_LOSS_REJECTED)
        return value

    dpo_beta: float = Field(
        default=0.1,
        gt=0.0,
        description=(
            "DPO temperature. The implicit reward is beta * (log π(y|x) - log π_ref(y|x)). "
            "Must be > 0. This is not kl_coefficient."
        ),
    )
    gamma: float = Field(
        default=0.99,
        ge=0.0,
        le=1.0,
        description="Discount factor for future rewards in advantage estimation",
    )
    gae_lambda: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="Smoothing parameter for Generalized Advantage Estimation (lambda)",
    )
    entropy_coefficient: float = Field(
        default=0.01,
        ge=0.0,
        description="Weight of entropy regularization (prevents policy collapse)",
    )
    value_loss_coefficient: float = Field(
        default=0.5,
        ge=0.0,
        description="Weight of value function loss in total objective",
    )
    value_clip: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Value-loss clip radius c. V_clip = V_old + clip(V - V_old, -c, c). "
            "None and a set radius both use coefficient * mean(0.5 * squared error). "
            "When set, must be >= 0. This is not ppo_epsilon."
        ),
    )
    temperature: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "The only temperature. RolloutGenerator reads this field and records "
            "it on the rollout. It has no temperature argument. train_step divides "
            "policy and reference logits by its own copy of this field before "
            "gather_logprobs and before the entropy, and raises when the recorded "
            "rollout temperature differs. The first-step ratio is 1 when the weights "
            "have not moved. Must be > 0. This is not dpo_beta."
        ),
    )
    advantage_normalization: bool = Field(
        default=True,
        description="Normalize advantages to zero-mean, unit-variance",
    )


# Hub dataset API ``sha`` for Anthropic/hh-rlhf, looked up 2026-12-10.
# ``lastModified`` was 2023-05-26T18:47:34.000Z. ``gated`` was false.
# The datasets server on that date reported the default config as
# ``chosen`` and ``rejected`` strings: train 160800 rows, test 8552.
# Those strings are ``\n\nHuman:`` / ``\n\nAssistant:`` transcripts.
HH_RLHF_DATASET = "Anthropic/hh-rlhf"
HH_RLHF_REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
# Stored slice. Not a measured sample size. The loader draws both
# sets from one split after it drops bad rows, so the counts are the
# sizes of those two sets, not a count of raw Hub rows.
HH_RLHF_SLICE_SIZE = 1024
HH_RLHF_HELD_OUT_SIZE = 128


class DatasetConfig(BaseConfig):
    """Dataset and data loading configuration.

    ``load_preferences`` reads ``dataset_name``, ``dataset_revision``,
    ``dataset_split``, ``slice_size``, ``dev_size``, ``held_out_size``,
    and ``max_seq_length``. ``load_hub_split`` reads
    ``preprocessing_num_workers``. The shuffle seed is
    ``TrainingConfig.seed``. ``batch_size`` is read by the trainers.
    ``dataset_revision`` is a 40-character commit SHA. The loader rejects
    any other string, including ``main``. ``slice_size``, ``dev_size``,
    and ``held_out_size`` are the seeded train slice, the dev split, and
    the disjoint held-out set. Kept rows are train, then held-out, then
    dev. ``dev_size`` defaults to 0, which leaves the dev split empty and
    keeps the held-out set immediately after the train slice. A non-zero
    ``dev_size`` does not move the train slice or the held-out set.
    ``max_seq_length`` is the templated length above which a
    row is dropped. It is not a truncation length.
    ``preprocessing_num_workers`` is ``num_proc`` on the Hub load. ``0``
    leaves that argument unset.

    Attributes:
        dataset_name: Hugging Face dataset id.
        dataset_revision: Pinned commit SHA of that dataset.
        dataset_split: Which Hub split to load. The held-out set is drawn
            from this split. It is not a second Hub split.
        slice_size: How many kept rows go in the train slice.
        dev_size: How many kept rows go in the dev split, after the train
            slice and the held-out set. 0 leaves that split empty.
        held_out_size: How many other kept rows go in the held-out set.
        batch_size: Batch size for training.
        max_seq_length: Drop a row whose templated prompt or completion
            is longer than this. Do not truncate it.
        preprocessing_num_workers: Workers for the Hub load. 0 omits
            ``num_proc``.
    """

    dataset_name: str = Field(
        default=HH_RLHF_DATASET,
        description="Hugging Face dataset id",
    )
    dataset_revision: str = Field(
        default=HH_RLHF_REVISION,
        description=(
            "Pinned Hugging Face revision of the dataset. A 40-character "
            "lowercase commit SHA. load_preferences rejects any other string, "
            "including main."
        ),
    )
    dataset_split: str = Field(
        default="train",
        description=(
            "Hub split to load. The train slice and the held-out set are both "
            "drawn from this split."
        ),
    )
    slice_size: int = Field(
        default=HH_RLHF_SLICE_SIZE,
        ge=1,
        description=(
            "Kept rows in the seeded train slice. Drawn after mismatched "
            "prefixes and over-length rows are dropped."
        ),
    )
    dev_size: int = Field(
        default=0,
        ge=0,
        description=(
            "Kept rows in the seeded dev split. Placed after the train "
            "slice and the held-out set. 0 leaves the split empty, so "
            "the held-out set stays the next kept rows after train."
        ),
    )
    held_out_size: int = Field(
        default=HH_RLHF_HELD_OUT_SIZE,
        ge=1,
        description=(
            "Kept rows in the seeded held-out set. Disjoint from the train "
            "slice and the dev split. Drawn from the same Hub split."
        ),
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        description="Batch size for training",
    )
    max_seq_length: int = Field(
        default=512,
        ge=1,
        description=(
            "Drop a row whose chat-template prompt or completion is longer "
            "than this. The loader does not truncate, because a slice can "
            "cut the turn-ending token."
        ),
    )
    preprocessing_num_workers: int = Field(
        default=4,
        ge=0,
        description="Workers passed as num_proc to the Hub load. 0 omits num_proc.",
    )


class TrainingConfig(BaseConfig):
    """Complete training configuration combining all sub-configs.

    This is the top-level configuration object that orchestrates all aspects
    of RLHF/DPO training. It aggregates model, optimization, alignment, and
    dataset configurations into a single, serializable object.

    Attributes:
        output_dir: Directory for checkpoints, logs, and outputs.
        seed: Random seed for reproducibility.
        checkpoint_path: File path of the training checkpoint. None writes none.
        model: Model ids.
        optimization: Learning rate, weight decay, the gradient clip, and DPO accumulation.
        alignment: RLHF/DPO hyperparameters.
        dataset: Dataset and batch settings.
    """

    output_dir: str = Field(
        default="./outputs",
        description="Directory for saving checkpoints and logs",
    )
    seed: int = Field(
        default=42,
        ge=0,
        description="Random seed for reproducibility across runs",
    )
    checkpoint_path: str | None = Field(
        default=None,
        description=(
            "File path of the training checkpoint. None writes none. "
            "Set a path on Google Drive for a Colab run, or a path on a "
            "Modal Volume. This repo does not mount either one."
        ),
    )
    model: ModelConfig = Field(
        default_factory=ModelConfig,
        description="Model architecture and paths configuration",
    )
    optimization: OptimizationConfig = Field(
        default_factory=OptimizationConfig,
        description="Optimizer and learning rate configuration",
    )
    alignment: AlignmentConfig = Field(
        default_factory=AlignmentConfig,
        description="RLHF/DPO hyperparameters configuration",
    )
    dataset: DatasetConfig = Field(
        default_factory=DatasetConfig,
        description="Dataset and data loading configuration",
    )

    @field_validator("checkpoint_path")
    @classmethod
    def checkpoint_path_is_a_file(cls, value: str | None) -> str | None:
        """None skips the write. A blank string is not a path."""
        if value is None:
            return None
        if not isinstance(value, str) or value.strip() == "":
            raise ValueError("checkpoint_path must be a file path or None")
        return value

    @classmethod
    def from_yaml(cls: type["TrainingConfig"], path: str | Path) -> "TrainingConfig":
        """Load configuration from YAML file.

        YAML structure should mirror the nested configuration classes.

        Args:
            path: Path to YAML configuration file.

        Returns:
            TrainingConfig instance with loaded values.

        Example:
            >>> config = TrainingConfig.from_yaml("configs/default.yaml")
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path) as f:
            data = yaml.safe_load(f)

        if data is None:
            raise ValueError(f"YAML file is empty: {path}")

        return cls(**data)

    def to_yaml(self: "TrainingConfig", path: str | Path) -> None:
        """Save configuration to YAML file.

        Args:
            path: File path where YAML configuration will be saved.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = self.model_dump()
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def toy_mode(cls: type["TrainingConfig"]) -> "TrainingConfig":
        """Small stored defaults for local tests.

        The policy id is ``distilgpt2`` and ``policy_model_revision`` is
        empty. ``load_policy`` rejects that empty revision. The dataset
        id is ``Anthropic/hh-rlhf`` at ``HH_RLHF_REVISION``, with slice
        ``HH_RLHF_SLICE_SIZE`` and held-out ``HH_RLHF_HELD_OUT_SIZE``.
        The batch size is 8 and ``max_seq_length`` is 256. These are
        stored defaults. They are not a measured run. The tiny commands
        do not call ``load_preferences``. There is no reference model id.

        Returns:
            TrainingConfig with the toy overrides applied.
        """
        return cls(
            output_dir="./outputs/toy_run",
            seed=42,
            model=ModelConfig(
                policy_model_id="distilgpt2",
                policy_model_revision="",
                dtype="float32",
            ),
            optimization=OptimizationConfig(
                learning_rate=5e-5,
                weight_decay=0.01,
                max_grad_norm=1.0,
            ),
            alignment=AlignmentConfig(
                ppo_epsilon=0.2,
                target_kl=0.1,
                kl_coefficient=0.05,
                kl_estimator="k2",
                dpo_beta=0.1,
                gamma=0.99,
                gae_lambda=0.95,
                entropy_coefficient=0.01,
                value_loss_coefficient=0.5,
                value_clip=None,
                temperature=1.0,
                advantage_normalization=True,
            ),
            dataset=DatasetConfig(
                dataset_name=HH_RLHF_DATASET,
                dataset_revision=HH_RLHF_REVISION,
                dataset_split="train",
                slice_size=HH_RLHF_SLICE_SIZE,
                dev_size=0,
                held_out_size=HH_RLHF_HELD_OUT_SIZE,
                batch_size=8,
                max_seq_length=256,
                preprocessing_num_workers=0,
            ),
        )

    @classmethod
    def default_config(cls: type["TrainingConfig"]) -> "TrainingConfig":
        """Build the default TrainingConfig.

        The policy id is ``Qwen/Qwen2.5-0.5B-Instruct``. The revision
        ``7ae557604adf67be50417f59c2c2f167def9a775`` is the ``sha`` field
        from the Hugging Face model API, looked up on 2026-11-30. That
        response's ``lastModified`` was 2024-09-25T12:32:56Z, and the
        model was not gated. This is a stored default. It is not a
        measured run. ``train-sft``, ``train-reward``, and ``run-dpo``
        read it when given ``--config configs/default.yaml``. The dataset id is ``Anthropic/hh-rlhf`` at
        ``HH_RLHF_REVISION``, looked up on 2026-12-10. The stored slice
        is ``HH_RLHF_SLICE_SIZE`` and the held-out set is
        ``HH_RLHF_HELD_OUT_SIZE``. The same three commands pass it to
        ``load_preferences``. ``run-ppo`` reads neither yet. There is no
        reference model id.

        Returns:
            TrainingConfig.
        """
        return cls(
            output_dir="./outputs/rlpost_default_run",
            seed=42,
            model=ModelConfig(
                policy_model_id="Qwen/Qwen2.5-0.5B-Instruct",
                policy_model_revision="7ae557604adf67be50417f59c2c2f167def9a775",
                dtype="float32",
            ),
            optimization=OptimizationConfig(
                learning_rate=2e-5,
                weight_decay=0.01,
                max_grad_norm=1.0,
            ),
            alignment=AlignmentConfig(
                ppo_epsilon=0.2,
                target_kl=0.1,
                kl_coefficient=0.1,
                kl_estimator="k2",
                dpo_beta=0.1,
                gamma=0.99,
                gae_lambda=0.95,
                entropy_coefficient=0.01,
                value_loss_coefficient=0.5,
                value_clip=None,
                temperature=1.0,
                advantage_normalization=True,
            ),
            dataset=DatasetConfig(
                dataset_name=HH_RLHF_DATASET,
                dataset_revision=HH_RLHF_REVISION,
                dataset_split="train",
                slice_size=HH_RLHF_SLICE_SIZE,
                dev_size=0,
                held_out_size=HH_RLHF_HELD_OUT_SIZE,
                batch_size=32,
                max_seq_length=512,
                preprocessing_num_workers=4,
            ),
        )


def reject_gradient_accumulation(config: TrainingConfig, command: str) -> None:
    """Raise when a non-DPO command is asked to accumulate gradients.

    ``run-dpo`` splits one optimizer batch into
    ``optimization.gradient_accumulation_steps`` micro-batches. ``train-sft``,
    ``train-reward``, and ``run-ppo`` read the same field and reject a value
    above 1. A value of 1 is the single batch those commands already step.
    Leaving the field unread would accept it and ignore it.
    """
    steps = config.optimization.gradient_accumulation_steps
    if steps > 1:
        raise ValueError(
            f"{command} does not accumulate gradients. "
            f"gradient_accumulation_steps is {steps}. Set it to 1, or use run-dpo."
        )
