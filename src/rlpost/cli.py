"""Command-line interface (CLI) for RLHF training pipelines.

Provides:
- train-sft: SFT on tiny_lm with ``--tiny``, or on a pinned Hugging Face
  model and the HH-RLHF train slice with ``--model``, ``--dataset``, and
  ``--config``.
- train-reward: Reward model, with the same two modes.
- run-dpo: DPO, with the same two modes.
- run-ppo: PPO on tiny_lm when ``--tiny`` is set. Does not download a model.

``--tiny`` does not download a model. ``--model`` goes through
``load_policy`` and ``--dataset`` through ``load_preferences``. Both read
their revision pins and sizes from the ``--config`` YAML.
"""

import logging
from typing import TYPE_CHECKING, Optional

import typer
from rich.console import Console

from rlpost.config import TrainingConfig

if TYPE_CHECKING:
    from rlpost.dataset import LoadedPreferences
    from rlpost.hf_load import LoadedPolicy

logger = logging.getLogger(__name__)
console = Console()

app = typer.Typer(
    name="rlpost",
    help=(
        "SFT, reward-model, PPO, and DPO commands. "
        "--tiny trains tiny_lm and does not download a model."
    ),
)


def setup_logging(verbose: bool = False) -> None:
    """Setup console logging.

    Args:
        verbose: If True, set DEBUG level; otherwise INFO
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def _check_mode(
    command: str,
    *,
    tiny: bool,
    model: Optional[str],
    dataset: Optional[str],
    config: Optional[str],
) -> None:
    """``--tiny`` alone, or ``--model``, ``--dataset``, and ``--config`` together."""
    real = (model, dataset, config)
    if tiny and any(value is not None for value in real):
        raise typer.BadParameter(
            f"{command} --tiny trains tiny_lm. Do not pass --model, --dataset, or --config with it."
        )
    if not tiny and all(value is None for value in real):
        raise typer.BadParameter(
            f"Pass --tiny, or --model, --dataset, and --config. {command} does not "
            "pick a model on its own."
        )
    if not tiny and any(value is None for value in real):
        raise typer.BadParameter("--model, --dataset, and --config go together.")


def _check_run_options(
    *,
    output_dir: Optional[str],
    steps: int,
    batch_size: Optional[int],
    seed: Optional[int],
    checkpoint: Optional[str],
    resume: bool,
) -> None:
    if output_dir is None:
        raise typer.BadParameter("--output-dir is required")
    if isinstance(steps, bool) or steps < 1:
        raise typer.BadParameter("--steps must be an int >= 1")
    if batch_size is not None and (isinstance(batch_size, bool) or batch_size < 1):
        raise typer.BadParameter("--batch-size must be an int >= 1")
    if resume and checkpoint is None:
        raise typer.BadParameter("--resume needs --checkpoint")
    if seed is not None and (isinstance(seed, bool) or seed < 0):
        raise typer.BadParameter("--seed must be an int >= 0")


def _check_device(device: str) -> None:
    """``cpu`` or ``cuda``. Availability is checked when the device is opened."""
    if device not in ("cpu", "cuda"):
        raise typer.BadParameter("--device must be cpu or cuda")


def _open_device(device: str):
    """The device named by ``--device``. ``cuda`` raises when CUDA is absent."""
    from rlpost.device import resolve_device

    return resolve_device(device)


_DEVICE_HELP = (
    "cpu or cuda. The model is moved here before the optimizer is built, "
    "and each batch is copied onto it. cuda requires a CUDA build of torch."
)


def hf_run_config(
    config_path: str,
    *,
    model: str,
    dataset: str,
    output_dir: str,
    seed: Optional[int],
    batch_size: Optional[int],
    checkpoint: Optional[str],
) -> TrainingConfig:
    """The YAML at ``config_path``, with the command-line values on top.

    ``--model`` replaces ``model.policy_model_id`` and ``--dataset``
    replaces ``dataset.dataset_name``. Their revision pins, the dtype, the
    split, the slice and held-out sizes, ``max_seq_length``, and the
    optimizer settings stay as the YAML has them. ``--seed`` and
    ``--batch-size`` replace the YAML values only when they are passed.
    An unknown YAML key raises.
    """
    config = TrainingConfig.from_yaml(config_path)
    config.model.policy_model_id = model
    config.dataset.dataset_name = dataset
    config.output_dir = output_dir
    config.checkpoint_path = checkpoint
    if seed is not None:
        config.seed = seed
    if batch_size is not None:
        config.dataset.batch_size = batch_size
    return config


def load_hf_run(
    config: TrainingConfig,
) -> tuple["LoadedPolicy", "LoadedPreferences", dict[str, object]]:
    """Load the pinned policy, then the preference slice with its tokenizer.

    Returns ``(policy, preferences, source)``. ``policy`` is the
    ``LoadedPolicy`` from ``load_policy``. ``preferences`` is the
    ``LoadedPreferences`` from ``load_preferences``. ``source`` is
    ``provenance.hf_source`` for ``run.json``.
    """
    from rlpost.dataset import dataset_run_record, load_preferences
    from rlpost.hf_load import load_policy
    from rlpost.provenance import hf_source

    policy = load_policy(config.model)
    preferences = load_preferences(config, policy.tokenizer)
    return policy, preferences, hf_source(config, dataset_run_record(preferences))


_MODEL_HELP = "Hugging Face model id or local directory, loaded with load_policy. Needs --dataset and --config."
_DATASET_HELP = "Hugging Face dataset id or local directory, read with load_preferences. Needs --model and --config."
_CONFIG_HELP = "TrainingConfig YAML: revision pins, dtype, split, slice sizes, and optimizer. Needs --model and --dataset."


@app.command()
def train_sft(
    output_dir: Optional[str] = typer.Option(
        None,
        "--output-dir",
        help="Directory for run.json. Required.",
    ),
    tiny: bool = typer.Option(
        False,
        "--tiny",
        help="Train tiny_lm. Does not download a model.",
    ),
    model: Optional[str] = typer.Option(None, "--model", help=_MODEL_HELP),
    dataset: Optional[str] = typer.Option(None, "--dataset", help=_DATASET_HELP),
    config: Optional[str] = typer.Option(None, "--config", help=_CONFIG_HELP),
    steps: int = typer.Option(
        1,
        "--steps",
        help="SFT updates to take in this call. At least 1.",
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size",
        help="Rows per update. Default 4 with --tiny, the YAML value otherwise.",
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="TrainingConfig.seed. Default 42 with --tiny, the YAML value otherwise.",
    ),
    checkpoint: Optional[str] = typer.Option(
        None,
        "--checkpoint",
        help="Checkpoint file written at the end of this call.",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Load --checkpoint before the first step.",
    ),
    device: str = typer.Option("cpu", "--device", help=_DEVICE_HELP),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Enable debug logging",
    ),
) -> None:
    """Train SFT on tiny_lm, or on a pinned model and the HH-RLHF slice.

    ``--tiny`` builds one tiny Llama and trains it on a fixed list of
    prompt and completion strings. It does not download a model.

    ``--model``, ``--dataset``, and ``--config`` load the policy with
    ``load_policy`` and the train slice with ``load_preferences``. Each row
    is the chat-template prompt plus the chosen completion. The rejected
    completion is not read. ``data_loss_before`` and ``data_loss_after``
    are measured on the held-out set.

    The loss ignores prompt tokens in both modes. Pass ``--checkpoint`` to
    write a checkpoint at the end, and ``--resume`` to load that file first.
    ``--device`` is ``cpu`` or ``cuda``. The policy is moved there before
    AdamW is built.

    Example:
        python -m rlpost.cli train-sft --tiny --steps 2 --output-dir ./outputs/sft
    """
    setup_logging(verbose)
    _check_mode("train-sft", tiny=tiny, model=model, dataset=dataset, config=config)
    _check_run_options(
        output_dir=output_dir,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        checkpoint=checkpoint,
        resume=resume,
    )
    _check_device(device)

    from torch.optim import AdamW

    from rlpost.batching import chat_completions, string_completions
    from rlpost.provenance import TINY_SOURCE
    from rlpost.sft_engine import TINY_SFT_ROWS, run_sft_training, tiny_sft_config
    from rlpost.tiny_lm import TinyCharTokenizer, tiny_causal_lm

    try:
        placed = _open_device(device)
        if tiny:
            train_config = tiny_sft_config(
                output_dir=output_dir,
                seed=42 if seed is None else seed,
                batch_size=4 if batch_size is None else batch_size,
                checkpoint_path=checkpoint,
            )
            policy = tiny_causal_lm(train_config.seed)
            collate = string_completions(
                TinyCharTokenizer(),
                max_length=train_config.dataset.max_seq_length,
                pad_token_id=TinyCharTokenizer.pad_token_id,
            )
            rows = eval_rows = TINY_SFT_ROWS
            source = TINY_SOURCE
        else:
            train_config = hf_run_config(
                config,
                model=model,
                dataset=dataset,
                output_dir=output_dir,
                seed=seed,
                batch_size=batch_size,
                checkpoint=checkpoint,
            )
            loaded, preferences, source = load_hf_run(train_config)
            policy = loaded.policy
            collate = chat_completions(
                loaded.tokenizer,
                max_length=train_config.dataset.max_seq_length,
                pad_token_id=loaded.pad_token_id,
            )
            rows = preferences.train
            eval_rows = preferences.held_out
            del loaded
        policy.to(placed)
        optimizer = AdamW(
            policy.parameters(),
            lr=train_config.optimization.learning_rate,
            weight_decay=train_config.optimization.weight_decay,
        )
        result = run_sft_training(
            policy,
            optimizer,
            train_config,
            steps,
            rows,
            collate,
            eval_rows=eval_rows,
            source=source,
            resume_from=checkpoint if resume else None,
        )
        console.print(
            f"[green]train-sft finished[/green] step={result.step} "
            f"loss={result.losses[-1]:.6f}\n"
            f"  run: {result.output_path}"
        )
        if result.checkpoint_path is not None:
            console.print(f"  checkpoint: {result.checkpoint_path}")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]", style="bold")
        raise typer.Exit(1)


@app.command()
def train_reward(
    output_dir: Optional[str] = typer.Option(
        None,
        "--output-dir",
        help="Directory for run.json. Required.",
    ),
    tiny: bool = typer.Option(
        False,
        "--tiny",
        help="Train tiny_lm. Does not download a model.",
    ),
    model: Optional[str] = typer.Option(None, "--model", help=_MODEL_HELP),
    dataset: Optional[str] = typer.Option(None, "--dataset", help=_DATASET_HELP),
    config: Optional[str] = typer.Option(None, "--config", help=_CONFIG_HELP),
    steps: int = typer.Option(
        1,
        "--steps",
        help="Reward updates to take in this call. At least 1.",
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size",
        help="Pairs per update. Default 4 with --tiny, the YAML value otherwise.",
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="TrainingConfig.seed. Default 42 with --tiny, the YAML value otherwise.",
    ),
    checkpoint: Optional[str] = typer.Option(
        None,
        "--checkpoint",
        help="Checkpoint file written at the end of this call.",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Load --checkpoint before the first step.",
    ),
    device: str = typer.Option("cpu", "--device", help=_DEVICE_HELP),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Enable debug logging",
    ),
) -> None:
    """Train a reward model on tiny_lm, or on a pinned model and the HH-RLHF slice.

    ``--tiny`` builds one tiny sequence scorer and trains it on a fixed
    list of preference pairs. It does not download a model.

    ``--model``, ``--dataset``, and ``--config`` load the policy with
    ``load_policy`` and wrap it in ``CausalLMRewardModel``: its transformer
    body and a linear head on the last attended token. The pairs are the
    train slice from ``load_preferences``. The margins are measured on the
    held-out set.

    The loss is ``-log sigmoid(r_chosen - r_rejected)``. Pass
    ``--checkpoint`` to write a checkpoint at the end, and ``--resume`` to
    load that file first. ``--device`` is ``cpu`` or ``cuda``. The scorer
    is moved there before AdamW is built. A loaded policy is moved before
    ``CausalLMRewardModel`` creates the head.

    Example:
        python -m rlpost.cli train-reward --tiny --steps 2 --output-dir ./outputs/reward
    """
    setup_logging(verbose)
    _check_mode("train-reward", tiny=tiny, model=model, dataset=dataset, config=config)
    _check_run_options(
        output_dir=output_dir,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        checkpoint=checkpoint,
        resume=resume,
    )
    _check_device(device)

    from torch.optim import AdamW

    from rlpost.batching import chat_pairs, string_pairs
    from rlpost.provenance import TINY_SOURCE
    from rlpost.reward_engine import (
        TINY_REWARD_PAIRS,
        CausalLMRewardModel,
        run_reward_training,
        tiny_reward_config,
    )
    from rlpost.tiny_lm import TinyCharTokenizer, tiny_reward_model

    try:
        placed = _open_device(device)
        if tiny:
            train_config = tiny_reward_config(
                output_dir=output_dir,
                seed=42 if seed is None else seed,
                batch_size=4 if batch_size is None else batch_size,
                checkpoint_path=checkpoint,
            )
            scorer = tiny_reward_model(train_config.seed)
            collate = string_pairs(
                TinyCharTokenizer(),
                max_length=train_config.dataset.max_seq_length,
                pad_token_id=TinyCharTokenizer.pad_token_id,
            )
            rows = eval_rows = TINY_REWARD_PAIRS
            source = TINY_SOURCE
            scorer.to(placed)
        else:
            train_config = hf_run_config(
                config,
                model=model,
                dataset=dataset,
                output_dir=output_dir,
                seed=seed,
                batch_size=batch_size,
                checkpoint=checkpoint,
            )
            loaded, preferences, source = load_hf_run(train_config)
            loaded.policy.to(placed)
            scorer = CausalLMRewardModel(loaded.policy, train_config.seed)
            collate = chat_pairs(
                loaded.tokenizer,
                max_length=train_config.dataset.max_seq_length,
                pad_token_id=loaded.pad_token_id,
            )
            rows = preferences.train
            eval_rows = preferences.held_out
            del loaded
        optimizer = AdamW(
            scorer.parameters(),
            lr=train_config.optimization.learning_rate,
            weight_decay=train_config.optimization.weight_decay,
        )
        result = run_reward_training(
            scorer,
            optimizer,
            train_config,
            steps,
            rows,
            collate,
            eval_rows=eval_rows,
            source=source,
            resume_from=checkpoint if resume else None,
        )
        console.print(
            f"[green]train-reward finished[/green] step={result.step} "
            f"loss={result.losses[-1]:.6f}\n"
            f"  run: {result.output_path}"
        )
        if result.checkpoint_path is not None:
            console.print(f"  checkpoint: {result.checkpoint_path}")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]", style="bold")
        raise typer.Exit(1)


@app.command()
def run_ppo(
    output_dir: Optional[str] = typer.Option(
        None,
        "--output-dir",
        help="Directory for run.json. Required with --tiny.",
    ),
    tiny: bool = typer.Option(
        False,
        "--tiny",
        help="Train tiny_lm on CPU. Does not download a model.",
    ),
    steps: int = typer.Option(
        1,
        "--steps",
        help="PPO updates to take in this call. At least 1.",
    ),
    batch_size: int = typer.Option(
        4,
        "--batch-size",
        help="Prompts per update.",
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="TrainingConfig.seed. Default 42.",
    ),
    checkpoint: Optional[str] = typer.Option(
        None,
        "--checkpoint",
        help="Checkpoint file written at the end of this call.",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Load --checkpoint before the first step.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Enable debug logging",
    ),
) -> None:
    """Train PPO on tiny_lm.

    ``--tiny`` builds one tiny Llama, a value head, and freezes a copy of
    the initial policy as the reference. It does not draw a second
    initialization. The prompts are a fixed list. The reward is the sum
    of token ids in the response window. Pass ``--checkpoint`` to write a
    checkpoint at the end, and ``--resume`` to load that file first. A
    Hugging Face model id is not loaded.

    Example:
        python -m rlpost.cli run-ppo --tiny --steps 2 --output-dir ./outputs/ppo
    """
    from torch.optim import AdamW

    from rlpost.ppo_engine import (
        TINY_PPO_PROMPTS,
        PPOTrainer,
        run_ppo_training,
        tiny_ppo_config,
    )
    from rlpost.repro import frozen_reference_copy
    from rlpost.tiny_lm import TinyCharTokenizer, tiny_causal_lm, tiny_value_model

    setup_logging(verbose)

    if not tiny:
        raise typer.BadParameter(
            "Pass --tiny. run-ppo trains tiny_lm on CPU and does not download a model."
        )
    if output_dir is None:
        raise typer.BadParameter("--output-dir is required")
    if isinstance(steps, bool) or steps < 1:
        raise typer.BadParameter("--steps must be an int >= 1")
    if isinstance(batch_size, bool) or batch_size < 1:
        raise typer.BadParameter("--batch-size must be an int >= 1")
    if resume and checkpoint is None:
        raise typer.BadParameter("--resume needs --checkpoint")
    run_seed = 42 if seed is None else seed
    if isinstance(run_seed, bool) or run_seed < 0:
        raise typer.BadParameter("--seed must be an int >= 0")

    try:
        train_config = tiny_ppo_config(
            output_dir=output_dir,
            seed=run_seed,
            batch_size=batch_size,
            checkpoint_path=checkpoint,
        )
        policy = tiny_causal_lm(train_config.seed)
        value = tiny_value_model(train_config.seed)
        reference = frozen_reference_copy(policy)
        optimizer = AdamW(
            list(policy.parameters()) + list(value.parameters()),
            lr=train_config.optimization.learning_rate,
            weight_decay=train_config.optimization.weight_decay,
        )
        trainer = PPOTrainer(
            train_config,
            policy_model=policy,
            value_model=value,
            reference_model=reference,
            optimizer=optimizer,
        )
        result = run_ppo_training(
            trainer,
            steps,
            TINY_PPO_PROMPTS,
            TinyCharTokenizer(),
            resume_from=checkpoint if resume else None,
        )
        console.print(
            f"[green]run-ppo finished[/green] step={result.step} "
            f"loss={result.losses[-1]:.6f}\n"
            f"  run: {result.output_path}"
        )
        if result.checkpoint_path is not None:
            console.print(f"  checkpoint: {result.checkpoint_path}")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]", style="bold")
        raise typer.Exit(1)


@app.command()
def run_dpo(
    output_dir: Optional[str] = typer.Option(
        None,
        "--output-dir",
        help="Directory for run.json. Required.",
    ),
    tiny: bool = typer.Option(
        False,
        "--tiny",
        help="Train tiny_lm. Does not download a model.",
    ),
    model: Optional[str] = typer.Option(None, "--model", help=_MODEL_HELP),
    dataset: Optional[str] = typer.Option(None, "--dataset", help=_DATASET_HELP),
    config: Optional[str] = typer.Option(None, "--config", help=_CONFIG_HELP),
    steps: int = typer.Option(
        1,
        "--steps",
        help="DPO updates to take in this call. At least 1.",
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size",
        help="Preference pairs per update. Default 4 with --tiny, the YAML value otherwise.",
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="TrainingConfig.seed. Default 42 with --tiny, the YAML value otherwise.",
    ),
    checkpoint: Optional[str] = typer.Option(
        None,
        "--checkpoint",
        help="Checkpoint file written at the end of this call.",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Load --checkpoint before the first step.",
    ),
    device: str = typer.Option("cpu", "--device", help=_DEVICE_HELP),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Enable debug logging",
    ),
) -> None:
    """Train DPO on tiny_lm, or on a pinned model and the HH-RLHF slice.

    ``--tiny`` builds one tiny Llama and tokenizes a fixed list of
    preference strings. It does not download a model.

    ``--model``, ``--dataset``, and ``--config`` load the policy with
    ``load_policy``, which turns dropout off, and the train slice with
    ``load_preferences``. Rows use the chat template.

    In both modes the reference is a frozen copy of the initial policy,
    not a second initialization, so the first loss is ln 2. Pass
    ``--checkpoint`` to write a checkpoint at the end, and ``--resume`` to
    load that file first. ``--device`` is ``cpu`` or ``cuda``. The policy
    and the reference are moved there before ``DPOTrainer`` builds AdamW.

    Example:
        python -m rlpost.cli run-dpo --tiny --steps 2 --output-dir ./outputs/dpo
    """
    setup_logging(verbose)
    _check_mode("run-dpo", tiny=tiny, model=model, dataset=dataset, config=config)
    _check_run_options(
        output_dir=output_dir,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        checkpoint=checkpoint,
        resume=resume,
    )
    _check_device(device)

    from rlpost.batching import chat_pairs, string_pairs
    from rlpost.dpo_engine import (
        TINY_DPO_PAIRS,
        DPOTrainer,
        run_dpo_training,
        tiny_dpo_config,
    )
    from rlpost.provenance import TINY_SOURCE
    from rlpost.repro import frozen_reference_copy
    from rlpost.tiny_lm import TinyCharTokenizer, tiny_causal_lm

    try:
        placed = _open_device(device)
        if tiny:
            train_config = tiny_dpo_config(
                output_dir=output_dir,
                seed=42 if seed is None else seed,
                batch_size=4 if batch_size is None else batch_size,
                checkpoint_path=checkpoint,
            )
            policy = tiny_causal_lm(train_config.seed)
            tokenizer = TinyCharTokenizer()
            pad_token_id = TinyCharTokenizer.pad_token_id
            collate = string_pairs(
                tokenizer,
                max_length=train_config.dataset.max_seq_length,
                pad_token_id=pad_token_id,
            )
            reference = frozen_reference_copy(policy)
            pairs = TINY_DPO_PAIRS
            source = TINY_SOURCE
        else:
            train_config = hf_run_config(
                config,
                model=model,
                dataset=dataset,
                output_dir=output_dir,
                seed=seed,
                batch_size=batch_size,
                checkpoint=checkpoint,
            )
            loaded, preferences, source = load_hf_run(train_config)
            policy = loaded.policy
            reference = loaded.reference
            tokenizer = loaded.tokenizer
            collate = chat_pairs(
                tokenizer,
                max_length=train_config.dataset.max_seq_length,
                pad_token_id=loaded.pad_token_id,
            )
            pairs = preferences.train
            del loaded
        policy.to(placed)
        reference.to(placed)
        trainer = DPOTrainer(
            train_config,
            policy_model=policy,
            reference_model=reference,
            tokenizer=tokenizer,
        )
        result = run_dpo_training(
            trainer,
            steps,
            pairs,
            collate,
            source=source,
            resume_from=checkpoint if resume else None,
        )
        console.print(
            f"[green]run-dpo finished[/green] step={result.step} "
            f"loss={result.losses[-1]:.6f}\n"
            f"  run: {result.output_path}"
        )
        if result.checkpoint_path is not None:
            console.print(f"  checkpoint: {result.checkpoint_path}")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]", style="bold")
        raise typer.Exit(1)


@app.callback()
def main(
    version: bool = typer.Option(
        None,
        "--version",
        help="Show version",
    ),
) -> None:
    """SFT, a reward model, PPO, and DPO.

    For detailed help on any command:
        python -m rlpost.cli COMMAND --help
    """
    if version:
        console.print("rlpost version 0.1.0")
        raise typer.Exit()


if __name__ == "__main__":
    app()
