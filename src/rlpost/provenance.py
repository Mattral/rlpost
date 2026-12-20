"""What a run was: the code, the libraries, the device, the model, and the data.

``run_provenance`` reads the git commit of the checkout that holds this
package, whether that checkout has uncommitted changes, the torch,
transformers, and trl versions, and the device and dtype of the model's
parameters. ``hf_source`` records the model id and revision and the
dataset record from ``dataset_run_record``. The SFT, reward, and DPO loops
write both into ``run.json``. Every value is read at run time. None is
typed in.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path

from torch import nn

from rlpost.config import TrainingConfig

_PACKAGE_DIR = Path(__file__).resolve().parent

TINY_SOURCE: dict[str, object] = {"kind": "tiny"}


def _git(repo_dir: Path, *args: str) -> str | None:
    """Output of one git command in ``repo_dir``, or ``None`` when it fails."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def git_state(repo_dir: str | Path | None = None) -> dict[str, object]:
    """``git_sha`` and ``git_dirty`` for the checkout that holds ``repo_dir``.

    ``repo_dir`` defaults to this package's directory, so the record names
    the code that ran, not the shell's working directory. ``git_dirty`` is
    true when ``git status --porcelain`` lists anything: a modified tracked
    file or an untracked file that ``.gitignore`` does not cover. Outside a
    git checkout, or without git, both values are ``None``. They are not
    guessed.
    """
    where = _PACKAGE_DIR if repo_dir is None else Path(repo_dir)
    sha = _git(where, "rev-parse", "HEAD")
    if sha is None:
        return {"git_sha": None, "git_dirty": None}
    status = _git(where, "status", "--porcelain")
    return {
        "git_sha": sha.strip(),
        "git_dirty": None if status is None else status.strip() != "",
    }


def _version(name: str) -> str | None:
    """Installed version of ``name``, or ``None`` when it is not installed.

    trl is a test extra, not a runtime dependency, so a run can lack it.
    """
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run_provenance(model: nn.Module, *, repo_dir: str | Path | None = None) -> dict[str, object]:
    """Git state, library versions, and the model's device and dtype.

    ``device`` and ``dtype`` come from the first parameter of ``model``.
    The loops do not move a model, so this is where the run happened.
    """
    parameter = next(model.parameters(), None)
    if parameter is None:
        raise ValueError("model has no parameters")
    return {
        **git_state(repo_dir),
        "torch_version": _version("torch"),
        "transformers_version": _version("transformers"),
        "trl_version": _version("trl"),
        "device": str(parameter.device),
        "dtype": str(parameter.dtype).removeprefix("torch."),
    }


def hf_source(config: TrainingConfig, dataset_record: Mapping[str, object]) -> dict[str, object]:
    """The model and dataset a ``--model`` / ``--dataset`` run read.

    ``model_id``, ``model_revision``, and ``model_dtype`` are the config
    values ``load_policy`` read. ``model_is_local_dir`` is true when the id
    is a directory on disk. ``from_pretrained`` does not check a revision
    against a local directory, so for a local id the revision is what was
    passed, not something that was verified. ``dataset`` is
    ``dataset_record``, the output of ``dataset.dataset_run_record``:
    id, revision, split, sizes, seed,
    ``max_seq_length``, ``rows_seen``, ``rows_examined``, and every drop
    counter. Drop counts cover the examined rows only.
    """
    if not isinstance(config, TrainingConfig):
        raise TypeError(f"config must be TrainingConfig, got {type(config).__name__}")
    model_id = config.model.policy_model_id
    return {
        "kind": "hf",
        "model_id": model_id,
        "model_revision": config.model.policy_model_revision,
        "model_dtype": config.model.dtype,
        "model_is_local_dir": Path(model_id).is_dir(),
        "dataset": dict(dataset_record),
    }
