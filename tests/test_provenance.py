"""``run.json`` provenance: git state, library versions, device, dtype, and source.

The git tests build a repository in ``tmp_path``. They do not read this
checkout, so a local uncommitted change does not decide the result.
"""

from __future__ import annotations

import shutil
import subprocess
from importlib import metadata
from pathlib import Path

import pytest
import torch

from rlpost.config import TrainingConfig
from rlpost.provenance import TINY_SOURCE, git_state, hf_source, run_provenance

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    (repo / ".gitignore").write_text("outputs/\n")
    (repo / "code.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_clean_checkout_records_the_sha_and_not_dirty(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    state = git_state(repo)
    assert state == {"git_sha": _git(repo, "rev-parse", "HEAD"), "git_dirty": False}
    assert len(state["git_sha"]) == 40


def test_ignored_output_does_not_make_it_dirty(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "outputs").mkdir()
    (repo / "outputs" / "run.json").write_text("{}\n")
    assert git_state(repo)["git_dirty"] is False


def test_modified_or_untracked_file_is_dirty(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "code.py").write_text("x = 2\n")
    assert git_state(repo)["git_dirty"] is True
    _git(repo, "checkout", "--", "code.py")
    assert git_state(repo)["git_dirty"] is False
    (repo / "new.py").write_text("y = 1\n")
    assert git_state(repo)["git_dirty"] is True


def test_outside_a_checkout_both_are_none(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert git_state(plain) == {"git_sha": None, "git_dirty": None}


def test_versions_device_and_dtype_are_read(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1).to(torch.float64)
    record = run_provenance(model, repo_dir=_repo(tmp_path))
    assert record["torch_version"] == metadata.version("torch")
    assert record["transformers_version"] == metadata.version("transformers")
    assert record["device"] == "cpu"
    assert record["dtype"] == "float64"
    assert record["git_dirty"] is False


def test_missing_trl_is_none_not_a_guess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    real = metadata.version

    def fake(name: str) -> str:
        if name == "trl":
            raise metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(metadata, "version", fake)
    record = run_provenance(torch.nn.Linear(1, 1), repo_dir=tmp_path)
    assert record["trl_version"] is None


def test_hf_source_reads_the_config_and_the_dataset_record(tmp_path: Path) -> None:
    config = TrainingConfig()
    config.model.policy_model_id = str(tmp_path)
    config.model.policy_model_revision = "a" * 40
    config.model.dtype = "bfloat16"
    record = {"dataset_name": "d", "rows_examined": 3}
    source = hf_source(config, record)
    assert source == {
        "kind": "hf",
        "model_id": str(tmp_path),
        "model_revision": "a" * 40,
        "model_dtype": "bfloat16",
        "model_is_local_dir": True,
        "dataset": record,
    }
    config.model.policy_model_id = "org/not-a-directory-here"
    assert hf_source(config, record)["model_is_local_dir"] is False
    assert TINY_SOURCE == {"kind": "tiny"}
