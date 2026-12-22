"""``--model`` / ``--dataset`` runs of ``train-sft``, ``train-reward``, and ``run-dpo``.

Every command here reads a tiny Llama saved to ``tmp_path`` and HH-format
rows written to ``tmp_path/data/train.jsonl``. The subprocesses run with
the Hub and the datasets server switched off. N is 2. One process takes
4 steps. Another takes 2 and writes a checkpoint. A third, fresh process
loads it and takes 2 more. Losses and metrics use ``==``. Weights use
``torch.equal``.

The saved model has ``attention_dropout`` 0.5. The first DPO loss is
still ln 2, so the command's ``load_policy`` call turned dropout off.

The real ``Qwen/Qwen2.5-0.5B-Instruct`` plus ``Anthropic/hh-rlhf`` run is
``@pytest.mark.slow``. The default command does not collect it.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
import torch
import yaml
from datasets import Dataset
from tests.hf_fixtures import (
    FAKE_SHA,
    save_tiny_hf,
    tiny_tokenizer,
    write_config,
    write_hh_rows,
)

from rlpost.cli import hf_run_config
from rlpost.config import HH_RLHF_DATASET, HH_RLHF_REVISION, TrainingConfig
from rlpost.dataset import dataset_run_record, load_preferences

ROOT = Path(__file__).resolve().parents[1]
N = 2
SEED = 7

_QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Typer's error panel without colour codes, box characters, or line breaks.

    CI sets a colour terminal, and rich then colours each ``--flag`` in the
    message, so a plain substring check would miss it.
    """
    text = _ANSI.sub("", text)
    text = re.sub(r"[│╭╮╰╯─]", " ", text)
    return " ".join(text.split())


_PROVENANCE_KEYS = {
    "device",
    "dtype",
    "git_dirty",
    "git_sha",
    "torch_version",
    "transformers_version",
    "trl_version",
}


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    """A saved tiny model, local HH rows, and a YAML config."""
    return {
        "model": save_tiny_hf(tmp_path / "model"),
        "data": write_hh_rows(tmp_path / "data"),
        "config": write_config(tmp_path / "config.yaml", seed=SEED),
        "hf_home": tmp_path / "hf_home",
    }


def _env(hf_home: Path, *, offline: bool = True) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["HF_HOME"] = str(hf_home)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    return env


def _command(command: str, space: dict[str, Path], output_dir: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "rlpost.cli",
        command,
        "--model",
        str(space["model"]),
        "--dataset",
        str(space["data"]),
        "--config",
        str(space["config"]),
        "--output-dir",
        str(output_dir),
    ]


def _run(
    command: str,
    space: dict[str, Path],
    output_dir: Path,
    *,
    steps: int,
    checkpoint: Path,
    resume: bool,
) -> dict:
    """One fresh process. Returns the ``run.json`` it wrote."""
    argv = _command(command, space, output_dir) + [
        "--steps",
        str(steps),
        "--checkpoint",
        str(checkpoint),
    ]
    if resume:
        argv.append("--resume")
    proc = subprocess.run(
        argv,
        cwd=ROOT,
        env=_env(space["hf_home"]),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"{command} failed\n{proc.stdout}\n{proc.stderr}")
    return json.loads((output_dir / "run.json").read_text())


def _state(checkpoint: Path, name: str) -> dict[str, torch.Tensor]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return payload["models"][name]


def _resume_runs(command: str, space: dict[str, Path], tmp_path: Path) -> dict[str, object]:
    """4 steps in one process, and 2 plus 2 across two more."""
    full = tmp_path / f"{command}-full"
    half = tmp_path / f"{command}-half"
    full_ckpt = full / "ckpt.pt"
    half_ckpt = half / "ckpt.pt"
    full_run = _run(command, space, full, steps=2 * N, checkpoint=full_ckpt, resume=False)
    half_run = _run(command, space, half, steps=N, checkpoint=half_ckpt, resume=False)
    resume_run = _run(command, space, half, steps=N, checkpoint=half_ckpt, resume=True)
    assert full_run["step"] == 2 * N
    assert half_run["step"] == N
    assert resume_run["step"] == 2 * N
    assert half_run["losses"] == full_run["losses"][:N]
    assert half_run["metrics"] == full_run["metrics"][:N]
    assert resume_run["losses"] == full_run["losses"][N:]
    assert resume_run["metrics"] == full_run["metrics"][N:]
    return {
        "full": full_run,
        "half": half_run,
        "resume": resume_run,
        "full_ckpt": full_ckpt,
        "half_ckpt": half_ckpt,
    }


def _assert_equal_weights(left: Path, right: Path, name: str) -> dict[str, torch.Tensor]:
    left_state = _state(left, name)
    right_state = _state(right, name)
    assert left_state.keys() == right_state.keys()
    for key in left_state:
        assert torch.equal(left_state[key], right_state[key]), key
    return left_state


def _expected_dataset_record(space: dict[str, Path]) -> dict[str, object]:
    """``load_preferences`` on the same rows, in this process."""
    config = TrainingConfig.from_yaml(space["config"])
    config.dataset.dataset_name = str(space["data"])
    lines = (space["data"] / "train.jsonl").read_text().splitlines()
    rows = Dataset.from_list([json.loads(line) for line in lines])
    loaded = load_preferences(config, tiny_tokenizer(), rows=rows)
    return dataset_run_record(loaded)


def _assert_source(run: dict, space: dict[str, Path]) -> None:
    source = run["source"]
    assert source["kind"] == "hf"
    assert source["model_id"] == str(space["model"])
    assert source["model_revision"] == FAKE_SHA
    assert source["model_dtype"] == "float32"
    assert source["model_is_local_dir"] is True
    record = source["dataset"]
    assert record == _expected_dataset_record(space)
    assert record["dataset_name"] == str(space["data"])
    assert record["dataset_revision"] == FAKE_SHA
    assert record["dataset_split"] == "train"
    assert record["train_rows"] == 6
    assert record["dev_rows"] == 0
    assert record["held_out_rows"] == 2
    assert record["kept_rows"] == 8
    assert record["seed"] == SEED
    # Seed 7 reaches all ten rows: eight are kept, one is identical after
    # str.strip, and one is past max_seq_length 64.
    assert record["rows_seen"] == 10
    assert record["rows_examined"] == 10
    assert record["identical"] == 1
    assert record["over_length"] == 1
    drops = (
        record["unparsed"]
        + record["mismatched_prefix"]
        + record["empty_completion"]
        + record["identical"]
        + record["over_length"]
    )
    assert record["rows_examined"] == (
        drops + record["train_rows"] + record["dev_rows"] + record["held_out_rows"]
    )
    assert (
        record["kept_rows"] == record["train_rows"] + record["dev_rows"] + record["held_out_rows"]
    )
    provenance = run["provenance"]
    assert set(provenance) == _PROVENANCE_KEYS
    assert provenance["device"] == "cpu"
    assert provenance["dtype"] == "float32"
    assert provenance["torch_version"] == metadata.version("torch")
    assert provenance["transformers_version"] == metadata.version("transformers")


class TestRunDpoModel:
    def test_resume_matches_and_step_zero_is_log_two(
        self, workspace: dict[str, Path], tmp_path: Path
    ) -> None:
        runs = _resume_runs("run-dpo", workspace, tmp_path)
        full = runs["full"]
        assert full["losses"][0] == pytest.approx(math.log(2), abs=1e-6)
        assert full["metrics"][0]["margin_mean"] == pytest.approx(0.0, abs=1e-6)
        policy = _assert_equal_weights(runs["full_ckpt"], runs["half_ckpt"], "policy")
        reference = _assert_equal_weights(runs["full_ckpt"], runs["half_ckpt"], "reference")
        assert any(not torch.equal(policy[key], reference[key]) for key in policy)
        _assert_source(full, workspace)
        _assert_source(runs["resume"], workspace)


class TestTrainSftModel:
    def test_resume_matches_the_uninterrupted_run(
        self, workspace: dict[str, Path], tmp_path: Path
    ) -> None:
        runs = _resume_runs("train-sft", workspace, tmp_path)
        full = runs["full"]
        assert full["eval_rows"] == 2
        assert runs["resume"]["data_loss_before"] == runs["half"]["data_loss_after"]
        assert runs["resume"]["data_loss_after"] == full["data_loss_after"]
        assert full["data_loss_after"] < full["data_loss_before"]
        _assert_equal_weights(runs["full_ckpt"], runs["half_ckpt"], "policy")
        _assert_source(full, workspace)


class TestTrainRewardModel:
    def test_resume_matches_the_uninterrupted_run(
        self, workspace: dict[str, Path], tmp_path: Path
    ) -> None:
        runs = _resume_runs("train-reward", workspace, tmp_path)
        full = runs["full"]
        assert full["eval_rows"] == 2
        assert runs["resume"]["margin_before"] == runs["half"]["margin_after"]
        assert runs["resume"]["margin_after"] == full["margin_after"]
        reward = _assert_equal_weights(runs["full_ckpt"], runs["half_ckpt"], "reward")
        assert "head.weight" in reward
        assert any(key.startswith("backbone.") for key in reward)
        _assert_source(full, workspace)


class TestModeFlags:
    @pytest.mark.parametrize("command", ["train-sft", "train-reward", "run-dpo"])
    def test_model_without_config_does_not_train(
        self, command: str, workspace: dict[str, Path], tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        argv = _command(command, workspace, out)
        index = argv.index("--config")
        del argv[index : index + 2]
        proc = subprocess.run(
            argv,
            cwd=ROOT,
            env=_env(workspace["hf_home"]),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode != 0
        assert "--config go together" in _plain(proc.stderr)
        assert not (out / "run.json").exists()

    def test_tiny_with_model_does_not_train(
        self, workspace: dict[str, Path], tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        argv = _command("run-dpo", workspace, out) + ["--tiny"]
        proc = subprocess.run(
            argv,
            cwd=ROOT,
            env=_env(workspace["hf_home"]),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode != 0
        assert "Do not pass --model, --dataset, or --config" in _plain(proc.stderr)
        assert not (out / "run.json").exists()


class TestHfRunConfig:
    def test_flags_replace_the_ids_and_keep_the_pins(self, tmp_path: Path) -> None:
        path = write_config(tmp_path / "c.yaml", seed=3, batch_size=5)
        config = hf_run_config(
            str(path),
            model="some/model",
            dataset="some/data",
            output_dir=str(tmp_path / "out"),
            seed=None,
            batch_size=None,
            checkpoint=None,
        )
        assert config.model.policy_model_id == "some/model"
        assert config.model.policy_model_revision == FAKE_SHA
        assert config.dataset.dataset_name == "some/data"
        assert config.dataset.dataset_revision == FAKE_SHA
        assert config.seed == 3
        assert config.dataset.batch_size == 5
        assert config.output_dir == str(tmp_path / "out")
        assert config.checkpoint_path is None

    def test_seed_and_batch_size_flags_win_when_passed(self, tmp_path: Path) -> None:
        path = write_config(tmp_path / "c.yaml", seed=3, batch_size=5)
        config = hf_run_config(
            str(path),
            model="m",
            dataset="d",
            output_dir=str(tmp_path),
            seed=11,
            batch_size=2,
            checkpoint=str(tmp_path / "ckpt.pt"),
        )
        assert config.seed == 11
        assert config.dataset.batch_size == 2
        assert config.checkpoint_path == str(tmp_path / "ckpt.pt")

    def test_unknown_yaml_key_raises(self, tmp_path: Path) -> None:
        path = write_config(tmp_path / "c.yaml")
        data = yaml.safe_load(path.read_text())
        data["optimization"]["warmup_ratio"] = 0.1
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(ValueError, match="warmup_ratio"):
            hf_run_config(
                str(path),
                model="m",
                dataset="d",
                output_dir=str(tmp_path),
                seed=None,
                batch_size=None,
                checkpoint=None,
            )


@pytest.mark.slow
def test_run_dpo_on_qwen_and_hh_rlhf(tmp_path: Path) -> None:
    """One DPO step on the pinned Qwen2.5-0.5B-Instruct and HH-RLHF.

    This downloads both. The default pytest command does not collect it.
    Qwen ships with dropout 0, so the ln 2 check here does not prove the
    dropout code. The tiny model above, saved with dropout 0.5, does.
    """
    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    config["dataset"].update(
        {"slice_size": 4, "held_out_size": 2, "batch_size": 2, "preprocessing_num_workers": 0}
    )
    path = tmp_path / "qwen.yaml"
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "rlpost.cli",
            "run-dpo",
            "--model",
            _QWEN_ID,
            "--dataset",
            HH_RLHF_DATASET,
            "--config",
            str(path),
            "--output-dir",
            str(out),
            "--steps",
            "1",
        ],
        cwd=ROOT,
        env=_env(tmp_path / "hf_home", offline=False),
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    run = json.loads((out / "run.json").read_text())
    assert run["losses"][0] == pytest.approx(math.log(2), abs=1e-6)
    assert run["source"]["model_revision"] == _QWEN_REVISION
    assert run["source"]["model_is_local_dir"] is False
    assert run["source"]["dataset"]["dataset_revision"] == HH_RLHF_REVISION
