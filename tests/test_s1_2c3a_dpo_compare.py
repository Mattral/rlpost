"""DPO compare runner. CPU, fp32, a local tiny Llama. The Qwen check is slow.

TRL 1.17.1 tokenizes conversational rows with the chat template and
cuts the completion at the shorter common prefix. Raw HH strings take
the plain-text path and append ``eos_token``. On the local rows those
string ids differ from ours. The parsed messages match token for token.
The runner feeds TRL the messages. It does not change our tokenizer.

The 8-step parity uses the S1.2a absolute and relative margins. The
specs differ only in ``trainer``. ``data_order`` defaults to
``sequential``. ``seeded_permutation`` is a second matched run.

The slow test loads the pinned Qwen tokenizer only, no weights, and
compares a seeded sample from each of the four HH train files. A
mismatch names the first differing index and the decoded tokens.
"""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from datasets import Dataset
from tests.hf_fixtures import FAKE_SHA, HH_ROWS, save_tiny_hf, tiny_tokenizer
from tests.test_s1_2a_dpo_trajectory import LOSS_ATOL, REL_ATOL, WEIGHT_ATOL
from transformers import AutoModelForCausalLM

from rlpost.batching import chat_pairs
from rlpost.config import HH_RLHF_DATASET, HH_RLHF_REVISION
from rlpost.dataset import PreferenceRow, load_preferences, parse_hh_transcript
from rlpost.dpo_compare import (
    CARVE_SEED,
    TIMED_REGION,
    TRAINING_CHECKPOINT_NAME,
    DPOCompareSpec,
    generation_record,
    loader_config,
    measure_train,
    optimizer_batch_size,
    optimizer_kwargs,
    our_token_ids,
    pad_prepared_rows,
    prepare_row,
    require_cuda0,
    require_micro_divides,
    require_no_truncation,
    row_order,
    run_dpo_compare,
    sequential_row_indexes,
    spec_hash,
    training_config_from_spec,
    trl_config_from_spec,
    trl_conversational_token_ids,
    trl_string_token_ids,
)
from rlpost.hf_load import ModelConfig, chat_completion_ids, chat_prompt_ids, load_policy

_QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def _parsed_rows() -> list[PreferenceRow]:
    rows = []
    for record in HH_ROWS:
        chosen = parse_hh_transcript(record["chosen"])
        rejected = parse_hh_transcript(record["rejected"])
        assert chosen is not None and rejected is not None
        rows.append(
            PreferenceRow(prompt=chosen[:-1], chosen=chosen[-1][1], rejected=rejected[-1][1])
        )
    return rows


def _spec_dict(root: Path, **overrides: object) -> dict[str, object]:
    model = save_tiny_hf(root / "model")
    data: dict[str, object] = {
        "trainer": "ours",
        "model_id": str(model),
        "model_revision": FAKE_SHA,
        "dataset_id": HH_RLHF_DATASET,
        "dataset_revision": FAKE_SHA,
        "slice_size": 4,
        "held_out_size": 2,
        "dev_size": 0,
        "seed": 0,
        "max_length": 64,
        "max_prompt_length": 32,
        "truncation_mode": "keep_start",
        "learning_rate": 2e-5,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "beta": 0.1,
        "steps": 8,
        "micro_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "device": "cpu",
        "dtype": "float32",
        "output_dir": str(root / "out"),
        "checkpoint_dir": str(root / "ckpt"),
    }
    data.update(overrides)
    return data


def _write_spec(root: Path, **overrides: object) -> DPOCompareSpec:
    payload = _spec_dict(root, **overrides)
    path = root / "spec.yaml"
    path.write_text(yaml.safe_dump(payload))
    return DPOCompareSpec.from_yaml(path)


def _rows() -> Dataset:
    return Dataset.from_list(HH_ROWS)


def _assert_same_ids(name: str, left: list[int], right: list[int], tokenizer: object) -> None:
    """Fail with the first differing index and the decoded tokens around it."""
    if left == right:
        return
    index = min(len(left), len(right))
    for cursor, (one, other) in enumerate(zip(left, right, strict=False)):
        if one != other:
            index = cursor
            break

    def _window(ids: list[int]) -> str:
        start = max(0, index - 2)
        stop = min(len(ids), index + 3)
        piece = ids[start:stop]
        text = tokenizer.decode(piece) if piece else ""
        return f"{piece} decoded {text!r}"

    raise AssertionError(
        f"{name} ids differ at index {index}. "
        f"lengths {len(left)} and {len(right)}. "
        f"left {_window(left)}. right {_window(right)}."
    )


def _assert_row_ids(tokenizer: object, row: PreferenceRow) -> None:
    ours = our_token_ids(tokenizer, row)
    trl = trl_conversational_token_ids(tokenizer, row)
    assert ours["chosen_cut"] == ours["rejected_cut"] == trl["prompt_len"]
    _assert_same_ids("prompt", ours["prompt"], trl["prompt"], tokenizer)
    _assert_same_ids("chosen", ours["chosen"], trl["chosen"], tokenizer)
    _assert_same_ids("rejected", ours["rejected"], trl["rejected"], tokenizer)


def test_spec_rejects_unknown_keys_and_bad_values(tmp_path: Path) -> None:
    spec = _write_spec(tmp_path)
    assert spec.trainer == "ours"
    assert spec.data_order == "sequential"
    assert spec.betas == (0.9, 0.999)
    assert spec_hash(spec) == spec_hash(DPOCompareSpec.from_yaml(tmp_path / "spec.yaml"))

    broken = _spec_dict(tmp_path / "bad")
    broken["extra"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(broken))
    with pytest.raises(ValueError):
        DPOCompareSpec.from_yaml(path)

    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    with pytest.raises(ValueError, match="empty"):
        DPOCompareSpec.from_yaml(empty)

    for key, value in (
        ("model_revision", "main"),
        ("dataset_revision", "09be8c5"),
        ("slice_size", True),
        ("steps", 0),
        ("micro_batch_size", 1.5),
        ("gradient_accumulation_steps", False),
        ("learning_rate", 0),
        ("eps", True),
        ("beta", -0.1),
        ("weight_decay", -1),
        ("max_grad_norm", True),
        ("betas", [0.9]),
        ("betas", [True, 0.9]),
        ("betas", [0.9, 1.0]),
        ("device", "mps"),
        ("dtype", "int8"),
        ("trainer", "both"),
        ("output_dir", "  "),
        ("max_prompt_length", 0),
        ("max_prompt_length", True),
        ("truncation_mode", "keep_end"),
        ("data_order", "shuffle"),
        ("data_order", True),
    ):
        payload = _spec_dict(tmp_path / key)
        payload[key] = value
        with pytest.raises(ValueError):
            DPOCompareSpec(**payload)


def test_micro_batch_must_divide_the_batch(tmp_path: Path) -> None:
    assert require_micro_divides(8, 2) == 4
    assert optimizer_batch_size(2, 4) == 8
    with pytest.raises(ValueError, match="divide"):
        require_micro_divides(8, 3)
    with pytest.raises(ValueError, match="divide"):
        require_micro_divides(5, 2)
    with pytest.raises(ValueError):
        require_micro_divides(True, 1)
    payload = _spec_dict(tmp_path, slice_size=4, micro_batch_size=3, gradient_accumulation_steps=1)
    with pytest.raises(ValueError, match="divisible"):
        DPOCompareSpec(**payload)


def test_every_spec_field_is_read(tmp_path: Path) -> None:
    spec = _write_spec(
        tmp_path,
        trainer="trl",
        slice_size=6,
        held_out_size=1,
        dev_size=2,
        seed=11,
        max_length=48,
        max_prompt_length=40,
        truncation_mode="keep_start",
        learning_rate=3e-4,
        betas=[0.8, 0.95],
        eps=1e-6,
        weight_decay=0.25,
        max_grad_norm=0.5,
        beta=0.2,
        steps=5,
        micro_batch_size=3,
        gradient_accumulation_steps=2,
        dtype="bfloat16",
        data_order="seeded_permutation",
    )
    config = training_config_from_spec(spec)
    trl = trl_config_from_spec(spec)
    kwargs = optimizer_kwargs(spec)
    assert config.model.policy_model_id == spec.model_id
    assert config.model.policy_model_revision == spec.model_revision
    assert config.model.dtype == "bfloat16"
    assert config.dataset.dataset_name == spec.dataset_id
    assert config.dataset.dataset_revision == spec.dataset_revision
    assert config.dataset.slice_size == 6
    assert config.dataset.held_out_size == 1
    assert config.dataset.dev_size == 2
    assert config.seed == 11
    assert loader_config(spec).seed == CARVE_SEED
    assert spec.data_order == "seeded_permutation"
    assert row_order(8, spec.seed, spec.data_order) != list(range(8))
    assert config.dataset.max_seq_length == 48
    assert config.dataset.batch_size == 6
    assert config.optimization.learning_rate == 3e-4
    assert config.optimization.weight_decay == 0.25
    assert config.optimization.max_grad_norm == 0.5
    assert config.optimization.gradient_accumulation_steps == 2
    assert config.alignment.dpo_beta == 0.2
    assert config.output_dir == spec.output_dir
    assert kwargs == {"lr": 3e-4, "betas": (0.8, 0.95), "eps": 1e-6, "weight_decay": 0.25}
    assert trl.learning_rate == 3e-4
    assert trl.adam_beta1 == 0.8
    assert trl.adam_beta2 == 0.95
    assert trl.adam_epsilon == 1e-6
    assert trl.weight_decay == 0.25
    assert trl.max_grad_norm == 0.5
    assert trl.beta == 0.2
    assert trl.max_steps == 5
    assert trl.per_device_train_batch_size == 3
    assert trl.gradient_accumulation_steps == 2
    assert trl.max_length == 48
    assert trl.truncation_mode == "keep_start"
    assert spec.max_prompt_length == 40
    assert spec.truncation_mode == "keep_start"
    assert not hasattr(trl, "max_prompt_length")
    assert trl.seed == 11
    assert trl.bf16 is True
    assert trl.fp16 is False
    assert trl.use_cpu is True
    assert trl.lr_scheduler_type == "constant"
    assert trl.warmup_steps == 0
    assert trl.output_dir == spec.output_dir
    assert spec.checkpoint_dir == str(tmp_path / "ckpt")
    assert spec.device == "cpu"


def test_sequential_indexes_restart_on_the_epoch() -> None:
    assert sequential_row_indexes(4, 4, 0) == [0, 1, 2, 3]
    assert sequential_row_indexes(4, 4, 1) == [0, 1, 2, 3]
    assert sequential_row_indexes(8, 4, 1) == [4, 5, 6, 7]
    with pytest.raises(ValueError, match="divisible"):
        sequential_row_indexes(6, 4, 0)


def test_parsed_hh_rows_match_trl_messages_and_raw_strings_do_not() -> None:
    tokenizer = tiny_tokenizer()
    rows = _parsed_rows()
    assert len(rows) >= 8
    for row in rows:
        _assert_row_ids(tokenizer, row)
    raw = HH_ROWS[0]
    string_ids = trl_string_token_ids(tokenizer, raw["chosen"], raw["rejected"])
    parsed = our_token_ids(tokenizer, rows[0])
    assert string_ids["prompt"] != parsed["prompt"]
    assert string_ids["chosen"] != parsed["chosen"]


def test_runner_rejects_a_row_that_would_be_truncated() -> None:
    tokenizer = tiny_tokenizer()
    row = _parsed_rows()[0]
    prompt = row.prompt_dicts()
    prompt_len = len(chat_prompt_ids(tokenizer, prompt))
    chosen_len = len(chat_completion_ids(tokenizer, prompt, row.chosen))
    assert chosen_len > prompt_len
    with pytest.raises(ValueError, match="max_prompt_length"):
        require_no_truncation(tokenizer, [row], max_length=chosen_len, max_prompt_length=prompt_len)
    with pytest.raises(ValueError, match="truncated"):
        require_no_truncation(
            tokenizer,
            [row],
            max_length=chosen_len - 1,
            max_prompt_length=prompt_len + 1,
        )


def test_measure_train_is_the_same_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_cuda(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("CPU timing must not call CUDA")

    monkeypatch.setattr(torch.cuda, "synchronize", fail_cuda)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", fail_cuda)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", fail_cuda)
    result, elapsed, peak = measure_train(torch.device("cpu"), lambda: "loop")
    assert result == "loop"
    assert elapsed >= 0
    assert peak is None

    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: calls.append("sync"))
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda _device: calls.append("reset")
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: 123)
    result, _elapsed, peak = measure_train(torch.device("cuda:0"), lambda: "gpu")
    assert result == "gpu"
    assert peak == 123
    assert calls == ["sync", "reset", "sync"]


def test_cuda_request_requires_cuda0() -> None:
    require_cuda0("cpu", "cpu")
    require_cuda0("cuda", "cuda:0")
    with pytest.raises(RuntimeError, match="cuda:0"):
        require_cuda0("cuda", "cpu")
    with pytest.raises(RuntimeError, match="cuda:0"):
        require_cuda0("cuda", "cuda:1")


def test_cuda_fails_before_load_when_cuda_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _write_spec(tmp_path, device="cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def fail_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("load_policy should not run")

    monkeypatch.setattr("rlpost.dpo_compare.load_policy", fail_load)
    with pytest.raises(RuntimeError, match="CUDA"):
        run_dpo_compare(spec, rows=_rows())


def test_generation_record_uses_the_loaded_ids(tmp_path: Path) -> None:
    directory = save_tiny_hf(tmp_path / "model")
    loaded = load_policy(
        ModelConfig(
            policy_model_id=str(directory),
            policy_model_revision=FAKE_SHA,
            dtype="float32",
        ),
        local_files_only=True,
    )
    settings = generation_record(loaded.policy, loaded.pad_token_id, loaded.eos_token_id)
    assert settings["do_sample"] is False
    assert settings["temperature"] == 1.0
    assert settings["top_k"] is None
    assert settings["pad_token_id"] == loaded.pad_token_id
    assert settings["eos_token_id"] == loaded.eos_token_id
    assert "max_new_tokens" in settings


def _gap(left: list[float], right: list[float]) -> tuple[float, float]:
    absolute = [abs(a - b) for a, b in zip(left, right, strict=True)]
    relative = [
        gap / max(abs(a), abs(b), 1e-12) for gap, a, b in zip(absolute, left, right, strict=True)
    ]
    return max(absolute), max(relative)


def _weight_gap(left: torch.nn.Module, right: torch.nn.Module) -> float:
    left_state = left.state_dict()
    right_state = right.state_dict()
    assert left_state.keys() == right_state.keys()
    gap = 0.0
    for key in left_state:
        gap = max(gap, (left_state[key] - right_state[key]).abs().max().item())
    return gap


def test_both_runners_match_on_one_spec(tmp_path: Path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    ours = _write_spec(root)
    trl = ours.model_copy(update={"trainer": "trl"})
    assert spec_hash(ours) != spec_hash(trl)
    rows = _rows()
    run_dpo_compare(ours, rows=rows)
    ours_json = json.loads((root / "out" / "run.json").read_text())
    shutil.copytree(root / "ckpt", root / "ours-ckpt")
    run_dpo_compare(trl, rows=rows)
    trl_json = json.loads((root / "out" / "run.json").read_text())

    assert ours_json.keys() == trl_json.keys()
    assert ours_json["dataset"].keys() == trl_json["dataset"].keys()
    assert ours_json["generation"].keys() == trl_json["generation"].keys()
    assert ours_json["provenance"].keys() == trl_json["provenance"].keys()
    assert len(ours_json["losses"]) == len(trl_json["losses"]) == 8
    absolute, relative = _gap(ours_json["losses"], trl_json["losses"])
    assert absolute <= LOSS_ATOL
    assert relative <= REL_ATOL
    assert abs(ours_json["losses"][0] - math.log(2)) <= LOSS_ATOL
    assert abs(trl_json["losses"][0] - math.log(2)) <= LOSS_ATOL

    ours_model = AutoModelForCausalLM.from_pretrained(root / "ours-ckpt", local_files_only=True)
    trl_model = AutoModelForCausalLM.from_pretrained(root / "ckpt", local_files_only=True)
    assert _weight_gap(ours_model, trl_model) <= WEIGHT_ATOL
    assert ours_model.config.attention_dropout == 0.0
    assert trl_model.config.attention_dropout == 0.0

    for payload, trainer in ((ours_json, "ours"), (trl_json, "trl")):
        assert payload["trainer"] == trainer
        assert payload["micro_batch_size"] == 2
        assert payload["gradient_accumulation_steps"] == 2
        assert payload["effective_batch_size"] == 4
        assert payload["max_length"] == 64
        assert payload["max_prompt_length"] == 32
        assert payload["truncation_mode"] == "keep_start"
        assert payload["data_order"] == "sequential"
        assert payload["seed"] == 0
        assert payload["timed_region"] == TIMED_REGION
        assert payload["dataset"]["seed"] == CARVE_SEED
        assert payload["model_revision"] == FAKE_SHA
        assert payload["dataset_revision"] == FAKE_SHA
        assert payload["provenance"]["device"] == "cpu"
        assert payload["provenance"]["dtype"] == "float32"
        assert payload["peak_cuda_memory_bytes"] is None
        assert payload["wall_clock_seconds"] > 0
        assert payload["dataset"]["rows_examined"] >= payload["dataset"]["kept_rows"]
        assert payload["weights_path"] == str(root / "ckpt")
        for key in (
            "rows_examined",
            "unparsed",
            "mismatched_prefix",
            "empty_completion",
            "identical",
            "over_length",
        ):
            assert key in payload["dataset"]
    assert ours_json["dpo_config"] is None
    recorded = trl_json["dpo_config"]
    assert isinstance(recorded, dict)
    assert recorded["max_length"] == 64
    assert recorded["truncation_mode"] == "keep_start"
    assert recorded["per_device_train_batch_size"] == 2
    assert recorded["learning_rate"] == ours.learning_rate
    assert "max_prompt_length" not in recorded
    assert ours_json["dataset"] == trl_json["dataset"]
    assert ours_json["git_sha"] == trl_json["git_sha"]
    assert ours_json["torch_version"] == trl_json["torch_version"]
    assert ours_json["generation"]["do_sample"] is False
    assert ours_json["generation"]["pad_token_id"] == trl_json["generation"]["pad_token_id"]


def test_pad_matches_chat_pairs() -> None:
    tokenizer = tiny_tokenizer()
    rows = _parsed_rows()[:4]
    prepared = tuple(prepare_row(tokenizer, row, max_length=64) for row in rows)
    padded = pad_prepared_rows(prepared, tokenizer.pad_token_id)
    collated = chat_pairs(tokenizer, max_length=64, pad_token_id=tokenizer.pad_token_id)(rows)
    assert padded.keys() == collated.keys()
    for key in collated:
        assert torch.equal(padded[key], collated[key])


def test_train_and_held_out_rows_match_for_spec_seeds_1_2_and_3(tmp_path: Path) -> None:
    """spec.seed 1, 2, and 3 keep one carve. dataset.seed stays 42."""
    rows = _rows()
    tokenizer = tiny_tokenizer()
    loaded = []
    for seed in (1, 2, 3):
        spec = _write_spec(
            tmp_path / f"seed-{seed}",
            seed=seed,
            slice_size=4,
            held_out_size=2,
            dev_size=0,
        )
        config = loader_config(spec)
        assert config.seed == CARVE_SEED
        prefs = load_preferences(config, tokenizer, rows=rows)
        assert prefs.seed == CARVE_SEED
        loaded.append(prefs)
    assert loaded[0].train == loaded[1].train == loaded[2].train
    assert loaded[0].held_out == loaded[1].held_out == loaded[2].held_out
    assert len(loaded[0].train) == 4
    assert len(loaded[0].held_out) == 2
    other = load_preferences(config.model_copy(update={"seed": 0}), tokenizer, rows=rows)
    assert (other.train, other.held_out) != (loaded[0].train, loaded[0].held_out)


def test_row_order_is_a_bijection_and_does_not_touch_the_global_rng() -> None:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    first = row_order(8, 0, "seeded_permutation")
    again = row_order(8, 0, "seeded_permutation")
    other = row_order(8, 1, "seeded_permutation")
    sequential = row_order(8, 0, "sequential")
    sequential_other = row_order(8, 1, "sequential")
    assert random.getstate() == python_state
    assert numpy_state[0] == np.random.get_state()[0]
    assert np.array_equal(numpy_state[1], np.random.get_state()[1])
    assert numpy_state[2:] == np.random.get_state()[2:]
    assert torch.equal(torch_state, torch.get_rng_state())
    assert first == again
    assert first != other
    assert sorted(first) == list(range(8))
    assert len(set(first)) == 8
    assert sequential == sequential_other == list(range(8))
    with pytest.raises(ValueError, match="data_order"):
        row_order(4, 0, "shuffle")


def _copy_spec(spec: DPOCompareSpec, root: Path, name: str, **updates: object) -> DPOCompareSpec:
    return spec.model_copy(
        update={
            "output_dir": str(root / name / "out"),
            "checkpoint_dir": str(root / name / "ckpt"),
            **updates,
        }
    )


def _load_training_checkpoint(spec: DPOCompareSpec) -> dict[str, object]:
    path = Path(spec.checkpoint_dir) / TRAINING_CHECKPOINT_NAME
    return torch.load(path, map_location="cpu", weights_only=True)


def _weights_equal(left: dict[str, object], right: dict[str, object]) -> None:
    for name in ("policy", "reference"):
        left_model = left["models"][name]
        right_model = right["models"][name]
        assert left_model.keys() == right_model.keys()
        for key in left_model:
            assert torch.equal(left_model[key], right_model[key]), name


def test_seeded_permutation_matches_trl(tmp_path: Path) -> None:
    root = tmp_path / "perm"
    root.mkdir()
    ours = _write_spec(root, data_order="seeded_permutation", seed=1)
    trl = ours.model_copy(update={"trainer": "trl"})
    rows = _rows()
    ours_payload = run_dpo_compare(ours, rows=rows)
    shutil.copytree(root / "ckpt", root / "ours-ckpt")
    trl_payload = run_dpo_compare(trl, rows=rows)
    assert ours_payload["data_order"] == trl_payload["data_order"] == "seeded_permutation"
    assert ours_payload["seed"] == trl_payload["seed"] == 1
    assert ours_payload["timed_region"] == trl_payload["timed_region"] == TIMED_REGION
    assert len(ours_payload["losses"]) == len(trl_payload["losses"]) == 8
    absolute, relative = _gap(ours_payload["losses"], trl_payload["losses"])
    assert absolute <= LOSS_ATOL
    assert relative <= REL_ATOL
    ours_model = AutoModelForCausalLM.from_pretrained(root / "ours-ckpt", local_files_only=True)
    trl_model = AutoModelForCausalLM.from_pretrained(root / "ckpt", local_files_only=True)
    assert _weight_gap(ours_model, trl_model) <= WEIGHT_ATOL


def test_resume_under_seeded_permutation_matches_the_uninterrupted_run(tmp_path: Path) -> None:
    base = _write_spec(tmp_path / "base", steps=4, seed=3, data_order="seeded_permutation")
    full = _copy_spec(base, tmp_path, "full", steps=4)
    half = _copy_spec(base, tmp_path, "half", steps=2)
    rows = _rows()
    full_payload = run_dpo_compare(full, rows=rows)
    half_payload = run_dpo_compare(half, rows=rows)
    half_checkpoint = _load_training_checkpoint(half)
    assert half_checkpoint["step"] == 2
    assert half_checkpoint["trainer_state"] == {}
    assert set(half_checkpoint) == {
        "seed",
        "step",
        "models",
        "optimizer",
        "rng",
        "config",
        "config_hash",
        "trainer_state",
    }
    resumed = run_dpo_compare(
        half,
        rows=rows,
        resume_from=Path(half.checkpoint_dir) / TRAINING_CHECKPOINT_NAME,
    )
    assert half_payload["losses"] == full_payload["losses"][:2]
    assert resumed["losses"] == full_payload["losses"][2:]
    _weights_equal(_load_training_checkpoint(full), _load_training_checkpoint(half))
    trl = half.model_copy(update={"trainer": "trl"})
    with pytest.raises(RuntimeError, match="TRL resume"):
        run_dpo_compare(trl, rows=rows, resume_from=tmp_path / "missing.pt")


def test_seed_changes_the_permutation_loss_and_sequential_ignores_it(tmp_path: Path) -> None:
    base = _write_spec(tmp_path / "base", seed=1, data_order="sequential")
    rows = _rows()
    sequential_a = run_dpo_compare(_copy_spec(base, tmp_path, "seq-a", seed=1), rows=rows)
    sequential_b = run_dpo_compare(
        _copy_spec(base, tmp_path, "seq-b", seed=2, data_order="sequential"),
        rows=rows,
    )
    permuted_a = run_dpo_compare(
        _copy_spec(base, tmp_path, "perm-a", seed=1, data_order="seeded_permutation"),
        rows=rows,
    )
    permuted_b = run_dpo_compare(
        _copy_spec(base, tmp_path, "perm-b", seed=2, data_order="seeded_permutation"),
        rows=rows,
    )
    assert sequential_a["losses"] == sequential_b["losses"]
    assert sequential_a["data_order"] == "sequential"
    assert permuted_a["losses"] != permuted_b["losses"]
    assert permuted_a["seed"] == 1
    assert permuted_b["seed"] == 2
    assert abs(sequential_a["losses"][0] - math.log(2)) <= LOSS_ATOL
    assert abs(permuted_a["losses"][0] - math.log(2)) <= LOSS_ATOL


_HH_SAMPLE_SEED = 7
_HH_SAMPLE_ROWS = 8


def _parse_hh_row(chosen: str, rejected: str) -> PreferenceRow | None:
    chosen_turns = parse_hh_transcript(chosen)
    rejected_turns = parse_hh_transcript(rejected)
    if chosen_turns is None or rejected_turns is None:
        return None
    if chosen_turns[:-1] != rejected_turns[:-1]:
        return None
    return PreferenceRow(
        prompt=chosen_turns[:-1],
        chosen=chosen_turns[-1][1],
        rejected=rejected_turns[-1][1],
    )


def _seeded_hh_sample(
    data: object, seed: int, size: int
) -> tuple[list[tuple[int, PreferenceRow]], bool]:
    """A seeded sample of kept rows. A multi-turn row is included when the file has one.

    Indexes are shuffled with ``random.Random(seed)``. Kept rows fill the
    sample in that order. If those rows are all single-turn, the walk
    continues and the last sample row is replaced by the next multi-turn row.
    """
    rng = random.Random(seed)
    indexes = list(range(len(data)))
    rng.shuffle(indexes)
    sample: list[tuple[int, PreferenceRow]] = []
    multi = False
    for index in indexes:
        row = _parse_hh_row(data[index]["chosen"], data[index]["rejected"])
        if row is None:
            continue
        is_multi = len(row.prompt) > 1
        if len(sample) < size:
            sample.append((index, row))
            multi = multi or is_multi
            continue
        if multi:
            break
        if is_multi:
            sample[-1] = (index, row)
            multi = True
            break
    return sample, multi


@pytest.mark.slow
def test_qwen_hh_token_ids_match_on_a_small_slice() -> None:
    """Seeded rows from each pinned HH train file, on the pinned Qwen tokenizer.

    The tokenizer only. No model weights. The sample includes a multi-turn
    row when the file has one. The default pytest command does not collect
    this test.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from rlpost.dataset import HH_RLHF_SPLIT_FILES

    tokenizer = AutoTokenizer.from_pretrained(
        _QWEN_ID,
        revision=_QWEN_REVISION,
        local_files_only=True,
    )
    eos_id = tokenizer.eos_token_id
    assert isinstance(eos_id, int)
    for filename in HH_RLHF_SPLIT_FILES["train"]:
        data = load_dataset(
            HH_RLHF_DATASET,
            data_files={"train": [filename]},
            split="train",
            revision=HH_RLHF_REVISION,
        )
        sample, multi = _seeded_hh_sample(data, _HH_SAMPLE_SEED, _HH_SAMPLE_ROWS)
        assert len(sample) == _HH_SAMPLE_ROWS, filename
        assert multi, f"{filename} sample has no multi-turn row"
        for index, row in sample:
            try:
                ours = our_token_ids(tokenizer, row)
                _assert_row_ids(tokenizer, row)
            except AssertionError as exc:
                raise AssertionError(f"{filename} row {index} {exc}") from exc
            prompt_ids = ours["prompt"]
            endings = [cursor for cursor, token in enumerate(prompt_ids) if token == eos_id]
            assert endings, f"{filename} row {index} prompt has no turn-ending eos"
            for cursor in endings:
                assert cursor + 1 < len(prompt_ids)
                assert tokenizer.decode([prompt_ids[cursor + 1]]) == "\n"
            assert "system" in tokenizer.decode(prompt_ids[:12])
            print(
                f"{filename} row {index} prompt=pass chosen=pass rejected=pass "
                f"multi_turn={'yes' if len(row.prompt) > 1 else 'no'} "
                f"lengths {len(prompt_ids)}/{len(ours['chosen'])}/{len(ours['rejected'])}"
            )
        print(
            f"{filename} pass prompt chosen rejected "
            f"multi_turn=yes rows={len(sample)} seed={_HH_SAMPLE_SEED}"
        )
