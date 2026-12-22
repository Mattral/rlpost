"""Offline tests for the HH-RLHF preference loader.

Rows are built with ``datasets.Dataset.from_list`` or a JSONL file in
``tmp_path``. They use the ``\\n\\nHuman:`` / ``\\n\\nAssistant:`` transcript
shape. Nothing in the default suite downloads the Hub. The real
``Anthropic/hh-rlhf`` fetch is marked ``slow``.

Which test reads which config field:

- ``dataset_name``: ``test_dataset_name_is_passed_to_the_hub_load``
- ``dataset_revision``: ``test_unpinned_revision_does_not_download``
- ``dataset_split``: ``test_dataset_split_selects_the_official_files``
- ``slice_size``: ``test_slice_size_is_the_train_length``
- ``dev_size``: ``test_dev_is_last_and_held_out_does_not_move`` and ``test_held_out_matches_for_dev_size_zero_and_one_thousand``
- ``held_out_size``: ``test_held_out_size_is_the_held_out_length``
- ``seed``: ``test_seed_changes_the_draw_and_leaves_global_rngs``
- ``max_seq_length``: ``test_over_length_rows_are_dropped_without_truncation``
- ``preprocessing_num_workers``: ``test_worker_count_is_num_proc_or_omitted``
- ``output_dir``: ``test_run_json_records_the_drop_counts``
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers.tokenization_utils_tokenizers import PreTrainedTokenizerFast

from rlpost.config import (
    HH_RLHF_DATASET,
    HH_RLHF_REVISION,
    DatasetConfig,
    TrainingConfig,
)
from rlpost.dataset import (
    HH_RLHF_SPLIT_FILES,
    LoadedPreferences,
    dataset_run_record,
    load_hub_split,
    load_preferences,
    parse_hh_transcript,
    write_dataset_run,
)
from rlpost.hf_load import chat_completion_ids, collate_chat_completions

_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] }} {{ message['content'] }} <turn> "
    "{% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)
_TURN_ID = 2

_TRAIN_FILES = [
    "harmless-base/train.jsonl.gz",
    "helpful-base/train.jsonl.gz",
    "helpful-online/train.jsonl.gz",
    "helpful-rejection-sampled/train.jsonl.gz",
]
_TEST_FILES = [
    "harmless-base/test.jsonl.gz",
    "helpful-base/test.jsonl.gz",
    "helpful-online/test.jsonl.gz",
    "helpful-rejection-sampled/test.jsonl.gz",
]

_RUN_KEYS = {
    "dataset_name",
    "dataset_revision",
    "dataset_split",
    "dev_rows",
    "dev_size",
    "empty_completion",
    "held_out_rows",
    "held_out_size",
    "kept_rows",
    "identical",
    "max_seq_length",
    "mismatched_prefix",
    "over_length",
    "rows_examined",
    "rows_seen",
    "seed",
    "slice_size",
    "train_rows",
    "unparsed",
}


@pytest.fixture(autouse=True)
def _offline_unless_slow(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Keep the default suite off the Hub. The slow test is the real fetch."""
    if request.node.get_closest_marker("slow") is not None:
        return
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")


def _tokenizer() -> PreTrainedTokenizerFast:
    """Word-level tokenizer. Unknown words are one ``<unk>``. ``<turn>`` is id 2."""
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<turn>": 2,
        "<unk>": 3,
        "user": 4,
        "assistant": 5,
        "yes": 6,
        "no": 7,
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<pad>",
        additional_special_tokens=["<turn>"],
    )
    tokenizer.chat_template = _TEMPLATE
    return tokenizer


def _config(
    *,
    dataset_name: str = HH_RLHF_DATASET,
    dataset_revision: str = HH_RLHF_REVISION,
    dataset_split: str = "train",
    slice_size: int = 1,
    dev_size: int = 0,
    held_out_size: int = 1,
    max_seq_length: int = 64,
    preprocessing_num_workers: int = 0,
    seed: int = 0,
    output_dir: str = "./outputs/dataset-test",
) -> TrainingConfig:
    return TrainingConfig(
        output_dir=output_dir,
        seed=seed,
        dataset=DatasetConfig(
            dataset_name=dataset_name,
            dataset_revision=dataset_revision,
            dataset_split=dataset_split,
            slice_size=slice_size,
            dev_size=dev_size,
            held_out_size=held_out_size,
            batch_size=2,
            max_seq_length=max_seq_length,
            preprocessing_num_workers=preprocessing_num_workers,
        ),
    )


def _hh(turns: list[tuple[str, str]]) -> str:
    """One transcript. ``Human`` / ``Assistant`` labels, contents not stripped."""
    chunks: list[str] = []
    for speaker, content in turns:
        chunks.append(f"\n\n{speaker}: {content}")
    return "".join(chunks)


def _pair(human: str, chosen: str, rejected: str) -> dict[str, str]:
    return {
        "chosen": _hh([("Human", human), ("Assistant", chosen)]),
        "rejected": _hh([("Human", human), ("Assistant", rejected)]),
    }


def _frame(rows: list[dict[str, str]]) -> Dataset:
    return Dataset.from_list(rows)


def _load(
    rows: list[dict[str, str]],
    tokenizer: PreTrainedTokenizerFast,
    **kwargs: object,
) -> LoadedPreferences:
    return load_preferences(_config(**kwargs), tokenizer, rows=_frame(rows))


def test_parse_hh_transcript_keeps_turns_and_spaces() -> None:
    """Multi-turn text becomes role/content pairs. Contents are not stripped."""
    multi = _hh(
        [
            ("Human", "q1"),
            ("Assistant", "earlier"),
            ("Human", "q2"),
            ("Assistant", "final-yes"),
        ]
    )
    assert parse_hh_transcript(multi) == (
        ("user", "q1"),
        ("assistant", "earlier"),
        ("user", "q2"),
        ("assistant", "final-yes"),
    )
    spaced = _hh([("Human", "hi "), ("Assistant", "yes ")])
    assert parse_hh_transcript(spaced) == (("user", "hi "), ("assistant", "yes "))
    internal = "\n\nHuman: hi\nthere\n\nAssistant: yes"
    assert parse_hh_transcript(internal) == (("user", "hi\nthere"), ("assistant", "yes"))


def test_parse_hh_transcript_rejects_a_bad_shape() -> None:
    """A row that does not alternate, or does not end on an assistant, is unparsed."""
    assert parse_hh_transcript(None) is None
    assert parse_hh_transcript(3) is None
    assert parse_hh_transcript("") is None
    assert parse_hh_transcript("Human: hi\n\nAssistant: yes") is None
    assert parse_hh_transcript("\n\nHuman: hi") is None
    assert parse_hh_transcript("\n\nAssistant: yes") is None
    assert (
        parse_hh_transcript(_hh([("Human", "hi"), ("Human", "there"), ("Assistant", "yes")]))
        is None
    )
    assert (
        parse_hh_transcript(_hh([("Human", "hi"), ("Assistant", "yes"), ("Human", "more")])) is None
    )


def test_drop_reasons_are_counted_once() -> None:
    """Each failed row is one counter. The others stay at zero."""
    tokenizer = _tokenizer()
    mismatch = {
        "chosen": _hh([("Human", "hi"), ("Assistant", "yes")]),
        "rejected": _hh([("Human", "hi "), ("Assistant", "no")]),
    }
    unparsed = {"chosen": "hello", "rejected": _hh([("Human", "hi"), ("Assistant", "yes")])}
    too_long = _pair("hi", "yes extra", "no")
    identical = _pair("hi", "yes", "yes")
    blank = _pair("hi", "", "no")
    whitespace = _pair("hi", "yes", "   ")
    both_blank = _pair("hi", "", "")
    names = ("unparsed", "mismatched_prefix", "empty_completion", "identical", "over_length")
    cases = [
        ([mismatch], "mismatched_prefix"),
        ([unparsed], "unparsed"),
        ([too_long], "over_length"),
        ([identical], "identical"),
        ([blank], "empty_completion"),
        ([whitespace], "empty_completion"),
        ([both_blank], "empty_completion"),
    ]
    for rows, hit_name in cases:
        with pytest.raises(ValueError, match="slice_size") as caught:
            _load(rows, tokenizer, max_seq_length=1)
        message = str(caught.value)
        assert f"{hit_name}=1" in message
        for name in names:
            if name != hit_name:
                assert f"{name}=0" in message
        assert "rows_examined=1" in message
        assert "rows_seen=1" in message


def test_identical_completions_are_dropped() -> None:
    """Final assistant turns that match after ``str.strip`` are one drop each.

    Seed 0 of four indexes is [2, 0, 1, 3]. Index 2 is ``yes`` against
    ``yes ``, and index 0 is ``yes`` against ``yes``. Both are identical
    once stripped. Under the old exact ``==`` the spaced pair was kept and
    taught only a trailing space. A kept row's text is still not stripped.
    """
    tokenizer = _tokenizer()
    rows = [
        _pair("same", "yes", "yes"),
        _pair("other", " yes", "no"),
        _pair("spaced", "yes", "yes "),
        _pair("beta", "yes", "no"),
    ]
    loaded = _load(rows, tokenizer, slice_size=1, held_out_size=1, seed=0)
    assert loaded.identical == 2
    assert loaded.empty_completion == 0
    assert loaded.unparsed == 0
    assert loaded.mismatched_prefix == 0
    assert loaded.over_length == 0
    assert loaded.rows_seen == 4
    assert loaded.rows_examined == 4
    assert [row.prompt[0][1] for row in loaded.train] == ["other"]
    assert [row.prompt[0][1] for row in loaded.held_out] == ["beta"]
    assert loaded.train[0].chosen == " yes"
    kept = {row.prompt[0][1] for row in (*loaded.train, *loaded.held_out)}
    assert kept.isdisjoint({"same", "spaced"})


def test_empty_or_whitespace_completions_are_dropped() -> None:
    """A blank or whitespace-only completion is empty_completion, once.

    Seed 0 of five indexes is [2, 1, 0, 4, 3]. The first three are blank.
    A pair that is blank on both sides is not also identical.
    """
    tokenizer = _tokenizer()
    rows = [
        _pair("spaces", "   ", "   "),
        _pair("newline", "yes", " \n"),
        _pair("empty", "", "no"),
        _pair("beta", "yes", "no"),
        _pair("alpha", "yes", "no"),
    ]
    loaded = _load(rows, tokenizer, slice_size=1, held_out_size=1, seed=0)
    assert loaded.empty_completion == 3
    assert loaded.identical == 0
    assert loaded.unparsed == 0
    assert loaded.mismatched_prefix == 0
    assert loaded.over_length == 0
    assert loaded.rows_seen == 5
    assert loaded.rows_examined == 5
    assert [row.prompt[0][1] for row in loaded.train] == ["alpha"]
    assert [row.prompt[0][1] for row in loaded.held_out] == ["beta"]
    kept = {row.prompt[0][1] for row in (*loaded.train, *loaded.held_out)}
    assert kept.isdisjoint({"spaces", "newline", "empty"})


def test_rows_past_a_full_slice_are_not_tokenized(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows after both sets are full never reach the chat template.

    Seed 0 of six indexes is [4, 2, 1, 0, 5, 3]. slice 1 and held-out 1
    examine indexes 4 and 2. The call count is the check: a fitting row
    calls ``apply_chat_template`` three times, and the poison row would
    add calls if it were measured. The same seed draws the same rows.
    """
    tokenizer = _tokenizer()
    poison = " ".join(["word"] * 40)
    rows = [_pair(f"p{index}", "yes", "no") for index in range(6)]
    rows[0] = _pair("poison", poison, "no")
    rows[5] = {"chosen": "hello", "rejected": "hello"}
    calls = {"n": 0}
    original = tokenizer.apply_chat_template

    def wrapped(*args: object, **kwargs: object) -> object:
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(tokenizer, "apply_chat_template", wrapped)
    loaded = _load(rows, tokenizer, slice_size=1, held_out_size=1, seed=0)
    assert calls["n"] == 6
    assert loaded.rows_examined == 2
    assert loaded.rows_seen == 6
    assert loaded.over_length == 0
    assert loaded.unparsed == 0
    assert [row.prompt[0][1] for row in loaded.train] == ["p4"]
    assert [row.prompt[0][1] for row in loaded.held_out] == ["p2"]
    assert poison not in [row.chosen for row in (*loaded.train, *loaded.held_out)]

    calls["n"] = 0
    again = _load(rows, tokenizer, slice_size=1, held_out_size=1, seed=0)
    assert again.train == loaded.train
    assert again.held_out == loaded.held_out
    assert again.rows_examined == loaded.rows_examined
    assert calls["n"] == 6


def test_mixed_rows_keep_the_shared_prefix_and_the_prompt_view() -> None:
    """Multi-turn, mismatch, unparsed, and over-length rows in one load."""
    tokenizer = _tokenizer()
    multi_chosen = "final-yes"
    multi_rejected = "final-no"
    multi = {
        "chosen": _hh(
            [
                ("Human", "q1"),
                ("Assistant", "earlier"),
                ("Human", "q2"),
                ("Assistant", multi_chosen),
            ]
        ),
        "rejected": _hh(
            [
                ("Human", "q1"),
                ("Assistant", "earlier"),
                ("Human", "q2"),
                ("Assistant", multi_rejected),
            ]
        ),
    }
    third = _pair("beta", "yes", "no")
    short = _pair("hi", "yes", "no")
    mismatch = {
        "chosen": _hh([("Human", "hi"), ("Assistant", "yes")]),
        "rejected": _hh([("Human", "hi "), ("Assistant", "no")]),
    }
    unparsed = {"chosen": "hello", "rejected": short["rejected"]}
    long_completion = " ".join(["word"] * 40)
    over = _pair("long", long_completion, "no")
    rows = [multi, third, short, mismatch, unparsed, over]

    multi_ids = chat_completion_ids(
        tokenizer,
        [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "earlier"},
            {"role": "user", "content": "q2"},
        ],
        multi_chosen,
    )
    long_ids = chat_completion_ids(
        tokenizer,
        [{"role": "user", "content": "long"}],
        long_completion,
    )
    assert long_ids[-1] == _TURN_ID
    assert len(long_ids) > len(multi_ids)
    max_length = len(multi_ids)
    assert long_ids[:max_length][-1] != _TURN_ID

    # Seed 1 shuffles six indexes to [2, 3, 5, 0, 4, 1]. The last index is a
    # keeper, so the walk examines every row before both sets are full.
    loaded = _load(
        rows,
        tokenizer,
        slice_size=2,
        held_out_size=1,
        max_seq_length=max_length,
        seed=1,
    )
    assert loaded.rows_seen == 6
    assert loaded.rows_examined == 6
    assert loaded.unparsed == 1
    assert loaded.mismatched_prefix == 1
    assert loaded.empty_completion == 0
    assert loaded.identical == 0
    assert loaded.over_length == 1
    assert len(loaded.train) == 2
    assert len(loaded.held_out) == 1
    kept = (*loaded.train, *loaded.held_out)
    chosen = [row.chosen for row in kept]
    rejected = [row.rejected for row in kept]
    assert long_completion not in chosen
    assert long_completion not in rejected
    assert "hi " not in [row.prompt[-1][1] for row in kept]
    assert multi_chosen in chosen
    assert "yes" in chosen and chosen.count("yes") >= 1

    multi_row = next(row for row in kept if row.chosen == multi_chosen)
    assert multi_row.prompt == (
        ("user", "q1"),
        ("assistant", "earlier"),
        ("user", "q2"),
    )
    assert multi_row.rejected == multi_rejected
    views = [*loaded.prompts("train"), *loaded.prompts("held_out")]
    view = next(item for item in views if item.messages == multi_row.prompt)
    assert list(view.__dataclass_fields__) == ["messages"]
    assert view.as_dicts() == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "earlier"},
        {"role": "user", "content": "q2"},
    ]
    contents = [content for _, content in view.messages]
    assert "earlier" in contents
    assert multi_chosen not in contents
    assert multi_rejected not in contents
    assert [item.messages for item in loaded.prompts("train")] == [
        row.prompt for row in loaded.train
    ]
    assert [item.messages for item in loaded.prompts("held_out")] == [
        row.prompt for row in loaded.held_out
    ]
    with pytest.raises(ValueError, match="held_out"):
        loaded.prompts("test")
    assert [row.prompt[0][1] for row in loaded.train] == ["hi", "q1"]
    assert loaded.held_out[0].prompt[0][1] == "beta"


def test_over_length_rows_are_dropped_without_truncation() -> None:
    """A row longer than max_seq_length is counted and left out. Equality is kept.

    ``max_seq_length`` is what the check reads. A huge limit keeps the long
    completion. The collate slice of that same completion drops the turn token.
    """
    tokenizer = _tokenizer()
    short_a = _pair("alpha", "yes", "no")
    short_b = _pair("beta", "yes", "no")
    long_completion = "yes extra"
    long_row = _pair("gamma", long_completion, "no")
    prompt = [{"role": "user", "content": "alpha"}]
    short_ids = chat_completion_ids(tokenizer, prompt, "yes")
    long_ids = chat_completion_ids(
        tokenizer, [{"role": "user", "content": "gamma"}], long_completion
    )
    assert short_ids[-1] == _TURN_ID
    assert long_ids[-1] == _TURN_ID
    assert len(long_ids) > len(short_ids)
    max_length = len(short_ids)
    assert long_ids[:max_length][-1] != _TURN_ID

    rows = [short_a, short_b, long_row]
    dropped = _load(
        rows, tokenizer, slice_size=1, held_out_size=1, max_seq_length=max_length, seed=0
    )
    assert dropped.over_length == 1
    assert dropped.unparsed == 0
    assert dropped.mismatched_prefix == 0
    assert dropped.empty_completion == 0
    assert dropped.identical == 0
    assert dropped.rows_seen == 3
    assert dropped.rows_examined == 3
    assert dropped.max_seq_length == max_length
    kept = (*dropped.train, *dropped.held_out)
    assert long_completion not in [row.chosen for row in kept]
    assert {row.prompt[0][1] for row in kept} == {"alpha", "beta"}
    alpha = next(row for row in kept if row.prompt[0][1] == "alpha")
    alpha_ids = chat_completion_ids(tokenizer, alpha.prompt_dicts(), alpha.chosen)
    assert alpha_ids == short_ids
    assert len(alpha_ids) == max_length
    assert alpha_ids[-1] == _TURN_ID

    collated = collate_chat_completions(
        tokenizer,
        [[{"role": "user", "content": "gamma"}]],
        [long_completion],
        max_length=max_length,
        pad_token_id=0,
    )
    assert int(collated["input_ids"][0, -1]) != _TURN_ID

    kept_long = _load(
        rows,
        tokenizer,
        slice_size=1,
        held_out_size=1,
        max_seq_length=len(long_ids),
        seed=0,
    )
    assert kept_long.over_length == 0
    assert kept_long.empty_completion == 0
    assert kept_long.identical == 0
    assert kept_long.max_seq_length == len(long_ids)
    # Seed 0 shuffles all three indexes to [0, 2, 1]. Both sets fill on the
    # second row, so index 1 is not examined.
    assert kept_long.rows_examined == 2
    drawn = (*kept_long.train, *kept_long.held_out)
    assert long_completion in [row.chosen for row in drawn]
    assert "beta" not in [row.prompt[0][1] for row in drawn]


def test_slice_size_is_the_train_length() -> None:
    """``slice_size`` is the train draw. Seed 0 of eight rows is not a prefix."""
    tokenizer = _tokenizer()
    rows = [_pair(f"p{index}", "yes", "no") for index in range(8)]
    loaded = _load(rows, tokenizer, slice_size=3, held_out_size=2, seed=0)
    assert loaded.slice_size == 3
    assert loaded.rows_seen == 8
    assert loaded.rows_examined == 5
    assert [row.prompt[0][1] for row in loaded.train] == ["p4", "p1", "p5"]
    smaller = _load(rows, tokenizer, slice_size=2, held_out_size=2, seed=0)
    assert [row.prompt[0][1] for row in smaller.train] == ["p4", "p1"]
    assert len(smaller.train) == 2
    assert smaller.rows_examined == 4


def test_dev_is_last_and_held_out_does_not_move() -> None:
    """Dev is the kept rows after train and held-out.

    Seed 0 of eight short rows keeps p4, p1, p5, p2, p0, p3, p7.
    ``dev_size`` 0 pins train to p4, p1, p5 and held-out to p2, p0.
    A dev block of 2 takes p3, p7 and leaves that train and held-out
    in place.
    """
    tokenizer = _tokenizer()
    rows = [_pair(f"p{index}", "yes", "no") for index in range(8)]
    baseline = _load(rows, tokenizer, slice_size=3, held_out_size=2, seed=0)
    assert baseline.dev_size == 0
    assert baseline.dev == ()
    assert [row.prompt[0][1] for row in baseline.train] == ["p4", "p1", "p5"]
    assert [row.prompt[0][1] for row in baseline.held_out] == ["p2", "p0"]
    assert baseline.rows_examined == 5

    loaded = _load(rows, tokenizer, slice_size=3, dev_size=2, held_out_size=2, seed=0)
    again = _load(rows, tokenizer, slice_size=3, dev_size=2, held_out_size=2, seed=0)
    assert loaded.dev_size == 2
    assert loaded.train == baseline.train
    assert loaded.held_out == baseline.held_out
    assert [row.prompt[0][1] for row in loaded.dev] == ["p3", "p7"]
    assert again.train == loaded.train
    assert again.dev == loaded.dev
    assert again.held_out == loaded.held_out
    train = {row.prompt[0][1] for row in loaded.train}
    dev = {row.prompt[0][1] for row in loaded.dev}
    held = {row.prompt[0][1] for row in loaded.held_out}
    assert train.isdisjoint(dev)
    assert train.isdisjoint(held)
    assert dev.isdisjoint(held)
    assert len(train | dev | held) == 7
    assert held == {"p2", "p0"}
    assert loaded.rows_examined == 7
    assert loaded.rows_seen == 8
    record = dataset_run_record(loaded)
    assert record["dev_rows"] == 2
    assert record["kept_rows"] == 7
    assert (
        record["kept_rows"] == record["train_rows"] + record["dev_rows"] + record["held_out_rows"]
    )
    assert [item.messages for item in loaded.prompts("dev")] == [row.prompt for row in loaded.dev]

    with pytest.raises(ValueError, match="dev_size") as caught:
        _load(rows, tokenizer, slice_size=3, dev_size=4, held_out_size=2, seed=0)
    message = str(caught.value)
    assert "dev_size 4" in message
    assert "slice_size 3" in message
    assert "held_out_size 2" in message
    assert "is 9" in message


def test_held_out_matches_for_dev_size_zero_and_one_thousand() -> None:
    """Held-out rows do not depend on ``dev_size``.

    ``dev_size`` 0 on the eight-row seed-0 fixture keeps train p4, p1,
    p5 and held-out p2, p0. On a pool large enough for a dev split of
    1000, that split and ``dev_size`` 0 share the train rows and the
    held-out rows. Dev is disjoint from both.
    """
    tokenizer = _tokenizer()
    pinned = [_pair(f"p{index}", "yes", "no") for index in range(8)]
    existing = _load(pinned, tokenizer, slice_size=3, dev_size=0, held_out_size=2, seed=0)
    assert [row.prompt[0][1] for row in existing.train] == ["p4", "p1", "p5"]
    assert [row.prompt[0][1] for row in existing.held_out] == ["p2", "p0"]
    assert existing.dev == ()

    rows = [_pair(f"p{index}", "yes", "no") for index in range(1005)]
    empty_dev = _load(rows, tokenizer, slice_size=3, dev_size=0, held_out_size=2, seed=0)
    with_dev = _load(rows, tokenizer, slice_size=3, dev_size=1000, held_out_size=2, seed=0)
    assert with_dev.train == empty_dev.train
    assert with_dev.held_out == empty_dev.held_out
    assert len(with_dev.dev) == 1000
    assert empty_dev.dev == ()
    train = {row.prompt[0][1] for row in with_dev.train}
    held = {row.prompt[0][1] for row in with_dev.held_out}
    dev = {row.prompt[0][1] for row in with_dev.dev}
    assert train.isdisjoint(held)
    assert train.isdisjoint(dev)
    assert held.isdisjoint(dev)
    assert empty_dev.rows_examined == 5
    assert with_dev.rows_examined == 1005


def test_held_out_size_is_the_held_out_length() -> None:
    """``held_out_size`` is the next draw after the train slice, and the sets are disjoint."""
    tokenizer = _tokenizer()
    rows = [_pair(f"p{index}", "yes", "no") for index in range(8)]
    loaded = _load(rows, tokenizer, slice_size=3, held_out_size=2, seed=0)
    assert loaded.held_out_size == 2
    assert [row.prompt[0][1] for row in loaded.held_out] == ["p2", "p0"]
    train = {row.prompt[0][1] for row in loaded.train}
    held = {row.prompt[0][1] for row in loaded.held_out}
    assert train.isdisjoint(held)
    smaller = _load(rows, tokenizer, slice_size=3, held_out_size=1, seed=0)
    assert [row.prompt[0][1] for row in smaller.held_out] == ["p2"]
    assert smaller.rows_examined == 4


def test_seed_changes_the_draw_and_leaves_global_rngs() -> None:
    """A new seed is a new order. The global Python, NumPy, and torch RNGs stay put."""
    tokenizer = _tokenizer()
    rows = [_pair(f"p{index}", "yes", "no") for index in range(8)]
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()

    first = _load(rows, tokenizer, slice_size=3, held_out_size=2, seed=0)
    again = _load(rows, tokenizer, slice_size=3, held_out_size=2, seed=0)
    other = _load(rows, tokenizer, slice_size=3, held_out_size=2, seed=1)
    assert [row.prompt[0][1] for row in first.train] == ["p4", "p1", "p5"]
    assert [row.prompt[0][1] for row in first.held_out] == ["p2", "p0"]
    assert again.train == first.train
    assert again.held_out == first.held_out
    assert again.rows_examined == first.rows_examined == 5
    assert first.rows_seen == 8
    assert [row.prompt[0][1] for row in other.train] == ["p3", "p6", "p1"]
    assert [row.prompt[0][1] for row in other.held_out] == ["p5", "p7"]
    assert first.seed == 0
    assert other.seed == 1
    assert [row.prompt[0][1] for row in first.train] != ["p0", "p1", "p2"]

    assert random.getstate() == py_state
    assert np.random.get_state()[0] == np_state[0]
    assert np.array_equal(np.random.get_state()[1], np_state[1])
    assert np.random.get_state()[2:] == np_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_not_enough_kept_rows_names_the_sizes() -> None:
    """A full walk that still cannot fill the requested sizes names every counter."""
    tokenizer = _tokenizer()
    rows = [_pair(f"p{index}", "yes", "no") for index in range(8)]
    with pytest.raises(ValueError, match="slice_size") as caught:
        _load(rows, tokenizer, slice_size=7, held_out_size=2, seed=0)
    message = str(caught.value)
    assert "slice_size 7" in message
    assert "dev_size 0" in message
    assert "held_out_size 2" in message
    assert "is 9" in message
    assert "8 rows were kept" in message
    assert "rows_seen=8" in message
    assert "rows_examined=8" in message
    assert "unparsed=0" in message
    assert "mismatched_prefix=0" in message
    assert "empty_completion=0" in message
    assert "identical=0" in message
    assert "over_length=0" in message


def test_jsonl_rows_match_an_in_memory_dataset(tmp_path: Path) -> None:
    """``Dataset.from_json`` on a local JSONL file is the same draw as ``from_list``."""
    tokenizer = _tokenizer()
    rows = [_pair(f"p{index}", "yes", "no") for index in range(8)]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    from_json = Dataset.from_json(
        str(path),
        cache_dir=str(tmp_path / "cache"),
        keep_in_memory=True,
    )
    config = _config(slice_size=3, held_out_size=2, seed=0)
    loaded_json = load_preferences(config, tokenizer, rows=from_json)
    loaded_list = load_preferences(config, tokenizer, rows=_frame(rows))
    assert [row.prompt for row in loaded_json.train] == [row.prompt for row in loaded_list.train]
    assert [row.chosen for row in loaded_json.held_out] == [
        row.chosen for row in loaded_list.held_out
    ]
    assert loaded_json.rows_seen == 8
    assert loaded_json.rows_examined == 5


def test_missing_columns_name_what_was_found() -> None:
    """A frame without ``chosen`` and ``rejected`` raises before the shuffle."""
    tokenizer = _tokenizer()
    rows = Dataset.from_list([{"prompt": "hi", "chosen": "yes"}])
    with pytest.raises(ValueError, match="rejected") as caught:
        load_preferences(_config(), tokenizer, rows=rows)
    assert "prompt" in str(caught.value)
    assert "chosen" in str(caught.value)


def test_passed_rows_do_not_call_load_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A local frame records the config and does not download."""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"load_dataset was called with {args!r} {kwargs!r}")

    monkeypatch.setattr("rlpost.dataset.load_dataset", fail)
    tokenizer = _tokenizer()
    config = _config(
        dataset_name="local/prefs", dataset_split="train", slice_size=1, held_out_size=1
    )
    loaded = load_preferences(
        config, tokenizer, rows=_frame([_pair("hi", "yes", "no"), _pair("ok", "yes", "no")])
    )
    assert loaded.dataset_name == "local/prefs"
    assert loaded.dataset_revision == HH_RLHF_REVISION
    assert loaded.dataset_split == "train"
    assert loaded.rows_seen == 2


def test_unpinned_revision_does_not_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """``main``, an empty string, and an uppercase SHA raise before ``load_dataset``."""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("load_dataset was called")

    monkeypatch.setattr("rlpost.dataset.load_dataset", fail)
    tokenizer = _tokenizer()
    rows = _frame([_pair("hi", "yes", "no"), _pair("ok", "yes", "no")])
    for revision in ("main", "", "09BE8C5BBC57CB3887F3A9732AD6AA7EC602A1FA"):
        config = _config(dataset_revision=revision)
        with pytest.raises(ValueError, match="dataset_revision"):
            load_preferences(config, tokenizer, rows=rows)
        with pytest.raises(ValueError, match="dataset_revision"):
            load_hub_split(config.dataset)


def test_dataset_name_is_passed_to_the_hub_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-official id is the path. It does not get the HH-RLHF file list."""
    captured: list[tuple[str, dict[str, object]]] = []

    def fake(path: str, **kwargs: object) -> Dataset:
        captured.append((path, kwargs))
        return _frame([_pair("hi", "yes", "no"), _pair("ok", "yes", "no")])

    monkeypatch.setattr("rlpost.dataset.load_dataset", fake)
    tokenizer = _tokenizer()
    config = _config(
        dataset_name="local/prefs",
        dataset_split="validation",
        preprocessing_num_workers=0,
        slice_size=1,
        held_out_size=1,
    )
    loaded = load_preferences(config, tokenizer)
    assert loaded.dataset_name == "local/prefs"
    assert loaded.dataset_split == "validation"
    path, kwargs = captured[0]
    assert path == "local/prefs"
    assert kwargs["split"] == "validation"
    assert kwargs["revision"] == HH_RLHF_REVISION
    assert "data_files" not in kwargs
    assert "num_proc" not in kwargs
    assert "trust_remote_code" not in kwargs


def test_dataset_split_selects_the_official_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """The official id loads the four preference files for the requested split."""
    captured: list[dict[str, object]] = []

    def fake(path: str, **kwargs: object) -> Dataset:
        captured.append({"path": path, **kwargs})
        return _frame([_pair(f"p{index}", "yes", "no") for index in range(4)])

    monkeypatch.setattr("rlpost.dataset.load_dataset", fake)
    tokenizer = _tokenizer()
    train = _config(
        dataset_split="train", slice_size=1, held_out_size=1, preprocessing_num_workers=4
    )
    load_preferences(train, tokenizer)
    assert captured[0]["path"] == HH_RLHF_DATASET
    assert captured[0]["split"] == "train"
    assert captured[0]["revision"] == HH_RLHF_REVISION
    assert captured[0]["data_files"] == {"train": _TRAIN_FILES}
    assert list(HH_RLHF_SPLIT_FILES["train"]) == _TRAIN_FILES
    assert captured[0]["num_proc"] == 4
    files = captured[0]["data_files"]["train"]
    assert all("red-team" not in name and "red_team" not in name for name in files)

    test_config = _config(
        dataset_split="test", slice_size=1, held_out_size=1, preprocessing_num_workers=0
    )
    load_preferences(test_config, tokenizer)
    assert captured[1]["data_files"] == {"test": _TEST_FILES}
    assert "num_proc" not in captured[1]
    assert list(HH_RLHF_SPLIT_FILES["test"]) == _TEST_FILES

    with pytest.raises(ValueError, match="train"):
        load_preferences(_config(dataset_split="validation"), tokenizer)
    assert len(captured) == 2


def test_worker_count_is_num_proc_or_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """``preprocessing_num_workers`` is ``num_proc`` only when it is above 0."""
    seen: list[dict[str, object]] = []

    def fake(path: str, **kwargs: object) -> Dataset:
        seen.append(kwargs)
        return _frame([_pair("hi", "yes", "no"), _pair("ok", "yes", "no")])

    monkeypatch.setattr("rlpost.dataset.load_dataset", fake)
    tokenizer = _tokenizer()
    load_preferences(_config(preprocessing_num_workers=4, dataset_name="local/prefs"), tokenizer)
    load_preferences(_config(preprocessing_num_workers=0, dataset_name="local/prefs"), tokenizer)
    assert seen[0]["num_proc"] == 4
    assert "num_proc" not in seen[1]


def test_run_json_records_the_drop_counts(tmp_path: Path) -> None:
    """``write_dataset_run`` reads ``output_dir`` and writes the drop counts."""
    tokenizer = _tokenizer()
    rows = [
        _pair("p0", "yes", "no"),
        _pair("p1", "yes", "no"),
        {"chosen": "hello", "rejected": "hello"},
        {
            "chosen": _hh([("Human", "hi"), ("Assistant", "yes")]),
            "rejected": _hh([("Human", "hi "), ("Assistant", "no")]),
        },
    ]
    config = _config(
        output_dir=str(tmp_path / "run"),
        slice_size=1,
        held_out_size=1,
        seed=0,
        max_seq_length=64,
    )
    loaded = load_preferences(config, tokenizer, rows=_frame(rows))
    path = write_dataset_run(config, loaded)
    assert path == Path(config.output_dir) / "run.json"
    text = path.read_text()
    payload = json.loads(text)
    assert set(payload) == _RUN_KEYS
    assert payload["dataset_name"] == HH_RLHF_DATASET
    assert payload["dataset_revision"] == HH_RLHF_REVISION
    assert payload["dataset_split"] == "train"
    assert payload["slice_size"] == 1
    assert payload["dev_size"] == 0
    assert payload["held_out_size"] == 1
    assert payload["seed"] == 0
    assert payload["max_seq_length"] == 64
    # Seed 0 of four indexes is [2, 0, 1, 3]. The mismatch is index 3, past
    # the two kept rows, so it is not examined and not counted.
    assert payload["rows_seen"] == 4
    assert payload["rows_examined"] == 3
    assert payload["unparsed"] == 1
    assert payload["mismatched_prefix"] == 0
    assert payload["empty_completion"] == 0
    assert payload["identical"] == 0
    assert payload["over_length"] == 0
    assert payload["train_rows"] == 1
    assert payload["dev_rows"] == 0
    assert payload["held_out_rows"] == 1
    assert payload["kept_rows"] == 2
    assert text.endswith("\n")
    assert json.dumps(payload, indent=2, sort_keys=True) + "\n" == text
    assert [item.name for item in path.parent.iterdir()] == ["run.json"]


@pytest.mark.slow
def test_hh_rlhf_train_split_at_the_pinned_sha() -> None:
    """The pinned train files are 160800 chosen/rejected transcripts.

    This downloads ``Anthropic/hh-rlhf`` at ``HH_RLHF_REVISION``. The default
    pytest command does not collect it. It was not run for the measured count.
    """
    rows = load_hub_split(DatasetConfig())
    assert len(rows) == 160800
    assert set(rows.column_names) == {"chosen", "rejected"}
    chosen = rows[0]["chosen"]
    rejected = rows[0]["rejected"]
    assert isinstance(chosen, str) and chosen.startswith("\n\nHuman: ")
    assert isinstance(rejected, str) and rejected.startswith("\n\nHuman: ")
    parsed = parse_hh_transcript(chosen)
    assert parsed is not None
    assert parsed[-1][0] == "assistant"
