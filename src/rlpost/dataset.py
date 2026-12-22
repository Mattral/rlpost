"""Load Anthropic HH-RLHF preference rows and a prompt-only view of them.

The Hub dataset is ``Anthropic/hh-rlhf`` at ``HH_RLHF_REVISION`` (the
dataset API ``sha``, looked up 2026-12-10). Each cell is one transcript
shaped ``\\n\\nHuman: ... \\n\\nAssistant: ...``. This module parses those
strings. It does not use a conversational copy from the Hub.

The train slice, the held-out set, and the dev split are three disjoint
draws from the one Hub split named by ``dataset_split``. The held-out
set is not the published ``test`` split. Passing ``dataset_split="test"``
loads that split and then draws all three from it. Kept rows are taken
in that order: train, then held-out, then dev. ``dev_size`` defaults
to 0. With that default the dev split is empty and the held-out set is
the next kept rows after the train slice. A non-zero ``dev_size`` is
carved after the held-out set and does not move those rows.

``harmless-base``, ``helpful-base``, ``helpful-online``, and
``helpful-rejection-sampled`` are the preference files. ``red-team-attempts``
is a different schema and is not requested.

A row is dropped when a transcript does not parse, when the two
transcripts do not share a prompt prefix, when the chosen or rejected
completion is empty or whitespace, when those two completions are the
same text after ``str.strip``, or when the chat template makes the
prompt or either completion longer than ``max_seq_length``. A row is only one of those
counts. Drop counts cover the examined rows only. ``load_preferences``
shuffles every index with ``random.Random(seed)`` and then parses in
that order until the train slice, the held-out set, and the dev split
are full.
Rows after that point are not parsed and are not tokenized. Dropped
rows are not truncated: ``collate_chat_completions`` still slices to
``max_length``, and that slice can drop the turn token.

``load_preferences`` does not build a training ``DataLoader``.
``train-sft``, ``train-reward``, and ``run-dpo`` call it when they are
given ``--model`` and ``--dataset``. ``run-ppo`` does not.
"""

from __future__ import annotations

import enum
import json
import os
import random
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase

from rlpost.config import HH_RLHF_DATASET, DatasetConfig, TrainingConfig
from rlpost.hf_load import chat_completion_ids, chat_prompt_ids

# Same rule as ``hf_load._COMMIT``. Duplicated so this module does not
# import the policy loader's private name. ``main`` is not a pin.
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

# One space after the colon. ``re.split`` keeps the speaker because the
# group is capturing. A leading empty part means the text started on a turn.
_TURN = re.compile(r"\n\n(Human|Assistant): ")

# Alphabetical Hub paths. ``red-team-attempts/red_team_attempts.jsonl.gz``
# is omitted on purpose.
HH_RLHF_SPLIT_FILES: dict[str, tuple[str, ...]] = {
    "train": (
        "harmless-base/train.jsonl.gz",
        "helpful-base/train.jsonl.gz",
        "helpful-online/train.jsonl.gz",
        "helpful-rejection-sampled/train.jsonl.gz",
    ),
    "test": (
        "harmless-base/test.jsonl.gz",
        "helpful-base/test.jsonl.gz",
        "helpful-online/test.jsonl.gz",
        "helpful-rejection-sampled/test.jsonl.gz",
    ),
}


class _Drop(enum.Enum):
    """Why a row was not kept. A row is counted in one of these, not two."""

    UNPARSED = "unparsed"
    MISMATCH = "mismatched_prefix"
    EMPTY = "empty_completion"
    IDENTICAL = "identical"
    OVER_LENGTH = "over_length"


@dataclass(frozen=True)
class PromptRow:
    """Prompt messages for PPO. No chosen or rejected completion."""

    messages: tuple[tuple[str, str], ...]

    def as_dicts(self) -> list[dict[str, str]]:
        """``role`` / ``content`` dicts, in order, for the chat template."""
        return [{"role": role, "content": content} for role, content in self.messages]


@dataclass(frozen=True)
class PreferenceRow:
    """One kept preference row. Messages are stored, not token ids.

    ``prompt`` is every turn except the last assistant turn. ``chosen``
    and ``rejected`` are that last turn's text. A pair whose stripped
    texts are equal is dropped. So is a completion that is empty or only
    whitespace. The stored text is not stripped.
    """

    prompt: tuple[tuple[str, str], ...]
    chosen: str
    rejected: str

    def prompt_dicts(self) -> list[dict[str, str]]:
        """``role`` / ``content`` dicts for the prompt turns."""
        return [{"role": role, "content": content} for role, content in self.prompt]

    def completion_messages(self, completion: str) -> list[dict[str, str]]:
        """Prompt turns plus one assistant completion. Nothing is sliced."""
        if not isinstance(completion, str):
            raise TypeError(f"completion must be a string, got {type(completion).__name__}")
        return [*self.prompt_dicts(), {"role": "assistant", "content": completion}]


@dataclass(frozen=True)
class LoadedPreferences:
    """The train slice, the dev split, the held-out set, and the drop counts.

    All three are carved from ``dataset_split``. They are disjoint.
    ``prompts`` is the same rows with the completions removed.
    ``rows_seen`` is the length of the frame. ``rows_examined`` is how
    many rows were parsed. Drop counts cover the examined rows only.
    ``dev_size`` 0 leaves ``dev`` empty.
    """

    dataset_name: str
    dataset_revision: str
    dataset_split: str
    slice_size: int
    dev_size: int
    held_out_size: int
    seed: int
    max_seq_length: int
    rows_seen: int
    rows_examined: int
    unparsed: int
    mismatched_prefix: int
    empty_completion: int
    identical: int
    over_length: int
    train: tuple[PreferenceRow, ...]
    dev: tuple[PreferenceRow, ...]
    held_out: tuple[PreferenceRow, ...]

    def prompts(self, split: str = "train") -> tuple[PromptRow, ...]:
        """Prompt messages for ``train``, ``dev``, or ``held_out``, in order.

        PPO reads the train view. ``dev`` and ``held_out`` are the seeded
        carve-outs, not the Hub ``test`` split.
        """
        if split == "train":
            rows = self.train
        elif split == "dev":
            rows = self.dev
        elif split == "held_out":
            rows = self.held_out
        else:
            raise ValueError(f"split must be 'train', 'dev', or 'held_out', got {split!r}")
        return tuple(PromptRow(messages=row.prompt) for row in rows)


def parse_hh_transcript(text: object) -> tuple[tuple[str, str], ...] | None:
    """Turns of one HH-RLHF transcript, or ``None`` when it does not parse.

    The text must start with ``\\n\\nHuman: ``. Speakers then alternate.
    The last turn is an assistant turn. ``Human`` becomes ``user``.
    Contents are not stripped. A non-string is ``None``.
    """
    if not isinstance(text, str) or not text.startswith("\n\nHuman: "):
        return None
    parts = _TURN.split(text)
    if not parts or parts[0] != "":
        return None
    body = parts[1:]
    if len(body) < 4 or len(body) % 2 != 0:
        return None
    turns: list[tuple[str, str]] = []
    for index in range(0, len(body), 2):
        speaker = body[index]
        content = body[index + 1]
        if not isinstance(speaker, str) or not isinstance(content, str):
            return None
        expected = "Human" if index % 4 == 0 else "Assistant"
        if speaker != expected:
            return None
        role = "user" if speaker == "Human" else "assistant"
        turns.append((role, content))
    if len(turns) < 2 or turns[-1][0] != "assistant" or turns[-2][0] != "user":
        return None
    return tuple(turns)


def _require_dataset_revision(revision: str) -> str:
    """Reject a branch name before any Hub call."""
    if not isinstance(revision, str) or _COMMIT.fullmatch(revision) is None:
        raise ValueError(
            "dataset_revision must be a 40-character lowercase commit SHA. "
            f"Got {revision!r}. A branch name such as 'main' is not a pin."
        )
    return revision


def load_hub_split(dataset: DatasetConfig) -> Dataset:
    """Download one split. This does not tokenize and does not slice.

    For ``Anthropic/hh-rlhf`` the ``data_files`` are the four preference
    directories. Any other id is passed through with the split and the
    revision only. ``preprocessing_num_workers`` is ``num_proc`` when it
    is greater than 0, and it is omitted when it is 0. ``trust_remote_code``
    is not passed.

    Args:
        dataset: Reads the dataset id, revision, split, and worker count.

    Raises:
        ValueError: The revision is not a commit SHA, or the official
            dataset is asked for a split other than ``train`` or ``test``.
    """
    if not isinstance(dataset, DatasetConfig):
        raise TypeError(f"dataset must be DatasetConfig, got {type(dataset).__name__}")
    revision = _require_dataset_revision(dataset.dataset_revision)
    kwargs: dict[str, object] = {"split": dataset.dataset_split, "revision": revision}
    if dataset.preprocessing_num_workers > 0:
        kwargs["num_proc"] = dataset.preprocessing_num_workers
    if dataset.dataset_name == HH_RLHF_DATASET:
        files = HH_RLHF_SPLIT_FILES.get(dataset.dataset_split)
        if files is None:
            raise ValueError(
                f"Anthropic/hh-rlhf split must be 'train' or 'test', got {dataset.dataset_split!r}."
            )
        kwargs["data_files"] = {dataset.dataset_split: list(files)}
    return load_dataset(dataset.dataset_name, **kwargs)


def _exceeds(tokenizer: PreTrainedTokenizerBase, row: PreferenceRow, max_length: int) -> bool:
    """True when the unsliced prompt or either completion is past ``max_length``.

    Comparison is ``>``. A row of exactly ``max_length`` is kept. The
    token lists are not sliced.
    """
    prompt = row.prompt_dicts()
    if len(chat_prompt_ids(tokenizer, prompt)) > max_length:
        return True
    if len(chat_completion_ids(tokenizer, prompt, row.chosen)) > max_length:
        return True
    return len(chat_completion_ids(tokenizer, prompt, row.rejected)) > max_length


def _keep_row(
    chosen: object,
    rejected: object,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> PreferenceRow | _Drop:
    """Parse one pair. A row is only one drop.

    The checks run in order: unparsed, mismatched prefix, empty or
    whitespace-only completion, identical completions, then over-length.
    Empty is ``str.strip`` on either completion. Identical compares the
    stripped texts, so ``yes`` and ``yes `` are one answer. It is not
    applied to a blank pair. Kept text is not stripped.
    Over-length is the check that calls the chat template.
    """
    chosen_turns = parse_hh_transcript(chosen)
    rejected_turns = parse_hh_transcript(rejected)
    if chosen_turns is None or rejected_turns is None:
        return _Drop.UNPARSED
    if chosen_turns[:-1] != rejected_turns[:-1]:
        return _Drop.MISMATCH
    chosen_text = chosen_turns[-1][1]
    rejected_text = rejected_turns[-1][1]
    if chosen_text.strip() == "" or rejected_text.strip() == "":
        return _Drop.EMPTY
    if chosen_text.strip() == rejected_text.strip():
        return _Drop.IDENTICAL
    row = PreferenceRow(
        prompt=chosen_turns[:-1],
        chosen=chosen_text,
        rejected=rejected_text,
    )
    if _exceeds(tokenizer, row, max_length):
        return _Drop.OVER_LENGTH
    return row


def _columns(dataset: Dataset) -> tuple[list[object], list[object]]:
    """The ``chosen`` and ``rejected`` columns, or an error that names what is there."""
    names = list(dataset.column_names)
    if "chosen" not in names or "rejected" not in names:
        raise ValueError(f"preference rows need columns 'chosen' and 'rejected'. Found {names}.")
    return list(dataset["chosen"]), list(dataset["rejected"])


def load_preferences(
    config: TrainingConfig,
    tokenizer: PreTrainedTokenizerBase,
    *,
    rows: Dataset | None = None,
) -> LoadedPreferences:
    """Parse a preference split into train, dev, and held-out sets.

    ``rows`` skips ``load_dataset``. The revision SHA is still required,
    and the recorded id, revision, split, sizes, and seed still come from
    ``config``. When ``rows`` is omitted, ``load_hub_split`` downloads
    ``config.dataset``.

    Every index is shuffled with ``random.Random(seed)`` before any row
    is parsed. Rows are then parsed in that order until
    ``slice_size + dev_size + held_out_size`` rows are kept. Rows after
    that point are not parsed and are not tokenized. Drop counts cover
    the examined rows only. ``rows_seen`` is the length of the frame.
    ``rows_examined`` is how many rows were parsed. The shuffle does not
    reseed the global Python, NumPy, or torch generators, and it does
    not sort the draw. The first ``slice_size`` kept rows are the train
    slice. The next ``held_out_size`` kept rows are the held-out set.
    The next ``dev_size`` kept rows are the dev split. ``dev_size`` 0
    leaves the dev split empty, and the held-out set is then the next
    kept rows after the train slice. A non-zero ``dev_size`` does not
    move the train slice or the held-out set.

    Args:
        config: Reads ``seed`` and the dataset fields named on
            ``DatasetConfig``. ``output_dir`` is not read here.
        tokenizer: Chat template used to measure a row that reaches the
            length check. Ids are not stored.
        rows: Local ``chosen`` / ``rejected`` rows. ``None`` loads the Hub.

    Raises:
        ValueError: The revision is not a SHA, the columns are missing,
            or the walk ends with fewer kept rows than
            ``slice_size + dev_size + held_out_size``. The message names
            ``slice_size``, ``dev_size``, and ``held_out_size``, the kept
            count, ``rows_seen``, ``rows_examined``, and the five drop
            counts.
    """
    if not isinstance(config, TrainingConfig):
        raise TypeError(f"config must be TrainingConfig, got {type(config).__name__}")
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(f"tokenizer must be a tokenizer, got {type(tokenizer).__name__}")
    revision = _require_dataset_revision(config.dataset.dataset_revision)
    if rows is None:
        rows = load_hub_split(config.dataset)
    elif not isinstance(rows, Dataset):
        raise TypeError(f"rows must be a Dataset, got {type(rows).__name__}")

    chosen_column, rejected_column = _columns(rows)
    rows_seen = len(rows)
    unparsed = 0
    mismatched = 0
    empty_completion = 0
    identical = 0
    over_length = 0
    kept: list[PreferenceRow] = []
    max_length = config.dataset.max_seq_length
    slice_size = config.dataset.slice_size
    dev_size = config.dataset.dev_size
    held_out_size = config.dataset.held_out_size
    need = slice_size + dev_size + held_out_size
    order = list(range(rows_seen))
    random.Random(config.seed).shuffle(order)
    examined = 0
    for index in order:
        if len(kept) >= need:
            break
        examined += 1
        decision = _keep_row(chosen_column[index], rejected_column[index], tokenizer, max_length)
        if decision is _Drop.UNPARSED:
            unparsed += 1
        elif decision is _Drop.MISMATCH:
            mismatched += 1
        elif decision is _Drop.EMPTY:
            empty_completion += 1
        elif decision is _Drop.IDENTICAL:
            identical += 1
        elif decision is _Drop.OVER_LENGTH:
            over_length += 1
        else:
            kept.append(decision)

    if len(kept) < need:
        raise ValueError(
            f"slice_size {slice_size} plus dev_size {dev_size} plus "
            f"held_out_size {held_out_size} is {need}, "
            f"and {len(kept)} rows were kept "
            f"(rows_seen={rows_seen}, rows_examined={examined}, "
            f"unparsed={unparsed}, mismatched_prefix={mismatched}, "
            f"empty_completion={empty_completion}, identical={identical}, "
            f"over_length={over_length})."
        )

    train = tuple(kept[:slice_size])
    held = tuple(kept[slice_size : slice_size + held_out_size])
    dev = tuple(kept[slice_size + held_out_size : slice_size + held_out_size + dev_size])
    return LoadedPreferences(
        dataset_name=config.dataset.dataset_name,
        dataset_revision=revision,
        dataset_split=config.dataset.dataset_split,
        slice_size=slice_size,
        dev_size=dev_size,
        held_out_size=held_out_size,
        seed=config.seed,
        max_seq_length=max_length,
        rows_seen=rows_seen,
        rows_examined=examined,
        unparsed=unparsed,
        mismatched_prefix=mismatched,
        empty_completion=empty_completion,
        identical=identical,
        over_length=over_length,
        train=train,
        dev=dev,
        held_out=held,
    )


def dataset_run_record(loaded: LoadedPreferences) -> dict[str, object]:
    """JSON-ready counts for ``{output_dir}/run.json``.

    ``train_rows``, ``dev_rows``, and ``held_out_rows`` are the sizes of
    the three sets. ``kept_rows`` is their sum. The keep rate is
    ``kept_rows / rows_examined``. ``rows_seen`` is the length of the
    frame. ``rows_examined`` is how many rows were parsed. Drop counts
    cover the examined rows only.
    """
    if not isinstance(loaded, LoadedPreferences):
        raise TypeError(f"loaded must be LoadedPreferences, got {type(loaded).__name__}")
    return {
        "dataset_name": loaded.dataset_name,
        "dataset_revision": loaded.dataset_revision,
        "dataset_split": loaded.dataset_split,
        "slice_size": loaded.slice_size,
        "dev_size": loaded.dev_size,
        "held_out_size": loaded.held_out_size,
        "seed": loaded.seed,
        "max_seq_length": loaded.max_seq_length,
        "rows_seen": loaded.rows_seen,
        "rows_examined": loaded.rows_examined,
        "unparsed": loaded.unparsed,
        "mismatched_prefix": loaded.mismatched_prefix,
        "empty_completion": loaded.empty_completion,
        "identical": loaded.identical,
        "over_length": loaded.over_length,
        "train_rows": len(loaded.train),
        "dev_rows": len(loaded.dev),
        "held_out_rows": len(loaded.held_out),
        "kept_rows": len(loaded.train) + len(loaded.dev) + len(loaded.held_out),
    }


def write_dataset_run(config: TrainingConfig, loaded: LoadedPreferences) -> Path:
    """Write ``dataset_run_record`` to ``{output_dir}/run.json``.

    The write is a temp file in that directory, an ``fsync``, and
    ``os.replace``. Keys are sorted. The commands do not call this. They
    put ``dataset_run_record`` inside their own ``run.json``.
    """
    if not isinstance(config, TrainingConfig):
        raise TypeError(f"config must be TrainingConfig, got {type(config).__name__}")
    text = json.dumps(dataset_run_record(loaded), indent=2, sort_keys=True) + "\n"
    path = Path(config.output_dir) / "run.json"
    _atomic_text(path, text)
    return path


def _atomic_text(path: Path, text: str) -> None:
    """Write ``text`` via a temp file and ``os.replace``. Same shape as the trainers."""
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
