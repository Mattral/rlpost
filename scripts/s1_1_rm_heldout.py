"""Build the S1.1 held-out reward-model results.

Run this from the repository root with the project virtualenv.

Score the primary and secondary scorers and write pair bits::

    python scripts/s1_1_rm_heldout.py score --out /tmp/s11_pair_outcomes.json

``score`` is a CPU fp32 run. It loads one reward model at a time. It
writes pair bits only. It does not write the results file.

Rebuild ``benchmarks/results/s1.1-rm-heldout.json`` from those bits::

    python scripts/s1_1_rm_heldout.py assemble \\
        --pair-bits /tmp/s11_pair_outcomes.json \\
        --results benchmarks/results/s1.1-rm-heldout.json

Without ``--pair-bits``, ``assemble`` reads ``chosen_wins`` from the
results file and recomputes the paired statistics. Fields marked carried
over are copied from that file. ``assemble`` does not print them.

Every results field is ``{"value": ..., "provenance": ...}``.
``provenance`` is either ``recomputed`` or ``carried over from the
step-A session log (not reproducible from the repo)``. Carried-over
values are quoted in the S1.1 notes in ``ROADMAP.md`` and are not
quoted anywhere else.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

RECOMPUTED = "recomputed"
CARRIED = "carried over from the step-A session log (not reproducible from the repo)"
LABELS = {RECOMPUTED, CARRIED}

HELD_OUT_SIZE = 256
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261221
THREADS = 16
BATCH_ATOL = 1e-4

SCORED = (
    {
        "key": "grm2b",
        "role": "primary",
        "model_id": "Ray2333/GRM-gemma2-2B-rewardmodel-ft",
        "revision": "6a6e503f3c03a88e92c34c4e6860045eb88ec6e9",
        "family": "grm",
        "batch_size": 2,
    },
    {
        "key": "skywork06",
        "role": "secondary",
        "model_id": "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
        "revision": "8c14a4e9e6321deaf572544339b16b8d6bbe8886",
        "family": "skywork",
        "batch_size": 8,
    },
)

# Keys on the two scored models that assemble copies instead of computing.
CARRIED_ON_SCORED = (
    "params",
    "bf16_weight_bytes",
    "bf16_weight_bytes_note",
    "license",
    "hh_rlhf",
    "torch",
    "transformers",
    "n_template_fail",
    "n_over_length",
    "pearson_char",
    "pearson_token",
    "n_corr",
    "pearson_note",
    "load_seconds",
    "score_seconds",
    "peak_rss_kib",
    "peak_rss_gib_2dp",
    "batch_matches_unbatched",
)

QUOTE_SKIP = {
    "ROADMAP.md",
    "benchmarks/results/s1.1-rm-heldout.json",
}


class RawNumber(str):
    """A JSON number kept as its original text."""


def leaf(value: object, provenance: str) -> dict[str, object]:
    if provenance not in LABELS:
        raise ValueError(provenance)
    return {"value": value, "provenance": provenance}


def unwrap(node: object) -> object:
    """The stored value, whether this file is the old shape or the labeled one."""
    if isinstance(node, dict) and "value" in node and "provenance" in node:
        return node["value"]
    return node


def _parse_constant(text: str) -> object:
    return json.loads(
        text,
        parse_int=int,
        parse_float=RawNumber,
    )


def load_json(path: Path) -> object:
    return _parse_constant(path.read_text())


def dumps(obj: object) -> str:
    """JSON text. ``RawNumber`` is written as its original digits."""

    def prep(node: object) -> object:
        if isinstance(node, RawNumber):
            return f"__RAW__{node}__"
        if isinstance(node, dict):
            return {key: prep(value) for key, value in node.items()}
        if isinstance(node, list):
            return [prep(value) for value in node]
        return node

    text = json.dumps(prep(obj), indent=2)
    return re.sub(r'"__RAW__(.+?)__"', lambda match: match.group(1), text)


def _quantile(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return float(lo), float(hi)


def paired_intervals(grm: np.ndarray, sky: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """Point and 95% percentile interval for each accuracy and the difference.

    One ``default_rng(20261221)`` draws the shared resample indexes.
    """
    if grm.shape != sky.shape or grm.ndim != 1:
        raise ValueError("pair bits must be one shared 1-d vector")
    n = int(grm.shape[0])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
    out: dict[str, tuple[float, float, float]] = {}
    for name, bits in (("grm", grm), ("sky", sky)):
        lo, hi = _quantile(bits[idx].mean(axis=1))
        out[name] = (float(bits.mean()), lo, hi)
    diff = (grm[idx] - sky[idx]).mean(axis=1)
    lo, hi = _quantile(diff)
    out["difference"] = (float((grm - sky).mean()), lo, hi)
    return out


def mcnemar_exact(grm: np.ndarray, sky: np.ndarray) -> dict[str, object]:
    """Exact two-sided McNemar test on discordant pairs.

    The p-value is the sum of Bin(n, 0.5) probabilities whose binomial
    coefficient is at most the observed one, divided by 2^n. n is the
    number of discordant pairs.
    """
    b = int(np.sum((grm == 1) & (sky == 0)))
    c = int(np.sum((grm == 0) & (sky == 1)))
    n_discordant = b + c
    observed = comb(n_discordant, b)
    numerator = sum(
        comb(n_discordant, i) for i in range(n_discordant + 1) if comb(n_discordant, i) <= observed
    )
    return {
        "b_grm_correct_skywork_wrong": b,
        "c_grm_wrong_skywork_correct": c,
        "n_discordant": n_discordant,
        "p": numerator / (2**n_discordant),
    }


def preference_agreement(grm: np.ndarray, sky: np.ndarray) -> tuple[int, str]:
    agree = int(np.sum(grm == sky))
    note = f"The two scorers prefer the same completion ({agree}/{int(grm.shape[0])})."
    return agree, note


def assert_labeled(node: object, path: str = "$") -> None:
    """Every leaf is a value plus one of the two provenance labels."""
    if isinstance(node, dict):
        if "provenance" in node or "value" in node:
            if set(node) != {"value", "provenance"}:
                raise ValueError(f"{path} mixes a value with other keys")
            if node["provenance"] not in LABELS:
                raise ValueError(f"{path} has provenance {node['provenance']!r}")
            if isinstance(node["value"], dict):
                raise ValueError(f"{path} hides fields inside value")
            return
        if not node:
            raise ValueError(f"{path} is an empty object")
        for key, value in node.items():
            assert_labeled(value, f"{path}.{key}")
        return
    if isinstance(node, list):
        if not node:
            raise ValueError(f"{path} is an unlabeled empty list")
        for index, value in enumerate(node):
            assert_labeled(value, f"{path}[{index}]")
        return
    raise ValueError(f"{path} is an unlabeled {type(node).__name__}")


def _number_text(value: object) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, RawNumber):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return json.dumps(value)
    return None


def carried_number_texts(node: object) -> set[str]:
    """Digit strings of carried-over numbers that are not also recomputed."""
    carried: set[str] = set()
    recomputed: set[str] = set()

    def walk(item: object) -> None:
        if isinstance(item, dict) and set(item) == {"value", "provenance"}:
            text = _number_text(item["value"])
            if text is None:
                return
            if item["provenance"] == CARRIED:
                carried.add(text)
            elif item["provenance"] == RECOMPUTED:
                recomputed.add(text)
            return
        if isinstance(item, dict):
            for value in item.values():
                walk(value)
        elif isinstance(item, list):
            for value in item:
                walk(value)

    walk(node)
    distinctive = set()
    for text in carried - recomputed:
        if len(text) >= 5:
            distinctive.add(text)
    return distinctive


def _base_text(root: Path, relative: str, base: str | None) -> str | None:
    """Text of this path at merge-base with origin/main, if the path existed."""
    if base is None:
        return None
    try:
        return subprocess.check_output(
            ["git", "show", f"{base}:{relative}"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        ).decode(errors="replace")
    except subprocess.CalledProcessError:
        return None


def quote_violations(root: Path, document: object) -> list[str]:
    """Carried-over numbers this change quotes outside the S1.1 notes.

    ``ROADMAP.md`` and the results JSON are the notes. A digit string that
    the same file already contained on main is a dataset or config fact
    from an earlier commit, such as the HH-RLHF train-split length. This
    check flags quotations added since that merge-base. It needs
    ``origin/main`` in the checkout. CI fetches full history for that.
    """
    needles = carried_number_texts(document)
    if not needles:
        return []
    try:
        base = subprocess.check_output(
            ["git", "merge-base", "HEAD", "origin/main"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        base = None
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    names = {name.decode() for name in tracked.split(b"\0") if name}
    names.update(
        (
            "scripts/s1_1_rm_heldout.py",
            "scripts/README.md",
            "docs/PREREGISTRATION.md",
            "docs/index.md",
            "tests/test_s1_1_rm_heldout.py",
        )
    )
    violations = []
    for relative in sorted(names):
        if relative in QUOTE_SKIP:
            continue
        path = root / relative
        if not path.is_file() or path.suffix not in {".md", ".py", ".yml", ".yaml", ".toml"}:
            continue
        text = path.read_text(errors="replace")
        committed = _base_text(root, relative, base)
        for needle in needles:
            if needle not in text:
                continue
            if committed is not None and needle in committed:
                continue
            violations.append(f"{relative} quotes carried-over number {needle}")
    return violations


def _ci_block(point: float, lo: float, hi: float, method: str) -> dict[str, object]:
    provenance = RECOMPUTED
    return {
        "method": leaf(method, provenance),
        "draws": leaf(BOOTSTRAP_DRAWS, provenance),
        "seed": leaf(BOOTSTRAP_SEED, provenance),
        "percentile": leaf([2.5, 97.5], provenance),
        "point": leaf(point, provenance),
        "lo": leaf(lo, provenance),
        "hi": leaf(hi, provenance),
    }


def _wrap_carried(node: object) -> object:
    if isinstance(node, dict) and set(node) == {"value", "provenance"}:
        if node["provenance"] != CARRIED:
            raise ValueError("refusing to re-label a recomputed field as carried over")
        return node
    if isinstance(node, dict):
        return {key: _wrap_carried(value) for key, value in node.items()}
    if isinstance(node, list) and any(isinstance(item, (dict, list)) for item in node):
        return [_wrap_carried(item) for item in node]
    return leaf(node, CARRIED)


def _model_id(model: object) -> str:
    value = unwrap(model["model_id"]) if isinstance(model, dict) else None
    if not isinstance(value, str):
        raise TypeError("model_id is missing")
    return value


def _wins_from_model(model: dict[str, object]) -> list[int]:
    wins = unwrap(model["chosen_wins"])
    if not isinstance(wins, list) or not wins:
        raise ValueError(f"{_model_id(model)} has no chosen_wins to recompute from")
    return [int(item) for item in wins]


def build_document(
    *,
    grm_wins: list[int],
    sky_wins: list[int],
    grm_ties: int,
    sky_ties: int,
    grm_max_position: int | None,
    sky_max_position: int | None,
    existing_models: list[dict[str, object]],
    carried_top: dict[str, object],
) -> dict[str, object]:
    grm = np.asarray(grm_wins, dtype=np.int8)
    sky = np.asarray(sky_wins, dtype=np.int8)
    if int(grm.shape[0]) != HELD_OUT_SIZE or int(sky.shape[0]) != HELD_OUT_SIZE:
        raise ValueError(f"pair bits must have length {HELD_OUT_SIZE}")
    if int(grm_ties) != 0 or int(sky_ties) != 0:
        raise ValueError("pair bits encode a tie as a loss; n_ties must be 0")
    intervals = paired_intervals(grm, sky)
    mcnemar = mcnemar_exact(grm, sky)
    agree, agree_note = preference_agreement(grm, sky)
    by_id = {_model_id(model): model for model in existing_models}
    scored_ids = {spec["model_id"] for spec in SCORED}
    max_position = {
        SCORED[0]["model_id"]: grm_max_position,
        SCORED[1]["model_id"]: sky_max_position,
    }
    wins_by_id = {
        SCORED[0]["model_id"]: grm_wins,
        SCORED[1]["model_id"]: sky_wins,
    }
    interval_by_id = {
        SCORED[0]["model_id"]: intervals["grm"],
        SCORED[1]["model_id"]: intervals["sky"],
    }

    models: list[object] = []
    for spec in SCORED:
        source = by_id[spec["model_id"]]
        point, lo, hi = interval_by_id[spec["model_id"]]
        position = max_position[spec["model_id"]]
        existing_position = source["max_position_embeddings"]
        if position is not None:
            position_leaf = leaf(int(position), RECOMPUTED)
        elif (
            isinstance(existing_position, dict)
            and existing_position.get("provenance") == RECOMPUTED
        ):
            position_leaf = existing_position
        else:
            position_leaf = _wrap_carried(unwrap(existing_position))
        built: dict[str, object] = {
            "role": leaf(spec["role"], RECOMPUTED),
            "model_id": leaf(spec["model_id"], RECOMPUTED),
            "revision": leaf(spec["revision"], RECOMPUTED),
            "family_format": leaf(spec["family"], RECOMPUTED),
            "device": leaf("cpu", RECOMPUTED),
            "dtype": leaf("float32", RECOMPUTED),
            "num_labels": leaf(1, RECOMPUTED),
            "max_position_embeddings": position_leaf,
            "n_pairs": leaf(int(grm.shape[0]), RECOMPUTED),
            "n_scored": leaf(int(grm.shape[0]), RECOMPUTED),
            "n_chosen_wins": leaf(int(sum(wins_by_id[spec["model_id"]])), RECOMPUTED),
            "n_ties": leaf(0, RECOMPUTED),
            "accuracy": leaf(point, RECOMPUTED),
            "accuracy_ci_95": _ci_block(point, lo, hi, "paired_bootstrap"),
            "batch_size": leaf(spec["batch_size"], RECOMPUTED),
            "chosen_wins": leaf(wins_by_id[spec["model_id"]], RECOMPUTED),
        }
        for key in CARRIED_ON_SCORED:
            built[key] = _wrap_carried(unwrap(source[key]))
        models.append(built)

    for model in existing_models:
        if _model_id(model) in scored_ids:
            continue
        models.append(_wrap_carried({key: unwrap(value) for key, value in model.items()}))

    difference_point, difference_lo, difference_hi = intervals["difference"]
    document: dict[str, object] = {
        "item": leaf("S1.1", RECOMPUTED),
        "measured_on": _wrap_carried(unwrap(carried_top["measured_on"])),
        "recorded_on": _wrap_carried(unwrap(carried_top["recorded_on"])),
        "protocol": {
            "accuracy": leaf("strict score(chosen) > score(rejected)", RECOMPUTED),
            "score": leaf("single pooled logit at the rightmost non-pad token", RECOMPUTED),
            "attention": leaf("eager", RECOMPUTED),
            "trust_remote_code": leaf(False, RECOMPUTED),
            "padding_side": leaf("right", RECOMPUTED),
            "threads": leaf(THREADS, RECOMPUTED),
            "cuda_visible_devices": leaf("", RECOMPUTED),
            "batch_matches_unbatched_atol": leaf(BATCH_ATOL, RECOMPUTED),
            "gpu": leaf("not used", RECOMPUTED),
        },
        "pair_source": _wrap_carried(unwrap(carried_top["pair_source"])),
        "length_baseline": _wrap_carried(unwrap(carried_top["length_baseline"])),
        "pair_bits": {
            "source": leaf(RECOMPUTED, RECOMPUTED),
            "reason": leaf(
                "chosen_wins for the primary and secondary scorers are pair bits. "
                "assemble() computes accuracies, paired bootstrap intervals, "
                "McNemar's test, and preference agreement from those bits. "
                "A carried-over field is copied from this file and is not "
                "recomputed from the repository.",
                RECOMPUTED,
            ),
        },
        "models": models,
        "paired_comparison": {
            "left": leaf(SCORED[0]["model_id"], RECOMPUTED),
            "right": leaf(SCORED[1]["model_id"], RECOMPUTED),
            "difference": leaf("left accuracy minus right accuracy", RECOMPUTED),
            "method": leaf(
                "Same 10000 resample indexes as the two paired accuracy "
                "intervals. numpy default_rng(20261221).",
                RECOMPUTED,
            ),
            "point": leaf(difference_point, RECOMPUTED),
            "lo": leaf(difference_lo, RECOMPUTED),
            "hi": leaf(difference_hi, RECOMPUTED),
            "includes_zero": leaf(bool(difference_lo <= 0.0 <= difference_hi), RECOMPUTED),
            "statistically_indistinguishable_on_256_pairs": leaf(
                bool(difference_lo <= 0.0 <= difference_hi), RECOMPUTED
            ),
            "mcnemar": {
                "test": leaf("exact two-sided binomial on discordant pairs", RECOMPUTED),
                "method": leaf(
                    "Sum of Bin(n, 0.5) probabilities whose binomial "
                    "coefficient is at most the observed coefficient, divided "
                    "by 2^n. n is the number of discordant pairs.",
                    RECOMPUTED,
                ),
                **{key: leaf(value, RECOMPUTED) for key, value in mcnemar.items()},
            },
            "preference_agreement": {
                "n_agree": leaf(agree, RECOMPUTED),
                "n": leaf(int(grm.shape[0]), RECOMPUTED),
                "rate": leaf(agree / int(grm.shape[0]), RECOMPUTED),
                "note": leaf(agree_note, RECOMPUTED),
            },
        },
        "not_scored": _wrap_carried(unwrap(carried_top["not_scored"])),
    }
    assert_labeled(document)
    return document


def assemble(pair_bits: dict[str, object] | None, results_path: Path) -> dict[str, object]:
    existing = load_json(results_path)
    if not isinstance(existing, dict):
        raise TypeError("results JSON must be an object")
    models = existing["models"]
    if not isinstance(models, list):
        raise TypeError("models must be a list")
    by_id = {_model_id(model): model for model in models if isinstance(model, dict)}
    if pair_bits is None:
        grm_spec = SCORED[0]
        sky_spec = SCORED[1]
        grm_wins = _wins_from_model(by_id[grm_spec["model_id"]])
        sky_wins = _wins_from_model(by_id[sky_spec["model_id"]])
        grm_ties = int(unwrap(by_id[grm_spec["model_id"]]["n_ties"]))
        sky_ties = int(unwrap(by_id[sky_spec["model_id"]]["n_ties"]))
        grm_max = None
        sky_max = None
    else:
        grm_raw = pair_bits[SCORED[0]["key"]]
        sky_raw = pair_bits[SCORED[1]["key"]]
        if not isinstance(grm_raw, dict) or not isinstance(sky_raw, dict):
            raise TypeError("pair bits must map the two scored models")
        grm_wins = [int(item) for item in grm_raw["chosen_wins"]]
        sky_wins = [int(item) for item in sky_raw["chosen_wins"]]
        grm_ties = int(grm_raw["n_ties"])
        sky_ties = int(sky_raw["n_ties"])
        grm_max = int(grm_raw["max_position_embeddings"])
        sky_max = int(sky_raw["max_position_embeddings"])
    return build_document(
        grm_wins=grm_wins,
        sky_wins=sky_wins,
        grm_ties=grm_ties,
        sky_ties=sky_ties,
        grm_max_position=grm_max,
        sky_max_position=sky_max,
        existing_models=[model for model in models if isinstance(model, dict)],
        carried_top=existing,
    )


def _dump_pairs() -> list[dict[str, object]]:
    from transformers import AutoTokenizer

    from rlpost.config import TrainingConfig
    from rlpost.dataset import load_preferences

    cfg = TrainingConfig.default_config()
    cfg = cfg.model_copy(
        update={
            "output_dir": "/tmp/s11_unused",
            "dataset": cfg.dataset.model_copy(update={"held_out_size": HELD_OUT_SIZE}),
        }
    )
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.policy_model_id,
        revision=cfg.model.policy_model_revision,
        trust_remote_code=False,
    )
    loaded = load_preferences(cfg, tokenizer)
    if len(loaded.held_out) != HELD_OUT_SIZE:
        raise SystemExit(f"held-out carve kept {len(loaded.held_out)} rows")
    rows = []
    for row in loaded.held_out:
        rows.append(
            {
                "prompt": [[role, content] for role, content in row.prompt],
                "chosen": row.chosen,
                "rejected": row.rejected,
            }
        )
    return rows


def _render(tokenizer: object, messages: list[dict[str, str]], family: str) -> str:
    text = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        messages, tokenize=False, add_generation_prompt=False
    )
    if not isinstance(text, str):
        raise TypeError(type(text).__name__)
    bos = tokenizer.bos_token  # type: ignore[attr-defined]
    if family == "skywork" and bos and text.startswith(bos):
        text = text[len(bos) :]
    return text


def _forward_scores(model: object, tokenizer: object, texts: list[str]) -> list[float]:
    import torch

    encoded = tokenizer(  # type: ignore[operator]
        texts,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=False,
        padding=True,
    )
    with torch.inference_mode():
        logits = model(  # type: ignore[operator]
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        ).logits
    flat = logits.detach().float().reshape(len(texts), -1)
    if flat.shape[-1] != 1:
        raise RuntimeError(tuple(logits.shape))
    return [float(value) for value in flat[:, 0].tolist()]


def _score_one(pairs: list[dict[str, object]], spec: dict[str, object]) -> dict[str, object]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(THREADS)
    model_id = str(spec["model_id"])
    revision = str(spec["revision"])
    family = str(spec["family"])
    batch_size = int(spec["batch_size"])
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        trust_remote_code=False,
    )
    model.eval()
    pad_id = model.config.pad_token_id
    if pad_id is None or int(model.config.num_labels) != 1:
        raise RuntimeError(f"pad={pad_id} labels={model.config.num_labels}")
    tokenizer.pad_token_id = int(pad_id)
    tokenizer.padding_side = "right"
    max_positions = int(model.config.max_position_embeddings)
    prepared: list[tuple[str, str]] = []
    for pair in pairs:
        prompt = pair["prompt"]
        if not isinstance(prompt, list):
            raise TypeError("prompt")
        chosen = [{"role": role, "content": content} for role, content in prompt]
        chosen.append({"role": "assistant", "content": str(pair["chosen"])})
        rejected = [{"role": role, "content": content} for role, content in prompt]
        rejected.append({"role": "assistant", "content": str(pair["rejected"])})
        prepared.append((_render(tokenizer, chosen, family), _render(tokenizer, rejected, family)))
    solo_chosen = _forward_scores(model, tokenizer, [prepared[0][0]])[0]
    solo_rejected = _forward_scores(model, tokenizer, [prepared[0][1]])[0]
    both = _forward_scores(model, tokenizer, [prepared[0][0], prepared[0][1]])
    if abs(solo_chosen - both[0]) > BATCH_ATOL or abs(solo_rejected - both[1]) > BATCH_ATOL:
        raise RuntimeError("batched scores disagree with the unbatched first pair")
    chosen_scores: list[float] = []
    rejected_scores: list[float] = []
    started = time.perf_counter()
    for start in range(0, len(prepared), batch_size):
        chunk = prepared[start : start + batch_size]
        texts = [item[0] for item in chunk] + [item[1] for item in chunk]
        values = _forward_scores(model, tokenizer, texts)
        half = len(chunk)
        chosen_scores.extend(values[:half])
        rejected_scores.extend(values[half:])
        print(
            f"progress {model_id} {len(chosen_scores)}/{len(prepared)} "
            f"{time.perf_counter() - started:.1f}s",
            flush=True,
        )
    wins = [1 if left > right else 0 for left, right in zip(chosen_scores, rejected_scores)]
    ties = sum(left == right for left, right in zip(chosen_scores, rejected_scores))
    del model
    del tokenizer
    return {
        "model_id": model_id,
        "revision": revision,
        "n_wins": int(sum(wins)),
        "n_ties": int(ties),
        "chosen_wins": wins,
        "max_position_embeddings": max_positions,
    }


def score_pair_bits(out: Path) -> None:
    pairs = _dump_pairs()
    payload = {spec["key"]: _score_one(pairs, spec) for spec in SCORED}
    out.write_text(json.dumps(payload))
    summary = {
        spec["key"]: {
            "n_wins": payload[spec["key"]]["n_wins"],
            "n_ties": payload[spec["key"]]["n_ties"],
        }
        for spec in SCORED
    }
    print(json.dumps(summary), flush=True)


def _command_score(args: argparse.Namespace) -> None:
    score_pair_bits(Path(args.out))


def _command_assemble(args: argparse.Namespace) -> None:
    results = Path(args.results)
    bits = None if args.pair_bits is None else load_json(Path(args.pair_bits))
    if bits is not None and not isinstance(bits, dict):
        raise TypeError("pair bits must be an object")
    document = assemble(bits, results)
    results.write_text(dumps(document) + "\n")
    violations = quote_violations(Path.cwd(), document)
    if violations:
        raise SystemExit("\n".join(violations))
    agree = document["paired_comparison"]["preference_agreement"]["note"]["value"]
    print(agree, flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="write pair bits for the two scorers")
    score.add_argument("--out", required=True, help="path for the pair-bit JSON")
    score.set_defaults(func=_command_score)
    rebuild = commands.add_parser("assemble", help="rebuild the labeled results JSON")
    rebuild.add_argument(
        "--pair-bits",
        help="JSON from score. Omitted means read chosen_wins from --results.",
    )
    rebuild.add_argument(
        "--results",
        default="benchmarks/results/s1.1-rm-heldout.json",
        help="results JSON to read and replace",
    )
    rebuild.set_defaults(func=_command_assemble)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
