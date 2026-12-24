"""Sizing probe for one DPO step and one PPO step.

This writes allocator byte counts for a tiny Llama whose vocabulary is the
Qwen size, 151936, and whose hidden size is 32. The logits dominate. The
file is sizing data, not a benchmark. It is not a throughput result and it
is not a Qwen2.5-0.5B run.

The full-step peak is ``torch.cuda.max_memory_allocated`` from a reset taken
after the weights are resident through the end of the trainer step, including
backward. The owner kill line for the logsumexp gather is 10% under the
log_softmax DPO peak at B=4, T=512, which is 6398444032 bytes.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from torch.optim import AdamW
from transformers import LlamaConfig, LlamaForCausalLM

import rlpost.dpo_engine as dpo_engine
import rlpost.ops as ops
import rlpost.ppo_engine as ppo_engine
from rlpost.config import TrainingConfig
from rlpost.dpo_engine import DPOTrainer
from rlpost.ppo_engine import PPOTrainer

VOCAB = 151_936
HIDDEN = 32
LAYERS = 2
KILL_BASELINE_BYTES = 6_398_444_032
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "benchmarks" / "results" / "s1.2c1-memory.json"


def product_bytes(batch: int, time: int, vocab: int = VOCAB) -> int:
    """fp32 byte count of a dense ``[batch, time, vocab]`` tensor."""
    return batch * time * vocab * 4


def unique_param_bytes(module: torch.nn.Module) -> int:
    """Bytes of parameter storage, counting a tied embedding once."""
    seen: set[int] = set()
    total = 0
    for param in module.parameters():
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += param.numel() * param.element_size()
    return total


def _git(root: Path) -> dict[str, object]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
    return {"sha": sha, "dirty": bool(status.strip()), "porcelain": status}


def wide_lm(seed: int, max_position: int) -> LlamaForCausalLM:
    """Random Llama. No download. Eager attention, tied input and head."""
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=HIDDEN * 2,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=max_position,
        attention_dropout=0.0,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation="eager",
    )
    return LlamaForCausalLM(config)


class WideValue(torch.nn.Module):
    """Embedding plus a linear map. Output shape ``[B, T]``."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
        self.proj = torch.nn.Linear(HIDDEN, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del attention_mask, position_ids
        return self.proj(self.embed(input_ids)).squeeze(-1)


def _mark(marks: list[dict[str, object]], name: str, **extra: object) -> None:
    torch.cuda.synchronize()
    row: dict[str, object] = {
        "name": name,
        "allocated": torch.cuda.memory_allocated(),
        "max_allocated": torch.cuda.max_memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
    }
    row.update(extra)
    marks.append(row)


def _watch_forward(module: torch.nn.Module, role: str, marks: list[dict[str, object]]) -> None:
    original = module.forward
    count = 0

    def forward(*args: object, **kwargs: object) -> object:
        nonlocal count
        out = original(*args, **kwargs)
        count += 1
        tensor = out.logits if hasattr(out, "logits") else out
        extra: dict[str, object] = {}
        if isinstance(tensor, torch.Tensor):
            extra["output_shape"] = list(tensor.shape)
            extra["output_nbytes"] = int(tensor.nbytes)
        _mark(marks, f"after_forward_{role}_{count}", **extra)
        return out

    module.forward = forward  # type: ignore[method-assign]


class _Marks:
    """Patches gather, entropy, and backward for one step, then restores them."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []
        self._gather_count = 0
        self._saved: list[tuple[object, str, object]] = []

    def install(self) -> None:
        marks = self.rows

        def gather(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
            self._gather_count += 1
            _mark(
                marks,
                f"before_gather_{self._gather_count}",
                logits_shape=list(logits.shape),
                logits_nbytes=int(logits.nbytes),
            )
            out = ops.gather_logprobs(logits, input_ids)
            _mark(marks, f"after_gather_{self._gather_count}")
            return out

        self._patch(dpo_engine, "gather_logprobs", gather)
        self._patch(ppo_engine, "gather_logprobs", gather)
        original_backward = torch.Tensor.backward

        def backward(self_tensor: torch.Tensor, *args: object, **kwargs: object) -> object:
            _mark(marks, "before_backward")
            try:
                return original_backward(self_tensor, *args, **kwargs)
            finally:
                _mark(marks, "after_backward")

        self._patch(torch.Tensor, "backward", backward)

    def watch_entropy(self, trainer: PPOTrainer) -> None:
        original = trainer.compute_entropy_bonus
        marks = self.rows

        def entropy(logits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            _mark(
                marks,
                "before_entropy",
                logits_shape=list(logits.shape),
                logits_nbytes=int(logits.nbytes),
            )
            out = original(logits, mask)
            _mark(marks, "after_entropy")
            return out

        trainer.compute_entropy_bonus = entropy  # type: ignore[method-assign]
        self._saved.append((trainer, "compute_entropy_bonus", original))

    def _patch(self, owner: object, name: str, value: object) -> None:
        self._saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def close(self) -> None:
        for owner, name, value in reversed(self._saved):
            setattr(owner, name, value)
        self._saved.clear()


def _release() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _by_name(marks: list[dict[str, object]], name: str) -> dict[str, object]:
    found = [row for row in marks if row["name"] == name]
    if len(found) != 1:
        raise RuntimeError(f"{name} appeared {len(found)} times")
    return found[0]


def run_dpo(batch: int, time: int, seed: int) -> dict[str, object]:
    """One ``train_token_step``. Completion mask is 0 on the first quarter."""
    _release()
    policy = wide_lm(seed, time).cuda()
    reference = wide_lm(seed + 1, time).cuda()
    trainer = DPOTrainer(TrainingConfig.toy_mode(), policy, reference, tokenizer=object())
    marks_holder: list[dict[str, object]] = []
    _watch_forward(policy, "policy", marks_holder)
    _watch_forward(reference, "reference", marks_holder)
    hook = _Marks()
    hook.rows = marks_holder
    hook.install()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    _mark(
        marks_holder,
        "weights_resident",
        policy_param_bytes=unique_param_bytes(policy),
        reference_param_bytes=unique_param_bytes(reference),
    )
    try:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        ids = torch.randint(0, VOCAB, (batch, time), generator=generator)
        attention = torch.ones(batch, time, dtype=torch.long)
        completion = torch.ones(batch, time)
        completion[:, : time // 4] = 0
        trainer.train_token_step(
            ids,
            attention,
            completion,
            ids.flip(1),
            attention,
            completion.clone(),
        )
        _mark(marks_holder, "after_step")
        status = "ok"
    except torch.cuda.OutOfMemoryError as exc:
        status = f"oom: {exc}"
    finally:
        hook.close()
    peak = int(marks_holder[-1]["max_allocated"]) if marks_holder else None
    result = {
        "algorithm": "dpo",
        "batch": batch,
        "time": time,
        "seed": seed,
        "status": status,
        "weights_resident_bytes": resident,
        "full_step_peak_bytes": peak,
        "product_B_T_V_bytes": product_bytes(batch, time),
        "product_B_Tm1_V_bytes": product_bytes(batch, time - 1),
        "marks": marks_holder,
    }
    del trainer, policy, reference
    _release()
    return result


def run_ppo(batch: int, time: int, seed: int) -> dict[str, object]:
    """One ``train_step`` at temperature 1. Prompt length is ``time // 4``."""
    _release()
    policy = wide_lm(seed, time).cuda()
    reference = wide_lm(seed + 1, time).cuda()
    reference.requires_grad_(False)
    value = WideValue(seed + 2).cuda()
    optimizer = AdamW(
        list(policy.parameters()) + list(value.parameters()),
        lr=5e-5,
        weight_decay=0.01,
    )
    trainer = PPOTrainer(TrainingConfig.toy_mode(), policy, value, reference, optimizer)
    marks: list[dict[str, object]] = []
    _watch_forward(policy, "policy", marks)
    _watch_forward(reference, "reference", marks)
    _watch_forward(value, "value", marks)
    hook = _Marks()
    hook.rows = marks
    hook.install()
    hook.watch_entropy(trainer)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    _mark(
        marks,
        "weights_resident",
        policy_param_bytes=unique_param_bytes(policy),
        reference_param_bytes=unique_param_bytes(reference),
        value_param_bytes=unique_param_bytes(value),
    )
    try:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        prompt = time // 4
        response = time - prompt
        ids = torch.randint(0, VOCAB, (batch, time), generator=generator).cuda()
        batch_dict: dict[str, torch.Tensor | str | float] = {
            "input_ids": ids,
            "rewards": torch.zeros(batch, time, device="cuda"),
            "values": torch.zeros(batch, time, device="cuda"),
            "dones": torch.zeros(batch, time, device="cuda"),
            "prompt_lengths": torch.full((batch,), prompt, dtype=torch.long, device="cuda"),
            "response_lengths": torch.full((batch,), response, dtype=torch.long, device="cuda"),
            "padding_side": "right",
            "temperature": 1.0,
        }
        old = torch.zeros(batch, time - 1, device="cuda")
        trainer.train_step(batch_dict, old)
        _mark(marks, "after_step")
        status = "ok"
    except torch.cuda.OutOfMemoryError as exc:
        status = f"oom: {exc}"
    finally:
        hook.close()
    before_entropy = _by_name(marks, "before_entropy") if status == "ok" else None
    after_entropy = _by_name(marks, "after_entropy") if status == "ok" else None
    entropy_delta = None
    if before_entropy is not None and after_entropy is not None:
        entropy_delta = int(after_entropy["allocated"]) - int(before_entropy["allocated"])
    ref_forward = _by_name(marks, "after_forward_reference_1") if status == "ok" else None
    ref_gather = _by_name(marks, "before_gather_1") if status == "ok" else None
    temperature_delta = None
    if ref_forward is not None and ref_gather is not None:
        temperature_delta = int(ref_gather["allocated"]) - int(ref_forward["allocated"])
    peak = int(marks[-1]["max_allocated"]) if marks else None
    result = {
        "algorithm": "ppo",
        "batch": batch,
        "time": time,
        "seed": seed,
        "temperature": 1.0,
        "status": status,
        "weights_resident_bytes": resident,
        "full_step_peak_bytes": peak,
        "product_B_T_V_bytes": product_bytes(batch, time),
        "product_B_Tm1_V_bytes": product_bytes(batch, time - 1),
        "reference_forward_to_gather_bytes": temperature_delta,
        "entropy_live_delta_bytes": entropy_delta,
        "marks": marks,
    }
    del trainer, optimizer, policy, reference, value
    _release()
    return result


def log_softmax_slice_peak(batch: int, time: int) -> dict[str, object]:
    """Peak delta of ``log_softmax`` on the non-contiguous shift. No grad."""
    _release()
    logits = torch.randn(batch, time, VOCAB, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = F.log_softmax(logits[:, :-1, :], dim=-1)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    row = {
        "op": "log_softmax_slice",
        "batch": batch,
        "time": time,
        "base_bytes": base,
        "delta_peak_bytes": peak - base,
        "output_nbytes": int(out.nbytes),
        "output_shape": list(out.shape),
    }
    del out, logits
    _release()
    return row


def scale_to_batch(peak: int, weights: int, old_batch: int, new_batch: int) -> int:
    """Scale the bytes above the resident weights. ``new_batch`` was not run."""
    return (peak - weights) * new_batch // old_batch + weights


def document(runs: list[dict[str, object]], ops_rows: list[dict[str, object]]) -> dict[str, object]:
    """One results document. Estimates are labelled and were not run at B=8."""
    ppo_512 = next(
        (row for row in runs if row["algorithm"] == "ppo" and row["time"] == 512),
        None,
    )
    estimate = None
    if (
        ppo_512 is not None
        and ppo_512["status"] == "ok"
        and ppo_512["full_step_peak_bytes"] is not None
    ):
        estimate = scale_to_batch(
            int(ppo_512["full_step_peak_bytes"]),
            int(ppo_512["weights_resident_bytes"]),
            int(ppo_512["batch"]),
            8,
        )
    return {
        "item": "S1.2c-1",
        "label": "sizing data, not a benchmark",
        "scope": (
            "Tiny LlamaForCausalLM, vocab 151936, hidden 32, 2 layers, eager "
            "attention, fp32, built in this script with no download. Quadro "
            "P2000 allocator bytes. The peaks include this tiny model's "
            "resident weights. They are not Qwen2.5-0.5B weights, the "
            "gradients of those weights, or AdamW moments for that model, "
            "and they are not a micro-batch size for that model."
        ),
        "git": _git(ROOT),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "dtype": "fp32",
        "vocab": VOCAB,
        "hidden": HIDDEN,
        "layers": LAYERS,
        "kill_baseline_bytes": KILL_BASELINE_BYTES,
        "kill_rule": (
            "The logsumexp DPO full-step peak at B=4, T=512 must be at least "
            "10% below kill_baseline_bytes. Otherwise the gather change is "
            "reverted. This baseline is the log_softmax measurement from the "
            "Part 1 session, not a number recomputed by a later run."
        ),
        "products_fp32_bytes": {
            "B4_T256_V": product_bytes(4, 256),
            "B4_T255_V": product_bytes(4, 255),
            "B4_T512_V": product_bytes(4, 512),
            "B4_T511_V": product_bytes(4, 511),
            "B8_T512_V": product_bytes(8, 512),
            "B8_T511_V": product_bytes(8, 511),
        },
        "op_peaks_no_grad": ops_rows,
        "runs": runs,
        "b8_estimate": {
            "ran": False,
            "formula": "(peak - weights_resident) * 8 / batch + weights_resident",
            "ppo_full_step_bytes": estimate,
            "source": "ppo batch 4 time 512 full_step_peak_bytes",
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S1.2c-1 sizing probe")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", choices=("dpo", "ppo", "all"), default="all")
    parser.add_argument("--time", type=int, action="append", dest="times")
    parser.add_argument("--label", default="log_softmax")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. This probe does not run on CPU.")
    times = args.times or [256, 512]
    runs: list[dict[str, object]] = []
    for time in times:
        if args.only in ("dpo", "all"):
            runs.append(run_dpo(4, time, seed=0))
        if args.only in ("ppo", "all"):
            runs.append(run_ppo(4, time, seed=0))
    ops_rows = [log_softmax_slice_peak(4, time) for time in times]
    payload = document(runs, ops_rows)
    payload["gather_label"] = args.label
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {"out": str(args.out), "label": args.label, "status": [row["status"] for row in runs]}
        )
    )


if __name__ == "__main__":
    main()
