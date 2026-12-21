# What the training code calls

This note is not a measured result. The module-by-module map, with tensor shapes and test status, is [CODE_MAP.md](../CODE_MAP.md).

`train.py` exits with status 2. S0.4 removed `DistributedPPOEngine`. The PPO update is `PPOTrainer` in `src/rlpost/ppo_engine.py`. The four `--tiny` commands train on CPU by default. `train-sft`, `train-reward`, and `run-dpo` take `--device` (`cpu` or `cuda`) and also take `--model`, `--dataset`, and `--config`, which load a pinned Hugging Face model through [S0.11e-a](../../ROADMAP.md#s011e-a-model-and-tokenizer-loading) and the HH-RLHF slice through [S0.11e-b](../../ROADMAP.md#s011e-b-dataset-loading). `run-ppo` does not load a model id yet.

What the remaining code does:

- `rollout.py` samples a response from a module that returns `.logits` and returns one `RolloutBatch`. The background generator-thread class was removed in S0.4. The CPU rollout buffer and the collator were removed in S0.7c.
- `utils/telemetry.py` can log a JSON event. Nothing in `tests/` constructs it.

An older draft of this page claimed a 40% GPU-memory reduction. That number was not a measurement. It is gone.

S0.9 removed the process-group module, the communication hooks, the async checkpoint writer, the multi-rank script, the cluster-layout YAML, and `docs/design.md`. S0.9b removed `NCCLProfiler`, `DistributedMetricsCollector`, the unused `TrainingConfig` device fields, and the unread ZeRO-3 config. Stage 2 builds rollout and weight-sync distribution from scratch.

## What is not wired

`python train.py` exits 2. It does not start a rollout or call `PPOTrainer`.

## Module dependency graph

```
train.py
  exits 2. It does not import the modules below.

The modules that still exist:
  ├─ rlpost.alignment.rollout
  │   └─ RolloutGenerator (autoregressive sampling)
  │
  ├─ rlpost.ppo_engine
  │   └─ PPOTrainer (the only PPO update)
  │
  └─ rlpost.utils.telemetry
      └─ RankAwareTelemetry (structured JSON logging)
```

## Files

| File | Purpose |
| --- | --- |
| `train.py` | Exits 2. Does not call `PPOTrainer` |
| `scripts/README.md` | Note for this directory |
| `ROADMAP.md` | Work status, notes, and change log |
| `src/rlpost/alignment/rollout.py` | Token sampler for one rollout batch |
| `src/rlpost/ppo_engine.py` | `PPOTrainer`, the only PPO update |
| `src/rlpost/utils/telemetry.py` | JSON logging. No test calls it |
