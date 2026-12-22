# rlpost

Code for language-model post-training: supervised fine-tuning, a reward model, PPO, and DPO.

The repository was formerly [Improving-LLM-Models-with-RLHF-PPO-DPO](https://github.com/Mattral/Improving-LLM-Models-with-RLHF-PPO-DPO).

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](pyproject.toml)

## Measured scope

Unit-tested on CPU. No GPU benchmark yet. The S0.10 note in [ROADMAP.md](ROADMAP.md) is a smoke test, not a benchmark.

Check on 2026-12-22, Python 3.12.3, torch 2.15.0+cpu, `.venv`. The 2026-12-20 clock was measured on another machine (PyPI torch `2.15.0+cu132`), so this clock is its own measurement.

- `pytest --collect-only -q` collects 326 tests. The per-file counts sum to 326.
- `pytest -q` exits 0 and prints 326 progress marks. The shell clock around that command read 143.95s.
- `ruff check .` and `ruff format --check .` pass under the config in `pyproject.toml`.
- Three `@pytest.mark.slow` tests are not in that count. The default command does not collect them, and they were not run. One would download Qwen2.5-0.5B-Instruct. One would download the pinned HH-RLHF train split. One would run `run-dpo` on both.
- Tests marked `gpu` are not in that count. The default command does not collect them.

Recount after you change tests:

```bash
.venv/bin/python -m pytest --collect-only -q
```

There is no coverage number in this README. A green coverage run has not been recorded.

## What is in the tree

| Path | What it is |
| --- | --- |
| `src/rlpost/config.py` | Pydantic configs. `TrainingConfig.toy_mode()` and `from_yaml`. Tested in `tests/test_config.py`. |
| `src/rlpost/hf_load.py` | `load_policy`: a pinned causal LM, chat-template prompt ids, dropout off, and a frozen reference copy. Offline tests in `tests/test_hf_load.py`. `train-sft`, `train-reward`, and `run-dpo` call it with `--model`. |
| `src/rlpost/ops.py` | `gather_logprobs`: logits at position `t` score token `t+1`. Shape `[B, T, V]` in, `[B, T-1]` out. `response_token_mask` marks generated response tokens in that layout. `clip_gradients` clips when `max_grad_norm` is positive and leaves the gradients alone when it is `0`. |
| `src/rlpost/ppo_engine.py` | The only PPO implementation: `PPOTrainer`. GAE, a clipped policy loss, a value loss (unclipped unless `value_clip` is set), entropy, and a per-token KL (default `k2`). Losses and advantages use the response-token mask. `train_step` uses `gather_logprobs`. |
| `src/rlpost/dpo_engine.py` | `DPOTrainer` and `run_dpo_training`. `run-dpo` calls them. |
| `src/rlpost/sft_engine.py` | Completion-token SFT. `train-sft` calls `run_sft_training`. |
| `src/rlpost/reward_engine.py` | Bradley-Terry reward model, and `CausalLMRewardModel` for a loaded policy. `train-reward` calls `run_reward_training`. |
| `src/rlpost/batching.py` | Collators. The string ones serve `--tiny`. The chat-template ones serve `--model`. |
| `src/rlpost/provenance.py` | The git SHA and dirty flag, library versions, device, dtype, model, and dataset that `run.json` records. |
| `src/rlpost/dataset.py` | HH-RLHF preference loader. Indexes are shuffled, then parsed until the train slice, the held-out set, and the dev split are full, in that order. Unparsed rows, mismatched prefixes, empty completions, identical completions, and over-length rows are dropped. `train-sft`, `train-reward`, and `run-dpo` call it with `--dataset`. |
| `src/rlpost/device.py` | Places a batch on the module device. A CPU tensor going to CUDA is pinned, then copied. |
| `src/rlpost/cli.py` | Four Typer commands. `train-sft`, `train-reward`, and `run-dpo` take `--device` (default `cpu`) plus either `--tiny` or `--model`, `--dataset`, and `--config`. `run-ppo` stays `--tiny` and has no `--device`. See below. |
| `train.py` | Exits with status 2. It does not call `PPOTrainer`. |
| `configs/` | YAML for a toy run and a default run. |

Work still open is tracked in [ROADMAP.md](ROADMAP.md).

## DPO

DPO trains on preference pairs and does not train a reward model. The loss uses a frozen reference policy.

`log π(y|x)` is the sum of completion-token log-probabilities. `compute_log_probs` calls `gather_logprobs` (position `t` scores token `t+1`) and multiplies by `completion_mask[:, 1:]`. Prompt tokens and padding contribute 0. The reduction is a sum, not a mean.

The sigmoid loss, label smoothing 0:

```
chosen_reward   = beta * (logp_policy_chosen - logp_ref_chosen)
rejected_reward = beta * (logp_policy_rejected - logp_ref_rejected)
loss            = -logsigmoid(chosen_reward - rejected_reward).mean()
```

`beta` is `AlignmentConfig.dpo_beta` (default 0.1, must be > 0). It is not the PPO `kl_coefficient`. The margin is the mean of `chosen_reward - rejected_reward`. Accuracy is the fraction of rows with `chosen_reward > rejected_reward`.

Parity is against TRL 1.17.1 `DPOTrainer._compute_loss` (`loss_type` sigmoid, `label_smoothing` 0). That method sums completion-token log-probs the same way. On CPU, torch 2.15, the tiny Llama, the loss matched within `1e-6`. The logged mean of the sums matched within `1e-5`. The measured gap on that mean was `1.907e-6` on the two batch-of-2 layouts, seeds 0–5. On the batch of 4 the largest |loss − TRL loss| was `1.1920928955078125e-07`, the largest |gradient| gap was `8.940696716308594e-08`, and the largest logged-mean gap was `1.9073486328125e-06`.

`python -m rlpost.cli run-dpo --tiny` trains `tiny_lm` on CPU. It does not download a model. With neither `--tiny` nor `--model`, the command exits non-zero and writes no `run.json`.

## PPO

`PPOTrainer` in `ppo_engine.py` is the only PPO implementation. The step is GAE, then a clipped probability ratio, a value loss, an entropy bonus, and a KL penalty. With `value_clip` unset, the value term is `value_loss_coefficient * mean(0.5 * (V - R)^2)`. With `value_clip = c` (`c >= 0`), it is `value_loss_coefficient * mean(0.5 * max((V - R)^2, (V_clip - R)^2))`, where `V_clip = V_old + clip(V - V_old, -c, c)`. A radius that never binds matches the unset loss. `c` is not `ppo_epsilon`.

The KL penalty is a per-token estimator on the sampled tokens. The loss differentiates it with the sampled token held fixed. At each token, `lr = log p_ref - log p_policy`.

`k1 = -lr`. The value is unbiased for KL(policy || reference), and a token can be negative. The expected gradient w.r.t. the policy logits is 0, so the loss rejects `k1`. That value is the InstructGPT penalty inside the reward, `reward - beta * k1`. This trainer does not shape rewards that way.

`k2 = 0.5 * lr^2`. The value is always >= 0 and biased for the KL. The expected gradient equals the gradient of KL(policy || reference). This is the default, because the loss is meant to follow that KL.

`k3 = exp(lr) - 1 - lr`. The value is unbiased for KL(policy || reference) and >= 0 at every token. The expected gradient equals the gradient of KL(reference || policy), the reverse direction. TRL 1.17.1 `GRPOTrainer._compute_loss` uses this expression. On identical log-probabilities the values match. GRPO's default `use_bias_correction_kl` then multiplies by an importance ratio. That product is not this estimator.

The value and the gradient name different KLs for `k1` and `k3` because the backward does not differentiate through which token was sampled.

`train_step` calls `gather_logprobs` for the policy and the reference. Logits at position `t` score token `t+1`. The policy ratio and the KL mean both use those log-probabilities, shape `[B, T-1]`. One response mask is built from the rollout lengths. Index `t` of the gathered mask is 1 when token `t+1` is a generated response token, and 0 for prompt and padding. Policy loss, entropy, KL, GAE, and the value loss all use that gathered mask, shape `[B, T-1]`. Each mean is `sum(x * mask) / sum(mask)`. Advantage normalisation uses only those positions. GAE reads the rollout values (`V_old = batch["values"]`), not the live value head, so advantages and returns stay fixed across epochs. Returns are `A + V_old`. The live value prediction is `value_out[:, :-1]`, the state before each action. The value loss trains that prediction. The sequence reward sits on the last response token. The `[B, T]` mask only places that reward. `kl_estimator="k1"` is rejected when the config is built. The two step tests run on a tiny causal LM. The clipped surrogate, both value losses, the entropy term, and the KL estimators are tested. The entropy scalar is the mean of TRL 1.17.1 `entropy_from_logits` on the rows the mask keeps.

## SFT

`train-sft --tiny` trains `tiny_causal_lm` on a fixed list of prompt and completion strings. The loss is the mean negative log-likelihood of the completion tokens. Logits at position `t` score token `t+1`, and the kept mask is `completion_mask[:, 1:]`. Prompt tokens and padding are not targets. The logit on the last prompt position stays in the loss, because it predicts the first completion token.

The learning rate on that command is `1e-2`. That is not a tuned rate. The decrease test uses 8 steps, seed 7, and batch size 4. The check is the completion-token NLL of every tiny row. After those 8 updates it is lower than before any update.

## Reward model

`train-reward --tiny` trains `tiny_reward_model` on a fixed list of preference pairs. One score per sequence. The loss is:

```
loss = -logsigmoid(r_chosen - r_rejected).mean()
```

Equal scores give `ln 2`. The learning rate on that command is `1e-1`. That is not a tuned rate. The separation test uses 8 steps, seed 7, and batch size 4. After those updates every tiny pair has `r_chosen > r_rejected`, and the mean of `r_chosen - r_rejected` is higher than before any update.

## Command line

```bash
python -m rlpost.cli train-sft --tiny --steps 2 --output-dir ./outputs/sft-tiny
python -m rlpost.cli train-reward --tiny --steps 2 --output-dir ./outputs/reward-tiny
python -m rlpost.cli run-ppo --tiny --steps 2 --output-dir ./outputs/ppo-tiny
python -m rlpost.cli run-dpo --tiny --steps 2 --output-dir ./outputs/dpo-tiny
```

`train-sft`, `train-reward`, and `run-dpo` take `--device`. The default is `cpu`. `cuda` moves the model before the optimizer is built, and each batch is copied onto that device. `cuda` requires a CUDA build of torch. `run-ppo` has no `--device`. The commands below leave the default in place.

`train-sft --tiny` builds one tiny Llama and trains it on CPU. It does not download a model. With neither `--tiny` nor `--model`, the command exits non-zero and writes no `run.json`. `--checkpoint` writes a checkpoint at the end. `--resume` loads that file first. A test runs 4 steps in one process and 2 plus 2 across processes. Losses and metrics match with `==`. Policy weights match with `torch.equal`.

`train-reward --tiny` builds one tiny sequence scorer and trains it on CPU. It does not download a model. With neither `--tiny` nor `--model`, the command exits non-zero and writes no `run.json`. The same 4-step and 2-plus-2 check matches losses, metrics, and the reward weights.

`run-ppo --tiny` builds one tiny Llama, a value head, and freezes a copy of that initial policy as the reference. It does not download a model. The prompts are a fixed list. The reward on each row is the sum of the response-window token ids. Pad id 0 adds nothing, and EOS is included. That sum is written on the last real response token. Without `--tiny` the command exits non-zero and writes no `run.json`. At step 0 the reference matches the policy, so on the response mask the ratio is 1, the KL is 0 for `k2` and `k3`, and the clip fraction is 0. A test runs 4 steps in one process and 2 plus 2 across processes. Losses and metrics match with `==`. Policy, value, and reference weights match with `torch.equal`.

`run-dpo --tiny` builds one tiny Llama and freezes a copy of that initial policy as the reference. It tokenizes a fixed list of preference strings and takes `--steps` updates on CPU. With neither `--tiny` nor `--model`, the command exits non-zero and writes no `run.json`. `--checkpoint` writes a checkpoint at the end. `--resume` loads that file first. At step 0 the loss is ln 2, within absolute tolerance `1e-6`, and the margin is 0. A test runs 4 steps in one process and 2 plus 2 across processes. Losses and metrics match with `==`. Weights match with `torch.equal`.

### A pinned model and HH-RLHF

```bash
python -m rlpost.cli run-dpo --model Qwen/Qwen2.5-0.5B-Instruct --dataset Anthropic/hh-rlhf \
  --config configs/default.yaml --steps 2 --output-dir ./outputs/dpo-qwen
```

`train-sft`, `train-reward`, and `run-dpo` take `--model`, `--dataset`, and `--config` instead of `--tiny`. The three go together. `--model` replaces `policy_model_id` and `--dataset` replaces `dataset_name` in the YAML. The revision pins, the dtype, the split, the slice sizes, `max_seq_length`, and the optimizer come from the YAML. `--seed` and `--batch-size` replace the YAML values only when passed. The model loads through `load_policy`, with dropout off. The rows load through `load_preferences`.

SFT trains on the chat-template prompt plus the chosen completion. The prompt tokens are not targets. The reward model is the loaded policy's transformer body with a linear head on the last attended token. DPO's reference is a frozen copy of the loaded policy. `data_loss_before` and `data_loss_after` for SFT, and the margins for the reward model, are measured on the held-out set.

`run.json` records `provenance` and `source`. `provenance` is the git SHA and dirty flag of the checkout that holds the package, the torch, transformers, and trl versions, and the device and dtype of the parameters. `source` is the model id, revision, and dtype, whether the id is a local directory, and the dataset record: id, revision, split, sizes, seed, `max_seq_length`, `rows_seen`, `rows_examined`, and every drop count. A local directory does not check the revision, so for a local id that field is what was passed.

The offline tests save a tiny Llama with `attention_dropout` 0.5 and write HH-format rows to a temp directory. Each command takes 4 steps in one process and 2 plus 2 across fresh processes. Losses and metrics match with `==`. Weights match with `torch.equal`. The first `run-dpo` loss is ln 2 within `1e-6`. The run on Qwen and HH-RLHF is `@pytest.mark.slow` and was not run. `run-ppo` does not take `--model` yet. That is S0.11e-c2 in [ROADMAP.md](ROADMAP.md).

### Stored configs

`TrainingConfig.toy_mode()` sets the policy id to `distilgpt2` and leaves `policy_model_revision` empty. `load_policy` rejects that empty revision. The dataset id is `Anthropic/hh-rlhf` at commit `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`. That SHA is the Hugging Face dataset API `sha`, looked up on 2026-12-10. The stored slice is 1024 and the held-out set is 128. The batch size is 8 and `max_seq_length` is 256. `TrainingConfig.default_config()` names `Qwen/Qwen2.5-0.5B-Instruct` at commit `7ae557604adf67be50417f59c2c2f167def9a775` (model API `sha`, looked up on 2026-11-30) and the same dataset pin, slice, and held-out size. Its `max_seq_length` is 512. `configs/default.yaml` holds the same values, and `--config configs/default.yaml` reads them. There is no reference model id. The reference is a frozen copy of the policy. Those are stored defaults. They are not a measured run.

## Install

Required packages are the ones the code imports: torch, transformers, datasets, pydantic, PyYAML, typer, and rich. Lower bounds are in `pyproject.toml`. They accept the versions in `requirements-cpu.txt`.

```bash
pip install -e ".[test]"
```

`[test]` pins pytest 9.2.0, ruff 0.17.3, and TRL 1.17.1. Nothing imports peft, so there is no `[lora]` extra. The package does not import accelerate and does not declare a `[train]` extra. `requirements-cpu.txt` still pins `accelerate==1.15.0` because TRL requires it. The CPU job installs `.[test]` under that lock and the CPU torch index. See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

The measured-scope check above used a fresh `.venv` (Python 3.12.3). It was built with `uv pip install -e ".[test]"` under `requirements-cpu.txt`, with the torch line changed to `torch==2.15.0` because the CPU wheel index was not reachable. Every other pin was the lock's. Pytest imported `rlpost` from `src/rlpost` through that editable install.

## Layout

```
src/rlpost/            package
configs/               toy and default YAML
tests/                 CPU unit tests
docs/                  notes and older write-ups
train.py               exits 2; does not call PPOTrainer
ROADMAP.md             status of the work
```

## Citation

```bibtex
@software{rlpost_2026,
  title  = {rlpost},
  author = {Mattral and contributors},
  year   = {2026},
  url    = {https://github.com/Mattral/rlpost}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
