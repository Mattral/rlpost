# rlpost

rlpost is a Python package for post-training a language model. The commands train with supervised fine-tuning, a reward model, PPO, or DPO.

The repository was formerly [Improving-LLM-Models-with-RLHF-PPO-DPO](https://github.com/Mattral/Improving-LLM-Models-with-RLHF-PPO-DPO).

[![CI](https://github.com/Mattral/rlpost/actions/workflows/ci.yml/badge.svg)](https://github.com/Mattral/rlpost/actions/workflows/ci.yml)

## What is verified

The sigmoid DPO loss and the policy gradients match TRL 1.17.1 `DPOTrainer._compute_loss` in [tests/test_dpo_engine.py](tests/test_dpo_engine.py). DPO keeps a frozen copy of the policy as the reference.

DPO gradient accumulation splits one optimizer batch into equal micro-batches, scales each micro-loss by its share of the pairs, and clips once. Equal sizes match one full-batch step and match TRL 1.17.1 at accumulation 2 and 4. A count that does not divide the batch raises. Ragged sizes are measured and are not a training run. That is [tests/test_s1_2c2_grad_accum.py](tests/test_s1_2c2_grad_accum.py).

One YAML spec runs our DPO or TRL 1.17.1 DPO. On a local tiny Llama, eight fp32 steps, the per-step losses and the final weights match within the S1.2a tolerance, including a seeded permutation of the train slice. That is [tests/test_s1_2c3a_dpo_compare.py](tests/test_s1_2c3a_dpo_compare.py). The pinned Qwen2.5-0.5B-Instruct tokenizer matches our ids on a seeded sample of each of the four pinned HH train files, including multi-turn rows. That is the slow test in the same file.

GAE is the closed-form backward recursion in [tests/test_gae.py](tests/test_gae.py).

The clipped policy loss and the value loss match the closed form in [tests/test_ppo_loss.py](tests/test_ppo_loss.py). Entropy in that file is the mean of TRL 1.17.1 `entropy_from_logits` on the rows the response mask keeps.

In [tests/test_kl.py](tests/test_kl.py) the k2 penalty's gradient matches the analytic gradient of KL(policy || reference), and the k3 penalty's gradient matches KL(reference || policy). k1's gradient is zero. The trainer rejects k1.

Prompt tokens and padding stay out of the PPO loss, the KL, and the advantage statistics. That is [tests/test_response_mask.py](tests/test_response_mask.py).

Resuming from a checkpoint matches the uninterrupted run: losses and metrics with `==`, weights with `torch.equal`. For `--tiny`, see [tests/test_sft_cli.py](tests/test_sft_cli.py), [tests/test_reward_cli.py](tests/test_reward_cli.py), [tests/test_ppo_cli.py](tests/test_ppo_cli.py), and [tests/test_dpo_cli.py](tests/test_dpo_cli.py). [tests/test_hf_cli.py](tests/test_hf_cli.py) does it again with a local model.

Win rate, length-controlled win rate, a prompt-level bootstrap, and TOST are pure functions in [tests/test_s1_3a_eval_stats.py](tests/test_s1_3a_eval_stats.py). An identical completion string counts as a tie. The length-controlled rate is the least-squares intercept at equal token length.

Greedy completions match the uncached rollout argmax on `tiny_lm`, including a left-padded batch and an early EOS. The decoding settings are passed in and do not follow the checkpoint `generation_config`. That is [tests/test_s1_2b_generate.py](tests/test_s1_2b_generate.py). The CLI does not call it.

## What is not done

No training benchmark has been run. The open harness is [S1.2c-3b](ROADMAP.md#s12c-3b-modal-wrapper).

`run-ppo` does not take a model id or a dataset. That wiring is [S0.11e-c2](ROADMAP.md#s011e-c2-wire-the-loaders-into-ppo).

The pre-registration is a draft: [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md).

## Pipeline

```mermaid
flowchart TD
  data["preference data, tested"] --> sft["SFT, tested and wired"]
  sft --> reward["reward model, tested and wired"]
  data --> dpo["DPO, tested and wired"]
  data --> ppo["PPO on tiny_lm, tested"]
  reward -.-> unwired["trained reward model into run-ppo, not wired"]
```

DPO is trained on the preference rows. `run-ppo --tiny` uses the sum of token ids in the response window as the reward, and it does not load the reward model trained above.

## Quickstart

Install steps are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). On CPU, with the package installed:

```bash
python -m rlpost.cli run-dpo --tiny --steps 2 --output-dir ./outputs/dpo-tiny
```

The command builds `tiny_lm` and does not download a model. The module map is [docs/CODE_MAP.md](docs/CODE_MAP.md). The rest of the open work is in [ROADMAP.md](ROADMAP.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
