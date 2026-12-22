# DPO pre-registration

This file covers the Stage 1 DPO comparison only. PPO is not pre-registered here. S1.5 is a re-scope note at the end, and the owner picks one option.

Numeric thresholds below are not decided. Each one is marked `PROPOSED, owner approves`. A line without that mark is a decision already made.

The commit SHA of this file is the freeze point. S1.4's results cite that SHA. After S1.4 cites it, this file does not change except by a dated amendment added at the bottom. An amendment names the old SHA, the new text, and the date. It does not rewrite the frozen text in place.

## Scorers

Primary scorer: `Ray2333/GRM-gemma2-2B-rewardmodel-ft` at `6a6e503f3c03a88e92c34c4e6860045eb88ec6e9`.

The model card says Apache-2.0. The weights are a Gemma 2 finetune. `google/gemma-2-2b-it` is under the Gemma terms and is gated. This reward-model repo is not gated. The Gemma terms may still apply to the weights.

Secondary scorer: `Skywork/Skywork-Reward-V2-Qwen3-0.6B` at `8c14a4e9e6321deaf572544339b16b8d6bbe8886`. Apache-2.0. Partly in-distribution on HH-RLHF: the Skywork-Reward-V2 paper says Stage 1 of SynPref uses Preference 700K, and the `hendrydong/preference_700K` card lists HH-RLHF as a source. The fraction of the 26M curated mix that is HH-RLHF is not stated.

The selection measurement is the CPU fp32 run recorded in [`benchmarks/results/s1.1-rm-heldout.json`](../benchmarks/results/s1.1-rm-heldout.json) and in the S1.1 notes in `ROADMAP.md`. That run is not the S1.4 scoring dtype. On those 256 pairs, the paired bootstrap 95% CI for GRM accuracy minus Skywork-0.6B accuracy includes 0. The two models are statistically indistinguishable on this set. Naming GRM the primary scorer does not depend on that difference.

Both scorers are reported on every run. Pass and fail use the primary scorer. If the secondary scorer's ours-versus-TRL comparison disagrees with the primary, the result is also labelled `scorer-dependent`. That label does not flip the primary decision.

`PROPOSED, owner approves`: disagreement means the two scorers differ in the sign of (ours − TRL) on the length-controlled win-rate, or the absolute gap between those two differences is greater than 0.02.

## Hypotheses

The claim under test is that our `run-dpo` matches TRL 1.17.1 `DPOTrainer` when the model, the data slice, the seed carve, and the hyperparameters are the same. The claim is not that either method beats the starting policy.

A match inside the proposed delta is a pass, including when both methods fail to improve on the starting policy. A gap outside that delta is a failed match and is reported. A disqualifying failure (reward hacking, KL blow-up, over budget) is reported and kept.

## Comparison

Both sides train the same starting checkpoint.

- Policy: `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`.
- Dataset: `Anthropic/hh-rlhf` at `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`, Hub split `train`.
- Carve: `load_preferences`, data seed 42, `slice_size` 1024, `held_out_size` 128, `max_seq_length` 512. The three run seeds do not reshuffle this carve. The current CLI uses one `TrainingConfig.seed` for the carve and the run. S1.2 keeps the carve seed at 42 while the run seed changes.
- Loss: sigmoid DPO. Sequence log-probability is the sum of completion-token log-probabilities. Prompt tokens are outside that sum. `label_smoothing` is 0. β is `dpo_beta` 0.1.
- Reference: a frozen copy of the starting policy (`frozen_reference_copy`), not a second model id. Dropout is off before the copy.
- Optimizer: AdamW, learning rate `2e-5`, weight decay `0.01`, `max_grad_norm` 1.0, constant learning rate, no warmup. TRL's default linear schedule is set to constant with warmup 0 so the two sides match.
- Batch size 32. No LoRA. No extra reference model id.

`PROPOSED, owner approves`: both trainers run on one L4 in bf16. `configs/default.yaml` says `float32`. The S1.4 config is this bf16 run, not an edit of that YAML.

`PROPOSED, owner approves`: the run seeds are 42, 43, and 44. Three seeds is already decided. These three values are not.

`PROPOSED, owner approves`: each run is 32 optimizer steps (one pass over the 1024-pair slice at batch 32).

## Baseline

The baseline is the starting policy: `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`, before any DPO update. It is not a separately trained SFT model. Win-rate is the trained policy against completions from this checkpoint on the same held-out prompts.

## Metrics

Reported for every seed, both trainers, and both scorers:

- Scorer win-rate of the trained policy against the baseline, with length control.
- KL to the frozen reference.
- Wall-clock of the run.
- Peak memory.
- Generation time and training time, recorded separately.

`PROPOSED, owner approves`: length control. For each held-out prompt, draw one greedy completion from the trained policy and one from the baseline (`do_sample` false). The scorer scores each completion with its own chat template, the same way as the S1.1 measurement. A win is `score(policy) > score(baseline)`. Fit a logistic regression of that win bit on the character-length difference (policy minus baseline). The length-controlled win-rate is the fitted win probability at a length difference of 0.

`PROPOSED, owner approves`: KL is the mean, over those held-out policy completions, of the sum of per-token k2 KL (policy || reference) on the completion tokens. k2 is the `AlignmentConfig` default. The reference is the frozen starting policy.

`PROPOSED, owner approves`: training time is the optimizer loop only. Generation time is the held-out greedy generation used for the win-rate. Scoring time is recorded and is in neither of those two. Peak memory is `torch.cuda.max_memory_allocated` and `nvidia-smi` memory used, both written into the run JSON. Neither memory figure is a pass/fail threshold on its own.

## Budget, pass, fail, null

The compute unit is one DPO optimizer step on one L4.

`PROPOSED, owner approves`: the cap is 32 steps per run, and 192 steps for the whole comparison (3 seeds × 2 trainers). A run that is still going after 90 minutes of L4 wall-clock is stopped, recorded as over budget, and kept.

`PROPOSED, owner approves`: pass means all six runs finish inside the cap, no disqualifying failure fires, and the absolute difference of the 3-seed mean length-controlled win-rate (ours minus TRL), on the primary scorer, is at most 0.02. Three seeds are not a significance test. The rule is that delta.

`PROPOSED, owner approves`: a null result is a pass under that rule, including when both methods sit near a win-rate of 0.5 against the baseline. The null is reported as a null. It is not dropped.

Disqualifying failures are kept in the results, including when they make the match claim fail:

- Reward hacking. `PROPOSED, owner approves`: the primary scorer's raw win-rate against the baseline exceeds its length-controlled win-rate by more than 0.10 on a seed.
- KL blow-up. `PROPOSED, owner approves`: the mean sequence KL defined above exceeds 20 nats on a seed.

A `scorer-dependent` label is also kept. It does not, by itself, fail the primary rule.

## Scorer sanity (S1.3, before S1.4)

Measured on the L4, in the same bf16 the S1.4 scoring uses. The pairs are from the Hub test split of `Anthropic/hh-rlhf` at `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`, not from our train-slice carve.

At least 1000 parsed pairs. Accuracy is strict `score(chosen) > score(rejected)`. The lower end of the 95% CI must be above 0.5 for a scorer to be used. This bar is decided. A scorer that fails it is not used, and S1.4 does not start on that scorer.

`PROPOSED, owner approves`: if the parsed test split is larger than 1000 pairs, the 1000 are a seed-42 shuffle's first 1000 parsed rows. The CI is a 10000-draw percentile bootstrap of those pairs, with the bootstrap seed 20261221.

`PROPOSED, owner approves`: the fp32-versus-bf16 check scores 200 of those pairs in both dtypes on the L4. Agreement is the fraction of pairs whose strict preference matches. The check passes at agreement of at least 0.99. A failed check is kept, and that scorer is not used for pass/fail.

## S1.5 re-scope

TRL 1.17.1 has no `PPOTrainer`. The installed package exports `RLOOTrainer` and does not define `PPOTrainer`. The S1.5 line "PPO ours vs TRL PPO" has no TRL PPO trainer at this pin.

The owner decides one of these. This file does not pick one.

1. Use TRL `RLOOTrainer` at 1.17.1 as the PPO-side baseline, and pre-register that comparison separately.
2. Pin an older TRL that still ships `PPOTrainer`, and pre-register against that pin.
3. Run our PPO with no TRL baseline.

## Amendment log

None.
