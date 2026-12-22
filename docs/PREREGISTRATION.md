# DPO pre-registration

This file covers the Stage 1 DPO comparison only. PPO is not pre-registered here. S1.5 is a re-scope note at the end, and the owner picks one option.

Numeric thresholds below are not decided. Each one is marked `PROPOSED, owner approves`. A line without that mark is a decision already made.

The commit SHA of this file is the freeze point. S1.4's results cite that SHA. After S1.4 cites it, this file does not change except by a dated amendment added at the bottom. An amendment names the old SHA, the new text, and the date. It does not rewrite the frozen text in place.

## Scorers

Primary scorer: `Ray2333/GRM-gemma2-2B-rewardmodel-ft` at `6a6e503f3c03a88e92c34c4e6860045eb88ec6e9`.

The model card says Apache-2.0. The weights are a Gemma 2 finetune. `google/gemma-2-2b-it` is under the Gemma terms and is gated. This reward-model repo is not gated. The Gemma terms may still apply to the weights.

Secondary scorer: `Skywork/Skywork-Reward-V2-Qwen3-0.6B` at `8c14a4e9e6321deaf572544339b16b8d6bbe8886`. Apache-2.0. Partly in-distribution on HH-RLHF: the Skywork-Reward-V2 paper says Stage 1 of SynPref uses Preference 700K, and the `hendrydong/preference_700K` card lists HH-RLHF as a source. The fraction of the 26M curated mix that is HH-RLHF is not stated.

The selection measurement is the CPU fp32 run recorded in [`benchmarks/results/s1.1-rm-heldout.json`](../benchmarks/results/s1.1-rm-heldout.json). `scripts/s1_1_rm_heldout.py` rebuilds that file. Fields it recomputes from the pair bits are labeled `recomputed`. Fields copied from the step-A session log are labeled `carried over from the step-A session log (not reproducible from the repo)`. Those carried-over values are quoted only in the S1.1 notes in `ROADMAP.md`. That run is not the S1.4 scoring dtype. On the recomputed pair bits, the paired bootstrap 95% CI for GRM accuracy minus Skywork-0.6B accuracy includes 0. The two models are statistically indistinguishable on this set. Naming GRM the primary scorer does not depend on that difference.

Both scorers are reported on every run. Pass and fail use the primary scorer. If the secondary scorer's ours-versus-TRL comparison disagrees with the primary, the result is also labelled `scorer-dependent`. That label does not flip the primary decision.

`PROPOSED, owner approves`: disagreement means the two scorers differ in the sign of (ours − TRL) on the length-controlled win-rate, or the absolute gap between those two differences is greater than M. M is the margin proposed for the match claim.

## Hypotheses

Two claims are reported separately. One can hold while the other does not.

1. DPO beats the starting policy. Reported once for our `run-dpo` and once for TRL.
2. Our `run-dpo` matches TRL 1.17.1 `DPOTrainer` within a margin M, under the equivalence test below.

The comparison uses the same model, the same data carve, the same batch schedule, and the hyperparameters in the TRL section. A disqualifying failure (reward hacking, KL blow-up, over budget) is reported and kept. It does not get deleted when a claim fails.

## Comparison

Both sides train the same starting checkpoint.

- Policy: `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`.
- Dataset: `Anthropic/hh-rlhf` at `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`, Hub split `train`.
- Carve: `load_preferences` shuffles every row index with `random.Random(42)` and parses until `slice_size + held_out_size` rows are kept. The first `slice_size` kept rows are the training slice. The next `held_out_size` kept rows are the held-out set. The two sets are disjoint. They come from the Hub `train` split, not from the Hub test split. `slice_size` is 1024. `max_seq_length` is 512. The three run seeds do not reshuffle this carve. The current CLI uses one `TrainingConfig.seed` for the carve and the run. S1.2 keeps the carve seed at 42 while the run seed changes.
- `dataset.held_out_size` is the number of evaluation prompts. The harness sets it on the run config that `load_preferences` reads. `configs/default.yaml` is not edited for this.
- Loss: sigmoid DPO. Sequence log-probability is the sum of completion-token log-probabilities. Prompt tokens are outside that sum. `label_smoothing` is 0. β is `dpo_beta` 0.1.
- Reference: a frozen copy of the starting policy (`frozen_reference_copy`), not a second model id. Dropout is off before the copy.
- No LoRA. No extra reference model id.

`PROPOSED, owner approves`: `held_out_size` is 4000, so each policy is scored on 4000 held-out prompts. The claims section cites the simulation that proposes this count. The training slice stays 1024 kept rows, and the held-out set is the next 4000 kept rows of the same carve.

`PROPOSED, owner approves`: both trainers run on one L4 in bf16. `configs/default.yaml` says `float32`. The S1.4 config is this bf16 run, not an edit of that YAML.

`PROPOSED, owner approves`: the run seeds are 42, 43, and 44. Three seeds is already decided. These three values are not.

`PROPOSED, owner approves`: each run is 32 optimizer steps.

## Data order

The train rows stay in `load_preferences` order. The run seed does not reshuffle them.

`run_dpo_training` calls `seed_everything(run_seed)` and then `sample_batch_indices` once per step. That helper draws one Python `randrange`, one NumPy integer, and one torch integer, and returns `batch_size` indexes. A row can appear twice in one step and again in a later step. The 32 steps are not a partition of the training slice.

S1.2 draws that schedule once, under the run seed, and saves the index lists. Our loop and TRL both train on those lists in that order. TRL is not given its default random sampler, and `train_sampling_strategy` is not what chooses the rows.

## TRL config

TRL 1.17.1 `DPOTrainer` is constructed with these settings so it matches our loop. Values that TRL would otherwise default differently are set explicitly.

- `loss_type` `["sigmoid"]`, `beta` 0.1, `label_smoothing` 0, `f_divergence_type` `reverse_kl`.
- `learning_rate` `2e-5`. TRL's default is `1e-6`.
- `weight_decay` `0.01`. The TrainingArguments default is 0.
- `adam_beta1` 0.9, `adam_beta2` 0.999, `adam_epsilon` `1e-8`.
- `optim` `adamw_torch`. On torch 2.8 and newer the TrainingArguments default becomes `adamw_torch_fused`, so the string is set. Our loop is `torch.optim.AdamW` on every policy parameter. Hugging Face AdamW skips bias and LayerNorm. The harness builds one AdamW the way our loop does, on every policy parameter, and uses that optimizer for TRL as well.
- `max_grad_norm` 1.0. Our `clip_gradients` calls `clip_grad_norm_` at that value. TRL's default is the same and is set anyway.
- `per_device_train_batch_size` 32, `gradient_accumulation_steps` 1.
- `lr_scheduler_type` `constant`, `warmup_steps` 0. TRL's scheduler default is `linear`. This transformers pin has no `warmup_ratio`.
- `max_steps` is the step cap below. `num_train_epochs` is not the stop.
- `max_length` 512, `truncation_mode` `keep_start`. Rows that do not fit are already dropped by `load_preferences`.
- `disable_dropout` true. `precompute_ref_log_probs` false. `gradient_checkpointing` false. TRL's default for gradient checkpointing is true, and our loop does not checkpoint.
- `bf16` true and `fp16` false, on the proposed bf16 run.
- The batch index lists from the data-order section. No second shuffle.

## Decoding

Every completion used for a win-rate, from both trained policies and from the baseline, on every seed, uses the same decoder.

`PROPOSED, owner approves`: greedy decoding. `do_sample` false, `num_beams` 1, no temperature scaling, `top_p` unused, `top_k` unused, `repetition_penalty` 1. Generation stops on the policy EOS or at `max_new_tokens` 512, whichever comes first. The prompt is not truncated. The completion string is the new tokens only.

## Evaluation prompts

One prompt list per run, shared by our policy, the TRL policy, and the baseline.

The list is `load_preferences(...).held_out`, in that order, with no further shuffle. How `held_out_size` is set is in the comparison section: the harness sets `dataset.held_out_size` on the run config, the loader keeps `slice_size + held_out_size` filtered rows, and the held-out prompts are the ones after the training slice. Those prompts are disjoint from the rows the optimizer sees.

`PROPOSED, owner approves`: that list has 4000 prompts. A carve that cannot keep 1024 training rows plus 4000 held-out rows stops, is recorded, and is kept.

## Baseline

The baseline is the starting policy: `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`, before any DPO update. It is not a separately trained SFT model. Win-rate is the trained policy against completions from this checkpoint on the same held-out prompts.

## Metrics

Reported for every seed, both trainers, and both scorers:

- Scorer win-rate of the trained policy against the baseline, with length control.
- KL to the frozen reference.
- Wall-clock of the run.
- Peak memory.
- Generation time and training time, recorded separately.

`PROPOSED, owner approves`: length control. For each held-out prompt i, draw one completion y_i from the trained policy and one completion b_i from the baseline, with the decoding settings above. The scorer scores each completion with its own chat template, the same way as the S1.1 measurement. The win bit w_i is 1 when `score(y_i) > score(b_i)` and 0 otherwise, including when the scores are equal. The tie count is reported. The length covariate is d_i = `len(y_i) - len(b_i)`, character length of the completion strings. Fit an unpenalized logistic regression, `logit P(w=1) = a + c * d`, by Newton steps in numpy. No extra package. The length-controlled win-rate is `sigmoid(a)`, the fitted probability at d = 0. If the fit does not converge, that seed is kept and neither claim is scored for that seed.

`PROPOSED, owner approves`: KL is the mean, over those held-out policy completions, of the sum of per-token k2 KL (policy || reference) on the completion tokens. k2 is the `AlignmentConfig` default. The reference is the frozen starting policy.

`PROPOSED, owner approves`: training time is the optimizer loop only. Generation time is the held-out greedy generation used for the win-rate. Scoring time is recorded and is in neither of those two. Peak memory is `torch.cuda.max_memory_allocated` and `nvidia-smi` memory used, both written into the run JSON. Neither memory figure is a pass/fail threshold on its own.

## Budget

Two different units appear below. The training cap counts DPO optimizer steps on one L4. The Colab figure converts the wall-clock stop into compute units, and that rate is unverified.

`PROPOSED, owner approves`:

- 32-step is per run. One run is one trainer and one seed. The cap is 32 optimizer steps. Generation steps are outside it.
- 192-step is the comparison total: 3 seeds × 2 trainers × 32 optimizer steps. It is the sum of the six runs.
- 90-minute is per run. It is the wall-clock of that run's optimizer loop on one L4. A loop still going at 90 minutes is stopped, recorded as over budget, and kept. Six runs, one after another, can spend 540 minutes of optimizer time before this stop has fired on each of them. Generation time and scoring time sit outside each run's 90 minutes. They are recorded on their own and do not spend the step cap.

Colab compute units, unverified. The assumption is 2.0 L4 units per hour. Google does not publish that rate, and this repository has not read a Colab balance. At that rate, one run that hits the 90-minute stop spends 3.0 units, and six serial runs that each hit it spend 18.0 units. Generation and scoring are outside those products. The arithmetic is in [`benchmarks/results/s1.4-tost-power.json`](../benchmarks/results/s1.4-tost-power.json) under `budget`, with `colab_l4_units_per_hour_status` set to `unverified`.

## Claims

Both claims use the primary scorer's length-controlled win-rate. Three seeds are the whole sample for the pooled intervals.

The resampling unit inside a seed is the held-out prompt. Our policy, the TRL policy, and the baseline use that same prompt list, in that same order. The outer unit is the seed. Each seed's length-controlled win-rate, tie count, and KL are reported beside the pooled mean.

[`benchmarks/results/s1.4-tost-power.json`](../benchmarks/results/s1.4-tost-power.json) is the power simulation, rebuilt by `scripts/s1_4_tost_power.py`. The file records its assumptions. The paired outcome on a prompt is -1, 0, or +1. Discordance rates are 0.2, 0.3, and 0.5. The true difference is 0. The seed-level standard deviations are 0, 0.01, and 0.02, and those three values are assumptions. The planning slice is discordance 0.5 and seed SD 0.01. The run is 10000 replicates from `numpy` `default_rng(20261222)`. The simulated estimand is the paired win-rate difference, standing in for the length-controlled difference.

`PROPOSED, owner approves`: M is 0.05, and each policy is scored on 4000 held-out prompts. On the planning slice that cell declares equivalence on 6210 of 10000 replicates. The file's target is 0.8, and `target_met` is false. 3786 of those 10000 replicates have a CI wider than M. The same margin and prompt count with seed SD 0 declares equivalence on 8302 of 10000 replicates.

`PROPOSED, owner approves`: claim 1, "DPO beats baseline". For one trainer, let r1, r2, r3 be the three seed-level length-controlled win-rates against the starting policy. The claim holds when the mean is greater than 0.5 and the lower end of the Student-t 95% interval for that mean, df = 2, is greater than 0.5. It is reported separately for our trainer and for TRL.

`PROPOSED, owner approves`: the expected length-controlled win-rate against the starting policy, after 32 steps on the 1024-row slice, is 0.55, a lift of 0.05. That lift is a planning assumption. This repository has no measured DPO win-rate on that slice. At 4000 prompts and seed SD 0.01, the simulation shows the claim holding on 9033 of 10000 replicates. The smallest simulated lift with a claim-1 rate of at least 0.8 at that design is 0.05. A true lift smaller than that detectable lift does not show the claim. At lift 0.03, with 4000 prompts and seed SD 0.01, the claim holds on 5790 of 10000 replicates. On a miss, the lower end of the 95% interval stays at or below 0.5. The run is kept and reported as claim 1 not shown.

`PROPOSED, owner approves`: claim 2, "ours matches TRL within margin M". M is 0.05. Let delta_s be the ours length-controlled win-rate minus the TRL length-controlled win-rate on seed s. Let delta_bar be the mean of the three deltas, and let s_delta be their sample standard deviation. The equivalence test is TOST at alpha 0.05 with df = 2, using s_delta / sqrt(3) as the standard error: reject both `delta_bar <= -M` and `delta_bar >= M` with one-sided t tests. That test is the 90% interval lying inside [-M, M].

The width of the interval is the upper end minus the lower end. A width greater than M is reported as `inconclusive (underpowered)`, and it is not called equivalent. Equivalence requires the interval inside [-M, M] and a width of at most M. When the width is at most M, the absolute value of delta_bar is at most M, and the interval is not inside [-M, M], the report says `inside M, equivalence not shown`. When the absolute value of delta_bar is greater than M, the match claim fails. A failure whose interval is also wider than M is still not called equivalence.

`PROPOSED, owner approves`: a null result is a finished comparison in which claim 1 is not shown for both trainers, or claim 2 is not equivalence, including a match reported as `inconclusive (underpowered)`. The null is reported as a null. It is kept.

The disagreement rule in the scorer section uses this same proposed M as its absolute-gap threshold.

Disqualifying failures are kept in the results, including when they make a claim fail:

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

The owner decides. This file does not adopt an option.

Recommended, not adopted: no TRL baseline for PPO; revisit with GRPO in Stage 2.

The other options stay open:

1. Use TRL `RLOOTrainer` at 1.17.1 as the PPO-side baseline, and pre-register that comparison separately.
2. Pin an older TRL that still ships `PPOTrainer`, and pre-register against that pin.
3. Run our PPO with no TRL baseline, and do not add a Stage 2 follow-up.

## Amendment log

None.
