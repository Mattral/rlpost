# DPO pre-registration

STATUS: DRAFT, not frozen. Freeze occurs after pilot P1 and before S1.4.

This file covers the Stage 1 DPO comparison only. PPO is not pre-registered here. S1.5 is a re-scope note at the end, and the owner picks one option.

Numeric thresholds below are not decided. Each one is marked `PROPOSED, owner approves`. A line without that mark is a decision already made.

This file is a draft. After pilot P1, `scripts/s1_4_tost_power.py` is re-run with the measured seed SD and the measured lift. The owner then freezes this file. The freeze is the commit SHA of this file at that moment, before S1.4. S1.4's results cite that SHA. After that SHA is cited, this file changes only by a dated amendment added at the bottom. An amendment names the old SHA, the new text, and the date. It does not rewrite the frozen text in place.

## Scorers

Primary scorer: `Ray2333/GRM-gemma2-2B-rewardmodel-ft` at `6a6e503f3c03a88e92c34c4e6860045eb88ec6e9`.

The model card says Apache-2.0. The weights are a Gemma 2 finetune. `google/gemma-2-2b-it` is under the Gemma terms and is gated. This reward-model repo is not gated. The Gemma terms may still apply to the weights.

Secondary scorer: `Skywork/Skywork-Reward-V2-Qwen3-0.6B` at `8c14a4e9e6321deaf572544339b16b8d6bbe8886`. Apache-2.0. Partly in-distribution on HH-RLHF: the Skywork-Reward-V2 paper says Stage 1 of SynPref uses Preference 700K, and the `hendrydong/preference_700K` card lists HH-RLHF as a source. The fraction of the 26M curated mix that is HH-RLHF is not stated.

The selection measurement is the CPU fp32 run recorded in [`benchmarks/results/s1.1-rm-heldout.json`](../benchmarks/results/s1.1-rm-heldout.json). `scripts/s1_1_rm_heldout.py` rebuilds that file. Fields it recomputes from the pair bits are labeled `recomputed`. Fields copied from the step-A session log are labeled `carried over from the step-A session log (not reproducible from the repo)`. Those carried-over values are quoted only in the S1.1 notes in `ROADMAP.md`. That run is not the S1.4 scoring dtype. On the recomputed pair bits, the paired bootstrap 95% CI for GRM accuracy minus Skywork-0.6B accuracy includes 0. The two models are statistically indistinguishable on this set. Naming GRM the primary scorer does not depend on that difference.

Both scorers are reported on every run. Pass and fail use the primary scorer. If the secondary scorer's ours-versus-TRL comparison disagrees with the primary, the result is also labelled `scorer-dependent`. That label does not flip the primary decision.

`PROPOSED, owner approves`: disagreement means the two scorers differ in the sign of (ours − TRL) on the length-controlled win-rate. An absolute-gap comparison to a margin M applies once an eligible M is on the frozen page.

## Hypotheses

Two claims are reported separately. One can hold while the other does not.

1. DPO beats the starting policy. Reported once for our `run-dpo` and once for TRL.
2. Our `run-dpo` matches TRL 1.17.1 `DPOTrainer` on the scalar DPO loss. Pass or fail is the fp32 comparison in the claims section. The length-controlled win-rate difference is reported with its interval, and that report is descriptive.

The comparison uses the same model, the same data carve, the same batch schedule, and the hyperparameters in the TRL section. A disqualifying failure (reward hacking, KL blow-up, over budget) is reported and kept. It does not get deleted when a claim fails.

## Comparison

Both sides train the same starting checkpoint.

- Policy: `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`.
- Dataset: `Anthropic/hh-rlhf` at `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`, Hub split `train`.
- Carve: `load_preferences` shuffles every row index with `random.Random(42)` and parses until `slice_size + dev_size + held_out_size` rows are kept. The first `slice_size` kept rows are the training slice. The next `held_out_size` kept rows are the held-out set. The next `dev_size` kept rows are the dev split. The three sets are disjoint. They come from the Hub `train` split, not from the Hub test split. `slice_size` is 1024. `max_seq_length` is 512. `dev_size` defaults to 0. With that default the dev split is empty and the held-out set is the next kept rows after the training slice. A non-zero `dev_size` does not move the training slice or the held-out set. The three run seeds do not reshuffle this carve. The current CLI uses one `TrainingConfig.seed` for the carve and the run. S1.2c keeps the carve seed at 42 while the run seed changes.
- The harness sets `dataset.dev_size` and `dataset.held_out_size` on the run config that `load_preferences` reads. `configs/default.yaml` is not edited for this. The final held-out size is chosen when the post-pilot re-run is frozen. Until then, no held-out prompt count is proposed.
- Loss: sigmoid DPO. Sequence log-probability is the sum of completion-token log-probabilities. Prompt tokens are outside that sum. `label_smoothing` is 0. β is `dpo_beta` 0.1.
- Reference: a frozen copy of the starting policy (`frozen_reference_copy`), not a second model id. Dropout is off before the copy.
- No LoRA. No extra reference model id.

`PROPOSED, owner approves`: the P1 pilot sets `dev_size` to 1000 and scores that dev split. The training slice stays 1024 kept rows. The held-out block is the kept rows immediately after the training slice, and it does not depend on `dev_size`. The pilot leaves that block unscored. The final comparison uses a held-out size chosen after the pilot, still the block immediately after the training slice. The dev split is the kept rows after that block, so those prompts stay disjoint from the training slice and from the held-out set.

`PROPOSED, owner approves`: both trainers run on one L4 in bf16 for the descriptive win-rate runs. `configs/default.yaml` says `float32`. The S1.4 win-rate config is this bf16 run, not an edit of that YAML.

`PROPOSED, owner approves`: the claim-2 loss comparison is fp32, with the same initialization, the same batches, and the same locked hyperparameters. When that comparison runs on the L4, its time is inside the one Colab cap.

`PROPOSED, owner approves`: the run seeds are 42, 43, and 44. Three seeds is already decided. These three values are not.

`PROPOSED, owner approves`: each run is 32 optimizer steps. That length is the schedule. The cap is the Colab-unit total in the budget section.

## Data order

The train rows stay in `load_preferences` order. The run seed does not reshuffle them.

`run_dpo_training` calls `seed_everything(run_seed)` and then `sample_batch_indices` once per step. That helper draws one Python `randrange`, one NumPy integer, and one torch integer, and returns `batch_size` indexes. A row can appear twice in one step and again in a later step. The 32 steps are not a partition of the training slice.

S1.2c draws that schedule once, under the run seed, and saves the index lists. Our loop and TRL both train on those lists in that order. TRL is not given its default random sampler, and `train_sampling_strategy` is not what chooses the rows.

Note, 2026-12-24. Not a freeze. The compare runner's seed varies data order only. Init and dropout are fixed. The carve stays `random.Random(42)`. `run.json` records `data_order` and `seed`. STATUS stays DRAFT.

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
- `bf16` true and `fp16` false, on the proposed bf16 win-rate run. The claim-2 loss comparison uses `bf16` false and `fp16` false.
- The batch index lists from the data-order section. No second shuffle.

## Decoding

Every completion used for a win-rate, from both trained policies and from the baseline, on every seed, uses the same decoder.

`PROPOSED, owner approves`: greedy decoding. `do_sample` false, `num_beams` 1, no temperature scaling, `top_p` unused, `top_k` unused, `repetition_penalty` 1. Generation stops on the policy EOS or at `max_new_tokens` 512, whichever comes first. The prompt is not truncated. The completion string is the new tokens only.

## Evaluation prompts

One prompt list per run, shared by our policy, the TRL policy, and the baseline.

The list for the final comparison is `load_preferences(...).held_out`, in that order, with no further shuffle. The loader keeps `slice_size + dev_size + held_out_size` filtered rows. The held-out prompts are the kept rows after the training slice and before the dev split. Those prompts are disjoint from the rows the optimizer sees and from the dev split. The pilot's list is `load_preferences(...).dev`.

No held-out prompt count is proposed. A carve that cannot keep the requested train, dev, and held-out sizes stops, is recorded, and is kept.

## Baseline

The baseline is the starting policy: `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`, before any DPO update. It is not a separately trained SFT model. Win-rate is the trained policy against completions from this checkpoint on the same held-out prompts.

## Metrics

Reported for every seed, both trainers, and both scorers:

- Scorer win-rate of the trained policy against the baseline, with length control.
- Tie count and identical-output rate.
- The rate at which our completion string equals the TRL completion string.
- KL to the frozen reference.
- Wall-clock of the run.
- Peak memory.
- Generation time and training time, recorded separately.

`PROPOSED, owner approves`: length control and the tie convention. For each evaluation prompt i, draw one completion y_i from the trained policy and one completion b_i from the baseline, with the decoding settings above. The completion string is the new tokens only. The scorer scores each completion with its own chat template, the same way as the S1.1 measurement. The win contribution w_i is 1 when `score(y_i) > score(b_i)`, 0 when `score(y_i) < score(b_i)`, and 0.5 when the scores are equal. Ties count 0.5 in the win-rate. An identical output is a pair whose completion strings are equal as Python strings. It is counted in `n_identical_output`. When the scorer is a function of the text, an identical pair is also a tie, so it counts 0.5 once and is included in `n_ties`. It is not counted again. The win-rate is `(n_win + 0.5 * n_ties) / n_prompts`. The denominator is every prompt. The identical-output rate is `n_identical_output / n_prompts`, reported beside the win-rate. The comparison also reports the rate at which our completion string equals the TRL completion string. Each side's contribution against the baseline uses this same rule. Length is measured in tokens of the policy's tokenizer. The same tokenizer counts the baseline completion. The length covariate is d_i, the token count of y_i minus the token count of b_i. s is the sample standard deviation of those differences, divisor n - 1. The regression covariate is z_i = d_i / s. It is not mean-centered, so z = 0 is equal token length. Fit `w = a + b * z` by least squares in numpy. No extra package. The length-controlled win-rate is `a`, the fitted value at equal token length, reported unclipped. It is not forced into [0, 1]. Report the share of prompts with `|d| < 0.25 s` next to `a`. If the fit is undefined, that seed is kept. Claim 1 is not scored for that seed, and the descriptive win-rate for that seed is not scored.

`PROPOSED, owner approves`: a share of prompts with `|d| < 0.25 s` below 0.10 is labelled too small to trust. The band is a quarter of a standard deviation around equal token length. Fewer than one prompt in ten in that band means the intercept is mostly an extrapolation. The label is reported next to the length-controlled rate. It does not, by itself, decide claim 1.

Note, 2026-12-24. Not a freeze. Length is tokens of the policy's tokenizer, scaled by the sample standard deviation, not centered. The intercept is reported unclipped. The share of prompts with `|d| < 0.25 s` is reported next to the length-controlled rate. A share below 0.10 is the proposed too-small-to-trust label. STATUS stays DRAFT.

`PROPOSED, owner approves`: KL is the mean, over those held-out policy completions, of the sum of per-token k2 KL (policy || reference) on the completion tokens. k2 is the `AlignmentConfig` default. The reference is the frozen starting policy.

`PROPOSED, owner approves`: training time is the optimizer loop only. Generation time is the held-out greedy generation used for the win-rate. Scoring time is recorded and is in neither of those two. Peak memory is `torch.cuda.max_memory_allocated` and `nvidia-smi` memory used, both written into the run JSON. Neither memory figure is a pass/fail threshold on its own.

## Scope

Results apply to rows the loader keeps. With the Qwen tokenizer `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`, a row is kept when the chat-template prompt and each completion are at most `max_seq_length` 512 tokens. The comparison is `>`. A row of exactly 512 tokens is kept. A longer row is counted as `over_length` and sits outside the claims.

The keep rate is `kept_rows / rows_examined`. `kept_rows` is `slice_size + dev_size + held_out_size`. Both integers are fields of `dataset_run_record`. The run records that ratio from those counters.

## Budget

One cap, in Colab compute units, covers training, generation, and scoring. The schedule below is the planned optimizer length. It is a separate count from the cap.

`PROPOSED, owner approves`: the schedule is 32 optimizer steps for one run (one trainer, one seed) and 192 optimizer steps for the comparison (3 seeds × 2 trainers × 32).

`PROPOSED, owner approves`: the comparison stops when the cumulative total reaches 36 Colab units. The partial results are recorded as over budget and kept.

Colab units per hour stay unverified. The assumption is 2.0 L4 units per hour. Google does not publish that rate, and this repository has not read a Colab balance. At that rate, 36 units is 18 hours. Six runs of 90 minutes of training would be 9 hours and 18 units, and that product leaves out generation and scoring. The other 18 units is the allowance for generation and scoring. The 90-minute figure sizes that split. The single cap is 36 units. The arithmetic is in [`benchmarks/results/s1.4-tost-power.json`](../benchmarks/results/s1.4-tost-power.json) under `budget`, with `colab_l4_units_per_hour_status` set to `unverified`.

## Pilot (P1)

The pilot runs our DPO only, on the three decided seeds, for the 32-step schedule proposed above, with carve seed 42. It does not run TRL. It scores the dev split, which the loader places after the 1024-row training slice and after the held-out block. The dev prompts, the training rows, and the final held-out prompts are three disjoint sets from the same shuffle. The claim-2 tolerance of 1e-4 stays `PROPOSED, owner approves`. S1.2a measured the 32-step trajectory on `tiny_lm` and did not replace that line.

`PROPOSED, owner approves`: `dev_size` is 1000.

The pilot records the identical-output rate, the mean lift of the length-controlled win-rate over 0.5, the seed SD of that win-rate, the wall-clock, and the Colab units per hour. The identical-output rate is reported. It is not an input to the TOST simulation. The pilot has no paired ours-versus-TRL outcomes, so discordance stays a sensitivity axis until a paired comparison exists.

After the pilot, re-run `python scripts/s1_4_tost_power.py` with the measured seed SD and the measured lift. The owner then freezes this file, and S1.4 starts after that freeze. The pilot has not been run.

## Claims

Claim 1 uses the primary scorer's length-controlled win-rate. Claim 2's pass or fail is the fp32 loss comparison. The ours-versus-TRL win-rate difference is reported with its interval. The pooled interval covers evaluation-prompt noise only. The across-seed standard deviation is reported beside it.

The resampling unit is the evaluation prompt, inside each seed. Our policy, the TRL policy, and the baseline use that same prompt list, in that same order. One prompt-index draw is shared by those series and by every seed. Each seed's length-controlled win-rate, tie count, identical-output rate, and KL are reported with that seed's prompt-bootstrap interval. The pooled mean is the mean of the seed-level values. The across-seed standard deviation is reported separately. The three seeds are not resampled as an outer cluster.

Note, 2026-12-24. Not a freeze. `scripts/s1_4_tost_power.py` still draws a seed-level shift and builds the interval from the three seed means. That seed-outer treatment is revisited before the freeze. The numeric grid is unchanged. STATUS stays DRAFT.

[`benchmarks/results/s1.4-tost-power.json`](../benchmarks/results/s1.4-tost-power.json) is the power simulation, rebuilt by `scripts/s1_4_tost_power.py`. The file records its assumptions. The paired outcome on a prompt is the difference of two win contributions. Each contribution is 1, 0.5, or 0. Ties and identical completions count 0.5, once. No tie rate has been measured, so the planning draw uses 0 and 1 and the difference is -1, 0, or +1. Discordance rates are 0.2, 0.3, and 0.5. The true difference is 0. The seed-level standard deviations are 0, 0.01, and 0.02, and those three values are assumptions. The planning slice is discordance 0.5 and seed SD 0.01. The run is 10000 replicates from `numpy` `default_rng(20261222)`. The simulated estimand is the paired win-rate difference, standing in for the length-controlled difference. The identical-output rate is not an input. The file proposes no margin and no prompt count. It is a sensitivity table. After P1, the script is re-run with `--seed-sd` and `--lift` set to the measured values.

`PROPOSED, owner approves`: claim 1, "DPO beats baseline". For one trainer, each seed's length-controlled win-rate has a point estimate. The pooled paired-bootstrap lower bound is the percentile lower bound of the mean of the seed-level values under one shared prompt-index resample. The claim holds when that lower bound is greater than 0.5 and every seed's point estimate is greater than 0.5. The across-seed standard deviation is reported alongside. The pooled CI covers evaluation-prompt noise only. It does not cover seed-to-seed noise. It is reported separately for our trainer and for TRL. The sensitivity counts in the next paragraph are the script's seed-level interval on the three seed means, not this prompt-bootstrap rule.

`PROPOSED, owner approves`: the expected length-controlled win-rate against the starting policy, after 32 steps on the 1024-row slice, is 0.55, a lift of 0.05. That 0.55 is under the tie convention above: a strict win counts 1, a tie or an identical completion counts 0.5, and a strict loss counts 0. The planning draw has no measured tie rate, so it uses contributions of 0 and 1 with mean 0.55. That lift is a planning assumption. This repository has no measured DPO win-rate on that slice. On the sensitivity table, at seed SD 0.01 and 4000 prompts, lift 0.05 holds the claim on 9033 of 10000 replicates, and the smallest simulated lift with a claim-1 rate of at least 0.8 in that row is 0.05. At lift 0.03, with 4000 prompts and seed SD 0.01, the claim holds on 5790 of 10000 replicates. A smaller lift leaves the lower end of the 95% interval at or below 0.5. The run is kept and reported as claim 1 not shown. That miss is a claim-1 miss. No prompt count in the table is the proposed design.

`PROPOSED, owner approves`: claim 2 pass or fail is mechanical equivalence of the scalar DPO loss. K is 32, the first 32 optimizer steps, which is the whole run. The absolute tolerance on each step's scalar loss is 1e-4. The two losses are compared under identical batches, fp32, and the same initialization. Dropout is off. Both sides use the same AdamW and the same batch index lists. A step whose absolute gap exceeds 1e-4 fails claim 2, and the run is kept. The S0.6 CPU fp32 log-prob parity used an absolute tolerance of 1e-6. The 1e-4 tolerance on the scalar mean loss was proposed to cover reduction-order differences under those locked settings. S1.2a measured our scalar DPO loss against TRL 1.17.1 over 32 steps on `tiny_lm` in fp32, with identical batches and matching optimizer settings: AdamW eps, weight decay, no warmup, and the same `max_grad_norm`. That measurement does not replace this line. The 1e-4 stays `PROPOSED, owner approves`.

The ours-versus-TRL length-controlled win-rate difference is reported with the df = 2 Student-t interval around the three seed-level deltas. The report is descriptive.

`PROPOSED, owner approves`: equivalence at a margin M is claimed only when a pilot-informed re-run of `scripts/s1_4_tost_power.py` has TOST power of at least 0.8 at that M, and M is at most one fifth of the pilot's measured mean lift over 0.5. M has to sit well below the DPO lift it validates. Under the planning lift of 0.05 the largest eligible M is 0.01. The grid margins are 0.02, 0.03, and 0.05, so no current cell is eligible. The re-run may add smaller margins. The planning slice has no cell at the 0.8 target. The sensitivity cell at margin 0.05 and 4000 prompts declares equivalence on 6210 of 10000 replicates, and 3786 of those replicates have a CI wider than that margin. The same margin and prompt count with seed SD 0 declares equivalence on 8302 of 10000 replicates. Those counts stay in the sensitivity table.

`PROPOSED, owner approves`: when an eligible margin M is on the frozen page, the equivalence report is TOST at alpha 0.05 with df = 2. Let delta_s be the ours length-controlled win-rate minus the TRL length-controlled win-rate on seed s. Let delta_bar be the mean of the three deltas, and let s_delta be their sample standard deviation. The standard error is s_delta / sqrt(3). The test rejects both `delta_bar <= -M` and `delta_bar >= M` with one-sided t tests. That test is the 90% interval lying inside [-M, M].

The width of the interval is the upper end minus the lower end. A width greater than M is reported as `inconclusive (underpowered)`, and it is not called equivalent. Equivalence requires the interval inside [-M, M] and a width of at most M. When the width is at most M, the absolute value of delta_bar is at most M, and the interval is not inside [-M, M], the report says `inside M, equivalence not shown`. When the absolute value of delta_bar is greater than M, the equivalence claim fails. A failure whose interval is also wider than M is still not called equivalence.

`PROPOSED, owner approves`: a null result is a finished comparison in which claim 1 is not shown for both trainers, or claim 2 misses the loss tolerance. The null is reported as a null. It is kept. A future equivalence claim labelled `inconclusive (underpowered)` is reported with that label and is kept.

The scorer section's disagreement rule compares signs until an eligible M is on the frozen page.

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
