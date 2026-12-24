# Code map

Written from the code on this branch. Shapes below are what the functions use. `run-dpo --tiny`, `run-ppo --tiny`, `train-sft --tiny`, and `train-reward --tiny` are tested CPU training paths. Those runs are not quality results. Status links go to [ROADMAP.md](../ROADMAP.md).

`tested` means a CPU test calls the behavior. `untested` means nothing in `tests/` calls it. `known-broken` means the code disagrees with the algorithm it claims, and a later item owns the fix. A module can be more than one of these.

## `src/rlpost/__init__.py`

Package marker. Lists `alignment` and `utils` in `__all__`. It does not import them. No tensors.

Status: untested. The version string is `"0.1.0"`.

## `src/rlpost/config.py`

Pydantic models for a run: `ModelConfig`, `OptimizationConfig`, `AlignmentConfig`, `DatasetConfig`, `TrainingConfig`. No tensors. `BaseConfig` sets `extra="forbid"`, so an unknown key raises. A removed field or a typo is not dropped. YAML and JSON round-trip through `from_yaml`, `to_yaml`, `from_json_file`, and `to_json_file`. `TrainingConfig.toy_mode()` builds a small config the unit tests use.

`PPOTrainer` reads `alignment.gamma`, `gae_lambda`, `kl_coefficient`, `kl_estimator`, `target_kl`, `ppo_epsilon`, `entropy_coefficient`, `value_loss_coefficient`, `value_clip`, `advantage_normalization`, and `optimization.max_grad_norm`. The tiny SFT and reward loops read learning rate, weight decay, `max_grad_norm`, and batch size. The learning rate is constant. `max_grad_norm` is `>= 0` and defaults to `1.0`. `0` skips clipping. `clip_gradients` does not call `clip_grad_norm_` with `0`, because that call multiplies every gradient by `0`. `optimization.gradient_accumulation_steps` is an int `>= 1` and defaults to 1. A bool is rejected. `run-dpo` reads it. `train-sft`, `train-reward`, and `run-ppo` raise when it is greater than 1. There is no `log_to_wandb` field and no W&B logging. Per-step metrics go to `run.json`. A YAML that still sets `log_to_wandb` raises. `DatasetConfig` has no `dataset_size`. `slice_size` and `held_out_size` are ints >= 1. `dev_size` is an int >= 0 and defaults to 0. `load_preferences` reads the dataset id, the revision SHA, the split, those three sizes, and `max_seq_length`. `load_hub_split` reads `preprocessing_num_workers`. The shuffle seed is `TrainingConfig.seed`. A YAML key `dataset_size` raises. Fields nothing in `src/` read were removed, including the old LoRA fields. A later change re-adds LoRA only with code that applies it and a test that only adapter weights change. That re-add is not part of S0.11e-a, S0.11e-b, or S0.11e-c. `load_policy` reads `policy_model_id`, `policy_model_revision`, and `dtype`. The revision defaults to an empty string, which is not a pin. `dtype` defaults to `float32`. There is no reference model id. The reference is a frozen copy of the loaded policy. See [S0.11d](../ROADMAP.md#s011d-config-cleanup-and-dataloader-state) and [S0.11e-a](../ROADMAP.md#s011e-a-model-and-tokenizer-loading).

Status: tested for construction, validation, and YAML load. `AlignmentConfig.dpo_beta` is a field, default `0.1`, and it must be `> 0`. It is not `kl_coefficient`. `AlignmentConfig.kl_estimator` names `k1`, `k2`, or `k3`, default `k2`. Validation rejects `k1` with the same message as `compute_kl_divergence`. `k2` and `k3` are legal. `AlignmentConfig.value_clip` defaults to `None` and, when set, must be `>= 0`. It is not `ppo_epsilon`. `RolloutGenerator` takes `missing_eos_penalty` as a constructor argument. It is not an `AlignmentConfig` field and it is not settable from config. S0.11e-c does not add it as a field. `None` leaves a truncated sequence reward unchanged. A set value must be `> 0`. The generator subtracts it once, inside `generate_rollout`, from rows that never emit EOS. `PPOTrainer` does not read it. TRL 1.17.1 `OnlineDPOConfig.missing_eos_penalty` is the same subtraction, and that release does not check the sign. See [S0.7b](../ROADMAP.md#s07b-eos-truncation-and-the-reference-gradient). `dataset_size` was removed. See [S0.11e-b](../ROADMAP.md#s011e-b-dataset-loading). The S0.11c note that declared it stays as history. See [S0.11c](../ROADMAP.md#s011c-sft-and-the-reward-model-on-tiny_lm). The unread LoRA fields were removed. See [S0.11e-c](../ROADMAP.md#s011e-c-wire-the-loaders-into-the-commands).

`TrainingConfig.checkpoint_path` is the checkpoint file. `None` writes none. `configs/toy.yaml` and `configs/default.yaml` leave it null. The hash checked on load leaves this field out, so moving the file does not make it a different run. A blank string is rejected. See [S0.8](../ROADMAP.md#s08-determinism-and-resumable-checkpoints).

Tests: `tests/test_config.py`.

## `src/rlpost/repro.py`

`seed_everything(seed)` seeds Python's `random`, the global NumPy RNG, and torch. When CUDA is present it also calls `torch.cuda.manual_seed_all`. A bool is rejected, because `True` would seed as `1`. Call it once at startup. A resumed call then loads the checkpoint, and that load replaces the RNG.

`capture_rng` stores the NumPy state as `(algorithm, keys, pos, has_gauss, cached_gaussian)`. `keys` is a list of ints. `restore_rng` rebuilds the `uint32` array that `np.random.set_state` expects. `save_checkpoint` walks the payload and stores every non-tensor as a list, a number, a string, or `None`. `load_checkpoint` reads the file with `torch.load(..., weights_only=True)`.

`frozen_reference_copy` deep-copies a module, calls `requires_grad_(False)`, and sets `eval`. DPO and PPO use it as the reference on a fresh run. The tiny samplers do not keep a `torch.Generator` or a `DataLoader`. Each draw uses `random.randrange`, `np.random.randint`, and `torch.randint` on the global RNGs this checkpoint stores. `generate_rollout` draws with `torch.multinomial` on that same generator.

`save_checkpoint` stores each named `state_dict`, the optimizer state, the step, the RNG states, the config, the config hash, and `trainer_state`. The CUDA RNG state is `None` when CUDA is absent. PPO's `trainer_state` is `kl_coefficient`, because `adaptive_kl_penalty` changes it after the step and the optimizer does not hold it. The write is a temp file in the destination directory and `os.replace`. `load_checkpoint` checks the hash before it copies any weight. A mismatch raises `ValueError` and leaves the modules alone. `checkpoint_path` is not part of the hash. After `optimizer.load_state_dict`, `align_optimizer_state` moves Adam moment tensors onto the parameter device. A 0-dim tensor, the Adam `step` counter, stays where `load_state_dict` put it. The file is read with `map_location="cpu"`, so the same checkpoint loads into a CPU module or a module that was already placed on CUDA.

This module does not step a trainer. The N-step loops are `tests/repro_harness.py`. The PPO batch is `[2, 8]`. Prompt length is 0 and response length is 8, right padding, so every token is a response token. `old_log_probs` is `[2, 7]`, `gather_logprobs` of `logits / temperature` on the current policy. `values` is the value head, detached, `[2, 8]`. The DPO loop takes N steps of `train_token_step`. Chosen and rejected rows are `[2, 8]`. Python, NumPy, and torch each contribute to the batch, so a missed RNG restore changes the next step. Both write `{output_dir}/run.json`, which includes `seed`. When `checkpoint_path` is set they write that file at the end of the call. This loop is not `generate_rollout`. `run-ppo --tiny` calls `rlpost.ppo_engine.run_ppo_training`, which does use `generate_rollout`, this seed, and this checkpoint. Its `trainer_state` is `kl_coefficient`. `run-dpo --tiny` calls `rlpost.dpo_engine.run_dpo_training`. DPO `trainer_state` on that path is empty. `train-sft --tiny` calls `run_sft_training` and `train-reward --tiny` calls `run_reward_training`. Both use this seed and this checkpoint. Their `trainer_state` is empty. See [S0.8](../ROADMAP.md#s08-determinism-and-resumable-checkpoints), [S0.11a](../ROADMAP.md#s011a-dpo-batched-collation-and-run-dpo), [S0.11b](../ROADMAP.md#s011b-ppo-gathered-log-probs-and-run-ppo), and [S0.11c](../ROADMAP.md#s011c-sft-and-the-reward-model-on-tiny_lm).

Status: tested on CPU. Same-seed losses match with `==`. A fresh process that loads after N steps and takes N more matches step 2N and the weights with `torch.equal`. A checkpoint round-trips under `weights_only=True`.

Tests: `tests/test_repro.py`, `tests/test_determinism.py`. The loops are `tests/repro_harness.py`. `tests/test_device.py` checks the moment alignment.

## `src/rlpost/device.py`

`resolve_device` accepts `cpu` or `cuda`. `cuda` raises `RuntimeError` when `torch.cuda.is_available()` is false. `tensor_to_device` returns a tensor that is already on the destination. A CPU tensor going to CUDA is pinned when it is not already pinned, then copied with `non_blocking=True`. Any other destination uses `.to` and does not pin. `tensors_to_device` copies the tensors in a batch and leaves other values. `module_device` is the first parameter's device. `align_optimizer_state` is the checkpoint helper described under `repro.py`.

The SFT and reward loops call `tensors_to_device` on each collated batch. DPO `train_token_step` moves the six token tensors onto the policy device and raises if the reference is on a different device. There is no `DataLoader`.

Status: the CPU path, the unavailable-CUDA request, and the moment alignment are tested on CPU. The pin, one tiny CUDA step, and a CUDA-to-CPU-to-CUDA checkpoint are `@pytest.mark.gpu`. The default command does not collect those. See [S0.10](../ROADMAP.md#s010-p2000-cuda-smoke-test-optional).

Tests: `tests/test_device.py`.

## `src/rlpost/hf_load.py`

`load_policy(model, local_files_only=False)` loads `ModelConfig.policy_model_id` at `policy_model_revision`. The revision must be a 40-character lowercase commit SHA. `main` and the empty default raise `ValueError` before `from_pretrained`. `dtype` is `float32`, `float16`, or `bfloat16`, and it is passed as the `dtype` argument. There is no reference model id and no second model load. The reference is `frozen_reference_copy` of the policy.

`resolve_eos_token_id` renders two completed chats: user `ping` plus assistant `alpha`, and the same user plus assistant `beta`. The shared tail is the turn ending. Candidates are `tokenizer.eos_token_id` and `generation_config.eos_token_id`, each an int or a list. The returned id is the rightmost candidate in that tail. An empty tail, or a tail with no candidate, raises. The function does not hardcode a token string.

`resolve_pad_token_id` uses the tokenizer pad id. If that is unset it uses `generation_config.pad_token_id`. If both are set and they differ, it raises and does not pick one. If neither is set, it raises. If the pad equals the turn EOS, `load_policy` raises. It does not set the pad equal to the eos.

`chat_prompt_ids` is `apply_chat_template` with `tokenize=True` and `add_generation_prompt=True`. `chat_completion_ids` appends one assistant turn with `add_generation_prompt=False` and does not slice. `collate_chat_completions` calls that helper and then slices the prompt ids and the full row with `[:max_length]`. That slice can drop the turn token. `load_preferences` drops a row that does not fit instead of relying on the slice. The collate still cuts the prompt with `prompt_prefix_length` and builds `completion_mask` with `completion_token_mask`. `input_ids`, `attention_mask`, and `completion_mask` are `[B, T]`. `prompt_lengths` is `[B]`. A prompt token is 0 in the completion mask and can be 1 in the attention mask. The loss shift is `completion_mask[:, 1:]`, because the logit at `t` scores token `t + 1`. Rows are right-padded. `T` is the longest row after truncation to `max_length`.

`disable_policy_dropout` sets known dropout floats on the config and on every module to 0, and sets `nn.Dropout.p` to 0. Llama stores `attention_dropout` on each `LlamaAttention` at init and, in train mode, passes that float into the attention kernel. Writing the config after init does not update the copy. Zeroing only `nn.Dropout` does not either.

The reference is `frozen_reference_copy` of the policy, taken after dropout is disabled. The two modules are not the same object. The copy is in `eval` and `requires_grad` is false.

`train-sft`, `train-reward`, and `run-dpo` call `load_policy` when given `--model`. `run-ppo` does not. `src/` calls `from_pretrained` only inside `load_policy`. `DPOTrainer` requires the policy, the reference, and the tokenizer. See [S0.11e-c1](../ROADMAP.md#s011e-c1-wire-the-loaders-into-sft-the-reward-model-and-dpo).

Status: tested on CPU without the network. A tiny Llama is saved with `save_pretrained` and `attention_dropout` 0.5. Two `train()` forwards of that file disagree. After `load_policy` the attention dropout is 0, those two forwards agree, `train_token_step` loss is ln 2 within absolute tolerance 1e-6, and a fresh load's first PPO ratio is 1 with `kl_divergence` 0.0. The completion mask is 0 on the chat-template prompt. One `@pytest.mark.slow` test would download `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775` and check that the turn token is `<|im_end|>`. The default command does not collect it, and it was not run.

Tests: `tests/test_hf_load.py`. See [S0.11e-a](../ROADMAP.md#s011e-a-model-and-tokenizer-loading).

## `src/rlpost/generate.py`

`generate_completions(policy, tokenizer, prompt_ids=None, messages=None, max_new_tokens, pad_token_id, eos_token_id)` is the held-out greedy path. Pass exactly one of `prompt_ids` or `messages`. `messages` goes through `chat_prompt_ids`, so the generation prompt is added. `pad_token_id` and `eos_token_id` are arguments. For a loaded policy they are `LoadedPolicy.pad_token_id` and `LoadedPolicy.eos_token_id`. The eos is the chat template's turn end, which can differ from `tokenizer.eos_token_id`. The function does not read either id from the tokenizer or the model config.

Rows are left-padded. The call is Hugging Face `generate` with an explicit `attention_mask` and with every decoding field set by this function: `do_sample` false, `repetition_penalty` 1, `temperature` 1, `top_p` 1, `top_k` null, `num_beams` 1, and `use_cache` true. An omitted field is filled from `model.generation_config` before keyword arguments apply, so those values are passed on every call. A missing mask is inferred from `id != pad_token_id`, which hides a real prompt token that uses the pad id. The policy is `eval` for the call and the previous mode is restored.

The return is the rows and that settings dict. Values in the dict are JSON types. This function does not write `run.json`. Each `Completion` has `token_ids`, `text`, and `stop`. `token_ids` includes that row's EOS and nothing after it. Pads written after EOS are dropped. `text` is `tokenizer.decode` of those ids with special tokens kept. `stop` is `ended_with_eos` when the last kept token is EOS, including an EOS on the last allowed step. Otherwise it is `truncated_at_max_new_tokens`. The CLI does not call this function. `generate_rollout` is unchanged and still forwards the whole prefix.

Status: tested on CPU, fp32, `tiny_causal_lm`, no download. The cached greedy tokens match `generate_rollout` with argmax in place of `torch.multinomial`, temperature 1, nucleus off. A left-padded prompt matches the same prompt generated alone. bf16 is not measured. See [S1.2b](../ROADMAP.md#s12b-evaluation-generation).

Tests: `tests/test_s1_2b_generate.py`.

## `src/rlpost/dataset.py`

`load_preferences` reads rows whose `chosen` and `rejected` cells are HH-RLHF transcripts. `parse_hh_transcript` splits on `\n\nHuman: ` and `\n\nAssistant: `. Contents are not stripped. The prompt is every turn except the last assistant turn. `chosen` and `rejected` are that last turn's text. A row that does not parse is counted as `unparsed`. A parsed row whose prompt turns differ is `mismatched_prefix`. An empty or whitespace-only completion is `empty_completion`. Final assistant texts that are equal after `str.strip` are `identical`, so `yes` against `yes ` is dropped. Kept text is not stripped. A row is only one of those counts, and the length check is a fifth count, `over_length`. Drop counts cover the examined rows only. There is no training `DataLoader`. `get_dataloader` and `IgnorePaddingLabelCollator` were deleted with the Hugging Face SFT path.

`load_hub_split` downloads one split and does not tokenize. For `Anthropic/hh-rlhf` it passes `data_files` for `harmless-base`, `helpful-base`, `helpful-online`, and `helpful-rejection-sampled`. `red-team-attempts` is not in that list. The official split must be `train` or `test`. Any other dataset id is passed through with the split and the revision only. `preprocessing_num_workers` is `num_proc` when it is above 0, and it is omitted at 0. `trust_remote_code` is not passed. The revision must be a 40-character lowercase SHA. `main` raises before `load_dataset`.

`random.Random(TrainingConfig.seed)` shuffles every index of that one Hub split before any row is parsed. Rows are checked in that order until `slice_size + dev_size + held_out_size` are kept. The first `slice_size` kept rows are the train slice. The next `held_out_size` kept rows are the held-out set. The next `dev_size` kept rows are the dev set. `dev_size` 0 leaves the dev set empty, and the held-out set is then the rows immediately after the train slice. A non-zero `dev_size` does not move the train slice or the held-out set. Rows after the three sets are full are not parsed. The three sets are disjoint. The held-out set is not the published `test` split. The shuffle does not touch the global Python, NumPy, or torch RNGs. `rows_seen` is the length of the frame. `rows_examined` is how many rows were parsed.

`max_seq_length` drops a row whose unsliced chat-template prompt, chosen completion, or rejected completion is longer than that limit. A row of exactly that length is kept. The comparison is `>`. Token ids are not stored. `collate_chat_completions` still slices with `[:max_length]`. `prompts` returns the prompt messages for `train`, `dev`, or `held_out` and does not include the final completion.

`write_dataset_run` writes `{output_dir}/run.json` with the dataset id, revision, split, `slice_size`, `dev_size`, `held_out_size`, seed, `max_seq_length`, `rows_seen`, `rows_examined`, the five drop counts, `train_rows`, `dev_rows`, `held_out_rows`, and `kept_rows`. Drop counts cover the examined rows only. The write is a temp file, an `fsync`, and `os.replace`. The commands do not call this writer. `train-sft`, `train-reward`, and `run-dpo` call `load_preferences` when given `--dataset` and put `dataset_run_record` inside their own `run.json`. `--tiny` still uses the fixed string lists. `run-ppo` does not call the loader.

`dataset_size` is gone. A YAML file that sets it raises. The old loader's JSONL cache and its 1,000-row toy download are gone with it.

Status: tested on CPU without the network. Tests build transcripts with `Dataset.from_list` and with JSONL in `tmp_path`, including a multi-turn prompt, a mismatched prefix, an identical pair, an empty completion, a whitespace-only completion, and an over-length row. One test wraps `apply_chat_template` and checks that rows past a full slice and held-out set are not tokenized. The same seed draws the same rows. One `@pytest.mark.slow` test would download the pinned train split and check that it has 160800 rows. The default command does not collect it, and it was not run. See [S0.11e-b](../ROADMAP.md#s011e-b-dataset-loading).

Tests: `tests/test_dataset.py`.

## `src/rlpost/sft_engine.py`

`completion_cross_entropy(logits [B, T, V], input_ids [B, T], completion_mask [B, T])` is the mean NLL of the completion tokens. Logits at `t` score token `t+1`. The kept mask is `completion_mask[:, 1:]`. A prompt token is not a target. The logit on the last prompt position is kept when it predicts a completion token. An empty shifted mask raises. `T < 2` raises. `input_ids` must be int32 or int64.

`run_sft_training` is the only SFT training path. It takes the rows and a collator from `batching.py`: `string_completions` for `--tiny`, `chat_completions` for `--model`. It calls `seed_everything` once, optionally loads a checkpoint over the `policy` module, and takes completion-masked AdamW steps. `gradient_accumulation_steps` above 1 raises. `train-sft` does not accumulate. Each batch is `repro.sample_batch_indices` over the rows. The clip threshold is `optimization.max_grad_norm`. `0` skips the clip. The learning rate is constant. `{output_dir}/run.json` records the batch losses, the completion NLL of `eval_rows` before and after the call (every tiny row, or the held-out set), `provenance`, and `source`. That NLL is summed over every completion token and divided by their count, in batches of `dataset.batch_size`. The Hugging Face `SFTTrainer`, `sft_training_arguments`, and the module `__main__` block were deleted. That `train()` masked only padding, so prompt tokens were trained, and it did not call `seed_everything` or the checkpoint helpers.

Status: the tiny loop and the completion mask are tested on CPU. See [S0.11c](../ROADMAP.md#s011c-sft-and-the-reward-model-on-tiny_lm).

Tests: `tests/test_sft_loss.py`, `tests/test_sft_cli.py`.

## `src/rlpost/reward_engine.py`

`bradley_terry_loss(chosen_scores [B], rejected_scores [B])` is the mean of `-log sigmoid(r_chosen - r_rejected)`. Equal scores are `ln 2`. An empty tensor or a rank other than 1 raises. The training metric's accuracy is the fraction of rows with `chosen > rejected`.

`run_reward_training` is the only reward training path. It takes the rows and a collator from `batching.py`: `string_pairs` for `--tiny`, `chat_pairs` for `--model`. `tiny_reward_model` returns one score per row, shape `[B]`. `CausalLMRewardModel` wraps a loaded causal LM: `base_model` gives the last hidden state, and a `hidden_size -> 1` head reads the last attended token of each right-padded row. The head weight is `N(0, 1/hidden_size)` from its own seeded `torch.Generator`, and the bias is 0. The global torch RNG is not touched. The loop calls `seed_everything` once, optionally loads a checkpoint over the `reward` module, and takes Bradley-Terry AdamW steps. `gradient_accumulation_steps` above 1 raises. `train-reward` does not accumulate. `0` for `max_grad_norm` skips the clip. The learning rate is constant. `{output_dir}/run.json` records the batch losses, the margin of `eval_rows` before and after the call, `provenance`, and `source`. `RewardModelTrainer`, `load_reward_model_with_lora`, and the module `__main__` block were deleted. That `train()` downloaded a model id and did not call `seed_everything` or the checkpoint helpers.

Status: the closed form, the strict-win fraction, the tiny separation check, and the fresh-process resume are tested on CPU. `CausalLMRewardModel` is tested for right padding, the last-token read, and the seeded head in `tests/test_batching.py`, and through `train-reward --model` in `tests/test_hf_cli.py`. See [S0.11c](../ROADMAP.md#s011c-sft-and-the-reward-model-on-tiny_lm).

Tests: `tests/test_reward_loss.py`, `tests/test_reward_cli.py`.

## `src/rlpost/dpo_engine.py`

Reward-model-free DPO with a frozen reference policy. The module used to say "reference-free". That was the wrong term. The reference model is loaded and frozen with `requires_grad_(False)`.

`compute_dpo_loss` takes four sequence log-probabilities of shape `[B]`. The parameter names still say logits.

```
chosen_reward   = beta * (policy_chosen - ref_chosen)       # [B]
rejected_reward = beta * (policy_rejected - ref_rejected)   # [B]
logits          = chosen_reward - rejected_reward           # [B]
loss            = -logsigmoid(logits).mean()                # scalar
margin          = mean(logits)                              # Python float
accuracy        = mean(chosen_reward > rejected_reward)     # Python float
```

`beta` is `config.alignment.dpo_beta`. `policy_diff_mean` is the mean of `policy_chosen - policy_rejected`. That one is not scaled by beta and does not subtract the reference.

`compute_log_probs(model, input_ids [B, T], attention_mask [B, T], completion_mask [B, T])` calls `gather_logprobs` (logits at `t` score token `t+1`, result `[B, T-1]`), multiplies by `completion_mask[:, 1:]`, and sums over that axis. The result is `[B]`. Prompt tokens and padding are 0 in the shifted mask, so they add nothing. This is a sum, not a mean. `attention_mask` is passed to the model. It is not the reduction mask. The method is not wrapped in `no_grad`. `train_step` calls the reference inside `torch.no_grad`.

TRL 1.17.1 `DPOTrainer._compute_loss`, sigmoid loss, `label_smoothing` 0, `ld_alpha` None, sums the same completion tokens. The fused head writes 0 where `completion_mask` is 0. The parity test calls that method. Loss absolute tolerance is `1e-6`. The logged batch mean of the sums uses absolute tolerance `1e-5`. On CPU, torch 2.15, the tiny Llama, seeds 0–5, and the two batch-of-2 layouts, the largest gap on that mean was 1.907e-6. On the batch of 4 the largest |loss − TRL loss| was 1.1920928955078125e-07, the largest |gradient| gap was 8.940696716308594e-08, and the largest logged-mean gap was 1.9073486328125e-06. See [S0.6b](../ROADMAP.md#s06b-dpo-loss-rewards-and-margins) and [S0.11a](../ROADMAP.md#s011a-dpo-batched-collation-and-run-dpo).

`collate_completions` tokenizes one prompt and one response per row, truncates each row to `max_seq_length`, and right-pads to the longest row in that batch. The prompt length is the shared prefix of the prompt ids and `prompt + response`. `completion_mask` is 0 on that prefix and on the pad suffix, and 1 on the completion tokens. A single string is a batch of one. One short pair is not padded out to `max_seq_length`. Left padding is not implemented. A left-padded prompt is not a prefix, and the mask would mark the wrong tokens.

`collate_preference_pairs` pads chosen and rejected separately, so the two sides can have different widths. Each row keeps its own prompt length. `tokenizer.pad_token_id` must be an int. A missing id raises `TypeError`. It is not defaulted to 0. `_tokenize_for_loss` is that collator on one row.

`DPOMetrics` holds `dpo_loss`, `policy_diff_mean`, `margin_mean`, and `accuracy`. There is no value head, and no explained-variance field.

`train_step` accepts `prompt`, `chosen`, and `rejected` as a string or a list of strings of the same length, collates, and calls `train_token_step`. Accuracy is the fraction of rows, so a batch of 4 can be 0, 0.25, 0.5, 0.75, or 1. `train_token_step` splits `B` into `optimization.gradient_accumulation_steps` contiguous equal row slices, in the tensor's order. Each slice mean is scaled by `micro_count / B` before `backward`, so the sum is the gradient of the mean over the whole batch. One slice that is the whole batch calls `backward` on the unscaled loss. The reference forward stays under `no_grad`. The clip runs once after that sum, then AdamW steps once. `step_count` counts the optimizer step. A count that does not divide `B` raises. The six tensors are `[B, T]` on their own side, and the two sides need not share `T`. The sum still uses the completion mask shifted by one. The model receives `attention_mask` and does not receive `position_ids`. On this tiny Llama, a right-padded row matches that row run alone within absolute tolerance `1e-6`. `tests/repro_harness.py` still calls `train_token_step` on `[2, 8]` token batches. See [S0.8](../ROADMAP.md#s08-determinism-and-resumable-checkpoints).

`run_dpo_training` is the DPO loop. It takes the rows and a collator from `batching.py` and calls `train_token_step`. It calls `seed_everything` once. On a fresh run it then sets the reference to `repro.frozen_reference_copy` of the policy, a frozen deep copy of the initial weights. A resumed run does not take that copy; `load_checkpoint` restores the copy that was saved. Each optimizer step draws `dataset.batch_size` indexes once with `repro.sample_batch_indices`: Python, NumPy, and torch each draw an index, so a missed RNG restore changes the next batch. The draw is not repeated per micro-batch. `train_token_step` splits the collated batch. A count that does not divide the batch raises before the seed. It does not use a `DataLoader` and it does not keep a separate generator. When `checkpoint_path` is set it writes that file at the end, with an empty `trainer_state`, and writes `{output_dir}/run.json`. That file records `micro_batch_size`, `gradient_accumulation_steps`, and `effective_batch_size` (`micro_batch_size * gradient_accumulation_steps`, the optimizer batch on one process). `step` counts optimizer steps. `tiny_dpo_config` sets learning rate `1e-2` and `max_seq_length` 32. The learning rate is high enough that a few steps move this policy. It is not a tuned rate. The policy and reference model ids are the string `tiny_lm` and are not loaded. With the reference equal to the policy, the first loss is ln 2.

`train_token_step` calls `clip_gradients` with `optimization.max_grad_norm`. `0` skips the clip. It does not log to W&B. The loop writes the metrics to `run.json`. See [S0.11d](../ROADMAP.md#s011d-config-cleanup-and-dataloader-state).

`DPOTrainer.__init__` requires `policy_model`, `reference_model`, and `tokenizer`. It does not call `from_pretrained`. `None` for any of the three raises `TypeError`. The same module for both models raises `ValueError`. `load_policy` is the only `from_pretrained` in `src/`. `PPOTrainer` already required its modules. The SFT engine, the reward engine, and the CLI have no `from_pretrained` and no `trust_remote_code`. `run-dpo --model` calls `load_policy` and passes the policy, its frozen copy, and the tokenizer. `run_dpo_training` takes a collator from `batching.py` and calls `train_token_step`. See [S0.11e-a](../ROADMAP.md#s011e-a-model-and-tokenizer-loading) and [S0.11e-c](../ROADMAP.md#s011e-c-wire-the-loaders-into-the-commands).

Status: the loss, the margin, the accuracy, `dpo_beta`, the completion-token sum, batched collation, the string `train_step`, `run_dpo_training`, and gradient accumulation are tested on CPU. `tests/test_clip.py` checks that `max_grad_norm=0` does not call `clip_grad_norm_`. Equal accumulation matches one full batch within absolute tolerance `1e-6`. Ragged sizes are not a training run.

Tests: `tests/test_dpo_engine.py`, `tests/test_dpo_cli.py`, `tests/test_determinism.py`, `tests/test_s1_2c2_grad_accum.py`.

## `src/rlpost/dpo_compare.py`

`DPOCompareSpec` is one YAML run, `extra=forbid`. `trainer` is `ours` or `trl`. The other fields are the model id and a 40-character revision, the dataset id and revision, `slice_size`, `held_out_size`, `dev_size`, `seed`, `data_order` (`sequential` or `seeded_permutation`, default `sequential`), `max_length`, `max_prompt_length`, `truncation_mode` (`keep_start`), a constant `learning_rate`, Adam `betas` and `eps`, `weight_decay`, `max_grad_norm`, `beta`, `steps`, `micro_batch_size`, `gradient_accumulation_steps`, `device`, `dtype`, `output_dir`, and `checkpoint_dir`. The optimizer batch is `micro_batch_size * gradient_accumulation_steps`. `micro_batch_size` must divide that batch. `slice_size` must be a multiple of it, so a step never mixes the end of the slice with the start. `python -m rlpost.dpo_compare SPEC.yaml` calls `run_dpo_compare`. The CLI does not.

`run_dpo_compare` loads the model with `load_policy`, so the reference is a frozen copy and dropout is off. `device=cuda` places both modules on `cuda:0` and raises unless `provenance.device` is `cuda:0`. `require_no_truncation` runs before either trainer. A full row longer than `max_length`, a prompt that fills `max_length`, or a prompt that fills `max_prompt_length` raises. `measure_train` is the clock for both trainers. It wraps collation of already-tokenized rows and the optimizer loop. Model load, dataset preparation, tokenization, and seeding stay outside it. `run.json` `timed_region` records that sentence. On the TRL side the clock is `Trainer.train`, which also builds the DataLoader and writes the log. On CUDA the clock synchronizes before and after, resets the peak, and reads `max_memory_allocated`. On CPU the peak is null and no CUDA API is called. `{output_dir}/run.json` is one schema for both trainers: spec hash, git SHA and dirty flag, versions, the model and dataset ids, generation settings from `generate._decoding_settings`, the per-step loss list, the weights path, the training wall-clock, peak CUDA memory, provenance, the loader record (`rows_examined` and the drop counters), `seed`, `data_order`, `timed_region`, `max_length`, `max_prompt_length`, `truncation_mode`, `dpo_config`, and the micro-batch settings. `seed` is the run seed. `dataset.seed` is the carve seed, 42. `dpo_config` is null for our trainer and `DPOConfig.to_dict()` after `__post_init__` for TRL. This runner does not generate.

TRL 1.17.1 `DPOTrainer._prepare_dataset` tokenizes the dataset. A conversational row uses the chat template, with `add_generation_prompt` only on the prompt, and both completions start at the shorter common prefix. A raw string is plain text: `extract_prompt` splits it and the trainer appends `eos_token`. `_prepare_dataset` does not skip a dataset that already has `prompt_ids`. On the local HH rows the parsed messages match our ids token for token, on the prompt and on both completions. The raw strings do not. The runner feeds TRL those messages. Our tokenizer is unchanged. `max_length` and `truncation_mode` are passed to `DPOConfig`. `max_prompt_length` is not a field on that config, so it is not passed. `row_order` builds one permutation from the seed and the number of train rows. `sequential` is `range` and ignores the seed. `seeded_permutation` shuffles with a local `random.Random` and does not touch the global RNG. Ours indexes that list. TRL stores the same order on the dataset and walks it with `SequentialSampler`. `train_sampling_strategy` stays the default. The loader carve uses seed 42, not `spec.seed`. Resume rebuilds the order from the seed. The checkpoint does not store it. TRL resume is not implemented. `DPOTrainer.__init__` builds AdamW with the learning rate and weight decay only. The runner replaces that optimizer so `betas` and `eps` are the spec values. TRL receives the same AdamW.

Status: tested on CPU, fp32, a local tiny Llama, eight steps, micro-batch 2, accumulation 2. The two specs in a pair differ only in `trainer`. Losses and final weights match within absolute tolerance `1e-6` for `sequential` and for `seeded_permutation`. Resume at step 2 under `seeded_permutation` matches the uninterrupted run with `==` on the losses and `torch.equal` on the policy and the reference. One `@pytest.mark.slow` test loads `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775` with `local_files_only` and compares a seeded sample of eight parsed rows from each of the four HH train files. The sample includes a multi-turn row. It does not load the model weights. Prompt, chosen, and rejected ids matched on every sampled row. The prompt includes the default system turn, and each turn-ending eos is followed by a newline. The default command does not collect this test. It was run on 2026-12-24. See [S1.2c-3a2](../ROADMAP.md#s12c-3a2-seeded-data-order).

Tests: `tests/test_s1_2c3a_dpo_compare.py`.

## `src/rlpost/eval_stats.py`

Pure functions. No model, no tokenizer, and no dataset. `win_rate` contributes 1 when the policy score is higher, 0 when it is lower, and 0.5 when the scores are equal. An identical completion string contributes 0.5 even when the scores differ. The tie rate is the share of 0.5 contributions. The identical-output rate is separate, and an identical row is not added into the win rate a second time.

`length_controlled_win_rate` takes token counts. `d` is the policy length minus the baseline length. `s` is the sample standard deviation of `d`, divisor `n - 1`. The covariate is `z = d / s`. It is not mean-centered, so `z = 0` is equal token length. Least squares fits `w = a + b z`. `a` is the intercept, the fitted win at equal length, reported unclipped. `b` is the slope per standard deviation of the length gap. The third number is the share of prompts with `|d| < 0.25 s`. A constant `d` raises `ValueError`.

`paired_bootstrap_ci` takes shape `(n_prompts,)` or `(n_seeds, n_prompts)`. Each entry is the paired prompt-level value. One local `numpy.random.Generator` draws prompt indexes, and that same draw is applied to every seed. The default is 10000 resamples. The interval is the linear `numpy.quantile` at `alpha / 2` and `1 - alpha / 2`. The point is the observed prompt mean. `pooled_mean` averages the seed-level points. `seed_sd` is their sample standard deviation when there are at least two seeds. The seeds are not resampled. Three clusters are too few for an outer bootstrap.

`tost_equivalence` is two one-sided Student-t tests that the mean of `diffs` lies inside `(-margin, margin)`. The CDF is `1 - 0.5 * I_x(df/2, 1/2)` for a positive `t`, with `x = df / (df + t^2)`. A sample standard deviation of 0 is a point mass, not NaN. `equivalent` is the interval inside the margin. It does not also require the interval to be narrower than the margin.

Status: closed forms on CPU, no model. See [S1.3a](../ROADMAP.md#s13a-evaluation-statistics).

Tests: `tests/test_s1_3a_eval_stats.py`.

## `src/rlpost/ppo_engine.py`

The only PPO implementation. `PPOTrainer` holds a policy, a value model, a frozen reference, and one optimizer.

`GeneralizedAdvantageEstimation.compute(rewards, values, next_values, dones, mask=None)` requires rank-2 tensors of the same shape `[B, T]`. Axis 1 is time. The recursion does not know about tokens. PPO calls it on the action layout `[B, T-1]`: index `t` is the action that emits token `t+1`, `rewards[:, t]` is that action's reward, and `values[:, t]` is `V` before the action. `next_values[:, t]` is `V` of the next state, supplied by the caller, not read from `values[:, t+1]`. `train_step` supplies both slices of the rollout value head, `batch["values"][:, :-1]` and `batch["values"][:, 1:]`. On real indices the return is `A + V_old`. The live critic is not an input.

```
delta_t = reward_t + gamma * next_value_t * (1 - done_t) - value_t
A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}     # backward
return  = A + value                                             # real indices
```

`mask[:, t] == 0` is not a timestep. That index's advantage and return are 0. Its reward, value, and advantage do not enter any other index, and the index before a 0 does not bootstrap from that index. In the GAE tests the 0s are padding. `train_step` passes the gathered response mask, so prompt tokens and padding are 0 there too. `mask is None` means every position is real. `done_t == 1` still stops the backup when the next index is real. `gamma == 0` and zero values make `A == reward` when nothing is masked. That case is tested. The T=4 closed form, done, lambda 0, lambda 1, gamma 1, and padding are in `tests/test_gae.py`. The numbers are the recursion. They do not depend on the token alignment. TRL 1.17.1 has no GAE helper.

`compute_policy_loss(log_probs_new, log_probs_old, advantages, mask=None)` uses matching shapes (the closed-form tests pass `[B]`). `mask` has that same shape. The mean is `sum(x * mask) / sum(mask)`. `None` averages every element.

```
ratio = exp(log_probs_new - log_probs_old)
loss  = -mean(min(ratio * A, clip(ratio, 1-eps, 1+eps) * A))    # scalar
```

`eps` is `ppo_epsilon`. `log_probs_old` and `advantages` are detached, so the gradient reaches `log_probs_new` only. `ratio` has the same shape as the inputs. The closed form in `tests/test_ppo_loss.py` clips on both sides, including `A < 0`. It also keeps `1.5 * A` when `A < 0` and `0.5 * A` when `A > 0`, and checks that always using the clipped ratio is a different loss on that input. `train_step` records `clip_fraction`, the masked fraction of ratios strictly outside `(1 - eps, 1 + eps)`. A ratio of 1 is not clipped. The mask is the gathered response mask.

`compute_value_loss(value_pred, returns, old_values=None)` returns a scalar. `returns` and `old_values` are detached, so the gradient reaches `value_pred` only. Both modes use `value_loss_coefficient * mean(0.5 * squared error)`. When `alignment.value_clip` is `None`, the squared error is `(V - R)^2` and `old_values` is ignored. When `value_clip` is `c >= 0`, `old_values` is required:

```
V_clip = V_old + clip(V - V_old, -c, c)
L_v    = mean(0.5 * max((V - R)^2, (V_clip - R)^2))
loss   = value_loss_coefficient * L_v
```

`c` is not `ppo_epsilon`. A radius of `1e9` does not bind on the hand sample, and that loss equals the unset loss. Both forms are checked against a closed form in `tests/test_ppo_loss.py`. `compute_value_loss(..., mask=None)` uses the same masked mean. `train_step` passes the gathered response mask, shape `[B, T-1]`.

`compute_entropy_bonus(logits [..., A], mask=None)` is the mean of the per-row Shannon entropy. Each row matches `trl.trainer.utils.entropy_from_logits` in TRL 1.17.1. A uniform row is `log(n)`. A `[0.75, 0.25]` row is checked by hand. Scalar. `mask` selects rows and must match `logits` without the last axis. `None` averages every row. `train_step` passes `logits[:, :-1]` and the gathered response mask.

`per_token_kl(logp_policy, logp_ref, estimator)` is the per-token estimator. The two log-probability tensors share a shape. `logp_ref` is detached, so one backward reaches `logp_policy` only. The sampled index is held fixed, so the value and the loss gradient can name different KLs. `lr = logp_ref - logp_policy`.

`k1 = -lr`. Value: unbiased for KL(policy || reference), and a token can be negative. Gradient: the expected gradient w.r.t. the policy logits is 0. The loss does not use it. The value is the InstructGPT penalty inside the reward, `reward - beta * k1`. Reward shaping is not implemented.

`k2 = 0.5 * lr^2`. Value: always >= 0, biased for the KL. Gradient: expected gradient of KL(policy || reference). This is the loss default.

`k3 = exp(lr) - 1 - lr`. Value: unbiased for KL(policy || reference), and >= 0 at every token, because `exp(x) - 1 - x` is convex with minimum 0 at 0. Gradient: expected gradient of KL(reference || policy). TRL 1.17.1 `GRPOTrainer._compute_loss` assigns this expression before it multiplies by the importance ratio when `use_bias_correction_kl` is set. That flag defaults to True. The product is not this estimator. `tests/test_kl.py` checks the values, the sign, the direction, and both gradients.

`compute_kl_divergence(logp_policy, logp_ref, mask=None)` returns the mean of `per_token_kl` for `k2` or `k3`. Scalar, added to the loss. `k1` raises, and `AlignmentConfig` raises the same message when `kl_estimator` is `k1`. `mask` has the same shape. `1` keeps a token and `0` drops it. An all-zero mask returns 0. `None` averages every token. `train_step` passes the gathered response mask, so prompt and padding tokens stay out of the mean. Both log-probability tensors come from `gather_logprobs`, shape `[B, T-1]`.

`compute_explained_variance(value_pred, returns, mask=None)` returns a Python float, `1 - Var(returns - values) / Var(returns)`, or `0` when the return variance is 0. Without `mask`, variance is `torch.var`. With `mask`, variance is the masked mean of squared deviations. `train_step` passes the gathered response mask. Tested.

`adaptive_kl_penalty(kl: float)` multiplies `kl_coefficient` by 2 when `kl > 1.5 * target_kl`, by `0.5` when `kl < target_kl / 1.5`, and clips the coefficient to `[0.001, 10]`. Tested.

`train_step(batch, old_log_probs)` reads `input_ids`, `rewards`, `values`, and `dones`, each `[B, T]`, plus `prompt_lengths` and `response_lengths` (int64 `[B]`) and optional `padding_side` (`"right"` or `"mixed"`, default `"right"`). `"mixed"` also reads `prompt_width`. `"right"` is `[prompt | response | pad]`, and the response starts at `prompt_lengths`. `"right"` does not read `prompt_width`. `"mixed"` is a padded generate batch, `[pad | prompt | response | pad]`: prompts are left-padded to `prompt_width`, the padded query tensor's width (`query_tokens.shape[1]`), and every response occupies `[prompt_width, prompt_width + response_length)`. That width is not `max(prompt_lengths)`. A batch padded to 8 whose longest prompt is 5 starts the response at 8. `"mixed"` without `prompt_width` raises. A response flush with the end of the row is rejected. It builds one response mask and passes `gathered_mask` into GAE, the value loss, whitening, and the other reductions. The token-level mask is not used on this path. The reference forward is under `no_grad`. `per_token_kl` detaches `logp_ref`. `test_train_step_leaves_the_reference_without_gradients` puts the reference parameters in the Adam optimizer with `requires_grad` true. After `train_step` every reference `.grad` is `None` and the weights match the clones taken before the step. `dones[:, t] == 1` stops the backup after a real index. `generate_rollout` writes that 1 only on an EOS token. A row that fills `max_response_length` without EOS stays 0, including on its last token, so the last action bootstraps from `V`. When `advantage_normalization` is true, the mean and the std are taken over response actions only. The total loss is

```
policy_loss + value_loss - entropy_coefficient * entropy + kl_coefficient * kl
```

`train_step` calls `gather_logprobs` on the policy logits and, under `no_grad`, on the reference logits. Both logits are divided by `AlignmentConfig.temperature` first (default 1, must be `> 0`, not `dpo_beta`). That field is the only temperature. `batch["temperature"]` is the number `generate_rollout` sampled with, and a different number raises. The entropy uses that same scaled policy tensor. Logits at `t` score token `t+1`. Each result is `[B, T-1]`. `old_log_probs` must have that shape and must already be log-probabilities of `logits / temperature`. They are not divided again. The policy, the reference, and the value model also receive `padding_attention` from those same lengths: 1 on prompt and response, 0 on padding, and `position_ids = clamp(cumsum(mask) - 1, min=0)`. The value head is shifted the same way: `value_out[:, t]` is the critic after it has read token `t` and before it has read token `t+1`. The value loss trains that live prediction. GAE does not read it. Whitening runs on the action layout, not on `[B, T]` followed by `advantages[:, 1:]`.

Advantages and returns stay fixed for the epochs on one rollout. `train_step` recomputes GAE from `batch["values"]` on every call, instead of storing advantages on the rollout. The tensor is `V_old`. The critic's step does not change it, so two calls on the same batch return the same advantages and the same returns. The recursion stays in `GeneralizedAdvantageEstimation.compute`. The rollout does not emit advantages.

```
values[:, t]      = V_old[:, t]             # V(s) before the action
next_values[:, t] = V_old[:, t + 1]         # V(s') after the action
rewards[:, t]     = token_reward[:, t + 1]  # reward for emitting token t+1
returns           = A + V_old
value_pred[:, t]  = value_out[:, t]         # live critic, what the value loss trains
```

There is no `next_values` batch entry. The bootstrap is the next column of the same rollout tensor.

The sequence score is still written on the last response token. In the action layout that column is index `last - 1`. `gathered_mask[:, t]` is 1 when token `t+1` is a response token. Policy loss, entropy, KL, GAE, the value loss, and whitening all use it. The mask is [S0.7](../ROADMAP.md#s07-classic-rlhf-edge-case-tests). The two `test_train_step_*` tests build a tiny random-init Llama whose whole row is the response, and pass.

The value at the sampled token is the wrong baseline for the action that emitted it, whether that value is read from the live head or from `V_old`. That position has already read the action, so the baseline depends on the action. A state-only baseline drops out of the policy gradient because the sum of `∇π(a|s)` over actions is zero. An action-dependent baseline does not. A higher value on the token that was just sampled makes `A = r - V` smaller, so the surrogate reinforces that token less and punishes it more. Tokens the critic scores low get the opposite push. With `gamma = 0` and rewards 0 the advantage is `-V(s)`, and editing `input_ids[:, t+1]` must leave the advantage of action `t+1` unchanged. That is `test_action_advantage_does_not_see_its_own_token`. The state value there is `-7`. The value after the sampled token is `-8`. Those stored values are the rollout head. TRL's PPO trainer, removed before 1.17.1, returned `values[:, :-1]` beside logprobs from `logits[:, :-1]` (the 0.7 `batched_forward_pass`). This is that shift. It is not a numeric match to a PPO loss 1.17.1 does not ship.

`value_pred` is the current critic on `[B, T-1]` and is what the value loss trains. `batch["values"][:, :-1]` is `V_old` for GAE and, when `value_clip` is set, for the clip. `test_advantages_and_returns_stay_fixed_across_epochs` runs `train_step` twice on one batch. The advantages and the returns match. The live prediction does not, because the critic stepped.

`run_ppo_training` is the tiny CPU loop. It calls `seed_everything` once. `gradient_accumulation_steps` above 1 raises. `run-ppo` does not accumulate. On a fresh run it then sets the reference to `frozen_reference_copy` of the policy. That name is bound in this module and the function lives in `repro.py`. A resumed run does not take that copy. `load_checkpoint` restores the policy, the value head, the reference, the optimizer, the step, and `kl_coefficient`. Each step left-pads a prompt batch, calls `generate_rollout`, and passes the stored `[B, R]` policy log-probs to `train_step` as `old_log_probs` through `response_logprobs_to_old`. The toy reward is `ResponseTokenSumReward`: the sum of token ids from column `prompt_width` on, written on the last real response token. Pad id 0 adds nothing. EOS is included. It is not a learned reward model. `top_p` on this loop is 1. EOS id is 2 and pad id is 0. The prompt list is `TINY_PPO_PROMPTS`. `tiny_ppo_config` sets learning rate `1e-2` and `max_seq_length` 32. The learning rate is high enough that a few steps move this policy. It is not a tuned rate. The model ids are the string `tiny_lm` and are not loaded. When `checkpoint_path` is set it writes that file at the end and writes `{output_dir}/run.json`. See [S0.11b](../ROADMAP.md#s011b-ppo-gathered-log-probs-and-run-ppo).

`train_step` sets the policy and the value head to `train` and the reference to `eval` before the forwards. `tiny_lm` has no dropout, so those two modes match when the weights match.

Status: GAE, the clipped surrogate, both value losses, entropy against the TRL helper, the k1/k2/k3 estimators (k3 matched to TRL 1.17.1 GRPO on identical log-probabilities), explained variance, the adaptive coefficient, and `train_step` on a tiny causal LM are tested. `run-ppo --tiny` is tested, including a fresh-process resume and the step-0 ratio. See [S0.4](../ROADMAP.md#s04-code-ownership-pass), [S0.6](../ROADMAP.md#s06-numerical-parity-tests-core-correctness), [S0.7](../ROADMAP.md#s07-classic-rlhf-edge-case-tests), and [S0.11b](../ROADMAP.md#s011b-ppo-gathered-log-probs-and-run-ppo).

Tests: `tests/test_ppo_engine.py`, `tests/test_ppo_loss.py`, `tests/test_gae.py`, `tests/test_logprob_gather.py`, `tests/test_kl.py`, `tests/test_response_mask.py`, `tests/test_padding.py`, and `tests/test_ppo_cli.py`.

## `src/rlpost/tiny_lm.py`

`tiny_causal_lm(seed)` builds a random-init Llama: 2 layers, hidden 32, vocab 128, `max_position_embeddings` 64, dropout 0. Pad id is 0, bos is 1, eos is 2. Weights come from `torch.manual_seed(seed)`. It does not download.

`TinyCharTokenizer` maps one character to one id, `max(min(ord(ch), 120), 1)`, truncated to `max_length`. It does not pad, and it does not insert BOS or EOS. `pad_token_id` is 0. It has no `save_pretrained`. `collate_completions` does the right padding.

`tiny_value_model(seed)` builds `TinyValueModel`: an embedding of vocab 128 to 32, then a linear map to one value per token, shape `[B, T]`. No dropout. `torch.manual_seed(seed)` runs before the weights are created. The PPO checkpoint replaces those weights on resume.

`tiny_reward_model(seed)` builds `TinyRewardModel`: the same embedding width, a masked mean over non-pad tokens, and a linear map to one score per row, shape `[B]`. No dropout. `torch.manual_seed(seed)` runs before the weights are created. The reward checkpoint replaces those weights on resume.

`tests/tiny_lm.py` re-exports `VOCAB`, `TinyCharTokenizer`, `tiny_causal_lm`, `tiny_value_model`, and `tiny_reward_model`. Pytest does not collect that file.

Status: used by the CPU DPO, PPO, SFT, and reward tests and by the four `--tiny` commands. See [S0.11a](../ROADMAP.md#s011a-dpo-batched-collation-and-run-dpo), [S0.11b](../ROADMAP.md#s011b-ppo-gathered-log-probs-and-run-ppo), and [S0.11c](../ROADMAP.md#s011c-sft-and-the-reward-model-on-tiny_lm).

Tests: `tests/test_dpo_engine.py`, `tests/test_dpo_cli.py`, `tests/test_ppo_cli.py`, and the other CPU tests that import `tests/tiny_lm.py`.

## `src/rlpost/cli.py`

Typer commands. Importing the CLI does not import peft or accelerate. `train-sft` calls `run_sft_training`. `train-reward` calls `run_reward_training`. Those are the only SFT and reward training paths.

`train-sft`, `train-reward`, and `run-dpo` take either `--tiny` or all three of `--model`, `--dataset`, and `--config`. Anything else raises `typer.BadParameter` before a model is built and writes nothing. Those three commands take `--device`, default `cpu`. `cuda` moves the module onto that device before AdamW is built. A loaded reward backbone is moved before `CausalLMRewardModel` creates the head. DPO moves the policy and the reference before `DPOTrainer` builds AdamW. `run-ppo` has no `--device`. `hf_run_config` loads the YAML, replaces `policy_model_id` with `--model` and `dataset_name` with `--dataset`, and keeps every pin and size from the file. `--seed` and `--batch-size` replace the YAML values only when passed. With `--tiny` they default to 42 and 4. `load_hf_run` calls `load_policy`, then `load_preferences` with that tokenizer, and builds `provenance.hf_source`. `--output-dir` is required. `--steps` must be an integer at least 1. `--resume` requires `--checkpoint`.

`train-sft --tiny` builds `tiny_causal_lm(seed)` and calls `run_sft_training` on `TINY_SFT_ROWS`. `train-sft --model` trains the loaded policy on the train slice, prompt plus chosen, and measures the held-out set.

`train-reward --tiny` builds `tiny_reward_model(seed)` and calls `run_reward_training` on `TINY_REWARD_PAIRS`. `train-reward --model` wraps the loaded policy in `CausalLMRewardModel`.

`run-ppo` requires `--tiny`. It builds `tiny_causal_lm(seed)`, `tiny_value_model(seed)`, and a frozen copy of the policy, then calls `run_ppo_training` on `TINY_PPO_PROMPTS`. That function copies the policy again on a fresh run and does not copy on resume. Without `--tiny` it raises `typer.BadParameter` and writes nothing. `--output-dir` is required. `--steps` and `--batch-size` must be integers at least 1. `--resume` requires `--checkpoint`. The default seed is 42.

`run-dpo --tiny` builds `tiny_causal_lm(seed)`, freezes a deep copy as the reference, and calls `run_dpo_training` on `TINY_DPO_PAIRS`. `run-dpo --model` passes the loaded policy and the reference `load_policy` froze. `run_dpo_training` copies the policy again on a fresh run and does not copy on resume.

Status: all four `--tiny` commands are tested on CPU, including a fresh-process resume. `train-sft`, `train-reward`, and `run-dpo` with `--model` are tested offline on a tiny Llama saved with `attention_dropout` 0.5 and local HH-format rows, with the same 4 versus 2-plus-2 resume. The first `run-dpo` loss is ln 2. See [S0.11a](../ROADMAP.md#s011a-dpo-batched-collation-and-run-dpo), [S0.11b](../ROADMAP.md#s011b-ppo-gathered-log-probs-and-run-ppo), [S0.11c](../ROADMAP.md#s011c-sft-and-the-reward-model-on-tiny_lm), and [S0.11e-c1](../ROADMAP.md#s011e-c1-wire-the-loaders-into-sft-the-reward-model-and-dpo).

Tests: `tests/test_dpo_cli.py`, `tests/test_ppo_cli.py`, `tests/test_sft_cli.py`, `tests/test_reward_cli.py`, `tests/test_hf_cli.py`.

## `src/rlpost/batching.py`

Collators for the SFT, reward, and DPO loops. `string_completions` and `string_pairs` read `prompt` / `completion` or `prompt` / `chosen` / `rejected` strings and call `collate_completions` or `collate_preference_pairs`. `chat_completions` and `chat_pairs` read `PreferenceRow` and call `collate_chat_completions`. `chat_completions` uses the chosen completion only. `chat_pairs` returns the same eight keys as `collate_preference_pairs`. A row of the wrong type raises.

Status: tested on CPU. Tests: `tests/test_batching.py`.

## `src/rlpost/provenance.py`

`git_state` runs `git rev-parse HEAD` and `git status --porcelain` in the package's directory. `git_dirty` is true when that status lists a modified tracked file or an untracked file `.gitignore` does not cover. Outside a checkout both are `None`. `run_provenance` adds the torch, transformers, and trl versions from `importlib.metadata` (`None` when not installed) and the device and dtype of the model's first parameter. `hf_source` records the model id, revision, and dtype, `model_is_local_dir`, and the dataset record. `TINY_SOURCE` is `{"kind": "tiny"}`.

Status: tested on CPU against a git repository built in `tmp_path`. Tests: `tests/test_provenance.py`.

## `src/rlpost/alignment/__init__.py`

Re-exports `rollout`. PPO is not in this package.

Status: untested as an import. The rollout pieces below are what the tests import directly.

## `src/rlpost/alignment/rollout.py`

`Rollout` is one trajectory. Per row after `RolloutGenerator`: `query_tokens` `[T_query]` long, `response_tokens` `[T_response]` long, `reward` a scalar (or `[1]` if a head squeezes that way), `logprobs_policy` `[T_response]`, `logprobs_reference` `[T_response]`. `T_response` is the real response, EOS included, padding omitted. The generator's forward sees a batch. The stored row does not. The batch tensors `logprobs_policy` and `logprobs_reference` are `[B, R]`, `R = max_response_length`, and include the pad columns after EOS.

`generate_rollout` returns a `RolloutBatch`. `rollouts` is that per-row view.

`RolloutBuffer` and `RolloutCollator` were removed in [S0.7c](../ROADMAP.md#s07c-hide-padding-from-the-models). Nothing called them. The collator zero-padded logits and returned no mask. A random replay is not the rollout whose advantages `train_step` holds fixed.

`RolloutGenerator` takes an `AlignmentConfig`. It has no `temperature` argument. `generate_rollout(query_tokens [B, prompt_width], prompt_lengths=None)` samples up to `max_response_length` tokens. `query_tokens` is already left-padded. The last column is the last real prompt token, which is what `logits[:, -1]` reads. `prompt_lengths` defaults to `prompt_width` on every row. Each step builds `padding_attention` from the real response length so far and passes that `attention_mask` and `position_ids` to the policy and the reference, then reads `logits[:, -1, :]`, shape `[B, V]`, and appends a token of shape `[B, 1]`. `_sample_token` divides by `AlignmentConfig.temperature`, read once at the start of the call. `RolloutBatch.temperature` stores that number. `train_step` raises when its config field differs. When `top_p < 1`, the draw drops tokens whose sorted cumulative probability is already above `top_p`, always keeping the top token. That filter is not applied to the stored log-probs. After the row is finished, the policy and the reference each run once on the padded sequence. The stored value is `gather_logprobs(logits / temperature)` sliced to the response window, shape `[B, R]`. That is the gather `train_step` repeats. A prefix logit and that packed gather are not bit-identical, so the prefix logit is not what is stored. `response_logprobs_to_old` places `[B, R]` into `[B, T-1]` starting at index `prompt_width - 1`. `prompt_width` must be at least 1. Columns before that window are 0. The gathered response mask drops them.

Each row stops when it samples `eos_token_id`. That token counts in `response_lengths` and in the mask. Later columns of that row are `pad_token_id`. A row with no EOS id, or that never samples it, runs to `max_response_length` and is truncated. `eos_token_id` comes from the argument, else `tokenizer.eos_token_id`, else `None` (never stop). `pad_token_id` comes from the argument, else the tokenizer, else `0`. Equal pad and EOS ids raise.

`RolloutBatch.input_ids` is `[B, prompt_width + max_response_length]`: `[pad | prompt | response | pad]`, `padding_side` `"mixed"`. `prompt_width` is `query_tokens.shape[1]`, not `max(prompt_lengths)`. `dones` is `[B, T]`, 1 only on the EOS token of a row that emitted one, and 0 everywhere on a truncated row, including its last token. `rewards` is `[B, T]`: the sequence score on the last real response token, and 0 elsewhere. `token_mask` is `response_token_mask(..., "mixed", prompt_width=prompt_width)`. The reward model runs once on the padded `input_ids`, with the same `padding_attention` as the sampler. The sequence score is the value at the last 1 of that mask. `missing_eos_penalty`, when set, is subtracted from rows that did not emit EOS, then `place_sequence_reward` writes the score. `None` skips the subtraction. `train_step` does not apply the penalty again. The generator also rejects a bool or a non-positive penalty. Stored tensors are on CPU.

`_decode_reward(reward_out, token_mask=None)`:

- `logits` `[B, 1]` are the sequence score.
- `logits` `[B, T]` or `[B, T, K]` are per-token scores. The sequence score is the value at the last real response token. `K` is averaged at that token only. Time is not averaged.
- `pooler_output` `[B, H]` has no time axis. The score is the mean over `H`.
- With `token_mask` `[B, T]`, the return is `[B, T]`: the score at the last 1, and 0 elsewhere. Right padding and the mixed layout both use that index. `train_step` then reads it at index `last - 1`.
- Without `token_mask`, the return is the score `[B]`. Per-token scores then use the last index, which is the last response token only when the row is not right-padded.

Status: generator, EOS stop, truncation, the penalty, the reward index, padding-invariant logits, and the stored `[B, R]` log-probs are tested on CPU. See [S0.9](../ROADMAP.md#s09-delete-the-orphaned-distributed-scaffolding) for the old CPU pin fix, [S0.7](../ROADMAP.md#s07-classic-rlhf-edge-case-tests) for the reward position, [S0.7b](../ROADMAP.md#s07b-eos-truncation-and-the-reference-gradient) for EOS and truncation, [S0.7c](../ROADMAP.md#s07c-hide-padding-from-the-models) for the attention mask, and [S0.11b](../ROADMAP.md#s011b-ppo-gathered-log-probs-and-run-ppo) for the gathered log-probs.

Tests: `tests/test_rollout.py` (6 tests, passing) and `tests/test_padding.py`.

## `src/rlpost/utils/telemetry.py`

`RankAwareTelemetry.log_event` appends a `TelemetryEvent` and logs one JSON line. `log_ppo_step`, `log_communication`, `log_checkpoint`, and `log_memory_usage` are thin wrappers. `log_communication` sets `throughput_gbps = (data_size_mb * 8) / (duration_ms / 1000) / 1000`. No test checks that conversion. Nothing in `tests/` or `scripts/` constructs `RankAwareTelemetry`.

`NCCLProfiler` and `DistributedMetricsCollector` were removed in [S0.9b](../ROADMAP.md#s09b-remove-unused-distributed-config-and-telemetry). Nothing called them. Stage 2 builds distribution from scratch.

Status: untested.

Tests: none.

## `src/rlpost/utils/__init__.py`

Re-exports `telemetry`.

Status: untested. `tests/test_rollout.py` imports `alignment.rollout` directly.

## `train.py`

Prints one line to stderr and exits 2. It does not import a model or `PPOTrainer`. The previous body only existed to call `DistributedPPOEngine`.

Status: not a trainer. See [S0.4](../ROADMAP.md#s04-code-ownership-pass) and [S0.11](../ROADMAP.md#s011-cli-actually-runs-sftrmdpoppo-end-to-end-on-a-tiny-model-on-cpu).

Tests: none.

## Code I cannot explain confidently

External history on the current files: Kyle (`insiderzzz0005@gmail.com`) wrote the first versions of `config.py`, `dataset.py`, `sft_engine.py`, `reward_engine.py`, `dpo_engine.py`, `ppo_engine.py`, `cli.py`, and the config and PPO tests. thitsarhmwe-commits wrote `tests/test_dpo_engine.py`. Later edits on those files are from the repo owner. I can walk the PPO and DPO formulas above. The items below are the parts I would not defend.

S0.4b removed four of these. `IgnorePaddingLabelCollator` set padding labels to -100. That collator was later deleted with the Hugging Face SFT path. `EarlyStoppingCallback` is gone. `DPOMetrics` has no explained-variance field. `tests/run_benchmark_comparison.py` is deleted.

From Kyle, resolved on 2026-11-11:

- `sft_engine.py` and `reward_engine.py` read `ModelConfig.lora_target_modules`. `dataset.py` reads `DatasetConfig.dataset_size`. Those fields were not declared. S0.11c declares and validates them. The LoRA list defaults to `["q_proj", "v_proj"]`. `dataset_size` is `None` or an int >= 1. On 2026-11-12 the LoRA loaders were deleted with the Hugging Face trainers. On 2026-11-19 the unread LoRA fields were removed. A later change re-adds LoRA only with code that applies it and a test that only adapter weights change. That re-add is not part of S0.11e-a, S0.11e-b, or S0.11e-c. On 2026-12-10 `dataset_size` was removed. `dataset.py` reads `slice_size` and `held_out_size`, not `dataset_size`.

From thitsarhmwe-commits:

- The DPO margin, beta, and empty stand-in failures were the S0.6 triage. S0.6b implemented them and those tests pass. S0.6d rewrote the two PPO loss tests so their inputs require grad, and those tests pass.

S0.9 deleted the process-group module, the communication hooks, the async checkpoint writer, and the multi-rank script. Those entries are gone with the files.

The rank-3 reward was the last open entry on this list. S0.7 settled it. The sequence score is the value at the last real response token, and that score is written on that token.
