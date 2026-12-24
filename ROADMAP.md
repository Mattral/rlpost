# ROADMAP

The single source of truth for work in this repo, maintained by the owner and a coding agent.
Every item records its status, notes (including bugs found and null results) and a change-log line.

**Status markers:**
- `[ ]` not started
- `[~]` in progress
- `[x]` done
- `[-]` dropped
- `[!]` blocked

**Who runs what:**
- **Agent** = CPU work on the i9 workstation.
- **Owner** = GPU runs on Colab L4 or Modal A100, plus final sign-off.

---

## Stage 0 — Make it true and make it owned (CPU only)

The exit criteria for Stage 0:
- Every claim in the README is supported by code or tests.
- The core math is parity-tested.
- The owner can explain every module.

### [x] S0.1 Repo hygiene
- Rename `gitignore` → `.gitignore`. Add `__pycache__/`, `*.pyc`, `*.egg-info/`, `.claude/`,
  `agent.md`, `CLAUDE.md`, `AGENTS.md`, `checkpoints/`, `wandb/`, `outputs/`.
- Remove committed `__pycache__/` and `src/rlhf_platform.egg-info/` from the index.
- Replace lowercase `roadmap.md` with this file.
- List these docs in the PR and propose delete or rewrite for each, then **ask the owner** before
  deleting: `docs/COMPLETION_SUMMARY.md`, `docs/PHASE_*.md`, `docs/RESEARCH_REPORT.md`,
  `results/benchmarks.md`.
- Notes:
  - Renamed `gitignore` to `.gitignore`. The ignore list covers bytecode, `*.egg-info/`,
    `.claude/`, `agent.md`, `CLAUDE.md`, `AGENTS.md`, `checkpoints/`, `wandb/`, `outputs/`,
    `.venv/`, tool caches, and `*:Zone.Identifier`.
  - Removed tracked `__pycache__/` and `src/rlhf_platform.egg-info/` from the index.
  - Replaced tracked `roadmap.md` with this file. `docs/core/ARCHITECTURE.md` now points here.
  - Docs were not deleted. Owner decision:
    - Propose delete: `docs/COMPLETION_SUMMARY.md`, `docs/PHASE_1_3_SUMMARY.md`,
      `docs/RESEARCH_REPORT.md`, `results/benchmarks.md`. They claim production-ready status,
      110+ tests, 100% type coverage, and a measured T4 run. None of that is backed by a
      result file or by the tests currently in `tests/`.
    - Propose rewrite into `docs/CODE_MAP.md` during S0.4, or delete: `docs/PHASE_1_CONFIG.md`,
      `docs/PHASE_2_PPO.md`, `docs/PHASE_3_CLI.md`, `docs/PHASE_4_BENCHMARKS.md`.
  - 2026-10-30, owner decision: delete all eight. They are deleted. `docs/CODE_MAP.md` will be
    written from the code in S0.4, not from those files. `ROADMAP.md` is a tracked file.
    `agent.md` is the only local instruction file, and it is gitignored.
  - Verification on this machine (CPU torch 2.15.0, Python 3.12): `ruff check` and
    `ruff format --check` already fail across the tree. There is no ruff config yet.
    `pytest` cannot collect `tests/test_topology.py` or `tests/test_rollout.py` because
    importing the package loads `comm_hooks.py`, which imports a name torch does not
    export (`ddp_comm_hook`). Of the 77 tests that do collect in config, DPO, and PPO,
    66 pass and 11 fail. Those failures were already in the code. Details are under
    S0.6 and S0.9. S0.1 does not change Python.

### [x] S0.2 README truth pass
- Fix the DPO description: it is reward-model-free, not reference-free.
- Replace hand-typed test counts and coverage badges with generated values, or remove them.
- Remove the telemetry JSON example (79 GB VRAM, 2,450 tok/s; never measured) and the
  8 / 512 / 10,000-GPU table. If kept at all, move them to `docs/design.md`, labelled
  "design target, not measured".
- Add a "Measured scope" section. Right now it should honestly read "unit-tested on CPU;
  no GPU benchmark yet".
- Notes:
  - README rewritten. DPO is described as using a frozen reference policy and not training
    a reward model. Test-count and coverage badges are gone. Measured scope states the
    2026-10-30 CPU result (77 collected tests in three modules, 66 passed, 11 failed;
    two modules do not collect) and points at `pytest --collect-only -q` to recount.
  - The telemetry JSON sample was deleted. It was a fabricated measurement, so it was
    not copied into `docs/design.md`. The 8 / 512 / 10,000-GPU table moved there and is
    labelled "design target, not measured".
  - README now also says what the CLI does: `train-sft` and `train-reward` call their
    trainers; `run-ppo` only writes a config; `run-dpo` exits 0 without calling
    `DPOTrainer`. CLI help strings still mention a T4 timing and "Phase 4". Those
    strings were left for a later code edit.
  - `pip install -e .` was not run. The measured-scope check used CPU torch 2.15 with
    `PYTHONPATH=src`.

### [x] S0.3 CI that tells the truth
- Remove jobs pointing at non-existent `tests/integration/` and `tests/benchmarks/`.
- Remove `|| true` from the CI steps.
- Make the default job: CPU torch, `ruff`, `pytest -q` (skipping `slow` and `gpu` markers).
- Pin versions.
- Notes:
  - Replaced `.github/workflows/ci_perf.yml` with `.github/workflows/ci.yml`. One job:
    Python 3.11, `requirements-cpu.txt` (torch 2.15.0+cpu and pinned pytest, ruff,
    pydantic, PyYAML, numpy, transformers, datasets, accelerate), `pip install -e . --no-deps`,
    then `ruff check`, `ruff format --check`, and `pytest -q -m "not slow and not gpu"`.
    No `|| true`. Integration, benchmark, bandit, mypy, and codecov jobs are gone.
  - `pyproject.toml` still pins the old training stack. CI does not install it.
  - Ruff is configured for E, F, and I, with E501 ignored because the formatter owns line length.
    `ruff check` and `ruff format --check` pass locally.
  - Pytest does not pass. After the import fix below, the same command collected 82 tests:
    69 passed, 13 failed. Two of those were later fixed as plain bugs (see S0.9). 11 remain.
    The job stays red. No xfail and no skip was added to hide them.
  - `comm_hooks.py` imported `ddp_comm_hook`, which torch 2.15 does not export, and nothing
    in the file used that name. The import was removed so the package imports and the two
    previously uncollected modules run. `telemetry.py` used `torch` without importing it.
    That import was added.
  - `tests/run_benchmark_comparison.py` still returns hardcoded throughput and VRAM figures
    (for example 1.9 steps/s and 3.5 GB) whether or not TRL imports. Pytest does not collect
    it (`python_files = test_*.py`). It is not a result.
  - 2026-10-30: the job never got past install. `numpy==2.5.4` requires Python >=3.12,
    and the workflow used 3.11. The workflow now uses 3.12, the same interpreter as the
    local 71 passed / 11 failed count. The 11 failures still fail the job. No xfail.

### [x] S0.4 Code ownership pass
- Merge `ppo_engine.py` and `alignment/ppo_engine.py` into one implementation. Delete dead code.
- Write `docs/CODE_MAP.md`: one paragraph per module covering what it does, its inputs and
  outputs with tensor shapes, and which tests cover it. The owner reads this before Stage 0.6.
- Flag any code from external contributors that the agent cannot explain clearly.
- Notes:
  - Owner: start this only after PRs 6, 7, and 8 are on main, and branch from main.
  - Choose the surviving PPO engine by correctness, including the `train_step` gather bug
    in `src/rlhf_platform/ppo_engine.py`, not by which file is longer. Document the choice
    in the PR. Write `docs/CODE_MAP.md` from the code, not from the deleted phase docs.
  - 2026-10-30: GitHub `main` is still the S0.1 merge (`764079a`, PR #6). PRs #7, #8, and #9
    are on the stack that ends at `fix/owner-decisions-docs-and-rollout` (`80d4aed`). This
    branch starts there. A branch from GitHub `main` would not contain the README, the CI
    job, or the 11 failures this item is not allowed to add to.
  - The survivor is `PPOTrainer` in `src/rlhf_platform/ppo_engine.py`. Deleted
    `alignment/ppo_engine.py` (`DistributedPPOEngine`) and `alignment/loss.py`. Only the
    deleted engine imported `loss.py`.
  - Why that file, not the longer one: `PPOTrainer` splits GAE, the clipped policy loss,
    the value loss, entropy, KL, the adaptive coefficient, and explained variance into
    methods the tests call, and those methods take per-action log-probs or rank-2 rewards
    and values. `DistributedPPOEngine.ppo_step` passed a full-vocabulary `log_softmax`
    (`[B, T, V]`) into a ratio that needs an action log-prob, discarded the reference
    forward, never called the reward model, left `collect_rollouts` empty, ignored the
    advantages it had just computed because `PPOLossFn` computed them again, called
    `optimizer.zero_grad()` at the start of every step, read critic values from `.logits`,
    set `old_values` to the detached current values so the value clip could not apply,
    and added `lambda * sum(values**2)` to the value loss. It also used
    `dist.ReduceOp.MEAN`, which torch 2.15 does not define. The `except` path returned
    the local metrics.
  - The gather stays in one place: `PPOTrainer.train_step`,
    `log_softmax(...).gather(1, input_ids.unsqueeze(-1))`. The line is unchanged.
    A comment above it names S0.6a. `input_ids` is `[B, T]`, so the index is `[B, T, 1]`.
    `DummyModel` logits are `[B, V]`. Causal-LM logits are `[B, T, V]`, and dimension 1
    is time, with no shift.
  - KL direction and the value loss were not edited. `compute_kl_divergence(policy_logits,
    ref_logits)` is the full-vocabulary KL(reference || policy). The value loss is
    `value_loss_coefficient * MSE`, with no clip. S0.6d and S0.6e own those.
  - Also removed, because nothing remaining called them: the old `train.py` loop (the
    file stays and exits 2; it does not call `PPOTrainer`); `sample_batch_to_device`,
    `RolloutDataset`, `AsyncRolloutPipeline`, `QuerySampler`, and `RolloutBuffer.is_full`;
    `PPOSample` and `async_load_dataset`; `create_default_topology` (actor and reference
    device lists overlapped, and `validate` would have rejected it; nothing called it);
    `log_config_to_wandb` and the `ppo_engine` `__main__` print. Docstrings that said
    production-grade, mixed precision, optional value clipping, a constructor
    `PPOTrainer(config)`, or reference-free DPO now match the code.
  - Left for S0.9: `distributed/comm_hooks.py`, `distributed/async_io.py`,
    `scripts/simulate_runtime.py`, and the unused `NCCLProfiler` and
    `DistributedMetricsCollector`. Config fields the tests construct stay, including
    `use_peft_lora`, `attn_implementation`, and `ppo_num_epochs`, even where no trainer
    reads them.
  - CPU pytest on this branch, `.venv`, torch 2.15.0+cpu, `PYTHONPATH=src`,
    `pytest -m "not slow and not gpu"`: 82 collected, 71 passed, 11 failed, in 18.72s.
    The 11 names are the ones already listed under S0.6. No other test failed.
    `.venv/bin/ruff check .` and `.venv/bin/ruff format --check .` pass.

### [x] S0.4b Remove fabricated and unexplainable code
- Depends on: S0.4.
- Branch: `refactor/S0.4b-remove-unexplainable`.
- Delete `tests/run_benchmark_comparison.py`. Its throughput and VRAM numbers are literals.
- Rename `LoRAMaskingCollator`. The body only sets padding labels to -100.
- Remove `EarlyStoppingCallback`. `SFTTrainer.train` passes `eval_dataset=None`, so
  `on_evaluate` never runs.
- Remove `DPOMetrics.explained_variance`. DPO has no value head, and the field is the
  constant `0.0`.
- Notes:
  - 2026-10-30 owner decision on the CODE_MAP list of code that cannot be explained.
    These four are this item. Undeclared config fields are S0.11c. The KL direction is
    S0.6e. The rank-3 reward average is S0.7. The distributed files are S0.9, re-scoped
    to deletion.
  - GitHub `main` is still `764079a` (PR #6). This branch starts at the stack tip
    `03f74a1` (merge of PR #10). A branch from GitHub `main` would not contain S0.4 or
    `docs/CODE_MAP.md`.
  - Done. `IgnorePaddingLabelCollator` sets padding labels to -100.
    `EarlyStoppingCallback` is deleted. `DPOMetrics` no longer has
    `explained_variance`. `tests/run_benchmark_comparison.py` is deleted. It was not
    collected by pytest, so the failure set did not shrink.
    2026-11-12: that collator was deleted with the Hugging Face SFT path.
  - `SFTTrainer.train` still sets `evaluation_strategy="steps"` and
    `load_best_model_at_end=True` with `eval_dataset=None`. No test calls `train`.
    S0.11c meets this when the command actually runs.
    2026-11-11: S0.11c sets `eval_strategy` and `load_best_model_at_end`
    only when an eval dataset is passed. transformers 5.22 rejects
    `evaluation_strategy`. The tiny command does not call `SFTTrainer.train`.
    2026-11-12: that Hugging Face train path was deleted, along with
    `sft_training_arguments` and `IgnorePaddingLabelCollator`.
    `run_sft_training` is the only SFT training code. The collator
    only masked padding, so prompt tokens were still trained.
  - CPU pytest on this branch, `.venv`, torch 2.15.0+cpu, `PYTHONPATH=src`,
    `pytest -m "not slow and not gpu"`: 82 collected, 71 passed, 11 failed. The 11
    names are the ones already listed under S0.6. No other test failed.
    `.venv/bin/ruff check .` and `.venv/bin/ruff format --check .` pass.

### [x] S0.5 Package rename `rlhf_platform` → `rlpost`
- Depends on: the owner renaming the GitHub repo first.
- Update imports, `pyproject.toml`, the CLI entry point and docs. Keep a note in the README
  pointing to the old repo name.
- Notes:
  - 2026-11-02: branched from `origin/main` `aabce4f` (merge of PR #15).
    Branch `refactor/S0.5-package-rename`.
  - `60abd6f` lengthens the alignment package docstring. The old one-line
    docstring was most of that file, so changing the identifier on that line
    alone fell under git's 50% rename threshold. The new sentence says the
    package re-exports the rollout buffer and the token sampler.
  - `2bf145a` is `git mv src/rlhf_platform src/rlpost` plus the identifier
    edits. Every moved file is a rename at similarity 75% or higher.
    `git log --follow` reaches the old path. There is no compatibility shim.
  - Imports, tests, `train.py`, and `pyproject.toml` use `rlpost`. The project
    name is `rlpost`. Package data and the coverage source use that name.
    There was no setuptools console-script entry point. The CLI is
    `python -m rlpost.cli`. The Typer app name is `rlpost`.
  - README, `docs/CODE_MAP.md`, `docs/core/ARCHITECTURE.md`,
    `docs/DEVELOPMENT.md`, and `scripts/README.md` use the new path.
    `docs/governance/contributing.md` and `.github/workflows/ci.yml` do not
    name the package, so they are unchanged. CI still installs with
    `pip install -e .`.
  - `TrainingConfig.default_config` and `configs/default.yaml` use run name
    `rlpost_default_run` and output dir `./outputs/rlpost_default_run`.
    W&B project strings that were the old distribution name are `rlpost` and
    `rlpost-toy`. The field default `rlhf_alignment_run` and the toy run
    `rlhf_toy_run` stay. They are run names, not the package id.
  - The README says the repository was formerly
    Improving-LLM-Models-with-RLHF-PPO-DPO. RLHF, PPO, and DPO stay where
    they name the methods.
  - `git grep -n "rlhf_platform"` matches only this file.
  - CPU pytest on this branch, `.venv`, torch 2.15.0+cpu, `PYTHONPATH=src`,
    `pytest -q -m "not slow and not gpu"`: 79 collected, 68 passed, 11 failed.
    The 11 names are the ones already listed under S0.6. No other test failed.
    `.venv/bin/ruff check .` and `.venv/bin/ruff format --check .` pass.
  - Fresh venv, `pip install -e .`: the `rlpost` wheel built, then the install
    failed building `tokenizers==0.13.3`. rustc rejected a `&T` to `&mut T`
    cast in that pin. The pin was already in `pyproject.toml`. A second fresh
    venv, `pip install -e . --no-deps`, installed `rlpost` 0.1.0.
    `python -c "import rlpost"` loaded `src/rlpost/__init__.py`.

### [x] S0.5b One dependency truth
- Depends on: S0.5.
- `[project.dependencies]` lists only packages the code imports, with lower bounds the
  CPU lock satisfies. `pydantic` is declared. Packages nothing imports are not required.
- `[test]` pins pytest, ruff, and TRL. `[lora]` is peft. The three freeze files are
  deleted. CI installs `.[test]` under `requirements-cpu.txt`.
- Notes:
  - 2026-11-02: branched from `origin/main` `5f8b6e1` (merge of PR #16).
    Branch `chore/S0.5b-dependency-truth`.
  - Direct imports: torch, transformers, datasets, pydantic, PyYAML, typer, rich.
    peft is imported by `sft_engine.py` and `reward_engine.py`, so it is the `[lora]`
    extra (`peft>=0.17`). wandb is imported inside `try` / `except ImportError` and
    stays optional. numpy, accelerate, bitsandbytes, triton, safetensors, tensorboard,
    and tokenizers are not imported. `BitsAndBytesConfig` comes from transformers.
  - `[dev]`, `[eval]`, and `[docs]` named tools nothing in the tree imports. They are
    removed so the extras are not a second dependency list.
  - `[test]` pins `pytest==9.2.0`, `ruff==0.17.3`, and `trl==1.17.1`. TRL 1.17.1
    requires Python >=3.11, `transformers>=4.56.2` (no upper bound; 5.22.0 satisfies
    it), `torch>=2.6.0`, `datasets>=4.7.0`, `accelerate>=1.11.0`, and `numpy>=1.26`.
    The CPU lock already has transformers 5.22.0, torch 2.15.0+cpu, datasets 5.1.0,
    and accelerate 1.15.0.
  - `requirements.txt`, `requirements-fine-tune.txt`, and `requirements-reward.txt`
    are deleted. The S0.9c note that names them stays as history.
  - numpy stays pinned only in `requirements-cpu.txt` (`numpy==2.5.4`, Python >=3.12).
    That pin is why the CI job stays on 3.12. An unconstrained `pip install -e ".[test]"`
    does not force it, so Python 3.11 can resolve.
  - Fresh venvs, `pip install -e ".[test]"` (no constraints file):
    Python 3.11.18 resolved trl 1.17.1, transformers 5.22.1, torch 2.15.0+cu132,
    datasets 5.1.0, numpy 2.4.6. Python 3.12.3 resolved trl 1.17.1,
    transformers 5.22.1, torch 2.15.0+cu132, datasets 5.1.0, numpy 2.5.4.
    `python -c "import rlpost, trl"` loaded `src/rlpost/__init__.py` on both.
    Ruff check and ruff format check pass on both. Pytest collects 79
    (37 + 17 + 22 + 3), 68 passed, 11 failed. The 11 names are the ones
    already listed under S0.6.
  - The same install under `requirements-cpu.txt` and the CPU torch index, on
    Python 3.12.3, resolved trl 1.17.1, transformers 5.22.0, torch 2.15.0+cpu.
    Ruff passes. Pytest is the same 79 / 68 / 11.
  - `python -c "import rlpost.cli"` in the test extra raises
    `ModuleNotFoundError: peft`. The CLI imports the trainers at import time.
    That coupling is recorded under S0.11c. It is not changed here.
    2026-11-19: nothing imports peft. The `[lora]` extra is removed.
    The CLI does not import those trainers.
  - typer and rich are required because `cli.py` imports them. They are not
    pinned in the CPU lock. The 3.12 CPU install resolved typer 0.27.3 and
    rich 15.0.0.
  - Project URLs are `https://github.com/Mattral/rlpost`, the repository URL
    with `.git`, and the issues URL. The Documentation URL is removed. There
    is no readthedocs site.
  - `pip download torch==2.15.0 --index-url https://download.pytorch.org/whl/cu126 --no-deps`
    finds no file. The index lists cu126 wheels from 2.6.0 through 2.14.1.
    The newest stable wheel is `torch==2.14.1` (cp311 and cp312 manylinux
    wheels answer HTTP 200). The package floor stays `torch>=2.15`. Tests
    were not re-run on 2.14.1. `docs/DEVELOPMENT.md` names that Pascal install.

### S0.6 Numerical parity tests (core correctness)
For each check below, compare against TRL (pinned version) or a closed-form computation,
on a tiny model on CPU, with an explicit tolerance. Split into S0.6a–f. A bug found
here is a result. S0.6f is optional and does not change the order of S0.6b–e.

### [x] S0.6a Per-token logprob gather
- Depends on: S0.5b.
- One `gather_logprobs` in `src/rlpost/ops.py`. Logits `[B, T, V]` in, log-probs
  `[B, T-1]` out. Position `t` scores token `t+1`. Masking stays outside the gather.
- PPO `train_step` and DPO `compute_log_probs` both call it. CPU parity against a
  hand-written `log_softmax` + `gather` and against TRL 1.17.1.
- Notes:
  - 2026-11-04: branch `test/S0.6a-logprob-gather` from `origin/main` `4ca23f4`
    (merge of PR #17).
  - TRL 1.17.1 helper is `trl.trainer.utils.selective_log_softmax`. It is not
    exported from `trl.__init__`. It gathers `log_softmax(logits)` at `index`
    and does not shift. The parity call passes `logits[:, :-1]` and
    `input_ids[:, 1:]`. `DPOTrainer` in that release does not call the helper.
    It reads `outputs.log_probs` from `fused_lm_head=True` and shifts the
    completion mask with `completion_mask[..., 1:]`.
  - fp32 absolute tolerance is `1e-6` against the hand-written reference and
    against `selective_log_softmax`. bf16 absolute tolerance is `2e-2` against
    the fp32 gather. On this CPU, torch 2.15, the tiny Llama, the max absolute
    gap was 0.0173.
  - The two `test_train_step_*` tests now build a 2-layer Llama (hidden 32,
    vocab 128) and pass. The other nine failures listed below are unchanged.
  - Pytest on this branch: 85 collected, 76 passed, 9 failed. Ruff check and
    ruff format check pass.

### [x] S0.6b DPO loss, rewards, and margins
- Depends on: S0.6a.
- DPO loss, chosen/rejected rewards and margins vs TRL's DPO loss on identical inputs.
- Notes:
  - 2026-10-30 judgments on the 11 failures still red after the rollout fixes. Neither side
    was edited to make the other pass.
  - 2026-10-30 owner triage, accepted and still to be confirmed by the S0.6b parity test
    against TRL. Do not implement these before that test:
    1. `test_margin_computation`: per TRL, implicit reward =
       `beta * (logp_policy - logp_ref)` per response, and
       `margin = chosen_reward - rejected_reward`. The margin includes the reference and
       is scaled by beta. The test uses the policy gap only (1.5 on its fixture). The code
       subtracts the reference gap but does not multiply by beta (0.4 on that fixture).
       Both are wrong. Fix both in S0.6b.
    2. `test_metrics_batch_aggregation`: accuracy is `chosen_reward > rejected_reward`
       after the reference adjustment. The code's 0.75 is the right convention. The test
       is wrong. It expects 1.0 from the policy scores alone.
    3. `dpo_beta`: add it as an explicit field on `AlignmentConfig`, with validation.
       Remove the silent `getattr(..., "dpo_beta", 0.1)` fallback in `DPOTrainer`.
       Do not reuse `kl_coefficient`. That coefficient belongs to PPO.
  - `test_beta_affects_loss`: on this fixture `policy_diff - ref_diff` is 0, so every beta
    gives `-logsigmoid(0)`. The fixture has no preference margin over the reference.
    Not changed. S0.6b covers the beta scaling.
  - Six test-side failures, not to be edited before S0.6 / S0.7. Rewrite them there with
    a tiny real `nn.Module` or a tiny random-init causal LM, not mocks:
    `test_init_creates_trainer`, `test_reference_model_frozen`, and
    `test_config_integration` (empty `parameters()` mocks);
    `test_policy_loss_computation` and `test_value_loss_computation` (`torch.randn`
    inputs that do not require grad);
    `test_train_step_updates_weights` and `test_train_step_returns_metrics`
    (`DummyModel` mean-pools the sequence to `[batch, vocab]`). The `train_step` gather
    was the S0.6a bug. S0.6a replaced it with `gather_logprobs` and rewrote those two
    tests. The other four test-side failures in this list are still open.
  - S0.6e: the current penalty is full-vocabulary KL(ref || policy); the expected target
    is KL(policy || ref) on sampled tokens with a named estimator.
  - S0.5b pins the parity target at `trl==1.17.1`. That release requires
    `transformers>=4.56.2` (no upper bound; transformers 5.22.0 satisfies it),
    `torch>=2.6.0`, `datasets>=4.7.0`, and `accelerate>=1.11.0`. Parity in S0.6a
    was measured against `selective_log_softmax` from that pin.
  - 2026-11-04: branch `test/S0.6b-dpo-loss` from `origin/main` `e96cb46`
    (merge of PR #19). Code commit `9cb030b`.
  - TRL 1.17.1 has no free function for the DPO loss. The sigmoid loss is
    `DPOTrainer._compute_loss` with `loss_types == ["sigmoid"]`.
    `DPOTrainer.__init__` builds a Hugging Face `Trainer` and a tokenizer,
    and with no reference model it loads one from `config._name_or_path`.
    The parity test does not call `__init__`. It builds the instance with
    `__new__`, sets the attributes `_compute_loss` reads, and calls that
    method on the same tiny Llama and the same token batch.
  - The sigmoid branch does not read `label_smoothing`. Smoothing is applied
    on the robust, exo_pair, and aot losses. Parity sets `label_smoothing`
    to 0, `f_divergence_type` to `reverse_kl`, and `ld_alpha` to `None`.
    The score is then the log-ratio, and the loss is
    `-logsigmoid(beta * (chosen_logratio - rejected_logratio)).mean()`.
  - Sequence log-probabilities are a sum, not a mean. `add_fused_lm_head`
    writes 0 where the label is -100. Labels are `input_ids` with
    `completion_mask == 0` set to -100, then shifted one position, so prompt
    tokens and padding add nothing. `_compute_loss` sums that row.
    `compute_log_probs` multiplies `gather_logprobs` by
    `completion_mask[:, 1:]` and sums. A test fails if the attention mask
    is used instead: that mask still includes the prompt.
  - On CPU, torch 2.15, the tiny Llama (2 layers, hidden 32, vocab 128),
    seeds 0 through 5: the largest |loss - TRL loss| was 1.8e-7. The largest
    gap on the batch mean of the completion-token sums (TRL logs this as
    `logps/chosen` and `logps/rejected`) was 1.907e-6, one float32 ulp near
    magnitude 22. Loss, margin, and reward absolute tolerance is 1e-6.
    The tolerance on those logged means is 1e-5.
  - The old margin fixture is 0.04: beta 0.1 times the 0.4
    reference-adjusted gap. The policy-only gap on that fixture was 1.5.
    Accuracy on the aggregation fixture stays 0.75. Row 0 is a tie after
    the reference adjustment, and the comparison is strict `>`.
  - The old beta fixture had `policy_diff - ref_diff == 0`, so every beta
    returned `-logsigmoid(0)`. The replacement has unscaled margin 1.
    A larger beta then makes `-logsigmoid(beta)` smaller.
  - `AlignmentConfig.dpo_beta` is a field, default 0.1, validated `> 0`.
    `DPOTrainer` reads `config.alignment.dpo_beta`. The `getattr` fallback
    is gone. `kl_coefficient` is unchanged and is still the PPO coefficient.
  - `test_init_creates_trainer`, `test_reference_model_frozen`, and
    `test_config_integration` now build the tiny Llama. The reference
    parameters do not require grad and are not in the optimizer. A backward
    through the policy log-probs leaves the reference grads as `None`.
  - `compute_log_probs` had `@torch.no_grad`. That also blocked policy
    gradients. The decorator is gone. `train_step` still wraps the
    reference call in `torch.no_grad`.
  - Pytest on this branch: 91 collected, 89 passed, 2 failed, 16.10s.
    The two failures are `test_policy_loss_computation` and
    `test_value_loss_computation` (S0.6d). Ruff check and ruff format
    check pass.
  - 2026-11-04 follow-up, same branch, test commit `c301a03` on top of
    `9cb030b`. The parity test
    is parametrized over seeds 0 through 5. The policy is
    `tiny_causal_lm(seed)`, the reference is `tiny_causal_lm(seed + 10)`,
    and the token batch uses that seed. Each seed runs a matched-mask
    batch and a batch whose chosen and rejected rows differ in completion
    length and in padding. Chosen completions are lengths 4 and 2 with
    prompt length 2. Rejected completions are lengths 3 and 5 with prompt
    length 3. The four masks are separate arguments to
    `compute_log_probs`, and TRL receives them concatenated per side.
    Reusing the chosen mask for the rejected side moves the loss by about
    2e-3 on seed 0 of that batch.
  - On that grid, CPU, torch 2.15, the same tiny Llama: the largest
    |loss - TRL loss| was 2.384e-7. The largest margin gap was 5.700e-7.
    The largest reward-mean gap was 5.737e-7. The accuracy gap was 0.
    The logged sum-mean gap stayed 1.907e-6. Tolerances are unchanged:
    1e-6 on the loss, the margin, and the rewards, and 1e-5 on the logged
    means.
  - Gradient parity builds a second policy and a second reference from
    the same seeds, so the starting weights match. Both losses are
    backwarded. The optimizer is not stepped. Every policy parameter has
    a gradient on both copies. Absolute tolerance is 1e-6. The largest
    |rlpost grad - TRL grad| was 9.686e-8. Both reference copies are
    frozen, and every reference grad stays None. The mock
    `test_gradients_not_through_reference` is deleted.
    `test_reference_model_frozen` still checks the freeze.
  - Pytest after that follow-up: 113 collected, 111 passed, 2 failed,
    16.86s. The two failures are the same S0.6d PPO loss tests. Ruff
    check and ruff format check pass.

### [x] S0.6c GAE advantages and returns
- Depends on: S0.6a.
- GAE advantages and returns vs a hand-computed small example.
- Notes:
  - 2026-11-04: branch `test/S0.6c-gae` from `origin/main` `8704671`
    (merge of PR #20). Code commit `3f875cf`.
  - TRL 1.17.1 has no PPO trainer and no GAE helper. A scan of the
    installed package's `.py` files found none of `generalized advantage`,
    `compute_gae`, `lastgaelam`, or `gae_lambda`. `trl.trainer` exports
    DPO, GRPO, RLOO, KTO, SFT, reward, and distillation. GRPO's advantage
    is `reward - group mean` (optional divide by the group std). RLOO's
    is leave-one-out. Neither is the delta recursion. There is no TRL
    parity test. The reference is `backward_gae` in `tests/test_gae.py`,
    plus the literal T=4 values in that file. `tests/test_gae.py` repeats
    the scan and fails if one of those strings appears.
  - Time is axis 1 of `[B, T]`. The backward pass starts at `t = T - 1`.
    The advantage after the last index is 0. S0.7 depends on this layout.
  - A token-level reward sits on the token it scores. `rewards[:, t]`,
    `values[:, t]`, and `dones[:, t]` belong to `input_ids[:, t]`.
    `next_values[:, t]` is `V_{t+1}`. The caller supplies it. It is not
    read from `values[:, t+1]`. For a token sequence,
    `next_values[:, t]` should be `values[:, t+1]` when `t < T - 1`, and
    `next_values[:, T - 1]` is the bootstrap after the last token.
  - `gather_logprobs` index `t` is the log-prob of token `t + 1`.
    `train_step` multiplies that by `advantages[:, 1:]`. The weight on
    the action "emit token t" is `advantages[:, t]`, for `t >= 1`. A
    reward written at index `t` enters the policy term for that same
    token, through the logit at `t - 1`. Token 0 is not an action in
    that gather.
  - `mask[:, t] == 0` is padding, not a timestep. That position's
    advantage and return are 0. Its reward and value do not enter any
    other position's delta, and its advantage does not enter the backup.
    The real token before a pad does not bootstrap from the pad's value.
    `done` is separate: `done_t == 1` stops the backup after a real
    token even when the next index is real. On real tokens,
    `returns = advantages + values`. The parameter is spelled `lam`
    because `lambda` is a Python keyword.
  - The T=4 example uses gamma 0.5, lambda 0.5, rewards `[1, 2, 3, 4]`,
    values `[0.5, 1, 0.5, 0]`, next values `[1, 0.5, 0, 0]`, dones 0.
    Advantages are `[1.53125, 2.125, 3.5, 4]`. Absolute tolerance is
    1e-6. Those values are dyadic and match to the bit in float32.
    Done at t=1 gives `[1.25, 1, 3.5, 4]`. Lambda 0 gives the deltas
    `[1, 1.25, 2.5, 4]`. Lambda 1 gives the discounted return minus V,
    `[2.75, 3.5, 4.5, 4]`. Gamma 1 with lambda 0.5 gives
    `[3.375, 3.75, 4.5, 4]`.
  - A right-pad suffix whose value is 80, with dones left at 0, leaves
    the real prefix on those same advantages. An internal pad splits
    the backup: the token before the pad does not see the pad's value
    or the token after it. Without the mask, that suffix moves the last
    real advantage from 4 to 60.25.
  - `train_step` still calls `compute` without a mask, and it still
    normalises advantages over the whole `[B, T]` tensor. Both stay in
    S0.7. The rollout reward is still one score per sequence.
    `RolloutCollator` stacks `rewards` of shape `[B]`. Nothing here
    scatters that score onto a token index.
  - Pytest on this branch, `.venv`, torch 2.15.0+cpu: 121 collected,
    119 passed, 2 failed, 16.27s. The two failures are
    `test_policy_loss_computation` and `test_value_loss_computation`
    (S0.6d). Ruff check and ruff format check pass.

### [x] S0.6d PPO clipped policy loss and value loss
- Depends on: S0.6a.
- PPO clipped policy loss, value loss (clipped) and entropy vs a reference implementation.
- `test_policy_loss_computation` and `test_value_loss_computation` take inputs that
  require grad. Gradients reach `logp_new` and `V` only.
- Notes:
  - 2026-11-04: branch `test/S0.6d-ppo-loss` from `origin/main` `a3cc67a`
    (merge of PR #22). Code commit `0107a29`. Follow-up `a1bb38e`
    puts the one-half on both value modes and adds the non-binding
    ratio test.
  - The recovered stash clipped the value loss with `ppo_epsilon` and no
    one-half, and its grad tests checked a `Linear` weight. That draft is
    not what landed. `value_clip` is an `AlignmentConfig` field, default
    `None`, and `>= 0` when set. Both modes use the same one-half:
    `value_loss_coefficient * mean(0.5 * squared error)`. `None` uses
    `(V - R)^2`. A set radius `c` uses
    `V_clip = V_old + clip(V - V_old, -c, c)` and the max of the two
    squares. `c = 1e9` matches the unset loss on the hand sample.
    `c` is not `ppo_epsilon`. `train_step` passes batch `values` as
    `V_old` and uses them only when `value_clip` is set.
  - The policy loss was already
    `-mean(min(r * A, clip(r, 1-eps, 1+eps) * A))` with
    `r = exp(logp_new - logp_old)` and `eps = ppo_epsilon`. `logp_old`
    and `A` are detached. The closed form in `tests/test_ppo_loss.py`
    uses eps 0.25. Ratios 1.5 and 0.5 bind when the clipped product is
    the smaller one (`A > 0` on the high ratio, `A < 0` on the low
    ratio). That loss is -0.125. The same ratios with the signs
    swapped do not bind: `1.5 * (-1) = -1.5` and `0.5 * 1 = 0.5` are
    the min terms, and the loss is 0.5. Always using the clipped ratio
    on that input gives 0.25, and the test requires those two losses
    to differ. Absolute tolerance is 1e-6.
  - Entropy is the mean of the per-row Shannon entropy. The per-row value
    matches `trl.trainer.utils.entropy_from_logits` in TRL 1.17.1
    (`trainer/utils.py`). A uniform row is `log(n)`. A distribution
    `[0.75, 0.25]` matches `-(p log p).sum()`. TRL 1.17.1 has no PPO
    trainer and no value-loss helper. A scan of the installed package
    found none of `cliprange_value`, `vf_loss`, or `class PPOTrainer`.
  - The loss functions do not take a mask. `train_step` still calls GAE
    and the losses without one, and it still normalises advantages over
    the whole tensor. Both stay in S0.7.
  - Pytest on this branch, `.venv`, torch 2.15.0+cpu: 132 passed, 19.34s.
    Ruff check and ruff format check pass.

### [x] S0.6e KL estimator
- Depends on: S0.6a.
- Name the estimator (k1/k2/k3) and test it. The penalty was full-vocabulary
  KL(reference || policy).
- Notes:
  - 2026-11-04: branch `test/S0.6e-kl-estimator` from `origin/main` `3532c95`
    (merge of PR #23). Code commit `3f0319f` added the sampled-token
    estimators and defaulted `kl_estimator` to `k3`, because that value is
    unbiased for KL(policy || reference) and >= 0. The loss holds the
    sampled token fixed, so the gradient of that default is the reverse KL.
    Code commit `d4bd358` changes the loss default to `k2`.
  - `AlignmentConfig.kl_estimator` is `k1`, `k2`, or `k3`, validated.
    Default is `k2`. `lr = log p_ref - log p_policy` at the sampled tokens.
    `k1 = -lr`. `k2 = 0.5 * lr^2`. `k3 = exp(lr) - 1 - lr`.
    `per_token_kl` detaches `log p_ref`. The sampled index is held fixed,
    so the backward does not go through which token was drawn. The value
    and the gradient can name different KLs.
  - Value, under samples from the policy. `k1` is unbiased for
    KL(policy || reference), and a token can be negative. `k2` is always
    >= 0 and biased for that KL. It is the quadratic term of the expansion
    of `k3`. `k3` is unbiased for KL(policy || reference) and >= 0 at every
    token:
    `E_{a ~ policy}[q(a) / p(a) - 1 - log(q(a) / p(a))] = KL(policy || reference)`.
    `f(x) = exp(x) - 1 - x` is convex, `f(0) = 0`, and `f'(0) = 0`, so the
    minimum is 0.
  - Gradient of the mean, same samples, token index held fixed, with
    respect to the policy logits. `k1`: the expected gradient is 0, so it
    does nothing as a loss term. `k2`: the expected gradient equals the
    gradient of KL(policy || reference). `k3`: the expected gradient equals
    the gradient of KL(reference || policy), the reverse direction. That is
    what GRPO differentiates.
  - The loss default is `k2`, because the loss is meant to follow
    KL(policy || reference). `k3` stays a legal config value. `k1` raises
    inside `compute_kl_divergence`. `per_token_kl(..., "k1")` still returns
    the value. That value belongs in the reward, as reward minus beta * k1
    (InstructGPT). This trainer does not implement that reward. Chosen
    policy: raise when `k1` is the loss term.
  - The old penalty was the full-vocabulary mean of
    `sum_a p_ref(a) (log p_ref(a) - log p_policy(a))`, which is
    KL(reference || policy). `train_step` gathers both models with
    `gather_logprobs` and averages the estimator on those tokens, shape
    `[B, T-1]`. `compute_kl_divergence` accepts a mask (`1` keeps a token,
    `0` drops it, all zeros return 0). `train_step` does not pass one.
    Prompt and padding tokens in that window stay in the mean. That stays
    in S0.7.
  - Value Monte Carlo. Closed form is `sum_a p(a) (log p(a) - log q(a))`
    on `p = (0.8, 0.1, 0.1)` and `q = (0.2, 0.2, 0.6)`. KL(p || q) is
    0.86054 and KL(q || p) is 0.93643, a gap of 0.07588. Draws 1,000,000
    tokens from `p`, seed 0. Absolute tolerance is `1e-2`. On that draw
    the k1 mean missed KL(p || q) by 0.00123 and the k3 mean missed it by
    0.00116. Swapping the two arguments misses KL(p || q). The k2 mean on
    the same draw was 0.95292 against KL 0.86054, a gap of 0.09238, outside
    that tolerance.
  - Gradient Monte Carlo. Policy logits `(1.0, 0.0, -0.5, 0.2)`, reference
    logits `(-0.4, 0.8, 0.3, -0.2)`, float64. The policy logits require
    grad. Analytic gradients are
    `grad_z KL(p || q) = p * (log(p/q) - KL(p || q))` and
    `grad_z KL(q || p) = p - q`. Autograd of the closed form matches those
    formulas at absolute tolerance `1e-12`. On these logits KL(p || q) is
    0.45165 and KL(q || p) is 0.40569. The two analytic gradients differ by
    a max absolute gap of 0.08995, so tolerance `1e-2` cannot accept the
    wrong direction. Draws 1,000,000 indices from softmax(policy logits),
    seed 0. On that draw the max absolute error was 0.000383 for k1 against
    0, 0.000259 for k2 against grad KL(p || q), and 0.000270 for k3 against
    grad KL(q || p). k2 is outside that tolerance of the reverse gradient,
    and k3 is outside it of the forward gradient.
  - TRL 1.17.1 `GRPOTrainer._compute_loss` (`trainer/grpo_trainer.py`) does
    compute a per-token KL. The assignment is
    `exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1`,
    which is k3. There is no k1/k2 switch. On identical log-probabilities,
    float64 and float32, `per_token_kl(..., "k3")` matches that expression
    bit for bit. Differentiating that term with the token held fixed applies
    the reverse-KL gradient. `GRPOConfig.use_bias_correction_kl` defaults to
    True and then multiplies by the importance ratio `coef_1`. That product
    is not k3, and this estimator does not apply it. RLOO in the same release
    uses `old_per_token_logps - ref_per_token_logps`, which is k1, as a
    reward-side penalty. Its comment calls that the first-order log ratio
    and contrasts it with GRPO's Schulman approximation. RLOO is not the
    parity target. The loss rejects k1.
  - Pytest on this branch, `.venv`, torch 2.15.0+cpu: 142 passed, 17.93s.
    Ruff check and ruff format check pass.

### [ ] S0.6f fp32 logsumexp gather (optional, before Stage 1)
- Depends on: S0.6a. Optional. It does not block S0.6b–e or S0.7. Land it before
  Stage 1.
- Inside `gather_logprobs`, upcast the shifted logits to fp32 and return
  `gathered_logit - logsumexp` over the vocabulary. Do not materialize the
  `[B, T-1, V]` log-probability tensor.
- Re-measure the bf16 tolerance against the fp32 gather, and record the peak
  memory difference on the tiny model (2 layers, hidden 32, vocab 128).
- Notes:
  - 2026-11-04, recorded only, from main `2200c69` (merge of PR #18). No code
    change. `gather_logprobs` still calls `F.log_softmax` on the shifted logits
    and gathers, which builds a `[B, T-1, V]` tensor. The S0.6a bf16 absolute
    tolerance is `2e-2`. On CPU, torch 2.15, that Llama, the max absolute gap
    was 0.0173. That figure stays the S0.6a result. S0.6f records a new bf16
    tolerance for the logsumexp gather, and the peak-memory difference against
    this gather. Those two numbers are not measured yet.
  - 2026-12-23. The implementation is S1.2c-1. This item stays open. Not started.
  - 2026-12-24. S1.2c-1 is closed. The logsumexp change was reverted. `gather_logprobs` still calls `F.log_softmax`. The peak is in `benchmarks/results/s1.2c1-memory.json`. The vocab-128 peak and a new bf16 tolerance named in this item were not measured.

### [x] S0.7 Classic RLHF edge-case tests
Cover:
- prompt-token masking in the loss
- logprob gather off-by-one
- padding side
- EOS and truncation
- reward position
- reference model gradients
- tokens the KL is computed over
- advantage normalisation with padding
- Notes:
  - `RolloutGenerator._decode_reward` averages a rank-3 tensor; the reward position test
    must settle what it should be.
  - The causal logprob shift is tested in S0.6a. This item still owns prompt-token
    masking, padding in the loss, EOS, reward position, reference gradients, which
    tokens the KL uses, and advantage normalisation over padding.
  - 2026-11-04, on main `2200c69`. `PPOTrainer.train_step` applies no mask.
    `ppo_engine.py` reads no attention mask, response mask, or prompt length.
    The policy loss is the mean of the clipped surrogate over every scored
    token, shape `[B, T-1]`. Entropy and the KL term are means over the full
    logits `[B, T, V]`. Prompt tokens and padding tokens are inside the policy
    loss, the entropy, and the KL.
  - The target is response-token-only masking. Write the tests so they require
    that mask and fail on the behavior above. Do not change `train_step` before
    those tests exist. DPO `compute_log_probs` already multiplies by
    `attention_mask[:, 1:]` and still averages prompt tokens; that prompt mask
    stays in this item.
  - 2026-11-04, S0.6b, code commit `9cb030b`. The sentence above describes
    main before that commit. DPO `compute_log_probs` now sums
    `completion_mask[:, 1:]`. Prompt tokens are outside that sum.
    `DPOTrainer._tokenize_for_loss` assumes right padding: the prompt ids
    are a prefix of `prompt + response`. The PPO `train_step` mask is still
    this item.
  - 2026-11-04, S0.6c, code commit `3f875cf`. Time is axis 1 of `[B, T]`.
    A token-level reward at index `t` is `r_t` for `input_ids[:, t]`.
    The policy ratio uses `advantages[:, 1:]`, so that reward weights
    the log-prob of token `t`, gathered from logits at `t - 1`.
    `compute` can take a padding mask. `train_step` does not pass one,
    and it still normalises advantages over every position, including
    pads. Those two stay in this item. The closed form is under S0.6c.
  - 2026-11-04, S0.6e, code commit `3f0319f`. The sentences above that
    call the KL term a mean over the full logits `[B, T, V]` describe
    main before this commit. `train_step` now averages the configured
    per-token estimator on `gather_logprobs` of the policy and the
    reference, shape `[B, T-1]`. It still passes no mask, so prompt and
    padding tokens in that window stay inside the KL mean. Entropy is
    still the mean over the full logits. Which tokens the KL uses, and
    the advantage normalisation over padding, stay in this item.
  - 2026-11-06, S0.6e, code commit `d4bd358`. The loss default is `k2`.
    `compute_kl_divergence` raises when `kl_estimator` is `k1`. `train_step`
    still passes no mask. Prompt and padding tokens in the gathered window
    stay inside the KL mean for `k2` and `k3`.
  - 2026-11-06: branch `test/S0.7-response-mask` from `origin/main`
    `625dc58` (merge of PR #24, S0.6e). Code commit `28dcdfb`.
    Docs commit `8b3afc3`. Opened as PR #25.
  - One mask per batch. `response_token_mask` in `src/rlpost/ops.py`
    reads `prompt_lengths` and `response_lengths`. It does not read an
    attention mask. An attention mask is 1 on the prompt, and that would
    keep prompt tokens in the loss.
  - Right padding lays a row out as `[prompt | response | pad ...]`.
    Left padding lays it out as `[pad ... | prompt | response]`. The
    response is contiguous. On the right it starts at `prompt_lengths`.
    On the left it is a suffix of length `response_lengths`.
  - `token_mask` is float 0/1, shape `[B, T]`. Index `t` is 1 when
    `input_ids[:, t]` is a generated response token. GAE and the value
    loss use it. A 0 is not a timestep, same rule as the S0.6c padding
    mask, now also on prompt tokens.
  - `gathered_mask` is float 0/1, shape `[B, T-1]`. It equals
    `token_mask[:, 1:]`. Index `t` is 1 when token `t+1` is a response
    token. That is the `gather_logprobs` alignment: logits at `t` score
    token `t+1`. Policy loss, entropy, and the KL use this mask.
    Entropy is the masked mean of the per-row Shannon entropy on
    `logits[:, :-1]`, the rows that score a token inside the sequence.
    Token 0 is not an action in the gather, so it has no column.
  - `train_step` builds the pair once and passes it through. Every
    reduction is `sum(x * mask) / sum(mask)`. An all-zero mask returns
    0. Advantage normalisation uses that mean and the square root of
    the masked mean of squared deviations, so the divisor is
    `sum(mask)` and not `sum(mask) - 1`. Whitening divides by
    `std + 1e-8`. Positions outside the mask stay 0.
    `advantage_mean` is the masked mean before whitening. `gae_mean`
    is the masked mean after it. `reward_mean` is the masked mean of
    the token rewards.
  - gamma 0 and values 0 make the advantage equal the reward. Two
    scores of 4 on 5 response tokens give `advantage_mean` 1.6. The
    mean over the full `[2, 6]` tensor is 2/3. The test requires 1.6,
    so prompt zeros and pad zeros are not in the denominator.
  - Changing prompt ids, padding ids, or the rewards, values, next
    values, value predictions, and logits that sit on prompt and
    padding does not change policy loss, value loss, entropy, the KL,
    `advantage_mean`, `gae_mean`, or `reward_mean`. Changing one
    response-scoring logit moves the KL, the policy loss, and the
    entropy. Adding to the reward on the last response token moves
    `advantage_mean`. Left and right padding are both tested. Those
    checks fail when `train_step` ignores the mask: the unmasked
    policy loss moved (right padding, about 0.095 versus -0.128), and
    the unmasked advantage mean was 2/3 instead of 1.6.
  - Sequence reward. `_decode_reward` does not average a rank-3 tensor
    over time. `logits` `[B, T, K]` reduce `K` at the last real
    response token only. `logits` `[B, 1]` are already a sequence
    score. `pooler_output` `[B, H]` is still the mean over `H`, which
    has no time axis. The score is written on the last 1 in
    `token_mask` and is 0 elsewhere, for a left-padded batch and a
    right-padded batch. `generate_rollout` stores that scalar. It does
    not pad, so on a length-7 row the last token is 6 and the old time
    mean was 3.
  - `AlignmentConfig` rejects `kl_estimator="k1"` with the message
    `compute_kl_divergence` already raised. `per_token_kl(..., "k1")`
    still returns the value. `k2` stays the default. `k3` stays legal.
  - EOS handling and truncation are not in this change. A test that
    the reference parameters receive no gradient is not in this
    change. The reference forward was already under `no_grad`. Both
    are S0.7b. DPO `_tokenize_for_loss` still assumes right padding.
    That stays on the S0.11a collation note.
  - Pytest on this branch, `.venv`, torch 2.15.0+cpu: 151 passed,
    16.95s. Ruff check and ruff format check pass.
  - 2026-11-06, before merge of PR #25. Two alignment fixes on this
    branch. The notes above describe `28dcdfb`. This note describes the
    follow-up.
  - Mixed layout. A padded generate batch is
    `[pad | prompt | response | pad]`. Prompts are left-padded to one
    width `P = max(prompt_lengths)`, so every response starts at column
    `P` and ends at `P + response_length`, where that row hit EOS. The
    tail is a right pad. `padding_side="mixed"` builds that mask.
    `"right"` is unchanged: `[prompt | response | pad]`, response
    starting at `prompt_lengths`. The suffix layout
    `[pad | prompt | response]`, response flush with the end of the
    row, was only read by the tests added in `28dcdfb`. Nothing in the
    rollout or the trainers generates it, so `padding_side="left"` now
    raises. A row can satisfy `prompt_length + response_length <= T`
    and still not fit, because every response starts at `P`. That case
    raises. `test_mixed_layout_rejects_a_response_past_the_common_prompt_width`
    uses prompts `[1, 4]`, responses `[4, 1]`, and `T = 6`.
  - Value alignment. `value_out[:, t]` is the critic after it has read
    token `t` and before it has read token `t + 1`. The action at index
    `t` emits token `t + 1` and was scored by the logits at `t`, so its
    baseline is `value_out[:, t]`. `28dcdfb` ran GAE on the token axis
    and fed `advantages[:, 1:]` to the policy. The baseline of the
    action that emitted token `t + 1` was therefore `V[:, t + 1]`, the
    value after that token had been read. A baseline has to be a
    function of the state. `E[∇ log π(a|s) b(s)] = 0` because
    `Σ_a ∇π(a|s) = 0`. If `b` depends on `a`, that term does not
    vanish. A higher value on the token that was just sampled makes
    `A = r - V` smaller, so the surrogate reinforces that token less
    and punishes it more. Tokens the critic scores low get the opposite
    push. The advantage is no longer an unbiased weight for the state
    that produced the action.
  - The check is `gamma = 0` and rewards 0, so `A = -V(s)`. Editing
    `input_ids[:, t + 1]` must not change the advantage of action
    `t + 1`. `test_action_advantage_does_not_see_its_own_token` is that
    test. On `28dcdfb` it failed: the advantage was `-V` at the sampled
    token (`-8`) instead of `-V` at the state (`-7`).
  - PPO now uses the action layout `[B, T - 1]`.
    `values = value_out[:, :-1]`, `next_values = value_out[:, 1:]`, and
    the reward written on token `t + 1` is read at index `t`. GAE, the
    value loss, whitening, explained variance, and `reward_mean` use
    `gathered_mask`. The policy ratio is not `advantages[:, 1:]`.
    `token_mask` still marks response tokens so the rollout can place
    the sequence score. The PPO step does not read it.
    `batch["values"][:, :-1]` is `V_old` for the clip only. There is no
    `next_values` input. The bootstrap is the shifted value head.
    TRL's PPO trainer, removed before 1.17.1, returned
    `values[:, :-1]` beside `logprobs_from_logits(logits[:, :-1], input_ids[:, 1:])`
    in the 0.7 `batched_forward_pass`. Same shift. Not a numeric match
    to a PPO loss 1.17.1 does not ship. The T=4 GAE numbers are
    unchanged. Those tests now describe the index as the action index.
    The recursion is the same.
  - Pytest on this branch after those two fixes, `.venv`, torch
    2.15.0+cpu: 154 passed, 17.12s. Ruff check and ruff format check
    pass. The 151 passed line above is the count on `28dcdfb`.
  - 2026-11-09, before merge of PR #25. Two more fixes on this branch.
    The notes above describe `5806e22`. This note describes `3e163eb`.
  - GAE uses the rollout values, not the live value head. Standard PPO
    computes advantages and returns once per rollout batch and holds
    them fixed across epochs. `train_step` recomputes that GAE from
    `batch["values"]` on every call. The tensor is `V_old`. The critic's
    step does not change it, so the numbers are the ones a rollout-time
    advantage would have stored. The recursion stays in
    `GeneralizedAdvantageEstimation.compute`. Storing the advantages on
    the rollout was the other option. It was not taken. The rollout does
    not run the critic into the training batch, and a second copy of the
    shift would drift from this one.
  - Action layout, same shift as `5806e22`:
    `values = batch["values"][:, :-1]`,
    `next_values = batch["values"][:, 1:]`.
    There is still no `next_values` batch entry. The bootstrap is the
    next column of that rollout tensor, not `value_out[:, 1:]`.
    `returns = A + V_old`. The live head is `value_pred` on
    `value_out[:, :-1]`. The value loss trains that prediction toward
    the frozen returns. `batch["values"][:, :-1]` is also `V_old` for
    the clip.
  - `test_advantages_and_returns_stay_fixed_across_epochs` runs
    `train_step` twice on one batch. The advantages and the returns
    match. The live value prediction does not: the critic stepped.
    On `5806e22` the second call recomputed GAE from the updated head,
    so the advantages moved. `test_action_advantage_does_not_see_its_own_token`
    still requires `-7` at the state and not `-8` at the sampled token.
    Those stored values are the rollout head.
  - Mixed layout. `prompt_width` is an argument. It is the padded query
    tensor's width, `query_tokens.shape[1]`, not `max(prompt_lengths)`.
    A batch can pad every prompt to 8 while the longest real prompt is
    5. The response window starts at 8. `max(prompt_lengths)` would
    start it at 5 and count the extra left pad as response tokens.
    `"mixed"` without `prompt_width` raises. `"right"` does not read it.
    The overflow check is `prompt_width + response_length <= seq_len`.
    `test_mixed_response_starts_at_the_padded_query_width` is the width-8
    case. A logit that scores column 5 stays out of the KL. A logit that
    scores column 8 moves it.
    `test_mixed_layout_rejects_a_response_past_the_common_prompt_width`
    still passes `prompt_width=4` on prompts `[1, 4]`, responses `[4, 1]`,
    `T = 6`.
  - Pytest on this branch after those two fixes, `.venv`, torch
    2.15.0+cpu: 157 passed, 16.99s. Ruff check and ruff format check
    pass. The 154 passed line above is the count on `d2b9995`.
  - 2026-11-09: PR #25 merged to main as `3d2928a`. README still said
    GAE and the value loss use the `[B, T]` token mask. That sentence
    described `28dcdfb`. Since `5806e22` those reductions use
    `gathered_mask` `[B, T-1]`, and since `3e163eb` GAE reads `V_old`.
    The README now says that. CODE_MAP and the notes above were already
    current. No code change.

### [x] S0.7b EOS, truncation, and the reference gradient
- Depends on: S0.7.
- EOS and truncation in the response mask.
- A test that `train_step` leaves the reference parameters with no
  gradient. The forward is already under `torch.no_grad`.
- Notes:
  - Branch `test/S0.7b-eos-truncation` from origin/main `81e5d0f`
    (merge of PR #26). PR #25's merge `3d2928a` is an ancestor.
    Code commit `efb2c75`. The new rollout and config tests failed on
    `81e5d0f`: `RolloutGenerator` took no `eos_token_id`, and
    `AlignmentConfig` had no `missing_eos_penalty`. The reference-grad
    test already passed there. The forward was already under `no_grad`.
  - `generate_rollout` returns a `RolloutBatch` in the mixed layout.
    Queries are already left-padded. `prompt_width` is
    `query_tokens.shape[1]`, not `max(prompt_lengths)`. The fixture
    uses width 4 and prompt lengths `[2, 3]`. Rebuilding the mask
    with width 3 does not match the batch mask. Index 3 stays 0.
  - Each row stops at its own EOS. That token counts in
    `response_lengths` and in the mask. Later columns are
    `pad_token_id` and the mask is 0 there. Plan `[8, EOS, 9]` becomes
    response `[8, EOS]`. Token 9 is absent. The other row is `[8, 8, 8]`.
    Lengths are `[2, 3]`. `dones` on the EOS row is 1 at column 5 and
    0 elsewhere. The truncated row is 0 on every column.
  - GAE is unchanged. The generator sets `dones`. An early EOS has
    padding after it, so the next action is already masked. `done=1`
    still matters when EOS lands on the final column, because the mask
    cannot tell that row from a truncated row of the same length.
  - Horizon case. Both responses have length 3. Row 0 ends on EOS.
    Row 1 does not. gamma is 0.5, lambda is 0, rewards are 0, and `V`
    at the last column is 4. The last action is index `T - 2`. The
    truncated advantage is `0.5 * 4 = 2`. The EOS advantage is 0.
    Forcing done on the truncated row drops 2 to 0.
  - The sequence score sits on the last real response token. The
    per-token score is the column index. The EOS row is 5.0 at column
    5 and 0 on the pad at column 6. The truncated row is 6.0 at column
    6. One nonzero reward per row. The time mean of columns 0..6 is 3.
    Neither score is 3.
  - `missing_eos_penalty` defaults to `None`. A set value must be
    `> 0`. `0` and a negative value raise, including assignment.
    Assigning `None` back is allowed. The generator also rejects a
    bool and `<= 0`. The penalty is subtracted once, inside
    `generate_rollout`, from rows that never emitted EOS, before
    `place_sequence_reward`. `train_step` does not apply it again.
    Penalty 1.5 leaves the EOS row at 5.0 and makes the truncated
    row 4.5. `configs/toy.yaml` and `configs/default.yaml` set the
    field null, beside `value_clip`. `PPOTrainer` does not read it.
  - TRL 1.17.1 equivalent, read from the installed package.
    `trl/experimental/online_dpo/online_dpo_config.py` defines
    `OnlineDPOConfig.missing_eos_penalty: float | None = None`.
    `trl/experimental/online_dpo/online_dpo_trainer.py` does
    `rewards[~contain_eos_token] -= self.args.missing_eos_penalty`
    when the field is set, once, on the sequence score, before the
    loss. `__post_init__` does not check the sign. The docstring says
    the penalty must be positive. This field rejects a non-positive
    value. GRPO and RLOO `mask_truncated_completions` drop a truncated
    completion from the loss. That is a different mechanism. TRL
    1.17.1 has no PPO trainer and no GAE helper.
  - `test_train_step_leaves_the_reference_without_gradients` builds
    `tiny_causal_lm`, sets `log_to_wandb` false, calls
    `requires_grad_(True)` on the reference, and puts those parameters
    in Adam at `lr=1e-2`. After `train_step` every reference `.grad`
    is `None` and the weights equal the clones taken before the step.
    `per_token_kl` detaches `logp_ref`. PyTorch 2.15
    `Optimizer.zero_grad` defaults to `set_to_none=True`, so a
    parameter the backward never touched stays `None`.
  - Pytest on this branch, `.venv`, torch 2.15.0+cpu: 163 passed,
    18.11s. Ruff check and ruff format check pass. The new tests are
    the four rollout cases, the config field, and the reference
    gradient. The two YAML loads also assert the field is `None`.

### [x] S0.7c Hide padding from the models
- Depends on: S0.7b.
- Pass `attention_mask` and `position_ids` into every PPO forward.
- `train_step` log-probs use `logits / temperature`, the sampling temperature.
- Delete `RolloutBuffer` and `RolloutCollator`.
- Notes:
  - Branch `test/S0.7c-hide-padding` from origin/main `f05be3c`
    (merge of PR #27). Code commit `16b07d0`.
  - On `f05be3c`, before this change,
    `test_mixed_batch_logits_match_the_unpadded_row` and
    `test_rollout_logits_match_the_unpadded_row` failed.
    `torch.testing.assert_close` uses the float32 default
    (rtol 1.3e-6, atol 1e-5). A row inside a mixed batch disagreed
    with the same tokens run alone. The greatest absolute difference
    on the train-step policy was about 0.19. The ratio test could not
    set `AlignmentConfig.temperature`. The field did not exist.
  - `padding_attention` in `ops.py` takes the same arguments as
    `response_token_mask`. The attention mask is int64 0/1. Prompt
    tokens and response tokens are 1. Left and right padding are 0.
    This is not the loss mask. A prompt token is visible to the model
    and is still 0 in `gathered_mask`.
    `position_ids = clamp(cumsum(attention_mask) - 1, min=0)`. A left
    pad is 0. The first real token is 0. Each later real token counts
    up by one, which is the position it would have with the pads
    removed. A right pad repeats the last real position, and the mask
    stops the model from reading it. `"mixed"` needs `prompt_width`.
    `"right"` does not read it. An all-pad row is position 0 on every
    column.
  - Those tensors go to every forward in the PPO path.
    `generate_rollout` passes them to the policy, the reference, and
    the reward model. `train_step` passes them to the policy, the
    reference, and the value model. The rollout rebuilds them each
    step from the real response length so far, so a pad written after
    EOS is 0.
  - The check uses `tiny_causal_lm`. A row's logits on its real
    columns match that row run with the pads removed, at the default
    `assert_close` tolerance. The train-step batch has width 5 and
    length 9. Row 0 is `[pad, pad, 4, 5, 6, 7, 8, pad, pad]`. Row 1
    has one pad on each side. The solo logits are snapshotted before
    the optimizer step, because the step moves the policy. The rollout
    check scripts the tokens. One row ends on EOS, so the reward
    forward sees a right pad, and both queries are left-padded.
    Policy, reference, and reward are checked. After the mask, a
    direct forward of this tiny Llama on the train-step fixture has a
    max absolute gap of about 9e-8 against the unpadded row.
  - `AlignmentConfig.temperature` defaults to 1.0 and must be `> 0`.
    It is not `dpo_beta`. `train_step` divides policy and reference
    logits by it before `gather_logprobs` and before the entropy.
    `old_log_probs` are already log-probabilities of that scaled
    distribution. They are not divided again.
    `RolloutGenerator._sample_token` divides by the generator's
    `temperature` argument. That is the same number when the caller
    passes one value to both. The generator does not read the config
    field. Nothing in the trainers constructs the generator.
    `configs/toy.yaml` and `configs/default.yaml` set the field to 1.0.
    Dividing by 1 is bitwise identical to the raw logits on this
    torch, so the default does not move the existing losses.
  - `test_ratio_is_one_at_the_first_step_when_temperature_is_not_one`
    sets temperature 0.5, gathers the old log-probs from
    `logits / 0.5` on the current policy, and reads the ratio inside
    the first `train_step`. The weights have not moved.
    `torch.equal` against a tensor of ones passes.
  - Deleted `RolloutBuffer` and `RolloutCollator`. Nothing called
    them. The collator zero-padded logits and put no mask in the
    batch, so a later forward would have treated the pad as tokens.
    `sample_batch` draws a random subset. That is not the rollout
    whose advantages `train_step` holds fixed. Removed tests:
    `test_rollout_buffer_sample_and_clear` and
    `test_rollout_collator_padding`.
  - Pytest on this branch, `.venv`, torch 2.15.0+cpu: 166 passed,
    17.31s. Ruff check and ruff format check pass. The 163 passed
    line under S0.7b is the count on `f05be3c`.
  - 2026-11-09 follow-up, `64331c2`. `AlignmentConfig.temperature`
    is the only temperature. `RolloutGenerator` takes that config
    and has no `temperature` argument. `generate_rollout` reads the
    field once and stores it on `RolloutBatch.temperature`.
    `train_step` raises when `batch["temperature"]` differs from
    the trainer's field. `test_rollout_sampled_at_another_temperature_cannot_train`
    samples at 0.7 and feeds that batch to a trainer whose config
    is 1.0. The step raises. Passing `temperature=` to the generator
    raises `TypeError`.
  - Sampling still applies `top_p`. The stored logits are the raw
    model outputs. Train-time log-probs are
    `log_softmax(logits / temperature)` over the full vocabulary,
    not the nucleus. That is the same approximation as TRL 1.17.1.
    `GRPOTrainer` puts `temperature` and `top_p` on the generation
    kwargs (`trl/trainer/grpo_trainer.py`). `selective_log_softmax`
    divides by temperature and normalizes over the whole vocabulary
    (`trl/trainer/utils.py`). With `top_p`, the trainer warns that
    those log-probabilities make the importance ratio biased
    (`grpo_trainer.py`, the filtered-sampling warning). No code
    change for that approximation.
  - Pytest after `64331c2`, `.venv`, torch 2.15.0+cpu: 167 passed,
    18.67s. Ruff check and ruff format check pass.

### [x] S0.8 Determinism and resumable checkpoints
- Branch: `feat/S0.8-determinism`.
- One `seed_everything` seeds Python, NumPy, and torch, and CUDA when it is present. The test harness calls it once at startup.
- The seed is `TrainingConfig.seed`. It is written into the checkpoint and into every run's `run.json`.
- Two PPO runs of N steps with the same seed match losses at every step on CPU. Same for DPO. The comparison is `==`.
- The checkpoint stores the models, the optimizer, the step, the RNG states, and the config. NumPy's RNG keys are a list of ints. `torch.load` uses `weights_only=True`. The write is a temp file in the same directory and `os.replace`.
- The synthetic PPO and DPO loops are `tests/repro_harness.py`. `rlpost.repro` keeps the seed, the hash, and the checkpoint.
- N steps, save, a fresh process loads, then N more. The step-2N metrics and the weights match the uninterrupted run on CPU. A different config hash raises.
- `TrainingConfig.checkpoint_path` is the checkpoint file. A Drive path or a Modal Volume path is that string. Nothing here mounts either one.
- Notes:
  - 2026-11-09: branch `feat/S0.8-determinism` from `origin/main` `79ace06`
    (merge of PR #28). `9ed4afe` is the seed and the checkpoint.
    `da877b8` is the PPO and DPO runs. Docs commit `0e0b2a7`.
    Opened as PR #29.
  - 2026-11-09 follow-up, `d10cd09`. The synthetic loops moved to
    `tests/repro_harness.py`. `src/rlpost/repro.py` no longer steps a
    trainer. The Typer commands in `cli.py` still use the names
    `run_ppo` and `run_dpo`. They still do not train. The checkpoint
    stores the NumPy RNG as a string, a list of ints, and three
    numbers, and every other non-tensor the same way. `torch.load`
    uses `weights_only=True`. There is no `weights_only=False`
    fallback. `test_weights_only_true_round_trips` saves after a
    cached Gaussian and checks the next Python, NumPy, and torch
    draws.
  - The old item text said resume matches within a tolerance. The owner
    required exact equality on CPU. Losses and every metric field use
    `==`. Weights use `torch.equal`.
  - `seed_everything` rejects a bool and a negative int. `True` would
    otherwise seed as 1. It seeds `random`, `np.random.seed`, and
    `torch.manual_seed`. `torch.cuda.manual_seed_all` runs only when
    CUDA is present. This venv is torch 2.15.0+cpu, so the saved CUDA
    state is None. Loading a checkpoint that has a CUDA RNG state on a
    machine without CUDA raises. That path was not run here.
  - A run calls `seed_everything` once, then draws batches. It does not
    seed again between steps. A resumed run calls it once and then
    `load_checkpoint` replaces the RNG, the weights, the optimizer, and
    the step. `test_a_ppo_run_seeds_once` and
    `test_ppo_resume_seeds_once` count one call each.
  - `run.json` is `{output_dir}/run.json`. It records `seed`, the step,
    the losses, the metrics, the config hash, and `checkpoint_path`.
    The checkpoint payload stores `seed` and the config as well.
  - PPO batch is `[2, 8]`. Prompt length is 0 and response length is 8,
    right padding, so every token is a response token. `old_log_probs`
    is `[2, 7]`, from `log_softmax(logits / temperature)` on the current
    policy. `values` is the value head, detached, `[2, 8]`. Python
    contributes an integer shift, NumPy a scale, and torch the token ids
    and the reward noise. DPO chosen and rejected rows are `[2, 8]`.
    Python picks the prompt length, NumPy a token offset, and torch the
    ids. The completion mask is 0 on that prefix. `train_token_step` is
    the update `train_step` runs after tokenization. These batches are
    not `generate_rollout`. The CLI still does not train. `run-dpo` is
    S0.11a. `run-ppo` is S0.11b.
  - N is 2. Two PPO runs at seed 7 match at both steps. Seed 8 does not.
    Same for DPO. The recorded PPO loss is `policy_loss`. The resume
    check compares every metric field, not only that loss. The weights
    move: the uninterrupted policy is not the initial policy.
  - The checkpoint is a torch zip. `save_checkpoint` creates a temp
    file in the destination directory, fsyncs it, and `os.replace`s it
    over the path. Load uses `weights_only=True`. A different config
    hash raises before any weight is written. `checkpoint_path` is not
    in the hash. Pointing the same run at another file still loads.
    Changing `seed` changes the hash and raises. The learning rate
    does too.
  - PPO's `kl_coefficient` is not in the optimizer.
    `adaptive_kl_penalty` changes it after each step, and the next loss
    uses the new value. The checkpoint stores it on `trainer_state`.
    Without that field the step-2N loss would not match.
  - Resume: 4 steps uninterrupted, versus 2 steps, save, then a new
    Python process (`python -c`, new trainer, new modules) loads and
    takes 2 more. Step 4 metrics match. PPO compares policy, value, and
    reference weights. DPO compares policy and reference. The fresh
    process does not share objects with the parent.
  - `numpy` is imported by `rlpost.repro`. The project floor is
    `numpy>=1.26`. The CPU lock stays `numpy==2.5.4`, which is why the
    job stays on Python 3.12.
  - Pytest on this branch, `.venv`, torch 2.15.0+cpu: 187 passed,
    26.18s. Ruff check and ruff format check pass. The 167 passed line
    under S0.7c is the count on `79ace06`. The changelog line that
    cites `da877b8` records 186 passed, the count before `d10cd09`.

### S0.11 CLI actually runs SFT/RM/DPO/PPO end-to-end on a tiny model on CPU
- Depends on: S0.8, because a resumable run is what the CLI should be able to finish.
- Too big for one PR. Split into S0.11a–d. Each sub-item is one PR.
- At the split: `run-dpo` prints a placeholder and exits 0. `run-ppo` writes the
  config YAML and returns. `train-sft` and `train-reward` call their trainers, and
  neither has a CPU end-to-end test.
- The notes that were on this item now sit on the sub-item that owns them.
- 2026-11-10: S0.11a is done. `run-dpo --tiny` trains on CPU. `run-ppo`, `train-sft`, and `train-reward` are still the later sub-items.
- 2026-11-10: S0.11e added. A real model id, a chat template, and a fixed data slice. Prerequisite for S1.2. Not part of the original four-way split.
- 2026-11-11: S0.11b is done. `run-ppo --tiny` trains on CPU. `train-sft` and `train-reward` remain S0.11c.
- 2026-11-11: S0.11c is done. `train-sft --tiny` and `train-reward --tiny` train on CPU. S0.11d still owns the silent fallbacks and the DataLoader generator.
- 2026-11-12: The Hugging Face SFT and reward trainers are deleted. `run_sft_training` and `run_reward_training` are the only training code for those methods. `warmup_ratio` is removed. There is no `[train]` extra. S0.11d still owns the silent fallbacks in `dpo_engine.py`. There is no shuffled training DataLoader today. The generator-state item stays for when S0.11e adds a loader.
- 2026-11-30: S0.11d is done. `max_grad_norm=0` skips clipping. Unread config fields are gone. The tiny loops resume on the Python, NumPy, and torch RNGs the checkpoint already stores. There is no DataLoader generator. `frozen_reference_copy` lives in `repro.py`. S0.11e is still open.
- 2026-11-30: S0.11e is split into S0.11e-a, S0.11e-b, and S0.11e-c.
  S0.11e-a is the model and tokenizer load. S0.11e-b is the datasets.
  S0.11e-c wires both into the four commands and uses the stored PPO
  reference log-probs. S0.11e-a is done on `feat/S0.11e-a-model-load`.
  The four `--tiny` commands still do not call the loader.
- 2026-12-20: S0.11e-c is split into S0.11e-c1 (SFT, reward, DPO) and S0.11e-c2 (PPO). S0.11e-c1 is done on `feat/S0.11e-c1-wiring`. `train-sft`, `train-reward`, and `run-dpo` take `--model`, `--dataset`, and `--config`.

### [x] S0.11a DPO batched collation and `run-dpo`
- Depends on: S0.8.
- Branch: `feat/S0.11a-dpo-batch`.
- Batched collation with a prompt length and a completion mask on each row.
- Re-run the S0.6b TRL parity test on a batch of 4 with unequal lengths.
- `run-dpo` trains end to end on tiny_lm on CPU. It calls `seed_everything`
  and `save_checkpoint` / `load_checkpoint`.
- An end-to-end test runs N steps, resumes, and matches the uninterrupted run.
- Notes:
  - 2026-11-04, review of merged PR #20 (`8704671`). Not a blocker.
    `DPOTrainer.train_step` takes one prompt string, one chosen string, and
    one rejected string. `_tokenize_for_loss` returns `input_ids`,
    `attention_mask`, and `completion_mask` with shape `[1, T]`. There is
    no batched collation. Accuracy is the mean of one comparison, so a
    per-step accuracy is 0 or 1. `compute_log_probs` and `compute_dpo_loss`
    already accept a batch. The missing piece is padding several pairs to
    `[B, T]` with a prompt length and a completion mask on each row.
    That collation has to exist before S1.2. Reuse the S0.6b parity test
    on a batch of 4.
  - DPO `_tokenize_for_loss` assumes right padding. The prompt ids are a
    prefix of `prompt + response`. A left-padded prompt is not a prefix,
    and the completion mask would then mark the wrong tokens. Recorded
    under S0.7. This collation right-pads. Left padding stays out.
  - The synthetic DPO loop in `tests/repro_harness.py` calls
    `train_token_step` on `[2, 8]` rows. It does not tokenize text.
    `run-dpo` is still a placeholder and does not call `seed_everything`
    or write a checkpoint. Recorded under S0.8.
  - 2026-11-10. `1b3c304` is the collator. `a54e68e` is `run-dpo`.
    Docs commit `0d9ef25`. Opened as PR #30.
    `collate_completions` right-pads each side to the longest row after
    truncation. Chosen and rejected can have different widths. Each row
    has its own prompt length, the shared prefix of the prompt ids and
    `prompt + response`. The completion mask is 0 on that prefix and on
    the pad. One string is one row. `pad_token_id` must be an int.
    Left padding is not implemented. The model is not given
    `position_ids`. On this tiny Llama a right-padded row matches that
    row run alone within absolute tolerance 1e-6.
  - The S0.6b parity test now also runs a batch of 4, width 10, seeds
    0–5. Chosen prompt and completion lengths are (2, 6), (4, 2),
    (1, 5), (3, 7). Rejected are (3, 4), (1, 9), (5, 3), (2, 5).
    Loss, margin, and rewards stay at absolute tolerance 1e-6. The
    logged completion-sum means stay at 1e-5. Gradients stay at 1e-6.
    The batch-of-2 maxima stay 1.907e-6 on the logged mean and 9.686e-8
    on the gradient.
  - 2026-11-10. Batch-of-4 maxima, seeds 0–5, beta 0.2, CPU, torch
    2.15.0+cpu. Same comparison as the parity tests. The largest
    |rlpost loss − TRL loss| was 1.1920928955078125e-07. The largest
    |rlpost grad − TRL grad| was 8.940696716308594e-08. The largest gap
    on the logged completion-sum mean was 1.9073486328125e-06, the same
    float32 ulp as the batch-of-2 figure.
  - `run_dpo_training` calls `seed_everything` once, then samples
    `TINY_DPO_PAIRS` and calls `train_step`. Python, NumPy, and torch
    each draw, so a missed RNG restore changes the next batch. There
    is no DataLoader. `tiny_dpo_config` sets device `cpu`, learning rate
    `1e-2`, `max_seq_length` 32, and `log_to_wandb` false. The rate is
    not a tuned or measured quality claim. Policy is
    `tiny_causal_lm(seed)`. The reference is a frozen deep copy of that
    initial policy, not a second seed. A resumed run reloads the saved
    copy. The ids in the config are the string `tiny_lm` and are not
    loaded. At step 0, with the two models equal, the loss is ln 2
    within absolute tolerance 1e-6, the margin is 0, and both reward
    tensors are 0.
  - The end-to-end test is `tests/test_dpo_cli.py`. N is 2 and the seed
    is 7. Batch size is 4. One process takes 4 steps. Another takes 2,
    writes a checkpoint, and a third process resumes for 2 more. The
    half run is read before resume overwrites `run.json`. Losses and
    metrics use `==`. Policy and reference weights use `torch.equal`.
    Seed 8 does not match. `test_seeds_once` counts one
    `seed_everything` call. Without `--tiny` the process exits
    non-zero and writes no `run.json`.
  - `train_token_step` still has `max_grad_norm or 1.0` and
    `getattr(config, "log_to_wandb", True)`. The tiny config sets
    `log_to_wandb` false, so that branch does not call wandb. S0.11d
    removes the fallbacks. S0.11d also owns the DataLoader generator.
    This loop does not use one.
  - `cli.py` imports `SFTTrainer` and `RewardModelTrainer` inside
    `train-sft` and `train-reward`. `run-dpo` starts without peft.
    accelerate stays undeclared. S0.11c still runs those two commands.
    2026-11-11: S0.11c declares accelerate in the `[train]` extra.
    `train-sft` and `train-reward` on that branch train `tiny_lm` and
    do not construct those trainers.
    2026-11-12: those two classes are deleted. There is no `[train]`
    extra. `train-sft` calls `run_sft_training` and `train-reward`
    calls `run_reward_training`.
  - The synthetic loop in `tests/repro_harness.py` is unchanged. It
    still feeds `train_token_step` tensors. `DPOTrainer.save_model`
    still calls `tokenizer.save_pretrained`. The CLI does not call it.
    `TinyCharTokenizer` has no `save_pretrained`.
  - Pytest on this branch, `.venv`, torch 2.15.0+cpu: 207 passed.
    `pytest -q` exited 0 and printed 207 progress marks. It did not
    print its own duration line. `pytest --collect-only -q` reports
    207 tests. The 187 passed line under S0.8 is the count on `d10cd09`.
  - 2026-11-10 follow-up, `44a7604`. The reference is a frozen copy of
    the initial policy. After that commit, `.venv`, torch 2.15.0+cpu:
    208 passed. `pytest -q` exited 0 and printed 208 progress marks.

### [x] S0.11b PPO gathered log-probs and `run-ppo`
- Depends on: S0.8.
- Branch: `feat/S0.11b-ppo-logprobs`.
- Rollouts store the gathered per-token log-prob of the sampled token,
  not `[B, R, V]` logits.
- `run-ppo` does rollout, then `train_step`, on tiny_lm with a toy reward.
  It checkpoints and resumes.
- An end-to-end test covers that loop.
- Notes:
  - 2026-11-09, S0.7c. Not done here.
    `generate_rollout` stores `logits_policy` and `logits_reference`
    of shape `[R, V]` on each row. Stacked over the batch, that is
    `[B, R, V]`. The PPO step only needs the gathered per-token
    log-prob of the sampled token,
    `log_softmax(logits / temperature)` at that index. Store that
    instead of the full vocabulary tensor. That log-prob is
    `log_softmax` over the full vocabulary, not the `top_p`
    nucleus. Sampling still drops tokens outside the nucleus, and
    the ratio uses the full distribution. TRL 1.17.1 does the same.
    The S0.7c note records it. Leave the approximation in place
    when storing the gathered log-prob.
  - The sampler calls the policy and the reference on the whole
    prefix at every new token. There is no KV cache.
  - `RolloutGenerator` raises when `pad_token_id == eos_token_id`.
    A tokenizer that uses one id for both cannot be sampled. The CLI
    has to pass two different ids.
  - `run-ppo` writes the config YAML and returns. It does not call
    `generate_rollout` or `train_step`. The synthetic PPO loop in
    `tests/repro_harness.py` is not `generate_rollout`. Recorded under
    S0.8.
  - 2026-11-11. Opened as PR #31. Code commits `6319627` and
    `a0b8110`. Docs commit `e8ccff7`.
  - 2026-11-11. `generate_rollout` stores `logprobs_policy` and
    `logprobs_reference`. The batch tensors are `[B, R]`, with `R`
    equal to `max_response_length`, including the pad columns after
    EOS. Each `Rollout` row keeps only the real prefix, EOS included.
    The value is `gather_logprobs(logits / temperature)` on one packed
    forward of the finished `input_ids`, with the same
    `padding_attention` as `train_step`, sliced to the response window.
    A per-step prefix logit is not bit-identical to that packed gather,
    so it is not stored. The sampler still calls the reference on every
    prefix and discards those logits. `top_p` still only filters the
    draw. The stored value is the full softmax.
  - `response_logprobs_to_old` writes that `[B, R]` slice into
    `old_log_probs` `[B, T - 1]` at `[:, prompt_width - 1 :]` and zeros
    the columns before the window. Response column `r` is token column
    `prompt_width + r`, scored from gathered index
    `prompt_width + r - 1`. `prompt_width` must be at least 1.
    `train_step` still takes `old_log_probs` of shape `[B, T - 1]`.
    The columns before the response window are 0. The ratio check is
    on the gathered response mask, and that mask is non-empty.
  - `clip_fraction` is the last field of `PPOMetrics`. It is the masked
    fraction of ratios strictly outside
    `(1 - ppo_epsilon, 1 + ppo_epsilon)`. A ratio of exactly 1 counts
    as not clipped.
  - `run_ppo_training` calls `seed_everything` once, then samples
    `TINY_PPO_PROMPTS` and calls `generate_rollout`, then `train_step`.
    Python, NumPy, and torch each draw, so a missed RNG restore changes
    the next batch. There is no DataLoader. `tiny_ppo_config` sets
    device `cpu`, learning rate `1e-2`, `max_seq_length` 32, and
    `log_to_wandb` false. The rate is not a tuned or measured quality
    claim. Policy is `tiny_causal_lm(seed)`. The value head is
    `tiny_value_model(seed)`, an embedding plus a linear map, with no
    dropout. The reference is a frozen deep copy of the initial policy,
    not a second seed. A resumed run reloads the saved copy and does
    not call `frozen_reference_copy` again. The ids in the config are
    the string `tiny_lm` and are not loaded. Prompts are left-padded.
    Sampling uses `top_p` 1, EOS id 2, and pad id 0. The toy reward is
    the sum of token ids in the response window. Pad id 0 adds nothing.
    EOS id 2 is included. That scalar is written on the last real
    response token. It is not a learned reward model.
  - At step 0 the reference weights equal the initial policy with
    `torch.equal`. On the gathered response mask, old log-probs equal
    the new ones with `torch.equal`, the ratio is 1, `kl_divergence`
    is 0.0 for k2 and for k3, and `clip_fraction` is 0.0. The mask sum
    is greater than 0. Advantage whitening and entropy are not 0.
  - The end-to-end test is `tests/test_ppo_cli.py`. N is 2 and the seed
    is 7. Batch size is 4. One process takes 4 steps. Another takes 2,
    writes a checkpoint, and a fresh process resumes for 2 more. The
    half run is read before resume overwrites `run.json`. Losses and
    metrics use `==`. Policy, value, and reference weights use
    `torch.equal`. Seed 8 does not match. `test_seeds_once` counts one
    `seed_everything` call. Without `--tiny` the process exits
    non-zero and writes no `run.json`. The checkpoint stores
    `kl_coefficient` on `trainer_state`. The config hash includes
    `output_dir` and excludes `checkpoint_path`.
  - The synthetic loop in `tests/repro_harness.py` is unchanged. It
    still does not call `generate_rollout`. S0.11d still owns the
    `max_grad_norm` and `log_to_wandb` fallbacks and the DataLoader
    generator. This loop does not use one.
  - Pytest on this branch, `.venv`, torch 2.15.0+cpu: 216 passed.
    `pytest -q` exited 0 and printed 216 progress marks. It did not
    print its own duration line. `/usr/bin/time` reported 72.38s for
    that command. The per-file `--collect-only -q` counts sum to 216.
    The 208 passed line under S0.11a is the count after `44a7604`.

### [x] S0.11c SFT and the reward model on tiny_lm
- Depends on: S0.8.
- Branch: `feat/S0.11c-sft-reward`.
- Declare `accelerate` for the SFT/reward path, in the `[lora]` extra or
  a `[train]` extra.
- Fix the eval settings that require an eval dataset when none is passed.
- Declare and validate `lora_target_modules` and `dataset_size`.
- `train-sft` and `train-reward` run end to end on tiny_lm on CPU.
- 2026-11-12, before merge: the Hugging Face train paths are deleted. `run_sft_training` and `run_reward_training` are the only training code. accelerate is unused, so there is no `[train]` extra. `warmup_ratio` is removed from the config and both YAML files.
- Notes:
  - SFT and the reward model read undeclared config fields (`lora_target_modules`,
    `dataset_size`). Declare and validate them here.
  - PEFT is the optional `[lora]` extra (`peft>=0.17`). `sft_engine.py` and
    `reward_engine.py` import it. No test calls those trainers, so the extra is
    unverified. `import rlpost` does not import peft. As of S0.11a, `cli.py`
    imports the two trainers inside `train-sft` and `train-reward`, so
    `run-dpo` starts without the extra. Those two commands still import peft
    when they run. Recorded under S0.5b. The import move is S0.11a. Running
    the commands is still this item.
  - Hugging Face `Trainer` needs `accelerate` at runtime. `sft_engine.py`
    constructs `Trainer`. The reward model is on the same SFT/reward path.
    Declare `accelerate` for that path, in the `[lora]` extra or in
    a `[train]` extra. It is not a project dependency today.
  - `SFTTrainer.train` sets `evaluation_strategy="steps"` and
    `load_best_model_at_end=True` with `eval_dataset=None`. No test calls
    `train`. Recorded under S0.4b. Fix those settings here, when the
    command runs without an eval dataset.
  - Done. 2026-11-11. `ModelConfig.lora_target_modules` defaults to
    `["q_proj", "v_proj"]`. An empty list or a blank name raises.
    `DatasetConfig.dataset_size` is `None` or an int >= 1. `None` keeps
    every pair. Both YAML files set the LoRA list and `dataset_size: null`.
    The LoRA loaders read `list(config.lora_target_modules)` with no
    fallback list. peft is imported inside those loaders.
    `import rlpost.sft_engine` and `import rlpost.reward_engine` do not
    import peft. A test checks that `peft` is absent from `sys.modules`.
    peft is not installed in this venv.
  - `[project.optional-dependencies] train` is `accelerate>=1.15`.
    The CPU lock already pins `accelerate==1.15.0`. CI installs `.[test]`,
    and trl brings accelerate in. The tiny commands do not import it.
    `SFTTrainer.train` does, through `transformers.Trainer`.
  - `sft_training_arguments` sets `eval_strategy="steps"` and
    `load_best_model_at_end=True` only when an eval dataset is passed.
    With none, both stay at the constructor defaults (`no`, false).
    A test builds `Trainer` on `tiny_causal_lm` with
    `processing_class` set and does not call `train`. Omitted
    `eval_steps` becomes 500. `save_steps` is 1000, a multiple of 500.
    `evaluation_strategy` is not passed. transformers 5.22 rejects it.
    `warmup_ratio` is not a parameter either (`warmup_steps` is), so
    that config field is not passed. The `or` fallbacks on weight decay,
    gradient accumulation, and `max_grad_norm` stay for S0.11d.
    `getattr(config, "log_to_wandb", True)` stays on `SFTTrainer`.
  - `train-sft --tiny` trains `tiny_causal_lm` on `TINY_SFT_ROWS`.
    The loss is the mean NLL of completion tokens. Logits at `t` score
    token `t+1`. The kept mask is `completion_mask[:, 1:]`. A prompt
    token is not a target. The logit on the last prompt position is
    kept, because it predicts the first completion token. Bumping
    logits that predict prompt tokens leaves the loss unchanged
    (`torch.equal`). Bumping completion targets, including that
    boundary logit, changes it. A one-token prompt has no prompt
    target, and logit 0 still counts. An empty shifted mask raises.
    `T < 2` raises. Non-integer ids raise. The learning rate is `1e-2`.
    That is not a tuned rate.
  - N for the decrease check is 8. The seed is 7. The batch size is 4.
    The check is the completion-token NLL of every tiny row after those
    8 updates, and it is strictly less than the NLL before any update.
  - `train-reward --tiny` trains `tiny_reward_model` on
    `TINY_REWARD_PAIRS`. The loss is the mean of
    `-log sigmoid(r_chosen - r_rejected)`. Equal scores are `ln 2`
    within absolute tolerance `1e-6`. The closed form in the test is
    `math.log1p(exp(-x))` for `x >= 0` and `-x + math.log1p(exp(x))`
    otherwise. `RewardModelTrainer.compute_loss` returns that loss and
    the fraction of rows with chosen strictly above rejected. The
    learning rate is `1e-1`. That is not a tuned rate.
  - N for the separation check is 8. The seed is 7. The batch size is 4.
    After those updates every tiny pair has `r_chosen > r_rejected`,
    and the mean margin is greater than it was before any update.
  - Both commands require `--tiny`. Without it the process exits
    non-zero and writes no `run.json`. `--output-dir` is required.
    Each call seeds once, then optionally loads a checkpoint.
    `{output_dir}/run.json` records `seed`, `step`, `losses`, `metrics`,
    `config_hash`, and `checkpoint_path`. SFT also records
    `data_loss_before` and `data_loss_after`. The reward run also
    records `margin_before` and `margin_after`. The checkpoint names
    are `policy` and `reward`. `trainer_state` is empty. The hash
    includes `output_dir` and excludes `checkpoint_path`.
  - The resume test is `tests/test_sft_cli.py` and
    `tests/test_reward_cli.py`. N is 2 and the seed is 7. Batch size
    is 4. One process takes 4 steps. Another takes 2, writes a
    checkpoint, and a fresh process resumes for 2 more. The half run
    is read before resume overwrites `run.json`. Losses and metrics
    use `==`. Weights use `torch.equal`. Seed 8 does not match.
    `test_seeds_once` counts one `seed_everything` call. The resumed
    call's `data_loss_before` equals the half run's `data_loss_after`.
    The resumed reward call's `margin_before` equals the half run's
    `margin_after`.
  - This item does not edit `dpo_engine.py` or `ppo_engine.py`.
    It does not reuse the stored reference log-probs, and it does not
    move `frozen_reference_copy`. Those stay on S0.11e and S0.11d.
  - 2026-11-12, before merge. `SFTTrainer`, `sft_training_arguments`,
    the eval wiring, `load_model_with_lora`, `RewardModelTrainer`,
    `load_reward_model_with_lora`, both module `__main__` blocks,
    `get_dataloader`, and `IgnorePaddingLabelCollator` are deleted.
    `SFTTrainer.train` masked only padding, so prompt tokens were
    trained, and it did not call `seed_everything` or the checkpoint
    helpers. `RewardModelTrainer.train` was a second loop that
    downloaded a model id. `run_sft_training` and `run_reward_training`
    are the only training code. S0.11e builds the real model and data
    path on those loops.
    `[project.optional-dependencies] train` is removed. Nothing in the
    package imports accelerate. The CPU lock still pins
    `accelerate==1.15.0` because trl requires it.
    `warmup_ratio` is removed from `OptimizationConfig`, `toy_mode`,
    `default_config`, `configs/toy.yaml`, and `configs/default.yaml`.
    It was accepted and not read. A schedule with
    `warmup_steps = ceil(ratio * n_steps)` on this call's step count
    would make a 2-step run differ from the first half of a 4-step
    run. The resume test requires `==`. The learning rate stays constant.
    The 2026-11-11 bullets above describe the tree before this deletion.
    On 2026-11-19, `use_peft_lora`, `lora_rank`, `lora_alpha`,
    `lora_dropout`, and `lora_target_modules` are removed. Nothing
    read them. The `[lora]` extra is removed. See S0.11e.
  - Pytest on this branch before this deletion, `.venv`, torch 2.15.0+cpu:
    238 passed. That is the count on `c1a365d`. `/usr/bin/time` then
    reported 111.27s. The 216 passed line under S0.11b is the count on
    `ec2426e`.
  - Pytest after the deletion, `.venv`, torch 2.15.0+cpu: 235 passed.
    `pytest --collect-only -q` lists per-file counts that sum to 235.
    `pytest -q` exited 0 and printed 235 progress marks. It did not
    print its own duration line. `/usr/bin/time` reported 121.42s.
    That run is `744dcfb`, on 2026-11-12.
  - Pytest after the unread LoRA fields were removed, on 2026-11-19, `.venv`,
    torch 2.15.0+cpu: 233 passed. `pytest --collect-only -q` lists
    per-file counts that sum to 233. `pytest -q` exited 0 and printed
    233 progress marks. It did not print its own duration line.
    `/usr/bin/time` reported 113.03s. The two tests that left checked
    `lora_rank` and `lora_target_modules`.

### [x] S0.11d Config cleanup and dataloader state
- Depends on: S0.8. It does not block S0.11a–c or S0.11e.
- Remove the remaining silent fallbacks: `max_grad_norm or 1.0`,
  `getattr(config, "log_to_wandb", True)`, and any other `getattr` default
  on a config field. Read the fields.
- Save data order in the checkpoint: the DataLoader generator state.
- Notes:
  - Same review, 2026-11-04, of merged PR #20 (`8704671`). Two silent
    fallbacks, the same pattern as the old `dpo_beta` getattr.
    `max_grad_norm or 1.0` turns 0 into 1.0.
    `getattr(config, "log_to_wandb", True)` turns logging on when the
    attribute is missing. Both are in `dpo_engine.py` `train_step`,
    `sft_engine.py`, and `reward_engine.py`. `PPOTrainer` reads
    `optimization.max_grad_norm` and `log_to_wandb` with no fallback.
    The fields already exist. `OptimizationConfig.max_grad_norm` defaults
    to 1.0 and is validated `gt=0`, so a `TrainingConfig` cannot store 0
    today. `TrainingConfig.log_to_wandb` defaults to True. S0.11d removes
    the fallbacks and reads the fields.
    In the same `TrainingArguments` block, `sft_engine.py` also uses
    `weight_decay or 0.01`, `warmup_ratio or 0.1`, and
    `gradient_accumulation_steps or 1`. `weight_decay` and `warmup_ratio`
    allow 0, and those `or` expressions replace a legal 0.
  - 2026-11-11. `warmup_ratio or 0.1` is no longer passed.
    transformers 5.22 `TrainingArguments` has `warmup_steps` and rejects
    `warmup_ratio`. The other three `or` expressions in that block stay:
    `weight_decay or 0.01`, `gradient_accumulation_steps or 1`, and
    `max_grad_norm or 1.0`. `getattr(config, "log_to_wandb", True)` stays
    on `SFTTrainer`, in the reward model's download loop, and in
    `dpo_engine.py` `train_step`. The tiny SFT and reward loops read
    `max_grad_norm` and `weight_decay` with no `or`.
  - 2026-11-12. `sft_training_arguments`, `SFTTrainer`, and
    `RewardModelTrainer` were deleted. The `or` fallbacks in that
    TrainingArguments block are gone with the function, not cleaned
    in place. `getattr(config, "log_to_wandb", True)` on `SFTTrainer`
    and in the reward download loop is gone with those classes.
    The same two fallbacks remain in `dpo_engine.py` `train_token_step`:
    `max_grad_norm or 1.0` and `getattr(config, "log_to_wandb", True)`.
    `warmup_ratio` was removed from `OptimizationConfig`, `toy_mode`,
    `default_config`, `configs/toy.yaml`, and `configs/default.yaml`.
    A schedule with `warmup_steps = ceil(ratio * n_steps)` on this
    call's step count would make a 2-step run differ from the first
    half of a 4-step run, and the resume test requires `==`.
  - `get_dataloader` builds a `DataLoader` with `shuffle=True` and no
    generator. An S0.8 checkpoint stores the Python, NumPy, and torch
    RNG. It does not store a DataLoader generator. A shuffled loader
    rebuilt after resume does not continue the same order. Save that
    generator state with the checkpoint.
  - 2026-11-12. `get_dataloader` and `IgnorePaddingLabelCollator` were
    deleted with the Hugging Face SFT path. There is no shuffled
    training loader today. The generator-state item stays for when
    S0.11e adds a loader. The tiny loops sample with the Python,
    NumPy, and torch RNGs the checkpoint already saves.
  - 2026-11-11. `frozen_reference_copy` is defined in `dpo_engine.py`.
    `ppo_engine.py` imports it, and `run-ppo` uses that import.
    Move it to a shared module when `dpo_engine.py` or `ppo_engine.py`
    is next edited. S0.11c does not edit those files. This item does
    edit `dpo_engine.py` for the fallbacks, so the move belongs with
    that edit.
  - 2026-11-30. Done. `max_grad_norm=0` skips clipping.
    `clip_grad_norm_` with `0` would multiply every gradient by `0`,
    so `clip_gradients` does not call it. A negative value is rejected.
    `log_to_wandb` is the `TrainingConfig` field. DPO logs only when
    that field is true and wandb imported. DPO and `run-ppo` pass
    `weight_decay`, including `0`.
    Unread fields left `ModelConfig`, `OptimizationConfig`,
    `AlignmentConfig`, `DatasetConfig`, `TrainingConfig`, both YAML
    files, and the tests that only asserted them. The removed names
    are `policy_model_revision`, `reward_model_id`,
    `trust_remote_code`, `load_in_8bit`, `load_in_4bit`,
    `attn_implementation`, `optimizer`, `gradient_accumulation_steps`,
    `lr_scheduler_type`, `num_train_epochs`, `mixed_precision`,
    `gradient_checkpointing`, `method`, `ppo_num_epochs`,
    `missing_eos_penalty` (the `RolloutGenerator` argument stays),
    `preference_field`, `rejected_field`, `prompt_field`,
    `eval_batch_size`, `num_workers`, `prefetch_factor`, `pin_memory`,
    `run_name`, `device`, `wandb_project`, `wandb_entity`,
    `eval_steps`, `save_steps`, and `save_total_limit`.
    `trust_remote_code=True` on `from_pretrained` is a call argument,
    not the deleted field.
    The tiny loops have no `DataLoader` and no `torch.Generator`.
    Each batch draw uses `random.randrange`, `np.random.randint`, and
    `torch.randint` on the global RNGs. `generate_rollout` uses
    `torch.multinomial` on the global generator. Those RNGs are
    already in the checkpoint. The existing N=2 then N versus 2N
    tests still match with `==` and `torch.equal`.
    `frozen_reference_copy` now lives in `repro.py`. `ppo_engine`
    still binds the name.
    Pytest on 2026-11-30, `.venv`, torch 2.15.0+cpu: 233 passed.
    `pytest --collect-only -q` lists per-file counts that sum to 233.
    `pytest -q` exited 0 and printed 233 progress marks. It did not
    print its own duration line. `/usr/bin/time` reported 108.57s.
    Ruff check and ruff format check pass. The new tests cover the
    clip and the wandb flag. The tests that left only asserted
    removed fields, so the count stayed 233.
  - 2026-11-30. `BaseConfig` sets `extra="forbid"`. An unknown key raises.
    A YAML that still has `warmup_ratio` raises. A typo
    `max_grad_nrom` raises, and the error names that key.
    `configs/toy.yaml` and `configs/default.yaml` still load.
    `missing_eos_penalty` is only a `RolloutGenerator` argument. It is
    not settable from config. S0.11e decides whether it comes back as
    a field.
    Pytest on 2026-11-30, `.venv`, torch 2.15.0+cpu: 235 passed.
    `pytest --collect-only -q` collects 235. `pytest -q` exited 0 and
    printed 235 progress marks. It did not print its own duration
    line. `/usr/bin/time` reported 106.23s. Ruff check and ruff format
    check pass.

### [x] S0.11e-a Model and tokenizer loading
- Depends on: S0.11a and S0.11b. Prerequisite for S1.2, with S0.11e-b
  and S0.11e-c.
- Branch: `feat/S0.11e-a-model-load`.
- Load one Hugging Face causal LM and its tokenizer.
  `ModelConfig.policy_model_id` is the id. `policy_model_revision` is a
  pinned revision: a 40-character lowercase commit SHA. The loader
  rejects any other string, including `main`. `ModelConfig.dtype` is
  `float32`, `float16`, or `bfloat16`, and the loader passes it to
  `from_pretrained`.
- Pad and EOS ids come from the tokenizer and the generation config.
  The EOS is the token the chat template writes at the end of a turn.
  Qwen2.5-Instruct ends a turn with `<|im_end|>`. The loader checks the
  rendered template. It does not hardcode that string, and it does not
  take the first or last entry of `generation_config.eos_token_id`.
- The chat template builds the prompt ids. The completion mask is the
  SFT/DPO rule: 0 on that prompt prefix and on padding. The kept
  targets are `completion_mask[:, 1:]`.
- Dropout is disabled in the policy. The reference is
  `frozen_reference_copy` of that policy.
- Tests build a tiny model with `save_pretrained` into `tmp_path` and a
  local tokenizer whose `chat_template` is a string. They do not use
  the network. A download of the real model is `@pytest.mark.slow` and
  is skipped by default.
- Notes:
  - 2026-11-10. Added on PR #30, before merge, as one item with the
    dataset slice. Not implemented in that PR. `run-dpo --tiny` still
    builds `tiny_causal_lm` and reads `TINY_DPO_PAIRS`. It does not
    load a model id. The dataset half is S0.11e-b. The command flags
    are S0.11e-c.
  - 2026-11-11. `PPOTrainer.train_step` puts the policy and the value
    head in `.train()` and the reference in `.eval()`.
    `DPOTrainer.train_step` does the same for the policy and the
    reference. `tiny_causal_lm` sets `attention_dropout` to 0.0 and has
    no dropout modules, so equal weights still give a PPO ratio of 1,
    a KL of 0 for k2 and k3, and a DPO loss of ln 2. A real model with
    dropout will not. The real-model path must disable dropout in the
    policy or those step-0 checks fail. `run-ppo --tiny` and
    `run-dpo --tiny` still build `tiny_causal_lm` and do not load a
    model id.
  - 2026-11-30. `frozen_reference_copy` lives in `repro.py`. This item
    calls it. It does not change `train_step`.
  - 2026-11-30. `load_policy` is `src/rlpost/hf_load.py`. It reads
    `policy_model_id`, `policy_model_revision`, and `dtype`. The
    revision must be 40 lowercase hex characters. `main` and the empty
    default raise before `from_pretrained`. `dtype` is passed as the
    `dtype` argument. No second model was loaded. Dropout is
    disabled first, then the reference is `frozen_reference_copy` of
    that policy.
    Pad ids that disagree raise. A missing pad raises. The pad is not
    set equal to the eos. The turn EOS is the rightmost eos candidate
    in the chat template's shared suffix. The suffix is the common
    tail of two completed turns, `alpha` and `beta`. A suffix with no
    candidate raises. The loader does not hardcode `<|im_end|>`.
    Llama copies `attention_dropout` onto each attention module at
    init and reads that float in train mode. Setting `nn.Dropout.p`
    to 0 does not change it, and writing the config after init does
    not update the copy. `disable_policy_dropout` zeros the config
    fields, those module attributes, and `nn.Dropout.p`.
    The offline tests save a tiny Llama with `attention_dropout` 0.5
    and a WordLevel tokenizer whose `chat_template` is a string. Two
    `train()` forwards of that file disagree. After `load_policy` they
    agree, and the loaded attention dropout is 0. With a nonempty
    completion mask, `train_token_step` loss is ln 2 within absolute
    tolerance 1e-6 and the margin is 0. A second load, so that DPO
    step cannot move the weights, gives a PPO ratio of 1 on the
    response mask and `kl_divergence` 0.0. Prompt tokens from the
    chat template are 0 in `completion_mask` and 1 in `attention_mask`.
    `collate_chat_completions` is not wired into the commands.
    The download branch in `DPOTrainer.__init__` was still present
    at this point. The next note deletes it.
    Pytest on 2026-11-30, `.venv`, torch 2.15.0+cpu: 251 passed.
    `pytest --collect-only -q` lists per-file counts that sum to 251.
    `pytest -q` exited 0 and printed 251 progress marks. It did not
    print its own duration line. `/usr/bin/time` reported 111.83s.
    Ruff check and ruff format check pass. One test is
    `@pytest.mark.slow`. The default command does not collect it.
    That test would download `Qwen/Qwen2.5-0.5B-Instruct` at
    `7ae557604adf67be50417f59c2c2f167def9a775` and check that the
    turn token is `<|im_end|>`. It was not run. The default suite
    does not prove that string.
  - 2026-11-30. The `from_pretrained` branch in `DPOTrainer.__init__`
    is deleted. That branch used `trust_remote_code=True`, passed no
    revision, set a missing pad equal to the eos, loaded a second
    model from `reference_model_id`, and left dropout on. `DPOTrainer`
    now requires `policy_model`, `reference_model`, and `tokenizer`.
    `load_policy` is the only `from_pretrained` in `src/`. `PPOTrainer`
    already required its modules. The SFT engine, the reward engine,
    and the CLI have no `from_pretrained` and no `trust_remote_code`.
    The `__main__` block in `dpo_engine.py` that called the download
    path is deleted.
    `reference_model_id` is removed from `ModelConfig`, both YAML
    files, `toy_mode`, `default_config`, and the tiny command configs.
    The reference is always `frozen_reference_copy` of the policy.
    `configs/default.yaml` names `Qwen/Qwen2.5-0.5B-Instruct` at
    `7ae557604adf67be50417f59c2c2f167def9a775`. That value is the
    `sha` field of
    `https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct`,
    looked up on 2026-11-30. `lastModified` was
    `2024-09-25T12:32:56.000Z`. `gated` was false. The commands do
    not call `load_policy` on that id. That wiring is S0.11e-c.
    `configs/toy.yaml` keeps `policy_model_revision: ""`.
    `load_policy` rejects that empty string before `from_pretrained`.
    Pytest on 2026-11-30, `.venv`, torch 2.15.0+cpu: 257 passed.
    `pytest --collect-only -q` lists per-file counts that sum to 257.
    `pytest -q` exited 0 and printed 257 progress marks. It did not
    print its own duration line. `/usr/bin/time` reported 206.96s.
    Ruff check and ruff format check pass. The slow Qwen test is
    still not in that count and was not run.

### [x] S0.11e-b Dataset loading
- Depends on: S0.11e-a.
- Branch: `feat/S0.11e-b-dataset-load`.
- One preference loader, `load_preferences`. It parses
  `Anthropic/hh-rlhf` transcripts into prompt messages, a chosen
  assistant turn, and a rejected assistant turn. `prompts` is those
  rows with the completions removed.
- The train slice and the held-out set are one seeded shuffle of every
  index in one Hub split. Rows are parsed in that order until
  `slice_size + held_out_size` are kept. The recorded fields are the
  dataset id, the revision SHA, the split, `slice_size`,
  `held_out_size`, and `TrainingConfig.seed`.
- A row is dropped and counted when it does not parse, the prompt
  prefix differs, a completion is empty or whitespace, the two
  completions are identical, or the chat-template prompt or either
  completion is longer than `max_seq_length`. It is not truncated.
  Drop counts cover the examined rows only.
  `collate_chat_completions` still slices.
- The CLI does not call the loader. That wiring is S0.11e-c.
- Notes:
  - 2026-11-10. `run-dpo --tiny` reads the fixed string list
    `TINY_DPO_PAIRS`. That list is not a dataset split. `run-ppo`
    on that date did not train. S0.11b later trained it on
    `TINY_PPO_PROMPTS`, which is also a fixed string list.
  - 2026-11-12. There is no shuffled training `DataLoader`. The
    generator-state note on S0.11d stays for this loader. The tiny
    loops sample with the Python, NumPy, and torch RNGs the checkpoint
    already saves.
  - 2026-11-30. Truncation to `max_length` can cut the completion's
    EOS token. `collate_chat_completions` currently slices the prompt
    ids and the full row with `[:max_length]`. This loader must not
    keep an over-length row by that slice. It drops the row or flags
    it. A kept row still contains the turn-ending token the chat
    template wrote.
  - 2026-12-10. `load_preferences` in `src/rlpost/dataset.py` is the
    loader. The dataset id is `Anthropic/hh-rlhf`. The revision
    `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa` is the `sha` field of
    `https://huggingface.co/api/datasets/Anthropic/hh-rlhf`, looked
    up on 2026-12-10. `lastModified` was `2023-05-26T18:47:34.000Z`.
    `gated` was false. The datasets server on that date reported
    `chosen` and `rejected` strings: train 160800 rows, test 8552.
    Those strings are `\n\nHuman:` / `\n\nAssistant:` transcripts.
    Conversational copies on the Hub
    (`trl-internal-testing/hh-rlhf-trl-style` and
    `Archangel-system/hh-rlhf-dpo-native`) were not used. This repo
    parses the original transcripts. Contents are not stripped.
    `load_hub_split` passes `data_files` for `harmless-base`,
    `helpful-base`, `helpful-online`, and
    `helpful-rejection-sampled`. `red-team-attempts` is a different
    schema and is not requested. For this id the split must be
    `train` or `test`. The held-out set is not that `test` split.
    Both sets are carved from whichever split was loaded.
    `dataset_size` is removed from `DatasetConfig`, both YAML files,
    `toy_mode`, and `default_config`. A YAML file that still sets it
    raises. `slice_size` and `held_out_size` are required and must
    be >= 1. The stored values are 1024 and 128 in both YAML files.
    Those are not a measured sample of how many rows survive the
    length check. `max_seq_length` is still 256 in the toy config
    and 512 in the default config, so the kept rows can differ.
    Indexes are shuffled with `random.Random(TrainingConfig.seed)`
    before any row is parsed. Rows are then parsed in that order
    until `slice_size + held_out_size` are kept. Rows after that
    point are not parsed and are not tokenized. Drop counts cover
    the examined rows only. `rows_seen` is the length of the frame.
    `rows_examined` is how many rows were parsed. If the walk ends
    with fewer kept rows than that sum, `load_preferences` raises
    `ValueError` and names the sizes, the kept count, `rows_seen`,
    `rows_examined`, and the five drop counts. `unparsed`,
    `mismatched_prefix`, `empty_completion`, `identical`, and
    `over_length` are separate counts. A row is only one of them.
    An empty or whitespace-only chosen or rejected completion is
    `empty_completion` (`str.strip`). Identical final assistant text
    is `identical` (exact `==`). A blank pair is `empty_completion`
    only. The shuffle does not sort the draw and it does not touch
    the global Python, NumPy, or torch RNGs. There is no training
    `DataLoader`.
    The length check calls `chat_prompt_ids` and
    `chat_completion_ids`. Those lists are not sliced. A row is
    dropped when the prompt or either completion is longer than
    `max_seq_length`. A row of exactly that length is kept.
    `collate_chat_completions` still slices with `[:max_length]`.
    Kept rows store messages, not token ids.
    `prompts("train")` is the prompt-only view. `prompts("held_out")`
    is the same view of the carve-out. PPO would read the train
    view. The commands do not.
    The revision check lives in the loader, not in pydantic, so
    `main` can still be assigned and then the loader raises before
    `load_dataset`. An empty string and an uppercase SHA do too.
    `preprocessing_num_workers` is `num_proc` when it is above 0
    and is omitted at 0. `trust_remote_code` is not passed.
    Passing `rows` skips `load_dataset`. The SHA is still required,
    and the record still comes from the config.
    `write_dataset_run` writes `{output_dir}/run.json` with
    `dataset_name`, `dataset_revision`, `dataset_split`,
    `slice_size`, `held_out_size`, `seed`, `max_seq_length`,
    `rows_seen`, `rows_examined`, `unparsed`, `mismatched_prefix`,
    `empty_completion`, `identical`, `over_length`, `train_rows`,
    and `held_out_rows`. Drop counts cover the examined rows only.
    The write is a temp file, an `fsync`, and `os.replace`. The CLI
    does not call
    `load_preferences` or `write_dataset_run`. `--tiny` still uses
    `TINY_DPO_PAIRS` and `TINY_PPO_PROMPTS`.
    Offline tests build transcripts with `Dataset.from_list` and
    with JSONL in `tmp_path`. They include a multi-turn prompt, a
    mismatched prefix, an identical pair, an empty completion, a
    whitespace-only completion, and an over-length row. One test
    wraps `apply_chat_template` and checks that rows past a full
    slice and held-out set are not tokenized. The same seed draws
    the same rows. The real download
    is `@pytest.mark.slow` and was not run. It would assert that
    the pinned train files have 160800 rows. That length is the
    datasets-server count from the lookup, not a measurement from
    this suite. How many of those rows fit the Qwen chat template
    at `max_seq_length` 512 was not measured.
    Pytest on 2026-12-10, `.venv`, Python 3.12.3, torch 2.15.0+cpu:
    277 passed. `pytest --collect-only -q` lists per-file counts
    that sum to 277. `pytest -q` exited 0 and printed 277 progress
    marks. It did not print its own duration line. `/usr/bin/time`
    reported 105.78s. Ruff check and ruff format check pass. Two
    tests are
    `@pytest.mark.slow`. The default command does not collect
    them. The Qwen download and the HH-RLHF download were not run.

### S0.11e-c Wire the loaders into the commands
- Depends on: S0.11e-a and S0.11e-b.
- Too big for one PR. Split on 2026-12-20 into S0.11e-c1 (SFT, the
  reward model, and DPO) and S0.11e-c2 (PPO). Each sub-item is one PR.
- The notes that were on this item now sit on the sub-item that owns
  them. Notes that apply to both stay here.
- Notes:
  - 2026-11-19. `use_peft_lora`, `lora_rank`, `lora_alpha`,
    `lora_dropout`, and `lora_target_modules` are removed from
    `ModelConfig`, `toy_mode`, `default_config`, and both YAML files.
    Nothing read them. The `[lora]` extra is removed. Nothing imports
    peft. Re-add LoRA only together with code that applies it and a
    test that only the adapter weights change. That is not part of
    S0.11e-a, S0.11e-b, S0.11e-c1, or S0.11e-c2.

### [x] S0.11e-c1 Wire the loaders into SFT, the reward model, and DPO
- Depends on: S0.11e-a and S0.11e-b.
- Branch: `feat/S0.11e-c1-wiring`.
- `train-sft`, `train-reward`, and `run-dpo` take `--model` (through
  `load_policy`) and `--dataset` (through `load_preferences`), and keep
  `--tiny`.
- SFT trains on the prompt plus the chosen completion. Batches use
  `collate_chat_completions`. The S0.11e-b drop rules mean no kept row
  is cut by that collator's slice.
- `run.json` records the git SHA and a dirty flag; the torch,
  transformers, and trl versions; the model id and revision; the
  dataset id, revision, and split; the slice and held-out sizes; the
  seed; every drop counter and `rows_examined`; the dtype; and the
  device. Final metrics come from the run. None are typed.
- The identical-pair check compares stripped text
  (`chosen.strip() == rejected.strip()`), with a test.
- End-to-end CPU tests, offline: the tiny Hugging Face model saved to
  `tmp_path` and local HH-format rows. Each command runs N steps,
  resumes in a fresh process, and equals an uninterrupted 2N run. The
  real Qwen plus HH-RLHF run is `@pytest.mark.slow` only.
- Each new config field comes with code that reads it and a test.
  `extra="forbid"` stays.
- Notes:
  - 2026-11-12. `SFTTrainer` (Hugging Face `Trainer`),
    `sft_training_arguments`, the eval wiring, `load_model_with_lora`,
    `RewardModelTrainer` and `load_reward_model_with_lora`, both
    module `__main__` download blocks, `get_dataloader`, and
    `IgnorePaddingLabelCollator` were deleted. `run_sft_training` and
    `run_reward_training` are the only SFT and reward training code.
    Build the real model and data path on those loops. Do not bring
    back a Hugging Face `Trainer`. `SFTTrainer.train` masked only
    padding, so prompt tokens were trained, and it did not call
    `seed_everything` or the checkpoint helpers.
    `[project.optional-dependencies] train` is gone. Nothing in the
    package imports accelerate. `requirements-cpu.txt` still pins
    `accelerate==1.15.0` because trl requires it.
    `warmup_ratio` is removed from `OptimizationConfig`, `toy_mode`,
    `default_config`, and both YAML files. It was accepted and ignored.
    A per-call `ceil(ratio * n_steps)` schedule would break the exact
    4-step versus 2-plus-2 resume.
  - 2026-11-30. S0.11e-a deleted the `from_pretrained` branch in
    `DPOTrainer.__init__`. The trainer requires the policy, the
    reference, and the tokenizer. `load_policy` is the only
    `from_pretrained` in `src/`. This item calls `load_policy` and
    passes those three objects. It does not put a download back on
    the trainer. `reference_model_id` is gone. The reference passed
    in is `frozen_reference_copy` of the loaded policy.
    `configs/default.yaml` already names
    `Qwen/Qwen2.5-0.5B-Instruct` at
    `7ae557604adf67be50417f59c2c2f167def9a775`. The commands still
    do not load it. `configs/toy.yaml` still has an empty revision,
    and `load_policy` rejects that.
  - 2026-12-10. On the PR #35 review: the identical check compares
    exact strings, so `yes` and `yes ` count as a valid pair. That
    pair only teaches a trailing space. Compare stripped text. This
    item does that.
  - 2026-12-20. The commands are `train-sft`, `train-reward`, and
    `run-dpo`. The review's `run-sft` is `train-sft`. Each takes
    `--tiny`, or `--model`, `--dataset`, and `--config` together.
    Any other mix raises `typer.BadParameter` before a model is built
    and writes no `run.json`. `--config` is a `TrainingConfig` YAML.
    It was added because the revision pins, the dtype, the split, the
    slice sizes, `max_seq_length`, and the optimizer have to come from
    somewhere, and a flag per field would duplicate the config.
    `--model` replaces `policy_model_id` and `--dataset` replaces
    `dataset_name`. Everything else stays as the YAML has it.
    `--seed` and `--batch-size` now default to `None`. With `--tiny`
    that is 42 and 4, as before. With `--model` it is the YAML value.
    No config field was added. `extra="forbid"` is unchanged.
  - 2026-12-20. One training path per method. `run_sft_training`,
    `run_reward_training`, and `run_dpo_training` take the rows and a
    collator from `src/rlpost/batching.py`. `--tiny` passes
    `string_completions` or `string_pairs`, which call the same
    `collate_completions` / `collate_preference_pairs` as before.
    `--model` passes `chat_completions` or `chat_pairs`, which call
    `collate_chat_completions`. The loops no longer take a tokenizer.
    `run_dpo_training` calls `train_token_step` on the collated batch.
    The string `train_step` is unchanged and still tested. Batches are
    `repro.sample_batch_indices`, the same three RNG draws the three
    per-engine samplers made. Those samplers are deleted.
  - 2026-12-20. SFT trains on the chat-template prompt plus the
    chosen completion. The rejected completion is not read.
    `data_loss_before` and `data_loss_after` are now measured on
    `eval_rows`: every tiny row with `--tiny`, the held-out set with
    `--model`. The NLL is summed over every completion token and
    divided by their count, in batches of `dataset.batch_size`, so it
    does not depend on the batch split. The reward margins use the
    same rows. `run.json` gains `eval_rows`, the count.
  - 2026-12-20. The reward model for `--model` is
    `CausalLMRewardModel` in `reward_engine.py`. It runs the loaded
    policy's `base_model` (no LM head, so no `[B, T, V]` logits) and
    applies a `hidden_size -> 1` head to the last attended token of
    each right-padded row. For a kept chat row that token is the turn
    ending. The head is built with `nn.utils.skip_init`. Its weight is
    `N(0, 1/hidden_size)` from a `torch.Generator` seeded with
    `TrainingConfig.seed`, and the bias is 0. A test caught that a
    plain `nn.Linear` drew from the global torch RNG before the
    overwrite. Both the backbone and the head are in the `reward`
    checkpoint. S0.11e-c2 loads that file for PPO.
  - 2026-12-20. `run-dpo --model` passes the reference `load_policy`
    froze. A fresh `run_dpo_training` replaces it with a copy taken
    after `seed_everything`, as on the tiny path. `train-sft` and
    `train-reward` do not use the reference. The CLI drops it, but
    `load_policy` still makes it, so a load briefly holds two copies
    of the weights. Not measured. Worth a `load_policy` option before
    the 0.5B run on the L4 if memory is tight.
  - 2026-12-20. `run.json` has `provenance` and `source` on both
    paths. `provenance` is `git_sha` and `git_dirty` from
    `git rev-parse HEAD` and `git status --porcelain` in the
    package's own directory, the torch, transformers, and trl versions
    from `importlib.metadata`, and the device and dtype of the first
    parameter. `git_dirty` counts untracked files `.gitignore` does
    not cover. Outside a checkout both git fields are `None`. trl is a
    test extra, so its version is `None` when it is not installed.
    `source` is `{"kind": "tiny"}`, or the model id, revision, dtype,
    `model_is_local_dir`, and `dataset_run_record` with every drop
    counter and `rows_examined`. `from_pretrained` does not check a
    revision against a local directory. For a local id the recorded
    revision is what was passed. `write_dataset_run` is still not
    called by the commands. Its record is nested under `source`.
  - 2026-12-20. A local directory works for `--dataset` with no new
    code: `load_hub_split` passes it to `load_dataset` with the split
    and the revision, and `data_files` only for the HH-RLHF id. The
    offline tests use `tmp_path/data/train.jsonl`.
  - 2026-12-20. The identical check is
    `chosen_text.strip() == rejected_text.strip()`. The test that
    asserted `yes` against `yes ` was kept now asserts it is dropped.
  - 2026-12-20. Tests. `tests/test_hf_cli.py` saves a tiny Llama with
    `attention_dropout` 0.5 and writes ten HH-format rows: eight
    usable, one multi-turn, one identical after stripping, and one
    past `max_seq_length` 64. With seed 7 the walk examines all ten,
    keeps six for the slice and two held out, and counts one
    `identical` and one `over_length`. The test also checks the record
    against `load_preferences` run in its own process. For each of the
    three commands, one process takes 4 steps, another takes 2 and
    writes a checkpoint, and a fresh process resumes for 2 more.
    Losses and metrics use `==`. Weights use `torch.equal`. The first
    `run-dpo` loss is ln 2 within `1e-6`, so dropout is off on that
    path. The resumed SFT `data_loss_before` equals the half run's
    `data_loss_after`, and the same for the reward margin. The SFT
    held-out NLL falls over 4 steps at learning rate `1e-2`. That rate
    is set in the test YAML and is not tuned. `tests/test_batching.py`
    covers the collators, `sample_batch_indices`, and the reward head.
    `tests/test_provenance.py` builds a git repository in `tmp_path`.
    The Qwen plus HH-RLHF `run-dpo` test is `@pytest.mark.slow` and
    was not run.
  - 2026-12-20. `log_to_wandb` was read by DPO and PPO only.
    `run_sft_training` and `run_reward_training` did not read it, and
    both YAML files set it to true, so with `--config` it did nothing
    on those two commands. Nothing in `src/` called `wandb.init`, so
    with wandb installed `run-dpo --model` would have called
    `wandb.log` with no run. On the PR #36 review W&B was removed, not
    wired. `log_to_wandb` is gone from `TrainingConfig`, `toy_mode`,
    `default_config`, both YAML files, and the four tiny configs. The
    wandb import, `wandb.log`, and `wandb.define_metric` are gone from
    `dpo_engine.py` and `ppo_engine.py`, with `PPOTrainer.use_wandb`.
    With `extra="forbid"`, a YAML or a constructor that still sets
    `log_to_wandb` raises, and a test checks both. The two tests that
    checked `wandb.log` calls were deleted with the code. Per-step
    metrics stay in `run.json`. `git grep -n -w wandb -- src configs
    pyproject.toml` returns nothing. See the S1.2 note.
  - Pytest on 2026-12-20, `.venv`, Python 3.12.3: 301 passed.
    `pytest --collect-only -q` lists per-file counts that sum to 301.
    `pytest -q` exited 0 and printed 301 progress marks. The shell
    clock around it read 188.1s. Ruff check and ruff format check
    pass. That run was in a cloud container, not the i9. The CPU
    wheel index was not reachable there, so torch was the PyPI
    `2.15.0` build (`+cu132`) on CPU. Every other pin was
    `requirements-cpu.txt`. The same tree on `main` gave 277 passed
    in 139.5s on that machine, so the 24 new tests cost about 49s.
    Most of that is nine fresh `--model` processes. CI runs the
    `+cpu` wheel. Three tests are `@pytest.mark.slow` and were not
    run: the Qwen download, the HH-RLHF download, and `run-dpo` on
    both.
  - Pytest after the W&B removal, 2026-12-20, same machine and venv:
    300 passed. Two `wandb.log` tests left with the code, and one
    test that `log_to_wandb` raises was added. The per-file counts sum
    to 300. `pytest -q` exited 0 and printed 300 progress marks. The
    shell clock read 198.3s. Ruff check and ruff format check pass.

### [ ] S0.11e-c2 Wire the loaders into PPO
- Depends on: S0.11e-c1, because PPO needs a reward model from
  `train-reward`.
- `run-ppo` takes `--model` and `--dataset` and keeps `--tiny`. The
  prompts are the `prompts("train")` view of `load_preferences`.
- The reward model is loaded from a `train-reward` output directory.
  `run.json` records that path, and the model revision from that
  directory's own `run.json`.
- `train_step` uses the reference log-probs stored on the rollout and
  does not forward the frozen reference again. A test checks on CPU
  that the stored values equal the recomputed ones exactly.
- Notes:
  - 2026-11-11. Not done here. `PPOTrainer.train_step` forwards the
    frozen reference and gathers log-probs again. `generate_rollout`
    already stores `logprobs_reference` with shape `[B, R]`. `R` is
    `max_response_length`, pad columns included. Each value is
    `gather_logprobs(logits / temperature)` on the packed forward,
    with the same attention mask `train_step` builds. On the response
    tokens the KL mean keeps, the stored values and that second
    gather are the same numbers. Use the stored values. The update
    then does one fewer reference forward. `frozen_reference_copy`
    still lived in `dpo_engine.py` when this note was written.
    S0.11d moved it to `repro.py`. `train_step` still forwards the
    reference. The stored `[B, R]` log-probs are still unused.
  - 2026-11-30. `missing_eos_penalty` stays a `RolloutGenerator`
    argument. S0.11d left the decision of whether it becomes a config
    field to S0.11e. This split does not add the field.

### [x] S0.9 Delete the orphaned distributed scaffolding
- Branch: `chore/S0.9-delete-distributed`.
- Nothing calls this code after S0.4. Stage 2 will build rollout and weight-sync
  distribution from scratch.
- Delete `src/rlhf_platform/distributed/topology.py`, `comm_hooks.py`, `async_io.py`,
  `scripts/simulate_runtime.py`, `configs/cluster_topology.yaml`, and `docs/design.md`.
- Remove the mock-topology sections of `docs/core/ARCHITECTURE.md` and `scripts/README.md`.
- Remove the README line that points at `docs/design.md`.
- Remove tests that only exist for the deleted code.
- Remove topology fields from config if nothing else reads them.
- After this item, `git grep -i "asymmetric\|topology\|10,000\|petascale"` returns only
  this file.
- Notes:
  - Previously scoped as "test or delete": a gloo process-group split on 2–4 CPU ranks,
    or remove `comm_hooks.py` and `async_io.py`, and delete `scripts/simulate_runtime.py`
    if real tests replaced it. 2026-10-30 owner decision: delete. Do not add a CPU
    process-group test for this scaffolding.
  - 2026-10-30: `comm_hooks.py` imported `ddp_comm_hook`, which torch 2.15 does not export.
    S0.3 removed that unused import. The module still has no test that runs a real hook.
  - 2026-10-30, once collection worked: `RolloutBuffer.add` called `pin_memory()` and raised
    `Cannot access accelerator device when none is available` on CPU torch.
    `RolloutGenerator._sample_token` returned `squeeze(-1)`, so each token was 1-D and
    `torch.cat(..., dim=1)` raised `IndexError`. Both are code bugs. Fixed: pin only when
    `torch.cuda.is_available()`, and keep sampled tokens shaped `[batch, 1]`.
    `tests/test_rollout.py` then passed (3 tests). `tests/test_topology.py` passed.
  - Done. Deleted `distributed/topology.py`, `comm_hooks.py`, `async_io.py`, and the
    package `__init__.py`. Also deleted `scripts/simulate_runtime.py`,
    `configs/cluster_topology.yaml`, `docs/design.md`, and `tests/test_topology.py`.
    `rlhf_platform` no longer lists `distributed`.
  - `TrainingConfig` has no field that only those modules read. `num_gpus`, `use_fsdp`,
    `use_deepspeed`, and `deepspeed_config` stay. `tests/test_config.py` and the config
    constructors set them. The cluster YAML was the only topology config.
  - `NCCLProfiler` and `DistributedMetricsCollector` remain in `utils/telemetry.py`.
    Nothing calls them. They were not in the delete list. Stage 2 does not extend them.
  - S0.9b removes those two classes, the four fields, and `configs/deepspeed_zero3.yaml`.
  - The two deleted tests were passing:
    `test_load_topology_from_yaml_loads_model_placements` and
    `test_topology_validate_rejects_conflicting_assignments`. The 11 failures under
    S0.6 are unchanged.
  - CPU pytest on this branch, `.venv`, torch 2.15.0+cpu, `PYTHONPATH=src`,
    `pytest -m "not slow and not gpu"`: 80 collected, 69 passed, 11 failed, in 18.20s.
    `.venv/bin/ruff check .` and `.venv/bin/ruff format --check .` pass.
  - `git grep -i "asymmetric\|topology\|10,000\|petascale"` returns only this file.

### [x] S0.9b Remove unused distributed config and telemetry
- Depends on: S0.9.
- Branch: `chore/S0.9b-drop-unused-distributed`.
- Remove `NCCLProfiler` and `DistributedMetricsCollector` from `utils/telemetry.py`.
- Remove `TrainingConfig` fields `num_gpus`, `use_fsdp`, `use_deepspeed`, and `deepspeed_config`.
- Delete `configs/deepspeed_zero3.yaml`.
- Notes:
  - 2026-10-30 caller check on `main` (`c6dd07d`) before deletion. Nothing outside
    `tests/test_config.py` reads the four fields. `TrainingConfig.toy_mode`,
    `TrainingConfig.default_config`, `configs/toy.yaml`, and `configs/default.yaml`
    set them. No trainer, CLI command, or engine reads the attributes.
    `NCCLProfiler` and `DistributedMetricsCollector` have no callers. Nothing opens
    `configs/deepspeed_zero3.yaml`. `default_config()` and `configs/default.yaml`
    only store that path.
  - Done. Removed the two classes and the `torch` and `torch.distributed` imports
    that only they used. `RankAwareTelemetry` stays. Removed the four fields,
    the same arguments in `toy_mode()` and `default_config()`, and the same keys
    in `configs/toy.yaml` and `configs/default.yaml`. Deleted
    `configs/deepspeed_zero3.yaml`.
  - `test_deepspeed_config_requirement` only asserted those fields, so it is
    gone. The YAML load tests pointed at `parent.parent.parent`
    (`/home/min/configs/`) and never opened the repo files. They now open
    `configs/toy.yaml` and `configs/default.yaml`.
  - CPU pytest on this branch, `.venv`, torch 2.15.0+cpu, `PYTHONPATH=src`,
    `pytest -m "not slow and not gpu"`: 79 collected, 68 passed, 11 failed, in
    21.00s. The 11 names are the ones already listed under S0.6. The passing
    test that left with the fields is `test_deepspeed_config_requirement`.
    `.venv/bin/ruff check .` and `.venv/bin/ruff format --check .` pass.
  - The optional `deepspeed` extra in `pyproject.toml` is unchanged. Nothing
    imports DeepSpeed. `docs/operations/setup.md` and
    `docs/operations/system_design.md` still describe an NCCL install. They do
    not name these classes or this YAML.

### [x] S0.9c Docs truth pass
- Depends on: S0.9b.
- Branch: `docs/S0.9c-docs-truth`.
- Remove the optional `deepspeed` extra from `pyproject.toml`.
- Delete `docs/operations/setup.md` and `docs/operations/system_design.md`.
  They describe multi-node SLURM, Kubernetes, and NCCL setup this repo never had.
- Fix links to those files in `docs/index.md`, `README.md`, and
  `docs/governance/contributing.md`.
- In the PR, list every production, scale, or hardware claim in
  `docs/core/philosophy.md`, `docs/governance/security.md`,
  `docs/educational_deepdive.md`, `docs/DEVELOPMENT.md`, and `docs/index.md`
  that no code or result file supports, and propose delete or rewrite per file.
  Do not edit those claims in this item.
- After the owner decision below, `git grep -i "production\|petascale\|multi-node\|slurm\|kubernetes\|infiniband\|deepspeed"`
  matches this file, and `LICENSE` where the Apache-2.0 text says "reproduction".
- Notes:
  - 2026-10-30: `origin/main` is `96a648c` (PR #14). S0.9b is on main. This branch
    starts there.
  - Done. `fbcc8a7` removes the optional extra. The same pin, `deepspeed==0.10.1`,
    was in `requirements.txt`, `requirements-fine-tune.txt`, and
    `requirements-reward.txt`. Nothing imports DeepSpeed, so those pins are gone
    too. The project description now matches the README scope. It does not say
    production-grade or multi-node.
  - `3cbd7b5` deletes the two operations docs. README had no link to them.
    `docs/index.md` drops the two table rows and nothing else.
    `docs/governance/contributing.md` no longer names `docs/operations/setup.md`.
    New command-line options are documented in `scripts/README.md` only.
  - `docs/core/ARCHITECTURE.md` no longer spells the ZeRO-3 filename. The S0.9b
    notes above still do. That keeps the grep off that page.
  - The claim text in the five files is not rewritten. `docs/index.md` changed
    only by the two deleted rows. `docs/DEVELOPMENT.md` still lists the deleted
    pages in its tree. The delete/rewrite proposal is in the PR.
  - `git grep -i "slurm\|kubernetes\|infiniband\|multi-node\|deepspeed"` returns
    this file and `docs/core/philosophy.md` only. The other four files in the
    claim list do not contain those strings. Their unsupported claims use other
    words, including production, CUDA, and 100% type coverage.
  - CPU pytest on this branch, `.venv`, torch 2.15.0+cpu, `PYTHONPATH=src`,
    `pytest -m "not slow and not gpu"`: 79 collected, 68 passed, 11 failed, in
    19.76s. The 11 names are the ones already listed under S0.6. No other test
    failed. `.venv/bin/ruff check .` and `.venv/bin/ruff format --check .` pass.
  - 2026-10-30 owner decision, done on this branch. Deleted
    `docs/core/philosophy.md` and `docs/governance/security.md` (`116dd75`).
    `docs/index.md` drops those two rows and nothing else. Added root
    `SECURITY.md`: report through GitHub private vulnerability reporting or a
    GitHub issue. Research codebase, no security guarantees, no feature claims.
  - `df564d9` rewrites `docs/educational_deepdive.md`. The literature sections
    and the four paper references stay. The notebook inventory, the cluster-scale
    section, and the sentence that called `src/rlhf_platform/` a production
    implementation are gone. `docs/DEVELOPMENT.md` now matches the one CPU CI
    job: Python 3.11+ in `pyproject.toml`, Python 3.12 in CI because of the
    numpy pin, CPU torch, ruff, `pytest -q`, and the cu126 wheel for Pascal
    (sm_61). The clone URL is `https://github.com/Mattral/rlpost`.
  - `587df62` removes the word production from the files that still had it
    outside this roadmap. `TrainingConfig.default_config` and
    `configs/default.yaml` use `rlhf_default_run` and `./outputs/default_run`.
    The module docstring, the `test_default_config` docstring, and the purpose
    sentence in `docs/governance/contributing.md` changed with them. Tests do
    not assert the old run name.
  - `git grep -i "production\|petascale\|multi-node\|slurm\|kubernetes\|infiniband\|deepspeed"`
    returns this file and `LICENSE`. Every `LICENSE` hit is the substring inside
    "reproduction" in the Apache-2.0 text. That file was not edited.
  - CPU pytest after the decision, same command: 79 collected, 68 passed,
    11 failed, in 20.40s. The 11 names are unchanged. Ruff check and format
    check pass.
  - `a90d4de` rewrites `docs/governance/contributing.md` (27 lines). It names
    the CPU job (`ruff check`, `ruff format --check`, `pytest -q`), branching
    from `main`, one roadmap item per PR, Conventional Commits, a `ROADMAP.md`
    update on every PR, and result files under `benchmarks/results/`. The same
    commit drops the unused mypy extra, the `[tool.mypy]` table, and the
    `.mypy_cache/` ignore. `git grep -i "enterprise\|gatekeep\|mypy\|bandit\|pre-commit\|release/"`
    matches only this file.
  - CPU pytest after that rewrite: 79 collected, 68 passed, 11 failed. The 11
    names are unchanged. Ruff check and format check pass.

### [x] S0.10 P2000 CUDA smoke test (optional)
- Use the cu126 wheel, fp32, a tiny model, and run 20 steps each of SFT, DPO and PPO.
- This catches device and dtype bugs only. **It is not a benchmark.**
- Branch: `test/S0.10-p2000-smoke`. PR #37.
- Notes:
  - 2026-11-02: the cu126 index has no torch 2.15.0 wheel. The newest stable
    wheel is `torch==2.14.1`. `docs/DEVELOPMENT.md` names that install. The
    package floor stays `torch>=2.15`.
  - 2026-12-21. The cu126 index still has no `torch>=2.15` wheel. The smoke
    used `torch==2.14.1+cu126` in a gitignored `.venv-cu126`. The package
    floor at the smoke was `torch>=2.15`. Quadro P2000, driver 553.09, 5120 MiB,
    compute capability (6, 1), torch CUDA 12.6. Smoke test, not a benchmark.
    `pytest -q` in `.venv-cu126` on that wheel exited 0 and printed 315
    progress marks. That count is the tree before the meta-device SFT
    test. The suite that matches CI, remeasured the same day on `.venv`
    with `torch==2.15.0+cpu`, has per-file counts summing to 316, and
    `pytest -q` printed 316 progress marks.
  - 2026-12-21. `HuggingFaceTB/SmolLM2-135M-Instruct` at
    `12fd25f77366fa6b3b4b768ec3050bf629380bac`,
    `HuggingFaceTB/SmolLM-135M-Instruct` at
    `b5f4b394abe60fe0e4d666139e57bfce520302a9`, and
    `HuggingFaceTB/SmolLM2-360M-Instruct` at
    `a10cc1512eabd3dde888204e902eca88bddb4951` each have pad id 2 equal to
    the `<|im_end|>` turn EOS. `load_policy` rejects that. They were not
    used. `Qwen/Qwen2.5-0.5B-Instruct` at
    `7ae557604adf67be50417f59c2c2f167def9a775` passes `load_policy`. An
    fp32 policy, reference, and AdamW do not fit in 5 GB, so the smoke
    did not load it.
  - 2026-12-21. The model was the local tiny Llama from
    `tests/hf_fixtures.py` `save_tiny_hf`: 2 layers, hidden 32, vocab 16,
    `max_position_embeddings` 128. The revision string is the local
    fixture `FAKE_SHA` in `tests/hf_fixtures.py`,
    `0123456789abcdef0123456789abcdef01234567`, not a Hub commit.
    `from_pretrained` does
    not check a revision on a local directory. The dataset was
    `Anthropic/hh-rlhf` at `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`,
    dtype float32, seed 7, batch size 1, slice 8, held-out 2,
    `max_seq_length` 64, `preprocessing_num_workers` 0. The WordLevel
    tokenizer maps almost every HH word to unk. 64 train rows were
    examined, 54 were `over_length`, and 8 train plus 2 held-out were
    kept. `train-sft` took 20 steps and then 5 more from that checkpoint
    (step 25). `train-reward` and `run-dpo` took 20 steps each. Losses
    were finite. `provenance.device` was `cuda:0` and the dtype was
    float32. `pin_memory` ran on the CUDA copy. A checkpoint written on
    CUDA loaded into a CPU module and back onto CUDA, and the Adam
    moment tensors were on the parameter device.
  - 2026-12-21. There is no `DataLoader`. The collators build CPU
    tensors. `tensor_to_device` pins a CPU tensor on the way to CUDA.
    `--device` on `train-sft`, `train-reward`, and `run-dpo` defaults
    to `cpu`. `cuda` moves the module before AdamW is built. `run-ppo`
    has no `--device`. PPO was not run. S0.11e-c2 is not done.
  - 2026-12-21. Peak GPU memory during each command, sampled with
    `nvidia-smi --query-gpu=memory.used`: train-sft 1759 MiB, the
    5-step resume 1767 MiB, train-reward 1759 MiB, run-dpo 1759 MiB.
    `torch.cuda.max_memory_allocated` after a reset at the start of
    the command: train-sft 17620992 bytes, the resume 17576448 bytes,
    train-reward 17817600 bytes, run-dpo 18078720 bytes. The
    `nvidia-smi` figure includes the CUDA context. Smoke test, not a
    benchmark. No speed number is recorded.
  - 2026-12-21. That `pytest -q` on `torch==2.14.1+cu126` is the one run
    of this wheel: 315 passed, 0 failed. The package floor is now
    `torch>=2.14`. CI still installs `torch==2.15.0+cpu` from
    `requirements-cpu.txt` and does not run 2.14.1.

---

## Stage 1 — First measured result (owner GPU: Colab Pro L4)

The exit criterion for Stage 1 is one honest, reproducible comparison against TRL, including
whatever it shows.

### [~] S1.1 Pre-registration
Write `docs/PREREGISTRATION.md` **before** any GPU run. It fixes:
- **Model:** Qwen2.5-0.5B-Instruct, unless the owner changes it.
- **Data:** an HH-RLHF slice with fixed held-out split.
- **Seeds:** 3.
- **Budget:** steps / tokens.
- **Metrics:**
  - held-out reward-model score
  - length-controlled win-rate vs the starting policy
  - KL to reference
  - mean response length
  - wall-clock time
  - peak memory
  - generation vs train time per step
- **Pass/fail criteria** for "ours matches TRL", stated in advance.
- Notes:
  - 2026-12-22. Step A scored four reward models on CPU fp32
    (torch 2.15.0+cpu, transformers 5.22.0, 16 threads). The P2000
    was not used. `trust_remote_code` was off. Pairs are
    `load_preferences` on `Anthropic/hh-rlhf` at
    `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`, split `train`, seed 42,
    slice 1024, held-out 256, `max_seq_length` 512. The length filter
    is `Qwen/Qwen2.5-0.5B-Instruct` at
    `7ae557604adf67be50417f59c2c2f167def9a775`. The loader saw 160800
    rows, examined 1416, and kept 256 held-out. Accuracy is strict
    `score(chosen) > score(rejected)`. There were 0 ties, 0 template
    failures, and 0 over-length rows on the reward-model tokenizers.
    The longer character completion wins 131/256 (0.51171875), with 2
    length ties. The file is `benchmarks/results/s1.1-rm-heldout.json`.
  - 2026-12-22. The step-A files stored win counts, not pair bits, and
    `/tmp` had been cleared. Pair bits for GRM-gemma2-2B and Skywork
    Qwen3-0.6B were scored again on the same 256 pairs. The new counts
    matched the original run: GRM 177/256, Skywork-0.6B 167/256, 0
    ties. Load time, score time, peak RSS, and the Pearson
    correlations are the original run. Skywork-1.7B and RM-Gemma-2B
    have no pair bits. Their accuracy intervals are binomial
    bootstraps of the recorded win count (10000 draws, numpy
    `default_rng(20261221)`), not a resample of pairs.
  - 2026-12-22. Paired bootstrap 95% CIs use one shared
    `default_rng(20261221)`, 10000 resamples of the 256 pair bits,
    percentiles 2.5 and 97.5.
    `Ray2333/GRM-gemma2-2B-rewardmodel-ft` at
    `6a6e503f3c03a88e92c34c4e6860045eb88ec6e9`: 177/256 = 0.69140625,
    CI [0.6328125, 0.74609375]. Pearson character
    0.25438438088067583, token 0.23029700863150912 (n=512, chosen and
    rejected pooled). Load 63.38919245000034 s, score
    1264.1342839940007 s, peak RSS 15981940 KiB (15.24 GiB). Batch 2.
    `Skywork/Skywork-Reward-V2-Qwen3-0.6B` at
    `8c14a4e9e6321deaf572544339b16b8d6bbe8886`: 167/256 = 0.65234375,
    CI [0.59375, 0.7109375]. Pearson character 0.30502761878124884,
    token 0.26870507323847814. Load 24.077429478998965 s, score
    604.7103548890009 s, peak RSS 3994492 KiB (3.81 GiB). Batch 8.
    Partly in-distribution on HH-RLHF: SynPref Stage 1 uses Preference
    700K (`hendrydong/preference_700K`), whose card lists HH-RLHF. The
    fraction of the 26M curated mix is not stated.
    `Skywork/Skywork-Reward-V2-Qwen3-1.7B` at
    `e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc`: 167/256 = 0.65234375,
    count-only CI [0.59375, 0.7109375]. Pearson character
    0.276614998013033, token 0.24801890863170428. Load
    39.81720527800098 s, score 1113.632558845 s, peak RSS 10613860 KiB
    (10.12 GiB). Batch 4. Same HH-RLHF caveat.
    `weqweasdas/RM-Gemma-2B` at
    `77461496adb80ef21fc72341aaf1b4f53c440e78`: 148/256 = 0.578125,
    count-only CI [0.515625, 0.640625]. Pearson character
    0.40363178720801146, token 0.3872229234402205. Load
    58.89711026899931 s, score 1237.792943164999 s, peak RSS 15328512
    KiB (14.62 GiB). Batch 2. The card trains on HH-RLHF. The card
    license is empty. The base `google/gemma-2b-it` is Gemma terms.
  - 2026-12-22. Accuracy difference, GRM minus Skywork-0.6B, on that
    same paired bootstrap: 0.0390625 (10/256), CI [-0.0234375,
    0.1015625]. The interval includes 0. The two models are
    statistically indistinguishable on these 256 pairs. McNemar's
    exact two-sided test on the discordant pairs: GRM correct and
    Skywork wrong on 39, GRM wrong and Skywork correct on 29, 68
    discordant, p = 0.2749903961710005. Preference agreement is
    188/256 = 0.734375. That is the two scorers preferring the same
    completion.
  - 2026-12-22. Primary scorer is GRM-gemma2-2B at the SHA above.
    Secondary is Skywork Qwen3-0.6B at the SHA above. The GRM card
    says Apache-2.0. The weights are a Gemma 2 finetune.
    `google/gemma-2-2b-it` is Gemma-licensed and gated. This
    reward-model repo is not gated. The Gemma terms may still apply
    to the weights. bf16 weight bytes are the Hub parameter count
    times 2, not a measured GPU allocation: GRM 5228688384,
    Skywork-0.6B 1192101888, Skywork-1.7B 3441154048, RM-Gemma
    5012348928. Each fits an L4's 24 GB with nothing else loaded.
    Not scored: `internlm/internlm2-1_8b-reward`
    `25f3593492ab4625ce00fce8c5e67802d6e702ca` (auto_map, remote code);
    `llm-blender/PairRM`
    `5b880cc73776ac75a835b3e0bd5169bcb5be013b` (pairwise, card lists
    HH-RLHF); `OpenAssistant/reward-model-deberta-v3-large-v2`
    `c355404efa9ad2ad069f3a197cae0523c14244fc` (MIT, card lists
    HH-RLHF, no chat template);
    `Skywork/Skywork-Reward-V2-Llama-3.2-1B`
    `b755d39d962b7f92117cfe386d8943cf691f16fb` and
    `Skywork/Skywork-Reward-V2-Llama-3.2-3B`
    `beafe5f2e6a275ce8c556f68f2d82de7fefbc3d8` (llama3.2 license, same
    SynPref mix); `Skywork/Skywork-Reward-V2-Qwen3-4B`
    `fd958fef475f323f4e6b195930e3dd918485c668` (4022470656 params,
    outside the band); `RLHFlow/ArmoRM-Llama3-8B-v0.1`
    `eb2676d20da2f2d41082289d23c59b9f7427f955` (remote code, 8B);
    `sfairXC/FsfairX-LLaMA3-RM-v0.1`
    `94fad49f1b3227aa8b566f415a335adb68ec544c` (cc-by-nc-4.0, 8B);
    `eth-nlped/Qwen2.5-1.5B-pedagogical-rewardmodel`
    `b1cf3e323398713e10ed88a4dbfa27f4a8f3b8dc` (task mismatch).
  - 2026-12-22. Step B writes `docs/PREREGISTRATION.md` for DPO only.
    The checklist path above was `benchmarks/PREREG.md`. The win-rate
    line above said "vs SFT"; the baseline is the starting policy, not
    a separately trained SFT. Numeric thresholds in that file are
    marked `PROPOSED, owner approves`. This item stays `[~]` until the
    owner approves those lines. No GPU run has started.
  - 2026-12-22. `scripts/s1_1_rm_heldout.py` writes the pair bits and
    rebuilds `benchmarks/results/s1.1-rm-heldout.json`. Every field is
    `recomputed` or `carried over from the step-A session log (not
    reproducible from the repo)`. Carried-over fields are quoted only
    in these notes.

### [-] S1.2 Benchmark harness
- Split on 2026-12-22 into S1.2a, S1.2b, and S1.2c. The work list is those three items. The notes stay here.
- Notes:
  - 2026-11-04: DPO `train_step` was one pair, shape `[1, T]`. Batched
    collation had to land before this harness.
  - 2026-11-10: S0.11a landed that collation. `train_step` accepts a
    batch. This harness is still unbuilt. The real model id, the
    tokenizer chat template, and the fixed dataset slice are S0.11e.
    That item is a prerequisite for this harness.
  - 2026-11-11. S0.11b stores gathered response log-probs `[B, R]`,
    not full `[B, R, V]` logits. Generation still has no KV cache.
    `pad_token_id == eos_token_id` still raises in `RolloutGenerator`.
    `PPOTrainer.train_step` still forwards the frozen reference and
    gathers again. The stored `logprobs_reference` is that gather on
    the response window. Use it. The KL term is the same number, and
    the update does one fewer reference forward. Not implemented.
    Recorded under S0.11e.
  - 2026-11-30. S0.11e is split. The model id, the pinned revision, and
    the chat template are S0.11e-a. The fixed dataset slice is
    S0.11e-b. Wiring those into the commands, and using the stored
    reference log-probs, are S0.11e-c.
  - 2026-12-20. W&B logging was removed on PR #36 (S0.11e-c1). The
    per-step and final metrics this harness needs are in each
    command's `run.json`. W&B may come back only as an optional extra,
    with `wandb.init`, a run name, and a test, and never as a field
    that some loops ignore.
  - 2026-12-22. Evaluation generation for the held-out win-rate
    must use Hugging Face `generate` with the KV cache on
    (`use_cache` true). `generate_rollout` still forwards the whole
    prefix at every new token. A test on `tiny_lm` must show the
    greedy token ids from that `generate` call match the rollout
    path's greedy tokens. Greedy on the rollout path is argmax of
    the next-token logits, with temperature scaling and nucleus
    sampling off. The test is part of this harness.
  - 2026-12-22. Before the registered run, a CPU CI test must show
    our scalar DPO loss against TRL 1.17.1 over 32 steps on `tiny_lm`
    in fp32. The batches are identical. The optimizer settings match:
    AdamW eps, weight decay, no warmup, and the same `max_grad_norm`.
    The claim-2 tolerance is derived from that measurement. The 1e-4
    in `docs/PREREGISTRATION.md` stays `PROPOSED, owner approves`
    until then. The test is part of this harness. It is not in this PR.
  - 2026-12-22. Split into S1.2a (CPU loss-trajectory parity), S1.2b
    (evaluation generation), and S1.2c (the harness). This heading is
    not the work list anymore.
  - 2026-12-23. S1.2c is split into S1.2c-1, S1.2c-2, and S1.2c-3.
    Each is its own PR.

### [x] S1.2a CPU loss-trajectory parity
- Branch: `test/S1.2a-dpo-loss-trajectory`.
- Ours against TRL 1.17.1 DPO over 32 steps on `tiny_lm` in fp32. This is claim 2's mechanical check.
- The same batches, in the same order, go through our DPO step and through TRL 1.17.1's loss. Each side uses AdamW with the same learning rate, betas, eps, weight decay, and `max_grad_norm`, no warmup, and a constant learning rate, in fp32.
- A second level calls `DPOTrainer.train()` on that data with a matching `DPOConfig`: constant schedule, no warmup, the same batch size and gradient accumulation, `logging_steps` 1, dropout off, `loss_type` sigmoid, `label_smoothing` 0, fp32.
- The tolerance comes from that measurement. `1e-4` in `docs/PREREGISTRATION.md` stays `PROPOSED, owner approves`.
- Notes:
  - 2026-12-22. Started. The 32-step measurement is not in the split commit.
  - 2026-12-23. Measured on CPU. Python 3.12.3, torch 2.15.0+cpu,
    transformers 5.22.0, trl 1.17.1. `tiny_causal_lm` seed 0, fp32,
    learning rate 2e-5, AdamW betas (0.9, 0.999), eps 1e-8, weight
    decay 0.01, `max_grad_norm` 1.0, beta 0.1, batch 4, 32 steps.
    Eight local rows, unequal chosen and rejected lengths, the
    word-level tokenizer in `tests/hf_fixtures.py`. TRL's collator
    applies the chat template. Nothing is downloaded.
    Level 1 and level 2: max absolute loss gap
    1.1920928955078125e-07, max relative loss gap
    1.74692994531410490906e-07, max parameter gap after step 32
    9.31322574615478515625e-09. The absolute maximum is the same in
    steps 0-15 and in steps 16-31. Step 0 and step 31 match. The gap
    does not grow with the step count. The test proposes 1e-6 on the
    absolute loss, the relative loss, and the parameter gap, above
    those maxima. The 1e-4 line stays `PROPOSED, owner approves`.
    AdamW eps 1e-4 on the TRL side of level 1 leaves step 0 matched
    and then the loss gap is 6.12318515777587890625e-04 and the
    parameter gap is 6.75992108881473541260e-04. That loss gap is
    larger in the second half than in the first. Weight decay 0
    instead of 0.01 moves the scalar loss by
    3.5762786865234375e-07, under 1e-6, so the failure check uses
    eps. The test is `tests/test_s1_2a_dpo_trajectory.py`. It is not
    marked slow. `src/` was not changed.
  - 2026-12-23. Level 1 and level 2 are one trajectory. The 32 per-step
    losses are bitwise equal across the levels, and the weights after
    step 32 are bitwise equal. `train()` calls the same `_compute_loss`
    the manual step calls. `loss_is_scaled_for_ga` is False, so Trainer
    divides the loss by `current_gradient_accumulation_steps`, and
    `Accelerator.backward` divides by `gradient_accumulation_steps`
    again. Both are 1 in this test, so the backward loss is the scalar
    DPO loss. `Accelerator.clip_grad_norm_` calls
    `torch.nn.utils.clip_grad_norm_` on this CPU run. The AdamW passed
    into `DPOTrainer` is the optimizer that steps. The test overrides
    `_get_train_sampler` with `SequentialSampler`, and those batches
    match the level-1 collator. `train()` leaves `global_step` at 32
    and writes 32 `loss` rows. The weights compared are `trainer.model`
    after `train()`.
    Step 0 loss is 6.93147182464599609375e-01 on both sides. Step 31
    loss is 6.83543384075164794922e-01 on both sides. The max absolute
    weight movement from initialization is
    7.01669603586196899414e-04 on both sides.
    One TRL-side change, both levels, against the 1e-6 margin. AdamW
    eps 1e-4: loss gap 6.12318515777587890625e-04, weight gap
    6.75992108881473541260e-04. `max_grad_norm` 1e-3, not 0: loss gap
    1.20699405670166015625e-04, weight gap
    4.98186796903610229492e-04. Weight decay 0: loss gap
    3.5762786865234375e-07, under 1e-6, and weight gap
    7.62939453125e-06, over 1e-6. The matched run asserts
    `param_groups` lr, betas, eps, and weight_decay, and the clip
    value, on both optimizers, because that loss gap stays under the
    margin. This is algorithm equivalence on `tiny_lm`. It is not the
    Qwen measurement named under P1.

### [x] S1.2b Evaluation generation
- Branch: `feat/S1.2b-eval-generation`.
- Held-out completions use Hugging Face `generate` with the KV cache on (`use_cache` true). `generate_rollout` still forwards the whole prefix at every new token.
- A test on `tiny_lm` must show the greedy token ids from that `generate` call match the rollout path's greedy tokens. Greedy on the rollout path is argmax of the next-token logits, with temperature scaling and nucleus sampling off.
- Notes:
  - 2026-12-22. Moved out of S1.2. Not implemented.
  - 2026-12-23. Started. The generation function is not in the split commit.
  - 2026-12-23. `generate_completions` is in `src/rlpost/generate.py`.
    The CLI does not call it. CPU, fp32, `tiny_causal_lm` seed 0
    unless noted, transformers 5.22.0, torch 2.15.0+cpu. Nothing
    is downloaded. `generate` is `do_sample` false, `num_beams` 1,
    `use_cache` true, `repetition_penalty` 1. The comparison is
    `generate_rollout` with argmax in place of `torch.multinomial`.
    Temperature is 1 and `top_p` is 1, so the logits are not scaled
    and the nucleus is off. The rollout still forwards the whole
    prefix and passes `padding_attention`.
    Prompts `[4, 5, 6, 7, 8]`, `[9, 10, 11]`, and
    `[12, 13, 14, 15, 16, 17, 18]`, left-padded, pad 0. The model
    config eos was set to 1. The call passes eos 2. EOS is forced
    when 0 and 2 new tokens have already been written on the first
    two rows. Both paths return `(2,)`, `(60, 87, 2)`, and
    `(35, 124, 18, 32, 53, 109)`. The raw `generate` tensor pads
    the finished rows with 0. Those pads are not returned. Passing
    eos 1 does not pad the row out after the forced 2.
    On the natural steps of that run the smallest top-1/top-2
    margin is 0.0028256773948669434, row 2 step 5, ids 109 and 27.
    Tokens still match. The same prompts with no forced EOS, 8
    steps, also match. The smallest margin there is
    0.0008032619953155518. The test does not use either margin as
    a tolerance. A mismatch fails and reports the margin at that
    step.
    Prompt `[0, 7, 20, 21, 22]` uses the pad id as a real token,
    beside `[9, 10, 11]`. With the explicit mask the completions
    are `(85, 68, 70)` and `(60, 87, 99)`. Without the mask,
    `generate` infers padding from `id != pad_token_id` and the
    first completion is `(85, 68, 79)`. The third token changes.
    The test fails if the mask argument is removed.
    Prompt `[4, 5, 6]` generated alone matches the same prompt
    left-padded in a batch with a longer row and a shorter row.
    That model is seed 1. Six new tokens:
    `(78, 36, 40, 127, 98, 75)`.
    On the word-level tokenizer, generation eos `[1, 2]` resolves
    to 2, the `<turn>` id. `tokenizer.eos_token_id` is 1. A chat
    batch with unequal lengths matches the same ids passed as
    `prompt_ids`.
    bf16 generation is not measured. The L4 pilot records it.
    This result is fp32 only. The test file is not marked slow.
    `.venv`, Python 3.12.3: 343 passed, 6 deselected, 146.80s.
    Ruff check and ruff format check passed.
  - 2026-12-23. Decoding kwargs are passed on every call. Hugging Face
    fills an unset field from `model.generation_config` before it
    applies kwargs. The call passes `do_sample` false,
    `repetition_penalty` 1.0, `temperature` 1.0, `top_p` 1.0,
    `top_k` null, `num_beams` 1, `use_cache` true, `max_new_tokens`,
    and the caller pad and eos ids. The function returns that dict
    with the rows. It does not write `run.json`.
    A `tiny_lm` whose `generation_config` sets `repetition_penalty`
    1.3, `do_sample` true, `temperature` 0.7, `top_p` 0.8, and
    `top_k` 20 still matches the rollout argmax. The same prompts,
    generated without those kwargs at torch seed 0, do not. Leaving
    `repetition_penalty` 1.3 in force and passing `do_sample` false
    changes the third row from `(35, 124, 18, 32, 53, 109)` to
    `(35, 124, 70, 62, 92, 18)`. Temperature, top-p, and top-k apply
    only when sampling is on. The repetition penalty applies to
    greedy as well.
    Each row carries `ended_with_eos` or
    `truncated_at_max_new_tokens`. The last kept token decides. EOS
    on the final allowed step is `ended_with_eos`.
    The L4 pilot must compare cached and uncached greedy tokens in
    bf16 and report the mismatch rate. Before that pilot, open
    `generation_config.json` for `Qwen/Qwen2.5-0.5B-Instruct` at
    `7ae557604adf67be50417f59c2c2f167def9a775` and record its values.
    The pre-registration must define how truncated rows are scored.
    `docs/PREREGISTRATION.md` is not edited here. It stays a draft.
    The pilot has not been run.
    `.venv`, Python 3.12.3: 346 passed, 6 deselected, 153.45s.
    Ruff check and ruff format check passed.

### [-] S1.2c Harness
- Split on 2026-12-23 into S1.2c-1, S1.2c-2, and S1.2c-3. Each is its own PR. The work list is those three items. The notes stay here.
- Notes:
  - 2026-12-22. Moved out of S1.2. Not implemented. The earlier harness notes stay on S1.2.
  - 2026-12-23. Prerequisites, not implemented. The text below is the record of that day. The work list is S1.2c-1, S1.2c-2, and S1.2c-3.
  - 2026-12-24. S1.2c-1 is closed. S1.2c-2 is done. S1.2c-3 is not started.
  - 2026-12-24. S1.2c-3 is split into S1.2c-3a and S1.2c-3b. Each is its own PR. The work list is those two items. The notes stay here.
  - 2026-12-24. S1.2c-3a is done. S1.2c-3b is not started.
  - 2026-12-24. S1.2c-3a2 is the seeded data order. It is its own PR. S1.2c-3b is not started.
    (a) Micro-batching with `gradient_accumulation_steps`. The field
    is explicit and validated, with code and a test, plus a parity
    test against TRL's loss normalisation under accumulation. There
    is no such field in `src/` today. S1.2a uses accumulation 1, where
    Trainer's division and `Accelerator.backward`'s division are both
    by 1.
    (b) The S0.6f memory fix in `gather_logprobs`. `F.log_softmax`
    builds `[B, T-1, V]` from the shifted logits. For 64 sequences,
    512 tokens, and vocab 151936, fp32, the `[B, T, V]` logits are
    19914555392 bytes, which is 18.546875 GiB and 19.914555392 GB.
    The shifted tensor is 19875659776 bytes. That is the product of
    those dimensions and 4 bytes per element. The tensor was not
    allocated. The ~20 GB figure is that product, rounded. The live
    peak is still unmeasured, including the tiny-model peak in the
    S0.6f notes.
    (c) Both trainers in the harness use one data order. S1.2a
    overrides TRL's sampler with `SequentialSampler`.
    `train_sampling_strategy` stays `"random"` and is not what orders
    the rows.

### [x] S1.2c-1 gather_logprobs memory fix
- Closed in PR #42. Outcome: fp32 `gathered_logit - logsumexp` did not clear the kill line and was reverted. `gather_logprobs` still calls `F.log_softmax`. The record is `benchmarks/results/s1.2c1-memory.json`, labelled sizing data, not a benchmark.
- Depends on: S0.6a. This is the S0.6f work.
- Inside `gather_logprobs`, upcast the shifted logits to fp32 and return `gathered_logit - logsumexp` over the vocabulary. Do not materialize the `[B, T-1, V]` log-probability tensor. That change was tried and reverted. It is not in the code.
- Re-measure the bf16 tolerance against the fp32 gather, and record the peak memory difference on the tiny model (2 layers, hidden 32, vocab 128).
- Notes:
  - 2026-12-23. Not implemented. `gather_logprobs` still calls `F.log_softmax` on the shifted logits and gathers, which builds `[B, T-1, V]`. For 64 sequences, 512 tokens, and vocab 151936, fp32, the `[B, T, V]` logits are 19914555392 bytes, which is 18.546875 GiB and 19.914555392 GB. The shifted tensor is 19875659776 bytes. That is the product of those dimensions and 4 bytes per element. The tensor was not allocated. The ~20 GB figure is that product, rounded. The live peak is still unmeasured, including the tiny-model peak in the S0.6f notes.
  - 2026-12-24. In progress. The log_softmax sizing run is `benchmarks/results/s1.2c1-memory.json`. It is sizing data, not a benchmark. Peaks in later notes cite that file.
  - 2026-12-24. Closed. fp32 `gathered_logit - logsumexp` was measured with grad on the P2000: DPO `train_token_step`, B=4, T=512, the tiny Llama in that file. The full-step peak is 6392406528 bytes (`logsumexp_trial` in `benchmarks/results/s1.2c1-memory.json`). The kill line is 10% under 6398444032. The measured peak is 6037504 bytes under that baseline, and backward is what set the peak. The gather change was reverted. `gather_logprobs` still calls `F.log_softmax`. No other design was tried. The file is sizing data, not a benchmark. PPO's measured costs from the same file are for S1.2c-2. They are not a change here. The tiny-model numbers do not transfer to Qwen2.5-0.5B.

### [x] S1.2c-2 gradient accumulation
- Depends on: S1.2a.
- `gradient_accumulation_steps` is an int >= 1 on `OptimizationConfig`, default 1. `run-dpo` reads it and splits one optimizer batch into that many equal row slices. Each micro-loss is scaled by `micro_count / batch_count`, the clip runs once after the sum, and AdamW steps once. `step_count`, checkpoints, and resume count optimizer steps. `train-sft`, `train-reward`, and `run-ppo` raise when the value is greater than 1.
- Equal sizes at accumulation 2 and 4 match one full batch and match TRL 1.17.1 within 1e-6. Ragged sizes are not a training run. `run_dpo_training` calls `equal_micro_batch_sizes` before the seed, and `train_token_step` calls it on the tensor batch. `run-dpo` reaches that raise. A count that does not divide the optimizer batch raises. S1.2c-3 is not the enforcer. Ours stays the pair-weighted mean where TRL's 1/N weighting differs.
- `tests/test_s1_2a_dpo_trajectory.py` has two more matched runs, both sides on the same setting. (a) `max_grad_norm` is half the measured unclipped norm of the first batch, which is below 1.0, so the S1.2a clip does not bind and this one does. (b) Learning rate 1e-3. The loss span exceeds the 2e-5 movement. At 2e-5 the step-0 loss is 6.93147182464599609375e-01 and the step-31 loss is 6.83543384075164794922e-01.
- Notes:
  - 2026-12-23. Not implemented. On the S1.2a matched run, `max_grad_norm` 1.0 is the clip and the failure check uses 1e-3, which moves the loss. A matched run where the clip is below the measured gradient norm is still open. The higher learning rate is still open. Accumulation above 1 is still open.
  - 2026-12-24. PPO costs measured for this item, not implemented here. Source: `benchmarks/results/s1.2c1-memory.json`, sizing data, not a benchmark. Tiny Llama, vocab 151936, hidden 32, 2 layers, fp32, P2000, B=4, T=512, temperature 1.0. `reference_forward_to_gather_bytes` is 1245708288, the `logits / temperature` copy. `entropy_live_delta_bytes` is 2484458496, two `[B, T-1, V]` tensors. The product `[4, 511, V]` in that file is 1242228736. The B=8 full-step figure is 25077746688 bytes, 25.08 GB to two decimals. It is an unrun estimate: `b8_estimate.ran` is false, and the formula scales the bytes above the resident weights from the B=4 peak. B=8 was not run. These tiny-model numbers do not transfer to Qwen2.5-0.5B. That model's weights, gradients, AdamW moments, and activations are not this file. The micro-batch size is measured on the L4 with Qwen2.5-0.5B. It is not extrapolated from this file.
  - 2026-12-24. Done on CPU, fp32, `tiny_lm`. TRL 1.17.1 `DPOTrainer.loss_is_scaled_for_ga` is False. `compute_loss` ignores `num_items_in_batch`. DPO batches have no `labels`, so that argument stays None. `Trainer.training_step` divides the micro-mean by `current_gradient_accumulation_steps`, the number of micro-batches in the window, including a short last window. Accelerate's accumulation is forced to 1, so `backward` does not divide again. For equal sizes, `micro_count / batch_count` is 1/N, the same factor. The logged `loss` is the sum of those divided micro-means over one optimizer step, which is the full-batch mean. Eight rows, micro-batch 2, accumulation 3: the recorded window lengths are 3, 3, 3, 1.
  - 2026-12-24. Ragged 3+3+2 and 5+3 are slices of one collated 8-pair batch. Ours matches that full-batch mean within 1e-6 on the loss and the gradient. TRL's gradient gap against its own full-batch mean is above 1e-3. With a reference that is not a copy of the policy, TRL's loss gap is above 1e-4. With a frozen copy every pair loss is ln 2, so TRL's scalar loss still matches and the gradient does not. The pair-weighted scale was not changed to copy the 1/N weighting. `run_dpo_training` and `train_token_step` raise when the count does not divide the batch. The registered run uses batch 32, 32 steps, over the 1,024-row slice, so the micro-batch size must divide 32. It is chosen from the first L4 measurement. This PR does not choose it.
  - 2026-12-24. The two S1.2a extensions are in, both sides, accumulation 1. The first-batch unclipped norm is below 1.0. The matched clip is half of that measured norm, and the weights differ from the 1.0 run. Learning rate 1e-3 stays finite, matches within 1e-6, and each side's loss span exceeds the 2e-5 movement. `pytest -o addopts= -q -m 'not slow and not gpu'` printed 359 passed, 6 deselected in 164.81s. Ruff check and ruff format check passed. Qwen on the L4, bf16, and the 1e-4 claim line are not this result.
  - 2026-12-24. Clipping once after the sum matches an N=1 step within 1e-6. Clipping each micro-batch does not: the test asserts a gradient gap above 1e-3 and a weight gap above 1e-5 against that N=1 step. `train_token_step` does not clip per micro-batch.

### [-] S1.2c-3 Harness
- Split on 2026-12-24 into S1.2c-3a and S1.2c-3b. Each is its own PR. The work list is those two items. The notes stay here.
- Notes:
  - 2026-12-23. Moved out of S1.2c. Not implemented. The earlier harness notes stay on S1.2.
  - 2026-12-24. Split. S1.2c-3a is the dpo-compare runner. S1.2c-3b is the Modal wrapper. The divisibility raise for DPO accumulation is already in `run_dpo_training` and `train_token_step`. It does not wait on this harness.
  - 2026-12-24. S1.2c-3a2 is the seeded data order. It is its own PR. S1.2c-3b is not started.

### [x] S1.2c-3a dpo-compare runner
- Depends on: S1.2a, S1.2b, S1.2c-1, and S1.2c-2. Branch `feat/S1.2c-3a-dpo-compare`.
- One YAML spec, `extra=forbid`, runs our DPO or TRL 1.17.1 DPO. The fields are the trainer, model id and revision, dataset id and revision, slice, held-out, and dev sizes, seed, `max_length`, `max_prompt_length`, `truncation_mode` (`keep_start`), constant learning rate, Adam betas and eps, weight decay, clip, beta, steps, micro-batch size, gradient accumulation, device, dtype, output dir, and checkpoint dir. Each field is read by the runner. TRL 1.17.1 `DPOConfig` has no `max_prompt_length`. The runner enforces that cap itself.
- The optimizer batch is `micro_batch_size * gradient_accumulation_steps`. `micro_batch_size` must divide that batch. The train slice length must be a multiple of that batch so both trainers walk the same sequential rows.
- Both runners write one `run.json` schema: spec hash, git SHA and dirty flag, versions, resolved ids, generation settings, per-step losses, final weights path, training wall-clock, peak CUDA memory, `provenance.device`, loader drop counts, `max_length`, `max_prompt_length`, `truncation_mode`, `dpo_config`, and the micro-batch settings. `dpo_config` is null for our trainer and the effective `DPOConfig` for TRL. `device=cuda` fails unless `provenance.device` is `cuda:0`. `measure_train` times the optimizer loop only. Model load, dataset preparation, and tokenization stay outside that call.
- Token identity is checked before a training change. A row that would be truncated raises before either trainer. Reference is a frozen copy. Dropout is off. Data order is sequential. The CPU parity spec is fp32.
- No Modal and no evaluation in this item.
- Notes:
  - 2026-12-24. In progress. Not implemented.
  - 2026-12-24. Done on CPU, fp32, a local tiny Llama. TRL 1.17.1 `DPOTrainer._prepare_dataset` tokenizes the rows. A conversational row uses the chat template, with `add_generation_prompt` only on the prompt, and both completions start at the shorter common prefix. A raw HH string is plain text: `extract_prompt` splits it and the trainer appends `eos_token`. `_prepare_dataset` does not skip a dataset that already has `prompt_ids`. On the local HH rows the parsed messages match our ids token for token. The raw strings do not. The runner feeds TRL the parsed messages. Our tokenizer is unchanged. Both sides use a frozen copy of the policy, dropout off, and a sequential walk. The two specs differ only in `trainer`. Eight steps, micro-batch 2, accumulation 2. Losses and final weights match within 1e-6. `device=cuda` fails unless `provenance.device` is `cuda:0`. `pytest -o addopts= -q -m 'not slow and not gpu'` printed 368 passed, 7 deselected in 215.91s. Ruff check and ruff format check passed. The slow Qwen token check was not run. Qwen on the L4, bf16, and the 1e-4 claim line are not this result.
  - 2026-12-24. The slow Qwen check ran. Tokenizer only, revision `7ae557604adf67be50417f59c2c2f167def9a775`, no weights. Eight parsed rows of `harmless-base/train.jsonl.gz` at the pinned HH revision. Prompt, chosen, and rejected ids match on every row. Lengths, prompt/chosen/rejected: 207/10/4, 122/6/12, 54/18/150, 116/15/22, 37/17/102, 66/51/69, 37/39/11, 193/6/20. The prompt includes the default system turn, and each turn-ending eos is followed by a newline, on both sides. The feed stays the parsed messages. Our tokenizer is unchanged. TRL 1.17.1 `DPOConfig.max_length` defaults to 1024 and `truncation_mode` defaults to `keep_start`, which keeps the start of the sequence. `keep_end` is deprecated. `DPOConfig` has no `max_prompt_length`. The spec sets `max_length`, `max_prompt_length`, and `truncation_mode`. Both runners raise before the loop when a row would be shortened or a prompt fills `max_prompt_length`. A TRL `run.json` stores `DPOConfig.to_dict()` after `__post_init__`. Ours stores `dpo_config` null. `measure_train` times the optimizer loop only. Model load, dataset preparation, and tokenization stay outside it. On CUDA it synchronizes, resets the peak, and reads `max_memory_allocated`. On CPU the peak is null and no CUDA API is called. The sequential walk does not order rows by the seed. The loader shuffle uses the seed once, then both trainers walk that slice in order. With a fixed init and dropout off, three seeds repeat the same training walk. A later PR adds `data_order`, `sequential` or `seeded_permutation`, so one function builds the order and both trainers consume it. That field is not in this spec. `pytest -o addopts= -q -m 'not slow and not gpu'` printed 370 passed, 7 deselected in 154.20s. Ruff check and ruff format check passed. The slow test passed in 6.99s. Qwen on the L4, bf16, and the 1e-4 claim line are not this result.
  - 2026-12-24. S1.2c-3a2 adds `data_order`. That field was not in this spec. The sentence above stands.

### [x] S1.2c-3a2 seeded data order
- Depends on: S1.2c-3a. CPU. No Modal.
- `data_order` on the compare spec is `sequential` or `seeded_permutation`. The default is `sequential`. A spec that omits the field keeps the sequential walk.
- `row_order` builds the order from the seed and the number of rows with a local `random.Random`. It does not touch the global RNG. Both trainers walk that order. `sequential` ignores the seed. Resume rebuilds the order from the seed and stores no permutation.
- The compare loader keeps the carve at seed 42. `spec.seed` is the run seed. Init is the loaded checkpoint. Dropout is off. `run.json` records `data_order`, `seed`, and `timed_region`.
- Notes:
  - 2026-12-24. In progress.
  - 2026-12-24. Done on CPU, fp32, a local tiny Llama. `data_order` defaults to `sequential`. `row_order` is a pure function of the seed and the row count. `seeded_permutation` uses a local `random.Random`. The same seed repeats the permutation. Two seeds differ. The permutation is a bijection. The global Python, NumPy, and torch RNGs are unchanged. Both trainers walk that order. Ours pads already-tokenized rows inside `measure_train`. TRL's clock is `Trainer.train` on the reordered dataset. `run.json` `timed_region` says collation of already-tokenized rows and the optimizer loop are inside, and that model load, dataset preparation, tokenization, and seeding stay outside. The TRL clock also builds the DataLoader and writes the log. The carve seed is 42. `spec.seed` does not reshuffle it. `run.json` records `data_order` and `seed`. `dataset.seed` is the carve. Eight steps, micro-batch 2, accumulation 2, `seeded_permutation`: losses and final weights match within 1e-6. Resume at step 2 matches the uninterrupted run with `==` on the losses and `torch.equal` on the policy and the reference. The checkpoint has no permutation. TRL resume is not implemented. Two sequential seeds have the same loss list. Two permutation seeds do not. The slow Qwen check, tokenizer only, seed 7, eight kept rows from each train file: `harmless-base/train.jsonl.gz` pass, `helpful-base/train.jsonl.gz` pass, `helpful-online/train.jsonl.gz` pass, `helpful-rejection-sampled/train.jsonl.gz` pass. Each sample includes a multi-turn row. Prompt, chosen, and rejected ids match. The slow test passed in 12.68s. `tests/test_s1_2c3a_dpo_compare.py` without slow printed 16 passed, 1 deselected in 7.44s. `pytest -o addopts= -q -m 'not slow and not gpu'` printed 375 passed, 7 deselected in 211.71s. Ruff check and ruff format check passed. Qwen on the L4, bf16, and the 1e-4 claim line are not this result. No Modal.

### [ ] S1.2c-3b Modal wrapper
- Depends on: S1.2c-3a. Its own PR. Not this branch.
- `scripts/modal_run.py` runs the S1.2c-3a spec. A caching Volume holds the checkpoint dir. The run has a timeout and resumes from that checkpoint.
- No Colab notebook and no plotting script in this item. Those stay later.
- Notes:
  - 2026-12-24. Not started. The runner it wraps is S1.2c-3a.
  - 2026-12-24. S1.2c-3a2 adds `data_order` on the spec this wrapper will run. This item is not started.

### [-] S1.3 Evaluation module
- Split on 2026-12-24 into S1.3a, S1.3b, and S1.3c. Each is its own PR. The work list is those three items. The notes stay here.
- Held-out reward scoring, a length-controlled win-rate judge, and KL and length statistics.
- CPU-tested on a tiny model.
- The scorer wrapper in this split is numbered S1.3b. The pilot is P1 and is not one of these three.
- Notes:
  - 2026-12-24. Split. S1.3a is the statistics. S1.3b is the scorer wrapper. S1.3c is the eval runner. The pilot is P1.

### [x] S1.3a evaluation statistics
- Depends on: none. Branch `feat/S1.3a-eval-stats`. CPU. No models.
- `src/rlpost/eval_stats.py` is pure functions. No model, no tokenizer, no dataset.
- `win_rate` is 1 when the policy score is higher, 0 when it is lower, and 0.5 on a tie. An identical completion string is a tie even when the scores differ. The result also has the identical-output rate and the tie rate.
- `length_controlled_win_rate` fits that win by least squares on the token-length difference, policy minus baseline, divided by its sample standard deviation. The difference is not mean-centered, so the intercept is the fit at equal length and is reported unclipped. The result has the intercept, the slope, and the fraction of prompts whose absolute difference is below a quarter of that standard deviation. A constant length difference raises.
- `paired_bootstrap_ci` resamples prompt indexes with one local NumPy generator. The same indexes apply to every seed. The default is 10000 resamples. It returns each seed's value and percentile interval, the pooled mean, and the across-seed standard deviation. It does not resample the seeds.
- `tost_equivalence` is the two one-sided t tests on a vector of differences.
- Notes:
  - 2026-12-24. In progress.
  - 2026-12-24. Done on CPU. No model. Identical completion strings are ties even when the scores differ. All ties give 0.5. A policy that always scores higher gives 1. The length covariate is the token gap divided by its sample standard deviation, not mean-centered. On the four-row length-only fixture the intercept is 0.5 and the raw rate is 0.75. A win that ignores length keeps the raw rate. A constant length difference raises. The bootstrap uses one local NumPy generator and the same prompt indexes for every seed. It does not touch the global RNG and it does not resample the seeds. The across-seed standard deviation is the sample standard deviation of the seed-level means. The Bernoulli check is 200 prompts, 100 trials, a fair coin, 10000 resamples, seed 11, and it requires coverage in [0.85, 0.99]. TOST matches the df=2 closed form. A zero standard deviation is a point mass. spec.seed 1, 2, and 3 keep the same train rows and the same held-out rows, and `dataset.seed` is 42. `pytest -o addopts= -q -m 'not slow and not gpu'` printed 386 passed, 7 deselected in 198.29s. Ruff check and ruff format check passed. `scripts/s1_4_tost_power.py` is unchanged. Qwen, the L4, and the 1e-4 claim line are not this result.
  - 2026-12-24. The intercept is reported unclipped. Comments in `scripts/s1_4_tost_power.py` and the note strings in `benchmarks/results/s1.4-tost-power.json` name the pilot P1. The numeric grid is unchanged. `pytest -o addopts= -q -m 'not slow and not gpu'` printed 386 passed, 7 deselected in 170.99s. Ruff check and ruff format check passed.

### [ ] S1.3b scorer wrapper
- Depends on: the reward model already in the repo. Not this branch. Not the pilot. The pilot is P1.
- Load a reward model by a pinned SHA. No remote code. Score `(prompt, completion)` pairs.
- Notes:
  - 2026-12-24. Not started.

### [ ] S1.3c eval runner
- Depends on: S1.3a, S1.3b (the scorer wrapper, not the pilot), and S1.2b. Not this branch.
- `generate_completions` for the policy and the baseline. Score with both scorers. Write `eval.json`.
- Notes:
  - 2026-12-24. Not started.

### [ ] P1 Pilot: our DPO, dev split
- Our DPO only. Three seeds. 32 optimizer steps. No TRL run.
- Scored on a dev split. The loader places train, then held-out, then dev, so the held-out rows do not depend on `dev_size`. Dev is disjoint from the 1024-row training slice and from the final held-out.
- `DatasetConfig.dev_size` is the seeded carve. Default 0, so a config that omits it keeps the same train and held-out rows. The CPU test is `tests/test_dataset.py`.
- Measures the identical-output rate, the lift, the seed SD, wall-clock, and units per hour.
- After the pilot, re-run `python scripts/s1_4_tost_power.py` with the measured seed SD and the measured lift. The owner then freezes `docs/PREREGISTRATION.md`, before S1.4.
- Notes:
  - 2026-12-22. The field, the dev-last carve, and the CPU test are in this PR. The pilot has not been run. `dev_size` 1000 is `PROPOSED, owner approves` in `docs/PREREGISTRATION.md`. The preregistration stays a draft. The claim-2 tolerance of 1e-4 stays `PROPOSED, owner approves` until the S1.2 CPU test on `tiny_lm` measures our scalar DPO loss against TRL 1.17.1.
  - 2026-12-23. S1.2a measured that trajectory. The claim-2 tolerance of 1e-4 stays `PROPOSED, owner approves`. The pilot has not been run.
  - 2026-12-23. The CPU `tiny_lm` result shows algorithm equivalence only. The ours-vs-TRL scalar-loss gap must also be measured on Qwen2.5-0.5B on the L4, same batches, fp32, 32 steps. The 1e-4 tolerance comes from that measurement. It stays `PROPOSED, owner approves`. The pilot has not been run.
  - 2026-12-23. S1.2b greedy generation is measured on CPU in fp32 only. bf16 generation on the L4 is not measured. The pilot records it. The pilot has not been run.
  - 2026-12-23. The pilot compares cached and uncached greedy tokens in bf16 and reports the mismatch rate. Before the pilot, open `generation_config.json` on the pinned Qwen revision `7ae557604adf67be50417f59c2c2f167def9a775` and record its values. The pre-registration must define how truncated rows are scored. `docs/PREREGISTRATION.md` is not edited here. It stays a draft. The pilot has not been run.
  - 2026-12-24. The pilot id is P1. S1.3b is only the scorer wrapper. The preregistration's pilot P1 means this item.

### [ ] S1.4 Run: DPO ours vs TRL DPO, 3 seeds
- Owner GPU run. The agent prepares the exact commands, then marks this `[!]`.
- Notes:
  - 2026-12-22. `docs/PREREGISTRATION.md` is a draft. Freeze occurs after
    pilot P1 and before S1.4. The freeze is the commit SHA of that
    file at that moment. After S1.4 cites that SHA, the file changes
    only by a dated amendment.
  - 2026-12-22. `scripts/s1_4_tost_power.py` writes
    `benchmarks/results/s1.4-tost-power.json`. That file is a sensitivity
    table. It proposes no margin and no prompt count. P1 comes first.
    The margin and the prompt count are chosen when the post-pilot re-run
    is frozen. Thresholds stay `PROPOSED, owner approves`.
  - 2026-12-24. The script still draws a seed-level shift and builds the
    interval from the three seed means. S1.3a does not. It resamples
    prompts inside each seed and reports the across-seed standard
    deviation separately. Revisit the script's seed-outer treatment
    before the freeze. The script is not changed here.
  - 2026-12-24. Comments and the result notes name the pilot P1. The
    numeric grid is unchanged.

### [ ] S1.5 Run: PPO ours vs TRL PPO, 3 seeds
- Owner GPU run.
- Notes:
  - 2026-12-22. TRL 1.17.1, the pin in `pyproject.toml`, has no
    `PPOTrainer`. The installed package exports `RLOOTrainer`. The
    title of this item is unchanged. The owner has not picked a
    baseline. `docs/PREREGISTRATION.md` lists the options. The
    recommended one, not adopted, is no TRL baseline for PPO and a
    revisit with GRPO in Stage 2. The others are TRL `RLOOTrainer` at
    1.17.1, an older pin that still ships `PPOTrainer`, and no TRL
    baseline with no Stage 2 follow-up.

### [ ] S1.6 Results write-up
- README results section generated from the stored JSON, with full scope stated.
- Failures and null results are kept.
- Update "Measured scope".
- Notes:

---

## Stage 2 — Frontier-relevant work (owner GPU: Modal A100 if needed)

### [ ] S2.1 GRPO with a verifiable reward
- Group-relative advantages, no critic.
- GSM8K exact-match reward.
- CPU parity tests in the style of S0.6.
- Notes:

### [ ] S2.2 Run: PPO vs GRPO at equal budget
- Owner GPU run. Pre-register first.
- Notes:

### [ ] S2.3 vLLM rollouts and weight sync
- Move generation to vLLM.
- Implement trainer → inference weight sync.
- Measure the step-time breakdown (generation / scoring / training / sync).
- Notes:

### [ ] S2.4 Async / off-policy rollouts
- Overlap generation with training.
- Measure throughput gain against the quality cost of policy staleness.
- This is what turns the old "asymmetric process groups" design into a measured result.
- Notes:

### [ ] S2.5 (Optional) Speculative decoding for rollouts
- Try FlashSpec-style drafting to speed up rollout generation.
- Only claim a result if it is measured.
- Notes:

---

## Change log

Append one line per finished item: `YYYY-MM-DD · <item-id> · <outcome> · <PR/SHA>`

- 2026-10-30 · — · Roadmap created; replaces the old `roadmap.md` (whose phase "completion" statuses were not backed by measurements) · —
- 2026-10-30 · S0.1 · Gitignore, untracked caches and egg-info, ROADMAP.md replaces the old roadmap. Phase-completion docs kept pending an owner decision. · 33bed64
- 2026-10-30 · S0.2 · README states the CPU test result and drops unmeasured numbers. The GPU-count table moved to docs/design.md as a design target. The fake telemetry JSON was deleted. · 5f288b9
- 2026-10-30 · S0.3 · CI is one CPU job: pinned torch, ruff, and pytest, with no swallowed failures. Ruff passes. Pytest is 69 passed, 13 failed, and the job is expected to be red until those failures are fixed. · 42c71a9
- 2026-10-30 · owner · Deleted the eight unverified docs. Judged each of the 13 failures and left the 11 algorithm disagreements red. Fixed the CPU pin_memory crash and the 1-D rollout cat. Added S0.11. · a8db00d
- 2026-10-30 · S0.6 · Triage recorded, not implemented. Margin is beta-scaled and reference-adjusted (both test and code wrong). Accuracy uses that reward (code's 0.75 stands). `dpo_beta` becomes its own config field. S0.6b confirms against TRL. · 615cd83
- 2026-10-30 · S0.4 · One PPO trainer (`PPOTrainer`). The second engine and its loss module are gone. The logprob gather is unchanged and lives in `train_step` only. `docs/CODE_MAP.md` is written from the code. · 9bfc8a5
- 2026-10-30 · S0.4b · Removed the hardcoded benchmark script, renamed the padding-label collator, and dropped the dead early-stopping callback and the constant DPO explained-variance field. The 11 known failures are unchanged. · b500b17
- 2026-10-30 · S0.9 · Deleted the unused process-group, hook, and checkpoint modules, the multi-rank script, the cluster YAML, and docs/design.md. The 11 known failures are unchanged. Two passing tests went with the deleted module. · f8ce6d0
- 2026-10-30 · S0.9b · Removed the unused NCCL profiler, the distributed metrics collector, the four TrainingConfig device fields, and the unread ZeRO-3 YAML. The 11 known failures are unchanged. One passing config test went with the fields. · c72ccd7
- 2026-10-30 · S0.9c · Removed the unused DeepSpeed extra and deleted the operations docs that described SLURM, Kubernetes, and NCCL. Claim text in the five files is unchanged pending an owner decision. · 3cbd7b5
- 2026-10-30 · S0.9c · Owner decision: deleted philosophy.md and governance/security.md, added SECURITY.md, and rewrote the deep dive and DEVELOPMENT.md. The grep matches this file, and LICENSE on the substring inside "reproduction". · 116dd75
- 2026-10-30 · S0.9c · Rewrote contributing.md to the CPU CI job. The unused mypy config is gone, so the governance grep matches only this file. · a90d4de
- 2026-11-02 · S0.5 · The package, project name, and CLI path are rlpost. No shim. The default run is rlpost_default_run. · 2bf145a
- 2026-11-02 · S0.5b · Dependencies are the imported packages. The test extra pins TRL 1.17.1. CI installs that extra under the CPU lock. The 11 known failures are unchanged. · 87efbe5
- 2026-11-02 · S0.5b · Project URLs point at Mattral/rlpost. Pascal installs torch==2.14.1 from the cu126 index. The package floor stays torch>=2.15. · #17
- 2026-11-04 · S0.6a · One shifted logprob gather, parity-tested against TRL 1.17.1 selective_log_softmax. The two train_step tests pass. Nine older failures remain. · 48c6e03
- 2026-11-04 · S0.7 · Notes only. PPO train_step applies no mask. Policy loss, entropy, and KL include prompt and padding tokens. The target is response-token-only masking, with tests that fail on that behavior. Added optional S0.6f, an fp32 logsumexp gather before Stage 1. · b1abaff
- 2026-11-04 · S0.6b · Sigmoid DPO matches TRL 1.17.1 `_compute_loss`: beta-scaled rewards, completion-token sum, `dpo_beta` field. Seven DPO failures pass. Two PPO loss tests remain. · 9cb030b
- 2026-11-04 · S0.6b · Parity covers seeds 0-5, unequal completion masks, and policy gradients at atol 1e-6. Reference grads stay None. The mock gradient test is gone. Two PPO loss tests remain. · c301a03
- 2026-11-04 · S0.11 · Notes only. DPO train_step is one pair, shape [1, T]. Batched collation, with the S0.6b parity test on a batch of 4, has to land before S1.2. Drop the max_grad_norm and log_to_wandb fallbacks and read the existing fields. · 81b6834
- 2026-11-04 · S0.6c · GAE matches the T=4 backward recursion. Padding does not enter the backup. TRL 1.17.1 has no GAE helper. Two PPO loss tests remain. · 3f875cf
- 2026-11-04 · S0.6d · Clipped surrogate, optional value clip (`value_clip`, with the one-half), and entropy matched to TRL 1.17.1 `entropy_from_logits`. The CPU suite is green: 130 passed. · 0107a29
- 2026-11-04 · S0.6d · Both value modes use the one-half. Non-binding ratios keep r*A, and always clipping that input is a different loss. 132 passed. · a1bb38e
- 2026-11-04 · S0.6e · Sampled-token KL(policy || reference), default k3. k1 and k3 match the closed form. GRPO 1.17.1's per-token KL is that k3 term. 141 passed. · 3f0319f
- 2026-11-06 · S0.6e · Loss default is k2. Its gradient matches KL(policy || reference). k3 stays and its gradient is the reverse KL. The loss rejects k1. 142 passed. · d4bd358
- 2026-11-06 · S0.7 · One response-token mask in the gather layout, masked means in the PPO losses and in GAE, advantage stats over response tokens only. The sequence reward sits on the last response token. Config rejects k1. 151 passed. · 28dcdfb
- 2026-11-06 · S0.7 · Action-layout values (`value_out[:, :-1]`) and the mixed `[pad | prompt | response | pad]` mask. The value at the sampled token was an action-dependent baseline. 154 passed. · 5806e22
- 2026-11-09 · S0.7 · GAE is recomputed from the rollout values and held fixed across epochs. Returns are A + V_old. The live head is the value prediction. Mixed layout takes the padded query width, not max(prompt_lengths). 157 passed. · 3e163eb
- 2026-11-09 · S0.7 · Merged as 3d2928a. README no longer says GAE and the value loss use the [B, T] mask. They use the gathered mask, and GAE reads V_old. · 12c81ff
- 2026-11-09 · S0.7b · Each row stops at its own EOS. A truncated row stays non-terminal, so GAE bootstraps from V. missing_eos_penalty matches the TRL 1.17.1 Online DPO subtraction and rejects a non-positive value. Reference grads stay None. 163 passed. · efb2c75
- 2026-11-09 · S0.7c · PPO forwards take an attention mask and position ids, so padding does not move real-token logits. train_step gathers log-probs from logits / temperature. RolloutBuffer and RolloutCollator are deleted. 166 passed. · 16b07d0
- 2026-11-09 · S0.7c · Sampling and train_step share AlignmentConfig.temperature. A rollout recorded at another temperature raises. top_p stays a sampling filter; train log-probs stay the full softmax. 167 passed. · 64331c2
- 2026-11-09 · S0.8 · One seed at startup, an atomic checkpoint, and exact CPU resume for PPO and DPO. 186 passed. · da877b8
- 2026-11-09 · S0.8 · The toy loop lives in the tests. The checkpoint loads with weights_only=True. 187 passed. · d10cd09
- 2026-11-10 · S0.11 · Split into S0.11a–d. DPO collation and run-dpo are S0.11a. PPO gathered log-probs and run-ppo are S0.11b. SFT, the reward model, accelerate, and the LoRA fields are S0.11c. Silent fallbacks and the dataloader generator are S0.11d. · 463e2f3
- 2026-11-10 · S0.11a · Batched DPO collation, right-padded per side, and `run-dpo --tiny` on CPU. A batch of 4 passes the existing TRL tolerances. N=2 resume matches with `==` and `torch.equal`. 207 passed. · 1b3c304, a54e68e
- 2026-11-10 · S0.11a · The run-dpo reference is a frozen copy of the initial policy. Step-0 loss is ln 2 within 1e-6, and both rewards are 0. 208 passed. · 44a7604
- 2026-11-10 · S0.11a · Batch-of-4 parity maxima, seeds 0–5: |loss − TRL| 1.1920928955078125e-07, |grad| 8.940696716308594e-08, logged-mean gap 1.9073486328125e-06. · 76e5000
- 2026-11-10 · S0.11e · Added the real model id, chat template, and fixed data slice. Not implemented. Prerequisite for S1.2. · 76e5000
- 2026-11-11 · S0.11b · Rollouts store gathered response log-probs. `run-ppo --tiny` trains tiny_lm on CPU with a frozen copy of the initial policy. Step 0 has ratio 1, KL 0, and clip fraction 0. N=2 resume matches with `==` and `torch.equal`. 216 passed. · 6319627, a0b8110
- 2026-11-11 · S0.11e · Notes only. `train_step` forwards the frozen reference again. The rollout already stores `logprobs_reference` with shape `[B, R]`. Use those values, one fewer reference forward. Move `frozen_reference_copy` when `dpo_engine.py` or `ppo_engine.py` is next edited. · fa0f5cb
- 2026-11-11 · S0.11c · `train-sft --tiny` masks the loss to completion tokens. `train-reward --tiny` uses `-log sigmoid(r_chosen - r_rejected)`. N=8 on the tiny data: completion NLL falls, and every chosen score rises above rejected. N=2 resume matches with `==` and `torch.equal`. accelerate is the `[train]` extra. 238 passed. · 78622f3, c1a365d
- 2026-11-12 · S0.11c · One training path each for SFT and the reward model. The Hugging Face trainers, the eval wiring, and `warmup_ratio` are gone. There is no `[train]` extra. 235 passed. · 744dcfb
- 2026-11-19 · S0.11c · Unread LoRA fields and the `[lora]` extra are removed. Re-add LoRA only with code that applies it and a test that only adapter weights change. 233 passed. · d63e243
- 2026-11-30 · S0.11d · `max_grad_norm=0` skips clipping. `log_to_wandb` is the config field. Unread config fields are removed. Batch order is the Python, NumPy, and torch RNGs the checkpoint already stores. `frozen_reference_copy` lives in `repro.py`. 233 passed. · 32ffc3b, 4369601, 4bfb3d1
- 2026-11-30 · S0.11d · Unknown config keys raise. `missing_eos_penalty` is only a RolloutGenerator argument and is not settable from config. 235 passed. · b722f02
- 2026-11-30 · S0.11e · Split into S0.11e-a (model and tokenizer), S0.11e-b (datasets), and S0.11e-c (wire the commands and use the stored PPO reference log-probs). · 96dd5a0
- 2026-11-30 · S0.11e-a · `load_policy` pins a commit SHA and a dtype, takes pad and the turn-ending EOS from the tokenizer and the generation config, and disables dropout before `frozen_reference_copy`. Step 0 on the tiny saved model is ln 2, ratio 1, and KL 0. 251 passed. The slow Qwen download was not run. · b531e43
- 2026-11-30 · S0.11e-a · `DPOTrainer` requires the policy, the reference, and the tokenizer. `load_policy` is the only `from_pretrained` in `src/`. `reference_model_id` is removed. `default.yaml` pins `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`, the Hub `sha` looked up on 2026-11-30. Over-length dataset rows are S0.11e-b: drop or flag them, do not silently truncate the EOS. 257 passed. · 5e848c3
- 2026-12-10 · S0.11e-b · `load_preferences` parses `Anthropic/hh-rlhf` at `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`, the dataset API `sha` looked up on 2026-12-10. Mismatched prefixes and over-length rows are dropped and counted. The train slice and the held-out set are one seeded shuffle. `dataset_size` is removed. The CLI does not call the loader. 274 passed. The slow Hub download was not run. · ffb07e2
- 2026-12-10 · S0.11e-b · Identical completions and empty or whitespace-only completions are dropped and counted. Indexes are shuffled before parsing, and parsing stops once the slice and the held-out set are full. Drop counts cover the examined rows only. 277 passed. The slow Hub download was not run. · 778067e
- 2026-12-20 · S0.11e-c · Split into S0.11e-c1 (SFT, reward, and DPO wiring) and S0.11e-c2 (PPO: the reward model from a train-reward output and the stored reference log-probs). · 136f2c9
- 2026-12-20 · S0.11e-c1 · `train-sft`, `train-reward`, and `run-dpo` take `--model`, `--dataset`, and `--config`. One loop per method with a collator. `run.json` records git, versions, device, dtype, the model pin, and the dataset record. The identical check strips. 301 passed. The slow Qwen and HH-RLHF tests were not run. · b87bab6
- 2026-12-20 · S0.11e-c1 · W&B removed: `log_to_wandb`, the wandb import, `wandb.log`, and `wandb.define_metric` are gone. A YAML that sets `log_to_wandb` raises. 300 passed. · f609644
- 2026-12-21 · S0.10 · `train-sft`, `train-reward`, and `run-dpo` take `--device` (`cpu` or `cuda`). A CPU batch going to CUDA is pinned. Adam moments follow the parameter on load. `run-ppo` has no `--device`. P2000 fp32 smoke on the local tiny model: 20 SFT steps, a 5-step resume, 20 reward steps, and 20 DPO steps. PPO was not run. Smoke test, not a benchmark. 315 passed. · fec6c1b
- 2026-12-21 · S0.10 · The torch floor is `torch>=2.14` after one `pytest -q` on `2.14.1+cu126` (315 passed, 0 failed). CI stays on `torch==2.15.0+cpu`. An SFT forward records the batch device and fails when that device stays CPU. 316 passed. · d6ada6c
- 2026-12-22 · S1.2 · Split into S1.2a (CPU loss-trajectory parity), S1.2b (evaluation generation), and S1.2c (the harness). · 38a0cfc
- 2026-12-23 · S1.2a · 32-step tiny_lm loss trajectory matches TRL 1.17.1. The gap does not grow. 1e-6 is the proposed margin. 1e-4 stays proposed. 331 passed. · fe4690e
- 2026-12-23 · S1.2a · Level 2 is the same trajectory as level 1. global_step is 32. eps and max_grad_norm move the loss past 1e-6 on both levels. weight decay 0 does not, so the matched run asserts the optimizer fields. The tiny_lm result is algorithm equivalence. The 1e-4 line waits on the Qwen L4 measurement. 336 passed. · 1d22644
- 2026-12-23 · S1.2c · Split into S1.2c-1 (gather_logprobs memory), S1.2c-2 (gradient accumulation), and S1.2c-3 (the harness). Each is its own PR. · 59b16d7
- 2026-12-23 · S1.2b · Greedy generate matches the uncached rollout argmax on tiny_lm. The attention mask is explicit. bf16 is not measured. 343 passed. · ad1476c
- 2026-12-23 · S1.2b · Decoding settings are passed on every call and do not follow the checkpoint generation_config. Each row is ended_with_eos or truncated_at_max_new_tokens. 346 passed. · 91f43de
- 2026-12-24 · S1.2c-1 · Closed. fp32 logsumexp did not clear the 10% kill line and was reverted. `gather_logprobs` still calls `F.log_softmax`. The JSON is sizing data, not a benchmark. PPO costs are recorded for S1.2c-2. The 25.08 GB B=8 figure is an unrun estimate. · #42
- 2026-12-24 · S1.2c-2 · DPO accumulates equal micro-batches, clips once, and matches the full-batch mean. TRL's ragged 1/N gap is recorded, not copied. 359 passed. · #43
- 2026-12-24 · S1.2c-3 · Split into S1.2c-3a (dpo-compare runner) and S1.2c-3b (Modal wrapper). Each is its own PR. · 9ec808d
- 2026-12-24 · S1.2c-3a · One YAML spec runs our DPO or TRL 1.17.1. Parsed HH messages match our token ids. Raw strings do not. CPU fp32, 8 steps, losses and weights within 1e-6. 368 passed. · #44
- 2026-12-24 · S1.2c-3a · Qwen tokenizer ids match on eight HH rows. The spec sets truncation, and both runners time only the train loop. · #44
- 2026-12-24 · S1.2c-3a2 · Seeded data order is shared by both DPO runners. Sequential stays the default. · #45
- 2026-12-24 · S1.3 · Split into S1.3a (statistics), S1.3b (scorer wrapper), and S1.3c (eval runner). The pilot heading stays. · #46
- 2026-12-24 · S1.3a · Closed-form win rate, length-controlled intercept, prompt bootstrap, and TOST. The three seeds are not resampled. 386 passed. · #46
- 2026-12-24 · P1 · The pilot id is P1. S1.3b is only the scorer wrapper. The draft claim-1 rule is a pooled prompt-bootstrap lower bound above 0.5 and every seed point above 0.5. The intercept is reported unclipped. 386 passed. · #46
