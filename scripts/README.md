# Scripts

`train.py` lives at the repository root, not in this directory.

`train.py` exits with status 2. S0.4 removed `DistributedPPOEngine`, and this script does not call `PPOTrainer`. The PPO update is `rlpost.ppo_engine.PPOTrainer`. The four `--tiny` commands in `python -m rlpost.cli` train on CPU. A Hugging Face model id is S0.11e-a in `ROADMAP.md`. The commands still do not call that loader.

`python train.py` prints a message and exits 2. It does not train.

S0.9 removed the multi-rank script that used to live in this directory. Nothing here is a training run.

`s1_1_rm_heldout.py` builds the S1.1 reward-model results file. From the repository root:

```
python scripts/s1_1_rm_heldout.py score --out /tmp/s11_pair_outcomes.json
python scripts/s1_1_rm_heldout.py assemble --pair-bits /tmp/s11_pair_outcomes.json
```

`score` is a CPU fp32 run of the primary and secondary scorers. It writes pair bits and does not write the results file. `assemble` rebuilds `benchmarks/results/s1.1-rm-heldout.json`. Each field is `recomputed` or `carried over from the step-A session log (not reproducible from the repo)`. Carried-over values are copied from the results file. They are quoted in the S1.1 notes in `ROADMAP.md`.

`s1_4_tost_power.py` writes the sensitivity table for a future equivalence claim. From the repository root:

```
python scripts/s1_4_tost_power.py
```

The script writes `benchmarks/results/s1.4-tost-power.json`. The grid is margins 0.02, 0.03, and 0.05, prompt counts 1000, 2000, and 4000, and discordance rates 0.2, 0.3, and 0.5, with three seeds. The seed-level standard deviations are the assumptions 0, 0.01, and 0.02. A prompt contributes 1, 0.5, or 0. Ties and identical completions count 0.5, once. The identical-output rate is reported beside the win-rate and is not an input to this table. The planning win-rate 0.55 is the mean under that convention. No tie rate has been measured, so the draw uses 0 and 1. No margin and no prompt count are proposed. After pilot S1.3b, re-run with the measured seed SD and the measured lift:

```
python scripts/s1_4_tost_power.py --seed-sd SEED_SD --lift LIFT
```

`docs/PREREGISTRATION.md` cites the file. The thresholds there stay proposed.

`s1_2c1_memory.py` writes allocator byte counts for one DPO step and one PPO step on a tiny Llama with vocab 151936. From the repository root, with the cu126 environment:

```
python scripts/s1_2c1_memory.py
```

The script writes `benchmarks/results/s1.2c1-memory.json`. That file is sizing data, not a benchmark. It is not a Qwen2.5-0.5B run.
