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
