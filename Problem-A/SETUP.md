# Problem A — setup

Requirements: Linux, **Python 3.8+**, nothing else. Standard library only (no pip, no network).
Developed and tested on Python 3.12.

```bash
chmod +x run.sh            # if needed
./run.sh register_a.csv register_b.csv matches.csv
python3 check_format.py matches.csv
```

`model.json` (the learned weights and threshold) must stay next to `reconcile.py`.
Measured on this machine, pinned to one core (`taskset -c 0`): about 23 s for 50k x 50k rows.

Optional (not needed to run): re-learn the weights and see the cross-validated score, and
score any output file against the sample key:

```bash
python3 train.py register_a.csv register_b.csv sample_key.csv --out model.json   # ~45 s
python3 score.py matches.csv sample_key.csv
```
