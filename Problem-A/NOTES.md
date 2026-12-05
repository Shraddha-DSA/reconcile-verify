# Problem A — how it works, and what the data told me

**Findings that drove the design (all measured on the supplied files)**
- Only 270 of 1,649 true key pairs have identical names; legal forms (`Ltd/Limited`, `B.V./BV`), abbreviations
  (`Intl`, `Bros`, `Engg`, `Inds`), typos and city codes (`SIN`, `FUK`) are the norm.
- 36.8 % of sampled A rows have **no** partner, and B contains duplicate records (66 A rows match 2-3 B rows)
  -> the answer is not one-to-one, and precision needs care. (Forcing one-to-one caps recall near 0.54.)
- 903 exact duplicate names exist inside A: different companies share names, so jurisdiction / city / date must break ties.
- `registry_ref` digits agree in 142/142 key pairs where both are present; jurisdiction never conflicts in true pairs.
- Dates mix DD/MM and MM/DD, ISO, `4 Nov 1959`, year-only, `-`, `N/A`; ambiguous slash dates are kept as both readings.

**Pipeline** (`reconcile.py`): normalise -> block (rare name tokens with single-deletion keys for typo tolerance, plus
ref digits, full dates, addresses; jurisdiction filter) -> cheap trigram gate -> 27 features -> stage-1 logistic score ->
stage-2 logistic score using the best rival score for the same A row and for the same B row -> threshold.
Weights learned offline from `sample_key.csv` by `train.py` (pure-Python IRLS, L2).

**Limits, stated plainly**
- 58 of 1,649 key pairs (3.5 %) are unreachable: mostly renamed companies with no shared name, and 47 of those have no
  date on one side. No method using these columns can recover them.
- The weights were fit on one sample of one pair of files. Cross-validation guards against overfitting, not against a
  different noise distribution in the hidden files.
- Blocking keys use token document-frequency relative to file size, so it should scale linearly to larger inputs, but I only
  timed 50k x 50k.


## Training and validation procedure

Stage 2 is trained on **out-of-fold** stage-1 scores (inner 3-fold, grouped by A row), so it never receives in-sample
scores. The reported figures come from an outer 3-fold cross-validation in which the whole pipeline (both stages and the
threshold) is fit without the held-out A rows: precision 0.987, recall 0.939, F1 0.962 (threshold chosen on the other folds).
`train.py` takes about 45 s; `run.sh` takes about 23 s on one core. Re-running `train.py` regenerates `model.json`.
