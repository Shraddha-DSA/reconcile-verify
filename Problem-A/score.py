#!/usr/bin/env python3
"""Local scorer. Usage: score.py matches.csv sample_key.csv
Precision/recall are computed on pairs whose A row is in the sample key (the key is
complete for those rows, so this is an unbiased estimate if the sample is random)."""
import csv, sys
def score(matches_path, key_path):
    key = set(); sampled = set()
    for r in csv.DictReader(open(key_path, newline='')):
        sampled.add(r['a_record_id'])
        if r['b_record_id']: key.add((r['a_record_id'], r['b_record_id']))
    pred = {tuple(r[:2]) for r in csv.reader(open(matches_path, newline='')) if r and r[0] in sampled}
    tp = len(pred & key); p = tp/len(pred) if pred else 0; rc = tp/len(key) if key else 0
    f1 = 2*p*rc/(p+rc) if p+rc else 0
    return dict(tp=tp, fp=len(pred)-tp, fn=len(key)-tp, precision=p, recall=rc, f1=f1, n_pred_sampled=len(pred))
if __name__ == '__main__':
    print(score(sys.argv[1], sys.argv[2]))
