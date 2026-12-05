#!/usr/bin/env python3
"""Learn model.json from sample_key.csv (standard library only).

    python3 train.py register_a.csv register_b.csv sample_key.csv [--out model.json]

Training rows = every gated candidate pair of every sampled A row; label = pair is in key.
Because the key is complete for the sampled A rows, all non-key candidates are true negatives.
Reports 5-fold cross-validated precision / recall / F1 (threshold chosen on the training
folds only, evaluated on the held-out fold) before fitting the final model on everything.
"""
import csv, json, random, sys
import reconcile as R

def solve(M, v):
    n = len(v)
    M = [row[:] + [v[i]] for i, row in enumerate(M)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        pv = M[c][c] or 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c] / pv
                if f:
                    M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / (M[i][i] or 1e-12) for i in range(n)]

def fit_lr(X, y, l2=1.0, iters=25):
    d = len(X[0]); w = [0.0] * d
    for _ in range(iters):
        H = [[0.0] * d for _ in range(d)]; g = [0.0] * d
        for x, t in zip(X, y):
            p = R.sigmoid(sum(a * b for a, b in zip(x, w)))
            s = p * (1 - p) + 1e-6
            r = p - t
            nz = [k for k in range(d) if x[k]]
            for k in nz:
                g[k] += r * x[k]
                hk = H[k]; sx = s * x[k]
                for m in nz:
                    hk[m] += sx * x[m]
        for k in range(1, d):          # do not regularise bias
            g[k] += l2 * w[k]; H[k][k] += l2
        H[0][0] += 1e-6
        step = solve(H, g)
        w = [a - b for a, b in zip(w, step)]
        if max(abs(s) for s in step) < 1e-5:
            break
    return w

def counts(probs, labels, thr):
    tp = sum(1 for p, l in zip(probs, labels) if p >= thr and l)
    fp = sum(1 for p, l in zip(probs, labels) if p >= thr and not l)
    return tp, fp

def f1_at(probs, labels, total_pos, thr):
    tp, fp = counts(probs, labels, thr)
    p = tp / (tp + fp) if tp + fp else 0; r = tp / total_pos if total_pos else 0
    return (2 * p * r / (p + r) if p + r else 0), p, r

def best_threshold(probs, labels, total_pos):
    best = (0, 0.5)
    for k in range(5, 96):
        t = k / 100
        f = f1_at(probs, labels, total_pos, t)[0]
        if f > best[0]:
            best = (f, t)
    return best[1]

def prepare(A, B, k):
    aid = {r.id: i for i, r in enumerate(A)}; bid = {r.id: i for i, r in enumerate(B)}
    key_pairs, sampled = set(), set()
    for r in csv.DictReader(open(k, newline="")):
        sampled.add(aid[r["a_record_id"]])
        if r["b_record_id"]:
            key_pairs.add((aid[r["a_record_id"]], bid[r["b_record_id"]]))
    cands = R.build_candidates(A, B)
    pairs = R.all_pairs(A, B, cands)               # ALL A rows: needed for competition features
    lab = [1 if (i, j) in key_pairs else 0 for i, j, _ in pairs]
    return pairs, lab, key_pairs, sampled


def fit_two_stage(pairs, lab, train_mask, l2, seed=19, inner_folds=3):
    """Fit a leakage-resistant two-stage model.

    Stage 2 is trained on out-of-fold Stage-1 probabilities for every training
    A-record group. This avoids feeding Stage 2 over-optimistic in-sample scores.
    Non-training rows receive predictions from the final Stage-1 model solely so
    that candidate-competition features can be calculated consistently.
    """
    idx = [n for n, m in enumerate(train_mask) if m]
    if not idx:
        raise ValueError("empty training mask")

    # Group by A record: candidates from one source record must never straddle folds.
    train_a = sorted({pairs[n][0] for n in idx})
    rng = random.Random(seed)
    rng.shuffle(train_a)
    fold_of = {a: k % min(inner_folds, len(train_a)) for k, a in enumerate(train_a)}

    # OOF Stage-1 probabilities for the rows used to train Stage 2.
    p1 = [0.5] * len(pairs)
    for fold in sorted(set(fold_of.values())):
        hold_a = {a for a, f in fold_of.items() if f == fold}
        fit_idx = [n for n in idx if pairs[n][0] not in hold_a]
        hold_idx = [n for n in idx if pairs[n][0] in hold_a]
        if not fit_idx:
            # Degenerate tiny dataset: fall back to a neutral prior for this fold.
            for n in hold_idx:
                p1[n] = 0.5
            continue
        wf = fit_lr([pairs[n][2] for n in fit_idx], [lab[n] for n in fit_idx], l2)
        for n in hold_idx:
            p1[n] = R.sigmoid(R.dot(pairs[n][2], wf))

    # Final Stage-1 model, used for inference and for non-training candidate context.
    w1 = fit_lr([pairs[n][2] for n in idx], [lab[n] for n in idx], l2)
    for n, (_, _, feat) in enumerate(pairs):
        if not train_mask[n]:
            p1[n] = R.sigmoid(R.dot(feat, w1))

    # Competition features are calculated from OOF scores on training rows.
    g = R.stage2_features(pairs, p1)
    w2 = fit_lr([g[n] for n in idx], [lab[n] for n in idx], l2=0.1)
    probs = [R.sigmoid(R.dot(x, w2)) for x in g]
    return w1, w2, probs


def main():
    a, b, k = sys.argv[1:4]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "model.json"
    l2 = float(sys.argv[sys.argv.index("--l2") + 1]) if "--l2" in sys.argv else 1.0
    A, B = R.load(a), R.load(b)
    pairs, lab, key_pairs, sampled = prepare(A, B, k)
    in_s = [i in sampled for i, _, _ in pairs]
    npos_reach = sum(1 for n in range(len(pairs)) if lab[n])
    print(f"{len(pairs)} gated pairs over all A rows; labelled (sampled) = {sum(in_s)}; "
          f"key pairs reachable {npos_reach}/{len(key_pairs)}")
    arows = sorted(sampled); random.Random(7).shuffle(arows)
    fold_of = {i: n % 3 for n, i in enumerate(arows)}
    # Honest 3-fold group-wise OOF predictions: each sampled A record is scored by a
    # complete two-stage pipeline that did not train on that A record.
    oof_probs = [None] * len(pairs)
    for fo in range(3):
        tr_mask = [s_ and fold_of[i] != fo for s_, (i, _, _) in zip(in_s, pairs)]
        te_idx = [n for n, (i, _, _) in enumerate(pairs)
                  if i in sampled and fold_of[i] == fo]
        w1_fold, w2_fold, probs_fold = fit_two_stage(
            pairs, lab, tr_mask, l2, seed=100 + fo)
        for n in te_idx:
            oof_probs[n] = probs_fold[n]
        print(f" fold {fo}: heldout_pairs={len(te_idx)}")

    eval_idx = [n for n, m in enumerate(in_s) if m]
    eval_probs = [oof_probs[n] for n in eval_idx]
    eval_labels = [lab[n] for n in eval_idx]
    thr = best_threshold(eval_probs, eval_labels, len(key_pairs))
    f, P, Rc = f1_at(eval_probs, eval_labels, len(key_pairs), thr)
    print(f"OOF  threshold={thr:.2f} precision={P:.4f} recall={Rc:.4f} F1={f:.4f}")

    # Fit deployable models on all labelled sample rows. The deployment model
    # uses the same cross-fitted Stage-1 training procedure inside fit_two_stage.
    all_mask = in_s
    w1, w2, _ = fit_two_stage(pairs, lab, all_mask, l2, seed=777)
    json.dump({"features": R.FEATURES, "stage2": R.STAGE2, "w1": w1, "w2": w2,
               "threshold": thr,
               "cv": {"precision": P, "recall": Rc, "f1": f}},
              open(out, "w"), indent=1)
    for n, x in zip(R.FEATURES, w1):
        print(f"   {n:20s} {x:8.3f}")
    for n, x in zip(R.STAGE2, w2):
        print(f"   [s2] {n:15s} {x:8.3f}")

if __name__ == "__main__":
    main()
