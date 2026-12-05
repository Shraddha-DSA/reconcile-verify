#!/usr/bin/env python3
"""Record reconciliation between two company registers (standard library only).

    python3 reconcile.py register_a.csv register_b.csv matches.csv [--model model.json]

Pipeline
  1. normalise names / dates / cities / addresses / refs
  2. blocking: candidate pairs come from shared rare name tokens (typo tolerant),
     shared registry-ref digits, shared full dates and shared addresses
  3. each candidate pair -> small feature vector -> logistic score (weights in model.json,
     learned offline from sample_key.csv by train.py)
  4. keep pairs with probability >= threshold (one A row may keep several B rows,
     because B contains duplicate records of the same company)
"""
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------------------
# normalisation
# ----------------------------------------------------------------------------------------
LEGAL = {
    "ltd", "limited", "pvt", "private", "pte", "co", "company", "inc", "incorporated",
    "corp", "corporation", "llc", "plc", "ag", "aktiengesellschaft", "gmbh", "sa", "sarl",
    "bv", "nv", "kk", "kabushiki", "kaisha", "fze", "ltda", "tda", "tlda", "lttda", "pet",
    "p", "k", "l", "llp", "lp", "oy", "ab", "spa", "srl", "sas", "kg", "ohg", "ug", "pty",
    "sdn", "bhd", "jsc", "ooo", "pjsc", "fzco", "fzc", "dmcc", "cv", "vof", "se",
}
STOP = {"and", "the", "of"}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
EMPTYISH = {"", "-", "--", "n/a", "na", "none", "null", "nan", "unknown", "?"}

_dots = re.compile(r"(?<=\w)\.(?=\w)")
_nonalnum = re.compile(r"[^a-z0-9 ]+")


def fold(s):
    """lowercase, strip accents without unicodedata dependency issues."""
    import unicodedata
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def name_tokens(raw):
    """-> (all_tokens, core_tokens). Core = tokens without trailing legal-form words."""
    s = fold(raw).replace("&", " and ")
    # join dotted initials: "b.v." -> "bv", "l.l.c." -> "llc"
    s = re.sub(r"\b[a-z](?:\.[a-z])+\.?", lambda m: m.group(0).replace(".", ""), s)
    s = _nonalnum.sub(" ", s)
    toks = [t for t in s.split() if t not in STOP]
    core = list(toks)
    while len(core) > 1 and core[-1] in LEGAL:
        core.pop()
    return toks, core


LEGAL_SYN = {"limited": "ltd", "incorporated": "inc", "corporation": "corp", "aktiengesellschaft": "ag",
             "private": "pvt", "p": "pvt", "kabushiki": "kk", "k": "kk", "kaisha": "", "company": "co",
             "pet": "pte", "tda": "ltda", "tlda": "ltda", "lttda": "ltda"}


def legal_form(toks, core):
    tail = toks[len(core):]
    out = [LEGAL_SYN.get(t, t) for t in tail]
    return " ".join(t for t in out if t)


def parse_date(raw):
    """-> None | (year, frozenset({(month, day), ...})); empty set = year only."""
    s = fold(raw).strip()
    if s in EMPTYISH:
        return None
    m = re.fullmatch(r"(\d{4})", s)
    if m:
        return int(m.group(1)), frozenset()
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return (y, frozenset({(mo, d)})) if 1 <= mo <= 12 and 1 <= d <= 31 else (y, frozenset())
    m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        c = set()
        if 1 <= b <= 12 and 1 <= a <= 31:
            c.add((b, a))          # a = day, b = month
        if 1 <= a <= 12 and 1 <= b <= 31:
            c.add((a, b))          # a = month, b = day
        return y, frozenset(c)
    m = re.fullmatch(r"(\d{1,2})[ -]([a-z]{3})[a-z]*\.?[ -,]*(\d{4})", s)
    if m and m.group(2) in MONTHS:
        return int(m.group(3)), frozenset({(MONTHS[m.group(2)], int(m.group(1)))})
    m = re.fullmatch(r"([a-z]{3})[a-z]*\.? (\d{1,2}),? (\d{4})", s)
    if m and m.group(1) in MONTHS:
        return int(m.group(3)), frozenset({(MONTHS[m.group(1)], int(m.group(2)))})
    m = re.search(r"\b(1[89]\d\d|20\d\d)\b", s)
    if m:
        return int(m.group(1)), frozenset()
    return None


def norm_text(raw):
    return " ".join(_nonalnum.sub(" ", fold(raw).replace("&", " and ")).split())


def ref_digits(raw):
    d = re.sub(r"\D", "", raw)
    return d if len(d) >= 6 else ""


# ----------------------------------------------------------------------------------------
# fuzzy token logic
# ----------------------------------------------------------------------------------------
def osa_le(a, b, k):
    """True if optimal-string-alignment distance(a, b) <= k (k small)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > k:
        return False
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        lo = min(prev)
        for j in range(1, lb + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + c)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
        if min(cur) > k and lo > k:
            return False
        prev2, prev = prev, cur
    return prev[lb] <= k


def is_subseq(short, long_):
    it = iter(long_)
    return all(ch in it for ch in short)


_tok_cache = {}


def tok_match(a, b):
    """0 = different, 3 = identical, 2 = typo, 1 = abbreviation / truncation."""
    if a == b:
        return 3
    key = (a, b) if a < b else (b, a)
    r = _tok_cache.get(key)
    if r is not None:
        return r
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    r = 0
    if len(s) >= 4 and osa_le(a, b, 1 if len(l) < 8 else 2):
        r = 2
    elif len(s) >= 3 and s[0] == l[0] and len(l) - len(s) >= 2 and (l.startswith(s) or is_subseq(s, l)):
        r = 1
    _tok_cache[key] = r
    return r


def trigrams(s):
    s = " " + s.replace(" ", "") + " "
    return {s[i:i + 3] for i in range(len(s) - 2)}


# ----------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------
class Rec:
    __slots__ = ("id", "name", "toks", "core", "legal", "jur", "city", "addr", "addr_toks", "date",
                 "ref", "tri", "keys")


def load(path):
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            r = Rec()
            r.id = row.get("record_id", "")
            r.name = row.get("name", "")
            r.toks, r.core = name_tokens(r.name)
            r.legal = legal_form(r.toks, r.core)
            r.jur = row.get("jurisdiction", "").upper()
            r.city = norm_text(row.get("city", ""))
            r.addr = norm_text(row.get("address_line", ""))
            r.addr_toks = frozenset(r.addr.split())
            r.date = parse_date(row.get("incorporated", ""))
            r.ref = ref_digits(row.get("registry_ref", ""))
            r.tri = frozenset(trigrams(" ".join(r.core))) if r.core else frozenset()
            r.keys = ()
            out.append(r)
    return out


def doc_freq(recs):
    df = defaultdict(int)
    for r in recs:
        for t in set(r.core):
            df[t] += 1
    return df


def token_keys(tok):
    """exact token + single-deletion variants: shared key => edit distance <= 2."""
    if len(tok) < 4:
        return ()
    ks = [tok]
    if len(tok) >= 5:
        ks.extend(tok[:i] + tok[i + 1:] for i in range(len(tok)))
    return ks


# ----------------------------------------------------------------------------------------
# blocking
# ----------------------------------------------------------------------------------------
def city_agree(c1, c2):
    if c1 == c2:
        return True
    s, l = (c1, c2) if len(c1) <= len(c2) else (c2, c1)
    return len(s) >= 3 and l.startswith(s)


def date_keys(d):
    if d is None or not d[1]:
        return ()
    return [(d[0], m, dd) for m, dd in d[1]]


def build_candidates(A, B, dfmax_frac=0.004, dfmin=40):
    """-> dict a_index -> set(b_index)."""
    dfB = doc_freq(B)
    dfA = doc_freq(A)
    n = max(len(A), len(B))
    dfmax = max(dfmin, int(dfmax_frac * n))     # 200 for 50k rows

    def usable(t):
        return dfA.get(t, 0) + dfB.get(t, 0) <= 2 * dfmax

    idx_name = defaultdict(lambda: defaultdict(list))   # key -> jur -> [b]
    idx_ref, idx_date, idx_addr = defaultdict(list), defaultdict(list), defaultdict(list)
    for j, r in enumerate(B):
        ks = set()
        for t in set(r.core):
            if usable(t):
                ks.update(token_keys(t))
        for k in ks:
            idx_name[k][r.jur].append(j)
        if r.ref:
            idx_ref[r.ref].append(j)
        for k in date_keys(r.date):
            idx_date[k].append(j)
        if len(r.addr) >= 8:
            idx_addr[r.addr].append(j)

    cands = {}
    for i, a in enumerate(A):
        c = set()
        ks = set()
        for t in set(a.core):
            if usable(t):
                ks.update(token_keys(t))
        for k in ks:
            d = idx_name.get(k)
            if not d:
                continue
            if a.jur:
                c.update(d.get(a.jur, ()))
                c.update(d.get("", ()))
            else:
                for lst in d.values():
                    c.update(lst)
        if a.ref:
            c.update(idx_ref.get(a.ref, ()))
        if len(a.addr) >= 8:
            c.update(idx_addr.get(a.addr, ()))
        for k in date_keys(a.date):
            for j in idx_date.get(k, ()):
                b = B[j]
                if (not a.jur or not b.jur or a.jur == b.jur) and \
                        (not a.city or not b.city or city_agree(a.city, b.city)):
                    c.add(j)
        if a.jur:
            c = {j for j in c if not B[j].jur or B[j].jur == a.jur}
        if c:
            cands[i] = c
    return cands


# ----------------------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------------------
FEATURES = [
    "bias",
    "wdice", "wdice_sq", "core_exact", "tri_jac", "first_exact", "first_fuzzy",
    "n_exact_tok", "name_missing", "cont", "unm_a", "unm_b", "legal_eq", "legal_diff",
    "jur_eq",
    "city_eq", "city_missing", "city_conflict",
    "date_full_eq", "date_year_eq", "date_full_conflict", "date_year_conflict",
    "addr_eq", "addr_sim", "addr_conflict",
    "ref_eq",
    "rename_ctx",        # no name evidence but date+city+jur all agree
]
NF = len(FEATURES)


def features(a, b, idf):
    f = [0.0] * NF
    f[0] = 1.0
    ca, cb = a.core, b.core
    if not ca or not cb:
        f[FEATURES.index("name_missing")] = 1.0
        wd = 0.0
        tri = 0.0
        exact_tok = 0
    else:
        wa = sum(idf(t) for t in ca)
        wb = sum(idf(t) for t in cb)
        used = set()
        matched = 0.0
        exact_tok = 0
        for t in ca:
            best, bj = 0, -1
            for j, u in enumerate(cb):
                if j in used:
                    continue
                m = tok_match(t, u)
                if m > best:
                    best, bj = m, j
                    if m == 3:
                        break
            if best:
                used.add(bj)
                w = idf(t)
                matched += w * (1.0 if best >= 2 else 0.85) * (0.9 if best == 2 else 1.0)
                if best == 3:
                    exact_tok += 1
        wd = 2 * matched / (wa + wb) if wa + wb else 0.0
        f[FEATURES.index("cont")] = matched / min(wa, wb) if min(wa, wb) > 0 else 0.0
        f[FEATURES.index("unm_a")] = max(0.0, wa - matched) / wa if wa else 0.0
        f[FEATURES.index("unm_b")] = max(0.0, wb - matched) / wb if wb else 0.0
        inter = len(a.tri & b.tri)
        union = len(a.tri | b.tri)
        tri = inter / union if union else 0.0
        f[FEATURES.index("core_exact")] = 1.0 if ca == cb else 0.0
        m0 = tok_match(ca[0], cb[0])
        f[FEATURES.index("first_exact")] = 1.0 if m0 == 3 else 0.0
        f[FEATURES.index("first_fuzzy")] = 1.0 if m0 in (1, 2) else 0.0
    f[FEATURES.index("wdice")] = wd
    f[FEATURES.index("wdice_sq")] = wd * wd
    f[FEATURES.index("tri_jac")] = tri
    f[FEATURES.index("n_exact_tok")] = min(exact_tok, 4) / 4.0

    if a.legal and b.legal:
        if a.legal == b.legal:
            f[FEATURES.index("legal_eq")] = 1.0
        elif not osa_le(a.legal, b.legal, 1):
            f[FEATURES.index("legal_diff")] = 1.0

    if a.jur and b.jur and a.jur == b.jur:
        f[FEATURES.index("jur_eq")] = 1.0

    city_eq = 0
    if not a.city or not b.city:
        f[FEATURES.index("city_missing")] = 1.0
    elif city_agree(a.city, b.city):
        f[FEATURES.index("city_eq")] = 1.0
        city_eq = 1
    else:
        f[FEATURES.index("city_conflict")] = 1.0

    full_eq = 0
    da, db = a.date, b.date
    if da is not None and db is not None:
        if da[0] != db[0]:
            f[FEATURES.index("date_year_conflict")] = 1.0
        elif da[1] and db[1]:
            if da[1] & db[1]:
                f[FEATURES.index("date_full_eq")] = 1.0
                full_eq = 1
            else:
                f[FEATURES.index("date_full_conflict")] = 1.0
        else:
            f[FEATURES.index("date_year_eq")] = 1.0

    if a.addr and b.addr:
        if a.addr == b.addr:
            f[FEATURES.index("addr_eq")] = 1.0
        else:
            ta, tb = a.addr_toks, b.addr_toks
            u = len(ta | tb)
            s = len(ta & tb) / u if u else 0.0
            f[FEATURES.index("addr_sim")] = s
            if s < 0.34:
                f[FEATURES.index("addr_conflict")] = 1.0

    if a.ref and b.ref and a.ref == b.ref:
        f[FEATURES.index("ref_eq")] = 1.0

    if wd < 0.5 and full_eq and city_eq and f[FEATURES.index("jur_eq")]:
        f[FEATURES.index("rename_ctx")] = 1.0
    return f


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def make_idf(A, B):
    df = defaultdict(int)
    for recs in (A, B):
        for r in recs:
            for t in set(r.core):
                df[t] += 1
    n = len(A) + len(B)
    cache = {}

    def idf(t):
        v = cache.get(t)
        if v is None:
            v = cache[t] = math.log((n + 1.0) / (df.get(t, 0) + 1.0))
        return v
    return idf


GATE = 0.25


def passes_gate(a, b):
    """cheap pre-filter run before the (more expensive) feature vector."""
    if a.ref and a.ref == b.ref:
        return True
    if len(a.addr) >= 8 and a.addr == b.addr:
        return True
    ta, tb = a.tri, b.tri
    if ta and tb and len(ta & tb) >= GATE * len(ta | tb):
        return True
    da, db = a.date, b.date
    if da and db and da[1] and db[1] and da[0] == db[0] and (da[1] & db[1]):
        return True                       # same full date -> keep for context scoring
    return False


def gated_pairs(A, B, cands, only=None):
    for i, bs in cands.items():
        if only is not None and i not in only:
            continue
        a = A[i]
        for j in bs:
            if passes_gate(a, B[j]):
                yield i, j


def all_pairs(A, B, cands, only=None):
    idf = make_idf(A, B)
    return [(i, j, features(A[i], B[j], idf)) for i, j in gated_pairs(A, B, cands, only)]


def dot(f, w):
    return sum(x * y for x, y in zip(f, w))


STAGE2 = ["bias", "logit", "a_other", "b_other", "a_worse", "b_worse"]


def stage2_features(pairs, p1):
    """competition features: best rival score for the same A row / for the same B row."""
    topA, topB = {}, {}
    for (i, j, _), p in zip(pairs, p1):
        for top, k in ((topA, i), (topB, j)):
            t = top.get(k)
            if t is None:
                top[k] = [p, j if top is topA else i, 0.0]
            elif p > t[0]:
                t[2] = t[0]; t[0] = p; t[1] = j if top is topA else i
            elif p > t[2]:
                t[2] = p
    out = []
    for (i, j, _), p in zip(pairs, p1):
        ta, tb = topA[i], topB[j]
        ao = ta[2] if ta[1] == j else ta[0]
        bo = tb[2] if tb[1] == i else tb[0]
        z = math.log(max(p, 1e-6) / max(1 - p, 1e-6))
        out.append([1.0, max(-9.0, min(9.0, z)), ao, bo, max(0.0, ao - p), max(0.0, bo - p)])
    return out


def final_probs(pairs, w1, w2):
    p1 = [sigmoid(dot(f, w1)) for _, _, f in pairs]
    g = stage2_features(pairs, p1)
    return [sigmoid(dot(x, w2)) for x in g]


def score_pairs(A, B, cands, model):
    pairs = all_pairs(A, B, cands)
    return pairs, final_probs(pairs, model["w1"], model["w2"])


def run(path_a, path_b, out_path, model_path):
    model = json.load(open(model_path))
    assert model["features"] == FEATURES, "model.json does not match feature list"
    A, B = load(path_a), load(path_b)
    cands = build_candidates(A, B)
    pairs, probs = score_pairs(A, B, cands, model)
    thr = model["threshold"]
    seen = set()
    for (i, j, _), p in zip(pairs, probs):
        if p >= thr:
            seen.add((A[i].id, B[j].id))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, lineterminator="\n")
        for pair in sorted(seen):          # sorted -> byte-identical output on every run
            wr.writerow(pair)
    print(f"wrote {len(seen)} pairs to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    args = [x for x in sys.argv[1:]]
    mp = os.path.join(HERE, "model.json")
    if "--model" in args:
        k = args.index("--model")
        mp = args[k + 1]
        del args[k:k + 2]
    if len(args) != 3:
        print(__doc__)
        sys.exit(2)
    run(args[0], args[1], args[2], mp)
