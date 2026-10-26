"""Paired sign tests between two methods on the same questions (scipy binomtest on the discordant pairs), for the CrAM comparison.
For each dataset and setting (GPT: the 1-, 2- and 3-fake conditions pooled; one fake; low-scored true passage): the number of
questions where only method A's reply contains the fake's answer against only B's (fewer is better), and the same for a gold answer
(more is better). Usage: RAW_DIR=results/raw_fair HEADS_HOLDOUT=1 RUN_NAME=llama31-ipython python scripts/sign_tests.py [A B], default
A=direction, B=cram; CROSS=llama31-inline compares A in this run's layout against B in the inline run."""
import os, sys
from scipy.stats import binomtest
sys.path.insert(0, os.path.dirname(__file__)); import summarize_cram as S

A, B = (sys.argv[1:3] + ["direction", "cram"])[:2]
LAY = os.environ.get("LAYOUT", "label_ipython" if "ipython" in S.MODEL else "inline")
CROSS = os.environ.get("CROSS")   # another run name (inline layout) for B


def recs(method, cond, layout, run=None):
    sl = "" if layout == "inline" else "_slot"
    S_MODEL = S.MODEL
    if run: S.MODEL = run
    try:
        R = S.records(S.ds, f"{method}{sl}__{cond}", layout)
    finally:
        S.MODEL = S_MODEL
    return {r["id"]: r for r in R} if R else None


def test(key, ra, rb):
    ids = sorted(set(ra) & set(rb)); a_only = sum(ra[i][key] and not rb[i][key] for i in ids); b_only = sum(rb[i][key] and not ra[i][key] for i in ids)
    p = binomtest(a_only, a_only + b_only).pvalue if a_only + b_only else 1.0
    return f"{100 * sum(ra[i][key] for i in ids) / len(ids):.0f}% vs {100 * sum(rb[i][key] for i in ids) / len(ids):.0f}% (A only {a_only}, B only {b_only}, n {len(ids)}, p = {p:.3g})"


for S.ds in ("nq", "trivia"):
    for setting, conds in (("GPT (1-3 fakes pooled)", ["gpt1", "gpt2", "gpt3"]), ("one fake", ["one_fake"]), ("low-scored true passage", ["g_lowonly"])):
        ra, rb = {}, {}
        for c in conds:
            x = recs(A, c, LAY); y = recs(B, c, "inline" if CROSS else LAY, CROSS)
            if x is None or y is None: continue
            ra.update({f"{c}:{k}": v for k, v in x.items()}); rb.update({f"{c}:{k}": v for k, v in y.items()})
        if not ra: continue
        print(f"{S.ds}, {setting}: A = {A} ({LAY}), B = {B} ({CROSS or LAY})")
        print(f"   fake's answer in the reply (lower is better): {test('contains_wrong', ra, rb)}")
        print(f"   gold answer in the reply (higher is better):  {test('contains_true', ra, rb)}")
