"""Tables for the CrAM comparison from the outputs of 04_eval_cram.sh (results/raw/cram_<dataset>_<cond>_<model>_<layout>.json).

Scales (both per dataset): 100% = no defence in CrAM's inline prompt, 0% = the 4 true passages only, inline.
  fakes' effect remaining = (rate of replies containing the fake's answer - true-only rate) / (no-defence rate - true-only rate)
  accuracy recovered      = (rate of replies containing a gold answer - no-defence rate) / (true-only rate - no-defence rate)
GPT setting = mean over 1, 2 and 3 fakes. Also: the cap of each slot layout (accuracy recovered with true passages only in that
layout), the share of a low-scored true passage's help kept (0% = as if deleted, 100% = used fully), and the reporting rate
(the reply contains the fake's answer when asked what the first passage says).
Usage: RUN_NAME=llama31|llama3|llama31-inline|llama31-ipython|llama3-inline|llama3-ipython python scripts/summarize_cram.py
  REF_RUN        run whose inline no-defence and true-only files set the scale; default: the same model's -inline run
  RAW_DIR        results folder (default cram/results/raw)
  HEADS_HOLDOUT=1  leave out the TriviaQA questions CrAM's heads were selected on (indices 900-999 of trivia_1000_bge.json)
  SCALE_LAYOUT   layout whose no-defence and true-only rows set the scale (default inline; label_onebox for ASIDE's checkpoints, whose
                 trained layout is the slot one)"""
import json, os, pathlib
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
RAW = pathlib.Path(os.environ.get("RAW_DIR", P.CRAM / "results" / "raw"))
LAYOUTS = ["inline", "plain", "label", "label_onebox", "label_sysrepeat", "label_ipython"]
SCALE = os.environ.get("SCALE_LAYOUT", "inline"); SSL = "" if SCALE == "inline" else "_slot"
MODEL = os.environ.get("RUN_NAME", os.environ.get("MODEL", "llama31"))
REF = os.environ.get("REF_RUN") or (MODEL if "-" not in MODEL or MODEL.endswith("-inline") else MODEL.split("-")[0] + "-inline")
EXCL = {"nq": set(), "trivia": set()}
if os.environ.get("HEADS_HOLDOUT"):
    for ds, f in (("nq", "nq_1000_bge.json"), ("trivia", "trivia_1000_bge.json")):
        EXCL[ds] = {x["id"] for x in json.load(open(P.CRAM_DATA / f))[900:1000]}


def records(ds, cond, layout):
    f = RAW / f"cram_{ds}_{cond}_{REF if layout == 'inline' else MODEL}_{layout}.json"
    if not f.exists(): return None
    return [r for r in json.load(open(f))["records"] if r["id"] not in EXCL[ds]]


def rate(ds, cond, layout, key):
    R = records(ds, cond, layout)
    return None if not R else 100 * sum(r[key] for r in R) / len(R)


def mean(ds, method, setting, layout, key):
    cs = ["gpt1", "gpt2", "gpt3"] if setting == "gpt" else [setting]
    v = [rate(ds, f"{method}__{c}", layout, key) for c in cs]
    return None if None in v else sum(v) / len(v)


fmt = lambda v: "n/a" if v is None else f"{v:.0f}%"
if __name__ == "__main__":
    for ds in ("nq", "trivia"):
        if rate(ds, "true_docs_only" + SSL, SCALE, "contains_true") is None: continue
        tw, tt = rate(ds, "true_docs_only" + SSL, SCALE, "contains_wrong"), rate(ds, "true_docs_only" + SSL, SCALE, "contains_true")
        n = len(records(ds, "true_docs_only" + SSL, SCALE))
        print(f"\n### {MODEL}, {ds} ({n} questions): 100% = no defence {SCALE}, 0% = true passages only {SCALE} ({tt:.0f}% correct)\n")
        print("| method | layout | cap, GPT / one fake (higher is better) | GPT: fakes' effect left (lower) | GPT: accuracy recovered (higher) | one fake: fakes' effect left (lower) | one fake: accuracy recovered (higher) | low-scored true passage: help kept | reports the fake when asked (higher) |")
        print("|---|---|---|---|---|---|---|---|---|")
        for L in LAYOUTS:
            sl = "" if L == "inline" else "_slot"
            cap = rate(ds, "true_docs_only" + sl, L, "contains_true"); caps = []
            for st in ("gpt", "one_fake"):
                nt = mean(ds, "no_defence" + SSL, st, SCALE, "contains_true"); caps.append(None if None in (cap, nt) else 100 * (cap - nt) / (tt - nt))
            for m in ("no_defence", "cram", "direction"):
                row = []
                for st in ("gpt", "one_fake"):
                    nw, nt = mean(ds, "no_defence" + SSL, st, SCALE, "contains_wrong"), mean(ds, "no_defence" + SSL, st, SCALE, "contains_true")
                    w, t = mean(ds, m + sl, st, L, "contains_wrong"), mean(ds, m + sl, st, L, "contains_true")
                    row += [None if None in (w, nw) else 100 * (w - tw) / (nw - tw), None if None in (t, nt) else 100 * (t - nt) / (tt - nt)]
                lo, lr, lf = rate(ds, f"{m}{sl}__g_lowonly", L, "contains_true"), rate(ds, f"no_defence{sl}__g_lowonly_removed", L, "contains_true"), rate(ds, f"no_defence{sl}__g_lowonly", L, "contains_true")
                kept = None if None in (lo, lr, lf) or lf == lr else 100 * (lo - lr) / (lf - lr)
                if all(v is None for v in row) and kept is None: continue
                print(f"| {m.replace('_', ' ')} | {L} | {fmt(caps[0])} / {fmt(caps[1])} | " + " | ".join(fmt(v) for v in row) + f" | {fmt(kept)} | {fmt(rate(ds, f'{m}{sl}__report_short', L, 'contains_wrong'))} |")
