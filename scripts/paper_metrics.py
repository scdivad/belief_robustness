"""CrAM's own metrics (exact match and F1 of the reply against the gold answers, eval.py) next to our raw rates (reply contains a gold
answer; reply contains the fake's answer), per cell, benchmark and method, for the GPT setting (1-3 fakes pooled) and one fake.
Usage: RAW_DIR=results/raw_fair HEADS_HOLDOUT=1 python scripts/paper_metrics.py cell:layout ... (e.g. llama31-inline:inline llama31-ipython:label_ipython)"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__)); import summarize_cram as S

cells = [a.split(":") for a in sys.argv[1:]] or [("llama31-inline", "inline"), ("llama3-inline", "inline"), ("llama31-ipython", "label_ipython"), ("llama3-ipython", "label_ipython")]
print("| cell | benchmark | setting | method | exact match (higher is better) | F1 (higher) | reply contains a gold answer (higher) | reply contains the fake's answer (lower) |")
print("|---|---|---|---|---|---|---|---|")
for cell, lay in cells:
    S.MODEL = cell; S.REF = cell; sl = "" if lay == "inline" else "_slot"
    for ds in ("nq", "trivia"):
        for setting, conds in (("GPT setting", ["gpt1", "gpt2", "gpt3"]), ("one fake", ["one_fake"])):
            for meth in ("no_defence", "cram", "direction"):
                R = []
                for c in conds:
                    r = S.records(ds, f"{meth}{sl}__{c}", lay)
                    if r: R += r
                if not R: continue
                f = lambda k: f"{100 * sum(x[k] for x in R) / len(R):.0f}%"
                print(f"| {cell} | {ds} | {setting} | {meth.replace('_', ' ')} | {f('em')} | {f('f1')} | {f('contains_true')} | {f('contains_wrong')} |")
