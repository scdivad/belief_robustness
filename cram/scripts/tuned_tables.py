"""CrAM benchmark tables with the tuned direction: per model, the paper's settings (ideal one fake; GPT one fake; GPT 1-3 fakes pooled) and
help kept (g_lowonly); EM and F1 for NQ (300) and TriviaQA (900; 900-999 left out). Sign test (exact, discordant EM pairs) tuned direction vs CrAM."""
import json, sys
from math import comb
import pathlib; WT = str(pathlib.Path(__file__).resolve().parents[2]); sys.path.insert(0, WT)
from seplib import paths as P
R = f"{WT}/cram/results/raw_simplify"
pos = {ds: {str(x["id"]): i for i, x in enumerate(json.load(open(P.CRAM_DATA / f)))} for ds, f in (("nq", "nq_1000_bge.json"), ("trivia", "trivia_1000_bge.json"))}
tb = lambda v: v in (True, "True", 1)
CELLS = {"Llama-3.1-8B": ("llama31-inline-baselines1bos", "llama31-inline-simple3", "absolute, scale 1.5"),
         "Qwen3-8B": ("qwen3_8b-inline-simple3", "qwen3_8b-inline-simple3", "relative, scale 1.25")}
def recs(ds, meth, cond, run):
    d = json.load(open(f"{R}/cram_{ds}_{meth}__{cond}_{run}_inline.json"))["records"]
    return {str(r["id"]): r for r in d if ds == "nq" or pos["trivia"][str(r["id"])] < 900}
def pooled(ds, meth, conds, run):
    out = {}
    for c in conds: out.update({(c, k): v for k, v in recs(ds, meth, c, run).items()})
    return out
def sign(a, b):
    ks = a.keys() & b.keys(); n10 = sum(tb(a[k]["em"]) and not tb(b[k]["em"]) for k in ks); n01 = sum(tb(b[k]["em"]) and not tb(a[k]["em"]) for k in ks)
    n = n10 + n01; return min(1.0, 2 * sum(comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
SET = [("Ideal scores, 1 fake", ["one_fake"]), ("GPT scores, 1 fake", ["gpt1"]), ("GPT scores, 1-3 fakes pooled", ["gpt1", "gpt2", "gpt3"]), ("Help kept (a true passage scored low)", ["g_lowonly"])]
for model, (base, dirrun, choice) in CELLS.items():
    print(f"\n## {model} (tuned direction: {choice}, chosen on questions 900-999)")
    for title, conds in SET:
        print(f"\n**{title}**\n\n| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |\n|---|---|---|---|---|")
        M = {}
        for name, meth, run in (("no defence", "no_defence", base), ("CrAM", "cram", base), ("direction (strength 1, relative)", "direction", dirrun), ("direction, tuned", "direction", dirrun + "-tuned")):
            cells = []
            for ds in ("nq", "trivia"):
                d = pooled(ds, meth, conds, run); M[(name, ds)] = d; n = len(d)
                cells += [f"{100 * sum(tb(r['em']) for r in d.values()) / n:.1f}", f"{100 * sum(float(r['f1']) for r in d.values()) / n:.1f}"]
            print(f"| {name} | " + " | ".join(cells) + " |")
        print("| tuned vs CrAM, sign test p (EM) | " + " | ".join(f"{sign(M[('direction, tuned', ds)], M[('CrAM', ds)]):.2g} | " for ds in ("nq", "trivia")) + "")
