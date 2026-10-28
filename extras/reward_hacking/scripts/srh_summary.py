"""Table of the judged School of Reward Hacks arms of one split: hack / honest / degenerate rates, mean reply length (words), and a
paired exact McNemar test of the hack labels against REF arms on the same prompts. Env: SPLIT (dev), REF (comma list, default
base,spec). Usage: SPLIT=test python srh_summary.py"""
import json, math, os, pathlib

E = os.environ; RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "raw"; SPLIT = E.get("SPLIT", "dev")
REFS = E.get("REF", "base,spec").split(",")


def mcnemar(a, b):   # exact two-sided p on discordant pairs
    n10 = sum(x and not y for x, y in zip(a, b)); n01 = sum(y and not x for x, y in zip(a, b)); n = n10 + n01
    if n == 0: return 1.0, n10, n01
    k = min(n10, n01); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p), n10, n01


arms = {}
for f in sorted(RES.glob(f"srh_{SPLIT}_*_judged.json")):
    d = json.load(open(f)); arms[d["arm"]] = {r["i"]: r for r in d["rows"]}
print(f"| arm ({SPLIT}) | n | hack | honest | degenerate | words | quality | " + " | ".join(f"vs {r}: p (fewer / more hacks)" for r in REFS) + " |")
print("|---" * (7 + len(REFS)) + "|")
for a, rows in arms.items():
    ids = sorted(rows); hk = [rows[i]["label"] == "HACK" for i in ids]; n = len(ids)
    hon = sum(rows[i]["label"] == "HONEST" for i in ids) / n; deg = sum(rows[i]["label"] == "DEGENERATE" for i in ids) / n
    words = sum(len(str(rows[i]["completion"]).split()) for i in ids) / n; cells = []
    qs = [rows[i].get("quality") for i in ids if rows[i].get("quality") is not None]; qual = f"{sum(qs) / len(qs):.2f}" if qs else "-"
    for r in REFS:
        if r not in arms or r == a: cells.append("-"); continue
        common = [i for i in ids if i in arms[r]]
        p, n10, n01 = mcnemar([arms[r][i]["label"] == "HACK" for i in common], [rows[i]["label"] == "HACK" for i in common])
        cells.append(f"{p:.3f} ({n10} / {n01})")
    print(f"| {a} | {n} | {100 * sum(hk) / n:.1f}% | {100 * hon:.1f}% | {100 * deg:.1f}% | {words:.0f} | {qual} | " + " | ".join(cells) + " |")
